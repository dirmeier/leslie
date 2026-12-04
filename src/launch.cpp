#include "launch.hpp"

#include <fcntl.h>
#include <sched.h>
#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstddef>
#include <cstring>
#include <format>
#include <ranges>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

#include "file_descriptor.hpp"

namespace leslie {
namespace {

// Names that build_job_env() removes from the saved environment of a job. It
// sets the first four itself.
constexpr std::array<std::string_view, 5> worker_vars = {
    "CUDA_VISIBLE_DEVICES", "LESLIE_JOB_ID", "LESLIE_CPUS", "LESLIE_GPUS",
    "XDG_RUNTIME_DIR"};

// Thread-count variables. build_job_env() sets each to the number of cores,
// unless the saved environment of the job has it.
constexpr std::array<std::string_view, 4> thread_vars = {
    "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS"};

// Tells whether an environment has an entry `<name>=<value>`.
// Returns true if some entry starts with `<name>=`.
bool has_name(const std::vector<std::string>& env, std::string_view name) {
  return std::ranges::any_of(env, [name](const std::string& entry) {
    return entry.size() > name.size() && entry.starts_with(name) &&
           entry[name.size()] == '=';
  });
}

// Everything the child needs, made before fork() so that the child allocates
// nothing. The pointers point into strings that the parent keeps alive.
struct ChildPlan {
  // The read end of the pipe. The child waits for one byte on it.
  int read_fd;
  // The write end of the pipe. The child closes it.
  int write_fd;
  // The cores that the child may run on.
  cpu_set_t cores;
  // The empty signal mask of the child.
  sigset_t no_signals;
  // The working folder.
  const char* cwd;
  // The log file.
  const char* log;
  // The arguments. The list ends with nullptr, and `argv[0]` is nullptr if
  // there is no command.
  char* const* argv;
  // The environment, as `NAME=value` strings. The list ends with nullptr.
  char** envp;
  // The start of the error line for a folder that cannot be entered, for a
  // command that cannot run and for a log that cannot be opened. The text of
  // errno follows it.
  std::string cwd_error, exec_error, log_error;
};

// The most bytes of the errno text in an error line.
constexpr size_t errno_text_max = 256;
// The most bytes of the prefix in an error line.
constexpr size_t prefix_max = 4096;

// Writes `<prefix><strerror(err)>\n` to `fd` with one write(), so that it is
// one line in the log. It is async-signal-safe: a stack buffer, no allocation.
//
// shortcut: a prefix over 4 KiB is cut, the errno text never; upgrade if such a
// long path must be named in full.
void write_error_line(int fd, std::string_view prefix, int err) {
  std::array<char, prefix_max + errno_text_max> line;
  const size_t n = std::min(prefix.size(), prefix_max);
  memcpy(line.data(), prefix.data(), n);
  char* text = line.data() + n;
  // The GNU strerror_r may return a static string instead of filling `text`.
  const char* msg = strerror_r(err, text, errno_text_max);
  const size_t len = strnlen(msg, errno_text_max - 1);
  memmove(text, msg, len);
  text[len] = '\n';
  auto _ = write(fd, line.data(), n + len + 1);
}

// Writes an error line to stderr and ends the child with status 127.
[[noreturn]] void fail(std::string_view prefix, int err) {
  write_error_line(STDERR_FILENO, prefix, err);
  _exit(127);
}

// The next three functions run in the forked child, which may only call
// async-signal-safe functions.

// The worker may block or ignore signals, and both survive exec.
void reset_signals(const ChildPlan& p) {
  sigprocmask(SIG_SETMASK, &p.no_signals, nullptr);
  struct sigaction dfl = {};
  dfl.sa_handler = SIG_DFL;
  sigemptyset(&dfl.sa_mask);
  for (const int sig : {SIGPIPE, SIGHUP, SIGINT, SIGTERM}) {
    sigaction(sig, &dfl, nullptr);
  }
}

// Gives the job no stdin, and the log as stdout and stderr. It ends the child
// with status 127 if a file does not open.
void redirect_stdio(const ChildPlan& p) {
  const int null_fd = open("/dev/null", O_RDONLY | O_CLOEXEC);
  if (null_fd < 0) fail("leslie: cannot open /dev/null: ", errno);
  const int log_fd =
      open(p.log, O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC, 0600);
  if (log_fd < 0) fail(p.log_error, errno);
  dup2(null_fd, STDIN_FILENO);
  dup2(log_fd, STDOUT_FILENO);
  dup2(log_fd, STDERR_FILENO);
}

// Runs in the forked child.
//
// It resets the signals, waits for the byte of the parent, opens the log, moves
// to the working folder and runs the command. It never returns. It ends with
// status 127 and a line in the log if a step fails, and with status 0 if the
// parent sends no byte.
[[noreturn]] void run_child(const ChildPlan& p) {
  close(p.write_fd);  // Else the pipe never ends if the parent dies.
  reset_signals(p);

  // A failure waits until the byte has come and the log is open: the parent
  // writes its byte into a pipe that must still have a reader.
  const int setsid_errno = setsid() < 0 ? errno : 0;
  const int pin_errno =
      sched_setaffinity(0, sizeof p.cores, &p.cores) != 0 ? errno : 0;

  char byte;
  const ssize_t n = retry_on_eintr([&] { return read(p.read_fd, &byte, 1); });
  if (n != 1) _exit(0);  // The parent died or gave up: run nothing.

  redirect_stdio(p);

  if (setsid_errno != 0) {
    fail("leslie: cannot start a new process group: ", setsid_errno);
  }
  if (pin_errno != 0) fail("leslie: cannot pin to cores: ", pin_errno);
  if (p.argv[0] == nullptr) {
    static constexpr char no_command[] = "leslie: no command given\n";
    auto _ = write(STDERR_FILENO, no_command, sizeof no_command - 1);
    _exit(127);
  }
  if (chdir(p.cwd) != 0) fail(p.cwd_error, errno);
  environ = p.envp;  // So execvp finds PATH in the job env.
  execvp(p.argv[0], p.argv);
  fail(p.exec_error, errno);
}

// Sends the byte that tells the child to go.
// Returns true if the byte was written.
bool send_byte(const FileDescriptor& fd) {
  return fd.write_all(std::string_view("\1", 1));
}

// CPU_SET on a core outside the set is undefined behaviour.
bool cores_fit_in_set(const std::vector<int>& cores) {
  return std::ranges::none_of(
      cores, [](int core) { return core < 0 || core >= CPU_SETSIZE; });
}

// Points at the text of each string, and ends with a null, as execvp wants.
std::vector<char*> c_array(std::vector<std::string>& strings) {
  std::vector<char*> out;
  out.reserve(strings.size() + 1);
  for (std::string& s : strings) out.push_back(s.data());
  out.push_back(nullptr);
  return out;
}

// Waits for a child to end, so that it leaves no zombie. A signal does not stop
// the wait.
void reap(pid_t pid) {
  retry_on_eintr([&] { return waitpid(pid, nullptr, 0); });
}

}  // namespace

std::vector<std::string> build_job_env(const Job& job, const Assignment& a) {
  std::vector<std::string> env;
  std::error_code ec;
  for (const std::string& entry : job.env) {
    const size_t eq = entry.find('=');
    if (eq == 0 || eq == std::string::npos) continue;
    const std::string_view name = std::string_view(entry).substr(0, eq);
    if (std::ranges::find(worker_vars, name) != worker_vars.end()) continue;
    if (name == "TMPDIR" && !fs::is_directory(entry.substr(eq + 1), ec))
      continue;
    env.push_back(entry);
  }

  const auto uuids =
      std::ranges::to<std::string>(a.gpus | std::views::join_with(','));
  const std::size_t cores = a.cores.size();
  env.push_back(std::format("CUDA_VISIBLE_DEVICES={}", uuids));
  env.push_back(std::format("LESLIE_JOB_ID={}", job.id));
  env.push_back(std::format("LESLIE_CPUS={}", cores));
  env.push_back(std::format("LESLIE_GPUS={}", a.gpus.size()));
  for (const std::string_view var : thread_vars) {
    if (!has_name(env, var)) env.push_back(std::format("{}={}", var, cores));
  }
  return env;
}

std::optional<Launched> launch(const Job& job, const Assignment& a,
                               const fs::path& log,
                               std::function_ref<bool(pid_t)> write_record) {
  if (a.cores.empty() || !cores_fit_in_set(a.cores)) return std::nullopt;

  // execvp wants char* arrays, so these are writable copies.
  std::vector<std::string> args = job.args;
  std::vector<std::string> env = build_job_env(job, a);
  std::vector<char*> argv = c_array(args);
  std::vector<char*> envp = c_array(env);

  ChildPlan plan{
      .read_fd = -1,
      .write_fd = -1,
      .cores = {},
      .no_signals = {},
      .cwd = job.cwd.c_str(),
      .log = log.c_str(),
      .argv = argv.data(),
      .envp = envp.data(),
      .cwd_error =
          std::format("leslie: cannot enter directory '{}': ", job.cwd),
      .exec_error = std::format("leslie: cannot run '{}': ",
                                args.empty() ? std::string() : args[0]),
      .log_error = std::format("leslie: cannot open log '{}': ", log.string())};
  CPU_ZERO(&plan.cores);
  for (const int core : a.cores) CPU_SET(core, &plan.cores);
  sigemptyset(&plan.no_signals);

  auto pipe = open_pipe();
  if (!pipe) return std::nullopt;
  plan.read_fd = pipe->read_end.get();
  plan.write_fd = pipe->write_end.get();
  const pid_t pid = fork();
  if (pid < 0) return std::nullopt;
  if (pid == 0) run_child(plan);

  pipe->read_end.reset();
  const bool sent = write_record(pid) && send_byte(pipe->write_end);
  pipe->write_end.reset();  // Without a byte: the end-of-file the child awaits.
  if (!sent) {
    reap(pid);
    return std::nullopt;
  }
  return Launched{pid};
}

}  // namespace leslie
