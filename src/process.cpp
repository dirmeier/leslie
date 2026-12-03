#include "process.hpp"

#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <format>
#include <limits>
#include <optional>
#include <ranges>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "file_descriptor.hpp"
#include "util.hpp"

extern char** environ;

namespace leslie {
namespace {

// The status that run_argv() returns when it cannot start the command.
constexpr int failed_to_start = 255;

// The file actions and the attributes of one posix_spawnp() call, destroyed
// with the object.
class SpawnOptions {
public:
  SpawnOptions() {
    if (posix_spawn_file_actions_init(&actions_) != 0) return;
    if (posix_spawnattr_init(&attr_) != 0) {
      posix_spawn_file_actions_destroy(&actions_);
      return;
    }
    ok_ = true;
  }
  ~SpawnOptions() {
    if (!ok_) return;
    posix_spawn_file_actions_destroy(&actions_);
    posix_spawnattr_destroy(&attr_);
  }
  SpawnOptions(const SpawnOptions&) = delete;
  SpawnOptions& operator=(const SpawnOptions&) = delete;

  // Whether both parts are set up. If not, use neither.
  [[nodiscard]] bool ok() const { return ok_; }
  [[nodiscard]] posix_spawn_file_actions_t* actions() { return &actions_; }
  [[nodiscard]] posix_spawnattr_t* attr() { return &attr_; }

private:
  posix_spawn_file_actions_t actions_;
  posix_spawnattr_t attr_;
  bool ok_ = false;
};

// Starts a program with posix_spawnp.
// `argv` is the program and its arguments.
// `options` holds the file actions and the attributes for the child.
// Returns the process ID, or nothing if the program cannot start or `argv` is
// empty.
std::optional<pid_t> spawn(const std::vector<std::string>& argv,
                           SpawnOptions& options) {
  if (argv.empty()) return std::nullopt;
  std::vector<std::string> owned = argv;  // posix_spawnp wants `char*`.
  std::vector<char*> args =
      owned |
      std::views::transform([](std::string& arg) { return arg.data(); }) |
      std::ranges::to<std::vector>();
  args.push_back(nullptr);
  pid_t pid = 0;
  if (posix_spawnp(&pid, args[0], options.actions(), options.attr(),
                   args.data(), environ) != 0) {
    return std::nullopt;
  }
  return pid;
}

// Reads the status that waitpid gives.
// Returns the exit status, or 128 plus the signal number if a signal ended the
// child.
int exit_code(int status) {
  return WIFEXITED(status) ? WEXITSTATUS(status) : 128 + WTERMSIG(status);
}

// Waits for a child to end.
// Returns its exit status, or 128 plus the signal number if a signal ended it,
// or nothing if waitpid fails.
std::optional<int> wait_for(pid_t pid) {
  int status = 0;
  if (retry_on_eintr([&] { return waitpid(pid, &status, 0); }) < 0) {
    return std::nullopt;
  }
  return exit_code(status);
}

// Builds an ssh command line that never asks for a password and gives up on a
// host that is down after 10 seconds.
// `command` is the command for the remote shell, as one string.
//
// Returns the argument list, starting with `ssh`.
std::vector<std::string> ssh_to(std::string_view host, std::string command) {
  return {"ssh",
          "-o",
          "BatchMode=yes",
          "-o",
          "ConnectTimeout=10",
          std::string(host),
          std::move(command)};
}

}  // namespace

int run_argv(const std::vector<std::string>& argv) {
  SpawnOptions options;
  if (!options.ok() ||
      posix_spawn_file_actions_addopen(options.actions(), STDIN_FILENO,
                                       "/dev/null", O_RDONLY, 0) != 0) {
    return failed_to_start;
  }
  const std::optional<pid_t> pid = spawn(argv, options);
  const std::optional<int> status = pid ? wait_for(*pid) : std::nullopt;
  return status.value_or(failed_to_start);
}

std::optional<Captured> run_and_capture(const std::vector<std::string>& argv,
                                        std::chrono::seconds deadline) {
  auto pipe = open_pipe();
  SpawnOptions options;
  if (!pipe || !options.ok() ||
      posix_spawn_file_actions_addopen(options.actions(), STDIN_FILENO,
                                       "/dev/null", O_RDONLY, 0) != 0 ||
      posix_spawn_file_actions_addopen(options.actions(), STDERR_FILENO,
                                       "/dev/null", O_WRONLY, 0) != 0 ||
      posix_spawn_file_actions_adddup2(options.actions(), pipe->write_end.get(),
                                       STDOUT_FILENO) != 0 ||
      posix_spawnattr_setpgroup(options.attr(), 0) != 0 ||
      posix_spawnattr_setflags(options.attr(), POSIX_SPAWN_SETPGROUP) != 0) {
    return std::nullopt;
  }
  const std::optional<pid_t> pid = spawn(argv, options);
  if (!pid) return std::nullopt;
  // Only the child may hold the write end, or the end of the file never comes.
  pipe->write_end.reset();

  const auto end = std::chrono::steady_clock::now() + deadline;
  std::string output;
  std::array<char, 4096> buffer;
  bool timed_out = false;
  bool at_end = false;
  while (!at_end && !timed_out) {
    const auto left = std::chrono::ceil<std::chrono::milliseconds>(
        end - std::chrono::steady_clock::now());
    if (left.count() <= 0) {
      timed_out = true;
      continue;
    }
    pollfd watched{pipe->read_end.get(), POLLIN, 0};
    const int wait_ms = static_cast<int>(
        std::min<long long>(left.count(), std::numeric_limits<int>::max()));
    const int ready = poll(&watched, 1, wait_ms);
    if (ready < 0 && errno != EINTR) break;  // Kill the program below.
    if (ready <= 0) continue;  // Timed out or interrupted: look at the clock.
    const auto n = pipe->read_end.read_some(buffer);
    if (!n) break;
    at_end = *n == 0;
    output.append(buffer.data(), *n);
  }
  // The output can end while the program still runs, so the deadline covers
  // the wait for its exit too.
  std::optional<int> status;
  while (at_end && !status && !timed_out) {
    int raw_status = 0;
    const pid_t done = waitpid(*pid, &raw_status, WNOHANG);
    if (done < 0 && errno != EINTR) return std::nullopt;
    if (done == *pid) {
      status = exit_code(raw_status);
    } else if (std::chrono::steady_clock::now() >= end) {
      timed_out = true;
    } else {
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
  }
  if (!status) {
    // A negative pid is the whole group, so `sleep` under `sh` dies too.
    ::kill(-*pid, SIGKILL);
    status = wait_for(*pid);
  }
  if (!status) return std::nullopt;
  return Captured{*status, std::move(output), timed_out};
}

bool is_safe_host_name(std::string_view host) {
  return !host.empty() && host[0] != '-' &&
         std::ranges::none_of(
             host, [](unsigned char c) { return c <= ' ' || c == 0x7f; });
}

std::string shell_quote(std::string_view text) {
  constexpr std::string_view quote_in_quotes = "'\\''";
  return std::format("'{}'", split(text, '\'') |
                                 std::views::join_with(quote_in_quotes) |
                                 std::ranges::to<std::string>());
}

std::vector<std::string> ssh_command(std::string_view host,
                                     const fs::path& home,
                                     const fs::path& binary) {
  // `env`, because `VAR=x cmd` is a syntax error in a csh login shell.
  return ssh_to(host, std::format("env LESLIE_HOME={} {} worker",
                                  shell_quote(home.string()),
                                  shell_quote(binary.string())));
}

}  // namespace leslie
