#include "launch.hpp"

#include <fcntl.h>
#include <gtest/gtest.h>
#include <sched.h>
#include <signal.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <fstream>
#include <iterator>
#include <optional>
#include <sstream>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "resources.hpp"
#include "testing.hpp"

namespace leslie {
namespace {

const char path_env[] = "PATH=/usr/bin:/bin";

Job make_job(std::vector<std::string> args, const fs::path& cwd) {
  Job job;
  job.id = 7;
  job.cwd = cwd.string();
  job.args = std::move(args);
  job.env = {path_env};
  return job;
}

int first_core() { return discover_cores().front(); }

Assignment one_core() { return {7, {}, {first_core()}}; }

bool has(const std::vector<std::string>& env, const std::string& entry) {
  return std::ranges::find(env, entry) != env.end();
}

// How many entries are called `name` (the text before the first '=').
int named(const std::vector<std::string>& env, const std::string& name) {
  return static_cast<int>(std::ranges::count_if(
      env, [&](const auto& e) { return e.starts_with(name + "="); }));
}

std::string read_file(const fs::path& path) {
  std::ifstream in(path);
  std::ostringstream out;
  out << in.rdbuf();
  return out.str();
}

int lines(const std::string& text) {
  return static_cast<int>(std::ranges::count(text, '\n'));
}

bool contains(const std::string& text, const std::string& part) {
  return text.find(part) != std::string::npos;
}

// Reaps the job when the test ends, also after a failed assertion.
class Reaper {
public:
  explicit Reaper(pid_t pid) : pid_(pid) {}
  ~Reaper() {
    if (pid_ > 0) {
      kill(pid_, SIGKILL);
      wait();
    }
  }
  Reaper(const Reaper&) = delete;
  Reaper& operator=(const Reaper&) = delete;

  // The wait status, or -1 if waitpid failed.
  int wait() {
    int status = 0;
    pid_t r;
    do {
      r = waitpid(pid_, &status, 0);
    } while (r < 0 && errno == EINTR);
    pid_ = -1;
    return r < 0 ? -1 : status;
  }

private:
  pid_t pid_;
};

struct Finished {
  int status;
  std::string log;
};

// Launches a job that is recorded at once and waits for it to end.
std::optional<Finished> run_to_end(const Job& job, const Assignment& a,
                                   const fs::path& log) {
  const auto launched = launch(job, a, log, [](pid_t) { return true; });
  if (!launched) return std::nullopt;
  const int status = Reaper(launched->pid).wait();
  return Finished{status, read_file(log)};
}

void expect_exit127(const Finished& f) {
  EXPECT_TRUE(WIFEXITED(f.status));
  EXPECT_EQ(WEXITSTATUS(f.status), 127);
  EXPECT_EQ(lines(f.log), 1) << f.log;
}

// True when the process has ended, or only waits for its parent to reap it.
bool has_ended(pid_t pid) {
  std::ifstream in("/proc/" + std::to_string(pid) + "/stat");
  std::string stat;
  std::getline(in, stat);
  const size_t close = stat.rfind(')');
  if (close == std::string::npos || close + 2 >= stat.size()) return true;
  return stat[close + 2] == 'Z' || stat[close + 2] == 'X';
}

// The hex value after `name:` in a /proc/<pid>/status dump.
unsigned long long mask(const std::string& log, const std::string& name) {
  const size_t at = log.find(name + ":");
  if (at == std::string::npos) return ~0ULL;
  return std::stoull(log.substr(at + name.size() + 1), nullptr, 16);
}

TEST(Launch, BuildJobEnvLetsWorkerWin) {
  Job job;
  job.id = 7;
  job.env = {"CUDA_VISIBLE_DEVICES=old", "OMP_NUM_THREADS=3",
             "XDG_RUNTIME_DIR=/run/user/1", "TMPDIR=/nonexistent"};
  const Assignment a{7, {"GPU-a", "GPU-b"}, {2, 3}};
  const auto env = build_job_env(job, a);

  EXPECT_EQ(named(env, "CUDA_VISIBLE_DEVICES"), 1);
  EXPECT_TRUE(has(env, "CUDA_VISIBLE_DEVICES=GPU-a,GPU-b"));
  EXPECT_TRUE(has(env, "OMP_NUM_THREADS=3"));
  EXPECT_EQ(named(env, "OMP_NUM_THREADS"), 1);
  EXPECT_TRUE(has(env, "MKL_NUM_THREADS=2"));
  EXPECT_TRUE(has(env, "OPENBLAS_NUM_THREADS=2"));
  EXPECT_TRUE(has(env, "NUMEXPR_NUM_THREADS=2"));
  EXPECT_TRUE(has(env, "LESLIE_JOB_ID=7"));
  EXPECT_TRUE(has(env, "LESLIE_CPUS=2"));
  EXPECT_TRUE(has(env, "LESLIE_GPUS=2"));
  EXPECT_EQ(named(env, "XDG_RUNTIME_DIR"), 0);
  EXPECT_EQ(named(env, "TMPDIR"), 0);
}

TEST(Launch, CpuOnlyJobGetsEmptyCudaList) {
  Job job;
  job.id = 3;
  job.env = {"CUDA_VISIBLE_DEVICES=0,1", "LESLIE_GPUS=9", "LESLIE_CPUS=9",
             "LESLIE_JOB_ID=9"};
  const auto env = build_job_env(job, {3, {}, {0}});

  EXPECT_EQ(named(env, "CUDA_VISIBLE_DEVICES"), 1);
  EXPECT_TRUE(has(env, "CUDA_VISIBLE_DEVICES="));
  EXPECT_EQ(named(env, "LESLIE_GPUS"), 1);
  EXPECT_TRUE(has(env, "LESLIE_GPUS=0"));
  EXPECT_TRUE(has(env, "LESLIE_CPUS=1"));
  EXPECT_TRUE(has(env, "LESLIE_JOB_ID=3"));
  EXPECT_EQ(named(env, "LESLIE_CPUS"), 1);
  EXPECT_EQ(named(env, "LESLIE_JOB_ID"), 1);
}

TEST(Launch, BuildJobEnvKeepsUnrelatedAndDropsMalformed) {
  TempDir tmp;
  Job job;
  job.id = 1;
  job.env = {"B=1",
             "NOEQUALS",
             "TMPDIR2=x",
             "=v",
             "CUDA_VISIBLE_DEVICES_X=1",
             "TMPDIR=" + tmp.path().string(),
             "OMP_NUM_THREADS=",
             "A=2"};
  const auto env = build_job_env(job, {1, {"GPU-a"}, {0, 1, 2}});

  // Saved entries keep their order and come first.
  const std::vector<std::string> kept = {"B=1",
                                         "TMPDIR2=x",
                                         "CUDA_VISIBLE_DEVICES_X=1",
                                         "TMPDIR=" + tmp.path().string(),
                                         "OMP_NUM_THREADS=",
                                         "A=2"};
  ASSERT_GE(env.size(), kept.size());
  EXPECT_TRUE(std::equal(kept.begin(), kept.end(), env.begin()));
  EXPECT_FALSE(has(env, "NOEQUALS"));
  EXPECT_FALSE(has(env, "=v"));
  // An empty value counts as set, so the worker does not add a second one.
  EXPECT_EQ(named(env, "OMP_NUM_THREADS"), 1);
  EXPECT_TRUE(has(env, "MKL_NUM_THREADS=3"));
  EXPECT_EQ(named(env, "CUDA_VISIBLE_DEVICES"), 1);
}

TEST(Launch, LaunchRejectsBadCores) {
  TempDir dir;
  const Job job = make_job({"true"}, dir.path());
  bool called = false;
  const auto record = [&](pid_t) {
    called = true;
    return true;
  };
  for (const std::vector<int>& cores :
       {std::vector<int>{}, std::vector<int>{-1}, std::vector<int>{0, -1},
        std::vector<int>{CPU_SETSIZE}}) {
    EXPECT_FALSE(launch(job, {7, {}, cores}, dir.path() / "job.log", record));
  }
  EXPECT_FALSE(called);
  EXPECT_FALSE(fs::exists(dir.path() / "job.log"));
}

TEST(Launch, LaunchPinsCoresAndGroup) {
  TempDir dir;
  const fs::path log = dir.path() / "job.log";
  std::ofstream(log) << "old\n";
  const Job job =
      make_job({"grep", "Cpus_allowed_list", "/proc/self/status"}, dir.path());
  const auto launched =
      launch(job, one_core(), log, [](pid_t) { return true; });
  ASSERT_TRUE(launched);
  Reaper reaper(launched->pid);
  // The child calls setsid a moment after `launch` returns.
  const pid_t pid = launched->pid;
  EXPECT_TRUE(wait_until([&] { return getpgid(pid) == pid; }));
  const int status = reaper.wait();

  EXPECT_TRUE(WIFEXITED(status));
  EXPECT_EQ(WEXITSTATUS(status), 0);
  const std::string text = read_file(log);
  EXPECT_TRUE(text.starts_with("old\n")) << text;
  EXPECT_TRUE(contains(
      text, "Cpus_allowed_list:\t" + std::to_string(first_core()) + "\n"))
      << text;
}

TEST(Launch, LaunchPassesBuiltEnvironment) {
  TempDir dir;
  Job job = make_job({"env"}, dir.path());
  const Assignment a{7, {"GPU-a"}, {first_core()}};
  const auto r = run_to_end(job, a, dir.path() / "job.log");
  ASSERT_TRUE(r);

  std::string expected;
  for (const std::string& e : build_job_env(job, a)) expected += e + "\n";
  EXPECT_EQ(r->log, expected);
}

TEST(Launch, LaunchRunsOnlyAfterRecord) {
  TempDir dir;
  const fs::path marker = dir.path() / "marker";
  const Job job = make_job({"touch", marker.string()}, dir.path());
  bool called = false;
  const auto launched =
      launch(job, one_core(), dir.path() / "job.log", [&](pid_t pid) {
        called = pid > 0;
        return false;
      });
  EXPECT_TRUE(called);
  EXPECT_FALSE(launched);
  // `launch` has reaped the child, so nothing can still be about to run.
  EXPECT_FALSE(fs::exists(marker));
}

TEST(Launch, LaunchRunsCommandAfterRecord) {
  TempDir dir;
  const fs::path marker = dir.path() / "marker";
  const Job job = make_job({"touch", marker.string()}, dir.path());
  const fs::path log = dir.path() / "job.log";
  const auto r = run_to_end(job, one_core(), log);
  ASSERT_TRUE(r);
  EXPECT_EQ(WEXITSTATUS(r->status), 0);
  EXPECT_TRUE(fs::exists(marker));
  struct stat st;
  ASSERT_EQ(stat(log.c_str(), &st), 0);
  EXPECT_EQ(st.st_mode & 0777, 0600u);
}

TEST(Launch, ParentCrashRunsNothing) {
  TempDir dir;
  const fs::path marker = dir.path() / "marker";
  const fs::path log = dir.path() / "job.log";
  const Job job = make_job({"touch", marker.string()}, dir.path());
  const Assignment a = one_core();
  int fds[2];
  ASSERT_EQ(pipe(fds), 0);

  // The helper dies inside the callback: the record is not written and the
  // byte is never sent. Only _exit in here.
  const pid_t helper = fork();
  ASSERT_GE(helper, 0);
  if (helper == 0) {
    close(fds[0]);
    std::ignore = launch(job, a, log, [&](pid_t pid) {
      if (write(fds[1], &pid, sizeof pid) != static_cast<ssize_t>(sizeof pid)) {
        _exit(2);
      }
      _exit(0);
      return true;
    });
    _exit(1);
  }
  close(fds[1]);
  const int status = Reaper(helper).wait();
  EXPECT_TRUE(WIFEXITED(status));
  EXPECT_EQ(WEXITSTATUS(status), 0);

  pid_t orphan = 0;
  ASSERT_EQ(read(fds[0], &orphan, sizeof orphan),
            static_cast<ssize_t>(sizeof orphan));
  close(fds[0]);
  // It sees end-of-file and leaves; once it has ended, nothing can run.
  EXPECT_TRUE(wait_until([&] { return has_ended(orphan); }));
  EXPECT_FALSE(fs::exists(marker));
}

TEST(Launch, MissingCommandExits127) {
  TempDir dir;
  const auto r =
      run_to_end(make_job({}, dir.path()), one_core(), dir.path() / "job.log");
  ASSERT_TRUE(r);
  expect_exit127(*r);
  EXPECT_TRUE(contains(r->log, "no command")) << r->log;
}

TEST(Launch, MissingCwdExits127) {
  TempDir dir;
  const fs::path cwd = dir.path() / "gone";
  const auto r =
      run_to_end(make_job({"true"}, cwd), one_core(), dir.path() / "job.log");
  ASSERT_TRUE(r);
  expect_exit127(*r);
  EXPECT_TRUE(contains(r->log, cwd.string())) << r->log;
}

TEST(Launch, MissingProgramExits127) {
  TempDir dir;
  const auto r = run_to_end(make_job({"no-such-program-xyz"}, dir.path()),
                            one_core(), dir.path() / "job.log");
  ASSERT_TRUE(r);
  expect_exit127(*r);
  EXPECT_TRUE(contains(r->log, "no-such-program-xyz")) << r->log;
}

TEST(Launch, CorePinFailureIsLoggedAfterTheHandshake) {
  TempDir dir;
  bool called = false;
  // The last possible core does not exist here, so the pin fails in the child.
  const auto launched =
      launch(make_job({"touch", (dir.path() / "marker").string()}, dir.path()),
             {7, {}, {CPU_SETSIZE - 1}}, dir.path() / "job.log", [&](pid_t) {
               called = true;
               return true;
             });
  ASSERT_TRUE(launched);
  EXPECT_TRUE(called);
  const int status = Reaper(launched->pid).wait();
  const std::string log = read_file(dir.path() / "job.log");
  EXPECT_TRUE(WIFEXITED(status));
  EXPECT_EQ(WEXITSTATUS(status), 127);
  EXPECT_EQ(lines(log), 1) << log;
  EXPECT_TRUE(log.starts_with("leslie: cannot pin to cores: ")) << log;
  EXPECT_FALSE(fs::exists(dir.path() / "marker"));
}

TEST(Launch, UnopenableLogExits127) {
  TempDir dir;
  const fs::path log = dir.path() / "missing" / "job.log";
  testing::internal::CaptureStderr();
  const auto r = run_to_end(make_job({"true"}, dir.path()), one_core(), log);
  const std::string err = testing::internal::GetCapturedStderr();
  ASSERT_TRUE(r);
  EXPECT_TRUE(WIFEXITED(r->status));
  EXPECT_EQ(WEXITSTATUS(r->status), 127);
  EXPECT_EQ(lines(err), 1) << err;
  EXPECT_TRUE(contains(err, log.string())) << err;
}

// Blocks SIGTERM and ignores four signals for as long as it lives.
class ScopedSignals {
public:
  ScopedSignals() {
    sigset_t block;
    sigemptyset(&block);
    sigaddset(&block, SIGTERM);
    pthread_sigmask(SIG_BLOCK, &block, &old_mask_);
    struct sigaction ign = {};
    ign.sa_handler = SIG_IGN;
    sigemptyset(&ign.sa_mask);
    for (size_t i = 0; i < ignored_signals.size(); ++i) {
      sigaction(ignored_signals[i], &ign, &old_actions_[i]);
    }
  }
  ~ScopedSignals() {
    for (size_t i = 0; i < ignored_signals.size(); ++i) {
      sigaction(ignored_signals[i], &old_actions_[i], nullptr);
    }
    pthread_sigmask(SIG_SETMASK, &old_mask_, nullptr);
  }
  ScopedSignals(const ScopedSignals&) = delete;
  ScopedSignals& operator=(const ScopedSignals&) = delete;

  static constexpr std::array<int, 4> ignored_signals = {SIGPIPE, SIGHUP,
                                                         SIGINT, SIGTERM};

private:
  sigset_t old_mask_;
  struct sigaction old_actions_[4];
};

TEST(Launch, LaunchResetsSignalState) {
  TempDir dir;
  const Job job = make_job({"grep", "-E", "SigBlk|SigIgn", "/proc/self/status"},
                           dir.path());
  std::optional<Launched> launched;
  {
    ScopedSignals signals;
    launched = launch(job, one_core(), dir.path() / "job.log",
                      [](pid_t) { return true; });
  }
  ASSERT_TRUE(launched);
  const int status = Reaper(launched->pid).wait();
  const std::string log = read_file(dir.path() / "job.log");
  EXPECT_EQ(WEXITSTATUS(status), 0) << log;
  EXPECT_EQ(mask(log, "SigBlk"), 0u) << log;
  const unsigned long long ignored = mask(log, "SigIgn");
  for (const int sig : ScopedSignals::ignored_signals) {
    EXPECT_EQ(ignored & (1ULL << (sig - 1)), 0u) << "signal " << sig << log;
  }
}

}  // namespace
}  // namespace leslie
