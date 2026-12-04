#include "hostlock.hpp"

#include <fcntl.h>
#include <gtest/gtest.h>
#include <signal.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <optional>
#include <sstream>
#include <string>
#include <utility>

#include "testing.hpp"

namespace leslie {
namespace {

// Reaps a forked child on scope exit (SIGKILL first if it still runs), so that
// no test, not even a failing one, leaves a zombie or a stray process.
class ChildGuard {
public:
  explicit ChildGuard(pid_t pid) : pid_(pid) {}
  ~ChildGuard() { kill(); }
  ChildGuard(const ChildGuard&) = delete;
  ChildGuard& operator=(const ChildGuard&) = delete;

  // True while the child has not exited.
  bool running() {
    if (pid_ < 0) return false;
    int status = 0;
    if (waitpid(pid_, &status, WNOHANG) == 0) return true;
    pid_ = -1;  // Reaped.
    return false;
  }

  // Blocks until the child exits, reaps it and returns its wait status.
  int wait() {
    int status = 0;
    if (pid_ > 0) {
      while (waitpid(pid_, &status, 0) < 0 && errno == EINTR) {
      }
      pid_ = -1;
    }
    return status;
  }

  void kill() {
    if (pid_ > 0) {
      ::kill(pid_, SIGKILL);
      wait();
    }
  }

private:
  pid_t pid_;
};

std::string unique_name(const std::string& tag) {
  return "leslie-test-" + std::to_string(getpid()) + "-" + tag;
}

std::string read_file(const std::string& path) {
  std::ifstream in(path);
  std::ostringstream out;
  out << in.rdbuf();
  return out.str();
}

// The daemon side of the `detach` test. It uses only system calls: it runs in a
// forked child of the test process. The info file appears only when complete
// (temp name, then rename).
[[noreturn]] void run_daemon(const char* info_tmp, const char* info) {
  static const char daemon_message[] = "daemon ok\n";
  if (write(1, daemon_message, sizeof(daemon_message) - 1) < 0) _exit(1);
  char target[256] = {};
  if (readlink("/proc/self/fd/0", target, sizeof(target) - 1) < 0) _exit(1);
  char text[512];
  const int len =
      snprintf(text, sizeof(text), "%d\n%d\n%s\n", static_cast<int>(getpid()),
               static_cast<int>(getsid(0)), target);
  const int fd = open(info_tmp, O_WRONLY | O_CREAT | O_TRUNC, 0600);
  if (fd < 0 || len < 0 || write(fd, text, len) != len || close(fd) != 0 ||
      rename(info_tmp, info) != 0) {
    _exit(1);
  }
  _exit(0);
}

TEST(HostLock, SecondAcquireFails) {
  const std::string name = unique_name("second");
  auto first = HostLock::acquire(name);
  ASSERT_TRUE(first.has_value());
  EXPECT_FALSE(HostLock::acquire(name).has_value());
  first.reset();
  EXPECT_TRUE(HostLock::acquire(name).has_value());
}

TEST(HostLock, LockNotInheritedByExec) {
  const std::string name = unique_name("exec");
  auto lock = HostLock::acquire(name);
  ASSERT_TRUE(lock.has_value());
  const pid_t pid = fork();
  if (pid == 0) {
    execlp("sleep", "sleep", "30", nullptr);
    _exit(127);
  }
  ASSERT_GE(pid, 0);
  ChildGuard child(pid);
  lock.reset();
  // Without SOCK_CLOEXEC the sleeping child would keep the name for 30 s.
  std::optional<HostLock> again;
  EXPECT_TRUE(wait_until(
      [&] {
        again = HostLock::acquire(name);
        return again.has_value();
      },
      2));
  EXPECT_TRUE(child.running());
  child.kill();
}

TEST(HostLock, LockSurvivesFork) {
  const std::string name = unique_name("fork");
  auto lock = HostLock::acquire(name);
  ASSERT_TRUE(lock.has_value());
  int fds[2];
  ASSERT_EQ(pipe(fds), 0);
  const pid_t pid = fork();
  if (pid == 0) {
    close(fds[1]);
    char byte;
    if (read(fds[0], &byte, 1) < 0) _exit(1);
    _exit(0);
  }
  ASSERT_GE(pid, 0);
  ChildGuard child(pid);
  close(fds[0]);
  lock.reset();
  EXPECT_FALSE(HostLock::acquire(name).has_value());  // The child holds it.
  close(fds[1]);  // The child reads EOF and ends.
  const int status = child.wait();
  EXPECT_TRUE(WIFEXITED(status) && WEXITSTATUS(status) == 0);
  EXPECT_TRUE(HostLock::acquire(name).has_value());
}

TEST(HostLock, AcquireRejectsLongName) {
  EXPECT_FALSE(HostLock::acquire(std::string(200, 'a')).has_value());
  // 107 bytes is the longest name that fits sun_path after its leading NUL.
  std::string longest = unique_name("long");
  longest.resize(107, 'x');
  EXPECT_TRUE(HostLock::acquire(longest).has_value());
  longest.push_back('x');
  EXPECT_FALSE(HostLock::acquire(longest).has_value());
}

TEST(HostLock, HostLockMoves) {
  const std::string name = unique_name("move");
  auto first = HostLock::acquire(name);
  ASSERT_TRUE(first.has_value());
  std::optional<HostLock> second(std::move(*first));
  first.reset();  // Destroys the moved-from lock: the name stays taken.
  EXPECT_FALSE(HostLock::acquire(name).has_value());
  second.reset();
  EXPECT_TRUE(HostLock::acquire(name).has_value());

  const std::string name_a = unique_name("move-a");
  const std::string name_b = unique_name("move-b");
  auto a = HostLock::acquire(name_a);
  auto b = HostLock::acquire(name_b);
  ASSERT_TRUE(a.has_value());
  ASSERT_TRUE(b.has_value());
  *a = std::move(*b);
  EXPECT_TRUE(HostLock::acquire(name_a).has_value());  // Released by `=`.
  EXPECT_FALSE(HostLock::acquire(name_b).has_value());
  b.reset();
  EXPECT_FALSE(HostLock::acquire(name_b).has_value());
  a.reset();
  EXPECT_TRUE(HostLock::acquire(name_b).has_value());
}

TEST(HostLock, HostLockNameUsesSuffix) {
  ScopedEnv restore("LESLIE_LOCK_SUFFIX");
  const std::string base = "leslie-" + std::to_string(getuid());
  unsetenv("LESLIE_LOCK_SUFFIX");
  EXPECT_EQ(host_lock_name(), base);
  setenv("LESLIE_LOCK_SUFFIX", "x", 1);
  EXPECT_EQ(host_lock_name(), base + "-x");
  setenv("LESLIE_LOCK_SUFFIX", "", 1);
  EXPECT_EQ(host_lock_name(), base);
}

TEST(HostLock, DetachRunsDaemonInNewSession) {
  TempDir dir;
  const std::string log = (dir.path() / "worker.log").string();
  const std::string info = (dir.path() / "info").string();
  const std::string info_tmp = info + ".tmp";
  const pid_t test_sid = getsid(0);
  const pid_t pid = fork();
  if (pid == 0) {  // The helper: system calls only, no gtest macros.
    if (!detach(log)) _exit(0);
    run_daemon(info_tmp.c_str(), info.c_str());
  }
  ASSERT_GE(pid, 0);
  ChildGuard helper(pid);
  const int status = helper.wait();
  const bool appeared = wait_until([&] { return fs::exists(info); });
  EXPECT_TRUE(WIFEXITED(status) && WEXITSTATUS(status) == 0);
  ASSERT_TRUE(appeared);

  std::istringstream in(read_file(info));
  pid_t daemon_pid = 0;
  pid_t daemon_sid = 0;
  std::string target;
  in >> daemon_pid >> daemon_sid >> target;
  EXPECT_GT(daemon_pid, 0);
  EXPECT_NE(daemon_pid, pid);
  EXPECT_NE(daemon_sid, test_sid);    // A new session ...
  EXPECT_NE(daemon_sid, daemon_pid);  // ... in which it is not the leader.
  EXPECT_EQ(target, "/dev/null");
  EXPECT_EQ(read_file(log), "daemon ok\n");
  struct stat st;
  ASSERT_EQ(stat(log.c_str(), &st), 0);
  EXPECT_EQ(st.st_mode & 07777, mode_t{0600});
}

TEST(HostLock, DetachFailsWhenLogCannotBeOpened) {
  TempDir dir;
  const std::string log = (dir.path() / "missing" / "worker.log").string();
  const std::string err = (dir.path() / "stderr").string();
  const pid_t pid = fork();
  if (pid == 0) {  // The helper: system calls only, no gtest macros.
    const int fd = open(err.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
    if (fd < 0 || dup2(fd, 2) < 0) _exit(2);
    _exit(detach(log) ? 3 : 4);
  }
  ASSERT_GE(pid, 0);
  ChildGuard helper(pid);
  const int status = helper.wait();
  ASSERT_TRUE(WIFEXITED(status));
  EXPECT_EQ(WEXITSTATUS(status), 1);
  EXPECT_NE(read_file(err).find("cannot open worker log"), std::string::npos);
}

}  // namespace
}  // namespace leslie
