#pragma once

#include <fcntl.h>
#include <signal.h>
#include <stdlib.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cerrno>
#include <chrono>
#include <filesystem>
#include <functional>
#include <optional>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

namespace leslie {

namespace fs = std::filesystem;

// A unique folder that is removed, with everything in it, on destruction.
class TempDir {
public:
  TempDir() {
    std::string name =
        (fs::temp_directory_path() / "leslie-test-XXXXXX").string();
    if (mkdtemp(name.data()) == nullptr) {
      throw std::runtime_error("mkdtemp failed for " + name);
    }
    path_ = name;
  }
  ~TempDir() {
    std::error_code ec;
    fs::remove_all(path_, ec);
  }
  TempDir(const TempDir&) = delete;
  TempDir& operator=(const TempDir&) = delete;

  const fs::path& path() const { return path_; }

private:
  fs::path path_;
};

// Restores an environment variable when the test ends.
class ScopedEnv {
public:
  explicit ScopedEnv(const char* name) : name_(name) {
    if (const char* old = std::getenv(name)) old_ = old;
  }
  ~ScopedEnv() {
    if (old_) {
      setenv(name_, old_->c_str(), 1);
    } else {
      unsetenv(name_);
    }
  }
  ScopedEnv(const ScopedEnv&) = delete;
  ScopedEnv& operator=(const ScopedEnv&) = delete;

private:
  const char* name_;
  std::optional<std::string> old_;
};

// A pid that no process has: a child that was reaped.
inline pid_t dead_pid() {
  const pid_t pid = fork();
  if (pid == 0) _exit(0);
  waitpid(pid, nullptr, 0);
  return pid;
}

// Polls `done` every 20 ms until it is true or `seconds` have passed.
inline bool wait_until(std::function<bool()> done, int seconds = 10) {
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(seconds);
  while (!done()) {
    if (std::chrono::steady_clock::now() >= deadline) return false;
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
  }
  return true;
}

// Points fd 2 at /dev/full while it lives: every write to stderr fails with
// ENOSPC, as on a full disk.
class StderrOnFullDisk {
public:
  StderrOnFullDisk() : saved_(dup(STDERR_FILENO)) {
    const int full = ::open("/dev/full", O_WRONLY);
    dup2(full, STDERR_FILENO);
    ::close(full);
  }
  ~StderrOnFullDisk() {
    dup2(saved_, STDERR_FILENO);
    ::close(saved_);
  }
  StderrOnFullDisk(const StderrOnFullDisk&) = delete;
  StderrOnFullDisk& operator=(const StderrOnFullDisk&) = delete;

private:
  int saved_;
};

// A helper process in a group of its own: a bare fork, then setsid and execvp
// in the child. The destructor kills and reaps it, also after a failed
// assertion. The tag of `env LESLIE_JOB_ID=<id> sleep 5` shows only once env
// has exec'd sleep, so a test waits for it before it asserts.
class HelperGroup {
public:
  explicit HelperGroup(std::vector<std::string> argv) {
    std::vector<char*> args;
    for (std::string& arg : argv) args.push_back(arg.data());
    args.push_back(nullptr);
    pid_ = fork();
    if (pid_ < 0) throw std::runtime_error("fork failed");
    if (pid_ == 0) {
      setsid();
      execvp(args[0], args.data());
      _exit(127);
    }
    // The child calls setsid a moment after the fork. The destructor does not
    // run when a constructor throws, so the child is ended here.
    if (!wait_until([this] { return getpgid(pid_) == pid_; })) {
      kill();
      reap();
      throw std::runtime_error("helper did not become a group leader");
    }
  }
  ~HelperGroup() {
    kill();
    reap();
  }
  HelperGroup(const HelperGroup&) = delete;
  HelperGroup& operator=(const HelperGroup&) = delete;

  pid_t pid() const { return pid_; }

  void kill() {
    if (reaped_) return;
    ::kill(-pid_, SIGKILL);  // pid_ > 1: it is a child of this process.
    ::kill(pid_, SIGKILL);
  }

  // Waits for the process to end and collects it; a zombie is gone after this.
  void reap() {
    if (reaped_) return;
    while (waitpid(pid_, nullptr, 0) < 0 && errno == EINTR) {
    }
    reaped_ = true;
  }

private:
  pid_t pid_;
  bool reaped_ = false;
};

}  // namespace leslie
