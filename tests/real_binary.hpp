#pragma once

#include <fcntl.h>
#include <gtest/gtest.h>
#include <signal.h>
#include <stdlib.h>
#include <sys/wait.h>
#include <unistd.h>

#include <fstream>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>

#include "fsops.hpp"
#include "node.hpp"
#include "queue.hpp"
#include "testing.hpp"

namespace leslie {

// What a run of the real binary printed, and its exit status.
struct BinaryOutput {
  int code;
  std::string out;
  std::string err;
};

// Tests that start the real `leslie` (`LESLIE_BIN`, set by `meson test`) on a
// private queue, with a lock of their own so a real worker on the same machine
// does not clash. The queue folder is not created: the binary creates it.
// TearDown drains the worker and kills it if it does not leave.
class RealBinary : public testing::Test {
protected:
  void SetUp() override {
    if (const char* bin = std::getenv("LESLIE_BIN")) bin_ = bin;
    if (bin_.empty()) GTEST_SKIP() << "LESLIE_BIN is not set";
    paths_.home = fs::absolute(dir_.path() / "home");
    setenv("LESLIE_HOME", paths_.home.c_str(), 1);
    const std::string suffix = "real-" + std::to_string(getpid());
    setenv("LESLIE_LOCK_SUFFIX", suffix.c_str(), 1);
  }

  void TearDown() override {
    if (bin_.empty() || !path_exists(paths_.nodes())) return;
    std::ignore = replace_file(paths_.tmp(), paths_.drain(), "");
    const auto gone = [&] { return read_nodes(paths_).empty(); };
    if (wait_until(gone, 15)) return;
    for (const NodeStatus& node : read_nodes(paths_)) {
      kill(node.info.pid, SIGKILL);
    }
  }

  // Runs `leslie args` and waits for it. With `ignore_sigchld`, the child
  // starts with SIGCHLD ignored, as under some job launchers and shells.
  BinaryOutput leslie(const std::vector<std::string>& args,
                      bool ignore_sigchld = false) {
    const fs::path out = dir_.path() / "stdout";
    const fs::path err = dir_.path() / "stderr";
    std::vector<std::string> owned = {bin_.string()};
    owned.insert(owned.end(), args.begin(), args.end());
    std::vector<char*> argv;
    for (std::string& arg : owned) argv.push_back(arg.data());
    argv.push_back(nullptr);
    const pid_t pid = fork();
    if (pid == 0) {
      const int o = ::open(out.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
      const int e = ::open(err.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
      if (o >= 0 && e >= 0 && dup2(o, STDOUT_FILENO) >= 0 &&
          dup2(e, STDERR_FILENO) >= 0 &&
          (!ignore_sigchld || signal(SIGCHLD, SIG_IGN) != SIG_ERR)) {
        execv(argv[0], argv.data());
      }
      _exit(127);
    }
    int status = 0;
    EXPECT_EQ(waitpid(pid, &status, 0), pid);
    return {WIFEXITED(status) ? WEXITSTATUS(status) : -1, read_all(out),
            read_all(err)};
  }

  static std::string read_all(const fs::path& path) {
    std::ifstream in(path);
    std::ostringstream text;
    text << in.rdbuf();
    return text.str();
  }

  TempDir dir_;
  Paths paths_;
  fs::path bin_;
  ScopedEnv home_env_{"LESLIE_HOME"};
  ScopedEnv lock_env_{"LESLIE_LOCK_SUFFIX"};
};

}  // namespace leslie
