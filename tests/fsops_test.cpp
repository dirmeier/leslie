#include "fsops.hpp"

#include <fcntl.h>
#include <gtest/gtest.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <ctime>
#include <fstream>
#include <optional>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "testing.hpp"

namespace leslie {
namespace {

std::string read_text(const fs::path& path) {
  std::ifstream in(path);
  std::stringstream text;
  text << in.rdbuf();
  return text.str();
}

void write_text(const fs::path& path, const std::string& text) {
  std::ofstream(path) << text;
}

class Fsops : public testing::Test {
protected:
  Fsops() : tmp_(dir_.path() / "tmp") { fs::create_directory(tmp_); }

  TempDir dir_;  // Declared first: tmp_ is built from it.
  fs::path tmp_;
};

TEST_F(Fsops, CreateExclusiveRefusesSecondWriter) {
  const fs::path target = dir_.path() / "job";
  EXPECT_TRUE(create_exclusive(tmp_, target, "first"));
  EXPECT_FALSE(create_exclusive(tmp_, target, "second"));
  EXPECT_EQ(read_text(target), "first");
  struct stat st;
  ASSERT_EQ(stat(target.c_str(), &st), 0);
  EXPECT_EQ(st.st_mode & 07777, 0600u);
  EXPECT_TRUE(fs::is_empty(tmp_));
}

TEST_F(Fsops, ReplaceFileOverwrites) {
  const fs::path target = dir_.path() / "node";
  write_text(target, "old");
  EXPECT_TRUE(replace_file(tmp_, target, "new"));
  EXPECT_EQ(read_text(target), "new");
  struct stat st;
  ASSERT_EQ(stat(target.c_str(), &st), 0);
  EXPECT_EQ(st.st_mode & 07777, 0600u);
  EXPECT_TRUE(fs::is_empty(tmp_));
}

TEST_F(Fsops, WriteFailuresReturnFalseAndLeaveNoTempFile) {
  const fs::path no_dir = dir_.path() / "missing";
  const fs::path target = dir_.path() / "job";
  const fs::path orphan = no_dir / "job";  // Its folder does not exist.
  EXPECT_NO_THROW({
    EXPECT_FALSE(create_exclusive(no_dir, target, "x"));
    EXPECT_FALSE(replace_file(no_dir, target, "x"));
    EXPECT_FALSE(create_exclusive(tmp_, orphan, "x"));
    EXPECT_FALSE(replace_file(tmp_, orphan, "x"));
  });
  EXPECT_FALSE(fs::exists(target));
  EXPECT_TRUE(fs::is_empty(tmp_));
}

TEST_F(Fsops, RenameOrVerifyAcceptsLostReply) {
  const fs::path from = dir_.path() / "from";
  const fs::path to = dir_.path() / "to";

  write_text(to, "expected");  // The rename worked but its reply was lost.
  EXPECT_TRUE(rename_or_verify(from, to, "expected"));

  EXPECT_FALSE(rename_or_verify(from, to, "something else"));

  fs::remove(to);
  EXPECT_FALSE(rename_or_verify(from, to, "expected"));

  write_text(from, "new text");
  EXPECT_TRUE(rename_or_verify(from, to, "new text"));
  EXPECT_EQ(read_text(to), "new text");
  EXPECT_FALSE(fs::exists(from));
}

TEST_F(Fsops, ClaimRaceHasOneWinner) {
  constexpr int child_count = 8;
  const fs::path src = dir_.path() / "src";
  write_text(src, "job");
  // Built before the forks, so the children do no allocation before Claim.
  std::vector<fs::path> dsts;
  for (int n = 0; n < child_count; ++n) {
    dsts.push_back(dir_.path() / ("dst_" + std::to_string(n)));
  }

  int gate[2];  // The children block on this pipe until the parent closes it.
  ASSERT_EQ(pipe(gate), 0);
  std::vector<pid_t> pids;
  for (int n = 0; n < child_count; ++n) {
    const pid_t pid = fork();
    if (pid == 0) {
      // Only _exit here: no gtest or atexit code may run in a child.
      close(gate[1]);
      char byte;
      if (read(gate[0], &byte, 1) != 0) _exit(2);  // Expect end-of-file.
      _exit(claim(src, dsts[n]) == ClaimResult::won ? 0 : 1);
    }
    if (pid > 0) {
      pids.push_back(pid);
    } else {
      ADD_FAILURE() << "fork failed";
    }
  }
  close(gate[0]);
  close(gate[1]);

  int winners = 0;
  for (const pid_t pid : pids) {
    int status = 0;
    EXPECT_EQ(waitpid(pid, &status, 0), pid);
    ASSERT_TRUE(WIFEXITED(status));
    EXPECT_LE(WEXITSTATUS(status), 1);
    if (WEXITSTATUS(status) == 0) ++winners;
  }
  EXPECT_EQ(winners, 1);
  EXPECT_FALSE(fs::exists(src));
  int created = 0;
  for (const auto& entry : fs::directory_iterator(dir_.path())) {
    if (entry.path().filename().string().rfind("dst_", 0) == 0) ++created;
  }
  EXPECT_EQ(created, 1);
}

TEST_F(Fsops, ClaimOfMissingFileLoses) {
  EXPECT_EQ(claim(dir_.path() / "src", dir_.path() / "dst"), ClaimResult::lost);
}

TEST_F(Fsops, ClaimAcceptsLostReply) {
  const fs::path dst = dir_.path() / "dst";
  write_text(dst, "job");  // The rename worked but its reply was lost.
  EXPECT_EQ(claim(dir_.path() / "src", dst), ClaimResult::won);
}

TEST_F(Fsops, FsNowIsCloseToClock) {
  EXPECT_LE(std::abs(fs_now(tmp_) - std::time(nullptr)), 2);
  EXPECT_TRUE(list_names(tmp_).empty());
}

TEST_F(Fsops, FsClockProbesOnceAndMovesForward) {
  FsClock clock(tmp_);
  const int64_t first = clock.now();
  EXPECT_LE(std::abs(first - std::time(nullptr)), 2);
  EXPECT_TRUE(list_names(tmp_).empty());
  std::this_thread::sleep_for(std::chrono::milliseconds(1100));
  const int64_t later = clock.now() - first;
  EXPECT_GE(later, 1);
  EXPECT_LE(later, 2);
  EXPECT_TRUE(list_names(tmp_).empty());
}

TEST_F(Fsops, ListNamesGivesNamesAndNothingForAMissingFolder) {
  write_text(dir_.path() / "a", "x");
  write_text(dir_.path() / "b", "x");
  std::vector<std::string> names = list_names(dir_.path());
  std::ranges::sort(names);
  EXPECT_EQ(names, (std::vector<std::string>{"a", "b", "tmp"}));
  EXPECT_TRUE(list_names(dir_.path() / "missing").empty());
}

TEST_F(Fsops, RemoveStaleTempFilesDeletesOnlyOldTempFiles) {
  const auto make = [&](const std::string& name, int64_t age) {
    const fs::path file = tmp_ / name;
    write_text(file, "x");
    const int64_t when = std::time(nullptr) - age;
    const timespec times[2] = {{when, 0}, {when, 0}};
    ASSERT_EQ(utimensat(AT_FDCWD, file.c_str(), times, 0), 0);
  };
  make(".tmp-1-0", 2 * 86400);
  make(".tmp-1-1", 60);
  make("other", 2 * 86400);
  remove_stale_temp_files(tmp_, 86400);
  EXPECT_FALSE(fs::exists(tmp_ / ".tmp-1-0"));
  EXPECT_TRUE(fs::exists(tmp_ / ".tmp-1-1"));
  EXPECT_TRUE(fs::exists(tmp_ / "other"));
}

TEST_F(Fsops, MtimeAfterOpenOfMissingFile) {
  EXPECT_EQ(mtime_after_open(dir_.path() / "missing"), std::nullopt);
}

TEST_F(Fsops, MtimeAfterOpenReadsMtime) {
  const fs::path file = dir_.path() / "node";
  write_text(file, "x");
  const timespec times[2] = {{1700000000, 0}, {1700000000, 0}};
  ASSERT_EQ(utimensat(AT_FDCWD, file.c_str(), times, 0), 0);
  EXPECT_EQ(mtime_after_open(file), std::optional<int64_t>(1700000000));
}

}  // namespace
}  // namespace leslie
