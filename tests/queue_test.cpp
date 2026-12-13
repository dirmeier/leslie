#include "queue.hpp"

#include <gtest/gtest.h>
#include <sys/wait.h>
#include <unistd.h>

#include <array>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include "fsops.hpp"
#include "job.hpp"
#include "testing.hpp"

namespace leslie {
namespace {

void touch(const fs::path& path) { std::ofstream(path) << ""; }

class Queue : public testing::Test {
protected:
  Queue() { paths_.home = dir_.path() / "home"; }

  TempDir dir_;
  Paths paths_;
};

TEST_F(Queue, PathsUseTheDocumentedNames) {
  const fs::path home = paths_.home;
  EXPECT_EQ(paths_.pending(), home / "pending");
  EXPECT_EQ(paths_.running(), home / "running");
  EXPECT_EQ(paths_.done(), home / "done");
  EXPECT_EQ(paths_.nodes(), home / "nodes");
  EXPECT_EQ(paths_.logs(), home / "logs");
  EXPECT_EQ(paths_.tmp(), home / "tmp");
  EXPECT_EQ(paths_.ids(), home / "ids");
  EXPECT_EQ(paths_.hosts(), home / "hosts");
  EXPECT_EQ(paths_.drain(), home / "DRAIN");
  EXPECT_EQ(paths_.pending_file(5), home / "pending" / "5.job");
  EXPECT_EQ(paths_.running_file(5, "n1.edu"),
            home / "running" / "5.n1.edu.job");
  EXPECT_EQ(paths_.cancel_marker(5), home / "running" / "5.cancel");
  EXPECT_EQ(paths_.done_file(5), home / "done" / "5.job");
  EXPECT_EQ(paths_.log_file(5), home / "logs" / "5.log");
  EXPECT_EQ(paths_.node_file("n1"), home / "nodes" / "n1");
  EXPECT_EQ(paths_.worker_log("n1"), home / "logs" / "worker-n1.log");
}

TEST_F(Queue, PathsFromEnvUsesLeslieHome) {
  ScopedEnv restore_leslie("LESLIE_HOME");
  ScopedEnv restore_home("HOME");
  setenv("LESLIE_HOME", "/data/leslie", 1);
  setenv("HOME", "/home/me", 1);
  EXPECT_EQ(paths_from_env().home, fs::path("/data/leslie"));

  unsetenv("LESLIE_HOME");
  EXPECT_EQ(paths_from_env().home, fs::path("/home/me/.leslie"));

  unsetenv("HOME");
  EXPECT_THROW(paths_from_env(), std::runtime_error);
}

TEST_F(Queue, PathsFromEnvTreatsEmptyAsUnset) {
  ScopedEnv restore_leslie("LESLIE_HOME");
  ScopedEnv restore_home("HOME");
  setenv("LESLIE_HOME", "", 1);
  setenv("HOME", "/home/me", 1);
  EXPECT_EQ(paths_from_env().home, fs::path("/home/me/.leslie"));

  setenv("HOME", "", 1);
  EXPECT_THROW(paths_from_env(), std::runtime_error);
}

TEST_F(Queue, InitDirsCreatesFolders) {
  init_dirs(paths_);
  for (const fs::path& dir :
       {paths_.pending(), paths_.running(), paths_.done(), paths_.nodes(),
        paths_.logs(), paths_.tmp(), paths_.ids()}) {
    EXPECT_TRUE(fs::is_directory(dir)) << dir;
  }
  touch(paths_.pending_file(1));
  EXPECT_NO_THROW(init_dirs(paths_));
  EXPECT_TRUE(fs::exists(paths_.pending_file(1)));
}

TEST_F(Queue, FindRunningNamesTheHostOfTheFile) {
  init_dirs(paths_);
  touch(paths_.running_file(4, "gpu.example.org"));
  const auto found = find_running(paths_, 4);
  ASSERT_TRUE(found.has_value());
  EXPECT_EQ(found->host, "gpu.example.org");
  EXPECT_FALSE(find_running(paths_, 5).has_value());
}

TEST_F(Queue, InitDirsThrowsWhenHomeIsAFile) {
  touch(paths_.home);
  EXPECT_THROW(init_dirs(paths_), std::runtime_error);
}

TEST_F(Queue, ParseRunningNameHandlesDottedHosts) {
  const auto dotted = parse_running_name("41.node01.cluster.edu.job");
  ASSERT_TRUE(dotted.has_value());
  EXPECT_EQ(dotted->id, 41);
  EXPECT_EQ(dotted->host, "node01.cluster.edu");

  const auto plain = parse_running_name("7.n1.job");
  ASSERT_TRUE(plain.has_value());
  EXPECT_EQ(plain->id, 7);
  EXPECT_EQ(plain->host, "n1");

  EXPECT_FALSE(parse_running_name("7.job"));
  EXPECT_FALSE(parse_running_name("x.n1.job"));
  EXPECT_FALSE(parse_running_name("7.n1.cancel"));
}

TEST_F(Queue, ParseRunningNameRejectsMalformedNames) {
  EXPECT_FALSE(parse_running_name(""));
  EXPECT_FALSE(parse_running_name("7"));
  EXPECT_FALSE(parse_running_name("7.n1"));
  EXPECT_FALSE(parse_running_name("7.n1.jobx"));
  EXPECT_FALSE(parse_running_name("7.n1.job.bak"));
  EXPECT_FALSE(parse_running_name("7..job"));   // Empty host.
  EXPECT_FALSE(parse_running_name(".n1.job"));  // No id.
  EXPECT_FALSE(parse_running_name("0.n1.job"));
  EXPECT_FALSE(parse_running_name("007.n1.job"));  // Not canonical.
  EXPECT_FALSE(parse_running_name("-7.n1.job"));
  EXPECT_FALSE(parse_running_name("+7.n1.job"));
  EXPECT_FALSE(parse_running_name(" 7.n1.job"));
  EXPECT_FALSE(parse_running_name("7 .n1.job"));
  EXPECT_FALSE(parse_running_name("7x.n1.job"));
  EXPECT_FALSE(parse_running_name("9223372036854775808.n1.job"));  // Too big.
  EXPECT_FALSE(parse_running_name("../7.n1.job"));
  EXPECT_FALSE(parse_running_name("7.a/b.job"));
  const auto biggest = parse_running_name("9223372036854775807.n1.job");
  ASSERT_TRUE(biggest.has_value());
  EXPECT_EQ(biggest->id, INT64_MAX);
}

TEST_F(Queue, ReadPendingJobReadsOnlyTheFileOfThatJob) {
  init_dirs(paths_);
  Job job;
  job.id = 4;
  job.cwd = "/work";
  job.args = {"true"};
  ASSERT_TRUE(
      replace_file(paths_.tmp(), paths_.pending_file(4), serialize_job(job)));
  EXPECT_TRUE(pending_exists(paths_, 4));
  const auto read = read_pending_job(paths_, 4);
  ASSERT_TRUE(read.has_value());
  EXPECT_EQ(read->id, 4);
  EXPECT_FALSE(pending_exists(paths_, 5));
  EXPECT_FALSE(read_pending_job(paths_, 5).has_value());
}

TEST_F(Queue, ListPendingIdsIsNumeric) {
  init_dirs(paths_);
  for (int64_t id : {9, 10, 100, 2}) touch(paths_.pending_file(id));
  EXPECT_EQ(list_pending_ids(paths_), (std::vector<int64_t>{2, 9, 10, 100}));
}

TEST_F(Queue, ListPendingIdsIgnoresOtherNames) {
  init_dirs(paths_);
  touch(paths_.pending_file(3));
  for (const char* name :
       {"0.job", "007.job", "-4.job", "x.job", ".job", "5.job.bak", "5.n1.job",
        "5.cancel", "5", ".tmp-1-2", "99999999999999999999.job"}) {
    touch(paths_.pending() / name);
  }
  fs::create_directory(paths_.pending() / "sub");
  EXPECT_EQ(list_pending_ids(paths_), std::vector<int64_t>{3});
}

TEST_F(Queue, ListPendingIdsWithoutFolderIsEmpty) {
  EXPECT_TRUE(list_pending_ids(paths_).empty());
}

TEST_F(Queue, ListCancelIdsReadsOnlyMarkers) {
  init_dirs(paths_);
  for (const char* name : {"5.cancel", "7.cancel", "5.n01.job", "007.cancel",
                           "x.cancel", ".cancel"}) {
    touch(paths_.running() / name);
  }
  EXPECT_EQ(list_cancel_ids(paths_), (std::vector<int64_t>{5, 7}));
}

TEST_F(Queue, AllocateIdStartsAtOneAndCountsUp) {
  init_dirs(paths_);
  EXPECT_EQ(allocate_id(paths_), 1);
  EXPECT_EQ(allocate_id(paths_), 2);
  EXPECT_TRUE(fs::exists(paths_.ids() / "1"));
  EXPECT_TRUE(fs::exists(paths_.ids() / "2"));
  EXPECT_TRUE(fs::is_empty(paths_.tmp()));
}

TEST_F(Queue, AllocateIdContinuesAfterLargestAndIgnoresOtherNames) {
  init_dirs(paths_);
  for (const char* name : {"3", "12", "junk", "0", "-5", "4x", "007", "0099"}) {
    touch(paths_.ids() / name);
  }
  EXPECT_EQ(allocate_id(paths_), 13);
}

// ids/ keeps only the newest 1000 ID files, and IDs keep counting up.
TEST_F(Queue, AllocateIdDeletesOldIdFiles) {
  init_dirs(paths_);
  for (int id = 1; id <= 1500; ++id) touch(paths_.ids() / std::to_string(id));
  EXPECT_EQ(latest_id(paths_), 1500);
  EXPECT_EQ(allocate_id(paths_), 1501);
  EXPECT_FALSE(fs::exists(paths_.ids() / "501"));
  EXPECT_TRUE(fs::exists(paths_.ids() / "502"));
  EXPECT_EQ(std::distance(fs::directory_iterator(paths_.ids()),
                          fs::directory_iterator()),
            1000);
  EXPECT_EQ(allocate_id(paths_), 1502);
  EXPECT_EQ(latest_id(paths_), 1502);
}

TEST_F(Queue, LatestIdOfAnEmptyQueueIsZero) {
  init_dirs(paths_);
  EXPECT_EQ(latest_id(paths_), 0);
}

TEST_F(Queue, AllocateIdThrowsWithoutIdsFolder) {
  EXPECT_THROW(std::ignore = allocate_id(paths_), std::runtime_error);
}

// Eight processes allocate 20 IDs each at the same time. Every ID must be
// different, whatever the interleaving.
TEST_F(Queue, AllocateIdIsUniqueAcrossProcesses) {
  constexpr int child_count = 8;
  constexpr int per_child = 20;
  init_dirs(paths_);
  int results[2];  // Children write their IDs; the parent reads them.
  int barrier[2];  // Children block on it until the parent closes it.
  ASSERT_EQ(pipe(results), 0);
  ASSERT_EQ(pipe(barrier), 0);

  std::vector<pid_t> children;
  for (int i = 0; i < child_count; ++i) {
    const pid_t pid = fork();
    ASSERT_GE(pid, 0);
    if (pid == 0) {
      // Child: only _exit() from here on; exit() would run the test
      // runner's atexit handlers and static destructors.
      close(results[0]);
      close(barrier[1]);
      char byte;
      if (read(barrier[0], &byte, 1) < 0) _exit(4);  // Returns 0 at EOF.
      std::array<int64_t, per_child> ids;
      try {
        for (int64_t& id : ids) id = allocate_id(paths_);
      } catch (...) {
        _exit(2);
      }
      // 160 bytes are below PIPE_BUF: one write, never split.
      _exit(write(results[1], ids.data(), sizeof ids) == sizeof ids ? 0 : 3);
    }
    children.push_back(pid);
  }
  close(results[1]);  // The parent's copy must go, or the read never ends.
  close(barrier[0]);
  close(barrier[1]);  // Start: every child unblocks.

  std::vector<int64_t> ids(child_count * per_child + 1);
  size_t got = 0;
  for (;;) {
    char* const out = reinterpret_cast<char*>(ids.data()) + got;
    const ssize_t n = read(results[0], out, ids.size() * sizeof(int64_t) - got);
    if (n < 0 && errno == EINTR) continue;
    if (n <= 0) break;
    got += static_cast<size_t>(n);
  }
  close(results[0]);

  for (const pid_t pid : children) {
    int status = 0;
    ASSERT_EQ(waitpid(pid, &status, 0), pid);
    EXPECT_TRUE(WIFEXITED(status) && WEXITSTATUS(status) == 0)
        << "child " << pid << " status " << status;
  }
  ASSERT_EQ(got, (ids.size() - 1) * sizeof(int64_t));
  ids.pop_back();
  const std::set<int64_t> distinct(ids.begin(), ids.end());
  EXPECT_EQ(distinct.size(), ids.size());
  EXPECT_GT(*distinct.begin(), 0);
}

}  // namespace
}  // namespace leslie
