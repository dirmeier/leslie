// End to end: the real binary with one real worker on this machine.

#include <gtest/gtest.h>
#include <signal.h>

#include <optional>
#include <string>

#include "fsops.hpp"
#include "hostlock.hpp"
#include "job.hpp"
#include "node.hpp"
#include "queue.hpp"
#include "real_binary.hpp"
#include "testing.hpp"

namespace leslie {
namespace {

class E2e : public RealBinary {
protected:
  void up() {
    const BinaryOutput out = leslie({"up"});
    ASSERT_EQ(out.code, 0) << out.err;
    ASSERT_EQ(out.out, local_host_name() + ": started\n");
    ASSERT_TRUE(wait_until([&] { return !read_nodes(paths_).empty(); }));
  }

  // The finished job `id`, once the worker has moved it to `done/`.
  std::optional<Job> done_job(int64_t id) {
    const auto done = [&] { return path_exists(paths_.done_file(id)); };
    if (!wait_until(done, 20)) return std::nullopt;
    return parse_job(read_all(paths_.done_file(id)));
  }

  // Waits until job `id` succeeded: it has a log, and its file is in no folder.
  bool succeeded(int64_t id) {
    const auto gone = [&] {
      return path_exists(paths_.log_file(id)) &&
             !path_exists(paths_.pending_file(id)) &&
             !find_running(paths_, id) && !path_exists(paths_.done_file(id));
    };
    return wait_until(gone, 20);
  }
};

TEST_F(E2e, AWrongCommandLineExitsWithTwoAndCreatesNoQueue) {
  const BinaryOutput out = leslie({"bogus"});
  EXPECT_EQ(out.code, 2);
  EXPECT_TRUE(out.err.starts_with("usage: leslie")) << out.err;
  EXPECT_FALSE(path_exists(paths_.home));
}

TEST_F(E2e, VersionPrintsTheVersion) {
  const BinaryOutput out = leslie({"--version"});
  EXPECT_EQ(out.code, 0);
  EXPECT_TRUE(out.out.starts_with("leslie ")) << out.out;
}

TEST_F(E2e, SubmitRunsAJobAndLogsShowsItsOutput) {
  ASSERT_NO_FATAL_FAILURE(up());
  const BinaryOutput sub = leslie({"submit", "--", "sh", "-c", "echo hello"});
  ASSERT_EQ(sub.code, 0) << sub.err;
  EXPECT_EQ(sub.out, "1\n");
  ASSERT_TRUE(succeeded(1));
  const std::string log = leslie({"logs", "1"}).out;
  EXPECT_NE(log.find("hello\n"), std::string::npos) << log;
}

TEST_F(E2e, CancelStopsARunningJob) {
  ASSERT_NO_FATAL_FAILURE(up());
  ASSERT_EQ(leslie({"submit", "--", "sleep", "300"}).out, "1\n");
  const auto running = [&] {
    return path_exists(paths_.running_file(1, local_host_name()));
  };
  ASSERT_TRUE(wait_until(running, 20));
  EXPECT_EQ(leslie({"cancel", "1"}).code, 0);
  const auto job = done_job(1);
  ASSERT_TRUE(job && job->result);
  EXPECT_EQ(job->result->kind, Result::Kind::cancelled);
}

TEST_F(E2e, CancelTakesSeveralIdsAndAll) {
  ASSERT_NO_FATAL_FAILURE(up());
  for (int i = 0; i < 3; ++i) {
    ASSERT_EQ(leslie({"submit", "--", "sleep", "300"}).code, 0);
  }
  const auto running = [&] {
    return path_exists(paths_.running_file(1, local_host_name()));
  };
  ASSERT_TRUE(wait_until(running, 20));
  EXPECT_EQ(leslie({"cancel", "1", "2"}).code, 0);
  EXPECT_EQ(leslie({"cancel", "--all"}).code, 0);
  for (const int64_t id : {1, 2, 3}) {
    const auto job = done_job(id);
    ASSERT_TRUE(job && job->result) << "job " << id;
    EXPECT_EQ(job->result->kind, Result::Kind::cancelled) << "job " << id;
  }
}

TEST_F(E2e, AfterStartsAChildOnlyWhenItsParentIsDone) {
  ASSERT_NO_FATAL_FAILURE(up());
  ASSERT_EQ(leslie({"submit", "--", "sleep", "1"}).out, "1\n");
  ASSERT_EQ(leslie({"submit", "--after", "1", "--", "true"}).out, "2\n");
  ASSERT_TRUE(succeeded(1));
  ASSERT_TRUE(succeeded(2));
  // Job 1 left no file, but it was handed out, so it is a valid parent.
  ASSERT_EQ(leslie({"submit", "--after", "1", "--", "true"}).out, "3\n");
  ASSERT_TRUE(succeeded(3));

  // A failed parent leaves its children blocked until `clear`, which cancels
  // them and deletes all of them.
  ASSERT_EQ(leslie({"submit", "--", "false"}).out, "4\n");
  ASSERT_EQ(leslie({"submit", "--after", "4", "--", "true"}).out, "5\n");
  ASSERT_EQ(leslie({"submit", "--after", "5", "--", "true"}).out, "6\n");
  ASSERT_TRUE(done_job(4));
  const std::string ls = leslie({"ls"}).out;
  EXPECT_NE(ls.find("\n5   blocked"), std::string::npos) << ls;
  const BinaryOutput clear = leslie({"clear"});
  EXPECT_EQ(clear.code, 0) << clear.err;
  // Logs of jobs 1 to 4; jobs 5 and 6 never started.
  EXPECT_EQ(clear.out,
            "jobs deleted: 3, blocked jobs cancelled: 2, logs deleted: 4\n");
  EXPECT_FALSE(path_exists(paths_.log_file(1)));
  EXPECT_EQ(leslie({"ls"}).out,
            "ID  STATE    GPUS  CPUS  NODE  AGE   COMMAND\n");

  const BinaryOutput unknown = leslie({"submit", "--after", "99", "--", "x"});
  EXPECT_EQ(unknown.code, 1);
  EXPECT_NE(unknown.err.find("--after: no job 99"), std::string::npos)
      << unknown.err;
}

TEST_F(E2e, SubmitAfterDownNamesUp) {
  ASSERT_NO_FATAL_FAILURE(up());
  EXPECT_EQ(leslie({"down"}).code, 0);
  EXPECT_TRUE(read_nodes(paths_).empty());
  const BinaryOutput sub = leslie({"submit", "--", "true"});
  EXPECT_NE(sub.code, 0);
  EXPECT_NE(sub.err.find("leslie up"), std::string::npos) << sub.err;
}

// `up` waits for the lock of the worker that is still leaving.
TEST_F(E2e, UpRightAfterDownStartsANewWorker) {
  ASSERT_NO_FATAL_FAILURE(up());
  EXPECT_EQ(leslie({"down"}).code, 0);
  ASSERT_NO_FATAL_FAILURE(up());
  const pid_t pid = read_nodes(paths_).front().info.pid;
  EXPECT_EQ(leslie({"down"}).code, 0);
  EXPECT_TRUE(wait_until([&] { return kill(pid, 0) != 0; }, 20));
}

}  // namespace
}  // namespace leslie
