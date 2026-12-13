#include "lifecycle.hpp"

#include <fcntl.h>
#include <gtest/gtest.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cstdint>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <optional>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include "fsops.hpp"
#include "job.hpp"
#include "node.hpp"
#include "queue.hpp"
#include "testing.hpp"

namespace leslie {
namespace {

// Makes a folder read-only until restore() or the end of the scope, so a failed
// ASSERT does not leave it locked: TempDir could not remove it then.
class ReadOnlyDir {
public:
  explicit ReadOnlyDir(fs::path dir) : dir_(std::move(dir)) {
    fs::permissions(dir_, fs::perms::owner_read | fs::perms::owner_exec);
  }
  ~ReadOnlyDir() { restore(); }
  ReadOnlyDir(const ReadOnlyDir&) = delete;
  ReadOnlyDir& operator=(const ReadOnlyDir&) = delete;

  void restore() {
    std::error_code ec;
    fs::permissions(dir_, fs::perms::owner_all, ec);
  }

private:
  fs::path dir_;
};

class Lifecycle : public testing::Test {
protected:
  Lifecycle() {
    paths_.home = dir_.path() / "home";
    init_dirs(paths_);
  }

  // A job that has a record and a secret in its environment.
  static Job started_job(int64_t id) {
    Job job;
    job.id = id;
    job.cwd = "/work";
    job.args = {"sleep", "300"};
    job.env = {"SECRET=1"};
    job.record = Record{.gpus = {},
                        .cores = {0},
                        .pgid = 77,
                        .started_at = 1500,
                        .leader_start = 1,
                        .boot_id = "boot"};
    return job;
  }

  // Writes the job of `started_job` into running/ as the job of host `n01`.
  Job running_job(int64_t id) {
    Job job = started_job(id);
    EXPECT_TRUE(replace_file(paths_.tmp(), paths_.running_file(id, "n01"),
                             serialize_job(job)));
    return job;
  }

  void touch(const fs::path& path) { std::ofstream(path) << ""; }

  // A node file of the worker of `host`, `age` seconds old.
  void write_node(const std::string& host, int age = 0) {
    const NodeInfo node{host, 1234, {}, {}, {0, 1}};
    ASSERT_TRUE(replace_file(paths_.tmp(), paths_.node_file(host),
                             serialize_node(node)));
    const timespec when = {.tv_sec = std::time(nullptr) - age, .tv_nsec = 0};
    const timespec times[2] = {when, when};
    ASSERT_EQ(utimensat(AT_FDCWD, paths_.node_file(host).c_str(), times, 0), 0);
  }

  TempDir dir_;
  Paths paths_;
};

TEST_F(Lifecycle, ClaimJobHasOneWinner) {
  Job job = started_job(1);
  job.record.reset();
  ASSERT_TRUE(create_exclusive(paths_.tmp(), paths_.pending_file(1),
                               serialize_job(job)));
  constexpr int claimers = 4;
  int barrier[2];  // Children block on it until the parent closes it.
  ASSERT_EQ(pipe(barrier), 0);

  std::vector<pid_t> children;
  for (int i = 0; i < claimers; ++i) {
    const pid_t pid = fork();
    ASSERT_GE(pid, 0);
    if (pid == 0) {
      // Child: only _exit() from here on, as exit() would run the test
      // runner's atexit handlers.
      close(barrier[1]);
      char byte;
      if (read(barrier[0], &byte, 1) < 0) _exit(2);  // Returns 0 at EOF.
      // Every claimer has a host of its own, as the claim needs.
      const ClaimResult result =
          claim_job(paths_, 1, "host" + std::to_string(i));
      _exit(result == ClaimResult::won ? 0 : 1);
    }
    children.push_back(pid);
  }
  close(barrier[0]);
  close(barrier[1]);  // Start: every child unblocks.

  int won = 0, lost = 0;
  for (const pid_t pid : children) {
    int status = 0;
    ASSERT_EQ(waitpid(pid, &status, 0), pid);
    ASSERT_TRUE(WIFEXITED(status));
    (WEXITSTATUS(status) == 0 ? won : lost) += 1;
  }
  EXPECT_EQ(won, 1);
  EXPECT_EQ(lost, claimers - 1);
  EXPECT_FALSE(path_exists(paths_.pending_file(1)));
  int files = 0;
  for (const std::string& name : list_names(paths_.running())) {
    EXPECT_TRUE(parse_running_name(name).has_value()) << name;
    ++files;
  }
  EXPECT_EQ(files, 1);
}

TEST_F(Lifecycle, ClaimJobLosesWhenTheJobIsNotPending) {
  EXPECT_EQ(claim_job(paths_, 9, "n01"), ClaimResult::lost);
}

TEST_F(Lifecycle, SaveRecordWritesTheRecordIntoTheRunningFile) {
  Job job = started_job(1);
  job.record.reset();
  ASSERT_TRUE(replace_file(paths_.tmp(), paths_.running_file(1, "n01"),
                           serialize_job(job)));
  ASSERT_TRUE(save_record(paths_, "n01", started_job(1)));
  const auto saved = read_job(paths_.running_file(1, "n01"));
  ASSERT_TRUE(saved && saved->record);
  EXPECT_EQ(saved->record->pgid, 77);
}

TEST_F(Lifecycle, SaveRecordReportsAFailedWrite) {
  fs::remove_all(paths_.tmp());  // replace_file writes under tmp/ first.
  EXPECT_FALSE(save_record(paths_, "n01", started_job(1)));
}

TEST_F(Lifecycle, ReturnToPendingDropsTheRecord) {
  running_job(1);
  Job submitted = started_job(1);
  submitted.record.reset();
  ASSERT_TRUE(return_to_pending(paths_, "n01", submitted));

  EXPECT_FALSE(path_exists(paths_.running_file(1, "n01")));
  const auto pending = read_job(paths_.pending_file(1));
  ASSERT_TRUE(pending.has_value());
  EXPECT_FALSE(pending->record.has_value());
  EXPECT_EQ(pending->env, submitted.env);
}

TEST_F(Lifecycle, ReturnToPendingNamesTheFileThatIsGone) {
  Job submitted = started_job(1);
  submitted.record.reset();
  fs::remove_all(paths_.tmp());  // The write fails, and no file is there.
  const auto returned = return_to_pending(paths_, "n01", submitted);
  ASSERT_FALSE(returned.has_value());
  EXPECT_EQ(returned.error(), "cannot return to pending/ (" +
                                  paths_.running_file(1, "n01").string() + ")");
}

TEST_F(Lifecycle, CancelRequestedSeesTheMarker) {
  EXPECT_FALSE(cancel_requested(paths_, 1));
  touch(paths_.cancel_marker(1));
  EXPECT_TRUE(cancel_requested(paths_, 1));
  EXPECT_FALSE(cancel_requested(paths_, 2));
}

TEST_F(Lifecycle, DropMarkerOfFinishedJobKeepsTheMarkerOfOtherJobs) {
  touch(paths_.cancel_marker(1));
  touch(paths_.cancel_marker(2));
  touch(paths_.done_file(1));
  touch(paths_.done_file(3));
  touch(paths_.running_file(2, "n01"));
  touch(paths_.cancel_marker(4));
  touch(paths_.pending_file(4));
  touch(paths_.cancel_marker(5));
  EXPECT_TRUE(drop_marker_of_finished_job(paths_, 1));
  EXPECT_FALSE(path_exists(paths_.cancel_marker(1)));
  EXPECT_FALSE(drop_marker_of_finished_job(paths_, 2));  // Still running.
  EXPECT_TRUE(path_exists(paths_.cancel_marker(2)));
  EXPECT_FALSE(drop_marker_of_finished_job(paths_, 3));  // No marker.
  EXPECT_FALSE(drop_marker_of_finished_job(paths_, 4));  // Back in pending/.
  EXPECT_TRUE(path_exists(paths_.cancel_marker(4)));
  // Job 5 is in no folder: it succeeded, and its file was deleted.
  EXPECT_TRUE(drop_marker_of_finished_job(paths_, 5));
}

TEST_F(Lifecycle, FinishJobDeletesAJobThatSucceeded) {
  Job job = running_job(6);
  ASSERT_TRUE(finish_job(paths_, "n01", job, 0));
  EXPECT_EQ(job.result->exit_code, 0);
  EXPECT_FALSE(path_exists(paths_.running_file(6, "n01")));
  EXPECT_FALSE(path_exists(paths_.done_file(6)));
  // A second call, after a lost reply, finds nothing and succeeds.
  EXPECT_TRUE(finish_job(paths_, "n01", job, 0));
}

TEST_F(Lifecycle, FinishJobPrefersTheMarkerThenTheExitCodeThenLost) {
  const time_t before = std::time(nullptr);
  Job lost = running_job(1);
  ASSERT_TRUE(finish_job(paths_, "n01", lost, std::nullopt));
  ASSERT_TRUE(lost.result.has_value());
  EXPECT_EQ(lost.result->kind, Result::Kind::lost);
  EXPECT_GE(lost.result->finished_at, before);

  Job exited = running_job(2);
  ASSERT_TRUE(finish_job(paths_, "n01", exited, 3));
  ASSERT_TRUE(exited.result.has_value());
  EXPECT_EQ(exited.result->kind, Result::Kind::exited);
  EXPECT_EQ(exited.result->exit_code, 3);

  Job cancelled = running_job(3);
  touch(paths_.cancel_marker(3));
  ASSERT_TRUE(finish_job(paths_, "n01", cancelled, 3));
  ASSERT_TRUE(cancelled.result.has_value());
  EXPECT_EQ(cancelled.result->kind, Result::Kind::cancelled);
  EXPECT_EQ(cancelled.result->exit_code, 0);
}

TEST_F(Lifecycle, FinishJobWritesTheResultAndMovesTheFileToDone) {
  Job job = running_job(1);
  touch(paths_.cancel_marker(1));
  ASSERT_TRUE(finish_job(paths_, "n01", job, std::nullopt));

  EXPECT_FALSE(path_exists(paths_.running_file(1, "n01")));
  EXPECT_FALSE(path_exists(paths_.cancel_marker(1)));
  const auto done = read_job(paths_.done_file(1));
  ASSERT_TRUE(done.has_value());
  ASSERT_TRUE(done->result.has_value());
  EXPECT_EQ(done->result->kind, Result::Kind::cancelled);
  EXPECT_TRUE(done->env.empty());
  EXPECT_TRUE(job.env.empty());
}

TEST_F(Lifecycle, FinishJobKeepsTheResultItIsGiven) {
  Job job = running_job(1);
  job.result = Result{Result::Kind::exited, 5, 99};
  ASSERT_TRUE(finish_job(paths_, "n01", job, 7));
  const auto done = read_job(paths_.done_file(1));
  ASSERT_TRUE(done && done->result);
  EXPECT_EQ(done->result->exit_code, 5);
  EXPECT_EQ(done->result->finished_at, 99);
}

TEST_F(Lifecycle, FinishJobReportsAFailedWriteAndLeavesTheFile) {
  Job job = running_job(1);
  fs::remove_all(paths_.tmp());  // replace_file writes under tmp/ first.
  const auto ended = finish_job(paths_, "n01", job, std::nullopt);
  ASSERT_FALSE(ended.has_value());
  EXPECT_EQ(ended.error(), "cannot write the result");
  EXPECT_TRUE(path_exists(paths_.running_file(1, "n01")));
  EXPECT_FALSE(path_exists(paths_.done_file(1)));
}

TEST_F(Lifecycle, FinishJobKeepsTheResultAfterAFailedMove) {
  if (geteuid() == 0) GTEST_SKIP() << "root ignores a read-only folder";
  Job job = running_job(1);
  touch(paths_.cancel_marker(1));
  ReadOnlyDir read_only(paths_.done());

  const auto first = finish_job(paths_, "n01", job, 3);
  ASSERT_FALSE(first.has_value());
  EXPECT_EQ(first.error(), "cannot move to done/");
  ASSERT_TRUE(job.result.has_value());
  const Result kept = *job.result;
  EXPECT_EQ(kept.kind, Result::Kind::cancelled);
  EXPECT_TRUE(path_exists(paths_.running_file(1, "n01")));
  EXPECT_TRUE(path_exists(paths_.cancel_marker(1)));  // Dropped last.

  // A retry does not compute the result again, even with another exit code
  // and with the marker gone.
  fs::remove(paths_.cancel_marker(1));
  const auto second = finish_job(paths_, "n01", job, 4);
  ASSERT_FALSE(second.has_value());
  ASSERT_TRUE(job.result.has_value());
  EXPECT_EQ(job.result->kind, kept.kind);
  EXPECT_EQ(job.result->exit_code, kept.exit_code);
  EXPECT_EQ(job.result->finished_at, kept.finished_at);

  read_only.restore();
  ASSERT_TRUE(finish_job(paths_, "n01", job, 5));
  const auto done = read_job(paths_.done_file(1));
  ASSERT_TRUE(done && done->result);
  EXPECT_EQ(done->result->kind, Result::Kind::cancelled);
  EXPECT_FALSE(path_exists(paths_.running_file(1, "n01")));
}

TEST_F(Lifecycle, CancelJobEndsAWaitingJobAsCancelled) {
  Job waiting = started_job(5);
  waiting.record.reset();
  ASSERT_TRUE(create_exclusive(paths_.tmp(), paths_.pending_file(5),
                               serialize_job(waiting)));
  const CancelOutcome outcome = cancel_job(paths_, 5);
  EXPECT_EQ(outcome.kind, CancelOutcome::Kind::cancelled);
  EXPECT_FALSE(path_exists(paths_.pending_file(5)));
  const auto done = read_job(paths_.done_file(5));
  ASSERT_TRUE(done && done->result);
  EXPECT_EQ(done->result->kind, Result::Kind::cancelled);
  EXPECT_TRUE(done->env.empty());
}

TEST_F(Lifecycle, CancelJobAsksARunningJobOnALiveNode) {
  write_node("n01");
  running_job(5);
  const CancelOutcome outcome = cancel_job(paths_, 5);
  EXPECT_EQ(outcome.kind, CancelOutcome::Kind::requested);
  EXPECT_TRUE(path_exists(paths_.cancel_marker(5)));
  EXPECT_TRUE(path_exists(paths_.running_file(5, "n01")));
  EXPECT_FALSE(path_exists(paths_.done_file(5)));
}

TEST_F(Lifecycle, CancelJobNamesTheGroupOnAnUnreachableNode) {
  write_node("n01", dead_after_seconds + 60);
  running_job(5);
  const CancelOutcome dead = cancel_job(paths_, 5);
  EXPECT_EQ(dead.kind, CancelOutcome::Kind::unreachable);
  EXPECT_EQ(dead.detail, "node n01, process group 77");
  EXPECT_TRUE(path_exists(paths_.cancel_marker(5)));

  Job no_record = started_job(6);
  no_record.record.reset();
  ASSERT_TRUE(replace_file(paths_.tmp(), paths_.running_file(6, "n09"),
                           serialize_job(no_record)));  // No node file.
  const CancelOutcome unknown = cancel_job(paths_, 6);
  EXPECT_EQ(unknown.kind, CancelOutcome::Kind::unreachable);
  EXPECT_EQ(unknown.detail, "node n09, process group unknown");
}

TEST_F(Lifecycle, CancelJobOfAFinishedJobChangesNothing) {
  Job job = started_job(7);
  job.result = Result{Result::Kind::exited, 0, 2000};
  ASSERT_TRUE(
      replace_file(paths_.tmp(), paths_.done_file(7), serialize_job(job)));
  EXPECT_EQ(cancel_job(paths_, 7).kind, CancelOutcome::Kind::already_finished);
  EXPECT_FALSE(path_exists(paths_.cancel_marker(7)));
}

TEST_F(Lifecycle, CancelJobOfAnUnknownIdFindsNoJob) {
  EXPECT_EQ(cancel_job(paths_, 99).kind, CancelOutcome::Kind::no_such_job);
  EXPECT_FALSE(path_exists(paths_.cancel_marker(99)));
}

// A job that succeeded left no file, but its ID was handed out.
TEST_F(Lifecycle, CancelJobOfASucceededJobSaysItFinished) {
  ASSERT_EQ(allocate_id(paths_), 1);
  EXPECT_EQ(cancel_job(paths_, 1).kind, CancelOutcome::Kind::already_finished);
  EXPECT_EQ(cancel_job(paths_, 2).kind, CancelOutcome::Kind::no_such_job);
}

TEST_F(Lifecycle, ListActiveIdsReadsPendingAndRunning) {
  touch(paths_.pending_file(3));
  touch(paths_.running_file(1, "n01"));
  touch(paths_.cancel_marker(1));
  touch(paths_.done_file(2));
  EXPECT_EQ(list_active_ids(paths_), (std::vector<int64_t>{1, 3, 3}));
}

TEST_F(Lifecycle, CancelJobReportsAFailedWriteOfTheMarker) {
  running_job(5);
  fs::remove_all(paths_.tmp());  // replace_file writes under tmp/ first.
  const CancelOutcome outcome = cancel_job(paths_, 5);
  EXPECT_EQ(outcome.kind, CancelOutcome::Kind::failed);
  EXPECT_EQ(outcome.detail, "cannot write " + paths_.cancel_marker(5).string());
}

TEST_F(Lifecycle, CancelJobReportsAWaitingFileThatCannotBeRead) {
  std::ofstream(paths_.pending_file(5)) << "not a job\n";
  const CancelOutcome outcome = cancel_job(paths_, 5);
  EXPECT_EQ(outcome.kind, CancelOutcome::Kind::failed);
  EXPECT_EQ(outcome.detail, "cannot read " + paths_.done_file(5).string());
}

}  // namespace
}  // namespace leslie
