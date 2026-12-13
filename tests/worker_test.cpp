#include "worker.hpp"

#include <fcntl.h>
#include <gtest/gtest.h>
#include <signal.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <ctime>
#include <fstream>
#include <functional>
#include <optional>
#include <sstream>
#include <string>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#include "fsops.hpp"
#include "hostlock.hpp"
#include "job.hpp"
#include "job_process.hpp"
#include "node.hpp"
#include "queue.hpp"
#include "testing.hpp"

namespace leslie {
namespace {

constexpr char test_host[] = "testhost";

std::string read_text(const fs::path& path) {
  std::ifstream in(path);
  std::ostringstream out;
  out << in.rdbuf();
  return out.str();
}

bool dir_is_empty(const fs::path& dir) {
  std::error_code ec;
  return fs::is_empty(dir, ec);
}

int count(const std::string& text, const std::string& part) {
  int count = 0;
  for (size_t at = text.find(part); at != std::string::npos;
       at = text.find(part, at + part.size())) {
    ++count;
  }
  return count;
}

std::optional<Job> read_job(const fs::path& path) {
  return parse_job(read_text(path));
}

// Whether a live process of group `pgid` has the command name `comm`. Once it
// shows, that process has exec'd the command.
bool group_has_comm(pid_t pgid, const std::string& comm) {
  std::error_code ec;
  for (fs::directory_iterator it("/proc", ec), end; !ec && it != end;
       it.increment(ec)) {
    // "pid (comm) state ppid pgrp ...": comm can hold ')', so count from the
    // last one.
    const std::string stat = read_text(it->path() / "stat");
    const size_t open = stat.find('(');
    const size_t close = stat.rfind(')');
    if (open == std::string::npos || close == std::string::npos) continue;
    std::istringstream rest(stat.substr(close + 1));
    std::string state;
    int ppid = 0;
    int pgrp = 0;
    rest >> state >> ppid >> pgrp;
    if (state != "Z" && pgrp == pgid &&
        stat.substr(open + 1, close - open - 1) == comm) {
      return true;
    }
  }
  return false;
}

// No process is left in group `pgid`, not even a zombie.
bool group_is_gone(pid_t pgid) { return kill(-pgid, 0) < 0 && errno == ESRCH; }

class WorkerFixture : public testing::Test {
protected:
  void SetUp() override {
    paths_.home = home_.path();
    init_dirs(paths_);
    const std::vector<int> all = discover_cores();
    if (all.size() < 2) GTEST_SKIP() << "needs two cores";
    cores_ = {all[0], all[1]};
    config_.paths = paths_;
    config_.host = test_host;
    config_.gpus = {{0, "GPU-a"}, {1, "GPU-b"}};
    config_.cores = cores_;
    config_.boot_id = "test-boot";
    config_.start_retry_seconds = 0;  // A failed job is tried at once.
  }

  // Kills every group a running/ record names that is still the job's (a group
  // that is gone may have a reused ID), then reaps every child, so that no test
  // leaves a job behind.
  void TearDown() override {
    worker_.reset();
    std::error_code ec;
    for (fs::directory_iterator it(paths_.running(), ec), end; !ec && it != end;
         it.increment(ec)) {
      const auto job = read_job(it->path());
      if (job && job->record && job->record->pgid > 1 &&
          group_is_ours(job->record->pgid, job->id,
                        job->record->leader_start)) {
        kill(-job->record->pgid, SIGKILL);
      }
    }
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(5);
    for (;;) {
      const pid_t reaped = waitpid(-1, nullptr, WNOHANG);
      if (reaped > 0 || (reaped < 0 && errno == EINTR)) continue;
      if (reaped < 0 || std::chrono::steady_clock::now() >= deadline) break;
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
  }

  Job make_job(int64_t id, std::vector<std::string> args, int gpus = 0,
               int cpus = 1) const {
    Job job;
    job.id = id;
    job.cwd = paths_.home.string();
    job.gpus = gpus;
    job.cpus = cpus;
    job.submitted_at = std::time(nullptr);
    job.args = std::move(args);
    job.env = {"PATH=/usr/bin:/bin"};
    return job;
  }

  void write(const fs::path& file, const std::string& text) {
    ASSERT_TRUE(replace_file(paths_.tmp(), file, text));
  }
  void put(const Job& job) {
    write(paths_.pending_file(job.id), serialize_job(job));
  }
  void put_running(const Job& job, const std::string& host = test_host) {
    write(paths_.running_file(job.id, host), serialize_job(job));
  }
  void touch(const fs::path& file) { write(file, ""); }

  Record record_for(pid_t pgid, int64_t leader_start,
                    const std::string& boot_id = "test-boot") const {
    return Record{{"GPU-a"}, {cores_[0]}, pgid, 1000, leader_start, boot_id};
  }

  // A recorded job for `helper` that nothing but `leader_start` and the tag
  // can tie to its group.
  Job recorded_job(int64_t id, const HelperGroup& helper,
                   int64_t leader_start) {
    Job job = make_job(id, {"sleep", "5"}, 1);
    job.record = record_for(helper.pid(), leader_start);
    return job;
  }

  void make_worker() { worker_.emplace(config_); }

  // Ticks until `done`, every 20 ms, for at most 10 s.
  bool tick_until(const std::function<bool()>& done) {
    const bool ok = wait_until([&] {
      worker_->tick();
      return done();
    });
    if (!ok) ADD_FAILURE() << "timed out waiting for the worker";
    return ok;
  }
  // A job has ended when its file is in done/, or when it succeeded: then it
  // has a log, and its file is in no folder.
  bool is_done(int64_t id) const {
    return path_exists(paths_.done_file(id)) ||
           (path_exists(paths_.log_file(id)) &&
            !path_exists(paths_.pending_file(id)) &&
            !path_exists(paths_.running_file(id, test_host)));
  }
  bool tick_until_done(int64_t id) {
    return tick_until([&] { return is_done(id); });
  }

  // Puts `job`, ticks until it runs, and waits until a live process of its
  // group has the command name `comm`, so the job has exec'd it. Returns the
  // group ID, or nullopt (with a failure).
  std::optional<pid_t> run_until_exec(const Job& job, const std::string& comm) {
    put(job);
    make_worker();
    worker_->tick();
    const auto started = read_job(paths_.running_file(job.id, test_host));
    if (!started || !started->record) {
      ADD_FAILURE() << "job " << job.id << " did not start";
      return std::nullopt;
    }
    const pid_t pgid = started->record->pgid;
    if (!wait_until([&] { return group_has_comm(pgid, comm); })) {
      ADD_FAILURE() << "no " << comm << " in group " << pgid;
      return std::nullopt;
    }
    return pgid;
  }

  std::optional<NodeInfo> read_node() const {
    return parse_node(read_text(paths_.node_file(test_host)));
  }

  // The result of a finished job, or nullopt (with a failure) if it has none.
  std::optional<Result> result_of(int64_t id) {
    const auto job = read_job(paths_.done_file(id));
    if (!job || !job->result) {
      ADD_FAILURE() << "no result in " << paths_.done_file(id);
      return std::nullopt;
    }
    return job->result;
  }

  // The helper with the tag of job `id`, once env has exec'd sleep.
  bool wait_for_tag(const HelperGroup& helper, int64_t id) {
    return wait_until([&] { return process_group_has_tag(helper.pid(), id); });
  }

  TempDir home_;
  Paths paths_;
  WorkerConfig config_;
  std::vector<int> cores_;
  std::optional<Worker> worker_;
};

const std::vector<std::string> both_gpus = {"GPU-a", "GPU-b"};

TEST_F(WorkerFixture, RunsJobAndDeletesItWhenItSucceeds) {
  const time_t before = std::time(nullptr);
  put(make_job(
      1, {"sh", "-c", "echo $CUDA_VISIBLE_DEVICES $LESLIE_GPUS; sleep 0.3"},
      1));
  make_worker();
  worker_->tick();
  const auto job = read_job(paths_.running_file(1, test_host));
  const time_t after = std::time(nullptr);
  ASSERT_TRUE(job && job->record);
  EXPECT_EQ(job->record->gpus, std::vector<std::string>{"GPU-a"});
  EXPECT_EQ(job->record->cores, std::vector<int>{cores_[0]});
  EXPECT_GT(job->record->pgid, 1);
  EXPECT_GE(job->record->started_at, before);
  EXPECT_LE(job->record->started_at, after);
  EXPECT_EQ(job->record->boot_id, "test-boot");

  ASSERT_TRUE(tick_until_done(1));
  EXPECT_EQ(read_text(paths_.log_file(1)), "GPU-a 1\n");
  EXPECT_FALSE(path_exists(paths_.done_file(1)));  // It succeeded.
  EXPECT_TRUE(dir_is_empty(paths_.running()));
  EXPECT_TRUE(dir_is_empty(paths_.pending()));

  // The next poll shows everything free again.
  EXPECT_TRUE(worker_->tick());
  const auto node = read_node();
  ASSERT_TRUE(node.has_value());
  EXPECT_EQ(node->host, test_host);
  EXPECT_EQ(node->pid, getpid());
  EXPECT_EQ(node->pid_start, process_start_time(getpid()));
  EXPECT_EQ(worker_->free_resources().gpus, both_gpus);
  EXPECT_EQ(worker_->free_resources().cores, cores_);
}

TEST_F(WorkerFixture, SkipsAheadOfBigJob) {
  put(make_job(1, {"true"}, 3));
  put(make_job(2, {"true"}, 1));
  make_worker();
  ASSERT_TRUE(tick_until_done(2));
  EXPECT_TRUE(path_exists(paths_.pending_file(1)));
  EXPECT_FALSE(path_exists(paths_.running_file(1, test_host)));
  EXPECT_FALSE(is_done(1));
}

TEST_F(WorkerFixture, WaitingJobStartsWhenGpusAreFree) {
  put(make_job(1, {"sleep", "0.2"}, 1));
  put(make_job(2, {"true"}, 2));  // Needs both GPUs: waits for job 1.
  make_worker();
  worker_->tick();
  EXPECT_TRUE(path_exists(paths_.pending_file(2)));  // Seen, but it waits.
  ASSERT_TRUE(tick_until_done(2));
  EXPECT_TRUE(is_done(1));
}

TEST_F(WorkerFixture, AfterWaitsUntilTheParentIsDone) {
  put(make_job(1, {"sleep", "0.3"}));
  Job child = make_job(2, {"true"});
  child.after = {1};
  put(child);
  make_worker();
  worker_->tick();
  EXPECT_TRUE(path_exists(paths_.running_file(1, test_host)));
  EXPECT_TRUE(path_exists(paths_.pending_file(2)));  // Free cores, but waits.
  ASSERT_TRUE(tick_until_done(2));
  EXPECT_FALSE(path_exists(paths_.done_file(1)));  // Succeeded and deleted.
}

TEST_F(WorkerFixture, AfterAFailedParentNeverStarts) {
  put(make_job(1, {"false"}));
  Job child = make_job(2, {"true"});
  child.after = {1};
  put(child);
  make_worker();
  ASSERT_TRUE(tick_until_done(1));
  for (int i = 0; i < 3; ++i) worker_->tick();
  EXPECT_TRUE(path_exists(paths_.pending_file(2)));
  EXPECT_FALSE(is_done(2));
}

TEST_F(WorkerFixture, TwoJobsGetDifferentGpus) {
  for (const int id : {1, 2}) {
    put(make_job(id, {"sh", "-c", "echo $CUDA_VISIBLE_DEVICES"}, 1));
  }
  make_worker();
  ASSERT_TRUE(tick_until([&] { return is_done(1) && is_done(2); }));
  std::vector<std::string> logs = {read_text(paths_.log_file(1)),
                                   read_text(paths_.log_file(2))};
  EXPECT_NE(logs[0], logs[1]);
  std::ranges::sort(logs);
  EXPECT_EQ(logs, (std::vector<std::string>{"GPU-a\n", "GPU-b\n"}));
}

TEST_F(WorkerFixture, MissingCommandIsAFailedJob) {
  put(make_job(1, {"no-such-command"}));
  Job bad_cwd = make_job(2, {"true"});
  bad_cwd.cwd = (paths_.home / "no-such-folder").string();
  put(bad_cwd);
  make_worker();
  ASSERT_TRUE(tick_until([&] { return is_done(1) && is_done(2); }));
  for (const int id : {1, 2}) {
    const auto result = result_of(id);
    ASSERT_TRUE(result.has_value());
    EXPECT_EQ(result->kind, Result::Kind::exited) << id;
    EXPECT_EQ(result->exit_code, 127) << id;
  }
  EXPECT_TRUE(worker_->tick());
}

TEST_F(WorkerFixture, LeaderExitKeepsGpusUntilGroupGone) {
  // Exit status 3, so the job keeps its file and its result can be read.
  put(make_job(1, {"sh", "-c", "sleep 30 & exit 3"}, 1));
  make_worker();
  ASSERT_TRUE(worker_->tick());
  const auto started = read_job(paths_.running_file(1, test_host));
  ASSERT_TRUE(started && started->record);
  const pid_t pgid = started->record->pgid;

  // /proc/<pgid> is gone once the worker has waited for the leader.
  ASSERT_TRUE(tick_until(
      [&] { return !path_exists("/proc/" + std::to_string(pgid)); }));
  ASSERT_TRUE(worker_->tick());
  EXPECT_TRUE(path_exists(paths_.running_file(1, test_host)));
  EXPECT_FALSE(is_done(1));
  EXPECT_EQ(worker_->free_resources().gpus, std::vector<std::string>{"GPU-b"});
  EXPECT_EQ(kill(-pgid, 0), 0);  // The background sleep is still there.

  kill(-pgid, SIGKILL);
  ASSERT_TRUE(tick_until_done(1));
  const auto result = result_of(1);
  ASSERT_TRUE(result.has_value());
  EXPECT_EQ(result->kind, Result::Kind::exited);
  EXPECT_EQ(result->exit_code, 3);
}

TEST_F(WorkerFixture, ExitCodeFromSignalIs128PlusSignal) {
  put(make_job(1, {"sh", "-c", "kill -9 $$"}));
  make_worker();
  ASSERT_TRUE(tick_until_done(1));
  const auto result = result_of(1);
  ASSERT_TRUE(result.has_value());
  EXPECT_EQ(result->kind, Result::Kind::exited);
  EXPECT_EQ(result->exit_code, 137);
}

TEST_F(WorkerFixture, LeaderReapedElsewhereEndsAsLost) {
  put(make_job(1, {"sleep", "30"}, 1));
  make_worker();
  ASSERT_TRUE(worker_->tick());
  const auto started = read_job(paths_.running_file(1, test_host));
  ASSERT_TRUE(started && started->record);
  const pid_t pgid = started->record->pgid;

  // Somebody else takes the exit status: the worker gets ECHILD.
  kill(-pgid, SIGKILL);
  while (waitpid(pgid, nullptr, 0) < 0 && errno == EINTR) {
  }
  testing::internal::CaptureStderr();
  const bool done = tick_until_done(1);
  const std::string errors = testing::internal::GetCapturedStderr();
  ASSERT_TRUE(done);
  const auto result = result_of(1);
  ASSERT_TRUE(result.has_value());
  EXPECT_EQ(result->kind, Result::Kind::lost);
  EXPECT_EQ(count(errors, "job 1"), 1) << errors;
}

TEST_F(WorkerFixture, DrainStopsWhenIdle) {
  put(make_job(1, {"sleep", "1"}, 1));
  make_worker();
  ASSERT_TRUE(worker_->tick());
  ASSERT_TRUE(path_exists(paths_.running_file(1, test_host)));
  touch(paths_.drain());
  put(make_job(2, {"true"}));

  int true_ticks = 0;
  ASSERT_TRUE(wait_until([&] {
    const bool alive = worker_->tick();
    if (alive) {
      ++true_ticks;
    } else {
      EXPECT_TRUE(is_done(1));  // It never stops before the job has ended.
    }
    return !alive;
  }));
  EXPECT_GE(true_ticks, 1);
  EXPECT_FALSE(path_exists(paths_.node_file(test_host)));
  EXPECT_TRUE(path_exists(paths_.pending_file(2)));
  EXPECT_FALSE(path_exists(paths_.running_file(2, test_host)));
}

TEST_F(WorkerFixture, RecoveryMarksOtherBootAsLost) {
  // The group is alive and tagged: only the boot_id can say it is gone.
  HelperGroup helper({"env", "LESLIE_JOB_ID=1", "sleep", "30"});
  ASSERT_TRUE(wait_for_tag(helper, 1));
  Job job = recorded_job(1, helper, *process_start_time(helper.pid()));
  job.record->boot_id = "another-boot";
  put_running(job);

  const time_t before = std::time(nullptr);
  make_worker();  // The recovery runs here.
  EXPECT_TRUE(dir_is_empty(paths_.running()));
  const auto result = result_of(1);
  ASSERT_TRUE(result.has_value());
  EXPECT_EQ(result->kind, Result::Kind::lost);
  EXPECT_GE(result->finished_at, before);

  ASSERT_TRUE(worker_->tick());
  EXPECT_EQ(worker_->free_resources().gpus, both_gpus);
}

TEST_F(WorkerFixture, RecoveryMarksRecordlessAsLost) {
  put_running(make_job(1, {"sleep", "5"}, 1));
  make_worker();
  EXPECT_TRUE(dir_is_empty(paths_.running()));
  const auto result = result_of(1);
  ASSERT_TRUE(result.has_value());
  EXPECT_EQ(result->kind, Result::Kind::lost);
  EXPECT_FALSE(
      path_exists(paths_.node_file(test_host)));  // Only `tick` writes it.
}

TEST_F(WorkerFixture, RecoveryMarksCancelledWhenMarkerExists) {
  put_running(make_job(1, {"sleep", "5"}, 1));
  touch(paths_.cancel_marker(1));
  make_worker();
  EXPECT_TRUE(dir_is_empty(paths_.running()));  // The marker is gone too.
  const auto result = result_of(1);
  ASSERT_TRUE(result.has_value());
  EXPECT_EQ(result->kind, Result::Kind::cancelled);
}

TEST_F(WorkerFixture, RecoveryKeepsLiveTaggedGroup) {
  HelperGroup helper({"env", "LESLIE_JOB_ID=1", "sleep", "30"});
  ASSERT_TRUE(wait_for_tag(helper, 1));
  // A wrong start time: only the tag can keep the job.
  put_running(recorded_job(1, helper, *process_start_time(helper.pid()) + 1));
  make_worker();
  ASSERT_TRUE(worker_->tick());
  EXPECT_TRUE(path_exists(paths_.running_file(1, test_host)));
  EXPECT_FALSE(is_done(1));
  const Free free = worker_->free_resources();
  EXPECT_EQ(free.gpus, std::vector<std::string>{"GPU-b"});
  EXPECT_EQ(free.cores, std::vector<int>{cores_[1]});

  // The group ends (the leader stays a zombie of this test): the job is LOST,
  // because a worker cannot read the exit code of a job it did not start.
  helper.kill();
  ASSERT_TRUE(tick_until_done(1));
  const auto result = result_of(1);
  ASSERT_TRUE(result.has_value());
  EXPECT_EQ(result->kind, Result::Kind::lost);
  EXPECT_TRUE(dir_is_empty(paths_.running()));
}

TEST_F(WorkerFixture, RecoveryKeepsCleanenvGroup) {
  HelperGroup helper({"env", "-i", "/bin/sleep", "30"});
  const auto start = process_start_time(helper.pid());
  ASSERT_TRUE(start.has_value());
  EXPECT_FALSE(process_group_has_tag(helper.pid(), 1));  // Only the start time.
  put_running(recorded_job(1, helper, *start));
  make_worker();
  ASSERT_TRUE(worker_->tick());
  EXPECT_TRUE(path_exists(paths_.running_file(1, test_host)));
  EXPECT_FALSE(is_done(1));
  EXPECT_EQ(worker_->free_resources().gpus, std::vector<std::string>{"GPU-b"});
}

TEST_F(WorkerFixture, RecoveryIgnoresUnrelatedGroup) {
  // Neither the tag nor the recorded start time.
  HelperGroup helper({"env", "-i", "/bin/sleep", "30"});
  const auto start = process_start_time(helper.pid());
  ASSERT_TRUE(start.has_value());
  put_running(recorded_job(1, helper, *start + 1));
  make_worker();
  EXPECT_TRUE(dir_is_empty(paths_.running()));
  const auto result = result_of(1);
  ASSERT_TRUE(result.has_value());
  EXPECT_EQ(result->kind, Result::Kind::lost);
  ASSERT_TRUE(worker_->tick());
  EXPECT_EQ(worker_->free_resources().gpus, both_gpus);
}

TEST_F(WorkerFixture, RecoveryFinishesRunningFileWithResult) {
  // The group would be kept, but the file already has its result.
  HelperGroup helper({"env", "-i", "/bin/sleep", "30"});
  Job job = recorded_job(1, helper, *process_start_time(helper.pid()));
  job.result = Result{Result::Kind::exited, 3, 1234};
  put_running(job);
  const std::string text = read_text(paths_.running_file(1, test_host));
  make_worker();
  EXPECT_TRUE(dir_is_empty(paths_.running()));
  EXPECT_EQ(read_text(paths_.done_file(1)), text);
}

TEST_F(WorkerFixture, RecoveryIgnoresOtherHostsFiles) {
  put_running(make_job(7, {"sleep", "5"}, 1), "otherhost");
  touch(paths_.cancel_marker(7));
  const std::string text = read_text(paths_.running_file(7, "otherhost"));
  make_worker();
  ASSERT_TRUE(worker_->tick());
  EXPECT_EQ(read_text(paths_.running_file(7, "otherhost")), text);
  EXPECT_TRUE(path_exists(paths_.cancel_marker(7)));
  EXPECT_FALSE(is_done(7));
  EXPECT_EQ(worker_->free_resources().gpus,
            both_gpus);  // It takes nothing of ours.
}

TEST_F(WorkerFixture, RecoveryLeavesUnparsableRunningFileAlone) {
  write(paths_.running_file(1, test_host), "this is not a job\n");
  put_running(
      make_job(5, {"sleep", "5"}, 1));  // Saved under the name of job 5...
  fs::rename(paths_.running_file(5, test_host),
             paths_.running_file(2, test_host));
  const std::string text = read_text(paths_.running_file(2, test_host));

  testing::internal::CaptureStderr();
  make_worker();
  ASSERT_TRUE(worker_->tick());
  ASSERT_TRUE(worker_->tick());
  const std::string errors = testing::internal::GetCapturedStderr();

  EXPECT_EQ(read_text(paths_.running_file(1, test_host)),
            "this is not a job\n");
  EXPECT_EQ(read_text(paths_.running_file(2, test_host)),
            text);  // ...and job 2.
  EXPECT_TRUE(dir_is_empty(paths_.done()));
  EXPECT_EQ(count(errors, "1." + std::string(test_host) + ".job"), 1) << errors;
  EXPECT_EQ(count(errors, "2." + std::string(test_host) + ".job"), 1) << errors;
}

TEST_F(WorkerFixture, BadPendingFileIsSkipped) {
  write(paths_.pending_file(3), "garbage\n");
  put(make_job(4, {"true"}));
  make_worker();

  testing::internal::CaptureStderr();
  bool done = false;
  EXPECT_NO_THROW({
    done = tick_until_done(4);
    for (int i = 0; i < 3; ++i) worker_->tick();
  });
  const std::string errors = testing::internal::GetCapturedStderr();

  EXPECT_TRUE(done);
  EXPECT_EQ(read_text(paths_.pending_file(3)), "garbage\n");
  EXPECT_FALSE(path_exists(paths_.running_file(3, test_host)));
  EXPECT_EQ(count(errors, "3.job"), 1) << errors;  // Once, not every poll.
}

TEST_F(WorkerFixture, CollectEndsAsCancelledWhenMarkerExists) {
  put(make_job(1, {"sleep", "1"}, 1));
  make_worker();
  ASSERT_TRUE(worker_->tick());
  touch(paths_.cancel_marker(1));  // While the job runs.
  ASSERT_TRUE(tick_until_done(1));
  const auto result = result_of(1);
  ASSERT_TRUE(result.has_value());
  EXPECT_EQ(result->kind, Result::Kind::cancelled);
  EXPECT_TRUE(dir_is_empty(paths_.running()));  // The marker is gone too.
}

TEST_F(WorkerFixture, FailedRecordWriteReturnsJobToPending) {
  const fs::path ran = paths_.home / "ran";
  put(make_job(1, {"touch", ran.string()}, 1));
  const std::string text = read_text(paths_.pending_file(1));
  make_worker();

  // Without tmp/ no record can be written.
  const fs::path away = paths_.home / "tmp-away";
  fs::rename(paths_.tmp(), away);
  testing::internal::CaptureStderr();
  const bool alive = worker_->tick();
  const std::string errors = testing::internal::GetCapturedStderr();
  fs::rename(away, paths_.tmp());

  EXPECT_TRUE(alive);
  EXPECT_EQ(read_text(paths_.pending_file(1)), text);
  EXPECT_FALSE(path_exists(paths_.running_file(1, test_host)));
  EXPECT_FALSE(path_exists(ran));
  EXPECT_GE(count(errors, "job 1"), 1) << errors;

  // With tmp/ back the job runs.
  ASSERT_TRUE(tick_until_done(1));
  EXPECT_TRUE(path_exists(ran));
  EXPECT_FALSE(path_exists(paths_.done_file(1)));  // It succeeded.
}

// A job that cannot start (the disk is full) must not be claimed and given back
// at every poll: each round is about 5 file operations and 2 log lines.
TEST_F(WorkerFixture, FailedStartWaitsBeforeTheJobIsTriedAgain) {
  config_.start_retry_seconds = 3600;
  const fs::path ran = paths_.home / "ran";
  put(make_job(1, {"touch", ran.string()}, 1));
  make_worker();

  const fs::path away = paths_.home / "tmp-away";
  fs::rename(paths_.tmp(), away);  // No record can be written.
  testing::internal::CaptureStderr();
  EXPECT_TRUE(worker_->tick());
  const std::string first = testing::internal::GetCapturedStderr();
  fs::rename(away, paths_.tmp());
  EXPECT_GE(count(first, "job 1"), 1) << first;

  // The disk is fine again, but the job waits: no claim, no log line.
  testing::internal::CaptureStderr();
  for (int i = 0; i < 3; ++i) EXPECT_TRUE(worker_->tick());
  EXPECT_EQ(testing::internal::GetCapturedStderr(), "");
  EXPECT_TRUE(path_exists(paths_.pending_file(1)));
  EXPECT_FALSE(path_exists(paths_.running_file(1, test_host)));
  EXPECT_FALSE(path_exists(ran));
}

// Lets the process open one more file but not two: pipe2 fails with EMFILE, so
// `launch` fails before it forks, while the single-file work of the worker (a
// temp file, a read, a folder listing) goes on.
class OneSpareDescriptor {
public:
  OneSpareDescriptor() {
    getrlimit(RLIMIT_NOFILE, &old_);
    const int lowest_free = open("/dev/null", O_RDONLY);
    close(lowest_free);
    rlimit limit = old_;
    limit.rlim_cur = static_cast<rlim_t>(lowest_free) + 1;
    ok_ = setrlimit(RLIMIT_NOFILE, &limit) == 0;
  }
  ~OneSpareDescriptor() { setrlimit(RLIMIT_NOFILE, &old_); }
  OneSpareDescriptor(const OneSpareDescriptor&) = delete;
  OneSpareDescriptor& operator=(const OneSpareDescriptor&) = delete;

  bool ok() const { return ok_; }

private:
  rlimit old_ = {};
  bool ok_ = false;
};

// The user cancelled while the job was being claimed (the marker is there), and
// then the launch fails: the job ends cancelled; it must not run later.
TEST_F(WorkerFixture, FailedLaunchOfACancelledJobEndsItCancelled) {
  const fs::path ran = paths_.home / "ran";
  put(make_job(1, {"touch", ran.string()}, 1));
  touch(paths_.cancel_marker(1));
  make_worker();

  testing::internal::CaptureStderr();
  {
    const OneSpareDescriptor spare;
    ASSERT_TRUE(spare.ok());
    EXPECT_TRUE(worker_->tick());
  }
  const std::string errors = testing::internal::GetCapturedStderr();

  EXPECT_GE(count(errors, "job 1"), 1) << errors;
  EXPECT_FALSE(path_exists(paths_.pending_file(1)));
  EXPECT_TRUE(dir_is_empty(paths_.running()));  // The marker is gone too.
  const auto result = result_of(1);
  ASSERT_TRUE(result.has_value());
  EXPECT_EQ(result->kind, Result::Kind::cancelled);
  EXPECT_TRUE(worker_->tick());
  EXPECT_FALSE(path_exists(ran));
  const Free free = worker_->free_resources();  // Nothing is held.
  EXPECT_EQ(free.gpus, both_gpus);
  EXPECT_EQ(free.cores, cores_);
}

// If the cancelled end cannot be written either, the job goes back to pending/
// and the marker stays, so the cancel still applies when it starts.
TEST_F(WorkerFixture, FailedLaunchKeepsTheMarkerWhenTheJobGoesBack) {
  const fs::path ran = paths_.home / "ran";
  put(make_job(1, {"touch", ran.string()}, 1));
  touch(paths_.cancel_marker(1));
  const std::string text = read_text(paths_.pending_file(1));
  make_worker();

  const fs::path away = paths_.home / "tmp-away";
  fs::rename(paths_.tmp(), away);  // No record and no result can be written.
  testing::internal::CaptureStderr();
  EXPECT_TRUE(worker_->tick());
  testing::internal::GetCapturedStderr();
  fs::rename(away, paths_.tmp());

  EXPECT_EQ(read_text(paths_.pending_file(1)), text);
  EXPECT_FALSE(is_done(1));
  EXPECT_TRUE(path_exists(paths_.cancel_marker(1)));
  EXPECT_FALSE(path_exists(ran));
}

TEST_F(WorkerFixture, CancelStopsRunningJob) {
  const auto pgid = run_until_exec(make_job(1, {"sleep", "30"}, 1), "sleep");
  ASSERT_TRUE(pgid.has_value());
  ASSERT_TRUE(worker_->tick());  // The node file shows the GPU taken.
  EXPECT_EQ(worker_->free_resources().gpus, std::vector<std::string>{"GPU-b"});

  touch(paths_.cancel_marker(1));
  ASSERT_TRUE(tick_until_done(1));
  const auto result = result_of(1);
  ASSERT_TRUE(result.has_value());
  EXPECT_EQ(result->kind, Result::Kind::cancelled);
  EXPECT_TRUE(group_is_gone(*pgid));
  EXPECT_TRUE(dir_is_empty(paths_.running()));  // The marker is gone too.

  ASSERT_TRUE(worker_->tick());
  EXPECT_EQ(worker_->free_resources().gpus, both_gpus);
  EXPECT_EQ(worker_->free_resources().cores, cores_);
}

TEST_F(WorkerFixture, CancelKillsJobThatIgnoresTerm) {
  config_.cancel_grace_seconds = 1;
  // The shell and its sleep both ignore SIGTERM: only SIGKILL stops them.
  const auto pgid = run_until_exec(
      make_job(1, {"sh", "-c", "trap '' TERM; sleep 30"}, 1), "sleep");
  ASSERT_TRUE(pgid.has_value());

  const auto start = std::chrono::steady_clock::now();
  touch(paths_.cancel_marker(1));
  ASSERT_TRUE(tick_until_done(1));
  const auto elapsed = std::chrono::steady_clock::now() - start;
  const auto result = result_of(1);
  ASSERT_TRUE(result.has_value());
  EXPECT_EQ(result->kind, Result::Kind::cancelled);
  EXPECT_GE(elapsed, std::chrono::seconds(1));  // The grace was waited for.
  EXPECT_LT(elapsed, std::chrono::seconds(5));
  EXPECT_TRUE(group_is_gone(*pgid));
}

TEST_F(WorkerFixture, CancelReachesBackgroundChildren) {
  // The leader is the shell; the sleep is a member of its group.
  const auto pgid =
      run_until_exec(make_job(1, {"sh", "-c", "sleep 30 & wait"}, 1), "sleep");
  ASSERT_TRUE(pgid.has_value());

  touch(paths_.cancel_marker(1));
  ASSERT_TRUE(tick_until_done(1));  // It waits for the whole group.
  const auto result = result_of(1);
  ASSERT_TRUE(result.has_value());
  EXPECT_EQ(result->kind, Result::Kind::cancelled);
  EXPECT_TRUE(group_is_gone(*pgid));
}

TEST_F(WorkerFixture, CancelStopsJobThatClearedItsEnvironment) {
  // After the exec the leader is a sleep that has no tag at all.
  const auto pgid = run_until_exec(
      make_job(1, {"sh", "-c", "exec env -i /bin/sleep 30"}, 1), "sleep");
  ASSERT_TRUE(pgid.has_value());
  EXPECT_FALSE(process_group_has_tag(*pgid, 1));

  touch(paths_.cancel_marker(1));
  ASSERT_TRUE(tick_until_done(1));
  const auto result = result_of(1);
  ASSERT_TRUE(result.has_value());
  EXPECT_EQ(result->kind, Result::Kind::cancelled);
  EXPECT_TRUE(group_is_gone(*pgid));
}

TEST_F(WorkerFixture, CancelStopsJobFromEarlierWorker) {
  HelperGroup helper({"env", "LESLIE_JOB_ID=1", "sleep", "30"});
  ASSERT_TRUE(wait_for_tag(helper, 1));
  put_running(recorded_job(1, helper, *process_start_time(helper.pid())));
  make_worker();  // Recovery keeps the job.
  touch(paths_.cancel_marker(1));
  ASSERT_TRUE(tick_until_done(1));

  const auto result = result_of(1);
  ASSERT_TRUE(result.has_value());
  EXPECT_EQ(result->kind, Result::Kind::cancelled);
  EXPECT_TRUE(dir_is_empty(paths_.running()));
  // This test started the leader, so it stays a zombie. It died of SIGTERM
  // (not SIGKILL, the grace is 10 s), and it is still to be waited for.
  EXPECT_FALSE(process_start_time(helper.pid()).has_value());
  siginfo_t info{};
  ASSERT_EQ(waitid(P_PID, helper.pid(), &info, WEXITED | WNOHANG | WNOWAIT), 0);
  EXPECT_EQ(info.si_code, CLD_KILLED);
  EXPECT_EQ(info.si_status, SIGTERM);

  ASSERT_TRUE(worker_->tick());
  EXPECT_EQ(worker_->free_resources().gpus, both_gpus);
}

TEST_F(WorkerFixture, CancelStopsUntaggedMemberAfterLeaderExit) {
  // Own job: the leader ends and is waited for, and the member that is left
  // has no tag and the leader's start time is gone. It must still be stopped.
  const auto pgid = run_until_exec(
      make_job(1, {"sh", "-c", "env -i /bin/sleep 30 & exit 0"}, 1), "sleep");
  ASSERT_TRUE(pgid.has_value());
  ASSERT_TRUE(tick_until(
      [&] { return !path_exists("/proc/" + std::to_string(*pgid)); }));
  ASSERT_FALSE(is_done(1));
  ASSERT_FALSE(process_group_has_tag(*pgid, 1));

  touch(paths_.cancel_marker(1));
  ASSERT_TRUE(tick_until_done(1));
  const auto result = result_of(1);
  ASSERT_TRUE(result.has_value());
  EXPECT_EQ(result->kind, Result::Kind::cancelled);
  EXPECT_TRUE(group_is_gone(*pgid));
}

TEST_F(WorkerFixture, CancelDoesNotSignalGroupThatIsNotOurs) {
  // A leader and a member without a tag. Once the leader is gone, nothing but
  // the process group ID ties the member to the job.
  HelperGroup helper({"sh", "-c", "sleep 30 & wait"});
  ASSERT_TRUE(
      wait_until([&] { return group_has_comm(helper.pid(), "sleep"); }));
  put_running(recorded_job(1, helper, *process_start_time(helper.pid())));
  make_worker();  // The leader is alive with its start time: the job is kept.
  kill(helper.pid(), SIGKILL);  // The leader only.
  ASSERT_TRUE(wait_until([&] { return !process_start_time(helper.pid()); }));
  ASSERT_FALSE(process_group_has_tag(helper.pid(), 1));

  touch(paths_.cancel_marker(1));
  ASSERT_TRUE(tick_until_done(1));
  const auto result = result_of(1);
  ASSERT_TRUE(result.has_value());
  EXPECT_EQ(result->kind, Result::Kind::cancelled);
  EXPECT_TRUE(dir_is_empty(paths_.running()));
  // Nothing was signalled: the sleep still lives.
  EXPECT_TRUE(group_has_comm(helper.pid(), "sleep"));
}

TEST_F(WorkerFixture, MarkerOfOtherHostIsIgnored) {
  // The record names a live, tagged group; only the host stops the worker.
  HelperGroup helper({"env", "LESLIE_JOB_ID=7", "sleep", "30"});
  ASSERT_TRUE(wait_for_tag(helper, 7));
  put_running(recorded_job(7, helper, *process_start_time(helper.pid())),
              "otherhost");
  touch(paths_.cancel_marker(7));
  const std::string text = read_text(paths_.running_file(7, "otherhost"));

  make_worker();
  for (int i = 0; i < 3; ++i) ASSERT_TRUE(worker_->tick());
  EXPECT_EQ(read_text(paths_.running_file(7, "otherhost")), text);
  EXPECT_TRUE(path_exists(paths_.cancel_marker(7)));
  EXPECT_FALSE(is_done(7));
  EXPECT_TRUE(process_start_time(helper.pid()).has_value());  // Not signalled.
  EXPECT_TRUE(process_group_has_tag(helper.pid(), 7));
}

TEST_F(WorkerFixture, MarkerOfFinishedJobIsDeleted) {
  Job job = make_job(5, {"true"});
  job.result = Result{Result::Kind::exited, 0, 1234};
  write(paths_.done_file(5), serialize_job(job));
  touch(paths_.cancel_marker(5));
  const std::string text = read_text(paths_.done_file(5));

  make_worker();
  ASSERT_TRUE(worker_->tick());
  EXPECT_FALSE(path_exists(paths_.cancel_marker(5)));
  EXPECT_EQ(read_text(paths_.done_file(5)), text);
}

// The worker that `down` has drained deletes its node file in its last poll but
// holds the host lock until its process ends, a few milliseconds later. A
// `leslie worker` started in that gap must wait for the lock, not give up.
TEST(RunWorker, WaitsForTheLockOfAWorkerThatIsLeaving) {
  TempDir dir;
  ScopedEnv restore("LESLIE_LOCK_SUFFIX");
  const std::string suffix = "test-" + std::to_string(getpid());
  setenv("LESLIE_LOCK_SUFFIX", suffix.c_str(), 1);
  const Paths paths{dir.path() / "home"};
  init_dirs(paths);
  // With DRAIN the daemon ends after its first poll.
  ASSERT_TRUE(replace_file(paths.tmp(), paths.drain(), ""));

  int ready[2];
  ASSERT_EQ(pipe(ready), 0);
  const pid_t holder = fork();
  if (holder == 0) {  // The old worker: holds the lock for 300 ms.
    const std::optional<HostLock> lock = HostLock::acquire(host_lock_name());
    const char got = lock ? 'y' : 'n';
    if (write(ready[1], &got, 1) != 1 || !lock) _exit(1);
    usleep(300 * 1000);
    _exit(0);
  }
  ASSERT_GE(holder, 0);
  close(ready[1]);
  char got = 0;
  ASSERT_EQ(read(ready[0], &got, 1), 1);
  close(ready[0]);
  ASSERT_EQ(got, 'y');

  const pid_t runner = fork();
  if (runner == 0) _exit(run_worker(paths));  // The daemon gets here as well.
  ASSERT_GE(runner, 0);
  int status = 0;
  ASSERT_EQ(waitpid(runner, &status, 0), runner);
  waitpid(holder, nullptr, 0);
  EXPECT_TRUE(WIFEXITED(status));
  EXPECT_EQ(WEXITSTATUS(status), 0);  // 3 is "a worker already runs".
  EXPECT_NE(
      read_text(paths.worker_log(local_host_name())).find("worker started"),
      std::string::npos);

  // The daemon ends after its first poll and then frees the lock; waiting for
  // that leaves no process behind when the folder goes.
  std::optional<HostLock> lock;
  EXPECT_TRUE(wait_until([&] {
    lock = HostLock::acquire(host_lock_name());
    return lock.has_value();
  }));
}

// A log line that cannot be written must not stop the worker: it still has to
// collect the jobs that run.
TEST_F(WorkerFixture, ALogLineThatCannotBeWrittenDoesNotStopTheWorker) {
  write(paths_.pending_file(5), "garbage");  // The worker logs it.
  make_worker();
  const StderrOnFullDisk full_disk;
  bool going = false;
  EXPECT_NO_THROW(going = worker_->tick());
  EXPECT_TRUE(going);
}

}  // namespace
}  // namespace leslie
