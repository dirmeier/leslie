#include "commands.hpp"

#include <fcntl.h>
#include <gtest/gtest.h>
#include <signal.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <fstream>
#include <sstream>
#include <string>
#include <system_error>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

#include "fsops.hpp"
#include "hostlock.hpp"
#include "job.hpp"
#include "node.hpp"
#include "queue.hpp"
#include "real_binary.hpp"
#include "testing.hpp"

namespace leslie {
namespace {

constexpr auto short_wait = std::chrono::milliseconds(300);
constexpr auto step_wait = std::chrono::milliseconds(400);

std::string read_text(const fs::path& path) {
  std::ifstream in(path);
  std::ostringstream out;
  out << in.rdbuf();
  return out.str();
}

void append(const fs::path& path, const std::string& text) {
  std::ofstream(path, std::ios::app) << text;
}

Job make_job(int64_t id) {
  Job job;
  job.id = id;
  job.cwd = "/work";
  job.cpus = 1;
  job.submitted_at = 1000;
  job.args = {"sleep", "300"};
  return job;
}

Job started_job(int64_t id, pid_t pgid) {
  Job job = make_job(id);
  job.record = Record{.gpus = {},
                      .cores = {0},
                      .pgid = pgid,
                      .started_at = 1500,
                      .leader_start = 1,
                      .boot_id = "boot"};
  return job;
}

struct Output {
  int code;
  std::string out;
  std::string err;
};

template <typename Fn>
Output capture(Fn fn) {
  testing::internal::CaptureStdout();
  testing::internal::CaptureStderr();
  const int code = fn();
  std::string err = testing::internal::GetCapturedStderr();
  std::string out = testing::internal::GetCapturedStdout();
  return {code, std::move(out), std::move(err)};
}

class Commands : public testing::Test {
protected:
  Commands() {
    paths_.home = dir_.path() / "home";
    init_dirs(paths_);
  }

  void write_job_file(const fs::path& file, const Job& job) {
    ASSERT_TRUE(replace_file(paths_.tmp(), file, serialize_job(job)));
  }

  // A node file, `age` seconds old, of the worker `pid`.
  void write_node(const std::string& host, int age = 0, pid_t pid = 1234) {
    const NodeInfo node{host, pid, {}, {}, {0, 1}};
    ASSERT_TRUE(replace_file(paths_.tmp(), paths_.node_file(host),
                             serialize_node(node)));
    if (age == 0) return;
    const timespec when = {.tv_sec = std::time(nullptr) - age, .tv_nsec = 0};
    const timespec times[2] = {when, when};
    ASSERT_EQ(utimensat(AT_FDCWD, paths_.node_file(host).c_str(), times, 0), 0);
  }

  void write_dead_node(const std::string& host) {
    write_node(host, dead_after_seconds + 60);
  }

  // An executable shell script in the test folder.
  fs::path make_script(const std::string& name, const std::string& body) {
    const fs::path file = dir_.path() / name;
    std::ofstream(file) << "#!/bin/sh\n" << body << "\n";
    fs::permissions(file, fs::perms::owner_all);
    return file;
  }

  // A `self` that acts as a new worker: it writes the node file of `host`
  // (no GPUs, 2 cores), then runs the shell command `more`.
  fs::path fake_worker(const std::string& host, const std::string& more = "") {
    write_node(host);
    const fs::path saved = dir_.path() / "saved-node";
    fs::rename(paths_.node_file(host), saved);
    return make_script("self", "cp " + saved.string() + " " +
                                   paths_.node_file(host).string() + "\n" +
                                   more);
  }

  // For the tests that call a start (it sets LESLIE_HOME in this process).
  ScopedEnv home_env_{"LESLIE_HOME"};
  TempDir dir_;
  Paths paths_;
  const fs::path no_self_ = "/nonexistent/leslie";
};

// up.

TEST_F(Commands, UpRejectsHostStartingWithDash) {
  ASSERT_TRUE(replace_file(paths_.tmp(), paths_.drain(), ""));
  const Output dash =
      capture([&] { return cmd_up(paths_, {"-oProxyCommand=x"}, no_self_); });
  EXPECT_EQ(dash.code, 2);
  EXPECT_NE(dash.err.find("invalid host name: '-oProxyCommand=x'"),
            std::string::npos)
      << dash.err;
  // Nothing was started, not even the valid host in front of it.
  const Output mixed =
      capture([&] { return cmd_up(paths_, {"n01", "a b"}, no_self_); });
  EXPECT_EQ(mixed.code, 2);
  EXPECT_NE(mixed.err.find("invalid host name: 'a b'"), std::string::npos);
  EXPECT_EQ(dash.out + mixed.out, "");
  EXPECT_TRUE(path_exists(paths_.drain()));  // A refused `up` changes nothing.
}

TEST_F(Commands, UpStartsTheLocalWorkerWithHomeAndRemovesDrain) {
  ASSERT_TRUE(replace_file(paths_.tmp(), paths_.drain(), ""));
  const fs::path seen = dir_.path() / "seen";
  const fs::path self = make_script(
      "self", "echo \"$LESLIE_HOME $*\" > " + seen.string() + "; exit 3");
  const Output up = capture([&] { return cmd_up(paths_, {}, self); });
  EXPECT_EQ(up.code, 0);
  EXPECT_EQ(up.out, local_host_name() + ": already running\n");
  EXPECT_EQ(read_text(seen), fs::absolute(paths_.home).string() + " worker\n");
  EXPECT_FALSE(path_exists(paths_.drain()));
}

TEST_F(Commands, UpReportsAFailedStart) {
  const fs::path self = make_script("self", "exit 7");
  const Output up = capture([&] { return cmd_up(paths_, {}, self); });
  EXPECT_EQ(up.code, 1);
  EXPECT_EQ(up.out, local_host_name() + ": failed (status 7)\n");
  const Output missing = capture([&] { return cmd_up(paths_, {}, no_self_); });
  EXPECT_EQ(missing.code, 1);
  EXPECT_EQ(missing.out, local_host_name() + ": failed (status 255)\n");
}

TEST_F(Commands, UpReadsTheHostsFileAndStartsOverSsh) {
  std::ofstream(paths_.hosts()) << "# the nodes\n\n  n01 \nn02\n";
  const fs::path calls = dir_.path() / "calls";
  make_script("ssh", "echo \"$@\" >> " + calls.string() +
                         "\n[ \"$5\" = n02 ] && exit 3\nexit 0");
  ScopedEnv path_env("PATH");
  setenv("PATH", (dir_.path().string() + ":" + getenv("PATH")).c_str(), 1);
  const Output up = capture([&] { return cmd_up(paths_, {}, no_self_); });
  EXPECT_EQ(up.code, 0);
  EXPECT_EQ(up.out, "n01: started\nn02: already running\n");
  const std::string log = read_text(calls);
  EXPECT_NE(log.find("-o BatchMode=yes -o ConnectTimeout=10 n01 env "
                     "LESLIE_HOME='" +
                     fs::absolute(paths_.home).string() + "' '" +
                     no_self_.string() + "' worker\n"),
            std::string::npos)
      << log;
  EXPECT_NE(log.find("n02"), std::string::npos);

  // A host list on the command line wins over the file.
  const Output listed =
      capture([&] { return cmd_up(paths_, {"n09"}, no_self_); });
  EXPECT_EQ(listed.out, "n09: started\n");
}

// A parent that ignores SIGCHLD (`signal(SIGCHLD, SIG_IGN)`: some job
// launchers and shells do) hands that to every program it starts, and the
// kernel then reaps children at once: waitpid fails with ECHILD, pclose fails,
// and a job's exit status is gone.
class IgnoredSigchld : public RealBinary {};

TEST_F(IgnoredSigchld, UpAndTheExitCodeOfAJobStillWork) {
  const BinaryOutput up = leslie({"up"}, true);
  EXPECT_EQ(up.code, 0) << up.out;
  EXPECT_EQ(up.out, local_host_name() + ": started\n");
  ASSERT_TRUE(wait_until([&] { return !read_nodes(paths_).empty(); }));

  const BinaryOutput sub = leslie({"submit", "--", "sh", "-c", "exit 7"}, true);
  EXPECT_EQ(sub.code, 0) << sub.out;
  EXPECT_EQ(sub.out, "1\n");
  ASSERT_TRUE(wait_until([&] { return path_exists(paths_.done_file(1)); }, 20));
  const auto job = parse_job(read_text(paths_.done_file(1)));
  ASSERT_TRUE(job && job->result);
  EXPECT_EQ(job->result->kind, Result::Kind::exited);
  EXPECT_EQ(job->result->exit_code, 7);
}

// submit.

TEST_F(Commands, SubmitPrintsIdAndStartsNoWorkerWhenHostsFileExists) {
  std::ofstream(paths_.hosts()) << "n01\n";
  const Output sub = capture([&] {
    return cmd_submit(paths_, SubmitRequest{0, 1, {"true"}}, no_self_);
  });
  EXPECT_EQ(sub.code, 0);
  EXPECT_EQ(sub.out, "1\n");
  EXPECT_EQ(sub.err, "");  // A start with this `self` would have warned.
  EXPECT_TRUE(path_exists(paths_.pending_file(1)));
}

TEST_F(Commands, SubmitRefusedWhileDrainingPrintsNothingOnStdout) {
  ASSERT_TRUE(replace_file(paths_.tmp(), paths_.drain(), ""));
  const Output sub = capture([&] {
    return cmd_submit(paths_, SubmitRequest{0, 1, {"true"}}, no_self_);
  });
  EXPECT_EQ(sub.code, 1);
  EXPECT_EQ(sub.out, "");
  EXPECT_NE(sub.err.find("leslie: "), std::string::npos);
  EXPECT_NE(sub.err.find("leslie up"), std::string::npos) << sub.err;
}

TEST_F(Commands, SubmitStartsTheLocalWorkerWhenNoneRuns) {
  const fs::path ran = dir_.path() / "ran";
  const fs::path self = fake_worker("n01", "touch " + ran.string());
  const Output sub = capture(
      [&] { return cmd_submit(paths_, SubmitRequest{0, 1, {"true"}}, self); });
  EXPECT_EQ(sub.code, 0);
  EXPECT_EQ(sub.out, "1\n");
  EXPECT_EQ(sub.err, "");
  EXPECT_TRUE(path_exists(ran));
}

TEST_F(Commands, SubmitWarnsWhenTheNewWorkerShowsThatTheJobNeverFits) {
  // A new queue has no node file, so submit_job accepts the job at first.
  const fs::path self = fake_worker("n01");
  const Output sub = capture(
      [&] { return cmd_submit(paths_, SubmitRequest{1, 1, {"true"}}, self); });
  EXPECT_EQ(sub.code, 0);
  EXPECT_EQ(sub.out, "1\n");
  EXPECT_EQ(sub.err,
            "leslie: job 1 is queued, but no node has 1 GPUs (largest: 0); it "
            "will not start\n");
  EXPECT_TRUE(path_exists(paths_.pending_file(1)));
}

TEST_F(Commands, SubmitWarnsWhenTheLocalWorkerDoesNotStart) {
  const Output sub = capture([&] {
    return cmd_submit(paths_, SubmitRequest{0, 1, {"true"}}, no_self_);
  });
  EXPECT_EQ(sub.code, 0);
  EXPECT_EQ(sub.out, "1\n");
  EXPECT_EQ(sub.err,
            "leslie: job 1 is queued, but the local worker did not start "
            "(status 255); run 'leslie up'\n");
  EXPECT_TRUE(path_exists(paths_.pending_file(1)));
}

TEST_F(Commands, SubmitStartsNoWorkerWhenThisHostHasALiveNode) {
  write_node(local_host_name(), 0, getpid());
  const Output sub = capture([&] {
    return cmd_submit(paths_, SubmitRequest{0, 1, {"true"}}, no_self_);
  });
  EXPECT_EQ(sub.code, 0);
  EXPECT_EQ(sub.out, "1\n");
  EXPECT_EQ(sub.err, "");
}

TEST_F(Commands, SubmitStartsNoWorkerWhenAnotherHostHasALiveNode) {
  write_node("n01");  // `up --hosts n01`, and this is the login node.
  const Output sub = capture([&] {
    return cmd_submit(paths_, SubmitRequest{0, 1, {"true"}}, no_self_);
  });
  EXPECT_EQ(sub.code, 0);
  EXPECT_EQ(sub.out, "1\n");
  EXPECT_EQ(sub.err, "");  // A start with this `self` would have warned.
}

TEST_F(Commands, SubmitStartsAWorkerWhenTheLiveNodeOfThisHostIsGone) {
  write_node(local_host_name(), 0,
             dead_pid());  // A crash leaves the file alive.
  const fs::path ran = dir_.path() / "ran";
  const fs::path self = make_script("self", "touch " + ran.string());
  const Output sub = capture(
      [&] { return cmd_submit(paths_, SubmitRequest{0, 1, {"true"}}, self); });
  EXPECT_EQ(sub.code, 0);
  EXPECT_EQ(sub.err, "");
  EXPECT_TRUE(path_exists(ran));
}

TEST_F(Commands, SubmitStartsNoWorkerWhenAnotherNodeIsAliveBesideAGoneOne) {
  write_node(local_host_name(), 0, dead_pid());
  write_node("n01");
  const Output sub = capture([&] {
    return cmd_submit(paths_, SubmitRequest{0, 1, {"true"}}, no_self_);
  });
  EXPECT_EQ(sub.code, 0);
  EXPECT_EQ(sub.err, "");
}

// ls.

TEST_F(Commands, LsOnMissingHomePrintsHeaderOnly) {
  Paths missing;
  missing.home = dir_.path() / "nowhere";
  const Output ls = capture([&] { return cmd_ls(missing, LsScope::recent); });
  EXPECT_EQ(ls.code, 0);
  EXPECT_EQ(ls.out, "ID  STATE    GPUS  CPUS  NODE  AGE   COMMAND\n");
  EXPECT_EQ(ls.out.find('\n'), ls.out.size() - 1);  // One line.
  EXPECT_EQ(ls.err, "");
  EXPECT_FALSE(path_exists(missing.home));
}

TEST_F(Commands, LsShowsALostJobAndTheSummary) {
  write_dead_node("n01");
  write_job_file(paths_.running_file(3, "n01"), started_job(3, 4242));
  const Output ls = capture([&] { return cmd_ls(paths_, LsScope::recent); });
  EXPECT_EQ(ls.code, 0);
  EXPECT_NE(ls.out.find("LOST"), std::string::npos) << ls.out;
  EXPECT_NE(ls.out.find("1 job lost: node n01 stopped answering at "),
            std::string::npos)
      << ls.out;
}

// logs.

TEST_F(Commands, LogsUnknownIdFails) {
  const Output logs = capture([&] { return cmd_logs(paths_, 5, false); });
  EXPECT_EQ(logs.code, 1);
  EXPECT_EQ(logs.out, "");
  EXPECT_EQ(logs.err, "leslie: no such job: 5\n");
  // Following does not wait for a job that cannot exist.
  EXPECT_EQ(capture([&] { return cmd_logs(paths_, 5, true); }).code, 1);
}

TEST_F(Commands, LogsPrintsTheLog) {
  write_job_file(paths_.done_file(2), make_job(2));
  append(paths_.log_file(2), "one\ntwo\n");
  const Output logs = capture([&] { return cmd_logs(paths_, 2, false); });
  EXPECT_EQ(logs.code, 0);
  EXPECT_EQ(logs.out, "one\ntwo\n");
}

TEST_F(Commands, LogsOfAJobWithoutLogSaysItHasNotStarted) {
  write_job_file(paths_.pending_file(4), make_job(4));
  const Output logs = capture([&] { return cmd_logs(paths_, 4, false); });
  EXPECT_EQ(logs.code, 1);
  EXPECT_EQ(logs.out, "");
  EXPECT_EQ(logs.err, "leslie: job 4 has not started\n");
}

// A job that a failed parent keeps from starting never gets a log, so `-f`
// says so instead of waiting for ever.
TEST_F(Commands, LogsFollowOfABlockedJobSaysItIsBlocked) {
  Job parent = make_job(3);
  parent.result = Result{Result::Kind::exited, 1, 2000};
  write_job_file(paths_.done_file(3), parent);
  Job child = make_job(4);
  child.after = {3};
  write_job_file(paths_.pending_file(4), child);
  const Output logs = capture([&] { return cmd_logs(paths_, 4, true); });
  EXPECT_EQ(logs.code, 1);
  EXPECT_EQ(logs.out, "");
  EXPECT_EQ(logs.err,
            "leslie: job 4 is blocked: job 3 did not end done; cancel it\n");
}

// `clear` cancels the chain of jobs that wait on a failed job, then deletes
// every job of done/. A job whose parent still runs is left alone.
TEST_F(Commands, ClearCancelsBlockedChainsAndEmptiesDone) {
  Job failed = make_job(1);
  failed.result = Result{Result::Kind::exited, 1, 2000};
  write_job_file(paths_.done_file(1), failed);
  Job child = make_job(2);
  child.after = {1};
  write_job_file(paths_.pending_file(2), child);
  Job grandchild = make_job(3);
  grandchild.after = {2};
  write_job_file(paths_.pending_file(3), grandchild);
  write_job_file(paths_.running_file(4, "n01"), started_job(4, 4242));
  Job waits = make_job(5);
  waits.after = {4};
  write_job_file(paths_.pending_file(5), waits);

  // Logs: job 6 succeeded and left only its log; job 4 runs.
  for (const int64_t id : {1, 4, 6}) append(paths_.log_file(id), "out\n");
  append(paths_.worker_log("n01"), "worker\n");

  const Output clear = capture([&] { return cmd_clear(paths_); });
  EXPECT_EQ(clear.code, 0) << clear.err;
  EXPECT_EQ(clear.out,
            "jobs deleted: 3, blocked jobs cancelled: 2, logs deleted: 2\n");
  EXPECT_TRUE(list_job_ids(paths_.done()).empty());
  EXPECT_EQ(list_pending_ids(paths_), std::vector<int64_t>{5});
  EXPECT_TRUE(path_exists(paths_.running_file(4, "n01")));
  EXPECT_FALSE(path_exists(paths_.log_file(1)));
  EXPECT_FALSE(path_exists(paths_.log_file(6)));
  EXPECT_TRUE(path_exists(paths_.log_file(4)));
  EXPECT_TRUE(path_exists(paths_.worker_log("n01")));
}

TEST_F(Commands, LogsFollowWaitsForTheLogAndReadsUntilTheJobEnds) {
  write_node("n01");
  const fs::path running = paths_.running_file(6, "n01");
  write_job_file(running, started_job(6, 4242));
  std::thread job([&] {
    std::this_thread::sleep_for(step_wait);  // The job starts.
    append(paths_.log_file(6), "first\n");
    std::this_thread::sleep_for(step_wait);
    append(paths_.log_file(6), "second\n");
    std::error_code ec;
    fs::rename(running, paths_.done_file(6), ec);  // The job ends.
  });
  const Output logs = capture([&] { return cmd_logs(paths_, 6, true); });
  job.join();
  EXPECT_EQ(logs.code, 0);
  EXPECT_EQ(logs.out, "first\nsecond\n");
}

TEST_F(Commands, LogsFollowEndsWhenTheNodeIsDead) {
  write_dead_node("n01");
  write_job_file(paths_.running_file(7, "n01"), started_job(7, 4242));
  append(paths_.log_file(7), "last words\n");
  const Output logs = capture([&] { return cmd_logs(paths_, 7, true); });
  EXPECT_EQ(logs.code, 0);
  EXPECT_EQ(logs.out, "last words\n");
}

// cancel.

TEST_F(Commands, CancelPendingMovesToDoneAsCancelled) {
  Job pending = make_job(5);
  pending.env = {"SECRET=x"};
  write_job_file(paths_.pending_file(5), pending);
  const Output cancel = capture([&] { return cmd_cancel(paths_, 5); });
  EXPECT_EQ(cancel.code, 0);
  EXPECT_EQ(cancel.out, "cancelled job 5\n");
  EXPECT_FALSE(path_exists(paths_.pending_file(5)));
  const auto job = parse_job(read_text(paths_.done_file(5)));
  ASSERT_TRUE(job.has_value());
  ASSERT_TRUE(job->result.has_value());
  EXPECT_EQ(job->result->kind, Result::Kind::cancelled);
  EXPECT_NEAR(static_cast<double>(job->result->finished_at),
              static_cast<double>(std::time(nullptr)), 5.0);
  EXPECT_EQ(job->args, make_job(5).args);
  EXPECT_TRUE(job->env.empty());
}

TEST_F(Commands, CancelRunningOnDeadNodeOnlyWritesMarker) {
  write_dead_node("n01");
  write_job_file(paths_.running_file(5, "n01"), started_job(5, 4242));
  const Output cancel = capture([&] { return cmd_cancel(paths_, 5); });
  EXPECT_EQ(cancel.code, 0);
  EXPECT_EQ(cancel.out,
            "cancel pending, node unreachable: node n01, process group "
            "4242\n");
  EXPECT_TRUE(path_exists(paths_.running_file(5, "n01")));
  EXPECT_TRUE(path_exists(paths_.cancel_marker(5)));
  EXPECT_FALSE(path_exists(paths_.done_file(5)));
}

TEST_F(Commands, CancelRunningOnUnknownNodeWithoutRecordSaysUnknown) {
  write_job_file(paths_.running_file(5, "n09"), make_job(5));  // No node file.
  const Output cancel = capture([&] { return cmd_cancel(paths_, 5); });
  EXPECT_EQ(cancel.code, 0);
  EXPECT_EQ(cancel.out,
            "cancel pending, node unreachable: node n09, process group "
            "unknown\n");
  EXPECT_TRUE(path_exists(paths_.cancel_marker(5)));
}

TEST_F(Commands, CancelRunningOnLiveNodeWritesMarker) {
  write_node("n01");
  write_job_file(paths_.running_file(5, "n01"), started_job(5, 4242));
  const Output cancel = capture([&] { return cmd_cancel(paths_, 5); });
  EXPECT_EQ(cancel.code, 0);
  EXPECT_EQ(cancel.out, "cancel requested for job 5\n");
  EXPECT_TRUE(path_exists(paths_.running_file(5, "n01")));
  EXPECT_TRUE(path_exists(paths_.cancel_marker(5)));
  EXPECT_EQ(read_text(paths_.cancel_marker(5)), "");
  // A second cancel is fine: the marker is replaced.
  EXPECT_EQ(capture([&] { return cmd_cancel(paths_, 5); }).code, 0);
}

TEST_F(Commands, CancelFinishedJobFails) {
  Job job = make_job(7);
  job.result = Result{Result::Kind::exited, 0, 2000};
  write_job_file(paths_.done_file(7), job);
  const Output cancel = capture([&] { return cmd_cancel(paths_, 7); });
  EXPECT_EQ(cancel.code, 1);
  EXPECT_EQ(cancel.out, "");
  EXPECT_EQ(cancel.err, "leslie: job 7 already finished\n");
  EXPECT_FALSE(path_exists(paths_.cancel_marker(7)));
}

TEST_F(Commands, CancelUnknownIdFails) {
  const Output cancel = capture([&] { return cmd_cancel(paths_, 99); });
  EXPECT_EQ(cancel.code, 1);
  EXPECT_EQ(cancel.out, "");
  EXPECT_EQ(cancel.err, "leslie: no such job: 99\n");
  EXPECT_FALSE(path_exists(paths_.cancel_marker(99)));
}

TEST_F(Commands, CancelCreatesNoFolders) {
  Paths missing;
  missing.home = dir_.path() / "nowhere";
  EXPECT_EQ(capture([&] { return cmd_cancel(missing, 1); }).code, 1);
  EXPECT_FALSE(path_exists(missing.home));
}

TEST_F(Commands, CancelSeveralIdsPrintsOneLineForEach) {
  write_node("n01");
  write_job_file(paths_.pending_file(3), make_job(3));
  write_job_file(paths_.running_file(4, "n01"), started_job(4, 4242));
  const Output cancel = capture([&] { return cmd_cancel_ids(paths_, {4, 3}); });
  EXPECT_EQ(cancel.code, 0);
  EXPECT_EQ(cancel.out, "cancel requested for job 4\ncancelled job 3\n");
  EXPECT_EQ(cancel.err, "");
}

TEST_F(Commands, CancelSeveralIdsGoesOnAfterAFailureAndExitsWithOne) {
  write_job_file(paths_.pending_file(3), make_job(3));
  const Output cancel =
      capture([&] { return cmd_cancel_ids(paths_, {99, 3}); });
  EXPECT_EQ(cancel.code, 1);
  EXPECT_EQ(cancel.out, "cancelled job 3\n");
  EXPECT_EQ(cancel.err, "leslie: no such job: 99\n");
}

TEST_F(Commands, CancelOneIdWithTheListPrintsAsCancelDoes) {
  write_job_file(paths_.pending_file(5), make_job(5));
  const Output cancel = capture([&] { return cmd_cancel_ids(paths_, {5}); });
  EXPECT_EQ(cancel.code, 0);
  EXPECT_EQ(cancel.out, "cancelled job 5\n");
}

TEST_F(Commands, CancelAllCancelsPendingJobsBeforeRunningOnes) {
  write_node("n01");
  // The running job has the lowest ID, so only the order of the phases puts it
  // last.
  write_job_file(paths_.running_file(1, "n01"), started_job(1, 4242));
  write_job_file(paths_.pending_file(7), make_job(7));
  write_job_file(paths_.pending_file(2), make_job(2));
  const Output cancel = capture([&] { return cmd_cancel_all(paths_); });
  EXPECT_EQ(cancel.code, 0);
  EXPECT_EQ(cancel.out,
            "cancelled job 2\ncancelled job 7\ncancel requested for job 1\n"
            "jobs cancelled: 2, cancel requested: 1, node unreachable: 0\n");
  EXPECT_EQ(cancel.err, "");
  EXPECT_TRUE(path_exists(paths_.done_file(2)));
  EXPECT_TRUE(path_exists(paths_.done_file(7)));
  EXPECT_TRUE(path_exists(paths_.cancel_marker(1)));
}

TEST_F(Commands, CancelAllLeavesFinishedFailedAndLostJobsAlone) {
  write_node("n01");
  write_dead_node("n02");
  Job exited = make_job(1);
  exited.result = Result{Result::Kind::exited, 0, 2000};
  write_job_file(paths_.done_file(1), exited);
  Job failed = make_job(2);
  failed.result = Result{Result::Kind::exited, 3, 2000};
  write_job_file(paths_.done_file(2), failed);
  Job lost = make_job(3);
  lost.result = Result{Result::Kind::lost, 0, 2000};
  write_job_file(paths_.done_file(3), lost);
  // LOST in `ls`: a running file on a dead node, and on a node without a file.
  write_job_file(paths_.running_file(4, "n02"), started_job(4, 4242));
  write_job_file(paths_.running_file(5, "n09"), make_job(5));
  const Output cancel = capture([&] { return cmd_cancel_all(paths_); });
  EXPECT_EQ(cancel.code, 0);
  EXPECT_EQ(cancel.out,
            "jobs cancelled: 0, cancel requested: 0, node unreachable: 0\n");
  EXPECT_EQ(cancel.err, "");
  for (const int64_t id : {4, 5}) {
    EXPECT_FALSE(path_exists(paths_.cancel_marker(id)));
  }
  EXPECT_TRUE(path_exists(paths_.running_file(4, "n02")));
  EXPECT_TRUE(path_exists(paths_.running_file(5, "n09")));
  EXPECT_EQ(list_job_ids(paths_.done()), (std::vector<int64_t>{1, 2, 3}));
}

TEST_F(Commands, CancelAllSkipsAJobThatEndedAfterTheListing) {
  write_node("n01");
  // Listed in `pending/` and `running/`, but already in `done/`: the state that
  // a job that ends between the listing and the cancel leaves.
  Job ended = make_job(5);
  ended.result = Result{Result::Kind::exited, 0, 2000};
  write_job_file(paths_.pending_file(5), make_job(5));
  write_job_file(paths_.done_file(5), ended);
  write_job_file(paths_.running_file(6, "n01"), started_job(6, 4242));
  write_job_file(paths_.done_file(6), ended);
  const Output cancel = capture([&] { return cmd_cancel_all(paths_); });
  EXPECT_EQ(cancel.code, 0);
  EXPECT_EQ(cancel.out,
            "jobs cancelled: 0, cancel requested: 0, node unreachable: 0\n");
  EXPECT_EQ(cancel.err, "");
  EXPECT_FALSE(path_exists(paths_.cancel_marker(6)));
}

// A worker claimed job 5 after `pending/` was listed. The dangling link keeps
// the name in the listing while the file is gone, and the job is in `running/`.
// `cancel_job` finds it there, so the later listing of `running/` must skip it.
TEST_F(Commands, CancelAllCountsAJobClaimedAfterTheListingOnce) {
  write_node("n01");
  fs::create_symlink("no-such-file", paths_.pending_file(5));
  write_job_file(paths_.running_file(5, "n01"), started_job(5, 4242));
  const Output cancel = capture([&] { return cmd_cancel_all(paths_); });
  EXPECT_EQ(cancel.code, 0);
  EXPECT_EQ(cancel.out,
            "cancel requested for job 5\n"
            "jobs cancelled: 0, cancel requested: 1, node unreachable: 0\n");
}

TEST_F(Commands, CancelAllOfAnEmptyQueueSucceeds) {
  const Output cancel = capture([&] { return cmd_cancel_all(paths_); });
  EXPECT_EQ(cancel.code, 0);
  EXPECT_EQ(cancel.out,
            "jobs cancelled: 0, cancel requested: 0, node unreachable: 0\n");
}

TEST_F(Commands, CancelAllReportsAFailureAndGoesOn) {
  write_job_file(paths_.pending_file(1), make_job(1));
  std::ofstream(paths_.pending_file(2)) << "not a job\n";
  write_job_file(paths_.pending_file(3), make_job(3));
  const Output cancel = capture([&] { return cmd_cancel_all(paths_); });
  EXPECT_EQ(cancel.code, 1);
  EXPECT_EQ(cancel.out,
            "cancelled job 1\ncancelled job 3\n"
            "jobs cancelled: 2, cancel requested: 0, node unreachable: 0\n");
  EXPECT_EQ(cancel.err,
            "leslie: cannot read " + paths_.done_file(2).string() + "\n");
}

TEST_F(Commands, CancelAllCreatesNoFolders) {
  Paths missing;
  missing.home = dir_.path() / "nowhere";
  EXPECT_EQ(capture([&] { return cmd_cancel_all(missing); }).code, 0);
  EXPECT_FALSE(path_exists(missing.home));
}

// down.

TEST_F(Commands, DownCreatesDrainAndSkipsDeadNodes) {
  write_dead_node("n01");
  const Output down = capture([&] { return cmd_down(paths_); });
  EXPECT_EQ(down.code, 0);
  EXPECT_TRUE(path_exists(paths_.drain()));
  EXPECT_EQ(down.out, "");  // Nothing alive to wait for.
  // Again with DRAIN in place.
  EXPECT_EQ(capture([&] { return cmd_down(paths_); }).code, 0);
}

TEST_F(Commands, DownWaitsForALiveNodeAndSaysWhich) {
  write_node("n01");
  std::thread worker([&] {
    std::this_thread::sleep_for(short_wait);
    std::error_code ec;
    fs::remove(paths_.node_file("n01"), ec);  // The worker has exited.
  });
  const Output down = capture([&] { return cmd_down(paths_); });
  worker.join();
  EXPECT_EQ(down.code, 0);
  EXPECT_EQ(down.out, "waiting for n01\n");
  EXPECT_TRUE(path_exists(paths_.drain()));
}

TEST_F(Commands, DownWithoutAQueueFails) {
  Paths missing;
  missing.home = dir_.path() / "nowhere";
  const Output down = capture([&] { return cmd_down(missing); });
  EXPECT_EQ(down.code, 1);
  EXPECT_EQ(down.err, "leslie: no queue at " + missing.home.string() + "\n");
  EXPECT_FALSE(path_exists(missing.home));
}

}  // namespace
}  // namespace leslie
