#include "ls_view.hpp"

#include <fcntl.h>
#include <gtest/gtest.h>
#include <sys/stat.h>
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
#include <utility>
#include <vector>

#include "fsops.hpp"
#include "job.hpp"
#include "node.hpp"
#include "queue.hpp"
#include "testing.hpp"

namespace leslie {
namespace {

const char* const header = "ID  STATE    GPUS  CPUS  NODE  AGE   COMMAND\n";

// Re-reads $TZ once the test has put the old value back.
struct TzResync {
  ~TzResync() { tzset(); }
};

Result exited(int code) {
  return Result{
      .kind = Result::Kind::exited, .exit_code = code, .finished_at = 2000};
}

Result ended(Result::Kind kind) {
  return Result{.kind = kind, .exit_code = 0, .finished_at = 2000};
}

Record started(int64_t at) {
  return Record{.gpus = {},
                .cores = {0},
                .pgid = 100,
                .started_at = at,
                .leader_start = 1,
                .boot_id = "boot"};
}

Job make_job(int64_t id, std::vector<std::string> args = {"python", "run.py"}) {
  Job job;
  job.id = id;
  job.cwd = "/work";
  job.gpus = 1;
  job.cpus = 2;
  job.submitted_at = 1000;
  job.args = std::move(args);
  return job;
}

// The modification time of a node file: fresh, so the worker counts as alive.
int64_t fresh() { return std::time(nullptr); }

// The modification time of a node file that has not changed for too long: its
// worker counts as dead.
int64_t stale() { return fresh() - (dead_after_seconds + 20); }

// Writes a time of day as `HH:MM` in the local time zone, the way `ls` does.
// `file` is the file whose modification time to write.
std::string clock_text(const fs::path& file) {
  struct stat st{};
  EXPECT_EQ(stat(file.c_str(), &st), 0);
  tm local{};
  localtime_r(&st.st_mtime, &local);
  char text[8] = "";
  strftime(text, sizeof text, "%H:%M", &local);
  return text;
}

// Reads the table that `ls` printed, as one (ID, state) pair for each job. The
// lines after the table start with a count and the word `job` or `jobs`.
std::vector<std::pair<int64_t, std::string>> rows(const std::string& text) {
  std::istringstream lines(text);
  std::string line;
  std::getline(lines, line);  // The header.
  std::vector<std::pair<int64_t, std::string>> out;
  while (std::getline(lines, line)) {
    std::istringstream words(line);
    int64_t id = 0;
    std::string state;
    words >> id >> state;
    if (state == "job" || state == "jobs") break;
    out.emplace_back(id, state);
  }
  return out;
}

std::vector<int64_t> ids(const std::string& text) {
  std::vector<int64_t> out;
  for (const auto& [id, state] : rows(text)) out.push_back(id);
  return out;
}

class LsView : public testing::Test {
protected:
  LsView() {
    paths_.home = dir_.path() / "home";
    init_dirs(paths_);
  }

  // Writes nodes/<host>, last changed at `mtime` (see fresh() and stale()).
  void write_node(const std::string& host, int64_t mtime) {
    NodeInfo node{};
    node.host = host;
    node.pid = 1234;
    node.cores = {0};
    ASSERT_TRUE(replace_file(paths_.tmp(), paths_.node_file(host),
                             serialize_node(node)));
    const timespec when = {.tv_sec = mtime, .tv_nsec = 0};
    const timespec times[2] = {when, when};
    ASSERT_EQ(utimensat(AT_FDCWD, paths_.node_file(host).c_str(), times, 0), 0);
  }

  void put(const fs::path& file, const Job& job) {
    ASSERT_TRUE(replace_file(paths_.tmp(), file, serialize_job(job)));
  }
  void put_pending(const Job& job) { put(paths_.pending_file(job.id), job); }
  void put_running(Job job, const std::string& host) {
    if (!job.record) job.record = started(1500);
    put(paths_.running_file(job.id, host), job);
  }
  void put_done(Job job, std::optional<Result> result) {
    job.result = result;
    put(paths_.done_file(job.id), job);
  }

  // What `ls` prints for the queue. Job files say 1000, 1500 and 2000, so the
  // default `now` makes the ages 1h, 51m and 43m.
  std::string ls(bool all = false, int64_t now = 4600) {
    return render_ls(paths_, all ? LsScope::all : LsScope::recent, now);
  }

  // What `ls --active` prints for the queue.
  std::string ls_active(int64_t now = 4600) {
    return render_ls(paths_, LsScope::active, now);
  }

  TempDir dir_;
  Paths paths_;
};

TEST_F(LsView, DerivesStates) {
  write_node("up", fresh());
  write_node("gone", stale());
  put_pending(make_job(1));
  put_running(make_job(2, {"python", "two.py"}), "up");
  put_running(make_job(3), "gone");
  put_running(make_job(4), "nowhere");
  Job unrecorded = make_job(5);  // Claimed, not started yet, on a live node.
  put(paths_.running_file(5, "up"), unrecorded);
  put_done(make_job(6), exited(0));
  put_done(make_job(7), exited(3));
  put_done(make_job(8), ended(Result::Kind::cancelled));
  put_done(make_job(9), std::nullopt);
  put_done(make_job(10), ended(Result::Kind::lost));
  // Not jobs: a cancel marker, a corrupt file and a stray name.
  std::ofstream(paths_.cancel_marker(2)) << "";
  std::ofstream(paths_.pending_file(11)) << "not a job file\n";
  std::ofstream(paths_.done() / "notes.txt") << "hello\n";

  const std::string table =
      "ID  STATE      GPUS  CPUS  NODE     AGE   COMMAND\n"
      "1   pending    1     2     -        1h    python run.py\n"
      "2   running    1     2     up       51m   python two.py\n"
      "3   LOST       1     2     gone     51m   python run.py\n"
      "4   LOST       1     2     nowhere  51m   python run.py\n"
      "5   running    1     2     up       1h    python run.py\n"
      "6   done       1     2     -        43m   python run.py\n"
      "7   failed     1     2     -        43m   python run.py\n"
      "8   cancelled  1     2     -        43m   python run.py\n"
      "9   cancelled  1     2     -        1h    python run.py\n"
      "10  LOST       1     2     -        43m   python run.py\n";
  const std::string summary =
      "1 job lost: node gone stopped answering at " +
      clock_text(paths_.node_file("gone")) +
      "\n"
      "1 job lost: node nowhere has no node file\n"
      "1 job lost: its worker stopped or restarted before the job ended\n";
  EXPECT_EQ(ls(), table + summary);
}

TEST_F(LsView, ActiveShowsOnlyPendingRunningAndLostJobs) {
  write_node("up", fresh());
  write_node("gone", stale());
  put_pending(make_job(1));
  put_running(make_job(2, {"python", "two.py"}), "up");
  put_running(make_job(3), "gone");
  put_done(make_job(4), exited(0));
  put_done(make_job(5), exited(3));
  put_done(make_job(6), ended(Result::Kind::cancelled));
  put_done(make_job(7), ended(Result::Kind::lost));

  EXPECT_EQ(ls_active(),
            "ID  STATE    GPUS  CPUS  NODE  AGE   COMMAND\n"
            "1   pending  1     2     -     1h    python run.py\n"
            "2   running  1     2     up    51m   python two.py\n"
            "3   LOST     1     2     gone  51m   python run.py\n"
            "7   LOST     1     2     -     43m   python run.py\n"
            "1 job lost: node gone stopped answering at " +
                clock_text(paths_.node_file("gone")) +
                "\n"
                "1 job lost: its worker stopped or restarted before the job "
                "ended\n");
}

// A lost job that ended long ago is not among the 20 finished jobs that `ls`
// reads, but `ls --active` still shows it.
TEST_F(LsView, ActiveReadsAllOfDoneForLostJobs) {
  for (int64_t id = 2; id <= 30; ++id) put_done(make_job(id), exited(0));
  put_done(make_job(1), ended(Result::Kind::lost));
  fs::last_write_time(paths_.done_file(1),
                      fs::file_time_type::clock::now() - std::chrono::hours(9));

  EXPECT_FALSE(std::ranges::contains(ids(ls()), 1));
  EXPECT_EQ(ids(ls_active()), std::vector<int64_t>{1});
}

// A job that a worker moved to done/ while `ls` scanned has finished, so
// `--active` drops it. A job seen in running/ and in pending/ stays.
TEST_F(LsView, ActiveDropsAJobSeenAgainInDone) {
  write_node("up", fresh());
  put_pending(make_job(5));
  put_done(make_job(5), exited(0));
  put_pending(make_job(7));
  put_running(make_job(7), "up");

  EXPECT_EQ(ids(ls_active()), std::vector<int64_t>{7});
}

TEST_F(LsView, ActiveOfAnEmptyQueueIsTheHeader) {
  put_done(make_job(1), exited(0));
  EXPECT_EQ(ls_active(), header);
}

TEST_F(LsView, KeepsTheLaterFolderForOneId) {
  write_node("up", fresh());
  // A job seen in two folders was moved while we listed: the later is newer.
  put_pending(make_job(5));
  put_done(make_job(5), exited(0));
  put_pending(make_job(7));
  put_running(make_job(7), "up");

  EXPECT_EQ(ls(),
            "ID  STATE    GPUS  CPUS  NODE  AGE   COMMAND\n"
            "5   done     1     2     -     43m   python run.py\n"
            "7   running  1     2     up    51m   python run.py\n");
}

TEST_F(LsView, IgnoresAFileWhoseIdDiffersFromItsName) {
  put_pending(make_job(1));
  put(paths_.pending_file(2), make_job(3));
  EXPECT_EQ(ls(),
            "ID  STATE    GPUS  CPUS  NODE  AGE   COMMAND\n"
            "1   pending  1     2     -     1h    python run.py\n");
}

TEST_F(LsView, CutsFinishedToTwenty) {
  write_node("up", fresh());
  for (int64_t id = 11; id <= 35; ++id) {
    put_done(make_job(id), id == 13 ? ended(Result::Kind::lost) : exited(0));
  }
  // Waiting, running and lost jobs are never cut, however old their ID.
  put_pending(make_job(4));
  put_pending(make_job(40));
  put_running(make_job(41), "up");
  put_running(make_job(2), "nowhere");

  // Of the 25 finished jobs (one of them lost) the newest 20 stay: 16 to 35.
  std::vector<int64_t> want = {2, 4, 40, 41};
  for (int64_t id = 16; id <= 35; ++id) want.push_back(id);
  std::ranges::sort(want);
  const std::string cut = ls();
  EXPECT_EQ(ids(cut), want);
  EXPECT_NE(cut.find("\n2   LOST "), std::string::npos) << cut;

  const std::string everything = ls(true);
  EXPECT_EQ(ids(everything).size(), 29u);
  EXPECT_TRUE(std::ranges::is_sorted(ids(everything)));
  EXPECT_NE(everything.find("\n13  LOST "), std::string::npos) << everything;
}

// Job 1 runs for days, and jobs 2 to 25 finish meanwhile: the files in done/
// hold the time each job ended, and the newest 20 are by that time.
TEST_F(LsView, KeepsTheJobsThatEndedLastNotTheHighestIds) {
  const auto base = fs::file_time_type::clock::now() - std::chrono::hours(100);
  for (int64_t id = 1; id <= 25; ++id) {
    put_done(make_job(id), exited(0));
    const auto ended = id == 1 ? base + std::chrono::hours(50)
                               : base + std::chrono::seconds(id);
    fs::last_write_time(paths_.done_file(id), ended);
  }
  // The late job and the 19 that ended after job 6: 7 to 25.
  std::vector<int64_t> want = {1};
  for (int64_t id = 7; id <= 25; ++id) want.push_back(id);
  EXPECT_EQ(ids(ls()), want);
}

TEST_F(LsView, OfAnEmptyQueueIsTheHeader) {
  EXPECT_EQ(ls(), header);
  Paths missing;
  missing.home = dir_.path() / "nowhere";
  EXPECT_EQ(render_ls(missing, LsScope::all, 4600), header);
  EXPECT_FALSE(path_exists(missing.home));
}

TEST_F(LsView, FormatAgeUnits) {
  EXPECT_EQ(format_age(0), "0s");
  EXPECT_EQ(format_age(45), "45s");
  EXPECT_EQ(format_age(59), "59s");
  EXPECT_EQ(format_age(60), "1m");
  EXPECT_EQ(format_age(12 * 60 + 59), "12m");
  EXPECT_EQ(format_age(3599), "59m");
  EXPECT_EQ(format_age(3600), "1h");
  EXPECT_EQ(format_age(2 * 3600 + 5), "2h");
  EXPECT_EQ(format_age(86399), "23h");
  EXPECT_EQ(format_age(86400), "1d");
  EXPECT_EQ(format_age(3 * 86400 + 7), "3d");
  EXPECT_EQ(format_age(-5), "0s");  // Clocks of two hosts can disagree.
}

TEST_F(LsView, RenderLsHasColumns) {
  const int64_t now = 100000;
  write_node("n01", fresh());
  write_node("n02", stale());
  Job running = make_job(41, {"python", "train.py", "--lr", "0.1"});
  running.gpus = 1;
  running.cpus = 8;
  running.record = started(now - 12 * 60);
  put_running(running, "n01");
  Job pending = make_job(42, {"python", "big.py"});
  pending.gpus = 4;
  pending.cpus = 32;
  pending.submitted_at = now - 3 * 60;
  put_pending(pending);
  Job lost = make_job(43, {"python", "run.py"});
  lost.gpus = 2;
  lost.cpus = 16;
  lost.record = started(now - 2 * 3600);
  put_running(lost, "n02");

  EXPECT_EQ(ls(false, now),
            "ID  STATE    GPUS  CPUS  NODE  AGE   COMMAND\n"
            "41  running  1     8     n01   12m   python train.py --lr 0.1\n"
            "42  pending  4     32    -     3m    python big.py\n"
            "43  LOST     2     16    n02   2h    python run.py\n"
            "1 job lost: node n02 stopped answering at " +
                clock_text(paths_.node_file("n02")) + "\n");
}

TEST_F(LsView, RenderLsColumnsGrowForLongValues) {
  const int64_t now = 5000000;
  Result cancelled = ended(Result::Kind::cancelled);
  cancelled.finished_at = now - 400;
  put_done(make_job(100, {"run"}), cancelled);
  Job small = make_job(7, {"x"});
  small.submitted_at = now - 30;
  put_pending(small);

  EXPECT_EQ(ls(false, now),
            "ID   STATE      GPUS  CPUS  NODE  AGE   COMMAND\n"
            "7    pending    1     2     -     30s   x\n"
            "100  cancelled  1     2     -     6m    run\n");
}

TEST_F(LsView, RenderLsColumnsGrowForLongHosts) {
  const int64_t now = 5000000;
  write_node("gpu-node-17", fresh());
  Job hosted = make_job(1, {"y"});
  hosted.record = started(now - 90);
  put_running(hosted, "gpu-node-17");

  EXPECT_EQ(ls(false, now),
            "ID  STATE    GPUS  CPUS  NODE         AGE   COMMAND\n"
            "1   running  1     2     gpu-node-17  1m    y\n");
}

TEST_F(LsView, RenderLsTakesTheAgeFromTheLatestEvent) {
  const int64_t now = 10000;
  write_node("n", fresh());
  // Each job was submitted 2 hours ago.
  Job waiting = make_job(1, {"a"});
  waiting.submitted_at = now - 7200;
  put_pending(waiting);
  Job running = make_job(2, {"a"});
  running.submitted_at = now - 7200;
  running.record = started(now - 600);
  put_running(running, "n");
  Job finished = make_job(3, {"a"});
  finished.submitted_at = now - 7200;
  finished.record = started(now - 600);
  Result result = exited(0);
  result.finished_at = now - 60;
  put_done(finished, result);

  EXPECT_EQ(ls(false, now),
            "ID  STATE    GPUS  CPUS  NODE  AGE   COMMAND\n"
            "1   pending  1     2     -     2h    a\n"
            "2   running  1     2     n     10m   a\n"
            "3   done     1     2     -     1m    a\n");
}

TEST_F(LsView, RenderLsKeepsEachJobOnOneLine) {
  put_pending(make_job(1, {"echo",
                           "a\tb\nc\x1b[2Jd\x7f"
                           "e",
                           "f"}));
  // Nor does the text end in spaces.
  put_pending(make_job(2, {"", "x\x01"}));
  put_pending(make_job(3, {""}));
  EXPECT_EQ(ls(false, 1000),
            "ID  STATE    GPUS  CPUS  NODE  AGE   COMMAND\n"
            "1   pending  1     2     -     0s    echo a b c [2Jd e f\n"
            "2   pending  1     2     -     0s     x\n"
            "3   pending  1     2     -     0s\n");
}

TEST_F(LsView, LostSummaryNamesNode) {
  write_node("n02", stale());
  put_running(make_job(43), "n02");
  put_pending(make_job(44));
  const std::string text = ls();
  EXPECT_TRUE(text.ends_with("1 job lost: node n02 stopped answering at " +
                             clock_text(paths_.node_file("n02")) + "\n"))
      << text;
}

TEST_F(LsView, LostSummaryCountsPerNodeThenTheRest) {
  const TzResync resync;
  const ScopedEnv tz("TZ");
  setenv("TZ", "UTC", 1);
  tzset();
  write_node("n02", 1700000000);  // 22:13:20 UTC.
  write_node("n03", fresh());
  put_running(make_job(1), "n02");
  put_done(make_job(2), ended(Result::Kind::lost));
  put_running(make_job(3), "n02");
  put_running(make_job(4), "ghost");
  put_running(make_job(5), "n03");
  put_done(make_job(6), ended(Result::Kind::cancelled));
  put_done(make_job(7), ended(Result::Kind::lost));

  const std::string text = ls();
  EXPECT_TRUE(text.ends_with(
      "1 job lost: node ghost has no node file\n"
      "2 jobs lost: node n02 stopped answering at 22:13\n"
      "2 jobs lost: its worker stopped or restarted before the job ended\n"))
      << text;
}

TEST_F(LsView, NothingLostMeansNoSummary) {
  write_node("n02", fresh());
  put_running(make_job(1), "n02");
  EXPECT_EQ(ls(),
            "ID  STATE    GPUS  CPUS  NODE  AGE   COMMAND\n"
            "1   running  1     2     n02   51m   python run.py\n");
}

TEST_F(LsView, StateNamesAreTheWordsLsPrints) {
  write_node("up", fresh());
  write_node("gone", stale());
  put_pending(make_job(1));
  put_running(make_job(2), "up");
  put_running(make_job(3), "gone");
  put_done(make_job(4), exited(0));
  put_done(make_job(5), exited(1));
  put_done(make_job(6), ended(Result::Kind::cancelled));
  const std::vector<std::pair<int64_t, std::string>> want = {
      {1, "pending"}, {2, "running"}, {3, "LOST"},
      {4, "done"},    {5, "failed"},  {6, "cancelled"},
  };
  EXPECT_EQ(rows(ls()), want);
}

// The child of a parent that will never be `done` is blocked. One whose parent
// waits, runs or is done stays pending.
TEST_F(LsView, BlockedWhenAParentEndedBadly) {
  write_node("up", fresh());
  write_node("gone", stale());
  put_pending(make_job(1));
  put_running(make_job(2), "up");
  put_running(make_job(3), "gone");
  put_done(make_job(4), exited(0));
  put_done(make_job(5), exited(1));
  put_done(make_job(6), ended(Result::Kind::cancelled));
  put_done(make_job(7), ended(Result::Kind::lost));
  for (int64_t parent = 1; parent <= 7; ++parent) {
    Job child = make_job(10 + parent);
    child.after = {parent};
    put_pending(child);
  }
  Job two_parents = make_job(20);
  two_parents.after = {4, 5};
  put_pending(two_parents);

  const std::vector<std::pair<int64_t, std::string>> children = {
      {11, "pending"}, {12, "pending"}, {13, "blocked"}, {14, "pending"},
      {15, "blocked"}, {16, "blocked"}, {17, "blocked"}, {20, "blocked"},
  };
  auto all = rows(ls());
  std::erase_if(all, [](const auto& row) { return row.first < 10; });
  EXPECT_EQ(all, children);
  auto active = rows(ls_active());
  std::erase_if(active, [](const auto& row) { return row.first < 10; });
  EXPECT_EQ(active, children);
}

// A failed parent that is not among the 20 finished jobs `ls` reads still
// blocks its child.
TEST_F(LsView, BlockedByAnOldParent) {
  put_done(make_job(1), exited(1));
  fs::last_write_time(paths_.done_file(1),
                      fs::file_time_type::clock::now() - std::chrono::hours(9));
  for (int64_t id = 2; id <= 30; ++id) put_done(make_job(id), exited(0));
  Job child = make_job(31);
  child.after = {1};
  put_pending(child);

  const auto all = rows(ls());
  EXPECT_FALSE(std::ranges::contains(ids(ls()), 1));
  ASSERT_FALSE(all.empty());
  EXPECT_EQ(all.back(), (std::pair<int64_t, std::string>{31, "blocked"}));
}

}  // namespace
}  // namespace leslie
