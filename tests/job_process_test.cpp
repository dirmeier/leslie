#include "job_process.hpp"

#include <gtest/gtest.h>
#include <signal.h>
#include <sys/prctl.h>
#include <unistd.h>

#include <chrono>
#include <fstream>
#include <string>

#include "fsops.hpp"
#include "testing.hpp"

namespace leslie {
namespace {

using std::chrono::seconds;

// A job that ends by itself reports its exit code.
TEST(JobProcess, ForkedJobReportsItsExitCode) {
  HelperGroup helper({"sh", "-c", "exit 3"});
  JobProcess process = JobProcess::forked(1, helper.pid());
  ASSERT_TRUE(wait_until([&] { return !process.running(); }));
  EXPECT_EQ(process.exit_code(), 3);
}

TEST(JobProcess, StopSendsSigtermAndTheCodeIsTheSignal) {
  HelperGroup helper({"sleep", "30"});
  JobProcess process = JobProcess::forked(1, helper.pid());
  EXPECT_TRUE(process.running());
  EXPECT_FALSE(process.exit_code().has_value());
  process.stop(seconds(30));
  ASSERT_TRUE(wait_until([&] { return !process.running(); }));
  EXPECT_EQ(process.exit_code(), 128 + SIGTERM);
}

TEST(JobProcess, StopSendsSigkillAfterTheGraceWhenSigtermIsIgnored) {
  TempDir dir;
  const std::string ready = (dir.path() / "ready").string();
  // The shell and its sleep both ignore SIGTERM.
  HelperGroup helper(
      {"sh", "-c", "trap '' TERM; touch " + ready + "; sleep 30"});
  ASSERT_TRUE(wait_until([&] { return path_exists(ready); }));
  JobProcess process = JobProcess::forked(1, helper.pid());
  process.stop(seconds(0));  // SIGTERM.
  EXPECT_TRUE(process.running());
  process.stop(seconds(0));  // The grace is over: SIGKILL.
  ASSERT_TRUE(wait_until([&] { return !process.running(); }));
  EXPECT_EQ(process.exit_code(), 128 + SIGKILL);
}

TEST(JobProcess, ForkedJobWithAStolenExitStatusHasNoCode) {
  HelperGroup helper({"sh", "-c", "exit 0"});
  helper.reap();  // Somebody else took the status: waitpid says ECHILD.
  JobProcess process = JobProcess::forked(1, helper.pid());
  EXPECT_FALSE(process.running());
  EXPECT_FALSE(process.exit_code().has_value());
}

TEST(JobProcess, InheritedJobRunsWhileTheGroupIsTheJobs) {
  HelperGroup helper({"env", "LESLIE_JOB_ID=7", "sleep", "30"});
  ASSERT_TRUE(
      wait_until([&] { return process_group_has_tag(helper.pid(), 7); }));
  const auto start = process_start_time(helper.pid());
  ASSERT_TRUE(start.has_value());

  // Another job ID and another start time: the group is not this job's.
  JobProcess other = JobProcess::inherited(8, helper.pid(), *start + 1);
  EXPECT_FALSE(other.running());
  other.stop(seconds(0));  // Nothing is sent.
  EXPECT_TRUE(process_group_has_tag(helper.pid(), 7));

  JobProcess process = JobProcess::inherited(7, helper.pid(), *start);
  EXPECT_TRUE(process.running());
  EXPECT_FALSE(process.exit_code().has_value());
  process.stop(seconds(30));
  ASSERT_TRUE(wait_until([&] { return !process.running(); }));
}

// The state letter of /proc/<pid>/stat, or '?' if it cannot be read.
char state_of(pid_t pid) {
  std::ifstream in("/proc/" + std::to_string(pid) + "/stat");
  std::string stat;
  std::getline(in, stat);
  const size_t close = stat.rfind(')');
  return close == std::string::npos || close + 2 >= stat.size()
             ? '?'
             : stat[close + 2];
}

// Waits until `env` has exec'd sleep, which is when the tag shows.
bool wait_for_tag(const HelperGroup& helper, int64_t id) {
  return wait_until([&] { return process_group_has_tag(helper.pid(), id); });
}

TEST(Procfs, TagFound) {
  HelperGroup helper({"env", "LESLIE_JOB_ID=5", "sleep", "5"});
  ASSERT_TRUE(wait_for_tag(helper, 5));
  EXPECT_FALSE(process_group_has_tag(helper.pid(), 6));
}

TEST(Procfs, TagMustMatchExactly) {
  HelperGroup helper({"env", "LESLIE_JOB_ID=55", "sleep", "5"});
  ASSERT_TRUE(wait_for_tag(helper, 55));
  EXPECT_FALSE(process_group_has_tag(helper.pid(), 5));
  EXPECT_FALSE(process_group_has_tag(helper.pid(), 555));
}

TEST(Procfs, TagOfOtherGroupDoesNotCount) {
  HelperGroup tagged({"env", "LESLIE_JOB_ID=5", "sleep", "5"});
  HelperGroup plain({"env", "-i", "/bin/sleep", "5"});
  ASSERT_TRUE(wait_for_tag(tagged, 5));
  EXPECT_FALSE(process_group_has_tag(plain.pid(), 5));
}

TEST(Procfs, GoneGroupHasNoTag) {
  HelperGroup helper({"env", "LESLIE_JOB_ID=5", "sleep", "5"});
  ASSERT_TRUE(wait_for_tag(helper, 5));
  helper.kill();
  helper.reap();
  EXPECT_FALSE(process_group_has_tag(helper.pid(), 5));
}

TEST(Procfs, StartTimeIdentifiesCleanenvLeader) {
  HelperGroup helper({"env", "-i", "/bin/sleep", "5"});
  const auto start = process_start_time(helper.pid());
  ASSERT_TRUE(start.has_value());
  // No process of this group ever carries the tag.
  EXPECT_FALSE(process_group_has_tag(helper.pid(), 5));
  EXPECT_TRUE(group_is_ours(helper.pid(), 5, *start));
  EXPECT_FALSE(group_is_ours(helper.pid(), 5, *start + 1));
}

TEST(Procfs, TagKeepsGroupWhenStartTimeIsWrong) {
  HelperGroup helper({"env", "LESLIE_JOB_ID=5", "sleep", "5"});
  ASSERT_TRUE(wait_for_tag(helper, 5));
  const auto start = process_start_time(helper.pid());
  ASSERT_TRUE(start.has_value());
  EXPECT_TRUE(group_is_ours(helper.pid(), 5, *start + 1));
  EXPECT_FALSE(group_is_ours(helper.pid(), 6, *start + 1));
}

TEST(Procfs, ProcessStartTimeOfZombieIsNullopt) {
  HelperGroup helper({"true"});
  ASSERT_TRUE(wait_until([&] { return state_of(helper.pid()) == 'Z'; }));
  EXPECT_FALSE(process_start_time(helper.pid()).has_value());
  helper.reap();
  EXPECT_FALSE(process_start_time(helper.pid()).has_value());
}

TEST(Procfs, ProcessStartTimeOfSelfIsStable) {
  const auto first = process_start_time(getpid());
  ASSERT_TRUE(first.has_value());
  EXPECT_GT(*first, 0);
  EXPECT_EQ(process_start_time(getpid()), first);
  EXPECT_FALSE(process_start_time(0).has_value());
  EXPECT_FALSE(process_start_time(-1).has_value());
}

// Restores the name of the process when the test ends.
class ScopedProcessName {
public:
  ScopedProcessName() { prctl(PR_GET_NAME, old_); }
  ~ScopedProcessName() { prctl(PR_SET_NAME, old_); }
  ScopedProcessName(const ScopedProcessName&) = delete;
  ScopedProcessName& operator=(const ScopedProcessName&) = delete;

private:
  char old_[16] = {};
};

TEST(Procfs, StartTimeParsesNameWithParenthesisAndSpaces) {
  const auto before = process_start_time(getpid());
  ASSERT_TRUE(before.has_value());
  const ScopedProcessName restore;
  // A first ')' would put the state at "Z" and the fields off by four.
  ASSERT_EQ(prctl(PR_SET_NAME, "a) Z 1 2 3 (b"), 0);
  EXPECT_EQ(process_start_time(getpid()), before);
}

TEST(Procfs, GroupIsOursRejectsLowGroupIds) {
  // Process 1 exists and has a start time, so only the check can say no.
  const auto init_start = process_start_time(1);
  ASSERT_TRUE(init_start.has_value());
  EXPECT_FALSE(group_is_ours(1, 1, *init_start));
  EXPECT_FALSE(group_is_ours(0, 1, 0));
  EXPECT_FALSE(group_is_ours(-1, 1, 0));
  EXPECT_FALSE(process_group_has_tag(0, 1));
  EXPECT_FALSE(process_group_has_tag(1, 1));
  EXPECT_FALSE(process_group_has_tag(-1, 1));
}

TEST(Procfs, ReadBootIdIsNotEmpty) {
  const std::string id = read_boot_id();
  EXPECT_FALSE(id.empty());
  EXPECT_EQ(id.find_first_of(" \t\r\n"), std::string::npos) << id;
  EXPECT_EQ(read_boot_id(), id);
}

}  // namespace
}  // namespace leslie
