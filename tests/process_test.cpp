#include "process.hpp"

#include <gtest/gtest.h>
#include <signal.h>

#include <chrono>
#include <cstdio>
#include <string>
#include <vector>

namespace leslie {
namespace {

TEST(RunArgv, ReturnsTheExitStatus) {
  EXPECT_EQ(run_argv({"sh", "-c", "exit 3"}), 3);
  EXPECT_EQ(run_argv({"true"}), 0);
}

TEST(RunArgv, GivesTheProgramNoStdin) {
  EXPECT_EQ(run_argv({"sh", "-c",
                      "test \"$(readlink /proc/self/fd/0)\" = /dev/null"}),
            0);
}

TEST(RunArgv, MissingProgramIs255) {
  EXPECT_EQ(run_argv({"/nonexistent/program"}), 255);
  EXPECT_EQ(run_argv({"no-such-program-leslie"}), 255);
  EXPECT_EQ(run_argv({}), 255);
}

TEST(RunArgv, SignalIs128PlusSignal) {
  EXPECT_EQ(run_argv({"sh", "-c", "kill -KILL $$"}), 128 + SIGKILL);
}

TEST(RunAndCapture, ReturnsTheOutputAndTheStatus) {
  const auto result =
      run_and_capture({"sh", "-c", "echo hi; exit 4"}, std::chrono::seconds(5));
  ASSERT_TRUE(result);
  EXPECT_EQ(result->output, "hi\n");
  EXPECT_EQ(result->status, 4);
  EXPECT_FALSE(result->timed_out);
}

// The `:` stops sh from running `sleep` directly, so the group has two
// members, and both must die for the pipe to close.
TEST(RunAndCapture, KillsTheWholeGroupAtTheDeadline) {
  const auto start = std::chrono::steady_clock::now();
  const auto result =
      run_and_capture({"sh", "-c", "sleep 5; :"}, std::chrono::seconds(1));
  const auto took = std::chrono::steady_clock::now() - start;
  ASSERT_TRUE(result);
  EXPECT_TRUE(result->timed_out);
  EXPECT_EQ(result->status, 128 + SIGKILL);
  EXPECT_LT(took, std::chrono::seconds(4));
}

// The output is at its end at once, and the program runs on: the deadline still
// holds.
TEST(RunAndCapture, KillsAProgramThatClosedItsOutput) {
  const auto start = std::chrono::steady_clock::now();
  const auto result = run_and_capture({"sh", "-c", "exec >&-; sleep 5"},
                                      std::chrono::seconds(1));
  const auto took = std::chrono::steady_clock::now() - start;
  ASSERT_TRUE(result);
  EXPECT_TRUE(result->timed_out);
  EXPECT_EQ(result->status, 128 + SIGKILL);
  EXPECT_LT(took, std::chrono::seconds(4));
}

TEST(RunAndCapture, MissingProgramGivesNothing) {
  EXPECT_FALSE(
      run_and_capture({"no-such-program-leslie"}, std::chrono::seconds(5)));
}

using Args = std::vector<std::string>;

// What `sh` prints for `printf %s <quoted>`.
std::string printf_via_sh(const std::string& quoted) {
  const std::string command = "printf %s " + quoted;
  FILE* const pipe = popen(command.c_str(), "r");
  EXPECT_NE(pipe, nullptr);
  if (pipe == nullptr) return "<popen failed>";
  std::string out;
  char buffer[256];
  while (const size_t n = fread(buffer, 1, sizeof buffer, pipe)) {
    out.append(buffer, n);
  }
  EXPECT_EQ(pclose(pipe), 0);
  return out;
}

TEST(Ssh, ShellQuoteHandlesSpacesAndQuotes) {
  EXPECT_EQ(shell_quote("it's a b"), "'it'\\''s a b'");
  EXPECT_EQ(shell_quote(""), "''");
  EXPECT_EQ(shell_quote("plain"), "'plain'");
  EXPECT_EQ(shell_quote("'"), "''\\'''");
  EXPECT_EQ(shell_quote("a\nb"), "'a\nb'");
}

TEST(Ssh, ShellQuoteSurvivesTheShell) {
  for (const std::string input : {"a b'c\"d$e", "line1\nline2\\n `x` $(y) \\",
                                  "", "'", "''", "*?[a-z] ~ #!"}) {
    EXPECT_EQ(printf_via_sh(shell_quote(input)), input);
  }
}

TEST(Ssh, SshCommandQuotesPaths) {
  EXPECT_EQ(ssh_command("n01", "/h/a b", "/usr/bin/leslie"),
            (Args{"ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10",
                  "n01", "env LESLIE_HOME='/h/a b' '/usr/bin/leslie' worker"}));
  EXPECT_EQ(ssh_command("n02", "/h/it's", "/b/my leslie").back(),
            "env LESLIE_HOME='/h/it'\\''s' '/b/my leslie' worker");
}

TEST(Ssh, IsSafeHostNameRefusesWhatSshWouldMisread) {
  EXPECT_TRUE(is_safe_host_name("n01"));
  EXPECT_TRUE(is_safe_host_name("gpu-1.example.org"));
  for (const char* bad :
       {"", "-oProxyCommand=x", "a b", "a\tb", "a\nb", "a\x7f"}) {
    EXPECT_FALSE(is_safe_host_name(bad)) << "'" << bad << "' was accepted";
  }
}

}  // namespace
}  // namespace leslie
