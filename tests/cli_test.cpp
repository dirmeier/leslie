#include "cli.hpp"

#include <gtest/gtest.h>

#include <cstdint>
#include <ranges>
#include <string>
#include <variant>
#include <vector>

namespace leslie {
namespace {

using Args = std::vector<std::string>;

// The text of the error, or "<ok>" if `args` parsed.
std::string submit_error(const Args& args) {
  const auto request = parse_submit(args);
  return request ? "<ok>" : request.error();
}

TEST(Cli, ParseSubmitDefaults) {
  const auto request = parse_submit({"--", "sleep", "1"});
  ASSERT_TRUE(request) << request.error();
  EXPECT_EQ(request->gpus, 0);
  EXPECT_EQ(request->cpus, 1);
  EXPECT_EQ(request->command, (Args{"sleep", "1"}));
}

TEST(Cli, ParseSubmitFull) {
  const auto request =
      parse_submit({"--gpus", "2", "--cpus", "8", "--", "python", "t.py"});
  ASSERT_TRUE(request) << request.error();
  EXPECT_EQ(request->gpus, 2);
  EXPECT_EQ(request->cpus, 8);
  EXPECT_EQ(request->command, (Args{"python", "t.py"}));
}

TEST(Cli, ParseSubmitOptionsInEitherOrder) {
  const auto request = parse_submit({"--cpus", "8", "--gpus", "2", "--", "x"});
  ASSERT_TRUE(request) << request.error();
  EXPECT_EQ(request->gpus, 2);
  EXPECT_EQ(request->cpus, 8);
}

TEST(Cli, ParseSubmitKeepsOneOptionDefault) {
  const auto gpus = parse_submit({"--gpus", "3", "--", "x"});
  ASSERT_TRUE(gpus) << gpus.error();
  EXPECT_EQ(gpus->gpus, 3);
  EXPECT_EQ(gpus->cpus, 1);
  const auto cpus = parse_submit({"--cpus", "3", "--", "x"});
  ASSERT_TRUE(cpus) << cpus.error();
  EXPECT_EQ(cpus->gpus, 0);
  EXPECT_EQ(cpus->cpus, 3);
}

TEST(Cli, ParseSubmitCommandIsVerbatim) {
  const auto request = parse_submit(
      {"--gpus", "1", "--", "run", "--gpus", "9", "--", "-x", "", "a b"});
  ASSERT_TRUE(request) << request.error();
  EXPECT_EQ(request->gpus, 1);
  EXPECT_EQ(request->cpus, 1);
  EXPECT_EQ(request->command,
            (Args{"run", "--gpus", "9", "--", "-x", "", "a b"}));
}

TEST(Cli, ParseSubmitLeavesNegativeNumbersToSubmitJob) {
  const auto request = parse_submit({"--gpus", "-1", "--", "x"});
  ASSERT_TRUE(request) << request.error();
  EXPECT_EQ(request->gpus, -1);
}

TEST(Cli, ParseSubmitErrors) {
  EXPECT_EQ(submit_error({"--foo", "--", "x"}), "unknown option '--foo'");
  EXPECT_EQ(submit_error({"--gpus", "1", "x"}),
            "unexpected argument 'x' before '--'");
  EXPECT_EQ(submit_error({"--gpus", "1"}), "missing '--' before the command");
  EXPECT_EQ(submit_error({"--gpus", "1", "--"}), "no command given after '--'");
  EXPECT_EQ(submit_error({"--gpus", "abc", "--", "x"}),
            "--gpus needs a number, got 'abc'");
}

TEST(Cli, ParseSubmitMissingDashes) {
  EXPECT_EQ(submit_error({}), "missing '--' before the command");
  EXPECT_EQ(submit_error({"--cpus", "2"}), "missing '--' before the command");
}

TEST(Cli, ParseSubmitNoCommand) {
  EXPECT_EQ(submit_error({"--"}), "no command given after '--'");
}

TEST(Cli, ParseSubmitOptionValueMissing) {
  EXPECT_EQ(submit_error({"--gpus"}), "--gpus needs a number");
  EXPECT_EQ(submit_error({"--cpus"}), "--cpus needs a number");
  EXPECT_EQ(submit_error({"--cpus", "2", "--gpus"}), "--gpus needs a number");
}

TEST(Cli, ParseSubmitOptionValueNotANumber) {
  EXPECT_EQ(submit_error({"--cpus", "abc", "--", "x"}),
            "--cpus needs a number, got 'abc'");
  EXPECT_EQ(submit_error({"--gpus", "--", "x"}),
            "--gpus needs a number, got '--'");
  for (const char* bad :
       {"", " 1", "1 ", "+1", "1x", "1.5", "0x10", "99999999999"}) {
    EXPECT_EQ(submit_error({"--gpus", bad, "--", "x"}),
              std::string("--gpus needs a number, got '") + bad + "'");
  }
}

TEST(Cli, ParseSubmitOptionTwice) {
  EXPECT_EQ(submit_error({"--gpus", "1", "--gpus", "2", "--", "x"}),
            "--gpus given twice");
  EXPECT_EQ(submit_error({"--cpus", "1", "--cpus", "2", "--", "x"}),
            "--cpus given twice");
}

TEST(Cli, ParseSubmitAfter) {
  const auto none = parse_submit({"--", "x"});
  ASSERT_TRUE(none) << none.error();
  EXPECT_TRUE(none->after.empty());
  const auto one = parse_submit({"--after", "4", "--", "x"});
  ASSERT_TRUE(one) << one.error();
  EXPECT_EQ(one->after, (std::vector<int64_t>{4}));
  const auto two = parse_submit({"--gpus", "1", "--after", "4,5", "--", "x"});
  ASSERT_TRUE(two) << two.error();
  EXPECT_EQ(two->after, (std::vector<int64_t>{4, 5}));
  EXPECT_EQ(two->gpus, 1);
}

TEST(Cli, ParseSubmitAfterErrors) {
  EXPECT_EQ(submit_error({"--after"}), "--after needs a list of job IDs");
  EXPECT_EQ(submit_error({"--after", "", "--", "x"}),
            "--after needs a list of job IDs");
  EXPECT_EQ(submit_error({"--after", "x", "--", "x"}), "not a job id: 'x'");
  EXPECT_EQ(submit_error({"--after", "0", "--", "x"}), "not a job id: '0'");
  EXPECT_EQ(submit_error({"--after", "4,", "--", "x"}), "not a job id: ''");
  EXPECT_EQ(submit_error({"--after", "1", "--after", "2", "--", "x"}),
            "--after given twice");
}

TEST(Cli, ParseSubmitUnknownOptionAndBareWord) {
  EXPECT_EQ(submit_error({"--gpus=2", "--", "x"}), "unknown option '--gpus=2'");
  EXPECT_EQ(submit_error({"-g", "2", "--", "x"}), "unknown option '-g'");
  EXPECT_EQ(submit_error({"-", "--", "x"}), "unknown option '-'");
  EXPECT_EQ(submit_error({"sleep", "1"}),
            "unexpected argument 'sleep' before '--'");
}

TEST(Cli, ParseIdAcceptsDigits) {
  EXPECT_EQ(parse_id("12"), 12);
  EXPECT_EQ(parse_id("1"), 1);
  EXPECT_EQ(parse_id("007"), 7);
  EXPECT_EQ(parse_id("9223372036854775807"), INT64_MAX);
}

TEST(Cli, ParseIdRejectsText) {
  for (const char* bad :
       {"0", "000", "-1", "+1", "12x", "x12", " 12", "12 ", "", "1.5",
        "9223372036854775808", "99999999999999999999"}) {
    const auto id = parse_id(bad);
    ASSERT_FALSE(id) << "'" << bad << "' was accepted";
    EXPECT_EQ(id.error(), std::string("not a job id: '") + bad + "'");
  }
}

TEST(Cli, SplitHostsDropsEmpty) {
  EXPECT_EQ(split_hosts("a,,b"), (Args{"a", "b"}));
  EXPECT_EQ(split_hosts(",a,"), (Args{"a"}));
  EXPECT_TRUE(split_hosts("").empty());
  EXPECT_TRUE(split_hosts(" , ,\t").empty());
}

TEST(Cli, SplitHostsTrimsAndKeepsOrder) {
  EXPECT_EQ(split_hosts(" n02 ,\tn01,n03\t"), (Args{"n02", "n01", "n03"}));
  EXPECT_EQ(split_hosts("n01,n01"), (Args{"n01", "n01"}));
  EXPECT_EQ(split_hosts("n 1"), (Args{"n 1"}));
}

// The command that `args` reads, as the type `C`. The test fails if `args` is
// wrong or names another command.
template <typename C>
C parse_as(const Args& args) {
  const auto command = parse_command(args);
  EXPECT_TRUE(command.has_value()) << "error: '" << command.error() << "'";
  const C* const value = command ? std::get_if<C>(&*command) : nullptr;
  EXPECT_NE(value, nullptr) << "wrong command";
  return value != nullptr ? *value : C{};
}

// The words of a command line, for a failure message.
std::string words(const Args& args) {
  return std::ranges::to<std::string>(args | std::views::join_with(' '));
}

// The message for `args`, "" for the usage text, or "<ok>" if they parsed.
std::string command_error(const Args& args) {
  const auto command = parse_command(args);
  return command ? "<ok>" : command.error();
}

TEST(ParseCommand, ReadsTheCommandsWithNoArguments) {
  parse_as<command::Down>({"down"});
  parse_as<command::RunWorker>({"worker"});
  parse_as<command::ShowVersion>({"--version"});
}

TEST(ParseCommand, ReadsUpWithOptionalHosts) {
  EXPECT_TRUE(parse_as<command::Up>({"up"}).hosts.empty());
  EXPECT_EQ(parse_as<command::Up>({"up", "--hosts", "n01, n02,,n03"}).hosts,
            (Args{"n01", "n02", "n03"}));
}

TEST(ParseCommand, ReadsSubmitIntoARequest) {
  const SubmitRequest request =
      parse_as<command::Submit>({"submit", "--gpus", "1", "--cpus", "4", "--",
                                 "sh", "-c", "echo --", "-f"})
          .request;
  EXPECT_EQ(request.gpus, 1);
  EXPECT_EQ(request.cpus, 4);
  EXPECT_EQ(request.command, (Args{"sh", "-c", "echo --", "-f"}));
}

TEST(ParseCommand, NamesABadSubmit) {
  EXPECT_EQ(command_error({"submit"}), "missing '--' before the command");
  EXPECT_EQ(command_error({"submit", "--cpus"}), "--cpus needs a number");
}

TEST(ParseCommand, ReadsLs) {
  EXPECT_EQ(parse_as<command::Ls>({"ls"}).scope, LsScope::recent);
  EXPECT_EQ(parse_as<command::Ls>({"ls", "-a"}).scope, LsScope::all);
  EXPECT_EQ(parse_as<command::Ls>({"ls", "--active"}).scope, LsScope::active);
}

TEST(ParseCommand, ReadsTheIdAndTheFollowFlagOfLogsInAnyOrder) {
  for (const Args& line : {Args{"logs", "7"}, Args{"logs", "007"}}) {
    const auto logs = parse_as<command::Logs>(line);
    EXPECT_EQ(logs.id, 7);
    EXPECT_FALSE(logs.follow);
  }
  for (const Args& line : {Args{"logs", "7", "-f"}, Args{"logs", "-f", "7"},
                           Args{"logs", "-f", "7", "-f"}}) {
    const auto logs = parse_as<command::Logs>(line);
    EXPECT_EQ(logs.id, 7);
    EXPECT_TRUE(logs.follow);
  }
}

TEST(ParseCommand, ReadsTheIdsOfCancel) {
  const auto one = parse_as<command::Cancel>({"cancel", "12"});
  EXPECT_EQ(one.ids, (std::vector<int64_t>{12}));
  EXPECT_FALSE(one.all);
  const auto several = parse_as<command::Cancel>({"cancel", "3", "1", "3"});
  EXPECT_EQ(several.ids, (std::vector<int64_t>{3, 1, 3}));
  EXPECT_FALSE(several.all);
}

TEST(ParseCommand, ReadsCancelAll) {
  const auto all = parse_as<command::Cancel>({"cancel", "--all"});
  EXPECT_TRUE(all.all);
  EXPECT_TRUE(all.ids.empty());
}

TEST(ParseCommand, AsksForTheUsageTextOnAWrongCommandLine) {
  for (const Args& line : {
           Args{},
           Args{"bogus"},
           Args{"--version", "x"},
           Args{"down", "now"},
           Args{"worker", "now"},
           Args{"ls", "-x"},
           Args{"ls", "-a", "-a"},
           Args{"ls", "-a", "--active"},
           Args{"ls", "--active", "-a"},
           Args{"ls", "--active", "--active"},
           Args{"up", "now"},
           Args{"up", "--hosts"},
           Args{"up", "--hosts", "a", "b"},
           Args{"logs"},
           Args{"logs", "1", "2"},
           Args{"logs", "-f"},
           Args{"cancel"},
           Args{"cancel", "--all", "1"},
           Args{"cancel", "1", "--all"},
           Args{"cancel", "--all", "--all"},
       }) {
    EXPECT_EQ(command_error(line), "") << "for '" << words(line) << "'";
  }
}

TEST(ParseCommand, NamesABadJobId) {
  EXPECT_EQ(command_error({"logs", "abc"}), "not a job id: 'abc'");
  EXPECT_EQ(command_error({"logs", "0", "-f"}), "not a job id: '0'");
  EXPECT_EQ(command_error({"cancel", "-f"}), "not a job id: '-f'");
  EXPECT_EQ(command_error({"cancel", "1", "x", "2"}), "not a job id: 'x'");
  EXPECT_EQ(command_error({"cancel", "1", "-f"}), "not a job id: '-f'");
}

}  // namespace
}  // namespace leslie
