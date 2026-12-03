#include "util.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <ranges>
#include <string>
#include <string_view>
#include <vector>

#include "testing.hpp"

namespace leslie {
namespace {

TEST(Environment, GetEnvTellsUnsetFromEmpty) {
  const ScopedEnv restore("LESLIE_TEST_VAR");
  unsetenv("LESLIE_TEST_VAR");
  EXPECT_EQ(get_env("LESLIE_TEST_VAR"), std::nullopt);
  setenv("LESLIE_TEST_VAR", "", 1);
  EXPECT_EQ(get_env("LESLIE_TEST_VAR"), std::string());
  setenv("LESLIE_TEST_VAR", "a b", 1);
  EXPECT_EQ(get_env("LESLIE_TEST_VAR"), std::string("a b"));
}

TEST(Environment, GetEnvNonEmptyTreatsEmptyAsUnset) {
  const ScopedEnv restore("LESLIE_TEST_VAR");
  unsetenv("LESLIE_TEST_VAR");
  EXPECT_EQ(get_env_non_empty("LESLIE_TEST_VAR"), std::nullopt);
  setenv("LESLIE_TEST_VAR", "", 1);
  EXPECT_EQ(get_env_non_empty("LESLIE_TEST_VAR"), std::nullopt);
  setenv("LESLIE_TEST_VAR", "x", 1);
  EXPECT_EQ(get_env_non_empty("LESLIE_TEST_VAR"), std::string("x"));
}

TEST(Environment, CurrentEnvironmentListsNameValueEntries) {
  const ScopedEnv restore("LESLIE_TEST_VAR");
  setenv("LESLIE_TEST_VAR", "v=1", 1);
  const std::vector<std::string> entries = current_environment();
  EXPECT_TRUE(
      std::ranges::contains(entries, std::string("LESLIE_TEST_VAR=v=1")));
}

TEST(Output, SayPrintsOneLineToStdout) {
  testing::internal::CaptureStdout();
  say("job {} on {}", 7, "gpu01");
  EXPECT_EQ(testing::internal::GetCapturedStdout(), "job 7 on gpu01\n");
}

TEST(Output, ErrorPrintsThePrefixToStderr) {
  testing::internal::CaptureStderr();
  print_error("no such job: {}", 9);
  EXPECT_EQ(testing::internal::GetCapturedStderr(), "leslie: no such job: 9\n");
}

TEST(Output, ErrorKeepsBracesInAValue) {
  testing::internal::CaptureStderr();
  print_error("{}", std::string("a {b} c"));
  EXPECT_EQ(testing::internal::GetCapturedStderr(), "leslie: a {b} c\n");
}

// The parsers are constexpr, so the compiler checks the main cases itself.
static_assert(parse_whole<int>("42") == 42);
static_assert(parse_whole<int>("-7") == -7);
static_assert(!parse_whole<int>(""));
static_assert(!parse_whole<int>(" 1"));
static_assert(!parse_whole<int>("+1"));
static_assert(!parse_whole<int>("1 "));
static_assert(!parse_whole<unsigned>("-1"));
static_assert(!parse_whole<int8_t>("200"));
static_assert(trim("  a b \t\r") == "a b");
static_assert(trim(" \t").empty());

constexpr int count_parts(std::string_view text, char separator) {
  int count = 0;
  for ([[maybe_unused]] const std::string_view part : split(text, separator)) {
    ++count;
  }
  return count;
}
static_assert(count_parts("", ',') == 0);
static_assert(count_parts("a", ',') == 1);
static_assert(count_parts("a,", ',') == 2);
static_assert(count_parts("a,,b", ',') == 3);

TEST(Split, GivesViewsIntoTheText) {
  const std::string_view text = "ab,,c";
  const auto parts =
      std::ranges::to<std::vector<std::string_view>>(split(text, ','));
  EXPECT_EQ(parts, (std::vector<std::string_view>{"ab", "", "c"}));
  EXPECT_EQ(parts.front().data(), text.data());
}

TEST(Split, CutsAtANulCharacter) {
  const auto parts = std::ranges::to<std::vector<std::string_view>>(
      split(std::string_view("A=1\0B=2", 7), '\0'));
  EXPECT_EQ(parts, (std::vector<std::string_view>{"A=1", "B=2"}));
}

TEST(SplitList, TrimsAndDropsEmptyParts) {
  EXPECT_EQ(split_list(" a , ,b\t", ','),
            (std::vector<std::string_view>{"a", "b"}));
  EXPECT_TRUE(split_list("", ',').empty());
}

TEST(ParseWhole, ReadsExactlyOneNumber) {
  EXPECT_EQ(parse_whole<int64_t>("9223372036854775807"),
            INT64_C(9223372036854775807));
  EXPECT_EQ(parse_whole<int64_t>("9223372036854775808"), std::nullopt);
  EXPECT_EQ(parse_whole<int>("12x"), std::nullopt);
  EXPECT_EQ(parse_whole<int>("x12"), std::nullopt);
}

TEST(ParseWhole, FillsTheFieldOnlyOnSuccess) {
  int value = 5;
  EXPECT_FALSE(parse_whole("abc", value));
  EXPECT_EQ(value, 5);
  EXPECT_TRUE(parse_whole("17", value));
  EXPECT_EQ(value, 17);
}

TEST(Trim, CutsBothEndsAndTakesOwnBlanks) {
  EXPECT_EQ(trim("\tgpu01 \r"), "gpu01");
  EXPECT_EQ(trim("x--", "-"), "x");
  EXPECT_EQ(trim(""), "");
}

// A table for the tests of the line codec: `text` keeps every `t` line,
// `count` is how many `n` lines were read, and `n` refuses a negative number.
struct Lines {
  std::vector<std::string> text;
  int count = 0;
};

const auto line_fields = std::to_array<Field<Lines>>({
    {"t",
     [](Lines& lines, const std::string& value) {
       lines.text.push_back(value);
       return true;
     }},
    {"n",
     [](Lines& lines, const std::string& value) {
       ++lines.count;
       return parse_whole<int>(value).value_or(-1) >= 0;
     }},
});

TEST(LineCodec, PutLineEscapesBackslashAndNewline) {
  std::string out;
  put_line(out, "t", "a\\b\nc");
  put_line(out, "n", int64_t{-7});
  EXPECT_EQ(out, "t a\\\\b\\nc\nn -7\n");
}

TEST(LineCodec, ReadFieldsReturnsWhatPutLineWrote) {
  const std::vector<std::string> values = {
      "", " ", "a b", "\\", "\\n", "\n", "x\n\ny\\", "tab\t", "\xff\x01"};
  std::string text;
  for (const std::string& v : values) put_line(text, "t", v);
  Lines lines;
  ASSERT_TRUE(read_fields(text, lines, line_fields));
  EXPECT_EQ(lines.text, values);
}

TEST(LineCodec, ReadFieldsTakesALineWithoutSpaceAsAnEmptyValue) {
  Lines lines;
  ASSERT_TRUE(read_fields("t\nt x", lines, line_fields));
  EXPECT_EQ(lines.text, (std::vector<std::string>{"", "x"}));
}

TEST(LineCodec, ReadFieldsRefusesWhatItCannotRead) {
  for (const char* bad : {"x 1\n", "\n", "t a\n\n", "t a\\\n", "t a\\x\n",
                          "t a\\", "n -1\n", "n x\n", "T a\n"}) {
    Lines lines;
    EXPECT_FALSE(read_fields(bad, lines, line_fields)) << "for '" << bad << "'";
  }
}

TEST(LineCodec, ReadFieldsStopsAtTheFirstBadLine) {
  Lines lines;
  EXPECT_FALSE(read_fields("n 1\nn -1\nn 2\n", lines, line_fields));
  EXPECT_EQ(lines.count, 2);
  Lines empty;
  EXPECT_TRUE(read_fields("", empty, line_fields));
}

}  // namespace
}  // namespace leslie
