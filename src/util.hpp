#pragma once

#include <unistd.h>

#include <algorithm>
#include <charconv>
#include <concepts>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <format>
#include <memory>
#include <optional>
#include <print>
#include <ranges>
#include <string>
#include <string_view>
#include <system_error>
#include <type_traits>
#include <utility>
#include <vector>

namespace leslie {

// Small helpers that every part of leslie shares: the process environment,
// output lines (to the user and to the worker log) and text parsing.

// Reads one environment variable of this process.
// Returns the value, which can be empty, or nothing if the variable is not set.
[[nodiscard]] inline std::optional<std::string> get_env(
    const std::string& name) {
  const char* const value = std::getenv(name.c_str());
  if (value == nullptr) return std::nullopt;
  return std::string(value);
}

// Reads one environment variable and treats an empty value as not set.
// Returns the value, or nothing if the variable is not set or is empty.
[[nodiscard]] inline std::optional<std::string> get_env_non_empty(
    const std::string& name) {
  std::optional<std::string> value = get_env(name);
  if (value && value->empty()) value.reset();
  return value;
}

// Copies the whole environment of this process.
// Returns one `NAME=VALUE` string per variable, in the order of the process.
[[nodiscard]] inline std::vector<std::string> current_environment() {
  std::vector<std::string> entries;
  // `environ` ends with a null pointer and has no length, so this is the one
  // place that walks it.
  for (const char* const* entry = environ; *entry != nullptr; ++entry) {
    entries.emplace_back(*entry);
  }
  return entries;
}

// Prints one line to standard output and flushes it, so that a person or a
// script that reads the output sees the line at once.
// `format` is a format string that the compiler checks, as in `std::format`;
// `{}` marks where a value goes.
template <typename... Args>
void say(std::format_string<Args...> format, Args&&... args) {
  std::println(stdout, format, std::forward<Args>(args)...);
  std::fflush(stdout);
}

// Prints `leslie: <message>` and a new line to standard error.
// `format` is a format string that the compiler checks, as in `std::format`.
template <typename... Args>
void print_error(std::format_string<Args...> format, Args&&... args) {
  std::println(stderr, "leslie: {}",
               std::format(format, std::forward<Args>(args)...));
}

// Writes one line to stderr, in one write, so lines of the worker and of its
// children do not mix. A failed write (a full disk or quota) is ignored:
// std::println throws then, and the worker must go on to collect the jobs that
// still run.
inline void log_line(const std::string& line) {
  try {
    std::println(stderr, "{}", line);
  } catch (...) {  // NOLINT(bugprone-empty-catch): nowhere left to report it.
  }
}

// Writes one line of the worker log, after `leslie worker: `.
template <typename... Args>
void log_message(std::format_string<Args...> format, Args&&... args) {
  log_line(std::format("leslie worker: {}",
                       std::format(format, std::forward<Args>(args)...)));
}

// An integer type that `std::from_chars` can read: any integer type except
// `bool`.
template <typename T>
concept ParsableInteger =
    std::integral<T> && !std::same_as<std::remove_cv_t<T>, bool>;

// Reads the whole text as one decimal integer.
//
// The text must be the number and nothing else. A leading space, a leading `+`,
// trailing text, an empty text and a value that does not fit in `T` all give
// nothing. A leading `-` is accepted for a signed `T`.
//
// `T` is the integer type to read, for example `int` or `int64_t`.
//
// Returns the number, or nothing if the text is not exactly one number.
template <ParsableInteger T>
[[nodiscard]] constexpr std::optional<T> parse_whole(
    std::string_view text) noexcept {
  T value{};
  const char* const first = std::to_address(text.begin());
  const char* const end = std::to_address(text.end());
  const auto [ptr, ec] = std::from_chars(first, end, value);
  if (ec != std::errc() || ptr != end) return std::nullopt;
  return value;
}

// The same as parse_whole(text), for a caller that fills a field in place.
// `out` stays as it was if the call fails.
//
// Returns true if the text was exactly one number.
template <ParsableInteger T>
[[nodiscard]] constexpr bool parse_whole(std::string_view text,
                                         T& out) noexcept {
  const std::optional<T> value = parse_whole<T>(text);
  if (value) out = *value;
  return value.has_value();
}

// Cuts blanks off both ends of a text.
// `text` is the text to cut. The result points into it, so `text` must outlive
// the result. `blanks` are the characters to cut: space, tab and carriage
// return by default (so that a file with Windows line ends reads the same).
//
// Returns the text between the first and the last character that is not a
// blank. It is empty if the text holds only blanks.
[[nodiscard]] constexpr std::string_view trim(
    std::string_view text, std::string_view blanks = " \t\r") noexcept {
  const std::size_t first = text.find_first_not_of(blanks);
  if (first == std::string_view::npos) return {};
  return text.substr(first, text.find_last_not_of(blanks) - first + 1);
}

// Cuts a text at every separator.
//
// The parts are views into `text`, so `text` must outlive them. The result is a
// lazy range: loop over it, or pass it to `std::ranges::to`.
//
// An empty text has no parts. Any other text has one part more than it has
// separators, so `"a,"` has the parts `"a"` and `""`.
//
// Returns a range of `std::string_view`, one for each part.
[[nodiscard]] constexpr auto split(std::string_view text, char separator) {
  return text | std::views::split(separator) |
         std::views::transform(
             [](auto part) { return std::string_view(part); });
}

// Cuts a list at every separator, like `split`, but trims each part and drops
// the empty ones. A list such as `"a, ,b"` gives `a` and `b`.
//
// The parts point into `text`, so `text` must outlive them.
//
// Returns the parts, in order.
[[nodiscard]] inline std::vector<std::string_view> split_list(
    std::string_view text, char separator) {
  return std::ranges::to<std::vector<std::string_view>>(
      split(text, separator) |
      std::views::transform([](std::string_view part) { return trim(part); }) |
      std::views::filter([](std::string_view part) { return !part.empty(); }));
}

// The line format of the job file and of the node file: `<key> <value>`, one
// line for each field. In the value, a backslash becomes `\\` and a newline
// becomes `\n`, so a value never spans two lines and arbitrary bytes survive.

// Appends the line `<key> <value>` to `out`.
inline void put_line(std::string& out, std::string_view key,
                     std::string_view value) {
  out += key;
  out += ' ';
  for (const char c : value) {
    if (c == '\\') {
      out += "\\\\";
    } else if (c == '\n') {
      out += "\\n";
    } else {
      out += c;
    }
  }
  out += '\n';
}

// Appends the line `<key> <value>` for a number.
inline void put_line(std::string& out, std::string_view key, int64_t value) {
  put_line(out, key, std::to_string(value));
}

// Reverses the escapes that put_line() writes: `\\` and `\n`.
// Returns the text, or nothing if a backslash is followed by anything else or
// ends the text.
[[nodiscard]] inline std::optional<std::string> unescape_value(
    std::string_view text) {
  std::string out;
  for (std::size_t i = 0; i < text.size(); ++i) {
    if (text[i] != '\\') {
      out += text[i];
      continue;
    }
    ++i;  // The character after the backslash.
    if (i == text.size()) return std::nullopt;
    if (text[i] == '\\') {
      out += '\\';
    } else if (text[i] == 'n') {
      out += '\n';
    } else {
      return std::nullopt;
    }
  }
  return out;
}

// One key of a file that read_fields() reads into a `State`.
template <typename State>
struct Field {
  std::string_view key;
  // Stores the value in `state`. Returns false if the value is bad.
  bool (*read)(State& state, const std::string& value);
};

// Reads text that put_line() wrote, and gives each line to the `Field` of its
// key. A line with no space has an empty value.
//
// `table` is a range of `Field<State>`. A key can repeat: its `read` runs for
// each line.
//
// Returns false for a bad escape, a key that is not in the table, a blank line
// or a `read` that returns false.
template <typename State, typename Table>
[[nodiscard]] bool read_fields(std::string_view text, State& state,
                               const Table& table) {
  while (!text.empty()) {
    const std::string_view line = text.substr(0, text.find('\n'));
    text.remove_prefix(std::min(line.size() + 1, text.size()));
    const std::size_t space = line.find(' ');
    const std::string_view key = line.substr(0, space);
    const std::optional<std::string> value = unescape_value(
        space == std::string_view::npos ? std::string_view()
                                        : line.substr(space + 1));
    const auto field = std::ranges::find(table, key, &Field<State>::key);
    if (!value || field == std::ranges::end(table) ||
        !field->read(state, *value)) {
      return false;
    }
  }
  return true;
}

}  // namespace leslie
