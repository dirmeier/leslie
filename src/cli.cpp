#include "cli.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <format>
#include <optional>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <variant>
#include <vector>

#include "util.hpp"

namespace leslie {
namespace {

// The error for an argument before `--` that is not an option of `submit`.
std::string unexpected_argument(const std::string& argument) {
  if (argument.starts_with('-')) {
    return std::format("unknown option '{}'", argument);
  }
  return std::format("unexpected argument '{}' before '--'", argument);
}

// Reads the number after the option `args[i]`, and moves `i` to it.
std::expected<int, std::string> read_option_number(
    const std::vector<std::string>& args, size_t& i) {
  const std::string& option = args[i];
  if (++i == args.size()) {
    return std::unexpected(std::format("{} needs a number", option));
  }
  const std::optional<int> value = parse_whole<int>(args[i]);
  if (!value) {
    return std::unexpected(
        std::format("{} needs a number, got '{}'", option, args[i]));
  }
  return *value;
}

}  // namespace

std::expected<SubmitRequest, std::string> parse_submit(
    const std::vector<std::string>& args) {
  std::optional<int> gpus;
  std::optional<int> cpus;
  std::optional<std::vector<int64_t>> after;
  size_t i = 0;
  for (; i < args.size() && args[i] != "--"; ++i) {
    const std::string& option = args[i];
    if (option == "--after") {
      if (after) return std::unexpected("--after given twice");
      if (++i == args.size()) {
        return std::unexpected("--after needs a list of job IDs");
      }
      after.emplace();
      for (const std::string_view text : split(args[i], ',')) {
        const auto id = parse_id(text);
        if (!id) return std::unexpected(id.error());
        after->push_back(*id);
      }
      if (after->empty()) {
        return std::unexpected("--after needs a list of job IDs");
      }
      continue;
    }
    if (option != "--gpus" && option != "--cpus") {
      return std::unexpected(unexpected_argument(option));
    }
    std::optional<int>& number = option == "--gpus" ? gpus : cpus;
    if (number) return std::unexpected(std::format("{} given twice", option));
    const auto value = read_option_number(args, i);
    if (!value) return std::unexpected(value.error());
    number = *value;
  }
  if (i == args.size()) {
    return std::unexpected("missing '--' before the command");
  }
  SubmitRequest request{.gpus = gpus.value_or(0),
                        .cpus = cpus.value_or(1),
                        .command = {},
                        .after = after.value_or(std::vector<int64_t>{})};
  request.command.assign(args.begin() + static_cast<std::ptrdiff_t>(i) + 1,
                         args.end());
  if (request.command.empty()) {
    return std::unexpected("no command given after '--'");
  }
  return request;
}

std::expected<int64_t, std::string> parse_id(std::string_view text) {
  // parse_whole takes a leading '-', but a negative number is below 1.
  const std::optional<int64_t> id = parse_whole<int64_t>(text);
  if (!id || *id < 1) {
    return std::unexpected(std::format("not a job id: '{}'", text));
  }
  return *id;
}

namespace {

using Parsed = std::expected<Command, std::string>;
using Rest = std::span<const std::string>;

// The error for a command line that needs the usage text, not a message.
std::unexpected<std::string> usage_error() {
  return std::unexpected(std::string());
}

// Reads the arguments of `up`: `[--hosts a,b]`.
Parsed parse_up(Rest rest) {
  if (rest.empty()) return command::Up{};
  if (rest.size() == 2 && rest[0] == "--hosts") {
    return command::Up{split_hosts(rest[1])};
  }
  return usage_error();
}

// Reads the arguments of a command that takes none. `C` is the command.
template <typename C>
Parsed parse_no_arguments(Rest rest) {
  if (!rest.empty()) return usage_error();
  return C{};
}

Parsed parse_submit_command(Rest rest) {
  return parse_submit({rest.begin(), rest.end()})
      .transform([](SubmitRequest request) -> Command {
        return command::Submit{std::move(request)};
      });
}

// Reads the arguments of `ls`: `[-a | --active]`. The two flags exclude each
// other.
Parsed parse_ls(Rest rest) {
  if (rest.empty()) return command::Ls{.scope = LsScope::recent};
  if (rest.size() == 1 && rest[0] == "-a") {
    return command::Ls{.scope = LsScope::all};
  }
  if (rest.size() == 1 && rest[0] == "--active") {
    return command::Ls{.scope = LsScope::active};
  }
  return usage_error();
}

// The job ID that `ids` must hold alone.
std::expected<int64_t, std::string> parse_one_id(Rest ids) {
  if (ids.size() != 1) return usage_error();
  return parse_id(ids[0]);
}

// `-f` can stand anywhere and more than once. Any other argument is an ID.
Parsed parse_logs(Rest rest) {
  constexpr std::string_view follow_flag = "-f";
  const bool follow = std::ranges::contains(rest, follow_flag);
  const std::vector<std::string> ids =
      rest | std::views::filter([follow_flag](const std::string& arg) {
        return arg != follow_flag;
      }) |
      std::ranges::to<std::vector>();
  return parse_one_id(ids).transform([follow](int64_t id) -> Command {
    return command::Logs{.id = id, .follow = follow};
  });
}

// `--all` stands alone. Otherwise every argument is an ID, and there is one at
// least.
Parsed parse_cancel(Rest rest) {
  constexpr std::string_view all_flag = "--all";
  if (rest.empty()) return usage_error();
  if (std::ranges::contains(rest, all_flag)) {
    if (rest.size() > 1) return usage_error();
    return command::Cancel{.ids = {}, .all = true};
  }
  command::Cancel cancel;
  for (const std::string& text : rest) {
    const auto id = parse_id(text);
    if (!id) return std::unexpected(id.error());
    cancel.ids.push_back(*id);
  }
  return cancel;
}

// A name and the function that reads the arguments after it.
struct Entry {
  std::string_view name;
  Parsed (*parse)(Rest);
};

constexpr std::array commands{
    Entry{"up", parse_up},
    Entry{"submit", parse_submit_command},
    Entry{"ls", parse_ls},
    Entry{"logs", parse_logs},
    Entry{"cancel", parse_cancel},
    Entry{"clear", parse_no_arguments<command::Clear>},
    Entry{"down", parse_no_arguments<command::Down>},
    Entry{"worker", parse_no_arguments<command::RunWorker>},
    Entry{"--version", parse_no_arguments<command::ShowVersion>},
};

}  // namespace

std::expected<Command, std::string> parse_command(
    std::span<const std::string> args) {
  if (args.empty()) return usage_error();
  const auto entry = std::ranges::find(commands, args[0], &Entry::name);
  if (entry == commands.end()) return usage_error();
  return entry->parse(args.subspan(1));
}

std::vector<std::string> split_hosts(std::string_view comma_list) {
  return std::ranges::to<std::vector<std::string>>(split_list(comma_list, ','));
}

}  // namespace leslie
