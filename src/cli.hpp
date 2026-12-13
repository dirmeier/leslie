#pragma once

#include <cstdint>
#include <expected>
#include <span>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include "lifecycle.hpp"
#include "ls_view.hpp"

namespace leslie {

// Reads the arguments of `leslie submit`.
//
// The form is `[--gpus N] [--cpus M] -- command...`. The two options come in
// either order and at most once each. The command follows the first `--`
// verbatim, so a later `--` belongs to the command. The defaults are 0 GPUs and
// 1 CPU. A number is all decimal digits with an optional leading `-`. A
// negative value passes here and submit_job refuses it.
//
// `args` are the arguments after the word `submit`.
//
// Returns the request, or a message for the user if the arguments are wrong.
[[nodiscard]] std::expected<SubmitRequest, std::string> parse_submit(
    const std::vector<std::string>& args);

// Reads a job ID that the user typed.
//
// The text is decimal digits only, from 1 to INT64_MAX. Leading zeros are
// accepted, so `007` is 7.
//
// Returns the ID, or the message `not a job id: '<text>'`.
[[nodiscard]] std::expected<int64_t, std::string> parse_id(
    std::string_view text);

// The commands of the command line, one type for each. A command holds what the
// user typed for it, already checked.
namespace command {

// `leslie up [--hosts a,b]`. No hosts means this host only.
struct Up {
  std::vector<std::string> hosts;
};

// `leslie submit ...`. The arguments are read by parse_submit.
struct Submit {
  SubmitRequest request;
};

// `leslie ls [-a | --active]`.
struct Ls {
  LsScope scope = LsScope::recent;
};

// `leslie logs ID [-f]`.
struct Logs {
  int64_t id = 0;
  bool follow = false;
};

// `leslie cancel ID [ID...]` or `leslie cancel --all`. With `all`, `ids` is
// empty: `--all` never comes with IDs.
struct Cancel {
  std::vector<int64_t> ids;
  bool all = false;
};

// `leslie clear`.
struct Clear {};

// `leslie down`.
struct Down {};

// `leslie worker`: the worker process that `up` starts.
struct RunWorker {};

// `leslie --version`.
struct ShowVersion {};

}  // namespace command

// One of the commands.
using Command =
    std::variant<command::Up, command::Submit, command::Ls, command::Logs,
                 command::Cancel, command::Clear, command::Down,
                 command::RunWorker, command::ShowVersion>;

// The text that `leslie` prints for a wrong command line.
inline constexpr std::string_view usage_text =
    "usage: leslie <command> [arguments]\n"
    "  up [--hosts a,b]                     start the workers\n"
    "  submit [--gpus N] [--cpus M] [--after ID,...] -- CMD\n"
    "                                       queue a job and print its ID\n"
    "  ls [-a | --active]                   list the jobs\n"
    "  logs ID [-f]                         print or follow the log of a job\n"
    "  cancel ID [ID...]                    cancel jobs\n"
    "  cancel --all                         cancel every pending and running "
    "job\n"
    "  clear                                delete the failed, cancelled and "
    "lost "
    "jobs\n"
    "  down                                 stop the workers once idle\n"
    "  --version\n";

// Reads the command line.
//
// `args` is the command line without the program name. The first argument names
// the command, and the table in cli.cpp maps each name to the function that
// reads the rest. Nothing runs and nothing is created here.
//
// Returns the command. If the command line is wrong, it returns the message for
// the user, or an empty string if the user needs the usage text instead.
[[nodiscard]] std::expected<Command, std::string> parse_command(
    std::span<const std::string> args);

// Cuts a comma-separated list of hosts into host names.
//
// It cuts at `,`, trims spaces and tabs around each part and drops empty parts.
// It keeps the order. It checks nothing else: see is_safe_host_name.
//
// Returns the host names, in the order of the list.
std::vector<std::string> split_hosts(std::string_view comma_list);

}  // namespace leslie
