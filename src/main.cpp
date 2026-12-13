#include <csignal>
#include <cstddef>
#include <cstdio>
#include <exception>
#include <expected>
#include <print>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include "cli.hpp"
#include "commands.hpp"
#include "fsops.hpp"
#include "queue.hpp"
#include "util.hpp"
#include "worker.hpp"

namespace leslie {
namespace {

// Prints usage_text to stderr.
// Returns 2, the exit status for a wrong command line.
int usage() {
  std::print(stderr, "{}", usage_text);
  return 2;
}

// Gives the path of this binary (the same on every node).
// Returns the absolute path, read from `/proc/self/exe`.
fs::path self() { return fs::read_symlink("/proc/self/exe"); }

// Runs a command that parse_command has read, with one call operator for each
// command. A call operator looks for the queue folders, and for this binary if
// it needs it, only when it runs. So a command never fails for something that
// it does not use.
struct Execute {
  int operator()(const command::Up& up) const {
    return cmd_up(paths_from_env(), up.hosts, self());
  }
  int operator()(const command::Submit& submit) const {
    return cmd_submit(paths_from_env(), submit.request, self());
  }
  int operator()(const command::Ls& ls) const {
    return cmd_ls(paths_from_env(), ls.scope);
  }
  int operator()(const command::Logs& logs) const {
    return cmd_logs(paths_from_env(), logs.id, logs.follow);
  }
  int operator()(const command::Cancel& cancel) const {
    return cancel.all ? cmd_cancel_all(paths_from_env())
                      : cmd_cancel_ids(paths_from_env(), cancel.ids);
  }
  int operator()(const command::Clear&) const {
    return cmd_clear(paths_from_env());
  }
  int operator()(const command::Down&) const {
    return cmd_down(paths_from_env());
  }
  int operator()(const command::RunWorker&) const {
    return run_worker(paths_from_env());
  }
  int operator()(const command::ShowVersion&) const {
    std::println("leslie {}", LESLIE_VERSION);
    return 0;
  }
};

// Runs the command that the arguments name.
// Returns the exit status of the command, or 2 for a wrong command line.
int run(std::span<const std::string> args) {
  const std::expected<Command, std::string> parsed = parse_command(args);
  if (!parsed) {
    if (parsed.error().empty()) return usage();
    print_error("{}", parsed.error());
    return 2;
  }
  return std::visit(Execute{}, *parsed);
}

}  // namespace
}  // namespace leslie

int main(int argc, char** argv) {
  // A parent that ignores SIGCHLD passes that on through exec, and the kernel
  // then reaps every child at once: the waitpid of `up` and `submit` fails
  // with ECHILD. The worker (`run_worker`) relies on the default too.
  std::signal(SIGCHLD, SIG_DFL);
  try {
    const std::span<char* const> raw(argv, static_cast<std::size_t>(argc));
    const auto args =
        std::ranges::to<std::vector<std::string>>(raw | std::views::drop(1));
    return leslie::run(args);
  } catch (const std::exception& e) {
    // fprintf, not print_error: an exception from here would end the program
    // with std::terminate instead of status 1.
    std::fprintf(stderr, "leslie: %s\n", e.what());
    return 1;
  } catch (...) {
    std::fputs("leslie: unknown error\n", stderr);
    return 1;
  }
}
