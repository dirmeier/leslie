#pragma once

#include <chrono>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "fsops.hpp"

namespace leslie {

// Runs a program and waits for it.
//
// The program is `argv[0]`, found through `$PATH` unless it has a `/`. Its
// stdin comes from `/dev/null`. Its stdout and stderr are inherited.
//
// Returns the exit status of the program, or 128 plus the signal number if a
// signal ended it, or 255 if it cannot start or `argv` is empty.
int run_argv(const std::vector<std::string>& argv);

// What run_and_capture() saw.
struct Captured {
  // As run_argv(): the exit status, or 128 plus the signal number.
  int status;
  // Everything the program wrote to stdout.
  std::string output;
  // The deadline passed and the program was killed.
  bool timed_out;
};

// Runs a program, collects its stdout, and kills it if it takes too long.
//
// The program is `argv[0]`, found through `$PATH` unless it has a `/`. Its
// stdin and stderr go to `/dev/null`. It runs in its own process group, and the
// deadline kills the whole group with `SIGKILL`. A shell script that has
// started `sleep` therefore cannot keep the pipe open.
//
// `argv` is the program and its arguments.
// `deadline` is how long the whole run may take, until the program has ended.
//
// Returns what the program did, or nothing if it cannot start (for example, it
// is not found) or `argv` is empty.
std::optional<Captured> run_and_capture(const std::vector<std::string>& argv,
                                        std::chrono::seconds deadline);

// Tells whether a host name is safe to hand to ssh.
//
// A safe name is not empty, has no leading `-` (ssh would read an option) and
// has no space or control character.
//
// Returns true if the name is safe.
[[nodiscard]] bool is_safe_host_name(std::string_view host);

// Quotes a text for a POSIX shell.
//
// The result is always in single quotes, and each `'` in the text becomes
// `'\''`.
//
// Returns the quoted text.
std::string shell_quote(std::string_view text);

// Builds the ssh call that starts a worker on a host.
//
// The last element is the remote command line, `env LESLIE_HOME=... binary
// worker`, which any login shell reads. Both paths are quoted for the remote
// shell. The call does not ask for a password and waits at most 10 s to
// connect.
//
// `host` is the host to start the worker on. It must pass is_safe_host_name.
// `home` is the queue folder on that host. It must be an absolute path.
// `binary` is the leslie binary on that host. It must be an absolute path.
//
// Returns the arguments of the call, starting with `ssh`.
std::vector<std::string> ssh_command(std::string_view host,
                                     const fs::path& home,
                                     const fs::path& binary);

}  // namespace leslie
