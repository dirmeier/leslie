#pragma once

#include <optional>
#include <string>
#include <string_view>
#include <utility>

#include "file_descriptor.hpp"
#include "fsops.hpp"

namespace leslie {

// The lock that allows one worker per host.
//
// The holder owns a name bound as an abstract Unix socket (SOCK_CLOEXEC, never
// listening). The kernel frees the name when the last process that has the
// socket open exits, so no stale lock stays behind.
//
// The class is move-only. The destructor closes the socket.
class HostLock {
public:
  // Binds a name.
  //
  // The socket's file descriptor is always above 2, so detach() cannot
  // overwrite it when it redirects stdin, stdout and stderr.
  //
  // Returns the lock, or nothing if the name is taken (another worker runs), is
  // longer than 107 bytes, or the socket cannot be made.
  static std::optional<HostLock> acquire(std::string_view name);

private:
  explicit HostLock(FileDescriptor socket) : socket_(std::move(socket)) {}

  FileDescriptor socket_;  // Closing it frees the name; the class is move-only.
};

// Builds the name of the lock of this user on this host.
//
// The name is `leslie-<uid>`, plus `-<suffix>` when `$LESLIE_LOCK_SUFFIX` is
// set and not empty (for tests only). It has no `$LESLIE_HOME` in it: there is
// one queue per user and host.
//
// Returns the name, for HostLock::acquire().
std::string host_lock_name();

// Reads the name of this host, as gethostname() gives it. It is `<host>`
// everywhere in the queue folders.
// Returns the host name, or an empty string if gethostname() fails.
std::string local_host_name();

// Turns the calling process into a daemon.
//
// It forks, calls `setsid`, forks again, and then sets stdin to `/dev/null` and
// appends stdout and stderr to `log` (mode 0600).
//
// The caller must hold its HostLock before the call. The lock socket stays open
// in the daemon. The copies in the parents close when they exit or when the
// caller destroys its HostLock.
//
// A failure (open of `/dev/null` or `log`, fork, setsid) writes one line to
// stderr and exits the process with status 1, so that the caller sees it.
//
// `log` is the file that receives stdout and stderr of the daemon.
//
// Returns false in the first parent, after the middle process has exited, and
// true in the daemon.
[[nodiscard]] bool detach(const fs::path& log);

}  // namespace leslie
