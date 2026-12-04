#include "hostlock.hpp"

#include <fcntl.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <sys/wait.h>
#include <unistd.h>

#include <array>
#include <cerrno>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <print>
#include <string>
#include <system_error>
#include <utility>

#include "util.hpp"

namespace leslie {
namespace {

// Moves a descriptor above stderr, so that `detach`, which redirects 0, 1 and
// 2, never overwrites it.
// `fd` is the descriptor. An empty one passes through.
//
// Returns the new descriptor. If the move fails, it is empty with errno set,
// and the old descriptor is closed.
FileDescriptor move_above_stdio(FileDescriptor fd) {
  if (!fd || fd.get() > STDERR_FILENO) return fd;
  return FileDescriptor(fcntl(fd.get(), F_DUPFD_CLOEXEC, STDERR_FILENO + 1));
}

// Writes `<what>: <the text of err>` to stderr, then ends the process with
// status 1.
[[noreturn]] void fail(const std::string& what, int err) {
  std::println(stderr, "{}: {}", what, std::generic_category().message(err));
  _exit(1);
}

// Waits for the middle process of detach().
// Returns true if it exited with status 0.
bool middle_process_succeeded(pid_t middle) {
  int status = 0;
  const pid_t waited =
      retry_on_eintr([&] { return waitpid(middle, &status, 0); });
  return waited == middle && WIFEXITED(status) && WEXITSTATUS(status) == 0;
}

// Runs in the middle process: starts a new session and forks the daemon. The
// middle process exits; only the daemon returns. It gets stdin from
// `null_fd` and stdout and stderr to `log_fd`. The lock socket, inherited
// through both forks, stays open. This touches no stdio, and exits with status
// 1 if a step fails.
void become_daemon(const FileDescriptor& null_fd,
                   const FileDescriptor& log_fd) {
  if (setsid() < 0) _exit(1);
  const pid_t daemon = fork();
  if (daemon < 0) _exit(1);
  if (daemon > 0) _exit(0);
  if (dup2(null_fd.get(), STDIN_FILENO) < 0 ||
      dup2(log_fd.get(), STDOUT_FILENO) < 0 ||
      dup2(log_fd.get(), STDERR_FILENO) < 0) {
    _exit(1);
  }
}

}  // namespace

std::optional<HostLock> HostLock::acquire(std::string_view name) {
  sockaddr_un addr{};
  // sun_path[0] stays NUL: that makes the name abstract.
  if (name.size() > sizeof(addr.sun_path) - 1) return std::nullopt;
  addr.sun_family = AF_UNIX;
  std::memcpy(addr.sun_path + 1, name.data(), name.size());
  FileDescriptor socket = move_above_stdio(
      FileDescriptor(::socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0)));
  if (!socket) return std::nullopt;
  const socklen_t len = offsetof(sockaddr_un, sun_path) + 1 + name.size();
  if (bind(socket.get(), reinterpret_cast<const sockaddr*>(&addr), len) != 0) {
    return std::nullopt;
  }
  return HostLock(std::move(socket));
}

std::string host_lock_name() {
  std::string name = std::format("leslie-{}", getuid());
  if (const auto suffix = get_env_non_empty("LESLIE_LOCK_SUFFIX")) {
    name += std::format("-{}", *suffix);
  }
  return name;
}

std::string local_host_name() {
  std::array<char, 256> name{};  // HOST_NAME_MAX is 64 on Linux.
  if (gethostname(name.data(), name.size()) != 0) return "";
  name.back() = '\0';
  return name.data();
}

bool detach(const fs::path& log) {
  // Opened before the first fork, so that a failure reaches the caller.
  FileDescriptor null_fd = move_above_stdio(
      FileDescriptor(::open("/dev/null", O_RDONLY | O_CLOEXEC)));
  if (!null_fd) fail("leslie: cannot open /dev/null", errno);
  FileDescriptor log_fd = move_above_stdio(FileDescriptor(
      ::open(log.c_str(), O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC, 0600)));
  if (!log_fd) {
    fail(std::format("leslie: cannot open worker log '{}'", log.string()),
         errno);
  }

  const pid_t middle = fork();
  if (middle < 0) fail("leslie: cannot detach: fork failed", errno);
  if (middle == 0) {
    become_daemon(null_fd, log_fd);
    return true;
  }
  // The first parent.
  null_fd.reset();
  log_fd.reset();
  if (!middle_process_succeeded(middle)) {
    fputs("leslie: cannot detach\n", stderr);
    _exit(1);
  }
  return false;
}

}  // namespace leslie
