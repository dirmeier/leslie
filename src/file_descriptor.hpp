#pragma once

#include <fcntl.h>
#include <sys/types.h>
#include <unistd.h>

#include <array>
#include <cerrno>
#include <concepts>
#include <cstddef>
#include <expected>
#include <filesystem>
#include <functional>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <type_traits>
#include <utility>

namespace leslie {

// The error of the system call that has just failed.
// Returns `errno` as a portable error code. Call it right after the failing
// call, before anything else can change `errno`.
[[nodiscard]] inline std::error_code last_error() noexcept {
  return {errno, std::generic_category()};
}

// Runs a system call again for as long as a signal interrupts it.
//
// A call that returns a negative number and sets `errno` to `EINTR` was cut
// short by a signal and has done nothing, so the right answer is to call it
// again. It allocates nothing, so a forked child may use it.
//
// `Call` is a callable with no arguments that returns a signed integer, such as
// `[&] { return ::read(fd, buffer, size); }`.
//
// Returns the first result that is not an `EINTR` failure. On a failure,
// `errno` still holds the cause.
template <std::invocable Call>
  requires std::signed_integral<std::invoke_result_t<Call>>
std::invoke_result_t<Call> retry_on_eintr(Call&& call) {
  for (;;) {
    const auto result = std::invoke(call);
    if (result >= 0 || errno != EINTR) return result;
  }
}

// Owns one POSIX file descriptor (a file, a pipe or a socket) and closes it
// when the object goes away.
//
// The class can be moved but not copied, so exactly one object owns a
// descriptor at any time. An object that owns nothing holds -1.
class FileDescriptor {
public:
  // Makes an object that owns nothing.
  constexpr FileDescriptor() noexcept = default;

  // Takes ownership of `fd`.
  // `fd` is an open descriptor, or a negative number for "none" (the result of
  // a call that failed).
  explicit constexpr FileDescriptor(int fd) noexcept : fd_(fd) {}

  // Takes the descriptor of `other`, which owns nothing afterwards.
  constexpr FileDescriptor(FileDescriptor&& other) noexcept
      : fd_(other.release()) {}

  // Closes the descriptor that this object owns, then takes the one of `other`,
  // which owns nothing afterwards.
  FileDescriptor& operator=(FileDescriptor&& other) noexcept {
    if (this != &other) reset(other.release());
    return *this;
  }

  FileDescriptor(const FileDescriptor&) = delete;
  FileDescriptor& operator=(const FileDescriptor&) = delete;

  // Closes the descriptor. `errno` keeps the value it had before.
  ~FileDescriptor() { reset(); }

  // Opens a file and retries when a signal interrupts the call.
  // `flags` are the flags of open(2), for example `O_RDONLY | O_CLOEXEC`.
  // `mode` is the permissions of a file that `flags` may create.
  //
  // Returns the open descriptor, or the error of open(2).
  [[nodiscard]] static std::expected<FileDescriptor, std::error_code> open_file(
      const std::filesystem::path& path, int flags, mode_t mode = 0) {
    const int fd =
        retry_on_eintr([&] { return ::open(path.c_str(), flags, mode); });
    if (fd < 0) return std::unexpected(last_error());
    return FileDescriptor(fd);
  }

  // The raw number, for a call that needs one. The object keeps ownership.
  [[nodiscard]] constexpr int get() const noexcept { return fd_; }

  // Whether the object owns a descriptor.
  [[nodiscard]] constexpr bool is_open() const noexcept { return fd_ >= 0; }

  // The same as is_open(), for `if (fd)`.
  explicit constexpr operator bool() const noexcept { return is_open(); }

  // Gives up ownership without closing.
  // Returns the raw number. The caller must close it. The object owns nothing
  // afterwards.
  [[nodiscard]] constexpr int release() noexcept {
    return std::exchange(fd_, -1);
  }

  // Closes the descriptor that the object owns, if any, and then owns `fd`.
  // `errno` keeps the value it had before, so that a failing function can clean
  // up and still report its error.
  //
  // `fd` is the descriptor to own from now on, or -1 to own nothing.
  void reset(int fd = -1) noexcept {
    const int old = std::exchange(fd_, fd);
    if (old < 0) return;
    const int saved = errno;
    ::close(old);
    errno = saved;
  }

  // Closes the descriptor and tells whether the close worked. A network file
  // system can report a failed write only here, so a writer that must know
  // calls this before it trusts the file.
  //
  // Returns true if the descriptor closed, or if the object owned none.
  [[nodiscard]] bool close_checked() noexcept {
    const int fd = release();
    return fd < 0 || ::close(fd) == 0;
  }

  // Reads at most `buffer.size()` bytes, once.
  // `buffer` is where the bytes go.
  //
  // Returns the number of bytes read, which is 0 at the end of the file, or the
  // error of read(2).
  [[nodiscard]] std::expected<std::size_t, std::error_code> read_some(
      std::span<char> buffer) const noexcept {
    const ssize_t n = retry_on_eintr(
        [&] { return ::read(fd_, buffer.data(), buffer.size()); });
    if (n < 0) return std::unexpected(last_error());
    return static_cast<std::size_t>(n);
  }

  // Reads up to the end of the file.
  // Returns everything that was read, or the error of read(2).
  [[nodiscard]] std::expected<std::string, std::error_code> read_all() const {
    std::string text;
    std::array<char, 4096> buffer;
    for (;;) {
      const auto n = read_some(buffer);
      if (!n) return std::unexpected(n.error());
      if (*n == 0) return text;
      text.append(buffer.data(), *n);
    }
  }

  // Writes all of `data`, also when a write takes several calls.
  // `data` holds the bytes to write.
  //
  // Returns true if every byte was written.
  [[nodiscard]] bool write_all(std::string_view data) const noexcept {
    while (!data.empty()) {
      const ssize_t n = retry_on_eintr(
          [&] { return ::write(fd_, data.data(), data.size()); });
      if (n <= 0) return false;
      data.remove_prefix(static_cast<std::size_t>(n));
    }
    return true;
  }

private:
  int fd_ = -1;
};

// The two ends of a pipe: what goes into `write_end` comes out of `read_end`.
struct Pipe {
  // The end to read from.
  FileDescriptor read_end;
  // The end to write to.
  FileDescriptor write_end;
};

// Makes a pipe.
// `flags` are the flags of pipe2(2). The default closes both ends when the
// process calls exec.
//
// Returns both ends, or the error of pipe2(2).
[[nodiscard]] inline std::expected<Pipe, std::error_code> open_pipe(
    int flags = O_CLOEXEC) {
  std::array<int, 2> ends;
  if (pipe2(ends.data(), flags) != 0) return std::unexpected(last_error());
  return Pipe{FileDescriptor(ends[0]), FileDescriptor(ends[1])};
}

}  // namespace leslie
