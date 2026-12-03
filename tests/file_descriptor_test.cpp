#include "file_descriptor.hpp"

#include <fcntl.h>
#include <gtest/gtest.h>
#include <sys/stat.h>
#include <unistd.h>

#include <array>
#include <fstream>
#include <string>
#include <utility>

#include "fsops.hpp"
#include "testing.hpp"

namespace leslie {
namespace {

bool is_valid(int fd) { return fcntl(fd, F_GETFD) != -1; }

TEST(FileDescriptor, DefaultOwnsNothing) {
  const FileDescriptor fd;
  EXPECT_FALSE(fd.is_open());
  EXPECT_FALSE(fd);
  EXPECT_EQ(fd.get(), -1);
}

TEST(FileDescriptor, ClosesOnDestruction) {
  int raw = -1;
  {
    auto pipe = open_pipe();
    ASSERT_TRUE(pipe);
    raw = pipe->read_end.get();
    EXPECT_TRUE(is_valid(raw));
  }
  EXPECT_FALSE(is_valid(raw));
}

TEST(FileDescriptor, MoveTransfersOwnership) {
  auto pipe = open_pipe();
  ASSERT_TRUE(pipe);
  const int raw = pipe->read_end.get();
  FileDescriptor moved(std::move(pipe->read_end));
  EXPECT_EQ(moved.get(), raw);
  EXPECT_FALSE(pipe->read_end.is_open());
  EXPECT_TRUE(is_valid(raw));
}

TEST(FileDescriptor, MoveAssignmentClosesTheOldDescriptor) {
  auto first = open_pipe();
  auto second = open_pipe();
  ASSERT_TRUE(first && second);
  const int old_fd = first->read_end.get();
  const int new_fd = second->read_end.get();
  first->read_end = std::move(second->read_end);
  EXPECT_FALSE(is_valid(old_fd));
  EXPECT_EQ(first->read_end.get(), new_fd);
  EXPECT_FALSE(second->read_end.is_open());
}

TEST(FileDescriptor, ReleaseGivesUpOwnershipWithoutClosing) {
  auto pipe = open_pipe();
  ASSERT_TRUE(pipe);
  const int raw = pipe->read_end.release();
  EXPECT_FALSE(pipe->read_end.is_open());
  EXPECT_TRUE(is_valid(raw));
  close(raw);
}

TEST(FileDescriptor, ResetKeepsErrno) {
  auto pipe = open_pipe();
  ASSERT_TRUE(pipe);
  errno = ENOENT;
  pipe->read_end.reset();
  EXPECT_EQ(errno, ENOENT);
}

TEST(FileDescriptor, CloseCheckedReportsSuccessAndEmpty) {
  auto pipe = open_pipe();
  ASSERT_TRUE(pipe);
  const int raw = pipe->read_end.get();
  EXPECT_TRUE(pipe->read_end.close_checked());
  EXPECT_FALSE(is_valid(raw));
  EXPECT_TRUE(pipe->read_end.close_checked());  // Owns nothing: nothing fails.
}

TEST(FileDescriptor, OpenFileReportsTheError) {
  const TempDir dir;
  const auto missing =
      FileDescriptor::open_file(dir.path() / "none", O_RDONLY | O_CLOEXEC);
  ASSERT_FALSE(missing);
  EXPECT_EQ(missing.error(), std::errc::no_such_file_or_directory);
}

TEST(FileDescriptor, WriteAllThenReadAll) {
  const TempDir dir;
  const fs::path path = dir.path() / "file";
  const std::string text(100000, 'x');  // More than one read buffer.
  {
    auto out =
        FileDescriptor::open_file(path, O_WRONLY | O_CREAT | O_CLOEXEC, 0600);
    ASSERT_TRUE(out);
    EXPECT_TRUE(out->write_all(text));
    EXPECT_TRUE(out->close_checked());
  }
  const auto in = FileDescriptor::open_file(path, O_RDONLY | O_CLOEXEC);
  ASSERT_TRUE(in);
  const auto all = in->read_all();
  ASSERT_TRUE(all);
  EXPECT_EQ(*all, text);
}

TEST(FileDescriptor, ReadSomeReturnsZeroAtTheEnd) {
  auto pipe = open_pipe();
  ASSERT_TRUE(pipe);
  ASSERT_TRUE(pipe->write_end.write_all("ab"));
  pipe->write_end.reset();
  std::array<char, 8> buffer;
  const auto first = pipe->read_end.read_some(buffer);
  ASSERT_TRUE(first);
  EXPECT_EQ(*first, 2u);
  const auto second = pipe->read_end.read_some(buffer);
  ASSERT_TRUE(second);
  EXPECT_EQ(*second, 0u);
}

TEST(FileDescriptor, ReadAllOnADirectoryFails) {
  const TempDir dir;
  const auto fd = FileDescriptor::open_file(dir.path(), O_RDONLY | O_CLOEXEC);
  ASSERT_TRUE(fd);
  EXPECT_FALSE(fd->read_all());
}

TEST(FileDescriptor, OpenPipeIsCloseOnExecByDefault) {
  const auto pipe = open_pipe();
  ASSERT_TRUE(pipe);
  EXPECT_TRUE(fcntl(pipe->read_end.get(), F_GETFD) & FD_CLOEXEC);
  EXPECT_TRUE(fcntl(pipe->write_end.get(), F_GETFD) & FD_CLOEXEC);
}

TEST(RetryOnEintr, ReturnsTheFirstResultThatIsNotInterrupted) {
  int calls = 0;
  const int result = retry_on_eintr([&] {
    if (++calls < 3) {
      errno = EINTR;
      return -1;
    }
    return 7;
  });
  EXPECT_EQ(result, 7);
  EXPECT_EQ(calls, 3);
}

TEST(RetryOnEintr, ReturnsOtherFailuresAtOnce) {
  int calls = 0;
  const int result = retry_on_eintr([&] {
    ++calls;
    errno = EBADF;
    return -1;
  });
  EXPECT_EQ(result, -1);
  EXPECT_EQ(errno, EBADF);
  EXPECT_EQ(calls, 1);
}

TEST(ReadFile, ReturnsTheContentOrNothing) {
  const TempDir dir;
  const fs::path path = dir.path() / "file";
  std::ofstream(path) << "hello\n";
  EXPECT_EQ(read_file(path), "hello\n");
  EXPECT_EQ(read_file(dir.path() / "none"), std::nullopt);
}

}  // namespace
}  // namespace leslie
