#include "fsops.hpp"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <atomic>
#include <cerrno>
#include <ctime>
#include <format>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include "file_descriptor.hpp"

namespace leslie {
namespace {

// Reads the status of a file after opening it. Opening first makes an NFS
// client check the server, so the answer is not stale.
// Returns the status, or nothing if the file cannot be opened or inspected.
std::optional<struct stat> stat_after_open(const fs::path& path) {
  const auto file = FileDescriptor::open_file(path, O_RDONLY | O_CLOEXEC);
  if (!file) return std::nullopt;
  struct stat st = {};
  if (fstat(file->get(), &st) != 0) return std::nullopt;
  return st;
}

// The start of the name of a file that write_temp makes.
constexpr std::string_view temp_prefix = ".tmp-";

// Writes `content` to a new file in `tmp_dir`. A name that another process took
// is skipped, up to 100 times.
// `content` holds the bytes to write.
//
// Returns the path of the file, or an empty path (with no file left behind) on
// failure.
fs::path write_temp(const fs::path& tmp_dir, std::string_view content) {
  static std::atomic<unsigned> counter{0};
  // The folder may be shared with other hosts, so a name can be taken
  // already: O_EXCL notices and the next number is tried.
  for (int attempt = 0; attempt < 100; ++attempt) {
    fs::path path =
        tmp_dir / std::format("{}{}-{}", temp_prefix, getpid(), counter++);
    auto file = FileDescriptor::open_file(
        path, O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
    if (!file) {
      if (file.error() == std::errc::file_exists) continue;
      return {};
    }
    const bool wrote = file->write_all(content);
    if (file->close_checked() && wrote) return path;
    unlink(path.c_str());
    return {};
  }
  return {};
}

}  // namespace

bool path_exists(const fs::path& path) {
  std::error_code ec;
  return fs::exists(path, ec);
}

std::vector<std::string> list_names(const fs::path& dir) {
  std::vector<std::string> names;
  std::error_code ec;
  for (fs::directory_iterator it(dir, ec);
       !ec && it != fs::directory_iterator(); it.increment(ec)) {
    names.push_back(it->path().filename().string());
  }
  return names;
}

void remove_stale_temp_files(const fs::path& tmp_dir, int64_t max_age_seconds) {
  const int64_t now = fs_now(tmp_dir);
  for (const std::string& name : list_names(tmp_dir)) {
    if (!name.starts_with(temp_prefix)) continue;
    const std::optional<int64_t> mtime = mtime_after_open(tmp_dir / name);
    std::error_code ec;
    if (mtime && now - *mtime > max_age_seconds) fs::remove(tmp_dir / name, ec);
  }
}

std::optional<std::string> read_file(const fs::path& path) {
  auto text =
      FileDescriptor::open_file(path, O_RDONLY | O_CLOEXEC)
          .and_then([](const FileDescriptor& file) { return file.read_all(); });
  if (!text) return std::nullopt;
  return *std::move(text);
}

bool create_exclusive(const fs::path& tmp_dir, const fs::path& target,
                      std::string_view content) {
  const fs::path temp = write_temp(tmp_dir, content);
  if (temp.empty()) return false;
  bool ok = link(temp.c_str(), target.c_str()) == 0;
  if (!ok && errno == EEXIST) {
    // A lost reply can hide a link that worked: the temp file has two links.
    const auto st = stat_after_open(temp);
    ok = st && st->st_nlink == 2;
  }
  unlink(temp.c_str());
  return ok;
}

bool replace_file(const fs::path& tmp_dir, const fs::path& target,
                  std::string_view content) {
  fs::path temp;
  bool done = false;
  try {
    temp = write_temp(tmp_dir, content);
    done = !temp.empty() && rename_or_verify(temp, target, content);
  } catch (...) {
    done = false;
  }
  if (done) return true;
  if (!temp.empty()) unlink(temp.c_str());
  return false;
}

bool rename_or_verify(const fs::path& from, const fs::path& to,
                      std::string_view expected) {
  if (rename(from.c_str(), to.c_str()) == 0) return true;
  if (errno != ENOENT) return false;
  // A lost reply can hide a rename that worked: `to` then holds the content.
  const auto text = read_file(to);
  return text && *text == expected;
}

ClaimResult claim(const fs::path& from, const fs::path& to) {
  if (rename(from.c_str(), to.c_str()) == 0) return ClaimResult::won;
  // A lost reply can hide a rename that worked: `to` then exists. This is
  // only safe because `to` is unique to this caller (see the header).
  struct stat st;
  if (errno == ENOENT && stat(to.c_str(), &st) == 0) return ClaimResult::won;
  return ClaimResult::lost;
}

int64_t fs_now(const fs::path& tmp_dir) {
  // A unique name, so two processes never share one probe file.
  const fs::path probe = write_temp(tmp_dir, "");
  // shortcut: a failed probe falls back to the local clock, which may differ
  // from the file server's; return an optional if a caller must tell.
  if (probe.empty()) return std::time(nullptr);
  auto file = FileDescriptor::open_file(probe, O_WRONLY | O_CLOEXEC);
  struct stat st = {};
  // A null time makes the file server stamp the file with its own clock.
  const bool ok = file && futimens(file->get(), nullptr) == 0 &&
                  fstat(file->get(), &st) == 0;
  // Closed first: NFS would keep an open file as .nfsXXXX.
  if (file) file->reset();
  unlink(probe.c_str());
  return ok ? st.st_mtime : std::time(nullptr);
}

int64_t FsClock::now() {
  if (!start_)
    start_.emplace(fs_now(tmp_dir_), std::chrono::steady_clock::now());
  const auto elapsed = std::chrono::steady_clock::now() - start_->second;
  return start_->first +
         std::chrono::duration_cast<std::chrono::seconds>(elapsed).count();
}

std::optional<int64_t> mtime_after_open(const fs::path& file) {
  const auto st = stat_after_open(file);
  if (!st) return std::nullopt;
  return st->st_mtime;
}

}  // namespace leslie
