#pragma once

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace leslie {

namespace fs = std::filesystem;

// Reads a whole file.
// Returns the content, or nothing if the file is gone or cannot be read.
[[nodiscard]] std::optional<std::string> read_file(const fs::path& path);

// Tells whether a path exists. An error counts as no.
// Returns true if the path exists.
[[nodiscard]] bool path_exists(const fs::path& path);

// Lists the names in a folder.
// Returns the names, in no set order. An unreadable or missing folder gives the
// names read so far (none for a missing one), so a poll can simply try again.
[[nodiscard]] std::vector<std::string> list_names(const fs::path& dir);

// Creates a file that must not exist yet.
//
// It writes `content` to a temp file in `tmp_dir` (mode 0600) and then calls
// `link()`. Only one caller can create a given `target`.
//
// `tmp_dir` is the folder for the temp file. It must be on the same filesystem
// as `target`.
//
// Returns false if `target` exists or on any I/O error.
[[nodiscard]] bool create_exclusive(const fs::path& tmp_dir,
                                    const fs::path& target,
                                    std::string_view content);

// Replaces a file, or creates it, in one step.
//
// It writes `content` to a temp file in `tmp_dir` (mode 0600) and then calls
// `rename()`, so a reader sees the old file or the new one, never half. It
// never throws.
//
// `tmp_dir` is the folder for the temp file. It must be on the same filesystem
// as `target`.
//
// Returns false on any error.
[[nodiscard]] bool replace_file(const fs::path& tmp_dir, const fs::path& target,
                                std::string_view content);

// Moves a file with `rename()` and survives a lost network reply.
//
// If the reply was lost, `from` is gone and `to` holds `expected`. That counts
// as success.
//
// `expected` is the content that `to` holds after a move that worked.
//
// Returns true if the file moved.
[[nodiscard]] bool rename_or_verify(const fs::path& from, const fs::path& to,
                                    std::string_view expected);

// The result of claim().
enum class ClaimResult {
  won,  // This caller moved the file.
  lost  // Another caller moved it, or it was not there.
};

// Claims a file by renaming it: of all callers, one wins.
//
// If the reply was lost, `from` is gone and `to` exists. That counts as a win.
//
// Precondition: `to` must be unique to this caller (for example it contains the
// host name and pid) and must not exist before the call. If two callers use the
// same `to`, or a stale `to` is left over, both can get `won`.
//
// Returns `won` if this caller got the file.
[[nodiscard]] ClaimResult claim(const fs::path& from, const fs::path& to);

// Reads the current time as the filesystem reports it. `tmp_dir` is any folder
// on that filesystem.
// Returns the time in seconds.
[[nodiscard]] int64_t fs_now(const fs::path& tmp_dir);

// The time of the filesystem, read once for a whole command.
//
// The first now() calls fs_now(), which writes one probe file. Each later call
// adds the seconds that the monotonic clock measured since then, so a loop does
// not write a probe file for every poll. The monotonic clock does not jump when
// somebody sets the system clock, and no clock of another host is used.
class FsClock {
public:
  // `tmp_dir` is any folder on the filesystem to ask.
  explicit FsClock(fs::path tmp_dir) : tmp_dir_(std::move(tmp_dir)) {}

  // Returns the time in seconds, rounded down.
  [[nodiscard]] int64_t now();

private:
  fs::path tmp_dir_;
  // The filesystem time of the first now(), and the monotonic time then.
  std::optional<std::pair<int64_t, std::chrono::steady_clock::time_point>>
      start_;
};

// Deletes the leftovers of writes that a crash cut short: the files that this
// header's writers made in `tmp_dir`, and that are older than `max_age_seconds`
// by the clock of the filesystem. Other files in `tmp_dir` stay.
void remove_stale_temp_files(const fs::path& tmp_dir, int64_t max_age_seconds);

// Reads the modification time of a file.
//
// It calls `open()` first, so that a network filesystem client does not answer
// from a stale cache.
//
// Returns the time in seconds, or nothing if the file cannot be opened or
// inspected.
[[nodiscard]] std::optional<int64_t> mtime_after_open(const fs::path& file);

}  // namespace leslie
