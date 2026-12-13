#include "queue.hpp"

#include <unistd.h>

#include <algorithm>
#include <cstdlib>
#include <format>
#include <iterator>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

#include "util.hpp"

namespace leslie {
namespace {

// The end of the name of every job file.
constexpr std::string_view job_suffix = ".job";

// Lists the IDs of the `<id>.<suffix>` files in a folder.
// Returns the IDs, in ascending order.
std::vector<int64_t> list_ids(const fs::path& dir, std::string_view suffix) {
  std::vector<int64_t> ids;
  for (const std::string& name : list_names(dir)) {
    std::string_view stem = name;
    if (!stem.ends_with(suffix)) continue;
    stem.remove_suffix(suffix.size());
    if (const auto id = parse_file_id(stem)) ids.push_back(*id);
  }
  std::ranges::sort(ids);
  return ids;
}

// The number of the newest ID files that allocate_id() keeps.
constexpr int64_t kept_ids = 1000;

}  // namespace

Paths paths_from_env() {
  if (const auto home = get_env_non_empty("LESLIE_HOME")) return Paths{*home};
  if (const auto home = get_env_non_empty("HOME")) {
    return Paths{fs::path(*home) / ".leslie"};
  }
  throw std::runtime_error("neither LESLIE_HOME nor HOME is set");
}

void init_dirs(const Paths& paths) {
  for (const fs::path& dir :
       {paths.pending(), paths.running(), paths.done(), paths.nodes(),
        paths.logs(), paths.tmp(), paths.ids()}) {
    std::error_code ec;
    fs::create_directories(dir, ec);
    if (ec) {
      throw std::runtime_error(
          std::format("cannot create {}: {}", dir.string(), ec.message()));
    }
  }
}

std::optional<RunningName> parse_running_name(std::string_view filename) {
  const size_t dot = filename.find('.');
  if (dot == std::string_view::npos ||
      filename.find('/') != std::string_view::npos) {
    return std::nullopt;
  }
  const std::optional<int64_t> id = parse_file_id(filename.substr(0, dot));
  std::string_view host = filename.substr(dot + 1);
  if (!id || !host.ends_with(job_suffix)) return std::nullopt;
  host.remove_suffix(job_suffix.size());
  if (host.empty()) return std::nullopt;
  return RunningName{*id, std::string(host)};
}

std::optional<RunningName> find_running(const Paths& paths, int64_t id) {
  for (const std::string& name : list_names(paths.running())) {
    if (auto parsed = parse_running_name(name); parsed && parsed->id == id) {
      return parsed;
    }
  }
  return std::nullopt;
}

std::optional<int64_t> parse_file_id(std::string_view digits) {
  if (digits.empty() || digits[0] < '1' || digits[0] > '9') return std::nullopt;
  return parse_whole<int64_t>(digits);
}

std::optional<Job> read_job(const fs::path& file) {
  return read_file(file).and_then(
      [](const std::string& text) { return parse_job(text); });
}

std::optional<Job> read_pending_job(const Paths& paths, int64_t id) {
  return read_job(paths.pending_file(id));
}

bool pending_exists(const Paths& paths, int64_t id) {
  return path_exists(paths.pending_file(id));
}

std::vector<int64_t> list_job_ids(const fs::path& dir) {
  return list_ids(dir, job_suffix);
}

std::vector<int64_t> list_pending_ids(const Paths& paths) {
  return list_job_ids(paths.pending());
}

std::vector<int64_t> list_cancel_ids(const Paths& paths) {
  return list_ids(paths.running(), ".cancel");
}

int64_t latest_id(const Paths& paths) {
  const std::vector<int64_t> ids = list_ids(paths.ids(), "");
  return ids.empty() ? 0 : ids.back();
}

int64_t allocate_id(const Paths& paths) {
  constexpr int max_tries = 1000;
  // The listing can be out of date (NFS cache) or empty (ids/ unreadable), so
  // also step past every ID that already collided.
  int64_t collided = 0;
  for (int attempt = 0; attempt < max_tries; ++attempt) {
    const std::vector<int64_t> ids = list_ids(paths.ids(), "");
    const int64_t largest = std::max(collided, ids.empty() ? 0 : ids.back());
    const int64_t next = largest + 1;
    const fs::path target = paths.ids() / std::to_string(next);
    if (create_exclusive(paths.tmp(), target, "")) {
      // Old ID files go, but the last `kept_ids` stay: a listing that is out of
      // date by fewer IDs than that cannot hand out a deleted ID again.
      std::error_code ec;
      for (const int64_t old : ids) {
        if (old > next - kept_ids) break;
        fs::remove(paths.ids() / std::to_string(old), ec);
      }
      return next;
    }
    // False means either another process took `next` (try the one after it) or
    // ids/ or tmp/ is missing or not writable (retrying cannot help).
    std::error_code ec;
    if (!fs::exists(target, ec)) {
      throw std::runtime_error(std::format(
          "cannot create {} (is ids/ or tmp/ missing or not writable?)",
          target.string()));
    }
    collided = next;
  }
  throw std::runtime_error(std::format("no free job ID after {} tries in {}",
                                       max_tries, paths.ids().string()));
}

}  // namespace leslie
