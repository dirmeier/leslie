#include "job_process.hpp"

#include <signal.h>
#include <sys/wait.h>

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <format>
#include <sstream>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

#include "fsops.hpp"
#include "util.hpp"

namespace leslie {
namespace {

// Tells whether a process group has no process left. It never signals a group
// of 1 or less: that would be init or every process.
// Returns true if the group is gone, and for `pgid <= 1`.
bool group_gone(pid_t pgid) {
  if (pgid <= 1) return true;
  return kill(-pgid, 0) < 0 && errno == ESRCH;  // EPERM: it is still there.
}

// Sends a signal to a process group. ESRCH (the group is gone) is fine; any
// other error is one line on stderr. It never signals a group of 1 or less:
// that would be init, the kernel or every process.
//
// Returns true if the signal went out or the group is gone. False on another
// error, and for `pgid <= 1`.
bool signal_group(int64_t id, pid_t pgid, int sig) {
  if (pgid <= 1) return false;
  if (kill(-pgid, sig) == 0) return true;
  const int err = errno;
  if (err == ESRCH) return true;
  log_message("job {}: cannot signal group {}: {}", id, pgid,
              std::generic_category().message(err));
  return false;
}

// Reads the fields of `/proc/<pid>/stat` after the command name, so index 0 is
// field 3 (the state).
// Returns the fields, or an empty list if the file cannot be read.
std::vector<std::string> stat_fields(const std::string& pid) {
  const std::optional<std::string> text =
      read_file(std::format("/proc/{}/stat", pid));
  if (!text) return {};
  const size_t name_end = text->rfind(')');
  if (name_end == std::string::npos) return {};
  std::istringstream in(text->substr(name_end + 1));
  std::vector<std::string> fields;
  for (std::string field; in >> field;) fields.push_back(field);
  return fields;
}

// The index in stat_fields() of field 5, the process group ID.
constexpr size_t pgrp_index = 5 - 3;
// The index in stat_fields() of field 22, the start time.
constexpr size_t start_time_index = 22 - 3;

// Tells whether a name is digits only, as the folder of a process in `/proc`.
// Returns true for a non-empty run of digits.
bool all_digits(const std::string& name) {
  return !name.empty() && std::ranges::all_of(name, [](unsigned char c) {
    return std::isdigit(c);
  });
}

// Looks for one entry in the text of an `environ` file, which holds
// `NAME=VALUE` entries separated by NUL.
// Returns true if the entry is there.
bool has_entry(std::string_view environ_text, std::string_view wanted) {
  return std::ranges::contains(split(environ_text, '\0'), wanted);
}

}  // namespace

JobProcess JobProcess::forked(int64_t id, pid_t leader) {
  return JobProcess(id, leader, std::nullopt);
}

JobProcess JobProcess::inherited(int64_t id, pid_t pgid, int64_t leader_start) {
  return JobProcess(id, pgid, leader_start);
}

bool JobProcess::running() {
  if (leader_start_) return group_is_ours(pgid_, id_, *leader_start_);
  if (!leader_gone_) {
    int status = 0;
    // This pid only: another child of the process is not ours to reap.
    const pid_t waited = waitpid(pgid_, &status, WNOHANG);
    if (waited == pgid_) {
      leader_gone_ = true;
      exit_code_ =
          WIFEXITED(status) ? WEXITSTATUS(status) : 128 + WTERMSIG(status);
    } else if (waited < 0 && errno != EINTR) {
      // Somebody else took the exit status, so the code cannot be known.
      leader_gone_ = true;
      log_message("job {}: exit code unknown ({}); it ends as LOST", id_,
                  std::generic_category().message(errno));
    }
  }
  return !leader_gone_ || !group_gone(pgid_);
}

void JobProcess::stop(std::chrono::seconds grace) {
  if (stop_ == Stop::done || !running()) return;
  const auto now = std::chrono::steady_clock::now();
  if (stop_ == Stop::none) {
    stop_ = signal_group(id_, pgid_, SIGTERM) ? Stop::term_sent : Stop::done;
    kill_at_ = now + grace;
  } else if (now >= kill_at_) {
    stop_ = Stop::done;
    signal_group(id_, pgid_, SIGKILL);
  }
}

bool process_group_has_tag(pid_t pgid, int64_t job_id) {
  if (pgid <= 1) return false;
  try {
    const std::string wanted = std::format("LESLIE_JOB_ID={}", job_id);
    for (const std::string& pid : list_names("/proc")) {
      if (!all_digits(pid)) continue;
      const std::vector<std::string> fields = stat_fields(pid);
      if (fields.size() <= pgrp_index ||
          parse_whole<int64_t>(fields[pgrp_index]) != pgid) {
        continue;
      }
      // A process that ended since, or one we may not inspect, is skipped.
      const std::optional<std::string> env =
          read_file(std::format("/proc/{}/environ", pid));
      if (env && has_entry(*env, wanted)) return true;
    }
  } catch (...) {
    return false;
  }
  return false;
}

std::optional<int64_t> process_start_time(pid_t pid) {
  if (pid <= 0) return std::nullopt;
  try {
    const std::vector<std::string> fields = stat_fields(std::to_string(pid));
    if (fields.size() <= start_time_index || fields[0] == "Z") {
      return std::nullopt;
    }
    return parse_whole<int64_t>(fields[start_time_index]);
  } catch (...) {
    return std::nullopt;
  }
}

bool group_is_ours(pid_t pgid, int64_t job_id, int64_t leader_start) {
  if (pgid <= 1) return false;
  return process_start_time(pgid) == leader_start ||
         process_group_has_tag(pgid, job_id);
}

std::string read_boot_id() {
  try {
    std::optional<std::string> text =
        read_file("/proc/sys/kernel/random/boot_id");
    if (!text) return "";
    return std::string(trim(*text, " \t\r\n"));
  } catch (...) {
    return "";
  }
}

}  // namespace leslie
