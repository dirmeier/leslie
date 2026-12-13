#include "ls_view.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <ctime>
#include <format>
#include <map>
#include <optional>
#include <ranges>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include "fsops.hpp"
#include "job.hpp"
#include "node.hpp"
#include "queue.hpp"

namespace leslie {
namespace {

// Where a job stands.
//
// A job is `lost` in two cases. Its file is in `running/` and its node is dead
// or has no node file. Or its file is in `done/` with the result `lost`. A
// worker writes that result when, after a restart, the job has no record of
// this boot or its process group is no longer the job's. It also writes it when
// it cannot read the exit status of a job it started.
enum class JobState {
  pending,   // Waiting in `pending/`.
  blocked,   // In `pending/`, but a parent failed, was cancelled or was lost.
  running,   // In `running/`, on a node whose node file is fresh.
  lost,      // Nobody knows how it ended.
  done,      // Ended with exit status 0.
  failed,    // Ended with a non-zero exit status.
  cancelled  // Ended by `leslie cancel`.
};

// Gives the name of a state, as `ls` shows it.
// Returns one of `pending`, `blocked`, `running`, `LOST`, `done`, `failed` or
// `cancelled`.
std::string_view state_name(JobState state) {
  switch (state) {
    case JobState::pending:
      return "pending";
    case JobState::blocked:
      return "blocked";
    case JobState::running:
      return "running";
    case JobState::lost:
      return "LOST";
    case JobState::done:
      return "done";
    case JobState::failed:
      return "failed";
    case JobState::cancelled:
      return "cancelled";
  }
  return "?";
}

// A job together with its state and its host.
struct JobView {
  // The job.
  Job job;
  // Where the job stands.
  JobState state;
  // The host that runs the job. It is empty for a job from `pending/` or
  // `done/`.
  std::string host;
};

// Tells whether a job has not finished: it waits, is blocked, runs or is lost.
bool is_active(JobState state) {
  return state == JobState::pending || state == JobState::blocked ||
         state == JobState::running || state == JobState::lost;
}

// Gives the state of a job from `done/`. A file with no result counts as
// cancelled.
// Returns `lost`, `cancelled`, `done` or `failed`.
JobState done_state(const Job& job) {
  if (!job.result) return JobState::cancelled;
  switch (job.result->kind) {
    case Result::Kind::lost:
      return JobState::lost;
    case Result::Kind::cancelled:
      return JobState::cancelled;
    case Result::Kind::exited:
      break;
  }
  return job.result->exit_code == 0 ? JobState::done : JobState::failed;
}

// Makes a text safe to print. One job must stay one line, and a command must
// not send escape codes to the terminal of whoever runs `ls`.
// Returns the text, with each control character (below 0x20, and 0x7f) changed
// to a space.
std::string printable(std::string text) {
  for (char& c : text) {
    if (static_cast<unsigned char>(c) < 0x20 || c == 0x7f) c = ' ';
  }
  return text;
}

// Gives the time of the last event of a job: its end, else its start, else its
// submission.
// Returns the time in seconds.
int64_t age_start(const Job& job) {
  if (job.result) return job.result->finished_at;
  if (job.record) return job.record->started_at;
  return job.submitted_at;
}

// Names a number of lost jobs.
// Returns `1 job lost` or `<count> jobs lost`.
std::string jobs_lost(int count) {
  return std::format("{} {}", count, count == 1 ? "job lost" : "jobs lost");
}

// Formats a time of day.
// `seconds` is the time in seconds since the epoch.
//
// Returns `HH:MM` in the local time zone.
std::string clock_time(int64_t seconds) {
  const time_t when = seconds;
  tm local{};
  localtime_r(&when, &local);
  std::array<char, 8> text{};
  strftime(text.data(), text.size(), "%H:%M", &local);
  return text.data();
}

// The number of jobs from `done/` that `ls` shows without `-a`.
constexpr size_t finished_shown = 20;

using JobViews = std::map<int64_t, JobView>;

// Adds the jobs of `pending/` to `jobs`. A job seen twice keeps its later
// place, so a job that a worker moves meanwhile is never missed.
void add_pending(const Paths& paths, JobViews& jobs) {
  for (const int64_t id : list_job_ids(paths.pending())) {
    std::optional<Job> job = read_job(paths.pending_file(id));
    if (!job || job->id != id) continue;
    jobs.insert_or_assign(id, JobView{std::move(*job), JobState::pending, ""});
  }
}

// Adds the jobs of `running/` to `jobs`: running if their node answers, LOST
// if not.
void add_running(const Paths& paths, const std::vector<NodeStatus>& nodes,
                 JobViews& jobs) {
  for (const std::string& name : list_names(paths.running())) {
    const std::optional<RunningName> parsed = parse_running_name(name);
    if (!parsed) continue;
    std::optional<Job> job = read_job(paths.running() / name);
    if (!job || job->id != parsed->id) continue;
    // A claimed job without a record yet is on its way up: running.
    jobs.insert_or_assign(
        parsed->id, JobView{std::move(*job),
                            is_alive(nodes, parsed->host) ? JobState::running
                                                          : JobState::lost,
                            parsed->host});
  }
}

// The IDs of the jobs of `done/` to read: all of them unless `scope` is
// `recent`, else the newest `finished_shown`, so a long history is not slow. A
// file keeps its time of writing when it moves to done/, so "newest" is the job
// that ended last, not the one with the highest ID: a job that ran for days
// must show when it ends.
std::vector<int64_t> done_ids_to_read(const Paths& paths, LsScope scope) {
  std::vector<int64_t> ids = list_job_ids(paths.done());
  if (scope != LsScope::recent || ids.size() <= finished_shown) return ids;
  std::vector<std::pair<fs::file_time_type, int64_t>> ended;
  for (const int64_t id : ids) {
    std::error_code ec;  // A file with no time sorts first.
    ended.emplace_back(fs::last_write_time(paths.done_file(id), ec), id);
  }
  std::ranges::sort(ended);
  return ended | std::views::drop(ended.size() - finished_shown) |
         std::views::values | std::ranges::to<std::vector>();
}

// Adds the jobs of `done/` that `ls` reads to `jobs`.
void add_done(const Paths& paths, LsScope scope, JobViews& jobs) {
  for (const int64_t id : done_ids_to_read(paths, scope)) {
    std::optional<Job> job = read_job(paths.done_file(id));
    if (!job || job->id != id) continue;
    const JobState state = done_state(*job);
    jobs.insert_or_assign(id, JobView{std::move(*job), state, ""});
  }
}

// Marks a pending job `blocked` when one of its parents failed, was cancelled
// or was lost. A parent that `jobs` lacks (plain `ls` reads only the newest
// jobs of `done/`) is read from `done/`; one that is nowhere counts as waiting.
void mark_blocked(const Paths& paths, JobViews& jobs) {
  const auto ended_badly = [&](int64_t parent) {
    std::optional<JobState> state;
    if (const auto it = jobs.find(parent); it != jobs.end()) {
      state = it->second.state;
    } else if (const auto job = read_job(paths.done_file(parent))) {
      state = done_state(*job);
    }
    return state == JobState::failed || state == JobState::cancelled ||
           state == JobState::lost;
  };
  for (auto& [id, view] : jobs) {
    if (view.state == JobState::pending &&
        std::ranges::any_of(view.job.after, ended_badly)) {
      view.state = JobState::blocked;
    }
  }
}

// Lists the jobs of `pending/`, `running/` and `done/`.
//
// A pending job with a parent that will never end `done` is `blocked` (see
// mark_blocked).
//
// A file that cannot be read or parsed, or whose ID differs from its name, is
// skipped. A job found in two folders (a worker moved it during the scan)
// counts once, in the later of the three.
//
// `nodes` are the nodes, from read_nodes(). They decide whether a running job
// is running or lost. `scope` decides which jobs of `done/` are read (see
// done_ids_to_read). The jobs of `pending/` and `running/` are always read.
// With `LsScope::active`, a job that has finished is dropped, whichever folder
// it came from, after the folders are merged.
//
// Returns the jobs, sorted by ID.
std::vector<JobView> list_jobs(const Paths& paths,
                               const std::vector<NodeStatus>& nodes,
                               LsScope scope) {
  // shortcut: this reads every pending and running file, and `-a` and
  // `--active` every done file too. It is slow from about 10,000 jobs on. Then
  // keep an index file.
  //
  // Scanning the folders in the order a job travels never misses a job that a
  // worker moves meanwhile; one seen twice keeps its later place.
  JobViews jobs;
  add_pending(paths, jobs);
  add_running(paths, nodes, jobs);
  add_done(paths, scope, jobs);
  mark_blocked(paths, jobs);
  std::vector<JobView> views;
  for (auto& entry : jobs) {
    if (scope == LsScope::active && !is_active(entry.second.state)) continue;
    views.push_back(std::move(entry.second));
  }
  return views;
}

// Builds the table that `ls` prints.
//
// The columns are ID, STATE, GPUS, CPUS, NODE, AGE and COMMAND. The NODE is `-`
// for a job with no host. Control characters in the host and the command show
// as spaces, so a job always takes one line.
//
// `now` is the current time in seconds. The age of a job counts from its end,
// else its start, else its submission.
//
// Returns a header line and one line for each job, each ending in `\n`.
std::string format_ls(const std::vector<JobView>& views, int64_t now) {
  constexpr size_t columns = 7;  // The last, COMMAND, is not padded.
  using Row = std::array<std::string, columns>;
  std::vector<Row> rows = {
      Row{{"ID", "STATE", "GPUS", "CPUS", "NODE", "AGE", "COMMAND"}}};
  for (const JobView& view : views) {
    const Job& job = view.job;
    const auto command =
        std::ranges::to<std::string>(job.args | std::views::join_with(' '));
    rows.push_back(
        Row{{std::to_string(job.id), std::string(state_name(view.state)),
             std::to_string(job.gpus), std::to_string(job.cpus),
             view.host.empty() ? "-" : printable(view.host),
             format_age(now - age_start(job)), printable(command)}});
  }

  std::array<size_t, columns - 1> width = {2, 7, 4, 4, 4, 4};
  for (const Row& row : rows) {
    for (auto [w, cell] : std::views::zip(width, row)) {
      w = std::max(w, cell.size());
    }
  }
  std::string out;
  for (const Row& row : rows) {
    std::string line;
    for (const auto [w, cell] : std::views::zip(width, row)) {
      line += cell;
      line.append(w - cell.size() + 2, ' ');
    }
    line += row.back();
    while (line.ends_with(' ')) line.pop_back();
    out += line + '\n';
  }
  return out;
}

// Builds the lines that `ls` prints after the table.
//
// There is one line for each host with lost jobs (sorted by host). It says when
// the node file last changed, or that the host has no node file. One more line
// counts the lost jobs from `done/`, which have no host.
//
// Returns the lines, or an empty list if nothing is lost.
std::vector<std::string> lost_summary(const std::vector<JobView>& views,
                                      const std::vector<NodeStatus>& nodes) {
  std::map<std::string, int> by_host;  // Sorted by host.
  int unknown_host = 0;                // Lost jobs from done/.
  for (const JobView& view : views) {
    if (view.state != JobState::lost) continue;
    if (view.host.empty()) {
      ++unknown_host;
    } else {
      ++by_host[view.host];
    }
  }
  std::vector<std::string> lines;
  for (const auto& [host, count] : by_host) {
    const NodeStatus* node = find_node(nodes, host);
    lines.push_back(std::format(
        "{}: node {}{}", jobs_lost(count), host,
        node == nullptr ? std::string(" has no node file")
                        : std::format(" stopped answering at {}",
                                      clock_time(node->last_seen))));
  }
  if (unknown_host > 0) {
    lines.push_back(
        std::format("{}: its worker stopped or restarted before the job ended",
                    jobs_lost(unknown_host)));
  }
  return lines;
}

}  // namespace

std::string format_age(int64_t seconds) {
  if (seconds < 60) return std::format("{}s", std::max<int64_t>(seconds, 0));
  if (seconds < 3600) return std::format("{}m", seconds / 60);
  if (seconds < 86400) return std::format("{}h", seconds / 3600);
  return std::format("{}d", seconds / 86400);
}

std::string render_ls(const Paths& paths, LsScope scope, int64_t now) {
  const std::vector<NodeStatus> nodes = read_nodes(paths);
  const std::vector<JobView> views = list_jobs(paths, nodes, scope);
  std::string text = format_ls(views, now);
  for (const std::string& line : lost_summary(views, nodes)) {
    text += line + '\n';
  }
  return text;
}

}  // namespace leslie
