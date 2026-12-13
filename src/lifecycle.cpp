#include "lifecycle.hpp"

#include <algorithm>
#include <cstdlib>
#include <ctime>
#include <exception>
#include <expected>
#include <format>
#include <iterator>
#include <optional>
#include <string>
#include <string_view>
#include <system_error>
#include <tuple>
#include <vector>

#include "node.hpp"
#include "util.hpp"

namespace leslie {

namespace {

// Decides how a job ended, after its processes are gone.
//
// A job with a cancel marker ended as cancelled. Else a job with an exit code
// ended as exited. Else it is lost.
//
// Returns the result, with the time of this host as `finished_at`.
Result end_result(const Paths& paths, int64_t id,
                  std::optional<int> exit_code) {
  Result result{Result::Kind::lost, 0, std::time(nullptr)};
  if (path_exists(paths.cancel_marker(id))) {
    result.kind = Result::Kind::cancelled;
  } else if (exit_code) {
    result.kind = Result::Kind::exited;
    result.exit_code = *exit_code;
  }
  return result;
}

// Gives a job its result and drops its environment: a finished job keeps none,
// because it may hold secrets.
void end_job(Job& job, Result result) {
  job.result = result;
  job.env.clear();
}

// Moves a job file that has its result to `done/`, without a change, and
// removes its cancel marker.
// `file` is where the job file is now, and `text` is its content.
// Returns nothing on success, else `cannot move to done/`.
std::expected<void, std::string> move_to_done(const Paths& paths,
                                              const fs::path& file, int64_t id,
                                              std::string_view text) {
  if (!rename_or_verify(file, paths.done_file(id), text)) {
    return std::unexpected("cannot move to done/");
  }
  std::error_code ignored;
  fs::remove(paths.cancel_marker(id), ignored);
  return {};
}

// Writes a finished job over `file`, then moves it to `done/`. If `file` is
// already the file in `done/`, it only writes.
// Returns nothing on success, else `cannot write the result` or
// `cannot move to done/`. The file stays where it was after a failure.
std::expected<void, std::string> write_finished(const Paths& paths,
                                                const fs::path& file,
                                                const Job& job) {
  const std::string text = serialize_job(job);
  if (!replace_file(paths.tmp(), file, text)) {
    return std::unexpected("cannot write the result");
  }
  if (file == paths.done_file(job.id)) return {};
  return move_to_done(paths, file, job.id, text);
}

// Tells whether a finished job exited with status 0.
bool succeeded(const Job& job) {
  return job.result && job.result->kind == Result::Kind::exited &&
         job.result->exit_code == 0;
}

// Tells whether job `id` has a file in `pending/` or `running/`. The folders
// are read in the order a job moves, then `running/` again, because a job that
// fails to start goes back from `running/` to `pending/`.
bool waits_or_runs(const Paths& paths, int64_t id) {
  return path_exists(paths.pending_file(id)) || find_running(paths, id) ||
         path_exists(paths.pending_file(id)) || find_running(paths, id);
}

using Kind = CancelOutcome::Kind;

// Cancels a job of `pending/`: it ends in `done/` as cancelled.
// Returns the outcome, or nothing if the job is not in `pending/` any more: a
// worker claimed it first and it is running.
std::optional<CancelOutcome> cancel_waiting(const Paths& paths, int64_t id) {
  const fs::path done = paths.done_file(id);
  if (!path_exists(paths.pending_file(id)) ||
      claim(paths.pending_file(id), done) != ClaimResult::won) {
    return std::nullopt;
  }
  // The claim looks won also when the job ran and finished meanwhile.
  auto job = read_job(done);
  if (!job) {
    return CancelOutcome{Kind::failed,
                         std::format("cannot read {}", done.string())};
  }
  if (job->result) return CancelOutcome{Kind::already_finished, {}};
  end_job(*job, Result{Result::Kind::cancelled, 0, std::time(nullptr)});
  if (!write_finished(paths, done, *job)) {
    return CancelOutcome{Kind::failed,
                         std::format("cannot write {}", done.string())};
  }
  return CancelOutcome{Kind::cancelled, {}};
}

// Asks the worker of `host` to cancel a running job, with the cancel marker.
CancelOutcome cancel_running(const Paths& paths, int64_t id,
                             const std::string& host) {
  if (!replace_file(paths.tmp(), paths.cancel_marker(id), "")) {
    return CancelOutcome{
        Kind::failed,
        std::format("cannot write {}", paths.cancel_marker(id).string())};
  }
  if (is_alive(read_nodes(paths), host)) {
    return CancelOutcome{Kind::requested, {}};
  }
  const auto job = read_job(paths.running_file(id, host));
  return CancelOutcome{
      Kind::unreachable,
      std::format(
          "node {}, process group {}", host,
          job && job->record ? std::to_string(job->record->pgid) : "unknown")};
}

}  // namespace

ClaimResult claim_job(const Paths& paths, int64_t id, std::string_view host) {
  return claim(paths.pending_file(id), paths.running_file(id, host));
}

bool save_record(const Paths& paths, std::string_view host,
                 const Job& started) {
  return replace_file(paths.tmp(), paths.running_file(started.id, host),
                      serialize_job(started));
}

std::expected<void, std::string> return_to_pending(const Paths& paths,
                                                   std::string_view host,
                                                   const Job& job) {
  const fs::path running = paths.running_file(job.id, host);
  // A failed write is ignored: the move below brings the file to pending/ in
  // any case, and the next start writes a new record over a stale one.
  std::ignore = replace_file(paths.tmp(), running, serialize_job(job));
  if (claim(running, paths.pending_file(job.id)) == ClaimResult::lost) {
    return std::unexpected(
        std::format("cannot return to pending/ ({})", running.string()));
  }
  return {};
}

std::vector<int64_t> list_active_ids(const Paths& paths) {
  std::vector<int64_t> ids = list_pending_ids(paths);
  for (const std::string& name : list_names(paths.running())) {
    if (const auto parsed = parse_running_name(name)) {
      ids.push_back(parsed->id);
    }
  }
  std::ranges::copy(list_pending_ids(paths), std::back_inserter(ids));
  std::ranges::sort(ids);
  return ids;
}

bool parents_done(const Paths& paths, const Job& job,
                  const std::vector<int64_t>& active) {
  return std::ranges::all_of(job.after, [&](int64_t parent) {
    if (std::ranges::binary_search(active, parent)) return false;
    // Read after the other folders: a job reaches done/ last.
    const std::optional<Job> done = read_job(paths.done_file(parent));
    if (done) return succeeded(*done);
    return !path_exists(paths.done_file(parent));  // Unreadable: wait.
  });
}

std::optional<int64_t> failed_parent(const Paths& paths, const Job& job) {
  for (const int64_t parent : job.after) {
    const std::optional<Job> done = read_job(paths.done_file(parent));
    if (done && !succeeded(*done)) {
      return parent;
    }
  }
  return std::nullopt;
}

bool cancel_requested(const Paths& paths, int64_t id) {
  return path_exists(paths.cancel_marker(id));
}

std::optional<std::string> fit_problem(const std::vector<NodeStatus>& nodes,
                                       const SubmitRequest& request) {
  // Every node file counts, alive or not: a dead node may come back.
  if (nodes.empty()) return std::nullopt;
  const size_t want_gpus = request.gpus, want_cpus = request.cpus;
  size_t max_gpus = 0, max_cpus = 0;
  size_t max_cpus_with_gpus = 0;  // Most cores of a node with enough GPUs.
  for (const NodeStatus& node : nodes) {
    const size_t gpus = node.info.gpus.size(), cpus = node.info.cores.size();
    max_gpus = std::max(max_gpus, gpus);
    max_cpus = std::max(max_cpus, cpus);
    if (gpus >= want_gpus) {
      max_cpus_with_gpus = std::max(max_cpus_with_gpus, cpus);
    }
  }
  if (want_gpus > max_gpus) {
    return std::format("no node has {} GPUs (largest: {})", want_gpus,
                       max_gpus);
  }
  if (want_cpus > max_cpus) {
    return std::format("no node has {} CPUs (largest: {})", want_cpus,
                       max_cpus);
  }
  // Each value fits some node, but one node must fit both.
  if (want_cpus > max_cpus_with_gpus) {
    return std::format(
        "no node has {} GPUs and {} CPUs (largest with {} GPUs: {} CPUs)",
        want_gpus, want_cpus, want_gpus, max_cpus_with_gpus);
  }
  return std::nullopt;
}

std::expected<int64_t, std::string> submit_job(const Paths& paths,
                                               const SubmitRequest& request,
                                               FsClock& clock) {
  if (request.gpus < 0) return std::unexpected("--gpus must not be negative");
  if (request.cpus < 1) return std::unexpected("--cpus must be at least 1");
  if (request.command.empty()) return std::unexpected("no command given");
  std::error_code ec;
  if (fs::exists(paths.drain(), ec)) {
    return std::unexpected("the queue is down; run `leslie up` first");
  }

  if (const auto problem = fit_problem(read_nodes(paths, clock), request)) {
    return std::unexpected(*problem);
  }

  // A parent that succeeded has no file, so an ID that was handed out counts.
  // A file is checked as well, for an ID file this listing does not show yet.
  const int64_t latest = latest_id(paths);
  for (const int64_t parent : request.after) {
    if (parent > latest && !waits_or_runs(paths, parent) &&
        !path_exists(paths.done_file(parent))) {
      return std::unexpected(std::format("--after: no job {}", parent));
    }
  }

  const fs::path cwd = fs::current_path(ec);
  if (ec) {
    return std::unexpected(
        std::format("cannot read the working directory: {}", ec.message()));
  }

  Job job;
  job.cwd = cwd.string();
  job.gpus = request.gpus;
  job.cpus = request.cpus;
  job.submitted_at = std::time(nullptr);
  job.args = request.command;
  job.env = current_environment();
  job.after = request.after;
  try {
    job.id = allocate_id(paths);
  } catch (const std::exception& e) {
    return std::unexpected(std::string(e.what()));
  }
  // A failure here leaves a gap in the IDs, which is harmless.
  if (!create_exclusive(paths.tmp(), paths.pending_file(job.id),
                        serialize_job(job))) {
    return std::unexpected(std::format("cannot write the job file in {}",
                                       paths.pending().string()));
  }
  return job.id;
}

std::expected<void, std::string> finish_job(const Paths& paths,
                                            std::string_view host, Job& job,
                                            std::optional<int> exit_code) {
  if (!job.result) end_job(job, end_result(paths, job.id, exit_code));
  if (succeeded(job)) {
    // A missing file counts as deleted: a lost reply can hide a removal.
    std::error_code ec;
    fs::remove(paths.running_file(job.id, host), ec);
    if (ec) return std::unexpected("cannot delete the job file");
    fs::remove(paths.cancel_marker(job.id), ec);
    return {};
  }
  return write_finished(paths, paths.running_file(job.id, host), job);
}

CancelOutcome cancel_job(const Paths& paths, int64_t id) {
  if (path_exists(paths.done_file(id))) {
    return CancelOutcome{Kind::already_finished, {}};
  }
  if (const auto waiting = cancel_waiting(paths, id)) return *waiting;
  const auto running = find_running(paths, id);
  if (!running) {
    // It may have ended since the first look, or succeeded and left no file.
    if (path_exists(paths.done_file(id)) || id <= latest_id(paths)) {
      return CancelOutcome{Kind::already_finished, {}};
    }
    return CancelOutcome{Kind::no_such_job, {}};
  }
  return cancel_running(paths, id, running->host);
}

bool drop_marker_of_finished_job(const Paths& paths, int64_t id) {
  if (!path_exists(paths.done_file(id)) && waits_or_runs(paths, id)) {
    return false;
  }
  std::error_code ec;
  return fs::remove(paths.cancel_marker(id), ec);
}

}  // namespace leslie
