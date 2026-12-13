#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "fsops.hpp"
#include "job.hpp"

namespace leslie {

// The one place that knows where every queue file lives.
struct Paths {
  // The queue folder: `$LESLIE_HOME`, by default `~/.leslie`.
  fs::path home;

  // The folder of waiting jobs.
  fs::path pending() const { return home / "pending"; }
  // The folder of running jobs and their cancel markers.
  fs::path running() const { return home / "running"; }
  // The folder of finished jobs.
  fs::path done() const { return home / "done"; }
  // The folder of node files, one for each worker.
  fs::path nodes() const { return home / "nodes"; }
  // The folder of job logs and worker logs.
  fs::path logs() const { return home / "logs"; }
  // The folder of temp files. A file is written here, then linked or renamed
  // into place.
  fs::path tmp() const { return home / "tmp"; }
  // The folder with one file for each job ID that was handed out.
  fs::path ids() const { return home / "ids"; }
  // The hosts file: one host name for each line.
  fs::path hosts() const { return home / "hosts"; }
  // The DRAIN file. While it exists, the queue takes no new job and the workers
  // stop once their jobs end.
  fs::path drain() const { return home / "DRAIN"; }

  // The file of a waiting job: `pending/<id>.job`.
  fs::path pending_file(int64_t id) const {
    return pending() / (std::to_string(id) + ".job");
  }
  // The file of a running job: `running/<id>.<host>.job`.
  fs::path running_file(int64_t id, std::string_view host) const {
    return running() / (std::to_string(id) + "." + std::string(host) + ".job");
  }
  // The marker that asks a worker to cancel a running job:
  // `running/<id>.cancel`.
  fs::path cancel_marker(int64_t id) const {
    return running() / (std::to_string(id) + ".cancel");
  }
  // The file of a finished job: `done/<id>.job`.
  fs::path done_file(int64_t id) const {
    return done() / (std::to_string(id) + ".job");
  }
  // The log of a job: `logs/<id>.log`.
  fs::path log_file(int64_t id) const {
    return logs() / (std::to_string(id) + ".log");
  }
  // The node file of a host: `nodes/<host>`.
  fs::path node_file(std::string_view host) const {
    return nodes() / std::string(host);
  }
  // The log of the worker of a host: `logs/worker-<host>.log`.
  fs::path worker_log(std::string_view host) const {
    return logs() / ("worker-" + std::string(host) + ".log");
  }
};

// Finds the queue folder from the environment.
//
// It is `$LESLIE_HOME`, else `$HOME/.leslie`. An empty variable counts as
// unset.
//
// Returns the paths of the queue.
//
// Throws std::runtime_error if neither variable is set.
Paths paths_from_env();

// Creates the queue folders: pending, running, done, nodes, logs, tmp and ids.
// It is safe to call again.
// Throws std::runtime_error on failure.
void init_dirs(const Paths& paths);

// The parts of the name of a file in `running/`.
struct RunningName {
  // The job ID.
  int64_t id;
  // The host that runs the job.
  std::string host;
};

// Splits the name `<id>.<host>.job` of a file in `running/`. The host may
// contain dots.
// Returns the ID and the host, or nothing for any other name.
[[nodiscard]] std::optional<RunningName> parse_running_name(
    std::string_view filename);

// Finds the file of a running job by the names in `running/`.
// Returns the ID and host of the file, or nothing if no file there has that ID.
[[nodiscard]] std::optional<RunningName> find_running(const Paths& paths,
                                                      int64_t id);

// Lists the job files of a folder.
//
// It reads the `<id>.job` files in `dir` and ignores other names. A missing
// `dir` gives an empty list. `dir` is `pending/` or `done/`: the files of
// `running/` also have a host in their name (see parse_running_name).
//
// Returns the job IDs, in ascending numeric order.
std::vector<int64_t> list_job_ids(const fs::path& dir);

// Lists the waiting jobs.
//
// It reads the `<id>.job` files in `pending/` and ignores other names. A
// missing `pending/` gives an empty list.
//
// Returns the job IDs, in ascending numeric order.
std::vector<int64_t> list_pending_ids(const Paths& paths);

// Lists the cancel markers of `running/`.
//
// It reads the `<id>.cancel` files in `running/` and ignores other names. A
// missing `running/` gives an empty list. It never throws.
//
// Returns the job IDs, in ascending numeric order.
std::vector<int64_t> list_cancel_ids(const Paths& paths);

// Hands out a new job ID.
//
// It creates `ids/<n>`, where `n` is the largest existing number plus 1 (the
// first is 1). It is safe across processes and hosts: a lost race is retried.
// Then it deletes the ID files more than 1000 below `n`, so `ids/` stays small.
//
// Returns the new ID.
//
// Throws std::runtime_error if `ids/` cannot be written or after too many lost
// races.
[[nodiscard]] int64_t allocate_id(const Paths& paths);

// Gives the largest job ID handed out so far, or 0 if there is none.
[[nodiscard]] int64_t latest_id(const Paths& paths);

// Reads a job ID from the digits of a file name.
//
// An ID is the canonical form of a positive number: digits only, no sign and no
// leading zero, so "007" is not an ID (the file of job 7 is "7.job").
//
// `digits` is the part of the file name that holds the ID.
//
// Returns the ID, or nothing if `digits` is not in that form or is too large.
[[nodiscard]] std::optional<int64_t> parse_file_id(std::string_view digits);

// Reads and parses one job file.
// `file` is the path of a job file in pending/, running/ or done/.
//
// Returns the job, or nothing if the file is gone (a worker may have moved it),
// cannot be read or is malformed.
[[nodiscard]] std::optional<Job> read_job(const fs::path& file);

// Reads and parses the file of the waiting job `id`: `pending/<id>.job`.
// Returns the job, or nothing if the file is gone (a worker may have claimed
// it), cannot be read or is malformed.
[[nodiscard]] std::optional<Job> read_pending_job(const Paths& paths,
                                                  int64_t id);

// Tells whether the file of the waiting job `id` exists.
[[nodiscard]] bool pending_exists(const Paths& paths, int64_t id);

}  // namespace leslie
