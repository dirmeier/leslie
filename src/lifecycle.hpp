#pragma once

#include <cstdint>
#include <expected>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "fsops.hpp"
#include "job.hpp"
#include "node.hpp"
#include "queue.hpp"

namespace leslie {

// What the user asks for in `leslie submit`.
struct SubmitRequest {
  // The number of GPUs.
  int gpus;
  // The number of CPU cores.
  int cpus;
  // The command and its arguments.
  std::vector<std::string> command;
  // The jobs that must end `done` before this one starts.
  std::vector<int64_t> after = {};
};

// Tells why no node can ever run a request.
// Returns a message, or nothing if some node, alive or not, has enough GPUs and
// cores for it, or if `nodes` is empty (nothing is known).
[[nodiscard]] std::optional<std::string> fit_problem(
    const std::vector<NodeStatus>& nodes, const SubmitRequest& request);

// Queues a job.
//
// It writes `pending/<id>.job` with the working folder and the environment of
// this process. It does not create the folders (see init_dirs).
//
// It refuses a bad value, a queue that is down (the DRAIN file exists), and a
// request that no node can ever fit: no node file shows one node, alive or not,
// with enough GPUs and enough cores. With no node file at all, a job is
// accepted.
//
// `clock` is the filesystem clock of the command, for the check of the nodes.
//
// Returns the new job ID, or a message for the user.
[[nodiscard]] std::expected<int64_t, std::string> submit_job(
    const Paths& paths, const SubmitRequest& request, FsClock& clock);

// Claims a waiting job for this host: `pending/<id>.job` moves to
// `running/<id>.<host>.job`, with a rename. Of all workers that try, one wins.
// Returns `won` if this caller got the job, `lost` if another one did or the
// job is not in `pending/` any more.
[[nodiscard]] ClaimResult claim_job(const Paths& paths, int64_t id,
                                    std::string_view host);

// Writes the record of a started job into its running file. A job never runs
// without a record, so the child waits for this write.
//
// `started` is the job with its record set. It is written as it is.
//
// Returns true if the file is on disk.
[[nodiscard]] bool save_record(const Paths& paths, std::string_view host,
                               const Job& started);

// Gives a claimed job back after a failed start: `running/<id>.<host>.job`
// moves back to `pending/<id>.job`, without a record.
//
// `job` is the job as it was submitted, with no record. A failed write of it is
// not retried: the move back brings the file to `pending/` in any case.
//
// Returns nothing on success, else `cannot return to pending/ (<file>)`.
std::expected<void, std::string> return_to_pending(const Paths& paths,
                                                   std::string_view host,
                                                   const Job& job);

// Tells whether `leslie cancel` has asked to stop a job: its cancel marker
// exists.
[[nodiscard]] bool cancel_requested(const Paths& paths, int64_t id);

// Ends a job and moves it to `done/`.
//
// If `job` has no result yet, it gets one: cancelled if the cancel marker
// exists, else exited if `exit_code` is set, else lost. Then the environment is
// dropped. The job keeps its result after a failure, so a retry does not
// compute it again, and `exit_code` is ignored once a result is set.
//
// A job that exited with status 0 is deleted: its running file is removed,
// then its cancel marker. Its log stays. Any other job keeps its file: write
// the job over `running/<id>.<host>.job`, move it to `done/`, then remove the
// cancel marker. A failure leaves the file in `running/`, so the call can run
// again.
//
// `job` is the job, with its result if it has one. `exit_code` is the exit
// status of the job, if the worker saw it.
//
// Returns nothing on success, else `cannot delete the job file`,
// `cannot write the result` or `cannot move to done/`.
std::expected<void, std::string> finish_job(const Paths& paths,
                                            std::string_view host, Job& job,
                                            std::optional<int> exit_code);

// Tells whether every job in `job.after` succeeded, so `job` may start. A job
// that succeeded leaves no file, so a parent succeeded when it is in none of
// `pending/`, `running/` and `done/`, or is in `done/` with exit status 0 (a
// file from before successful jobs were deleted). A parent that failed, was
// cancelled or was lost keeps `job` waiting until `clear` cancels it.
//
// `active` is the sorted list of the IDs in `pending/` and `running/`, read
// once for all jobs of a poll (see list_active_ids). Only `done/` is read here.
[[nodiscard]] bool parents_done(const Paths& paths, const Job& job,
                                const std::vector<int64_t>& active);

// Lists the IDs in `pending/` and `running/`, for parents_done(). It reads
// `pending/`, `running/`, then `pending/` again: the order a job moves, and
// back, for a job that fails to start. Run it before parents_done() reads
// `done/`. Returns the IDs, sorted, once or more each.
[[nodiscard]] std::vector<int64_t> list_active_ids(const Paths& paths);

// Finds a parent of `job` that is in `done/` but did not exit with status 0,
// so `job` can never start.
// Returns the ID of the first such parent, or nothing.
[[nodiscard]] std::optional<int64_t> failed_parent(const Paths& paths,
                                                   const Job& job);

// Removes the cancel marker of a job that has ended: it is in `done/`, or it
// succeeded and is in no folder. Nobody reads the marker any more. Any other
// marker is left alone. An error is ignored.
// Returns true if it removed a marker.
bool drop_marker_of_finished_job(const Paths& paths, int64_t id);

// What `cancel_job` did.
struct CancelOutcome {
  enum class Kind {
    cancelled,         // The job was waiting. It is in `done/` as cancelled.
    requested,         // The job runs. Its cancel marker is written and the
                       // worker of its node answers.
    unreachable,       // The marker is written, but no worker answers there.
    already_finished,  // The job is in `done/` with its result.
    no_such_job,       // No file of this job in `pending/`, `running/` or
                       // `done/`.
    failed             // A read or a write did not work.
  };
  Kind kind;
  // For `unreachable`: `node <host>, process group <pgid>`, with `unknown` for
  // a job that has no record. For `failed`: the message for the user. Empty
  // for the others.
  std::string detail;
};

// `leslie cancel`: stops a job that has not finished.
//
// A waiting job moves to `done/` as cancelled. For a running job it writes the
// cancel marker, and the worker of its node does the rest. A job that ended in
// the meantime is `already_finished`. It prints nothing.
//
// Returns what happened.
[[nodiscard]] CancelOutcome cancel_job(const Paths& paths, int64_t id);

}  // namespace leslie
