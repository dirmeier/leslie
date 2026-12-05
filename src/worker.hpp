#pragma once

#include <chrono>
#include <cstdint>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <vector>

#include "job.hpp"
#include "job_process.hpp"
#include "queue.hpp"
#include "resources.hpp"

namespace leslie {

// What a Worker needs to know about its host.
struct WorkerConfig {
  // The queue folders.
  Paths paths;
  // The name of this host. It names the files in `running/` and `nodes/`.
  std::string host;
  // The GPUs that jobs may use.
  std::vector<GpuInfo> gpus;
  // The logical cores that jobs may use.
  std::vector<int> cores;
  // The boot ID of this host. A job record from another boot is stale.
  std::string boot_id;
  // How long a job gets between SIGTERM and SIGKILL after a cancel.
  int cancel_grace_seconds = 10;
  // How long a job that did not start waits in `pending/` before the worker
  // tries it again.
  int start_retry_seconds = 60;
};

// The worker of one host: it starts the jobs of `pending/` on the GPUs and
// cores it has free, and moves the finished ones to `done/`. It never kills or
// reruns a job by itself. Everything it writes goes through the rules of
// `fsops.hpp`.
//
// The constructor runs the startup recovery over `running/<id>.<host>.job`. A
// file with a result moves to `done/`. A file with no record or with
// another boot_id is LOST. Any other file stays as a job of an earlier worker
// if group_is_ours() says its process group is still the job's, and is LOST if
// not. A job whose cancel marker exists ends as cancelled instead of LOST. The
// marker of a job that has moved to `done/` is deleted. Files of other hosts,
// files that cannot be parsed and the markers of any other job are not touched;
// a file left alone is named on stderr. The constructor writes no node file and
// throws nothing.
//
// A `running/<id>.cancel` marker of a job the worker holds makes tick() send
// SIGTERM to the job's process group once, and SIGKILL once after
// `cancel_grace_seconds` if the group is still there. A job this worker forked
// is signalled with no tag check (its unreaped leader or a live member holds
// the group ID, and jobs that clear their environment carry no tag). A job of
// an earlier worker is signalled only while group_is_ours() holds. The job ends
// as cancelled. The marker of a job that is in `done/` is deleted; any other
// marker is left alone.
//
// What run_worker() must do, because Worker does not change any process-wide
// state:
//  - ignore SIGPIPE (`launch` writes to a pipe whose reader may have died);
//  - leave SIGCHLD at its default, which `main` sets before any command runs
//    (an ignored one survives exec); a caller other than `main` must set it
//    too. Never reap children other than Worker's own (Worker waits for each
//    of its leaders by pid, and ECHILD means LOST);
//  - keep fds 0, 1 and 2 open (`detach` does);
//  - keep the HostLock object alive for the whole life of the worker;
//  - call tick() about every 2 seconds;
//  - start no other child processes.
class Worker {
public:
  // Runs the startup recovery. See the notes on the class.
  explicit Worker(WorkerConfig config);
  Worker(const Worker&) = delete;
  Worker& operator=(const Worker&) = delete;

  // Runs one poll and never sleeps. The steps are: write the node file, handle
  // the cancel markers, collect finished jobs, start new jobs (not while DRAIN
  // exists), and check whether to exit.
  //
  // A failure inside a step is one line on stderr, and the poll goes on.
  //
  // Returns false when the worker should exit: DRAIN exists and no job runs.
  // The node file is deleted then. True otherwise.
  bool tick();

  // Computes the GPUs and cores that no job holds.
  // Returns the free GPUs and cores.
  Free free_resources() const;

private:
  // A running job. Its record is always set. Its GPUs and cores are taken until
  // the entry is released, after the move to `done/` has worked.
  struct Entry {
    // The job, with its record. `job.result` is set once the job has ended, and
    // kept while the write or the move to `done/` fails, so the next poll
    // neither waits for the leader again nor computes another result. Such an
    // entry is never signalled.
    Job job;
    // The process group of the job: this worker forked it, or an earlier worker
    // did.
    JobProcess process;
  };

  // A file in `pending/` that this worker has seen. A pending file never
  // changes, so each tick reads only the new ones. The entry is dropped when
  // the file leaves `pending/`.
  struct Waiting {
    // The job, or nothing if the file cannot be read or parsed. That is named
    // on stderr once, when the entry is made.
    std::optional<Job> job;
    // The job may start from this time on. A job that did not start waits
    // here, so a job that cannot start (the disk is full) is not claimed and
    // given back at every poll. The default is a time in the past.
    std::chrono::steady_clock::time_point retry_at;
  };

  // Runs the startup recovery over the files of this host in `running/`, in ID
  // order. A failure on one file is logged, and the others go on.
  void recover();

  // Recovers one file. See the notes on the class for the rules.
  // `name` is the ID and host parsed from the file name.
  void recover_file(const fs::path& file, const RunningName& name);

  // Writes the node file of this host.
  //
  // Throws std::runtime_error if the file cannot be written.
  void write_node_file() const;

  // Handles the `<id>.cancel` markers in `running/`. A job this worker holds
  // gets its next signal. The marker of a finished job is deleted.
  void handle_cancel_markers();

  // Calls collect_entry() on every job and drops the ones it releases.
  void collect();

  // Checks whether a job has ended. If so, it writes the result and moves the
  // file to `done/`.
  // Returns true if the job is in `done/` and the entry can go. False if the
  // job still runs or a write failed, so the next poll tries again.
  bool collect_entry(Entry& entry);

  // Starts the waiting jobs that fit the free GPUs and cores. A file in
  // `pending/` that cannot be parsed is skipped and named once on stderr.
  void start_jobs();

  // Looks up the pending job `id` in `waiting_`, and reads its file if the job
  // is not there yet.
  // Returns the job, or null if the file cannot be read or parsed or another
  // worker took it.
  const Job* read_pending(int64_t id);

  // Claims a job, starts it and writes its record.
  //
  // If the job does not start, it ends as cancelled when its cancel marker
  // exists, and goes back to `pending/` when not. A job that goes back waits
  // `start_retry_seconds` before the next try.
  void start_job(const Assignment& assignment, const Job& job);

  WorkerConfig config_;
  // The jobs this worker holds, by job ID.
  std::map<int64_t, Entry> table_;
  // The files of `pending/` seen so far, by job ID.
  std::map<int64_t, Waiting> waiting_;
};

// The exit status of `leslie worker` when a worker already runs on this host.
inline constexpr int worker_already_running = 3;

// `leslie worker`: takes the host lock, discovers this host, detaches, then
// polls a Worker every 2 seconds until tick() says stop. See the notes on
// Worker for the process-wide state it sets.
//
// Returns the exit code of the process: 0 in the first parent after the daemon
// has started and in the daemon after a drain, worker_already_running if a
// worker already runs on this host (it says nothing), 1 with a line on stderr
// if the host cannot be used.
//
// Throws std::runtime_error if init_dirs() does.
int run_worker(const Paths& paths);

}  // namespace leslie
