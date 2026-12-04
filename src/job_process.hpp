#pragma once

#include <sys/types.h>

#include <chrono>
#include <cstdint>
#include <optional>
#include <string>

namespace leslie {

// The process group of one running job, as a worker sees it: whether it is
// still there, how its leader ended, and how far its cancel has gone.
//
// A job this worker forked has an unreaped leader or a live member that holds
// the group ID. The worker waits for the leader by pid, and signals the group
// with no tag check, because a job that clears its environment has no tag. A
// job of an earlier worker counts only while group_is_ours() says its group is
// still the job's. Nothing is signalled to any other group.
class JobProcess {
public:
  // A job this worker forked. `leader` is the pid of its leader, which is also
  // the group ID.
  static JobProcess forked(int64_t id, pid_t leader);

  // A job of an earlier worker. `leader_start` is the start time of its leader
  // from the job record.
  static JobProcess inherited(int64_t id, pid_t pgid, int64_t leader_start);

  // Checks without blocking whether the job still runs. For a forked job it
  // waits for the leader first, and sets exit_code() if the leader has ended.
  // Returns true while the group is the job's and has a process.
  [[nodiscard]] bool running();

  // The exit code of the leader of a forked job: its exit status, or 128 plus
  // the signal number. Empty while the leader runs, when the code cannot be
  // read (somebody else took it, which is logged), and for an inherited job.
  std::optional<int> exit_code() const { return exit_code_; }

  // Sends the next cancel signal: SIGTERM at the first call, SIGKILL at the
  // first call after `grace`, and nothing after that. Nothing is sent to a
  // job that does not run.
  void stop(std::chrono::seconds grace);

private:
  // How far the cancel has gone.
  enum class Stop {
    none,       // No signal sent yet.
    term_sent,  // SIGTERM sent. SIGKILL follows at `kill_at_`.
    done        // Nothing more will be sent.
  };

  JobProcess(int64_t id, pid_t pgid, std::optional<int64_t> leader_start)
      : id_(id), pgid_(pgid), leader_start_(leader_start) {}

  int64_t id_;
  pid_t pgid_;
  // Set for a job of an earlier worker. Empty for a job this worker forked.
  std::optional<int64_t> leader_start_;
  // A forked job: the leader has been waited for.
  bool leader_gone_ = false;
  std::optional<int> exit_code_;
  Stop stop_ = Stop::none;
  // When SIGKILL may follow SIGTERM. It uses a monotonic clock, so a clock step
  // cannot change it.
  std::chrono::steady_clock::time_point kill_at_;
};

// Looks for the tag of a job in a process group.
//
// The tag is the entry `LESLIE_JOB_ID=<job_id>` in `/proc/<pid>/environ`. A
// process that ends during the scan, or whose `environ` cannot be read, is
// skipped. It never throws.
//
// Returns true if some process of the group has exactly that entry. It is false
// for `pgid <= 1`.
[[nodiscard]] bool process_group_has_tag(pid_t pgid, int64_t job_id);

// Reads the start time of a process.
//
// It is field 22 of `/proc/<pid>/stat`, in clock ticks since boot. The command
// name can hold `)` and spaces, so the fields are counted from the last `)`. It
// never throws.
//
// Returns the start time, or nothing if the process is gone, is a zombie (state
// `Z`, which counts as gone here) or the file cannot be parsed.
[[nodiscard]] std::optional<int64_t> process_start_time(pid_t pid);

// Tells whether a process group still belongs to a job.
//
// It does if the leader is alive with the recorded start time, or if any member
// carries the tag of the job. The start time alone fails once the leader has
// exited. The tag alone fails for jobs that clear their environment.
//
// Returns true if the group is the job's. It is false for `pgid <= 1`, so
// callers never act on the group of pid 1, of the kernel or of every process
// (-1).
[[nodiscard]] bool group_is_ours(pid_t pgid, int64_t job_id,
                                 int64_t leader_start);

// Reads the boot ID of this host, from `/proc/sys/kernel/random/boot_id`.
// Returns the ID without surrounding white space, or an empty string if it
// cannot be read.
std::string read_boot_id();

}  // namespace leslie
