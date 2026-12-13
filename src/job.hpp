#pragma once

#include <sys/types.h>

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace leslie {

// What a worker writes down about a job it has started. A later worker uses it
// to tell whether the job's process group still belongs to the job.
struct Record {
  // UUIDs of the GPUs the job holds.
  std::vector<std::string> gpus;
  // Logical cores the job is pinned to.
  std::vector<int> cores;
  // Process group ID of the job.
  pid_t pgid;
  // Start of the job: seconds since the epoch, by the clock of its host.
  int64_t started_at;
  // Start time of the group leader, in clock ticks since boot (field 22 of
  // `/proc/<pid>/stat`).
  int64_t leader_start;
  // Boot ID of the host that runs the job.
  std::string boot_id;
};

// How a job ended.
struct Result {
  // The way the job ended.
  enum class Kind {
    exited,     // The command ended by itself. See `exit_code`.
    cancelled,  // `leslie cancel` ended it.
    lost        // It vanished, so nobody knows how it ended.
  } kind;
  // The exit status of the command, or 128 plus the signal number if a signal
  // ended it. It is 0 for the other kinds.
  int exit_code = 0;
  // Seconds since the epoch, by the clock of the host that wrote the result.
  int64_t finished_at = 0;
};

// One job: what the user asked for, and what happened to it.
struct Job {
  // The job ID, from 1 up.
  int64_t id = 0;
  // The working folder of the submitting shell.
  std::string cwd;
  // The number of GPUs the job asked for.
  int gpus = 0;
  // The number of CPU cores the job asked for.
  int cpus = 1;
  // When the job was submitted, in seconds since the epoch.
  int64_t submitted_at = 0;
  // The command and its arguments.
  std::vector<std::string> args;
  // The environment of the submitting shell, as `NAME=VALUE` strings.
  std::vector<std::string> env;
  // The jobs that must end `done` before this one starts (`submit --after`).
  std::vector<int64_t> after;
  // Set once the job has started.
  std::optional<Record> record;
  // Set once the job has ended.
  std::optional<Result> result;
};

// Writes a job as text.
//
// The text is one `key value` pair per line. In values, `\` and newline are
// escaped, so arguments and environment survive byte for byte.
//
// Returns the text of the job file.
std::string serialize_job(const Job& job);

// Reads a job from the text of a job file. It is the inverse of
// serialize_job().
// Returns the job, or nothing if the text is malformed.
[[nodiscard]] std::optional<Job> parse_job(std::string_view text);

}  // namespace leslie
