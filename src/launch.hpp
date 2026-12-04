#pragma once

#include <sys/types.h>

#include <functional>
#include <optional>
#include <string>
#include <vector>

#include "fsops.hpp"
#include "job.hpp"
#include "resources.hpp"

namespace leslie {

// Builds the environment of a job.
//
// It starts from the saved environment of the submitting shell. The order is
// kept, and entries without a name or without `=` are dropped. Names match
// exactly, never by prefix.
//
// The worker's own variables replace the saved ones: `CUDA_VISIBLE_DEVICES`,
// `LESLIE_JOB_ID`, `LESLIE_CPUS` and `LESLIE_GPUS`. It drops `XDG_RUNTIME_DIR`,
// and `TMPDIR` when that is not an existing folder. The four `*_NUM_THREADS`
// variables get the core count unless the saved environment already has them.
//
// `job` is the job. Its saved environment is `job.env`.
//
// Returns the environment, as `NAME=VALUE` strings.
std::vector<std::string> build_job_env(const Job& job, const Assignment& a);

// A job that has started.
struct Launched {
  pid_t pid;  // Also the process group ID once the child has run setsid.
};

// Starts a job.
//
// It forks the child of the job. The child starts a new process group, pins
// itself to `a.cores` and blocks on a pipe. Then `write_record(pid)` stores the
// record. If it returns true, `launch` sends one byte and the child runs the
// command: log to `log`, in `job.cwd`, with build_job_env(). If it returns
// false, or the parent dies first, the child exits without running anything.
//
// A job that fails after the byte (bad working folder, command not found) still
// counts as launched. It ends with exit status 127 and one line in the log.
//
// The caller must ignore SIGPIPE, because a write to a pipe whose reader died
// would kill it.
//
// `log` is the file that receives stdout and stderr of the job. `write_record`
// stores the record of the job, given the process ID of the child. It returns
// true if the record is safe on disk. It must not throw.
//
// Returns the started job, or nothing if the job did not start. In that case
// the child is reaped.
[[nodiscard]] std::optional<Launched> launch(
    const Job& job, const Assignment& a, const fs::path& log,
    std::function_ref<bool(pid_t)> write_record);

}  // namespace leslie
