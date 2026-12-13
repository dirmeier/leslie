#include "worker.hpp"

#include <signal.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <ctime>
#include <exception>
#include <format>
#include <iterator>
#include <map>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#include "fsops.hpp"
#include "hostlock.hpp"
#include "job_process.hpp"
#include "launch.hpp"
#include "lifecycle.hpp"
#include "node.hpp"
#include "queue.hpp"
#include "util.hpp"

namespace leslie {
namespace {

// Gives the current time. It is the clock that submit_job() uses for
// `submitted_at`.
// Returns seconds since the epoch.
int64_t now() { return static_cast<int64_t>(std::time(nullptr)); }

// A file in `tmp/` this old is the leftover of a crash.
constexpr int64_t stale_temp_seconds = int64_t{24} * 60 * 60;

// Runs one step of a poll. An exception is one line on stderr, and the poll
// goes on.
// `what` is the name of the step, for the error line.
template <typename Step>
void run_step(const char* what, Step&& step) {
  try {
    step();
  } catch (const std::exception& e) {
    log_message("{}: {}", what, e.what());
  }
}

}  // namespace

Worker::Worker(WorkerConfig config) : config_(std::move(config)) {
  try {
    recover();
    remove_stale_temp_files(config_.paths.tmp(), stale_temp_seconds);
  } catch (const std::exception& e) {
    log_message("recovery: {}", e.what());
  }
}

void Worker::recover() {
  // The names are taken first, because the loop moves files out of running/.
  std::vector<std::pair<fs::path, RunningName>> files;
  std::error_code ec;
  for (fs::directory_iterator it(config_.paths.running(), ec), end;
       !ec && it != end; it.increment(ec)) {
    const auto name = parse_running_name(it->path().filename().string());
    if (name && name->host == config_.host) {
      files.emplace_back(it->path(), *name);
    }
  }
  if (ec) log_message("recovery: cannot list running/: {}", ec.message());
  std::ranges::sort(files, {}, [](const auto& f) { return f.second.id; });
  for (const auto& [file, name] : files) {
    try {
      recover_file(file, name);
    } catch (const std::exception& e) {
      log_message("{}: {}", file.filename().string(), e.what());
    }
  }
}

void Worker::recover_file(const fs::path& file, const RunningName& name) {
  const std::string filename = file.filename().string();
  const std::optional<std::string> text = read_file(file);
  const std::optional<Job> parsed = text ? parse_job(*text) : std::nullopt;
  if (!parsed) {
    log_message("running/{}: cannot be read or parsed; left alone", filename);
    return;
  }
  if (parsed->id != name.id) {
    log_message("running/{}: the job has another ID; left alone", filename);
    return;
  }
  Job job = *parsed;
  // Rule 1: a file with a result only moves. Rules 2 to 4: a job is kept only
  // if it has a record of this boot and its group is still the job's.
  if (!job.result && job.record && job.record->boot_id == config_.boot_id) {
    JobProcess process = JobProcess::inherited(job.id, job.record->pgid,
                                               job.record->leader_start);
    if (process.running()) {
      const int64_t id = job.id;  // Read before the move: the order is unset.
      table_.emplace(id, Entry{.job = std::move(job), .process = process});
      return;
    }
  }
  const auto ended = finish_job(config_.paths, config_.host, job, std::nullopt);
  if (!ended)
    log_message("running/{}: {}; left alone", filename, ended.error());
}

bool Worker::tick() {
  const Paths& paths = config_.paths;
  const bool draining = path_exists(paths.drain());
  run_step("node file", [&] { write_node_file(); });
  run_step("cancel markers", [&] { handle_cancel_markers(); });
  run_step("collect", [&] { collect(); });
  if (!draining) run_step("start jobs", [&] { start_jobs(); });

  // DRAIN is read again: it may have appeared while this poll ran.
  if (path_exists(paths.drain()) && table_.empty()) {
    std::error_code ec;
    fs::remove(paths.node_file(config_.host), ec);
    if (ec) log_message("cannot delete the node file: {}", ec.message());
    return false;
  }
  return true;
}

void Worker::write_node_file() const {
  const NodeInfo info{config_.host, getpid(), process_start_time(getpid()),
                      config_.gpus, config_.cores};
  const fs::path file = config_.paths.node_file(config_.host);
  if (!replace_file(config_.paths.tmp(), file, serialize_node(info))) {
    throw std::runtime_error(std::format("cannot write {}", file.string()));
  }
}

void Worker::handle_cancel_markers() {
  const Paths& paths = config_.paths;
  for (const int64_t id : list_cancel_ids(paths)) {
    try {
      const auto entry = table_.find(id);
      if (entry != table_.end()) {
        // An ended job (its result waits for a move) has no group to signal.
        if (!entry->second.job.result) {
          entry->second.process.stop(
              std::chrono::seconds(config_.cancel_grace_seconds));
        }
      } else {
        // Drops the marker if the job is finished. Else it is another host's
        // job, or one that has not started: not ours.
        drop_marker_of_finished_job(paths, id);
      }
    } catch (const std::exception& e) {
      log_message("job {}: {}", id, e.what());
    }
  }
}

void Worker::collect() {
  for (auto it = table_.begin(); it != table_.end();) {
    bool released = false;
    try {
      released = collect_entry(it->second);
    } catch (const std::exception& e) {
      log_message("job {}: {}", it->first, e.what());
    }
    it = released ? table_.erase(it) : std::next(it);
  }
}

bool Worker::collect_entry(Entry& entry) {
  Job& job = entry.job;
  if (!job.result && entry.process.running()) return false;
  // finish_job keeps the result on `job` while the write or the move fails, so
  // the next poll does not compute it again.
  const auto ended =
      finish_job(config_.paths, config_.host, job, entry.process.exit_code());
  if (!ended) log_message("job {}: {}; will retry", job.id, ended.error());
  return ended.has_value();
}

const Job* Worker::read_pending(int64_t id) {
  const auto [entry, is_new] = waiting_.try_emplace(id);
  std::optional<Job>& job = entry->second.job;
  if (job) return &*job;
  job = read_pending_job(config_.paths, id);
  if (job && job->id != id) job.reset();
  // A file that is gone was taken by another worker: that is not named.
  if (!job && is_new && pending_exists(config_.paths, id)) {
    log_message("pending/{}.job: cannot be read or parsed; skipped", id);
  }
  return job ? &*job : nullptr;
}

void Worker::start_jobs() {
  const std::vector<int64_t> ids = list_pending_ids(config_.paths);
  // `ids` is in ascending order.
  std::erase_if(waiting_, [&](const auto& entry) {
    return !std::ranges::binary_search(ids, entry.first);
  });
  const auto now = std::chrono::steady_clock::now();
  // Read once for all jobs, so a big sweep with --after costs a few listings.
  std::optional<std::vector<int64_t>> active;
  std::vector<Request> requests;
  for (const int64_t id : ids) {
    const Job* const job = read_pending(id);
    if (job == nullptr || waiting_.at(id).retry_at > now) continue;
    if (!job->after.empty()) {
      if (!active) active = list_active_ids(config_.paths);
      if (!parents_done(config_.paths, *job, *active)) continue;
    }
    requests.push_back(Request{id, job->gpus, job->cpus});
  }
  for (const Assignment& assignment : place(free_resources(), requests)) {
    // read_pending gives the job that it read for `requests` above.
    const Job* const job = read_pending(assignment.id);
    if (job == nullptr) continue;
    try {
      start_job(assignment, *job);
    } catch (const std::exception& e) {
      log_message("job {}: {}", assignment.id, e.what());
    }
  }
}

void Worker::start_job(const Assignment& assignment, const Job& job) {
  const Paths& paths = config_.paths;
  if (claim_job(paths, job.id, config_.host) == ClaimResult::lost) return;

  std::optional<Record> record;
  const auto write_record = [&](pid_t pid) {
    try {
      const std::optional<int64_t> start = process_start_time(pid);
      if (!start) return false;
      Job started = job;
      started.record = Record{assignment.gpus, assignment.cores, pid, now(),
                              *start,          config_.boot_id};
      if (!save_record(paths, config_.host, started)) return false;
      record = started.record;
      return true;
    } catch (...) {
      return false;
    }
  };
  std::optional<Launched> launched;
  try {
    launched = launch(job, assignment, paths.log_file(job.id), write_record);
  } catch (const std::exception& e) {
    log_message("job {}: {}", job.id, e.what());
  }
  if (launched) {
    Entry entry{.job = job,
                .process = JobProcess::forked(job.id, launched->pid)};
    entry.job.record = record;
    table_.emplace(job.id, std::move(entry));
    return;
  }

  // The job did not start. The user may have cancelled it while it was being
  // claimed: then it ends cancelled, it must not run later. If that cannot be
  // written, it goes back to pending/ with its marker, and the next poll tries
  // again.
  log_message("job {}: did not start", job.id);
  if (cancel_requested(paths, job.id)) {
    Job ended = job;
    if (finish_job(paths, config_.host, ended, std::nullopt)) {
      log_message("job {}: was cancelled; it ends as cancelled", job.id);
      return;
    }
  }
  // It goes back to pending/ as it was submitted. The record may have been
  // written before the failure, and return_to_pending takes it out.
  log_message("job {}: back to pending; it waits {} s", job.id,
              config_.start_retry_seconds);
  waiting_.at(job.id).retry_at =
      std::chrono::steady_clock::now() +
      std::chrono::seconds(config_.start_retry_seconds);
  if (const auto returned = return_to_pending(paths, config_.host, job);
      !returned) {
    log_message("job {}: {}", job.id, returned.error());
  }
}

Free Worker::free_resources() const {
  std::set<std::string> taken_gpus;
  std::set<int> taken_cores;
  for (const auto& [id, entry] : table_) {
    const std::optional<Record>& record = entry.job.record;
    if (!record) continue;  // Never: a job in the table has a record.
    taken_gpus.insert(record->gpus.begin(), record->gpus.end());
    taken_cores.insert(record->cores.begin(), record->cores.end());
  }
  Free free;
  for (const GpuInfo& gpu : config_.gpus) {
    if (!taken_gpus.contains(gpu.uuid)) free.gpus.push_back(gpu.uuid);
  }
  for (const int core : config_.cores) {
    if (!taken_cores.contains(core)) free.cores.push_back(core);
  }
  return free;
}

int run_worker(const Paths& paths) {
  // `launch` writes to a pipe whose reader may have died. SIGCHLD is already
  // at its default, because `main` reset it before any command ran.
  struct sigaction ignore = {};
  ignore.sa_handler = SIG_IGN;
  sigemptyset(&ignore.sa_mask);
  sigaction(SIGPIPE, &ignore, nullptr);

  init_dirs(paths);
  const std::string host = local_host_name();
  if (host.empty() || host.find('/') != std::string::npos) {
    print_error("cannot use the host name '{}'", host);
    return 1;
  }
  // Kept until this function returns: the lock lives as long as the worker.
  // A worker that `down` has just drained deletes its node file in its last
  // poll but frees the lock only when its process ends, a few ms later: an
  // `up` in that gap waits up to 1 s. Only a worker that stays costs the wait.
  std::optional<HostLock> lock = HostLock::acquire(host_lock_name());
  for (int tries = 0; !lock && tries < 10; ++tries) {
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    lock = HostLock::acquire(host_lock_name());
  }
  if (!lock) return worker_already_running;

  std::vector<GpuInfo> gpus =
      filter_gpus(discover_gpus(), get_env("CUDA_VISIBLE_DEVICES"));
  std::vector<int> cores = discover_cores();
  std::string boot_id = read_boot_id();
  if (cores.empty() || boot_id.empty()) {
    print_error("cannot read the cores or the boot id of this host");
    return 1;
  }

  if (!detach(paths.worker_log(host))) return 0;  // The first parent.

  log_line(std::format("worker started: host {} pid {} gpus {} cores {}", host,
                       getpid(), gpus.size(), cores.size()));
  Worker worker(WorkerConfig{.paths = paths,
                             .host = host,
                             .gpus = std::move(gpus),
                             .cores = std::move(cores),
                             .boot_id = std::move(boot_id)});
  while (worker.tick()) std::this_thread::sleep_for(std::chrono::seconds(2));
  return 0;
}

}  // namespace leslie
