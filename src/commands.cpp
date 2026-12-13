#include "commands.hpp"

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdlib>
#include <ctime>
#include <format>
#include <fstream>
#include <functional>
#include <iostream>
#include <optional>
#include <print>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#include "cli.hpp"
#include "file_descriptor.hpp"
#include "hostlock.hpp"
#include "job.hpp"
#include "lifecycle.hpp"
#include "ls_view.hpp"
#include "node.hpp"
#include "process.hpp"
#include "queue.hpp"
#include "util.hpp"
#include "worker.hpp"

namespace leslie {
namespace {

// Reads the hosts file: one host name for each line. Blank lines and lines that
// start with `#` are skipped, and blanks around a name are cut.
// Returns the host names. A missing file gives none.
std::vector<std::string> read_hosts_file(const fs::path& file) {
  std::ifstream in(file);
  std::vector<std::string> hosts;
  std::string line;
  while (std::getline(in, line)) {
    const std::string_view host = trim(line);
    if (!host.empty() && host[0] != '#') hosts.emplace_back(host);
  }
  return hosts;
}

// Starts the worker of this machine.
//
// It sets `LESLIE_HOME` in the environment of this process to the absolute
// queue folder, then runs `<self> worker`.
//
// Returns the status of `leslie worker`: 0 if it started,
// worker_already_running if a worker already runs.
int start_local_worker(const Paths& paths, const fs::path& self) {
  setenv("LESLIE_HOME", fs::absolute(paths.home).c_str(), 1);
  return run_argv({self.string(), "worker"});
}

// Whether `status`, from starting a worker, is a failure. A worker that runs
// already is not.
bool worker_failed(int status) {
  return status != 0 && status != worker_already_running;
}

// Names the result of starting a worker, for the output of `up`.
// `status` is the status of `leslie worker`, run here or through ssh.
//
// Returns `started`, `already running` or `failed (status N)`.
std::string start_report(int status) {
  if (status == 0) return "started";
  if (status == worker_already_running) return "already running";
  return std::format("failed (status {})", status);
}

// Whether a job has a log, or a file in any of the folders.
bool job_exists(const Paths& paths, int64_t id) {
  return path_exists(paths.log_file(id)) ||
         path_exists(paths.pending_file(id)) ||
         path_exists(paths.done_file(id)) || find_running(paths, id);
}

// Tells whether a job is waiting, or running on a node that answers. The
// pending file is looked at first: a job moves from pending/ to running/, so
// one that is in neither was in running/ or done/ at the time of the second
// look. Nodes are read once a second at most, and only for a running job.
class JobActivity {
public:
  JobActivity(const Paths& paths, int64_t id)
      : paths_(paths), id_(id), clock_(paths.tmp()) {}

  bool operator()() {
    if (path_exists(paths_.pending_file(id_))) return true;
    const auto running = find_running(paths_, id_);
    if (!running) return false;
    const auto now = Clock::now();
    if (!nodes_read_ || now - *nodes_read_ >= std::chrono::seconds(1)) {
      nodes_ = read_nodes(paths_, clock_);
      nodes_read_ = now;
    }
    return is_alive(nodes_, running->host);
  }

private:
  using Clock = std::chrono::steady_clock;

  const Paths& paths_;
  int64_t id_;
  FsClock clock_;  // One probe file for the whole `logs -f`.
  std::vector<NodeStatus> nodes_;
  std::optional<Clock::time_point> nodes_read_;
};

void pause_between_polls() {
  std::this_thread::sleep_for(std::chrono::milliseconds(200));
}

// Opens the log of a job. With `follow`, it waits for a job that is `active` to
// create the log, but not for a job that a failed parent keeps from starting.
// Returns the file, or nothing after naming the problem on stderr.
std::optional<FileDescriptor> open_log(const Paths& paths, int64_t id,
                                       bool follow, JobActivity& active) {
  const fs::path log = paths.log_file(id);
  for (;;) {
    auto file = FileDescriptor::open_file(log, O_RDONLY | O_CLOEXEC);
    if (file) return std::move(*file);
    if (file.error() != std::errc::no_such_file_or_directory || !follow ||
        !active()) {
      print_error("job {} has not started", id);
      return std::nullopt;
    }
    const std::optional<Job> pending = read_pending_job(paths, id);
    if (const auto parent =
            pending ? failed_parent(paths, *pending) : std::nullopt) {
      print_error("job {} is blocked: job {} did not end done; cancel it", id,
                  *parent);
      return std::nullopt;
    }
    pause_between_polls();
  }
}

// Writes what is left in `file` to stdout.
// Returns false, after naming the problem, if the read or the write failed.
bool copy_to_stdout(const FileDescriptor& file, const fs::path& log) {
  std::array<char, 8192> buf;
  for (;;) {
    const auto n = file.read_some(buf);
    if (!n) {
      print_error("cannot read {}", log.string());
      return false;
    }
    if (*n == 0) return true;
    std::cout.write(buf.data(), static_cast<std::streamsize>(*n));
    std::cout.flush();
    if (!std::cout) return false;
  }
}

using Kind = CancelOutcome::Kind;

// Prints what cancel_job did to job `id`: a line on stdout, or the error on
// stderr.
// Returns 0, or 1 if the job could not be cancelled.
int report_cancel(int64_t id, const CancelOutcome& outcome) {
  switch (outcome.kind) {
    case Kind::cancelled:
      say("cancelled job {}", id);
      return 0;
    case Kind::requested:
      say("cancel requested for job {}", id);
      return 0;
    case Kind::unreachable:
      say("cancel pending, node unreachable: {}", outcome.detail);
      return 0;
    case Kind::already_finished:
      print_error("job {} already finished", id);
      return 1;
    case Kind::no_such_job:
      print_error("no such job: {}", id);
      return 1;
    case Kind::failed:
      print_error("{}", outcome.detail);
      return 1;
  }
  return 1;
}

// Lists the jobs of `running/` whose node answers. A job on a node that does
// not answer is LOST in `ls`, and `cancel --all` leaves it alone.
// Returns the job IDs, in ascending order.
std::vector<int64_t> running_ids_on_live_nodes(const Paths& paths) {
  const std::vector<NodeStatus> nodes = read_nodes(paths);
  std::vector<int64_t> ids;
  for (const std::string& name : list_names(paths.running())) {
    const auto parsed = parse_running_name(name);
    if (parsed && is_alive(nodes, parsed->host)) ids.push_back(parsed->id);
  }
  std::ranges::sort(ids);
  return ids;
}

}  // namespace

int cmd_up(const Paths& paths, const std::vector<std::string>& hosts,
           const fs::path& self) {
  std::vector<std::string> targets = hosts;
  if (targets.empty()) targets = read_hosts_file(paths.hosts());
  // Checked first: a refused `up` starts nothing and changes nothing.
  const auto unsafe =
      std::ranges::find_if(targets, std::not_fn(is_safe_host_name));
  if (unsafe != targets.end()) {
    print_error("invalid host name: '{}'", *unsafe);
    return 2;
  }

  init_dirs(paths);
  std::error_code ec;
  fs::remove(paths.drain(), ec);
  if (ec) {
    print_error("cannot remove {}: {}", paths.drain().string(), ec.message());
    return 1;
  }

  const bool local = targets.empty();
  if (local) targets.push_back(local_host_name());
  bool failed = false;
  for (const std::string& host : targets) {
    const int status =
        local ? start_local_worker(paths, self)
              : run_argv(ssh_command(host, fs::absolute(paths.home),
                                     fs::absolute(self)));
    failed = failed || worker_failed(status);
    say("{}: {}", host, start_report(status));
  }
  return failed ? 1 : 0;
}

int cmd_submit(const Paths& paths, const SubmitRequest& request,
               const fs::path& self) {
  init_dirs(paths);
  FsClock clock(paths.tmp());
  const auto id = submit_job(paths, request, clock);
  if (!id) {
    print_error("{}", id.error());
    return 1;
  }
  say("{}", *id);

  if (!path_exists(paths.hosts()) &&
      std::ranges::none_of(read_nodes(paths, clock), &NodeStatus::alive)) {
    const int status = start_local_worker(paths, self);
    if (worker_failed(status)) {
      print_error(
          "job {} is queued, but the local worker did not start (status {}); "
          "run 'leslie up'",
          *id, status);
    } else if (status == 0) {
      // A new queue has no node file, so submit_job could not check the size.
      // Wait for the new worker to write its file, then check again.
      std::vector<NodeStatus> nodes;
      for (int i = 0; i < 50 && (nodes = read_nodes(paths, clock)).empty();
           ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
      }
      if (const auto problem = fit_problem(nodes, request)) {
        print_error("job {} is queued, but {}; it will not start", *id,
                    *problem);
      }
    }
  }
  return 0;
}

int cmd_ls(const Paths& paths, LsScope scope) {
  std::print("{}", render_ls(paths, scope, std::time(nullptr)));
  return 0;
}

int cmd_logs(const Paths& paths, int64_t id, bool follow) {
  const fs::path log = paths.log_file(id);
  if (!job_exists(paths, id)) {
    print_error("no such job: {}", id);
    return 1;
  }
  JobActivity active(paths, id);
  const auto file = open_log(paths, id, follow, active);
  if (!file) return 1;
  for (;;) {
    // Asked before the read: whatever the job wrote before it ended is read.
    const bool ended = follow && !active();
    if (!copy_to_stdout(*file, log)) return 1;
    if (!follow || ended) return 0;
    pause_between_polls();
  }
}

int cmd_cancel(const Paths& paths, int64_t id) {
  return report_cancel(id, cancel_job(paths, id));
}

int cmd_cancel_ids(const Paths& paths, const std::vector<int64_t>& ids) {
  int code = 0;
  for (const int64_t id : ids) code = std::max(code, cmd_cancel(paths, id));
  return code;
}

int cmd_cancel_all(const Paths& paths) {
  int code = 0;
  size_t cancelled = 0, requested = 0, unreachable = 0;
  const auto cancel_each = [&](const std::vector<int64_t>& ids) {
    for (const int64_t id : ids) {
      const CancelOutcome outcome = cancel_job(paths, id);
      // The job ended after the listing: there is nothing to cancel.
      if (outcome.kind == Kind::already_finished ||
          outcome.kind == Kind::no_such_job) {
        continue;
      }
      code = std::max(code, report_cancel(id, outcome));
      cancelled += outcome.kind == Kind::cancelled;
      requested += outcome.kind == Kind::requested;
      unreachable += outcome.kind == Kind::unreachable;
    }
  };
  // The waiting jobs go first, so no worker starts one while the running jobs
  // stop. A worker may claim a waiting job during the run: cancel_job then
  // finds it in running/, so the later listing of running/ skips the IDs of the
  // first.
  const std::vector<int64_t> pending = list_pending_ids(paths);
  cancel_each(pending);
  std::vector<int64_t> running = running_ids_on_live_nodes(paths);
  std::erase_if(running,
                [&](int64_t id) { return std::ranges::contains(pending, id); });
  cancel_each(running);
  say("jobs cancelled: {}, cancel requested: {}, node unreachable: {}",
      cancelled, requested, unreachable);
  return code;
}

int cmd_clear(const Paths& paths) {
  int code = 0;
  size_t cancelled = 0;
  // A cancelled child lands in done/, so the next round finds its children.
  for (bool more = true; more;) {
    more = false;
    for (const int64_t id : list_pending_ids(paths)) {
      const std::optional<Job> job = read_pending_job(paths, id);
      if (!job || !failed_parent(paths, *job)) continue;
      const CancelOutcome outcome = cancel_job(paths, id);
      if (outcome.kind != Kind::cancelled) {
        code = std::max(code, report_cancel(id, outcome));
        continue;
      }
      ++cancelled;
      more = true;
    }
  }
  // shortcut: a parent that fails between the rounds and this deletion frees
  // its children to start; run `clear` when no job of a chain runs.
  size_t deleted = 0;
  for (const int64_t id : list_job_ids(paths.done())) {
    std::error_code ec;
    if (fs::remove(paths.done_file(id), ec)) {
      ++deleted;
    } else if (ec) {
      print_error("cannot delete {}: {}", paths.done_file(id).string(),
                  ec.message());
      code = 1;
    }
  }
  // The logs are listed before the jobs: a job that starts after this listing
  // writes a log that is not in it, and one that starts before is active.
  const std::vector<std::string> log_names = list_names(paths.logs());
  const std::vector<int64_t> active = list_active_ids(paths);
  size_t logs = 0;
  for (std::string_view name : log_names) {
    if (!name.ends_with(".log")) continue;
    name.remove_suffix(4);
    const std::optional<int64_t> id = parse_file_id(name);  // Not worker-*.
    if (!id || std::ranges::binary_search(active, *id)) continue;
    std::error_code ec;
    if (fs::remove(paths.log_file(*id), ec)) {
      ++logs;
    } else if (ec) {
      print_error("cannot delete {}: {}", paths.log_file(*id).string(),
                  ec.message());
      code = 1;
    }
  }
  say("jobs deleted: {}, blocked jobs cancelled: {}, logs deleted: {}", deleted,
      cancelled, logs);
  return code;
}

int cmd_down(const Paths& paths) {
  if (!path_exists(paths.home)) {
    print_error("no queue at {}", paths.home.string());
    return 1;
  }
  if (!replace_file(paths.tmp(), paths.drain(), "")) {
    print_error("cannot create {}", paths.drain().string());
    return 1;
  }

  using Clock = std::chrono::steady_clock;
  FsClock fs_clock(paths.tmp());
  Clock::time_point say_at = Clock::now();
  for (;;) {
    std::vector<std::string> waiting;
    for (const NodeStatus& node : read_nodes(paths, fs_clock)) {
      if (node.alive) waiting.push_back(node.info.host);
    }
    if (waiting.empty()) return 0;
    if (Clock::now() >= say_at) {
      for (const std::string& host : waiting) {
        say("waiting for {}", host);
      }
      say_at = Clock::now() + std::chrono::seconds(5);
    }
    std::this_thread::sleep_for(std::chrono::seconds(1));
  }
}

}  // namespace leslie
