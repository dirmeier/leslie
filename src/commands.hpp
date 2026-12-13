#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "fsops.hpp"
#include "lifecycle.hpp"
#include "ls_view.hpp"
#include "queue.hpp"

namespace leslie {

// The commands of the command line. Each returns the exit code of the process.
// Errors go to stderr as "leslie: <message>", normal output to stdout. None of
// them sets a SIGPIPE handler. Only up, submit and down create or change
// files; ls, logs and cancel never create folders.

// `leslie up`: starts a worker on each host.
//
// It first removes the DRAIN file. The hosts are `hosts`, else the lines of the
// hosts file, else only this machine. A remote host runs `self worker` through
// ssh_command. For each host, one after the other, it prints `<host>: started`,
// `already running` or `failed (status N)`.
//
// `hosts` are the hosts to start workers on. It can be empty. `self` is the
// absolute path of this binary, used to start the workers.
//
// Returns 2 with nothing started if a host name is not safe to hand to ssh, 1
// if a start failed, else 0.
int cmd_up(const Paths& paths, const std::vector<std::string>& hosts,
           const fs::path& self);

// `leslie submit`: queues a job and prints its ID.
//
// Without a hosts file and without a live node file of this host, it starts the
// local worker as `up` does. A failed start is a warning, and the job stays
// queued.
//
// `request` is what parse_submit read. `self` is the absolute path of this
// binary, used to start the worker.
//
// Returns 0 on success, else a non-zero exit code with a message on stderr.
int cmd_submit(const Paths& paths, const SubmitRequest& request,
               const fs::path& self);

// `leslie ls`: prints what render_ls builds: the table, then one line for each
// node with lost jobs. `scope` says which jobs of `done/` it shows: the latest
// ones, every one, or only the lost ones (see LsScope).
//
// Returns the exit code of the process.
int cmd_ls(const Paths& paths, LsScope scope);

// `leslie logs`: prints `logs/<id>.log`.
//
// With `follow`, it waits for the file and keeps printing what is appended
// until the job is neither waiting nor running (on a live node).
//
// Returns the exit code of the process.
int cmd_logs(const Paths& paths, int64_t id, bool follow);

// `leslie cancel ID`: cancels a job.
//
// A waiting job moves to done/ as cancelled. For a running job the marker
// `running/<id>.cancel` is written and the job file does not move. A job on a
// dead node gets the marker only, and the command says where the process group
// is. It prints one line: `cancelled job <id>`, `cancel requested for job <id>`
// or `cancel pending, node unreachable: <node and process group>`. A job that
// has finished or does not exist is an error on stderr.
//
// Returns 0, or 1 if the job could not be cancelled.
int cmd_cancel(const Paths& paths, int64_t id);

// `leslie cancel ID ID...`: cancels each job with cmd_cancel, in the order
// given, and prints the same line for each. A failure does not stop the next
// ID.
//
// `ids` are the job IDs. They may repeat.
//
// Returns 0, or 1 if any ID failed the way cmd_cancel fails.
int cmd_cancel_ids(const Paths& paths, const std::vector<int64_t>& ids);

// `leslie cancel --all`: cancels every waiting job, then every running job on a
// node that answers, so no worker starts a new job while running ones stop.
//
// A finished or failed job stays as it is, and so does a LOST one (a job in
// `running/` on a node that does not answer). Each job gets the line of
// cmd_cancel. A job that ended after the listing prints nothing and is not
// counted. The last line gives the counts:
// `jobs cancelled: <n>, cancel requested: <n>, node unreachable: <n>`. They are
// the waiting jobs that moved to done/, the running jobs whose worker was asked
// (not yet stopped), and the running jobs whose node stopped answering since
// the listing (only the marker is written).
//
// Returns 0, or 1 if a read or a write failed for a job. The others are still
// cancelled.
int cmd_cancel_all(const Paths& paths);

// `leslie clear`: deletes the jobs of `done/` (the failed, cancelled and lost
// ones; jobs that succeeded leave no file). A waiting job whose parent is
// there would start once the parent is gone, so it is cancelled first, and so
// are its own children in turn. Then it deletes the log of every job that does
// not wait or run (`worker-<host>.log` stays).
//
// It prints how many jobs it deleted, how many waiting jobs it cancelled and
// how many logs it deleted.
//
// Returns 0, or 1 if a job could not be cancelled or deleted.
int cmd_clear(const Paths& paths);

// `leslie down`: stops the workers after their jobs end.
//
// It creates the DRAIN file and waits until no node file is alive, saying what
// it waits for. A dead node is not waited for.
//
// Returns the exit code of the process.
int cmd_down(const Paths& paths);

}  // namespace leslie
