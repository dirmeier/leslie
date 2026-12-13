# Leslie: design

Status: approved on 2026-12-03. The user's rule was: if the Opus review approves, the user approves. Three reviews ran. The first two said NOT YET, and their problems are fixed. The third said APPROVE. The plan review then found a hole (jobs that clear their environment). The design was changed to close it: the record keeps the start time of the job's first process, and the cancel rule changed. The Opus plan review approved the changed design and the plan on its third run.
"My call" means the author of this document decided it. The user did not. Change any of these freely.

## Intent

Leslie is a small job queue for one person. It splits the GPUs and CPU cores of a node between jobs that run at the same time. It works on a single node and on several nodes.

Why build it:
- Slurm is too big to set up.
- The user moves between clusters. Some have one node, some have several. There is no root on any of them.
- HyperQueue is a good fit, but the user does not want it. gflow and task-spooler (`ts`) handle one node only. `nq` has no GPU support.

The name is `leslie`, after the computer scientist Leslie Lamport.

## Goals

- Copy one file to a cluster and it works. No root, no server, no open ports, no service to install.
- A job asks for GPUs and CPU cores. It gets exactly those and no others.
- Jobs on one node do not step on each other's GPUs or cores.
- Smaller jobs may run ahead of a bigger job that waits.
- The code stays small enough to read in one sitting.

## Non-goals for v0.2.0

Jobs over several nodes, memory, priorities, dependencies (added after v0.2.0, see Submit), job arrays, time limits, GPU sharing, a force stop, several users, NUMA-aware core choice. The open GitHub issues track what we may add later.

## Anti-goals

- Leslie never kills a job by itself. A job stops only when the user runs `cancel`.
- Leslie never reruns a job by itself.
- Leslie never pretends to enforce a limit that it cannot enforce. This is why there is no `--mem`: arena allocators take whatever memory is free, so a memory request means nothing.

## Constraints (from the user)

- Every cluster: no root, SSH between nodes without a password, a shared home folder, Python present, NVIDIA GPUs with `nvidia-smi`.
- C++23, files named `.hpp` and `.cpp`, Meson as the build tool, GoogleTest for tests.
- Google C++ style: `.clang-format` as in sabc (Google base, 2 spaces, 80 columns, left pointers).
- Ship a prebuilt static binary. CI builds it. The binary sits on the shared filesystem, so every node sees the same path.
- Base the repo layout on the user's `cookiecutter-cpp` template, with the changes below.

## Approaches

**A. Queue as files in the shared folder, no server (chosen).** The shared filesystem is the coordinator. It needs no ports and no server. It fits "copy one file". Costs: jobs start a few seconds late (polling), and everything relies on atomic `rename` and `link` on the shared filesystem.

**B. One small server, workers connect over TCP.** This is how HyperQueue works. It gives instant starts and a global view. It needs a server process, open ports between nodes, and a decision about where the server runs. It is the fallback if a cluster filesystem fails the atomicity test.

**C. Wrap an existing tool.** HyperQueue was rejected by the user. gflow and `ts` cover one node only. `nq` has no GPU support. Slurm is the thing we avoid.

## How it works

### Folders

Root: `$LESLIE_HOME`, default `~/.leslie/`. It must be on the shared filesystem.

```
~/.leslie/
  pending/   one file per waiting job:   <id>.job
  running/   one file per claimed job:   <id>.<host>.job   (and <id>.cancel markers)
  done/      failed, cancelled, lost jobs, until `clear` (a job that exits 0 is deleted)
  ids/       the newest 1000 job IDs, one empty file each
  nodes/     one file per worker:        <host>
  logs/      <id>.log (stdout and stderr together), worker-<host>.log
  tmp/       files being written, before they move into place
  hosts      optional list of node names for `up`, one per line
  DRAIN      marker file; created by `down`, removed only by `up`
```

`<host>` is always the result of `gethostname()` on the node. The `hosts` file is only used to find nodes over SSH. It never names a node file.

### Rules for safe writes

- Write a file under `tmp/`, then move it into place. No reader ever sees half a file.
- Create job files and node files with mode 0600. They hold the full environment.
- Create a new file with `link()`, not `rename()`. `link()` fails if the target exists, so two submitters never take the same ID. `rename()` would overwrite.
- Claim a job with `rename(pending/<id>.job, running/<id>.<host>.job)`. One worker wins. The loser gets "not found". The host name in the new file name records the owner in the same step.
- A lost network reply can make a call that worked look like it failed. If `rename` says "not found", check whether `running/<id>.<host>.job` exists. If it does, this worker owns the job. If `link()` says "exists", check whether the temp file now has a link count of 2. If so, the link worked.
- Open a file before you read its times. This makes the NFS client check the server, so the times are not stale.
- Do not use `flock`. It is unreliable on network filesystems.
- Do not rely on clocks matching between nodes. To judge whether a heartbeat is old, compare file times as the filesystem reports them (for example, touch a probe file and compare), not the local clock.

### One worker per host

A worker binds an abstract Unix socket named `leslie-<uid>` when it starts. It opens the socket with `SOCK_CLOEXEC`, so the jobs it starts do not inherit it. If the bind fails, another worker already runs, and the new one exits quietly. The kernel removes the socket when the worker dies, so no stale lock stays behind. This stops two `submit` calls, or `submit` and `up`, from starting two workers that would give the same GPU to two jobs. The name has no `LESLIE_HOME` in it on purpose: one user has one queue per host, because two queues on one host would give the same GPU to two jobs.

A worker detaches itself at start, in this order: bind the lock, fork, call `setsid` in the child, fork again, and redirect stdio to `logs/worker-<host>.log`. The first parent waits for the middle process, then exits with a status that says "started" or "already running". `up` and the auto-start in `submit` read that status. They share this one code path. The lock socket survives the forks. `SOCK_CLOEXEC` only matters when a job calls `exec`.

### Job file

A plain text file. No JSON library. It holds: ID, working folder, `gpus`, `cpus`, the command as separate arguments, the full environment of the submitting shell, and one `after <id>` line for each job named by `--after`. A file without `after` lines has no parents. The arguments and the environment must survive exactly. Nothing re-parses them through a shell.

Once a worker has started the job, the file also holds a record: the GPU UUIDs, the cores, the process group ID, the start time, the start time of the leader process (field 22 of `/proc/<pid>/stat`), and the node's `boot_id` (`/proc/sys/kernel/random/boot_id`). See "Starting a job" for the order of writes.

### Node file

Each worker rewrites `nodes/<host>` every poll. It holds: host, worker process ID, the GPUs (index and UUID) and cores the node has, the free ones, and whether DRAIN was seen. A node counts as dead after 180 seconds (my call) without an update. This is longer than the 60-second attribute cache of an NFS client.

### Worker loop

At start, the worker takes the host lock, then finds its resources:
- GPUs: parse `nvidia-smi --query-gpu=index,uuid --format=csv,noheader`. Do not link NVML. A static binary cannot load it. No `nvidia-smi` means zero GPUs, which is not an error. Track GPUs by UUID.
- Cores: `sched_getaffinity`, so the worker respects any limit the cluster set. Cores are logical CPUs.
- If `CUDA_VISIBLE_DEVICES` is set in the worker's environment, use only those GPUs. Accept indices (in `nvidia-smi` order) or UUIDs.
- For every `running/*.<host>.job`, read its record. If the file has no record, it never started. If the `boot_id` differs from the current one, the job is gone. In both cases move the file to `done/` as `LOST` (or as `cancelled` if a cancel marker exists) and delete the marker. Otherwise decide whether the process group is still this job's. It is, if the process with the group ID is alive and has the recorded leader start time, or if any process of the group has `LESLIE_JOB_ID=<id>` in `/proc/<pid>/environ`. (The start time alone is not enough once the leader has exited. The tag alone is not enough for jobs that clear their environment, such as `apptainer --cleanenv`.) If it is the job's, count its GPUs and cores as taken while the group exists. If not, the job is gone: move the file as above. Without this rule, a restarted worker would give the same GPUs to a second job.

Then, every 2 seconds (my call):
1. Rewrite the node file.
2. Handle cancel markers (see Cancel). Delete markers whose job has finished: it is in `done/`, or it is in no folder because it succeeded.
3. Collect finished jobs. When the leader process ends, remember its exit code. Keep the file in `running/`, and keep the job's GPUs and cores taken, until `kill(-pgid, 0)` says the process group is gone, because child processes may still run. (For a job from an earlier worker, use the ownership test from the startup rule instead of `kill`.) Then, if the exit code is 0 and no cancel marker exists, delete the file and the marker: a job that succeeded leaves only its log. Else move the file to `done/` with the exit code. For a job that an earlier worker started, the exit code is unknown: move it to `done/` as `LOST`.
4. If `DRAIN` does not exist: go through `pending/` in ID order. Skip a job whose `after` jobs have not all succeeded. A parent succeeded when it is in none of `pending/`, `running/` and `done/` (read in that order), or is in `done/` with exit status 0 (a file from an older version). Claim every other job that fits the free resources, and start it. Skip jobs that do not fit. This is the "smaller jobs run ahead" rule.
5. If `DRAIN` exists and no job is running, remove the node file and exit.

The worker reads `DRAIN` on every poll. So `up` can remove `DRAIN` while a worker still drains. That worker simply goes on.

### Starting a job

The worker forks. The child calls `setsid` (new process group) and `sched_setaffinity` (pin the cores). Then it blocks on a pipe and does nothing else. The pipe is opened with `O_CLOEXEC`, and the child closes its own copy of the write end. The parent writes the record into the job file (write to `tmp/`, then rename). If the rename says "not found", the parent first checks whether the job file already holds the record, because a lost network reply can hide a rename that worked. Then it writes one byte into the pipe. The child runs the command only if it reads that byte. If it sees end-of-file with no byte, the parent died first, and the child exits without running anything. So a job never runs without a record.

The environment of the job is built in this order. First the saved environment of the submitting shell. Then the variables that the worker always sets, so they win over the saved ones: `CUDA_VISIBLE_DEVICES=<uuid>,...` with each UUID exactly as `nvidia-smi` prints it (it already starts with `GPU-`; CUDA accepts UUIDs, so index order does not matter; a CPU-only job gets an empty value), `LESLIE_JOB_ID`, `LESLIE_CPUS` and `LESLIE_GPUS`. Then `OMP_NUM_THREADS`, `MKL_NUM_THREADS`, `OPENBLAS_NUM_THREADS` and `NUMEXPR_NUM_THREADS` set to the number of assigned cores, but only if the saved environment does not set them (my call). The worker also drops `XDG_RUNTIME_DIR`, and `TMPDIR` if that folder does not exist on this node (my call).

Then the child changes to the working folder, redirects output to `logs/<id>.log`, and runs the command.

### Submit

`leslie submit --gpus N --cpus M -- <command...>`. Defaults: 0 GPUs, 1 CPU (my call). Submit refuses a job that no known node could ever run, for example 8 GPUs when the biggest node has 4. If no node file exists yet, it accepts. Submit refuses all jobs while `DRAIN` exists, and says "run `leslie up`". On a single machine, if no worker runs, submit starts a local one with the detach path above (my call).

The job ID is a new empty file `ids/<n>`, one above the largest, made with `link`, so two submits never get the same ID. Then submit deletes the ID files more than 1000 below `n`. It keeps the newer ones: a listing that is out of date (NFS cache) could otherwise hand out a deleted ID again.

`--after ID,...` (issue #13) makes a job wait for other jobs. Submit refuses an ID above the latest ID in `ids/`, unless a file of that job exists (a listing can be out of date). A job that succeeded leaves no file, so the ID is the only proof that it existed. A parent always has a lower ID than its child, so a cycle cannot happen. The job starts only when every parent succeeded. When a parent fails, is cancelled or is lost, the job can never start, and it stays in `pending/`; `ls` shows it as `blocked` until the user cancels it or runs `clear`. The worker does not cancel it, because Leslie never ends a job by itself, and because a lost job on a dead node often has no result that a worker could read. `cancel` of a parent does not cancel its children. A parent that is `LOST` because its node stopped answering may still come back and succeed; then the job starts after all.

### Commands

| Command | What it does |
|---|---|
| `up [--hosts a,b]` | Remove `DRAIN`. For each host (default: this machine, or the `hosts` file), run over SSH: `LESLIE_HOME=<absolute path> <absolute path of the binary> worker`, with both paths shell-quoted for the remote shell. The worker detaches. `up` reports per host: started, already running, or failed. The answer comes from the SSH call, not from a node file name. |
| `submit` | See above. Prints the job ID. |
| `ls [-a \| --active]` | Show waiting (`pending` or `blocked`), running and lost jobs, and the recent failed and cancelled ones (`-a`: all of them; `--active`: none). Jobs that succeeded are deleted. |
| `clear` | Cancel every waiting job whose parent is in `done/`, again until none is left (a cancelled child lands in `done/` and blocks its own children), then delete every file in `done/`, then the log of every job that does not wait or run (listed before the jobs, so a job that starts meanwhile keeps its log). Worker logs stay. Without the cancels, a blocked job would start once its failed parent is gone. |
| `logs ID [-f]` | Print the log, or follow it. |
| `cancel ID [ID...]`, `cancel --all` | See below. |
| `down` | Create `DRAIN`. Workers stop claiming. Running jobs finish. Workers exit. Waiting jobs stay in `pending/` for the next `up`. `down` waits and says what it waits for. It does not wait for a node whose file is older than 180 seconds. `DRAIN` stays until `up` removes it. |
| `worker` | Internal. Takes the host lock, detaches, runs the loop. |

`ls` looks like this:

```
ID  STATE    GPUS  CPUS  NODE  AGE   COMMAND
41  running  1     8     n01   12m   python train.py --lr 0.1
42  pending  4     32    -     3m    python big.py
43  LOST     2     16    n02   2h    python run.py
1 job lost: node n02 stopped answering at 14:02
```

### Cancel

- Waiting job: move its file to `done/` as `cancelled`. If a worker claimed it first (the move says "not found"), treat it as a running job.
- Running job: write `running/<id>.cancel`. The worker sees it at the next poll. For a job that this worker started, it signals the group directly: Linux does not reuse a process ID while a process group with that ID exists, and the worker checks the group is alive in every poll, so the group ID cannot belong to anyone else. For a job that an earlier worker started, it first applies the test from "Worker loop" (leader start time or tag). If the test fails, nothing is signalled and the job counts as gone. It ends as `cancelled`, and its resources become free. Process group IDs can be reused, so this test protects unrelated processes. It sends `SIGTERM` to the whole process group, waits 10 seconds (my call), then sends `SIGKILL`. The state becomes `cancelled`. Its GPUs and cores become free.
- Dead node: write the marker only. Print "cancel pending, node unreachable", the node, and the process group ID, so the user can kill it by hand with `ssh`. Never move the job file. If the worker comes back, it carries out the cancel.
- Several IDs: cancel each in the order given and go on after a failure. The exit status is 1 if any ID failed.
- `--all`: cancel the waiting jobs first, so no worker starts one while the running jobs stop. Then cancel the running jobs on nodes that answer. Leave `LOST`, finished and failed jobs alone, and skip a job that ends meanwhile. It asks for no confirmation. The last line counts the jobs cancelled, the cancels requested, and the running jobs whose node stopped answering.

### Lost jobs

A running job is `LOST` when its node file is older than 180 seconds, when the node is alive but the process group is gone and no exit code was saved, or when its file has no record. `ls` shows it and prints a summary line. Leslie never reruns it. A job that was running when its worker restarted ends as `LOST`, even if it finished fine, because the new worker cannot read an exit code from a process that it did not start. A job on a dead node shows as `LOST` in `ls`, but its file stays in `running/` until that node's worker returns and cleans up.

### Resources

GPUs go to one job at a time. A job gets whole GPUs and whole logical cores. Leslie does not look at memory.

The kernel enforces the core limit through CPU affinity. Threads and child processes inherit it. A job that starts 64 threads on 8 cores gets the CPU time of 8 cores. It runs slower because its threads compete, but it cannot touch a neighbor's cores. A program could reset its own affinity, but ordinary programs do not. Leslie cannot limit memory bandwidth, disk or network. Two logical cores may be hyperthreads of one physical core. v0.2.0 ignores this.

## Repo layout

Based on `cookiecutter-cpp`. Changes from the template:

```
leslie/
  meson.build  meson_options.txt  Makefile
  .clang-format  .pre-commit-config.yaml  .gitlint  .gitignore  .gitattributes
  .github/workflows/ci.yaml  release.yaml
  src/     *.hpp *.cpp, main.cpp
  tests/   *_test.cpp
  docs/    2026-12-03-leslie-job-queue-design.md   (all documents live here)
```

- No `include/` folder. Nobody links to our code. Headers sit beside the sources in `src/`.
- No Doxygen. Plain comments, as the Google guide asks.
- `meson setup build`. A current minimum Meson version. The library takes the project's name.
- `#pragma once` for header guards. Standard library only. No Abseil (my call).
- Use `$HOME` and `gethostname()`. Never call `getpwuid` or `getpwnam`. A static glibc build cannot load the name-service modules, so these calls fail for LDAP users.
- Pre-commit: the pinned `mirrors-clang-format` hook, `cpplint` with sabc's filter list, `gitlint`. No `clang-tidy`, no `cppcheck`. A strict warning set and a debug build with address and undefined-behaviour sanitizers do their work.
- CI: format and lint check; build and test on Linux x86_64 and Linux ARM; on release, build static binaries for both and attach them.
- Do not copy sabc's pre-commit CI job. It refers to a Python matrix that does not exist.

## Tests

- Unit tests for the placement logic. It is a pure function: free resources and pending jobs in, the claimed jobs out. Cover skip-ahead, exact fit, and nothing fits.
- Unit tests for the job file: write and read back; arguments and environment survive exactly.
- A claim race test: several processes claim the same job. Exactly one wins.
- A host lock test: start two workers on one host. Exactly one stays.
- A crash test: kill the worker after the fork and before the record is written. The job must not run, and its GPUs must stay free.
- A manual check on each new cluster: the same race from two different nodes. Whether the shared filesystem keeps `rename` and `link` atomic is the central assumption of this design. `scripts/check_shared_fs.py` does this check, as a Python script outside the binary. It also measures the clock difference between nodes. It does not test that a worker survives logout.

## Risks

- Atomic `rename` and `link` on the user's real filesystems (NFS, Lustre, GPFS). Not yet tested. Fallback: approach B.
- On Lustre and GPFS, file times may come from the client's clock, not the server's. Not yet checked.
- Some clusters kill all of a user's processes at logout (the `KillUserProcesses` setting of systemd-logind). Then no worker survives logout without root. Not yet checked.
- The host lock is an abstract socket, which belongs to one network namespace. A container with its own network could start a second worker on the same host. Not yet checked.
- A job from an earlier worker whose leader has exited and whose remaining processes cleared their environment looks gone to a restarted worker. Its GPUs are then free while it still runs. Rare. Not yet checked.
- Orphans. A worker that dies leaves its jobs running with no one watching. Leslie reports them `LOST`, and the user kills them.
- `SIGTERM` to the process group should stop PyTorch data-loader children too. Not yet tested.
- Whether `nvidia-smi` is on the `PATH` of every compute node. Not yet checked.

## Left to the builder

The exact job file syntax, ID allocation (needs: unique, increasing, never reused while any file with that ID exists), the poll interval, how `logs -f` follows a file, glibc or musl for the static build, and the exact warning flags.
