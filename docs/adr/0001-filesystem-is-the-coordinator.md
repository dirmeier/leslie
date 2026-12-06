# 0001. The filesystem is the coordinator

Status: accepted (2026-12-05)

## Context

`leslie` must work on clusters where the user has no root, no open ports and no
service to install. The only thing every node shares is the home folder. A
queue server would need a process, open ports between the nodes, and a decision
about where it runs.

## Decision

The queue is a folder of files on the shared filesystem. Workers coordinate
only through two atomic calls: `rename` (claim a job, replace a file) and
`link` (create a file, and fail if it exists). There is no server, no `flock`
and no comparison of the clocks of two hosts. To tell whether a node file is
old, `leslie` compares file times as the filesystem reports them.

## Consequences

- Nothing to install: copy one file and it works. No root, no ports.
- Jobs start a few seconds late, because each worker polls every 2 seconds.
- Everything depends on atomic `rename` and `link` on the real filesystem.
  `scripts/check-shared-fs.sh` tests this on each new cluster. A `FAIL` is a
  reason not to use that filesystem.
- A lost network reply can make a call that worked look like it failed. The
  writers of `src/fsops.hpp` (`rename_or_verify`, `create_exclusive`, `claim`)
  check the result before they report an error.
- Every write goes through `src/fsops.hpp`: write under `tmp/`, then `link` or
  `rename`. `src/lifecycle.hpp` is the one module that moves a job file.
- One worker for each host holds an abstract Unix socket as its lock, not a
  file lock.

Do not suggest again unless: the shared filesystem of a cluster that the user
needs fails `scripts/check-shared-fs.sh`, or the user asks for instant job
starts and accepts a server and its open ports (approach B in
`docs/2026-12-03-leslie-job-queue-design.md`).
