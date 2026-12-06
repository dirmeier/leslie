# 0004. Never kill, never rerun

Status: accepted (2026-12-05)

## Context

A job can run for days, and `leslie` cannot tell a stuck job from a slow one.
It also cannot enforce every limit. Arena allocators take whatever memory is
free, so a memory request means nothing. A rule that `leslie` only pretends to
enforce would mislead the user.

## Decision

A job ends only through `cancel`: SIGTERM to the process group, and SIGKILL
after 10 seconds. `leslie` never kills a job by itself, and it never reruns a
job. A job whose worker or node vanished shows as `LOST`, and the user decides
what to do. `leslie` adds no limit that nothing enforces, so there is no
`--mem`.

## Consequences

- A job that hangs runs until the user cancels it.
- A job that ran when its worker restarted ends as `LOST`, even if it finished
  well. The new worker cannot read the exit code of a process that it did not
  start.
- A worker that dies leaves its jobs running with nobody to watch them. When
  its node file is 180 seconds old, `ls` shows them as `LOST`, and the user
  kills them.
- `cancel` on a dead node writes the marker only. It prints the node and the
  process group ID, so the user can kill the job by hand.
- There are no time limits, no priorities and no repeat of a failed job. The
  open GitHub issues list what may come later.

Do not suggest again unless: the user asks for time limits or automatic reruns,
or a memory limit that the kernel enforces (for example with cgroups, without
root).
