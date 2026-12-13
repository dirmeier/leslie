# AGENTS.md

This file provides guidance to AI coding agents when working with code in this repository.

## What this is

`leslie`: a serverless job queue for one user that splits GPUs and CPU cores between jobs, on one node or several. The queue is a folder of files on a shared filesystem (`$LESLIE_HOME`, default `~/.leslie`), and one worker per node polls it. C++26, Linux only, built with Meson, tested with GoogleTest. `README.md` has the user-facing behavior; `docs/2026-12-03-leslie-job-queue-design.md` is the design and the reasons for it; the open GitHub issues list what v0.2.0 leaves out on purpose.

`docs/adr/` records the decisions that reviews must not reopen.

## Commands

Linux only, with `meson`, `ninja` and any compiler with C++26 (CI uses g++ 16). On a Mac, run `make docker-test` (the dev container in `.devcontainer/`: Ubuntu 26.10 with `g++-16`, the same image CI uses), or push and let CI (`.github/workflows/ci.yaml`, which runs `make docker-test`) run the tests.

```
make test                           # sanitizer build + all tests (build/ with ASan+UBSan)
make docker-test                    # the same tests inside Docker, for a Mac
make docker-static                  # the static build and its tests inside Docker
make static                         # static release binary: build-static/leslie (plain `make` does the same)
make format                         # pre-commit run --all-files
```

Run one test (after `make build`; leak detection is off because the tests fork):

```
ASAN_OPTIONS=detect_leaks=0 build/tests/leslie_tests --gtest_filter='WorkerFixture.RunsJobAndMovesItToDone'   # suites: Cli, Queue, Lifecycle, LsView, WorkerFixture, E2e, ...
```

`leslie_tests` needs `LESLIE_BIN` (set by `meson test`; set it by hand when you run the binary directly) because some tests start the real binary.

Lint is pre-commit: clang-format (pinned v22.1.5, Google style, 80 columns), cpplint, gitlint, whitespace checks. CI runs lint and `make test` on x86_64 and ARM.

## Build rules to remember

- Meson has no globs. A new `src/*.cpp` goes in `meson.build`, and a new `tests/*_test.cpp` goes in `tests/meson.build`.
- `werror=true` with `warning_level=3`: any warning fails the build.
- Commit titles follow Conventional Commits (`feat:`, `fix:`, `ci:`, `docs:`, `test:`), at most 72 columns, at least 10, no `wip` or `todo`. Body lines also at most 72.

## Architecture

All code is in `namespace leslie`; `parse_command` (in `cli.cpp`) reads the command line into a `Command`, a `std::variant` with one type for each subcommand, and `src/main.cpp` runs it with one visitor that calls the `cmd_*` functions. The design only works because of a few rules that several files share:

- **The filesystem is the coordinator.** `queue.hpp` (`Paths`) is the one place that names each file, and `lifecycle.hpp` is the one place that moves a job file (`submit_job`, `claim_job`, `return_to_pending`, `finish_job`, `cancel_job`), so the order of the writes lives there. A job moves `pending/<id>.job` → `running/<id>.<host>.job` → `done/<id>.job`, but a job that exits 0 is deleted from `running/` instead (only its log stays); `done/` holds failed, cancelled and lost jobs until `leslie clear`. So a job in no folder succeeded, and `ids/` (the newest 1000 IDs) is the only proof that an ID was handed out. `fsops.hpp` holds the only allowed ways to write: write under `tmp/`, then `link()` (create, fails if it exists) or `rename()` (replace or claim). Claiming a job is `rename`, and exactly one worker wins. Both calls handle a lost network reply through the `*_or_verify` helpers. No `flock`, no clock comparison between hosts.
- **One worker per host, no server.** `hostlock.cpp` takes an abstract Unix socket as the lock. `run_worker` (in `worker.cpp`) locks, detaches (double fork), then calls `Worker::tick()` every 2 s. The `Worker` class does not change process-wide state; `run_worker` does (SIGPIPE, fds), and `main` resets SIGCHLD before any command. The long comment above `Worker` in `worker.hpp` is the contract: read it before you touch either.
- **Job lifecycle and recovery.** `launch.cpp` starts a job: the child blocks on a pipe until the parent has written the job's record (GPU UUIDs, cores, process group ID, leader start time, `boot_id`) into the job file, so a job never runs without a record. After a worker restart, `Worker::recover` uses that record (`group_is_ours`, `job_process.cpp`) to decide whether a running job still belongs to it or is `LOST`. `place` in `resources.cpp` is the pure first-fit choice of GPUs and cores; smaller jobs may run ahead of a larger waiting one.
- **`ls` output.** `ls_view.hpp` (`render_ls`) builds all the text of `leslie ls`: the table and the lines about lost jobs. `cmd_ls` only prints it.
- **Job file format** (`job.cpp`) is plain text with no JSON library: one `<key> <value>` line for each field, with `\` and newline escaped. The node file uses the same lines. The writer `put_line` and the table-driven reader `read_fields` are in `util.hpp`, so a new field is one table entry. `after <id>` lines name the jobs that must succeed first (`submit --after`); `parents_done` in `lifecycle.cpp` is the worker's check, and `ls` shows a job whose parent ended any other way as `blocked`. Arguments and the environment must survive byte for byte, and nothing re-parses them through a shell.
- **Several nodes** work through `ssh` (`ssh_command`, `is_safe_host_name` in `process.cpp`): `up --hosts` starts remote workers. `scripts/check_shared_fs.py --hosts` is a Python 3.12 script, not part of the binary: it races a rename and a link on the shared filesystem. The tests replace `ssh` with fake scripts and pin the exact argv, so changing an ssh command line means updating those tests.
- **Never kills, never reruns.** A job ends only through `cancel`, and a vanished job shows as `LOST`. Do not add a limit that nothing enforces (this is why there is no `--mem`).

## Conventions

- Formatting is Google style (`.clang-format`), but names are not. Only types (classes, structs, enums) are `PascalCase` (`Worker`, `Paths`, `Job`), so a type and a variable never clash (`Job job;`). Everything else is `snake_case`: functions and methods (`run_worker`, `Paths::pending()`), variables, constants and enum values (`dead_after_seconds`, `ClaimResult::won`). There is no `k` prefix. Private data members end in `_`. `public:` and `private:` sit flush with `class`. Headers use `#pragma once`. Nothing enforces names; follow the neighbouring code.
- Do not give a function or a constant the name of a system call or of a `std::filesystem` function (`open`, `close`, `kill`, `exists`). Inside a class, the member hides the global one.
- Failures that the user can fix return `std::expected<T, std::string>` or `bool`; `std::runtime_error` is for setup errors. `main` prints thrown errors as `leslie: <message>`.
- Tests: `tests/testing.hpp` has `TempDir` and `ScopedEnv`. `tests/real_binary.hpp` (`RealBinary`) runs the real binary on a private queue, and it sets `LESLIE_LOCK_SUFFIX` so its worker lock does not clash with a real one on the same machine. `tests/e2e_test.cpp` uses it for the end-to-end tests with one real worker.

## Git

- Before you open a pull request, run `/ponytail-review` on the branch and `/ponytail-audit` on the repository. Fix the findings that hold, review the fixes again, and list the findings and what you did with each in the pull request description.
- Do not add `Co-Authored-By` or any other attribution line to commits or pull request descriptions.
