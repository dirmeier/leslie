# leslie

[![ci](https://github.com/dirmeier/leslie/actions/workflows/ci.yaml/badge.svg)](https://github.com/dirmeier/leslie/actions/workflows/ci.yaml)

`leslie` is a simple job queue tool. It splits the GPUs and CPU cores of one or
several nodes between jobs that run at the same time. The queue is a folder of
files on a shared filesystem, not a server, and one worker per node reads it.

What to expect:

- `leslie` runs on Linux and finds NVIDIA GPUs.
- Each job gets its own GPUs and CPU cores on one node.
- A job runs until it ends (or you run `cancel`).
- A job whose worker or node disappeared is shown as `LOST`, and you decide
  what to do.

## Installation

Download the latest release binary (`x86_64` or `aarch64`, picked for you):

```bash
mkdir -p ~/bin
curl -fL "https://github.com/dirmeier/leslie/releases/latest/download/leslie-linux-$(uname -m)" -o ~/bin/leslie
chmod +x ~/bin/leslie    # any folder on PATH works
```

## Dependencies

To run `leslie`, you need the following:

- Linux on `x86_64` or `aarch64`.
- `nvidia-smi` on the `PATH` of each node that has GPUs. Without `nvidia-smi`,
  the worker has no GPUs.
- `ssh` with key login, to start workers on other hosts.
- A shared filesystem where `rename` and `link` are atomic, for several nodes.

To build from source:

- A `c++26` compiler, e.g., `g++-16`. CI and the releases use `g++-16` in an
  Ubuntu 26.10 Docker image.
- `meson` 1.3 or newer, `ninja` and `pkg-config`.
- GoogleTest, for the tests. If the system has none, Meson fetches it through
  `subprojects/gtest.wrap`, so the first test build needs network access.
- Optional: Docker (`make docker-test` on a Mac).
- Optional: `pre-commit` (formatting and linting).

## Quickstart

```bash
leslie up                                  # start the worker of this machine
leslie submit --gpus 1 --cpus 8 -- python train.py --lr 0.1
leslie submit --after 1 -- python evaluate.py   # start when job 1 is done
leslie ls                                  # waiting, running and failed jobs
leslie ls --active                         # only unfinished jobs
leslie logs 1 -f                           # follow the log of job 1
leslie cancel 1 2                          # cancel jobs 1 and 2
leslie cancel --all                        # cancel every waiting and running job
leslie clear                               # delete ended jobs and their logs
leslie down                                # stop the workers once idle
```

On a single machine you can skip `up`: if no worker runs, `submit` starts one.

## Usage

```shell
leslie up [--hosts a,b]
```

`up` starts one worker on each host. On a single machine you can skip it:
`submit` starts a worker if none runs.

```shell
leslie submit [--gpus N] [--cpus M] [--after ID,...] -- CMD
```

`submit` queues a job and prints its ID. Give that ID to `logs` and `cancel`.
The defaults are 0 GPUs and 1 CPU. The job gets exactly those GPUs and cores,
and keeps the environment and working folder of the shell that submitted it.
The job file holds that whole environment, tokens such as `WANDB_API_KEY`
included, in a file that only you can read (mode `0600`). It stays in
`pending/` and `running/` until the job ends, and a backup or snapshot of the
shared disk can capture it.
`submit` refuses jobs while the queue is down. It also refuses a job that no
known node could ever run, such as 8 GPUs when the largest node has 4, and it
says what the largest node has. A queue with no node file yet accepts every job.

`--after 4,5` makes the job wait until jobs 4 and 5 have succeeded (exit status
0). Each ID must be one that `submit` has handed out, else `submit` refuses the
job. If a parent job fails, is cancelled or is lost, the job can never start:
`ls` shows it as `blocked`, and it waits until you `cancel` it or run `clear`.
`leslie` never cancels it by itself. A parent that is `LOST` because its node
stopped answering may still come back and succeed; then the job starts after
all.

A job that succeeds is deleted when it ends: only its log stays. A job that
fails, is cancelled or is lost stays in `ls` until you run `clear`.

```shell
leslie ls [-a | --active]
```

`ls` shows the jobs that wait, run or are lost, and the 20 failed or cancelled
jobs that ended last. `-a` shows all of them. `--active` shows only the jobs
that wait, run or are lost, and no job that ended. Jobs that succeeded are
deleted, so `ls` never shows them. `-a` and `--active` exclude each other. The
columns are `ID STATE GPUS CPUS NODE AGE COMMAND`.

| State | Meaning |
|---|---|
| `pending` | The job waits for free GPUs and cores, or for its `--after` jobs |
| `blocked` | The job waits for an `--after` job that failed, was cancelled or was lost |
| `running` | A worker started the job |
| `done` | The command exited with status 0 (only in files from older versions; such a job is now deleted) |
| `failed` | The command exited with another status |
| `cancelled` | You ran `cancel` |
| `LOST` | The worker or the node of the job is gone |

`NODE` is the host of a job that is running, or that was running when its node
stopped answering. It is `-` for any other job. `AGE` counts from the submission
of a pending job, from the start of a running job, and from the end of a
finished job. When jobs are `LOST`, `ls` adds a line that says how many, and
which node stopped answering and when. `leslie` never runs a lost job again.

```shell
leslie logs ID [-f]
```

`logs` prints the output and the error messages of the job. `-f` follows them.
For a job that has not started, `-f` waits for it. It stops with an error for
a `blocked` job, which never starts.

```shell
leslie clear
```

`clear` deletes the failed, cancelled and lost jobs (the files in `done/`). A
`blocked` job would start once its failed parent is gone, so `clear` first
cancels every blocked job, then the jobs that wait on those, and so on. Then
it deletes the log of every job that does not wait or run, the jobs that
succeeded included. It leaves waiting and running jobs, their logs and the worker
logs alone. The last line counts the jobs deleted, the blocked jobs cancelled
and the logs deleted.

```shell
leslie cancel ID [ID...]
leslie cancel --all
```

`cancel` stops a waiting job at once. For a running job it sends SIGTERM to the
process group, and SIGKILL after 10 seconds if the job is still there. If the
node does not answer, `cancel` only leaves a marker and prints the node and the
process group ID, so you can kill the job by hand.

With several IDs, `cancel` prints one line for each and goes on after an ID that
fails. The exit status is 1 if any ID failed. `--all` cancels every waiting job
first, then every running job on a node that answers, and finishes with a count:
`jobs cancelled: 2, cancel requested: 3, node unreachable: 0`. A running job
only has its cancel requested, and the worker stops it. Finished, failed and
`LOST` jobs stay as they are, and a job that ends during the call is skipped.
`--all` does not ask for confirmation, and it takes no IDs.

```shell
leslie down
```

`down` stops new jobs from starting. The running jobs finish, then the workers
exit, and `down` waits for them. Waiting jobs stay for the next `up`.

```shell
leslie --version
```

`--version` prints the version.

### How a job runs

The command runs directly, with no shell. For a pipe, `&&` or a `$VARIABLE`,
start a shell yourself: `leslie submit -- sh -c 'prep.sh && python train.py'`.

The job is pinned to its cores. It has the environment of the shell that
submitted it, except for these variables, which the worker always sets:

| Variable | Value |
|---|---|
| `CUDA_VISIBLE_DEVICES` | The UUIDs of the job's GPUs, separated by commas. Empty for a job with 0 GPUs |
| `LESLIE_JOB_ID` | The job ID |
| `LESLIE_GPUS`, `LESLIE_CPUS` | The number of GPUs and of cores of the job |

The worker also sets `OMP_NUM_THREADS`, `MKL_NUM_THREADS`,
`OPENBLAS_NUM_THREADS` and `NUMEXPR_NUM_THREADS` to the number of cores, unless
the submitting shell already set them. It drops `XDG_RUNTIME_DIR`. It also drops
`TMPDIR` when that folder does not exist on the node.

The worker goes through the pending jobs in ID order and starts each one that
fits the free GPUs and cores. A job that does not fit waits and reserves
nothing, so a smaller job behind it can start first. There are no priorities,
so a large job can wait a long time while small jobs keep the node busy.

### Multi-node

`leslie up --hosts n01,n02` starts a worker on each host over `ssh`. Without
`--hosts`, `up` reads the file `$LESLIE_HOME/hosts` (one host name per line;
lines that start with `#` are skipped). Without that file it starts a worker on
this machine. When a `hosts` file exists, or a worker is already running on any
node, `submit` does not start a worker on its own: run `up`.

`up` runs `ssh` with `BatchMode=yes`, so it never asks for a password: set up
key login (or an agent) first. A host that does not answer within 10 seconds
counts as failed. `up` starts each worker with the absolute path of the
`leslie` binary and of `$LESLIE_HOME`. Both paths must be the same on every
host. The easy way is to put both on the shared filesystem.

### Queue

The queue is the folder `$LESLIE_HOME`, or `~/.leslie` when `LESLIE_HOME` is
not set. For several nodes it must be on the shared filesystem.

Each user has one queue on each machine. The worker lock has the name of the
user, not of the queue. If you start a worker for a second `$LESLIE_HOME` on a
machine where a worker already runs, `up` says that a worker runs, and the jobs
of the second queue wait. Two workers on one machine would give the same GPU to
two jobs.

| Path | Content |
|---|---|
| `pending/` | One file per waiting job: `<id>.job` |
| `running/` | Claimed jobs: `<id>.<host>.job`, and `<id>.cancel` markers |
| `done/` | Failed, cancelled and lost jobs, until `clear` (a job that succeeds is deleted) |
| `nodes/` | One file per worker: its GPUs and cores |
| `logs/` | `<id>.log` of each job until `clear`, and `worker-<host>.log` |
| `ids/`, `tmp/` | The newest 1000 job IDs (never delete `ids/`: an ID would be used twice), and files being written before they move |
| `hosts`, `DRAIN` | Optional host list for `up`; the marker that `down` creates |

A job is claimed with an atomic `rename`, and an ID is taken with an exclusive
`link`. Nothing else is needed from the filesystem, but both must really be
atomic.

### Checking the filesystem

```bash
scripts/check_shared_fs.py [--hosts HOST1,HOST2,...]   # e.g. --hosts gpu01,gpu02
```

The script is in the repository, not in the `leslie` binary. It races several
processes (and, with `--hosts`, several machines over `ssh`) for the same claim
and the same link, and prints `PASS` or `FAIL` for each, with the largest clock
difference it saw. Run it on one node, with `LESLIE_HOME` set as for the
workers. The other hosts need only Python 3.12. A pass on one run is not
a proof: a race that goes wrong rarely can go right once. A `FAIL` is a reason
not to use that filesystem.

### Checking a node

```bash
scripts/check_node.py [path to leslie]
```

The script starts its own worker on a private queue, so your queue and jobs
stay untouched. It fills the node with small jobs that only sleep: one GPU
each (or none on a node without GPUs), and the cores split evenly. Each job
prints its `CUDA_VISIBLE_DEVICES` and the cores the kernel lets it use. The
script prints `PASS` or `FAIL` for each check:

- Each job has exactly the GPUs and cores that it asked for.
- No GPU and no core is in two jobs.
- Each GPU is in `nvidia-smi -L`.
- One more job waits while the node is full, and runs after a cancel.

The test worker runs beside a real worker, if one runs. A test job can then
get a GPU that a real job uses. The test jobs only sleep, so this does no harm.

## Limitations

- There is no memory limit. `leslie` splits GPUs and CPU cores only, and it does
  not add a limit that it cannot enforce.
- A node counts as down after 180 seconds without an update of its node file.
  Its running jobs show as `LOST` then.
- `ls` reads every waiting, running and failed job file, so it gets slow from
  about 10,000 of them. `clear` removes the failed ones.
- `logs/` keeps the log of every job until `clear`.
- There are no priorities and no repeat of a failed job. `--after` waits only
  for jobs that succeed.

## Development

You can use the following development commands:

| Command | What it does | Mac | Linux | CI |
|---|---|---|---|---|
| `make` | Build the static binary: `build-static/leslie` | no | yes | yes, through `docker-static` |
| `make test` | Build with sanitizers, run all tests | no | yes | yes, through `docker-test` |
| `make tidy` | Check `src/` with clang-tidy (warnings only) | no | yes | yes, through `docker-tidy` |
| `make format` | Format and lint the code with `pre-commit` | yes | yes | yes, in the `lint` job |
| `make docker-test` | `make test` in Docker | yes | yes | yes |
| `make docker-static` | `make` and its tests in Docker | yes | yes | yes |
| `make docker-tidy` | `make tidy` in Docker | yes | yes | yes |

The plain targets build `leslie` on the machine itself, so they need Linux: a
Linux machine, the Docker shell or the dev container (see below). The `docker-`
targets run the plain target in the Docker image, so they work on any machine
with Docker. `make format` only runs `pre-commit`, so it works anywhere.

CI runs the tests on `x86_64` and `aarch64` in the Docker image of
`.devcontainer/`. The `docker-` targets use the same image, so a Mac needs no
compiler. You can also open the folder in it as a dev container.

The project uses `pre-commit` for formatting and linting:

```bash
pre-commit install -t pre-commit -t commit-msg
pre-commit run --all-files    # or: make format
```

### Development using .devcontainer

The same image is a dev container (`.devcontainer/devcontainer.json`). An
editor that supports dev containers, such as VS Code with the Dev Containers
extension, can open the repository inside it:

1. Open the repository folder in VS Code.
2. Run "Dev Containers: Reopen in Container" from the command palette.
3. VS Code builds the image the first time, and then reopens the folder at
   `/work` as the user `dev`.

The terminal of the editor then runs in Linux, and `make test` works there. To
go back, run "Dev Containers: Reopen Folder Locally".

### Development using Docker

To work in Linux by hand, build the image once, then open a shell in it:

```bash
make docker-image
docker run --rm -it --user "$(id -u):$(id -g)" -e HOME=/tmp \
  -v "$PWD":/work -w /work leslie-dev bash
```

The repository is mounted at `/work`, as in the `docker-` targets, so they share
the `build/` folder. Edits on your machine show up at once. The shell runs as
your own user, so the files it writes belong to you. Inside, the compiler is
`g++-16`, and the targets above work without the `docker-` prefix:

```bash
make test               # build and run all tests
build/leslie --version  # the binary of the sanitizer build
```

`--rm` deletes the container when you leave the shell.

## Why leslie

`leslie` takes its name from
[Leslie Lamport](https://en.wikipedia.org/wiki/Leslie_Lamport), a computer
scientist known for his work on distributed systems.
