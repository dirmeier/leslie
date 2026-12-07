#!/usr/bin/env python3
"""Checks how the worker of this machine splits its GPUs and cores between jobs.

It starts its own worker on a private queue, fills the node with several small
jobs that only sleep, and checks from inside each job:
  - the job has exactly the GPUs and cores it asked for,
  - no GPU and no core is given to two jobs,
  - each GPU is a real GPU of `nvidia-smi -L`,
  - one more job waits while the node is full and runs after a cancel.

Usage: check_node.py [path to leslie]

The real queue and its jobs stay untouched. The test worker runs beside a real
one, so a test job can get a GPU that a real job uses: the test jobs only
sleep, so that does no harm.
"""

import sys

if sys.version_info < (3, 12):
    sys.exit(f"check_node.py: needs Python 3.12, not {sys.version.split()[0]}")

import glob
import os
import re
import shutil
import signal
import subprocess
import tempfile
import time
from collections import Counter
from collections.abc import Callable

WORKER_LINE = re.compile(
    r"^worker started: host .* pid (\d+) gpus (\d+) cores (\d+)$", re.M)
# Runs inside each job: prints the GPUs and cores the job got.
REPORT = ('echo "gpus=$CUDA_VISIBLE_DEVICES"\n'
          'echo "cores=$(sed -n "s/^Cpus_allowed_list:[[:space:]]*//p" '
          '/proc/self/status)"')


def expand_cores(cores: str) -> list[int]:
    """Returns the cores of a list like `0-3,8,10-11`."""
    out = []
    for part in cores.split(","):
        first, _, last = part.partition("-")
        out.extend(range(int(first), int(last or first) + 1))
    return out


assert expand_cores("0-2,5") == [0, 1, 2, 5]


class Check:
    def __init__(self, leslie: str, home: str):
        self.leslie = leslie
        self.home = home
        self.env = {**os.environ, "LESLIE_HOME": home,
                    "LESLIE_LOCK_SUFFIX": f"check-{os.getpid()}"}
        self.env.pop("LESLIE_JOB_ID", None)
        self.failed = False

    def run(self, *args: str, timeout: float | None = None) -> str:
        return subprocess.run([self.leslie, *args], env=self.env, check=True,
                              capture_output=True, text=True,
                              timeout=timeout).stdout

    def worker_log(self) -> str:
        return "".join(open(p).read() for p in
                       sorted(glob.glob(f"{self.home}/logs/worker-*.log")))

    def worker_pid(self) -> int | None:
        found = WORKER_LINE.findall(self.worker_log())
        return int(found[-1][0]) if found else None

    def states(self, all_: bool = True) -> dict[str, str]:
        lines = self.run("ls", *(["-a"] if all_ else [])).splitlines()[1:]
        return {f[0]: f[1] for f in map(str.split, lines) if len(f) > 1}

    def die(self, what: str) -> None:
        print(f"FAIL: {what}")
        try:
            print(self.run("ls", "-a"), end="")
        except (subprocess.SubprocessError, OSError):
            pass
        sys.exit(1)

    def fail(self, what: str) -> None:
        print(f"FAIL: {what}")
        self.failed = True

    def wait_for(self, what: str, ok: Callable[[], bool]) -> None:
        """Polls for 30 seconds."""
        for _ in range(150):
            if ok():
                return
            time.sleep(0.2)
        self.die(f"timed out waiting for {what}")

    def cleanup(self) -> None:
        """Cancels what still runs, drains, and kills the worker if it stays."""
        if not os.path.isdir(f"{self.home}/nodes"):
            return
        try:
            for id_, state in self.states(all_=False).items():
                if state in ("running", "pending"):
                    subprocess.run([self.leslie, "cancel", id_], env=self.env,
                                   capture_output=True)
            subprocess.run([self.leslie, "down"], env=self.env,
                           capture_output=True, timeout=20)
        except (subprocess.SubprocessError, OSError):
            pass
        pid = self.worker_pid()
        if pid:
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass

    def main(self) -> None:
        try:
            self.run("up")
        except subprocess.CalledProcessError:
            self.die("leslie up failed")
        self.wait_for("the worker to start", lambda: self.worker_log() != "")
        found = WORKER_LINE.findall(self.worker_log())
        if not found:
            self.die(f"cannot read the worker line: {self.worker_log()}")
        gpus, cores = int(found[-1][1]), int(found[-1][2])
        print(f"worker: {gpus} GPUs, {cores} cores")

        # n jobs fill the node: one GPU each (when there are GPUs), cores split
        # evenly.
        if gpus > 0:
            n, job_gpus = min(gpus, cores), 1
        else:
            n, job_gpus = min(cores, 4), 0
        job_cores = cores // n
        print(f"submitting {n} jobs of {job_gpus} GPU(s) and {job_cores} "
              "core(s), and one more that must wait")

        def submit(cpus: int, command: str) -> str:
            return self.run("submit", "--gpus", str(job_gpus), "--cpus",
                            str(cpus), "--", "sh", "-c", command).strip()

        ids = [submit(job_cores, f"{REPORT}; sleep 600") for _ in range(n)]
        # Asks for the free cores plus one job's worth, so it fits only after
        # a cancel.
        extra = submit(cores - (n - 1) * job_cores, REPORT)

        self.wait_for(f"{n} jobs to run", lambda: list(
            self.states(all_=False).values()).count("running") == n)
        logs = {}
        for id_ in ids:
            log = f"{self.home}/logs/{id_}.log"
            self.wait_for(f"the log of job {id_}", lambda: os.path.exists(log)
                          and re.search(r"^cores=", open(log).read(), re.M))
            logs[id_] = dict(line.split("=", 1)
                             for line in open(log).read().splitlines()
                             if line.startswith(("gpus=", "cores=")))
        print(self.run("ls"), end="")

        all_gpus: list[str] = []
        all_cores: list[int] = []
        for id_ in ids:
            g, c = logs[id_].get("gpus", ""), logs[id_].get("cores", "")
            print(f"job {id_}: gpus={g or '-'} cores={c}")
            got_gpus = g.split(",") if g else []
            got_cores = expand_cores(c)
            all_gpus += got_gpus
            all_cores += got_cores
            if len(got_gpus) != job_gpus:
                self.fail(f"job {id_} has {len(got_gpus)} GPUs, not {job_gpus}")
            if len(got_cores) != job_cores:
                self.fail(f"job {id_} has {len(got_cores)} cores, not {job_cores}")
        if not self.failed:
            print(f"PASS: each job has {job_gpus} GPU(s) and {job_cores} core(s)")

        dup = [g for g, k in Counter(all_gpus).items() if k > 1]
        if dup:
            self.fail(f"GPUs in two jobs: {' '.join(dup)}")
        else:
            print("PASS: no GPU is in two jobs")
        dup = sorted(c for c, k in Counter(all_cores).items() if k > 1)
        if dup:
            self.fail(f"cores in two jobs: {' '.join(map(str, dup))}")
        else:
            print("PASS: no core is in two jobs")

        if gpus > 0:
            known = subprocess.run(["nvidia-smi", "-L"], capture_output=True,
                                   text=True).stdout
            bad = [u for u in all_gpus if f"UUID: {u})" not in known]
            if bad:
                self.fail(f"GPUs not in nvidia-smi -L: {' '.join(bad)}")
            else:
                print("PASS: each GPU is in nvidia-smi -L")

        time.sleep(7)  # three worker ticks
        state = self.states().get(extra)
        if state == "pending":
            print(f"PASS: job {extra} waits while the node is full")
        else:
            self.fail(f"job {extra} is {state}, not pending, while the node is full")
        first = ids[0]
        self.run("cancel", first)
        self.wait_for(f"job {first} to be cancelled",
                      lambda: self.states().get(first) == "cancelled")
        self.wait_for(f"job {extra} to be done",
                      lambda: self.states().get(extra) == "done")
        print(f"PASS: job {extra} ran after job {first} was cancelled")

        print("SOME CHECKS FAILED" if self.failed else "ALL PASS")
        sys.exit(1 if self.failed else 0)


def main() -> None:
    arg = sys.argv[1] if len(sys.argv) > 1 else "leslie"
    leslie = shutil.which(arg)
    if not leslie:
        print(f"check_node.py: no leslie binary at '{arg}'", file=sys.stderr)
        sys.exit(2)
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, lambda *_: sys.exit(1))
    home = tempfile.mkdtemp()
    check = Check(os.path.abspath(leslie), os.path.join(home, "home"))
    try:
        check.main()
    finally:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        check.cleanup()
        shutil.rmtree(home, ignore_errors=True)


if __name__ == "__main__":
    main()
