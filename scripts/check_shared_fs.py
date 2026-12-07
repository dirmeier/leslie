#!/usr/bin/env python3
"""Checks the shared filesystem of $LESLIE_HOME.

Races several processes, and with --hosts several machines over ssh, for the
same rename (a claim) and the same link. Exactly one racer must win each. It
also prints the largest difference between the file server's clock and the
clock of a racer.

Usage: check_shared_fs.py [--hosts HOST1,HOST2,...]

HOST1, HOST2 are the other machines that share $LESLIE_HOME, as `ssh` names
them. Example: check_shared_fs.py --hosts gpu01,gpu02

Run it on one node. $LESLIE_HOME must have the same path on every host. A
remote host gets this script on stdin of `python3 -`, so it needs nothing
installed but Python 3.12. PASS means no failure was seen. It is not a proof.
"""

import sys

if sys.version_info < (3, 12):
    sys.exit(f"check_shared_fs.py: needs Python 3.12, not {sys.version.split()[0]}")

import argparse
import os
import re
import shlex
import shutil
import signal
import socket
import subprocess
import time

RACERS_PER_HOST = 4
ROUNDS = 5


def racer(root: str, round_: str) -> None:
    """Waits for the `go` file, then tries the rename and the link.

    Prints `claim` and `link` for each race it won, and `skew N` last.
    """
    d = os.path.join(root, round_)
    me = f"{socket.gethostname()}.{os.getpid()}"
    deadline = time.monotonic() + 60
    while not os.path.exists(os.path.join(d, "go")):
        if time.monotonic() > deadline:
            sys.exit(f"no go file in {d}")
        time.sleep(0.05)
    try:
        os.rename(os.path.join(d, "claim-src"), os.path.join(d, f"claim-dst.{me}"))
        print("claim")
    except OSError:
        pass
    try:
        os.link(os.path.join(d, "link-src"), os.path.join(d, "link-dst"))
        print("link")
    except OSError:
        pass
    clock = os.path.join(d, f"clock.{me}")
    with open(clock, "w"):
        pass
    print(f"skew {int(os.stat(clock).st_mtime) - int(time.time())}")


def start_racer(host: str, root: str, round_: int) -> subprocess.Popen:
    if not host:
        cmd = [sys.executable, os.path.abspath(__file__), "racer", root, str(round_)]
        return subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True)
    remote = f"python3 - racer {shlex.quote(root)} {round_}"
    cmd = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", host, remote]
    # Each ssh gets its own open file: a shared one would share the offset.
    with open(os.path.abspath(__file__), "rb") as script:
        return subprocess.Popen(cmd, stdin=script, stdout=subprocess.PIPE, text=True)


def main() -> int:
    parser = argparse.ArgumentParser(prog="check_shared_fs.py")
    parser.add_argument("--hosts", default="", metavar="HOST1,HOST2,...", help="other machines that share $LESLIE_HOME, for ssh")
    args = parser.parse_args()
    hosts = [h for h in args.hosts.split(",") if h]
    for host in hosts:
        if host.startswith("-"):
            print(f"check_shared_fs.py: unsafe host name '{host}'", file=sys.stderr)
            return 2

    home = os.environ.get("LESLIE_HOME") or os.path.expanduser("~/.leslie")
    if re.search(r"[^A-Za-z0-9_./-]", home):
        print(f"check_shared_fs.py: LESLIE_HOME must not have spaces or quotes: {home}",
              file=sys.stderr)
        return 2
    root = os.path.join(home, "tmp", f"check-fs-{os.getpid()}")
    os.makedirs(root)
    # results[round] holds the stdout of every racer of that round.
    results: dict[int, list[str]] = {}
    failed = []
    try:
        for r in range(1, ROUNDS + 1):
            d = os.path.join(root, str(r))
            os.mkdir(d)
            for name in ("claim-src", "link-src"):
                open(os.path.join(d, name), "w").close()
            procs = [start_racer(host, root, r)
                     for host in ["", *hosts] for _ in range(RACERS_PER_HOST)]
            open(os.path.join(d, "go"), "w").close()
            results[r] = []
            for p in procs:
                out, _ = p.communicate()
                results[r].append(out)
                if p.returncode != 0:
                    failed.append(f"round {r}: a racer did not finish;")
    finally:
        shutil.rmtree(root, ignore_errors=True)

    status = 0
    for word in ("claim", "link"):
        for r in range(1, ROUNDS + 1):
            won = sum(out.splitlines().count(word) for out in results[r])
            if won != 1:
                print(f"{word} race: FAIL (round {r}: {won} winners)")
                status = 1
                break
        else:
            print(f"{word} race: PASS")
    skews = [abs(int(line.split()[1]))
             for outs in results.values() for out in outs
             for line in out.splitlines() if line.startswith("skew ")]
    print(f"largest clock skew: {max(skews, default=0)} s")
    if failed:
        print("FAIL: " + " ".join(failed))
        status = 1
    if status == 0:
        print("PASS means no failure was seen; it is not a proof.")
    return status


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "racer":
        racer(sys.argv[2], sys.argv[3])
        sys.exit(0)
    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, lambda *_: sys.exit(1))
    sys.exit(main())
