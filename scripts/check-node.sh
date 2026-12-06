#!/bin/sh
# Checks how the worker of this machine splits its GPUs and cores between
# jobs. It starts its own worker on a private queue, fills the node with
# several small jobs that only sleep, and checks from inside each job:
#   - the job has exactly the GPUs and cores it asked for,
#   - no GPU and no core is given to two jobs,
#   - each GPU is a real GPU of `nvidia-smi -L`,
#   - one more job waits while the node is full and runs after a cancel.
#
# Usage: check-node.sh [path to leslie]
#
# The real queue and its jobs stay untouched. The test worker runs beside a
# real one, so a test job can get a GPU that a real job uses: the test jobs
# only sleep, so that does no harm.
set -eu

LESLIE=${1:-leslie}
command -v "$LESLIE" >/dev/null || {
  echo "$0: no leslie binary at '$LESLIE'" >&2
  exit 2
}
dir=$(mktemp -d)
LESLIE_HOME=$dir/home
LESLIE_LOCK_SUFFIX=check-$$
export LESLIE_HOME LESLIE_LOCK_SUFFIX
unset LESLIE_JOB_ID

worker_pid() {
  sed -n 's/^worker started: host .* pid \([0-9][0-9]*\) gpus.*/\1/p' \
    "$LESLIE_HOME"/logs/worker-*.log 2>/dev/null | tail -n 1
}

# Cancels what still runs, drains, and kills the worker if it does not leave.
cleanup() {
  status=$?
  trap - EXIT INT TERM HUP
  set +e
  if [ -d "$LESLIE_HOME/nodes" ]; then
    for id in $("$LESLIE" ls 2>/dev/null |
      awk 'NR > 1 && ($2 == "running" || $2 == "pending") { print $1 }'); do
      "$LESLIE" cancel "$id" >/dev/null 2>&1
    done
    "$LESLIE" down >/dev/null 2>&1 &
    down=$!
    n=0
    while kill -0 "$down" 2>/dev/null && [ "$n" -lt 100 ]; do
      sleep 0.2
      n=$((n + 1))
    done
    kill "$down" 2>/dev/null
    pid=$(worker_pid)
    if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then
      kill -9 "$pid" 2>/dev/null
    fi
  fi
  rm -rf "$dir"
  exit "$status"
}
trap cleanup EXIT
trap 'exit 1' INT TERM HUP

failed=0
pass() { echo "PASS: $*"; }
fail() {
  echo "FAIL: $*"
  failed=1
}
die() {
  echo "FAIL: $*"
  "$LESLIE" ls -a || true
  exit 1
}

# Polls for 30 seconds.
wait_for() { # <what> <command...>
  what=$1
  shift
  n=0
  until "$@"; do
    n=$((n + 1))
    [ "$n" -le 150 ] || die "timed out waiting for $what"
    sleep 0.2
  done
}

state_of() { # <id>
  "$LESLIE" ls -a | awk -v id="$1" '$1 == id { print $2 }'
}
has_state() { [ "$(state_of "$1")" = "$2" ]; }
count_running() {
  [ "$("$LESLIE" ls | awk 'NR > 1 && $2 == "running"' | wc -l)" -eq "$1" ]
}

# Prints one core per line from a list like `0-3,8,10-11`.
expand_cores() {
  echo "$1" | tr ',' '\n' | awk -F- '{ for (c = $1; c <= ($2 == "" ? $1 : $2); c++) print c }'
}

"$LESLIE" up >/dev/null || die "leslie up failed"
wait_for "the worker to start" sh -c '[ -n "$(cat "$0"/logs/worker-*.log 2>/dev/null)" ]' "$LESLIE_HOME"
line=$(grep '^worker started:' "$LESLIE_HOME"/logs/worker-*.log | tail -n 1)
gpus=$(echo "$line" | sed -n 's/.* gpus \([0-9]*\) cores.*/\1/p')
cores=$(echo "$line" | sed -n 's/.* cores \([0-9]*\)$/\1/p')
[ -n "$gpus" ] && [ -n "$cores" ] || die "cannot read the worker line: $line"
echo "worker: $gpus GPUs, $cores cores"

# n jobs fill the node: one GPU each (when there are GPUs), cores split evenly.
if [ "$gpus" -gt 0 ]; then
  n=$((gpus < cores ? gpus : cores))
  job_gpus=1
else
  n=$((cores < 4 ? cores : 4))
  job_gpus=0
fi
job_cores=$((cores / n))
echo "submitting $n jobs of $job_gpus GPU(s) and $job_cores core(s), and one more that must wait"

# shellcheck disable=SC2016 # expanded by the job, not here
report='echo "gpus=$CUDA_VISIBLE_DEVICES"
echo "cores=$(sed -n "s/^Cpus_allowed_list:[[:space:]]*//p" /proc/self/status)"'
ids=
i=1
while [ "$i" -le "$n" ]; do
  ids="$ids $("$LESLIE" submit --gpus "$job_gpus" --cpus "$job_cores" -- sh -c "$report; sleep 600")"
  i=$((i + 1))
done
# Asks for the free cores plus one job's worth, so it fits only after a cancel.
extra_cores=$((cores - (n - 1) * job_cores))
extra=$("$LESLIE" submit --gpus "$job_gpus" --cpus "$extra_cores" -- sh -c "$report")

wait_for "$n jobs to run" count_running "$n"
for id in $ids; do
  wait_for "the log of job $id" grep -q '^cores=' "$LESLIE_HOME/logs/$id.log"
done
"$LESLIE" ls

all_gpus=$dir/all-gpus
all_cores=$dir/all-cores
: >"$all_gpus"
: >"$all_cores"
for id in $ids; do
  log=$LESLIE_HOME/logs/$id.log
  g=$(sed -n 's/^gpus=//p' "$log")
  c=$(sed -n 's/^cores=//p' "$log")
  echo "job $id: gpus=${g:--} cores=$c"
  [ -z "$g" ] || echo "$g" | tr ',' '\n' >>"$all_gpus"
  expand_cores "$c" >>"$all_cores"
  got_gpus=$( [ -z "$g" ] && echo 0 || echo "$g" | tr ',' '\n' | wc -l)
  got_cores=$(expand_cores "$c" | wc -l)
  [ "$got_gpus" -eq "$job_gpus" ] || fail "job $id has $got_gpus GPUs, not $job_gpus"
  [ "$got_cores" -eq "$job_cores" ] || fail "job $id has $got_cores cores, not $job_cores"
done
[ "$failed" = 0 ] && pass "each job has $job_gpus GPU(s) and $job_cores core(s)"

dup=$(sort "$all_gpus" | uniq -d)
[ -z "$dup" ] && pass "no GPU is in two jobs" || fail "GPUs in two jobs: $dup"
dup=$(sort -n "$all_cores" | uniq -d | tr '\n' ' ')
[ -z "$dup" ] && pass "no core is in two jobs" || fail "cores in two jobs: $dup"

if [ "$gpus" -gt 0 ]; then
  known=$(nvidia-smi -L)
  bad=
  for uuid in $(cat "$all_gpus"); do
    echo "$known" | grep -qF "UUID: $uuid)" || bad="$bad $uuid"
  done
  [ -z "$bad" ] && pass "each GPU is in nvidia-smi -L" || fail "GPUs not in nvidia-smi -L:$bad"
fi

sleep 7 # three worker ticks
if has_state "$extra" pending; then
  pass "job $extra waits while the node is full"
else
  fail "job $extra is $(state_of "$extra"), not pending, while the node is full"
fi
first=$(echo "$ids" | awk '{ print $1 }')
"$LESLIE" cancel "$first" >/dev/null
wait_for "job $first to be cancelled" has_state "$first" cancelled
wait_for "job $extra to be done" has_state "$extra" done
pass "job $extra ran after job $first was cancelled"

[ "$failed" = 0 ] && echo "ALL PASS" || echo "SOME CHECKS FAILED"
exit "$failed"
