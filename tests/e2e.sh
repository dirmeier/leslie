#!/bin/sh
# End to end: the real binary with one real worker on this machine.
# Usage: e2e.sh <path to leslie>
set -eu

LESLIE=$1
dir=$(mktemp -d)
LESLIE_HOME=$dir/home
LESLIE_LOCK_SUFFIX=e2e-$$
export LESLIE_HOME LESLIE_LOCK_SUFFIX

# The pid of the last worker that started here, from the line it logs.
worker_pid() {
  sed -n 's/^worker started: host .* pid \([0-9][0-9]*\) gpus.*/\1/p' \
    "$LESLIE_HOME"/logs/worker-*.log 2>/dev/null | tail -n 1
}

# Leaves nothing behind, also when a step failed or the test was interrupted:
# cancels what still runs, drains, and kills the worker if it does not leave.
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

fail() {
  echo "e2e: $*" >&2
  exit 1
}

# Polls for 20 seconds. The last ls -a goes to stderr on a timeout.
wait_for() { # <what> <command...>
  what=$1
  shift
  n=0
  until "$@"; do
    n=$((n + 1))
    if [ "$n" -gt 100 ]; then
      echo "e2e: timed out waiting for $what; last ls -a:" >&2
      "$LESLIE" ls -a >&2 || true
      exit 1
    fi
    sleep 0.2
  done
}

has_state() { # <id> <state>
  "$LESLIE" ls -a | awk -v id="$1" -v state="$2" \
    '$1 == id && $2 == state { found = 1 } END { exit !found }'
}

has_node() {
  [ -n "$(ls "$LESLIE_HOME/nodes" 2>/dev/null)" ]
}

is_gone() { # <pid>
  ! kill -0 "$1" 2>/dev/null
}

# A wrong command line fails with status 2, before anything touches the queue.
bad_usage() { # <message start> <leslie arguments...>
  want=$1
  shift
  status=0
  err=$("$LESLIE" "$@" 2>&1 >/dev/null) || status=$?
  [ "$status" = 2 ] || fail "'$*' ended with status $status, not 2"
  case $err in
    "$want"*) ;;
    *) fail "'$*' said '$err', which does not start with '$want'" ;;
  esac
}

bad_usage "usage: leslie"
for args in bogus "--version x" "down now" "worker now" "ls -x" "ls -a -a" \
  "up now" "up --hosts" "up --hosts a b" \
  "logs" "logs 1 2" "cancel 1 2" "cancel 1 -f"; do
  # shellcheck disable=SC2086
  bad_usage "usage: leslie" $args
done
for args in "logs abc" "logs 0" "cancel -f" "cancel abc"; do
  # shellcheck disable=SC2086
  bad_usage "leslie: not a job id" $args
done
bad_usage "leslie: missing '--'" submit
bad_usage "leslie: --cpus needs a number" submit --cpus
[ ! -e "$LESLIE_HOME" ] || fail "a wrong command line created the queue"
"$LESLIE" --version | grep -q '^leslie [0-9]' || fail "--version printed no version"

"$LESLIE" up >"$dir/up.out" || fail "up failed: $(cat "$dir/up.out")"
grep -q ': started$' "$dir/up.out" || fail "up did not start a worker: $(cat "$dir/up.out")"
rm -f "$dir/up.out"

id=$("$LESLIE" submit --cpus 1 -- sh -c 'echo hello')
[ "$id" = 1 ] || fail "the first submit printed '$id', not 1"
wait_for "job 1 to be done" has_state 1 done
"$LESLIE" logs 1 | grep -qx hello || fail "the log of job 1 has no 'hello'"

id=$("$LESLIE" submit -- sleep 300)
[ "$id" = 2 ] || fail "the second submit printed '$id', not 2"
wait_for "job 2 to run" has_state 2 running
"$LESLIE" cancel 2 >/dev/null
wait_for "job 2 to be cancelled" has_state 2 cancelled

"$LESLIE" down >/dev/null || fail "down failed"
has_node && fail "the node file is still there after down"

if err=$("$LESLIE" submit -- true 2>&1 >/dev/null); then
  fail "submit worked while the queue was down"
fi
case $err in
  *"leslie up"*) ;;
  *) fail "submit while down said '$err', which does not name 'leslie up'" ;;
esac

# No wait for the first worker to exit: `up` waits for its lock.
"$LESLIE" up >"$dir/up.out" || fail "the second up failed: $(cat "$dir/up.out")"
grep -q ': started$' "$dir/up.out" || fail "the second up: $(cat "$dir/up.out")"
rm -f "$dir/up.out"
wait_for "the second worker's node file" has_node
pid=$(worker_pid)
"$LESLIE" down >/dev/null || fail "the second down failed"
wait_for "the second worker to exit" is_gone "$pid"

# The check of the shared filesystem passes on a local disk, here and through
# an `ssh` that runs the remote command in a local shell.
check_fs=$(dirname "$0")/../scripts/check-shared-fs.sh
mkdir "$dir/bin"
cat >"$dir/bin/ssh" <<'FAKE'
#!/bin/sh
while [ "$1" = -o ]; do shift 2; done
shift
exec sh -c "$1"
FAKE
chmod +x "$dir/bin/ssh"
for hosts in "" "--hosts n01,n02"; do
  # shellcheck disable=SC2086
  PATH=$dir/bin:$PATH sh "$check_fs" $hosts >"$dir/fs.out" ||
    fail "check-shared-fs.sh $hosts failed: $(cat "$dir/fs.out")"
  grep -qx 'claim race: PASS' "$dir/fs.out" || fail "no claim PASS: $(cat "$dir/fs.out")"
  grep -qx 'link race: PASS' "$dir/fs.out" || fail "no link PASS: $(cat "$dir/fs.out")"
done

# The check of a node passes here, on the path without GPUs.
sh "$(dirname "$0")/../scripts/check-node.sh" "$LESLIE" >"$dir/node.out" ||
  fail "check-node.sh failed: $(cat "$dir/node.out")"
grep -qx 'ALL PASS' "$dir/node.out" || fail "check-node.sh: $(cat "$dir/node.out")"
