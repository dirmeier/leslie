#!/bin/sh
# Checks the shared filesystem of $LESLIE_HOME: races several processes, and
# with --hosts several machines over ssh, for the same rename (a claim) and the
# same link. Exactly one racer must win each. It also prints the largest
# difference between the file server's clock and the clock of a racer.
#
# Usage: check-shared-fs.sh [--hosts a,b]
#
# Run it on one node. $LESLIE_HOME must have the same path on every host.
# A remote host gets this script on stdin of `sh -s`, so it needs nothing
# installed. PASS means no failure was seen. It is not a proof.
set -eu

racers_per_host=4
rounds=5

# A racer: waits for the `go` file, then tries the rename and the link.
# Prints `claim` and `link` for each race it won, and `skew N` last.
racer() { # <dir> <round>
  dir=$1/$2
  me=$(uname -n).$$
  n=0
  until [ -e "$dir/go" ]; do
    n=$((n + 1))
    [ "$n" -le 1200 ] || {
      echo "no go file in $dir" >&2
      exit 1
    }
    sleep 0.05
  done
  if mv "$dir/claim-src" "$dir/claim-dst.$me" 2>/dev/null; then echo claim; fi
  if ln "$dir/link-src" "$dir/link-dst" 2>/dev/null; then echo link; fi
  touch "$dir/clock.$me"
  echo "skew $(($(stat -c %Y "$dir/clock.$me") - $(date +%s)))"
}

if [ "${1:-}" = racer ]; then
  racer "$2" "$3"
  exit
fi

hosts=
case $# in
  0) ;;
  2) [ "$1" = --hosts ] || {
    echo "usage: $0 [--hosts a,b]" >&2
    exit 2
  }
    hosts=$(echo "$2" | tr ',' ' ') ;;
  *)
    echo "usage: $0 [--hosts a,b]" >&2
    exit 2
    ;;
esac
for host in $hosts; do
  case $host in -*) echo "$0: unsafe host name '$host'" >&2; exit 2 ;; esac
done

home=${LESLIE_HOME:-$HOME/.leslie}
case $home in
  *[!A-Za-z0-9_./-]*)
    echo "$0: LESLIE_HOME must not have spaces or quotes: $home" >&2
    exit 2
    ;;
esac
self=$(cd "$(dirname "$0")" && pwd)/$(basename "$0")
root=$home/tmp/check-fs-$$
out=$(mktemp -d)
trap 'rm -rf "$root" "$out"' EXIT
trap 'exit 1' INT TERM HUP
mkdir -p "$root"

round=1
failed=
while [ "$round" -le "$rounds" ]; do
  dir=$root/$round
  mkdir "$dir"
  : >"$dir/claim-src"
  : >"$dir/link-src"
  pids=
  for host in '' $hosts; do
    n=1
    while [ "$n" -le "$racers_per_host" ]; do
      result=$out/$round.${host:-local}.$n
      if [ -z "$host" ]; then
        sh "$self" racer "$root" "$round" >"$result" &
      else
        ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
          "sh -s -- racer '$root' $round" <"$self" >"$result" &
      fi
      pids="$pids $!"
      n=$((n + 1))
    done
  done
  : >"$dir/go"
  for pid in $pids; do
    wait "$pid" || failed="$failed round $round: a racer did not finish;"
  done
  round=$((round + 1))
done

# Counts the lines that are exactly $1 in the result files of every round.
# Each round must have exactly one.
check() { # <word>
  r=1
  while [ "$r" -le "$rounds" ]; do
    won=$(cat "$out/$r".* | grep -cx "$1" || true)
    if [ "$won" != 1 ]; then
      echo "$1 race: FAIL (round $r: $won winners)"
      return 1
    fi
    r=$((r + 1))
  done
  echo "$1 race: PASS"
}

status=0
check claim || status=1
check link || status=1
skew=$(cat "$out"/* | awk '$1 == "skew" { s = $2 < 0 ? -$2 : $2; if (s > m) m = s }
  END { print m + 0 }')
echo "largest clock skew: $skew s"
if [ -n "$failed" ]; then
  echo "FAIL:$failed"
  status=1
fi
[ "$status" != 0 ] || echo "PASS means no failure was seen; it is not a proof."
exit "$status"
