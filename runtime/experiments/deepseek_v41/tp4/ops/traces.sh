#!/bin/bash
# traces.sh on|off|collect LABEL : span-trace trigger inside every rank container; collect = grep the trace lines
# from every rank's docker logs since START (file) into $OUT/LABEL-rank{r}.log and print a summary.
# Hosts and container names come from CONF (default ops/production.conf, rendered from the cluster file).
set -u
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
CONF=${CONF:-$HERE/production.conf}
# shellcheck source=/dev/null
source "$CONF"
[ -n "${SSH_USER:-}" ] && [ -n "${GENERATION:-}" ] && [ ${#HOSTS[@]} -gt 0 ] ||
  { echo "traces: SSH_USER, GENERATION and HOSTS must be set in $CONF" >&2; exit 2; }
OUT=${OUT:-$PWD/tp4-traces}; mkdir -p "$OUT"
hosts=("${HOSTS[@]}")  # per process (4*stage+rank)
P=${PIPELINE_STAGES:-1}
on() { ssh -n -o BatchMode=yes "$SSH_USER@${hosts[$1]}" "$2"; }  # on PROCESS CMD
c() { if [ "$P" = 1 ]; then echo "mirage-$GENERATION-r$1"; else echo "mirage-$GENERATION-s$(($1 / 4))-r$(($1 % 4))"; fi; }
case $1 in
  on)  for r in "${!hosts[@]}"; do on "$r" "docker exec $(c $r) touch /dev/shm/mirage-span-trace"; done; date -u +%Y-%m-%dT%H:%M:%SZ > "$OUT/.start"; echo on ;;
  off) for r in "${!hosts[@]}"; do on "$r" "docker exec $(c $r) rm -f /dev/shm/mirage-span-trace"; done; echo off ;;
  collect) L=${2:?label}; since=$(cat "$OUT/.start")
    for r in "${!hosts[@]}"; do on "$r" "docker logs --since $since $(c $r) 2>&1 | grep -E '\[v41-span-timing\]|\[v41-span-collectives\]|\[v41-speculation\]|\[v41-dspark-suffix\]|\[v41-engram-warm\]|\[cursor-trace\]' | grep -v -i -E 'key|token=|secret'" > "$OUT/$L-rank$r.log"
      echo "rank $r: $(grep -c span-timing "$OUT/$L-rank$r.log") span-timing, $(grep -c span-collectives "$OUT/$L-rank$r.log") collectives, $(grep -c speculation "$OUT/$L-rank$r.log") speculation lines"; done ;;
esac
