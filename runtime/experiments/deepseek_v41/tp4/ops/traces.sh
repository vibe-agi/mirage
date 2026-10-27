#!/bin/bash
# traces.sh on|off|collect LABEL : span-trace trigger inside every rank container; collect = grep the trace lines
# from every rank's docker logs since START (file) into $OUT/LABEL-rank{r}.log and print a summary.
set -u
OUT=${OUT:-$PWD/tp4-traces}; mkdir -p "$OUT"
hosts=(spark-2a59 spark-33bb spark-bc70 spark-c4e4)
case $1 in
  on)  for r in 0 1 2 3; do ssh -n -o BatchMode=yes null@${hosts[$r]} "docker exec mirage-tp4-20261022-v1-r$r touch /dev/shm/mirage-span-trace"; done; date -u +%Y-%m-%dT%H:%M:%SZ > "$OUT/.start"; echo on ;;
  off) for r in 0 1 2 3; do ssh -n -o BatchMode=yes null@${hosts[$r]} "docker exec mirage-tp4-20261022-v1-r$r rm -f /dev/shm/mirage-span-trace"; done; echo off ;;
  collect) L=${2:?label}; since=$(cat "$OUT/.start")
    for r in 0 1 2 3; do ssh -n -o BatchMode=yes null@${hosts[$r]} "docker logs --since $since mirage-tp4-20261022-v1-r$r 2>&1 | grep -E '\[v41-span-timing\]|\[v41-span-collectives\]|\[v41-speculation\]|\[v41-dspark-suffix\]|\[v41-engram-warm\]|\[cursor-trace\]' | grep -v -i -E 'key|token=|secret'" > "$OUT/$L-rank$r.log"
      echo "rank $r: $(grep -c span-timing "$OUT/$L-rank$r.log") span-timing, $(grep -c span-collectives "$OUT/$L-rank$r.log") collectives, $(grep -c speculation "$OUT/$L-rank$r.log") speculation lines"; done ;;
esac
