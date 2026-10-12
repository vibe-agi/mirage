#!/usr/bin/env bash
# Evict clean page cache and compact memory on a Spark host via a privileged container
# (host user has no sudo). Prints buddyinfo before/after. Non-destructive.
set -euo pipefail
docker run --rm --privileged --name claude-dropcache-$(hostname) mirage-build-env:20260914 -lc '
  set -eu
  echo "--- before"; grep -E "Normal" /proc/buddyinfo; grep -E "MemFree|^Cached" /proc/meminfo
  sync; echo 3 > /proc/sys/vm/drop_caches; echo 1 > /proc/sys/vm/compact_memory; sleep 2
  echo "--- after"; grep -E "Normal" /proc/buddyinfo; grep -E "MemFree|^Cached" /proc/meminfo'
