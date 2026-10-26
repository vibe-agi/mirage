#!/bin/bash
# usage: watch_gate.sh TAG  -> prints new key lines of rank 0's log until the run script reports done
TAG=$1
OUT=/tmp/claude-1000/-workspace-github-vibe-agi-mirage/1ada8361-3b50-4624-a1d5-9695a3368302/scratchpad/d1/run-$TAG.out
last=""
while true; do
  l=$(ssh -o BatchMode=yes -o ConnectTimeout=10 null@spark-2a59 "docker logs d1-gate-$TAG-r0 2>&1 | grep -E 'v41_span_gate|v41_resident_gate_mode|v41_resident_gate_close|failed|FAIL|differs|Rule H|exception|rror' | tail -1 | cut -c1-200" 2>/dev/null)
  if [ -n "$l" ] && [ "$l" != "$last" ]; then echo "$l"; last=$l; fi
  if grep -q "gate $TAG done" "$OUT"; then tail -3 "$OUT"; break; fi
  sleep 30
done
