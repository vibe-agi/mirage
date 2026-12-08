#!/usr/bin/env bash
# prefill_gate.sh TAG MODE RUN [prof_launch args...], MODE ep2|cs.
# The service must already be paused/stopped. --nsys profiles BOTH ranks.
# Single-mode PASS checks execution only; compare the printed digests across
# separate EP2/colsplit runs to establish output identity.
set -euo pipefail
if (( $# < 3 )); then
  echo "usage: $0 TAG ep2|cs RUN [prof_launch args...]" >&2
  exit 2
fi
build=$1 mode=$2 run=$3
shift 3
[[ $build =~ ^[0-9a-f]{7,40}$ && $run =~ ^[A-Za-z0-9_-]+$ ]] || exit 2
[[ $mode == ep2 || $mode == cs ]] || exit 2
base=/home/mirage/mirage-nvfp4-20261008
prof=/home/mirage/claude-perf-20261011/prof

launch() {
  local rank=$1 host=$2 remote command log
  shift 2
  local -a argv=(python3 prof_launch.py --rank "$rank" --run "$run"
    --ids ids.env --prompt prompt_ids.json
    --binary-root "$base/latest-$build-rank$rank" --prefill-gate
    # prof_launch inherits an older EP2 intent. Pin the production overrides;
    # explicit arguments below may override them for controlled experiments.
    --env MIRAGE_V41_NVFP4_BATCHED_OWNER=1 --env MIRAGE_V41_SHARED_SPLIT=1
    --env 'NCCL_PROTO=^LL128' --env NCCL_MAX_NCHANNELS=2)
  if [[ $mode == cs ]]; then
    local stage=$base/colsplit2-ea69a7b/rank0
    if (( rank == 1 )); then stage=$base/colsplit2-ea69a7b-worker/rank1; fi
    argv+=(--stage-root "$stage" --env "MIRAGE_TARGET_MANIFEST=$prof/colsplit-target.json")
  fi
  argv+=("$@" --exec)
  printf -v command '%q ' "${argv[@]}"
  log=run$run-r$rank.log
  # Preserve each argument and the native exit status; also require a complete
  # successful gate record. Never truncate the output hashes used for A/B.
  remote="cd '$prof' || exit 2
timeout 2900 $command > '$log' 2>&1
status=\$?
echo '$run rank=$rank' exit=\$status
grep -E 'v41_prefill_gate|closed:|fail-stop|serve failed' '$log' || true
if [ \"\$status\" -ne 0 ]; then tail -n 12 '$log'; exit \"\$status\"; fi
grep -q '^v41_prefill_gate_result=PASS ' '$log' || exit 1
grep -q 'closed:.*failed_steps=0' '$log' || exit 1"
  timeout 3000 ssh -n -o BatchMode=yes -o ConnectTimeout=10 "$host" "$remote"
}

launch 1 mirage@node-1 "$@" &
worker=$!
launch 0 mirage@node-0 "$@" &
head=$!
status0=0 status1=0
wait "$head" || status0=$?
wait "$worker" || status1=$?
printf '%s pair rank0_exit=%s rank1_exit=%s\n' "$run" "$status0" "$status1"
(( status0 == 0 && status1 == 0 ))
