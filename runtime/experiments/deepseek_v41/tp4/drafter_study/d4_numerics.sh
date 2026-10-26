#!/bin/bash
# D4: drafter weight-numerics acceptance on spark-bc70 (CPU only, service DOWN on bc70).
#
#   d4_numerics.sh [variant ...]        default: all variants below
#
# Records the reference drafter (official modules, CPU kernel stub, pyenv-cpu) along the M1 code and
# prose traces once unmodified and once per candidate, then prints the paired comparison of each
# candidate with the unmodified recording (dspark_reference.py paired). Drafts are not bit-gated:
# this measures acceptance only. Each recording reads ~9 GB of checkpoint tensors and takes ~6 min
# per 256-anchor trace on 5 threads; four run at a time (~12 GB each).
#
# Inputs (bc70): REF = this branch's official_reference/ (synced to $D/ref), the 1017 checkpoint
# (with inference/), the CPU kernel stub and the M1 traces under /home/null/dspark-ref.
set -euo pipefail
D=${D:-/home/null/tp4-agents/d1/d4}
REF=${REF:-$D/ref}
PY=${PY:-/home/null/pyenv-cpu/bin/python3}
CKPT=${CKPT:-/home/null/models/DeepSeek-V4.1-Flash-1017}
STUB=${STUB:-/home/null/dspark-ref/kernel_stub.py}
TRACES=${TRACES:-/home/null/dspark-ref}
OUT=${OUT:-$D/out}
JOBS=${JOBS:-4}
# Break-even (dspark_reference.py paired): measured rank-0 T for 1..8 rows and the draft step (A1c
# arm aS, 2026-10-26), and the two workloads that matter as name:tokens_per_verify:mean_cycle_ms.
# The cycles assume k = 3 (harness, 2.55 tokens/verify) and k = 5 (agentic replays, ~3.7):
# T(4) + 5.2 and T(6) + 5.2 ms; pass measured mean cycles when known.
T_MS=${T_MS:-35.2,39.2,43.1,49.3,52.3,55.7,56.5,60.4}
DRAFT_MS=${DRAFT_MS:-5.2}
WORKLOADS=${WORKLOADS:-harness:2.55:54.5 replays:3.7:60.9}

# variant  head-numerics  markov-numerics  predicted draft-step saving (ms; 199 GB/s head read)
VARIANTS=(
  "base      bf16              bf16              0"
  "h8row     fp8:1x128:ue8m0   bf16              0.83"
  "h8blk     fp8:128x128:fp32  bf16              0.83"
  "h8w32     fp8:32x32:ue8m0   bf16              0.83"
  "h4nv      nvfp4             bf16              1.19"
  "h4mx      mxfp4             bf16              1.21"
  "m8row     bf16              fp8:1x128:ue8m0   0.21"
  "h8m8      fp8:1x128:ue8m0   fp8:1x128:ue8m0   1.04"
)

if docker ps --format '{{.Names}}' | grep -q mirage-tp4; then echo "rank container up; refusing" >&2; exit 3; fi
mkdir -p "$OUT"
want=("$@")
selected() { [ ${#want[@]} -eq 0 ] && return 0; local v; for v in "${want[@]}"; do [ "$v" = "$1" ] && return 0; done; return 1; }

run_one() {  # name head markov trace
  local name=$1 head=$2 markov=$3 trace=$4
  local out="$OUT/$trace-$name.pt"
  [ -s "$out" ] && return 0
  OMP_NUM_THREADS=5 MKL_NUM_THREADS=5 nice -n 5 "$PY" "$REF/dspark_reference.py" record \
    --official "$CKPT" --checkpoint "$CKPT" --kernel-override "$STUB" --device cpu \
    --trace "$TRACES/$trace-trace.pt" --output "$out.tmp" \
    --head-numerics "$head" --markov-numerics "$markov" > "$OUT/$trace-$name.log" 2>&1
  mv "$out.tmp" "$out"
}

jobs_running() { jobs -rp | wc -l; }
for line in "${VARIANTS[@]}"; do
  read -r name head markov _ <<< "$line"
  [ "$name" = base ] || selected "$name" || continue
  for trace in code prose; do
    while [ "$(jobs_running)" -ge "$JOBS" ]; do wait -n; done
    run_one "$name" "$head" "$markov" "$trace" &
  done
done
wait

for line in "${VARIANTS[@]}"; do
  read -r name _ _ saving <<< "$line"
  [ "$name" = base ] && continue
  selected "$name" || continue
  for trace in code prose; do
    echo "== $name $trace"
    "$PY" "$REF/dspark_reference.py" paired "$OUT/$trace-base.pt" "$OUT/$trace-$name.pt" \
      "$TRACES/$trace-trace.pt" --saving-ms "$saving" --t-ms "$T_MS" --draft-ms "$DRAFT_MS" \
      $(for w in $WORKLOADS; do printf -- '--workload %s ' "$w"; done)
  done
done | tee "$OUT/paired.txt"
