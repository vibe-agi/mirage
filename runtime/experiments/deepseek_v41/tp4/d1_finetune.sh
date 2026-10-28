#!/bin/bash
# D1: the DSpark drafter fine-tune pilot, one GPU window on ONE Spark (spark-bc70: checkpoint +
# inference/ live there), NGC nvcr.io/nvidia/pytorch:25.09-py3. Plan and decision rule:
# docs/plans/2026-10-27-d1-drafter-finetune.md. The target is frozen; the drafter only proposes
# (verification is exact), so nothing here can change an output bit of the service.
#
#   d1_finetune.sh fetch      (operator machine) W2 data spark-2a59 -> bc70 $DATA, sha256-checked
#   d1_finetune.sh all        (bc70, service DOWN) preflight, convert, smoke, base eval, train,
#                             refit, candidate eval, compare (decision.json), export (ft-patch)
#   d1_finetune.sh <stage>    one stage: preflight convert smoke base train refit cand compare export
#
# Every stage writes under $OUT and is skipped when its output exists (rerun = resume). GPU
# stages run in the NGC image (--gpus all, --network none, as uid null, /home/null mounted).
# The TileLang kernels are not in the image: the official modules run with the pure-torch kernel
# stand-in (test_reference.STUB_KERNEL, provenance label CPU-override). Training never calls a
# kernel anyway; both eval arms share the same arithmetic, so the paired comparison stands, and
# `smoke` records the trainer forward vs the reference recorder gap (check.json).
set -euo pipefail

SRC=${SRC:-/home/null/tp4-agents/d1/ft-src}              # this branch's tree on bc70
DATA=${DATA:-/home/null/tp4-data/w2-20261027}            # copy of spark-2a59's W2 directory
REQ=${REQ:-/home/null/tp4-data/w2-requests}              # optional: requests_*.jsonl (session = transcript)
OUT=${OUT:-/home/null/tp4-agents/d1/ft}
CKPT=${CKPT:-/home/null/models/DeepSeek-V4.1-Flash-1017}  # checkpoint with inference/
IMAGE=${IMAGE:-nvcr.io/nvidia/pytorch:25.09-py3}
# Pilot hyperparameters (why: docs/plans/2026-10-27-d1-drafter-finetune.md "Hyperparameters").
LR=${LR:-2e-5}; BATCH=${BATCH:-32}; SELF_FEED=${SELF_FEED:-0.25}; EPOCHS=${EPOCHS:-2}
TRAIN_SECONDS=${TRAIN_SECONDS:-5400}                      # 90 min wall budget for the main phase
REFIT_LR=${REFIT_LR:-1e-4}; REFIT_STEPS=${REFIT_STEPS:-400}; REFIT_SECONDS=${REFIT_SECONDS:-900}
EVAL_BATCH=${EVAL_BATCH:-64}; MIN_GAIN=${MIN_GAIN:-0.03}; MAX_FAILED=${MAX_FAILED:-8}; MAX_DROP=${MAX_DROP:-0.5}
SEED=${SEED:-20261027}

REF=$SRC/runtime/experiments/deepseek_v41/official_reference
say() { echo "[d1 $(date +%H:%M:%S)] $*" >&2; }
die() { say "ERROR: $*"; exit 1; }
gpu() {  # python in the NGC image with the GPU
  docker run --rm --gpus all --ipc=host --ulimit memlock=-1 --ulimit stack=67108864 --network none \
    --user "$(id -u):$(id -g)" -e HOME="$OUT/home" -e PYTHONUNBUFFERED=1 -e PYTHONPATH="$REF" \
    -v /home/null:/home/null -w "$REF" "$IMAGE" python3 "$@"
}
cpu() {  # python in the NGC image, no GPU (the converter needs torch)
  docker run --rm --ipc=host --network none --user "$(id -u):$(id -g)" -e HOME="$OUT/home" \
    -e PYTHONUNBUFFERED=1 -e PYTHONPATH="$REF" -v /home/null:/home/null -w "$REF" "$IMAGE" python3 "$@"
}
common() {  # arguments every model-loading command takes
  echo --official "$CKPT" --checkpoint "$CKPT" --kernel-override "$OUT/kernel_stub.py" --device cuda
}
done_or() { [ -s "$1" ] && { say "skip: $1 exists"; return 0; }; return 1; }

fetch() {  # operator machine: tar over ssh, then the W2 SHA256SUMS checked on bc70
  local from=${FROM:-spark-2a59} to=${TO:-spark-bc70} src=${FROM_DIR:-/home/null/tp4-data/w2-20261027}
  ssh -n -o BatchMode=yes "null@$to" "test ! -e $DATA" || die "$to:$DATA exists"
  ssh -o BatchMode=yes "null@$from" "tar cf - -C $(dirname "$src") $(basename "$src")" |
    ssh -o BatchMode=yes "null@$to" "mkdir -p $(dirname "$DATA") && tar xf - -C $(dirname "$DATA") &&
      { [ $(basename "$src") = $(basename "$DATA") ] || mv $(dirname "$DATA")/$(basename "$src") $DATA; } &&
      cd $DATA && sha256sum -c --quiet SHA256SUMS && echo W2 data verified on $to"
  # Optional: the request files (transcript of each request: the session hold-out guard).
  ssh -o BatchMode=yes "null@$from" "tar cf - -C /home/null/tp4-agents/d1/w2 requests_all.jsonl requests_all_sampled.jsonl requests_train.jsonl w2.sha256" |
    ssh -o BatchMode=yes "null@$to" "mkdir -p $REQ && tar xf - -C $REQ && cd $REQ && sha256sum -c --quiet --ignore-missing w2.sha256 && echo requests verified"
}

preflight() {
  [ "$(hostname -s)" = spark-bc70 ] || [ "${HOST_OK:-0}" = 1 ] || die "runs on spark-bc70 (HOST_OK=1 to override)"
  if docker ps --format '{{.Names}}' | grep -q mirage-tp4; then die "a rank container is up: run in a window"; fi
  docker image inspect "$IMAGE" >/dev/null 2>&1 || die "image $IMAGE missing"
  [ -f "$CKPT/inference/model.py" ] && [ -f "$CKPT/model.safetensors.index.json" ] || die "$CKPT lacks inference/ or the index"
  [ -f "$REF/w2_convert.py" ] && [ -f "$REF/dspark_holdout_eval.py" ] || die "$SRC is not the D1 tree"
  (cd "$DATA" && sha256sum -c --quiet SHA256SUMS) || die "$DATA does not match its SHA256SUMS"
  local free; free=$(df -B1 --output=avail "$(dirname "$OUT")" | tail -1)
  [ "$free" -gt $((40 * 1024 ** 3)) ] || die "needs 40 GB free next to $OUT"
  mkdir -p "$OUT/home"
  # The pure-torch kernel stand-in, extracted from the test asset without importing the tests.
  python3 - "$REF/test_reference.py" "$OUT/kernel_stub.py" <<'PY'
import ast, sys
tree = ast.parse(open(sys.argv[1]).read())
stub = next(n.value.value for n in tree.body if isinstance(n, ast.Assign) and
            any(getattr(t, "id", None) == "STUB_KERNEL" for t in n.targets))
open(sys.argv[2], "w").write(stub)
PY
  gpu -c "import torch, json; print(json.dumps({'torch': torch.__version__, 'cuda': torch.version.cuda,
    'capability': torch.cuda.get_device_capability(), 'bf16_mm_ok': bool((torch.ones(64, 64, device='cuda',
    dtype=torch.bfloat16) @ torch.ones(64, 64, device='cuda', dtype=torch.bfloat16)).float().mean() == 64)}))" \
    | tee "$OUT/preflight.json"
  say "preflight ok"
}

convert() {
  done_or "$OUT/w2/summary.json" && return 0
  if [ -e "$OUT/w2" ]; then  # an interrupted convert: set it aside (never deleted here), start clean
    local aside; aside="$OUT/w2.failed-$(date +%Y%m%d%H%M%S)"; mv "$OUT/w2" "$aside"; say "moved a partial convert to $aside"
  fi
  local reqs=()
  if [ -d "$REQ" ]; then for f in "$REQ"/requests_*.jsonl; do reqs+=(--requests "$f"); done; fi
  # Send order = the trace's order (MANIFEST.txt). One trailing partial request (train-0209 has no
  # usage; the serve stopped mid-request) may leave one unpaired sequence at the end.
  cpu w2_convert.py plan "$DATA/main_hidden-rank0.bin" --allow-trailing 1 \
    --group "holdout=$DATA/rec_holdout.jsonl:greedy" --group "holdout_sampled=$DATA/rec_holdout_sampled.jsonl" \
    --group "train=$DATA/rec_train_first20.jsonl" --group "train=$DATA/rec_train_rest.jsonl" \
    --group "train=$DATA/rec_train_tail.jsonl" > "$OUT/plan.jsonl" || die "pairing failed: see $OUT/plan.jsonl"
  tail -1 "$OUT/plan.jsonl" >&2
  cpu w2_convert.py convert "$DATA/main_hidden-rank0.bin" --out "$OUT/w2" --allow-trailing 1 \
    --sums "$DATA/SHA256SUMS" --holdout-group holdout --holdout-group holdout_sampled "${reqs[@]}" \
    --max-failed "$MAX_FAILED" --max-drop "$MAX_DROP" \
    --group "holdout=$DATA/rec_holdout.jsonl:greedy" --group "holdout_sampled=$DATA/rec_holdout_sampled.jsonl" \
    --group "train=$DATA/rec_train_first20.jsonl" --group "train=$DATA/rec_train_rest.jsonl" \
    --group "train=$DATA/rec_train_tail.jsonl" > "$OUT/convert.log"
  tail -1 "$OUT/convert.log" >&2
}

train_steps() {  # EPOCHS x the anchors of the traces the hold-out guard kept (train.txt) / BATCH
  python3 -c "import json,sys; kept=set(open(sys.argv[2]).read().split())
r=[x for x in json.load(open(sys.argv[1]))['results'] if x.get('output') in kept]
assert len(r) == len(kept), 'train.txt lists traces convert.json lacks'
print(max(1, int(${EPOCHS} * sum(x['positions'] - x['prefill'] for x in r) / ${BATCH})))" \
    "$OUT/w2/convert.json" "$OUT/w2/train.txt"
}

smoke() {  # the whole chain on a few steps: catches a crash before the long run, not after it
  done_or "$OUT/smoke/compare.json" && return 0
  mkdir -p "$OUT/smoke"
  local one; one=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['traces'][0]['path'])" "$OUT/w2/holdout.json")
  gpu dspark_train.py check $(common) --trace "$one" --limit 64 > "$OUT/smoke/check.json"
  cat "$OUT/smoke/check.json" >&2
  gpu dspark_train.py train $(common) --traces $(cat "$OUT/w2/train.txt") --holdout "$OUT/w2/holdout.json" \
    --output "$OUT/smoke/train.pt" --steps 3 --batch "$BATCH" --lr "$LR" --log-every 1
  gpu dspark_train.py refit $(common) --traces $(cat "$OUT/w2/train.txt") --holdout "$OUT/w2/holdout.json" \
    --weights "$OUT/smoke/train.pt" --output "$OUT/smoke/refit.pt" --steps 2 --batch "$BATCH" --lr "$REFIT_LR"
  gpu dspark_holdout_eval.py record $(common) --holdout "$OUT/w2/holdout.json" --limit 8 \
    --output "$OUT/smoke/base.json"
  gpu dspark_holdout_eval.py record $(common) --holdout "$OUT/w2/holdout.json" --limit 8 \
    --weights "$OUT/smoke/refit.pt" --output "$OUT/smoke/cand.json"
  cpu dspark_ft_export.py patch --overrides "$OUT/smoke/refit.pt" --checkpoint "$CKPT" \
    --output "$OUT/smoke/ft-patch.safetensors" || say "smoke: the 5-step candidate changed no bytes (ok for a smoke)"
  cpu dspark_holdout_eval.py compare "$OUT/smoke/base.json" "$OUT/smoke/cand.json" \
    --output "$OUT/smoke/compare.json" --min-gain "$MIN_GAIN" || true
  say "smoke ok"
}

base() {  # the current production drafter (H8: checkpoint drafter + FP8 head) on the hold-out
  done_or "$OUT/eval/base.json" && return 0
  mkdir -p "$OUT/eval"
  gpu dspark_holdout_eval.py record $(common) --holdout "$OUT/w2/holdout.json" --batch "$EVAL_BATCH" \
    --output "$OUT/eval/base.json.part" > "$OUT/eval/base.log"
  mv "$OUT/eval/base.json.part" "$OUT/eval/base.json"
}

train() {
  done_or "$OUT/train/train.pt" && return 0
  mkdir -p "$OUT/train"
  local steps; steps=$(train_steps)
  say "train: up to $steps steps, $TRAIN_SECONDS s"
  gpu dspark_train.py train $(common) --traces $(cat "$OUT/w2/train.txt") --holdout "$OUT/w2/holdout.json" \
    --output "$OUT/train/train.pt.part" --steps "$steps" --max-seconds "$TRAIN_SECONDS" --batch "$BATCH" \
    --lr "$LR" --self-feed "$SELF_FEED" --seed "$SEED" --log-every 20 --log-jsonl "$OUT/train/steps.jsonl" \
    > "$OUT/train/train.log"
  mv "$OUT/train/train.pt.part.json" "$OUT/train/train.pt.json"
  mv "$OUT/train/train.pt.part" "$OUT/train/train.pt"
}

refit() {
  done_or "$OUT/train/refit.pt" && return 0
  gpu dspark_train.py refit $(common) --traces $(cat "$OUT/w2/train.txt") --holdout "$OUT/w2/holdout.json" \
    --weights "$OUT/train/train.pt" --output "$OUT/train/refit.pt.part" --steps "$REFIT_STEPS" \
    --max-seconds "$REFIT_SECONDS" --batch "$BATCH" --lr "$REFIT_LR" --seed "$SEED" --log-every 20 \
    --log-jsonl "$OUT/train/refit-steps.jsonl" > "$OUT/train/refit.log"
  mv "$OUT/train/refit.pt.part.json" "$OUT/train/refit.pt.json"
  mv "$OUT/train/refit.pt.part" "$OUT/train/refit.pt"
}

cand() {
  done_or "$OUT/eval/candidate.json" && return 0
  gpu dspark_holdout_eval.py record $(common) --holdout "$OUT/w2/holdout.json" --batch "$EVAL_BATCH" \
    --weights "$OUT/train/refit.pt" --output "$OUT/eval/candidate.json.part" > "$OUT/eval/candidate.log"
  mv "$OUT/eval/candidate.json.part" "$OUT/eval/candidate.json"
}

compare() {
  local rc=0
  cpu dspark_holdout_eval.py compare "$OUT/eval/base.json" "$OUT/eval/candidate.json" \
    --output "$OUT/eval/decision.json" --min-gain "$MIN_GAIN" || rc=$?
  case $rc in 0) say "DECISION: ship (package with the commands in the plan)";;
              10) say "DECISION: do not ship";;
              *) die "compare failed ($rc)";; esac
}

export_patch() {  # always: the candidate as checkpoint-format tensors (cheap; shipping is a separate window)
  done_or "$OUT/export/ft-patch.safetensors" && return 0
  mkdir -p "$OUT/export"
  cpu dspark_ft_export.py patch --overrides "$OUT/train/refit.pt" --checkpoint "$CKPT" \
    --output "$OUT/export/ft-patch.safetensors"
  (cd "$OUT" && find w2 train eval export -maxdepth 1 -type f ! -name '*.part' -print0 | sort -z |
     xargs -0 sha256sum > "$OUT/RESULTS.sha256")
}

cmd=${1:?fetch|all|preflight|convert|smoke|base|train|refit|cand|compare|export}
case $cmd in
  fetch) fetch ;;
  all) preflight; convert; smoke; base; train; refit; cand; compare; export_patch ;;
  preflight|convert|smoke|base|train|refit|cand|compare) preflight >/dev/null; "$cmd" ;;
  export) preflight >/dev/null; export_patch ;;
  *) die "unknown stage $cmd" ;;
esac
