#!/bin/bash
# M9a drafter adoption, spark-bc70 part (docs/plans/deepseek-v41-dspark-m9a-drafter-exec.md §3).
#
#   m9a_dspark_adopt_bc70.sh RANK...
#
# For every rank: `build_package.py --phase tp4-dspark-adopt` against the official 1017 source
# (compiles M3a's rank Plan, writes $PKG/rank$r/dspark/model/ beside M2's model/dspark), then the
# M5 reserve terms of that Plan (`deepseek_v41_dspark_reserve_bytes`) into $PKG/rank$r/dspark/
# m9a-terms.json, and the ship bundle $SHIP/rank$r-dspark-plan.tgz (+ .sha256) holding plan.json,
# adoption.json and m9a-terms.json for the rank's host (m9a_dspark_bind_host.sh adopts with
# --plan, no source needed there, and binds). Rank 2's adoption here IS bc70's serving adoption:
# bind it with m9a_dspark_bind_host.sh 2 as on the other hosts.
#
# Runs as null on spark-bc70 with the M9a tree at $SRC; everything executes in the build container
# (python3, PYTHONPATH=/src/src:/src). CPU + disk only (safetensors headers; the mtp shards for the
# RoPE table are not read: the Plan compiler takes the config and the inventory). Never touches
# /home/null/tp4-deploy or the service. Fails closed on the first error.
set -euo pipefail

SRC=${SRC:-/home/null/tp4-agents/m9a/src}
IMAGE=${IMAGE:-sha256:c5cfdf9f11e46ee840f309e0642c8726e045edf77671bea3d6f7c25c012b34fe}
PKG=${PKG:-/home/null/tp4-dspark}                      # M2's rank0..3 packages (all four on bc70)
SOURCE=${SOURCE:-/home/null/models/DeepSeek-V4.1-Flash-1017}
MANIFEST=${MANIFEST:-/home/null/dsv41-sglang/official-1017-manifest.json}
SHIP=${SHIP:-$PKG/ship}
RESIDENT_STATES=${RESIDENT_STATES:-3}                  # M5: three resident banks
HEAD_NUMERICS=${HEAD_NUMERICS:-bf16}                   # D4: fp8 = the FP8 head quarter (H8)
BP=runtime/experiments/deepseek_v41/full_target_build/build_package.py

say() { echo "[m9a-bc70] $*" >&2; }
die() { say "ERROR: $*"; exit 1; }
sha() { sha256sum "$1" | cut -d' ' -f1; }
py() { docker run --rm --user "$(id -u):$(id -g)" --network none -e PYTHONPATH=/src/src:/src -e LANG=C \
         -v "$SRC:/src:ro" -v /home/null:/home/null -w /src --entrypoint python3 "$IMAGE" "$@"; }
pyi() { docker run --rm -i --user "$(id -u):$(id -g)" --network none -e PYTHONPATH=/src/src:/src -e LANG=C \
         -v "$SRC:/src:ro" -v /home/null:/home/null -w /src --entrypoint python3 "$IMAGE" "$@"; }

[ $# -ge 1 ] || die "usage: m9a_dspark_adopt_bc70.sh RANK..."
[ "$(hostname -s)" = spark-bc70 ] || [ "${HOST_OK:-0}" = 1 ] || die "runs on spark-bc70 (HOST_OK=1 to override)"
[ -f "$SRC/$BP" ] && grep -q -- "--plan" "$SRC/$BP" || die "$SRC is not the M9a tree (build_package.py lacks --plan)"
[ -f "$SOURCE/config.json" ] || die "official source missing: $SOURCE"
[ -f "$MANIFEST" ] || die "manifest missing: $MANIFEST"
docker image inspect "$IMAGE" >/dev/null 2>&1 || die "build image $IMAGE missing"
mkdir -p "$SHIP"

for r in "$@"; do
  case $r in 0|1|2|3) ;; *) die "rank must be 0..3" ;; esac
  stage=$PKG/rank$r
  [ -f "$stage/model/dspark/plan-stub.json" ] || die "M2 package missing: $stage/model/dspark"
  say "rank $r: tp4-dspark-adopt (compile the Plan against $SOURCE)"
  mkdir -p "$stage/dspark"
  py $BP --phase tp4-dspark-adopt --rank "$r" --output "$stage" --source "$SOURCE" --manifest "$MANIFEST" \
     --dspark-head-numerics "$HEAD_NUMERICS" | tee "$stage/dspark/adopt-bc70.log" >&2
  [ -f "$stage/dspark/model/plan.json" ] && [ -f "$stage/dspark/adoption.json" ] || die "adoption wrote no plan.json"
  say "rank $r: M5 reserve terms of this Plan at $RESIDENT_STATES states"
  pyi - "$stage" "$r" "$SOURCE" "$RESIDENT_STATES" "$HEAD_NUMERICS" <<'PY' > "$stage/dspark/m9a-terms.json"
import dataclasses, hashlib, json, sys
from pathlib import Path
from mirage.adapters import deepseek_v41_dspark as d
from mirage.adapters.deepseek_v41_dspark_plan import deepseek_v41_dspark_reserve_bytes
from mirage.adapters.deepseek_v41_tp_profile import TP4_DSPARK_RESERVE_BYTES
stage, rank, source, states = Path(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3]), int(sys.argv[4])
plan = json.loads((stage / "dspark" / "model" / "plan.json").read_bytes())
head = sys.argv[5]
inv = dataclasses.replace(d.load_inventory(source), head_numerics=head)
terms = deepseek_v41_dspark_reserve_bytes(plan, inv, rank, resident_states=states)
# BF16 (M12): the Plan derives the pinned reserve exactly. FP8 (D4 H8): the FP8 copy next to the
# BF16 quarter (the target's shared head reads that) makes the drafter larger by at most the copy;
# its ceiling is its own derived reserve (the TP4 profile's pinned term understates it by the copy;
# the serve's Rule H floor after activation is enforced).
if head == "bf16":
    assert terms["total"] == TP4_DSPARK_RESERVE_BYTES, (head, terms["total"], TP4_DSPARK_RESERVE_BYTES)
else:
    copy = 32320 * 5120 + 1010 * 160
    assert 0 < terms["total"] - TP4_DSPARK_RESERVE_BYTES <= copy + 2 * 1024**2, (head, terms["total"])
ceiling = TP4_DSPARK_RESERVE_BYTES if head == "bf16" else terms["total"]
# The drafter ModelRuntime's bank ceiling (ConversationStateConfig::max_reserved_bytes =
# MIRAGE_V41_DSPARK_BANK_BYTES): the runtime_state_bank term; the Activation's
# cuda_uma_ceiling_bytes (--ceiling): the whole M5 reserve, the loader's known-allocation
# bound (image + pool + bank + store scratch must fit it: fail closed if the drafter outgrows M5).
print(json.dumps({"tp_rank": rank, "resident_states": states, "head_numerics": head, "terms": terms,
                  "bank_bytes": terms["runtime_state_bank"], "ceiling_bytes": ceiling,
                  "plan_sha256": hashlib.sha256((stage / "dspark" / "model" / "plan.json").read_bytes()).hexdigest()},
                 indent=2, sort_keys=True))
PY
  say "rank $r: $(python3 -c 'import json,sys; t=json.load(open(sys.argv[1])); print("bank_bytes=%d ceiling_bytes=%d" % (t["bank_bytes"], t["ceiling_bytes"]))' "$stage/dspark/m9a-terms.json")"
  bundle=$SHIP/rank$r-dspark-plan.tgz
  tar czf "$bundle" -C "$stage/dspark" model/plan.json adoption.json m9a-terms.json
  sha "$bundle" > "$bundle.sha256"
  say "rank $r: bundle $bundle $(cat "$bundle.sha256" | cut -c1-16)…"
done
say "done; ship $SHIP/rank<r>-dspark-plan.tgz(.sha256) to HOSTS[r] and run m9a_dspark_bind_host.sh there"
