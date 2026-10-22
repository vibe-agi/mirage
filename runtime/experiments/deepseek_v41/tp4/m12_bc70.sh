#!/bin/bash
# M12 (the drafter's own BF16 head quarter), spark-bc70 part
# (docs/plans/deepseek-v41-dspark-m12-bf16-head.md). CPU + disk only; the service may run.
#
#   m12_bc70.sh dspark RANK...   per rank: build_package.py --phase tp4-dspark (the M2 package
#                                + the BF16 head view) into $PKG/rank$r/model/dspark, checked
#                                against the live M2 package (the pre-M12 views are the new pack's
#                                prefix byte for byte, the Expert index is the same file), then
#                                m9a_dspark_adopt_bc70.sh (compiles the M12 Plan; asserts its derived
#                                reserve == TP4_DSPARK_RESERVE_BYTES of $SRC) and the per-rank ship
#                                tar $SHIP/rank$r-dspark-m12.tar (+ .sha256).
#   m12_bc70.sh stages           the four target-stage document views re-derived with the M12 reserve
#                                (no Plan change) from $TARGET_STAGES_OLD into $WORK/target-stages
#                                (tp4-profile.json + activation.json = the bytes tp4-bind writes) and
#                                $SHIP/m12-digests.txt (what every host's re-bind must reproduce).
#   m12_bc70.sh src              $SHIP/m12-src.tgz: the Python + scripts the hosts run.
#   m12_bc70.sh target SERVE     the group target from $WORK/target-stages and SERVE -> $TARGET_OUT
#                                (refuses to overwrite).
#
# Never touches /home/null/tp4-dspark, /home/null/tp4-deploy, /home/null/mirage-tp4 or the service.
set -euo pipefail

SRC=${SRC:-/home/null/tp4-agents/m12/src}
IMAGE=${IMAGE:-sha256:c5cfdf9f11e46ee840f309e0642c8726e045edf77671bea3d6f7c25c012b34fe}
WORK=${WORK:-/home/null/tp4-agents/m12}
PKG=${PKG:-$WORK/dspark}                              # new: rank$r/model/dspark (+ rank$r/dspark from adopt)
OLD_PKG=${OLD_PKG:-/home/null/tp4-dspark}             # the live M2/M9a packages (read only)
SHIP=${SHIP:-$WORK/ship}
SOURCE=${SOURCE:-/home/null/models/DeepSeek-V4.1-Flash-1017}
MANIFEST=${MANIFEST:-/home/null/dsv41-sglang/official-1017-manifest.json}
RECEIPT=${RECEIPT:-/home/null/tp4-pkg/shards.json}
TARGET_STAGES_OLD=${TARGET_STAGES_OLD:-/home/null/tp4-pkg/m5/target-stages}   # the live M5 target views
TARGET_OUT=${TARGET_OUT:-/home/null/tp4-release/target-m12.json}
BP=runtime/experiments/deepseek_v41/full_target_build/build_package.py
TT=runtime/experiments/deepseek_v41/tp4/tp4_target.py

say() { echo "[m12-bc70] $*" >&2; }
die() { say "ERROR: $*"; exit 1; }
sha() { sha256sum "$1" | cut -d' ' -f1; }
py() { docker run --rm --user "$(id -u):$(id -g)" --network none --memory=6g --cpus=4 -e PYTHONPATH=/src/src:/src \
         -e LANG=C -v "$SRC:/src:ro" -v /home/null:/home/null -w /src --entrypoint python3 "$IMAGE" "$@"; }
pyi() { docker run --rm -i --user "$(id -u):$(id -g)" --network none --memory=6g --cpus=4 -e PYTHONPATH=/src/src:/src \
          -e LANG=C -v "$SRC:/src:ro" -v /home/null:/home/null -w /src --entrypoint python3 "$IMAGE" "$@"; }

sanity() {
  [ "$(hostname -s)" = spark-bc70 ] || [ "${HOST_OK:-0}" = 1 ] || die "runs on spark-bc70 (HOST_OK=1 to override)"
  grep -q "TP4_DSPARK_RESERVE_BYTES = 2_649_623_144" "$SRC/src/mirage/adapters/deepseek_v41_tp_profile.py" ||
    die "$SRC is not the M12 tree (reserve pin)"
  grep -q "dspark_lm_head.tp4_local_bf16.v1" "$SRC/src/mirage/adapters/deepseek_v41_dspark_plan.py" || die "$SRC lacks the M12 Plan"
  docker image inspect "$IMAGE" >/dev/null 2>&1 || die "build image $IMAGE missing"
  case $WORK/ in /home/null/tp4-dspark/*|/home/null/tp4-deploy/*|/home/null/mirage-tp4/*) die "WORK must not be a live tree" ;; esac
  mkdir -p "$SHIP"
}

dspark_rank() {
  local r=$1 stage=$PKG/rank$r old=$OLD_PKG/rank$r/model/dspark
  [ -f "$old/plan-stub.json" ] || die "rank $r: the live M2 package is missing: $old"
  [ ! -e "$stage/dspark/binding.json" ] || die "rank $r: $stage/dspark is bound (bc70 never binds here; remove $stage to redo)"
  mkdir -p "$stage"
  say "rank $r: tp4-dspark -> $stage/model/dspark (reads the mtp shards + the head's shard)"
  py $BP --phase tp4-dspark --rank "$r" --source "$SOURCE" --output "$stage" --shard-receipt "$RECEIPT" \
     --manifest "$MANIFEST" --workers 4 2>&1 | tail -1 | cut -c1-400 >&2
  local new=$stage/model/dspark
  # The M2 package is the prefix of the M12 one: same Expert index file, same pre-M12 views
  # (offsets, digests), one appended BF16 head view.
  cmp -s "$old/experts/rank$r/index.json" "$new/experts/rank$r/index.json" || die "rank $r: the Expert index differs from the live M2 one"
  python3 - "$old/resident/index.json" "$new/resident/index.json" "$r" <<'PY' || die "rank $r: the resident pack is not the M2 pack + the head view"
import json, sys
old, new, r = json.load(open(sys.argv[1])), json.load(open(sys.argv[2])), int(sys.argv[3])
keys = ("view_id", "offset", "length", "dtype", "shape", "sha256")
o, n = [{k: v[k] for k in keys} for v in old["views"]], [{k: v[k] for k in keys} for v in new["views"]]
assert n[:-1] == o, "pre-M12 views moved"
head = new["views"][-1]
assert (head["view_id"], head["dtype"], head["shape"], head["length"]) == (
    f"resident.head.weight.rank{r}", "bf16", [32320, 5120], 330_956_800), head
assert head["sources"][0]["name"] == "head.weight" and head["offset"] == old["pack_bytes"], head
assert new["pack_bytes"] == old["pack_bytes"] + 330_956_800
print(f"rank {r}: pack {old['pack_bytes']} + head {head['length']} = {new['pack_bytes']}; head sha256 {head['sha256'][:16]}…",
      file=sys.stderr)
PY
  say "rank $r: adopt (compile the M12 Plan) + reserve terms"
  SRC=$SRC PKG=$PKG SHIP=$SHIP IMAGE=$IMAGE SOURCE=$SOURCE MANIFEST=$MANIFEST \
    bash "$SRC/runtime/experiments/deepseek_v41/tp4/m9a_dspark_adopt_bc70.sh" "$r"
  # The ship tar: the package (plan-stub, resident/, experts/, byte-audit) + the plan bundle; a manifest
  # of every file's sha256 inside (the host verifies before anything is bound).
  local tar=$SHIP/rank$r-dspark-m12.tar
  rm -f "$tar" "$tar.sha256"
  (cd "$PKG" && find "rank$r/model/dspark" -type f | sort | xargs sha256sum) > "$SHIP/rank$r-dspark-m12.manifest"
  (cd "$SHIP" && sha256sum "rank$r-dspark-plan.tgz") >> "$SHIP/rank$r-dspark-m12.manifest"
  tar cf "$tar" -C "$PKG" "rank$r/model/dspark" -C "$SHIP" "rank$r-dspark-plan.tgz" "rank$r-dspark-plan.tgz.sha256" \
      "rank$r-dspark-m12.manifest"
  (cd "$SHIP" && sha256sum "$(basename "$tar")") > "$tar.sha256"
  say "rank $r: $tar $(stat -c %s "$tar") B $(cut -c1-16 "$tar.sha256")…"
}

stages() {
  local -a lines=()
  for r in 0 1 2 3; do
    local old=$TARGET_STAGES_OLD/rank$r view=$WORK/target-stages/rank$r
    [ -f "$old/tp4-profile.json" ] && [ -f "$old/activation.json" ] || die "rank $r: $old is not a target-stage view"
    [ "$(sha "$old/activation.json")" = "$(python3 -c 'import json,sys,hashlib;p=json.load(open(sys.argv[1]));print(hashlib.sha256((json.dumps(p["activation"],sort_keys=True,indent=2,allow_nan=False)+"\n").encode()).hexdigest())' "$old/tp4-profile.json")" ] ||
      die "rank $r: $old/activation.json is not its profile's activation"
    rm -rf "$view"; mkdir -p "$view/model/experts/rank$r"
    cp -p "$old/control.json" "$view/"
    cp -p "$old/model/plan.json" "$old/model/model.index.json" "$view/model/"
    cp -p "$old/model/experts/rank$r/index.json" "$view/model/experts/rank$r/"
    # Re-derive with the M12 reserve from the recorded inputs; profile_delta refuses anything but M5 -> M12.
    pyi - "$old/tp4-profile.json" "$view" <<'PY' >&2
import copy, json, sys
from pathlib import Path
from runtime.experiments.deepseek_v41.tp4 import rederive_profile as rp
from mirage.adapters.deepseek_v41_tp_profile import (TP4_DSPARK_RESERVE_BYTES, TP4_DSPARK_RESERVE_BYTES_M5,
                                                     derive_tp4_rank_profile, validate_tp4_rank_profile)
old = json.load(open(sys.argv[1])); view = Path(sys.argv[2])
assert old["derivation_inputs"]["dspark_reserve_bytes"] == TP4_DSPARK_RESERVE_BYTES_M5, "not an M5 profile"
new = derive_tp4_rank_profile(tp_rank=old["tp_rank"], **{**old["derivation_inputs"],
                                                          "dspark_reserve_bytes": TP4_DSPARK_RESERVE_BYTES})
validate_tp4_rank_profile(copy.deepcopy(new))
delta = rp.profile_delta(old, new)
assert delta["plan"] == {"changed": False}, delta["plan"]
(view / "tp4-profile.json").write_bytes(rp.encoded(new))
(view / "activation.json").write_bytes(rp.encoded(new["activation"]))   # tp4-bind's put(encoded(...))
print(json.dumps({"rank": old["tp_rank"], "dspark_reserve_bytes": delta["dspark_reserve_bytes"],
                  "headroom_delta_bytes": delta["headroom_delta_bytes"], "rule_h": delta["rule_h"],
                  "changed_paths": [p for p in delta["changed_paths"] if not p.startswith(("rule_h.", "totals."))]}))
PY
    lines+=("rank$r activation $(sha "$view/activation.json") model.index $(sha "$view/model/model.index.json") profile $(python3 -c 'import json,sys;print(json.load(open(sys.argv[1]))["profile_sha256"])' "$view/tp4-profile.json")")
  done
  printf '%s\n' "${lines[@]}" > "$SHIP/m12-digests.txt"
  cat "$SHIP/m12-digests.txt" >&2
}

src_archive() {
  # Exactly what the hosts run: tp4-dspark-adopt/-bind, tp4-bind, rederive_profile.py, the m9a/m12 scripts.
  tar czf "$SHIP/m12-src.tgz" -C "$SRC" src/mirage runtime/experiments/deepseek_v41/full_target_build \
      runtime/experiments/deepseek_v41/layer0_ffn runtime/experiments/deepseek_v41/tp4
  (cd "$SHIP" && sha256sum m12-src.tgz) > "$SHIP/m12-src.tgz.sha256"
  say "$SHIP/m12-src.tgz $(stat -c %s "$SHIP/m12-src.tgz") B"
}

target() {
  local serve=$1 stages_args=()
  [ -f "$serve" ] || die "serve binary $serve missing"
  [ ! -e "$TARGET_OUT" ] || die "$TARGET_OUT exists (targets are immutable)"
  for r in 0 1 2 3; do
    [ -f "$WORK/target-stages/rank$r/activation.json" ] || die "run 'stages' first"
    stages_args+=(--stage "$WORK/target-stages/rank$r")
  done
  mkdir -p "$(dirname "$TARGET_OUT")"
  (cd "$SRC" && PYTHONPATH=src:. python3 $TT "${stages_args[@]}" --serve "$serve" --output "$TARGET_OUT")
  say "target $TARGET_OUT $(sha "$TARGET_OUT")"
}

[ $# -ge 1 ] || { echo "usage: m12_bc70.sh dspark RANK... | stages | src | target SERVE" >&2; exit 2; }
sanity
case $1 in
  dspark) shift; [ $# -ge 1 ] || die "dspark needs ranks"
          for r in "$@"; do case $r in 0|1|2|3) dspark_rank "$r" ;; *) die "rank must be 0..3: $r" ;; esac; done ;;
  stages) stages ;;
  src) src_archive ;;
  target) [ $# -eq 2 ] || die "usage: m12_bc70.sh target SERVE"; target "$2" ;;
  *) die "unknown command $1" ;;
esac
say "done: $1"
