#!/bin/bash
# D4 H8 (the drafter's FP8 head quarter), spark-bc70 part
# (docs/plans/deepseek-v41-d4-drafter-numerics-and-finetune.md). CPU + disk only, ~10 GB read per
# rank: run it in a window (service down on bc70).
#
#   h8_bc70.sh dspark RANK...   per rank: build_package.py --phase tp4-dspark --dspark-head-numerics fp8
#                               into $PKG/rank$r/model/dspark, checked against the live M12 package
#                               (every M12 view byte for byte, the BF16 head quarter included: the
#                               target's shared head reads it; the Expert index is the same file; the
#                               FP8 values + UE8M0 scales views appended), then HEAD_NUMERICS=fp8
#                               m9a_dspark_adopt_bc70.sh (compiles the H8 Plan; ceiling = its derived
#                               reserve, M12 + the FP8 copy) and
#                               the per-rank ship tar $SHIP/rank$r-dspark-h8.tar (+ .sha256, manifest).
#   h8_bc70.sh src              $SHIP/h8-src.tgz: the Python + scripts the hosts run (bind).
#
# The target stages are NOT re-bound: the H8 drafter is ~166 MB LARGER than M12 (the FP8 copy next
# to the BF16 quarter) and binds with its own derived ceiling; the TP4 profile's pinned drafter
# reserve term (M12) understates it by that much, and the Rule H floor (16 GiB MemAvailable after
# activation, enforced) is the guard. Bank bytes are unchanged (44,686,450). Never touches
# /home/null/tp4-dspark*, /home/null/tp4-deploy, /home/null/mirage-tp4 or the service.
#
# D1 fine-tuned drafter (docs/plans/2026-10-27-d1-drafter-finetune.md): FT_PATCH=<ft-patch.json>
# SOURCE=<patched source dir> RECEIPT=<that dir>/shards.json WORK=/home/null/tp4-agents/d1/ft: the
# same build, with the view check replaced by dspark_ft_export.py check-package (same views and
# sizes as OLD_PKG; only views cut from a patched tensor change bytes).
set -euo pipefail

SRC=${SRC:-/home/null/tp4-agents/d1/src}
IMAGE=${IMAGE:-sha256:c5cfdf9f11e46ee840f309e0642c8726e045edf77671bea3d6f7c25c012b34fe}
WORK=${WORK:-/home/null/tp4-agents/d1/h8}
PKG=${PKG:-$WORK/dspark}                              # new: rank$r/model/dspark (+ rank$r/dspark from adopt)
OLD_PKG=${OLD_PKG:-/home/null/tp4-dspark-m12}         # the live M12 packages (read only)
SHIP=${SHIP:-$WORK/ship}
SOURCE=${SOURCE:-/home/null/models/DeepSeek-V4.1-Flash-1017}
MANIFEST=${MANIFEST:-/home/null/dsv41-sglang/official-1017-manifest.json}
RECEIPT=${RECEIPT:-/home/null/tp4-pkg/shards.json}
BP=runtime/experiments/deepseek_v41/full_target_build/build_package.py

say() { echo "[h8-bc70] $*" >&2; }
die() { say "ERROR: $*"; exit 1; }
PYENV=${PYENV:-/home/null/pyenv-cpu/bin/python3}       # numpy fallback when the build image has none
PY_MODE=image
py() {
  if [ "$PY_MODE" = image ]; then
    docker run --rm --user "$(id -u):$(id -g)" --network none --memory=12g --cpus=4 -e PYTHONPATH=/src/src:/src \
      -e LANG=C -v "$SRC:/src:ro" -v /home/null:/home/null -w /src --entrypoint python3 "$IMAGE" "$@"
  else
    (cd "$SRC" && PYTHONPATH="$SRC/src:$SRC" LANG=C nice -n 5 "$PYENV" "$@")
  fi
}

sanity() {
  [ "$(hostname -s)" = spark-bc70 ] || [ "${HOST_OK:-0}" = 1 ] || die "runs on spark-bc70 (HOST_OK=1 to override)"
  if docker ps --format '{{.Names}}' | grep -q mirage-tp4; then die "a rank container is up: run in a window"; fi
  grep -q "dspark-head-numerics" "$SRC/$BP" || die "$SRC lacks the H8 build flag"
  grep -q "dspark_lm_head.tp4_local_fp8.v1" "$SRC/src/mirage/adapters/deepseek_v41_dspark_plan.py" || die "$SRC lacks the H8 Plan"
  if [ -n "${FT_PATCH:-}" ]; then  # D1: a fine-tuned drafter from a patched source (dspark_ft_export.py)
    [ -f "$FT_PATCH" ] && [ -f "$SOURCE/ft-source.json" ] && [ "$RECEIPT" = "$SOURCE/shards.json" ] ||
      die "FT_PATCH needs SOURCE=<dspark_ft_export.py source dir> and RECEIPT=\$SOURCE/shards.json"
    [ -f "$SRC/runtime/experiments/deepseek_v41/official_reference/dspark_ft_export.py" ] || die "$SRC lacks dspark_ft_export.py"
  fi
  docker image inspect "$IMAGE" >/dev/null 2>&1 || die "build image $IMAGE missing"
  if ! py -c "import numpy" 2>/dev/null; then
    "$PYENV" -c "import numpy" || die "neither the build image nor $PYENV has numpy (the FP8 head quantizer)"
    PY_MODE=pyenv; say "the build image lacks numpy: the tp4-dspark phase runs in $PYENV"
  fi
  case $WORK/ in /home/null/tp4-dspark*|/home/null/tp4-deploy/*|/home/null/mirage-tp4/*) die "WORK must not be a live tree" ;; esac
  mkdir -p "$SHIP"
}

dspark_rank() {
  local r=$1 stage=$PKG/rank$r old=$OLD_PKG/rank$r/model/dspark
  [ -f "$old/plan-stub.json" ] || die "rank $r: the live M12 package is missing: $old"
  [ ! -e "$stage/dspark/binding.json" ] || die "rank $r: $stage/dspark is bound (bc70 never binds here; remove $stage to redo)"
  mkdir -p "$stage"
  say "rank $r: tp4-dspark --dspark-head-numerics fp8 -> $stage/model/dspark"
  py $BP --phase tp4-dspark --rank "$r" --source "$SOURCE" --output "$stage" --shard-receipt "$RECEIPT" \
     --manifest "$MANIFEST" --workers 4 --dspark-head-numerics fp8 2>&1 | tail -1 | cut -c1-400 >&2
  local new=$stage/model/dspark
  cmp -s "$old/experts/rank$r/index.json" "$new/experts/rank$r/index.json" || die "rank $r: the Expert index differs from the live M12 one"
  if [ -n "${FT_PATCH:-}" ]; then
    # D1 fine-tuned drafter (SOURCE = dspark_ft_export.py's patched source): the views and sizes of
    # $OLD_PKG (M12 + the FP8 head, or H8); bytes differ only where the source tensor is patched.
    python3 "$SRC/runtime/experiments/deepseek_v41/official_reference/dspark_ft_export.py" check-package \
      --old "$old/resident/index.json" --new "$new/resident/index.json" --patch "$FT_PATCH" >&2 ||
      die "rank $r: the FT resident pack is not the current pack with only the patched views changed"
  else
  python3 - "$old/resident/index.json" "$new/resident/index.json" "$r" <<'PY' || die "rank $r: the resident pack is not the M12 pack with the FP8 head"
import json, sys
old, new, r = json.load(open(sys.argv[1])), json.load(open(sys.argv[2])), int(sys.argv[3])
keys = ("view_id", "offset", "length", "dtype", "shape", "sha256")
o, n = [{k: v[k] for k in keys} for v in old["views"]], [{k: v[k] for k in keys} for v in new["views"]]
assert n[:-2] == o, "the M12 views moved (the BF16 head quarter included: the target head reads it)"
assert (o[-1]["view_id"], o[-1]["dtype"]) == (f"resident.head.weight.rank{r}", "bf16"), o[-1]
values, scales = new["views"][-2:]
assert (values["view_id"], values["dtype"], values["shape"], values["length"]) == (
    f"resident.head.fp8.rank{r}", "fp8_e4m3", [32320, 5120], 165_478_400), values
assert (scales["view_id"], scales["dtype"], scales["shape"], scales["length"]) == (
    f"resident.head.scale.rank{r}", "uint8", [1010, 160], 161_600), scales
assert values["offset"] == old["pack_bytes"], "the FP8 views follow the M12 pack"
src = old["views"][-1]["sources"][0]
assert all(v["sources"][0]["sha256"] == src["sha256"] for v in (values, scales)), "head source differs from M12's"
print(f"rank {r}: BF16 head {o[-1]['length']} B kept + FP8 {values['length'] + scales['length']} B; "
      f"pack {old['pack_bytes']} -> {new['pack_bytes']}; values {values['sha256'][:16]}… scales {scales['sha256'][:16]}…",
      file=sys.stderr)
PY
  fi
  say "rank $r: adopt (compile the H8 Plan) + reserve terms"
  SRC=$SRC PKG=$PKG SHIP=$SHIP IMAGE=$IMAGE SOURCE=$SOURCE MANIFEST=$MANIFEST HEAD_NUMERICS=fp8 \
    bash "$SRC/runtime/experiments/deepseek_v41/tp4/m9a_dspark_adopt_bc70.sh" "$r"
  local tar=$SHIP/rank$r-dspark-h8.tar
  rm -f "$tar" "$tar.sha256"
  (cd "$PKG" && find "rank$r/model/dspark" -type f | sort | xargs sha256sum) > "$SHIP/rank$r-dspark-h8.manifest"
  (cd "$SHIP" && sha256sum "rank$r-dspark-plan.tgz") >> "$SHIP/rank$r-dspark-h8.manifest"
  tar cf "$tar" -C "$PKG" "rank$r/model/dspark" -C "$SHIP" "rank$r-dspark-plan.tgz" "rank$r-dspark-plan.tgz.sha256" \
      "rank$r-dspark-h8.manifest"
  (cd "$SHIP" && sha256sum "$(basename "$tar")") > "$tar.sha256"
  say "rank $r: $tar $(stat -c %s "$tar") B $(cut -c1-16 "$tar.sha256")…"
}

src_archive() {
  tar czf "$SHIP/h8-src.tgz" -C "$SRC" src/mirage runtime/experiments/deepseek_v41/full_target_build \
      runtime/experiments/deepseek_v41/layer0_ffn runtime/experiments/deepseek_v41/tp4
  (cd "$SHIP" && sha256sum h8-src.tgz) > "$SHIP/h8-src.tgz.sha256"
  say "$SHIP/h8-src.tgz $(cut -c1-16 "$SHIP/h8-src.tgz.sha256")…"
}

cmd=${1:-}; shift || true
sanity
case $cmd in
  dspark) [ $# -ge 1 ] || die "usage: h8_bc70.sh dspark RANK..."; for r in "$@"; do dspark_rank "$r"; done ;;
  src) src_archive ;;
  *) die "usage: h8_bc70.sh dspark RANK... | src" ;;
esac
