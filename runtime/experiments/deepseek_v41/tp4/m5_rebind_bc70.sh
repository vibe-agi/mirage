#!/bin/bash
# M5 re-bind, spark-bc70 part (docs/plans/deepseek-v41-dspark-m5-rebind.md §5b).
#
#   m5_rebind_bc70.sh RANK...            steps 3-7 for the given ranks: the new frozen TP4 Build plan,
#                                        then per rank a copy of the first build's stage
#                                        /home/null/tp4-pkg/rank$r -> $WORKROOT/rank$r, verified against the
#                                        deployed binding when $DEPLOYED/rank$r/binding.json is present,
#                                        tp4-prepare, tp4-reseal-resident, tp4-assemble (mounts.json names the
#                                        deployed hosts' payload paths), rederive_profile.py check, and the
#                                        document bundle $WORKROOT/ship/rank$r-docs.tgz (+ .sha256) to ship.
#   m5_rebind_bc70.sh target SERVE_NEW   after every host bound its stage: the group target from the four
#                                        $WORKROOT/rank$r documents (activation.json = the profile's activation,
#                                        the bytes tp4-bind writes) -> $TARGET_OUT (refuses to overwrite).
#
# Runs as null on spark-bc70 with the M5 tree at $SRC (redeploy.sh build syncs it). Everything is executed in
# the build container (python3, PYTHONPATH=/src/src:/src); nothing here touches /home/null/tp4-deploy or the
# service. Fails closed on the first error.
set -euo pipefail

SRC=${SRC:-/home/null/tp4-agents/main/src}
IMAGE=${IMAGE:-sha256:c5cfdf9f11e46ee840f309e0642c8726e045edf77671bea3d6f7c25c012b34fe}
PKG=${PKG:-/home/null/tp4-pkg}                       # the first build (ranks 0..3 built here)
WORKROOT=${WORKROOT:-$PKG/m5}
SOURCE=${SOURCE:-/home/null/models/DeepSeek-V4.1-Flash-1017}
MANIFEST=${MANIFEST:-/home/null/dsv41-sglang/official-1017-manifest.json}
RECEIPT=${RECEIPT:-$PKG/shards.json}                 # verify-official-shards --all-shards receipt
LITERALS=${LITERALS:-$PKG/literals}
BUILD_PLAN_OLD=${BUILD_PLAN_OLD:-$PKG/tp4-build-plan.json}
BUILD_PLAN=${BUILD_PLAN:-$WORKROOT/tp4-build-plan-m5.json}
DEPLOY_PACKS=${DEPLOY_PACKS:-/home/null/tp4-deploy/experts}   # every host: rank$r.pack (deployed mounts.json)
DEPLOY_ENGRAM=${DEPLOY_ENGRAM:-/home/null/tp4-deploy/engram}  # spark-2a59: model-0004{7,8}-of-00048.safetensors
# Required per rank: the deployed stage's binding.json and tp4-profile.json (fetched from the host; rank 2's are
# local under /home/null/tp4-deploy/rank2). The profile's derivation_inputs (mem_total_bytes, resident_pack_bytes,
# resident_device_copy) are the re-derivation's inputs; the binding's digests prove tp4-pkg is the deployed package.
DEPLOYED=${DEPLOYED:-$WORKROOT/deployed}
TARGET_OUT=${TARGET_OUT:-/home/null/tp4-release/target-m5.json}
BP=runtime/experiments/deepseek_v41/full_target_build/build_package.py
PB=runtime/experiments/deepseek_v41/full_target_build/plan_build.py
RD=runtime/experiments/deepseek_v41/tp4/rederive_profile.py
TT=runtime/experiments/deepseek_v41/tp4/tp4_target.py
PROTECTED=(control.json mounts.json memory-budget.json tp4-profile.json activation.json binding.json
           model/plan.json model/model.index.json)
SHIP=(control.json mounts.json memory-budget.json tp4-profile.json model/plan.json model/model.index.json
      model/resident/index.json)

say() { echo "[m5-bc70] $*" >&2; }
die() { say "ERROR: $*"; exit 1; }
py() { docker run --rm --user "$(id -u):$(id -g)" --network none -e PYTHONPATH=/src/src:/src -e LANG=C \
         -v "$SRC:/src:ro" -v /home/null:/home/null -w /src --entrypoint python3 "$IMAGE" "$@"; }
sha() { sha256sum "$1" | cut -d' ' -f1; }
jget() { python3 -c 'import json,sys; v=json.load(open(sys.argv[1]))
for k in sys.argv[2].split("."): v=v[int(k)] if k.isdigit() else v[k]
print(v)' "$1" "$2"; }

sanity() {
  [ -f "$SRC/$BP" ] && grep -q "tp4-reseal-resident" "$SRC/$BP" || die "$SRC is not the M5 tree (no tp4-reseal-resident phase)"
  grep -q "TP4_DSPARK_RESERVE_BYTES = 2_368_809_576" "$SRC/src/mirage/adapters/deepseek_v41_tp_profile.py" || die "M5 reserve pin missing in $SRC"
  docker image inspect "$IMAGE" >/dev/null 2>&1 || die "build image $IMAGE missing"
  for f in "$SOURCE/model.safetensors.index.json" "$MANIFEST" "$RECEIPT" "$BUILD_PLAN_OLD" "$LITERALS/literals.json"; do
    [ -e "$f" ] || die "missing $f"
  done
  mkdir -p "$WORKROOT/ship" "$WORKROOT/snapshots"
}

# The new frozen Build plan (M6 Plans). Idempotent: plan_build refuses a different existing file.
build_plan() {
  OLD_BUILD_PLAN_SHA=$(sha "$BUILD_PLAN_OLD")
  say "old Build plan $OLD_BUILD_PLAN_SHA"
  py $PB --tp-world 4 --source "$SOURCE" --manifest "$MANIFEST" --output "$BUILD_PLAN" >&2
  NEW_BUILD_PLAN_SHA=$(sha "$BUILD_PLAN")
  [ "$NEW_BUILD_PLAN_SHA" != "$OLD_BUILD_PLAN_SHA" ] || die "the new Build plan equals the old one (no M6 Plan change in $SRC?)"
  say "new Build plan $NEW_BUILD_PLAN_SHA"
}

# The copy of the first build's stage must be the deployed stage's package: same control (Build plan) and,
# when the host's binding.json was fetched, the same content digests of every package document.
verify_origin() {
  local r=$1 old=$PKG/rank$r
  [ "$(jget "$old/control.json" build_plan_sha256)" = "$OLD_BUILD_PLAN_SHA" ] || die "rank $r: $old/control.json is not a build of $BUILD_PLAN_OLD"
  [ "$(jget "$old/control.json" tp_rank)" = "$r" ] || die "rank $r: $old/control.json names another rank"
  local binding=$DEPLOYED/rank$r/binding.json
  [ -f "$DEPLOYED/rank$r/tp4-profile.json" ] || die "rank $r: fetch the deployed tp4-profile.json to $DEPLOYED/rank$r/ (its derivation_inputs drive the re-derivation)"
  [ "$(jget "$DEPLOYED/rank$r/tp4-profile.json" tp_rank)" = "$r" ] || die "rank $r: $DEPLOYED/rank$r/tp4-profile.json is another rank's"
  # Only placeholders and documents besides the resident pack: a real Expert pack or shard would be copied (73 GB).
  # (the Expert index.json is a 71 MB document, so the bound is 512 MiB)
  find "$old" -type f -size +512M ! -path "$old/model/resident/resident.pack" | grep -q . && die "rank $r: $old holds a payload beyond the resident pack (not a shipped stage)"
  if [ -f "$binding" ]; then
    python3 - "$old" "$binding" <<'PY' || die "rank $r: $old differs from the deployed package (see above)"
import hashlib, json, sys
old, binding = sys.argv[1], json.load(open(sys.argv[2]))
bad = 0
for row in binding["files"]:
    if row["role"] in ("expert-pack", "random-access-store", "resident-pack"):
        continue  # payloads: 73 GB / shards / 4.7 GB; the resident pack is verified by the reseal through its index
    observed = hashlib.sha256(open(f"{old}/model/{row['relative_path']}", "rb").read()).hexdigest()
    if observed != row["content_sha256"]:
        print(f"differs: model/{row['relative_path']} {observed} != deployed {row['content_sha256']}", file=sys.stderr); bad += 1
    else:
        print(f"same as deployed: model/{row['relative_path']}", file=sys.stderr)
sys.exit(1 if bad else 0)
PY
  else
    say "rank $r: no $binding; the package documents are NOT compared with the deployed stage"
    [ "${ALLOW_UNVERIFIED:-0}" = 1 ] || die "fetch the host's binding.json to $binding (tiny) or set ALLOW_UNVERIFIED=1"
  fi
}

rank() {
  local r=$1 old=$PKG/rank$r work=$WORKROOT/rank$r snap=$WORKROOT/snapshots/pre-m5/rank$r ref
  verify_origin "$r"
  if [ ! -e "$work" ]; then
    say "rank $r: cp -a $old -> $work (4.7 GB resident pack + documents)"
    cp -a "$old" "$work"
  fi
  # Snapshot of the first build's documents (whatever the build left; pre-exp7: demand_slots 1).
  if [ ! -e "$snap" ]; then
    mkdir -p "$snap/model/resident"
    for f in "${PROTECTED[@]}" model/resident/index.json byte-audit.json "model/experts/rank$r/index.json"; do
      [ -f "$work/$f" ] && { mkdir -p "$snap/$(dirname "$f")"; cp -p "$work/$f" "$snap/$f"; }
    done
  fi
  [ -f "$snap/control.json" ] && [ -f "$snap/model/plan.json" ] || die "rank $r: snapshot lacks control.json/model/plan.json"
  local old_plan_sha; old_plan_sha=$(sha "$snap/model/plan.json")
  # The deployed profile's derivation inputs (exp7 re-derived from them verbatim; the hosts' MemTotal may differ
  # from the pin and from each other), checked against this package.
  local deployed=$DEPLOYED/rank$r/tp4-profile.json mem_total pack_bytes device_copy
  mem_total=$(jget "$deployed" derivation_inputs.mem_total_bytes)
  pack_bytes=$(jget "$deployed" derivation_inputs.resident_pack_bytes)
  device_copy=$(jget "$deployed" derivation_inputs.resident_device_copy)
  [ "$(jget "$deployed" derivation_inputs.plan_sha256)" = "$old_plan_sha" ] || die "rank $r: the deployed profile was derived from another Plan than $old's"
  [ "$(jget "$work/model/resident/index.json" pack_bytes)" = "$pack_bytes" ] || die "rank $r: resident pack_bytes differ from the deployed profile's"
  local -a device=()
  [ "$device_copy" = True ] || device=(--no-device-copy)
  say "rank $r: deployed derivation inputs: mem_total_bytes $mem_total, resident_pack_bytes $pack_bytes, device copy $device_copy"
  if [ ! -f "$work/tp4-profile.json" ] || [ "$(sha "$work/model/plan.json")" = "$old_plan_sha" ]; then
    # Not re-prepared yet (or a retry before prepare): remove what put() refuses to replace.
    for f in "${PROTECTED[@]}"; do rm -f "$work/$f"; done
    say "rank $r: tp4-prepare"
    py $BP --phase tp4-prepare --build-plan "$BUILD_PLAN" --rank "$r" --output "$work" --source "$SOURCE" >/dev/null
  fi
  [ "$(sha "$work/model/plan.json")" != "$old_plan_sha" ] || die "rank $r: the re-prepared Plan equals the old one"
  say "rank $r: tp4-reseal-resident (hashes the 4.7 GB pack twice)"
  py $BP --phase tp4-reseal-resident --build-plan "$BUILD_PLAN" --rank "$r" --output "$work" --source "$SOURCE" \
     --literals "$LITERALS" --shard-receipt "$RECEIPT" \
     --previous-build-plan-sha256 "$OLD_BUILD_PLAN_SHA" --previous-plan-sha256 "$old_plan_sha" >&2
  local -a engram=()
  [ "$r" = 0 ] && engram=(--shard-receipt "$RECEIPT" --engram-host-dir "$DEPLOY_ENGRAM")
  say "rank $r: tp4-assemble (mounts.json: $DEPLOY_PACKS/rank$r.pack${engram:+, Engram $DEPLOY_ENGRAM})"
  py $BP --phase tp4-assemble --build-plan "$BUILD_PLAN" --rank "$r" --output "$work" --source "$SOURCE" \
     --expert-index "$work/model/experts/rank$r/index.json" --expert-pack "$DEPLOY_PACKS/rank$r.pack" \
     --mem-total "$mem_total" "${device[@]}" "${engram[@]}" >&2
  # Check against the deployed profile (the authority; admission is skipped here: no binding on bc70).
  ref=$WORKROOT/reference/rank$r; mkdir -p "$ref"; cp -p "$deployed" "$ref/tp4-profile.json"
  say "rank $r: rederive_profile.py check against the deployed profile"
  py $RD check "$work" "$ref" --mem-total "$mem_total" >&2
  # The bundle for the host: the small documents + the new Build plan + their digests.
  local bundle=$WORKROOT/ship/rank$r-docs.tgz
  local -a ship=("${SHIP[@]}")
  [ "$r" = 0 ] && ship+=(model/artifacts/engram-layer1.json model/artifacts/engram-layer14.json)
  rm -f "$bundle" "$bundle.sha256" "$WORKROOT/ship/rank$r-docs.manifest"
  (cd "$work" && sha256sum "${ship[@]}") > "$WORKROOT/ship/rank$r-docs.manifest"
  sha256sum "$BUILD_PLAN" | sed "s|$BUILD_PLAN|tp4-build-plan-m5.json|" >> "$WORKROOT/ship/rank$r-docs.manifest"
  tar czf "$bundle" -C "$work" "${ship[@]}" -C "$WORKROOT/ship" "rank$r-docs.manifest" -C "$(dirname "$BUILD_PLAN")" "$(basename "$BUILD_PLAN")"
  sha256sum "$bundle" > "$bundle.sha256"
  say "rank $r: bundle $bundle ($(stat -c %s "$bundle") bytes) $(cut -d' ' -f1 "$bundle.sha256")"
  say "rank $r: profile_sha256 $(jget "$work/tp4-profile.json" profile_sha256) model.index $(sha "$work/model/model.index.json")"
}

target() {
  local serve=$1 stages=()
  [ -f "$serve" ] || die "serve binary $serve missing"
  for r in 0 1 2 3; do
    local work=$WORKROOT/rank$r view=$WORKROOT/target-stages/rank$r
    [ -f "$work/tp4-profile.json" ] || die "rank $r not assembled under $work"
    rm -rf "$view"; mkdir -p "$view/model/experts/rank$r"
    cp -p "$work/control.json" "$work/tp4-profile.json" "$view/"
    cp -p "$work/model/plan.json" "$work/model/model.index.json" "$view/model/"
    cp -p "$work/model/experts/rank$r/index.json" "$view/model/experts/rank$r/"
    # The bytes tp4-bind writes on the host: put(encoded(profile["activation"])).
    python3 - "$work/tp4-profile.json" "$view/activation.json" <<'PY'
import json, sys
profile = json.load(open(sys.argv[1]))
open(sys.argv[2], "w").write(json.dumps(profile["activation"], sort_keys=True, indent=2, allow_nan=False) + "\n")
PY
    say "rank $r: activation.json $(sha "$view/activation.json") (must equal the host's)"
    stages+=(--stage "$view")
  done
  py $TT "${stages[@]}" --serve "$serve" --output "$TARGET_OUT"
  say "target $TARGET_OUT $(sha "$TARGET_OUT")"
}

[ $# -ge 1 ] || { echo "usage: m5_rebind_bc70.sh RANK... | target SERVE_NEW" >&2; exit 2; }
sanity
if [ "$1" = target ]; then
  [ $# -eq 2 ] || die "usage: m5_rebind_bc70.sh target SERVE_NEW"
  target "$2"
  exit 0
fi
build_plan
for r in "$@"; do
  case $r in 0|1|2|3) rank "$r" ;; *) die "rank must be 0..3: $r" ;; esac
done
say "done: ship $WORKROOT/ship/rank{$*}-docs.tgz (+ .sha256) to the hosts, then m5_rebind_host.sh there"
