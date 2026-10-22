#!/bin/bash
# M5 re-bind, rank-host part (docs/plans/deepseek-v41-dspark-m5-rebind.md §5b):
#
#   m5_rebind_host.sh RANK DOCS_TGZ
#
# On the host of rank RANK, with the service stopped: snapshot the deployed stage's documents and the
# release's serve/target, copy the deployed stage to $STAGE (its payload mounts stay where they are), install the
# documents assembled on spark-bc70 (DOCS_TGZ from m5_rebind_bc70.sh, digest-checked), run tp4-bind inside the
# build container with mounts.json applied (--prior-binding = the deployed binding: Expert pack and Engram
# shards inherited by inode identity, the resident pack re-hashed), then rederive_profile.py check (allow-listed
# delta against the deployed documents + the Python admission mirror). The deployed stage is never modified.
# Needs the M5 tree at $SRC (ship the m5-src.tgz of §5b; the hosts' /home/null/tp4-src trees are older).
set -euo pipefail

r=${1:?rank}; DOCS=${2:?docs tgz}
case $r in 0|1|2|3) ;; *) echo "rank must be 0..3" >&2; exit 2 ;; esac
SRC=${SRC:-/home/null/tp4-agents/m5/src}
IMAGE=${IMAGE:-sha256:c5cfdf9f11e46ee840f309e0642c8726e045edf77671bea3d6f7c25c012b34fe}
OLD=${OLD:-/home/null/tp4-deploy/rank$r}
STAGE=${STAGE:-$OLD-m5}
SNAP=${SNAP:-/home/null/mirage-tp4/snapshots/pre-m5/rank$r}
REL=${REL:-/home/null/mirage-tp4/tp4-20261022-v1}
BUILD_PLAN=${BUILD_PLAN:-/home/null/tp4-deploy/tp4-build-plan-m5.json}
HOSTS=(spark-2a59 spark-33bb spark-bc70 spark-c4e4)
BP=runtime/experiments/deepseek_v41/full_target_build/build_package.py
RD=runtime/experiments/deepseek_v41/tp4/rederive_profile.py
PROTECTED=(control.json mounts.json memory-budget.json tp4-profile.json activation.json binding.json
           model/plan.json model/model.index.json)

say() { echo "[m5-host r$r] $*" >&2; }
die() { say "ERROR: $*"; exit 1; }
sha() { sha256sum "$1" | cut -d' ' -f1; }
jget() { python3 -c 'import json,sys; v=json.load(open(sys.argv[1]))
for k in sys.argv[2].split("."): v=v[int(k)] if k.isdigit() else v[k]
print(v)' "$1" "$2"; }
py() { docker run --rm --user "$(id -u):$(id -g)" --network none -e PYTHONPATH=/src/src:/src -e LANG=C \
         -v "$SRC:/src:ro" -v /home/null:/home/null -w /src "$@"; }

# 0. Sanity: this host is the rank's, the M5 tree and image are here, the service is stopped.
[ "$(hostname -s)" = "${HOSTS[$r]}" ] || [ "${HOST_OK:-0}" = 1 ] || die "rank $r belongs to ${HOSTS[$r]}, this is $(hostname -s) (HOST_OK=1 if the machine name differs from the rank map)"
[ -f "$SRC/$BP" ] && grep -q "tp4-reseal-resident" "$SRC/$BP" || die "$SRC is not the M5 tree"
grep -q "TP4_DSPARK_RESERVE_BYTES = 2_368_809_576" "$SRC/src/mirage/adapters/deepseek_v41_tp_profile.py" || die "M5 reserve pin missing in $SRC"
docker image inspect "$IMAGE" >/dev/null 2>&1 || die "build image $IMAGE missing"
docker ps --format '{{.Names}}' | grep -q "^mirage-tp4-" && die "a TP4 rank container is running: stop the service first"
[ -f "$OLD/binding.json" ] && [ -f "$OLD/activation.json" ] || die "$OLD is not a bound TP4 stage"
[ "$(jget "$OLD/control.json" tp_rank)" = "$r" ] || die "$OLD is not rank $r"
[ -f "$DOCS" ] || die "missing $DOCS"
[ -f "$DOCS.sha256" ] && { (cd "$(dirname "$DOCS")" && sha256sum -c "$(basename "$DOCS").sha256" >/dev/null) || die "$DOCS digest differs"; }

# 1. Snapshot (documents only, never a payload) + the release's serve and target.
mkdir -p "$SNAP"
py "$IMAGE" python3 $RD snapshot "$OLD" "$SNAP" >&2
for f in serve target.json; do [ -e "$SNAP/$f" ] || cp -p "$REL/$f" "$SNAP/$f"; done
OLD_MEMAVAIL=$(awk '/MemAvailable/{print $2*1024}' /proc/meminfo)
say "snapshot $SNAP; MemAvailable now (service stopped) $OLD_MEMAVAIL"

# 2. The M5 stage: a real copy (cp -a, never cp -al), the put()-protected documents removed.
if [ ! -e "$STAGE" ]; then
  say "cp -a $OLD -> $STAGE (4.7 GB resident pack + documents; payloads stay bind-mounted)"
  cp -a "$OLD" "$STAGE"
  for f in "${PROTECTED[@]}"; do rm -f "$STAGE/$f"; done
fi
[ ! -e "$STAGE/binding.json" ] || die "$STAGE is already bound; remove it to redo (the deployed stage is untouched)"

# 3. Install the documents assembled on bc70 (digest manifest inside the bundle).
tmp=$(mktemp -d "$STAGE.docs.XXXX")
tar xzf "$DOCS" -C "$tmp"
(cd "$tmp" && grep -v tp4-build-plan-m5.json "rank$r-docs.manifest" | sha256sum -c >/dev/null) || die "bundle documents differ from their manifest"
(cd "$tmp" && grep tp4-build-plan-m5.json "rank$r-docs.manifest" | sha256sum -c >/dev/null) || die "bundle Build plan differs from its manifest"
[ "$(jget "$tmp/control.json" tp_rank)" = "$r" ] && [ "$(jget "$tmp/control.json" host)" = "${HOSTS[$r]}" ] || die "bundle is not rank $r on ${HOSTS[$r]}"
[ "$(jget "$tmp/control.json" build_plan_sha256)" = "$(sha "$tmp/tp4-build-plan-m5.json")" ] || die "bundle control.json is not a build of the bundled Build plan"
[ "$(jget "$tmp/control.json" build_plan_sha256)" != "$(jget "$OLD/control.json" build_plan_sha256)" ] || die "bundle carries the old Build plan"
# The documents the first build put on this host must be what bc70 re-derived from: same Expert index.
[ "$(sha "$STAGE/model/experts/rank$r/index.json")" = "$(jget "$tmp/model/model.index.json" experts.0.index_sha256)" ] || die "bc70's model.index.json pins another Expert index than this host's"
[ "$(sha "$tmp/model/resident/index.json")" = "$(jget "$tmp/model/model.index.json" resident.index_sha256)" ] || die "bundle resident index is not the model.index.json's"
[ "$(jget "$tmp/model/resident/index.json" pack_sha256)" = "$(jget "$OLD/model/resident/index.json" pack_sha256)" ] || die "bc70's resident pack is not this host's (pack_sha256 differs)"
for f in control.json mounts.json memory-budget.json tp4-profile.json model/plan.json model/model.index.json; do
  install -m 0644 "$tmp/$f" "$STAGE/$f"
done
# The resealed Resident index replaces the pre-M6 one (same pack bytes; verified by the bind's hash).
install -m 0644 "$tmp/model/resident/index.json" "$STAGE/model/resident/index.json"
if [ "$r" = 0 ]; then
  for f in model/artifacts/engram-layer1.json model/artifacts/engram-layer14.json; do
    cmp -s "$tmp/$f" "$STAGE/$f" || die "rank 0 Engram descriptor differs: $f"
  done
fi
[ -e "$BUILD_PLAN" ] && { cmp -s "$tmp/tp4-build-plan-m5.json" "$BUILD_PLAN" || die "$BUILD_PLAN differs from the bundled Build plan"; }
[ -e "$BUILD_PLAN" ] || install -m 0644 "$tmp/tp4-build-plan-m5.json" "$BUILD_PLAN"
rm -rf "$tmp"

# 4. mounts.json names this host's payloads (assembled on bc70 with --expert-pack/--engram-host-dir = the
#    deployed paths); every source must exist with the recorded size, as tp4.sh preflight checks.
mount_lines=$(python3 - "$STAGE" <<'PY'
import json, os, sys
stage = sys.argv[1]
mounts = json.load(open(os.path.join(stage, "mounts.json")))["mounts"]
if not mounts:
    sys.exit("mounts.json names no mounts")
for m in mounts:
    if not os.path.isfile(m["source"]) or os.path.getsize(m["source"]) != m["bytes"]:
        sys.exit("mount source differs: %s" % m["source"])
    print("type=bind,src=%s,dst=%s/%s,readonly" % (m["source"], stage, m["target"]))
PY
) || die "mounts.json: $mount_lines"
MOUNTS=()
while IFS= read -r line; do MOUNTS+=("--mount" "$line"); done <<<"$mount_lines"
expected_mounts=$([ "$r" = 0 ] && echo 3 || echo 1)
[ ${#MOUNTS[@]} -eq $((2 * expected_mounts)) ] || die "mounts.json names ${#MOUNTS[@]} mount words, expected $expected_mounts mounts"
# The deployed mounts.json must name the same sources (the prior binding's inode identities are theirs).
python3 - "$OLD/mounts.json" "$STAGE/mounts.json" <<'PY' || die "mount sources differ from the deployed stage's"
import json, sys
old = {m["target"]: (m["source"], m["bytes"], m.get("sha256")) for m in json.load(open(sys.argv[1]))["mounts"]}
new = {m["target"]: (m["source"], m["bytes"], m.get("sha256")) for m in json.load(open(sys.argv[2]))["mounts"]}
sys.exit(0 if old == new else "deployed %r\nnew      %r" % (old, new))
PY

# 5. tp4-bind inside the build container with the payloads mounted at their stage targets.
say "tp4-bind (resident pack re-hashed; Expert pack and Engram shards inherited from $OLD/binding.json)"
py "${MOUNTS[@]}" "$IMAGE" python3 $BP --phase tp4-bind --build-plan "$BUILD_PLAN" --rank "$r" --output "$STAGE" \
   --prior-binding "$OLD/binding.json" >&2

# 6. Check: allow-listed delta against the deployed documents, complete re-derivation, admission mirror.
py "$IMAGE" python3 $RD check "$STAGE" "$SNAP" --mem-total "$(awk '/MemTotal/{print $2*1024}' /proc/meminfo)"
say "activation.json $(sha "$STAGE/activation.json")"
say "model.index.json $(sha "$STAGE/model/model.index.json")"
say "profile_sha256 $(jget "$STAGE/tp4-profile.json" profile_sha256)"
say "done: compare the three digests with bc70's target (m5_rebind_bc70.sh target), then release"
