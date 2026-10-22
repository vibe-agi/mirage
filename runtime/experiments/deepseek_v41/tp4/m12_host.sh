#!/bin/bash
# M12 (the drafter's own BF16 head quarter), rank-host part
# (docs/plans/deepseek-v41-dspark-m12-bf16-head.md). Service STOPPED (tp4.sh CONF stop) first.
#
#   m12_host.sh RANK
#
# On HOSTS[RANK], from the files m12_ship.sh put under $SHIPDIR (rank$r-dspark-m12.tar(.sha256),
# m12-src.tgz(.sha256), m12-digests.txt):
#   0. the M12 tree at $SRC (unpacked from m12-src.tgz unless present);
#   1. the drafter package: the tar verified (digest + per-file manifest) and unpacked into
#      $DPKG/rank$r/model/dspark (a NEW tree: nothing is hard-linked out of the live, bound
#      /home/null/tp4-dspark tree: a link changes the inode's ctime and breaks that binding), then
#      m9a_dspark_bind_host.sh (tp4-dspark-adopt --plan + tp4-dspark-bind --ceiling = the M12 reserve);
#   2. the target stage: snapshot of the live $OLD (rank$r-m5) documents + the release's serve/target,
#      cp -a $OLD -> $STAGE (rank$r-m12; never cp -al), activation.json/binding.json removed,
#      rederive_profile.py derive (only the dspark_drafter_reserve term moves: M5 -> M12), tp4-bind
#      inside the build container with mounts.json applied (--prior-binding $OLD/binding.json: the
#      Expert pack and rank 0's Engram shards are inherited by inode identity; the copied resident pack
#      is re-hashed), rederive_profile.py check (+ the Python admission mirror);
#   3. the three digests compared with bc70's m12-digests.txt (the target is built from those).
# The live $OLD stage and /home/null/tp4-dspark are never modified (rollback = pointer flip).
set -euo pipefail

r=${1:?rank}
case $r in 0|1|2|3) ;; *) echo "rank must be 0..3" >&2; exit 2 ;; esac
SHIPDIR=${SHIPDIR:-/home/null/tp4-dspark-m12/ship}
SRC=${SRC:-/home/null/tp4-agents/m12/src}
IMAGE=${IMAGE:-sha256:c5cfdf9f11e46ee840f309e0642c8726e045edf77671bea3d6f7c25c012b34fe}
DPKG=${DPKG:-/home/null/tp4-dspark-m12}
LIVE_DPKG=${LIVE_DPKG:-/home/null/tp4-dspark}
OLD=${OLD:-/home/null/tp4-deploy/rank$r-m5}
STAGE=${STAGE:-/home/null/tp4-deploy/rank$r-m12}
SNAP=${SNAP:-/home/null/mirage-tp4/snapshots/pre-m12/rank$r}
REL=${REL:-/home/null/mirage-tp4/tp4-20261022-v1}
BUILD_PLAN=${BUILD_PLAN:-/home/null/tp4-deploy/tp4-build-plan-m5.json}
HOSTS=(spark-2a59 spark-33bb spark-bc70 spark-c4e4)
BP=runtime/experiments/deepseek_v41/full_target_build/build_package.py
RD=runtime/experiments/deepseek_v41/tp4/rederive_profile.py

say() { echo "[m12-host r$r] $*" >&2; }
die() { say "ERROR: $*"; exit 1; }
sha() { sha256sum "$1" | cut -d' ' -f1; }
jget() { python3 -c 'import json,sys; v=json.load(open(sys.argv[1]))
for k in sys.argv[2].split("."): v=v[int(k)] if k.isdigit() else v[k]
print(v)' "$1" "$2"; }
py() { docker run --rm --user "$(id -u):$(id -g)" --network none -e PYTHONPATH=/src/src:/src -e LANG=C \
         -v "$SRC:/src:ro" -v /home/null:/home/null -w /src --entrypoint python3 "$@"; }

# ---- 0. sanity ---------------------------------------------------------------------------------
[ "$(hostname -s)" = "${HOSTS[$r]}" ] || [ "${HOST_OK:-0}" = 1 ] || die "rank $r belongs to ${HOSTS[$r]}, this is $(hostname -s)"
# REHEARSAL=1 (bc70 rehearsal while serving): everything this script writes must then live under
# /home/null/tp4-agents/ (it still only reads the live stage and the live drafter package).
if [ "${REHEARSAL:-0}" = 1 ]; then
  for d in "$DPKG" "$STAGE" "$SNAP" "$SHIPDIR"; do
    case $d/ in /home/null/tp4-agents/*) ;; *) die "REHEARSAL=1 writes only under /home/null/tp4-agents/: $d" ;; esac
  done
else
  docker ps --format '{{.Names}}' | grep -q "^mirage-tp4-" && die "a TP4 rank container is running: stop the service first"
fi
docker image inspect "$IMAGE" >/dev/null 2>&1 || die "build image $IMAGE missing"
for f in "rank$r-dspark-m12.tar" m12-src.tgz m12-digests.txt; do [ -f "$SHIPDIR/$f" ] || die "missing $SHIPDIR/$f (m12_ship.sh)"; done
(cd "$SHIPDIR" && sha256sum -c "rank$r-dspark-m12.tar.sha256" m12-src.tgz.sha256 >/dev/null) || die "shipped file digests differ"
if [ ! -f "$SRC/src/mirage/adapters/deepseek_v41_tp_profile.py" ]; then
  mkdir -p "$SRC" && tar xzf "$SHIPDIR/m12-src.tgz" -C "$SRC"
fi
grep -q "TP4_DSPARK_RESERVE_BYTES = 2_649_623_144" "$SRC/src/mirage/adapters/deepseek_v41_tp_profile.py" || die "$SRC is not the M12 tree"
[ -f "$OLD/binding.json" ] && [ -f "$OLD/activation.json" ] || die "$OLD is not a bound TP4 stage"
[ "$(jget "$OLD/tp4-profile.json" derivation_inputs.dspark_reserve_bytes)" = 2368809576 ] || die "$OLD is not an M5 stage"

# ---- 1. the drafter package ----------------------------------------------------------------------
dstage=$DPKG/rank$r
if [ ! -e "$dstage/dspark/binding.json" ]; then
  [ ! -e "$dstage/model/dspark" ] || die "$dstage/model/dspark exists unbound; remove $dstage to redo"
  mkdir -p "$DPKG"
  say "unpack rank$r-dspark-m12.tar -> $DPKG (2.5 GB)"
  tmp=$(mktemp -d "$DPKG/.m12.XXXX"); trap 'rm -rf "$tmp"' EXIT
  tar xf "$SHIPDIR/rank$r-dspark-m12.tar" -C "$tmp"
  (cd "$tmp/rank$r/.." && grep " rank$r/model/dspark/" "$tmp/rank$r-dspark-m12.manifest" | sha256sum -c --quiet) ||
    die "package files differ from the manifest"
  (cd "$tmp" && grep "rank$r-dspark-plan.tgz" "rank$r-dspark-m12.manifest" | sha256sum -c --quiet) || die "plan bundle differs"
  [ "$(jget "$tmp/rank$r/model/dspark/plan-stub.json" tp_rank)" = "$r" ] || die "the tar holds another rank's package"
  # Same Expert index as the live M2 package (read only); the pack bytes are verified by the bind's hash.
  cmp -s "$LIVE_DPKG/rank$r/model/dspark/experts/rank$r/index.json" "$tmp/rank$r/model/dspark/experts/rank$r/index.json" ||
    die "the shipped Expert index differs from the live one"
  mkdir -p "$dstage/model" "$DPKG/ship"
  mv "$tmp/rank$r/model/dspark" "$dstage/model/dspark"
  install -m 0644 "$tmp/rank$r-dspark-plan.tgz" "$tmp/rank$r-dspark-plan.tgz.sha256" "$DPKG/ship/"
  rm -rf "$tmp"; trap - EXIT
  say "adopt + bind the drafter (m9a_dspark_bind_host.sh; hashes ~2.5 GB)"
  SRC=$SRC IMAGE=$IMAGE PKG=$DPKG bash "$SRC/runtime/experiments/deepseek_v41/tp4/m9a_dspark_bind_host.sh" "$r" \
    "$DPKG/ship/rank$r-dspark-plan.tgz"
else
  say "$dstage/dspark is already bound (kept)"
fi
[ "$(jget "$dstage/dspark/activation.json" limits.cuda_uma_ceiling_bytes)" = 2649623144 ] || die "drafter ceiling is not the M12 reserve"
BANK=$(jget "$dstage/dspark/m9a-terms.json" bank_bytes)

# ---- 2. the target stage (reserve M5 -> M12; no Plan change) -----------------------------------
if [ ! -e "$STAGE/binding.json" ]; then
  mkdir -p "$SNAP"
  py "$IMAGE" $RD snapshot "$OLD" "$SNAP" >&2
  for f in serve target.json; do [ -e "$SNAP/$f" ] || cp -p "$REL/$f" "$SNAP/$f"; done
  if [ ! -e "$STAGE" ]; then
    say "cp -a $OLD -> $STAGE (4.7 GB resident pack + documents; payloads stay bind-mounted)"
    cp -a "$OLD" "$STAGE"
    rm -f "$STAGE/activation.json" "$STAGE/binding.json"
  fi
  [ ! -e "$STAGE/activation.json" ] || die "$STAGE has an activation.json but no binding: remove $STAGE to redo"
  say "rederive_profile.py derive (dspark_drafter_reserve 2,368,809,576 -> 2,649,623,144)"
  py "$IMAGE" $RD derive "$STAGE" "$SNAP" --mem-total "$(awk '/MemTotal/{print $2*1024}' /proc/meminfo)" >&2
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
  cmp -s "$OLD/mounts.json" "$STAGE/mounts.json" || die "mounts.json differs from the live stage's"
  MOUNTS=()
  while IFS= read -r line; do MOUNTS+=("--mount" "$line"); done <<<"$mount_lines"
  say "tp4-bind (resident pack re-hashed; Expert pack / Engram shards inherited from $OLD/binding.json)"
  py "${MOUNTS[@]}" "$IMAGE" $BP --phase tp4-bind --build-plan "$BUILD_PLAN" --rank "$r" --output "$STAGE" \
     --prior-binding "$OLD/binding.json" >&2
else
  say "$STAGE is already bound (kept)"
fi
py "$IMAGE" $RD check "$STAGE" "$SNAP" --mem-total "$(awk '/MemTotal/{print $2*1024}' /proc/meminfo)" \
  | python3 -c 'import json,sys; d=json.load(sys.stdin); print(json.dumps({k: d.get(k) for k in ("rank","dspark_reserve_bytes","headroom_delta_bytes","plan","admission","error")}))' >&2

# ---- 3. digests against bc70's target views ------------------------------------------------------
got="rank$r activation $(sha "$STAGE/activation.json") model.index $(sha "$STAGE/model/model.index.json") profile $(jget "$STAGE/tp4-profile.json" profile_sha256)"
want=$(grep "^rank$r " "$SHIPDIR/m12-digests.txt")
[ "$got" = "$want" ] || die "digests differ from bc70's target views:
  host  $got
  bc70  $want"
say "digests equal bc70's: $got"
say "drafter activation $(sha "$dstage/dspark/activation.json") bank_bytes $BANK"
say "done: tp4.conf STAGES[$r]=$STAGE, MIRAGE_V41_DSPARK_ACTIVATION=$DPKG/rank{rank}/dspark/activation.json, MIRAGE_V41_DSPARK_BANK_BYTES=$BANK"
