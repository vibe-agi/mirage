#!/bin/bash
# M9a drafter adoption, rank-host part (docs/plans/deepseek-v41-dspark-m9a-drafter-exec.md §3).
#
#   m9a_dspark_bind_host.sh RANK [PLAN_TGZ]
#
# On HOSTS[RANK] (spark-2a59, spark-33bb, spark-bc70, spark-c4e4), against the shipped M2 package
# $PKG/rank$RANK/model/dspark: adopt the Plan compiled on bc70 (PLAN_TGZ from
# m9a_dspark_adopt_bc70.sh, digest-checked; default $PKG/ship/rank$RANK-dspark-plan.tgz; on bc70 the
# adoption already exists and is only verified), then `tp4-dspark-bind --ceiling` = the M5 reserve
# (binding.json hashes every file of the adopted package: the two hard-linked packs included, ~2.2 GB
# read; activation.json = one session, 1M positions, pool dspark-routed 384 slots prewarmed, demand 15).
# The result $PKG/rank$RANK/dspark/activation.json is what the serve's MIRAGE_V41_DSPARK_ACTIVATION
# names (`/home/null/tp4-dspark/rank{rank}/dspark/activation.json` in EXTRA_RANK_ENV). Nothing may
# re-link or touch the package files afterwards (the binding records inode/ctime). Needs the M9a
# tree at $SRC (ship m9a-src.tgz; hosts without it: SRC=<path>). Service state does not matter
# (CPU + disk only), but do not run it while a release is being prepared on this host.
set -euo pipefail

r=${1:?rank}; shift
case $r in 0|1|2|3) ;; *) echo "rank must be 0..3" >&2; exit 2 ;; esac
PKG=${PKG:-/home/null/tp4-dspark}
BUNDLE=${1:-$PKG/ship/rank$r-dspark-plan.tgz}
SRC=${SRC:-/home/null/tp4-agents/m9a/src}
IMAGE=${IMAGE:-sha256:c5cfdf9f11e46ee840f309e0642c8726e045edf77671bea3d6f7c25c012b34fe}
HOSTS=(spark-2a59 spark-33bb spark-bc70 spark-c4e4)
BP=runtime/experiments/deepseek_v41/full_target_build/build_package.py

say() { echo "[m9a-host r$r] $*" >&2; }
die() { say "ERROR: $*"; exit 1; }
sha() { sha256sum "$1" | cut -d' ' -f1; }
jget() { python3 -c 'import json,sys; v=json.load(open(sys.argv[1]))
for k in sys.argv[2].split("."): v=v[int(k)] if k.isdigit() else v[k]
print(v)' "$1" "$2"; }
py() { docker run --rm --user "$(id -u):$(id -g)" --network none -e PYTHONPATH=/src/src:/src -e LANG=C \
         -v "$SRC:/src:ro" -v /home/null:/home/null -w /src --entrypoint python3 "$IMAGE" "$@"; }

[ "$(hostname -s)" = "${HOSTS[$r]}" ] || [ "${HOST_OK:-0}" = 1 ] || die "rank $r belongs to ${HOSTS[$r]}, this is $(hostname -s) (HOST_OK=1 to override)"
[ -f "$SRC/$BP" ] && grep -q -- "--plan" "$SRC/$BP" || die "$SRC is not the M9a tree (build_package.py lacks --plan)"
docker image inspect "$IMAGE" >/dev/null 2>&1 || die "build image $IMAGE missing"
stage=$PKG/rank$r
[ -f "$stage/model/dspark/plan-stub.json" ] && [ -f "$stage/model/dspark/experts/rank$r/experts.pack" ] || die "M2 package missing: $stage/model/dspark"
[ "$(jget "$stage/model/dspark/plan-stub.json" tp_rank)" = "$r" ] || die "$stage holds another rank's package"
[ -f "$BUNDLE" ] || die "missing bundle $BUNDLE (from m9a_dspark_adopt_bc70.sh)"
[ -f "$BUNDLE.sha256" ] && { [ "$(sha "$BUNDLE")" = "$(cut -d' ' -f1 "$BUNDLE.sha256")" ] || die "$BUNDLE digest differs"; }
[ ! -e "$stage/dspark/binding.json" ] || die "$stage/dspark is already bound (remove $stage/dspark to redo; M2's model/dspark stays)"

tmp=$(mktemp -d "$stage/.m9a-plan.XXXX")
trap 'rm -rf "$tmp"' EXIT
tar xzf "$BUNDLE" -C "$tmp"
[ -f "$tmp/model/plan.json" ] && [ -f "$tmp/m9a-terms.json" ] || die "bundle lacks plan.json / m9a-terms.json"
[ "$(jget "$tmp/m9a-terms.json" tp_rank)" = "$r" ] || die "bundle is rank $(jget "$tmp/m9a-terms.json" tp_rank), not $r"
[ "$(sha "$tmp/model/plan.json")" = "$(jget "$tmp/m9a-terms.json" plan_sha256)" ] || die "bundle plan.json differs from its terms"
CEILING=$(jget "$tmp/m9a-terms.json" ceiling_bytes)
BANK=$(jget "$tmp/m9a-terms.json" bank_bytes)

# 1. Adopt from the compiled Plan (verified against this host's stub: operand order, identity,
#    routed domains; hard links to M2's packs). Idempotent: an existing adoption must be the same.
say "tp4-dspark-adopt --plan (ceiling $CEILING, bank $BANK)"
py $BP --phase tp4-dspark-adopt --rank "$r" --output "$stage" --plan "$tmp/model/plan.json" >&2
[ "$(sha "$stage/dspark/model/plan.json")" = "$(sha "$tmp/model/plan.json")" ] || die "adopted plan.json differs from the bundle's"
for f in resident/resident.pack experts/rank$r/index.json experts/rank$r/experts.pack; do
  [ "$stage/model/dspark/$f" -ef "$stage/dspark/model/$f" ] || die "adopted $f is not a hard link of M2's"
done
install -m 0644 "$tmp/m9a-terms.json" "$stage/dspark/m9a-terms.json"

# 2. Bind + activation (every file hashed; the activation's ceiling = the M5 reserve).
say "tp4-dspark-bind --ceiling $CEILING (hashing ~2.2 GB)"
py $BP --phase tp4-dspark-bind --rank "$r" --output "$stage" --ceiling "$CEILING" >&2
[ -f "$stage/dspark/binding.json" ] && [ -f "$stage/dspark/activation.json" ] || die "bind wrote no activation"
[ "$(jget "$stage/dspark/activation.json" limits.cuda_uma_ceiling_bytes)" = "$CEILING" ] || die "activation ceiling differs"
say "activation.json $(sha "$stage/dspark/activation.json")"
say "binding.json    $(sha "$stage/dspark/binding.json")"
say "plan.json       $(sha "$stage/dspark/model/plan.json")"
say "done: MIRAGE_V41_DSPARK_ACTIVATION=$PKG/rank{rank}/dspark/activation.json MIRAGE_V41_DSPARK_BANK_BYTES=$BANK"
