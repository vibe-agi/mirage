#!/bin/bash
# D4 H8 (the drafter's FP8 head quarter), rank-host part. Service STOPPED on this host.
#
#   h8_host.sh RANK
#
# On HOSTS[RANK], from h8_bc70.sh's files under $SHIPDIR (rank$r-dspark-h8.tar(.sha256), h8-src.tgz):
#   0. the H8 tree at $SRC (unpacked from h8-src.tgz unless present);
#   1. the tar verified (digest + the per-file manifest inside) and unpacked into $DPKG/rank$r (a NEW
#      tree; nothing is linked out of the live /home/null/tp4-dspark* trees, whose bindings record
#      inode ctimes);
#   2. m9a_dspark_bind_host.sh: tp4-dspark-adopt --plan (the bc70-compiled H8 Plan) + tp4-dspark-bind
#      --ceiling = the M12 reserve (the H8 drafter is smaller; the target stages are unchanged).
# Result: $DPKG/rank$r/dspark/activation.json for MIRAGE_V41_DSPARK_ACTIVATION (bank bytes unchanged,
# 44,686,450). Rollback: point MIRAGE_V41_DSPARK_ACTIVATION back at the M12 activation.
set -euo pipefail

r=${1:?rank}
case $r in 0|1|2|3) ;; *) echo "rank must be 0..3" >&2; exit 2 ;; esac
SHIPDIR=${SHIPDIR:-/home/null/tp4-dspark-h8/ship}
SRC=${SRC:-/home/null/tp4-agents/d1/h8-src}
DPKG=${DPKG:-/home/null/tp4-dspark-h8}
HOSTS=(spark-2a59 spark-33bb spark-bc70 spark-c4e4)

say() { echo "[h8-host r$r] $*" >&2; }
die() { say "ERROR: $*"; exit 1; }
sha() { sha256sum "$1" | cut -d' ' -f1; }

[ "$(hostname -s)" = "${HOSTS[$r]}" ] || [ "${HOST_OK:-0}" = 1 ] || die "rank $r belongs to ${HOSTS[$r]}"
if docker ps --format '{{.Names}}' | grep -q mirage-tp4; then die "a rank container is up: run in a window"; fi
case $DPKG/ in /home/null/tp4-dspark/*|/home/null/tp4-dspark-m12/*|/home/null/tp4-deploy/*) die "DPKG must be a new tree" ;; esac
tar=$SHIPDIR/rank$r-dspark-h8.tar
[ -f "$tar" ] && [ -f "$tar.sha256" ] || die "missing $tar(.sha256)"
[ "$(sha "$tar")" = "$(cut -d' ' -f1 "$tar.sha256")" ] || die "$tar digest differs"

if [ ! -f "$SRC/runtime/experiments/deepseek_v41/tp4/m9a_dspark_bind_host.sh" ]; then
  src_tgz=$SHIPDIR/h8-src.tgz
  [ -f "$src_tgz" ] && [ "$(sha "$src_tgz")" = "$(cut -d' ' -f1 "$src_tgz.sha256")" ] || die "h8-src.tgz missing or differs"
  mkdir -p "$SRC" && tar xzf "$src_tgz" -C "$SRC"
fi

[ ! -e "$DPKG/rank$r/dspark/binding.json" ] || die "$DPKG/rank$r is already bound (remove it to redo)"
mkdir -p "$DPKG/ship"
tmp=$(mktemp -d "$DPKG/.h8.XXXX")
trap 'rm -rf "$tmp"' EXIT
tar xf "$tar" -C "$tmp"
(cd "$tmp" && sha256sum -c --quiet "rank$r-dspark-h8.manifest") || die "the unpacked files differ from the manifest"
[ ! -e "$DPKG/rank$r/model" ] || die "$DPKG/rank$r/model exists (remove $DPKG/rank$r to redo)"
mkdir -p "$DPKG/rank$r"
mv "$tmp/rank$r/model" "$DPKG/rank$r/model"
mv "$tmp/rank$r-dspark-plan.tgz" "$tmp/rank$r-dspark-plan.tgz.sha256" "$tmp/rank$r-dspark-h8.manifest" "$DPKG/ship/"
say "unpacked $(du -sb "$DPKG/rank$r/model" | cut -f1) B into $DPKG/rank$r/model"
PKG=$DPKG SRC=$SRC bash "$SRC/runtime/experiments/deepseek_v41/tp4/m9a_dspark_bind_host.sh" "$r" "$DPKG/ship/rank$r-dspark-plan.tgz"
say "done: $DPKG/rank$r/dspark/activation.json $(sha "$DPKG/rank$r/dspark/activation.json" | cut -c1-16)…"
