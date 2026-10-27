#!/bin/bash
# Redeploy the TP4 service from the integration tree (autoresearch experiments
# that change serve/collective/kernel code or tp4-ring.env).
#
#   redeploy.sh build          sync this tree to spark-bc70 (gz patch over the ring) and build the serve
#   redeploy.sh release        copy the new serve to every host's release dir, write + distribute the target,
#                              recreate the containers (tp4.sh prepare/create), restart, wait for /healthz
#   redeploy.sh all            build + release
#   redeploy.sh restart        same serve + target, containers recreated from CONF (env or mount change), restart
#   redeploy.sh snapshot NAME  save every host's serve, target.json, stage activation/profile and (2a59) the conf
#   redeploy.sh restore NAME   roll back to snapshot NAME: its serve + target + conf, same stages (refuses otherwise)
#
# The stages (packages/activations) are untouched: only the serve binary, target.json and tp4-ring.env change.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); TP4=$HERE/..; ROOT=$(cd "$TP4/../../../.." && pwd)
CONF=${CONF:-$TP4/ops/production.conf}
REL=/home/null/mirage-tp4/tp4-20261022-v1
BC=null@spark-bc70
SRC=/home/null/tp4-agents/main/src
GEN=tp4-20261022-v1
UNIT=mirage-$GEN.service
act() { echo "+ $*" >&2; "$@"; }

build() {
  # Diff the host tree (last synced HEAD recorded in .synced-head) against this tree, apply as a patch.
  local base; base=$(ssh -o BatchMode=yes $BC "cat $SRC/.synced-head 2>/dev/null || true")
  [ -n "$base" ] || { echo "no $SRC/.synced-head on bc70; set it to the commit the host tree matches" >&2; exit 1; }
  local head; head=$(git -C "$ROOT" rev-parse HEAD)
  if [ "$base" != "$head" ]; then
    git -C "$ROOT" diff --binary "$base" "$head" -- runtime src pyproject.toml | gzip -9 \
      | ssh -o BatchMode=yes $BC "cd $SRC && zcat | git apply --whitespace=nowarn && echo $head > .synced-head && echo synced-to-$head"
  fi
  # CPU test fixtures (tests/ is not part of the diff sync): whole tree, small.
  local fix; fix=$(git -C "$ROOT" rev-parse "$head:tests/fixtures")
  if [ "$(ssh -o BatchMode=yes $BC "cat $SRC/.fixtures-tree 2>/dev/null")" != "$fix" ]; then
    git -C "$ROOT" archive "$head" tests/fixtures | gzip -9 | ssh -o BatchMode=yes $BC "cd $SRC && rm -rf tests/fixtures && tar xzf - && echo $fix > .fixtures-tree && echo fixtures-synced"
  fi
  ssh -o BatchMode=yes $BC "/home/null/tp4-agents/main/build.sh mirage_deepseek_v41_serve ${BUILD_TARGETS:-}" | tail -3
}

release() {
  # SERVE_PATH (bc70): deploy another tree's built serve (A/B of an agent candidate); default the main tree's.
  local serve=${SERVE_PATH:-}; [ -n "$serve" ] || serve=$(ssh -o BatchMode=yes $BC "find /home/null/tp4-agents/main/out/native -type f -name mirage_deepseek_v41_serve | head -1")
  [ -n "$serve" ] || { echo "serve binary not found in the bc70 build tree" >&2; exit 1; }
  local sha; sha=$(ssh -o BatchMode=yes $BC "sha256sum $serve | cut -d' ' -f1")
  echo "serve $sha" >&2
  # 1. serve binary to every host over the ring (the devcontainer's Tailscale
  #    uplink runs at ~10 KB/s): bc70 serves $REL over HTTP on its two ring
  #    links, 33bb and c4e4 fetch, then c4e4 relays to 2a59; sha256 checked.
  ssh -o BatchMode=yes $BC "cp $serve $REL/serve.new && chmod 755 $REL/serve.new"
  ring_serve() { ssh -o BatchMode=yes null@$1 "cd $REL && for ip in $2; do nohup timeout 900 python3 -m http.server 47811 --bind \$ip >/dev/null 2>&1 & done; sleep 1"; }
  ring_fetch() { ssh -o BatchMode=yes null@$1 "curl -sf --noproxy '*' -m 600 -o $REL/serve.new http://$2:47811/serve.new && chmod 755 $REL/serve.new && sha256sum $REL/serve.new | cut -d' ' -f1"; }
  ring_serve spark-bc70 "10.10.23.31 10.10.34.31"
  local got
  for spec in "spark-33bb 10.10.23.31" "spark-c4e4 10.10.34.31"; do set -- $spec
    got=$(ring_fetch $1 $2); [ "$got" = "$sha" ] || { echo "serve copy to $1 differs ($got)" >&2; exit 1; }
  done
  ring_serve spark-c4e4 "10.10.14.41"
  got=$(ring_fetch spark-2a59 10.10.14.41); [ "$got" = "$sha" ] || { echo "serve copy to spark-2a59 differs ($got)" >&2; exit 1; }
  for h in spark-bc70 spark-c4e4; do ssh -o BatchMode=yes null@$h "pkill -f 'http.server 4781[1]' || true"; done
  echo "serve on every host $sha" >&2
  # 2. new target from the four stages (activations unchanged) and the new serve
  # The target's stage documents: since the M5 re-bind (2026-10-22) the live stages are
  # /home/null/tp4-deploy/rank$r-m5 and bc70 holds their document views under
  # TARGET_STAGES (m5_rebind_bc70.sh target); the pre-M5 views are tp4-release/stages.
  local TS=${TARGET_STAGES:-/home/null/tp4-pkg/overlay/target-stages}
  ssh -o BatchMode=yes $BC "set -e; R=/home/null/tp4-release; mv \$R/target.json \$R/target.prev.\$(date +%s).json 2>/dev/null || true; cd $SRC; PYTHONPATH=src:. python3 runtime/experiments/deepseek_v41/tp4/tp4_target.py --stage $TS/rank0 --stage $TS/rank1 --stage $TS/rank2 --stage $TS/rank3 --serve $REL/serve.new --output \$R/target.json >&2; cat \$R/target.json" > /tmp/ar-target.json; python3 -c "import json,sys; json.load(open('/tmp/ar-target.json'))" || { echo "bad target" >&2; exit 1; }
  # 3. stop, swap serve + target on every host, env file, recreate, start
  act bash "$TP4/tp4.sh" "$CONF" stop >/dev/null
  for h in spark-2a59 spark-33bb spark-bc70 spark-c4e4; do
    ssh -o BatchMode=yes null@$h "mv $REL/serve.new $REL/serve && cat > $REL/target.json && sha256sum $REL/target.json | cut -c1-16" < /tmp/ar-target.json
  done
  start_group
}
# Recreate the four rank containers from $CONF around the release dir's serve + target, start r3, r2, r1,
# then the rank-0/frontend unit, wait for /healthz. The conf in use is kept at spark-2a59:~/tp4-persist/tp4.conf.
start_group() {
  ssh -o BatchMode=yes null@spark-2a59 "cat > /home/null/tp4-persist/tp4.conf" < "$CONF"
  act bash "$TP4/tp4.sh" "$CONF" remove >/dev/null
  act bash "$TP4/tp4.sh" "$CONF" prepare | grep -o "deployment (target sha256) [0-9a-f]\{16\}"
  act bash "$TP4/tp4.sh" "$CONF" create >/dev/null
  for h in spark-2a59 spark-33bb spark-bc70 spark-c4e4; do
    ssh -o BatchMode=yes null@$h 'sudo -n sh -c "sync; echo 3 > /proc/sys/vm/drop_caches; echo 1 > /proc/sys/vm/compact_memory"'
  done
  for spec in "spark-c4e4 3" "spark-bc70 2" "spark-33bb 1"; do set -- $spec
    ssh -o BatchMode=yes null@$1 "docker update --restart=unless-stopped mirage-$GEN-r$2 >/dev/null; docker start mirage-$GEN-r$2 >/dev/null"
  done
  ssh -o BatchMode=yes null@spark-2a59 "systemctl --user reset-failed $UNIT 2>/dev/null; systemctl --user start $UNIT"
  for i in $(seq 1 80); do
    o=$(curl --noproxy '*' -s -m 10 http://100.64.0.9:18971/healthz || true)
    echo "$o" | grep -q '"status":"ok"' && { echo "ready after $((i*15)) s"; return 0; }
    s=$(ssh -o BatchMode=yes null@spark-2a59 "systemctl --user is-active $UNIT" || true)
    [ "$s" = failed ] && { echo "unit failed" >&2; ssh -o BatchMode=yes null@spark-2a59 "journalctl --user -u $UNIT -n 8 --no-pager | grep -v -i -E 'key|token|secret|operator_connection' | cut -c1-200" >&2; return 1; }
    sleep 15
  done
  echo "not ready in 20 min" >&2; return 1
}

# Roll back to a snapshot: the same stages (activation + profile byte-equal on every host), its serve,
# target.json and conf. A stage change is not rolled back here: that needs its own snapshot of the stages.
restore() {
  local name=$1 D=/home/null/mirage-tp4/snapshots/$1 conf
  for spec in "spark-2a59 0" "spark-33bb 1" "spark-bc70 2" "spark-c4e4 3"; do set -- $spec
    ssh -n -o BatchMode=yes null@$1 "set -e; cd $D; S=/home/null/tp4-overlay-1017-20261022/rank$2
      cmp -s activation.json \$S/activation.json && cmp -s tp4-profile.json \$S/tp4-profile.json" ||
      { echo "$1: snapshot $name missing or its stage files differ from the live stage; not restoring" >&2; exit 1; }
  done
  conf=$(mktemp); ssh -n -o BatchMode=yes null@spark-2a59 "cat $D/tp4.conf" > "$conf" ||
    { echo "snapshot $name has no tp4.conf" >&2; exit 1; }
  CONF=$conf
  act bash "$TP4/tp4.sh" "$CONF" stop >/dev/null
  for h in spark-2a59 spark-33bb spark-bc70 spark-c4e4; do
    ssh -n -o BatchMode=yes null@$h "cp $D/serve $REL/serve && cp $D/target.json $REL/target.json && sha256sum $REL/serve | cut -c1-16"
  done
  start_group
}
# The pillar's kernel gates (code mutations): on spark-bc70 with the service
# stopped (gpu_gate.sh skips below 22 GiB MemAvailable). Exit 1 on any failure.
gates() {
  local G=/home/null/tp4-agents/main/gpu_gate.sh B=backends/deepseek_v41_ffn S=experiments/deepseek_v41/serve rc=0 line
  while read -r line; do
    [ -n "$line" ] || continue
    local out; out=$(ssh -n -o BatchMode=yes $BC "$G $line" 2>&1 | tail -1)
    echo "$out"
    echo "$out" | grep -q " rc=0 " || rc=1
  done <<EOF
mx_decode $B/mirage_deepseek_v41_mxfp4_colsplit4_test --decode
mx_prefill $B/mirage_deepseek_v41_mxfp4_colsplit4_test --prefill
fp8_gemv $B/mirage_deepseek_v41_fp8_gemv_test --cubins=resident-aot/cubins
lc_partial8 $B/mirage_deepseek_v41_long_context_test --only=partial8
twins_tp4 $B/mirage_deepseek_v41_gemvx_storage_twins_test --only-tp4
tp_group_target $S/mirage_deepseek_v41_tp_group_target_test
EOF
  return $rc
}

# CPU-only engine / cursor / replica tests of the integration build (serve or
# protocol mutations): on spark-bc70 via cpu_test.sh (build tree mounted at its
# configured path, source tree for fixtures). Exit 1 on any failure.
tests() {
  local rc=0 line out
  while read -r line; do
    [ -n "$line" ] || continue
    out=$(ssh -n -o BatchMode=yes $BC "/home/null/tp4-agents/main/cpu_test.sh $line" 2>&1 | tail -1)
    echo "$out"
    echo "$out" | grep -q " rc=0 " || rc=1
  done <<EOF
session_backend modules/model_runtime/mirage_session_backend_service_test
cursor_backend modules/model_runtime/mirage_cursor_backend_service_test
tp2_serving modules/tp2_serving/mirage_tp2_serving_test
tp2_memory_protocol modules/tp2_serving/mirage_tp2_memory_protocol_test
EOF
  return $rc
}

# Before a stage/release mutation: per host the rank's activation.json and
# tp4-profile.json, the release serve and target.json, under
# /home/null/mirage-tp4/snapshots/<name>/ (never overwritten).
snapshot() {
  local name=$1
  for spec in "spark-2a59 0" "spark-33bb 1" "spark-bc70 2" "spark-c4e4 3"; do set -- $spec
    ssh -o BatchMode=yes null@$1 "set -e; D=/home/null/mirage-tp4/snapshots/$name; [ ! -e \$D ] || { echo \"$1: \$D exists\" >&2; exit 1; }; mkdir -p \$D; cp -p /home/null/tp4-overlay-1017-20261022/rank$2/activation.json /home/null/tp4-overlay-1017-20261022/rank$2/tp4-profile.json $REL/serve $REL/target.json \$D/ && ls \$D | tr '\n' ' ' && echo" </dev/null
  done
  ssh -o BatchMode=yes null@spark-2a59 "cat > /home/null/mirage-tp4/snapshots/$name/tp4.conf" < "$CONF"
}

case "${1:-all}" in
  build) build ;; release) release ;; all) build; release ;;
  restart) act bash "$TP4/tp4.sh" "$CONF" stop >/dev/null; start_group ;;
  gates) gates ;; tests) tests ;; snapshot) snapshot "${2:?snapshot name}" ;; restore) restore "${2:?snapshot name}" ;;
  *) echo "usage: redeploy.sh build|release|all|gates|tests|snapshot NAME|restore NAME" >&2; exit 2 ;;
esac
