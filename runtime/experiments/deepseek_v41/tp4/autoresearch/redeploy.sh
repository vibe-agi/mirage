#!/bin/bash
# Redeploy the TP4 service from the integration tree (autoresearch experiments
# that change serve/collective/kernel code or tp4-ring.env).
#
#   redeploy.sh build          sync this tree to spark-bc70 (gz patch over the ring) and build the serve
#   redeploy.sh release        copy the new serve to every host's release dir, write + distribute the target,
#                              recreate the containers (tp4.sh prepare/create), restart, wait for /healthz
#   redeploy.sh all            build + release
#
# The stages (packages/activations) are untouched: only the serve binary, target.json and tp4-ring.env change.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); TP4=$HERE/..; ROOT=$(cd "$TP4/../../../.." && pwd)
CONF=${CONF:-/tmp/claude-1000/-workspace-github-vibe-agi-mirage/1ada8361-3b50-4624-a1d5-9695a3368302/scratchpad/tp4.conf}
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
  ssh -o BatchMode=yes $BC "/home/null/tp4-agents/main/build.sh mirage_deepseek_v41_serve ${BUILD_TARGETS:-}" | tail -3
}

release() {
  local serve; serve=$(ssh -o BatchMode=yes $BC "find /home/null/tp4-agents/main/out/native -type f -name mirage_deepseek_v41_serve | head -1")
  [ -n "$serve" ] || { echo "serve binary not found in the bc70 build tree" >&2; exit 1; }
  local sha; sha=$(ssh -o BatchMode=yes $BC "sha256sum $serve | cut -d' ' -f1")
  echo "serve $sha" >&2
  # 1. serve binary to every host (12 MB; bc70 -> ring -> peers, 2a59 via c4e4)
  ssh -o BatchMode=yes $BC "cp $serve $REL/serve.new && chmod 755 $REL/serve.new"
  for h in spark-33bb spark-c4e4 spark-2a59; do
    ssh -o BatchMode=yes $BC "cat $serve" | ssh -o BatchMode=yes null@$h "cat > $REL/serve.new && chmod 755 $REL/serve.new && sha256sum $REL/serve.new | cut -c1-16"
  done
  # 2. new target from the four stages (activations unchanged) and the new serve
  ssh -o BatchMode=yes $BC "set -e; R=/home/null/tp4-release; mv \$R/target.json \$R/target.prev.\$(date +%s).json 2>/dev/null || true; cd /home/null/tp4-src; python3 runtime/experiments/deepseek_v41/tp4/tp4_target.py --stage \$R/stages/rank0 --stage \$R/stages/rank1 --stage \$R/stages/rank2 --stage \$R/stages/rank3 --serve $REL/serve.new --output \$R/target.json >&2; cat \$R/target.json" > /tmp/ar-target.json; python3 -c "import json,sys; json.load(open('/tmp/ar-target.json'))" || { echo "bad target" >&2; exit 1; }
  # 3. stop, swap serve + target on every host, env file, recreate, start
  act bash "$TP4/tp4.sh" "$CONF" stop >/dev/null
  for h in spark-2a59 spark-33bb spark-bc70 spark-c4e4; do
    ssh -o BatchMode=yes null@$h "mv $REL/serve.new $REL/serve && cat > $REL/target.json && sha256sum $REL/target.json | cut -c1-16" < /tmp/ar-target.json
  done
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

case "${1:-all}" in
  build) build ;; release) release ;; all) build; release ;;
  *) echo "usage: redeploy.sh build|release|all" >&2; exit 2 ;;
esac
