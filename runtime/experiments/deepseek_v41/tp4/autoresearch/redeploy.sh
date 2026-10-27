#!/bin/bash
# Redeploy the TP4 service from the integration tree (autoresearch experiments
# that change serve/collective/kernel code or tp4-ring.env).
#
#   redeploy.sh build          sync this tree to BUILD_HOST:BUILD_TREE (gz patch) and build the serve
#   redeploy.sh release        copy the new serve to every host's release dir, write + distribute the target,
#                              recreate the containers (tp4.sh prepare/create), restart, wait for /healthz
#   redeploy.sh all            build + release
#   redeploy.sh restart        same serve + target, containers recreated from CONF (env or mount change), restart
#   redeploy.sh snapshot NAME  save every host's serve, target.json, stage activation/profile and (rank 0) the conf
#   redeploy.sh restore NAME   roll back to snapshot NAME: its serve + target + conf, same stages (refuses otherwise)
#   redeploy.sh complete-conf FILE  add the cluster keys an older conf lacks (restore does this), from CONF
#
# The stages (packages/activations) are untouched: only the serve binary, target.json and tp4-ring.env change.
# Every host, path and address comes from CONF (rendered from the cluster file: mirage_cluster.py render).
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); TP4=$HERE/..; ROOT=$(cd "$TP4/../../../.." && pwd)
CONF=${CONF:-$TP4/ops/production.conf}
# shellcheck source=/dev/null
source "$CONF"
for name in GENERATION SSH_USER RELEASE_DIR UNIT SERVER_ADDR BUILD_HOST BUILD_TREE SNAPSHOT_DIR PERSIST_DIR \
            TARGET_STAGES TARGET_WORK_DIR; do
  [ -n "${!name:-}" ] || { echo "redeploy: $name is not set in $CONF (re-render it from the cluster file)" >&2; exit 2; }
done
[ ${#HOSTS[@]} -eq 4 ] && [ ${#STAGES[@]} -eq 4 ] || { echo "redeploy: HOSTS/STAGES need four entries" >&2; exit 2; }
REL=$RELEASE_DIR
BC=$SSH_USER@$BUILD_HOST
SRC=$BUILD_TREE/src
GEN=$GENERATION
CLUSTER_CONF=$CONF  # the cluster keys a snapshot's (older) conf may lack are taken from here
act() { echo "+ $*" >&2; "$@"; }
on() { local h=$1; shift; ssh -o BatchMode=yes "$SSH_USER@$h" "$@"; }  # on HOST CMD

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
  ssh -o BatchMode=yes $BC "$BUILD_TREE/build.sh mirage_deepseek_v41_serve ${BUILD_TARGETS:-}" | tail -3
}

release() {
  # SERVE_PATH (on BUILD_HOST): deploy another tree's built serve (A/B of an agent candidate); default BUILD_TREE's.
  local serve=${SERVE_PATH:-}; [ -n "$serve" ] || serve=$(ssh -o BatchMode=yes $BC "find $BUILD_TREE/out/native -type f -name mirage_deepseek_v41_serve | head -1")
  [ -n "$serve" ] || { echo "serve binary not found in the $BUILD_HOST build tree" >&2; exit 1; }
  local sha; sha=$(ssh -o BatchMode=yes $BC "sha256sum $serve | cut -d' ' -f1")
  echo "serve $sha" >&2
  # 1. serve binary to every host over the ring (a controller uplink can be slow,
  #    ~10 KB/s here): the hops of SERVE_COPY ("FROM ADDRESS TO", from the cluster
  #    file's ring cables); a source serves $REL over HTTP on every address it
  #    copies from, each destination fetches; sha256 checked.
  ssh -o BatchMode=yes $BC "cp $serve $REL/serve.new && chmod 755 $REL/serve.new"
  ring_serve() { on "$1" "cd $REL && for ip in $2; do nohup timeout 900 python3 -m http.server 47811 --bind \$ip >/dev/null 2>&1 & done; sleep 1"; }
  ring_fetch() { on "$1" "curl -sf --noproxy '*' -m 600 -o $REL/serve.new http://$2:47811/serve.new && chmod 755 $REL/serve.new && sha256sum $REL/serve.new | cut -d' ' -f1"; }
  local got hop from addr to serving="" addrs h
  for hop in "${SERVE_COPY[@]}"; do read -r from addr to <<<"$hop"
    if [[ " $serving " != *" $from "* ]]; then  # start every address this source copies from
      addrs=$(printf '%s\n' "${SERVE_COPY[@]}" | awk -v f="$from" '$1 == f {print $2}' | tr '\n' ' ')
      ring_serve "$from" "${addrs% }"; serving+=" $from"
    fi
    got=$(ring_fetch "$to" "$addr"); [ "$got" = "$sha" ] || { echo "serve copy to $to differs ($got)" >&2; exit 1; }
  done
  for h in $serving; do on "$h" "pkill -f 'http.server 4781[1]' || true"; done
  echo "serve on every host $sha" >&2
  # 2. new target from the four stages (activations unchanged) and the new serve.
  # BUILD_HOST holds the stages' document views under TARGET_STAGES/rank{r} (m5_rebind_bc70.sh target);
  # TS may be overridden from the environment for one run.
  local TS=${TS:-$TARGET_STAGES}
  ssh -o BatchMode=yes $BC "set -e; R=$TARGET_WORK_DIR; mkdir -p \$R; mv \$R/target.json \$R/target.prev.\$(date +%s).json 2>/dev/null || true; cd $SRC; PYTHONPATH=src:. python3 runtime/experiments/deepseek_v41/tp4/tp4_target.py --stage $TS/rank0 --stage $TS/rank1 --stage $TS/rank2 --stage $TS/rank3 --serve $REL/serve.new --output \$R/target.json >&2; cat \$R/target.json" > /tmp/ar-target.json; python3 -c "import json,sys; json.load(open('/tmp/ar-target.json'))" || { echo "bad target" >&2; exit 1; }
  # 3. stop, swap serve + target on every host, env file, recreate, start
  act bash "$TP4/tp4.sh" "$CONF" stop >/dev/null
  for h in "${HOSTS[@]}"; do
    on "$h" "mv $REL/serve.new $REL/serve && cat > $REL/target.json && sha256sum $REL/target.json | cut -c1-16" < /tmp/ar-target.json
  done
  start_group
}
# Recreate the four rank containers from $CONF around the release dir's serve + target, start r3, r2, r1,
# then the rank-0/frontend unit, wait for /healthz. The conf in use is kept at HOSTS[0]:PERSIST_DIR/tp4.conf.
start_group() {
  on "${HOSTS[0]}" "mkdir -p $PERSIST_DIR && cat > $PERSIST_DIR/tp4.conf" < "$CONF"
  act bash "$TP4/tp4.sh" "$CONF" remove >/dev/null
  act bash "$TP4/tp4.sh" "$CONF" prepare | grep -o "deployment (target sha256) [0-9a-f]\{16\}"
  act bash "$TP4/tp4.sh" "$CONF" create >/dev/null
  local h r
  for h in "${HOSTS[@]}"; do
    on "$h" 'sudo -n sh -c "sync; echo 3 > /proc/sys/vm/drop_caches; echo 1 > /proc/sys/vm/compact_memory"'
  done
  for r in 3 2 1; do
    on "${HOSTS[$r]}" "docker update --restart=unless-stopped mirage-$GEN-r$r >/dev/null; docker start mirage-$GEN-r$r >/dev/null"
  done
  on "${HOSTS[0]}" "systemctl --user reset-failed $UNIT 2>/dev/null; systemctl --user start $UNIT"
  for i in $(seq 1 80); do
    o=$(curl --noproxy '*' -s -m 10 "http://$SERVER_ADDR/healthz" || true)
    echo "$o" | grep -q '"status":"ok"' && { echo "ready after $((i*15)) s"; return 0; }
    s=$(on "${HOSTS[0]}" "systemctl --user is-active $UNIT" || true)
    [ "$s" = failed ] && { echo "unit failed" >&2; on "${HOSTS[0]}" "journalctl --user -u $UNIT -n 8 --no-pager | grep -v -i -E 'key|token|secret|operator_connection' | cut -c1-200" >&2; return 1; }
    sleep 15
  done
  echo "not ready in 20 min" >&2; return 1
}

# Roll back to a snapshot: the same stages (activation + profile byte-equal on every host), its serve,
# target.json and conf. A stage change is not rolled back here: that needs its own snapshot of the stages.
restore() {
  local name=$1 D=$SNAPSHOT_DIR/$1 conf r
  for r in 0 1 2 3; do
    on "${HOSTS[$r]}" "set -e; cd $D; S=${STAGES[$r]}
      cmp -s activation.json \$S/activation.json && cmp -s tp4-profile.json \$S/tp4-profile.json" </dev/null ||
      { echo "${HOSTS[$r]}: snapshot $name missing or its stage files differ from the live stage; not restoring" >&2; exit 1; }
  done
  conf=$(mktemp); on "${HOSTS[0]}" "cat $D/tp4.conf" </dev/null > "$conf" ||
    { echo "snapshot $name has no tp4.conf" >&2; exit 1; }
  complete_conf "$conf"
  CONF=$conf
  act bash "$TP4/tp4.sh" "$CONF" stop >/dev/null
  local h
  for h in "${HOSTS[@]}"; do
    on "$h" "cp $D/serve $REL/serve && cp $D/target.json $REL/target.json && sha256sum $REL/serve | cut -c1-16" </dev/null
  done
  start_group
}
# A snapshot taken before the cluster file names no SSH user, NCCL interface lines or ops paths; the machines
# and paths are the same (restore refuses unless the stages are), so those keys come from the current conf.
CLUSTER_KEYS="PIPELINE_STAGES PIPELINE_STAGE SSH_USER NCCL_SOCKET_IFNAME NCCL_IB_HCA NCCL_IB_SUBNET_PREFIX_LEN BUILD_HOST
  BUILD_TREE GPU_LOCK GATES_DIR SNAPSHOT_DIR PERSIST_DIR TARGET_STAGES TARGET_WORK_DIR SERVE_COPY"
complete_conf() {
  local conf=$1 key added=""
  [ -z "$(tail -c 1 "$conf")" ] || printf '\n' >> "$conf"  # a last line without newline
  for key in $CLUSTER_KEYS; do
    bash -c 'source "$1" >/dev/null 2>&1; declare -p "$2" >/dev/null 2>&1' _ "$conf" "$key" && continue
    grep -E "^$key=" "$CLUSTER_CONF" >> "$conf" || { echo "redeploy: $key missing from $CLUSTER_CONF" >&2; exit 1; }
    added+=" $key"
  done
  [ -z "$added" ] || echo "redeploy: $conf completed from $CLUSTER_CONF:$added" >&2
}
# The pillar's kernel gates (code mutations): on BUILD_HOST with the service
# stopped (gpu_gate.sh skips below 22 GiB MemAvailable). Exit 1 on any failure.
gates() {
  local G=$BUILD_TREE/gpu_gate.sh B=backends/deepseek_v41_ffn S=experiments/deepseek_v41/serve rc=0 line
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
# protocol mutations): on BUILD_HOST via cpu_test.sh (build tree mounted at its
# configured path, source tree for fixtures). Exit 1 on any failure.
tests() {
  local rc=0 line out
  while read -r line; do
    [ -n "$line" ] || continue
    out=$(ssh -n -o BatchMode=yes $BC "$BUILD_TREE/cpu_test.sh $line" 2>&1 | tail -1)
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
# tp4-profile.json (from STAGES), the release serve and target.json, under
# SNAPSHOT_DIR/<name>/ (never overwritten).
snapshot() {
  local name=$1 r
  for r in 0 1 2 3; do
    on "${HOSTS[$r]}" "set -e; D=$SNAPSHOT_DIR/$name; [ ! -e \$D ] || { echo \"${HOSTS[$r]}: \$D exists\" >&2; exit 1; }; mkdir -p \$D; cp -p ${STAGES[$r]}/activation.json ${STAGES[$r]}/tp4-profile.json $REL/serve $REL/target.json \$D/ && ls \$D | tr '\n' ' ' && echo" </dev/null
  done
  on "${HOSTS[0]}" "cat > $SNAPSHOT_DIR/$name/tp4.conf" < "$CONF"
}

case "${1:-all}" in
  build) build ;; release) release ;; all) build; release ;;
  restart) act bash "$TP4/tp4.sh" "$CONF" stop >/dev/null; start_group ;;
  gates) gates ;; tests) tests ;; snapshot) snapshot "${2:?snapshot name}" ;; restore) restore "${2:?snapshot name}" ;;
  complete-conf) complete_conf "${2:?conf file}" ;;
  *) echo "usage: redeploy.sh build|release|all|gates|tests|snapshot NAME|restore NAME|complete-conf FILE" >&2; exit 2 ;;
esac
