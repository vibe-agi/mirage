#!/bin/bash
# Deploy and redeploy the TP4 service (one TP4 group, or a pipeline of two: PIPELINE_STAGES in CONF).
#
#   redeploy.sh install        first deployment of a cluster (what `mirage_cluster.py deploy` runs): release dir on
#                              every host (peer.key, seccomp.json; on rank 0 the frontend from BOOTSTRAP_WORK),
#                              the serve + tokenizer over the ring, the per-stage targets, tp4.sh prepare/create/start,
#                              wait for /healthz. Refuses when a container of this generation exists. DRY_RUN=1 prints.
#   redeploy.sh build          sync this tree to BUILD_HOST:BUILD_TREE (gz patch) and build the serve
#   redeploy.sh release        copy the new serve to every host's release dir, write + distribute the target(s),
#                              recreate the containers (tp4.sh prepare/create), restart, wait for /healthz
#   redeploy.sh all            build + release
#   redeploy.sh restart        same serve + target, containers recreated from CONF (env or mount change), restart
#   redeploy.sh snapshot NAME  save every host's serve, target(s), stage activation/profile and (rank 0) the conf
#   redeploy.sh restore NAME   roll back to snapshot NAME: its serve + target(s) + conf, same stages (refuses otherwise)
#   redeploy.sh complete-conf FILE  add the cluster keys an older conf lacks (restore does this), from CONF
#
# The stages (packages/activations) are untouched: only the serve binary, the target(s) and tp4-ring.env change.
# Every host, path and address comes from CONF (rendered from the cluster file: mirage_cluster.py render).
# Targets: RELEASE_DIR/target.json (one stage) or target-s0.json + target-s1.json (a pipeline), from the stage
# views TARGET_STAGES/rank<r> resp. TARGET_STAGES/s<s>/rank<r> on BUILD_HOST (build-packages writes them).
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); TP4=$HERE/..; ROOT=$(cd "$TP4/../../../.." && pwd)
CONF=${CONF:-$TP4/ops/production.conf}
# shellcheck source=/dev/null
source "$CONF"
for name in GENERATION SSH_USER RELEASE_DIR UNIT SERVER_ADDR BUILD_HOST BUILD_TREE SNAPSHOT_DIR PERSIST_DIR \
            TARGET_STAGES TARGET_WORK_DIR; do
  [ -n "${!name:-}" ] || { echo "redeploy: $name is not set in $CONF (re-render it from the cluster file)" >&2; exit 2; }
done
P=${PIPELINE_STAGES:-1}
N=$((4 * P))
[ ${#HOSTS[@]} -eq $N ] && [ ${#STAGES[@]} -eq $N ] || { echo "redeploy: HOSTS/STAGES need $N entries" >&2; exit 2; }
REL=$RELEASE_DIR
# ORDERED: the processes start in a fixed order with no restart policies (a pipeline, A2; virtual ranks with the
# socket collective, A3): siblings activating together on one host break Rule H's collectives measurement.
ORDERED=0; { [ "$P" = 2 ] || [ "${COLLECTIVE:-nccl}" != nccl ]; } && ORDERED=1
BC=$SSH_USER@$BUILD_HOST
SRC=$BUILD_TREE/src
GEN=$GENERATION
DRY_RUN=${DRY_RUN:-0}
CLUSTER_CONF=$CONF  # the cluster keys a snapshot's (older) conf may lack are taken from here
act() { echo "+ $*" >&2; "$@"; }
on() { local h=$1; shift; ssh -o BatchMode=yes "$SSH_USER@$h" "$@"; }  # on HOST CMD (reads; and state outside install)
# do_on HOST CMD: a state change; printed instead under DRY_RUN=1 (stdin is not read then).
do_on() { local h=$1; shift; if [ "$DRY_RUN" = 1 ]; then echo "ssh $SSH_USER@$h $*"; return 0; fi; on "$h" "$@"; }
container() { if [ "$P" = 1 ]; then echo "mirage-$GEN-r$1"; else echo "mirage-$GEN-s$(($1 / 4))-r$(($1 % 4))"; fi; }
target_file() { if [ "$P" = 1 ]; then echo target.json; else echo "target-s$1.json"; fi; }
uniq_hosts() { printf '%s\n' "${HOSTS[@]}" | awk '!seen[$0]++'; }
WORK=$(mktemp -d); trap 'rm -rf "$WORK"' EXIT

build() {
  # Diff the host tree (last synced HEAD recorded in .synced-head) against this tree, apply as a patch.
  local base; base=$(ssh -o BatchMode=yes $BC "cat $SRC/.synced-head 2>/dev/null || true")
  [ -n "$base" ] || { echo "no $SRC/.synced-head on $BUILD_HOST; set it to the commit the host tree matches" >&2; exit 1; }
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

# ring_copy FILE...: files of $REL on BUILD_HOST to every other host over the ring (a controller uplink can be
# slow, ~10 KB/s here): the hops of SERVE_COPY ("FROM ADDRESS TO", from the cluster file's ring cables); a
# source serves $REL over HTTP on every address it copies from, each destination fetches; sha256 checked.
ring_copy() {
  local f files=("$@") want got hop from addr to serving="" addrs h
  declare -A sha=()
  # DRY_RUN: the files were not copied into $REL (only printed), so there is nothing to hash yet.
  for f in "${files[@]}"; do
    if [ "$DRY_RUN" = 1 ]; then sha[$f]="(dry-run)"; else sha[$f]=$(on "$BUILD_HOST" "sha256sum $REL/$f | cut -d' ' -f1"); fi
  done
  ring_serve() { do_on "$1" "cd $REL && for ip in $2; do nohup timeout 900 python3 -m http.server 47811 --bind \$ip >/dev/null 2>&1 & done; sleep 1"; }
  ring_fetch() { do_on "$1" "curl -sf --noproxy '*' -m 600 -o $REL/$3 http://$2:47811/$3 && chmod 755 $REL/$3 && sha256sum $REL/$3 | cut -d' ' -f1"; }
  for hop in "${SERVE_COPY[@]}"; do read -r from addr to <<<"$hop"
    if [[ " $serving " != *" $from "* ]]; then  # start every address this source copies from
      addrs=$(printf '%s\n' "${SERVE_COPY[@]}" | awk -v f="$from" '$1 == f {print $2}' | tr '\n' ' ')
      ring_serve "$from" "${addrs% }"; serving+=" $from"
    fi
    for f in "${files[@]}"; do
      [ "$DRY_RUN" = 1 ] && { ring_fetch "$to" "$addr" "$f"; continue; }
      got=$(ring_fetch "$to" "$addr" "$f"); [ "$got" = "${sha[$f]}" ] || { echo "copy of $f to $to differs ($got)" >&2; exit 1; }
    done
  done
  for h in $serving; do do_on "$h" "pkill -f 'http.server 4781[1]' || true"; done
  echo "on every host:$(for f in "${files[@]}"; do printf ' %s %.16s' "$f" "${sha[$f]}"; done)" >&2
}

# The new serve from BUILD_TREE (SERVE_PATH on BUILD_HOST: another tree's, for an A/B) as $REL/serve.new everywhere.
copy_serve() {
  local serve=${SERVE_PATH:-}; [ -n "$serve" ] || serve=$(on "$BUILD_HOST" "find $BUILD_TREE/out/native -type f -name mirage_deepseek_v41_serve 2>/dev/null | head -1" </dev/null || true)
  if [ -z "$serve" ] && [ "$DRY_RUN" = 1 ]; then
    # Before bootstrap (or on a fresh build machine) the plan still runs to the end, with a placeholder path.
    serve="$BUILD_TREE/out/native/SERVE-NOT-BUILT-YET/mirage_deepseek_v41_serve"
    echo "# (dry run) no serve in $BUILD_HOST:$BUILD_TREE/out/native yet (bootstrap.py all builds it); placeholder $serve" >&2
  elif [ -z "$serve" ]; then
    echo "serve binary not found in the $BUILD_HOST build tree ($BUILD_TREE/out/native): run bootstrap.py all there" >&2; exit 1
  else
    echo "serve $(on "$BUILD_HOST" "sha256sum $serve | cut -d' ' -f1" </dev/null)" >&2
  fi
  do_on "$BUILD_HOST" "mkdir -p $REL && cp $serve $REL/serve.new && chmod 755 $REL/serve.new"
  ring_copy serve.new "$@"
}

# make_targets SERVE: per stage, the target from the stage views and SERVE (on BUILD_HOST), into $WORK/target-*.
make_targets() {
  local serve=$1 TS=${TS:-$TARGET_STAGES} s views r out
  for ((s = 0; s < P; s++)); do
    views=""; for r in 0 1 2 3; do views+=" --stage $TS/$([ "$P" = 1 ] || echo "s$s/")rank$r"; done
    out=$(target_file "$s")
    if [ "$DRY_RUN" = 1 ]; then echo "ssh $BC tp4_target.py$views --serve $serve --output $TARGET_WORK_DIR/$out"; echo '{}' > "$WORK/$out"; continue; fi
    on "$BUILD_HOST" "set -e; R=$TARGET_WORK_DIR; mkdir -p \$R; mv \$R/$out \$R/$out.prev.\$(date +%s) 2>/dev/null || true; cd $SRC; PYTHONPATH=src:. python3 runtime/experiments/deepseek_v41/tp4/tp4_target.py$views --serve $serve --output \$R/$out >&2; cat \$R/$out" > "$WORK/$out"
    python3 -c "import json,sys; json.load(open(sys.argv[1]))" "$WORK/$out" || { echo "bad target $out" >&2; exit 1; }
  done
}
# put_targets: the targets in $WORK to every host's release dir.
put_targets() {
  local h s out
  while read -r h; do
    for ((s = 0; s < P; s++)); do
      out=$(target_file "$s")
      if [ "$DRY_RUN" = 1 ]; then echo "ssh $SSH_USER@$h cat > $REL/$out < $out"; continue; fi
      on "$h" "cat > $REL/$out && sha256sum $REL/$out | cut -c1-16" < "$WORK/$out"
    done
  done < <(uniq_hosts)
}

release() {
  copy_serve
  make_targets "$REL/serve.new"
  # stop, swap serve + target(s) on every host, env file, recreate, start
  act bash "$TP4/tp4.sh" "$CONF" stop >/dev/null
  local h
  while read -r h; do on "$h" "mv $REL/serve.new $REL/serve" </dev/null; done < <(uniq_hosts)
  put_targets
  start_group
}

wait_ready() {  # /healthz through rank 0's host (the listen address need not be reachable from here)
  [ "$DRY_RUN" = 1 ] && { echo "# wait for http://$SERVER_ADDR/healthz on ${HOSTS[0]}"; return 0; }
  local i o s
  for i in $(seq 1 80); do
    o=$(on "${HOSTS[0]}" "curl --noproxy '*' -s -m 10 http://$SERVER_ADDR/healthz" </dev/null || true)
    echo "$o" | grep -q '"status":"ok"' && { echo "ready after $((i*15)) s"; return 0; }
    s=$(on "${HOSTS[0]}" "systemctl --user is-active $UNIT" </dev/null || true)
    [ "$s" = failed ] && { echo "unit failed" >&2; on "${HOSTS[0]}" "journalctl --user -u $UNIT -n 8 --no-pager | grep -v -i -E 'key|token|secret|operator_connection' | cut -c1-200" >&2; return 1; }
    sleep 15
  done
  echo "not ready in 20 min" >&2; return 1
}

# Recreate the containers from $CONF around the release dir's serve + target(s) and start them. One stage:
# r3, r2, r1 (restart unless-stopped), then the rank-0/frontend unit. A pipeline: the persistent unit when it is
# installed (its autostart orders the processes), else tp4.sh start; no restart policies (siblings activating
# together break Rule H). Waits for /healthz. The conf in use is kept at HOSTS[0]:PERSIST_DIR/tp4.conf.
start_group() {
  on "${HOSTS[0]}" "mkdir -p $PERSIST_DIR && cat > $PERSIST_DIR/tp4.conf" < "$CONF"
  act bash "$TP4/tp4.sh" "$CONF" remove >/dev/null
  act bash "$TP4/tp4.sh" "$CONF" prepare | grep -o "deployment (target sha256) [0-9a-f]\{16\}"
  act bash "$TP4/tp4.sh" "$CONF" create >/dev/null
  local h r
  if [ "$ORDERED" = 1 ]; then
    if on "${HOSTS[0]}" "systemctl --user cat $UNIT >/dev/null 2>&1" </dev/null; then
      on "${HOSTS[0]}" "systemctl --user reset-failed $UNIT 2>/dev/null; systemctl --user start $UNIT" </dev/null
    else
      act bash "$TP4/tp4.sh" "$CONF" start
    fi
    wait_ready; return
  fi
  # No persistent unit (a test deployment's transient unit is gone once stopped): tp4.sh start owns the start.
  if ! on "${HOSTS[0]}" "systemctl --user cat $UNIT >/dev/null 2>&1" </dev/null; then
    act bash "$TP4/tp4.sh" "$CONF" start
    wait_ready; return
  fi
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

# First deployment: everything a release dir holds, from this tree, BOOTSTRAP_WORK and the build machine.
install() {
  local h existing key_shas sha0="" i
  local -a hosts; mapfile -t hosts < <(uniq_hosts)
  for h in "${hosts[@]}"; do
    existing=$(on "$h" "docker ps -a --filter label=mirage.tp4=$GEN --format '{{.Names}}'" </dev/null || true)
    [ -z "$existing" ] || { echo "redeploy: $GEN is already deployed on $h ($existing): use release or restart" >&2; exit 1; }
  done
  for h in "${hosts[@]}"; do do_on "$h" "mkdir -p $REL" </dev/null; done
  # peer.key: one 32-byte key for every process (made here once; kept when every host already has the same).
  key_shas=$(for h in "${hosts[@]}"; do
    on "$h" "[ -f $REL/peer.key ] && sha256sum $REL/peer.key | cut -d' ' -f1 || echo none" </dev/null; done | sort -u)
  if [ "$key_shas" = none ]; then
    python3 -c 'import os,sys; open(sys.argv[1],"wb").write(os.urandom(32))' "$WORK/peer.key"
    for h in "${hosts[@]}"; do
      if [ "$DRY_RUN" = 1 ]; then echo "ssh $SSH_USER@$h umask 077 && cat > $REL/peer.key < (32 random bytes)"; continue; fi
      on "$h" "umask 077 && cat > $REL/peer.key && chmod 600 $REL/peer.key" < "$WORK/peer.key"
    done
  elif [ "$(wc -l <<<"$key_shas")" -ne 1 ] || [ -z "$key_shas" ]; then
    echo "redeploy: $REL/peer.key differs between hosts (or exists on only some); make them equal or remove them" >&2; exit 1
  fi
  # The rank containers' seccomp policy (pinned Moby default + io_uring).
  python3 "$TP4/mirage_cluster.py" seccomp > "$WORK/seccomp.json"
  for h in "${hosts[@]}"; do
    if [ "$DRY_RUN" = 1 ]; then echo "ssh $SSH_USER@$h cat > $REL/seccomp.json < seccomp.json"; continue; fi
    on "$h" "umask 022 && cat > $REL/seccomp.json" < "$WORK/seccomp.json"
  done
  # Rank 0: the frontend binary and its loader/libc closure (bootstrap's `frontend` step, distributed).
  do_on "${HOSTS[0]}" "cp $BOOTSTRAP_WORK/frontend/mirage-model-server $REL/mirage-model-server && chmod 755 $REL/mirage-model-server" </dev/null
  if [ "$FRONTEND_RUNTIME_DIR" = "$REL/frontend-runtime" ]; then
    do_on "${HOSTS[0]}" "rm -rf $REL/frontend-runtime.new && cp -a $BOOTSTRAP_WORK/frontend-runtime $REL/frontend-runtime.new && rm -rf $REL/frontend-runtime && mv $REL/frontend-runtime.new $REL/frontend-runtime" </dev/null
  fi
  # The serve and (when it lives in the release) the checkpoint's tokenizer, from the build machine over the ring.
  local extra=()
  if [ "$TOKENIZER" = "$REL/tokenizer.json" ]; then
    do_on "$BUILD_HOST" "cp $CHECKPOINT/tokenizer.json $REL/tokenizer.json" </dev/null
    extra=(tokenizer.json)
  fi
  copy_serve "${extra[@]}"
  while read -r h; do do_on "$h" "mv $REL/serve.new $REL/serve" </dev/null; done < <(uniq_hosts)
  make_targets "$REL/serve"
  put_targets
  local dry=(); [ "$DRY_RUN" = 1 ] && dry=(env DRY_RUN=1)
  # Read-only: stage files, NCCL, Rule H per process, star/lane reachability and ports, before anything is created.
  if [ "$DRY_RUN" = 1 ]; then echo "# then: tp4.sh $CONF preflight (read-only; must PASS)"
  else act bash "$TP4/tp4.sh" "$CONF" preflight; fi
  act "${dry[@]}" bash "$TP4/tp4.sh" "$CONF" prepare
  act "${dry[@]}" bash "$TP4/tp4.sh" "$CONF" create
  # One stage: followers restart with docker (the P = 1 autostart only starts rank 0 + the frontend). A pipeline
  # has no restart policies: its autostart orders every process (Rule H).
  local r
  if [ "$ORDERED" = 0 ]; then
    for r in 3 2 1; do do_on "${HOSTS[$r]}" "docker update --restart=unless-stopped $(container "$r") >/dev/null" </dev/null; done
  fi
  act "${dry[@]}" bash "$TP4/tp4.sh" "$CONF" start
  wait_ready
  echo "deployed $GEN ($P stage(s)); gate: mirage_cluster.py gate CLUSTER --out DIR LABEL; persistence: mirage_cluster.py persist"
}

# Roll back to a snapshot: the same stages (activation + profile byte-equal on every host), its serve,
# target(s) and conf. A stage change is not rolled back here: that needs its own snapshot of the stages.
snap_prefix() {  # per-process file names (a host may hold several processes)
  if [ "$P" = 2 ]; then echo "s$(($1 / 4))r$(($1 % 4))-"; elif [ "$ORDERED" = 1 ]; then echo "r$1-"; else echo ""; fi
}
restore() {
  local name=$1 D=$SNAPSHOT_DIR/$1 conf i pre
  for ((i = 0; i < N; i++)); do
    pre=$(snap_prefix "$i")
    on "${HOSTS[$i]}" "set -e; cd $D; S=${STAGES[$i]}
      cmp -s ${pre}activation.json \$S/activation.json && cmp -s ${pre}tp4-profile.json \$S/tp4-profile.json" </dev/null ||
      { echo "${HOSTS[$i]}: snapshot $name missing or its stage files differ from the live stage; not restoring" >&2; exit 1; }
  done
  conf=$(mktemp); on "${HOSTS[0]}" "cat $D/tp4.conf" </dev/null > "$conf" ||
    { echo "snapshot $name has no tp4.conf" >&2; exit 1; }
  complete_conf "$conf"
  CONF=$conf
  act bash "$TP4/tp4.sh" "$CONF" stop >/dev/null
  local h s copies="cp $D/serve $REL/serve"
  for ((s = 0; s < P; s++)); do copies+=" && cp $D/$(target_file "$s") $REL/$(target_file "$s")"; done
  while read -r h; do
    on "$h" "$copies && sha256sum $REL/serve | cut -c1-16" </dev/null
  done < <(uniq_hosts)
  start_group
}
# A snapshot taken before the cluster file names no SSH user, NCCL interface lines or ops paths; the machines
# and paths are the same (restore refuses unless the stages are), so those keys come from the current conf.
CLUSTER_KEYS="PIPELINE_STAGES SSH_USER NCCL_SOCKET_IFNAME NCCL_IB_HCA NCCL_IB_SUBNET_PREFIX_LEN CHECKPOINT BUILD_HOST
  BUILD_TREE BOOTSTRAP_WORK GPU_LOCK GATES_DIR SNAPSHOT_DIR PERSIST_DIR TARGET_STAGES TARGET_WORK_DIR SERVE_COPY"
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
# The pillar's kernel gates (code mutations), on BUILD_HOST with the service stopped. They test the production
# build: GATE_OUT, default SERVE_PATH's out/native (the binary a release copies), else SERVE_TREE/out/native.
# Since KV6 the serve is built in the bootstrap tree, not BUILD_TREE, whose gpu_gate.sh hard-codes that tree's
# out/native (it ran the old binaries). Each line runs as gpu_gate.sh did: the rank image (IMAGE) with the GPU,
# 20 GB, the checkpoint read-only, one at a time under GPU_LOCK, skipped below 22 GiB MemAvailable (a live rank).
# Logs: BUILD_HOST:<out>/../gates/NAME.log. Exit 1 on any failure or skip.
SERVE_TREE=${SERVE_TREE:-/home/null/mirage-q/work/build/mirage}
gates() {
  local out=${GATE_OUT:-} B=backends/deepseek_v41_ffn S=experiments/deepseek_v41/serve rc=0 name cmd remote result
  if [ -z "$out" ] && [ -n "${SERVE_PATH:-}" ]; then out=${SERVE_PATH%%/out/native/*}/out/native; fi
  [ -n "$out" ] || out=$SERVE_TREE/out/native
  local log=${out%/native}/gates
  echo "gates: $BUILD_HOST:$out, image ${IMAGE:7:12}" >&2
  while read -r name cmd; do
    [ -n "$name" ] || continue
    remote="mkdir -p $log; avail=\$(awk '/MemAvailable/{print int(\$2/1048576)}' /proc/meminfo)"
    remote+="; if [ \$avail -lt 22 ]; then echo \"$name SKIP memavail=\${avail}GiB\"; exit 3; fi"
    remote+="; flock $GPU_LOCK timeout \${GATE_TIMEOUT:-1800} docker run --rm --name gate-$name --network none"
    remote+=" --gpus all --memory=20g --user 1000:1000 -e HOME=/tmp -v $out:$out:ro -v $CHECKPOINT:$CHECKPOINT:ro"
    remote+=" -w $out --entrypoint /bin/bash $IMAGE -c $(printf %q "$cmd") > $log/$name.log 2>&1; rc=\$?"
    remote+="; echo \"$name rc=\$rc memavail_before=\${avail}GiB \$(tail -1 $log/$name.log | cut -c1-160)\"; exit \$rc"
    if [ "$DRY_RUN" = 1 ]; then echo "ssh $BC $remote"; continue; fi
    # A failing or skipped line must not end the loop (set -e / pipefail): report it and go on.
    result=$(on "$BUILD_HOST" "$remote" </dev/null 2>&1 | tail -1) || true
    echo "$result"
    echo "$result" | grep -q " rc=0 " || rc=1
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

# Before a stage/release mutation: per process its activation.json and tp4-profile.json (from STAGES; named
# s<s>r<r>-* in a pipeline, where two processes may share a host), per host the release serve and target(s),
# under SNAPSHOT_DIR/<name>/ (never overwritten).
snapshot() {
  local name=$1 r
  if [ "$ORDERED" = 0 ]; then
    for r in 0 1 2 3; do
      on "${HOSTS[$r]}" "set -e; D=$SNAPSHOT_DIR/$name; [ ! -e \$D ] || { echo \"${HOSTS[$r]}: \$D exists\" >&2; exit 1; }; mkdir -p \$D; cp -p ${STAGES[$r]}/activation.json ${STAGES[$r]}/tp4-profile.json $REL/serve $REL/target.json \$D/ && ls \$D | tr '\n' ' ' && echo" </dev/null
    done
  else
    local h i pre
    while read -r h; do
      on "$h" "set -e; D=$SNAPSHOT_DIR/$name; [ ! -e \$D ] || { echo \"$h: \$D exists\" >&2; exit 1; }; mkdir -p \$D; cp -p $REL/serve $(for ((r = 0; r < P; r++)); do printf '%s ' "$REL/$(target_file "$r")"; done)\$D/" </dev/null
    done < <(uniq_hosts)
    for ((i = 0; i < N; i++)); do
      pre=$(snap_prefix "$i")
      on "${HOSTS[$i]}" "set -e; D=$SNAPSHOT_DIR/$name; cp -p ${STAGES[$i]}/activation.json \$D/${pre}activation.json; cp -p ${STAGES[$i]}/tp4-profile.json \$D/${pre}tp4-profile.json" </dev/null
    done
  fi
  on "${HOSTS[0]}" "cat > $SNAPSHOT_DIR/$name/tp4.conf" < "$CONF"
}

case "${1:-all}" in
  install) install ;;
  build) build ;; release) release ;; all) build; release ;;
  restart) act bash "$TP4/tp4.sh" "$CONF" stop >/dev/null; start_group ;;
  gates) gates ;; tests) tests ;; snapshot) snapshot "${2:?snapshot name}" ;; restore) restore "${2:?snapshot name}" ;;
  complete-conf) complete_conf "${2:?conf file}" ;;
  *) echo "usage: redeploy.sh install|build|release|all|gates|tests|snapshot NAME|restore NAME|complete-conf FILE" >&2; exit 2 ;;
esac
