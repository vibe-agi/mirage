#!/usr/bin/env bash
# Four-host TP4 group of mirage_deepseek_v41_serve (docs/plans/deepseek-v41-tp4-dspark.md):
# rank 0 on HOSTS[0] behind the frontend, ranks 1-3 following over the
# session star. Runs on the controller; every host action is
# `ssh SSH_USER@HOST`. CONF is rendered from the cluster file
# (mirage_cluster.py render; CLUSTER.md): no host, user, path or address is
# named here. Only containers/units named after GENERATION are created,
# started, stopped or removed; a previous deployment (CURRENT_*) is only
# stopped (cutover) and started (rollback).
#
#   tp4.sh CONF preflight   read-only: files, NCCL, RDMA devices, reachability, Rule H per rank
#   tp4.sh CONF prepare     write the generation files into RELEASE_DIR on every host
#   tp4.sh CONF create      docker create the four rank containers (refuses existing names)
#   tp4.sh CONF cutover     stop today's TP2xPP2 unit and containers (kept intact)
#   tp4.sh CONF start       drop caches, start ranks 3, 2, 1, then the frontend unit (rank 0)
#   tp4.sh CONF status      unit, containers, loaded NCCL, MemAvailable, health
#   tp4.sh CONF stop        stop the TP4 unit and containers
#   tp4.sh CONF rollback    stop TP4, then start today's containers (r3, r2, r1) and frontend unit
#   tp4.sh CONF remove      docker rm the stopped TP4 containers (needs approval: a deletion)
# DRY_RUN=1 prints every host command instead of running it (read-only
# queries still run so the printed commands are complete).
set -euo pipefail

usage() { sed -n '2,20p' "$0" >&2; exit 2; }
[ $# -eq 2 ] || usage
CONF=$1
COMMAND=$2
# shellcheck source=/dev/null
source "$CONF"
EXTRA_RANK_ENV=("${EXTRA_RANK_ENV[@]:-}")  # optional per-rank env (autoresearch: e.g. MIRAGE_RUNTIME_STEP_TIMING=2)
# Resident 1M-position banks per rank = the frontend's concurrent sessions. The
# serve pins the count (M5: 3; the pre-M5 serve/stages: 4), so the conf names the
# deployment's value; default = the M5 stages.
RESIDENT_STATES=${RESIDENT_STATES:-3}
# Prefill scheduling: "adaptive" shrinks a prefill's chunk while other sessions
# decode (~1.5 s of work, <= 1024 tokens) so a cold long prompt does not stall
# them for a whole 32K quantum; "fixed" = the quantum always. QUEUE_S: how long
# a request waits for a free bank before "queue deadline exceeded".
PREFILL_SCHEDULING=${PREFILL_SCHEDULING:-adaptive}
# adaptive only: a fixed chunk while others decode (empty = the frontend's own
# ~1.5 s / <= 1024-token rule; at long contexts a chunk's fixed cost dominates,
# so larger chunks keep the long prompt's TTFT close to uncontended).
PREFILL_CONTENDED_QUANTUM=${PREFILL_CONTENDED_QUANTUM:-4096}
QUEUE_S=${QUEUE_S:-600}
# Optional extra docker --mount specs for every rank container (the only
# writable path otherwise is the 256 MB /tmp tmpfs). The M1 main_hidden trace
# (docs/plans/deepseek-v41-dspark-m1-trace.md) uses one writable bind mount:
#   EXTRA_RANK_MOUNTS=("type=bind,src=$WORK_ROOT/mirage-tp4/trace,dst=$WORK_ROOT/mirage-tp4/trace")
# The source directory must exist on every host (docker create refuses a
# missing bind source) and be writable by uid 1000.
EXTRA_RANK_MOUNTS=("${EXTRA_RANK_MOUNTS[@]:-}")
for name in GENERATION SSH_USER RELEASE_DIR IMAGE NCCL_LIB_DIR NCCL_LIB_SHA256 PORT SERVER_ADDR UNIT \
            FRONTEND_RUNTIME_DIR TOKENIZER API_KEY_FILE NCCL_SOCKET_IFNAME NCCL_IB_HCA NCCL_IB_SUBNET_PREFIX_LEN; do
  [ -n "${!name:-}" ] || { echo "tp4: $name is not set in $CONF (render it from the cluster file: mirage_cluster.py render)" >&2; exit 2; }
done
# Optional: a previous deployment to stop at cutover and start at rollback.
CURRENT_UNIT=${CURRENT_UNIT:-} CURRENT_FRONTEND=${CURRENT_FRONTEND:-}
CURRENT_CONTAINERS=("${CURRENT_CONTAINERS[@]:-}")
[ ${#HOSTS[@]} -eq 4 ] && [ ${#STAGES[@]} -eq 4 ] && [ ${#LEADER_ADDR[@]} -eq 4 ] && [ ${#FOLLOWER_ADDR[@]} -eq 4 ] ||
  { echo "tp4: HOSTS, STAGES, LEADER_ADDR, FOLLOWER_ADDR need four entries" >&2; exit 2; }
[ "${PIPELINE_STAGES:-1}" = 1 ] ||
  { echo "tp4: $CONF is stage ${PIPELINE_STAGE:-?} of ${PIPELINE_STAGES} pipeline stages; this launcher runs one TP4 group (plan A2 adds pipelines)" >&2; exit 2; }
[ "$(printf '%s\n' "${HOSTS[@]}" | sort -u | wc -l)" -eq 4 ] ||
  { echo "tp4: HOSTS repeat a host; virtual ranks (fewer than four machines) are plan A3" >&2; exit 2; }
DRY_RUN=${DRY_RUN:-0}
HERE=$(cd "$(dirname "$0")" && pwd)

container() { echo "mirage-$GENERATION-r$1"; }
squote() { local s=${1//\'/\'\\\'\'}; printf "'%s'" "$s"; }  # one shell word, pasteable
# The words as one command line for the remote bash (plain words stay readable).
quote() {
  local word
  for word in "$@"; do
    if [[ $word =~ ^[A-Za-z0-9_./=:,+@%^-]+$ ]]; then printf '%s ' "$word"; else printf '%s ' "$(squote "$word")"; fi
  done
}
# query HOST CMD...: read-only, always runs.
query() { local host=$1; shift; ssh -o BatchMode=yes "$SSH_USER@$host" "$(quote "$@")"; }
# act HOST CMD...: changes host state; printed under DRY_RUN=1.
act() {
  local host=$1; shift
  if [ "$DRY_RUN" = 1 ]; then echo "ssh $SSH_USER@$host $(squote "$(quote "$@")")"; return 0; fi
  ssh -o BatchMode=yes "$SSH_USER@$host" "$(quote "$@")"
}
# act_stdin HOST FILE CMD...: as act, with FILE on stdin.
act_stdin() {
  local host=$1 input=$2; shift 2
  if [ "$DRY_RUN" = 1 ]; then echo "ssh $SSH_USER@$host $(squote "$(quote "$@")") < $input"; return 0; fi
  ssh -o BatchMode=yes "$SSH_USER@$host" "$(quote "$@")" < "$input"
}
fail() { echo "tp4: $*" >&2; exit 1; }

# ---- preflight ---------------------------------------------------------------
# One rank's read-only host check (python3 on the host, script on stdin).
rank_check_py() {
  cat <<'PY'
import hashlib, json, os, subprocess, sys
release, stage, nccl, nccl_sha, rank, image = sys.argv[1:7]
rank = int(rank)
bad = []
def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""): h.update(chunk)
    return h.hexdigest()
for name in ["serve", "target.json", "peer.key", "seccomp.json"] + (["mirage-model-server"] if rank == 0 else []):
    if not os.path.isfile(os.path.join(release, name)): bad.append("missing " + os.path.join(release, name))
if os.path.isfile(os.path.join(release, "peer.key")):
    st = os.stat(os.path.join(release, "peer.key"))
    if st.st_size != 32 or st.st_mode & 0o077: bad.append("peer.key must be 32 bytes, mode 600")
for name in ["activation.json", "tp4-profile.json", "memory-budget.json", "mounts.json", "binding.json",
             "control.json", "model/model.index.json", "model/plan.json"]:
    if not os.path.isfile(os.path.join(stage, name)): bad.append("missing stage file " + name)
lib = os.path.join(nccl, "libnccl.so.2.30.7")
if not os.path.isfile(lib) or sha(lib) != nccl_sha: bad.append("patched NCCL missing or sha256 differs: " + lib)
if os.path.realpath(os.path.join(nccl, "libnccl.so.2")) != os.path.realpath(lib): bad.append("libnccl.so.2 does not name 2.30.7")
for dev in ["rdma_cm", "uverbs0", "uverbs1", "uverbs2", "uverbs3"]:
    if not os.path.exists("/dev/infiniband/" + dev): bad.append("missing /dev/infiniband/" + dev)
if subprocess.run(["docker", "image", "inspect", image], capture_output=True).returncode: bad.append("image missing")
# Mount sources named by the stage (Expert pack; Engram shards on rank 0).
try:
    for m in json.load(open(os.path.join(stage, "mounts.json")))["mounts"]:
        src = m["source"]
        if not os.path.isfile(src) or os.path.getsize(src) != m["bytes"]: bad.append("mount source differs: " + src)
except Exception as e:
    bad.append("mounts.json unreadable: %s" % e)
# Rule H of this rank, from its profile, against this host now.
meminfo = dict(l.split(":", 1) for l in open("/proc/meminfo"))
total = int(meminfo["MemTotal"].split()[0]) * 1024
avail = int(meminfo["MemAvailable"].split()[0]) * 1024
try:
    p = json.load(open(os.path.join(stage, "tp4-profile.json")))
    rh, t = p["rule_h"], p["totals"]
    print("rule_h mem_total=%d (host %d) floor=%d external=%d available=%d fixed_steady=%d expert_slots=%d+%d "
          "arena=%d headroom=%d ceiling=%d floor_mem_available=%d" % (
          rh["mem_total_bytes"], total, rh["os_floor_bytes"], rh["external_baseline_bytes"], rh["available_bytes"],
          rh["fixed_steady_state_bytes"], rh["expert_slots"], rh["stream_slots"], rh["expert_arena_bytes"],
          rh["headroom_bytes"], rh["cuda_uma_ceiling_bytes"], t["mem_available_floor_bytes"]))
    if total < rh["mem_total_bytes"]: bad.append("host MemTotal below the profile's")
    if rh["expert_slots"] != 15360 and p.get("full_expert_residency", True): bad.append("profile does not hold all 15,360 blocks")  # A4: paged profiles hold fewer
except Exception as e:
    bad.append("tp4-profile.json unreadable: %s" % e)
print("mem_available_now=%d (%.1f GiB)" % (avail, avail / 2**30))
print("target_sha256=" + (sha(os.path.join(release, "target.json")) if os.path.isfile(os.path.join(release, "target.json")) else "-"))
print("serve_sha256=" + (sha(os.path.join(release, "serve")) if os.path.isfile(os.path.join(release, "serve")) else "-"))
for b in bad: print("PROBLEM " + b)
sys.exit(1 if bad else 0)
PY
}

preflight() {
  local problems=0 r host stage
  for r in 0 1 2 3; do
    host=${HOSTS[$r]} stage=${STAGES[$r]}
    echo "== rank $r $host"
    # Release files, the stage, the patched NCCL, the four uverbs devices.
    local out
    out=$(rank_check_py | query "$host" python3 - "$RELEASE_DIR" "$stage" "$NCCL_LIB_DIR" "$NCCL_LIB_SHA256" "$r" "$IMAGE" 2>&1) || problems=1
    echo "$out"
    grep -q '^PROBLEM' <<<"$out" && problems=1
    # TP4 containers must not exist yet for create; a running one is reported.
    query "$host" docker ps -a --filter "name=^$(container "$r")\$" --format '{{.Names}} {{.Status}}' || true
  done
  # Session-star reachability: rank 0 <-> rank r on the configured addresses.
  for r in 1 2 3; do
    echo "== link rank 0 ${LEADER_ADDR[$r]} <-> rank $r ${FOLLOWER_ADDR[$r]}"
    query "${HOSTS[0]}" ip route get "${FOLLOWER_ADDR[$r]}" from "${LEADER_ADDR[$r]}" || problems=1
    query "${HOSTS[0]}" ping -c 3 -W 2 -I "${LEADER_ADDR[$r]}" "${FOLLOWER_ADDR[$r]}" | tail -2 || problems=1
    query "${HOSTS[$r]}" ping -c 3 -W 2 -I "${FOLLOWER_ADDR[$r]}" "${LEADER_ADDR[$r]}" | tail -2 || problems=1
    query "${HOSTS[$r]}" sh -c "! ss -ltn | grep -E ':(${PORT}|$((PORT + 1))) '" || { echo "port $PORT/$((PORT + 1)) in use on ${HOSTS[$r]}"; problems=1; }
  done
  [ $problems -eq 0 ] && echo "preflight PASS" || fail "preflight found problems (above)"
}

# ---- prepare: generation files in RELEASE_DIR ---------------------------------
# tp4-ring.env with the cluster's lines (each must occur once in the template).
ring_env_render() {
  python3 "$HERE/mirage_cluster.py" ring-env "$HERE/tp4-ring.env" \
    --nccl-ib-hca "$NCCL_IB_HCA" --nccl-socket-ifname "$NCCL_SOCKET_IFNAME" \
    --nccl-ib-subnet-prefix-len "$NCCL_IB_SUBNET_PREFIX_LEN"
}
prepare() {
  local nonce r host target_sha="" sha
  for r in 0 1 2 3; do
    sha=$(query "${HOSTS[$r]}" sha256sum "$RELEASE_DIR/target.json" | cut -d' ' -f1)
    [ -z "$target_sha" ] && target_sha=$sha
    [ "$sha" = "$target_sha" ] || fail "target.json differs on ${HOSTS[$r]}"
  done
  nonce=$(python3 -c 'import secrets; print(secrets.token_hex(32))')
  echo "deployment (target sha256) $target_sha, operator nonce $nonce"
  local ring_env
  ring_env=$(mktemp)
  ring_env_render > "$ring_env"
  for r in 0 1 2 3; do
    host=${HOSTS[$r]}
    act_stdin "$host" "$ring_env" sh -c "umask 022 && cat > $(printf %q "$RELEASE_DIR/tp4-ring.env")"
    act "$host" sh -c "umask 022 && printf '%s\n' $nonce > $(printf %q "$RELEASE_DIR/operator-nonce") && printf '%s\n' $target_sha > $(printf %q "$RELEASE_DIR/deployment")"
  done
  # Rank 0: the frontend (today's shape) and its backend wrapper.
  local config
  config=$(python3 - "$RELEASE_DIR" "$FRONTEND_RUNTIME_DIR" "$TOKENIZER" "$API_KEY_FILE" "$SERVER_ADDR" \
           "$CURSOR_QUANTUM" "$CURSOR_DUTY_PERCENT" "$RESIDENT_STATES" "$PREFILL_SCHEDULING" "$QUEUE_S" "$PREFILL_CONTENDED_QUANTUM" <<'PY'
import json, sys
release, runtime, tokenizer, api_key, address, quantum, duty, banks, scheduling, queue_s, contended = sys.argv[1:12]
print(json.dumps({
    "argv": [runtime + "/ld-linux-aarch64.so.1", "--inhibit-cache", "--library-path", runtime,
             release + "/mirage-model-server"],
    "environment": {
        "LANG": "C", "PATH": "/usr/bin:/bin", "SERVER_ADDR": address, "MIRAGE_FRONTEND": "deepseek-v4.1",
        "MIRAGE_BACKEND": release + "/attach-tp4", "MIRAGE_TOKENIZER": tokenizer,
        "MIRAGE_CURSOR_BACKEND": "1", "MIRAGE_CURSOR_MAX_ACTIVE": banks, "MIRAGE_CURSOR_JOINT_ROWS": "0",
        "MIRAGE_CURSOR_PREFILL_SCHEDULING": scheduling, "MIRAGE_CURSOR_QUANTUM": quantum,
        "MIRAGE_CURSOR_PREFILL_DUTY_PERCENT": duty, "MIRAGE_CURSOR_READY_S": "1800",
        "MIRAGE_CURSOR_QUEUE_S": queue_s, "MIRAGE_CURSOR_OPERATION_S": "3600", "MIRAGE_CURSOR_REQUEST_S": "3600",
        "MIRAGE_CURSOR_CANCEL_S": "3601", "MIRAGE_CURSOR_SHUTDOWN_S": "5",
        "MIRAGE_API_KEY": {"from_file": api_key},
        **({"MIRAGE_CURSOR_PREFILL_CONTENDED_QUANTUM": contended} if contended and scheduling == "adaptive" else {})},
    "secret_env_names": ["MIRAGE_API_KEY"]}, indent=1, sort_keys=True))
PY
)
  local tmp
  tmp=$(mktemp)
  printf '%s\n' "$config" > "$tmp"
  act_stdin "${HOSTS[0]}" "$tmp" sh -c "umask 077 && cat > $(printf %q "$RELEASE_DIR/frontend-config.json")"
  cat > "$tmp" <<PY
import json,os,pathlib
p=pathlib.Path(__file__).parent
c=json.loads((p/"frontend-config.json").read_text())
e={k:(pathlib.Path(v["from_file"]).read_text().strip() if isinstance(v,dict) else v) for k,v in c["environment"].items()}
os.execve(c["argv"][0],c["argv"],e)
PY
  act_stdin "${HOSTS[0]}" "$tmp" sh -c "umask 022 && cat > $(printf %q "$RELEASE_DIR/frontend.py")"
  printf '#!/usr/bin/python3\nimport os\nos.execv("/usr/bin/docker", ["docker","start","--attach","--interactive",%s])\n' \
    "'$(container 0)'" > "$tmp"
  act_stdin "${HOSTS[0]}" "$tmp" sh -c "umask 022 && cat > $(printf %q "$RELEASE_DIR/attach-tp4") && chmod 755 $(printf %q "$RELEASE_DIR/attach-tp4")"
  rm -f "$tmp" "$ring_env"
}

# ---- create: one container per rank -------------------------------------------
rank_argv() {  # rank -> the docker create argv on stdout (one word per line)
  local r=$1 host=${HOSTS[$1]} stage=${STAGES[$1]} locals peers ports deployment nonce
  deployment=$(query "$host" cat "$RELEASE_DIR/deployment")
  nonce=$(query "$host" cat "$RELEASE_DIR/operator-nonce")
  if [ "$r" = 0 ]; then
    locals="${LEADER_ADDR[1]},${LEADER_ADDR[2]},${LEADER_ADDR[3]}"
    peers="${FOLLOWER_ADDR[1]},${FOLLOWER_ADDR[2]},${FOLLOWER_ADDR[3]}"
    ports="$PORT,$PORT,$PORT"
  else
    locals=${FOLLOWER_ADDR[$r]} peers=${LEADER_ADDR[$r]} ports=$PORT
  fi
  local -a argv=(docker create --pull=never "--name=$(container "$r")" "--label=mirage.tp4=$GENERATION")
  [ "$r" = 0 ] && argv+=(--interactive)
  argv+=(--network=host --gpus=all --read-only --user 1000:1000 --memory=110g --memory-swap=110g
         --cap-drop=ALL --security-opt=no-new-privileges "--security-opt=seccomp=$RELEASE_DIR/seccomp.json"
         --ulimit memlock=-1:-1 --ulimit nofile=65536:65536 --shm-size=256m --tmpfs /tmp:rw,size=256m
         --mount "type=bind,src=$stage,dst=$stage,readonly"
         --mount "type=bind,src=$RELEASE_DIR,dst=$RELEASE_DIR,readonly"
         --mount "type=bind,src=$NCCL_LIB_DIR,dst=/opt/tp4-nccl/lib,readonly")
  # The stage's mounts.json: Expert pack (and rank 0's Engram shards) onto
  # their placeholders inside the stage.
  local mount
  while IFS= read -r mount; do argv+=(--mount "$mount"); done < <(query "$host" python3 -c '
import json, sys, os
stage = sys.argv[1]
for m in json.load(open(os.path.join(stage, "mounts.json")))["mounts"]:
    print("type=bind,src=%s,dst=%s,readonly" % (m["source"], os.path.join(stage, m["target"])))' "$stage")
  local lib
  for lib in /etc/libibverbs.d /usr/lib/aarch64-linux-gnu/libibverbs /usr/lib/aarch64-linux-gnu/libibverbs.so.1 \
             /usr/lib/aarch64-linux-gnu/librdmacm.so.1 /usr/lib/aarch64-linux-gnu/libnl-3.so.200 \
             /usr/lib/aarch64-linux-gnu/libnl-route-3.so.200 /usr/lib/aarch64-linux-gnu/libmlx5.so.1.24.50.0; do
    argv+=(--mount "type=bind,src=$lib,dst=$lib,readonly")
  done
  for mount in "${EXTRA_RANK_MOUNTS[@]}"; do [ -n "$mount" ] && argv+=(--mount "$mount"); done
  argv+=(--device=/dev/infiniband/rdma_cm --device=/dev/infiniband/uverbs0 --device=/dev/infiniband/uverbs1
         --device=/dev/infiniband/uverbs2 --device=/dev/infiniband/uverbs3
         "--env-file=$RELEASE_DIR/tp4-ring.env")
  local env
  for env in "MIRAGE_V41_TP_WORLD=4" "MIRAGE_V41_TP_RANK=$r" "MIRAGE_TARGET_MANIFEST=$RELEASE_DIR/target.json" \
             "MIRAGE_SESSION_RESIDENT_STATES=$RESIDENT_STATES" "MIRAGE_V41_RESIDENT_STATES=$RESIDENT_STATES" MIRAGE_SESSION_SIDE_SLOTS=0 \
             MIRAGE_SESSION_AUX_POSITIONS=0 MIRAGE_V41_CURSOR_STDIO=1 MIRAGE_V4_SAMPLER_EAGER=1 \
             MIRAGE_V41_LOOKAHEAD=0 MIRAGE_V41_PREFILL_LOOKAHEAD=0 MIRAGE_V41_CED=1 MIRAGE_V41_PREFILL_OVERLAP=1 \
             MIRAGE_V41_JOINT_ROWS=0 MIRAGE_V41_SPECULATE=0 MIRAGE_V41_NVFP4_PAIRED_GATHERED_QUANT=0 \
             MIRAGE_V41_EXPERT_BACKEND=mxfp4 MIRAGE_V41_SHARED_SPLIT=0 MIRAGE_TP2_ACTIVATION_DEADLINE_S=1800 \
             "${EXTRA_RANK_ENV[@]}"; do
    [ -n "$env" ] && argv+=(--env "$env")
  done
  argv+=("--entrypoint=$RELEASE_DIR/serve" "$IMAGE" "$stage/activation.json" --serve-session
         --cluster "$locals" "$peers" "$ports" "$RELEASE_DIR/peer.key" "$deployment" "$nonce")
  printf '%s\n' "${argv[@]}"
}
create() {
  local r
  for r in 3 2 1 0; do
    local -a argv=()
    mapfile -t argv < <(rank_argv "$r")
    query "${HOSTS[$r]}" docker ps -a --filter "name=^$(container "$r")\$" --format '{{.Names}}' | grep -q . &&
      fail "$(container "$r") already exists on ${HOSTS[$r]}"
    act "${HOSTS[$r]}" "${argv[@]}"
    # Record the exact argv next to the release (no secrets: the key is a path).
    local tmp
    tmp=$(mktemp)
    python3 -c 'import json,sys; print(json.dumps({"host":sys.argv[1],"rank":int(sys.argv[2]),"argv":sys.argv[3:]},indent=1))' \
      "${HOSTS[$r]}" "$r" "${argv[@]}" > "$tmp"
    act_stdin "${HOSTS[$r]}" "$tmp" sh -c "cat > $(printf %q "$RELEASE_DIR/launch-r$r.json")"
    rm -f "$tmp"
  done
}

# ---- lifecycle -------------------------------------------------------------------
current_running() {  # true if any part of the previous deployment runs
  local item host name
  [ -n "$CURRENT_UNIT" ] && query "${HOSTS[0]}" systemctl --user is-active --quiet "$CURRENT_UNIT" && return 0
  for item in "${CURRENT_CONTAINERS[@]}"; do
    [ -n "$item" ] || continue
    host=${item%%:*} name=${item#*:}
    [ "$(query "$host" docker inspect -f '{{.State.Running}}' "$name" 2>/dev/null || echo false)" = true ] && return 0
  done
  return 1
}
cutover() {
  local item
  [ -n "$CURRENT_UNIT" ] && act "${HOSTS[0]}" systemctl --user stop "$CURRENT_UNIT"
  for item in "${CURRENT_CONTAINERS[@]}"; do [ -n "$item" ] && act "${item%%:*}" docker stop -t 30 "${item#*:}"; done
  return 0
}
dropcache() {  # clean page cache + compaction (host user has no sudo)
  act "$1" docker run --rm --privileged --network none --user 0:0 --entrypoint /bin/sh "$IMAGE" -c \
    'sync; echo 3 > /proc/sys/vm/drop_caches; echo 1 > /proc/sys/vm/compact_memory; grep MemAvailable /proc/meminfo'
}
start() {
  [ "$DRY_RUN" = 1 ] || ! current_running || fail "today's service is running: run 'tp4.sh $CONF cutover' first"
  local r
  for r in 0 1 2 3; do dropcache "${HOSTS[$r]}"; done
  # Followers listen first (rank 0 retries its connects until the activation deadline).
  for r in 3 2 1; do act "${HOSTS[$r]}" docker start "$(container "$r")"; done
  act "${HOSTS[0]}" sh -c "systemctl --user reset-failed $(printf %q "$UNIT") 2>/dev/null || true"
  act "${HOSTS[0]}" systemd-run --user "--unit=$UNIT" --property=Restart=no --property=TimeoutStopSec=15 \
    /usr/bin/python3 -B "$RELEASE_DIR/frontend.py"
  echo "started; readiness takes the full Expert prewarm on every rank (watch: tp4.sh $CONF status)"
}
status() {
  local r host
  query "${HOSTS[0]}" systemctl --user status "$UNIT" --no-pager --lines=5 || true
  for r in 0 1 2 3; do
    host=${HOSTS[$r]}
    echo "== rank $r $host $(container "$r")"
    query "$host" sh -c "docker inspect -f '{{.State.Status}} pid={{.State.Pid}} started={{.State.StartedAt}}' $(container "$r") 2>&1;
      pid=\$(docker inspect -f '{{.State.Pid}}' $(container "$r") 2>/dev/null || echo 0);
      [ \"\$pid\" != 0 ] && echo \"nccl_mapped=\$(grep -o '/[^ ]*libnccl[^ ]*' /proc/\$pid/maps 2>/dev/null | sort -u | tr '\n' ' ')\";
      grep MemAvailable /proc/meminfo;
      docker logs --tail 6 $(container "$r") 2>&1 | grep -v -i -E 'key|token|secret'" || true
  done
  query "${HOSTS[0]}" curl --noproxy '*' -s -m 5 "http://$SERVER_ADDR/healthz" || true
  echo
}
stop() {
  act "${HOSTS[0]}" sh -c "systemctl --user stop $(printf %q "$UNIT") 2>/dev/null || true"
  local r
  for r in 0 1 2 3; do act "${HOSTS[$r]}" sh -c "docker stop -t 30 $(container "$r") 2>/dev/null || true"; done
}
rollback() {
  [ -n "${CURRENT_CONTAINERS[0]}" ] && [ -n "$CURRENT_UNIT" ] && [ -n "$CURRENT_FRONTEND" ] ||
    fail "no standing previous deployment in this conf; roll back with autoresearch/redeploy.sh restore SNAPSHOT"
  stop
  local item host name i
  # Today's recipe (docs/reports/2026-10-21-four-spark-handoff.md): r3, r2, r1, then the frontend.
  for i in 3 2 1; do
    for item in "${CURRENT_CONTAINERS[@]}"; do
      name=${item#*:} host=${item%%:*}
      [ "${name##*-r}" = "$i" ] && act "$host" docker start "$name"
    done
  done
  act "${HOSTS[0]}" sh -c "systemctl --user reset-failed $(printf %q "$CURRENT_UNIT") 2>/dev/null || true"
  act "${HOSTS[0]}" systemd-run --user "--unit=$CURRENT_UNIT" --property=Restart=no --property=TimeoutStopSec=15 \
    /usr/bin/python3 -B "$CURRENT_FRONTEND"
}
remove() {
  local r
  for r in 0 1 2 3; do
    [ "$(query "${HOSTS[$r]}" docker inspect -f '{{index .Config.Labels "mirage.tp4"}}' "$(container "$r")")" = "$GENERATION" ] ||
      fail "$(container "$r") on ${HOSTS[$r]} is not this generation's container"
    act "${HOSTS[$r]}" docker rm "$(container "$r")"
  done
}

case "$COMMAND" in
  preflight) preflight ;;
  prepare) prepare ;;
  create) create ;;
  cutover) cutover ;;
  start) start ;;
  status) status ;;
  stop) stop ;;
  rollback) rollback ;;
  remove) remove ;;
  *) usage ;;
esac
