#!/usr/bin/env bash
# The TP4 serving processes of mirage_deepseek_v41_serve (docs/plans/deepseek-v41-tp4-dspark.md,
# docs/plans/2026-10-27-tp-world-n.md): one TP4 group (P = 1: rank 0 on HOSTS[0] behind the frontend,
# ranks 1-3 following over the session star) or a pipeline of two TP4 groups (P = 2, A2: stage 0 =
# layers 0-20 with the frontend on its rank 0, stage 1 = layers 20-40; rank r of stage 0 -> rank r of
# stage 1 over one TCP lane each), or, on 1 or 2 machines, one group
# whose machines host several ranks (A3, COLLECTIVE=socket: paged pools, the socket collective, loopback pairs
# on rank 0's machine, follower f on ports PORT + 4 (f - 1) + 0/1/2). Runs on the controller; every host
# action is `ssh SSH_USER@HOST`.
# CONF is rendered from the cluster file (mirage_cluster.py render; CLUSTER.md): no host, user, path or
# address is named here. Per-process arrays are indexed 4*stage+rank. Only containers/units named after
# GENERATION are created, started, stopped or removed; a previous deployment (CURRENT_*) is only
# stopped (cutover) and started (rollback).
#
#   tp4.sh CONF preflight   read-only: files, NCCL, RDMA devices, reachability, ports, Rule H per process
#   tp4.sh CONF prepare     write the generation files into RELEASE_DIR on every host
#   tp4.sh CONF create      docker create every process's container (refuses existing names)
#   tp4.sh CONF cutover     stop the previous deployment's unit and containers (kept intact)
#   tp4.sh CONF start       drop caches; P = 1: ranks 3, 2, 1, then the frontend unit (rank 0);
#                           P = 2: stage 1's four processes, wait until each logs `listening for`,
#                           then stage 0's ranks 3, 2, 1 and the frontend unit; socket: ranks 3, 2, 1
#                           one at a time, each until `Rule H collectives: measured=`, then rank 0
#   tp4.sh CONF status      unit, containers, loaded NCCL, MemAvailable, health
#   tp4.sh CONF stop        stop the unit and every container of this generation
#   tp4.sh CONF rollback    stop, then start the previous deployment's containers (r3, r2, r1) and unit
#   tp4.sh CONF remove      docker rm this generation's stopped containers (needs approval: a deletion)
# DRY_RUN=1 prints every host command instead of running it (read-only
# queries still run so the printed commands are complete).
set -euo pipefail

usage() { sed -n '2,24p' "$0" >&2; exit 2; }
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
# Frontend allocator: glibc gives every thread pool its own 64 MB arenas; the frontend's ~100 MB of live cache
# was spread over nine of them (0.55 GiB resident, 2026-11-11). Empty = glibc's default.
FRONTEND_MALLOC_ARENA_MAX=${FRONTEND_MALLOC_ARENA_MAX-2}
# Container logs (json-file): rank 0's stdout is the frontend's event stream, 0.4 GB a day unrotated.
RANK_LOG_MAX_SIZE=${RANK_LOG_MAX_SIZE:-100m} RANK_LOG_MAX_FILE=${RANK_LOG_MAX_FILE:-3}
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
P=${PIPELINE_STAGES:-1}
case "$P" in
  1|2) ;;
  *) echo "tp4: PIPELINE_STAGES=$P: one TP4 group or a pipeline of two (layer 20 is the only legal boundary)" >&2; exit 2 ;;
esac
N=$((4 * P))  # processes; index 4*stage+rank
[ ${#HOSTS[@]} -eq $N ] && [ ${#STAGES[@]} -eq $N ] && [ ${#LEADER_ADDR[@]} -eq $N ] && [ ${#FOLLOWER_ADDR[@]} -eq $N ] ||
  { echo "tp4: HOSTS, STAGES, LEADER_ADDR, FOLLOWER_ADDR need $N entries (four per stage)" >&2; exit 2; }
if [ "$P" = 2 ]; then
  [ -n "${LANE_PORT:-}" ] && [ "${#LANE_ADDR[@]}" -eq 8 ] ||
    { echo "tp4: a pipeline conf needs LANE_PORT and eight LANE_ADDR (stage 0's four, then stage 1's)" >&2; exit 2; }
fi
SOCKET=0
case "${COLLECTIVE:-nccl}" in
  nccl) ;;
  socket|shm|stream) SOCKET=1; [ "$P" = 1 ] || { echo "tp4: the $COLLECTIVE collective (A3/S2/S4) runs one TP4 group, not a pipeline" >&2; exit 2; } ;;
  *) echo "tp4: COLLECTIVE=$COLLECTIVE: nccl, socket, shm or stream" >&2; exit 2 ;;
esac
for ((s = 0; s < P; s++)); do
  [ "$SOCKET" = 1 ] || [ "$(printf '%s\n' "${HOSTS[@]:$((4 * s)):4}" | sort -u | wc -l)" -eq 4 ] ||
    { echo "tp4: stage $s repeats a host: virtual ranks need COLLECTIVE=socket (render the conf from the cluster file)" >&2; exit 2; }
done
DRY_RUN=${DRY_RUN:-0}
HERE=$(cd "$(dirname "$0")" && pwd)

# container I: process I's container (mirage-GEN-r<r>; a pipeline: mirage-GEN-s<s>-r<r>, two per host on 4 Sparks).
container() { if [ "$P" = 1 ]; then echo "mirage-$GENERATION-r$1"; else echo "mirage-$GENERATION-s$(($1 / 4))-r$(($1 % 4))"; fi; }
stage_port() { echo $((PORT + 10 * $1)); }  # stage s's star: PORT + 10 s (bootstrap) and + 1 (session link)
# follower_port I: the base port of process I's link to its rank 0: the stage's port; socket mode (A3) gives
# every follower f its own base PORT + 4 (f - 1) (+0 bootstrap, +1 session, +2 collective data).
follower_port() { if [ "$SOCKET" = 1 ]; then echo $((PORT + 4 * ($1 % 4 - 1))); else stage_port $(($1 / 4)); fi; }
target_file() { if [ "$P" = 1 ]; then echo target.json; else echo "target-s$1.json"; fi; }  # one per stage
targets() { local s; for ((s = 0; s < P; s++)); do printf '%s ' "$RELEASE_DIR/$(target_file "$s")"; done; }
uniq_hosts() { printf '%s\n' "${HOSTS[@]}" | awk '!seen[$0]++'; }  # every host once, in process order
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
release, stage, nccl, nccl_sha, rank, image, target, banks = sys.argv[1:9]
rank, banks = int(rank), int(banks)  # rank: the process index (0 = the frontend's)
bad = []
def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""): h.update(chunk)
    return h.hexdigest()
for name in ["serve", target, "peer.key", "seccomp.json"] + (["mirage-model-server"] if rank == 0 else []):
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
    pipe = p.get("pipeline") or {"layer_begin": 0, "layer_end": 40}
    blocks = (pipe["layer_end"] - pipe["layer_begin"]) * 384
    if rh["expert_slots"] != blocks and p.get("full_expert_residency", True):  # A4: paged profiles hold fewer
        bad.append("profile does not hold all %d blocks of its layers" % blocks)
    if p.get("resident_states", banks) != banks:
        bad.append("profile has %s resident banks, the conf RESIDENT_STATES=%d" % (p.get("resident_states"), banks))
except Exception as e:
    bad.append("tp4-profile.json unreadable: %s" % e)
print("mem_available_now=%d (%.1f GiB)" % (avail, avail / 2**30))
print("target_sha256=" + (sha(os.path.join(release, target)) if os.path.isfile(os.path.join(release, target)) else "-"))
print("serve_sha256=" + (sha(os.path.join(release, "serve")) if os.path.isfile(os.path.join(release, "serve")) else "-"))
for b in bad: print("PROBLEM " + b)
sys.exit(1 if bad else 0)
PY
}

preflight() {
  local problems=0 i r s host stage port out lead
  for ((i = 0; i < N; i++)); do
    host=${HOSTS[$i]} stage=${STAGES[$i]} s=$((i / 4))
    echo "== $([ "$P" = 1 ] || echo "stage $s ")rank $((i % 4)) $host"
    # Release files, the stage, the patched NCCL, the four uverbs devices.
    out=$(rank_check_py | query "$host" python3 - "$RELEASE_DIR" "$stage" "$NCCL_LIB_DIR" "$NCCL_LIB_SHA256" "$i" "$IMAGE" \
          "$(target_file "$s")" "$RESIDENT_STATES" 2>&1) || problems=1
    echo "$out"
    grep -q '^PROBLEM' <<<"$out" && problems=1
    # TP4 containers must not exist yet for create; a running one is reported.
    query "$host" docker ps -a --filter "name=^$(container "$i")\$" --format '{{.Names}} {{.Status}}' || true
  done
  # Session-star reachability per stage: rank 0 <-> rank r on the configured addresses; the star ports free.
  for ((s = 0; s < P; s++)); do
    lead=$((4 * s)) port=$(stage_port "$s")
    for r in 1 2 3; do
      i=$((lead + r))
      echo "== link$([ "$P" = 1 ] || echo " stage $s") rank 0 ${LEADER_ADDR[$i]} <-> rank $r ${FOLLOWER_ADDR[$i]}"
      query "${HOSTS[$lead]}" ip route get "${FOLLOWER_ADDR[$i]}" from "${LEADER_ADDR[$i]}" || problems=1
      query "${HOSTS[$lead]}" ping -c 3 -W 2 -I "${LEADER_ADDR[$i]}" "${FOLLOWER_ADDR[$i]}" | tail -2 || problems=1
      query "${HOSTS[$i]}" ping -c 3 -W 2 -I "${FOLLOWER_ADDR[$i]}" "${LEADER_ADDR[$i]}" | tail -2 || problems=1
      port=$(follower_port "$i")
      if [ "$SOCKET" = 1 ]; then
        query "${HOSTS[$i]}" sh -c "! ss -ltn | grep -E ':(${port}|$((port + 1))|$((port + 2))) '" || { echo "port $port..$((port + 2)) in use on ${HOSTS[$i]}"; problems=1; }
      else
        query "${HOSTS[$i]}" sh -c "! ss -ltn | grep -E ':(${port}|$((port + 1))) '" || { echo "port $port/$((port + 1)) in use on ${HOSTS[$i]}"; problems=1; }
      fi
    done
  done
  # Pipeline lanes: stage 0 rank r connects to stage 1 rank r (loopback when they share a host).
  if [ "$P" = 2 ]; then
    for r in 0 1 2 3; do
      echo "== lane rank $r ${LANE_ADDR[$r]} -> ${LANE_ADDR[$((4 + r))]}:$LANE_PORT"
      query "${HOSTS[$((4 + r))]}" sh -c "! ss -ltn | grep -E ':${LANE_PORT} '" || { echo "port $LANE_PORT in use on ${HOSTS[$((4 + r))]}"; problems=1; }
      [ "${LANE_ADDR[$r]}" = 127.0.0.1 ] && continue
      query "${HOSTS[$r]}" ping -c 3 -W 2 -I "${LANE_ADDR[$r]}" "${LANE_ADDR[$((4 + r))]}" | tail -2 || problems=1
    done
  fi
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
  # The deployment digest: sha256 of target.json (P = 1), of target-s0.json + target-s1.json (P = 2); the
  # same on every host, as are the operator nonce and peer.key (every process of the deployment shares them).
  local nonce host target_sha="" sha
  local -a hosts
  mapfile -t hosts < <(uniq_hosts)
  for host in "${hosts[@]}"; do
    if [ "$P" = 1 ]; then
      sha=$(query "$host" sha256sum "$RELEASE_DIR/target.json" | cut -d' ' -f1) || sha=""
    else
      sha=$(query "$host" sh -c "cat $(targets) | sha256sum" | cut -d' ' -f1) || sha=""
    fi
    if [ -z "$sha" ]; then  # DRY_RUN of a first deployment: the targets were only printed, not written
      [ "$DRY_RUN" = 1 ] || fail "no readable $(targets)on $host"
      sha=DRY-RUN-TARGET-SHA256
    fi
    [ -z "$target_sha" ] && target_sha=$sha
    [ "$sha" = "$target_sha" ] || fail "$(targets)differ on $host"
  done
  nonce=$(python3 -c 'import secrets; print(secrets.token_hex(32))')
  echo "deployment (target sha256) $target_sha, operator nonce $nonce"
  local ring_env
  ring_env=$(mktemp)
  ring_env_render > "$ring_env"
  for host in "${hosts[@]}"; do
    act_stdin "$host" "$ring_env" sh -c "umask 022 && cat > $(printf %q "$RELEASE_DIR/tp4-ring.env")"
    act "$host" sh -c "umask 022 && printf '%s\n' $nonce > $(printf %q "$RELEASE_DIR/operator-nonce") && printf '%s\n' $target_sha > $(printf %q "$RELEASE_DIR/deployment")"
  done
  # Rank 0: the frontend (today's shape) and its backend wrapper.
  local config
  config=$(python3 - "$RELEASE_DIR" "$FRONTEND_RUNTIME_DIR" "$TOKENIZER" "$API_KEY_FILE" "$SERVER_ADDR" \
           "$CURSOR_QUANTUM" "$CURSOR_DUTY_PERCENT" "$RESIDENT_STATES" "$PREFILL_SCHEDULING" "$QUEUE_S" "$PREFILL_CONTENDED_QUANTUM" \
           "$FRONTEND_MALLOC_ARENA_MAX" <<'PY'
import json, sys
release, runtime, tokenizer, api_key, address, quantum, duty, banks, scheduling, queue_s, contended, arenas = sys.argv[1:13]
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
        **({"MALLOC_ARENA_MAX": arenas} if arenas else {}),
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
rank_argv() {  # process index -> the docker create argv on stdout (one word per line)
  local i=$1 host=${HOSTS[$1]} stage=${STAGES[$1]} locals peers ports deployment nonce
  local s=$(($1 / 4)) r=$(($1 % 4)) lead=$((4 * ($1 / 4))) port
  port=$(stage_port "$s")
  if [ "$DRY_RUN" = 1 ]; then  # a first deployment's prepare was only printed: placeholders, plan continues
    deployment=$(query "$host" cat "$RELEASE_DIR/deployment" 2>/dev/null) || deployment=DRY-RUN-DEPLOYMENT
    nonce=$(query "$host" cat "$RELEASE_DIR/operator-nonce" 2>/dev/null) || nonce=DRY-RUN-NONCE
  else
    deployment=$(query "$host" cat "$RELEASE_DIR/deployment")
    nonce=$(query "$host" cat "$RELEASE_DIR/operator-nonce")
  fi
  if [ "$r" = 0 ]; then
    locals="${LEADER_ADDR[$((lead + 1))]},${LEADER_ADDR[$((lead + 2))]},${LEADER_ADDR[$((lead + 3))]}"
    peers="${FOLLOWER_ADDR[$((lead + 1))]},${FOLLOWER_ADDR[$((lead + 2))]},${FOLLOWER_ADDR[$((lead + 3))]}"
    ports="$(follower_port $((lead + 1))),$(follower_port $((lead + 2))),$(follower_port $((lead + 3)))"
  else
    locals=${FOLLOWER_ADDR[$i]} peers=${LEADER_ADDR[$i]} ports=$(follower_port "$i")
  fi
  local -a argv=(docker create --pull=never "--name=$(container "$i")" "--label=mirage.tp4=$GENERATION")
  [ "$i" = 0 ] && argv+=(--interactive)
  # S2/S4: co-located ranks share their collective segments through the host's /dev/shm (IPC namespace).
  case "${COLLECTIVE:-nccl}" in shm|stream) argv+=(--ipc=host) ;; *) argv+=(--shm-size=256m) ;; esac
  argv+=(--log-opt "max-size=$RANK_LOG_MAX_SIZE" --log-opt "max-file=$RANK_LOG_MAX_FILE")
  argv+=(--network=host --gpus=all --read-only --user 1000:1000 --memory=110g --memory-swap=110g
         --cap-drop=ALL --security-opt=no-new-privileges "--security-opt=seccomp=$RELEASE_DIR/seccomp.json"
         --ulimit memlock=-1:-1 --ulimit nofile=65536:65536 --tmpfs /tmp:rw,size=256m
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
  for env in "MIRAGE_V41_TP_WORLD=4" "MIRAGE_V41_TP_RANK=$r" "MIRAGE_TARGET_MANIFEST=$RELEASE_DIR/$(target_file "$s")" \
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
  # A2: stage 0 exports to (connects to) stage 1, which listens: --stage-link down|up LOCAL PEER PORT.
  if [ "$P" = 2 ]; then
    argv+=(--stage-link "$([ "$s" = 0 ] && echo down || echo up)" "${LANE_ADDR[$i]}" "${LANE_ADDR[$(((1 - s) * 4 + r))]}" "$LANE_PORT")
  fi
  printf '%s\n' "${argv[@]}"
}
create() {
  local i record
  for ((i = N - 1; i >= 0; i--)); do
    local -a argv=()
    mapfile -t argv < <(rank_argv "$i")
    query "${HOSTS[$i]}" docker ps -a --filter "name=^$(container "$i")\$" --format '{{.Names}}' | grep -q . &&
      fail "$(container "$i") already exists on ${HOSTS[$i]}"
    act "${HOSTS[$i]}" "${argv[@]}"
    # Record the exact argv next to the release (no secrets: the key is a path).
    local tmp
    tmp=$(mktemp)
    python3 -c 'import json,sys; print(json.dumps({"host":sys.argv[1],"rank":int(sys.argv[2]),"argv":sys.argv[3:]},indent=1))' \
      "${HOSTS[$i]}" "$((i % 4))" "${argv[@]}" > "$tmp"
    if [ "$P" = 1 ]; then record=launch-r$i.json; else record=launch-s$((i / 4))-r$((i % 4)).json; fi
    act_stdin "${HOSTS[$i]}" "$tmp" sh -c "cat > $(printf %q "$RELEASE_DIR/$record")"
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
  local r host
  while read -r host; do dropcache "$host"; done < <(uniq_hosts)
  if [ "$P" = 2 ]; then
    # A2: stage 1's group first; its processes listen for their lanes after activation + Rule H. Stage 0
    # starts only then: a sibling activating on the same host would skew Rule H's collectives measurement.
    # wait_listening HOST-PREFIX CONTAINER: mirage_cluster.LISTENING_SH, shared with the pipeline autostart.
    eval "$(python3 -c 'import sys; sys.path.insert(0, sys.argv[1]); import mirage_cluster as m; print(m.LISTENING_SH)' "$HERE")"
    for r in 0 1 2 3; do act "${HOSTS[$((4 + r))]}" docker start "$(container $((4 + r)))"; done
    for r in 0 1 2 3; do
      if [ "$DRY_RUN" = 1 ]; then echo "# wait until $(container $((4 + r))) on ${HOSTS[$((4 + r))]} logs 'listening for'"; continue; fi
      wait_listening "ssh -n -o BatchMode=yes $SSH_USER@${HOSTS[$((4 + r))]}" "$(container $((4 + r)))"
    done
  fi
  if [ "$SOCKET" = 1 ]; then
    # A3: a co-located process started inside a sibling's Rule H collectives window would be measured with it:
    # one at a time, each until it logged `Rule H collectives: measured=` (before it connects); rank 0 last.
    eval "$(python3 -c 'import sys; sys.path.insert(0, sys.argv[1]); import mirage_cluster as m; print(m.LISTENING_SH)' "$HERE")"
    for r in 3 2 1; do
      act "${HOSTS[$r]}" docker start "$(container "$r")"
      if [ "$DRY_RUN" = 1 ]; then echo "# wait until $(container "$r") on ${HOSTS[$r]} logs 'Rule H collectives: measured='"; continue; fi
      wait_measured "ssh -n -o BatchMode=yes $SSH_USER@${HOSTS[$r]}" "$(container "$r")"
    done
  else
  # Followers listen first (rank 0 retries its connects until the activation deadline).
  for r in 3 2 1; do act "${HOSTS[$r]}" docker start "$(container "$r")"; done
  fi
  act "${HOSTS[0]}" sh -c "systemctl --user reset-failed $(printf %q "$UNIT") 2>/dev/null || true"
  act "${HOSTS[0]}" systemd-run --user "--unit=$UNIT" --property=Restart=no --property=TimeoutStopSec=15 \
    /usr/bin/python3 -B "$RELEASE_DIR/frontend.py"
  echo "started; readiness takes the full Expert prewarm on every rank (watch: tp4.sh $CONF status)"
}
status() {
  local r host
  query "${HOSTS[0]}" systemctl --user status "$UNIT" --no-pager --lines=5 || true
  for ((r = 0; r < N; r++)); do
    host=${HOSTS[$r]}
    echo "== rank $((r % 4)) $host $(container "$r")"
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
  for ((r = 0; r < N; r++)); do act "${HOSTS[$r]}" sh -c "docker stop -t 30 $(container "$r") 2>/dev/null || true"; done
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
  # Idempotent: a container that is already gone (an earlier, interrupted remove) is skipped; one that exists
  # must carry this generation's label.
  local r label
  for ((r = 0; r < N; r++)); do
    if ! label=$(query "${HOSTS[$r]}" docker inspect -f '{{index .Config.Labels "mirage.tp4"}}' "$(container "$r")" 2>&1); then
      case "$label" in
        *[Nn]"o such object"*) echo "tp4: $(container "$r") on ${HOSTS[$r]} is already removed" >&2; continue ;;
        *) fail "cannot inspect $(container "$r") on ${HOSTS[$r]}: $label" ;;
      esac
    fi
    [ "$label" = "$GENERATION" ] || fail "$(container "$r") on ${HOSTS[$r]} is not this generation's container"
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
