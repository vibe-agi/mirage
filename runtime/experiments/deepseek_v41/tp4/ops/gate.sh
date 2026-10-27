#!/bin/bash
# gate.sh LABEL : the release gate of the live TP4 service (run after every release, restart or restore).
#
# Two suites (GATE_SUITE=private|public|auto, default auto: private when GATES_DIR/ref/SHA256SUMS exists on
# rank 0's host, else public). The private suite:
#   1. harness: 3 runs x 3 prompts, greedy; output identity vs the harness reference, tool call,
#      18K needle, cancel/continue, rank-0 MemAvailable >= 16 GiB (Rule H)
#   2. joint identity: 3 prompts (greedy + seeded sampled) alone, then 3 and 2 concurrently, byte-equal
#   3. long context: the 16K and 50K prompts alone, then concurrently, byte-equal
#   4. stream pause: a 30 s SSE read pause leaves the output byte-equal
#   5. replay: the 44 recorded Claude CLI requests, greedy, byte-equal to the reference replay
#   6. health: no container restarts, MemAvailable >= 16 GiB on every host, /healthz ok
# The public suite (any cluster, no private transcripts): gates/public_suite.py (greedy, tool use, agentic edit,
# 16K context, seeded sampling, the greedy cases concurrently) byte-equal to the reference recorded on the
# 4-Spark official 1017 deployment (gates/reference/public-official-1017.json), then 2-4 and 6 as above.
# The harness (1) is private-only: its reference outputs are those of our production deployment.
# Paged topologies (COLLECTIVE=socket: 1 or 2 machines, NVMe-bound) run the reduced identity gate (plan section 2):
# private: the harness with 1 run and 5 of the 44 replays (REPLAY_PICK below), then 6; public: the public suite
# and 6 (the joint, long-context and pause probes are skipped: hours at a few tok/s).
#
# Hosts, paths and the frontend address come from CONF (default ops/production.conf, rendered from the
# cluster file). The probes run on rank 0's host from GATES_DIR (this tree's gates/ is synced there first).
# The replay inputs and reference outputs are user transcripts: they stay on the host in GATES_DIR/ref and
# are checked against ref/SHA256SUMS; they are never committed.
# Take the GPU locks (ops/hold_gpu_locks.sh) or keep other GPU work off the hosts while this runs (~45 min).
set -u
L=${1:?label}
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); TP4=$HERE/..; ROOT=$(cd "$TP4/../../../.." && pwd)
CONF=${CONF:-$TP4/ops/production.conf}
# shellcheck source=/dev/null
source "$CONF"
for name in GENERATION SSH_USER RELEASE_DIR SERVER_ADDR GATES_DIR; do
  [ -n "${!name:-}" ] || { echo "gate: $name is not set in $CONF" >&2; exit 2; }
done
H0=$SSH_USER@${HOSTS[0]}; G=$GATES_DIR
P=${PIPELINE_STAGES:-1}
# Process I's container (4*stage+rank), as tp4.sh names it.
container() { if [ "$P" = 1 ]; then echo "mirage-$GENERATION-r$1"; else echo "mirage-$GENERATION-s$(($1 / 4))-r$(($1 % 4))"; fi; }
R0=$(container 0)
PUBLIC_REFERENCE=${PUBLIC_REFERENCE:-reference/public-official-1017.json}  # under gates/ (synced to GATES_DIR); mirage_cluster.py gate picks it by the weights
REDUCED=0; [ "${COLLECTIVE:-nccl}" = socket ] && REDUCED=1
# The reduced gate's 5 replays: the ids at positions 0, 11, 22, 33 and 43 of the sorted ids of ref/requests_all.jsonl
# (deterministic; spread over the recording; the ids themselves are user transcripts and stay on the host).
REPLAY_PICK="import json; ids = sorted(json.loads(l)['id'] for l in open('ref/requests_all.jsonl')); print(','.join(ids[i] for i in (0, 11, 22, 33, 43)))"
# The probes' endpoint (gates/ar_probe.py reads these; nothing in gates/ names a host or path).
PROBE_ENV="MIRAGE_TP4_RELEASE=$(printf %q "$RELEASE_DIR") MIRAGE_TP4_SERVER_ADDR=$(printf %q "$SERVER_ADDR") MIRAGE_TP4_RANK0_CONTAINER=$(printf %q "$R0")"
ssh() { command ssh -n -o BatchMode=yes "$@"; }
fails=()
gate() { local name=$1 ok=$2 detail=$3; echo "$name: $([ "$ok" = 1 ] && echo PASS || echo FAIL) $detail"; [ "$ok" = 1 ] || fails+=("$name"); }

tar cf - -C "$TP4/gates" . | command ssh -o BatchMode=yes "$H0" "mkdir -p $G && tar xf - -C $G"
# For manual probe runs on rank 0's host: `cd GATES_DIR && . ./endpoint.env && python3 joint_identity_probe.py`.
printf 'export MIRAGE_TP4_RELEASE=%q MIRAGE_TP4_SERVER_ADDR=%q MIRAGE_TP4_RANK0_CONTAINER=%q\n' \
  "$RELEASE_DIR" "$SERVER_ADDR" "$R0" | command ssh -o BatchMode=yes "$H0" "cat > $G/endpoint.env"
SUITE=${GATE_SUITE:-auto}
if [ "$SUITE" = auto ]; then
  if ssh "$H0" "test -f $G/ref/SHA256SUMS"; then SUITE=private; else SUITE=public; fi
fi
echo "gate $L: $SUITE suite"
case "$SUITE" in
  private)
    ssh "$H0" "cd $G/ref && sha256sum -c --quiet SHA256SUMS" || { echo "reference replay files missing or changed"; exit 1; }
    out=$(cd "$ROOT" && CONF=$CONF python3 runtime/experiments/deepseek_v41/tp4/autoresearch/harness.py measure --label "$L" --runs $([ "$REDUCED" = 1 ] && echo 1 || echo 3) 2>&1 | tail -1)
    gate harness "$(echo "$out" | python3 -c 'import json,sys; d=json.loads(sys.stdin.read()); print(int(all(d["guards"].values())))' 2>/dev/null || echo 0)" \
      "$(echo "$out" | python3 -c 'import json,sys; d=json.loads(sys.stdin.read()); print(d["decode_tok_s"], d["per_prompt"])' 2>/dev/null || echo "$out" | cut -c1-300)" ;;
  public)
    if ssh "$H0" "test -f $G/$PUBLIC_REFERENCE"; then
      out=$(ssh "$H0" "cd $G && mkdir -p runs && timeout 7200 python3 public_suite.py record --url http://$SERVER_ADDR --key-file $(printf %q "$API_KEY_FILE") --out runs/$L-public.json --label $L 2>/dev/null | tail -1; python3 public_suite.py compare $PUBLIC_REFERENCE runs/$L-public.json" 2>&1 | tail -2 | tr '\n' ' ')
      gate public_suite "$(echo "$out" | grep -q 'public suite: [0-9]* equal, 0 differ' && echo 1 || echo 0)" "$out"
    else
      gate public_suite 0 "no reference at gates/$PUBLIC_REFERENCE yet: record it on the 4-Spark official 1017 deployment (public_suite.py record) and commit it"
    fi ;;
  *) echo "gate: GATE_SUITE=$SUITE: private, public or auto" >&2; exit 2 ;;
esac

if [ "$REDUCED" = 0 ]; then
out=$(ssh "$H0" "cd $G && $PROBE_ENV timeout 1200 python3 joint_identity_probe.py" 2>&1 | tail -1)
gate joint_identity "$(echo "$out" | python3 -c 'import json,sys; d=json.loads(sys.stdin.read()); print(int(d["identical_three"] and d["identical_two"]))' 2>/dev/null || echo 0)" ""

out=$(ssh "$H0" "cd $G && $PROBE_ENV timeout 1800 python3 joint_context_probe.py" 2>&1 | tail -1)
gate long_context "$(echo "$out" | python3 -c 'import json,sys; print(int(json.loads(sys.stdin.read())["identical"]))' 2>/dev/null || echo 0)" ""

out=$(ssh "$H0" "cd $G && $PROBE_ENV timeout 900 python3 pause_probe.py 30" 2>&1 | tail -1)
gate stream_pause "$(echo "$out" | python3 -c 'import json,sys; print(int(json.loads(sys.stdin.read())["identical"]))' 2>/dev/null || echo 0)" ""
fi

if [ "$SUITE" = private ] && [ "$REDUCED" = 0 ]; then
  out=$(ssh "$H0" "cd $G && mkdir -p runs && rm -f runs/$L.jsonl && $PROBE_ENV timeout 5400 python3 record.py ref/requests_all.jsonl runs/$L.jsonl 1 >/dev/null 2>&1; python3 compare.py ref/rec-ref-39eab2c.jsonl runs/$L.jsonl | tail -1")
  gate replay44 "$(echo "$out" | grep -q '44 equal, 0 differ, 0 missing' && echo 1 || echo 0)" "$out"
elif [ "$SUITE" = private ]; then
  out=$(ssh "$H0" "cd $G && ids=\$(python3 -c $(printf %q "$REPLAY_PICK")) && mkdir -p runs && rm -f runs/$L.jsonl && $PROBE_ENV timeout 21600 python3 record.py ref/requests_all.jsonl runs/$L.jsonl 1 \$ids >/dev/null 2>&1; python3 compare.py ref/rec-ref-39eab2c.jsonl runs/$L.jsonl \$ids | tail -1")
  gate replay5 "$(echo "$out" | grep -q '5 equal, 0 differ, 0 missing' && echo 1 || echo 0)" "$out"
fi

ok=1; detail=""
for r in "${!HOSTS[@]}"; do
  h=${HOSTS[$r]}
  line=$(ssh "$SSH_USER@$h" "echo \$(docker inspect -f '{{.RestartCount}} {{.State.Status}}' $(container "$r")) \$(awk '/MemAvailable/{print int(\$2/1048576)}' /proc/meminfo)")
  set -- $h $line; detail+="$1:restarts=$2,$3,mem=${4}G "
  [ "$2" = 0 ] && [ "$3" = running ] && [ "$4" -ge 16 ] || ok=0
done
ssh "$H0" "curl -s -m 10 http://$SERVER_ADDR/healthz" | grep -q '"status":"ok"' || ok=0
gate health $ok "$detail"

[ ${#fails[@]} -eq 0 ] && { echo "gate $L: PASS"; exit 0; }
echo "gate $L: FAIL (${fails[*]})"; exit 1
