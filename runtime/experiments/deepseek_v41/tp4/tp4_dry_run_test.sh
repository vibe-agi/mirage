#!/usr/bin/env bash
# Host-free check of tp4.sh: a fake ssh answers the read-only queries; every
# state-changing command must only be printed (DRY_RUN=1). Asserts the
# session-star arguments, the four uverbs devices, the NCCL mount and env
# file, start order 3, 2, 1 then the frontend, and that stop/rollback never
# name today's containers in anything but stop/start.
set -euo pipefail
[ "${TP4_TEST_TRACE:-0}" = 1 ] && set -x
HERE=$(cd "$(dirname "$0")" && pwd)
WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT
mkdir -p "$WORK/bin"
cat > "$WORK/bin/ssh" <<'SH'
#!/usr/bin/env bash
while [ "${1:-}" = -o ]; do shift 2; done
host=${1#*@}; shift
command="$*"
echo "$host $command" >> "$FAKE_SSH_LOG"
case "$command" in
  *operator-nonce*) echo 1111111111111111111111111111111111111111111111111111111111111111 ;;
  *"/deployment"*) echo 2222222222222222222222222222222222222222222222222222222222222222 ;;
  *mounts.json*) echo "type=bind,src=/packs/$host/experts.pack,dst=/stages/$host/model/experts/rank/experts.pack,readonly" ;;
  *sha256sum*) echo "3333333333333333333333333333333333333333333333333333333333333333  target.json" ;;
  "docker ps"*) ;;
  *is-active*) exit 3 ;;
  *"docker inspect"*) echo false ;;
  *) echo "unexpected query: $command" >&2; exit 9 ;;
esac
SH
chmod +x "$WORK/bin/ssh"
sed -e 's|FILL/rank\([0-3]\)|/stages/rank\1|g' -e 's|FILL|/fill|g' "$HERE/tp4.conf.example" > "$WORK/tp4.conf"
export FAKE_SSH_LOG="$WORK/ssh.log" PATH="$WORK/bin:$PATH" DRY_RUN=1
fail() { echo "FAIL $*" >&2; exit 1; }

"$HERE/tp4.sh" "$WORK/tp4.conf" create > "$WORK/create.out"
grep -q -- '--name=mirage-tp4-20261022-v1-r0' "$WORK/create.out" || fail "rank 0 container"
r0=$(grep -- '-r0 ' "$WORK/create.out" | head -1)
for want in '--interactive' '--cluster 10.10.12.11,10.10.12.11,10.10.14.11 10.10.12.21,10.10.23.31,10.10.14.41 19610,19610,19610' \
            '--device=/dev/infiniband/uverbs3' '--device=/dev/infiniband/rdma_cm' 'dst=/opt/tp4-nccl/lib,readonly' \
            '--env-file=/home/null/mirage-tp4/tp4-20261022-v1/tp4-ring.env' 'MIRAGE_V41_TP_WORLD=4' 'MIRAGE_V41_TP_RANK=0' \
            '--security-opt=no-new-privileges' 'memlock=-1:-1' '/stages/rank0/activation.json --serve-session' \
            '2222222222222222222222222222222222222222222222222222222222222222 1111111111111111111111111111111111111111111111111111111111111111'; do
  grep -q -F -- "$want" <<<"$r0" || fail "rank 0 argv lacks: $want in: $r0"
done
r2=$(grep -- '-r2 ' "$WORK/create.out" | head -1)
grep -q -F -- '--cluster 10.10.23.31 10.10.12.11 19610' <<<"$r2" || fail "rank 2 link"
grep -q -F -- '--interactive' <<<"$r2" && fail "follower with stdin"
[ "$(grep -c 'docker create' "$WORK/create.out")" = 4 ] || fail "four creates"

"$HERE/tp4.sh" "$WORK/tp4.conf" start > "$WORK/start.out"
order=$(grep -o -E 'docker start mirage-tp4-20261022-v1-r[0-3]|systemd-run' "$WORK/start.out" | tr '\n' ' ')
[ "$order" = "docker start mirage-tp4-20261022-v1-r3 docker start mirage-tp4-20261022-v1-r2 docker start mirage-tp4-20261022-v1-r1 systemd-run " ] ||
  fail "start order: $order"
[ "$(grep -c 'drop_caches' "$WORK/start.out")" = 4 ] || fail "dropcache on four hosts"

"$HERE/tp4.sh" "$WORK/tp4.conf" rollback > "$WORK/rollback.out"
grep -E 'adaptive32k' "$WORK/rollback.out" | grep -v -E 'docker start mirage-adaptive32k-r[123]|systemd-run|reset-failed' &&
  fail "rollback touches today's service beyond start"
order=$(grep -o -E 'docker start mirage-adaptive32k-r[0-3]' "$WORK/rollback.out" | tr '\n' ' ')
[ "$order" = "docker start mirage-adaptive32k-r3 docker start mirage-adaptive32k-r2 docker start mirage-adaptive32k-r1 " ] ||
  fail "rollback order: $order"
"$HERE/tp4.sh" "$WORK/tp4.conf" stop > "$WORK/stop.out"
grep -q adaptive32k "$WORK/stop.out" && fail "stop names today's service"
grep -q -E 'docker (rm|create|stop)' "$WORK/ssh.log" && fail "a state change ran under DRY_RUN"

# The production conf (rendered from ops/cluster.ours.json): same session star, its stages, its user.
"$HERE/tp4.sh" "$HERE/ops/production.conf" create > "$WORK/prod-create.out"
p0=$(grep -- '-r0 ' "$WORK/prod-create.out" | head -1)
for want in 'ssh null@spark-2a59 ' '--cluster 10.10.12.11,10.10.12.11,10.10.14.11 10.10.12.21,10.10.23.31,10.10.14.41 19610,19610,19610' \
            'type=bind,src=/home/null/tp4-overlay-1017-20261022/rank0,dst=/home/null/tp4-overlay-1017-20261022/rank0,readonly' \
            'MIRAGE_V41_DSPARK_ACTIVATION=/home/null/tp4-dspark-h8/rank{rank}/dspark/activation.json' \
            'MIRAGE_SESSION_RESIDENT_STATES=3'; do
  grep -q -F -- "$want" <<<"$p0" || fail "production rank 0 argv lacks: $want"
done
grep -q -F -- 'ssh null@spark-bc70 ' <<<"$(grep -- '-r2 ' "$WORK/prod-create.out" | head -1)" || fail "production rank 2 host"
# prepare: the release's tp4-ring.env carries the conf's cluster lines.
"$HERE/tp4.sh" "$HERE/ops/production.conf" prepare > "$WORK/prod-prepare.out"
[ "$(grep -c 'tp4-ring.env' "$WORK/prod-prepare.out")" = 4 ] || fail "ring env to four hosts"
python3 "$HERE/mirage_cluster.py" ring-env "$HERE/tp4-ring.env" --nccl-ib-hca '=a,b' --nccl-socket-ifname eth9 \
  --nccl-ib-subnet-prefix-len 16 > "$WORK/ring.env"
grep -q -x 'NCCL_IB_HCA==a,b' "$WORK/ring.env" && grep -q -x 'NCCL_SOCKET_IFNAME=eth9' "$WORK/ring.env" &&
  grep -q -x 'NCCL_IB_SUBNET_PREFIX_LEN=16' "$WORK/ring.env" && ! grep -q '@cluster@' "$WORK/ring.env" || fail "ring env render"
# A conf that is not a full pipeline is refused before any host command.
sed 's/^PIPELINE_STAGES=1$/PIPELINE_STAGES=2/' "$HERE/ops/production.conf" > "$WORK/pp2-bad.conf"
"$HERE/tp4.sh" "$WORK/pp2-bad.conf" status 2> "$WORK/pp2-bad.err" && fail "a 4-entry conf was accepted as a pipeline"
grep -q 'need 8 entries' "$WORK/pp2-bad.err" || fail "pipeline conf refusal reason"

# (4, 2) on our four Sparks: 8 processes, stage 1 (layers 20-40) on the same hosts under other machine names.
python3 - "$HERE/ops/cluster.ours.json" "$WORK/cluster8.json" <<'PY'
import copy, json, sys
d = json.load(open(sys.argv[1]))
d["name"] = "dry8"
d["paths"] = {k: v for k, v in d["paths"].items() if k in ("checkpoint", "work_root", "nccl_lib_dir")}
for key in ("previous", "overlay", "packages"):
    d.pop(key, None)
extra = []
for m in d["machines"]:
    n = copy.deepcopy(m)
    n["name"] = m["host"] + "-s1"
    for p in n["ports"]:
        p["peer"] += "-s1"
    extra.append(n)
d["machines"] += extra
d["network"]["relays"] = {"spark-bc70": "spark-33bb", "spark-bc70-s1": "spark-33bb-s1"}
json.dump(d, open(sys.argv[2], "w"))
PY
python3 "$HERE/mirage_cluster.py" render "$WORK/cluster8.json" --out "$WORK/r8" >/dev/null
C8=$WORK/r8/tp4.conf
"$HERE/tp4.sh" "$C8" create > "$WORK/pp2-create.out"
[ "$(grep -c 'docker create' "$WORK/pp2-create.out")" = 8 ] || fail "eight creates"
order=$(grep -o -E -- '--name=mirage-dry8-s[01]-r[0-3]' "$WORK/pp2-create.out" | sed 's/--name=mirage-dry8-//' | tr '\n' ' ')
[ "$order" = "s1-r3 s1-r2 s1-r1 s1-r0 s0-r3 s0-r2 s0-r1 s0-r0 " ] || fail "create order: $order"
line() { grep -- "--name=mirage-dry8-$1 " "$WORK/pp2-create.out" | head -1; }
for want in '--cluster 10.10.12.11,10.10.12.11,10.10.14.11 10.10.12.21,10.10.23.31,10.10.14.41 19620,19620,19620' \
            '--stage-link up 127.0.0.2 127.0.0.1 19630' 'MIRAGE_TARGET_MANIFEST=/home/null/release/dry8/target-s1.json' \
            'MIRAGE_V41_TP_RANK=0' 'MIRAGE_SESSION_RESIDENT_STATES=1' 'MIRAGE_V41_DSPARK=0' 'MIRAGE_V41_RDMA_GATHER=0' \
            'MIRAGE_V41_SPECULATE=0' '/home/null/stages/dry8-s1/rank0/activation.json' 'ssh null@spark-2a59 '; do
  grep -q -F -- "$want" <<<"$(line s1-r0)" || fail "stage 1 rank 0 argv lacks: $want"
done
grep -q -F -- '--interactive' <<<"$(line s1-r0)" && fail "stage 1 rank 0 with stdin"
for want in '--cluster 10.10.23.31 10.10.12.11 19610' '--stage-link down 127.0.0.1 127.0.0.2 19630' \
            'MIRAGE_TARGET_MANIFEST=/home/null/release/dry8/target-s0.json' 'MIRAGE_V41_TP_RANK=2' 'ssh null@spark-bc70 '; do
  grep -q -F -- "$want" <<<"$(line s0-r2)" || fail "stage 0 rank 2 argv lacks: $want"
done
grep -q -F -- '--interactive' <<<"$(line s0-r0)" || fail "stage 0 rank 0 has the frontend's stdin"
grep -q -E 'MIRAGE_V41_(SPECULATE|DSPARK|JOINT_VERIFY|GO_WORD|RDMA_GATHER)=[1-9]' "$WORK/pp2-create.out" && fail "a refused switch is on"
"$HERE/tp4.sh" "$C8" start > "$WORK/pp2-start.out"
order=$(grep -o -E "docker start mirage-dry8-s[01]-r[0-3]|wait until mirage-dry8-s1-r[0-3]|systemd-run" "$WORK/pp2-start.out" |
        sed -e 's/docker start mirage-dry8-/start /' -e 's/wait until mirage-dry8-/wait /' | tr '\n' ' ')
[ "$order" = "start s1-r0 start s1-r1 start s1-r2 start s1-r3 wait s1-r0 wait s1-r1 wait s1-r2 wait s1-r3 start s0-r3 start s0-r2 start s0-r1 systemd-run " ] ||
  fail "pipeline start order: $order"
[ "$(grep -c 'drop_caches' "$WORK/pp2-start.out")" = 4 ] || fail "dropcache once per host"
"$HERE/tp4.sh" "$C8" prepare > "$WORK/pp2-prepare.out"
[ "$(grep -c 'tp4-ring.env' "$WORK/pp2-prepare.out")" = 4 ] || fail "ring env once per host"
"$HERE/tp4.sh" "$C8" stop > "$WORK/pp2-stop.out"
[ "$(grep -c 'docker stop' "$WORK/pp2-stop.out")" = 8 ] || fail "eight stops"
grep -q -E 'docker (rm|create|stop|start)' "$WORK/ssh.log" && fail "a state change ran under DRY_RUN"
# 1 and 2 machines (A3): virtual ranks, the socket collective, loopback pairs on rank 0's machine, per-follower ports.
python3 - "$HERE/ops/cluster.ours.json" "$WORK" <<'PY'
import json, sys
src = json.load(open(sys.argv[1]))
for n, keep in ((1, ["spark-bc70"]), (2, ["spark-bc70", "spark-33bb"])):
    d = json.loads(json.dumps(src))
    d["name"] = "dry%d" % n
    d["paths"] = {k: v for k, v in d["paths"].items() if k in ("checkpoint", "work_root", "nccl_lib_dir")}
    for key in ("previous", "overlay", "packages"):
        d.pop(key, None)
    d["machines"] = sorted((m for m in d["machines"] if m["host"] in keep), key=lambda m: keep.index(m["host"]))
    for m in d["machines"]:
        m["ports"] = [p for p in m["ports"] if p["peer"] in keep]
    for key in ("relays", "serve_copy"):
        d["network"].pop(key, None)
    d["build"] = {"machine": "spark-bc70"}
    d["serve"].pop("resident_states")  # the virtual-rank default: 1 bank at M = 1, 2 at M = 2
    json.dump(d, open("%s/cluster%d.json" % (sys.argv[2], n), "w"))
PY
for n in 1 2; do
  python3 "$HERE/mirage_cluster.py" render "$WORK/cluster$n.json" --out "$WORK/r$n" >/dev/null
  "$HERE/tp4.sh" "$WORK/r$n/tp4.conf" create > "$WORK/v$n-create.out"
  [ "$(grep -c 'docker create' "$WORK/v$n-create.out")" = 4 ] || fail "M=$n: four creates"
  coll=socket; [ "$n" = 1 ] && coll=stream  # measured defaults (window 8)
  for want in '--network=host' "MIRAGE_V41_COLLECTIVE=$coll" 'MIRAGE_V41_SPAN_WINDOWS=0' 'MIRAGE_V41_FOLLOWER_AHEAD=0' \
              'MIRAGE_V41_RDMA_GATHER=0' 'MIRAGE_V41_SHARED_SPLIT=0' "MIRAGE_SESSION_RESIDENT_STATES=$n" \
              "MIRAGE_V41_RESIDENT_STATES=$n"; do
    [ "$(grep -c -F -- "$want" "$WORK/v$n-create.out")" = 4 ] || fail "M=$n: every rank needs $want"
  done
  grep -q -E 'MIRAGE_V41_(SPECULATE|DSPARK|JOINT_VERIFY|GO_WORD)=1' "$WORK/v$n-create.out" && fail "M=$n: a refused switch is on"
  "$HERE/tp4.sh" "$WORK/r$n/tp4.conf" start > "$WORK/v$n-start.out"
  order=$(grep -o -E "docker start mirage-dry$n-r[0-3]|wait until mirage-dry$n-r[0-3]|systemd-run" "$WORK/v$n-start.out" |
          sed -e "s/docker start mirage-dry$n-/start /" -e "s/wait until mirage-dry$n-/wait /" | tr '\n' ' ')
  [ "$order" = "start r3 wait r3 start r2 wait r2 start r1 wait r1 systemd-run " ] || fail "M=$n start order: $order"
  [ "$(grep -c 'drop_caches' "$WORK/v$n-start.out")" = "$n" ] || fail "M=$n: dropcache once per host"
done
v1() { grep -- "--name=mirage-dry1-$1 " "$WORK/v1-create.out" | head -1; }
grep -q -F -- '--cluster 127.0.0.1,127.0.0.1,127.0.0.1 127.0.0.2,127.0.0.3,127.0.0.4 19610,19614,19618' <<<"$(v1 r0)" || fail "M=1 rank 0 links"
grep -q -F -- '--cluster 127.0.0.4 127.0.0.1 19618' <<<"$(v1 r3)" || fail "M=1 rank 3 link"
[ "$(grep -c 'ssh null@spark-bc70 ' "$WORK/v1-create.out")" -ge 4 ] || fail "M=1: every rank on spark-bc70"
v2() { grep -- "--name=mirage-dry2-$1 " "$WORK/v2-create.out" | head -1; }
grep -q -F -- '--cluster 127.0.0.1,10.10.23.31,10.10.23.31 127.0.0.2,10.10.23.21,10.10.23.21 19610,19614,19618' <<<"$(v2 r0)" ||
  fail "M=2 rank 0 links: $(v2 r0)"
grep -q -F -- '--cluster 10.10.23.21 10.10.23.31 19618' <<<"$(v2 r3)" || fail "M=2 rank 3 link"
grep -q -F -- 'ssh null@spark-33bb ' <<<"$(v2 r2)" || fail "M=2 rank 2 on the second machine"
grep -q -F -- 'ssh null@spark-bc70 ' <<<"$(v2 r1)" || fail "M=2 rank 1 on rank 0's machine"
grep -q -E 'docker (rm|create|stop|start)' "$WORK/ssh.log" && fail "a state change ran under DRY_RUN"
echo "tp4.sh dry run PASS"
