#!/bin/bash
# Four-Spark run of mirage_tp4_rdma_gather_probe (NCCL and the RDMA ring) from the control machine over
# `ssh mirage@HOST`, in the serve image with the rank containers' RDMA mounts (tp4.conf IMAGE, NCCL_LIB_DIR).
#   dist: copy the probe binary and a fresh 32-byte key from node-2's build tree to every host over the
#         ring links (python3 -m http.server on node-2; node-0 fetches through node-1's forwarding, like the TCP star).
#   run OUT_DIR: take every host's gpu.lock in order node-0, node-1, node-2, node-3, run the probe once per mode
#         (MODES="nccl rdma", P1a also "bulk ncclwide"; SIZES, OPS, ROUNDS, GRAPH, DEVICES as the probe's
#         options; ops gather_inplace = the prefill's in-place form), stop the containers
#         on timeout (TIMEOUT_S, 900), release the locks; rank logs land in OUT_DIR/MODE-rankR.log.
# Topology per tp4.conf (LEADER_ADDR/FOLLOWER_ADDR): rank 0 reaches rank 2 through node-1's IP forwarding.
set -euo pipefail
cmd=${1:?dist | run OUT_DIR}
HOSTS=(node-0 node-1 node-2 node-3)
LOCALS=("198.51.100.11,198.51.100.11,198.51.103.11" 198.51.100.21 198.51.101.31 198.51.103.41)
PEERS=("198.51.100.21,198.51.101.31,198.51.103.41" 198.51.100.11 198.51.100.11 198.51.103.11)
PORTS=("19711,19711,19711" 19711 19711 19711)
IMAGE=${IMAGE:-c5cfdf9f11e4}
NCCL_LIB_DIR=${NCCL_LIB_DIR:-/home/mirage/tp4-ring/bin/lib}
BUILD_BIN=${BUILD_BIN:-/home/mirage/tp4-agents/c1/out/native/experiments/deepseek_v41/layer0_ffn/mirage_tp4_rdma_gather_probe}
PROBE_DIR=/home/mirage/tp4-agents/c1/probe
LIB=/usr/lib/aarch64-linux-gnu
DEPLOYMENT=$(printf '%064x' 4660); CONNECTION=$(printf '%064x' 8961)
sshh() { ssh -o BatchMode=yes "mirage@$1" "${@:2}"; }

dist() {
  sshh node-2 "set -e; mkdir -p $PROBE_DIR; cp $BUILD_BIN $PROBE_DIR/probe; chmod 755 $PROBE_DIR/probe; head -c 32 /dev/urandom > $PROBE_DIR/probe.key; chmod 600 $PROBE_DIR/probe.key; sha256sum $PROBE_DIR/probe $PROBE_DIR/probe.key | cut -c1-16"
  sshh node-2 "cd $PROBE_DIR && for ip in 198.51.101.31 198.51.102.31; do nohup timeout 600 python3 -m http.server 47812 --bind \$ip >/dev/null 2>&1 & done; sleep 1"
  for spec in node-1:198.51.101.31 node-3:198.51.102.31 node-0:198.51.101.31; do
    local h=${spec%%:*} ip=${spec#*:}
    sshh "$h" "set -e; mkdir -p $PROBE_DIR; cd $PROBE_DIR; curl -sf --noproxy '*' -m 300 -o probe http://$ip:47812/probe; curl -sf --noproxy '*' -m 60 -o probe.key http://$ip:47812/probe.key; chmod 755 probe; chmod 600 probe.key; sha256sum probe probe.key | cut -c1-16"
  done
  sshh node-2 "pkill -f 'http.server 4781[2]' || true"
}

run() {
  local out=${1:?OUT_DIR}; mkdir -p "$out"
  local modes=${MODES:-"nccl rdma"} sizes=${SIZES:-10240,20480,81920,122880,327680,1048576}
  local ops=${OPS:-gather,reduce_fp32,reduce_bf16} rounds=${ROUNDS:-500} graph=${GRAPH:-32}
  local timeout_s=${TIMEOUT_S:-900}
  # DEVICES unset: the serve's default (rdma_gather_config_from_env); set: that many functions a cable.
  local devices_env=""; [ -n "${DEVICES:-}" ] && devices_env="-e MIRAGE_V41_RDMA_GATHER_DEVICES=$DEVICES"
  # The locks, in order; each holder writes its pid and keeps the lock until released below.
  for h in "${HOSTS[@]}"; do
    sshh "$h" "rm -f /home/mirage/tp4-agents/c1-hold.pid"
    sshh "$h" "exec flock /home/mirage/tp4-agents/gpu.lock sh -c 'echo \$\$ > /home/mirage/tp4-agents/c1-hold.pid; echo held \$(hostname); exec sleep 7200'" &
    until sshh "$h" "test -f /home/mirage/tp4-agents/c1-hold.pid && kill -0 \$(cat /home/mirage/tp4-agents/c1-hold.pid) 2>/dev/null"; do sleep 3; done
  done
  echo "all four gpu.locks held"
  release() { for h in "${HOSTS[@]}"; do sshh "$h" "kill \$(cat /home/mirage/tp4-agents/c1-hold.pid) 2>/dev/null; rm -f /home/mirage/tp4-agents/c1-hold.pid; docker stop -t 2 c1-probe-r0 c1-probe-r1 c1-probe-r2 c1-probe-r3 >/dev/null 2>&1 || true" || true; done; wait || true; }
  trap release EXIT
  for mode in $modes; do
    # P1a modes: bulk = the decode ring + the bulk ring (MIRAGE_V41_PREFILL_RDMA_GATHER; BULK_CHUNK_KB,
    # BULK_SLOTS, BULK_SPLIT, BULK_DEVICES pass through); ncclwide = NCCL alone with WIDE_CHANNELS (8)
    # channels and WIDE_BUFFSIZE (4 MiB) instead of production's 2 / 1 MiB (an env-only arm for prefill sizes).
    local rdma=0 bulk=0 nchan=2 buff=1048576 bulk_env=""
    case $mode in
      rdma) rdma=1 ;;
      bulk) rdma=1; bulk=1
            [ -n "${BULK_CHUNK_KB:-}" ] && bulk_env="$bulk_env -e MIRAGE_V41_PREFILL_RDMA_GATHER_CHUNK_KB=$BULK_CHUNK_KB"
            [ -n "${BULK_SLOTS:-}" ] && bulk_env="$bulk_env -e MIRAGE_V41_PREFILL_RDMA_GATHER_SLOTS=$BULK_SLOTS"
            [ -n "${BULK_SPLIT:-}" ] && bulk_env="$bulk_env -e MIRAGE_V41_PREFILL_RDMA_GATHER_SPLIT=$BULK_SPLIT"
            [ -n "${BULK_DEVICES:-}" ] && bulk_env="$bulk_env -e MIRAGE_V41_PREFILL_RDMA_GATHER_DEVICES=$BULK_DEVICES" ;;
      ncclwide) nchan=${WIDE_CHANNELS:-8}; buff=${WIDE_BUFFSIZE:-4194304} ;;
    esac
    local pids=()
    for r in 0 1 2 3; do
      local h=${HOSTS[$r]}
      sshh "$h" "timeout -k 10 $timeout_s docker run --rm --name c1-probe-r$r --network host --gpus all --user 1000:1000 -e HOME=/tmp \
        --device /dev/infiniband/uverbs0 --device /dev/infiniband/uverbs1 --device /dev/infiniband/uverbs2 --device /dev/infiniband/uverbs3 --device /dev/infiniband/rdma_cm \
        --ulimit memlock=-1:-1 \
        -v $NCCL_LIB_DIR:/opt/tp4-nccl/lib:ro -v $LIB/libibverbs:$LIB/libibverbs:ro -v $LIB/libibverbs.so.1:$LIB/libibverbs.so.1:ro \
        -v $LIB/libmlx5.so.1.24.50.0:$LIB/libmlx5.so.1.24.50.0:ro -v $LIB/libnl-3.so.200:$LIB/libnl-3.so.200:ro \
        -v $LIB/libnl-route-3.so.200:$LIB/libnl-route-3.so.200:ro -v $LIB/librdmacm.so.1:$LIB/librdmacm.so.1:ro \
        -v /etc/libibverbs.d:/etc/libibverbs.d:ro -v $PROBE_DIR:/probe:ro \
        -e LD_LIBRARY_PATH=/opt/tp4-nccl/lib:/usr/local/nvidia/lib:/usr/local/nvidia/lib64:/usr/local/cuda/lib64 \
        -e NCCL_SWITCHLESS_RING_ONLY=1 -e NCCL_ALGO=Ring -e 'NCCL_PROTO=^LL128' -e NCCL_MIN_NCHANNELS=$nchan -e NCCL_MAX_NCHANNELS=$nchan \
        -e NCCL_BUFFSIZE=$buff -e NCCL_RUNTIME_CONNECT=0 -e NCCL_IB_SUBNET_AWARE_ROUTING=1 -e NCCL_IB_SUBNET_PREFIX_LEN=24 \
        -e NCCL_IB_DISABLE=0 -e 'NCCL_IB_HCA==rocep1s0f0,rocep1s0f1,roceP2p1s0f0,roceP2p1s0f1' -e NCCL_SOCKET_IFNAME=wlP9s9 -e NCCL_NET_PLUGIN=none \
        -e MIRAGE_TP2_ACTIVATION_DEADLINE_S=600 -e MIRAGE_V41_RDMA_GATHER=$rdma $devices_env -e MIRAGE_V41_PREFILL_RDMA_GATHER=$bulk $bulk_env \
        --entrypoint /probe/probe $IMAGE --world 4 --rank $r --cluster ${LOCALS[$r]} ${PEERS[$r]} ${PORTS[$r]} /probe/probe.key $DEPLOYMENT $CONNECTION \
        --sizes $sizes --ops $ops --rounds $rounds --graph-calls $graph" > "$out/$mode-rank$r.log" 2>&1 &
      pids+=($!)
    done
    for p in "${pids[@]}"; do wait "$p" || true; done   # the host-side timeout ends a hung rank
    echo "== $mode"; grep -h '"event":"finish"\|rdma_gather_probe:' "$out"/$mode-rank*.log || true
  done
  release; trap - EXIT
}

case $cmd in
  dist) dist ;;
  run) run "${2:?OUT_DIR}" ;;
  *) echo "usage: $0 dist | run OUT_DIR" >&2; exit 2 ;;
esac
