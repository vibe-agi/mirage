#!/bin/bash
# Serve the native GLM engine (glm_engine --serve-session; containers glm-smoke-rN, apart from the service's glm-srv-rN /
# glm4-srv-rN) on the four Sparks: ranks 3, 2, 1 detached, then rank 0
# in the foreground with stdin / stdout attached (the cursor protocol, schema 3), as run_tp4.sh's settings.
#   serve_tp4.sh [extra glm_engine args...]       (e.g. --verify 5 --draft /draft-fp8 --experts nvfp4)
# Needs /home/mirage/glm-native/{shards,src/bin/glm_engine} on every host; DRAFT=DIR mounts the draft shards at /draft;
# BIN=NAME runs src/bin/NAME instead (e.g. a pinned baseline build for an old-vs-new comparison); SRC_DIR=DIR mounts
# DIR at /src instead of $W/src (another build tree); DETACH0=1 starts rank 0 detached as well (socket serving with
# --serve-socket PORT, the client on node-0). Media (roadmap #4): MIRAGE_GLM53_MEDIA_EMBED_INPUT,
# MIRAGE_GLM53_MEDIA_BCAST and MIRAGE_GLM53_MEDIA_DIR reach every rank (--ipc=host: the media directory is the host's
# /dev/shm, where the client stages payload files for rank 0); phase 2: MIRAGE_GLM53_MEDIA (rgb8 through rank 0's
# native tower) and MIRAGE_GLM53_VISION_WEIGHTS / _TOWER_MAX_TOKENS / _TOWER_REF too; R0_MOUNTS: rank 0 only.
# ENGINE_ENV: extra '-e NAME=VALUE' words for every rank (default none; e.g. the fast-prefill switches of roadmap #7).
set -euo pipefail
HOSTS=(node-0 node-1 node-2 node-3)
IMAGE=${IMAGE:-nvcr.io/nvidia/pytorch:25.09-py3}
RING_NCCL=${RING_NCCL:-/home/mirage/tp4-ring/bin/lib}
W=/home/mirage/glm-native
DRAFT=${DRAFT:-$W/draft-fp8}
args() {
  echo "--network host --ipc=host --gpus all --ulimit memlock=-1 --device /dev/infiniband --cap-add IPC_LOCK" \
       "--user 1000:1000 -e HOME=/tmp -v $RING_NCCL:/opt/tp4-nccl/lib:ro -e LD_PRELOAD=/opt/tp4-nccl/lib/libnccl.so.2" \
       "-e NCCL_SOCKET_IFNAME=wlP9s9 -e NCCL_IB_HCA==rocep1s0f0,rocep1s0f1,roceP2p1s0f0,roceP2p1s0f1" \
       "-e NCCL_IB_SUBNET_PREFIX_LEN=24 -e NCCL_IB_SUBNET_AWARE_ROUTING=1 -e NCCL_SWITCHLESS_RING_ONLY=1" \
       "-e NCCL_ALGO=Ring -e NCCL_PROTO=^LL128 -e NCCL_MIN_NCHANNELS=2 -e NCCL_MAX_NCHANNELS=2" \
       "-e MIRAGE_GLM53_RDMA=${MIRAGE_GLM53_RDMA:-1} -e MIRAGE_GLM53_L2HINT=${MIRAGE_GLM53_L2HINT:-0} -e MIRAGE_V41_RDMA_PDL=${MIRAGE_V41_RDMA_PDL:-0} -e MIRAGE_GLM53_DRAFT_FP4=${MIRAGE_GLM53_DRAFT_FP4:-0} -e MIRAGE_GLM53_JOINT_OVERLAP=${MIRAGE_GLM53_JOINT_OVERLAP:-1} -e MIRAGE_GLM53_JOINT_MOE=${MIRAGE_GLM53_JOINT_MOE:-union} -e MIRAGE_GLM53_JOINT_GATHER2=${MIRAGE_GLM53_JOINT_GATHER2:-1} -e MIRAGE_GLM53_MOE_SMEM=${MIRAGE_GLM53_MOE_SMEM:-1} -e MIRAGE_GLM53_JOINT_MERGE=${MIRAGE_GLM53_JOINT_MERGE:-1} -e MIRAGE_GLM53_MOE_DOWN2=${MIRAGE_GLM53_MOE_DOWN2:-1} -e MIRAGE_GLM53_MHC_ONCE=${MIRAGE_GLM53_MHC_ONCE:-1} -e MIRAGE_GLM53_POOL_LIVE=${MIRAGE_GLM53_POOL_LIVE:-1} -e MIRAGE_GLM53_PREFETCH=${MIRAGE_GLM53_PREFETCH:-0} -e NCCL_NET_PLUGIN=none -e NCCL_RUNTIME_CONNECT=0" \
       "-e MIRAGE_GLM53_SAMPLING=${MIRAGE_GLM53_SAMPLING:-1} -e MIRAGE_GLM53_SAMPLE_CHECK=${SAMPLE_CHECK:-0}" \
       "-e MIRAGE_GLM53_PREFILL_CHUNK=${PREFILL_CHUNK:-0} -e MIRAGE_GLM53_SERVE_LOG=${SERVE_LOG:-0} -e MIRAGE_GLM53_SERVE_HEARTBEAT=${SERVE_HEARTBEAT:-1} -e MIRAGE_V41_RDMA_GATHER_TIMEOUT_S=${RDMA_TIMEOUT_S:-300}" \
       "-e MIRAGE_GLM53_MEDIA_EMBED_INPUT=${MIRAGE_GLM53_MEDIA_EMBED_INPUT:-0} -e MIRAGE_GLM53_MEDIA_BCAST=${MIRAGE_GLM53_MEDIA_BCAST:-nccl} -e MIRAGE_GLM53_MEDIA_DIR=${MIRAGE_GLM53_MEDIA_DIR:-/dev/shm/mirage-glm-media}" \
       "-e MIRAGE_GLM53_MEDIA=${MIRAGE_GLM53_MEDIA:-0} -e MIRAGE_GLM53_VISION_WEIGHTS=${MIRAGE_GLM53_VISION_WEIGHTS:-/model} -e MIRAGE_GLM53_TOWER_MAX_TOKENS=${MIRAGE_GLM53_TOWER_MAX_TOKENS:-8000} -e MIRAGE_GLM53_TOWER_REF=${MIRAGE_GLM53_TOWER_REF:-0}" \
       "-e NCCL_IB_DISABLE=0 -e NCCL_DEBUG=WARN ${ENGINE_ENV:-} -v $W/shards:/shards:ro -v ${SRC_DIR:-$W/src}:/src:ro -v $DRAFT:/draft:ro" \
       "--entrypoint /src/bin/${BIN:-glm_engine} $IMAGE --shard /shards --world 4 --master node-0:${PORT:-29611}" \
       "--max-tokens ${MAX_TOKENS:-32768} --serve-session"
}
for r in 3 2 1; do
  ssh -o BatchMode=yes mirage@${HOSTS[$r]} "docker rm -f glm-smoke-r$r >/dev/null 2>&1; docker run -d --name glm-smoke-r$r $(args) --rank $r $* >/dev/null"
done
if [ "${DETACH0:-0}" = 1 ]; then  # rank 0 detached too (socket serving: pass --serve-socket PORT; a client on HOSTS[0])
  exec ssh -o BatchMode=yes mirage@${HOSTS[0]} "docker rm -f glm-smoke-r0 >/dev/null 2>&1; docker run -d --name glm-smoke-r0 ${R0_MOUNTS:-} $(args) --rank 0 $* >/dev/null"
fi
exec ssh -T -o BatchMode=yes mirage@${HOSTS[0]} "docker rm -f glm-smoke-r0 >/dev/null 2>&1; exec docker run -i --rm --name glm-smoke-r0 ${R0_MOUNTS:-} $(args) --rank 0 $*"
