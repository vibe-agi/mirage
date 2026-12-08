#!/bin/bash
# Run glm_engine on the four Sparks (rank r on HOSTS[r]), one container per host, NCCL over the RoCE ring with the
# ring NCCL 2.30.7 (switchless patch) preloaded, settings of the DeepSeek TP4 deployment.
#   run_tp4.sh TOKENS_JSON OUT_DIR NEW_TOKENS [extra glm_engine args...]
# Needs on every host: /home/mirage/glm-native/shards/rankR.{bin,json} and /home/mirage/glm-native/src/bin/glm_engine
# (SRC_DIR=DIR mounts DIR at /src instead: another build tree, e.g. a vision build that must not touch src/).
# Media (roadmap #4): MIRAGE_GLM53_MEDIA_BCAST (nccl | ring) reaches every rank; --media FILE / --tokens-list FILE are
# engine arguments (mount their directory with EXTRA_MOUNTS). Phase 2: --media canvas items run rank 0's native tower
# (MIRAGE_GLM53_VISION_WEIGHTS, default /model; MIRAGE_GLM53_TOWER_MAX_TOKENS; MIRAGE_GLM53_TOWER_REF); R0_MOUNTS adds
# mounts to rank 0 only (e.g. -v MODEL:/model:ro: the checkpoint lives on rank 0's host).
set -euo pipefail
TOKENS=${1:?tokens json}; OUT=${2:?out dir}; NEW=${3:?new tokens}; shift 3
HOSTS=(node-0 node-1 node-2 node-3)
IMAGE=${IMAGE:-nvcr.io/nvidia/pytorch:25.09-py3}
RING_NCCL=${RING_NCCL:-/home/mirage/tp4-ring/bin/lib}
W=/home/mirage/glm-native
for r in 3 2 1 0; do
  h=${HOSTS[$r]}
  R0=""; if [ "$r" = 0 ]; then R0="${R0_MOUNTS:-}"; fi
  ENTRY="--entrypoint /src/bin/${BIN:-glm_engine} $IMAGE"
  # NSYS=DIR: rank 0 under nsys; CUPTI kernel tracing needs a privileged container running as root. NSYS_RANGE=1: the
  # profiled range is the engine's own (cudaProfilerStart / Stop; --joint-test brackets its runs under
  # MIRAGE_GLM53_PROFILE), so every record of it is collected before the engine's _Exit. NSYS_RANGE_END (default stop):
  # nsys's --capture-range-end, e.g. repeat:4 for the prefill phase-0 window's per-chunk ranges (one report each).
  # ENGINE_ENV: extra '-e NAME=VALUE' words for every rank (default none: today's container environment).
  RANGE=""; PROF=""
  if [ "$r" = 0 ] && [ -n "${NSYS:-}" ] && [ -n "${NSYS_RANGE:-}" ]; then
    RANGE="--capture-range=cudaProfilerApi --capture-range-end=${NSYS_RANGE_END:-stop}"; PROF="-e MIRAGE_GLM53_PROFILE=1"
  fi
  [ "$r" = 0 ] && [ -n "${NSYS:-}" ] && ENTRY="--privileged -v $NSYS:$NSYS:ro --entrypoint $NSYS/bin/nsys $IMAGE profile -t cuda,nvtx --cuda-graph-trace=node --sample=none --cpuctxsw=none $RANGE -o /out/r0 --force-overwrite=true /src/bin/${BIN:-glm_engine}"
  scp -q "$TOKENS" mirage@$h:/tmp/glm-tokens.json
  ssh -o BatchMode=yes mirage@$h "mkdir -p $OUT && cp /tmp/glm-tokens.json $OUT/tokens.json && docker rm -f glm-eng-r$r >/dev/null 2>&1; \
    docker run -d --name glm-eng-r$r --network host --ipc=host --gpus all --ulimit memlock=-1 --device /dev/infiniband \
      --cap-add IPC_LOCK --user \$( [ -n \"${NSYS:-}\" ] && [ $r = 0 ] && echo 0:0 || echo 1000:1000 ) -e HOME=/tmp \
      -v $RING_NCCL:/opt/tp4-nccl/lib:ro -e LD_PRELOAD=/opt/tp4-nccl/lib/libnccl.so.2 \
      -e NCCL_SOCKET_IFNAME=wlP9s9 -e NCCL_IB_HCA==rocep1s0f0,rocep1s0f1,roceP2p1s0f0,roceP2p1s0f1 \
      -e NCCL_IB_SUBNET_PREFIX_LEN=24 -e NCCL_IB_SUBNET_AWARE_ROUTING=1 -e NCCL_SWITCHLESS_RING_ONLY=1 \
      -e NCCL_ALGO=${NCCL_ALGO:-Ring} -e NCCL_PROTO=${NCCL_PROTO:-^LL128} -e NCCL_MIN_NCHANNELS=${NCCL_CH:-2} -e NCCL_MAX_NCHANNELS=${NCCL_CH:-2} \
      -e MIRAGE_GLM53_PDL=${MIRAGE_GLM53_PDL:-1} -e MIRAGE_GLM53_RDMA=${MIRAGE_GLM53_RDMA:-1} -e MIRAGE_GLM53_MLA_FMA=${MIRAGE_GLM53_MLA_FMA:-0} -e MIRAGE_GLM53_DRAFT_LM=${MIRAGE_GLM53_DRAFT_LM:-fp8} -e MIRAGE_GLM53_L2HINT=${MIRAGE_GLM53_L2HINT:-0} -e MIRAGE_V41_RDMA_PDL=${MIRAGE_V41_RDMA_PDL:-0} -e MIRAGE_GLM53_DRAFT_FP4=${MIRAGE_GLM53_DRAFT_FP4:-0} -e MIRAGE_GLM53_PREFETCH=${MIRAGE_GLM53_PREFETCH:-0} -e MIRAGE_GLM53_SAMPLING=${MIRAGE_GLM53_SAMPLING:-1} -e MIRAGE_GLM53_SAMPLE_CHECK=${MIRAGE_GLM53_SAMPLE_CHECK:-0} -e MIRAGE_GLM53_JOINT_OVERLAP=${MIRAGE_GLM53_JOINT_OVERLAP:-1} -e MIRAGE_GLM53_JOINT_MOE=${MIRAGE_GLM53_JOINT_MOE:-union} -e MIRAGE_GLM53_JOINT_GATHER2=${MIRAGE_GLM53_JOINT_GATHER2:-1} -e MIRAGE_GLM53_MOE_SMEM=${MIRAGE_GLM53_MOE_SMEM:-1} -e MIRAGE_GLM53_JOINT_MERGE=${MIRAGE_GLM53_JOINT_MERGE:-1} -e MIRAGE_GLM53_MOE_DOWN2=${MIRAGE_GLM53_MOE_DOWN2:-1} -e MIRAGE_GLM53_MHC_ONCE=${MIRAGE_GLM53_MHC_ONCE:-1} -e MIRAGE_GLM53_POOL_LIVE=${MIRAGE_GLM53_POOL_LIVE:-1} ${ENGINE_ENV:-} $PROF -e MIRAGE_GLM53_MEDIA_BCAST=${MIRAGE_GLM53_MEDIA_BCAST:-nccl} -e MIRAGE_GLM53_VISION_WEIGHTS=${MIRAGE_GLM53_VISION_WEIGHTS:-/model} -e MIRAGE_GLM53_TOWER_MAX_TOKENS=${MIRAGE_GLM53_TOWER_MAX_TOKENS:-8000} -e MIRAGE_GLM53_TOWER_REF=${MIRAGE_GLM53_TOWER_REF:-0} -e NCCL_NET_PLUGIN=none -e NCCL_RUNTIME_CONNECT=0 -e NCCL_IB_DISABLE=0 -e NCCL_DEBUG=${NCCL_DEBUG:-WARN} \
      -v $W/shards:/shards:ro -v ${SRC_DIR:-$W/src}:/src:ro -v $OUT:/out:rw ${EXTRA_MOUNTS:-} $R0 \
      $ENTRY --shard /shards --rank $r --world 4 --master node-0:${PORT:-29611} \
      --tokens /out/tokens.json --new $NEW --out /out/result.json $* >/dev/null"
done
echo "started; logs: docker logs -f glm-eng-rN"
