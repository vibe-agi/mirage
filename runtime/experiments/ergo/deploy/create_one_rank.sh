#!/usr/bin/env bash
set -euo pipefail
rank="$1"
IMAGE="${IMAGE:-mirage-glm:py3.12.16-d9817cff8a52}"
STAGE_DIR="${STAGE_DIR:-/opt/mirage-dgpp}"
MODEL_ROOT="${MODEL_ROOT:-/data/models}"
NCCL_LIB_DIR="${NCCL_LIB_DIR:-/opt/tp4-nccl/lib}"
NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-wlP9s9}"
RESIDENT_CACHE_DIR="${RESIDENT_CACHE_DIR:-/data/dgpp-resident-cache}"
NVME_CACHE_DIR="${NVME_CACHE_DIR:-/data/dgpp-nvme-cache}"
mkdir -p "${RESIDENT_CACHE_DIR}" "${NVME_CACHE_DIR}"

link_hf() {
  local repo_key="$1" target="$2"
  mkdir -p "${MODEL_ROOT}/hf-cache/models--${repo_key}/refs" "${MODEL_ROOT}/hf-cache/models--${repo_key}/snapshots"
  ln -sfn "${target}" "${MODEL_ROOT}/hf-cache/models--${repo_key}/snapshots/local"
  printf 'local\n' > "${MODEL_ROOT}/hf-cache/models--${repo_key}/refs/main"
}
link_hf "HawkBearPig--Ergo-EXL3-3.08bpw" "${MODEL_ROOT}/ergo-exl3-3.08bpw"
link_hf "Mirage--Ergo-Uncensored-EXL3-3.08bpw" "${MODEL_ROOT}/ergo-uncensored-exl3-3.08bpw"
link_hf "HawkBearPig--Ergo-dspark-EXL3-4bit" "${MODEL_ROOT}/ergo-dspark-exl3-4bit"
link_hf "LibertAIDAI--DeepSeek-V4.1-Flash-1017-EXL3-3.5bpw" "${MODEL_ROOT}/deepseek-v41-flash-1017-exl3-3.5bpw"
link_hf "deepseek-ai--DeepSeek-V4.1-Flash-1017" "${MODEL_ROOT}/deepseek-ai/DeepSeek-V4.1-Flash-1017"

mk_ctr() {
  local cname="$1" cfg="$2" alias="$3"
  local -a extra_env=()
  if [[ "$alias" == ergo-* ]]; then
    extra_env=(-e NCCL_NET_MERGE_LEVEL=LOC -e NCCL_IB_EXTENDED_IPV4_GIDS=1 -e NCCL_IB_PRESERVE_PCI_DOMAIN=1)
  fi
  local st
  st=$(docker inspect -f '{{.State.Status}}' "$cname" 2>/dev/null | tr -d '\r\n' || true)
  st="${st:-missing}"
  if [[ "$st" == "running" ]]; then
    echo "REFUSING to touch running $cname" >&2
    exit 1
  fi
  if [[ "$st" != "missing" ]]; then
    docker rm "$cname" >/dev/null
  fi
  docker create \
    --name "$cname" \
    --restart=no \
    --gpus all \
    --network host \
    --ipc host \
    --ulimit memlock=-1:-1 \
    --ulimit stack=67108864:67108864 \
    --device /dev/infiniband:/dev/infiniband \
    --cap-add IPC_LOCK \
    --tmpfs /var/tmp/dgpp:rw,size=64m \
    -w /var/tmp/dgpp \
    -v "${STAGE_DIR}:${STAGE_DIR}:ro" \
    -v "${NCCL_LIB_DIR}:/opt/tp4-nccl/lib:ro" \
    -v "/usr/local/cuda/targets/sbsa-linux/lib:/opt/cuda-lib:ro" \
    -v "${MODEL_ROOT}:${MODEL_ROOT}:ro" \
    -v "${RESIDENT_CACHE_DIR}:${RESIDENT_CACHE_DIR}:rw" \
    -v "${NVME_CACHE_DIR}:${NVME_CACHE_DIR}:rw" \
    -e "LD_PRELOAD=/opt/tp4-nccl/lib/libnccl.so.2" \
    -e "LD_LIBRARY_PATH=/opt/tp4-nccl/lib:/opt/cuda-lib:/usr/local/cuda/targets/sbsa-linux/lib:/usr/local/nvidia/lib:/usr/local/nvidia/lib64:/usr/lib/aarch64-linux-gnu" \
    -e "CUDA_DEVICE_MAX_CONNECTIONS=32" \
    -e "DGPP_ROCE_DEVICES=rocep1s0f0,rocep1s0f1,roceP2p1s0f0,roceP2p1s0f1" \
    -e "DGPP_BUS_ENGINE_CPU=19" \
    -e "MALLOC_ARENA_MAX=2" \
    -e "MALLOC_MMAP_THRESHOLD_=1048576" \
    -e "DGPP_NCCL_TOKEN_PARTITION_MIN_ROWS=12" \
    -e "DGPP_DRAFT_SLIDING_WINDOW=4096" \
    -e "DGPP_ERGO_LAZY_KV=${DGPP_ERGO_LAZY_KV:-0}" \
    -e "DGPP_LOG_LEVEL=info" \
    -e "NCCL_SOCKET_IFNAME=${NCCL_SOCKET_IFNAME}" \
    -e "NCCL_IB_HCA==rocep1s0f0,rocep1s0f1,roceP2p1s0f0,roceP2p1s0f1" \
    -e "NCCL_IB_SUBNET_PREFIX_LEN=24" \
    -e "NCCL_IB_SUBNET_AWARE_ROUTING=1" \
    "${extra_env[@]}" \
    -e "NCCL_SWITCHLESS_RING_ONLY=1" \
    -e "NCCL_ALGO=Ring" \
    -e "NCCL_PROTO=^LL128" \
    -e "NCCL_LL_THRESHOLD=262144" \
    -e "NCCL_BUFFSIZE=4194304" \
    -e "NCCL_MIN_NCHANNELS=4" \
    -e "NCCL_MAX_NCHANNELS=4" \
    -e "NCCL_NET_PLUGIN=none" \
    -e "NCCL_RUNTIME_CONNECT=0" \
    -e "NCCL_IB_DISABLE=0" \
    -e "HF_HUB_CACHE=${MODEL_ROOT}/hf-cache" \
    --entrypoint "${STAGE_DIR}/bin/dgpp-serve" \
    "${IMAGE}" \
    --config "${STAGE_DIR}/configs/${cfg}" \
    --rank "${rank}" \
    --model-alias "${alias}" >/dev/null
}

mk_ctr "ergo-dgpp-r${rank}"      "cluster_ergo_exl3_308_nccl_w4.json"           "ergo-exl3-3.08bpw"
mk_ctr "ergo-unc-dgpp-r${rank}"  "cluster_ergo_uncensored_308_nccl_w4.json"     "ergo-uncensored-exl3-3.08bpw"
mk_ctr "dsv41-exl3-r${rank}"     "cluster_dsv41_exl3_35_nccl_w4.json"           "deepseek-v41-flash-exl3-3.5bpw"
mk_ctr "dsv41-mxfp4-unc-r${rank}" "cluster_dsv41_mxfp4_uncensored_nccl_w4.json" "deepseek-v41-flash-mxfp4-uncensored"
mk_ctr "dsv41-exl3-unc-r${rank}" "cluster_dsv41_exl3_35_uncensored_nccl_w4.json" "deepseek-v41-flash-exl3-3.5bpw-uncensored"
echo "=== $(hostname) (rank ${rank}) ==="
docker ps -a --format '  [{{.Names}}] {{.Status}}' | grep -E 'glm-srv|ergo-|dsv41-'
