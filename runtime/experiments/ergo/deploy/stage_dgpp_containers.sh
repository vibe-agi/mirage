#!/usr/bin/env bash
# Offline Staging Script for Mirage Switchless-Ring dgpp-serve Containers (4x DGX Spark).
#
# Safety Contract (AGENTS.md):
# - Copies dgpp-serve binary + cluster JSONs to /opt/mirage-dgpp on all 4 Sparks.
# - Creates STOPPED Docker containers (`docker create`, NEVER `docker start`!).
# - NEVER stops, restarts, or interferes with live serving containers (`glm-srv-r0..3`).
# - Actual activation is performed ONLY via `mirage-ctl activate <recipe>` after approval.

set -euo pipefail

SSH_USER="${SSH_USER:-mirage}"
IMAGE="${IMAGE:-mirage-glm:py3.12.16-d9817cff8a52}"
STAGE_DIR="${STAGE_DIR:-/opt/mirage-dgpp}"
MODEL_ROOT="${MODEL_ROOT:-/data/models}"
NCCL_LIB_DIR="${NCCL_LIB_DIR:-/opt/tp4-nccl/lib}"
NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-wlP9s9}"
BINARY_PATH="${BINARY_PATH:-}"
DEPLOY_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DRY_RUN="${DRY_RUN:-0}"

# List hosts by logical rank. The mounted ring.order gives the physical cycle.
if [[ -n "${HOSTS_LIST:-}" ]]; then
  read -r -a HOSTS <<< "${HOSTS_LIST}"
else
  HOSTS=("node-0" "node-1" "node-2" "node-3")
fi

usage() {
  cat <<'EOF'
Usage: stage_dgpp_containers.sh --binary /path/to/dgpp-serve [options]
  --binary PATH          Compiled ARM64 sm_121a dgpp-serve binary (required)
  --image IMAGE          Existing Spark Docker image (default: mirage-glm:py3.12.16-d9817cff8a52)
  --stage-dir DIR        Remote install directory (default: /opt/mirage-dgpp)
  --model-root DIR       Remote models directory (default: /data/models)
  --dry-run              Print commands without modifying Sparks
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --binary) BINARY_PATH="$2"; shift 2 ;;
    --image) IMAGE="$2"; shift 2 ;;
    --stage-dir) STAGE_DIR="$2"; shift 2 ;;
    --model-root) MODEL_ROOT="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage; exit 2 ;;
  esac
done

if [[ -z "$BINARY_PATH" || ! -f "$BINARY_PATH" ]]; then
  echo "ERROR: --binary PATH must point to compiled ARM64 dgpp-serve binary" >&2
  exit 2
fi

BIN_SHA="$(sha256sum "$BINARY_PATH" | awk '{print $1}')"
echo "== Staging Mirage dgpp-serve (STOPPED containers only; live serving untouched) =="
echo "  Binary : ${BINARY_PATH}"
echo "  SHA256 : ${BIN_SHA}"
echo "  Image  : ${IMAGE}"
echo "  Hosts  : ${HOSTS[*]}"

run_host() {
  local host="$1"; shift
  if [[ "$DRY_RUN" == "1" ]]; then
    echo "[dry-run][$host] $*"
  else
    ssh -o BatchMode=yes "${SSH_USER}@${host}" "$@"
  fi
}

create_rank_container() {
  local host="$1"
  local rank="$2"
  local cname="$3"
  local cfg_name="$4"
  local alias="$5"
  local extra_env="${6:-}"
  # Keep all four PFs separate so the Ergo bulk channels see each GID
  # exactly once and can use both PCI roots on each cable.
  if [[ "$alias" == ergo-* ]]; then
    extra_env+=" -e NCCL_NET_MERGE_LEVEL=LOC -e NCCL_IB_EXTENDED_IPV4_GIDS=1 -e NCCL_IB_PRESERVE_PCI_DOMAIN=1"
  fi

  # Safety check: refuse to overwrite an actively running container.
  local cmd
  cmd=$(cat <<EOF
set -euo pipefail
state=\$(docker inspect -f '{{.State.Status}}' '${cname}' 2>/dev/null | tr -d '\r\n' || true)
state="\${state:-missing}"
if [[ "\$state" == "running" ]]; then
  echo "REFUSING to replace running container ${cname} on ${host}" >&2
  exit 1
fi
if [[ "\$state" != "missing" ]]; then
  docker rm '${cname}' >/dev/null
fi
docker create \
  --name '${cname}' \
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
  -v '${STAGE_DIR}:${STAGE_DIR}:ro' \
  -v '${NCCL_LIB_DIR}:/opt/tp4-nccl/lib:ro' \
  -v '/usr/local/cuda/targets/sbsa-linux/lib:/opt/cuda-lib:ro' \
  -v '${MODEL_ROOT}:${MODEL_ROOT}:ro' \
  -v '/data/dgpp-resident-cache:/data/dgpp-resident-cache:rw' \
  -v '/data/dgpp-nvme-cache:/data/dgpp-nvme-cache:rw' \
  -e 'LD_PRELOAD=/opt/tp4-nccl/lib/libnccl.so.2' \
  -e 'LD_LIBRARY_PATH=/opt/tp4-nccl/lib:/opt/cuda-lib:/usr/local/cuda/targets/sbsa-linux/lib:/usr/local/nvidia/lib:/usr/local/nvidia/lib64:/usr/lib/aarch64-linux-gnu' \
  -e 'CUDA_DEVICE_MAX_CONNECTIONS=32' \
  -e 'DGPP_ROCE_DEVICES=rocep1s0f0,rocep1s0f1,roceP2p1s0f0,roceP2p1s0f1' \
  -e 'DGPP_BUS_ENGINE_CPU=19' \
  -e 'MALLOC_ARENA_MAX=2' \
  -e 'MALLOC_MMAP_THRESHOLD_=1048576' \
  -e 'DGPP_NCCL_TOKEN_PARTITION_MIN_ROWS=12' \
  -e 'DGPP_DRAFT_SLIDING_WINDOW=4096' \
  -e 'DGPP_ERGO_LAZY_KV=${DGPP_ERGO_LAZY_KV:-0}' \
  -e 'DGPP_LOG_LEVEL=info' \
  -e 'NCCL_SOCKET_IFNAME=${NCCL_SOCKET_IFNAME}' \
  -e 'NCCL_IB_HCA==rocep1s0f0,rocep1s0f1,roceP2p1s0f0,roceP2p1s0f1' \
  -e 'NCCL_IB_SUBNET_PREFIX_LEN=24' \
  -e 'NCCL_IB_SUBNET_AWARE_ROUTING=1' \
  -e 'NCCL_SWITCHLESS_RING_ONLY=1' \
  -e 'NCCL_ALGO=Ring' \
  -e 'NCCL_PROTO=^LL128' \
  -e 'NCCL_LL_THRESHOLD=262144' \
  -e 'NCCL_BUFFSIZE=4194304' \
  -e 'NCCL_MIN_NCHANNELS=4' \
  -e 'NCCL_MAX_NCHANNELS=4' \
  -e 'NCCL_NET_PLUGIN=none' \
  -e 'NCCL_RUNTIME_CONNECT=0' \
  -e 'NCCL_IB_DISABLE=0' \
  -e 'HF_HUB_CACHE=${MODEL_ROOT}/hf-cache' \
  ${extra_env} \
  --entrypoint '${STAGE_DIR}/bin/dgpp-serve' \
  '${IMAGE}' \
  --config '${STAGE_DIR}/configs/${cfg_name}' \
  --rank '${rank}' \
  --model-alias '${alias}' >/dev/null
echo "staged ${cname} (created/stopped) on ${host}"
EOF
)
  run_host "$host" "$cmd"
}

for rank in 0 1 2 3; do
  host="${HOSTS[$rank]}"
  echo "--> Staging binary & configs on ${host} (rank ${rank})"
  run_host "$host" "set -euo pipefail
mkdir -p '${STAGE_DIR}/bin' '${STAGE_DIR}/configs' '/data/dgpp-resident-cache' '/data/dgpp-nvme-cache'
link_hf() {
  local repo_key=\"\$1\" target=\"\$2\"
  mkdir -p \"${MODEL_ROOT}/hf-cache/models--\${repo_key}/refs\" \"${MODEL_ROOT}/hf-cache/models--\${repo_key}/snapshots\"
  ln -sfn \"\${target}\" \"${MODEL_ROOT}/hf-cache/models--\${repo_key}/snapshots/local\"
  printf 'local\n' > \"${MODEL_ROOT}/hf-cache/models--\${repo_key}/refs/main\"
}
link_hf 'HawkBearPig--Ergo-EXL3-3.08bpw' '${MODEL_ROOT}/ergo-exl3-3.08bpw'
link_hf 'Mirage--Ergo-Uncensored-EXL3-3.08bpw' '${MODEL_ROOT}/ergo-uncensored-exl3-3.08bpw'
link_hf 'HawkBearPig--Ergo-dspark-EXL3-4bit' '${MODEL_ROOT}/ergo-dspark-exl3-4bit'
link_hf 'LibertAIDAI--DeepSeek-V4.1-Flash-1017-EXL3-3.5bpw' '${MODEL_ROOT}/deepseek-v41-flash-1017-exl3-3.5bpw'
link_hf 'deepseek-ai--DeepSeek-V4.1-Flash-1017' '${MODEL_ROOT}/deepseek-ai/DeepSeek-V4.1-Flash-1017'
"
  if [[ "$DRY_RUN" == "1" ]]; then
    echo "[dry-run] scp dgpp-serve + configs -> ${host}:${STAGE_DIR}/"
  else
    scp -q "$BINARY_PATH" "${SSH_USER}@${host}:${STAGE_DIR}/bin/dgpp-serve.tmp"
    ssh -o BatchMode=yes "${SSH_USER}@${host}" \
      "chmod 0755 '${STAGE_DIR}/bin/dgpp-serve.tmp' && mv '${STAGE_DIR}/bin/dgpp-serve.tmp' '${STAGE_DIR}/bin/dgpp-serve' && echo '${BIN_SHA}  ${STAGE_DIR}/bin/dgpp-serve' | sha256sum -c -"
    scp -q \
      "${DEPLOY_DIR}/cluster_ergo_exl3_308_nccl_w4.json" \
      "${DEPLOY_DIR}/cluster_ergo_uncensored_308_nccl_w4.json" \
      "${DEPLOY_DIR}/cluster_dsv41_exl3_35_nccl_w4.json" \
      "${DEPLOY_DIR}/cluster_dsv41_mxfp4_uncensored_nccl_w4.json" \
      "${DEPLOY_DIR}/cluster_dsv41_exl3_35_uncensored_nccl_w4.json" \
      "${SSH_USER}@${host}:${STAGE_DIR}/configs/"
  fi

  # Pre-check overlay file presence when MODEL_ROOT is on the remote host
  run_host "$host" "if [ ! -f '${MODEL_ROOT}/overlays/wo_b_l10_35_1017.safetensors' ]; then echo 'WARN: ${MODEL_ROOT}/overlays/wo_b_l10_35_1017.safetensors missing on ${host} (required before activating uncensored dsv41 recipes)' >&2; fi"

  # Create STOPPED containers for all 5 dgpp-serve recipes (Ergo EXL3 + DeepSeek-V4.1 MXFP4/EXL3)
  create_rank_container "$host" "$rank" \
    "ergo-dgpp-r${rank}" \
    "cluster_ergo_exl3_308_nccl_w4.json" \
    "ergo-exl3-3.08bpw"

  create_rank_container "$host" "$rank" \
    "ergo-unc-dgpp-r${rank}" \
    "cluster_ergo_uncensored_308_nccl_w4.json" \
    "ergo-uncensored-exl3-3.08bpw"

  create_rank_container "$host" "$rank" \
    "dsv41-exl3-r${rank}" \
    "cluster_dsv41_exl3_35_nccl_w4.json" \
    "deepseek-v41-flash-exl3-3.5bpw"

  create_rank_container "$host" "$rank" \
    "dsv41-mxfp4-unc-r${rank}" \
    "cluster_dsv41_mxfp4_uncensored_nccl_w4.json" \
    "deepseek-v41-flash-mxfp4-uncensored"

  create_rank_container "$host" "$rank" \
    "dsv41-exl3-unc-r${rank}" \
    "cluster_dsv41_exl3_35_uncensored_nccl_w4.json" \
    "deepseek-v41-flash-exl3-3.5bpw-uncensored"
done

echo "== All containers staged in CREATED (stopped) state. Zero disruption to live serving. =="
