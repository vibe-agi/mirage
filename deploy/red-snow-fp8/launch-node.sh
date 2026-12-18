#!/usr/bin/env bash
set -euo pipefail

rank=${1:?usage: launch-node.sh NODE_RANK}
case "$rank" in
  0|1|2|3) ;;
  *) echo "NODE_RANK must be 0..3" >&2; exit 2 ;;
esac

image=${RED_SNOW_IMAGE:-red-snow-sglang:v0.5.23-gb10-f07b6da}
model=${RED_SNOW_MODEL:-$HOME/models/RED-SNOW-5.3-FLASH-FP8-ATTN-BF16-de7a4bc}
api_key_file=${RED_SNOW_API_KEY_FILE:-$HOME/red-snow-fp8-deploy/api-key}
cache=${RED_SNOW_CACHE:-$HOME/red-snow-fp8-deploy/cache}
hook=${RED_SNOW_HOOK:-$HOME/red-snow-fp8-deploy/hook}
nccl_dir=${RED_SNOW_NCCL_DIR:-$HOME/tp4-ring/bin/lib}
nccl_so=${RED_SNOW_NCCL_SO:-$nccl_dir/libnccl.so.2.30.7}
patches_baked=${RED_SNOW_SGLANG_PATCHES_BAKED:-1}
draft_model=${RED_SNOW_DRAFT_MODEL:-}
dflash_tokens=${RED_SNOW_DFLASH_TOKENS:-5}
max_running_requests=${RED_SNOW_MAX_RUNNING_REQUESTS:-16}
max_mamba_cache_size=${RED_SNOW_MAX_MAMBA_CACHE_SIZE:-128}
mem_fraction_static=${RED_SNOW_MEM_FRACTION_STATIC:-0.82}
name="red-snow-fp8-rank${rank}"

test -f "$model/config.json"
test -f "$model/model.safetensors.index.json"
test -f "$model/chat_template.jinja"
test -d "$nccl_dir"
test -f "$nccl_so"
test -f "$hook/sitecustomize.py"
test -f "$hook/patch_sglang.py"
test -f "$hook/red_snow_loader.py"
install -d -m 0755 "$cache"

image_ld=$(docker image inspect "$image" --format '{{range .Config.Env}}{{println .}}{{end}}' |
  sed -n 's/^LD_LIBRARY_PATH=//p' | head -n 1)
if [[ -z "$image_ld" ]]; then
  image_ld=/usr/local/nvidia/lib:/usr/local/nvidia/lib64:/usr/local/cuda/lib64
fi

if docker container inspect "$name" >/dev/null 2>&1; then
  echo "container already exists: $name" >&2
  exit 1
fi

api_args=()
if [[ "$rank" == 0 && -s "$api_key_file" ]]; then
  api_args=(--api-key "$(<"$api_key_file")")
fi

draft_mount=()
speculative_args=()
if [[ -n "$draft_model" ]]; then
  test -f "$draft_model/config.json"
  test -f "$draft_model/model.safetensors"
  max_running_requests=${RED_SNOW_DFLASH_MAX_RUNNING_REQUESTS:-2}
  max_mamba_cache_size=${RED_SNOW_DFLASH_MAX_MAMBA_CACHE_SIZE:-12}
  mem_fraction_static=${RED_SNOW_DFLASH_MEM_FRACTION_STATIC:-0.84}
  draft_mount=(--mount "type=bind,src=$draft_model,dst=/draft-model,readonly")
  speculative_args=(
    --trust-remote-code
    --speculative-algorithm DFLASH
    --speculative-draft-model-path /draft-model
    --speculative-draft-model-quantization unquant
    --speculative-draft-attention-backend flashinfer
    --speculative-num-draft-tokens "$dflash_tokens"
  )
fi

exec docker run --detach \
  --name "$name" \
  --restart unless-stopped \
  --gpus all \
  --privileged \
  --network host \
  --ipc host \
  --ulimit memlock=-1:-1 \
  --env "LD_LIBRARY_PATH=/opt/tp4-nccl/lib:$image_ld" \
  --env PYTHONPATH=/opt/red-snow-hook \
  --env "RED_SNOW_SGLANG_PATCHES_BAKED=$patches_baked" \
  --env SGLANG_DSA_MQA_LOGITS_FREE_MEM_FRACTION=0.01 \
  --env NCCL_SWITCHLESS_RING_ONLY=1 \
  --env NCCL_ALGO=Ring \
  --env 'NCCL_PROTO=^LL128' \
  --env NCCL_MIN_NCHANNELS=2 \
  --env NCCL_MAX_NCHANNELS=2 \
  --env NCCL_BUFFSIZE=1048576 \
  --env NCCL_RUNTIME_CONNECT=0 \
  --env NCCL_IB_SUBNET_AWARE_ROUTING=1 \
  --env NCCL_IB_SUBNET_PREFIX_LEN=24 \
  --env NCCL_IB_DISABLE=0 \
  --env 'NCCL_IB_HCA==rocep1s0f0,rocep1s0f1,roceP2p1s0f0,roceP2p1s0f1' \
  --env NCCL_SOCKET_IFNAME=wlP9s9 \
  --env NCCL_NET_PLUGIN=none \
  --env GLOO_SOCKET_IFNAME=wlP9s9 \
  --env NCCL_DEBUG=INFO \
  --env TOKENIZERS_PARALLELISM=false \
  --mount "type=bind,src=$model,dst=/model,readonly" \
  --mount "type=bind,src=$cache,dst=/root/.cache" \
  --mount "type=bind,src=$hook,dst=/opt/red-snow-hook,readonly" \
  ${draft_mount[@]+"${draft_mount[@]}"} \
  --mount "type=bind,src=$nccl_dir,dst=/opt/tp4-nccl/lib,readonly" \
  --mount "type=bind,src=$nccl_so,dst=/opt/sglang/lib/python3.12/site-packages/nvidia/nccl/lib/libnccl.so.2,readonly" \
  --entrypoint python3 \
  "$image" \
  -c 'import runpy, sitecustomize
if not getattr(sitecustomize, "RED_SNOW_READY", False):
    raise SystemExit("RED-SNOW required loader is missing")
runpy.run_module("sglang.launch_server", run_name="__main__", alter_sys=True)' \
  --model-path /model \
  --served-model-name red-snow-5.3-flash-fp8 \
  --chat-template /model/chat_template.jinja \
  --dtype bfloat16 \
  --load-format safetensors \
  --quantization modelopt_fp8 \
  --tp-size 4 \
  --nnodes 4 \
  --node-rank "$rank" \
  --dist-init-addr "${RED_SNOW_DIST_INIT_ADDR:-node-0:20000}" \
  --nccl-port 29601 \
  --attention-backend dsa \
  --dsa-prefill-backend triton_sparse_mla \
  --dsa-decode-backend triton \
  --linear-attn-backend triton \
  --moe-runner-backend triton \
  --kv-cache-dtype bfloat16 \
  --mamba-ssm-dtype float32 \
  --max-mamba-cache-size "$max_mamba_cache_size" \
  ${speculative_args[@]+"${speculative_args[@]}"} \
  --context-length 1048576 \
  --chunked-prefill-size 2048 \
  --max-prefill-tokens 2048 \
  --max-running-requests "$max_running_requests" \
  --mem-fraction-static "$mem_fraction_static" \
  --watchdog-timeout 1200 \
  --random-seed 42 \
  --reasoning-parser glm45 \
  --tool-call-parser glm47 \
  --default-chat-template-kwargs '{"enable_thinking":true}' \
  --mm-feature-transport cpu \
  --enable-metrics \
  --log-level warning \
  --log-level-http warning \
  --host 0.0.0.0 \
  --port 18971 \
  ${api_args[@]+"${api_args[@]}"}
