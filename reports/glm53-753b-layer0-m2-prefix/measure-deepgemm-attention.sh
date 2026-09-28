#!/bin/sh
# Main-only, two isolated original-call replays; never a throughput benchmark.
set -eu
root=${1:?fresh existing private measurement directory}
case "$root" in /tmp/mirage-deepgemm-attention-m2.*) ;; *) exit 2 ;; esac
test -d "$root"
test ! -e "$root/deepgemm-attention-trace.so"
image=sha256:6d19a1f1449fbd5a7a4fa525136311b9b3f5ce4c1e4e717d6823e625e1dcbdfa
docker run --rm --pull=never --network none \
  --mount type=bind,src=/home/null/Code/github/vibe-agi/mirage,dst=/source,readonly \
  --mount "type=bind,src=$root,dst=/out" --entrypoint /bin/sh "$image" -c 'set -eu
    sdk=/usr/local/lib/python3.12/dist-packages/nvidia/cu13
    source=/source/reports/glm53-753b-layer0-m2-prefix/deepgemm-attention-trace.cpp
    g++ --version
    g++ -std=c++17 -shared -fPIC -O2 -Wall -Wextra -Werror -pthread \
      -I"$sdk/include" -I/usr/local/cuda/include "$source" \
      -L/usr/local/cuda/lib64/stubs -lcuda -L"$sdk/lib" \
      -Wl,-rpath,"$sdk/lib" -l:libcupti.so.13 -o /out/deepgemm-attention-trace.so
    sha256sum "$source" /out/deepgemm-attention-trace.so "$sdk/lib/libcupti.so.13" \
      "$sdk/include/generated_cuda_meta.h" "$sdk/include/cupti_driver_cbid.h" \
      "$sdk/include/cupti_callbacks.h" /usr/local/cuda/include/cuda.h
  ' > "$root/trace-build.log" 2>&1
for replica in a b; do
  test ! -e "$root/$replica"
  status=0
  docker run --rm --pull=never --gpus all --network none --ipc host \
    --memory 96g --memory-swap 96g --security-opt seccomp=unconfined \
    --cap-add IPC_LOCK --ulimit memlock=-1:-1 --ulimit nofile=4096:4096 \
    -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONOPTIMIZE=0 \
    -e PYTHONPATH=/source/src:/source/runtime/experiments/glm_moe_dsa \
    -e GLOO_SOCKET_IFNAME=lo -e NCCL_SOCKET_IFNAME=lo \
    --mount type=bind,src=/home/null/Code/github/vibe-agi/mirage,dst=/source,readonly \
    --mount type=bind,src=/home/null/.cache/huggingface/hub/models--zai-org--GLM-5.3,dst=/hf-model,readonly \
    --mount type=bind,src=/tmp/vllm-487ecf187,dst=/vllm-source,readonly \
    --mount type=bind,src=/tmp/deepgemm-8b1392b97,dst=/deepgemm-source,readonly \
    --mount type=bind,src=/tmp/mirage-attention-m2-measure.1kMfbX,dst=/reference,readonly \
    --mount "type=bind,src=$root,dst=/out" --entrypoint /bin/sh "$image" \
    -c 'set -eu; python3 -B /source/reports/glm53-753b-layer0-m2-prefix/measure-deepgemm-attention.py "$@"' replay \
    --reference /reference --source /hf-model/snapshots/187fb9fff6319062325ff825627ef6db084d9bc6 \
    --vllm-source /vllm-source --deepgemm-source /deepgemm-source \
    --image-binding /source/reports/glm53-753b-vllm-reference-image.json \
    --trace-library /out/deepgemm-attention-trace.so --output "/out/$replica" \
    > "$root/$replica.stdout.log" 2> "$root/$replica.stderr.log" || status=$?
  printf '%s\n' "$status" > "$root/$replica.exit-status"
  printf '%s exit %s\n' "$replica" "$status"
  test "$status" -eq 0
done
