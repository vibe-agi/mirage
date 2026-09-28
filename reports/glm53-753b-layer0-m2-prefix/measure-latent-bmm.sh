#!/bin/sh
# Main-only: restore the frozen KV prefix, observe the selected original M2 seam.
set -eu
MIRAGE_BMM_ROOT=${1:?fresh existing measurement directory}
MIRAGE_SUFFIX_KIND=${2:-latent_bmm}
case "$MIRAGE_SUFFIX_KIND:$MIRAGE_BMM_ROOT" in
  latent_bmm:/tmp/mirage-latent-m2-measure.*|query_rope:/tmp/mirage-query-rope-m2-measure.*|attention:/tmp/mirage-attention-m2-measure.*) ;;
  *) exit 2 ;;
esac
test -d "$MIRAGE_BMM_ROOT"
set --
if [ "$MIRAGE_SUFFIX_KIND" = attention ]; then
  set -- --deepgemm-source /deepgemm-source
  test ! -e "$MIRAGE_BMM_ROOT/attention-launch-trace.so"
  test ! -e "$MIRAGE_BMM_ROOT/topk-trace.so"
  docker run --rm --pull=never --network none \
    --mount type=bind,src=/home/null/Code/github/vibe-agi/mirage,dst=/source,readonly \
    --mount "type=bind,src=$MIRAGE_BMM_ROOT,dst=/out" --entrypoint /bin/sh \
    sha256:6d19a1f1449fbd5a7a4fa525136311b9b3f5ce4c1e4e717d6823e625e1dcbdfa \
    -c 'set -eu
      g++ --version
      for kind in attention-launch topk; do
        case "$kind" in
          attention-launch) source=/source/reports/glm53-753b-layer0-m2-prefix/attention-launch-trace.cpp ;;
          topk) source=/source/runtime/experiments/glm_moe_dsa/indexer_topk_probe/trace.cpp ;;
        esac
        g++ -std=c++17 -shared -fPIC -O2 -Wall -Wextra -Werror \
          -I/usr/local/cuda/include "$source" -L/usr/local/cuda/lib64/stubs \
          -lcuda -ldl -o "/out/$kind-trace.so"
        sha256sum "$source" "/out/$kind-trace.so"
      done' > "$MIRAGE_BMM_ROOT/trace-build.log" 2>&1
fi
for replica in a b; do
  test ! -e "$MIRAGE_BMM_ROOT/$replica"
  status=0
  docker run --rm --pull=never --gpus all --network none --ipc host \
    --memory 96g --memory-swap 96g --security-opt seccomp=unconfined \
    --cap-add IPC_LOCK --ulimit memlock=-1:-1 --ulimit nofile=4096:4096 \
    -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONOPTIMIZE=0 \
    -e "MIRAGE_SUFFIX_KIND=$MIRAGE_SUFFIX_KIND" \
    -e PYTHONPATH=/source/src:/source/runtime/experiments/glm_moe_dsa \
    -e GLOO_SOCKET_IFNAME=lo -e NCCL_SOCKET_IFNAME=lo \
    --mount type=bind,src=/home/null/Code/github/vibe-agi/mirage,dst=/source,readonly \
    --mount type=bind,src=/home/null/.cache/huggingface/hub/models--zai-org--GLM-5.3,dst=/hf-model,readonly \
    --mount type=bind,src=/tmp/vllm-487ecf187,dst=/vllm-source,readonly \
    --mount type=bind,src=/tmp/deepgemm-8b1392b97,dst=/deepgemm-source,readonly \
    --mount type=bind,src=/tmp/mirage-target-layer0-m2-param-a.2GgUfo/run,dst=/reference-a,readonly \
    --mount type=bind,src=/tmp/mirage-target-layer0-m2-param-b.2HzM9D/run,dst=/reference-b,readonly \
    --mount "type=bind,src=$MIRAGE_BMM_ROOT,dst=/out" \
    --entrypoint /bin/sh \
    sha256:6d19a1f1449fbd5a7a4fa525136311b9b3f5ce4c1e4e717d6823e625e1dcbdfa \
    -c 'set -eu
      if [ "$MIRAGE_SUFFIX_KIND" = attention ]; then
        export LD_PRELOAD=/out/attention-launch-trace.so:/out/topk-trace.so
      fi
      python3 -B "$@"' measure \
    "/source/runtime/experiments/glm_moe_dsa/target_batch_reference/${MIRAGE_SUFFIX_KIND}_suffix.py" \
    --source /hf-model/snapshots/187fb9fff6319062325ff825627ef6db084d9bc6 \
    --vllm-source /vllm-source \
    --image-binding /source/reports/glm53-753b-vllm-reference-image.json \
    --reference-a /reference-a --reference-b /reference-b --output "/out/$replica" "$@" \
    > "$MIRAGE_BMM_ROOT/$replica.stdout.log" 2> "$MIRAGE_BMM_ROOT/$replica.stderr.log" || status=$?
  printf '%s\n' "$status" > "$MIRAGE_BMM_ROOT/$replica.exit-status"
  printf '%s exit %s\n' "$replica" "$status"
  test "$status" -eq 0
done
