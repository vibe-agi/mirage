#!/bin/sh
# Main-only, sequential offline measurement. Does not change Package or online runtime.
set -eu
MIRAGE_MEASURE_ROOT=${1:?fresh existing /tmp/mirage-qb-indexer-m2-measure.* directory}
case "$MIRAGE_MEASURE_ROOT" in /tmp/mirage-qb-indexer-m2-measure.*) ;; *) exit 2 ;; esac
test -d "$MIRAGE_MEASURE_ROOT"
for operation in q_b indexer_q_b; do
  for replica in a b; do
    case "$replica" in
      a) norm=/tmp/mirage-norm-rope-m2-upstream-a.G68JcD/run
         norm_sha=df47d010cb621daca4756695a34d59d8d845bd051cf962dc7e2c11b81fca4c36 ;;
      b) norm=/tmp/mirage-norm-rope-m2-upstream-b.mfnMZS/run
         norm_sha=854d71fbde6d029f5aedae40e072fbcf422e9b7dc138d18635a07aa6d98d736a ;;
    esac
    label=$operation-$replica
    test ! -e "$MIRAGE_MEASURE_ROOT/$label"
    status=0
    docker run --rm --pull=never --gpus all --network none --ipc host \
      --memory 96g --memory-swap 96g --security-opt seccomp=unconfined \
      --cap-add IPC_LOCK --ulimit memlock=-1:-1 --ulimit nofile=4096:4096 \
      -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONOPTIMIZE=0 \
      -e PYTHONPATH=/source/src:/source/runtime/experiments/glm_moe_dsa \
      -e GLOO_SOCKET_IFNAME=lo -e NCCL_SOCKET_IFNAME=lo \
      --mount type=bind,src=/home/null/Code/github/vibe-agi/mirage,dst=/source,readonly \
      --mount type=bind,src=/tmp/mirage-prefix-closure.1RqYrt/prefix0-build/model,dst=/package,readonly \
      --mount type=bind,src=/home/null/.cache/huggingface/hub/models--zai-org--GLM-5.3,dst=/hf-model,readonly \
      --mount type=bind,src=/tmp/vllm-487ecf187,dst=/vllm-source,readonly \
      --mount type=bind,src=/tmp/deepgemm-8b1392b97,dst=/deepgemm-source,readonly \
      --mount "type=bind,src=$norm,dst=/norm,readonly" \
      --mount "type=bind,src=$MIRAGE_MEASURE_ROOT,dst=/out" \
      --entrypoint /bin/sh \
      sha256:6d19a1f1449fbd5a7a4fa525136311b9b3f5ce4c1e4e717d6823e625e1dcbdfa \
      -c 'set -eu; python3 -B "$@"' measure \
      "/source/runtime/experiments/glm_moe_dsa/${operation}_probe.py" \
      --tokens 2 --package /package \
      --expected-model-root-sha256 1a28dd005b11bb32729ced6d8ecd520f3f5f9ced6a31798202fb33e44a3a3ee4 \
      --model-root /hf-model/snapshots/187fb9fff6319062325ff825627ef6db084d9bc6 \
      --vllm-source /vllm-source --deepgemm-source /deepgemm-source \
      --image-binding /source/reports/glm53-753b-vllm-reference-image.json \
      --norm-receipt /norm/receipt.json --norm-receipt-sha256 "$norm_sha" \
      --output "/out/$label" \
      > "$MIRAGE_MEASURE_ROOT/$label.stdout.log" 2> "$MIRAGE_MEASURE_ROOT/$label.stderr.log" || status=$?
    printf '%s\n' "$status" > "$MIRAGE_MEASURE_ROOT/$label.exit-status"
    printf '%s exit %s\n' "$label" "$status"
    test "$status" -eq 0
  done
done
