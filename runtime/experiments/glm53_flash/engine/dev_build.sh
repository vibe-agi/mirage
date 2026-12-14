#!/bin/bash
# From the operator machine: sync runtime/backends/glm53_flash, the DeepSeek M7 sampler sources and this directory to
# node-0, build there in the PyTorch container (build.sh), copy bin/glm_engine* to the other three Sparks. Prints
# the binary's sha256 prefix. Stops (exit 1, nothing copied) when build.sh fails, so a failed link never leaves an old
# binary looking freshly built. bin/sample_test and bin/m7_ref stay on node-0.
set -euo pipefail
ROOT=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
SRC=/home/mirage/glm-native/src
tar -C "$ROOT/runtime/backends/glm53_flash" -cf - include cuda tests | \
  ssh -o BatchMode=yes mirage@node-0 "rm -rf $SRC/backend && mkdir -p $SRC/backend $SRC/engine && tar -C $SRC/backend -xf -"
tar -C "$ROOT/runtime/modules/tp2_serving" -cf - rdma_gather.cu rdma_gather.hpp rdma_fabric.cu rdma_fabric.hpp \
    rdma_gather_plan.hpp rdma_bulk_proxy.hpp rdma_idle_gate.hpp | \
  ssh -o BatchMode=yes mirage@node-0 "rm -rf $SRC/rdma && mkdir -p $SRC/rdma && tar -C $SRC/rdma -xf -"
tar -C "$ROOT/runtime/modules/cuda_core" -cf - sm121_ptx.cuh moe_expert_loop.cuh dflash_core.cuh sparse_mla_core.cuh | \
  ssh -o BatchMode=yes mirage@node-0 "rm -rf $SRC/cuda_core && mkdir -p $SRC/cuda_core && tar -C $SRC/cuda_core -xf -"
{ tar -C "$ROOT/runtime/modules/model_runtime" -cf - session_backend_service.cpp session_backend_service.hpp \
    cursor_backend_service.cpp cursor_backend_service.hpp sampling_params.hpp joint_decode.hpp session_wire_fields.hpp; } | \
  ssh -o BatchMode=yes mirage@node-0 "rm -rf $SRC/serving && mkdir -p $SRC/serving && tar -C $SRC/serving -xf -"
# the M7 exact sampler, compiled in unchanged: sampler/src/{sampler.cu,sampler_math.cuh},
# sampler/include/mirage/backends/deepseek_v4_ffn/sampler.hpp
tar -C "$ROOT/runtime/backends/deepseek_v4_ffn" -cf - src/sampler.cu src/sampler_math.cuh \
    include/mirage/backends/deepseek_v4_ffn/sampler.hpp | \
  ssh -o BatchMode=yes mirage@node-0 "rm -rf $SRC/sampler && mkdir -p $SRC/sampler && tar -C $SRC/sampler -xf -"
scp -q "$ROOT"/runtime/src/strict_json.hpp mirage@node-0:$SRC/serving/
scp -q "$ROOT"/runtime/experiments/glm53_flash/engine/{engine.cu,shard.py,shard_draft.py} mirage@node-0:$SRC/engine/
scp -q "$ROOT"/runtime/experiments/glm53_flash/engine/build.sh mirage@node-0:$SRC/
ssh -o BatchMode=yes mirage@node-0 "cd $SRC && docker run --rm --user \$(id -u):\$(id -g) -v $SRC:/src -w /src \
  --entrypoint bash nvcr.io/nvidia/pytorch:25.09-py3 ./build.sh > $SRC/build.log 2>&1; echo \$? > $SRC/build.rc; \
  grep -v -E '^\$|pynvml' $SRC/build.log | grep -v '^total\|^d\|^-' || true"
rc=$(ssh -o BatchMode=yes mirage@node-0 "cat $SRC/build.rc") || rc="unknown (no build.rc)"
if [ "$rc" != 0 ]; then echo "dev_build: build.sh failed (rc $rc; $SRC/build.log on node-0): nothing copied" >&2; exit 1; fi
for b in $(ssh -o BatchMode=yes mirage@node-0 "cd $SRC/bin && ls glm_engine*"); do
  for h in node-1 node-2 node-3; do
    ssh -o BatchMode=yes mirage@node-0 "cat $SRC/bin/$b" | \
      ssh -o BatchMode=yes mirage@$h "mkdir -p $SRC/bin && cat > $SRC/bin/$b.new && chmod +x $SRC/bin/$b.new && mv $SRC/bin/$b.new $SRC/bin/$b"
  done
done
ssh -o BatchMode=yes mirage@node-0 "sha256sum $SRC/bin/glm_engine | cut -c1-16"
