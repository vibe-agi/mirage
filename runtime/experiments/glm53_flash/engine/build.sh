#!/bin/bash
# Build glm_engine and the kernel tests inside nvcr.io/nvidia/pytorch:25.09-py3 (CUDA 13.0, NCCL 2.27 headers; the
# runtime preloads the ring NCCL 2.30.7). Run from the source root that holds backend/, engine/, rdma/, serving/ and
# sampler/ (the DeepSeek M7 sampler the engine's sampled decoding draws with). Exits non-zero if any target failed (a
# failed link must not leave an old bin/glm_engine looking current).
set -euo pipefail
JSON=/opt/pytorch/pytorch/third_party/nlohmann/single_include
FLAGS="-O3 -std=c++20 -gencode arch=compute_121a,code=sm_121a -lineinfo -Ibackend/include -Icuda_core -Isampler/include -I$JSON"
BUILD_JOBS="${BUILD_JOBS:-2}"
mkdir -p bin
pids=()
run_job() {
  while [ "$(jobs -rp | wc -l)" -ge "$BUILD_JOBS" ]; do
    wait -n || fail=1
  done
  "$@" &
  pids+=($!)
}
fail=0
run_job nvcc $FLAGS backend/cuda/fp8t.cu backend/cuda/moe_gemm.cu backend/cuda/gemv.cu backend/cuda/glue.cu backend/cuda/sparse_mla.cu backend/tests/fp8t_test.cu -o bin/fp8t_test
run_job nvcc $FLAGS backend/cuda/fp4moe.cu backend/cuda/moe_gemm.cu backend/cuda/fp8t.cu backend/cuda/gemv4.cu backend/tests/fp4_test.cu -o bin/fp4_test
run_job nvcc $FLAGS -DMIRAGE_HAVE_RDMA_GATHER -DMIRAGE_HAVE_RDMA_FABRIC -DMIRAGE_HAVE_SERVING -Irdma -Iserving backend/cuda/*.cu sampler/src/sampler.cu \
  rdma/rdma_gather.cu rdma/rdma_fabric.cu serving/session_backend_service.cpp serving/cursor_backend_service.cpp engine/engine.cu -lnccl \
  -l:libibverbs.so.1 -ldl -lpthread -o bin/glm_engine
# sampling unit tests on one GPU (U0-U3 of docs/plans/glm-sampling-design.md) and the host M7 reference (gates 0 / 4);
# the reference's fp32 sequence must not be contracted into FMAs (sampler_math.cuh)
run_job nvcc $FLAGS -Isampler/src -Xcompiler -ffp-contract=off backend/cuda/sample.cu sampler/src/sampler.cu backend/tests/sample_test.cu \
  -o bin/sample_test
run_job g++ -O2 -std=c++20 -ffp-contract=off -Ibackend/include -Isampler/include -Isampler/src -I$JSON backend/tests/m7_ref.cpp \
  -o bin/m7_ref
# the vision tower (roadmap #4 phase 2): the kernel / tower gates on one GPU (G2 / G3), and its host side (the strict
# weight loader, patch order, RoPE, the FP32 CPU tower) checked on the CPU. No FP contraction in the host code: the
# pixel path must equal glm_media.pixel_values bit for bit (aarch64 g++ fuses a * b + c by default; the tests probe it)
run_job nvcc $FLAGS -Xcompiler -ffp-contract=off backend/cuda/vision.cu backend/tests/vision_test.cu -o bin/vision_test
run_job g++ -O2 -std=c++20 -ffp-contract=off -Ibackend/include -I$JSON backend/tests/vision_host_test.cpp -lpthread \
  -o bin/vision_host_test
# the media path's host logic (media_core.h: SHA-256, identity registry, placements, staging plan), CPU only
run_job g++ -O2 -std=c++20 -Ibackend/include backend/tests/media_core_test.cpp -o bin/media_core_test
# the context-window arithmetic (roadmap #5: ctx_limits.h -- bytes per token, the --max-tokens / --prefill-chunk bounds,
# int32 headroom, the cursor command bound), CPU only; run as bin/ctx_limits_test serving/cursor_backend_service.cpp
run_job g++ -O2 -std=c++20 -Ibackend/include backend/tests/ctx_limits_test.cpp -o bin/ctx_limits_test
# the media bookkeeping (media_core.h SlotMedia) driven by the real session engine, CPU only
run_job g++ -O2 -std=c++20 -Ibackend/include -Iserving -I$JSON backend/tests/media_session_test.cpp serving/session_backend_service.cpp \
  -o bin/media_session_test
# the multi-slot host logic (slot_core.h: the command slot word, the shared snapshot pool, per-slot sizes), CPU only
run_job g++ -O2 -std=c++20 -Ibackend/include backend/tests/slot_core_test.cpp -o bin/slot_core_test
# idle-aware waiting (coolidle phase A, docs/plans/glm-coolidle.md; idle_core.h: the switches and their refusals, rank
# 0's input poll timeout, the follower's action per command, the park bounds, the coolidle lines), CPU only (U5)
run_job g++ -O2 -std=c++20 -Ibackend/include backend/tests/idle_core_test.cpp -o bin/idle_core_test
# coolidle's protocol model (U4, a model of the verbs code): four ranks over a fake clock with the real gate, park policy
# and canary (rdma/rdma_idle_gate.hpp), the relay plan (rdma/rdma_gather_plan.hpp) and idle_core.h's rules, CPU only
run_job g++ -O2 -std=c++20 -Ibackend/include -Irdma backend/tests/idle_protocol_test.cpp -o bin/idle_protocol_test
# the 2-way joint verify (roadmap #3 phase 1): its kernels and copies on one GPU (G1), its host logic on a CPU
run_job nvcc $FLAGS backend/cuda/glue.cu backend/cuda/joint.cu backend/cuda/dflash.cu backend/cuda/step.cu backend/cuda/mhc.cu backend/cuda/indexer.cu backend/tests/joint_test.cu -o bin/joint_test
run_job g++ -O2 -std=c++20 -Ibackend/include backend/tests/joint_core_test.cpp -o bin/joint_core_test
# the joint verify's passengers (GlmSlot's bookkeeping on a fake device) driven by the real session engine, CPU only
run_job g++ -O2 -std=c++20 -Ibackend/include -Iserving -I$JSON backend/tests/joint_session_test.cpp serving/session_backend_service.cpp \
  -o bin/joint_session_test
# fast prefill phase 1 (gate K): the exact-order indexer == indexer.cu's rows path bit for bit, one GPU; its host
# reference and contraction canary must not be fused (-ffp-contract=off). idx_sass_guard.py (run below on the built
# objects) records the FP instruction mix of both scorers' epilogues (no FFMA outside the dot chains)
run_job nvcc $FLAGS -Xcompiler -ffp-contract=off backend/cuda/indexer.cu backend/cuda/indexer_exact.cu backend/tests/idx_exact_test.cu \
  -o bin/idx_exact_test
# fast prefill phase 2a (gate K2a): the mHC pre-block over a whole chunk == the 16-row path, byte for byte, one GPU
run_job nvcc $FLAGS backend/cuda/mhc.cu backend/tests/mhc_chunk_test.cu -o bin/mhc_chunk_test
# fast prefill phase 2b (gate K2b): the exact-order chunk GEMMs == gemv.cu's GEMVs per 16-row slice, byte for byte
run_job nvcc $FLAGS backend/cuda/gemv.cu backend/cuda/gemm_exact.cu backend/tests/gemm_exact_test.cu -o bin/gemm_exact_test
# Wave 2: vectorized FP8->BF16 dequant + cuBLAS BF16 TC GEMM parity vs gemm_exact (dlopen libcublas.so.13)
run_job nvcc $FLAGS backend/cuda/gemv.cu backend/cuda/gemm_exact.cu backend/tests/cublas_prefill_test.cu -ldl -o bin/cublas_prefill_test
# fast prefill phase 2 (phase 0's D4 follow-up, report only): the KDA recurrence's per-launch / per-row cost split
run_job nvcc $FLAGS backend/cuda/span.cu backend/cuda/kda.cu backend/tests/kda_bench.cu -o bin/kda_bench
# memory M1 (gate K-M1, docs/plans/glm-memory.md section 2.11): the indexer entries' ring pair (entry_ring.cu) ==
# step.cu's pair on a full table, bit for bit, one GPU; entry_ring_sass_guard.py (run below) checks its FP mix
run_job nvcc $FLAGS backend/cuda/step.cu backend/cuda/entry_ring.cu backend/tests/entry_ring_test.cu -o bin/entry_ring_test
# fast prefill phase 2d + Apex Prefill #2/#3: QSHARE, ELOOP, PREQUANT, dense_ffn_chunk == moe_rows, ATOMIC_COMBINE diff
run_job nvcc $FLAGS backend/cuda/moe_gemm.cu backend/cuda/fp8t.cu backend/tests/moe_qshare_test.cu -o bin/moe_qshare_test
# Apex Prefill #1 + Wave 2 WY: register-resident chunk KDA & Chunk-32 WY Dual-TF32 KDA + n_pend > 0 flush gates
run_job nvcc $FLAGS backend/cuda/span.cu backend/tests/kda_chunk_test.cu -o bin/kda_chunk_test
run_job nvcc $FLAGS backend/cuda/span.cu backend/tests/kda_wy_test.cu -o bin/kda_wy_test
run_job g++ -O2 -std=c++20 -ffp-contract=off backend/tests/kda_chunk_host_test.cpp -lm -o bin/kda_chunk_host_test
# Apex Decode #3: O(1) 4-gram lossless Suffix / Prompt Lookup matcher (CPU only)
run_job g++ -O2 -std=c++20 -Ibackend/include backend/tests/suffix_core_test.cpp -o bin/suffix_core_test
# fast prefill phase 2e (gate K2e): the sparse MLA with its projections over a whole group == per 16 rows, byte for
# byte (run once with MIRAGE_GLM53_MLA_FMA=1 and once without: both attend kernels)
run_job nvcc $FLAGS backend/cuda/sparse_mla.cu backend/tests/mla_chunk_test.cu -o bin/mla_chunk_test
# fast prefill phase 3, P3.1 (offline gate O-host): the row-owner indexer's host logic (prefill_owner.h: the sub-span
# owners, c_lists' parts, rows and size, every rank's gathers, the exit re-seed of the chunk state header), CPU only
run_job g++ -O2 -std=c++20 -Ibackend/include backend/tests/prefill_owner_test.cpp -o bin/prefill_owner_test
# fast prefill phase 3, P3.2 (offline gate O-host): mhc_pre_partial_t's transposed schedule == mhc_pre_partial's
# butterfly, bit for bit, in a CPU FP32 emulation of one CTA (no host FP contraction: -ffp-contract=off)
run_job g++ -O2 -std=c++20 -ffp-contract=off backend/tests/mhc_tree_emul_test.cpp -o bin/mhc_tree_emul_test
for p in "${pids[@]}"; do wait "$p" || fail=1; done
if [ "$fail" = 0 ]; then  # the guard is part of gate K: no cuobjdump in the image fails the build too
  if ! command -v cuobjdump >/dev/null; then echo "SASS GUARD FAILED: no cuobjdump on PATH"; fail=1
  else
    # fast prefill phase 3 K1 (gate K): mhc_pre_partial_t's 100 leaves, 99 shuffles and tree levels (mhc_sass_guard.py)
    cuobjdump -sass bin/mhc_chunk_test > bin/mhc_chunk_test.sass && python3 -I backend/tests/mhc_sass_guard.py bin/mhc_chunk_test.sass \
      || { echo "SASS GUARD FAILED"; fail=1; }
    cuobjdump -sass bin/idx_exact_test > bin/idx_exact_test.sass && python3 -I backend/tests/idx_sass_guard.py bin/idx_exact_test.sass \
      || { echo "SASS GUARD FAILED"; fail=1; }
    cuobjdump -sass bin/entry_ring_test > bin/entry_ring_test.sass && \
      python3 -I backend/tests/entry_ring_sass_guard.py bin/entry_ring_test.sass || { echo "SASS GUARD FAILED (M1)"; fail=1; }
    # M1: every entry / pool-key pair of the engine goes through index_entries (the ring has no table to write)
    python3 -I backend/tests/entry_ring_sites.py engine/engine.cu || { echo "M1 SITE CHECK FAILED"; fail=1; }
  fi
fi
ls -la bin
[ "$fail" = 0 ] || { echo "BUILD FAILED"; exit 1; }
