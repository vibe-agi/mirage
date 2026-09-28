#!/usr/bin/env bash
# Main schedules this OFFLINE build in the pinned image. Mount /candidate,
# /support, /old, /shared and /flashinfer-source read-only, and a fresh /work.
# No service startup, weight Build or numerical acceptance occurs here.
set -eu
build_mode=${1:?usage: build_native.sh release-or-sanitized [text-or-no-text] [resources-or-no-resources]}
test "$#" -le 3
text_mode=${2:-no-text}
case "$text_mode" in no-text|text) ;; *) exit 2 ;; esac
resource_mode=${3:-no-resources}
case "$resource_mode" in
  no-resources) resource_audit_build=OFF ;;
  resources) resource_audit_build=ON ;;
  *) exit 2 ;;
esac
case "$build_mode" in
  release|sanitized) ;;
  *) exit 2 ;;
esac
test -f /candidate/runtime/CMakeLists.txt
test ! -e "/work/$build_mode"
export PATH=/support/build-tools/cmake/data/bin:$PATH
export CUDA_DISABLE_PTX_JIT=1 CUDA_CACHE_DISABLE=1 CUDA_FORCE_PTX_JIT=0 LC_ALL=C
export PYTHONDONTWRITEBYTECODE=1 PYTHONOPTIMIZE=0
deepgemm_include=/usr/local/lib/python3.12/dist-packages/vllm/third_party/deep_gemm/include
common=(
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
  -DFETCHCONTENT_SOURCE_DIR_NLOHMANN_JSON=/support/nlohmann-json
  -DMIRAGE_NVTX3_INCLUDE_DIR=/support/build-tools/nvidia/nvtx/include
  -DMIRAGE_BUILD_GLM_MOE_DSA_FULL_TARGET=ON
  "-DMIRAGE_FULL_TARGET_BUILD_RESOURCE_AUDIT=$resource_audit_build"
  -DMIRAGE_BUILD_GLM_MOE_DSA_PREFIX3=ON
  -DMIRAGE_NORM_ROPE_CAPTURE_DIR=/old/norm-rope-measurement
  -DMIRAGE_QUERY_ROPE_CAPTURE_DIR=/old/query-rope-measurement-bound
  -DMIRAGE_SHARED_INDEXER_CAPTURE_DIR=/shared
  "-DMIRAGE_QKV_A_DEEPGEMM_INCLUDE_DIR=$deepgemm_include"
  "-DMIRAGE_Q_B_DEEPGEMM_INCLUDE_DIR=$deepgemm_include"
  "-DMIRAGE_ATTENTION_OUTPUT_DEEPGEMM_INCLUDE_DIR=$deepgemm_include"
  "-DMIRAGE_DENSE_FFN_DEEPGEMM_INCLUDE_DIR=$deepgemm_include"
  -DMIRAGE_SPARSE_MLA_FLASHINFER_INCLUDE_DIR=/flashinfer-source/include
  -DMIRAGE_INDEXER_SELECT_SCHEDULE_CUBIN=/old/sparse-mla-measurement/deepgemm-cache/cache/kernel.sm120_paged_mqa_logits_metadata.dcd1e7a7524085575e263523b08f28ce/kernel.cubin
  -DMIRAGE_INDEXER_SELECT_LOGITS_CUBIN=/old/sparse-mla-measurement/deepgemm-cache/cache/kernel.sm120_fp8_paged_mqa_logits.4d5cc3a8cb2a486c11258fbdc2fadefa/kernel.cubin
  -DMIRAGE_INDEXER_SELECT_TOPK_CUBIN=/old/topk-original-sm120/_C_stable_libtorch.abi3.147.sm_120.cubin
)
if [ "$text_mode" = text ]; then
  # The library is built offline from locked native sources. This exact Linux
  # link contract is rustc 1.94.1's recorded native-static-libs, not a Mac guess.
  : "${MIRAGE_TEXT_LIBRARY_SHA256:?provide the independently frozen Linux staticlib SHA}"
  common+=(
    -DMIRAGE_TEXT_LIBRARY=/text-lib/libmirage_text_frontend.a
    "-DMIRAGE_TEXT_LIBRARY_SHA256=$MIRAGE_TEXT_LIBRARY_SHA256"
    '-DMIRAGE_TEXT_NATIVE_LIBS=c;m;rt;pthread;gcc_s;util;rt;pthread;m;dl;c'
    -DMIRAGE_TEXT_TEST_ASSETS=/text-assets
    -DMIRAGE_TEXT_TEST_REFERENCE=/text-reference.json
  )
fi
if [ "$build_mode" = sanitized ]; then
  common+=(
    '-DCMAKE_CXX_FLAGS=-fsanitize=address,undefined -fno-omit-frame-pointer'
    '-DCMAKE_EXE_LINKER_FLAGS=-fsanitize=address,undefined'
    '-DCMAKE_CUDA_FLAGS=-Xcompiler=-fsanitize=address -Xcompiler=-fsanitize=undefined -Xcompiler=-fno-omit-frame-pointer'
  )
fi
cmake -S /candidate/runtime -B "/work/$build_mode" "${common[@]}"
cmake --build "/work/$build_mode" --parallel 6
# CTest and GPU execution are separately scheduled; a build is not a test pass.
