#!/bin/sh
# Main-only, nine bounded Plugin cases. Not a throughput or ModelRuntime test.
set -eu
build=${1:?existing /tmp/mirage-sparse-mla-m2-native.* directory}
release_sha=${2:?independently recorded Release ELF SHA}
sanitized_sha=${3:?independently recorded sanitized ELF SHA}
native_kind=${4:-sparse_mla}
case "$native_kind:$build" in
  sparse_mla:/tmp/mirage-sparse-mla-m2-native.*|indexer_select:/tmp/mirage-indexer-m2-native.*) ;;
  *) exit 2 ;;
esac
test -d "$build"
test ! -e "$build/native-gate.log"
docker run --rm --pull=never --network none --gpus all --memory 96g --memory-swap 96g \
  --mount type=bind,src=/home/null/Code/github/vibe-agi/mirage,dst=/source,readonly \
  --mount "type=bind,src=$build,dst=/build" \
  --mount type=bind,src=/tmp/mirage-attention-m2-measure.1kMfbX,dst=/reference,readonly \
  --mount type=bind,src=/tmp/mirage-layer0-reference.63xssP/sparse-mla-measurement,dst=/m1,readonly \
  --mount type=bind,src=/usr/local/cuda-13.0/compute-sanitizer,dst=/opt/compute-sanitizer,readonly \
  --entrypoint /bin/sh \
  sha256:6d19a1f1449fbd5a7a4fa525136311b9b3f5ce4c1e4e717d6823e625e1dcbdfa -c '
    set -eu
    release_sha=$1 sanitized_sha=$2 native_kind=$3
    export PYTHONDONTWRITEBYTECODE=1 PYTHONOPTIMIZE=0
    export ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1
    export CUDA_DISABLE_PTX_JIT=1 CUDA_FORCE_PTX_JIT=0 CUDA_CACHE_DISABLE=1
    for case_name in c2-t2 c1-t1 c2-t1; do
      for mode in release sanitized memcheck; do
        variant=release sha=$release_sha
        if test "$mode" = sanitized; then variant=sanitized sha=$sanitized_sha; fi
        set --
        if test "$mode" = memcheck; then set -- --sanitizer /opt/compute-sanitizer/compute-sanitizer; fi
        python3 -B /source/runtime/backends/glm_moe_dsa_resident/$native_kind/tools/verify_m2_probe.py \
          --reference /reference --m1-reference /m1 \
          --probe /build/$variant/mirage_glm_moe_dsa_${native_kind}_native_probe --probe-sha256 "$sha" \
          --case "$case_name" --output /build/$case_name-$mode "$@"
      done
    done
  ' gate "$release_sha" "$sanitized_sha" "$native_kind" > "$build/native-gate.log" 2>&1
