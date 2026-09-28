#!/bin/sh
# Main-only isolated Query/RoPE gate; not a ModelRuntime or performance test.
set -eu
build=${1:?existing /tmp/mirage-query-rope-m2-native.* directory}
case_name=${2:?c1-t1 or c2-t2 or c2-t1}
mode=${3:?release or sanitized or memcheck}
probe_sha=${4:?independently recorded build ELF SHA256}
case "$build" in /tmp/mirage-query-rope-m2-native.*) ;; *) exit 2 ;; esac
case "$case_name" in c1-t1|c2-t2|c2-t1) ;; *) exit 2 ;; esac
case "$mode" in release|sanitized|memcheck) ;; *) exit 2 ;; esac
test -d "$build"
label=$case_name-$mode
test ! -e "$build/$label.log"
status=0
docker run --rm --pull=never --network none --gpus all --memory 96g --memory-swap 96g \
  --mount type=bind,src=/home/null/Code/github/vibe-agi/mirage,dst=/source,readonly \
  --mount "type=bind,src=$build,dst=/build" \
  --mount type=bind,src=/tmp/mirage-query-rope-m2-measure.vlhann,dst=/measure-m2,readonly \
  --mount type=bind,src=/tmp/mirage-layer0-reference.63xssP/query-rope-measurement-bound,dst=/measure-m1,readonly \
  --mount type=bind,src=/usr/local/cuda-13.0/compute-sanitizer,dst=/opt/compute-sanitizer,readonly \
  --entrypoint /bin/sh \
  sha256:6d19a1f1449fbd5a7a4fa525136311b9b3f5ce4c1e4e717d6823e625e1dcbdfa -c '
    set -eu
    case_name=$1 mode=$2 label=$3 probe_sha=$4
    export PYTHONDONTWRITEBYTECODE=1 PYTHONOPTIMIZE=0 PYTHONPATH=/source/src
    export ASAN_OPTIONS=detect_leaks=1:halt_on_error=1
    export UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1
    export CUDA_DISABLE_PTX_JIT=1 CUDA_FORCE_PTX_JIT=0 CUDA_CACHE_DISABLE=1
    variant=release
    if test "$mode" = sanitized; then variant=sanitized; fi
    set --
    if test "$mode" = memcheck; then
      set -- --memcheck --compute-sanitizer /opt/compute-sanitizer/compute-sanitizer
    fi
    ldd /build/$variant/mirage_glm_moe_dsa_query_rope_plugin_probe
    exec python3 -B /source/runtime/backends/glm_moe_dsa_resident/query_rope/tools/verify_m2_probe.py \
      --reference-a /measure-m2/a --reference-b /measure-m2/b --m1-reference /measure-m1 \
      --native-probe /build/$variant/mirage_glm_moe_dsa_query_rope_plugin_probe \
      --native-sha256 "$probe_sha" --mode "$case_name" --output /build/$label "$@"
  ' gate "$case_name" "$mode" "$label" "$probe_sha" > "$build/$label.log" 2>&1 || status=$?
printf '%s\n' "$status" > "$build/$label.exit-status"
exit "$status"
