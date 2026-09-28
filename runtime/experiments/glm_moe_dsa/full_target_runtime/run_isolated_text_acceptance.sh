#!/usr/bin/env bash
# Main-only bounded test. Mount just /native (one executable), /package,
# /aot (offline-verified thin exports), /text-assets and this script read-only.
# /out must be fresh/writable. No checkpoint, source tree or Oracle raw mount.
# The prefix0..3 Package is an integration test, NOT full-model qualification.
set -eu
test "$#" -eq 0
test -x /native
test ! -e /out/generation.json
test ! -e /out/generation.stderr
test ! -e /out/device.log
export CUDA_DISABLE_PTX_JIT=1 CUDA_CACHE_DISABLE=1 CUDA_FORCE_PTX_JIT=0 LC_ALL=C
export ASAN_OPTIONS=detect_leaks=1:halt_on_error=1
export UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1

# Bind original, previously qualified receipt bytes, not a newly self-issued
# execution receipt. The offline exporter validated their full child evidence.
test "$(sha256sum /aot/routed/receipt.json | cut -d ' ' -f 1)" = d3855455bbae4ab613c64633e815b543a9a6f38adfddaafdf1a64fbcad8cf59e
test "$(sha256sum /aot/shared-w13/receipt.json | cut -d ' ' -f 1)" = 264a7e48d096fc2dc7aaea03c47391fff32e3c745e568c2979c4832df69b4532
test "$(sha256sum /aot/shared-w2/receipt.json | cut -d ' ' -f 1)" = b3ef8b5f8959af565603ff36b37232524ecdfab907b7f335987e6eedb13604ba

command=(/native /package/activation.json /aot/routed /aot/shared-w13 /aot/shared-w2
  --prompt-text 'Hello, world!' --text-assets /text-assets
  --text-metadata-sha256 8c2904ee743d72d91d7fba833d18fc438e750df6e338c36f91d9299175ba3f64
  --max-new-tokens 3 --reset-replays 1)
if [ "${MIRAGE_ISOLATED_MEMCHECK:-0}" = 1 ]; then
  command=(/opt/memcheck/compute-sanitizer --tool memcheck --padding 128
    --leak-check full --error-exitcode 99 --log-file /out/device.log "${command[@]}")
fi
phase_exit=0
timeout --signal=TERM --kill-after=20s 600s "${command[@]}" \
  > /out/generation.json 2> /out/generation.stderr || phase_exit=$?
cat /sys/fs/cgroup/memory.peak > /out/memory.peak
exit "$phase_exit"
