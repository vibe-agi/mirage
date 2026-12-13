#!/usr/bin/env bash
# Build only. Keep the Spark's incremental CMake tree separate from serving files.
set -euo pipefail

host=${1:?usage: build_dgpp_native.sh user@node patched-dgpp-checkout [remote-build-dir]}
source_dir=${2:?missing patched dgpp checkout}
work=${3:-/tmp/mirage-dgpp-native}
allow_live=${ALLOW_LIVE_SERVING:-0}
[[ "$work" =~ ^/[a-zA-Z0-9_./-]+$ && "$work" != *..* ]] || { echo "Expected a clean absolute build directory" >&2; exit 2; }
patch="$(cd "$(dirname "$0")/../patches" && pwd)/dgpp-switchless-nccl.patch"
cd "$source_dir"
git apply --check -R "$patch"
python3 tests/python/pdl_wait_audit.py

ssh -o BatchMode=yes "$host" bash -s -- "$work" "$allow_live" <<'PRECHECK'
set -euo pipefail
work="$1"
allow_live="$2"
if [[ "$allow_live" != "1" ]] && command -v docker >/dev/null 2>&1; then
  running=$(docker ps --format '{{.Names}}' 2>/dev/null | grep -E '^(ergo-|dsv41-|glm-srv-|glm4-srv-)' || true)
  if [[ -n "$running" ]]; then
    echo "REFUSING native build while live serving container is running on $(hostname): $running" >&2
    echo "Stop serving first or set ALLOW_LIVE_SERVING=1 if memory headroom is verified." >&2
    exit 3
  fi
fi
avail_kb=$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo 2>/dev/null || echo 0)
if (( avail_kb < 16777216 )); then
  echo "REFUSING native build on $(hostname): MemAvailable=$((avail_kb / 1024)) MiB < 16384 MiB required" >&2
  exit 3
fi
mkdir -p "$work/src"
PRECHECK

rsync -rtz --delete --stats --exclude=__pycache__ --exclude='*.pyc' \
  CMakeLists.txt cmake apps src third_party tests tools benchmarks deploy scripts LICENSE NOTICE \
  "$host:$work/src/"

ssh -o BatchMode=yes "$host" bash -s -- "$work" <<'REMOTE'
set -euo pipefail
cd "$1"
export PATH="/usr/local/cuda/bin:$PATH"
# A stock Spark image may only have the runtime libraries. Unpack development
# files here without installing packages or changing the system toolchain.
mkdir -p deps
for pkg in libssl-dev libpcre2-dev; do
  if ! dpkg-query -W -f='${db:Status-Status}' "$pkg" 2>/dev/null | grep -qx installed &&
     ! compgen -G "deps/${pkg}_*.deb" >/dev/null; then
    (cd deps && apt-get download "$pkg" && dpkg-deb -x "${pkg}_"*.deb .)
  fi
done
export CPLUS_INCLUDE_PATH="$PWD/deps/usr/include/aarch64-linux-gnu:$PWD/deps/usr/include"
cmake -S src -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="$PWD/deps/usr" \
  -DDGPP_ENABLE_VIDEO=OFF -DDGPP_BUILD_BENCHMARKS=OFF -DDGPP_WERROR=ON
# Five compilers immediately after a long prefill drove the board above
# the thermal target even with an idle GPU. Leave room for cooling.
nice -n 12 cmake --build build --target dgpp_serve_app --parallel 2
sha256sum "$PWD/build/dgpp-serve"
REMOTE
