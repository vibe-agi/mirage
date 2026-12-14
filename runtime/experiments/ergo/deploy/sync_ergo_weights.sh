#!/usr/bin/env bash
# Disk-friendly, resumable weight acquisition & 200GbE ring distribution for:
#   1) HawkBearPig/Ergo-EXL3-3.08bpw          (435 GB, 65 safetensors)
#   2) HawkBearPig/Ergo-dspark-EXL3-4bit      (1.91 GB, full 262K multilingual vocab)
#   3) Optional: Ergo-Uncensored-3.08bpw      (+8.35 GB range fetch from freakyskittle/Ergo-Uncensored-EXL3-3.25bpw)
#   4) Optional: OpenUncensored/DeepSeek-V4.1-Flash-1214-Uncensored (475.26 GiB, 48 safetensors, native MXFP4/FP8)
#
# Safety:
# - Uses nice -n 19 + ionice -c 3 so background downloads never starve live serving.
# - Downloads ONCE onto node-1 (or --hub-host), verifies SHA256SUMS, then fans out
#   over the 200GbE direct ring (avoiding 4x WAN downloads and 4x SSD temp writes).
# - NEVER stops, restarts, or touches any live container.

set -euo pipefail

HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
HUB_HOST="${HUB_HOST:-node-1}"
SSH_USER="${SSH_USER:-mirage}"
MODEL_ROOT="${MODEL_ROOT:-/data/models}"
SPLICE_UNCENSORED="${SPLICE_UNCENSORED:-1}"
INCLUDE_DSV41_1214="${INCLUDE_DSV41_1214:-0}"
CONCURRENCY="${CONCURRENCY:-4}"
DRY_RUN="${DRY_RUN:-0}"

# 4-Spark ring: node-1 (r1) -> node-0 (r0, 10.0.10.1) & node-2 (r2, 10.0.10.3)
#               node-0 (r0) -> node-3 (r3, 10.0.10.4)
RING_R0_IP="${RING_R0_IP:-10.0.10.1}"
RING_R2_IP="${RING_R2_IP:-10.0.10.3}"
RING_R3_IP="${RING_R3_IP:-10.0.10.4}"
RING_PEERS_FROM_R1=("${RING_R0_IP}" "${RING_R2_IP}")
RING_HOP_R0="${RING_R0_IP}"
RING_PEER_R3_FROM_R0="${RING_R3_IP}"

usage() {
  cat <<'EOF'
Usage: sync_ergo_weights.sh [options]
  --hf-endpoint URL      HuggingFace endpoint (default: https://hf-mirror.com)
  --hub-host HOST        Primary download host (default: node-1)
  --model-root DIR       Model root on all Sparks (default: /data/models)
  --no-uncensored        Skip 39-layer uncensored 6-bit dense splice (+8.35 GB)
  --with-dsv41-1214      Also download & sync OpenUncensored/DeepSeek-V4.1-Flash-1214-Uncensored (475.26 GiB)
  --concurrency N        Parallel file streams per download (default: 4)
  --dry-run              Print planned actions without transferring data
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --hf-endpoint) HF_ENDPOINT="$2"; shift 2 ;;
    --hub-host) HUB_HOST="$2"; shift 2 ;;
    --model-root) MODEL_ROOT="$2"; shift 2 ;;
    --no-uncensored) SPLICE_UNCENSORED=0; shift ;;
    --with-dsv41-1214) INCLUDE_DSV41_1214=1; shift ;;
    --concurrency) CONCURRENCY="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage; exit 2 ;;
  esac
done

run_hub() {
  if [[ "$DRY_RUN" == "1" ]]; then
    echo "[dry-run][$HUB_HOST] $*"
  else
    ssh -o BatchMode=yes "${SSH_USER}@${HUB_HOST}" "$@"
  fi
}

echo "== Mirage Ergo EXL3 Weight Sync Plan =="
echo "  HF_ENDPOINT       : ${HF_ENDPOINT}"
echo "  HUB_HOST          : ${HUB_HOST}"
echo "  MODEL_ROOT        : ${MODEL_ROOT}"
echo "  SPLICE_UNCENSORED : ${SPLICE_UNCENSORED} (+8.35 GB range fetch, zero requant)"
echo "  INCLUDE_DSV41_1214: ${INCLUDE_DSV41_1214}"
echo "  CONCURRENCY       : ${CONCURRENCY}"

# Remote stdlib-only resumable HF downloader (works even without huggingface-cli/aria2c).
read -r -d '' PY_FETCH <<'PYEOF' || true
import concurrent.futures
import hashlib
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

repo = sys.argv[1]
dest = Path(sys.argv[2])
endpoint = sys.argv[3].rstrip("/")
workers = int(sys.argv[4])
exclude_prefixes = tuple(p for p in sys.argv[5].split(",") if p)

dest.mkdir(parents=True, exist_ok=True)
api_url = f"{endpoint}/api/models/{repo}?blobs=true"
req = urllib.request.Request(api_url, headers={"User-Agent": "mirage-sync/1.0"})
hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
if hf_token:
    req.add_header("Authorization", f"Bearer {hf_token}")

with urllib.request.urlopen(req, timeout=60) as r:
    meta = json.loads(r.read().decode("utf-8"))

files = []
for s in meta.get("siblings", []):
    name = s["rfilename"]
    if any(name.startswith(p) for p in exclude_prefixes):
        continue
    size = s.get("size") or (s.get("lfs") or {}).get("size") or 0
    sha = (s.get("lfs") or {}).get("sha256") or ""
    files.append((name, int(size), sha))

print(f"[{repo}] {len(files)} files, {sum(x[1] for x in files)/1e9:.2f} GB -> {dest}", flush=True)

def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        while True:
            b = f.read(4 * 1024 * 1024)
            if not b:
                break
            h.update(b)
    return h.hexdigest()

def fetch_one(item):
    name, expected_size, expected_sha = item
    target = dest / name
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and (expected_size == 0 or target.stat().st_size == expected_size):
        return f"skip {name}"
    part = target.with_suffix(target.suffix + ".part")
    url = f"{endpoint}/{repo}/resolve/main/{name}"
    for attempt in range(8):
        try:
            have = part.stat().st_size if part.exists() else 0
            if expected_size and have > expected_size:
                part.unlink()
                have = 0
            headers = {"User-Agent": "mirage-sync/1.0"}
            if hf_token:
                headers["Authorization"] = f"Bearer {hf_token}"
            if have > 0:
                headers["Range"] = f"bytes={have}-"
            rreq = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(rreq, timeout=120) as resp:
                status = getattr(resp, "status", 200)
                mode = "ab" if (have > 0 and status == 206) else "wb"
                with part.open(mode) as out:
                    while True:
                        buf = resp.read(2 * 1024 * 1024)
                        if not buf:
                            break
                        out.write(buf)
            if expected_size and part.stat().st_size != expected_size:
                raise RuntimeError(f"size mismatch {part.stat().st_size} != {expected_size}")
            if expected_sha:
                got = sha256_file(part)
                if got != expected_sha:
                    part.unlink(missing_ok=True)
                    raise RuntimeError(f"sha256 mismatch {got[:12]} != {expected_sha[:12]}")
            os.replace(part, target)
            return f"ok   {name} ({target.stat().st_size/1e6:.1f} MB)"
        except Exception as exc:
            if attempt + 1 >= 8:
                raise RuntimeError(f"{name}: {exc}") from exc
            time.sleep(min(2 * (2 ** attempt), 30))

with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
    for res in ex.map(fetch_one, files):
        print(" ", res, flush=True)
PYEOF

download_repo_on_hub() {
  local repo="$1"
  local subdir="$2"
  local exclude="$3"
  echo "--> Downloading ${repo} -> ${HUB_HOST}:${MODEL_ROOT}/${subdir}"
  if [[ "$DRY_RUN" == "1" ]]; then
    echo "[dry-run] python3 fetch ${repo} ${MODEL_ROOT}/${subdir} ${HF_ENDPOINT} ${CONCURRENCY} ${exclude}"
    return
  fi
  ssh -o BatchMode=yes "${SSH_USER}@${HUB_HOST}" \
    "nice -n 19 ionice -c 3 python3 - '${repo}' '${MODEL_ROOT}/${subdir}' '${HF_ENDPOINT}' '${CONCURRENCY}' '${exclude}'" \
    <<<"$PY_FETCH"
}

# 1. Base Ergo-EXL3-3.08bpw + multilingual Ergo-dspark-EXL3-4bit
download_repo_on_hub "HawkBearPig/Ergo-EXL3-3.08bpw" "ergo-exl3-3.08bpw" "tools/"
download_repo_on_hub "HawkBearPig/Ergo-dspark-EXL3-4bit" "ergo-dspark-exl3-4bit" ""

# Verify SHA256SUMS for base and drafter (only files present)
run_hub "cd '${MODEL_ROOT}/ergo-exl3-3.08bpw' && nice -n 19 ionice -c 3 sha256sum --ignore-missing -c SHA256SUMS"
run_hub "cd '${MODEL_ROOT}/ergo-dspark-exl3-4bit' && nice -n 19 ionice -c 3 sha256sum --ignore-missing -c SHA256SUMS"

# 2. Optional zero-requantization 39-layer Ergo-Uncensored 3.08bpw splice
if [[ "$SPLICE_UNCENSORED" == "1" ]]; then
  SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/scripts"
  echo "--> Uploading & running zero-requantization Ergo-Uncensored 3.08bpw splicer on ${HUB_HOST}"
  if [[ "$DRY_RUN" == "1" ]]; then
    echo "[dry-run] scp build_ergo_uncensored_308.py -> ${HUB_HOST}:/opt/mirage-dgpp/scripts/"
    echo "[dry-run] build_ergo_uncensored_308.py --base-dir ${MODEL_ROOT}/ergo-exl3-3.08bpw --out-dir ${MODEL_ROOT}/ergo-uncensored-exl3-3.08bpw --hf-endpoint ${HF_ENDPOINT} --resume"
  else
    ssh -o BatchMode=yes "${SSH_USER}@${HUB_HOST}" "mkdir -p /opt/mirage-dgpp/scripts"
    scp -q "${SCRIPT_DIR}/build_ergo_uncensored_308.py" "${SSH_USER}@${HUB_HOST}:/opt/mirage-dgpp/scripts/build_ergo_uncensored_308.py"
    ssh -o BatchMode=yes "${SSH_USER}@${HUB_HOST}" \
      "nice -n 19 ionice -c 3 python3 /opt/mirage-dgpp/scripts/build_ergo_uncensored_308.py \
         --base-dir '${MODEL_ROOT}/ergo-exl3-3.08bpw' \
         --out-dir '${MODEL_ROOT}/ergo-uncensored-exl3-3.08bpw' \
         --hf-endpoint '${HF_ENDPOINT}' \
         --resume"
  fi
fi

# 3. Optional OpenUncensored/DeepSeek-V4.1-Flash-1214-Uncensored (natively uncensored MXFP4/FP8)
if [[ "$INCLUDE_DSV41_1214" == "1" ]]; then
  download_repo_on_hub "OpenUncensored/DeepSeek-V4.1-Flash-1214-Uncensored" "OpenUncensored/DeepSeek-V4.1-Flash-1214-Uncensored" ""
fi

# 4. 200GbE direct ring fan-out (preserves hardlinks with -H and nested org/repo dirs with -R)
sync_dirs=("ergo-exl3-3.08bpw" "ergo-dspark-exl3-4bit")
if [[ "$SPLICE_UNCENSORED" == "1" ]]; then
  sync_dirs+=("ergo-uncensored-exl3-3.08bpw")
fi
if [[ "$INCLUDE_DSV41_1214" == "1" ]]; then
  sync_dirs+=("OpenUncensored/DeepSeek-V4.1-Flash-1214-Uncensored")
fi

SRC_ARGS=""
for d in "${sync_dirs[@]}"; do
  SRC_ARGS+=" '${d}'"
done

echo "--> Fan-out over 200GbE ring: ${HUB_HOST} -> ${RING_PEERS_FROM_R1[*]} -> ${RING_PEER_R3_FROM_R0}"
for peer in "${RING_PEERS_FROM_R1[@]}"; do
  run_hub "cd '${MODEL_ROOT}' && nice -n 19 ionice -c 3 rsync -aHR --info=progress2 --partial -e 'ssh -o BatchMode=yes -o StrictHostKeyChecking=accept-new' ${SRC_ARGS} '${SSH_USER}@${peer}:${MODEL_ROOT}/'"
done
run_hub "ssh -o BatchMode=yes '${SSH_USER}@${RING_HOP_R0}' \"cd '${MODEL_ROOT}' && nice -n 19 ionice -c 3 rsync -aHR --info=progress2 --partial -e 'ssh -o BatchMode=yes -o StrictHostKeyChecking=accept-new' ${SRC_ARGS} '${SSH_USER}@${RING_PEER_R3_FROM_R0}:${MODEL_ROOT}/'\""

echo "== Weight sync complete! =="
