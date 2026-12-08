#!/bin/bash
# The Mirage GLM image (Dockerfile next to this file; roadmap #6) on ONE build host. Never beside a build of src/bin and
# only with the cluster hand-over (the caller checks it); CPU only, no GPU, no service container touched.
#   image_build.sh tag                print the image tag: mirage-glm:py3.12.16-<sha256 of Dockerfile,
#                                     requirements.glm.txt, image-inputs.tsv>[:12] (glm_service.sh's IMAGE default)
#   image_build.sh fetch CTX          download image-inputs.tsv's files into CTX/{wheels,python,debs} (curl; a file
#                                     already there with the right sha256 is kept), check every size and sha256, add
#                                     the Dockerfile and requirements.glm.txt. Needs the network (PyPI, GitHub, ports)
#   image_build.sh build CTX          check CTX again, the base (BASE_ID's rootfs layers = the authority's, tagged
#                                     BASE_TAG), docker build --network none (no step reaches the network), the
#                                     self-test on the candidate ID, and only then the tag; prints "image TAG ID"
#   image_build.sh selftest IMAGE     the self-test alone (a --network none container as uid 1000): CPython 3.12.16 on
#                                     PATH, pip freeze == the lock (names and versions), pip check, the front's
#                                     imports, no sglang / torch, UTF-8, libibverbs + the mlx5 provider, the C++ ABI the
#                                     engine needs, the NVIDIA variables
set -euo pipefail
D=$(cd "$(dirname "$0")" && pwd)
LOCK=$D/requirements.glm.txt; INPUTS=$D/image-inputs.tsv; DF=$D/Dockerfile
BASE_ID=sha256:bd59924159b366ede44d333b4ba86e8f0021529336f488a7b3506f8f919a0a5e  # nvidia/cuda:13.0.1-base-ubuntu24.04
BASE_TAG=mirage-glm-base:cuda13.0.1-base-ubuntu24.04
# the base's published config (Mirage's DeepSeek toolchain authority); a staged copy next to this script wins
AUTH=$D/cuda-base-image-arm64-config.json
[ -f "$AUTH" ] || AUTH=$D/../../deepseek_v41/nvfp4/toolchain_authority/cuda-base-image-arm64-config.json
BASE_ID=${IMAGE_BASE_ID:-$BASE_ID}  # local rehearsals only (a containerd image store names images by manifest)
say() { echo "$(date -u +%H:%M:%SZ) $*"; }
die() { say "image_build: $*" >&2; exit 1; }
tag() { echo "mirage-glm:py3.12.16-$(cat "$DF" "$LOCK" "$INPUTS" | sha256sum | cut -c1-12)"; }
rows() { grep -v '^#' "$INPUTS"; }   # kind file sha256 bytes url
check_ctx() {  # CTX: every input present with its sha256 (and size, where recorded)
  local c=$1 kind f sha bytes url p bad=0
  while IFS=$'\t' read -r kind f sha bytes url; do
    case "$kind" in wheel) p=$c/wheels/$f;; python) p=$c/python/$f;; deb) p=$c/debs/$f;; *) die "bad kind $kind";; esac
    if [ ! -f "$p" ] || [ "$(sha256sum < "$p" | cut -c1-64)" != "$sha" ]; then echo "  missing or wrong: $p"; bad=1; continue; fi
    if [ "$bytes" != - ] && [ "$(stat -c %s "$p")" != "$bytes" ]; then echo "  size differs: $p"; bad=1; fi
  done < <(rows)
  # nothing extra in the build context (the image takes whatever the Dockerfile copies)
  local n_have n_want
  n_have=$(find "$c/wheels" "$c/python" "$c/debs" -type f | wc -l); n_want=$(rows | wc -l)
  [ "$n_have" = "$n_want" ] || { echo "  $n_have files in the context, $n_want inputs"; bad=1; }
  cmp -s "$DF" "$c/Dockerfile" || { echo "  $c/Dockerfile differs from $DF"; bad=1; }
  cmp -s "$LOCK" "$c/requirements.glm.txt" || { echo "  $c/requirements.glm.txt differs from $LOCK"; bad=1; }
  return $bad
}
selftest() {  # IMAGE
  local img=$1
  docker run --rm --network none --user 1000:1000 -e HOME=/tmp -e CUDA_VISIBLE_DEVICES= \
    -v "$LOCK:/lock.txt:ro" --entrypoint bash "$img" -c '
set -e
fail() { echo "SELFTEST FAIL: $*"; exit 1; }
[ "$(command -v python3)" = /opt/python3.12/bin/python3 ] || fail "python3 is $(command -v python3)"
python3 -I - <<PY || fail python
import importlib.util, locale, os, re, subprocess, sys
assert sys.version.split()[0] == "3.12.16", sys.version
assert locale.getpreferredencoding(False) == "UTF-8", locale.getpreferredencoding(False)
norm = lambda n: re.sub(r"[-_.]+", "-", n).lower()
want = {}
for line in open("/lock.txt"):
    m = re.match(r"^([A-Za-z0-9_.-]+)==(\S+)", line)
    if m:
        want[norm(m.group(1))] = m.group(2)
have = {}
for line in subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True, check=True).stdout.split():
    n, v = line.split("==")
    have[norm(n)] = v
assert have == want, ("freeze != lock", sorted(set(have.items()) ^ set(want.items())))
subprocess.run([sys.executable, "-m", "pip", "check"], check=True, capture_output=True)
for m in ("fastapi", "uvicorn", "uvloop", "transformers", "tokenizers", "jinja2", "PIL", "numpy", "pydantic", "websockets"):
    __import__(m)
from transformers import AutoTokenizer  # noqa: F401
for m in ("sglang", "torch"):
    assert importlib.util.find_spec(m) is None, m + " is installed"
import ctypes
ctypes.CDLL("libibverbs.so.1"); ctypes.CDLL("libmlx5.so.1")
cxx = open("/usr/lib/aarch64-linux-gnu/libstdc++.so.6", "rb").read()
assert b"GLIBCXX_3.4.32" in cxx and b"CXXABI_1.3.9" in cxx, "libstdc++ lacks the engine ABI"
assert os.environ.get("NVIDIA_DRIVER_CAPABILITIES") == "compute,utility", os.environ.get("NVIDIA_DRIVER_CAPABILITIES")
print("python", sys.version.split()[0], "packages", len(have))
PY
ldd --version | head -1 | grep -q "2\.39" || fail "glibc is not 2.39"
ls /etc/libibverbs.d/mlx5.driver > /dev/null || fail "no mlx5 provider config"
command -v ibv_devinfo > /dev/null || fail "no ibv_devinfo"
cat /etc/mirage-glm-debs.txt | tr "\n" " "; echo
echo "SELFTEST PASS"'
}
cmd=${1:?tag|fetch CTX|build CTX|selftest IMAGE}
case "$cmd" in
  tag) tag;;
  fetch)
    c=${2:?CTX}; mkdir -p "$c/wheels" "$c/python" "$c/debs"
    while IFS=$'\t' read -r kind f sha bytes url; do
      case "$kind" in wheel) p=$c/wheels/$f;; python) p=$c/python/$f;; deb) p=$c/debs/$f;; esac
      if [ -f "$p" ] && [ "$(sha256sum < "$p" | cut -c1-64)" = "$sha" ]; then continue; fi
      curl -fsSL --retry 3 --max-time 600 -o "$p.part" "$url" || die "download failed: $url"
      [ "$(sha256sum < "$p.part" | cut -c1-64)" = "$sha" ] || die "sha256 differs: $url (kept as $p.part)"
      mv "$p.part" "$p"
    done < <(rows)
    cp "$DF" "$LOCK" "$c/"
    check_ctx "$c" || die "the context is incomplete"
    say "fetched: $(rows | wc -l) inputs in $c, all sha256 verified";;
  build)
    c=${2:?CTX}; t=$(tag)
    check_ctx "$c" || die "the context differs from the inputs (image_build.sh fetch $c)"
    id=$(docker image inspect -f '{{.Id}}' "$BASE_TAG" 2>/dev/null || true)
    if [ -z "$id" ]; then
      docker image inspect "$BASE_ID" > /dev/null 2>&1 || die "no base image $BASE_ID on $(hostname)"
      docker tag "$BASE_ID" "$BASE_TAG"; id=$(docker image inspect -f '{{.Id}}' "$BASE_TAG")
    fi
    [ "$id" = "$BASE_ID" ] || die "$BASE_TAG is $id, not $BASE_ID"
    want=$(python3 -I -c 'import json, sys; print(" ".join(json.load(open(sys.argv[1]))["rootfs"]["diff_ids"]))' "$AUTH")
    have=$(docker image inspect -f '{{join .RootFS.Layers " "}}' "$BASE_ID")
    [ "$want" = "$have" ] || die "the base's rootfs layers differ from $AUTH"
    say "base $BASE_TAG = $BASE_ID (rootfs = the authority's); building $t with --network none"
    rm -f "$c/iid"
    DOCKER_BUILDKIT=1 docker build --network none --build-arg BASE="$BASE_TAG" --iidfile "$c/iid" -f "$c/Dockerfile" \
      "$c" > "$c/build.log" 2>&1 || { tail -30 "$c/build.log"; die "docker build failed ($c/build.log)"; }
    cand=$(cat "$c/iid")
    selftest "$cand" > "$c/selftest.log" 2>&1 || { cat "$c/selftest.log"; die "the candidate $cand failed its self-test (not tagged)"; }
    tail -3 "$c/selftest.log"
    docker tag "$cand" "$t"
    say "image $t $cand";;
  selftest) selftest "${2:?IMAGE}";;
  *) die "usage: $0 tag|fetch CTX|build CTX|selftest IMAGE";;
esac
