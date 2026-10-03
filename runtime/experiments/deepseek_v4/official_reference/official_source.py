"""Load the pinned official DeepSeek-V4-Flash-0731 inference source for GB10.

Offline reference tooling only; nothing here enters online Mirage.  The two
GB10 patches are the ones every frozen V4-0731 Oracle already carries
(``layer0_full_oracle.py``):

* ``fp8_gemm_kernel``: ``T.Pipelined(K_iters, num_stages=4)`` -> ``1``.  The
  stage-4 AOT changed output between identical launches on GB10; stages 0/1/2
  are byte-equal to the post-warm stage-4 result.  Arithmetic is unchanged.
* ``sparse_attn_kernel``: K tile ``block = 64`` -> ``16``.  The original launch
  needs 141,312 B of shared memory (GB10 opt-in limit 101,376 B).  This DOES
  change the online-softmax grouping; every frozen Mirage Attention reference
  and the native sparse twin use tile 16.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import sys
from pathlib import Path
from types import ModuleType

OFFICIAL_MODEL_SHA = "c0c19e6c9fa439bac7fbb1c5bc1868232dfd5aa2f439a548d0e33dcc2a9edd3f"
OFFICIAL_KERNEL_SHA = "59b325083d7103975cba025bd0d60ea343bb82d8fff53088afb7c04bd380c0c2"
CONFIG_SHA = "6c8f3d2d3b48707541b88f32f22ef3f0f8a6b57d8523281e2b8d3cdb0ae9a023"
INFERENCE_CONFIG_SHA = "c90861f3d10a9e4ef5954f8f1a34c529d480da1c5799f84660028f4e38e14e71"
INDEX_SHA = "98efab455cf08dfbbbaaba6f570e1bf10bf927d2b4c3c453a59c2f6f0e3be92b"

FP8_STAGE_SITE = b"T.Pipelined(K_iters, num_stages=4)"
FP8_STAGE_PATCH = b"T.Pipelined(K_iters, num_stages=1)"
SPARSE_TILE_SITE = b"block = 64"
SPARSE_TILE_PATCH = b"block = 16"


def require(value: bool, reason: str) -> None:
    if not value:
        raise ValueError(reason)


def sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(16 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def patch_kernel_source(source: bytes) -> bytes:
    """Apply exactly the two admitted GB10 patches; refuse any other source."""
    require(source.count(FP8_STAGE_SITE) == 1, "pinned FP8 GEMM patch site differs")
    patched = source.replace(FP8_STAGE_SITE, FP8_STAGE_PATCH)
    start = patched.index(b"def sparse_attn_kernel(")
    end = patched.index(b"\ndef sparse_attn(", start)
    body = patched[start:end]
    require(body.count(SPARSE_TILE_SITE) == 1, "pinned sparse Attention tile differs")
    return patched[:start] + body.replace(SPARSE_TILE_SITE, SPARSE_TILE_PATCH) + patched[end:]


def load_official(root: Path, staging: Path, *, kernel_override: Path | None = None,
                  verify: bool = True) -> tuple[ModuleType, ModuleType, dict]:
    """Import ``model`` and the GB10-patched ``kernel`` from ``root/inference``.

    ``kernel_override`` replaces the TileLang kernel module (CPU unit tests
    only); the receipt then records that no official kernel executed.
    """
    inference = root / "inference"
    model_source = (inference / "model.py").read_bytes()
    kernel_source = (inference / "kernel.py").read_bytes()
    if verify:
        require(sha256(model_source) == OFFICIAL_MODEL_SHA, "official model.py differs")
    if kernel_override is None:
        require(sha256(kernel_source) == OFFICIAL_KERNEL_SHA, "official kernel.py differs")
    staging.mkdir(parents=True, exist_ok=True)
    if kernel_override is None:
        patched = patch_kernel_source(kernel_source)
    else:
        patched = kernel_override.read_bytes()
    (staging / "kernel.py").write_bytes(patched)
    for name in ("kernel", "model"):
        sys.modules.pop(name, None)
    sys.path[:0] = [str(staging), str(inference)]
    try:
        kernel = importlib.import_module("kernel")
        official = importlib.import_module("model")
    finally:
        for entry in (str(staging), str(inference)):
            if entry in sys.path:
                sys.path.remove(entry)
    require(Path(kernel.__file__).resolve() == (staging / "kernel.py").resolve(),
            "patched kernel module was not the one imported")
    config_path = root / "config.json"
    provenance = {
        "reference_model_sha256": sha256(model_source),
        "reference_kernel_sha256": sha256(kernel_source),
        "patched_kernel_sha256": sha256(patched),
        "kernel_patches": ([] if kernel_override is not None else [
            "fp8 gemm num_stages 4 to 1",
            "sparse attention K tile 64 to 16 for GB10 shared memory"]),
        "kernel_override": str(kernel_override) if kernel_override is not None else None,
        "config_sha256": file_sha256(config_path) if config_path.exists() else None,
        "inference_config_sha256": file_sha256(inference / "config.json"),
    }
    return official, kernel, provenance


def official_args(official: ModuleType, root: Path, **overrides):
    config = json.loads((root / "inference" / "config.json").read_bytes())
    config.update(overrides)
    return official.ModelArgs(**config)


def set_globals(official: ModuleType, torch, *, world: int, rank: int) -> None:
    """Match Transformer.__init__ for the checkpoint's fp8/ue8m0 contract."""
    official.world_size = world
    official.rank = rank
    official.default_dtype = torch.float8_e4m3fn
    official.scale_fmt = "ue8m0"
    official.scale_dtype = torch.float8_e8m0fnu


def environment(torch) -> dict:
    """Library identity that decides cuBLAS/Torch reduction choices."""
    import os
    info = {
        "torch": torch.__version__,
        "torch_git": getattr(torch.version, "git_version", None),
        "cuda": torch.version.cuda,
        "allow_tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
        "allow_bf16_reduced_precision_reduction":
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
        "allow_fp16_reduced_precision_reduction":
            torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction,
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "env": {name: os.environ.get(name) for name in (
            "CUBLAS_WORKSPACE_CONFIG", "NCCL_PROTO", "NCCL_ALGO",
            "NCCL_SOCKET_IFNAME", "TILELANG_CACHE_DIR", "PYTORCH_CUDA_ALLOC_CONF",
            "DG_JIT_CACHE_DIR", "B12X_W4A16_TC_DECODE", "B12X_W4A16_SMALL_M_DIRECT")},
    }
    try:
        from importlib import metadata
        for package in ("tilelang", "b12x", "vllm", "nvidia-cublas", "nvidia-nccl-cu13",
                        "safetensors", "transformers"):
            try:
                info[package] = metadata.version(package)
            except metadata.PackageNotFoundError:
                info[package] = None
    except Exception as error:  # noqa: BLE001  # pragma: no cover - metadata is best effort
        info["metadata_error"] = f"{type(error).__name__}: {error}"
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        info["device"] = {"name": props.name, "sm": [props.major, props.minor],
                          "multiprocessors": props.multi_processor_count,
                          "total_memory": props.total_memory}
    return info
