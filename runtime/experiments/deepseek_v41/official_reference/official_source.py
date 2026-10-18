"""Pinned official DeepSeek-V4.1-Flash inference source, checkpoint access and GB10 setup.

Offline reference tooling only; nothing here enters online Mirage.

* Source: ``inference/{model,kernel,engram}.py`` and ``inference/config.json`` of
  the two explicitly selected, pinned official revisions below. The default remains
  deepseek-ai/DeepSeek-V4.1-Flash revision dba1be0a..., as frozen by the V4.1 bring-up
  (reports/deepseek-v41-flash-admission-20260919/bounded-inputs/reference). The legacy
  SHA-256 constants retain the pins every frozen V4.1 TP2 Oracle receipt records.
* ``image_processor`` / ``vision`` are replaced by text-only stubs (constructing a vision
  module fails closed), exactly as the frozen Oracle drivers do.
* GB10 has 101,376 B of opt-in shared memory; the official ``sparse_attn`` launch for the
  32 heads of one TP2 rank does not fit, so a rank's heads run as independent 16-head
  launches (the frozen "32 -> 2 x 16" contract of every V4.1 Oracle and of Mirage's CSA2
  kernels).  Every head is computed independently, so no arithmetic changes.  No
  ``kernel.py`` patch is needed for V4.1 (FP8 GEMMs use 32-wide K blocks, 2 stages).
* ``Checkpoint`` reads tensors and single rows straight from the safetensors files with
  ``os.pread`` (the Engram tables have 384M rows; nothing ever maps a whole table).
"""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import json
import os
import struct
import sys
import types
from pathlib import Path
from types import MappingProxyType, ModuleType
from typing import NamedTuple

REVISION = "dba1be0a40aa45a94ad051997016db3960a90277"
OFFICIAL_MODEL_SHA = "4e9ae23620edc8028ccc5d5fef552ab7fdc7dcd6f79608754fe9f67644056f65"
OFFICIAL_KERNEL_SHA = "1236c3507019ed176f5dba5e04bcea58867cf654818c6cf138ed4845398c2455"
OFFICIAL_ENGRAM_SHA = "11f35ecbead8150c35aa002b3d180ef290b05a25afe883a11884f94d476d3897"
INFERENCE_CONFIG_SHA = (
    "2e84f45cf1dac8c7fcbb200e96667d4b913275690668ed496f24c7747207a809"
)


class _SourceSpec(NamedTuple):
    model_id: str
    revision: str
    model_sha256: str
    kernel_sha256: str
    engram_sha256: str
    config_sha256: str


SOURCE_REVISIONS = (
    REVISION,
    "1bae0e1088993b9b82de08f59de5be5a34e42170",
)
_SOURCE_SPECS = MappingProxyType(
    {
        REVISION: _SourceSpec(
            "deepseek-ai/DeepSeek-V4.1-Flash",
            REVISION,
            OFFICIAL_MODEL_SHA,
            OFFICIAL_KERNEL_SHA,
            OFFICIAL_ENGRAM_SHA,
            INFERENCE_CONFIG_SHA,
        ),
        SOURCE_REVISIONS[1]: _SourceSpec(
            "deepseek-ai/DeepSeek-V4.1-Flash-1017",
            SOURCE_REVISIONS[1],
            "e5decd76fe70fd56ef2f10124d245c6f64fb6a0003cc9068a1d3182a168b8d2d",
            "1236c3507019ed176f5dba5e04bcea58867cf654818c6cf138ed4845398c2455",
            "11f35ecbead8150c35aa002b3d180ef290b05a25afe883a11884f94d476d3897",
            "2e84f45cf1dac8c7fcbb200e96667d4b913275690668ed496f24c7747207a809",
        ),
    }
)
INDEX_SHA = "74b0686a3d2891980d5e303251b075a3bccae2c2ff650747db2620a649b98fa8"
TOKENIZER_SHA = "c90dfa01249db1be4245780a052ede752e1361c612ac6d08e2bdada7d599476b"
GB10_SPARSE_HEADS = 16

SAFETENSORS_DTYPES = {
    "BF16": "bfloat16",
    "F32": "float32",
    "F16": "float16",
    "F8_E4M3": "float8_e4m3fn",
    "F8_E8M0": "float8_e8m0fnu",
    "I8": "int8",
    "U8": "uint8",
    "I32": "int32",
    "I64": "int64",
}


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


def text_only_stubs() -> None:
    """model.py imports image_processor and vision; the text path never uses them."""
    image_processor = types.ModuleType("image_processor")
    image_processor.IMAGE, image_processor.IMAGE_END = 0, 1
    image_processor.IMAGE_NEW_LINE, image_processor.IMAGE_START = 2, 3
    sys.modules["image_processor"] = image_processor
    vision = types.ModuleType("vision")

    class TextOnly:
        def __init__(self, *_args, **_kwargs):
            raise RuntimeError("vision is outside the text-only V4.1 reference")

    vision.Aligner = vision.ViT = TextOnly
    sys.modules["vision"] = vision


def load_official(
    root: Path,
    *,
    kernel_override: Path | None = None,
    verify: bool = True,
    source_revision: str = REVISION,
) -> tuple[ModuleType, ModuleType, dict]:
    """Import ``engram``, ``kernel`` and ``model`` from ``root/inference``.

    ``kernel_override`` replaces the TileLang kernel module (CPU unit tests only);
    the provenance then records that no official kernel executed. ``source_verified``
    is true only when all selected official sources/config passed verification and
    no kernel override is used. It makes no claim about checkpoint payloads.
    """
    require(source_revision in _SOURCE_SPECS, "unsupported source revision")
    selected = _SOURCE_SPECS[source_revision]
    require(
        verify or source_revision == REVISION,
        "source verification is required for 1017",
    )
    inference = root / "inference"
    sources = {
        name: (inference / f"{name}.py").read_bytes()
        for name in ("model", "kernel", "engram")
    }
    config = (inference / "config.json").read_bytes()
    digests = {name: sha256(payload) for name, payload in sources.items()}
    config_digest = sha256(config)
    if verify:
        require(
            digests["model"] == selected.model_sha256, "official model.py differs"
        )
        require(
            digests["engram"] == selected.engram_sha256,
            "official engram.py differs",
        )
        require(config_digest == selected.config_sha256, "official config.json differs")
        if kernel_override is None:
            require(
                digests["kernel"] == selected.kernel_sha256,
                "official kernel.py differs",
            )
    text_only_stubs()
    for name in ("kernel", "model", "engram"):
        sys.modules.pop(name, None)
    if kernel_override is not None:
        spec = importlib.util.spec_from_file_location("kernel", kernel_override)
        kernel = importlib.util.module_from_spec(spec)
        sys.modules["kernel"] = kernel
        spec.loader.exec_module(kernel)
    sys.path.insert(0, str(inference))
    try:
        if kernel_override is None:
            kernel = importlib.import_module("kernel")
        importlib.import_module("engram")
        official = importlib.import_module("model")
    finally:
        sys.path.remove(str(inference))
    expected = (
        kernel_override if kernel_override is not None else inference / "kernel.py"
    )
    require(
        Path(kernel.__file__).resolve() == Path(expected).resolve(),
        "the expected kernel module was not the one imported",
    )
    provenance = {
        "model_id": selected.model_id,
        "revision": selected.revision,
        "source_verified": bool(verify and kernel_override is None),
        "model_py_sha256": digests["model"],
        "kernel_py_sha256": digests["kernel"],
        "engram_py_sha256": digests["engram"],
        "kernel_override": str(kernel_override)
        if kernel_override is not None
        else None,
        "inference_config_sha256": config_digest,
        "gb10_sparse_attention": f"heads split into independent {GB10_SPARSE_HEADS}-head launches",
    }
    return official, kernel, provenance


def install_gb10_sparse_attention(official: ModuleType, torch) -> None:
    """Run a rank's heads as 16-head ``sparse_attn`` launches (GB10 shared memory)."""
    original = official.sparse_attn

    def gb10_sparse_attn(q, kv, attn_sink, topk_idxs, softmax_scale):
        heads = q.size(2)
        if heads <= GB10_SPARSE_HEADS:
            return original(q, kv, attn_sink, topk_idxs, softmax_scale)
        require(heads % GB10_SPARSE_HEADS == 0, "sparse attention head count differs")
        return torch.cat(
            [
                original(
                    q[:, :, start : start + GB10_SPARSE_HEADS].contiguous(),
                    kv,
                    attn_sink[start : start + GB10_SPARSE_HEADS],
                    topk_idxs,
                    softmax_scale,
                )
                for start in range(0, heads, GB10_SPARSE_HEADS)
            ],
            dim=2,
        )

    official.sparse_attn = gb10_sparse_attn


def official_args(official: ModuleType, root: Path, **overrides):
    config = json.loads((root / "inference" / "config.json").read_bytes())
    fields = set(official.ModelArgs.__dataclass_fields__)
    require(set(config) <= fields, "official inference config has unknown fields")
    config.update(overrides)
    return official.ModelArgs(**config)


def set_globals(official: ModuleType, torch, *, world: int, rank: int) -> None:
    """Transformer.__init__'s globals for the checkpoint's FP8/UE8M0 contract."""
    official.world_size = world
    official.rank = rank
    official.default_dtype = torch.float8_e4m3fn
    official.scale_fmt = "ue8m0"
    official.scale_dtype = torch.float8_e8m0fnu


def environment(torch) -> dict:
    """Library identity that decides cuBLAS/Torch reduction choices."""
    info = {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "torch_git": getattr(torch.version, "git_version", None),
        "cuda": torch.version.cuda,
        "allow_tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
        "allow_bf16_reduced_precision_reduction": (
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
        ),
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "env": {
            name: os.environ.get(name)
            for name in (
                "CUBLAS_WORKSPACE_CONFIG",
                "TILELANG_CACHE_DIR",
                "PYTORCH_CUDA_ALLOC_CONF",
                "CUDA_LAUNCH_BLOCKING",
            )
        },
    }
    try:
        from importlib import metadata

        for package in (
            "tilelang",
            "safetensors",
            "transformers",
            "tokenizers",
            "sympy",
        ):
            try:
                info[package] = metadata.version(package)
            except metadata.PackageNotFoundError:
                info[package] = None
    except Exception as error:  # noqa: BLE001  # pragma: no cover - metadata is best effort
        info["metadata_error"] = f"{type(error).__name__}: {error}"
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        info["device"] = {
            "name": props.name,
            "sm": [props.major, props.minor],
            "multiprocessors": props.multi_processor_count,
        }
    return info


class SafetensorsFile:
    """Header of one safetensors file; tensors and rows are read with os.pread."""

    def __init__(self, path: Path):
        self.path = path
        with path.open("rb") as stream:
            (length,) = struct.unpack("<Q", stream.read(8))
            header = json.loads(stream.read(length))
        header.pop("__metadata__", None)
        self.data_offset = 8 + length
        self.header = header
        self.fd = os.open(path, os.O_RDONLY | os.O_CLOEXEC)

    def read(self, offset: int, length: int) -> bytearray:
        result = bytearray(length)
        view = memoryview(result)
        done = 0
        while done < length:
            count = os.preadv(self.fd, [view[done:]], offset + done)
            require(count > 0, f"short read in {self.path}")
            done += count
        return result


class Checkpoint:
    """Read-only access to an HF safetensors checkpoint (index + shards)."""

    def __init__(self, index_root: Path, weights_root: Path | None = None):
        self.index_root = index_root
        self.weights_root = weights_root or index_root
        self.index_path = index_root / "model.safetensors.index.json"
        self.weight_map = json.loads(self.index_path.read_bytes())["weight_map"]
        self._files: dict[str, SafetensorsFile] = {}
        self.bytes_read = 0

    def has(self, name: str) -> bool:
        return name in self.weight_map

    def _entry(self, name: str) -> tuple[SafetensorsFile, dict]:
        shard = self.weight_map[name]
        handle = self._files.get(shard)
        if handle is None:
            handle = SafetensorsFile(self.weights_root / shard)
            self._files[shard] = handle
        return handle, handle.header[name]

    def info(self, name: str) -> tuple[str, list[int]]:
        _, entry = self._entry(name)
        return SAFETENSORS_DTYPES[entry["dtype"]], list(entry["shape"])

    def tensor(self, name: str):
        import torch

        handle, entry = self._entry(name)
        begin, end = entry["data_offsets"]
        payload = handle.read(handle.data_offset + begin, end - begin)
        self.bytes_read += end - begin
        dtype = getattr(torch, SAFETENSORS_DTYPES[entry["dtype"]])
        flat = (
            torch.frombuffer(payload, dtype=torch.uint8) if payload else torch.empty(0)
        )
        return flat.view(dtype).reshape(entry["shape"])

    def rows(self, name: str, indices: list[int]):
        """Rows of a 2-D tensor (dim 0), in the order given (duplicates allowed)."""
        import torch

        handle, entry = self._entry(name)
        shape = entry["shape"]
        require(len(shape) == 2, f"row read needs a 2-D tensor: {name}")
        begin, end = entry["data_offsets"]
        row_bytes = (end - begin) // shape[0]
        unique = sorted(set(indices))
        require(all(0 <= row < shape[0] for row in unique), f"row outside {name}")
        cache = {
            row: handle.read(handle.data_offset + begin + row * row_bytes, row_bytes)
            for row in unique
        }
        self.bytes_read += row_bytes * len(unique)
        payload = bytearray(b"".join(cache[row] for row in indices))
        dtype = getattr(torch, SAFETENSORS_DTYPES[entry["dtype"]])
        flat = (
            torch.frombuffer(payload, dtype=torch.uint8) if payload else torch.empty(0)
        )
        return flat.view(dtype).reshape(len(indices), shape[1])
