"""Offline capture and strict, Torch-free verification of one native RoPE table."""

from __future__ import annotations

import argparse
import ctypes
import fcntl
import hashlib
import json
import os
import stat
import sys
import tempfile
from contextlib import redirect_stdout
from importlib.metadata import version
from importlib.util import find_spec
from pathlib import Path
from typing import Any

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent / "bridge_fixture"))
import freezer as file_io


class RopeTableError(RuntimeError):
    """The requested native table or its content identity cannot be accepted."""


CONFIG_SHA256 = "3ac72612095574542f7fff847ada8e59d9199dd8af44bdf625d7e02615572e69"
VLLM_REVISION = "487ecf187d3dfe74d2cf6119a92881dba403c219"
PROFILE = "glm53-sm121-bf16-default-rope-v1"
VIEW_ID = "resident.rope.cos_sin_cache"
PAYLOAD_FILE = "cos_sin_cache.bf16.bin"
SOURCE_SHA256 = {
    "vllm/model_executor/layers/rotary_embedding/__init__.py":
        "f703d3f7ca6be6b41837d4a07a27b94d1442149554bb4f4837cd3722671a5bbd",
    "vllm/model_executor/layers/rotary_embedding/base.py":
        "c81804498f08f072356a26b41967f211475df2694dabf5da9f488c074d1fdef5",
    "vllm/utils/torch_utils.py":
        "996a632d3c41d9fa0f64e9b0407010105fa320813472c376ec8d4071c7200192",
    "vllm/models/deepseek_v32/attention.py":
        "1f79c44a58e60bc15e00ba57790e1e4a1853df3cf03b39067e8b51e004bf9e52",
    "vllm/model_executor/custom_op.py":
        "967b74c14b8a8e69af8828300414fbd3a6954ec573a253ca0f67aa02b0ed473f",
}
_TARGET = {
    "model_id": "zai-org/GLM-5.3",
    "revision": "187fb9fff6319062325ff825627ef6db084d9bc6",
    "config_sha256": CONFIG_SHA256,
}
_GENERATION = {
    "native_callable": "vllm.model_executor.layers.rotary_embedding.get_rope",
    "head_size": 64,
    "rotary_dim": 64,
    "max_position": 1048576,
    "rope_parameters": {"rope_theta": 8000000, "rope_type": "default"},
    "main_is_neox_style": False,
    "indexer_is_neox_style": False,
    "dtype_argument": None,
    "dual_chunk_attention_config": None,
    "default_device": "cuda:0",
    "default_dtype": "bfloat16",
    "compute_dtype": "float32",
    "vllm_compilation_mode": "NONE",
    "vllm_cudagraph_mode": "NONE",
    "main_use_flashinfer": False,
    "indexer_use_flashinfer": False,
    "same_rope_object": True,
    "same_cos_sin_cache": True,
    "source_table_shape": [1048576, 64],
    "source_table_element_strides": [64, 1],
    "prefix_start": 0,
    "rms_norm_eps": 1e-5,
    "indexer_layer_norm_eps": 1e-6,
    "rope_interleave": True,
    "indexer_rope_interleave": True,
    "qk_head_dim": 256,
    "qk_nope_head_dim": 192,
    "index_head_dim": 128,
    "index_n_heads": 32,
    "q_lora_rank": 2048,
    "kv_lora_rank": 512,
}
_ENVIRONMENT_FIXED = {
    "torch_version": "2.13.0+cu130",
    "cuda_runtime_version": "13.0",
    "vllm_version": "0.1.dev20051+g487ecf187",
    "cuda_device": "NVIDIA GB10",
    "cuda_capability": [12, 1],
}


def _sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _digest(value: object, label: str, length: int = 64) -> str:
    if (
        not isinstance(value, str)
        or len(value) != length
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise RopeTableError(f"{label} is not a lowercase digest")
    return value


def _positions(value: object) -> int:
    if type(value) is not int or not 1 <= value <= 1048576:
        raise RopeTableError("max_positions exceeds the official table or is invalid")
    return value


def _safe_path(path: Path) -> Path:
    raw = Path(path).expanduser()
    if raw.name in ("", ".", "..") or ".." in raw.parts:
        raise RopeTableError(f"path is unsafe: {raw}")
    absolute = raw.absolute()
    if any(part.is_symlink() for part in (absolute, *absolute.parents)):
        raise RopeTableError(f"symlink path is unsafe: {raw}")
    return absolute


def _read(path: Path, maximum: int, label: str) -> bytes:
    try:
        path = _safe_path(path)
        if not stat.S_ISREG(path.stat().st_mode):
            raise RopeTableError(f"{label} is not a regular file")
        return file_io._read_regular_file(path, maximum, label)
    except (OSError, file_io.BridgeFixtureError) as exc:
        raise RopeTableError(str(exc)) from exc


def _object(value: object, fields: set[str], label: str) -> dict[str, Any]:
    if not isinstance(value, dict) or set(value) != fields:
        raise RopeTableError(f"{label} fields differ")
    return value


def _expect(value: object, expected: object, label: str) -> None:
    # Canonical JSON distinguishes bool/int and float/int unlike Python ==.
    try:
        same = file_io._canonical_bytes(value) == file_io._canonical_bytes(expected)
    except file_io.BridgeFixtureError as exc:
        raise RopeTableError(f"{label} is invalid") from exc
    if not same:
        raise RopeTableError(f"{label} differs from the pinned profile")


def _json(payload: bytes) -> object:
    def reject_constant(value: str) -> None:
        raise RopeTableError(f"JSON constant is invalid: {value}")

    try:
        return json.loads(
            payload,
            object_pairs_hook=file_io._reject_duplicate_fields,
            parse_constant=reject_constant,
        )
    except (UnicodeDecodeError, json.JSONDecodeError, file_io.BridgeFixtureError) as exc:
        raise RopeTableError(f"invalid JSON: {exc}") from exc


def validate_rope_table(
    root: Path,
    *,
    expected_receipt_sha256: str,
    expected_config_sha256: str,
    max_positions: int,
) -> tuple[bytes, dict[str, object]]:
    """Read an authenticated artifact; never import or execute Torch/vLLM.

    expected_receipt_sha256 must come from the caller's trusted build contract,
    not from a claim inside this artifact. Verification proves its file/semantic
    contract, not independent numerical repeatability.
    """

    count = _positions(max_positions)
    expected_digest = _digest(expected_receipt_sha256, "expected receipt hash")
    _expect(expected_config_sha256, CONFIG_SHA256, "expected config hash")
    root = _safe_path(root)
    if not root.is_dir():
        raise RopeTableError("table directory is missing or unsafe")
    if {path.name for path in root.iterdir()} != {"receipt.json", PAYLOAD_FILE}:
        raise RopeTableError("table directory is incomplete or has unknown files")
    raw = _read(root / "receipt.json", 128 * 1024, "receipt")
    if _sha256(raw) != expected_digest:
        raise RopeTableError("receipt hash differs")
    receipt = _object(
        _json(raw),
        {"schema_version", "kind", "profile", "target", "generation",
         "reference", "environment", "tensor"},
        "receipt",
    )
    _expect(receipt["schema_version"], 1, "schema_version")
    _expect(receipt["kind"], "glm-moe-dsa-rope-table", "kind")
    _expect(receipt["profile"], PROFILE, "profile")
    _expect(receipt["target"], _TARGET, "target")
    generation = _object(
        receipt["generation"],
        {*_GENERATION, "source_table_sha256", "prefix_positions"},
        "generation",
    )
    original_hash = _digest(generation["source_table_sha256"], "source table hash")
    _expect(
        generation,
        {**_GENERATION, "source_table_sha256": original_hash, "prefix_positions": count},
        "generation",
    )
    reference = _object(
        receipt["reference"],
        {"vllm_revision", "source_sha256", "capture_tool_sha256", "file_io_source_sha256"},
        "reference",
    )
    _expect(reference["vllm_revision"], VLLM_REVISION, "vLLM revision")
    _expect(reference["source_sha256"], SOURCE_SHA256, "vLLM source pins")
    for field in ("capture_tool_sha256", "file_io_source_sha256"):
        _digest(reference[field], field)
    environment = _object(
        receipt["environment"],
        {*_ENVIRONMENT_FIXED, "torch_git_version", "cuda_driver_version",
         "torch_build_config", "torch_build_config_sha256"},
        "environment",
    )
    _expect(
        {field: environment[field] for field in _ENVIRONMENT_FIXED},
        _ENVIRONMENT_FIXED,
        "environment",
    )
    _digest(environment["torch_git_version"], "Torch git revision", 40)
    driver = environment["cuda_driver_version"]
    if type(driver) is not int or driver < 13000:
        raise RopeTableError("CUDA driver version differs")
    build = environment["torch_build_config"]
    if not isinstance(build, str) or not build or "\x00" in build:
        raise RopeTableError("Torch build config is invalid")
    _expect(environment["torch_build_config_sha256"], _sha256(build.encode()),
            "Torch build config hash")
    tensor = _object(
        receipt["tensor"],
        {"view_id", "file", "dtype", "shape", "element_strides", "bytes", "sha256"},
        "tensor",
    )
    payload_hash = _digest(tensor["sha256"], "payload hash")
    _expect(
        tensor,
        {"view_id": VIEW_ID, "file": PAYLOAD_FILE, "dtype": "bf16",
         "shape": [count, 64], "element_strides": [64, 1],
         "bytes": count * 128, "sha256": payload_hash},
        "tensor",
    )
    payload = _read(root / PAYLOAD_FILE, count * 128, "RoPE payload")
    if len(payload) != count * 128 or _sha256(payload) != payload_hash:
        raise RopeTableError("RoPE payload length/hash differs")
    return payload, receipt


def capture_rope_table(
    config_path: Path, output_dir: Path, *, max_positions: int = 128
) -> tuple[bytes, dict[str, object]]:
    """Capture the pinned native CUDA table; publish no incomplete artifact."""

    count = _positions(max_positions)
    output = _safe_path(output_dir)
    if output.exists() or not output.parent.is_dir():
        raise RopeTableError("output must be absent with an existing regular parent")
    raw = _read(config_path, 128 * 1024, "official config")
    if _sha256(raw) != CONFIG_SHA256:
        raise RopeTableError("official config hash differs")
    config = _json(raw)
    expected_config = {
        "architectures": ["GlmMoeDsaForCausalLM"],
        "model_type": "glm_moe_dsa",
        "dtype": "bfloat16",
        "qk_rope_head_dim": 64,
        "max_position_embeddings": 1048576,
        **{key: _GENERATION[key] for key in (
            "rope_parameters", "rms_norm_eps", "rope_interleave",
            "indexer_rope_interleave", "qk_head_dim", "qk_nope_head_dim",
            "index_head_dim", "index_n_heads", "q_lora_rank", "kv_lora_rank",
        )},
    }
    if not isinstance(config, dict):
        raise RopeTableError("official config must be an object")
    _expect({key: config.get(key) for key in expected_config}, expected_config,
            "official RoPE/normalization config")
    return _capture_and_publish(config, count, output)


def _native_capture(config: dict[str, object], count: int) -> tuple[bytes, dict]:
    # Offline imports only. No model, tokenizer, checkpoint, or download is needed.
    for name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "VLLM_NO_USAGE_STATS", "DO_NOT_TRACK"):
        os.environ[name] = "1"
    if sys.byteorder != "little":
        raise RopeTableError("the pinned payload requires a little-endian host")
    spec = find_spec("vllm")
    if spec is None or spec.origin is None:
        raise RopeTableError("the pinned vLLM installation is missing")
    site_root = _safe_path(Path(spec.origin)).parent.parent
    for relative, digest in SOURCE_SHA256.items():
        _expect(_sha256(_read(site_root / relative, 2 * 1024 * 1024, relative)),
                digest, f"installed source {relative}")
    _expect(version("vllm"), _ENVIRONMENT_FIXED["vllm_version"], "vLLM version")

    import torch
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.config.compilation import CUDAGraphMode, CompilationConfig, CompilationMode
    from vllm.model_executor.layers import rotary_embedding
    from vllm.model_executor.layers.rotary_embedding.base import RotaryEmbedding
    from vllm.utils.torch_utils import set_default_torch_dtype

    _expect(str(torch.__version__), _ENVIRONMENT_FIXED["torch_version"], "Torch version")
    _expect(torch.version.cuda, _ENVIRONMENT_FIXED["cuda_runtime_version"], "Torch CUDA version")
    if not torch.cuda.is_available():
        raise RopeTableError("capture requires the pinned CUDA reference environment")
    if rotary_embedding._ROPE_DICT:
        raise RopeTableError("capture requires a fresh process with no cached RoPE objects")
    driver_version = ctypes.c_int()
    driver = ctypes.CDLL("libcuda.so.1")
    driver.cuDriverGetVersion.argtypes = [ctypes.POINTER(ctypes.c_int)]
    driver.cuDriverGetVersion.restype = ctypes.c_int
    if driver.cuDriverGetVersion(ctypes.byref(driver_version)) != 0:
        raise RopeTableError("CUDA driver version query failed")
    build = torch.__config__.show()
    environment = {
        "torch_version": str(torch.__version__),
        "torch_git_version": torch.version.git_version,
        "cuda_runtime_version": torch.version.cuda,
        "cuda_driver_version": driver_version.value,
        "torch_build_config": build,
        "torch_build_config_sha256": _sha256(build.encode()),
        "vllm_version": version("vllm"),
        "cuda_device": torch.cuda.get_device_name(0),
        "cuda_capability": list(torch.cuda.get_device_capability(0)),
    }
    _expect({key: environment[key] for key in _ENVIRONMENT_FIXED},
            _ENVIRONMENT_FIXED, "native capture environment")
    vllm_config = VllmConfig(compilation_config=CompilationConfig(
        mode=CompilationMode.NONE, cudagraph_mode=CUDAGraphMode.NONE,
    ))
    if (
        vllm_config.compilation_config.mode != CompilationMode.NONE
        or vllm_config.compilation_config.cudagraph_mode != CUDAGraphMode.NONE
    ):
        raise RopeTableError("native capture compilation settings differ")
    with (
        torch.cuda.device(0),
        set_current_vllm_config(vllm_config),
        set_default_torch_dtype(torch.bfloat16),
        torch.device("cuda:0"),
        torch.inference_mode(),
    ):
        # Exact calls from pinned deepseek_v32/attention.py:317-330. In
        # particular, dtype is omitted and max_position is NOT the prefix size.
        main = rotary_embedding.get_rope(
            config["qk_rope_head_dim"],
            max_position=config["max_position_embeddings"],
            rope_parameters=config["rope_parameters"],
            is_neox_style=False,
        )
        indexer = rotary_embedding.get_rope(
            config["qk_rope_head_dim"],
            max_position=config["max_position_embeddings"],
            rope_parameters=config["rope_parameters"],
            is_neox_style=not config["indexer_rope_interleave"],
        )
        table = main.cos_sin_cache
        if (
            type(main) is not RotaryEmbedding
            or main is not indexer
            or table is not indexer.cos_sin_cache
            or main.use_flashinfer is not False
            or indexer.use_flashinfer is not False
            or main.use_aiter
            or table.dtype != torch.bfloat16
            or str(table.device) != "cuda:0"
            or list(table.shape) != [1048576, 64]
            or list(table.stride()) != [64, 1]
            or not table.is_contiguous()
        ):
            raise RopeTableError("native main/indexer RoPE table contract differs")
        prefix = table[:count]
        if list(prefix.shape) != [count, 64] or list(prefix.stride()) != [64, 1]:
            raise RopeTableError("native RoPE prefix layout differs")
        # A byte view avoids BF16 -> FP32 -> BF16 conversions. The .cpu() copy
        # synchronizes the generated table; the full table is only hashed.
        original = table.view(torch.uint8).cpu().numpy().tobytes()
        payload = prefix.view(torch.uint8).cpu().numpy().tobytes()
    if len(original) != 1048576 * 128 or payload != original[:count * 128]:
        raise RopeTableError("native full-table/prefix bytes differ")
    return payload, {
        "schema_version": 1,
        "kind": "glm-moe-dsa-rope-table",
        "profile": PROFILE,
        "target": dict(_TARGET),
        "generation": {
            **_GENERATION, "source_table_sha256": _sha256(original),
            "prefix_positions": count,
        },
        "reference": {
            "vllm_revision": VLLM_REVISION,
            "source_sha256": dict(SOURCE_SHA256),
            "capture_tool_sha256": _sha256(_read(Path(__file__), 1024 * 1024, "capture tool")),
            "file_io_source_sha256": _sha256(_read(Path(file_io.__file__), 1024 * 1024, "file I/O source")),
        },
        "environment": environment,
        "tensor": {
            "view_id": VIEW_ID, "file": PAYLOAD_FILE, "dtype": "bf16",
            "shape": [count, 64], "element_strides": [64, 1],
            "bytes": len(payload), "sha256": _sha256(payload),
        },
    }


def _capture_and_publish(config: dict, count: int, output: Path) -> tuple[bytes, dict]:
    staging = None
    try:
        lock_path = output.parent / f".{output.name}.lock"
        descriptor = os.open(lock_path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
        with os.fdopen(descriptor, "r+b") as lock:
            info = os.fstat(lock.fileno())
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                raise RopeTableError("output lock is unsafe")
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            if output.exists() or output.is_symlink():
                raise RopeTableError("output already exists; choose a new directory")
            payload, receipt = _native_capture(config, count)
            staging = Path(tempfile.mkdtemp(prefix=f".{output.name}.", dir=output.parent))
            file_io._write_file_durable(staging / PAYLOAD_FILE, payload)
            file_io._write_receipt_durable(staging / "receipt.json", receipt)
            digest = _sha256(_read(staging / "receipt.json", 128 * 1024, "staged receipt"))
            verified = validate_rope_table(
                staging, expected_receipt_sha256=digest,
                expected_config_sha256=CONFIG_SHA256, max_positions=count,
            )
            file_io._fsync_directory(staging)
            if output.exists() or output.is_symlink():
                raise RopeTableError("output appeared during capture; refusing replacement")
            os.rename(staging, output)
            staging = None
            file_io._fsync_directory(output.parent)
            return verified
    except RopeTableError:
        raise
    except Exception as exc:
        raise RopeTableError(f"native RoPE capture failed: {exc}") from exc
    finally:
        if staging is not None:
            file_io._remove_private_staging(staging, {PAYLOAD_FILE, "receipt.json"})


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    capture = commands.add_parser("capture", help="generate using pinned native CUDA get_rope")
    capture.add_argument("--config", type=Path, required=True)
    capture.add_argument("--output-dir", type=Path, required=True)
    capture.add_argument("--max-positions", type=int, default=128)
    validate = commands.add_parser("validate", help="verify an externally authenticated artifact")
    validate.add_argument("--artifact-dir", type=Path, required=True)
    validate.add_argument("--expected-receipt-sha256", required=True)
    validate.add_argument("--expected-config-sha256", required=True)
    validate.add_argument("--max-positions", type=int, default=128)
    arguments = parser.parse_args(argv)
    try:
        if arguments.command == "capture":
            root = arguments.output_dir
            with redirect_stdout(sys.stderr):
                payload, receipt = capture_rope_table(
                    arguments.config, root, max_positions=arguments.max_positions,
                )
        else:
            root = arguments.artifact_dir
            payload, receipt = validate_rope_table(
                root, expected_receipt_sha256=arguments.expected_receipt_sha256,
                expected_config_sha256=arguments.expected_config_sha256,
                max_positions=arguments.max_positions,
            )
        print(json.dumps({
            "status": "captured" if arguments.command == "capture" else "verified",
            "receipt_sha256": _sha256(_read(root / "receipt.json", 128 * 1024, "receipt")),
            "payload_sha256": _sha256(payload), "shape": receipt["tensor"]["shape"],
            "profile": PROFILE,
        }, sort_keys=True))
        return 0
    except (RopeTableError, OSError) as exc:
        print(f"rope-table: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
