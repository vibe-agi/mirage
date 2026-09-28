# pyright: reportMissingImports=false
"""Freeze direct pinned-vLLM primitives for the routed M=1 AOT bundle.

This is an offline-only build worker. Python, PyTorch, vLLM, Triton and
DeepGEMM are deliberately confined here; the published online path consumes
only immutable raw vectors, CUDA-ready Expert Blocks and AOT cubins.

The worker proves a deliberately bounded bridge: layer 3, experts 0..7,
fixed BF16 input, ordinary DeepGEMM w13/w2 for each direct Block, pinned
packed SwiGLU quantization, and pinned route-order gather. It is not a Router
or full-layer Oracle.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import struct
import sys
import tempfile
from pathlib import Path
from typing import Any, NoReturn

_AOT_TOOLS_ROOT = str(Path(__file__).resolve().parents[2] / "tools")
if _AOT_TOOLS_ROOT not in sys.path:
    sys.path.insert(0, _AOT_TOOLS_ROOT)
import aot_freeze_support as _support


class OracleError(RuntimeError):
    """Raised when the pinned fixed Oracle cannot close."""


MODEL_ID = "zai-org/GLM-5.3"
MODEL_REVISION = "187fb9fff6319062325ff825627ef6db084d9bc6"
VLLM_REVISION = "487ecf187d3dfe74d2cf6119a92881dba403c219"
DEEPGEMM_REVISION = "8b1392b978f5a03c828dd1711090d7fb50958b8a"
CUTLASS_REVISION = "f3fde58372d33e9a5650ba7b80fc48b3b49d40c8"
REFERENCE_IMAGE_ID = (
    "sha256:6d19a1f1449fbd5a7a4fa525136311b9b3f5ce4c1e4e717d6823e625e1dcbdfa"
)
KERNEL_ID = "glm_moe_dsa.fp8_routed_expert.v1"
QUANTIZATION_ID = "glm-moe-dsa-fp8-block128-e8m0-v1"
COMPILER_ID = "mirage-glm-moe-dsa-fp8-deepgemm-compiler-v1"
TARGET_SM = "sm_121"
LAYER_ID = 3
EXPERT_IDS = tuple(range(8))
ROUTE_WEIGHTS = (
    0.25,
    0.1875,
    0.15625,
    0.125,
    0.09375,
    0.078125,
    0.0625,
    0.046875,
)
HIDDEN_SIZE = 6_144
INTERMEDIATE_SIZE = 2_048
BLOCK_BYTES = 38_043_648
PACK_BYTES = BLOCK_BYTES * len(EXPERT_IDS)
W13_OFFSET = 0
W13_BYTES = 25_165_824
W13_SCALE_OFFSET = 25_165_824
W13_SCALE_BYTES = 196_608
W2_OFFSET = 25_362_432
W2_BYTES = 12_582_912
W2_SCALE_OFFSET = 37_945_344
W2_SCALE_BYTES = 98_304
SOURCE_HASHES = {
    "vllm/model_executor/layers/quantization/utils/fp8_utils.py": (
        "ba29e79fa8ef4060b49111257550643223dbc8047ccde09ca66cb601d279bd90"
    ),
    "vllm/model_executor/layers/fused_moe/deep_gemm_utils.py": (
        "bfe74bf4c15bc25c27c27031ce708cb0f66d0c1ab1178c4e3f41afa1edd78b6b"
    ),
    "vllm/model_executor/layers/fused_moe/experts/deep_gemm_moe.py": (
        "16911a64a72eafc26a1bcb544a91f90144d85dc41e3ee57cf20e89925227bbb7"
    ),
    "vllm/utils/deep_gemm.py": (
        "ad35146abb793b6d3e05cb4accb2dbd114b54ef9cc68b11e644f6374e28a954b"
    ),
    "csrc/libtorch_stable/quantization/w8a8/fp8/per_token_group_quant.cu": (
        "1ad4e18b627643a32108a40219e21e7fd517aee5ff82f04f3ff7e5e282f34105"
    ),
}


def _fail(message: str) -> NoReturn:
    raise OracleError(message)


def _sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as stream:
            while chunk := stream.read(16 * 1024 * 1024):
                digest.update(chunk)
    except OSError as exc:
        raise OracleError(f"cannot hash {path}: {exc}") from exc
    return digest.hexdigest()


def _object(value: object, label: str) -> dict[str, object]:
    if not isinstance(value, dict):
        _fail(f"{label} must be an object")
    return value


def _integer(value: object, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        _fail(f"{label} must be a non-negative integer")
    return value


def _digest(value: object, label: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        _fail(f"{label} must be a lowercase SHA-256")
    return value


def _load_json(path: Path, label: str) -> dict[str, object]:
    try:
        return _object(json.loads(path.read_bytes()), label)
    except OSError as exc:
        raise OracleError(f"cannot read {label}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise OracleError(f"invalid {label}: {exc.msg}") from exc


def _bf16_bits(value: float) -> int:
    bits = struct.unpack("<I", struct.pack("<f", value))[0]
    bits += 0x7FFF + ((bits >> 16) & 1)
    return bits >> 16


def fixed_input_bytes() -> bytes:
    payload = bytearray()
    for index in range(HIDDEN_SIZE):
        mixed = (index * 73 + 19) % 257
        value = struct.unpack("<f", struct.pack("<f", (mixed - 128) / 64.0))[0]
        payload.extend(struct.pack("<H", _bf16_bits(value)))
    return bytes(payload)


def validate_package_metadata(
    index: dict[str, object], observed_pack_bytes: int
) -> tuple[tuple[int, str], ...]:
    expected = {
        "schema_version": 1,
        "package_kind": "mirage-expert-execution-package",
        "scope": "routed-experts",
        "compiler_id": COMPILER_ID,
        "model_id": MODEL_ID,
        "revision": MODEL_REVISION,
        "target_sm": TARGET_SM,
        "kernel_id": KERNEL_ID,
        "kernel_plugin_abi": 1,
        "quantization_id": QUANTIZATION_ID,
        "alignment": 4_096,
        "pack_gap_bytes": 0,
        "arena_slot_bytes": BLOCK_BYTES,
        "data_bytes": PACK_BYTES,
        "padding_bytes": 0,
        "pack_bytes": PACK_BYTES,
    }
    for name, expected_value in expected.items():
        if index.get(name) != expected_value:
            _fail(f"package.{name} differs from the fixed eight-Expert gate")
    if observed_pack_bytes != PACK_BYTES:
        _fail("observed Expert pack size differs")
    _digest(index.get("pack_sha256"), "package.pack_sha256")
    blocks = index.get("blocks")
    if not isinstance(blocks, list) or len(blocks) != len(EXPERT_IDS):
        _fail("package.blocks must contain exactly eight Blocks")
    result: list[tuple[int, str]] = []
    for slot, value in enumerate(blocks):
        block = _object(value, f"package.blocks[{slot}]")
        if (
            block.get("layer_id") != LAYER_ID
            or block.get("expert_id") != EXPERT_IDS[slot]
            or block.get("pack_offset") != slot * BLOCK_BYTES
            or block.get("useful_bytes") != BLOCK_BYTES
            or block.get("stored_bytes") != BLOCK_BYTES
            or block.get("padding_bytes") != 0
        ):
            _fail(f"package.blocks[{slot}] differs from the fixed route order")
        result.append(
            (slot * BLOCK_BYTES, _digest(block.get("sha256"), "block.sha256"))
        )
    return tuple(result)


def validate_vllm_source(root: Path) -> dict[str, str]:
    root = root.resolve(strict=True)
    try:
        _support.require_git_revision(root, VLLM_REVISION, "vLLM")
    except (OSError, _support.AotFreezeError) as exc:
        raise OracleError(f"cannot resolve pinned vLLM checkout: {exc}") from exc
    observed: dict[str, str] = {}
    for relative, expected in SOURCE_HASHES.items():
        path = root / relative
        if not path.is_file() or path.is_symlink():
            _fail(f"pinned vLLM source is missing {relative}")
        digest = _file_sha256(path)
        if digest != expected:
            _fail(f"pinned vLLM source hash differs: {relative}")
        observed[relative] = digest
    return observed


def _read_blocks(
    package_root: Path,
) -> tuple[list[bytes], str, str]:
    package_root = package_root.resolve(strict=True)
    index_path = package_root / "index.json"
    pack_path = package_root / "experts.pack"
    if (
        not index_path.is_file()
        or index_path.is_symlink()
        or not pack_path.is_file()
        or pack_path.is_symlink()
    ):
        _fail("Package must contain regular non-symlink index.json and experts.pack")
    index = _load_json(index_path, "Expert Package index")
    ranges = validate_package_metadata(index, pack_path.stat().st_size)
    pack_sha = _file_sha256(pack_path)
    if pack_sha != index.get("pack_sha256"):
        _fail("complete Expert pack SHA-256 differs")
    blocks: list[bytes] = []
    with pack_path.open("rb") as stream:
        for offset, expected_sha in ranges:
            stream.seek(offset)
            block = stream.read(BLOCK_BYTES)
            if len(block) != BLOCK_BYTES or _sha256(block) != expected_sha:
                _fail("selected Expert Block bytes differ")
            blocks.append(block)
    return blocks, _file_sha256(index_path), pack_sha


def _tensor_from_block(block: bytes, projection: str) -> tuple[Any, Any]:
    import torch

    if projection == "w13":
        weight_offset, weight_bytes = W13_OFFSET, W13_BYTES
        scale_offset, scale_bytes = W13_SCALE_OFFSET, W13_SCALE_BYTES
        rows, columns, scale_columns = 4_096, 6_144, 12
    elif projection == "w2":
        weight_offset, weight_bytes = W2_OFFSET, W2_BYTES
        scale_offset, scale_bytes = W2_SCALE_OFFSET, W2_SCALE_BYTES
        rows, columns, scale_columns = 6_144, 2_048, 4
    else:
        _fail("unknown Expert projection")
    weight_storage = bytearray(block[weight_offset : weight_offset + weight_bytes])
    scale_storage = bytearray(block[scale_offset : scale_offset + scale_bytes])
    weight_cpu = (
        torch.frombuffer(weight_storage, dtype=torch.uint8)
        .view(torch.float8_e4m3fn)
        .reshape(rows, columns)
    )
    scale_cpu = torch.as_strided(
        torch.frombuffer(scale_storage, dtype=torch.int32),
        (rows, scale_columns),
        (1, rows),
    )
    weight = weight_cpu.to(device="cuda")
    scale = torch.empty_strided(
        (rows, scale_columns), (1, rows), dtype=torch.int32, device="cuda"
    )
    scale.copy_(scale_cpu)
    return weight, scale


def _physical_storage_bytes(value: Any, expected_bytes: int, label: str) -> bytes:
    import torch

    if (
        value.storage_offset() != 0
        or value.untyped_storage().nbytes() != expected_bytes
    ):
        _fail(f"{label} physical storage differs from the AOT workspace contract")
    elements = expected_bytes // value.element_size()
    physical = torch.as_strided(value, (elements,), (1,), storage_offset=0)
    return physical.view(torch.uint8).cpu().numpy().tobytes()


def _padded_scale_storage(value: Any, columns: int) -> tuple[Any, Any]:
    """Materialize the complete four-row TMA scale footprint deterministically."""

    import torch

    storage = torch.zeros(columns * 4, dtype=torch.int32, device="cuda")
    view = torch.as_strided(storage, (1, columns), (1, 4))
    view.copy_(value)
    return view, storage


def _contiguous_bytes(value: Any) -> bytes:
    import torch

    return value.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()


def _run_once(blocks: list[bytes], hidden_raw: bytes) -> dict[str, bytes]:
    import torch
    from vllm.model_executor.layers.fused_moe.deep_gemm_utils import ep_gather
    from vllm.model_executor.layers.quantization.utils.fp8_utils import (
        per_token_group_quant_fp8_packed_for_deepgemm,
        silu_mul_quant_fp8_packed_triton,
    )
    from vllm.utils.deep_gemm import (
        DeepGemmQuantScaleFMT,
        fp8_gemm_nt,
    )

    if DeepGemmQuantScaleFMT.from_oracle() != DeepGemmQuantScaleFMT.UE8M0:
        _fail("pinned vLLM did not select packed UE8M0 DeepGEMM scales")
    hidden = (
        torch.frombuffer(bytearray(hidden_raw), dtype=torch.bfloat16)
        .reshape(1, HIDDEN_SIZE)
        .to(device="cuda")
    )
    input_q, input_scale = per_token_group_quant_fp8_packed_for_deepgemm(
        hidden, 128, use_ue8m0=True
    )
    input_scale, input_scale_storage = _padded_scale_storage(input_scale, 12)
    artifacts: dict[str, bytes] = {
        "input.bf16.raw": hidden_raw,
        "route-ids.i32.raw": struct.pack("<8i", *EXPERT_IDS),
        "route-weights.f32.raw": struct.pack("<8f", *ROUTE_WEIGHTS),
        "expected-input.fp8.raw": _physical_storage_bytes(
            input_q, HIDDEN_SIZE, "input FP8"
        ),
        "expected-input-scale.i32.raw": _physical_storage_bytes(
            input_scale_storage, 192, "input scale"
        ),
    }
    route_outputs: list[Any] = []
    for route, block in enumerate(blocks):
        w13, w13_scale = _tensor_from_block(block, "w13")
        gate_up = torch.empty(
            (1, 2 * INTERMEDIATE_SIZE), dtype=torch.bfloat16, device="cuda"
        )
        fp8_gemm_nt(
            (input_q, input_scale),
            (w13, w13_scale),
            gate_up,
            is_deep_gemm_e8m0_used=True,
        )
        activation_q, activation_scale = silu_mul_quant_fp8_packed_triton(
            input=gate_up, group_size=128
        )
        activation_scale, activation_scale_storage = _padded_scale_storage(
            activation_scale, 4
        )
        w2, w2_scale = _tensor_from_block(block, "w2")
        route_output = torch.empty(
            (1, HIDDEN_SIZE), dtype=torch.bfloat16, device="cuda"
        )
        fp8_gemm_nt(
            (activation_q, activation_scale),
            (w2, w2_scale),
            route_output,
            is_deep_gemm_e8m0_used=True,
        )
        route_outputs.append(route_output)
        if route + 1 == len(blocks):
            artifacts["expected-gate-up.bf16.raw"] = _contiguous_bytes(gate_up)
            artifacts["expected-activation.fp8.raw"] = _physical_storage_bytes(
                activation_q, INTERMEDIATE_SIZE, "activation FP8"
            )
            artifacts["expected-activation-scale.i32.raw"] = _physical_storage_bytes(
                activation_scale_storage, 64, "activation scale"
            )
        del (
            w13,
            w13_scale,
            w2,
            w2_scale,
            gate_up,
            activation_q,
            activation_scale,
            activation_scale_storage,
        )

    route_output_matrix = torch.cat(route_outputs, dim=0).contiguous()
    route_ids = torch.tensor(EXPERT_IDS, dtype=torch.int32, device="cuda").reshape(1, 8)
    route_weights = torch.tensor(
        ROUTE_WEIGHTS, dtype=torch.float32, device="cuda"
    ).reshape(1, 8)
    input_index = torch.arange(8, dtype=torch.int32, device="cuda").reshape(1, 8)
    output = torch.empty((1, HIDDEN_SIZE), dtype=torch.bfloat16, device="cuda")
    ep_gather(
        input_tensor=route_output_matrix,
        recv_topk_ids=route_ids,
        recv_topk_weight=route_weights,
        input_index=input_index,
        expert_map=None,
        output_tensor=output,
    )
    torch.cuda.synchronize()
    artifacts["expected-route-outputs.bf16.raw"] = _contiguous_bytes(
        route_output_matrix
    )
    artifacts["expected-output.bf16.raw"] = _contiguous_bytes(output)
    return artifacts


def _atomic_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        Path(temporary).replace(path)
        directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        Path(temporary).unlink(missing_ok=True)


def freeze_oracle(
    package_root: Path,
    vllm_source: Path,
    reference_image_id: str,
    output_dir: Path,
) -> dict[str, object]:
    if reference_image_id != REFERENCE_IMAGE_ID:
        _fail("reference image ID differs from the pinned build environment")
    sources = validate_vllm_source(vllm_source)
    blocks, package_index_sha, pack_sha = _read_blocks(package_root)
    hidden_raw = fixed_input_bytes()

    # The pinned image is commonly run as an unprivileged host UID whose image
    # HOME is not writable. Keep every offline JIT/cache side effect in a fresh
    # process-local /tmp tree; none of it enters the published online bundle.
    with tempfile.TemporaryDirectory(prefix="mirage-routed-oracle-cache-") as cache:
        os.environ["VLLM_USE_DEEP_GEMM"] = "1"
        os.environ["VLLM_USE_DEEP_GEMM_E8M0"] = "1"
        os.environ["DG_JIT_CACHE_DIR"] = str(Path(cache) / "deep-gemm")
        os.environ["DG_JIT_USE_NVRTC"] = "0"
        os.environ["DG_JIT_NVCC_COMPILER"] = "/usr/local/cuda/bin/nvcc"
        os.environ["TRITON_CACHE_DIR"] = str(Path(cache) / "triton")
        os.environ["XDG_CACHE_HOME"] = str(Path(cache) / "xdg")
        import torch

        torch.cuda.set_device(0)
        if tuple(torch.cuda.get_device_capability(0)) != (12, 1):
            _fail("routed AOT Oracle requires NVIDIA GB10 / compute capability 12.1")
        first = _run_once(blocks, hidden_raw)
        second = _run_once(blocks, hidden_raw)
        if first != second:
            _fail("repeated pinned routed primitive execution differs bitwise")

    output_dir = output_dir.absolute()
    output_dir.mkdir(parents=True, exist_ok=False)
    artifact_receipts: list[dict[str, object]] = []
    for name, payload in first.items():
        _atomic_bytes(output_dir / name, payload)
        artifact_receipts.append(
            {"file": name, "bytes": len(payload), "sha256": _sha256(payload)}
        )
    report: dict[str, object] = {
        "schema_version": 1,
        "kind": "mirage-deepgemm-aot-routed-m1-upstream-oracle",
        "status": "pass",
        "scope": "fixed-layer3-experts0-7-direct-primitives-not-router-or-layer",
        "target": {
            "model_id": MODEL_ID,
            "revision": MODEL_REVISION,
            "target_sm": TARGET_SM,
        },
        "fixture": {
            "generator_id": "affine-mod257-qdiv64-bf16-v1",
            "layer_id": LAYER_ID,
            "expert_ids": list(EXPERT_IDS),
            "route_weights": list(ROUTE_WEIGHTS),
            "hidden_sha256": _sha256(hidden_raw),
            "route_ids_sha256": _sha256(struct.pack("<8i", *EXPERT_IDS)),
            "route_weights_sha256": _sha256(struct.pack("<8f", *ROUTE_WEIGHTS)),
        },
        "package": {
            "index_sha256": package_index_sha,
            "pack_sha256": pack_sha,
            "pack_bytes": PACK_BYTES,
            "block_sha256": [_sha256(block) for block in blocks],
        },
        "reference": {
            "image_id": reference_image_id,
            "vllm_revision": VLLM_REVISION,
            "deepgemm_revision": DEEPGEMM_REVISION,
            "cutlass_revision": CUTLASS_REVISION,
            "source_sha256": sources,
            "cuda_device": torch.cuda.get_device_name(0),
            "compute_capability": [12, 1],
            "torch_version": torch.__version__,
        },
        "semantics": {
            "input_quant": "native-packed-e4m3-ue8m0-group128",
            "w13": "DeepGEMM-fp8-gemm-nt",
            "activation": "pinned-triton-silu-mul-bf16-round",
            "activation_quant": "e4m3-packed-ue8m0-group128",
            "w2": "DeepGEMM-fp8-gemm-nt",
            "reduction": "pinned-ep-gather-fp32-route-order-final-bf16",
            "transient_capture": "last-route-expert7",
            "repeat_bitwise_equal": True,
        },
        "artifacts": artifact_receipts,
    }
    _atomic_bytes(
        output_dir / "oracle.json",
        (json.dumps(report, indent=2, sort_keys=True) + "\n").encode(),
    )
    del blocks, first, second
    gc.collect()
    torch.cuda.empty_cache()
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path, required=True)
    parser.add_argument("--vllm-source", type=Path, required=True)
    parser.add_argument("--reference-image-id", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    try:
        report = freeze_oracle(
            args.package,
            args.vllm_source,
            args.reference_image_id,
            args.output_dir,
        )
    except OracleError as exc:
        parser.error(str(exc))
    print(json.dumps(report, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
