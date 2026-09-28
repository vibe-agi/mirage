"""Freeze a numerical FP8/UE8M0 layout oracle from the pinned vLLM image.

This is an offline model-Adapter acceptance tool.  It deliberately exercises
the exact upstream weight requantization and DeepGEMM scale finalizer used on a
GB10, then records path-free byte digests for Mirage's independent Build
implementation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import tempfile
from pathlib import Path

_IMAGE_ID = re.compile(r"sha256:[0-9a-f]{64}")
_EXPECTED_WEIGHT_SHA256 = (
    "cab7fe8c011bf708a87bbe01f7fbcb1d45c2e0b2e14a356fd3afbed8f98482dc"
)
_EXPECTED_SCALE_PHYSICAL_SHA256 = (
    "de1fde658395e872b5048f5c4041572adbde01dfe234c4c8a1e8cb4ab5945847"
)
_EXPECTED_SCALE_LOGICAL_SHA256 = (
    "19a25d482d8166f59377c9253a7d0cda67373bcc306f083241016ee07621f677"
)


class TransformOracleError(RuntimeError):
    """Raised when the pinned upstream transform differs from its contract."""


def _sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _tensor_bytes(value, *, physical: bool) -> bytes:
    import torch

    tensor = value.detach()
    if physical:
        span = 1 + sum(
            (extent - 1) * stride
            for extent, stride in zip(tensor.shape, tensor.stride())
        )
        tensor = torch.as_strided(
            tensor,
            (span,),
            (1,),
            storage_offset=tensor.storage_offset(),
        )
    else:
        tensor = tensor.contiguous()
    return tensor.view(torch.uint8).cpu().numpy().tobytes()


def _atomic_json(path: Path, value: dict[str, object]) -> None:
    payload = (json.dumps(value, indent=2, sort_keys=True) + "\n").encode()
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


def freeze_oracle(image: str, image_id: str) -> dict[str, object]:
    if not image or _IMAGE_ID.fullmatch(image_id) is None:
        raise TransformOracleError("a pinned container image and image ID are required")

    import torch
    import vllm
    from vllm.model_executor.layers.quantization.utils import fp8_utils
    from vllm.utils import deep_gemm as deep_gemm_wrapper

    if not torch.cuda.is_available():
        raise TransformOracleError("the numerical oracle requires CUDA")
    torch.cuda.set_device(0)
    if tuple(torch.cuda.get_device_capability(0)) != (12, 1):
        raise TransformOracleError("the numerical oracle is bound to SM121")
    if not deep_gemm_wrapper.is_deep_gemm_e8m0_used():
        raise TransformOracleError("the pinned image did not select DeepGEMM UE8M0")

    rows, columns = 128, 1024
    raw = (
        (
            (torch.arange(rows * columns, device="cuda", dtype=torch.int64) * 73 + 19)
            % 254
        )
        .to(torch.uint8)
        .reshape(rows, columns)
    )
    raw[raw == 127] = 126
    weight = raw.view(torch.float8_e4m3fn)
    scale = torch.tensor(
        [[1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2]],
        dtype=torch.float32,
        device="cuda",
    )
    input_weight = _tensor_bytes(weight, physical=False)
    input_scale = _tensor_bytes(scale, physical=False)
    final_weight, final_scale = fp8_utils.deepgemm_post_process_fp8_weight_block(
        weight,
        scale,
        (128, 128),
        True,
    )
    torch.cuda.synchronize()
    weight_payload = _tensor_bytes(final_weight, physical=True)
    scale_physical = _tensor_bytes(final_scale, physical=True)
    scale_logical = _tensor_bytes(final_scale, physical=False)
    observed = (
        _sha256(weight_payload),
        _sha256(scale_physical),
        _sha256(scale_logical),
    )
    expected = (
        _EXPECTED_WEIGHT_SHA256,
        _EXPECTED_SCALE_PHYSICAL_SHA256,
        _EXPECTED_SCALE_LOGICAL_SHA256,
    )
    if observed != expected:
        raise TransformOracleError(
            f"pinned FP8 transform output differs: {observed} != {expected}"
        )

    vllm_root = Path(vllm.__file__).resolve().parent
    source_paths = (
        Path(fp8_utils.__file__).resolve(),
        Path(deep_gemm_wrapper.__file__).resolve(),
    )
    sources = []
    for path in source_paths:
        if not path.is_relative_to(vllm_root):
            raise TransformOracleError("upstream source resolves outside vLLM")
        sources.append(
            {
                "path": path.relative_to(vllm_root).as_posix(),
                "bytes": path.stat().st_size,
                "sha256": _file_sha256(path),
            }
        )
    native = deep_gemm_wrapper._transform_sf_into_required_layout_impl
    if native is None:
        raise TransformOracleError("DeepGEMM layout implementation was not loaded")
    native_module = __import__(native.__module__, fromlist=["_C"])
    native_path = Path(native_module.__file__).resolve()

    return {
        "schema_version": 1,
        "kind": "glm-moe-dsa-fp8-transform-oracle",
        "status": "pass",
        "reference": {
            "container_image": image,
            "container_image_id": image_id,
            "cuda_device": torch.cuda.get_device_name(0),
            "cuda_capability": [12, 1],
            "torch_version": torch.__version__,
            "vllm_version": getattr(vllm, "__version__", "unknown"),
            "sources": sources,
            "deepgemm_native": {
                "filename": native_path.name,
                "bytes": native_path.stat().st_size,
                "sha256": _file_sha256(native_path),
            },
        },
        "fixture": {
            "weight_shape": [rows, columns],
            "weight_dtype": "F8_E4M3",
            "weight_generator": "((flat_index * 73 + 19) % 254); 127 -> 126",
            "weight_sha256": _sha256(input_weight),
            "scale_shape": [1, 8],
            "scale_dtype": "F32_LE",
            "scale_hex": input_scale.hex(),
            "block_shape": [128, 128],
        },
        "output": {
            "weight": {
                "shape": [rows, columns],
                "dtype": "F8_E4M3",
                "element_strides": list(final_weight.stride()),
                "bytes": len(weight_payload),
                "physical_sha256": observed[0],
                "physical_prefix_hex": weight_payload[:64].hex(),
            },
            "scale": {
                "shape": list(final_scale.shape),
                "dtype": "I32_LE",
                "layout_id": "deepgemm-mn-major-packed-ue8m0-v1",
                "element_strides": list(final_scale.stride()),
                "bytes": len(scale_physical),
                "physical_sha256": observed[1],
                "logical_sha256": observed[2],
                "physical_prefix_hex": scale_physical[:64].hex(),
                "logical_prefix_hex": scale_logical[:64].hex(),
            },
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--container-image", required=True)
    parser.add_argument("--container-image-id", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = freeze_oracle(args.container_image, args.container_image_id)
    _atomic_json(args.output, report)
    print(
        f"weight={report['output']['weight']['physical_sha256']} "
        f"scale={report['output']['scale']['physical_sha256']} "
        f"output={args.output}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
