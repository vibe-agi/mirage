"""Compare one Mirage Expert Block byte-for-byte with pinned upstream vLLM.

This is an offline, model-specific acceptance tool.  It loads and finalizes one
official decoder layer in the frozen vLLM/DeepGEMM image, extracts the physical
storage of one routed Expert, and compares all Kernel operands with a Mirage
Execution Package.  No part of this module belongs to the online Runtime.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import re
import tempfile
import time
from pathlib import Path

import layer_load_probe as support


class ExpertPackageOracleError(RuntimeError):
    """Raised when Mirage bytes differ from the pinned upstream finalizer."""


_IMAGE_ID = re.compile(r"sha256:[0-9a-f]{64}")
_OPERANDS = (
    (
        "w13_weight",
        "mlp.experts.routed_experts.w13_weight",
        "F8_E4M3",
    ),
    (
        "w13_weight_scale_inv",
        "mlp.experts.routed_experts.w13_weight_scale_inv",
        "I32",
    ),
    (
        "w2_weight",
        "mlp.experts.routed_experts.w2_weight",
        "F8_E4M3",
    ),
    (
        "w2_weight_scale_inv",
        "mlp.experts.routed_experts.w2_weight_scale_inv",
        "I32",
    ),
)


def _sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _load_object(path: Path, label: str) -> dict[str, object]:
    try:
        value = json.loads(path.read_bytes())
    except FileNotFoundError as exc:
        raise ExpertPackageOracleError(f"missing {label}: {path}") from exc
    except json.JSONDecodeError as exc:
        raise ExpertPackageOracleError(f"invalid {label}: {exc.msg}") from exc
    if not isinstance(value, dict):
        raise ExpertPackageOracleError(f"{label} must be an object")
    return value


def _physical_tensor_bytes(value: object) -> tuple[bytes, list[int], list[int]]:
    import torch

    tensor = value.detach()
    shape = list(tensor.shape)
    strides = list(tensor.stride())
    if not shape or len(shape) != len(strides) or any(item <= 0 for item in strides):
        raise ExpertPackageOracleError("upstream operand has unsupported strides")
    span = 1 + sum((extent - 1) * stride for extent, stride in zip(shape, strides))
    physical = torch.as_strided(
        tensor,
        (span,),
        (1,),
        storage_offset=tensor.storage_offset(),
    )
    payload = physical.view(torch.uint8).cpu().numpy().tobytes()
    return payload, shape, strides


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


def verify_expert_package(
    *,
    model_root: Path,
    package_root: Path,
    layer_id: int,
    expert_id: int,
    model_id: str,
    revision: str,
    expected_config_sha256: str,
    expected_index_sha256: str,
    expected_layout_sha256: str,
    container_image: str,
    container_image_id: str,
    memory_ceiling_bytes: int,
) -> dict[str, object]:
    import torch
    from vllm.config import set_current_vllm_config
    from vllm.model_executor.model_loader.utils import process_weights_after_loading
    from vllm.models.deepseek_v32.nvidia.model import (
        DeepseekV32DecoderLayer,
        DeepseekV32Model,
    )
    from vllm.utils.torch_utils import set_default_torch_dtype

    if _IMAGE_ID.fullmatch(container_image_id) is None:
        raise ExpertPackageOracleError("container image ID must be immutable")
    support._validate_identity(model_id, revision)
    support._validate_sha256(expected_config_sha256, "expected config hash")
    support._validate_sha256(expected_index_sha256, "expected index hash")
    support._validate_sha256(expected_layout_sha256, "expected layout hash")
    model_root = model_root.resolve(strict=True)
    package_root = package_root.resolve(strict=True)
    config_path = model_root / "config.json"
    checkpoint_index_path = model_root / "model.safetensors.index.json"
    if _file_sha256(config_path) != expected_config_sha256:
        raise ExpertPackageOracleError("Target config hash differs")
    if _file_sha256(checkpoint_index_path) != expected_index_sha256:
        raise ExpertPackageOracleError("Target checkpoint index hash differs")
    config = _load_object(config_path, "Target config")
    text = support._validate_target(config, layer_id)
    if not support._is_moe_layer(text, layer_id):
        raise ExpertPackageOracleError("requested layer is not routed MoE")
    expert_count = support._positive_int(text.get("n_routed_experts"), "experts")
    if expert_id < 0 or expert_id >= expert_count:
        raise ExpertPackageOracleError("requested Expert is outside model topology")

    package_index_path = package_root / "index.json"
    package_pack_path = package_root / "experts.pack"
    package = _load_object(package_index_path, "Mirage package index")
    if (
        package.get("model_id") != model_id
        or package.get("revision") != revision
        or package.get("source_layout_sha256") != expected_layout_sha256
        or package.get("config_sha256") != expected_config_sha256
        or package.get("kernel_id") != "glm_moe_dsa.fp8_routed_expert.v1"
        or package.get("quantization_id") != "glm-moe-dsa-fp8-block128-e8m0-v1"
    ):
        raise ExpertPackageOracleError("Mirage package identity/Kernel differs")
    blocks = package.get("blocks")
    if not isinstance(blocks, list) or len(blocks) != 1:
        raise ExpertPackageOracleError("oracle requires a one-Expert package")
    block = blocks[0]
    if (
        not isinstance(block, dict)
        or block.get("layer_id") != layer_id
        or block.get("expert_id") != expert_id
    ):
        raise ExpertPackageOracleError("Mirage package Expert coordinate differs")
    pack = package_pack_path.read_bytes()
    if len(pack) != package.get("pack_bytes") or _sha256(pack) != package.get(
        "pack_sha256"
    ):
        raise ExpertPackageOracleError("Mirage package pack integrity differs")

    selection, by_shard = support._select_layer_sources(model_root, layer_id)
    accounting = {"source_tensors_yielded": 0, "source_bytes_yielded": 0}
    torch.cuda.set_device(0)
    torch.cuda.reset_peak_memory_stats()
    vllm_config = support._make_vllm_config(model_root, 128)
    started = time.monotonic()
    shell = None
    layer = None
    try:
        with support._single_rank(vllm_config), set_current_vllm_config(vllm_config):
            with (
                set_default_torch_dtype(vllm_config.model_config.dtype),
                torch.device("cuda"),
            ):
                topk = torch.empty(
                    128,
                    support._positive_int(text.get("index_topk"), "index_topk"),
                    dtype=torch.int32,
                    device="cuda",
                )
                layer = DeepseekV32DecoderLayer(
                    vllm_config=vllm_config,
                    prefix=f"model.layers.{layer_id}",
                    topk_indices_buffer=topk,
                )
                shell = torch.nn.Module()
                shell.config = vllm_config.model_config.hf_config
                shell.num_redundant_experts = 0
                shell.model = torch.nn.Module()
                shell.model.layers = torch.nn.ModuleDict({str(layer_id): layer})
            expected_parameters = {name for name, _ in shell.named_parameters()}
            loaded = DeepseekV32Model.load_weights(
                shell,
                support._iter_layer_weights(model_root, by_shard, accounting),
            )
            missing = sorted(expected_parameters - loaded)
            if (
                missing
                or accounting["source_tensors_yielded"] != selection.tensor_count
            ):
                raise ExpertPackageOracleError("upstream layer source closure differs")
            process_weights_after_loading(
                shell, vllm_config.model_config, torch.device("cuda")
            )
            torch.cuda.synchronize()
            parameters = dict(shell.named_parameters())
            expected_views: list[dict[str, object]] = []
            expected_payload = bytearray()
            for role, suffix, dtype in _OPERANDS:
                name = f"model.layers.{layer_id}.{suffix}"
                try:
                    whole = parameters[name]
                except KeyError as exc:
                    raise ExpertPackageOracleError(
                        f"upstream final operand is missing: {name}"
                    ) from exc
                if whole.shape[0] != expert_count:
                    raise ExpertPackageOracleError(
                        f"upstream Expert axis differs for {name}"
                    )
                payload, shape, strides = _physical_tensor_bytes(whole[expert_id])
                expected_views.append(
                    {
                        "role": role,
                        "dtype": dtype,
                        "shape": shape,
                        "element_strides": strides,
                        "bytes": len(payload),
                        "sha256": _sha256(payload),
                    }
                )
                expected_payload.extend(payload)

            raw_views = block.get("tensors")
            if not isinstance(raw_views, list) or len(raw_views) != len(expected_views):
                raise ExpertPackageOracleError("Mirage operand count differs")
            for raw, expected in zip(raw_views, expected_views):
                if not isinstance(raw, dict):
                    raise ExpertPackageOracleError("Mirage operand must be an object")
                offset = raw.get("block_offset")
                length = raw.get("length")
                if (
                    raw.get("role") != expected["role"]
                    or raw.get("dtype") != expected["dtype"]
                    or raw.get("shape") != expected["shape"]
                    or raw.get("element_strides") != expected["element_strides"]
                    or length != expected["bytes"]
                    or not isinstance(offset, int)
                    or not isinstance(length, int)
                    or _sha256(pack[offset : offset + length]) != expected["sha256"]
                    or raw.get("sha256") != expected["sha256"]
                ):
                    raise ExpertPackageOracleError(
                        f"Mirage operand differs: {expected['role']}"
                    )
            useful = block.get("useful_bytes")
            stored = block.get("stored_bytes")
            if (
                not isinstance(useful, int)
                or not isinstance(stored, int)
                or bytes(expected_payload) != pack[:useful]
                or pack[useful:stored] != bytes(stored - useful)
                or _sha256(pack[:stored]) != block.get("sha256")
            ):
                raise ExpertPackageOracleError("Mirage complete Expert Block differs")
            observed_memory = max(
                torch.cuda.max_memory_reserved(),
                torch.cuda.max_memory_allocated(),
                support._rss_bytes(),
            )
            if observed_memory > memory_ceiling_bytes:
                raise ExpertPackageOracleError("oracle exceeded memory ceiling")
            return {
                "schema_version": 1,
                "kind": "glm-moe-dsa-expert-package-oracle",
                "status": "pass",
                "target": {
                    "model_id": model_id,
                    "revision": revision,
                    "source": f"hf://{model_id}@{revision}",
                    "config_sha256": expected_config_sha256,
                    "checkpoint_index_sha256": expected_index_sha256,
                    "source_layout_sha256": expected_layout_sha256,
                },
                "reference": {
                    "container_image": container_image,
                    "container_image_id": container_image_id,
                    "runner_sha256": _file_sha256(Path(__file__).resolve()),
                    "cuda_device": torch.cuda.get_device_name(0),
                    "cuda_capability": list(torch.cuda.get_device_capability(0)),
                    "torch_version": torch.__version__,
                },
                "expert": {
                    "layer_id": layer_id,
                    "expert_id": expert_id,
                    "source_tensors_yielded": accounting["source_tensors_yielded"],
                    "source_bytes_yielded": accounting["source_bytes_yielded"],
                    "operands": expected_views,
                    "useful_bytes": useful,
                    "stored_bytes": stored,
                    "block_sha256": block["sha256"],
                    "package_index_sha256": _file_sha256(package_index_path),
                    "package_pack_sha256": package["pack_sha256"],
                },
                "resources": {
                    "elapsed_seconds": round(time.monotonic() - started, 6),
                    "allocated_bytes": torch.cuda.memory_allocated(),
                    "reserved_bytes": torch.cuda.memory_reserved(),
                    "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                    "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
                    "rss_bytes": support._rss_bytes(),
                    "memory_ceiling_bytes": memory_ceiling_bytes,
                },
            }
    finally:
        shell = None
        layer = None
        gc.collect()
        torch.cuda.empty_cache()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--package", type=Path, required=True)
    parser.add_argument("--layer", type=int, required=True)
    parser.add_argument("--expert", type=int, required=True)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--expected-config-sha256", required=True)
    parser.add_argument("--expected-index-sha256", required=True)
    parser.add_argument("--expected-layout-sha256", required=True)
    parser.add_argument("--container-image", required=True)
    parser.add_argument("--container-image-id", required=True)
    parser.add_argument("--memory-ceiling-bytes", type=int, default=96 * 1024**3)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.layer < 0 or args.expert < 0 or args.memory_ceiling_bytes <= 0:
        parser.error("layer/Expert and memory ceiling are out of range")
    report = verify_expert_package(
        model_root=args.model,
        package_root=args.package,
        layer_id=args.layer,
        expert_id=args.expert,
        model_id=args.model_id,
        revision=args.revision,
        expected_config_sha256=args.expected_config_sha256,
        expected_index_sha256=args.expected_index_sha256,
        expected_layout_sha256=args.expected_layout_sha256,
        container_image=args.container_image,
        container_image_id=args.container_image_id,
        memory_ceiling_bytes=args.memory_ceiling_bytes,
    )
    _atomic_json(args.output, report)
    print(
        f"status={report['status']} block={report['expert']['block_sha256']} "
        f"output={args.output}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
