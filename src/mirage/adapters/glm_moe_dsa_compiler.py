"""Offline execution-package compiler for official ``glm_moe_dsa`` Experts."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from ..errors import MirageError
from ..execution_build import (
    CompiledExpertPayload,
    ExecutionBuildContract,
    SourceTensorReader,
    compile_execution_package,
)
from ..inspection import TensorRecord
from ..model import ExpertKey
from ..package import ExecutionPackageManifest, ExecutionTensorView
from ..physical import ExpertBlock, PhysicalManifest
from .glm_moe_dsa_fp8 import (
    combine_deepgemm_scales,
    requantize_fp8_block_weight,
)

_COMPILER_ID = "mirage-glm-moe-dsa-fp8-deepgemm-compiler-v1"
_PACKAGE_KIND = "mirage-expert-execution-package"
_KERNEL_ID = "glm_moe_dsa.fp8_routed_expert.v1"
_QUANTIZATION_ID = "glm-moe-dsa-fp8-block128-e8m0-v1"
_SOURCE_SUFFIXES = {
    "gate_weight": ".gate_proj.weight",
    "up_weight": ".up_proj.weight",
    "down_weight": ".down_proj.weight",
    "gate_scale": ".gate_proj.weight_scale_inv",
    "up_scale": ".up_proj.weight_scale_inv",
    "down_scale": ".down_proj.weight_scale_inv",
}


@dataclass(frozen=True)
class _GlmMoeDsaFp8Spec:
    hidden_size: int
    intermediate_size: int
    routed_experts: int
    block_n: int
    block_k: int

    @property
    def expert_weight_shape(self) -> tuple[int, int]:
        return self.intermediate_size, self.hidden_size

    @property
    def down_weight_shape(self) -> tuple[int, int]:
        return self.hidden_size, self.intermediate_size

    @property
    def expert_scale_shape(self) -> tuple[int, int]:
        return (
            self.intermediate_size // self.block_n,
            self.hidden_size // self.block_k,
        )

    @property
    def down_scale_shape(self) -> tuple[int, int]:
        return (
            self.hidden_size // self.block_n,
            self.intermediate_size // self.block_k,
        )


def _positive(value: object, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise MirageError(f"GLM MoE-DSA {label} must be a positive integer")
    return value


def _load_spec(source_root: Path) -> tuple[_GlmMoeDsaFp8Spec, str]:
    config_path = source_root.expanduser().resolve() / "config.json"
    try:
        payload = config_path.read_bytes()
        config = json.loads(payload)
    except FileNotFoundError as exc:
        raise MirageError(f"GLM MoE-DSA config is missing: {config_path}") from exc
    except json.JSONDecodeError as exc:
        raise MirageError(f"invalid GLM MoE-DSA config: {exc.msg}") from exc
    if not isinstance(config, dict):
        raise MirageError("GLM MoE-DSA config must be an object")
    architectures = config.get("architectures")
    if not (
        isinstance(architectures, list)
        and "GlmMoeDsaForCausalLM" in architectures
        and config.get("model_type") == "glm_moe_dsa"
    ):
        raise MirageError("checkpoint does not match the GLM MoE-DSA family")
    text = config.get("text_config", config)
    quantization = config.get("quantization_config")
    if not isinstance(text, dict) or not isinstance(quantization, dict):
        raise MirageError("GLM MoE-DSA FP8 Build requires text/quantization configs")
    if quantization.get("quant_method") != "fp8" or quantization.get("fmt") not in (
        None,
        "e4m3",
    ):
        raise MirageError("GLM MoE-DSA Build requires an E4M3 FP8 checkpoint")
    raw_block = quantization.get("weight_block_size")
    if raw_block != [128, 128]:
        raise MirageError("GLM MoE-DSA DeepGEMM v1 requires 128x128 source blocks")
    spec = _GlmMoeDsaFp8Spec(
        hidden_size=_positive(text.get("hidden_size"), "hidden_size"),
        intermediate_size=_positive(
            text.get("moe_intermediate_size"), "moe_intermediate_size"
        ),
        routed_experts=_positive(text.get("n_routed_experts"), "n_routed_experts"),
        block_n=128,
        block_k=128,
    )
    if (
        spec.hidden_size % spec.block_k
        or spec.hidden_size % spec.block_n
        or spec.intermediate_size % spec.block_k
        or spec.intermediate_size % spec.block_n
    ):
        raise MirageError("GLM MoE-DSA Expert dimensions do not divide into 128 blocks")
    return spec, hashlib.sha256(payload).hexdigest()


def _source_roles(
    block: ExpertBlock, spec: _GlmMoeDsaFp8Spec
) -> dict[str, TensorRecord]:
    roles: dict[str, TensorRecord] = {}
    for record in block.tensors:
        matches = [
            role
            for role, suffix in _SOURCE_SUFFIXES.items()
            if record.name.endswith(suffix)
        ]
        if len(matches) != 1 or matches[0] in roles:
            raise MirageError(
                f"Expert {block.expert} has an unknown/duplicate source tensor: "
                f"{record.name}"
            )
        roles[matches[0]] = record
    if set(roles) != set(_SOURCE_SUFFIXES):
        missing = sorted(set(_SOURCE_SUFFIXES) - set(roles))
        raise MirageError(f"Expert {block.expert} is missing source role: {missing[0]}")
    expected = {
        "gate_weight": ("F8_E4M3", spec.expert_weight_shape),
        "up_weight": ("F8_E4M3", spec.expert_weight_shape),
        "down_weight": ("F8_E4M3", spec.down_weight_shape),
        "gate_scale": ("F32", spec.expert_scale_shape),
        "up_scale": ("F32", spec.expert_scale_shape),
        "down_scale": ("F32", spec.down_scale_shape),
    }
    element_bytes = {"F8_E4M3": 1, "F32": 4}
    for role, (dtype, shape) in expected.items():
        record = roles[role]
        expected_bytes = element_bytes[dtype] * shape[0] * shape[1]
        if (
            record.dtype != dtype
            or record.shape != shape
            or record.storage_bytes != expected_bytes
        ):
            raise MirageError(
                f"Expert {block.expert} {role} differs from detected FP8 contract: "
                f"dtype={record.dtype} shape={record.shape} bytes={record.storage_bytes}"
            )
    return roles


class _GlmMoeDsaFp8BlockCompiler:
    def __init__(self, spec: _GlmMoeDsaFp8Spec) -> None:
        self._spec = spec

    def __call__(
        self, block: ExpertBlock, source: SourceTensorReader
    ) -> CompiledExpertPayload:
        roles = _source_roles(block, self._spec)
        loaded = {role: source.read(record) for role, record in roles.items()}
        gate = requantize_fp8_block_weight(
            loaded["gate_weight"].payload,
            self._spec.expert_weight_shape,
            loaded["gate_scale"].payload,
            self._spec.expert_scale_shape,
        )
        up = requantize_fp8_block_weight(
            loaded["up_weight"].payload,
            self._spec.expert_weight_shape,
            loaded["up_scale"].payload,
            self._spec.expert_scale_shape,
        )
        down = requantize_fp8_block_weight(
            loaded["down_weight"].payload,
            self._spec.down_weight_shape,
            loaded["down_scale"].payload,
            self._spec.down_scale_shape,
        )
        w13_scale, w13_scale_shape, w13_scale_strides = combine_deepgemm_scales(
            (gate, up)
        )
        w13_weight = gate.weight + up.weight
        relevant_w13_sources = tuple(
            loaded[role].identity
            for role in ("gate_weight", "gate_scale", "up_weight", "up_scale")
        )
        relevant_w2_sources = tuple(
            loaded[role].identity for role in ("down_weight", "down_scale")
        )
        operands = (
            (
                "w13_weight",
                w13_weight,
                "F8_E4M3",
                (2 * self._spec.intermediate_size, self._spec.hidden_size),
                (self._spec.hidden_size, 1),
                relevant_w13_sources,
            ),
            (
                "w13_weight_scale_inv",
                w13_scale,
                "I32",
                w13_scale_shape,
                w13_scale_strides,
                relevant_w13_sources,
            ),
            (
                "w2_weight",
                down.weight,
                "F8_E4M3",
                down.weight_shape,
                (down.weight_shape[1], 1),
                relevant_w2_sources,
            ),
            (
                "w2_weight_scale_inv",
                down.scale,
                "I32",
                down.scale_shape,
                down.scale_strides,
                relevant_w2_sources,
            ),
        )
        payload = bytearray()
        views: list[ExecutionTensorView] = []
        for role, operand, dtype, shape, strides, sources in operands:
            offset = len(payload)
            payload.extend(operand)
            views.append(
                ExecutionTensorView(
                    role=role,
                    block_offset=offset,
                    length=len(operand),
                    dtype=dtype,
                    shape=shape,
                    element_strides=strides,
                    sha256=hashlib.sha256(operand).hexdigest(),
                    sources=sources,
                )
            )
        return CompiledExpertPayload(payload=bytes(payload), tensors=tuple(views))


def compile_glm_moe_dsa_fp8_expert_package(
    manifest: PhysicalManifest,
    source_root: Path,
    output_dir: Path,
    *,
    owner: str,
    experts: tuple[ExpertKey, ...],
    target_sm: str,
    alignment: int = 4096,
    pack_gap_bytes: int = 0,
    checkpoint_blocks: int = 8,
) -> ExecutionPackageManifest:
    """Compile official source FP8 Experts to the frozen DeepGEMM layout."""
    spec, config_sha256 = _load_spec(source_root)
    if any(expert.expert_id >= spec.routed_experts for expert in experts):
        raise MirageError("GLM MoE-DSA Expert ID exceeds detected model topology")
    input_quantized_bytes = spec.hidden_size
    input_scale_bytes = (spec.hidden_size // spec.block_k) * 4
    activation_bytes = spec.intermediate_size * 4
    activation_quantized_bytes = spec.intermediate_size
    activation_scale_bytes = (spec.intermediate_size // spec.block_k) * 4
    workspace_bytes = (
        input_quantized_bytes
        + input_scale_bytes
        + activation_bytes
        + activation_quantized_bytes
        + activation_scale_bytes
    )
    workspace_bytes = (workspace_bytes + alignment - 1) // alignment * alignment
    contract = ExecutionBuildContract(
        compiler_id=_COMPILER_ID,
        package_kind=_PACKAGE_KIND,
        scope="routed-experts",
        config_sha256=config_sha256,
        target_sm=target_sm,
        kernel_id=_KERNEL_ID,
        kernel_plugin_abi=1,
        quantization_id=_QUANTIZATION_ID,
        quantization={
            "method": "fp8",
            "source_weight_format": "e4m3fn",
            "source_scale_dtype": "fp32",
            "source_weight_block_size": [spec.block_n, spec.block_k],
            "final_weight_format": "e4m3fn",
            "final_scale_format": "ue8m0",
            "final_scale_storage_dtype": "int32",
            "final_scale_values_per_word": 4,
            "final_scale_layout": "deepgemm-mn-major-packed-ue8m0-v1",
            "activation_scheme": "dynamic",
            "activation_group_size": 128,
        },
        workspace={
            "max_tokens": 1,
            "layout_id": "deepgemm-dynamic-fp8-group128-v1",
            "bytes_per_token": workspace_bytes,
            "input_quantized_bytes": input_quantized_bytes,
            "input_scale_bytes": input_scale_bytes,
            "expert_activation_bytes": activation_bytes,
            "activation_quantized_bytes": activation_quantized_bytes,
            "activation_scale_bytes": activation_scale_bytes,
        },
        alignment=alignment,
        pack_gap_bytes=pack_gap_bytes,
    )
    return compile_execution_package(
        manifest,
        source_root,
        output_dir,
        owner=owner,
        experts=experts,
        contract=contract,
        compile_block=_GlmMoeDsaFp8BlockCompiler(spec),
        checkpoint_blocks=checkpoint_blocks,
    )
