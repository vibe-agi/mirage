"""Offline Qwen3 Expert finalization through the existing generic Build seam."""

from __future__ import annotations

import hashlib

from ..errors import MirageError
from ..execution_build import CompiledExpertPayload
from ..inspection import TensorRecord
from ..model import ExpertKey
from ..package import ExecutionTensorView
from ..physical import ExpertBlock
from ..source_reader import SourceTensorReader
from .glm_moe_dsa_fp8 import combine_deepgemm_scales, requantize_fp8_block_weight
from .qwen3_moe_fp8_contract import Qwen3MoeFp8Contract


class Qwen3MoeFp8BlockCompiler:
    """Emit W13/scales/W2/scales, without publishing or selecting a kernel.

    source_contract must come from inspect_qwen3_moe_fp8. The Build caller owns
    the source snapshot/manifest binding and the separately qualified execution
    kernel/workspace contract. This finalizer does not establish native support.

    Unlike source-family inspection, the selected finalizer cannot consume
    partial 128x128 source blocks. It rejects those dimensions before any reads;
    it never pads the Target or defers finalization to online execution.
    """

    def __init__(self, source_contract: Qwen3MoeFp8Contract) -> None:
        if not isinstance(source_contract, Qwen3MoeFp8Contract):
            raise MirageError("Qwen3 MoE finalizer requires its detected source contract")
        if any(type(value) is not int or value <= 0 or value % 128 for value in (
            source_contract.hidden_size, source_contract.moe_intermediate_size,
        )):
            raise MirageError("Qwen3 MoE finalizer does not support partial 128x128 source blocks")
        self._contract = source_contract
        self._experts = {}
        for source in source_contract.source_tensors:
            if source.expert_id is not None:
                key = ExpertKey(source.layer_id, source.expert_id)
                if (type(source.layer_id) is not int or type(source.expert_id) is not int or
                        source.tensor.expert != key):
                    raise MirageError(f"Qwen3 MoE source tag differs from tensor Expert identity: {source.tensor.name}")
                roles = self._experts.setdefault(key, {})
                if source.role in roles:
                    raise MirageError(f"Qwen3 MoE detected source contract repeats Expert role: {key} {source.role}")
                roles[source.role] = source.tensor

    def __call__(
        self, block: ExpertBlock, source: SourceTensorReader
    ) -> CompiledExpertPayload:
        if (not isinstance(block, ExpertBlock) or not isinstance(block.expert, ExpertKey) or
                type(block.expert.layer_id) is not int or type(block.expert.expert_id) is not int):
            raise MirageError("Qwen3 MoE block requires an integer Expert Key")
        records = self._experts.get(block.expert)
        if records is None:
            raise MirageError(f"Qwen3 MoE Expert is absent from the detected source contract: {block.expert}")
        roles = {f"expert.{projection}.{kind}" for projection in ("gate", "up", "down")
                 for kind in ("weight", "scale")}
        if set(records) != roles:
            raise MirageError("Qwen3 MoE detected Expert contract requires six source roles")
        if len(block.tensors) != 6 or any(not isinstance(record, TensorRecord) for record in block.tensors):
            raise MirageError("Qwen3 MoE Expert requires exactly six detected source tensors")
        actual = {record.name: record for record in block.tensors}
        if len(actual) != 6 or set(actual) != {record.name for record in records.values()}:
            raise MirageError("Qwen3 MoE Expert source tensor names are missing, duplicated, or foreign")
        hidden, intermediate = self._contract.hidden_size, self._contract.moe_intermediate_size
        for role, expected in records.items():
            given = actual[expected.name]
            if (given != expected or type(given.offset) is not int or type(given.storage_bytes) is not int or
                    type(given.shape) is not tuple or any(type(axis) is not int for axis in given.shape) or
                    not isinstance(given.expert, ExpertKey) or given.expert != block.expert or
                    type(given.expert.layer_id) is not int or
                    type(given.expert.expert_id) is not int):
                raise MirageError(f"Qwen3 MoE source tensor differs from its detected descriptor: {expected.name}")
            shape = (hidden, intermediate) if role.startswith("expert.down.") else (intermediate, hidden)
            scale = role.endswith(".scale")
            shape = tuple(axis // 128 for axis in shape) if scale else shape
            if (expected.shape != shape or expected.dtype != ("F32" if scale else "F8_E4M3") or
                    expected.storage_bytes != shape[0] * shape[1] * (4 if scale else 1)):
                raise MirageError(f"Qwen3 MoE detected source shape/dtype differs from finalizer contract: {expected.name}")
        if (type(block.resident_bytes) is not int or
                block.resident_bytes != sum(record.storage_bytes for record in records.values())):
            raise MirageError("Qwen3 MoE source Expert byte total differs from its detected tensors")
        loaded = {role: source.read(record) for role, record in records.items()}
        finalized = {}
        for projection in ("gate", "up", "down"):
            weight, scale = f"expert.{projection}.weight", f"expert.{projection}.scale"
            finalized[projection] = requantize_fp8_block_weight(
                loaded[weight].payload, records[weight].shape,
                loaded[scale].payload, records[scale].shape,
            )
        gate, up, down = (finalized[projection] for projection in ("gate", "up", "down"))
        w13_scale, w13_scale_shape, w13_scale_strides = combine_deepgemm_scales((gate, up))
        w13_sources = tuple(loaded[role].identity for role in (
            "expert.gate.weight", "expert.gate.scale", "expert.up.weight", "expert.up.scale",
        ))
        w2_sources = tuple(loaded[role].identity for role in ("expert.down.weight", "expert.down.scale"))
        operands = (
            ("w13_weight", gate.weight + up.weight, "F8_E4M3", (2 * intermediate, hidden),
             (hidden, 1), w13_sources),
            ("w13_weight_scale_inv", w13_scale, "I32", w13_scale_shape,
             w13_scale_strides, w13_sources),
            ("w2_weight", down.weight, "F8_E4M3", down.weight_shape,
             (intermediate, 1), w2_sources),
            ("w2_weight_scale_inv", down.scale, "I32", down.scale_shape,
             down.scale_strides, w2_sources),
        )
        payload = bytearray()
        views = []
        for role, operand, dtype, shape, strides, sources in operands:
            offset = len(payload)
            payload.extend(operand)
            views.append(ExecutionTensorView(
                role=role, block_offset=offset, length=len(operand), dtype=dtype,
                shape=shape, element_strides=strides,
                sha256=hashlib.sha256(operand).hexdigest(), sources=sources,
            ))
        return CompiledExpertPayload(payload=bytes(payload), tensors=tuple(views))
