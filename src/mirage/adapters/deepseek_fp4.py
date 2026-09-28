"""Shared offline layout for DeepSeek V4-family packed FP4 routed Experts."""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass

from ..errors import MirageError
from ..execution_build import CompiledExpertPayload
from ..inspection import ModelInspection, TensorRecord
from ..model import ExpertKey
from ..package import ExecutionTensorView
from ..physical import ExpertBlock
from ..source_reader import SourceTensorReader


@dataclass(frozen=True)
class DeepseekFp4ExpertSource:
    role: str
    expert: ExpertKey
    tensor: TensorRecord


def collect_expert_grid(
    inspection: ModelInspection,
    hidden: int,
    intermediate: int,
    layers: int,
    experts: int,
) -> tuple[DeepseekFp4ExpertSource, ...]:
    """Validate the shared V4-family group-32 physical Expert grid."""
    records = {
        tensor.name: tensor for tensor in inspection.tensor_records
        if tensor.category == "routed_expert"
    }
    if len(records) != 6 * layers * experts:
        raise MirageError("DeepSeek FP4 routed Expert inventory is incomplete")
    sources: list[DeepseekFp4ExpertSource] = []
    expected_bytes: dict[ExpertKey, int] = {}
    for layer in range(layers):
        for expert in range(experts):
            key = ExpertKey(layer, expert)
            prefix = f"layers.{layer}.ffn.experts.{expert}"
            for projection, rows, columns in (
                ("w1", intermediate, hidden),
                ("w2", hidden, intermediate),
                ("w3", intermediate, hidden),
            ):
                for kind, dtype, shape in (
                    ("weight", "I8", (rows, columns // 2)),
                    ("scale", "F8_E8M0", (rows, columns // 32)),
                ):
                    name = f"{prefix}.{projection}.{kind}"
                    try:
                        tensor = records.pop(name)
                    except KeyError as exc:
                        raise MirageError(f"DeepSeek FP4 Expert tensor is missing: {name}") from exc
                    if (tensor.shape != shape or tensor.dtype != dtype or
                            tensor.expert != key or tensor.storage_bytes != math.prod(shape)):
                        raise MirageError(f"DeepSeek FP4 Expert tensor differs: {name}")
                    sources.append(DeepseekFp4ExpertSource(f"{projection}.{kind}", key, tensor))
                    expected_bytes[key] = expected_bytes.get(key, 0) + tensor.storage_bytes
    if records or inspection.expert_resident_bytes != expected_bytes:
        raise MirageError("DeepSeek FP4 Expert inventory differs from the source grid")
    category = inspection.category("routed_expert")
    if (category.tensor_count != len(sources) or
            category.storage_bytes != sum(expected_bytes.values())):
        raise MirageError("DeepSeek FP4 Expert category summary differs")
    return tuple(sources)


def expert_records(
    sources: tuple[DeepseekFp4ExpertSource, ...],
) -> dict[ExpertKey, dict[str, TensorRecord]]:
    result: dict[ExpertKey, dict[str, TensorRecord]] = {}
    for source in sources:
        roles = result.setdefault(source.expert, {})
        if source.role in roles:
            raise MirageError("DeepSeek FP4 contract repeats an Expert role")
        roles[source.role] = source.tensor
    return result


def compile_expert_block(
    block: ExpertBlock,
    source: SourceTensorReader,
    records: dict[ExpertKey, dict[str, TensorRecord]],
    hidden: int,
    intermediate: int,
) -> CompiledExpertPayload:
    if not isinstance(block, ExpertBlock) or not isinstance(block.expert, ExpertKey):
        raise MirageError("DeepSeek FP4 finalizer requires an Expert Block")
    expected = records.get(block.expert)
    roles = tuple(f"w{projection}.{kind}" for projection in (1, 2, 3)
                  for kind in ("weight", "scale"))
    if expected is None or set(expected) != set(roles):
        raise MirageError("DeepSeek FP4 Expert source roles are incomplete")
    actual = {tensor.name: tensor for tensor in block.tensors}
    if (len(actual) != 6 or set(actual) != {tensor.name for tensor in expected.values()} or
            block.resident_bytes != sum(tensor.storage_bytes for tensor in expected.values())):
        raise MirageError("DeepSeek FP4 Expert Block differs from its source contract")

    payload = bytearray()
    views = []
    for role in roles:
        tensor = expected[role]
        given = actual.get(tensor.name)
        if given != tensor or given.expert != block.expert:
            raise MirageError("DeepSeek FP4 Expert descriptor changed after admission")
        loaded = source.read(given)
        offset = len(payload)
        payload.extend(loaded.payload)
        projection, kind = role.split(".")
        rows, columns = ((hidden, intermediate) if projection == "w2"
                         else (intermediate, hidden))
        if kind == "weight":
            dtype, shape, strides = "NVFP4_PACKED", (rows, columns), (columns, 1)
            view_role = f"{projection}_weight_fp4"
        else:
            dtype, shape = "U8", (rows, columns // 32)
            strides = (shape[1], 1)
            view_role = f"{projection}_scale_e8m0"
        views.append(ExecutionTensorView(
            role=view_role, block_offset=offset, length=len(loaded.payload),
            dtype=dtype, shape=shape, element_strides=strides,
            sha256=hashlib.sha256(loaded.payload).hexdigest(),
            sources=(loaded.identity,),
        ))
    return CompiledExpertPayload(bytes(payload), tuple(views))
