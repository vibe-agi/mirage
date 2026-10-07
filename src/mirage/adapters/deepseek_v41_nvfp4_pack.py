"""Offline compiler for the native DeepSeek V4.1 NVFP4 expert blocks.

The NVIDIA checkpoint stores scales logically in row-major order while the
CUTLASS kernel consumes a 128-row/64-column swizzle.  This module is the sole
place where that physical permutation is performed; runtime launches never
repack or allocate.
"""
from __future__ import annotations

import hashlib
import json
import math
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..errors import MirageError
from ..execution_build import CompiledExpertPayload
from ..model import ExpertKey
from ..package import ExecutionTensorView
from ..physical import ExpertBlock
from ..source_reader import SourceTensorReader
from .deepseek_v41_nvfp4 import DeepseekV41Nvfp4ExpertContract

KERNEL_ID = "deepseek_v41.nvfp4_routed_expert.v1"
QUANTIZATION_ID = "nvfp4-e2m1-e4m3-group16-w4a4-v1"
CODE_ARCH = "sm_121a"
HARDWARE_SM = "sm_121"
MIN_SLOT_BYTES = 19_906_584


def _canonical(value: object) -> bytes:
    try:
        return json.dumps(value, sort_keys=True, separators=(",", ":"),
                          allow_nan=False).encode()
    except (TypeError, ValueError) as exc:
        raise MirageError("NVFP4 kernel layout is not finite JSON") from exc


@dataclass(frozen=True)
class Nvfp4KernelLayout:
    schema_version: int
    code_arch: str
    hardware_compute_capability: str
    layout_id: str
    cutlass_revision: str
    scale_offset: str
    scale_padding_rows: int
    scale_padding_groups: int
    mma_tile: tuple[int, int, int]
    m_padding: int
    workspace_alignment: int
    small_rows_max: int
    weight_repack_on_launch: bool
    allocation_on_launch: bool
    layout_sha256: str
    raw: dict[str, object]

    @property
    def source_layout_sha256(self) -> str:
        return self.layout_sha256

    @property
    def alignment(self) -> int:
        return int(self.raw.get("alignment", 4096))

    @property
    def slot_bytes(self) -> int:
        return int(self.raw.get("slot_bytes", MIN_SLOT_BYTES))

    @property
    def scratch_bytes(self) -> int:
        return int(self.raw.get("scratch_bytes", 52_480))

    @property
    def views(self) -> dict[str, dict[str, object]]:
        return dict(self.raw.get("views", {}))

    def scale_bytes(self, rows: int, columns: int) -> int:
        if rows <= 0 or columns <= 0:
            raise MirageError("NVFP4 scale rows do not satisfy physical padding")
        if columns % 16:
            raise MirageError("NVFP4 scale columns must use group16")
        padded_rows = (rows + self.scale_padding_rows - 1) // self.scale_padding_rows * self.scale_padding_rows
        padded_columns = (columns + 63) // 64 * 64
        return padded_rows * padded_columns // 16


def load_nvfp4_kernel_layout(path: Path) -> Nvfp4KernelLayout:
    try:
        value = json.loads(path.expanduser().read_bytes())
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise MirageError(f"cannot read NVFP4 kernel layout: {path}") from exc
    if not isinstance(value, dict):
        raise MirageError("NVFP4 kernel layout must be an object")
    required = {
        "schema_version", "code_arch", "hardware_compute_capability", "layout_id",
        "cutlass_revision", "scale_offset", "scale_padding_rows", "scale_padding_groups",
        "mma_tile", "m_padding", "workspace_alignment", "small_rows_max",
        "weight_repack_on_launch", "allocation_on_launch",
    }
    if not required <= set(value) or "layout_sha256" not in value:
        raise MirageError("NVFP4 kernel layout fields are incomplete")
    if "views" in value and not isinstance(value["views"], dict):
        raise MirageError("NVFP4 kernel layout views are malformed")
    for key in ("alignment", "slot_bytes", "scratch_bytes"):
        if key in value and (isinstance(value[key], bool) or not isinstance(value[key], int) or value[key] <= 0):
            raise MirageError(f"NVFP4 kernel layout {key} is malformed")
    checks = {
        "schema_version": 1, "code_arch": CODE_ARCH,
        "hardware_compute_capability": "12.1", "layout_id": "mirage.nvfp4.cutlass.sm121.v1",
        "cutlass_revision": "0b55a2f691d69981583568fd9eb69687b1f0de8a",
        "scale_offset": "(row/128)*(K/64)*512+(group/4)*512+(row%32)*16+((row%128)/32)*4+group%4",
        "scale_padding_rows": 128, "scale_padding_groups": 4,
        "mma_tile": [128, 128, 128], "m_padding": 128,
        "workspace_alignment": 256, "small_rows_max": 16,
        "weight_repack_on_launch": False, "allocation_on_launch": False,
    }
    for key, expected in checks.items():
        if value.get(key) != expected:
            raise MirageError(f"NVFP4 kernel layout {key} is unsupported")
    if not isinstance(value["layout_sha256"], str):
        raise MirageError("NVFP4 layout hash is malformed")
    digest_value = dict(value)
    supplied = digest_value.pop("layout_sha256", None)
    digest = hashlib.sha256(_canonical(digest_value)).hexdigest()
    if supplied is not None and supplied != digest:
        raise MirageError("NVFP4 kernel layout hash differs")
    return Nvfp4KernelLayout(
        1, CODE_ARCH, "12.1", checks["layout_id"], checks["cutlass_revision"],
        checks["scale_offset"], 128, 4, (128, 128, 128), 128, 256, 16,
        False, False, digest, dict(value),
    )


def _scale_permutation(logical: bytes, rows: int, columns: int,
                       layout: Nvfp4KernelLayout) -> bytes:
    groups = columns // 16
    expected = rows * groups
    if len(logical) != expected:
        raise MirageError("NVFP4 scale source length differs")
    physical = bytearray(layout.scale_bytes(rows, columns))
    for row in range(rows):
        for group in range(groups):
            offset = ((row // 128) * ((columns + 63) // 64) * 512 +
                      (group // 4) * 512 + (row % 32) * 16 +
                      ((row % 128) // 32) * 4 + group % 4)
            physical[offset] = logical[row * groups + group]
    return bytes(physical)


def _scalar(payload: bytes, name: str) -> bytes:
    if len(payload) != 4:
        raise MirageError(f"NVFP4 scalar has invalid length: {name}")
    value = struct.unpack("<f", payload)[0]
    if not math.isfinite(value) or value <= 0:
        raise MirageError(f"NVFP4 scalar must be finite and positive: {name}")
    return payload


class DeepseekV41Nvfp4ExpertBlockCompiler:
    def __init__(self, contract: DeepseekV41Nvfp4ExpertContract,
                 layout: Nvfp4KernelLayout) -> None:
        if not isinstance(contract, DeepseekV41Nvfp4ExpertContract):
            raise MirageError("NVFP4 compiler requires its validated contract")
        if not isinstance(layout, Nvfp4KernelLayout) or layout.code_arch != CODE_ARCH:
            raise MirageError("NVFP4 compiler requires the validated sm_121a layout")
        self.contract, self.layout = contract, layout
        self._records = {}
        for item in contract.source_tensors:
            self._records.setdefault(item.expert, {})[item.role] = item.tensor

    def __call__(self, block: ExpertBlock, source: SourceTensorReader) -> CompiledExpertPayload:
        if not isinstance(block, ExpertBlock) or not isinstance(block.expert, ExpertKey):
            raise MirageError("NVFP4 compiler requires an Expert Block")
        records = self._records.get(block.expert)
        roles = tuple(f"{projection}.{kind}" for projection in ("w1", "w2", "w3")
                      for kind in ("weight", "weight_scale", "weight_scale_2", "input_scale"))
        if records is None or set(records) != set(roles):
            raise MirageError("NVFP4 Expert source roles are incomplete")
        actual = {item.name: item for item in block.tensors}
        if set(actual) != {item.name for item in records.values()} or block.resident_bytes != sum(item.storage_bytes for item in records.values()):
            raise MirageError("NVFP4 Expert Block differs from its source contract")
        payload = bytearray()
        views: list[ExecutionTensorView] = []
        for role in roles:
            tensor = records[role]
            if actual.get(tensor.name) != tensor or tensor.expert != block.expert:
                raise MirageError("NVFP4 Expert descriptor changed after admission")
            loaded = source.read(tensor)
            projection, kind = role.split(".")
            rows, columns = ((self.contract.hidden_size, self.contract.intermediate_size)
                             if projection == "w2" else
                             (self.contract.intermediate_size, self.contract.hidden_size))
            raw = loaded.payload
            if kind == "weight":
                expected = rows * columns // 2
                dtype, shape, strides, view_role = "NVFP4_PACKED", (rows, columns), (columns, 1), f"{projection}_weight_fp4"
            elif kind == "weight_scale":
                expected = rows * columns // 16
                raw = _scale_permutation(raw, rows, columns, self.layout)
                dtype, shape, strides, view_role = "U8", (rows, columns // 16), (columns // 16, 1), f"{projection}_scale_e4m3"
            else:
                expected = 4
                raw = _scalar(raw, tensor.name)
                dtype, shape, strides, view_role = "F32", (1,), (1,), f"{projection}_{kind}"
            if len(raw) != expected:
                raise MirageError(f"NVFP4 operand size differs: {tensor.name}")
            offset = len(payload); payload.extend(raw)
            views.append(ExecutionTensorView(view_role, offset, len(raw), dtype, shape,
                strides, hashlib.sha256(raw).hexdigest(), (loaded.identity,)))
        return CompiledExpertPayload(bytes(payload), tuple(views))
