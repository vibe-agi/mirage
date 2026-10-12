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
from . import deepseek_v41_nvfp4_colsplit as colsplit
from .deepseek_v41_nvfp4 import DeepseekV41Nvfp4ExpertContract

KERNEL_ID = "deepseek_v41.nvfp4_routed_expert.v1"
QUANTIZATION_ID = "nvfp4-e2m1-e4m3-group16-w4a4-v1"
CODE_ARCH = "sm_121a"
HARDWARE_SM = "sm_121"
LAYOUT_ID = "mirage.nvfp4.cutlass.sm121.v1"
COMPILER_ID = "mirage.deepseek_v41.nvfp4.v1"
# The TP2 column-split variant (deepseek_v41_nvfp4_colsplit): the same layout
# with N halved, derived from the full layout by derive_colsplit_kernel_layout.
COLSPLIT_COMPILER_ID = "mirage.deepseek_v41.nvfp4.colsplit2.v1"
COLSPLIT_TRANSFORM = "tp2-colsplit2-v1"
MIN_SLOT_BYTES = 19_906_584
# Task 2's integrated probe reports the maximum projection workspace for a
# full routed expert.  52,480 B is the legacy MXFP4 scratch value and cannot
# describe this native NVFP4 kernel.  The column-split kernel keeps the same
# per-token workspace (nvfp4_plugin.cpp kWorkspaceBytes).
MIN_PROJECTION_WORKSPACE_BYTES = 11_149_568
# Expert blocks one rank holds per layer: the stream-ring and minimum-cache
# floor (one whole layer).  EP2 owns 192 whole experts; colsplit2 holds the
# column half of all 384.
EP2_LAYER_BLOCKS = 192
COLSPLIT_LAYER_BLOCKS = colsplit.EXPERTS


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
        return int(self.raw["alignment"])

    @property
    def slot_bytes(self) -> int:
        return int(self.raw["slot_bytes"])

    @property
    def scratch_bytes(self) -> int:
        return int(self.raw["scratch_bytes"])

    @property
    def views(self) -> dict[str, dict[str, dict[str, object]]]:
        return {
            projection: {name: dict(view) for name, view in views.items()}
            for projection, views in self.raw["views"].items()
        }

    @property
    def column_split(self) -> bool:
        """True for the TP2 column-split (colsplit2) half-block layout."""
        return self.layout_id == colsplit.LAYOUT_ID

    @property
    def kernel_id(self) -> str:
        return colsplit.KERNEL_ID if self.column_split else KERNEL_ID

    @property
    def compiler_id(self) -> str:
        return COLSPLIT_COMPILER_ID if self.column_split else COMPILER_ID

    @property
    def projection_span(self) -> int:
        return colsplit.PROJECTION_SPAN if self.column_split else colsplit.FULL_PROJECTION_SPAN

    @property
    def layer_blocks(self) -> int:
        """Expert blocks of one layer on one rank (the stream ring and the
        minimum cache: a layer is pinned whole)."""
        return COLSPLIT_LAYER_BLOCKS if self.column_split else EP2_LAYER_BLOCKS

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
    if value.get("layout_hash_version") != 2:
        raise MirageError("NVFP4 kernel layout must use normalized hash version 2")
    if "views" not in value or not isinstance(value["views"], dict):
        raise MirageError("NVFP4 kernel layout views are malformed")
    for key in ("alignment", "slot_bytes", "scratch_bytes"):
        if (isinstance(value.get(key), bool) or not isinstance(value.get(key), int)
                or value[key] <= 0):
            raise MirageError(f"NVFP4 kernel layout {key} is malformed")
    if value["alignment"] & (value["alignment"] - 1):
        raise MirageError("NVFP4 kernel layout alignment is not a power of two")
    layout_id = value.get("layout_id")
    if layout_id not in (LAYOUT_ID, colsplit.LAYOUT_ID):
        raise MirageError("NVFP4 kernel layout layout_id is unsupported")
    split = layout_id == colsplit.LAYOUT_ID
    if split:
        _check_column_split(value)
        if value["slot_bytes"] != colsplit.SLOT_BYTES:
            raise MirageError("NVFP4 column-split layout slot differs from the colsplit2 contract")
    elif "column_split" in value:
        raise MirageError("NVFP4 full layout cannot declare a column split")
    if value["slot_bytes"] < (colsplit.PAYLOAD_BYTES if split else MIN_SLOT_BYTES):
        raise MirageError("NVFP4 kernel layout slot is below the expert payload floor")
    if value["slot_bytes"] % value["alignment"]:
        raise MirageError("NVFP4 kernel layout slot is not aligned")
    if value["scratch_bytes"] != MIN_PROJECTION_WORKSPACE_BYTES:
        raise MirageError(
            "NVFP4 kernel layout scratch must equal the measured projection workspace"
        )
    expected_view_names = {"weight", "block_scale", "weight_scale_2", "input_scale"}
    expected_projections = {"w1", "w2", "w3"}
    if set(value["views"]) != expected_projections:
        raise MirageError("NVFP4 kernel layout projections differ from the native contract")
    dtype_bytes = {"NVFP4_PACKED": 1, "U8": 1, "F32": 4, "BF16": 2}
    normalized_views: dict[str, dict[str, dict[str, object]]] = {}
    projection_spans: set[int] = set()
    for projection in ("w1", "w2", "w3"):
        raw_projection = value["views"][projection]
        if not isinstance(raw_projection, dict) or set(raw_projection) != expected_view_names:
            raise MirageError(f"NVFP4 kernel layout {projection} views differ from the native contract")
        rows, columns = ((5120, 2304) if projection == "w2" else (2304, 5120))
        if split:
            # One rank's output-row half; K (the column extent) is unchanged.
            rows //= colsplit.RANKS
        expected_shapes = {
            # W1/W3 retain the logical K extent in their descriptor.  W2 is
            # the native transposed packed operand and exposes K/2 columns.
            "weight": [rows, columns // 2 if projection == "w2" else columns],
            "block_scale": [rows, columns // 16],
            "weight_scale_2": [1], "input_scale": [1],
        }
        projection_views: dict[str, dict[str, object]] = {}
        cursor = 0
        for name in ("weight", "block_scale", "weight_scale_2", "input_scale"):
            raw_view = raw_projection[name]
            if not isinstance(raw_view, dict):
                raise MirageError(f"NVFP4 kernel layout view {projection}.{name} is malformed")
            shape = raw_view.get("shape")
            strides = raw_view.get("strides", raw_view.get("element_strides"))
            if (not isinstance(shape, list) or shape != expected_shapes[name] or
                    any(isinstance(x, bool) or not isinstance(x, int) or x <= 0 for x in shape) or
                    not isinstance(strides, list) or len(strides) != len(shape) or
                    any(isinstance(x, bool) or not isinstance(x, int) or x <= 0 for x in strides)):
                raise MirageError(f"NVFP4 kernel layout view {projection}.{name} shape/strides are malformed")
            expected_strides = [math.prod(shape[index + 1:]) for index in range(len(shape))]
            if list(strides) != expected_strides:
                raise MirageError(f"NVFP4 kernel layout view {projection}.{name} is not contiguous")
            dtype = raw_view.get("dtype")
            expected_dtype = {"weight": "NVFP4_PACKED", "block_scale": "U8",
                              "weight_scale_2": "F32", "input_scale": "F32"}[name]
            if dtype != expected_dtype:
                raise MirageError(f"NVFP4 kernel layout view {projection}.{name} dtype is malformed")
            computed = (rows * columns // 2 if name == "weight"
                        else math.prod(shape) * dtype_bytes[dtype])
            bytes_value = raw_view.get("bytes")
            if (isinstance(bytes_value, bool) or not isinstance(bytes_value, int) or
                    bytes_value <= 0 or bytes_value != computed):
                raise MirageError(f"NVFP4 kernel layout view {projection}.{name} bytes differ from shape")
            offset = raw_view.get("offset", raw_view.get("byte_offset"))
            if isinstance(offset, bool) or not isinstance(offset, int) or offset != cursor:
                raise MirageError(f"NVFP4 kernel layout view {projection}.{name} has a gap or malformed offset")
            projection_views[name] = {"offset": offset, "shape": list(shape),
                                      "strides": list(strides), "dtype": dtype,
                                      "bytes": bytes_value}
            cursor = offset + bytes_value
        projection_spans.add(cursor)
        ranges = sorted((int(item["offset"]), int(item["offset"]) + int(item["bytes"]))
                        for item in projection_views.values())
        if ranges[0][0] != 0 or any(left[1] != right[0] for left, right in zip(ranges, ranges[1:])):
            raise MirageError(f"NVFP4 {projection} view ranges overlap or have gaps")
        if ranges[-1][1] > value["slot_bytes"]:
            raise MirageError(f"NVFP4 {projection} views exceed the arena slot")
        normalized_views[projection] = projection_views
    expected_span = colsplit.PROJECTION_SPAN if split else colsplit.FULL_PROJECTION_SPAN
    if projection_spans != {expected_span}:
        raise MirageError("NVFP4 projection view spans differ from the native contract")
    if expected_span * 3 > value["slot_bytes"]:
        raise MirageError("NVFP4 projection views exceed the expert slot")
    value = dict(value)
    value["views"] = normalized_views
    checks = {
        "schema_version": 1, "code_arch": CODE_ARCH,
        "hardware_compute_capability": "12.1", "layout_id": layout_id,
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
    # Version 2 authenticates the exact normalized representation consumed by
    # the compiler, including every projection-specific view fact.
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


def _column_split_facts(base_layout_sha256: str) -> dict[str, object]:
    return {"transform": COLSPLIT_TRANSFORM, "ranks": colsplit.RANKS,
            "base_layout_id": LAYOUT_ID, "base_layout_sha256": base_layout_sha256,
            "split_expert": colsplit.SPLIT_EXPERT,
            "row_halves": {"w1": [colsplit.UP_ROWS, colsplit.INTERMEDIATE],
                           "w2": [colsplit.DOWN_ROWS, colsplit.HIDDEN],
                           "w3": [colsplit.UP_ROWS, colsplit.INTERMEDIATE]}}


def _check_column_split(value: dict[str, object]) -> None:
    facts = value.get("column_split")
    base = facts.get("base_layout_sha256") if isinstance(facts, dict) else None
    if (not isinstance(base, str) or len(base) != 64 or
            any(character not in "0123456789abcdef" for character in base) or
            facts != _column_split_facts(base)):
        raise MirageError("NVFP4 column-split layout facts differ from the colsplit2 contract")


def derive_colsplit_kernel_layout(full: Nvfp4KernelLayout) -> dict[str, object]:
    """The colsplit2 layout document derived from an admitted full layout.

    Every fact is the full layout's except N: each projection keeps its
    weight/scale/scalar views in the same order and conventions over one
    rank's output-row half (whole 128-row scale tiles), the slot is the
    half-block slot, and ``column_split`` binds the base layout identity.
    The result re-admits through load_nvfp4_kernel_layout.
    """
    if not isinstance(full, Nvfp4KernelLayout) or full.column_split:
        raise MirageError("colsplit2 layout derivation requires an admitted full NVFP4 layout")
    value = json.loads(json.dumps(full.raw))
    value.pop("layout_sha256", None)
    views: dict[str, dict[str, dict[str, object]]] = {}
    for index, projection in enumerate(colsplit.PROJECTIONS):
        rows, k = colsplit.projection_rows(index), colsplit.projection_k(index)
        weight_shape = [rows, k // 2 if projection == "w2" else k]
        scale_shape = [rows, k // 16]
        views[projection] = {
            "weight": {"offset": 0, "shape": weight_shape, "strides": [weight_shape[1], 1],
                       "dtype": "NVFP4_PACKED", "bytes": colsplit.WEIGHT_BYTES},
            "block_scale": {"offset": colsplit.SCALE_OFFSET, "shape": scale_shape,
                            "strides": [scale_shape[1], 1], "dtype": "U8",
                            "bytes": colsplit.SCALE_BYTES},
            "weight_scale_2": {"offset": colsplit.WEIGHT_SCALE_2_OFFSET, "shape": [1],
                               "strides": [1], "dtype": "F32", "bytes": 4},
            "input_scale": {"offset": colsplit.INPUT_SCALE_OFFSET, "shape": [1],
                            "strides": [1], "dtype": "F32", "bytes": 4},
        }
    value.update(layout_id=colsplit.LAYOUT_ID, slot_bytes=colsplit.SLOT_BYTES, views=views,
                 column_split=_column_split_facts(full.layout_sha256))
    value["layout_sha256"] = hashlib.sha256(_canonical(value)).hexdigest()
    return value


def colsplit_kernel_layout_bytes(full: Nvfp4KernelLayout) -> bytes:
    """Deterministic file bytes of the derived colsplit2 layout."""
    return (json.dumps(derive_colsplit_kernel_layout(full), sort_keys=True,
                       separators=(",", ":"), allow_nan=False) + "\n").encode()


def nvfp4_build_identity(layout: Nvfp4KernelLayout) -> dict[str, object]:
    """The producer build identity (package-identity.json build_identity_sha256
    is its canonical SHA-256) of a package in ``layout``."""
    return {"compiler_id": layout.compiler_id, "package_schema_version": 1,
            "target_sm": HARDWARE_SM, "kernel_id": layout.kernel_id,
            "quantization_id": QUANTIZATION_ID, "kernel_layout_sha256": layout.layout_sha256,
            "scratch_bytes": layout.scratch_bytes, "alignment": layout.alignment}


def _scale_permutation(logical: bytes, rows: int, columns: int,
                       layout: Nvfp4KernelLayout) -> bytes:
    groups = columns // 16
    expected = rows * groups
    if len(logical) != expected:
        raise MirageError("NVFP4 scale source length differs")
    physical_bytes = layout.scale_bytes(rows, columns)
    try:
        import numpy as np
    except ImportError as exc:
        raise MirageError(
            "NVFP4 Build scale packing requires NumPy; install mirage-runtime[build]"
        ) from exc
    padded_groups = ((columns + 63) // 64) * 4
    padded = np.zeros(physical_bytes, dtype=np.uint8).reshape(-1, padded_groups)
    padded[:rows, :groups] = np.frombuffer(logical, dtype=np.uint8).reshape(rows, groups)
    # Logical axes: row/128, (row%128)/32, row%32, group/4, group%4.
    # The kernel byte order is row/128, group/4, row%32, (row%128)/32,
    # group%4, whose inner strides are respectively 512, 16, 4, and 1.
    tiles = padded.reshape(-1, 4, 32, padded_groups // 4, 4)
    return np.ascontiguousarray(tiles.transpose(0, 3, 2, 1, 4)).tobytes(order="C")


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
        # The view facts are part of the native producer contract.  Keep the
        # checks here so an otherwise valid source cannot silently select a
        # different byte representation than the probed kernel consumes.
        for projection in ("w1", "w2", "w3"):
            for name, expected_dtype in (("weight", "NVFP4_PACKED"),
                                         ("block_scale", "U8"),
                                         ("weight_scale_2", "F32"),
                                         ("input_scale", "F32")):
                view = layout.views[projection][name]
                if view["dtype"] != expected_dtype or int(view["offset"]) < 0:
                    raise MirageError(f"NVFP4 layout view {projection}.{name} is incompatible")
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
        # The layout is a four-view template for each of w1/w2/w3.  Its
        # offsets are physical offsets inside one projection; the complete
        # expert slot repeats the template three times.  A malformed template
        # cannot be repaired by choosing sequential offsets here.
        templates = self.layout.views
        spans = {
            projection: max(int(item["offset"]) + int(item["bytes"])
                            for item in template.values())
            for projection, template in templates.items()
        }
        if set(spans.values()) != {6_635_528} or spans["w1"] * 3 > self.layout.slot_bytes:
            raise MirageError("NVFP4 layout projection views exceed the expert slot")
        projection_span = spans["w1"]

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
                view_name = "weight"
                dtype, view_role = "NVFP4_PACKED", f"{projection}_weight_fp4"
            elif kind == "weight_scale":
                expected = rows * columns // 16
                raw = _scale_permutation(raw, rows, columns, self.layout)
                view_name = "block_scale"
                dtype, view_role = "U8", f"{projection}_scale_e4m3"
            else:
                expected = 4
                raw = _scalar(raw, tensor.name)
                view_name = "weight_scale_2" if kind == "weight_scale_2" else "input_scale"
                dtype, view_role = "F32", f"{projection}_{kind}"
            physical = templates[projection][view_name]
            if physical["dtype"] != dtype or int(physical["bytes"]) != expected:
                raise MirageError(f"NVFP4 {role} differs from the loaded layout")
            # The physical view follows the native launch's (n, k) contract.
            # W2 is [n=hidden, k=intermediate], while W1/W3 are
            # [n=intermediate, k=hidden]; no transpose is hidden in metadata.
            base_rows, base_columns = ((rows, columns)
                                       if kind != "weight_scale_2" and kind != "input_scale"
                                       else (1, 1))
            base_shape = ((list(physical["shape"])[0], list(physical["shape"])[1]) if kind == "weight"
                          else (base_rows, base_columns // 16)
                          if kind == "weight_scale" else (1,))
            base_strides = tuple(math.prod(base_shape[index + 1:])
                                 for index in range(len(base_shape)))
            if tuple(physical["shape"]) != base_shape or tuple(physical["strides"]) != base_strides:
                raise MirageError(f"NVFP4 loaded {view_name} shape/strides differ")
            # The emitted compiler view is the physical kernel view consumed
            # by the corresponding native projection launch.
            shape = tuple(physical["shape"])
            strides = tuple(physical["strides"])
            if len(raw) != expected or int(physical["bytes"]) != len(raw):
                raise MirageError(f"NVFP4 operand size differs: {tensor.name}")
            projection_index = {"w1": 0, "w2": 1, "w3": 2}[projection]
            offset = projection_index * projection_span + int(physical["offset"])
            if len(payload) != offset:
                raise MirageError("NVFP4 compiler view offsets diverge from loaded layout")
            payload.extend(raw)
            views.append(ExecutionTensorView(view_role, offset, int(physical["bytes"]), dtype,
                tuple(shape), tuple(strides), hashlib.sha256(raw).hexdigest(), (loaded.identity,)))
        if len(payload) != projection_span * 3:
            raise MirageError("NVFP4 compiler payload does not close the loaded layout")
        return CompiledExpertPayload(bytes(payload), tuple(views))
