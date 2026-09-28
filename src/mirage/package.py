"""Model-independent Execution Package records and integrity verification."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

from .errors import MirageError
from .io_reader import BufferedPreadReader, read_file_bytes
from .model import ExpertKey

_PACKAGE_FIELDS = frozenset(
    (
        "schema_version",
        "package_kind",
        "scope",
        "compiler_id",
        "model_id",
        "revision",
        "source_layout_sha256",
        "source_manifest_sha256",
        "config_sha256",
        "owner",
        "target_sm",
        "kernel_id",
        "kernel_plugin_abi",
        "quantization_id",
        "quantization",
        "workspace",
        "alignment",
        "pack_gap_bytes",
        "arena_slot_bytes",
        "data_bytes",
        "padding_bytes",
        "pack_bytes",
        "pack_sha256",
        "blocks",
    )
)
_BLOCK_FIELDS = frozenset(
    (
        "layer_id",
        "expert_id",
        "owner",
        "pack_offset",
        "useful_bytes",
        "stored_bytes",
        "padding_bytes",
        "sha256",
        "tensors",
    )
)
_VIEW_FIELDS = frozenset(
    (
        "role",
        "block_offset",
        "length",
        "dtype",
        "shape",
        "element_strides",
        "sha256",
        "sources",
    )
)
_SOURCE_FIELDS = frozenset(("name", "shard", "offset", "length", "sha256"))


@dataclass(frozen=True)
class SourceTensorIdentity:
    name: str
    shard: str
    offset: int
    length: int
    sha256: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class ExecutionTensorView:
    role: str
    block_offset: int
    length: int
    dtype: str
    shape: tuple[int, ...]
    element_strides: tuple[int, ...]
    sha256: str
    sources: tuple[SourceTensorIdentity, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "role": self.role,
            "block_offset": self.block_offset,
            "length": self.length,
            "dtype": self.dtype,
            "shape": list(self.shape),
            "element_strides": list(self.element_strides),
            "sha256": self.sha256,
            "sources": [item.to_dict() for item in self.sources],
        }


@dataclass(frozen=True)
class ExecutionExpertBlock:
    expert: ExpertKey
    owner: str
    pack_offset: int
    useful_bytes: int
    stored_bytes: int
    padding_bytes: int
    sha256: str
    tensors: tuple[ExecutionTensorView, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "layer_id": self.expert.layer_id,
            "expert_id": self.expert.expert_id,
            "owner": self.owner,
            "pack_offset": self.pack_offset,
            "useful_bytes": self.useful_bytes,
            "stored_bytes": self.stored_bytes,
            "padding_bytes": self.padding_bytes,
            "sha256": self.sha256,
            "tensors": [item.to_dict() for item in self.tensors],
        }


@dataclass(frozen=True)
class ExecutionPackageManifest:
    schema_version: int
    package_kind: str
    scope: str
    compiler_id: str
    model_id: str
    revision: str
    source_layout_sha256: str
    source_manifest_sha256: str
    config_sha256: str
    owner: str
    target_sm: str
    kernel_id: str
    kernel_plugin_abi: int
    quantization_id: str
    quantization: dict[str, object]
    workspace: dict[str, object]
    alignment: int
    pack_gap_bytes: int
    arena_slot_bytes: int
    data_bytes: int
    padding_bytes: int
    pack_bytes: int
    pack_sha256: str
    blocks: tuple[ExecutionExpertBlock, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "package_kind": self.package_kind,
            "scope": self.scope,
            "compiler_id": self.compiler_id,
            "model_id": self.model_id,
            "revision": self.revision,
            "source_layout_sha256": self.source_layout_sha256,
            "source_manifest_sha256": self.source_manifest_sha256,
            "config_sha256": self.config_sha256,
            "owner": self.owner,
            "target_sm": self.target_sm,
            "kernel_id": self.kernel_id,
            "kernel_plugin_abi": self.kernel_plugin_abi,
            "quantization_id": self.quantization_id,
            "quantization": self.quantization,
            "workspace": self.workspace,
            "alignment": self.alignment,
            "pack_gap_bytes": self.pack_gap_bytes,
            "arena_slot_bytes": self.arena_slot_bytes,
            "data_bytes": self.data_bytes,
            "padding_bytes": self.padding_bytes,
            "pack_bytes": self.pack_bytes,
            "pack_sha256": self.pack_sha256,
            "blocks": [item.to_dict() for item in self.blocks],
        }


@dataclass(frozen=True)
class ExecutionPackageVerification:
    package_sha256: str
    pack_sha256: str
    pack_bytes: int
    blocks: int
    verified_blocks: int
    verified_tensor_views: int

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class RouterImageManifest:
    schema_version: int
    package_kind: str
    model_id: str
    revision: str
    source_layout_sha256: str
    config_sha256: str
    layer_id: int
    target_sm: str
    kernel_abi: str
    hidden_size: int
    routed_experts: int
    storage_dtype: str
    compute_dtype: str
    accumulation_dtype: str
    top_k: int
    scoring_func: str
    renormalize: bool
    routed_scaling_factor: float
    weight_offset: int
    weight_bytes: int
    bias_offset: int
    bias_bytes: int
    stored_bytes: int
    sha256: str
    sources: tuple[SourceTensorIdentity, ...]

    def to_dict(self) -> dict[str, object]:
        value = asdict(self)
        value["sources"] = [item.to_dict() for item in self.sources]
        return value


def _integer(value: object, location: str, *, positive: bool = False) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise MirageError(f"Execution Package {location} must be an integer")
    if value < (1 if positive else 0):
        raise MirageError(f"Execution Package {location} is out of range")
    return value


def _digest(value: object, location: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise MirageError(f"Execution Package {location} must be a SHA-256")
    return value


def contiguous_element_strides(shape: tuple[int, ...]) -> tuple[int, ...]:
    """Return dense row-major strides in elements for a non-empty shape."""
    if (
        not shape
        or len(shape) > 4
        or any(
            isinstance(extent, bool) or not isinstance(extent, int) or extent <= 0
            for extent in shape
        )
    ):
        raise MirageError("Execution Package tensor shape is invalid")
    result = [1] * len(shape)
    for index in range(len(shape) - 2, -1, -1):
        result[index] = result[index + 1] * shape[index + 1]
    return tuple(result)


def verify_execution_package(root: Path) -> ExecutionPackageVerification:
    """Verify generic pack/block/view integrity without knowing model semantics."""
    root = root.expanduser().resolve()
    index_path = root / "index.json"
    data_path = root / "experts.pack"
    try:
        index_payload = read_file_bytes(index_path)
        value = json.loads(index_payload)
    except FileNotFoundError as exc:
        raise MirageError(f"Execution Package is incomplete: {root}") from exc
    except json.JSONDecodeError as exc:
        raise MirageError(f"invalid Execution Package index: {exc.msg}") from exc
    schema = value.get("schema_version") if isinstance(value, dict) else None
    if not isinstance(value, dict) or isinstance(schema, bool) or schema != 1:
        raise MirageError("unsupported Execution Package schema")
    if frozenset(value) != _PACKAGE_FIELDS:
        raise MirageError("Execution Package fields do not match schema v1")
    kernel_plugin_abi = value.get("kernel_plugin_abi")
    if isinstance(kernel_plugin_abi, bool) or kernel_plugin_abi != 1:
        raise MirageError("unsupported Execution Package Kernel Plugin ABI")
    for field in ("kernel_id", "quantization_id"):
        if not isinstance(value.get(field), str) or not value[field]:
            raise MirageError(f"Execution Package {field} must be a string")
    gap = value.get("pack_gap_bytes")
    alignment = value.get("alignment")
    if (
        isinstance(gap, bool)
        or not isinstance(gap, int)
        or gap < 0
        or not isinstance(alignment, int)
        or alignment <= 0
        or gap % alignment
    ):
        raise MirageError("Execution Package pack_gap_bytes is invalid")
    package_kind = value.get("package_kind")
    if not isinstance(package_kind, str) or not package_kind:
        raise MirageError("Execution Package kind must be a string")
    alignment = _integer(value.get("alignment"), "alignment", positive=True)
    if alignment & (alignment - 1):
        raise MirageError("Execution Package alignment must be a power of two")
    pack_bytes = _integer(value.get("pack_bytes"), "pack_bytes", positive=True)
    slot_bytes = _integer(
        value.get("arena_slot_bytes"), "arena_slot_bytes", positive=True
    )
    declared_data_bytes = _integer(value.get("data_bytes"), "data_bytes")
    declared_padding_bytes = _integer(value.get("padding_bytes"), "padding_bytes")
    pack_sha256 = _digest(value.get("pack_sha256"), "pack_sha256")
    raw_blocks = value.get("blocks")
    if not isinstance(raw_blocks, list) or not raw_blocks:
        raise MirageError("Execution Package blocks must be a non-empty array")

    reader = BufferedPreadReader(data_path)
    verified_views = 0
    try:
        if reader.identity.size != pack_bytes:
            raise MirageError("Execution Package data size differs from index")
        pack_digest = hashlib.sha256()
        previous_end = 0
        computed_data_bytes = 0
        computed_padding_bytes = 0
        content_error: str | None = None
        coordinates: set[ExpertKey] = set()
        for block_index, raw in enumerate(raw_blocks):
            location = f"blocks[{block_index}]"
            if not isinstance(raw, dict):
                raise MirageError(f"Execution Package {location} must be an object")
            if frozenset(raw) != _BLOCK_FIELDS:
                raise MirageError(
                    f"Execution Package {location} fields do not match schema v1"
                )
            expert = ExpertKey(
                _integer(raw.get("layer_id"), f"{location}.layer_id"),
                _integer(raw.get("expert_id"), f"{location}.expert_id"),
            )
            if expert in coordinates:
                raise MirageError(f"Execution Package duplicate Expert: {expert}")
            coordinates.add(expert)
            offset = _integer(raw.get("pack_offset"), f"{location}.pack_offset")
            useful = _integer(
                raw.get("useful_bytes"), f"{location}.useful_bytes", positive=True
            )
            stored = _integer(
                raw.get("stored_bytes"), f"{location}.stored_bytes", positive=True
            )
            padding = _integer(raw.get("padding_bytes"), f"{location}.padding_bytes")
            if (
                offset % alignment
                or stored % alignment
                or useful + padding != stored
                or stored != slot_bytes
                or (block_index != 0 and offset != previous_end + gap)
                or offset + stored > pack_bytes
            ):
                raise MirageError(f"Execution Package {location} range is invalid")
            leading = offset if block_index == 0 else gap
            computed_data_bytes += useful
            computed_padding_bytes += leading + padding
            if leading:
                pack_digest.update(
                    reader.read_exact(
                        offset - leading,
                        leading,
                        f"{location}.leading_padding",
                    )
                )
            previous_end = offset + stored
            block = reader.read_exact(offset, stored, location)
            pack_digest.update(block)
            if hashlib.sha256(block).hexdigest() != _digest(
                raw.get("sha256"), f"{location}.sha256"
            ):
                content_error = content_error or f"Execution Package {location} sha256 mismatch"

            raw_views = raw.get("tensors")
            if not isinstance(raw_views, list) or not raw_views:
                raise MirageError(f"Execution Package {location}.tensors is empty")
            roles: set[str] = set()
            view_ranges: list[tuple[int, int]] = []
            for view_index, view in enumerate(raw_views):
                view_location = f"{location}.tensors[{view_index}]"
                if not isinstance(view, dict):
                    raise MirageError(
                        f"Execution Package {view_location} must be an object"
                    )
                if frozenset(view) != _VIEW_FIELDS:
                    raise MirageError(
                        f"Execution Package {view_location} fields do not match schema v1"
                    )
                role = view.get("role")
                dtype = view.get("dtype")
                shape = view.get("shape")
                element_strides = view.get("element_strides")
                if (
                    not isinstance(role, str)
                    or not role
                    or role in roles
                    or not isinstance(dtype, str)
                    or not dtype
                    or not isinstance(shape, list)
                    or not shape
                    or len(shape) > 4
                    or any(
                        isinstance(item, bool) or not isinstance(item, int) or item <= 0
                        for item in shape
                    )
                    or not isinstance(element_strides, list)
                    or len(element_strides) != len(shape)
                    or any(
                        isinstance(item, bool)
                        or not isinstance(item, int)
                        or item <= 0
                        or item > (1 << 63) - 1
                        for item in element_strides
                    )
                ):
                    raise MirageError(f"Execution Package {view_location} is invalid")
                roles.add(role)
                view_offset = _integer(
                    view.get("block_offset"), f"{view_location}.block_offset"
                )
                view_bytes = _integer(
                    view.get("length"), f"{view_location}.length", positive=True
                )
                if view_offset + view_bytes > useful:
                    raise MirageError(
                        f"Execution Package {view_location} exceeds useful bytes"
                    )
                view_ranges.append((view_offset, view_offset + view_bytes))
                view_payload = block[view_offset : view_offset + view_bytes]
                if hashlib.sha256(view_payload).hexdigest() != _digest(
                    view.get("sha256"), f"{view_location}.sha256"
                ):
                    content_error = content_error or (
                        f"Execution Package {view_location} sha256 mismatch"
                    )
                sources = view.get("sources")
                if not isinstance(sources, list) or not sources:
                    raise MirageError(
                        f"Execution Package {view_location}.sources is empty"
                    )
                for source_index, source in enumerate(sources):
                    source_location = f"{view_location}.sources[{source_index}]"
                    if (
                        not isinstance(source, dict)
                        or frozenset(source) != _SOURCE_FIELDS
                    ):
                        raise MirageError(
                            f"Execution Package {source_location} is invalid"
                        )
                    for field in ("name", "shard"):
                        if not isinstance(source.get(field), str) or not source[field]:
                            raise MirageError(
                                f"Execution Package {source_location}.{field} is invalid"
                            )
                    _integer(source.get("offset"), f"{source_location}.offset")
                    _integer(
                        source.get("length"),
                        f"{source_location}.length",
                        positive=True,
                    )
                    _digest(source.get("sha256"), f"{source_location}.sha256")
                verified_views += 1
            ordered_ranges = sorted(view_ranges)
            if ordered_ranges[0][0] != 0 or ordered_ranges[-1][1] != useful:
                raise MirageError(f"Execution Package {location} views do not cover it")
            for left, right in zip(ordered_ranges, ordered_ranges[1:]):
                if left[1] != right[0]:
                    raise MirageError(
                        f"Execution Package {location} views overlap or have gaps"
                    )
        if (
            previous_end != pack_bytes
            or computed_data_bytes != declared_data_bytes
            or computed_padding_bytes != declared_padding_bytes
            or computed_data_bytes + computed_padding_bytes != pack_bytes
        ):
            raise MirageError("Execution Package aggregate byte accounting differs")
        if pack_digest.hexdigest() != pack_sha256:
            raise MirageError("Execution Package pack sha256 mismatch")
        if content_error is not None:
            raise MirageError(content_error)
    finally:
        reader.close()

    return ExecutionPackageVerification(
        package_sha256=hashlib.sha256(index_payload).hexdigest(),
        pack_sha256=pack_sha256,
        pack_bytes=pack_bytes,
        blocks=len(raw_blocks),
        verified_blocks=len(raw_blocks),
        verified_tensor_views=verified_views,
    )


def load_execution_package_manifest(root: Path) -> ExecutionPackageManifest:
    """Verify an Execution Package and return its immutable typed manifest."""
    root = root.expanduser().resolve()
    verify_execution_package(root)
    value = json.loads(read_file_bytes(root / "index.json"))
    blocks: list[ExecutionExpertBlock] = []
    for raw_block in value["blocks"]:
        views: list[ExecutionTensorView] = []
        for raw_view in raw_block["tensors"]:
            sources = tuple(
                SourceTensorIdentity(
                    name=source["name"],
                    shard=source["shard"],
                    offset=source["offset"],
                    length=source["length"],
                    sha256=source["sha256"],
                )
                for source in raw_view["sources"]
            )
            views.append(
                ExecutionTensorView(
                    role=raw_view["role"],
                    block_offset=raw_view["block_offset"],
                    length=raw_view["length"],
                    dtype=raw_view["dtype"],
                    shape=tuple(raw_view["shape"]),
                    element_strides=tuple(raw_view["element_strides"]),
                    sha256=raw_view["sha256"],
                    sources=sources,
                )
            )
        blocks.append(
            ExecutionExpertBlock(
                expert=ExpertKey(raw_block["layer_id"], raw_block["expert_id"]),
                owner=raw_block["owner"],
                pack_offset=raw_block["pack_offset"],
                useful_bytes=raw_block["useful_bytes"],
                stored_bytes=raw_block["stored_bytes"],
                padding_bytes=raw_block["padding_bytes"],
                sha256=raw_block["sha256"],
                tensors=tuple(views),
            )
        )
    return ExecutionPackageManifest(
        schema_version=value["schema_version"],
        package_kind=value["package_kind"],
        scope=value["scope"],
        compiler_id=value["compiler_id"],
        model_id=value["model_id"],
        revision=value["revision"],
        source_layout_sha256=value["source_layout_sha256"],
        source_manifest_sha256=value["source_manifest_sha256"],
        config_sha256=value["config_sha256"],
        owner=value["owner"],
        target_sm=value["target_sm"],
        kernel_id=value["kernel_id"],
        kernel_plugin_abi=value["kernel_plugin_abi"],
        quantization_id=value["quantization_id"],
        quantization=value["quantization"],
        workspace=value["workspace"],
        alignment=value["alignment"],
        pack_gap_bytes=value["pack_gap_bytes"],
        arena_slot_bytes=value["arena_slot_bytes"],
        data_bytes=value["data_bytes"],
        padding_bytes=value["padding_bytes"],
        pack_bytes=value["pack_bytes"],
        pack_sha256=value["pack_sha256"],
        blocks=tuple(blocks),
    )
