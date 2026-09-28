"""Dependency-free inspection of local Hugging Face safetensors models."""

from __future__ import annotations

import hashlib
import json
import re
import struct
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

from .errors import MirageError
from .model import ExpertKey

_MAX_HEADER_BYTES = 512 * 1024 * 1024
_CATEGORY_ORDER = (
    "router",
    "routed_expert",
    "shared_expert",
    "auxiliary_router",
    "auxiliary_expert",
    "auxiliary",
    "other",
)
_LAYER_PATTERN = re.compile(r"(?:^|\.)layers\.(?P<layer>[0-9]+)\.")
_EXPERT_PATTERN = re.compile(
    r"(?:^|\.)layers\.(?P<layer>[0-9]+)\."
    r"(?:[^.]+\.)*experts\.(?P<expert>[0-9]+)\."
)
_ROUTER_PATTERN = re.compile(
    r"(?:^|\.)(?:gate|router)\."
    r"(?:weight|bias|e_score_correction_bias|tid2eid)$"
)
_SHARED_EXPERT_PATTERN = re.compile(r"(?:^|\.)shared_experts?\.")
_DTYPE_BITS = {
    "BOOL": 8,
    "U8": 8,
    "I8": 8,
    "F8_E4M3": 8,
    "F8_E5M2": 8,
    "F8_E8M0": 8,
    "U16": 16,
    "I16": 16,
    "F16": 16,
    "BF16": 16,
    "U32": 32,
    "I32": 32,
    "F32": 32,
    "U64": 64,
    "I64": 64,
    "F64": 64,
}


@dataclass(frozen=True)
class DTypeSummary:
    dtype: str
    tensor_count: int
    storage_bytes: int

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class TensorCategorySummary:
    category: str
    tensor_count: int
    storage_bytes: int
    dtypes: tuple[DTypeSummary, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "category": self.category,
            "tensor_count": self.tensor_count,
            "storage_bytes": self.storage_bytes,
            "dtypes": [item.to_dict() for item in self.dtypes],
        }


@dataclass(frozen=True)
class TensorRecord:
    name: str
    shard: str
    offset: int
    storage_bytes: int
    dtype: str
    shape: tuple[int, ...]
    category: str
    expert: ExpertKey | None

    def to_dict(self) -> dict[str, object]:
        result: dict[str, object] = {
            "name": self.name,
            "shard": self.shard,
            "offset": self.offset,
            "storage_bytes": self.storage_bytes,
            "dtype": self.dtype,
            "shape": list(self.shape),
            "category": self.category,
        }
        if self.expert is not None:
            result["layer_id"] = self.expert.layer_id
            result["expert_id"] = self.expert.expert_id
        return result


@dataclass(frozen=True)
class ModelInspection:
    schema_version: int
    root: str
    model_id: str
    revision: str
    architectures: tuple[str, ...]
    model_type: str
    quant_method: str
    quant_scope: str
    hidden_layers: int | None
    routed_experts: int | None
    experts_per_token: int | None
    indexed_tensors: int
    indexed_storage_bytes: int
    observed_storage_bytes: int
    layout_sha256: str
    router_content_sha256: str
    categories: tuple[TensorCategorySummary, ...]
    expert_resident_bytes: dict[ExpertKey, int]
    shard_file_bytes: dict[str, int]
    tensor_records: tuple[TensorRecord, ...]
    warnings: tuple[str, ...]

    def category(self, name: str) -> TensorCategorySummary:
        try:
            return next(item for item in self.categories if item.category == name)
        except StopIteration as exc:
            raise MirageError(f"inspection has no tensor category: {name}") from exc

    def to_dict(
        self,
        *,
        include_experts: bool = False,
        include_tensors: bool = False,
    ) -> dict[str, object]:
        result: dict[str, object] = {
            "schema_version": self.schema_version,
            "root": self.root,
            "model_id": self.model_id,
            "revision": self.revision,
            "architectures": list(self.architectures),
            "model_type": self.model_type,
            "quantization": {
                "method": self.quant_method,
                "scope": self.quant_scope,
            },
            "topology": {
                "hidden_layers": self.hidden_layers,
                "routed_experts": self.routed_experts,
                "experts_per_token": self.experts_per_token,
            },
            "indexed_tensors": self.indexed_tensors,
            "indexed_storage_bytes": self.indexed_storage_bytes,
            "observed_storage_bytes": self.observed_storage_bytes,
            "layout_sha256": self.layout_sha256,
            "router_content_sha256": self.router_content_sha256,
            "categories": [item.to_dict() for item in self.categories],
            "expert_layout": _expert_layout_summary(self.expert_resident_bytes),
            "shards": {
                "count": len(self.shard_file_bytes),
                "file_bytes": sum(self.shard_file_bytes.values()),
            },
            "warnings": list(self.warnings),
        }
        if include_experts:
            result["experts"] = [
                {
                    "layer_id": key.layer_id,
                    "expert_id": key.expert_id,
                    "resident_bytes": size,
                }
                for key, size in sorted(self.expert_resident_bytes.items())
            ]
        if include_tensors:
            result["tensor_records"] = [item.to_dict() for item in self.tensor_records]
        return result


@dataclass(frozen=True)
class ModelPairInspection:
    schema_version: int
    topology_compatible: bool
    router_content_equal: bool | None
    routed_expert_storage_ratio: float | None
    issues: tuple[str, ...]
    proxy: ModelInspection
    target: ModelInspection

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "topology_compatible": self.topology_compatible,
            "router_content_equal": self.router_content_equal,
            "routed_expert_storage_ratio": self.routed_expert_storage_ratio,
            "issues": list(self.issues),
            "proxy": self.proxy.to_dict(),
            "target": self.target.to_dict(),
        }


@dataclass(frozen=True)
class ModelInspectionVerification:
    schema_version: int
    source: str
    model_id: str
    revision: str
    indexed_tensors: int
    indexed_storage_bytes: int
    observed_storage_bytes: int
    layout_sha256: str
    router_content_sha256: str
    portable_inspection_sha256: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class _TensorLocation:
    name: str
    path: Path
    absolute_offset: int
    storage_bytes: int
    dtype: str
    shape: tuple[int, ...]


def _load_object(path: Path, kind: str) -> tuple[dict[str, object], bytes]:
    try:
        raw = path.read_bytes()
        value = json.loads(raw)
    except FileNotFoundError as exc:
        raise MirageError(f"model has no {kind}: {path}") from exc
    except json.JSONDecodeError as exc:
        raise MirageError(f"invalid {kind} at {path}: {exc.msg}") from exc
    if not isinstance(value, dict):
        raise MirageError(f"{kind} must be a JSON object: {path}")
    return value, raw


def _optional_int(*objects: dict[str, object], names: tuple[str, ...]) -> int | None:
    for obj in objects:
        for name in names:
            value = obj.get(name)
            if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
                return value
    return None


def _read_header(path: Path) -> tuple[dict[str, object], int, int]:
    try:
        file_size = path.stat().st_size
        with path.open("rb") as stream:
            prefix = stream.read(8)
            if len(prefix) != 8:
                raise MirageError(f"truncated safetensors prefix: {path}")
            header_bytes = struct.unpack("<Q", prefix)[0]
            if header_bytes <= 1 or header_bytes > _MAX_HEADER_BYTES:
                raise MirageError(
                    f"invalid safetensors header size {header_bytes}: {path}"
                )
            if 8 + header_bytes > file_size:
                raise MirageError(f"truncated safetensors header: {path}")
            raw = stream.read(header_bytes)
    except FileNotFoundError as exc:
        raise MirageError(f"model shard is missing: {path}") from exc
    try:
        header = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise MirageError(f"invalid safetensors header in {path}: {exc.msg}") from exc
    if not isinstance(header, dict):
        raise MirageError(f"safetensors header must be an object: {path}")
    return header, 8 + header_bytes, file_size


def _tensor_location(
    name: str, path: Path, data_start: int, file_size: int, record: object
) -> _TensorLocation:
    if not isinstance(record, dict):
        raise MirageError(f"invalid tensor metadata for {name} in {path}")
    dtype = record.get("dtype")
    shape = record.get("shape")
    offsets = record.get("data_offsets")
    if not isinstance(dtype, str) or not dtype:
        raise MirageError(f"tensor {name} has no dtype in {path}")
    if not isinstance(shape, list) or any(
        isinstance(value, bool) or not isinstance(value, int) or value < 0
        for value in shape
    ):
        raise MirageError(f"tensor {name} has invalid shape in {path}")
    if (
        not isinstance(offsets, list)
        or len(offsets) != 2
        or any(
            isinstance(value, bool) or not isinstance(value, int) or value < 0
            for value in offsets
        )
        or offsets[1] < offsets[0]
    ):
        raise MirageError(f"tensor {name} has invalid data offsets in {path}")
    storage_bytes = offsets[1] - offsets[0]
    dtype_bits = _DTYPE_BITS.get(dtype)
    if dtype_bits is not None:
        elements = 1
        for dimension in shape:
            elements *= dimension
        expected_bytes = (elements * dtype_bits + 7) // 8
        if storage_bytes != expected_bytes:
            raise MirageError(
                f"tensor {name} storage does not match dtype/shape in {path}: "
                f"{storage_bytes} != {expected_bytes}"
            )
    if data_start + offsets[1] > file_size:
        raise MirageError(f"tensor {name} extends past shard end in {path}")
    return _TensorLocation(
        name=name,
        path=path,
        absolute_offset=data_start + offsets[0],
        storage_bytes=storage_bytes,
        dtype=dtype,
        shape=tuple(shape),
    )


def _classify(
    name: str, hidden_layers: int | None = None
) -> tuple[str, ExpertKey | None]:
    layer_match = _LAYER_PATTERN.search(name)
    layer_id = int(layer_match.group("layer")) if layer_match is not None else None
    auxiliary = (
        hidden_layers is not None and layer_id is not None and layer_id >= hidden_layers
    )
    expert = _EXPERT_PATTERN.search(name)
    if expert is not None:
        if auxiliary:
            return "auxiliary_expert", None
        return (
            "routed_expert",
            ExpertKey(int(expert.group("layer")), int(expert.group("expert"))),
        )
    if auxiliary and _ROUTER_PATTERN.search(name):
        return "auxiliary_router", None
    if auxiliary:
        return "auxiliary", None
    if _SHARED_EXPERT_PATTERN.search(name):
        return "shared_expert", None
    if _ROUTER_PATTERN.search(name):
        return "router", None
    return "other", None


def _hash_tensors(locations: list[_TensorLocation]) -> str:
    if not locations:
        return ""
    digest = hashlib.sha256()
    for item in sorted(locations, key=lambda value: value.name):
        digest.update(item.name.encode())
        digest.update(b"\0")
        digest.update(item.dtype.encode())
        digest.update(b"\0")
        digest.update(json.dumps(item.shape, separators=(",", ":")).encode())
        digest.update(b"\0")
        remaining = item.storage_bytes
        with item.path.open("rb") as stream:
            stream.seek(item.absolute_offset)
            while remaining:
                block = stream.read(min(8 * 1024 * 1024, remaining))
                if not block:
                    raise MirageError(
                        f"short read while hashing tensor {item.name} in {item.path}"
                    )
                digest.update(block)
                remaining -= len(block)
    return digest.hexdigest()


def _expert_layout_summary(values: dict[ExpertKey, int]) -> dict[str, object]:
    sizes = tuple(values.values())
    layers = {key.layer_id for key in values}
    return {
        "experts": len(values),
        "layers": len(layers),
        "min_resident_bytes": min(sizes, default=0),
        "max_resident_bytes": max(sizes, default=0),
        "mean_resident_bytes": sum(sizes) / len(sizes) if sizes else 0.0,
    }


def inspect_model(root: Path, *, hash_router: bool = True) -> ModelInspection:
    """Inspect topology and physical tensor layout without loading model weights."""
    root = root.expanduser().resolve()
    config, raw_config = _load_object(root / "config.json", "config")
    index, raw_index = _load_object(
        root / "model.safetensors.index.json", "safetensors index"
    )
    raw_weight_map = index.get("weight_map")
    if not isinstance(raw_weight_map, dict) or not raw_weight_map:
        raise MirageError("safetensors index has no non-empty weight_map")
    if not all(
        isinstance(name, str) and isinstance(shard, str)
        for name, shard in raw_weight_map.items()
    ):
        raise MirageError("safetensors weight_map must map strings to strings")
    weight_map: dict[str, str] = dict(raw_weight_map)
    text_config = config.get("text_config")
    text = text_config if isinstance(text_config, dict) else {}
    hidden_layers = _optional_int(config, text, names=("num_hidden_layers", "n_layer"))
    expected_by_shard: dict[str, list[str]] = defaultdict(list)
    for name, shard in weight_map.items():
        expected_by_shard[shard].append(name)

    layout_digest = hashlib.sha256()
    layout_digest.update(raw_config)
    layout_digest.update(b"\0")
    layout_digest.update(raw_index)
    categories: dict[str, dict[str, list[int]]] = defaultdict(
        lambda: defaultdict(lambda: [0, 0])
    )
    expert_bytes: dict[ExpertKey, int] = defaultdict(int)
    shard_file_bytes: dict[str, int] = {}
    tensor_records: list[TensorRecord] = []
    router_locations: list[_TensorLocation] = []
    observed_bytes = 0
    warnings: list[str] = []

    for shard_name in sorted(expected_by_shard):
        path = root / shard_name
        header, data_start, file_size = _read_header(path)
        expected_names = set(expected_by_shard[shard_name])
        header_names = set(header) - {"__metadata__"}
        if header_names != expected_names:
            missing = sorted(expected_names - header_names)
            unexpected = sorted(header_names - expected_names)
            if missing:
                raise MirageError(f"index tensor {missing[0]} is absent from {path}")
            raise MirageError(
                f"safetensors header has unindexed tensor {unexpected[0]} in {path}"
            )
        shard_file_bytes[shard_name] = file_size
        layout_digest.update(shard_name.encode())
        layout_digest.update(b"\0")
        layout_digest.update(str(file_size).encode())
        layout_digest.update(b"\0")
        shard_locations: list[_TensorLocation] = []
        for name in sorted(expected_by_shard[shard_name]):
            location = _tensor_location(name, path, data_start, file_size, header[name])
            shard_locations.append(location)
            layout_digest.update(name.encode())
            layout_digest.update(b"\0")
            layout_digest.update(location.dtype.encode())
            layout_digest.update(b"\0")
            layout_digest.update(
                json.dumps(location.shape, separators=(",", ":")).encode()
            )
            layout_digest.update(b"\0")
            layout_digest.update(str(location.storage_bytes).encode())
            layout_digest.update(b"\0")
            category, expert = _classify(name, hidden_layers)
            tensor_records.append(
                TensorRecord(
                    name=name,
                    shard=shard_name,
                    offset=location.absolute_offset,
                    storage_bytes=location.storage_bytes,
                    dtype=location.dtype,
                    shape=location.shape,
                    category=category,
                    expert=expert,
                )
            )
            stats = categories[category][location.dtype]
            stats[0] += 1
            stats[1] += location.storage_bytes
            observed_bytes += location.storage_bytes
            if expert is not None:
                expert_bytes[expert] += location.storage_bytes
            if category == "router":
                router_locations.append(location)
        by_offset = sorted(shard_locations, key=lambda item: item.absolute_offset)
        for previous, current in zip(by_offset, by_offset[1:]):
            previous_end = previous.absolute_offset + previous.storage_bytes
            if current.absolute_offset < previous_end:
                raise MirageError(
                    f"overlapping tensor ranges in {path}: "
                    f"{previous.name} and {current.name}"
                )

    raw_metadata = index.get("metadata")
    metadata = raw_metadata if isinstance(raw_metadata, dict) else {}
    indexed_bytes = metadata.get("total_size")
    if isinstance(indexed_bytes, bool) or not isinstance(indexed_bytes, int):
        indexed_bytes = observed_bytes
        warnings.append("index metadata has no integer total_size")
    elif indexed_bytes != observed_bytes:
        warnings.append(
            f"index total_size differs from observed tensor bytes: "
            f"{indexed_bytes} != {observed_bytes}"
        )

    architectures = config.get("architectures")
    if not isinstance(architectures, list) or not all(
        isinstance(value, str) for value in architectures
    ):
        architectures = []
        warnings.append("config has no valid architectures list")
    quantization = config.get("quantization_config")
    quant = quantization if isinstance(quantization, dict) else {}
    quant_method = quant.get("quant_method", "")
    quant_scope = quant.get("scope", "")
    if not isinstance(quant_method, str):
        quant_method = str(quant_method)
    if not isinstance(quant_scope, str):
        quant_scope = str(quant_scope)

    routed_experts = _optional_int(
        config, text, names=("n_routed_experts", "num_local_experts")
    )
    experts_per_token = _optional_int(
        config, text, names=("num_experts_per_tok", "num_experts_per_token")
    )
    if not router_locations:
        warnings.append("no Router tensors matched known naming patterns")
    if not expert_bytes:
        warnings.append("no routed Expert tensors matched known naming patterns")
    if routed_experts is not None and expert_bytes:
        counts: dict[int, int] = defaultdict(int)
        for key in expert_bytes:
            counts[key.layer_id] += 1
        unexpected = sorted(
            (layer, count) for layer, count in counts.items() if count != routed_experts
        )
        if unexpected:
            warnings.append(
                "discovered Expert counts differ from config on layers: "
                f"{unexpected[:8]}"
            )

    summaries: list[TensorCategorySummary] = []
    for category in _CATEGORY_ORDER:
        raw_dtypes = categories.get(category, {})
        dtype_summaries = tuple(
            DTypeSummary(dtype, values[0], values[1])
            for dtype, values in sorted(raw_dtypes.items())
        )
        summaries.append(
            TensorCategorySummary(
                category=category,
                tensor_count=sum(item.tensor_count for item in dtype_summaries),
                storage_bytes=sum(item.storage_bytes for item in dtype_summaries),
                dtypes=dtype_summaries,
            )
        )

    revision = root.name if root.parent.name == "snapshots" else ""
    inferred_id = root.name
    for parent in root.parents:
        if parent.name.startswith("models--"):
            inferred_id = parent.name.removeprefix("models--").replace("--", "/")
            break
    model_id = config.get("_name_or_path", inferred_id)
    if not isinstance(model_id, str) or not model_id:
        model_id = root.name
    model_type = config.get("model_type", "")
    if not isinstance(model_type, str):
        model_type = str(model_type)
    return ModelInspection(
        schema_version=1,
        root=str(root),
        model_id=model_id,
        revision=revision,
        architectures=tuple(architectures),
        model_type=model_type,
        quant_method=quant_method,
        quant_scope=quant_scope,
        hidden_layers=hidden_layers,
        routed_experts=routed_experts,
        experts_per_token=experts_per_token,
        indexed_tensors=len(weight_map),
        indexed_storage_bytes=indexed_bytes,
        observed_storage_bytes=observed_bytes,
        layout_sha256=layout_digest.hexdigest(),
        router_content_sha256=(_hash_tensors(router_locations) if hash_router else ""),
        categories=tuple(summaries),
        expert_resident_bytes=dict(expert_bytes),
        shard_file_bytes=shard_file_bytes,
        tensor_records=tuple(sorted(tensor_records, key=lambda item: item.name)),
        warnings=tuple(warnings),
    )


def verify_model_inspection(
    root: Path, expected_report: Path
) -> ModelInspectionVerification:
    """Require a local inspection to equal a path-free remote inspection."""
    try:
        expected = json.loads(expected_report.read_bytes())
    except FileNotFoundError as exc:
        raise MirageError(f"missing expected model inspection: {expected_report}") from exc
    except json.JSONDecodeError as exc:
        raise MirageError(f"invalid expected model inspection: {exc.msg}") from exc
    if not isinstance(expected, dict):
        raise MirageError("expected model inspection must be an object")
    actual = inspect_model(root, hash_router=True).to_dict()
    if set(expected) != set(actual):
        raise MirageError("expected model inspection fields differ from compact v1")
    if expected.get("schema_version") != 1:
        raise MirageError("unsupported expected model inspection version")
    expected_portable = dict(expected)
    actual_portable = dict(actual)
    source = expected_portable.pop("root", None)
    actual_portable.pop("root", None)
    if not isinstance(source, str) or not source.startswith("hf://"):
        raise MirageError("expected model inspection has no portable source")
    model_id = expected_portable.get("model_id")
    revision = expected_portable.get("revision")
    if (
        not isinstance(model_id, str)
        or not model_id
        or not isinstance(revision, str)
        or not revision
        or source != f"hf://{model_id}@{revision}"
    ):
        raise MirageError("expected model inspection identity is inconsistent")
    if expected_portable.get("warnings") != []:
        raise MirageError("expected model inspection contains warnings")
    router_hash = expected_portable.get("router_content_sha256")
    if not isinstance(router_hash, str) or len(router_hash) != 64:
        raise MirageError("expected model inspection has no Router content hash")
    canonical = json.dumps(
        expected_portable, separators=(",", ":"), sort_keys=True
    ).encode()
    for identity_field in ("model_id", "revision"):
        expected_portable.pop(identity_field)
        actual_portable.pop(identity_field)
    differences = sorted(
        key
        for key in expected_portable
        if json.dumps(expected_portable[key], separators=(",", ":"), sort_keys=True)
        != json.dumps(actual_portable.get(key), separators=(",", ":"), sort_keys=True)
    )
    if differences:
        raise MirageError(
            "local model inspection differs from expected fields: "
            + ", ".join(differences[:5])
        )
    return ModelInspectionVerification(
        schema_version=1,
        source=source,
        model_id=model_id,
        revision=revision,
        indexed_tensors=int(expected_portable["indexed_tensors"]),
        indexed_storage_bytes=int(expected_portable["indexed_storage_bytes"]),
        observed_storage_bytes=int(expected_portable["observed_storage_bytes"]),
        layout_sha256=str(expected_portable["layout_sha256"]),
        router_content_sha256=router_hash,
        portable_inspection_sha256=hashlib.sha256(canonical).hexdigest(),
    )


def compare_models(
    proxy: ModelInspection, target: ModelInspection
) -> ModelPairInspection:
    """Compare two completed inspections as a prospective Proxy/Target pair."""
    issues: list[str] = []
    comparisons = (
        ("architectures", proxy.architectures, target.architectures),
        ("model_type", proxy.model_type, target.model_type),
        ("hidden_layers", proxy.hidden_layers, target.hidden_layers),
        ("routed_experts", proxy.routed_experts, target.routed_experts),
        ("experts_per_token", proxy.experts_per_token, target.experts_per_token),
        (
            "Expert coordinate set",
            set(proxy.expert_resident_bytes),
            set(target.expert_resident_bytes),
        ),
    )
    for label, proxy_value, target_value in comparisons:
        if proxy_value != target_value:
            issues.append(f"{label} differs between Proxy and Target")
    proxy_bytes = proxy.category("routed_expert").storage_bytes
    target_bytes = target.category("routed_expert").storage_bytes
    ratio = proxy_bytes / target_bytes if target_bytes else None
    if proxy_bytes >= target_bytes and target_bytes:
        issues.append("Proxy routed Experts are not smaller than Target routed Experts")
    router_equal: bool | None = None
    if proxy.router_content_sha256 and target.router_content_sha256:
        router_equal = proxy.router_content_sha256 == target.router_content_sha256
    return ModelPairInspection(
        schema_version=1,
        topology_compatible=not any(
            issue.endswith("differs between Proxy and Target") for issue in issues
        ),
        router_content_equal=router_equal,
        routed_expert_storage_ratio=ratio,
        issues=tuple(issues),
        proxy=proxy,
        target=target,
    )
