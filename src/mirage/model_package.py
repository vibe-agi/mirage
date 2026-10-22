"""Strict portable contracts for a complete Mirage Target package.

This module is deliberately model-independent.  Model Adapters emit these
documents; Runtime activation consumes only their validated graph, logical
buffers, operand views, and opaque Kernel IDs.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .errors import MirageError
from .io_reader import BufferedPreadReader, read_file_bytes
from .package import verify_execution_package

MODEL_PLAN_KIND_V1 = "mirage-model-execution-plan"
RESIDENT_PACKAGE_KIND_V1 = "mirage-resident-execution-package"
MODEL_PACKAGE_KIND_V1 = "mirage-model-execution-package"
KERNEL_PLUGIN_ABI_V1 = 1
_U64_MAX = (1 << 64) - 1
_I64_MAX = (1 << 63) - 1
_KERNEL_DESCRIPTOR_MAX_RANK_V1 = 4
_SOURCE_FIELDS = frozenset(("name", "shard", "offset", "length", "sha256"))

_IDENTITY_FIELDS = frozenset(
    (
        "model_id",
        "revision",
        "source_layout_sha256",
        "graph_sha256",
        "graph_variant",
        "target_sm",
        "kernel_plugin_abi",
        "checkpoint_storage_dtype",
        "compute_dtype",
        "accumulation_dtype",
        "router_scoring_dtype",
        "tokenizer_sha256",
    )
)


@dataclass(frozen=True)
class ModelIdentityV1:
    model_id: str
    revision: str
    source_layout_sha256: str
    graph_sha256: str
    graph_variant: str
    target_sm: str
    kernel_plugin_abi: int
    checkpoint_storage_dtype: str
    compute_dtype: str
    accumulation_dtype: str
    router_scoring_dtype: str
    tokenizer_sha256: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class ModelPlanValidation:
    identity: ModelIdentityV1
    max_sessions: int
    max_positions: int
    vocab_size: int
    node_count: int
    buffer_count: int
    resident_operand_count: int
    routed_domain_count: int
    resident_operand_bytes: int
    logical_buffer_bytes: int
    input_buffer_bytes: int
    scratch_buffer_bytes: int
    session_state_bytes: int
    output_buffer_bytes: int
    maximum_workspace_bytes: int

    def to_dict(self) -> dict[str, object]:
        value = asdict(self)
        value["identity"] = self.identity.to_dict()
        return value


@dataclass(frozen=True)
class ResidentPackageVerification:
    identity: ModelIdentityV1
    index_sha256: str
    pack_sha256: str
    pack_bytes: int
    view_count: int
    verified_views: int

    def to_dict(self) -> dict[str, object]:
        value = asdict(self)
        value["identity"] = self.identity.to_dict()
        return value


@dataclass(frozen=True)
class ModelPackageVerification:
    identity: ModelIdentityV1
    model_index_sha256: str
    plan_sha256: str
    resident_index_sha256: str
    resident_pack_bytes: int
    expert_package_count: int
    expert_block_count: int
    expert_pack_bytes: int
    plan_nodes: int
    routed_domains: int
    resident_views: int

    def to_dict(self) -> dict[str, object]:
        value = asdict(self)
        value["identity"] = self.identity.to_dict()
        return value


@dataclass(frozen=True)
class ModelPackageFile:
    file_id: str
    role: str
    relative_path: str
    sha256: str
    bytes: int

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class ModelExpertPoolContract:
    kernel_id: str
    quantization_id: str
    arena_slot_bytes: int
    alignment: int
    package_count: int
    expert_block_count: int
    maximum_top_k: int
    workspace_bytes_per_token: int
    workspace_max_tokens: int
    quantization_sha256: str
    workspace_sha256: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class ModelRuntimePackageDescriptor:
    identity: ModelIdentityV1
    model_index_sha256: str
    plan: ModelPlanValidation
    resident_pack_bytes: int
    expert_pack_bytes: int
    expert_block_count: int
    expert_pools: tuple[ModelExpertPoolContract, ...]

    def to_dict(self) -> dict[str, object]:
        value = asdict(self)
        value["identity"] = self.identity.to_dict()
        value["plan"] = self.plan.to_dict()
        value["expert_pools"] = [item.to_dict() for item in self.expert_pools]
        return value


def _object(value: object, location: str, fields: frozenset[str]) -> dict[str, object]:
    if not isinstance(value, dict) or any(not isinstance(key, str) for key in value):
        raise MirageError(f"Model Package {location} must be an object")
    keys = frozenset(value)
    missing = fields - keys
    unknown = keys - fields
    if missing:
        raise MirageError(
            f"Model Package {location} is missing: {', '.join(sorted(missing))}"
        )
    if unknown:
        raise MirageError(
            f"Model Package {location} has unknown fields: {', '.join(sorted(unknown))}"
        )
    return value


def _array(value: object, location: str, *, nonempty: bool = True) -> list[object]:
    if not isinstance(value, list) or (nonempty and not value):
        qualifier = "non-empty " if nonempty else ""
        raise MirageError(f"Model Package {location} must be a {qualifier}array")
    return value


def _string(value: object, location: str) -> str:
    if not isinstance(value, str) or not value or "\x00" in value:
        raise MirageError(f"Model Package {location} must be a non-empty string")
    return value


def _digest(value: object, location: str) -> str:
    result = _string(value, location)
    if len(result) != 64 or any(
        character not in "0123456789abcdef" for character in result
    ):
        raise MirageError(f"Model Package {location} must be a lowercase SHA-256")
    return result


def _u64(value: object, location: str, *, positive: bool = False) -> int:
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or value < (1 if positive else 0)
        or value > _U64_MAX
    ):
        raise MirageError(f"Model Package {location} is outside uint64")
    return value


def _power_of_two(value: object, location: str) -> int:
    result = _u64(value, location, positive=True)
    if result & (result - 1):
        raise MirageError(f"Model Package {location} must be a power of two")
    return result


def _checked_add(left: int, right: int, location: str) -> int:
    if left > _U64_MAX - right:
        raise MirageError(f"Model Package {location} overflows uint64")
    return left + right


def _checked_product(values: list[int], location: str) -> int:
    result = 1
    for value in values:
        if value and result > _U64_MAX // value:
            raise MirageError(f"Model Package {location} overflows uint64")
        result *= value
    return result


def _canonical_sha256(value: object) -> str:
    payload = json.dumps(
        value, allow_nan=False, separators=(",", ":"), sort_keys=True
    ).encode()
    return hashlib.sha256(payload).hexdigest()


def _shape(value: object, location: str) -> list[int]:
    raw = _array(value, location)
    if len(raw) > _KERNEL_DESCRIPTOR_MAX_RANK_V1:
        raise MirageError(f"Model Package {location} exceeds Kernel Plugin ABI v1 rank")
    result = [
        _u64(item, f"{location}[{index}]", positive=True)
        for index, item in enumerate(raw)
    ]
    if any(extent > _I64_MAX for extent in result):
        raise MirageError(f"Model Package {location} extent exceeds int64")
    return result


def _element_strides(value: object, shape: list[int], location: str) -> list[int]:
    raw = _array(value, location)
    if len(raw) != len(shape):
        raise MirageError(f"Model Package {location} differs from shape rank")
    result = [
        _u64(item, f"{location}[{index}]", positive=True)
        for index, item in enumerate(raw)
    ]
    if any(stride > _I64_MAX for stride in result):
        raise MirageError(f"Model Package {location} exceeds int64")
    return result


def _string_array(value: object, location: str, *, nonempty: bool = False) -> list[str]:
    raw = _array(value, location, nonempty=nonempty)
    result = [_string(item, f"{location}[{index}]") for index, item in enumerate(raw)]
    if len(set(result)) != len(result):
        raise MirageError(f"Model Package {location} contains duplicate IDs")
    return result


def _safe_relative(value: object, location: str) -> Path:
    raw = _string(value, location)
    path = Path(raw)
    if path.is_absolute() or ".." in path.parts or path == Path("."):
        raise MirageError(f"Model Package {location} is not a safe relative path")
    return path


def _read_json(path: Path, label: str) -> tuple[bytes, dict[str, Any]]:
    def reject_duplicate_fields(
        pairs: list[tuple[str, object]],
    ) -> dict[str, object]:
        result: dict[str, object] = {}
        for key, item in pairs:
            if key in result:
                raise MirageError(
                    f"Model Package {label} contains duplicate JSON field: {key}"
                )
            result[key] = item
        return result

    try:
        payload = read_file_bytes(path)
        value = json.loads(payload, object_pairs_hook=reject_duplicate_fields)
    except FileNotFoundError as exc:
        raise MirageError(f"Model Package {label} is missing: {path}") from exc
    except json.JSONDecodeError as exc:
        raise MirageError(f"invalid Model Package {label}: {exc.msg}") from exc
    if not isinstance(value, dict):
        raise MirageError(f"Model Package {label} must be an object")
    return payload, value


def _parse_identity(value: object, location: str) -> ModelIdentityV1:
    raw = _object(value, location, _IDENTITY_FIELDS)
    abi = _u64(raw["kernel_plugin_abi"], f"{location}.kernel_plugin_abi", positive=True)
    if abi != KERNEL_PLUGIN_ABI_V1:
        raise MirageError(f"unsupported Model Package Kernel Plugin ABI: {abi}")
    target_sm = _string(raw["target_sm"], f"{location}.target_sm")
    if re_fullmatch_sm(target_sm) is False:
        raise MirageError(f"Model Package {location}.target_sm is invalid")
    return ModelIdentityV1(
        model_id=_string(raw["model_id"], f"{location}.model_id"),
        revision=_string(raw["revision"], f"{location}.revision"),
        source_layout_sha256=_digest(
            raw["source_layout_sha256"], f"{location}.source_layout_sha256"
        ),
        graph_sha256=_digest(raw["graph_sha256"], f"{location}.graph_sha256"),
        graph_variant=_string(raw["graph_variant"], f"{location}.graph_variant"),
        target_sm=target_sm,
        kernel_plugin_abi=abi,
        checkpoint_storage_dtype=_string(
            raw["checkpoint_storage_dtype"],
            f"{location}.checkpoint_storage_dtype",
        ),
        compute_dtype=_string(raw["compute_dtype"], f"{location}.compute_dtype"),
        accumulation_dtype=_string(
            raw["accumulation_dtype"], f"{location}.accumulation_dtype"
        ),
        router_scoring_dtype=_string(
            raw["router_scoring_dtype"], f"{location}.router_scoring_dtype"
        ),
        tokenizer_sha256=_digest(
            raw["tokenizer_sha256"], f"{location}.tokenizer_sha256"
        ),
    )


def parse_model_identity(value: object) -> ModelIdentityV1:
    """Parse the public Model Identity v1 record."""
    return _parse_identity(value, "identity")


def re_fullmatch_sm(value: str) -> bool:
    if not value.startswith("sm_") or len(value) < 5:
        return False
    return value[3:].isdigit()


def _descriptor(
    raw_value: object,
    location: str,
    *,
    identifier_field: str,
    fields: frozenset[str],
    with_element_strides: bool = False,
) -> dict[str, object]:
    raw = _object(raw_value, location, fields)
    identifier = _string(raw[identifier_field], f"{location}.{identifier_field}")
    dtype = _string(raw["dtype"], f"{location}.dtype")
    element_bytes = _u64(
        raw["element_bytes"], f"{location}.element_bytes", positive=True
    )
    shape = _shape(raw["shape"], f"{location}.shape")
    declared = _u64(raw["bytes"], f"{location}.bytes", positive=True)
    elements = _checked_product(shape, f"{location}.shape")
    computed = _checked_product([elements, element_bytes], f"{location}.bytes")
    if declared != computed:
        raise MirageError(
            f"Model Package {location}.bytes differs: {declared} != {computed}"
        )
    result = {
        identifier_field: identifier,
        "dtype": dtype,
        "element_bytes": element_bytes,
        "shape": shape,
        "bytes": declared,
    }
    if with_element_strides:
        result["element_strides"] = _element_strides(
            raw["element_strides"], shape, f"{location}.element_strides"
        )
    return result


def _detect_dependency_cycle(nodes: dict[str, dict[str, object]]) -> None:
    followers: dict[str, list[str]] = {node_id: [] for node_id in nodes}
    indegree: dict[str, int] = {}
    for node_id, node in nodes.items():
        dependencies = node["dependencies"]
        assert isinstance(dependencies, list)
        indegree[node_id] = len(dependencies)
        for dependency in dependencies:
            followers[str(dependency)].append(node_id)
    ready = [node_id for node_id, count in indegree.items() if count == 0]
    visited = 0
    while ready:
        node_id = ready.pop()
        visited += 1
        for follower in followers[node_id]:
            indegree[follower] -= 1
            if indegree[follower] == 0:
                ready.append(follower)
    if visited != len(nodes):
        raise MirageError("Model Package execution plan contains a dependency cycle")


def _parse_plan_outputs(value: object, schema: int) -> list[str]:
    if schema == 1:
        raw = _object(
            value,
            "plan.outputs",
            frozenset(("final_hidden_buffer", "logits_buffer", "greedy_token_buffer")),
        )
        output_ids = [_string(raw[field], f"plan.outputs.{field}") for field in raw]
    else:
        output_ids = []
        names: set[str] = set()
        for index, value in enumerate(_array(value, "plan.outputs")):
            location = f"plan.outputs[{index}]"
            row = _object(value, location, frozenset(("name", "buffer_id")))
            name = _string(row["name"], f"{location}.name")
            if name in names:
                raise MirageError("Model Package plan outputs contain duplicate names")
            names.add(name)
            output_ids.append(_string(row["buffer_id"], f"{location}.buffer_id"))
    if len(set(output_ids)) != len(output_ids):
        raise MirageError("Model Package plan outputs contain duplicate buffers")
    return output_ids


def _validate_model_plan_internal(
    value: object,
) -> tuple[ModelPlanValidation, dict[str, Any]]:
    root = _object(
        value,
        "plan",
        frozenset(
            (
                "schema_version",
                "plan_kind",
                "identity",
                "limits",
                "buffers",
                "resident_operands",
                "nodes",
                "routed_domains",
                "outputs",
            )
        ),
    )
    schema = _u64(root["schema_version"], "plan.schema_version", positive=True)
    if schema not in (1, 2) or root["plan_kind"] != MODEL_PLAN_KIND_V1:
        raise MirageError("unsupported Model Execution Plan schema/kind")
    identity = _parse_identity(root["identity"], "plan.identity")
    limits = _object(
        root["limits"],
        "plan.limits",
        frozenset(("max_sessions", "max_positions", "vocab_size")),
    )
    for field in limits:
        _u64(limits[field], f"plan.limits.{field}", positive=True)

    raw_buffers = _array(root["buffers"], "plan.buffers")
    buffers: dict[str, dict[str, object]] = {}
    allowed_storage = {"input", "scratch", "session-state", "output"}
    allowed_initialization = {"caller", "zero", "undefined"}
    logical_bytes = 0
    storage_bytes = {storage: 0 for storage in allowed_storage}
    for index, raw_value in enumerate(raw_buffers):
        location = f"plan.buffers[{index}]"
        raw = _object(
            raw_value,
            location,
            frozenset(
                (
                    "buffer_id",
                    "storage",
                    "dtype",
                    "element_bytes",
                    "shape",
                    "element_strides",
                    "bytes",
                    "alignment",
                    "initialization",
                    "live_from",
                    "live_through",
                )
            ),
        )
        descriptor = _descriptor(
            {
                "buffer_id": raw["buffer_id"],
                "dtype": raw["dtype"],
                "element_bytes": raw["element_bytes"],
                "shape": raw["shape"],
                "element_strides": raw["element_strides"],
                "bytes": raw["bytes"],
            },
            location,
            identifier_field="buffer_id",
            fields=frozenset(
                (
                    "buffer_id",
                    "dtype",
                    "element_bytes",
                    "shape",
                    "element_strides",
                    "bytes",
                )
            ),
            with_element_strides=True,
        )
        buffer_id = str(descriptor["buffer_id"])
        if buffer_id in buffers:
            raise MirageError(f"Model Package duplicate buffer ID: {buffer_id}")
        storage = _string(raw["storage"], f"{location}.storage")
        initialization = _string(raw["initialization"], f"{location}.initialization")
        if (
            storage not in allowed_storage
            or initialization not in allowed_initialization
        ):
            raise MirageError(f"Model Package {location} storage/init is unsupported")
        expected_initialization = {
            "input": "caller",
            "session-state": "zero",
            "scratch": "undefined",
            "output": "undefined",
        }[storage]
        if initialization != expected_initialization:
            raise MirageError(f"Model Package {location} initialization differs")
        live_from = _u64(raw["live_from"], f"{location}.live_from")
        live_through = _u64(raw["live_through"], f"{location}.live_through")
        if live_from > live_through:
            raise MirageError(f"Model Package {location} liveness is inverted")
        descriptor.update(
            {
                "storage": storage,
                "initialization": initialization,
                "alignment": _power_of_two(raw["alignment"], f"{location}.alignment"),
                "live_from": live_from,
                "live_through": live_through,
            }
        )
        buffers[buffer_id] = descriptor
        logical_bytes = _checked_add(
            logical_bytes, int(descriptor["bytes"]), "logical buffer bytes"
        )
        storage_bytes[storage] = _checked_add(
            storage_bytes[storage],
            int(descriptor["bytes"]),
            f"{storage} buffer bytes",
        )

    raw_operands = _array(root["resident_operands"], "plan.resident_operands")
    operands: dict[str, dict[str, object]] = {}
    resident_operand_bytes = 0
    operand_fields = frozenset(
        (
            "view_id",
            "dtype",
            "element_bytes",
            "shape",
            "element_strides",
            "bytes",
        )
    )
    for index, raw_value in enumerate(raw_operands):
        location = f"plan.resident_operands[{index}]"
        descriptor = _descriptor(
            raw_value,
            location,
            identifier_field="view_id",
            fields=operand_fields,
            with_element_strides=True,
        )
        view_id = str(descriptor["view_id"])
        if view_id in operands:
            raise MirageError(f"Model Package duplicate resident view ID: {view_id}")
        operands[view_id] = descriptor
        resident_operand_bytes = _checked_add(
            resident_operand_bytes,
            int(descriptor["bytes"]),
            "resident operand bytes",
        )

    raw_nodes = _array(root["nodes"], "plan.nodes")
    nodes: dict[str, dict[str, object]] = {}
    ordered_ids: list[str] = []
    maximum_workspace = 0
    node_fields = frozenset(
        (
            "node_id",
            "node_kind",
            "operation_id",
            "kernel_id",
            "kernel_plugin_abi",
            "dependencies",
            "inputs",
            "outputs",
            "mutable_state",
            "resident_views",
            "workspace_bytes",
            "workspace_alignment",
        )
    )
    for index, raw_value in enumerate(raw_nodes):
        location = f"plan.nodes[{index}]"
        raw = _object(raw_value, location, node_fields)
        node_id = _string(raw["node_id"], f"{location}.node_id")
        if node_id in nodes:
            raise MirageError(f"Model Package duplicate node ID: {node_id}")
        node_kind = _string(raw["node_kind"], f"{location}.node_kind")
        if node_kind not in {"resident", "router", "routed-expert"}:
            raise MirageError(f"Model Package {location}.node_kind is unsupported")
        abi = _u64(
            raw["kernel_plugin_abi"], f"{location}.kernel_plugin_abi", positive=True
        )
        if abi != identity.kernel_plugin_abi:
            raise MirageError(f"Model Package {location} Kernel Plugin ABI differs")
        workspace = _u64(raw["workspace_bytes"], f"{location}.workspace_bytes")
        maximum_workspace = max(maximum_workspace, workspace)
        nodes[node_id] = {
            "node_id": node_id,
            "node_kind": node_kind,
            "operation_id": _string(raw["operation_id"], f"{location}.operation_id"),
            "kernel_id": _string(raw["kernel_id"], f"{location}.kernel_id"),
            "kernel_plugin_abi": abi,
            "dependencies": _string_array(
                raw["dependencies"], f"{location}.dependencies"
            ),
            "inputs": _string_array(raw["inputs"], f"{location}.inputs"),
            "outputs": _string_array(raw["outputs"], f"{location}.outputs"),
            "mutable_state": _string_array(
                raw["mutable_state"], f"{location}.mutable_state"
            ),
            "resident_views": _string_array(
                raw["resident_views"], f"{location}.resident_views"
            ),
            "workspace_bytes": workspace,
            "workspace_alignment": _power_of_two(
                raw["workspace_alignment"], f"{location}.workspace_alignment"
            ),
            "ordinal": index,
        }
        ordered_ids.append(node_id)
    for node_id, node in nodes.items():
        for dependency in node["dependencies"]:
            if dependency not in nodes:
                raise MirageError(
                    f"Model Package node {node_id} has unknown dependency {dependency}"
                )
    _detect_dependency_cycle(nodes)
    ordinal = {node_id: index for index, node_id in enumerate(ordered_ids)}
    dependency_ancestors: dict[str, set[str]] = {}
    for node_id, node in nodes.items():
        dependencies = {str(item) for item in node["dependencies"]}
        if any(ordinal[dependency] >= ordinal[node_id] for dependency in dependencies):
            raise MirageError(
                f"Model Package node {node_id} dependency is not earlier in execution order"
            )
        ancestors = set(dependencies)
        for dependency in dependencies:
            ancestors.update(dependency_ancestors[dependency])
        dependency_ancestors[node_id] = ancestors

    producers: dict[str, int] = {}
    consumers: dict[str, list[int]] = {buffer_id: [] for buffer_id in buffers}
    referenced_operands: set[str] = set()
    for node_id in ordered_ids:
        node = nodes[node_id]
        current = ordinal[node_id]
        inputs = {str(item) for item in node["inputs"]}
        outputs = {str(item) for item in node["outputs"]}
        mutable_state = {str(item) for item in node["mutable_state"]}
        if inputs & outputs or inputs & mutable_state or outputs & mutable_state:
            raise MirageError(f"Model Package node {node_id} buffer roles overlap")
        for collection in ("inputs", "outputs", "mutable_state"):
            for buffer_id in node[collection]:
                if buffer_id not in buffers:
                    raise MirageError(
                        f"Model Package node {node_id} references unknown buffer {buffer_id}"
                    )
        for buffer_id in node["inputs"]:
            consumers[str(buffer_id)].append(current)
        for buffer_id in node["mutable_state"]:
            if buffers[str(buffer_id)]["storage"] != "session-state":
                raise MirageError(
                    f"Model Package node {node_id} mutates non-session buffer {buffer_id}"
                )
            consumers[str(buffer_id)].append(current)
        for buffer_id in node["outputs"]:
            key = str(buffer_id)
            if buffers[key]["storage"] in {"input", "session-state"}:
                raise MirageError(
                    f"Model Package node {node_id} overwrites initialized buffer"
                )
            if key in producers:
                raise MirageError(
                    f"Model Package overlapping live writes to buffer {key}"
                )
            producers[key] = current
        for view_id in node["resident_views"]:
            if view_id not in operands:
                raise MirageError(
                    f"Model Package node {node_id} references unknown resident view {view_id}"
                )
            referenced_operands.add(str(view_id))

    output_ids = _parse_plan_outputs(root["outputs"], schema)
    for buffer_id in output_ids:
        if buffer_id not in buffers or buffers[buffer_id]["storage"] != "output":
            raise MirageError(f"Model Package output buffer is invalid: {buffer_id}")
        consumers[buffer_id].append(len(nodes))

    for buffer_id, buffer in buffers.items():
        initialized = buffer["storage"] in {"input", "session-state"}
        if initialized and buffer_id in producers:
            raise MirageError(
                f"Model Package initialized buffer has a producer: {buffer_id}"
            )
        if not initialized and buffer_id not in producers:
            raise MirageError(f"Model Package buffer has no producer: {buffer_id}")
        start = 0 if initialized else producers[buffer_id]
        uses = consumers[buffer_id]
        if not uses:
            raise MirageError(f"Model Package buffer is never consumed: {buffer_id}")
        if not initialized and min(uses) <= start:
            raise MirageError(
                f"Model Package buffer is used before definition: {buffer_id}"
            )
        through = max([start, *uses])
        if buffer["live_from"] != start or buffer["live_through"] != through:
            raise MirageError(f"Model Package buffer liveness differs: {buffer_id}")
        if through > len(nodes):
            raise MirageError(
                f"Model Package buffer liveness exceeds plan: {buffer_id}"
            )
    for node_id in ordered_ids:
        node = nodes[node_id]
        for buffer_id in node["inputs"]:
            producer = producers.get(str(buffer_id))
            if producer is None:
                continue
            producer_id = ordered_ids[producer]
            if producer_id not in dependency_ancestors[node_id]:
                raise MirageError(
                    f"Model Package node {node_id} does not depend on buffer "
                    f"producer {producer_id}"
                )
    if referenced_operands != set(operands):
        raise MirageError("Model Package resident operand reference closure differs")
    declared_outputs = {
        buffer_id
        for buffer_id, descriptor in buffers.items()
        if descriptor["storage"] == "output"
    }
    if set(output_ids) != declared_outputs:
        raise MirageError("Model Package output buffer closure differs")

    raw_domains = _array(root["routed_domains"], "plan.routed_domains", nonempty=False)
    domains: dict[str, dict[str, object]] = {}
    layer_ranges: dict[int, list[tuple[int, int]]] = {}
    domain_router_nodes: set[str] = set()
    domain_expert_nodes: set[str] = set()
    domain_fields = frozenset(
        (
            "domain_id",
            "layer_id",
            "router_node_id",
            "expert_node_id",
            "route_ids_buffer",
            "route_weights_buffer",
            "expert_id_start",
            "expert_count",
            "top_k",
            "expert_kernel_id",
            "expert_kernel_plugin_abi",
            "quantization_id",
        )
    )
    # Expert parallelism: a rank may execute only a contiguous owned subrange of
    # the domain its Router selects from. Both fields or neither; absent means
    # the whole domain is owned (every pre-EP Plan keeps its exact bytes).
    owned_fields = frozenset(("owned_expert_start", "owned_expert_count"))
    # Fixed routed rows (the DSpark drafter): the domain always routes `rows`
    # rows (= its route buffers' rows) whatever the step's token count is; absent
    # means the step's tokens, as every target Plan.
    rows_field = frozenset(("rows",))
    for index, raw_value in enumerate(raw_domains):
        location = f"plan.routed_domains[{index}]"
        present = (
            frozenset(raw_value) & owned_fields
            if isinstance(raw_value, dict)
            else frozenset()
        )
        if present and present != owned_fields:
            raise MirageError(
                f"Model Package {location} owned Expert range needs both fields"
            )
        fixed = (
            frozenset(raw_value) & rows_field if isinstance(raw_value, dict) else frozenset()
        )
        raw = _object(raw_value, location, domain_fields | present | fixed)
        domain_id = _string(raw["domain_id"], f"{location}.domain_id")
        if domain_id in domains:
            raise MirageError(f"Model Package duplicate routed domain: {domain_id}")
        layer_id = _u64(raw["layer_id"], f"{location}.layer_id")
        if layer_id > (1 << 32) - 1:
            raise MirageError(f"Model Package {location}.layer_id is out of range")
        router_id = _string(raw["router_node_id"], f"{location}.router_node_id")
        expert_id = _string(raw["expert_node_id"], f"{location}.expert_node_id")
        if router_id in domain_router_nodes or expert_id in domain_expert_nodes:
            raise MirageError(
                f"Model Package {location} reuses a routed node across domains"
            )
        domain_router_nodes.add(router_id)
        domain_expert_nodes.add(expert_id)
        route_ids = _string(raw["route_ids_buffer"], f"{location}.route_ids_buffer")
        route_weights = _string(
            raw["route_weights_buffer"], f"{location}.route_weights_buffer"
        )
        if router_id not in nodes or nodes[router_id]["node_kind"] != "router":
            raise MirageError(f"Model Package {location} Router node is invalid")
        if expert_id not in nodes or nodes[expert_id]["node_kind"] != "routed-expert":
            raise MirageError(f"Model Package {location} Expert node is invalid")
        if (
            router_id not in nodes[expert_id]["dependencies"]
            or route_ids not in nodes[router_id]["outputs"]
            or route_weights not in nodes[router_id]["outputs"]
            or route_ids not in nodes[expert_id]["inputs"]
            or route_weights not in nodes[expert_id]["inputs"]
        ):
            raise MirageError(f"Model Package {location} routed dataflow is incomplete")
        expert_start = _u64(raw["expert_id_start"], f"{location}.expert_id_start")
        expert_count = _u64(
            raw["expert_count"], f"{location}.expert_count", positive=True
        )
        if (
            _checked_add(expert_start, expert_count, f"{location}.Expert range")
            > 1 << 32
        ):
            raise MirageError(f"Model Package {location} Expert range exceeds uint32")
        expert_end = expert_start + expert_count
        for existing_start, existing_end in layer_ranges.setdefault(layer_id, []):
            if max(expert_start, existing_start) < min(expert_end, existing_end):
                raise MirageError(
                    f"Model Package {location} Expert range overlaps another domain"
                )
        layer_ranges[layer_id].append((expert_start, expert_end))
        top_k = _u64(raw["top_k"], f"{location}.top_k", positive=True)
        if top_k > expert_count:
            raise MirageError(f"Model Package {location}.top_k exceeds Expert domain")
        route_id_descriptor = buffers.get(route_ids)
        route_weight_descriptor = buffers.get(route_weights)
        if route_id_descriptor is None or route_weight_descriptor is None:
            raise MirageError(f"Model Package {location} routed buffer is unknown")
        if (
            route_id_descriptor["dtype"] != "int32"
            or route_id_descriptor["element_bytes"] != 4
            or route_weight_descriptor["dtype"] != "fp32"
            or route_weight_descriptor["element_bytes"] != 4
        ):
            raise MirageError(
                f"Model Package {location} routed scalar contract differs"
            )
        route_id_shape = route_id_descriptor["shape"]
        route_weight_shape = route_weight_descriptor["shape"]
        route_id_strides = route_id_descriptor["element_strides"]
        route_weight_strides = route_weight_descriptor["element_strides"]
        if (
            not isinstance(route_id_shape, list)
            or not isinstance(route_weight_shape, list)
            or not isinstance(route_id_strides, list)
            or not isinstance(route_weight_strides, list)
            or len(route_id_shape) != 2
            or len(route_weight_shape) != 2
            or route_id_shape != route_weight_shape
            or route_id_shape[1] != top_k
            or route_id_strides != [top_k, 1]
            or route_weight_strides != [top_k, 1]
        ):
            raise MirageError(
                f"Model Package {location} routed buffers are not dense [tokens, top_k]"
            )
        fixed_rows = 0
        if fixed:
            fixed_rows = _u64(raw["rows"], f"{location}.rows", positive=True)
            if fixed_rows != route_id_shape[0]:
                raise MirageError(
                    f"Model Package {location}.rows differs from its route buffers' rows"
                )
        expert_kernel_id = _string(
            raw["expert_kernel_id"], f"{location}.expert_kernel_id"
        )
        if expert_kernel_id != nodes[expert_id]["kernel_id"]:
            raise MirageError(f"Model Package {location} Expert Kernel ID differs")
        expert_abi = _u64(
            raw["expert_kernel_plugin_abi"],
            f"{location}.expert_kernel_plugin_abi",
            positive=True,
        )
        if expert_abi != identity.kernel_plugin_abi:
            raise MirageError(f"Model Package {location} Expert Plugin ABI differs")
        owned_start, owned_count = expert_start, expert_count
        if present:
            owned_start = _u64(
                raw["owned_expert_start"], f"{location}.owned_expert_start"
            )
            owned_count = _u64(
                raw["owned_expert_count"],
                f"{location}.owned_expert_count",
                positive=True,
            )
            if (
                owned_start < expert_start
                or _checked_add(owned_start, owned_count, f"{location}.owned range")
                > expert_end
            ):
                raise MirageError(
                    f"Model Package {location} owned Expert range leaves its domain"
                )
        domains[domain_id] = {
            "domain_id": domain_id,
            "layer_id": layer_id,
            "expert_id_start": expert_start,
            "expert_count": expert_count,
            "owned_expert_start": owned_start,
            "owned_expert_count": owned_count,
            "top_k": top_k,
            "rows": fixed_rows,
            "expert_kernel_id": expert_kernel_id,
            "quantization_id": _string(
                raw["quantization_id"], f"{location}.quantization_id"
            ),
        }
    router_nodes = {key for key, node in nodes.items() if node["node_kind"] == "router"}
    expert_nodes = {
        key for key, node in nodes.items() if node["node_kind"] == "routed-expert"
    }
    if {str(raw["router_node_id"]) for raw in raw_domains} != router_nodes:
        raise MirageError("Model Package Router node/domain closure differs")
    if {str(raw["expert_node_id"]) for raw in raw_domains} != expert_nodes:
        raise MirageError("Model Package Expert node/domain closure differs")

    summary = ModelPlanValidation(
        identity=identity,
        max_sessions=int(limits["max_sessions"]),
        max_positions=int(limits["max_positions"]),
        vocab_size=int(limits["vocab_size"]),
        node_count=len(nodes),
        buffer_count=len(buffers),
        resident_operand_count=len(operands),
        routed_domain_count=len(domains),
        resident_operand_bytes=resident_operand_bytes,
        logical_buffer_bytes=logical_bytes,
        input_buffer_bytes=storage_bytes["input"],
        scratch_buffer_bytes=storage_bytes["scratch"],
        session_state_bytes=storage_bytes["session-state"],
        output_buffer_bytes=storage_bytes["output"],
        maximum_workspace_bytes=maximum_workspace,
    )
    return summary, {
        "identity": identity,
        "buffers": buffers,
        "operands": operands,
        "nodes": nodes,
        "domains": domains,
        "limits": limits,
    }


def validate_model_plan(value: object) -> ModelPlanValidation:
    """Validate a complete model-independent execution plan (schema 1 or 2)."""
    return _validate_model_plan_internal(value)[0]


def _parse_resident_index(
    value: object,
) -> tuple[ModelIdentityV1, dict[str, Any]]:
    root = _object(
        value,
        "resident index",
        frozenset(
            (
                "schema_version",
                "package_kind",
                "compiler_id",
                "identity",
                "plan_sha256",
                "build_contract_sha256",
                "pack_relative_path",
                "pack_sha256",
                "alignment",
                "data_bytes",
                "padding_bytes",
                "pack_bytes",
                "views",
            )
        ),
    )
    if (
        _u64(root["schema_version"], "resident.schema_version", positive=True) != 1
        or root["package_kind"] != RESIDENT_PACKAGE_KIND_V1
    ):
        raise MirageError("unsupported Resident Package schema/kind")
    _string(root["compiler_id"], "resident.compiler_id")
    identity = _parse_identity(root["identity"], "resident.identity")
    _digest(root["plan_sha256"], "resident.plan_sha256")
    _digest(root["build_contract_sha256"], "resident.build_contract_sha256")
    _digest(root["pack_sha256"], "resident.pack_sha256")
    _safe_relative(root["pack_relative_path"], "resident.pack_relative_path")
    package_alignment = _power_of_two(root["alignment"], "resident.alignment")
    data_bytes = _u64(root["data_bytes"], "resident.data_bytes")
    padding_bytes = _u64(root["padding_bytes"], "resident.padding_bytes")
    pack_bytes = _u64(root["pack_bytes"], "resident.pack_bytes", positive=True)
    if (
        _checked_add(data_bytes, padding_bytes, "resident byte accounting")
        != pack_bytes
    ):
        raise MirageError("Resident Package byte accounting differs")
    raw_views = _array(root["views"], "resident.views")
    views: dict[str, dict[str, object]] = {}
    ranges: list[tuple[int, int, str]] = []
    view_fields = frozenset(
        (
            "view_id",
            "offset",
            "length",
            "dtype",
            "element_bytes",
            "shape",
            "element_strides",
            "alignment",
            "sha256",
            "sources",
            "source_set_sha256",
        )
    )
    computed_data = 0
    for index, raw_value in enumerate(raw_views):
        location = f"resident.views[{index}]"
        raw = _object(raw_value, location, view_fields)
        descriptor = _descriptor(
            {
                "view_id": raw["view_id"],
                "dtype": raw["dtype"],
                "element_bytes": raw["element_bytes"],
                "shape": raw["shape"],
                "element_strides": raw["element_strides"],
                "bytes": raw["length"],
            },
            location,
            identifier_field="view_id",
            fields=frozenset(
                (
                    "view_id",
                    "dtype",
                    "element_bytes",
                    "shape",
                    "element_strides",
                    "bytes",
                )
            ),
            with_element_strides=True,
        )
        view_id = str(descriptor["view_id"])
        if view_id in views:
            raise MirageError(f"Model Package duplicate Resident view ID: {view_id}")
        offset = _u64(raw["offset"], f"{location}.offset")
        length = int(descriptor["bytes"])
        view_alignment = _power_of_two(raw["alignment"], f"{location}.alignment")
        if view_alignment > package_alignment or offset % view_alignment:
            raise MirageError(f"Model Package {location} alignment differs")
        end = _checked_add(offset, length, f"{location}.range")
        if end > pack_bytes:
            raise MirageError(f"Model Package {location} exceeds Resident pack")
        # Generated operands have no source tensor; their config/generator
        # provenance is bound by build_contract_sha256 and their payload hash.
        raw_sources = _array(raw["sources"], f"{location}.sources", nonempty=False)
        sources: list[dict[str, object]] = []
        for source_index, raw_source in enumerate(raw_sources):
            source_location = f"{location}.sources[{source_index}]"
            source = _object(raw_source, source_location, _SOURCE_FIELDS)
            shard = _safe_relative(
                source["shard"], f"{source_location}.shard"
            ).as_posix()
            source_offset = _u64(source["offset"], f"{source_location}.offset")
            source_length = _u64(
                source["length"], f"{source_location}.length", positive=True
            )
            _checked_add(source_offset, source_length, f"{source_location}.range")
            sources.append(
                {
                    "name": _string(source["name"], f"{source_location}.name"),
                    "shard": shard,
                    "offset": source_offset,
                    "length": source_length,
                    "sha256": _digest(source["sha256"], f"{source_location}.sha256"),
                }
            )
        source_keys = [
            (
                str(item["name"]),
                str(item["shard"]),
                int(item["offset"]),
                int(item["length"]),
                str(item["sha256"]),
            )
            for item in sources
        ]
        if source_keys != sorted(source_keys) or len(set(source_keys)) != len(
            source_keys
        ):
            raise MirageError(f"Model Package {location}.sources are not canonical")
        source_set_sha256 = _digest(
            raw["source_set_sha256"], f"{location}.source_set_sha256"
        )
        if _canonical_sha256(sources) != source_set_sha256:
            raise MirageError(f"Model Package {location}.source_set_sha256 differs")
        descriptor.update(
            {
                "offset": offset,
                "length": length,
                "alignment": view_alignment,
                "sha256": _digest(raw["sha256"], f"{location}.sha256"),
                "sources": sources,
                "source_set_sha256": source_set_sha256,
            }
        )
        views[view_id] = descriptor
        ranges.append((offset, end, view_id))
        computed_data = _checked_add(computed_data, length, "resident data bytes")
    ordered = sorted(ranges)
    if ranges != ordered:
        raise MirageError("Resident Package views are not in physical order")
    for left, right in zip(ordered, ordered[1:]):
        if left[1] > right[0]:
            raise MirageError(
                f"Resident Package views overlap: {left[2]} and {right[2]}"
            )
    if computed_data != data_bytes:
        raise MirageError("Resident Package view bytes differ from data_bytes")
    return identity, {"root": root, "views": views, "pack_bytes": pack_bytes}


def _hash_reader_range(
    reader: BufferedPreadReader,
    offset: int,
    length: int,
    label: str,
) -> str:
    digest = hashlib.sha256()
    consumed = 0
    while consumed < length:
        payload = reader.read_exact(
            offset + consumed,
            min(8 * 1024 * 1024, length - consumed),
            label,
        )
        digest.update(payload)
        consumed += len(payload)
    return digest.hexdigest()


def verify_resident_package(root: Path) -> ResidentPackageVerification:
    """Verify a Resident Package index, complete pack, and every operand view."""
    package_root = root.expanduser().resolve()
    index_path = package_root / "index.json"
    payload, value = _read_json(index_path, "Resident index")
    identity, parsed = _parse_resident_index(value)
    raw = parsed["root"]
    pack_relative = _safe_relative(
        raw["pack_relative_path"], "resident.pack_relative_path"
    )
    pack_path = (package_root / pack_relative).resolve()
    if not pack_path.is_relative_to(package_root):
        raise MirageError("Resident Package data path escapes package")
    try:
        reader = BufferedPreadReader(pack_path)
    except FileNotFoundError as exc:
        raise MirageError(f"Resident Package data is missing: {pack_path}") from exc
    try:
        if reader.identity.size != parsed["pack_bytes"]:
            raise MirageError("Resident Package pack size differs")
        pack_sha = _hash_reader_range(
            reader, 0, parsed["pack_bytes"], "Resident Package verification"
        )
        if pack_sha != raw["pack_sha256"]:
            raise MirageError("Resident Package pack SHA-256 differs")
        views = parsed["views"]
        for view in views.values():
            observed = _hash_reader_range(
                reader,
                int(view["offset"]),
                int(view["length"]),
                f"Resident Package view {view['view_id']}",
            )
            if observed != view["sha256"]:
                raise MirageError(
                    f"Resident Package view SHA-256 differs: {view['view_id']}"
                )
    finally:
        reader.close()
    return ResidentPackageVerification(
        identity=identity,
        index_sha256=hashlib.sha256(payload).hexdigest(),
        pack_sha256=pack_sha,
        pack_bytes=parsed["pack_bytes"],
        view_count=len(views),
        verified_views=len(views),
    )


def _child(value: object, location: str, *, owner: bool) -> dict[str, object]:
    fields = {"relative_path", "index_sha256"}
    if owner:
        fields.add("owner")
    raw = _object(value, location, frozenset(fields))
    result: dict[str, object] = {
        "relative_path": _safe_relative(
            raw["relative_path"], f"{location}.relative_path"
        ),
        "index_sha256": _digest(raw["index_sha256"], f"{location}.index_sha256"),
    }
    if owner:
        result["owner"] = _string(raw["owner"], f"{location}.owner")
    return result


def _artifact(value: object, location: str) -> dict[str, object]:
    raw = _object(
        value,
        location,
        frozenset(("artifact_id", "role", "relative_path", "sha256", "bytes")),
    )
    return {
        "artifact_id": _string(raw["artifact_id"], f"{location}.artifact_id"),
        "role": _string(raw["role"], f"{location}.role"),
        "relative_path": _safe_relative(
            raw["relative_path"], f"{location}.relative_path"
        ),
        "sha256": _digest(raw["sha256"], f"{location}.sha256"),
        "bytes": _u64(raw["bytes"], f"{location}.bytes", positive=True),
    }


def _load_child(
    root: Path, child: dict[str, object], label: str
) -> tuple[Path, bytes, dict[str, Any]]:
    relative = child["relative_path"]
    assert isinstance(relative, Path)
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise MirageError(f"Model Package {label} escapes root")
    payload, value = _read_json(path, label)
    observed = hashlib.sha256(payload).hexdigest()
    if observed != child["index_sha256"]:
        raise MirageError(f"Model Package {label} child identity differs")
    return path, payload, value


def _parse_model_root(
    value: object,
) -> tuple[
    dict[str, object],
    ModelIdentityV1,
    dict[str, object],
    dict[str, object],
    list[dict[str, object]],
    list[dict[str, object]],
]:
    root_fields = {
        "schema_version",
        "package_kind",
        "compiler_id",
        "identity",
        "plan",
        "resident",
        "experts",
        "totals",
    }
    if isinstance(value, dict) and "artifacts" in value:
        root_fields.add("artifacts")
    # Optional: Plan operands this Package borrows from another Package of the
    # same process (the DSpark drafter's target embedding/head quarters). They
    # are absent from this Resident index; the activation binds them.
    if isinstance(value, dict) and "shared_operands" in value:
        root_fields.add("shared_operands")
    manifest = _object(
        value,
        "root index",
        frozenset(root_fields),
    )
    shared = manifest.get("shared_operands", [])
    if not isinstance(shared, list) or not shared and "shared_operands" in manifest:
        raise MirageError("Model Package root.shared_operands must be a non-empty array")
    shared_ids = [_string(item, f"root.shared_operands[{i}]") for i, item in enumerate(shared)]
    if len(set(shared_ids)) != len(shared_ids):
        raise MirageError("Model Package root contains duplicate shared operands")
    if (
        _u64(manifest["schema_version"], "root.schema_version", positive=True) != 1
        or manifest["package_kind"] != MODEL_PACKAGE_KIND_V1
    ):
        raise MirageError("unsupported Model Package root schema/kind")
    _string(manifest["compiler_id"], "root.compiler_id")
    identity = _parse_identity(manifest["identity"], "root.identity")
    plan_child = _child(manifest["plan"], "root.plan", owner=False)
    resident_child = _child(manifest["resident"], "root.resident", owner=False)
    raw_experts = _array(manifest["experts"], "root.experts", nonempty=False)
    expert_children = [
        _child(item, f"root.experts[{index}]", owner=True)
        for index, item in enumerate(raw_experts)
    ]
    raw_artifacts = _array(
        manifest.get("artifacts", []), "root.artifacts", nonempty=False
    )
    artifacts = [
        _artifact(item, f"root.artifacts[{index}]")
        for index, item in enumerate(raw_artifacts)
    ]
    if len({str(item["artifact_id"]) for item in artifacts}) != len(artifacts):
        raise MirageError("Model Package root contains duplicate artifact IDs")
    expert_owners = [str(item["owner"]) for item in expert_children]
    if len(set(expert_owners)) != len(expert_owners):
        raise MirageError("Model Package root contains duplicate Expert owners")
    child_paths = [
        str(plan_child["relative_path"]),
        str(resident_child["relative_path"]),
        *(str(item["relative_path"]) for item in expert_children),
        *(str(item["relative_path"]) for item in artifacts),
    ]
    if len(set(child_paths)) != len(child_paths):
        raise MirageError("Model Package root contains duplicate child paths")
    return manifest, identity, plan_child, resident_child, expert_children, artifacts


def describe_model_package_files(root: Path) -> tuple[ModelPackageFile, ...]:
    """Return the complete portable file set without reading pack payload bytes."""
    package_root = root.expanduser().resolve()
    index_path = package_root / "model.index.json"
    index_payload, value = _read_json(index_path, "root index")
    _manifest, identity, plan_child, resident_child, expert_children, artifacts = (
        _parse_model_root(value)
    )

    files = [
        ModelPackageFile(
            file_id="model-index",
            role="model-index",
            relative_path="model.index.json",
            sha256=hashlib.sha256(index_payload).hexdigest(),
            bytes=len(index_payload),
        )
    ]
    plan_path, plan_payload, plan_value = _load_child(
        package_root, plan_child, "execution plan"
    )
    plan_validation = validate_model_plan(plan_value)
    if plan_validation.identity != identity:
        raise MirageError("Model Package Plan identity differs from root")
    files.append(
        ModelPackageFile(
            file_id="plan",
            role="plan",
            relative_path=plan_path.relative_to(package_root).as_posix(),
            sha256=hashlib.sha256(plan_payload).hexdigest(),
            bytes=len(plan_payload),
        )
    )

    resident_path, resident_payload, resident_value = _load_child(
        package_root, resident_child, "Resident index"
    )
    if resident_path.name != "index.json":
        raise MirageError("Resident child must reference index.json")
    resident_identity, resident = _parse_resident_index(resident_value)
    if resident_identity != identity:
        raise MirageError("Model Package Resident identity differs from root")
    if resident["root"]["plan_sha256"] != hashlib.sha256(plan_payload).hexdigest():
        raise MirageError("Resident Package Plan identity differs")
    files.append(
        ModelPackageFile(
            file_id="resident-index",
            role="resident-index",
            relative_path=resident_path.relative_to(package_root).as_posix(),
            sha256=hashlib.sha256(resident_payload).hexdigest(),
            bytes=len(resident_payload),
        )
    )
    resident_pack_relative = _safe_relative(
        resident["root"]["pack_relative_path"],
        "resident.pack_relative_path",
    )
    resident_pack_path = (resident_path.parent / resident_pack_relative).resolve()
    if not resident_pack_path.is_relative_to(package_root):
        raise MirageError("Resident Package data path escapes Model Package")
    files.append(
        ModelPackageFile(
            file_id="resident-pack",
            role="resident-pack",
            relative_path=resident_pack_path.relative_to(package_root).as_posix(),
            sha256=str(resident["root"]["pack_sha256"]),
            bytes=int(resident["pack_bytes"]),
        )
    )

    for index, child in enumerate(expert_children):
        expert_path, expert_payload, expert = _load_child(
            package_root, child, f"Expert index {index}"
        )
        if expert_path.name != "index.json":
            raise MirageError("Expert child must reference index.json")
        if expert.get("owner") != child["owner"]:
            raise MirageError(f"Expert Package {index} owner differs from root")
        for field, expected in (
            ("model_id", identity.model_id),
            ("revision", identity.revision),
            ("source_layout_sha256", identity.source_layout_sha256),
            ("target_sm", identity.target_sm),
            ("kernel_plugin_abi", identity.kernel_plugin_abi),
        ):
            if expert.get(field) != expected:
                raise MirageError(f"Expert Package {index} {field} differs from root")
        pack_sha = _digest(
            expert.get("pack_sha256"), f"Expert Package {index}.pack_sha256"
        )
        pack_bytes = _u64(
            expert.get("pack_bytes"),
            f"Expert Package {index}.pack_bytes",
            positive=True,
        )
        expert_pack_path = (expert_path.parent / "experts.pack").resolve()
        if not expert_pack_path.is_relative_to(package_root):
            raise MirageError("Expert Package data path escapes Model Package")
        files.extend(
            (
                ModelPackageFile(
                    file_id=f"expert-index-{index}",
                    role="expert-index",
                    relative_path=expert_path.relative_to(package_root).as_posix(),
                    sha256=hashlib.sha256(expert_payload).hexdigest(),
                    bytes=len(expert_payload),
                ),
                ModelPackageFile(
                    file_id=f"expert-pack-{index}",
                    role="expert-pack",
                    relative_path=expert_pack_path.relative_to(package_root).as_posix(),
                    sha256=pack_sha,
                    bytes=pack_bytes,
                ),
            )
        )
    for artifact in artifacts:
        files.append(
            ModelPackageFile(
                file_id=f"artifact:{artifact['artifact_id']}",
                role=str(artifact["role"]),
                relative_path=str(artifact["relative_path"]),
                sha256=str(artifact["sha256"]),
                bytes=int(artifact["bytes"]),
            )
        )
    if len({item.file_id for item in files}) != len(files):
        raise MirageError("Model Package file IDs are not unique")
    if len({item.relative_path for item in files}) != len(files):
        raise MirageError("Model Package file paths are not unique")
    return tuple(files)


def describe_model_runtime_package(root: Path) -> ModelRuntimePackageDescriptor:
    """Load activation facts without rereading large pack payloads.

    The caller must separately require a valid Model Local Binding before using
    this descriptor to activate native resources.
    """
    package_root = root.expanduser().resolve()
    index_payload, value = _read_json(package_root / "model.index.json", "root index")
    manifest, identity, plan_child, resident_child, expert_children, _artifacts = (
        _parse_model_root(value)
    )
    _plan_path, plan_payload, plan_value = _load_child(
        package_root, plan_child, "execution plan"
    )
    plan_validation, plan = _validate_model_plan_internal(plan_value)
    if plan_validation.identity != identity:
        raise MirageError("Model Package Plan identity differs from root")
    resident_path, _resident_payload, resident_value = _load_child(
        package_root, resident_child, "Resident index"
    )
    resident_identity, resident = _parse_resident_index(resident_value)
    if resident_path.name != "index.json" or resident_identity != identity:
        raise MirageError("Model Package Resident identity differs from root")
    if resident["root"]["plan_sha256"] != hashlib.sha256(plan_payload).hexdigest():
        raise MirageError("Resident Package Plan identity differs")

    pool_state: dict[tuple[str, str], dict[str, object]] = {}
    expert_pack_bytes = 0
    expert_blocks = 0
    for index, child in enumerate(expert_children):
        expert_path, _expert_payload, expert = _load_child(
            package_root, child, f"Expert index {index}"
        )
        if expert_path.name != "index.json":
            raise MirageError("Expert child must reference index.json")
        for field, expected in (
            ("model_id", identity.model_id),
            ("revision", identity.revision),
            ("source_layout_sha256", identity.source_layout_sha256),
            ("target_sm", identity.target_sm),
            ("kernel_plugin_abi", identity.kernel_plugin_abi),
            ("owner", child["owner"]),
        ):
            if expert.get(field) != expected:
                raise MirageError(f"Expert Package {index} {field} differs from root")
        kernel_id = _string(
            expert.get("kernel_id"), f"Expert Package {index}.kernel_id"
        )
        quantization_id = _string(
            expert.get("quantization_id"),
            f"Expert Package {index}.quantization_id",
        )
        slot_bytes = _u64(
            expert.get("arena_slot_bytes"),
            f"Expert Package {index}.arena_slot_bytes",
            positive=True,
        )
        alignment = _power_of_two(
            expert.get("alignment"), f"Expert Package {index}.alignment"
        )
        if slot_bytes % alignment:
            raise MirageError(f"Expert Package {index} slot alignment differs")
        raw_quantization = expert.get("quantization")
        raw_workspace = expert.get("workspace")
        if not isinstance(raw_quantization, dict) or not isinstance(
            raw_workspace, dict
        ):
            raise MirageError(f"Expert Package {index} execution contract is invalid")
        workspace_bytes_per_token = _u64(
            raw_workspace.get("bytes_per_token"),
            f"Expert Package {index}.workspace.bytes_per_token",
        )
        workspace_max_tokens = _u64(
            raw_workspace.get("max_tokens"),
            f"Expert Package {index}.workspace.max_tokens",
            positive=True,
        )
        quantization_sha = hashlib.sha256(
            json.dumps(raw_quantization, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        workspace_sha = hashlib.sha256(
            json.dumps(raw_workspace, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        raw_blocks = _array(expert.get("blocks"), f"Expert Package {index}.blocks")
        package_blocks = len(raw_blocks)
        expert_blocks = _checked_add(
            expert_blocks, package_blocks, "Model Package Expert blocks"
        )
        expert_pack_bytes = _checked_add(
            expert_pack_bytes,
            _u64(
                expert.get("pack_bytes"),
                f"Expert Package {index}.pack_bytes",
                positive=True,
            ),
            "Model Package Expert pack bytes",
        )
        key = (kernel_id, quantization_id)
        contract = (
            slot_bytes,
            alignment,
            workspace_bytes_per_token,
            workspace_max_tokens,
            quantization_sha,
            workspace_sha,
        )
        existing = pool_state.get(key)
        if existing is None:
            pool_state[key] = {
                "contract": contract,
                "packages": 1,
                "blocks": package_blocks,
            }
        else:
            if existing["contract"] != contract:
                raise MirageError(
                    "Expert Packages sharing a Kernel/quantization ID are incompatible"
                )
            existing["packages"] = int(existing["packages"]) + 1
            existing["blocks"] = _checked_add(
                int(existing["blocks"]),
                package_blocks,
                "Model Package Expert pool blocks",
            )

    expected_pool_keys = {
        (str(domain["expert_kernel_id"]), str(domain["quantization_id"]))
        for domain in plan["domains"].values()
    }
    if set(pool_state) != expected_pool_keys:
        raise MirageError("Model Package Expert pool/domain closure differs")
    maximum_top_k: dict[tuple[str, str], int] = {}
    for domain in plan["domains"].values():
        key = (str(domain["expert_kernel_id"]), str(domain["quantization_id"]))
        maximum_top_k[key] = max(maximum_top_k.get(key, 0), int(domain["top_k"]))
    totals = _object(
        manifest["totals"],
        "root.totals",
        frozenset(
            (
                "resident_pack_bytes",
                "expert_pack_bytes",
                "expert_blocks",
                "expert_packages",
            )
        ),
    )
    expected_totals = {
        "resident_pack_bytes": int(resident["pack_bytes"]),
        "expert_pack_bytes": expert_pack_bytes,
        "expert_blocks": expert_blocks,
        "expert_packages": len(expert_children),
    }
    for field, expected in expected_totals.items():
        if _u64(totals[field], f"root.totals.{field}") != expected:
            raise MirageError(f"Model Package root total differs: {field}")
    pools = []
    for key in sorted(pool_state):
        kernel_id, quantization_id = key
        state = pool_state[key]
        contract = state["contract"]
        assert isinstance(contract, tuple)
        pools.append(
            ModelExpertPoolContract(
                kernel_id=kernel_id,
                quantization_id=quantization_id,
                arena_slot_bytes=int(contract[0]),
                alignment=int(contract[1]),
                package_count=int(state["packages"]),
                expert_block_count=int(state["blocks"]),
                maximum_top_k=maximum_top_k[key],
                workspace_bytes_per_token=int(contract[2]),
                workspace_max_tokens=int(contract[3]),
                quantization_sha256=str(contract[4]),
                workspace_sha256=str(contract[5]),
            )
        )
    return ModelRuntimePackageDescriptor(
        identity=identity,
        model_index_sha256=hashlib.sha256(index_payload).hexdigest(),
        plan=plan_validation,
        resident_pack_bytes=int(resident["pack_bytes"]),
        expert_pack_bytes=expert_pack_bytes,
        expert_block_count=expert_blocks,
        expert_pools=tuple(pools),
    )


def verify_model_package(
    root: Path, *, payload_hashes: bool = True
) -> ModelPackageVerification:
    """Verify one complete portable Model Package identity tree.

    ``payload_hashes=False`` checks every index, descriptor and closure rule but
    reads no pack/artifact payload; the caller must then prove payload content
    itself (for example by inheriting a verified binding of the same inode).
    """
    package_root = root.expanduser().resolve()
    index_payload, value = _read_json(package_root / "model.index.json", "root index")
    manifest, identity, plan_child, resident_child, expert_children, artifacts = (
        _parse_model_root(value)
    )

    _plan_path, plan_payload, plan_value = _load_child(
        package_root, plan_child, "execution plan"
    )
    plan_validation, plan = _validate_model_plan_internal(plan_value)
    if plan_validation.identity != identity:
        raise MirageError("Model Package Plan identity differs from root")

    resident_path, _resident_payload, resident_value = _load_child(
        package_root, resident_child, "Resident index"
    )
    if resident_path.name != "index.json":
        raise MirageError("Resident child must reference index.json")
    resident_identity, resident_parsed = _parse_resident_index(resident_value)
    if payload_hashes:
        resident_verification = verify_resident_package(resident_path.parent)
    else:
        resident_verification = ResidentPackageVerification(
            identity=resident_identity,
            index_sha256=str(resident_child["index_sha256"]),
            pack_sha256=str(resident_parsed["root"]["pack_sha256"]),
            pack_bytes=int(resident_parsed["pack_bytes"]),
            view_count=len(resident_parsed["views"]),
            verified_views=0,
        )
    if resident_verification.index_sha256 != resident_child["index_sha256"]:
        raise MirageError("Model Package Resident identity differs after verification")
    if resident_identity != identity:
        raise MirageError("Model Package Resident identity differs from root")
    plan_sha = hashlib.sha256(plan_payload).hexdigest()
    if resident_parsed["root"]["plan_sha256"] != plan_sha:
        raise MirageError("Resident Package Plan identity differs")
    plan_operands = plan["operands"]
    resident_views = resident_parsed["views"]
    # Shared operands (root.shared_operands) are Plan operands the activation
    # binds from another Package: outside this Resident closure, never a view.
    shared = {str(item) for item in manifest.get("shared_operands", [])}
    if shared & set(resident_views):
        raise MirageError("Model Package shared operand is also a Resident view")
    if not shared <= set(plan_operands):
        raise MirageError("Model Package shared operand is not a Plan operand")
    if set(plan_operands) != set(resident_views) | shared:
        raise MirageError("Plan/Resident view ID closure differs")
    for view_id, operand in plan_operands.items():
        if view_id in shared:
            continue
        view = resident_views[view_id]
        for field in (
            "dtype",
            "element_bytes",
            "shape",
            "element_strides",
            "bytes",
        ):
            resident_field = "length" if field == "bytes" else field
            if operand[field] != view[resident_field]:
                raise MirageError(f"Plan/Resident descriptor differs for {view_id}")

    key_contracts: dict[tuple[int, int], tuple[str, str]] = {}
    expert_pack_bytes = 0
    for index, child in enumerate(expert_children):
        path, payload, package = _load_child(
            package_root, child, f"Expert index {index}"
        )
        if path.name != "index.json":
            raise MirageError("Expert child must reference index.json")
        if payload_hashes:
            verification = verify_execution_package(path.parent)
            if verification.package_sha256 != hashlib.sha256(payload).hexdigest():
                raise MirageError("Expert Package verification identity differs")
        for field, expected in (
            ("model_id", identity.model_id),
            ("revision", identity.revision),
            ("source_layout_sha256", identity.source_layout_sha256),
            ("target_sm", identity.target_sm),
            ("kernel_plugin_abi", identity.kernel_plugin_abi),
            ("owner", child["owner"]),
        ):
            if package.get(field) != expected:
                raise MirageError(f"Expert Package {index} {field} differs from root")
        kernel_id = _string(
            package.get("kernel_id"), f"Expert Package {index}.kernel_id"
        )
        quantization_id = _string(
            package.get("quantization_id"), f"Expert Package {index}.quantization_id"
        )
        blocks = package.get("blocks")
        if not isinstance(blocks, list) or not all(
            isinstance(block, dict) for block in blocks
        ):
            raise MirageError(f"Expert Package {index} blocks are invalid")
        for block in blocks:
            key = (
                _u64(block.get("layer_id"), "Expert layer_id"),
                _u64(block.get("expert_id"), "Expert expert_id"),
            )
            if key in key_contracts:
                raise MirageError(f"duplicate Expert Key across Model Package: {key}")
            key_contracts[key] = (kernel_id, quantization_id)
        expert_pack_bytes = _checked_add(
            expert_pack_bytes,
            _u64(package.get("pack_bytes"), f"Expert Package {index}.pack_bytes"),
            "root Expert pack bytes",
        )

    for artifact in artifacts:
        path = (package_root / artifact["relative_path"]).resolve()
        if not path.is_relative_to(package_root):
            raise MirageError("Model Package artifact escapes root")
        if not payload_hashes:
            continue
        try:
            reader = BufferedPreadReader(path)
        except FileNotFoundError as exc:
            raise MirageError(f"Model Package artifact is missing: {path}") from exc
        try:
            if reader.identity.size != artifact["bytes"]:
                raise MirageError(
                    f"Model Package artifact size differs: {artifact['artifact_id']}"
                )
            observed = _hash_reader_range(
                reader,
                0,
                int(artifact["bytes"]),
                f"Model Package artifact {artifact['artifact_id']}",
            )
            reader.verify_unchanged()
        finally:
            reader.close()
        if observed != artifact["sha256"]:
            raise MirageError(
                f"Model Package artifact SHA-256 differs: {artifact['artifact_id']}"
            )

    domains_by_layer: dict[int, list[dict[str, object]]] = {}
    expected_block_count = 0
    for domain in plan["domains"].values():
        layer = int(domain["layer_id"])
        domains_by_layer.setdefault(layer, []).append(domain)
        expected_block_count = _checked_add(
            expected_block_count,
            int(domain["owned_expert_count"]),
            "Model Package routed Expert count",
        )
    if len(key_contracts) != expected_block_count:
        raise MirageError("Model Package routed Expert count differs")
    for (layer, expert_id), observed_contract in key_contracts.items():
        matches = []
        for domain in domains_by_layer.get(layer, []):
            start = int(domain["owned_expert_start"])
            end = start + int(domain["owned_expert_count"])
            if start <= expert_id < end:
                matches.append(domain)
        if len(matches) != 1:
            raise MirageError(
                "Model Package routed Expert domain/package closure differs"
            )
        domain = matches[0]
        expected_contract = (
            str(domain["expert_kernel_id"]),
            str(domain["quantization_id"]),
        )
        if observed_contract != expected_contract:
            raise MirageError("Model Package routed Expert contract differs")

    totals = _object(
        manifest["totals"],
        "root.totals",
        frozenset(
            (
                "resident_pack_bytes",
                "expert_pack_bytes",
                "expert_blocks",
                "expert_packages",
            )
        ),
    )
    expected_totals = {
        "resident_pack_bytes": resident_verification.pack_bytes,
        "expert_pack_bytes": expert_pack_bytes,
        "expert_blocks": len(key_contracts),
        "expert_packages": len(expert_children),
    }
    for field, expected in expected_totals.items():
        if _u64(totals[field], f"root.totals.{field}") != expected:
            raise MirageError(f"Model Package root total differs: {field}")
    return ModelPackageVerification(
        identity=identity,
        model_index_sha256=hashlib.sha256(index_payload).hexdigest(),
        plan_sha256=plan_sha,
        resident_index_sha256=resident_verification.index_sha256,
        resident_pack_bytes=resident_verification.pack_bytes,
        expert_package_count=len(expert_children),
        expert_block_count=len(key_contracts),
        expert_pack_bytes=expert_pack_bytes,
        plan_nodes=plan_validation.node_count,
        routed_domains=plan_validation.routed_domain_count,
        resident_views=resident_verification.view_count,
    )
