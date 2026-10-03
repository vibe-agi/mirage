"""Machine-local activation contract for a complete Mirage Model Runtime v1."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from .errors import MirageError
from .model_binding import (
    ModelBindingValidation,
    load_model_binding_receipt,
    validate_model_binding,
)
from .model_package import (
    ModelIdentityV1,
    ModelRuntimePackageDescriptor,
    describe_model_runtime_package,
    parse_model_identity,
)

MODEL_RUNTIME_ABI_V1 = "mirage-model-runtime-v1"
ACTIVATION_INTEGRITY_V1 = "verified-model-binding"
FAULT_INTEGRITY_MODES = frozenset(("retained-fd", "sha256"))
IO_MODES = frozenset(("direct-pread", "io-uring-direct"))
BUFFER_REGISTRATION_POLICIES = frozenset(("required", "preferred", "disabled"))
_U64_MAX = (1 << 64) - 1
MODEL_PAGE_TABLE_ENTRY_BYTES_V1 = 24


@dataclass(frozen=True)
class ModelActivationLimits:
    sessions: int
    positions: int
    cuda_uma_ceiling_bytes: int


@dataclass(frozen=True)
class ModelActivationPool:
    pool_id: str
    kernel_id: str
    quantization_id: str
    slots: int
    demand_slots: int
    prewarm_blocks: int
    # Expert store v2 (optional): streaming ring, owner filter, prewarm order.
    stream_slots: int = 0
    expert_id_range: tuple[int, int] | None = None
    prewarm_profile: Path | None = None


@dataclass(frozen=True)
class ModelActivationIo:
    mode: str
    queue_depth: int
    register_files: bool
    register_buffers: str


@dataclass(frozen=True)
class ModelActivationIntegrity:
    activation: str
    fault: str


@dataclass(frozen=True)
class ModelActivationManifest:
    schema_version: int
    runtime_abi: str
    target: ModelIdentityV1
    model_package_dir: Path
    binding_receipt: Path
    model_index_sha256: str
    limits: ModelActivationLimits
    expert_pools: tuple[ModelActivationPool, ...]
    io: ModelActivationIo
    integrity: ModelActivationIntegrity


@dataclass(frozen=True)
class ModelActivationBudget:
    resident_bytes: int
    per_session_buffer_bytes: int
    all_session_buffer_bytes: int
    per_session_workspace_bytes: int
    all_session_workspace_bytes: int
    expert_arena_bytes: int
    expert_workspace_bytes: int
    expert_page_table_bytes: int
    registered_io_buffer_bytes: int
    minimum_cuda_uma_bytes: int
    ceiling_bytes: int

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class ModelActivationValidation:
    identity: ModelIdentityV1
    binding: ModelBindingValidation
    package: ModelRuntimePackageDescriptor
    budget: ModelActivationBudget
    pool_ids: tuple[str, ...]
    required_queue_depth: int

    def to_dict(self) -> dict[str, object]:
        return {
            "identity": self.identity.to_dict(),
            "binding": self.binding.to_dict(),
            "package": self.package.to_dict(),
            "budget": self.budget.to_dict(),
            "pool_ids": list(self.pool_ids),
            "required_queue_depth": self.required_queue_depth,
        }


def _object(
    value: object,
    location: str,
    fields: frozenset[str],
    optional: frozenset[str] = frozenset(),
) -> dict[str, object]:
    if not isinstance(value, dict) or any(not isinstance(key, str) for key in value):
        raise MirageError(f"Model Activation {location} must be an object")
    keys = frozenset(value)
    missing = fields - keys
    unknown = keys - fields - optional
    if missing:
        raise MirageError(
            f"Model Activation {location} is missing: {', '.join(sorted(missing))}"
        )
    if unknown:
        raise MirageError(
            f"Model Activation {location} has unknown fields: "
            f"{', '.join(sorted(unknown))}"
        )
    return value


def _string(value: object, location: str) -> str:
    if not isinstance(value, str) or not value or "\x00" in value:
        raise MirageError(f"Model Activation {location} must be a string")
    return value


def _digest(value: object, location: str) -> str:
    result = _string(value, location)
    if len(result) != 64 or any(item not in "0123456789abcdef" for item in result):
        raise MirageError(f"Model Activation {location} must be a SHA-256")
    return result


def _u64(
    value: object,
    location: str,
    *,
    positive: bool = False,
    maximum: int = _U64_MAX,
) -> int:
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or value < (1 if positive else 0)
        or value > maximum
    ):
        raise MirageError(f"Model Activation {location} is outside range")
    return value


def _checked_add(left: int, right: int, location: str) -> int:
    if left > _U64_MAX - right:
        raise MirageError(f"Model Activation {location} overflows uint64")
    return left + right


def _checked_product(left: int, right: int, location: str) -> int:
    if left and right > _U64_MAX // left:
        raise MirageError(f"Model Activation {location} overflows uint64")
    return left * right


def _local_path(value: object, location: str, base: Path) -> Path:
    raw = _string(value, location)
    path = Path(raw).expanduser()
    if not path.is_absolute():
        path = base / path
    return path.resolve()


def parse_model_activation_manifest(
    value: object,
    *,
    base: Path,
) -> ModelActivationManifest:
    root = _object(
        value,
        "root",
        frozenset(
            (
                "schema_version",
                "runtime_abi",
                "target",
                "model_package_dir",
                "binding_receipt",
                "model_index_sha256",
                "limits",
                "expert_pools",
                "io",
                "integrity",
            )
        ),
    )
    schema = _u64(root["schema_version"], "schema_version", positive=True)
    runtime_abi = _string(root["runtime_abi"], "runtime_abi")
    if schema != 1 or runtime_abi != MODEL_RUNTIME_ABI_V1:
        raise MirageError("unsupported Model Activation schema/Runtime ABI")
    target = parse_model_identity(root["target"])

    raw_limits = _object(
        root["limits"],
        "limits",
        frozenset(("sessions", "positions", "cuda_uma_ceiling_bytes")),
    )
    limits = ModelActivationLimits(
        sessions=_u64(
            raw_limits["sessions"], "limits.sessions", positive=True, maximum=1 << 20
        ),
        positions=_u64(
            raw_limits["positions"],
            "limits.positions",
            positive=True,
            maximum=1 << 40,
        ),
        cuda_uma_ceiling_bytes=_u64(
            raw_limits["cuda_uma_ceiling_bytes"],
            "limits.cuda_uma_ceiling_bytes",
            positive=True,
        ),
    )

    raw_pools = root["expert_pools"]
    if not isinstance(raw_pools, list):
        raise MirageError("Model Activation expert_pools must be an array")
    pools: list[ModelActivationPool] = []
    pool_fields = frozenset(
        (
            "pool_id",
            "kernel_id",
            "quantization_id",
            "slots",
            "demand_slots",
            "prewarm_blocks",
        )
    )
    for index, raw_value in enumerate(raw_pools):
        location = f"expert_pools[{index}]"
        raw = _object(
            raw_value,
            location,
            pool_fields,
            frozenset(("stream_slots", "expert_id_range", "prewarm_profile")),
        )
        slots = _u64(raw["slots"], f"{location}.slots", positive=True, maximum=1 << 20)
        demand_slots = _u64(
            raw["demand_slots"],
            f"{location}.demand_slots",
            positive=True,
            maximum=1 << 10,
        )
        prewarm = _u64(
            raw["prewarm_blocks"],
            f"{location}.prewarm_blocks",
            maximum=1 << 20,
        )
        if demand_slots > slots or prewarm > slots:
            raise MirageError(f"Model Activation {location} slot policy is invalid")
        stream_slots = _u64(
            raw.get("stream_slots", 0), f"{location}.stream_slots", maximum=1 << 20
        )
        id_range = None
        if "expert_id_range" in raw:
            value = raw["expert_id_range"]
            if (
                not isinstance(value, list)
                or len(value) != 2
                or any(isinstance(item, bool) or not isinstance(item, int) for item in value)
                or not 0 <= value[0] < value[1] <= 1 << 32
            ):
                raise MirageError(
                    f"Model Activation {location}.expert_id_range must be [begin, end)"
                )
            id_range = (value[0], value[1])
        pools.append(
            ModelActivationPool(
                pool_id=_string(raw["pool_id"], f"{location}.pool_id"),
                kernel_id=_string(raw["kernel_id"], f"{location}.kernel_id"),
                quantization_id=_string(
                    raw["quantization_id"], f"{location}.quantization_id"
                ),
                slots=slots,
                demand_slots=demand_slots,
                prewarm_blocks=prewarm,
                stream_slots=stream_slots,
                expert_id_range=id_range,
                prewarm_profile=(
                    _local_path(raw["prewarm_profile"], f"{location}.prewarm_profile", base)
                    if "prewarm_profile" in raw
                    else None
                ),
            )
        )
    if len({pool.pool_id for pool in pools}) != len(pools):
        raise MirageError("Model Activation contains duplicate pool IDs")
    pool_keys = {(pool.kernel_id, pool.quantization_id) for pool in pools}
    if len(pool_keys) != len(pools):
        raise MirageError("Model Activation contains duplicate Expert pool contracts")

    raw_io = _object(
        root["io"],
        "io",
        frozenset(("mode", "queue_depth", "register_files", "register_buffers")),
    )
    io_mode = _string(raw_io["mode"], "io.mode")
    if io_mode not in IO_MODES:
        raise MirageError(f"unsupported Model Runtime I/O mode: {io_mode}")
    register_files = raw_io["register_files"]
    if not isinstance(register_files, bool):
        raise MirageError("Model Activation io.register_files must be boolean")
    if io_mode == "io-uring-direct" and not register_files:
        raise MirageError("io-uring-direct requires fixed-file registration")
    register_buffers = _string(raw_io["register_buffers"], "io.register_buffers")
    if register_buffers not in BUFFER_REGISTRATION_POLICIES:
        raise MirageError(
            f"unsupported Model Runtime buffer-registration policy: {register_buffers}"
        )
    io = ModelActivationIo(
        mode=io_mode,
        queue_depth=_u64(
            raw_io["queue_depth"],
            "io.queue_depth",
            positive=True,
            maximum=1 << 15,
        ),
        register_files=register_files,
        register_buffers=register_buffers,
    )

    raw_integrity = _object(
        root["integrity"],
        "integrity",
        frozenset(("activation", "fault")),
    )
    activation_integrity = _string(raw_integrity["activation"], "integrity.activation")
    fault_integrity = _string(raw_integrity["fault"], "integrity.fault")
    if activation_integrity != ACTIVATION_INTEGRITY_V1:
        raise MirageError(
            f"unsupported Model Activation integrity mode: {activation_integrity}"
        )
    if fault_integrity not in FAULT_INTEGRITY_MODES:
        raise MirageError(f"unsupported Expert Fault integrity mode: {fault_integrity}")
    return ModelActivationManifest(
        schema_version=1,
        runtime_abi=runtime_abi,
        target=target,
        model_package_dir=_local_path(
            root["model_package_dir"], "model_package_dir", base
        ),
        binding_receipt=_local_path(root["binding_receipt"], "binding_receipt", base),
        model_index_sha256=_digest(root["model_index_sha256"], "model_index_sha256"),
        limits=limits,
        expert_pools=tuple(pools),
        io=io,
        integrity=ModelActivationIntegrity(
            activation=activation_integrity,
            fault=fault_integrity,
        ),
    )


def load_model_activation_manifest(path: Path) -> ModelActivationManifest:
    """Load a strict Model Activation Manifest v1."""
    manifest_path = path.expanduser().resolve()

    def reject_duplicate_fields(pairs: list[tuple[str, object]]) -> dict[str, object]:
        result: dict[str, object] = {}
        for key, item in pairs:
            if key in result:
                raise MirageError(
                    f"Model Activation contains duplicate JSON field: {key}"
                )
            result[key] = item
        return result

    try:
        value = json.loads(
            manifest_path.read_bytes(), object_pairs_hook=reject_duplicate_fields
        )
    except FileNotFoundError as exc:
        raise MirageError(
            f"Model Activation Manifest is missing: {manifest_path}"
        ) from exc
    except json.JSONDecodeError as exc:
        raise MirageError(f"invalid Model Activation Manifest: {exc.msg}") from exc
    return parse_model_activation_manifest(value, base=manifest_path.parent)


def validate_model_activation(
    manifest: ModelActivationManifest,
) -> ModelActivationValidation:
    """Validate a complete activation and budget before native allocation."""
    receipt = load_model_binding_receipt(manifest.binding_receipt)
    binding = validate_model_binding(
        manifest.model_package_dir,
        receipt,
        expected_model_index_sha256=manifest.model_index_sha256,
    )
    package = describe_model_runtime_package(manifest.model_package_dir)
    if package.model_index_sha256 != manifest.model_index_sha256:
        raise MirageError("Model Activation Package identity differs")
    if package.identity != manifest.target:
        raise MirageError("Model Activation Target identity differs from package")
    if manifest.limits.sessions > package.plan.max_sessions:
        raise MirageError("Model Activation sessions exceed compiled Plan")
    if manifest.limits.positions > package.plan.max_positions:
        raise MirageError("Model Activation positions exceed compiled Plan")

    policies = {
        (pool.kernel_id, pool.quantization_id): pool for pool in manifest.expert_pools
    }
    contracts = {
        (pool.kernel_id, pool.quantization_id): pool for pool in package.expert_pools
    }
    if set(policies) != set(contracts):
        raise MirageError("Model Activation Expert pool closure differs")
    arena_bytes = 0
    # ModelRuntime requires RoutedExpertPluginV1. Its workspace is the Plan's
    # per-session allocation below; PackageRuntime allocates per-slot workspace
    # only for the standalone legacy Expert Plugin path. Keep the v1 ledger
    # field, but do not charge this model activation for absent allocations.
    expert_workspace_bytes = 0
    required_queue_depth = 0
    for key, contract in contracts.items():
        policy = policies[key]
        if policy.demand_slots < manifest.limits.sessions:
            raise MirageError(
                f"Model Activation pool {policy.pool_id} demand slots cannot cover sessions"
            )
        if policy.slots < contract.maximum_top_k:
            raise MirageError(
                f"Model Activation pool {policy.pool_id} cannot fit one Top-K demand"
            )
        if max(policy.slots, policy.stream_slots) > contract.expert_block_count:
            raise MirageError(
                f"Model Activation pool {policy.pool_id} has excess Arena slots"
            )
        # One Arena: LRU cache slots plus the streaming ring.
        arena_bytes = _checked_add(
            arena_bytes,
            _checked_product(
                policy.slots + policy.stream_slots,
                contract.arena_slot_bytes,
                f"pool {policy.pool_id} Arena bytes",
            ),
            "Expert Arena bytes",
        )
        required_queue_depth = max(
            required_queue_depth,
            min(policy.slots + policy.stream_slots, 1 << 16),
        )
    if manifest.io.queue_depth < required_queue_depth:
        raise MirageError("Model Activation I/O queue cannot cover one demand wave")

    page_table_bytes = _checked_product(
        package.expert_block_count,
        MODEL_PAGE_TABLE_ENTRY_BYTES_V1,
        "Expert Page Table bytes",
    )
    # v1 direct I/O targets the registered Expert Arena itself. A future staged
    # I/O mode must add its buffers to the manifest and this checked budget.
    registered_io_buffer_bytes = 0

    session_buffers = _checked_product(
        package.plan.logical_buffer_bytes,
        manifest.limits.sessions,
        "all-session buffer bytes",
    )
    session_workspaces = _checked_product(
        package.plan.maximum_workspace_bytes,
        manifest.limits.sessions,
        "all-session workspace bytes",
    )
    minimum = _checked_add(
        package.resident_pack_bytes,
        session_buffers,
        "minimum CUDA/UMA bytes",
    )
    minimum = _checked_add(minimum, session_workspaces, "minimum CUDA/UMA bytes")
    minimum = _checked_add(minimum, arena_bytes, "minimum CUDA/UMA bytes")
    minimum = _checked_add(minimum, expert_workspace_bytes, "minimum CUDA/UMA bytes")
    minimum = _checked_add(minimum, page_table_bytes, "minimum CUDA/UMA bytes")
    minimum = _checked_add(
        minimum, registered_io_buffer_bytes, "minimum CUDA/UMA bytes"
    )
    if minimum > manifest.limits.cuda_uma_ceiling_bytes:
        raise MirageError("Model Activation minimum allocation exceeds ceiling")
    return ModelActivationValidation(
        identity=package.identity,
        binding=binding,
        package=package,
        budget=ModelActivationBudget(
            resident_bytes=package.resident_pack_bytes,
            per_session_buffer_bytes=package.plan.logical_buffer_bytes,
            all_session_buffer_bytes=session_buffers,
            per_session_workspace_bytes=package.plan.maximum_workspace_bytes,
            all_session_workspace_bytes=session_workspaces,
            expert_arena_bytes=arena_bytes,
            expert_workspace_bytes=expert_workspace_bytes,
            expert_page_table_bytes=page_table_bytes,
            registered_io_buffer_bytes=registered_io_buffer_bytes,
            minimum_cuda_uma_bytes=minimum,
            ceiling_bytes=manifest.limits.cuda_uma_ceiling_bytes,
        ),
        pool_ids=tuple(sorted(pool.pool_id for pool in manifest.expert_pools)),
        required_queue_depth=required_queue_depth,
    )
