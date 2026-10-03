"""Machine-local Runtime Activation manifests and offline validation."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

from .block_store import load_local_binding_receipt
from .errors import MirageError
from .io_reader import LocalFileIdentity
from .model import ExpertKey

RUNTIME_ABI_V1 = "mirage-package-runtime-v1"
PACKAGE_ROLE_ROUTED_EXPERTS = "routed-experts"
IO_MODES = frozenset(("direct-pread", "io-uring-direct"))
BUFFER_REGISTRATION_POLICIES = frozenset(("required", "preferred", "disabled"))
ACTIVATION_INTEGRITY_MODES = frozenset(("verified-local-binding",))
FAULT_INTEGRITY_MODES = frozenset(("retained-fd", "sha256"))


@dataclass(frozen=True)
class ActivationTarget:
    model_id: str
    revision: str
    source_layout_sha256: str
    target_sm: str


@dataclass(frozen=True)
class ActivationPackage:
    role: str
    owner: str
    package_dir: Path
    binding_receipt: Path
    package_sha256: str


@dataclass(frozen=True)
class ActivationArena:
    slots: int
    demand_slots: int
    # Expert store v2: scan-resistant streaming ring, owner filter [begin, end).
    stream_slots: int = 0
    expert_id_range: tuple[int, int] | None = None


@dataclass(frozen=True)
class ActivationIo:
    mode: str
    queue_depth: int
    prewarm_blocks: int
    register_files: bool
    register_buffers: str
    prewarm_profile: Path | None = None


@dataclass(frozen=True)
class ActivationIntegrity:
    activation: str
    fault: str


@dataclass(frozen=True)
class ActivationManifest:
    schema_version: int
    runtime_abi: str
    target: ActivationTarget
    packages: tuple[ActivationPackage, ...]
    arena: ActivationArena
    io: ActivationIo
    integrity: ActivationIntegrity


@dataclass(frozen=True)
class ActivationValidation:
    package_count: int
    expert_count: int
    owners: tuple[str, ...]
    kernel_ids: tuple[str, ...]
    arena_slot_bytes: int
    package_sha256: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        value = asdict(self)
        value["owners"] = list(self.owners)
        value["kernel_ids"] = list(self.kernel_ids)
        value["package_sha256"] = list(self.package_sha256)
        return value


def _object(
    value: object,
    location: str,
    required: frozenset[str],
    optional: frozenset[str] = frozenset(),
) -> dict[str, object]:
    if not isinstance(value, dict) or any(not isinstance(key, str) for key in value):
        raise MirageError(f"Activation Manifest {location} must be an object")
    keys = frozenset(value)
    missing = required - keys
    unknown = keys - required - optional
    if missing:
        raise MirageError(
            f"Activation Manifest {location} is missing: {', '.join(sorted(missing))}"
        )
    if unknown:
        raise MirageError(
            f"Activation Manifest {location} has unknown fields: "
            f"{', '.join(sorted(unknown))}"
        )
    return value


def _string(value: object, location: str, *, allow_empty: bool = False) -> str:
    if not isinstance(value, str) or (not allow_empty and not value):
        raise MirageError(f"Activation Manifest {location} must be a string")
    if "\x00" in value:
        raise MirageError(f"Activation Manifest {location} contains NUL")
    return value


def _digest(value: object, location: str) -> str:
    result = _string(value, location)
    if len(result) != 64 or any(item not in "0123456789abcdef" for item in result):
        raise MirageError(
            f"Activation Manifest {location} must be a lowercase SHA-256"
        )
    return result


def _positive_integer(value: object, location: str, maximum: int) -> int:
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or value <= 0
        or value > maximum
    ):
        raise MirageError(f"Activation Manifest {location} is out of range")
    return value


def expert_id_range(value: object, location: str) -> tuple[int, int]:
    """Owner filter [begin, end) of Expert IDs, both within [0, 2**32]."""
    if (
        not isinstance(value, list)
        or len(value) != 2
        or any(isinstance(item, bool) or not isinstance(item, int) for item in value)
        or not 0 <= value[0] < value[1] <= 1 << 32
    ):
        raise MirageError(f"Activation Manifest {location} must be [begin, end)")
    return (value[0], value[1])


def _local_path(value: object, location: str, base: Path) -> Path:
    raw = _string(value, location)
    candidate = Path(raw).expanduser()
    if not candidate.is_absolute():
        candidate = base / candidate
    return candidate.resolve()


def parse_activation_manifest(value: object, *, base: Path) -> ActivationManifest:
    root = _object(
        value,
        "root",
        frozenset(
            (
                "schema_version",
                "runtime_abi",
                "target",
                "packages",
                "arena",
                "io",
                "integrity",
            )
        ),
    )
    if (
        isinstance(root["schema_version"], bool)
        or not isinstance(root["schema_version"], int)
        or root["schema_version"] != 1
    ):
        raise MirageError("Activation Manifest schema_version must be 1")
    runtime_abi = _string(root["runtime_abi"], "runtime_abi")
    if runtime_abi != RUNTIME_ABI_V1:
        raise MirageError(f"unsupported Runtime ABI: {runtime_abi}")

    raw_target = _object(
        root["target"],
        "target",
        frozenset(("model_id", "revision", "source_layout_sha256", "target_sm")),
    )
    target = ActivationTarget(
        model_id=_string(raw_target["model_id"], "target.model_id"),
        revision=_string(
            raw_target["revision"], "target.revision", allow_empty=True
        ),
        source_layout_sha256=_digest(
            raw_target["source_layout_sha256"], "target.source_layout_sha256"
        ),
        target_sm=_string(raw_target["target_sm"], "target.target_sm"),
    )

    raw_packages = root["packages"]
    if not isinstance(raw_packages, list) or not raw_packages:
        raise MirageError("Activation Manifest packages must be a non-empty array")
    packages: list[ActivationPackage] = []
    seen_identities: set[str] = set()
    for index, raw_value in enumerate(raw_packages):
        location = f"packages[{index}]"
        raw = _object(
            raw_value,
            location,
            frozenset(
                (
                    "role",
                    "owner",
                    "package_dir",
                    "binding_receipt",
                    "package_sha256",
                )
            ),
        )
        role = _string(raw["role"], f"{location}.role")
        if role != PACKAGE_ROLE_ROUTED_EXPERTS:
            raise MirageError(f"unsupported Activation Package role: {role}")
        package_sha256 = _digest(
            raw["package_sha256"], f"{location}.package_sha256"
        )
        if package_sha256 in seen_identities:
            raise MirageError("Activation Manifest repeats a Package Identity")
        seen_identities.add(package_sha256)
        packages.append(
            ActivationPackage(
                role=role,
                owner=_string(raw["owner"], f"{location}.owner"),
                package_dir=_local_path(
                    raw["package_dir"], f"{location}.package_dir", base
                ),
                binding_receipt=_local_path(
                    raw["binding_receipt"], f"{location}.binding_receipt", base
                ),
                package_sha256=package_sha256,
            )
        )

    raw_arena = _object(
        root["arena"],
        "arena",
        frozenset(("slots", "demand_slots")),
        frozenset(("stream_slots", "expert_id_range")),
    )
    stream_slots = raw_arena.get("stream_slots", 0)
    if (
        isinstance(stream_slots, bool)
        or not isinstance(stream_slots, int)
        or not 0 <= stream_slots <= 1 << 20
    ):
        raise MirageError("Activation Manifest arena.stream_slots is out of range")
    arena = ActivationArena(
        slots=_positive_integer(raw_arena["slots"], "arena.slots", 1 << 20),
        demand_slots=_positive_integer(
            raw_arena["demand_slots"], "arena.demand_slots", 1 << 10
        ),
        stream_slots=stream_slots,
        expert_id_range=(
            expert_id_range(raw_arena["expert_id_range"], "arena.expert_id_range")
            if "expert_id_range" in raw_arena
            else None
        ),
    )
    raw_io = _object(
        root["io"],
        "io",
        frozenset(
            (
                "mode",
                "queue_depth",
                "prewarm_blocks",
                "register_files",
                "register_buffers",
            )
        ),
        frozenset(("prewarm_profile",)),
    )
    io_mode = _string(raw_io["mode"], "io.mode")
    if io_mode not in IO_MODES:
        raise MirageError(f"unsupported Runtime I/O mode: {io_mode}")
    register_files = raw_io["register_files"]
    if not isinstance(register_files, bool):
        raise MirageError("Activation Manifest io.register_files must be boolean")
    register_buffers = _string(raw_io["register_buffers"], "io.register_buffers")
    if register_buffers not in BUFFER_REGISTRATION_POLICIES:
        raise MirageError(
            f"unsupported registered-buffer policy: {register_buffers}"
        )
    if io_mode == "io-uring-direct" and not register_files:
        raise MirageError("io-uring-direct requires fixed-file registration")
    prewarm_blocks = raw_io["prewarm_blocks"]
    if (
        isinstance(prewarm_blocks, bool)
        or not isinstance(prewarm_blocks, int)
        or prewarm_blocks < 0
        or prewarm_blocks > arena.slots
    ):
        raise MirageError("Activation Manifest io.prewarm_blocks is out of range")
    io = ActivationIo(
        mode=io_mode,
        queue_depth=_positive_integer(
            raw_io["queue_depth"], "io.queue_depth", 1 << 15
        ),
        prewarm_blocks=prewarm_blocks,
        register_files=register_files,
        register_buffers=register_buffers,
        prewarm_profile=(
            _local_path(raw_io["prewarm_profile"], "io.prewarm_profile", base)
            if "prewarm_profile" in raw_io
            else None
        ),
    )

    raw_integrity = _object(
        root["integrity"],
        "integrity",
        frozenset(("activation", "fault")),
    )
    activation_integrity = _string(
        raw_integrity["activation"], "integrity.activation"
    )
    fault_integrity = _string(raw_integrity["fault"], "integrity.fault")
    if activation_integrity not in ACTIVATION_INTEGRITY_MODES:
        raise MirageError(
            f"unsupported activation integrity mode: {activation_integrity}"
        )
    if fault_integrity not in FAULT_INTEGRITY_MODES:
        raise MirageError(f"unsupported Fault integrity mode: {fault_integrity}")
    integrity = ActivationIntegrity(activation_integrity, fault_integrity)
    return ActivationManifest(
        schema_version=1,
        runtime_abi=runtime_abi,
        target=target,
        packages=tuple(packages),
        arena=arena,
        io=io,
        integrity=integrity,
    )


def load_activation_manifest(path: Path) -> ActivationManifest:
    manifest_path = path.expanduser().resolve()
    try:
        value = json.loads(manifest_path.read_bytes())
    except FileNotFoundError as exc:
        raise MirageError(f"Activation Manifest is missing: {manifest_path}") from exc
    except json.JSONDecodeError as exc:
        raise MirageError(f"invalid Activation Manifest: {exc.msg}") from exc
    return parse_activation_manifest(value, base=manifest_path.parent)


def _index_string(value: dict[str, object], field: str) -> str:
    raw = value.get(field)
    if not isinstance(raw, str) or not raw:
        raise MirageError(f"Execution Package index {field} must be a string")
    return raw


def _index_integer(
    value: dict[str, object], field: str, *, positive: bool = False
) -> int:
    raw = value.get(field)
    if (
        isinstance(raw, bool)
        or not isinstance(raw, int)
        or raw < (1 if positive else 0)
    ):
        raise MirageError(f"Execution Package index {field} is out of range")
    return raw


def validate_activation_inputs(
    manifest: ActivationManifest,
) -> ActivationValidation:
    """Validate package-set identity and topology without reading Expert payloads."""
    experts: set[ExpertKey] = set()
    owners: set[str] = set()
    kernel_ids: set[str] = set()
    package_identities: list[str] = []
    common_contract: tuple[object, ...] | None = None
    arena_slot_bytes = 0

    for package in manifest.packages:
        index_path = package.package_dir / "index.json"
        try:
            index_payload = index_path.read_bytes()
            index = json.loads(index_payload)
        except FileNotFoundError as exc:
            raise MirageError(f"Execution Package index is missing: {index_path}") from exc
        except json.JSONDecodeError as exc:
            raise MirageError(f"invalid Execution Package index: {exc.msg}") from exc
        index_schema = index.get("schema_version") if isinstance(index, dict) else None
        if (
            not isinstance(index, dict)
            or isinstance(index_schema, bool)
            or index_schema != 1
        ):
            raise MirageError("unsupported Execution Package index schema")
        index_sha256 = hashlib.sha256(index_payload).hexdigest()
        if index_sha256 != package.package_sha256:
            raise MirageError("Activation Package Identity differs from its index")

        owner = _index_string(index, "owner")
        if owner != package.owner:
            raise MirageError("Activation Package owner differs from its index")
        expected_target = (
            ("model_id", manifest.target.model_id),
            ("revision", manifest.target.revision),
            ("source_layout_sha256", manifest.target.source_layout_sha256),
            ("target_sm", manifest.target.target_sm),
        )
        for field, expected in expected_target:
            raw = index.get(field)
            if raw != expected:
                raise MirageError(
                    f"Activation Target {field} differs from package {owner}"
                )

        alignment = _index_integer(index, "alignment", positive=True)
        pack_gap_bytes = _index_integer(index, "pack_gap_bytes")
        slot_bytes = _index_integer(index, "arena_slot_bytes", positive=True)
        pack_bytes = _index_integer(index, "pack_bytes", positive=True)
        if (
            alignment & (alignment - 1)
            or slot_bytes % alignment
            or pack_gap_bytes % alignment
        ):
            raise MirageError("Execution Package alignment contract is invalid")
        quantization = index.get("quantization")
        workspace = index.get("workspace")
        if not isinstance(quantization, dict) or not isinstance(workspace, dict):
            raise MirageError("Execution Package execution contract is incomplete")
        kernel_plugin_abi = index.get("kernel_plugin_abi")
        if isinstance(kernel_plugin_abi, bool) or kernel_plugin_abi != 1:
            raise MirageError("unsupported Execution Package Kernel Plugin ABI")
        quantization_id = _index_string(index, "quantization_id")
        kernel_id = _index_string(index, "kernel_id")
        _index_string(index, "scope")
        contract = (
            _index_string(index, "package_kind"),
            _index_string(index, "source_manifest_sha256"),
            _index_string(index, "config_sha256"),
            slot_bytes,
            alignment,
            kernel_id,
            quantization_id,
            json.dumps(quantization, sort_keys=True, separators=(",", ":")),
            json.dumps(workspace, sort_keys=True, separators=(",", ":")),
        )
        if common_contract is None:
            common_contract = contract
            arena_slot_bytes = slot_bytes
        elif contract != common_contract:
            raise MirageError("Execution Packages have incompatible kernel contracts")

        receipt = load_local_binding_receipt(package.binding_receipt)
        expected_receipt = {
            "package_kind": _index_string(index, "package_kind"),
            "index_sha256": index_sha256,
            "model_id": manifest.target.model_id,
            "revision": manifest.target.revision,
            "layout_sha256": manifest.target.source_layout_sha256,
            "owner": owner,
            "pack_sha256": _index_string(index, "pack_sha256"),
        }
        for field, expected in expected_receipt.items():
            if getattr(receipt, field) != expected:
                raise MirageError(f"Local Binding has stale {field}")
        if not receipt.content_verified:
            raise MirageError("Local Binding did not verify package content")
        relative_pack = Path(receipt.pack_relative_path)
        if relative_pack.is_absolute() or ".." in relative_pack.parts:
            raise MirageError("Local Binding pack path escapes its package")
        pack_path = (package.package_dir / relative_pack).resolve()
        if not pack_path.is_relative_to(package.package_dir.resolve()):
            raise MirageError("Local Binding pack path escapes its package")
        try:
            observed_file = LocalFileIdentity.from_stat(pack_path.stat())
        except FileNotFoundError as exc:
            raise MirageError(f"bound package file is missing: {pack_path}") from exc
        if observed_file != receipt.file:
            raise MirageError("Local Binding has stale local file identity")
        if observed_file.size != pack_bytes:
            raise MirageError("bound package file size differs from its index")

        raw_blocks = index.get("blocks")
        if not isinstance(raw_blocks, list) or not raw_blocks:
            raise MirageError("Execution Package blocks must be a non-empty array")
        declared_data_bytes = _index_integer(index, "data_bytes")
        declared_padding_bytes = _index_integer(index, "padding_bytes")
        previous_end = 0
        computed_data_bytes = 0
        computed_padding_bytes = 0
        for block_index, raw_block in enumerate(raw_blocks):
            if not isinstance(raw_block, dict):
                raise MirageError(
                    f"Execution Package block {block_index} must be an object"
                )
            key = ExpertKey(
                _index_integer(raw_block, "layer_id"),
                _index_integer(raw_block, "expert_id"),
            )
            if key in experts:
                raise MirageError(f"duplicate Expert Key across packages: {key}")
            block_owner = raw_block.get("owner")
            if block_owner != owner:
                raise MirageError("Execution Expert Block owner differs from package")
            offset = _index_integer(raw_block, "pack_offset")
            useful = _index_integer(raw_block, "useful_bytes", positive=True)
            stored = _index_integer(raw_block, "stored_bytes", positive=True)
            padding = _index_integer(raw_block, "padding_bytes")
            if (
                offset % alignment
                or stored % alignment
                or useful + padding != stored
                or (block_index != 0 and offset != previous_end + pack_gap_bytes)
                or offset + stored > pack_bytes
                or stored != slot_bytes
            ):
                raise MirageError("Execution Expert Block range is invalid")
            computed_data_bytes += useful
            computed_padding_bytes += (
                offset if block_index == 0 else pack_gap_bytes
            ) + padding
            previous_end = offset + stored
            experts.add(key)
        if (
            previous_end != pack_bytes
            or computed_data_bytes != declared_data_bytes
            or computed_padding_bytes != declared_padding_bytes
            or computed_data_bytes + computed_padding_bytes != pack_bytes
        ):
            raise MirageError("Execution Package aggregate byte accounting differs")
        owners.add(owner)
        kernel_ids.add(kernel_id)
        package_identities.append(index_sha256)

    if manifest.arena.expert_id_range is not None:
        begin, end = manifest.arena.expert_id_range
        experts = {key for key in experts if begin <= key.expert_id < end}
        if not experts:
            raise MirageError("Activation owner filter admits no Expert Block")
    if manifest.arena.slots < 1:
        raise MirageError("Activation Arena has no slots")
    if max(manifest.arena.slots, manifest.arena.stream_slots) > len(experts):
        raise MirageError("Activation Arena has more slots than Expert pages")
    if manifest.arena.stream_slots:
        per_layer: dict[int, int] = {}
        for key in experts:
            per_layer[key.layer_id] = per_layer.get(key.layer_id, 0) + 1
        if manifest.arena.stream_slots < max(per_layer.values()):
            raise MirageError(
                "stream_slots must hold every admitted Expert of one layer"
            )
    if manifest.io.queue_depth < min(
        manifest.arena.slots + manifest.arena.stream_slots, 1 << 16
    ):
        raise MirageError("I/O queue depth cannot cover one Arena demand wave")
    return ActivationValidation(
        package_count=len(manifest.packages),
        expert_count=len(experts),
        owners=tuple(sorted(owners)),
        kernel_ids=tuple(sorted(kernel_ids)),
        arena_slot_bytes=arena_slot_bytes,
        package_sha256=tuple(sorted(package_identities)),
    )
