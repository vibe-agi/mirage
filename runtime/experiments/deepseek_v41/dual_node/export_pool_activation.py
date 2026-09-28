"""Export a qualified DeepSeek V4.1 Expert Pool activation without copying weights.

The source is the frozen, numerically-qualified C16 Model Activation.  The
output contains only a standalone PackageRuntime activation, one LocalBinding
receipt per selected owner, and an export receipt.  Expert indexes and packs
remain in the source Model Package and are referenced by absolute path.

Examples:
  python3 -B export_pool_activation.py SOURCE/activation.json OUTPUT \
    --owner worker --slots 96
  python3 -B export_pool_activation.py SOURCE/activation.json OUTPUT \
    --owner head --owner worker --slots 96
  python3 -B export_pool_activation.py --self-test
"""

from __future__ import annotations

import argparse
from contextlib import ExitStack
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import stat
import sys
import tempfile

REPO = Path(__file__).resolve().parents[4]
sys.path[:0] = [
    str(REPO / "src"),
    str(REPO / "runtime/backends/deepgemm_aot/tools"),
]

from aot_freeze_support import publish_staging_directory
from mirage.activation import parse_activation_manifest, validate_activation_inputs
from mirage.block_store import LocalBindingReceipt
from mirage.io_reader import BufferedPreadReader, LocalFileIdentity
from mirage.model_activation import parse_model_activation_manifest
from mirage.model_binding import ModelBindingFile, ModelLocalBindingReceipt
from mirage.model_package import _parse_model_root, validate_model_plan
from mirage.package import _BLOCK_FIELDS, _PACKAGE_FIELDS


MODEL = "deepseek-ai/DeepSeek-V4.1-Flash"
REVISION = "dba1be0a40aa45a94ad051997016db3960a90277"
LAYOUT_SHA256 = "e5ac58cfa405c414404f6109b2cee84fa1ce7a7d65b089d9e450854066128c6b"
TARGET_SM = "sm_121"
QUALIFIED_MODEL_INDEX_SHA256 = (
    "90c67ffaee4dc922dd78a21831ea8534569c94445bdd49487a60a2bc9f62fffa"
)
QUALIFICATION_RECEIPT_SHA256 = (
    "078d3d8c7deeba6b17e3aac235935b655cc9390bbd3c4e4e77274fe3c1df860e"
)
PLAN_SHA256 = "2f0d11756f932344b7e4c99058e0bf7b6f6900e95ceb701d219ec4cef4e1423a"
KERNEL_ID = "deepseek_v41.fp4_routed_expert.v1"
QUANTIZATION_ID = "fp4-e2m1-ue8m0-group32-v1"
LAYOUT_ID = "deepseek-v41-full-tp2-prefill-c16-serial-m1-v1"
BLOCK_BYTES = 18_800_640
PACK_BYTES = 144_388_915_200
LAYERS = 40
EXPERTS = 384
OWNER_EXPERTS = 192
TOP_K = 6
TOKENS = 16
MINIMUM_SLOTS = TOKENS * TOP_K
MAXIMUM_METADATA_BYTES = 128 * 1024**2
HASH_CHUNK_BYTES = 8 * 1024**2
OWNERS = ("head", "worker")
OWNER_START = {"head": 0, "worker": OWNER_EXPERTS}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError("DeepSeek Pool export: " + message)


def sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def canonical_json(value: object) -> bytes:
    return (json.dumps(value, allow_nan=False, indent=2, sort_keys=True) + "\n").encode()


def strict_json(payload: bytes, label: str) -> dict[str, object]:
    def pairs(items: list[tuple[str, object]]) -> dict[str, object]:
        result: dict[str, object] = {}
        for name, value in items:
            require(name not in result, f"{label} contains duplicate JSON field {name}")
            result[name] = value
        return result

    def constant(value: str) -> object:
        raise ValueError(f"DeepSeek Pool export: {label} contains {value}")

    try:
        value = json.loads(
            payload,
            object_pairs_hook=pairs,
            parse_constant=constant,
        )
    except json.JSONDecodeError as error:
        raise ValueError(
            f"DeepSeek Pool export: invalid {label}: {error.msg}"
        ) from error
    require(isinstance(value, dict), f"{label} root must be an object")
    return value


def _absolute(path: Path) -> Path:
    return Path(os.path.abspath(path.expanduser()))


def _manifest_path(value: dict[str, object], field: str, base: Path) -> Path:
    raw = value.get(field)
    require(
        isinstance(raw, str) and raw and "\0" not in raw,
        f"source Model Activation {field} is invalid",
    )
    path = Path(raw).expanduser()
    return _absolute(path if path.is_absolute() else base / path)


def _directory(path: Path, label: str) -> Path:
    absolute = _absolute(path)
    try:
        observed = absolute.lstat()
    except FileNotFoundError as error:
        raise ValueError(f"DeepSeek Pool export: {label} is missing: {absolute}") from error
    require(stat.S_ISDIR(observed.st_mode), f"{label} must be a non-symlink directory")
    return absolute


def _verify_path(reader: BufferedPreadReader) -> None:
    reader.verify_unchanged()
    try:
        observed = reader.path.lstat()
    except FileNotFoundError as error:
        raise ValueError(
            f"DeepSeek Pool export: retained path vanished: {reader.path}"
        ) from error
    require(stat.S_ISREG(observed.st_mode), f"retained path is not regular: {reader.path}")
    require(
        LocalFileIdentity.from_stat(observed) == reader.identity,
        f"retained FD/path identity changed: {reader.path}",
    )


def _open_reader(
    stack: ExitStack,
    path: Path,
    *,
    label: str,
    maximum_bytes: int | None = None,
) -> BufferedPreadReader:
    absolute = _absolute(path)
    try:
        before = absolute.lstat()
    except FileNotFoundError as error:
        raise ValueError(f"DeepSeek Pool export: {label} is missing: {absolute}") from error
    require(stat.S_ISREG(before.st_mode), f"{label} must be a non-symlink regular file")
    reader = BufferedPreadReader(absolute)
    stack.callback(reader.close)
    require(
        LocalFileIdentity.from_stat(before) == reader.identity,
        f"{label} changed while opening",
    )
    if maximum_bytes is not None:
        require(
            0 < reader.identity.size <= maximum_bytes,
            f"{label} size is outside the metadata bound",
        )
    _verify_path(reader)
    return reader


def _read_metadata(
    stack: ExitStack,
    path: Path,
    *,
    label: str,
    expected_sha256: str | None = None,
) -> tuple[BufferedPreadReader, bytes, dict[str, object]]:
    reader = _open_reader(
        stack,
        path,
        label=label,
        maximum_bytes=MAXIMUM_METADATA_BYTES,
    )
    payload = reader.read_exact(0, reader.identity.size, label)
    _verify_path(reader)
    if expected_sha256 is not None:
        require(sha256(payload) == expected_sha256, f"{label} SHA-256 differs")
    return reader, payload, strict_json(payload, label)


def _inside(root: Path, relative: Path, label: str) -> Path:
    require(
        not relative.is_absolute() and ".." not in relative.parts,
        f"{label} path is not relative",
    )
    path = _absolute(root / relative)
    require(path.is_relative_to(root), f"{label} escapes the Model Package")
    cursor = root
    for component in relative.parts[:-1]:
        cursor /= component
        try:
            observed = cursor.lstat()
        except FileNotFoundError as error:
            raise ValueError(
                f"DeepSeek Pool export: {label} parent is missing: {cursor}"
            ) from error
        require(
            stat.S_ISDIR(observed.st_mode),
            f"{label} parent must be a non-symlink directory: {cursor}",
        )
    return path


def _binding_record(
    records: dict[str, ModelBindingFile],
    relative_path: str,
    *,
    role: str,
    digest: str,
    size: int,
) -> ModelBindingFile:
    try:
        record = records[relative_path]
    except KeyError as error:
        raise ValueError(
            "DeepSeek Pool export: source ModelBinding omits " + relative_path
        ) from error
    require(
        (record.role, record.content_sha256, record.content_bytes)
        == (role, digest, size),
        f"source ModelBinding portable fact differs: {relative_path}",
    )
    return record


def _validate_plan(value: dict[str, object]) -> None:
    checked = validate_model_plan(value)
    require(
        checked.identity.model_id == MODEL
        and checked.identity.revision == REVISION
        and checked.identity.source_layout_sha256 == LAYOUT_SHA256
        and checked.identity.target_sm == TARGET_SM
        and checked.identity.kernel_plugin_abi == 1
        and checked.max_sessions == 1
        and checked.routed_domain_count == LAYERS,
        "qualified C16 Plan identity/capacity differs",
    )
    domains = value.get("routed_domains")
    require(
        isinstance(domains, list) and len(domains) == LAYERS,
        "Plan must contain 40 routed domains",
    )
    for layer, domain in enumerate(domains):
        require(isinstance(domain, dict), f"Plan routed domain {layer} is invalid")
        require(
            domain.get("layer_id") == layer
            and domain.get("expert_id_start") == 0
            and domain.get("expert_count") == EXPERTS
            and domain.get("top_k") == TOP_K
            and domain.get("expert_kernel_id") == KERNEL_ID
            and domain.get("expert_kernel_plugin_abi") == 1
            and domain.get("quantization_id") == QUANTIZATION_ID,
            f"Plan routed domain {layer} differs from the qualified Top-6 contract",
        )


def _validate_owner_index(value: dict[str, object], owner: str) -> tuple[str, int]:
    require(frozenset(value) == _PACKAGE_FIELDS, f"{owner} index fields differ from schema v1")
    require(
        value.get("schema_version") == 1
        and value.get("package_kind") == "mirage-expert-execution-package"
        and value.get("model_id") == MODEL
        and value.get("revision") == REVISION
        and value.get("source_layout_sha256") == LAYOUT_SHA256
        and value.get("owner") == owner
        and value.get("target_sm") == TARGET_SM
        and value.get("kernel_id") == KERNEL_ID
        and value.get("kernel_plugin_abi") == 1
        and value.get("quantization_id") == QUANTIZATION_ID,
        f"{owner} index identity/Plugin contract differs",
    )
    require(
        value.get("quantization")
        == {
            "method": "fp4",
            "weight": "e2m1-packed",
            "scale": "e8m0",
            "group_size": 32,
            "online_repack": False,
        },
        f"{owner} FP4 quantization contract differs",
    )
    require(
        value.get("workspace")
        == {
            "bytes_per_token": 52_480,
            "max_tokens": TOKENS,
            "layout_id": LAYOUT_ID,
            "native_receipt_sha256": QUALIFICATION_RECEIPT_SHA256,
        },
        f"{owner} C16 workspace/qualification contract differs",
    )
    require(
        value.get("alignment") == 4096
        and value.get("pack_gap_bytes") == 0
        and value.get("arena_slot_bytes") == BLOCK_BYTES
        and value.get("pack_bytes") == PACK_BYTES,
        f"{owner} pack geometry differs",
    )
    pack_digest = value.get("pack_sha256")
    require(
        isinstance(pack_digest, str)
        and len(pack_digest) == 64
        and all(character in "0123456789abcdef" for character in pack_digest),
        f"{owner} pack SHA-256 is invalid",
    )
    blocks = value.get("blocks")
    require(
        isinstance(blocks, list) and len(blocks) == LAYERS * OWNER_EXPERTS,
        f"{owner} index must contain 7,680 Expert Blocks",
    )
    expected = {
        (layer, expert)
        for layer in range(LAYERS)
        for expert in range(OWNER_START[owner], OWNER_START[owner] + OWNER_EXPERTS)
    }
    actual: set[tuple[int, int]] = set()
    for block_index, block in enumerate(blocks):
        require(
            isinstance(block, dict) and frozenset(block) == _BLOCK_FIELDS,
            f"{owner} block {block_index} fields differ from schema v1",
        )
        layer = block.get("layer_id")
        expert = block.get("expert_id")
        require(
            type(layer) is int and type(expert) is int and block.get("owner") == owner,
            f"{owner} block {block_index} identity differs",
        )
        key = (layer, expert)
        require(key not in actual, f"{owner} index repeats Expert {key}")
        actual.add(key)
    require(actual == expected, f"{owner} Expert ownership is not its contiguous 192-ID half")
    return pack_digest, PACK_BYTES


def _verify_pack(
    reader: BufferedPreadReader,
    *,
    owner: str,
    expected_sha256: str,
    expected_bytes: int,
    source_record: ModelBindingFile,
    metadata_identity_closed: bool,
) -> tuple[str, int]:
    require(reader.identity.size == expected_bytes, f"{owner} pack extent differs")
    if metadata_identity_closed and reader.identity == source_record.file:
        _verify_path(reader)
        return "inherited-same-model-binding-fd", 0

    print(
        f"{owner}: verifying {expected_bytes} bytes through the current retained FD",
        file=sys.stderr,
        flush=True,
    )
    digest = hashlib.sha256()
    offset = 0
    next_report = 16 * 1024**3
    while offset < expected_bytes:
        payload = reader.read_exact(
            offset,
            min(HASH_CHUNK_BYTES, expected_bytes - offset),
            f"{owner} migrated Expert pack verification",
        )
        digest.update(payload)
        offset += len(payload)
        if offset >= next_report and offset < expected_bytes:
            print(
                f"{owner}: verified {offset}/{expected_bytes} bytes",
                file=sys.stderr,
                flush=True,
            )
            next_report += 16 * 1024**3
    require(digest.hexdigest() == expected_sha256, f"{owner} pack SHA-256 differs")
    _verify_path(reader)
    return "full-current-fd-sha256", offset


def _write_json(path: Path, value: dict[str, object]) -> bytes:
    payload = canonical_json(value)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        require(stream.write(payload) == len(payload), f"short write: {path}")
        stream.flush()
        os.fsync(stream.fileno())
    return payload


def _selected_owners(raw: list[str] | None) -> tuple[str, ...]:
    if raw is None:
        return OWNERS
    require(len(raw) == len(set(raw)), "--owner may not be repeated")
    return tuple(owner for owner in OWNERS if owner in raw)


def export(
    source_activation: Path,
    output: Path,
    owners: tuple[str, ...],
    slots: int,
) -> dict[str, object]:
    require(owners and set(owners) <= set(OWNERS), "owner selection is invalid")
    require(
        type(slots) is int and MINIMUM_SLOTS <= slots <= len(owners) * LAYERS * OWNER_EXPERTS,
        f"slots must be {MINIMUM_SLOTS}..{len(owners) * LAYERS * OWNER_EXPERTS}",
    )

    source_path = _absolute(source_activation)
    output_parent = output.expanduser().absolute().parent.resolve(strict=True)
    output_path = output_parent / output.name
    require(output.name not in ("", ".", ".."), "output name is invalid")
    require(not os.path.lexists(output_path), "output must be a new directory")

    stage: Path | None = None
    try:
        with ExitStack() as stack:
            activation_reader, activation_raw, activation_value = _read_metadata(
                stack, source_path, label="source Model Activation"
            )
            source = parse_model_activation_manifest(
                activation_value, base=source_path.parent
            )
            require(
                source.model_index_sha256 == QUALIFIED_MODEL_INDEX_SHA256
                and source.target.model_id == MODEL
                and source.target.revision == REVISION
                and source.target.source_layout_sha256 == LAYOUT_SHA256
                and source.target.target_sm == TARGET_SM
                and source.target.kernel_plugin_abi == 1,
                "source is not the frozen qualified DeepSeek C16 Model Activation",
            )
            require(
                len(source.expert_pools) == 1
                and source.expert_pools[0].kernel_id == KERNEL_ID
                and source.expert_pools[0].quantization_id == QUANTIZATION_ID
                and source.limits.sessions == 1,
                "source Model Activation pool/session contract differs",
            )

            package_root = _directory(
                _manifest_path(activation_value, "model_package_dir", source_path.parent),
                "source Model Package directory",
            )
            require(
                package_root.resolve(strict=True) == source.model_package_dir,
                "source Model Package path parsing differs",
            )
            require(
                not output_path.is_relative_to(package_root),
                "output cannot be created inside the source Model Package",
            )

            binding_path = _manifest_path(
                activation_value, "binding_receipt", source_path.parent
            )
            binding_reader, binding_raw, binding_value = _read_metadata(
                stack,
                binding_path,
                label="source ModelBinding",
            )
            binding = ModelLocalBindingReceipt.from_dict(binding_value)
            require(
                binding.content_verified
                and binding.model_index_sha256 == QUALIFIED_MODEL_INDEX_SHA256,
                "source ModelBinding is not the verified qualified root",
            )
            records = {item.relative_path: item for item in binding.files}

            root_reader, root_raw, root_value = _read_metadata(
                stack,
                package_root / "model.index.json",
                label="qualified Model root",
                expected_sha256=QUALIFIED_MODEL_INDEX_SHA256,
            )
            root_record = _binding_record(
                records,
                "model.index.json",
                role="model-index",
                digest=QUALIFIED_MODEL_INDEX_SHA256,
                size=len(root_raw),
            )
            (
                root,
                root_identity,
                plan_child,
                _resident_child,
                expert_children,
                _artifacts,
            ) = _parse_model_root(root_value)
            require(root_identity == source.target, "Model root/Activation identity differs")
            require(
                root.get("totals", {}).get("expert_pack_bytes") == 2 * PACK_BYTES
                and root.get("totals", {}).get("expert_blocks") == 2 * LAYERS * OWNER_EXPERTS
                and root.get("totals", {}).get("expert_packages") == 2,
                "qualified root Expert totals differ",
            )
            children = {str(child["owner"]): child for child in expert_children}
            require(set(children) == set(OWNERS), "qualified root owner closure differs")

            plan_relative = plan_child["relative_path"]
            require(isinstance(plan_relative, Path), "qualified Plan path is invalid")
            require(plan_child["index_sha256"] == PLAN_SHA256, "qualified Plan identity differs")
            plan_path = _inside(package_root, plan_relative, "Plan")
            plan_reader, plan_raw, plan_value = _read_metadata(
                stack,
                plan_path,
                label="qualified C16 Plan",
                expected_sha256=PLAN_SHA256,
            )
            plan_record = _binding_record(
                records,
                plan_relative.as_posix(),
                role="plan",
                digest=PLAN_SHA256,
                size=len(plan_raw),
            )
            _validate_plan(plan_value)

            qualification_path = source_path.parent / "qualification-receipt.json"
            qualification_observed = qualification_path.is_file()
            qualification_reader: BufferedPreadReader | None = None
            if qualification_observed:
                qualification_reader, _qualification_raw, qualification = _read_metadata(
                    stack,
                    qualification_path,
                    label="C16 qualification receipt",
                    expected_sha256=QUALIFICATION_RECEIPT_SHA256,
                )
                require(
                    qualification.get("kind")
                    == "deepseek-v41-prefill-c16-native-canonical-qualified"
                    and qualification.get("model_id") == MODEL
                    and qualification.get("revision") == REVISION
                    and qualification.get("target_sm") == TARGET_SM
                    and qualification.get("token_capacity") == TOKENS
                    and qualification.get("deterministic_canonical_execution_qualified") is True
                    and qualification.get("complete_model_executed") is True
                    and qualification.get("complete_model_numeric_qualified") is True,
                    "C16 qualification receipt contract differs",
                )

            metadata_readers = [activation_reader, binding_reader, root_reader, plan_reader]
            metadata_identity_closed = (
                root_reader.identity == root_record.file
                and plan_reader.identity == plan_record.file
            )
            owner_rows: list[dict[str, object]] = []
            activation_packages: list[dict[str, object]] = []
            local_bindings: dict[str, LocalBindingReceipt] = {}
            pack_readers: dict[str, BufferedPreadReader] = {}
            package_dirs: dict[str, Path] = {}

            for owner in owners:
                child = children[owner]
                relative = child["relative_path"]
                require(isinstance(relative, Path), f"{owner} index path is invalid")
                index_sha = child["index_sha256"]
                require(isinstance(index_sha, str), f"{owner} index SHA-256 is invalid")
                index_path = _inside(package_root, relative, f"{owner} index")
                index_reader, index_raw, index = _read_metadata(
                    stack,
                    index_path,
                    label=f"{owner} Expert index",
                    expected_sha256=index_sha,
                )
                metadata_readers.append(index_reader)
                index_record = _binding_record(
                    records,
                    relative.as_posix(),
                    role="expert-index",
                    digest=index_sha,
                    size=len(index_raw),
                )
                pack_sha, pack_bytes = _validate_owner_index(index, owner)
                package_dir = _directory(
                    index_path.parent, f"{owner} Expert Package directory"
                )
                package_dirs[owner] = package_dir
                pack_path = _absolute(package_dir / "experts.pack")
                require(pack_path.is_relative_to(package_dir), f"{owner} pack escapes its package")
                pack_relative = pack_path.relative_to(package_root).as_posix()
                pack_record = _binding_record(
                    records,
                    pack_relative,
                    role="expert-pack",
                    digest=pack_sha,
                    size=pack_bytes,
                )
                pack_reader = _open_reader(stack, pack_path, label=f"{owner} Expert pack")
                pack_readers[owner] = pack_reader
                mode, bytes_read = _verify_pack(
                    pack_reader,
                    owner=owner,
                    expected_sha256=pack_sha,
                    expected_bytes=pack_bytes,
                    source_record=pack_record,
                    metadata_identity_closed=(
                        metadata_identity_closed
                        and index_reader.identity == index_record.file
                    ),
                )
                receipt = LocalBindingReceipt(
                    schema_version=1,
                    package_kind=str(index["package_kind"]),
                    index_sha256=index_sha,
                    model_id=MODEL,
                    revision=REVISION,
                    layout_sha256=LAYOUT_SHA256,
                    owner=owner,
                    pack_relative_path="experts.pack",
                    pack_sha256=pack_sha,
                    content_verified=True,
                    reader_mode=pack_reader.mode,
                    resolved_path=str(pack_path),
                    file=pack_reader.identity,
                )
                local_bindings[owner] = receipt
                activation_packages.append(
                    {
                        "role": "routed-experts",
                        "owner": owner,
                        "package_dir": str(package_dir),
                        "binding_receipt": f"bindings/{owner}.json",
                        "package_sha256": index_sha,
                    }
                )
                owner_rows.append(
                    {
                        "owner": owner,
                        "expert_id_start": OWNER_START[owner],
                        "expert_count": OWNER_EXPERTS,
                        "layers": LAYERS,
                        "blocks": LAYERS * OWNER_EXPERTS,
                        "package_dir": str(package_dir),
                        "index_sha256": index_sha,
                        "pack_sha256": pack_sha,
                        "pack_bytes": pack_bytes,
                        "verification": mode,
                        "pack_bytes_read": bytes_read,
                        "file": asdict(pack_reader.identity),
                    }
                )

            activation = {
                "schema_version": 1,
                "runtime_abi": "mirage-package-runtime-v1",
                "target": {
                    "model_id": MODEL,
                    "revision": REVISION,
                    "source_layout_sha256": LAYOUT_SHA256,
                    "target_sm": TARGET_SM,
                },
                "packages": activation_packages,
                "arena": {"slots": slots, "demand_slots": 1},
                "io": {
                    "mode": "direct-pread",
                    "queue_depth": slots,
                    "prewarm_blocks": 0,
                    "register_files": False,
                    "register_buffers": "disabled",
                },
                "integrity": {
                    "activation": "verified-local-binding",
                    "fault": "retained-fd",
                },
            }

            stage = Path(
                tempfile.mkdtemp(
                    prefix=f".{output_path.name}.staging-", dir=output_path.parent
                )
            )
            for owner, receipt in local_bindings.items():
                _write_json(stage / "bindings" / f"{owner}.json", receipt.to_dict())
            activation_payload = _write_json(stage / "activation.json", activation)
            admitted = validate_activation_inputs(
                parse_activation_manifest(activation, base=stage)
            )
            require(
                admitted.expert_count == len(owners) * LAYERS * OWNER_EXPERTS
                and admitted.owners == tuple(sorted(owners))
                and admitted.kernel_ids == (KERNEL_ID,)
                and admitted.arena_slot_bytes == BLOCK_BYTES,
                "standalone PackageRuntime activation validation differs",
            )
            export_receipt = {
                "schema_version": 1,
                "kind": "deepseek-v41-qualified-pool-activation-export",
                "source_activation": str(source_path),
                "source_activation_sha256": sha256(activation_raw),
                "source_model_binding": str(binding_path),
                "source_model_binding_sha256": sha256(binding_raw),
                "qualified_model_index_sha256": QUALIFIED_MODEL_INDEX_SHA256,
                "qualified_plan_sha256": PLAN_SHA256,
                "qualification_receipt_sha256": QUALIFICATION_RECEIPT_SHA256,
                "qualification_receipt_observed": qualification_observed,
                "owners": owner_rows,
                "slots": slots,
                "activation_sha256": sha256(activation_payload),
                "activation_validation": admitted.to_dict(),
                "package_payloads_copied": False,
                "package_payloads_repacked": False,
                "package_payload_bytes_written": 0,
                "runtime_executed": False,
            }
            _write_json(stage / "export-receipt.json", export_receipt)

            for reader in metadata_readers:
                _verify_path(reader)
            if qualification_reader is not None:
                _verify_path(qualification_reader)
            _directory(package_root, "source Model Package directory")
            for owner in owners:
                _directory(package_dirs[owner], f"{owner} Expert Package directory")
                pack_reader = pack_readers[owner]
                _verify_path(pack_reader)
                require(
                    pack_reader.identity == local_bindings[owner].file,
                    f"{owner} LocalBinding identity changed",
                )
            require(not os.path.lexists(output_path), "output appeared during export")
            publish_staging_directory(stage, output_path)
            stage = None
            return {"output": str(output_path), **export_receipt}
    except BaseException:
        if stage is not None:
            print(
                "DeepSeek Pool export failed; private stage retained: " + str(stage),
                file=sys.stderr,
            )
        raise


def self_test() -> dict[str, object]:
    with tempfile.TemporaryDirectory(prefix="mirage-dsv41-pool-export-test-") as raw:
        root = Path(raw)
        payload = (b"deepseek-v41-pool-binding\0" * 4096) + b"tail"
        original = root / "original.pack"
        original.write_bytes(payload)
        first = BufferedPreadReader(original)
        try:
            source = ModelBindingFile(
                file_id="expert-pack-1",
                role="expert-pack",
                relative_path="experts/worker/experts.pack",
                content_sha256=sha256(payload),
                content_bytes=len(payload),
                file=first.identity,
            )
        finally:
            first.close()

        inherited = BufferedPreadReader(original)
        try:
            mode, count = _verify_pack(
                inherited,
                owner="worker",
                expected_sha256=source.content_sha256,
                expected_bytes=len(payload),
                source_record=source,
                metadata_identity_closed=True,
            )
            require(mode.startswith("inherited-") and count == 0, "same-FD inheritance failed")
        finally:
            inherited.close()

        moved = root / "moved.pack"
        moved.write_bytes(payload)
        migrated = BufferedPreadReader(moved)
        try:
            mode, count = _verify_pack(
                migrated,
                owner="worker",
                expected_sha256=source.content_sha256,
                expected_bytes=len(payload),
                source_record=source,
                metadata_identity_closed=False,
            )
            require(
                mode == "full-current-fd-sha256" and count == len(payload),
                "migrated verification failed",
            )
        finally:
            migrated.close()

        bad = root / "bad.pack"
        bad.write_bytes(payload[:-1] + b"X")
        corrupted = BufferedPreadReader(bad)
        try:
            try:
                _verify_pack(
                    corrupted,
                    owner="worker",
                    expected_sha256=source.content_sha256,
                    expected_bytes=len(payload),
                    source_record=source,
                    metadata_identity_closed=False,
                )
            except ValueError:
                pass
            else:
                raise AssertionError("corrupted migrated pack was accepted")
        finally:
            corrupted.close()

        link = root / "link.pack"
        link.symlink_to(original.name)
        try:
            with ExitStack() as stack:
                _open_reader(stack, link, label="self-test symlink")
        except ValueError:
            pass
        else:
            raise AssertionError("final symlink was accepted")

        package = root / "package"
        package.mkdir()
        actual_owner = root / "actual-owner"
        actual_owner.mkdir()
        (package / "experts").symlink_to(actual_owner, target_is_directory=True)
        try:
            _inside(package, Path("experts/worker/index.json"), "self-test index")
        except ValueError:
            pass
        else:
            raise AssertionError("intermediate package symlink was accepted")
    return {
        "self_test": "passed",
        "same_fd_payload_bytes_read": 0,
        "migrated_payload_bytes_read": len(payload),
        "corruption_rejected": True,
        "final_symlink_rejected": True,
        "intermediate_symlink_rejected": True,
    }


def main(argv: list[str] | None = None) -> dict[str, object]:
    arguments = list(sys.argv[1:] if argv is None else argv)
    if arguments == ["--self-test"]:
        return self_test()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_activation", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--owner", choices=OWNERS, action="append")
    parser.add_argument("--slots", type=int, required=True)
    args = parser.parse_args(arguments)
    return export(
        args.source_activation,
        args.output,
        _selected_owners(args.owner),
        args.slots,
    )


if __name__ == "__main__":
    try:
        print(json.dumps(main(), indent=2, sort_keys=True))
    except (OSError, RuntimeError, ValueError) as error:
        print(str(error), file=sys.stderr)
        raise SystemExit(1)
