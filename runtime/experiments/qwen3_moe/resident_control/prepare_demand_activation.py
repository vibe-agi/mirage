"""Prepare a demand-only Qwen control Activation, never a new Model Package.

The explicit source Activation hash is the trust input. Only bound metadata is
read; previous payload verification is inherited, not repeated. Runtime must
still validate the original Binding after its nested read-only mounts exist.
An exclusive new directory is reserved only after metadata admission. Its
activation.json is the last, atomic completion marker; a failed incomplete
directory is retained for inspection and is never silently reused.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack, closing
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO / "src"))
from mirage.errors import MirageError
from mirage.io_reader import BufferedPreadReader, LocalFileIdentity
from mirage.model_activation import parse_model_activation_manifest
from mirage.model_binding import ModelLocalBindingReceipt
from mirage.model_package import _parse_model_root, _parse_resident_index, validate_model_plan
from mirage.resident_build import _fsync_directory, _write_json_atomic

MODEL = "Qwen/Qwen3-30B-A3B-FP8"
REVISION = "d206ba732169f29bb77fbf80fc2c4b81d4d30782"
KERNEL = "qwen3_moe.fp8_routed_expert.v1"
QUANTIZATION = "qwen3_moe.fp8_e4m3.ue8m0.v1"
# Same root entry as ModelPackageLoader; Plan/child paths come from that root.
MODEL_INDEX = "model.index.json"
# Match model_package_loader.cpp local/index limits and
# package_catalog.hpp::expert_index_metadata_limit_bytes; no payload reads.
LOCAL_METADATA_BYTES = 8 * 1024**2
INDEX_METADATA_BYTES = 64 * 1024**2
EXPERT_INDEX_METADATA_BYTES = 512 * 1024**2


def _require(condition, message):
    if not condition:
        raise MirageError("demand Activation: " + message)


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _digest(value):
    _require(isinstance(value, str) and len(value) == 64 and
             all(c in "0123456789abcdef" for c in value), "explicit SHA-256 is invalid")
    return value


def _relative(value):
    _require(isinstance(value, str) and value and "\x00" not in value, "invalid relative path")
    path = Path(value)
    _require(not path.is_absolute() and value == path.as_posix() and
             not any(p in (".", "..") for p in value.split("/")), "path traversal or noncanonical path")
    return path


def _plain_path(path):
    path = Path(path).absolute()
    _require(".." not in path.parts and all(not p.is_symlink() for p in (path, *path.parents)),
             "symlink or path traversal is forbidden")
    return path


def _json(raw):
    def pairs(items):
        value = {}
        for key, item in items:
            _require(key not in value, "duplicate JSON field: " + key)
            value[key] = item
        return value

    def nonfinite(value):
        raise MirageError("demand Activation: nonfinite JSON constant: " + value)

    value = json.loads(raw, object_pairs_hook=pairs, parse_constant=nonfinite)
    _require(isinstance(value, dict), "metadata root must be an object")
    return value


def prepare(source_stage: Path, *, source_activation_sha256: str, slots: int,
            output: Path) -> dict:
    """Change only one pool's slots/prewarm policy; return the publication receipt."""
    expected = _digest(source_activation_sha256)
    source, target = _plain_path(source_stage), _plain_path(output)
    _require(source.is_dir() and target.parent.is_dir(), "source/output parent must be ordinary directories")
    _require(not target.is_relative_to(source) and not source.is_relative_to(target),
             "source and output must be disjoint")
    _require(not os.path.lexists(target), "output already exists; refusing overwrite")
    _require(isinstance(slots, int) and not isinstance(slots, bool), "slots must be an integer")

    with ExitStack() as handles:
        opened, hashes = {}, {}

        def read(path, digest=None, bound=None, limit=LOCAL_METADATA_BYTES):
            path = _plain_path(path)
            _require(path not in opened, "duplicate metadata path")
            reader = handles.enter_context(closing(BufferedPreadReader(path)))
            _require(0 < reader.identity.size <= limit, "metadata extent exceeds bound")
            if bound is not None:
                _require(reader.identity == bound.file and reader.identity.size == bound.content_bytes,
                         "metadata differs from source Binding: " + bound.relative_path)
            raw = reader.read_exact(0, reader.identity.size, str(path))
            reader.verify_unchanged()
            actual = _sha(raw)
            if digest is not None:
                _require(actual == _digest(digest), "metadata SHA-256 differs: " + str(path))
            opened[path] = reader
            hashes[path.relative_to(source).as_posix()] = actual
            return _json(raw)

        activation = read(source / "activation.json", expected)
        _require(activation.get("model_package_dir") == "model" and
                 activation.get("binding_receipt") == "binding.json", "source mountpoint paths differ")
        manifest = parse_model_activation_manifest(activation, base=source)
        _require(manifest.target.model_id == MODEL and manifest.target.revision == REVISION,
                 "source is not the retained Qwen control")
        _require(len(manifest.expert_pools) == 1, "exactly one Expert pool is required")
        pool = manifest.expert_pools[0]
        _require((pool.kernel_id, pool.quantization_id, pool.demand_slots) == (KERNEL, QUANTIZATION, 8),
                 "retained Expert pool contract differs")
        _require(activation["io"] == {"mode": "direct-pread", "queue_depth": 6144,
                 "register_files": False, "register_buffers": "disabled"} and
                 manifest.integrity.fault == "retained-fd", "retained I/O or integrity policy differs")
        raw_binding = read(source / "binding.json")
        for item in raw_binding.get("files", []):
            _relative(item.get("relative_path"))
        binding = ModelLocalBindingReceipt.from_dict(raw_binding)
        _require(binding.content_verified and binding.model_index_sha256 == manifest.model_index_sha256,
                 "source Binding has no matching prior content verification")
        records = {item.relative_path: item for item in binding.files}
        required = {}

        def bound_metadata(relative, role, digest):
            relative = _relative(relative).as_posix()
            item = records.get(relative)
            _require(item is not None and item.role == role and item.content_sha256 == digest,
                     "source Binding metadata closure differs: " + relative)
            required[relative] = (role, item.content_sha256, item.content_bytes)
            limit = EXPERT_INDEX_METADATA_BYTES if role == "expert-index" else INDEX_METADATA_BYTES
            return read(source / "model" / relative, digest, item, limit)

        root = bound_metadata(MODEL_INDEX, "model-index", manifest.model_index_sha256)
        for child in [root.get("plan", {}), root.get("resident", {}), *root.get("experts", [])]:
            _relative(child.get("relative_path"))
        root, identity, plan_child, resident_child, expert_children = _parse_model_root(root)
        _require(identity == manifest.target and len(expert_children) == 1, "source root Target/owner closure differs")
        plan = bound_metadata(str(plan_child["relative_path"]), "plan", plan_child["index_sha256"])
        checked = validate_model_plan(plan)
        _require(checked.identity == identity and manifest.limits.sessions <= checked.max_sessions and
                 manifest.limits.positions <= checked.max_positions and pool.demand_slots >= manifest.limits.sessions,
                 "source Plan identity or session/position limits differ")
        resident = bound_metadata(str(resident_child["relative_path"]), "resident-index", resident_child["index_sha256"])
        resident_identity, parsed_resident = _parse_resident_index(resident)
        _require(resident_identity == identity and resident["plan_sha256"] == plan_child["index_sha256"],
                 "source Resident/Plan identity differs")
        resident_pack = resident_child["relative_path"].parent / _relative(resident["pack_relative_path"])
        required[resident_pack.as_posix()] = ("resident-pack", resident["pack_sha256"], parsed_resident["pack_bytes"])
        child = expert_children[0]
        expert = bound_metadata(str(child["relative_path"]), "expert-index", child["index_sha256"])
        for key, value in (("model_id", identity.model_id), ("revision", identity.revision),
                           ("source_layout_sha256", identity.source_layout_sha256), ("target_sm", identity.target_sm),
                           ("kernel_plugin_abi", identity.kernel_plugin_abi), ("owner", child["owner"]),
                           ("kernel_id", pool.kernel_id), ("quantization_id", pool.quantization_id),
                           ("package_kind", "mirage-expert-execution-package")):
            _require(expert.get(key) == value, "source Expert contract differs: " + key)
        required[(child["relative_path"].parent / "experts.pack").as_posix()] = (
            "expert-pack", expert.get("pack_sha256"), expert.get("pack_bytes"))
        _require(set(records) == set(required), "source Binding file closure differs")
        for relative, (role, digest, size) in required.items():
            _plain_path(source / "model" / relative)
            record = records[relative]
            _require((record.role, record.content_sha256, record.content_bytes) == (role, digest, size),
                     "source Binding content contract differs: " + relative)

        domains = plan["routed_domains"]
        _require(domains and len({d["layer_id"] for d in domains}) == len(domains),
                 "Qwen control requires one domain per routed layer")
        _require(all((d["expert_kernel_id"], d["quantization_id"]) == (pool.kernel_id, pool.quantization_id)
                     for d in domains), "Plan Expert pool closure differs")
        maximum = sum(d["expert_count"] for d in domains)
        _require(pool.slots == maximum and maximum <= manifest.io.queue_depth,
                 "source must retain the complete Expert capacity within the I/O bound")
        # Establish the retained 6144-key bound before enumerating any ranges.
        keys = {(d["layer_id"], e) for d in domains
                for e in range(d["expert_id_start"], d["expert_id_start"] + d["expert_count"])}
        blocks = expert.get("blocks")
        _require(isinstance(blocks, list) and len(blocks) == len(keys), "Expert Index count differs from Plan")
        actual_keys = []
        for block in blocks:
            _require(isinstance(block, dict) and all(type(block.get(k)) is int and block[k] >= 0
                     for k in ("layer_id", "expert_id")), "invalid Expert Key")
            actual_keys.append((block["layer_id"], block["expert_id"]))
        _require(set(actual_keys) == keys, "Expert Index key closure differs from Plan")
        _require(root["totals"] == {"resident_pack_bytes": parsed_resident["pack_bytes"],
                 "expert_pack_bytes": expert["pack_bytes"], "expert_blocks": len(keys), "expert_packages": 1},
                 "source root totals differ")
        minimum = max(d["expert_count"] for d in domains)
        _require(max(minimum, pool.demand_slots) <= slots <= maximum, "slots cannot fit a complete layer or exceed source capacity")

        derived = deepcopy(activation)
        derived["expert_pools"][0].update(slots=slots, prewarm_blocks=0)
        parse_model_activation_manifest(derived, base=target)
        payload = (json.dumps(derived, allow_nan=False, indent=2, sort_keys=True) + "\n").encode()
        receipt = {"schema_version": 1, "scope": "qwen3-demand-activation-control",
            "source_activation_sha256": expected, "source_binding_sha256": hashes["binding.json"],
            "model_index_sha256": manifest.model_index_sha256,
            "source_metadata_sha256": hashes, "activation_sha256": _sha(payload),
            "source_slots": pool.slots, "slots": slots, "prewarm_blocks": 0,
            "minimum_slots": minimum, "maximum_slots": maximum,
            "allowed_changes": ["expert_pools[0].slots", "expert_pools[0].prewarm_blocks"],
            "validation_scope": "source-activation-and-bound-metadata-only",
            "inherited_source_content_verified": binding.content_verified,
            "source_binding_revalidated": False, "runtime_binding_revalidation_required": True,
            "package_payload_bytes_read": 0, "runtime_executed": False, "numeric_gate_passed": False}

        def stable():
            for path, reader in opened.items():
                reader.verify_unchanged()
                _plain_path(path)
                _require(LocalFileIdentity.from_stat(path.stat()) == reader.identity,
                         "source metadata path changed during preparation")

        stable()
        _plain_path(target)
        target.mkdir()  # Exclusive reservation: even an existing empty directory is refused.
        (target / "model").mkdir()
        _fsync_directory(target / "model")
        with (target / "binding.json").open("xb") as empty:
            empty.flush()
            os.fsync(empty.fileno())
        _write_json_atomic(target / "receipt.json", receipt)
        stable()
        _write_json_atomic(target / "activation.json", derived)  # Root LAST; no Package payloads.
        _fsync_directory(target.parent)
        return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-stage", type=Path, required=True)
    parser.add_argument("--source-activation-sha256", required=True)
    parser.add_argument("--slots", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        receipt = prepare(args.source_stage, source_activation_sha256=args.source_activation_sha256,
                          slots=args.slots, output=args.output)
    except (MirageError, OSError, ValueError, TypeError, KeyError) as error:
        parser.exit(1, str(error) + "\n")
    print(json.dumps(receipt, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
