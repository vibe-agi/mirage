"""D3 offline exact-byte export, at most eight explicit ExpertKeys; no repack.

Copy on Head (all SHA values are externally admitted inputs):
  python3 -B copy_expert_subset.py copy --source-package /head/full-experts \
    --source-index-sha256 SHA --source-binding /head/binding.json \
    --source-binding-sha256 SHA --expert 3:250 --expert 3:82 \
    --owner worker-storage --output /head/new-subset

After copying the published directory to its FINAL Worker location:
  python3 -B copy_expert_subset.py bind --package /worker/new-subset \
    --package-sha256 COPY_RESULT_INDEX_SHA --output /worker/new-binding

The second command returns an Activation packages[] fragment referencing a new
actual Worker FD binding. Never copy Head inode/device metadata as that binding.
The storage-owner label does not compute or alter the distributed route owner.
Main owns immutable inputs and the private single-writer destination parent;
this is not a hostile concurrent-parent-rename sandbox. Failure stages remain.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack, closing
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import sys
import tempfile

REPO = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(REPO / "src"), str(REPO / "runtime/backends/deepgemm_aot/tools")]
from mirage.block_store import LocalBindingReceipt
from mirage.execution_build import _write_json_atomic
from mirage.io_reader import BufferedPreadReader, LocalFileIdentity, _ReaderBase
from mirage.model import ExpertKey
from mirage.package import _PACKAGE_FIELDS, verify_execution_package
from aot_freeze_support import publish_staging_directory

MAX_INDEX_BYTES = 128 * 1024**2
MAX_BLOCK_BYTES = 64 * 1024**2
MAX_OUTPUT_BYTES = 8 * MAX_BLOCK_BYTES


def require(ok, message):
    if not ok:
        raise ValueError("Expert subset: " + message)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def digest(value):
    require(type(value) is str and re.fullmatch(r"[0-9a-f]{64}", value), "invalid SHA256")
    return value


def integer(value, label, maximum=(1 << 63) - 1, minimum=0):
    require(type(value) is int and minimum <= value <= maximum, "invalid " + label)
    return value


def safe_path(path):
    path = Path(path).expanduser().absolute()
    require(".." not in path.parts and not any(p.is_symlink() for p in (path, *path.parents)),
            "symlink/traversal rejected: " + str(path))
    return path


class _SafeReader(BufferedPreadReader):
    """Only add no-follow and path closure to the existing actual-FD reader."""
    def __init__(self, path):
        _ReaderBase.__init__(self, safe_path(path), os.O_RDONLY | os.O_NOFOLLOW)

    def verify_unchanged(self):
        super().verify_unchanged()
        current = safe_path(self.path).lstat()
        require(stat.S_ISREG(current.st_mode) and LocalFileIdentity.from_stat(current) == self.identity,
                "retained FD/path identity changed: " + str(self.path))


def read_metadata(reader, expected_sha, maximum):
    require(0 < reader.identity.size <= maximum, "metadata size outside bound")
    raw = reader.read_exact(0, reader.identity.size, str(reader.path))
    reader.verify_unchanged()
    require(sha(raw) == digest(expected_sha), "metadata SHA differs: " + str(reader.path))

    def pairs(items):
        result = {}
        for name, value in items:
            require(name not in result, "duplicate JSON field")
            result[name] = value
        return result

    value = json.loads(raw, object_pairs_hook=pairs)
    require(type(value) is dict, "metadata root must be an object")
    json.dumps(value, allow_nan=False)
    return value


def index_geometry(index, *, bounded=False):
    require(set(index) == _PACKAGE_FIELDS, "Execution Package v1 fields differ")
    require(type(index["schema_version"]) is int and index["schema_version"] == 1 and
            type(index["kernel_plugin_abi"]) is int and index["kernel_plugin_abi"] == 1, "v1 ABI required")
    alignment = integer(index["alignment"], "alignment", MAX_BLOCK_BYTES, 1)
    require(alignment & (alignment - 1) == 0, "alignment must be a power of two")
    slot = integer(index["arena_slot_bytes"], "slot bytes", MAX_BLOCK_BYTES, 1)
    gap = integer(index["pack_gap_bytes"], "pack gap", MAX_OUTPUT_BYTES)
    require(slot % alignment == gap % alignment == 0, "unaligned slot/gap")
    integer(index["pack_bytes"], "pack bytes", MAX_OUTPUT_BYTES if bounded else (1 << 63) - 1, 1)
    digest(index["pack_sha256"])
    require(type(index["owner"]) is str and bool(index["owner"]) and "\0" not in index["owner"], "invalid source owner")
    require(type(index["blocks"]) is list and 0 < len(index["blocks"]) <= (8 if bounded else 1 << 24),
            "invalid block count")
    return slot, gap


def stage_for(output):
    output = safe_path(output)
    require(not os.path.lexists(output), "output already exists: " + str(output))
    require(output.parent.is_dir(), "output parent must already exist")
    return output, Path(tempfile.mkdtemp(prefix="." + output.name + ".staging-", dir=output.parent))


def copy_subset(source_package, source_index_sha256, source_binding, source_binding_sha256,
                experts, owner, output):
    require(type(owner) is str and bool(owner) and len(owner) <= 128 and "\0" not in owner, "invalid storage owner")
    require(1 <= len(experts) <= 8 and len(set(experts)) == len(experts), "require 1..8 unique explicit ExpertKeys")
    for key in experts:
        require(type(key) is ExpertKey, "ExpertKey required")
        integer(key.layer_id, "layer ID", (1 << 32) - 1)
        integer(key.expert_id, "Expert ID", (1 << 32) - 1)
    keys = tuple(sorted(experts))
    source_package, source_binding = safe_path(source_package), safe_path(source_binding)
    output = safe_path(output)
    require(source_package not in (output, *output.parents), "output must be outside source package")
    output, stage = stage_for(output)
    try:
        with ExitStack() as stack:
            source_index = stack.enter_context(closing(_SafeReader(source_package / "index.json")))
            binding_reader = stack.enter_context(closing(_SafeReader(source_binding)))
            index = read_metadata(source_index, source_index_sha256, MAX_INDEX_BYTES)
            slot, gap = index_geometry(index)
            binding_value = read_metadata(binding_reader, source_binding_sha256, 1024**2)
            require(type(binding_value.get("schema_version")) is int and binding_value["schema_version"] == 1,
                    "binding must use schema v1")
            binding = LocalBindingReceipt.from_dict(binding_value)
            require(binding.content_verified is True, "source binding has not verified content")
            expected = {"package_kind": index["package_kind"], "index_sha256": source_index_sha256,
                "model_id": index["model_id"], "revision": index["revision"], "layout_sha256": index["source_layout_sha256"],
                "owner": index["owner"], "pack_relative_path": "experts.pack", "pack_sha256": index["pack_sha256"]}
            require(all(getattr(binding, key) == value for key, value in expected.items()), "source binding/index contract differs")
            pack = stack.enter_context(closing(_SafeReader(source_package / "experts.pack")))
            require(pack.identity == binding.file and pack.identity.size == index["pack_bytes"], "source binding has stale actual FD identity")
            selected, seen = {}, set()
            for block in index["blocks"]:
                require(type(block) is dict, "invalid source Block")
                key = ExpertKey(integer(block["layer_id"], "layer ID", (1 << 32) - 1),
                                integer(block["expert_id"], "Expert ID", (1 << 32) - 1))
                require(key not in seen, "duplicate source ExpertKey")
                seen.add(key)
                if key in keys:
                    selected[key] = block
            require(set(selected) == set(keys), "requested Expert is absent from source index")
            total = len(keys) * slot + (len(keys) - 1) * gap
            require(total <= MAX_OUTPUT_BYTES, "subset exceeds bounded output bytes")
            blocks, records, pack_sha, cursor = [], [], hashlib.sha256(), 0
            with (stage / "experts.pack").open("xb") as destination:
                for key in keys:
                    original = selected[key]
                    offset = integer(original["pack_offset"], "source offset")
                    require(original["owner"] == index["owner"] and type(original["stored_bytes"]) is int and
                            original["stored_bytes"] == slot and offset % index["alignment"] == 0 and
                            offset + slot <= pack.identity.size, "source Block owner/range differs")
                    payload = pack.read_exact(offset, slot, str(key))
                    require(sha(payload) == digest(original["sha256"]), "selected source Block SHA differs")
                    if cursor and gap:
                        # Gaps are package spacing, never changes inside an Expert Block.
                        left = gap
                        while left:
                            padding = bytes(min(left, 8 * 1024**2))
                            require(destination.write(padding) == len(padding), "short padding write")
                            pack_sha.update(padding)
                            cursor += len(padding)
                            left -= len(padding)
                    copied = {**original, "owner": owner, "pack_offset": cursor}
                    require(destination.write(payload) == len(payload), "short Block write")
                    pack_sha.update(payload)
                    blocks.append(copied)
                    records.append({"layer_id": key.layer_id, "expert_id": key.expert_id,
                        "source_pack_offset": offset, "destination_pack_offset": cursor,
                        "stored_bytes": slot, "sha256": original["sha256"]})
                    cursor += slot
                destination.flush()
                os.fsync(destination.fileno())
            require(cursor == total, "written subset extent differs")
            new_index = {**index, "owner": owner, "blocks": blocks, "pack_bytes": total,
                "pack_sha256": pack_sha.hexdigest(), "data_bytes": sum(b["useful_bytes"] for b in blocks),
                "padding_bytes": sum(b["padding_bytes"] for b in blocks) + (len(keys) - 1) * gap}
            index_sha = sha((json.dumps(new_index, allow_nan=False, indent=2, sort_keys=True) + "\n").encode())
            receipt = {"kind": "expert-package-exact-byte-subset-copy", "schema_version": 1,
                "source_index_sha256": source_index_sha256, "source_binding_sha256": source_binding_sha256,
                "source_pack_sha256_from_admitted_index": index["pack_sha256"], "source_fd": asdict(pack.identity),
                "destination_owner": owner, "destination_index_sha256": index_sha,
                "destination_pack_sha256": pack_sha.hexdigest(), "destination_pack_bytes": total,
                "blocks": records, "copied_bytes": len(keys) * slot,
                "source_pack_rehashed": False, "source_selected_blocks_sha256_verified": True,
                "repacked": False, "route_owner_calculated": False, "worker_binding_created": False}
            _write_json_atomic(stage / "copy.json", receipt)
            _write_json_atomic(stage / "index.json", new_index)  # Data fsynced, index last.
            verified = verify_execution_package(stage)  # Only this bounded new pack.
            require(verified.package_sha256 == index_sha and verified.blocks == len(keys) and verified.pack_bytes == total and
                    verified.pack_sha256 == pack_sha.hexdigest(), "new subset verification differs")
            pack.verify_unchanged()
            read_metadata(source_index, source_index_sha256, MAX_INDEX_BYTES)
            read_metadata(binding_reader, source_binding_sha256, 1024**2)
        publish_staging_directory(stage, output)
        return {"output": str(output), "package_sha256": verified.package_sha256,
                "pack_sha256": verified.pack_sha256, "pack_bytes": total, "blocks": len(keys),
                "worker_binding_created": False, "route_owner_calculated": False}
    except BaseException:
        print("Expert subset failure; private stage retained: " + str(stage), file=sys.stderr)
        raise


def bind_subset(package, package_sha256, output):
    package = safe_path(package)
    output = safe_path(output)
    require(package not in (output, *output.parents), "binding output must be outside package")
    output, stage = stage_for(output)
    try:
        with ExitStack() as stack:
            reader = stack.enter_context(closing(_SafeReader(package / "index.json")))
            index = read_metadata(reader, package_sha256, MAX_INDEX_BYTES)
            index_geometry(index, bounded=True)
            pack = stack.enter_context(closing(_SafeReader(package / "experts.pack")))
            require(pack.identity.size == index["pack_bytes"], "subset FD extent differs")
            verified = verify_execution_package(package)  # Only the bounded final local pack.
            require(verified.package_sha256 == package_sha256, "new subset index identity differs")
            pack.verify_unchanged()
            read_metadata(reader, package_sha256, MAX_INDEX_BYTES)
            receipt = LocalBindingReceipt.from_dict(dict(schema_version=1, package_kind=index["package_kind"],
                index_sha256=package_sha256, model_id=index["model_id"], revision=index["revision"],
                layout_sha256=index["source_layout_sha256"], owner=index["owner"],
                pack_relative_path="experts.pack", pack_sha256=verified.pack_sha256,
                content_verified=True, reader_mode=pack.mode, resolved_path=str(pack.path), file=asdict(pack.identity)))
            _write_json_atomic(stage / "binding.json", receipt.to_dict())
            pack.verify_unchanged()
            read_metadata(reader, package_sha256, MAX_INDEX_BYTES)
        publish_staging_directory(stage, output)
        return {"role": "routed-experts", "owner": index["owner"], "package_dir": str(package),
                "binding_receipt": str(output / "binding.json"), "package_sha256": package_sha256}
    except BaseException:
        print("Expert binding failure; private stage retained: " + str(stage), file=sys.stderr)
        raise


def expert_key(text):
    require(re.fullmatch(r"[0-9]+:[0-9]+", text), "ExpertKey must be LAYER:EXPERT")
    return ExpertKey(*(integer(int(v), "ExpertKey component", (1 << 32) - 1) for v in text.split(":")))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    copy = commands.add_parser("copy", help="copy only admitted final Block bytes; never checkpoint weights")
    copy.add_argument("--source-package", type=Path, required=True)
    copy.add_argument("--source-index-sha256", type=digest, required=True)
    copy.add_argument("--source-binding", type=Path, required=True)
    copy.add_argument("--source-binding-sha256", type=digest, required=True)
    copy.add_argument("--expert", type=expert_key, action="append", required=True)
    copy.add_argument("--owner", required=True, help="storage-owner label, not a routing policy")
    copy.add_argument("--output", type=Path, required=True, help="new directory under an existing private parent")
    bind = commands.add_parser("bind", help="verify small package at FINAL local path and write a new FD binding")
    bind.add_argument("--package", type=Path, required=True)
    bind.add_argument("--package-sha256", type=digest, required=True)
    bind.add_argument("--output", type=Path, required=True, help="new directory containing binding.json")
    args = parser.parse_args(argv)
    if args.command == "copy":
        return copy_subset(args.source_package, args.source_index_sha256, args.source_binding,
                           args.source_binding_sha256, args.expert, args.owner, args.output)
    return bind_subset(args.package, args.package_sha256, args.output)


if __name__ == "__main__":
    try:
        print(json.dumps(main(), sort_keys=True, indent=2))
    except (ValueError, OSError, RuntimeError) as error:
        print(str(error), file=sys.stderr)
        raise SystemExit(1)
