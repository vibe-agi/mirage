"""Private offline owner-copy of final Expert Blocks; no checkpoint or repack.

First bounded invocation (all pins are independently admitted inputs):
  python3 -B copy_owner_package.py copy --source-package /head/full-experts \
    --source-index-sha256 SHA --source-binding /head/binding.json \
    --source-binding-sha256 SHA --plan /head/plan.json --plan-sha256 SHA \
    --owner-count 2 --owner-rank 1 --owner worker-storage --layer 3 \
    --expected-blocks 128 --max-output-bytes 4869586944 --output /head/layer3-owner1

Repeat identical arguments with --resume-staging EXACT_RETAINED_STAGE after
interruption. Full owner copying requires explicit --all-layers and new bounds;
it is never the default. After transferring to the FINAL Worker package path:
  python3 -B copy_owner_package.py bind --package /worker/layer3-owner1 \
    --copy-sha256 COPY_RESULT_SHA --output /worker/layer3-binding

Reuse the D3 actual-FD reader and publisher. The single writer owns immutable
source inputs and a private destination parent, not an adversarial rename tree.
Resume rehashes the destination durable prefix, never the full source pack or
already durable source Blocks. Failure stages and atomic-write remnants remain.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack, closing, contextmanager
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import stat
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from copy_expert_subset import (MAX_INDEX_BYTES, _SafeReader, _write_json_atomic,
    LocalBindingReceipt, LocalFileIdentity, digest, index_geometry, integer,
    publish_staging_directory, read_metadata, require, safe_path, sha, stage_for,
    verify_execution_package)
from mirage.execution_build import _canonical_bytes, _parse_journal_block
from mirage.model_package import validate_model_plan

CHUNK = 8 * 1024**2
KIND = "expert-package-exact-byte-owner-copy"


def json_bytes(value):
    return (json.dumps(value, allow_nan=False, indent=2, sort_keys=True) + "\n").encode()


def local_json(path, maximum=MAX_INDEX_BYTES):
    """Unpinned recovery metadata: caller must close its contract and payload SHA."""
    with closing(_SafeReader(path)) as reader:
        require(0 < reader.identity.size <= maximum, "recovery metadata size outside bound")
        raw = reader.read_exact(0, reader.identity.size, str(path))
        return read_metadata(reader, sha(raw), maximum)


def disk_budget(parent, total, existing=0):
    # Same statvfs accounting as full_target_build.coordinator.disk_budget.
    fs = os.statvfs(parent)
    available, capacity = fs.f_bavail * fs.f_frsize, fs.f_blocks * fs.f_frsize
    reserve, auxiliary = (capacity * 15 + 99) // 100, 2 * 1024**3
    require(0 <= existing <= total, "existing allocation exceeds final extent")
    needed = total - existing + auxiliary
    require(available >= needed + reserve and fs.f_favail >= 300,
            "disk/inode reserve failed (keep 15 percent free)")
    return dict(available_bytes=available, filesystem_total_bytes=capacity,
                required_free_reserve_bytes=reserve, new_peak_bytes=needed,
                existing_allocated_bytes=existing, auxiliary_bytes=auxiliary)


def selection(index, plan, layers, all_layers, owner_count, owner_rank, owner):
    validate_model_plan(plan)
    slot, gap = index_geometry(index)
    integer(owner_count, "owner count", 65536, 1)
    integer(owner_rank, "owner rank", owner_count - 1)
    require(type(owner) is str and 0 < len(owner) <= 128 and "\0" not in owner, "invalid storage owner")
    require(type(all_layers) is bool and (all_layers and layers is None or
            not all_layers and type(layers) in (list, tuple) and layers),
            "choose explicit layers or explicit all-layers")
    if layers is not None:
        for layer in layers:
            integer(layer, "layer ID", (1 << 32) - 1)
        require(len(set(layers)) == len(layers), "duplicate layer")
    identity = plan["identity"]
    for field in ("model_id", "revision", "source_layout_sha256", "target_sm", "kernel_plugin_abi"):
        require(_canonical_bytes(identity[field]) == _canonical_bytes(index[field]), "Plan/index identity differs: " + field)
    domains = plan["routed_domains"]
    require(sum(d["expert_count"] for d in domains) == len(index["blocks"]), "complete inventory count differs from Plan")
    expected = set()
    for domain in domains:
        require(domain["expert_kernel_id"] == index["kernel_id"] and
                domain["quantization_id"] == index["quantization_id"] and
                domain["expert_kernel_plugin_abi"] == index["kernel_plugin_abi"], "Plan/index Expert contract differs")
        expected.update((domain["layer_id"], eid) for eid in
                        range(domain["expert_id_start"], domain["expert_id_start"] + domain["expert_count"]))
    all_layer_ids = {layer for layer, _ in expected}
    layer_ids = sorted(all_layer_ids if all_layers else layers)
    require(layer_ids and set(layer_ids) <= all_layer_ids, "requested layer absent from complete inventory")
    found = {}
    for original in index["blocks"]:
        require(type(original) is dict, "invalid source Block")
        key = (integer(original["layer_id"], "layer ID", (1 << 32) - 1),
               integer(original["expert_id"], "Expert ID", (1 << 32) - 1))
        require(key not in found, "duplicate source ExpertKey")
        found[key] = original
    require(set(found) == expected, "complete inventory keys differ from Plan")
    keys = sorted(key for key in expected if key[0] in layer_ids and key[1] % owner_count == owner_rank)
    require(keys, "owner selection is empty")
    originals, copied = [], []
    for i, key in enumerate(keys):
        original = found[key]
        block = _parse_journal_block(original, str(key))
        require(block.owner == index["owner"] and block.stored_bytes == slot and
                block.useful_bytes + block.padding_bytes == slot and block.pack_offset % index["alignment"] == 0 and
                block.pack_offset + slot <= index["pack_bytes"], "source Block owner/range differs")
        originals.append(original)
        copied.append({**original, "owner": owner, "pack_offset": i * (slot + gap)})
    return layer_ids, originals, copied, len(keys) * slot + (len(keys) - 1) * gap


@contextmanager
def mutable_file(path, *, create=False, expected=None):
    flags = os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK | getattr(os, "O_CLOEXEC", 0)
    if create:
        flags |= os.O_CREAT | os.O_EXCL
    fd = os.open(safe_path(path), flags, 0o600)
    try:
        opened = os.fstat(fd)
        require(stat.S_ISREG(opened.st_mode) and opened.st_nlink == 1, "stage requires unshared regular file")
        require(expected is None or LocalFileIdentity.from_stat(opened) == expected, "stage FD changed since recovery")
        with os.fdopen(fd, "r+b", closefd=False) as stream:
            yield stream
            require(LocalFileIdentity.from_stat(safe_path(path).lstat()) == LocalFileIdentity.from_stat(os.fstat(fd)),
                    "stage FD/path changed")
    finally:
        os.close(fd)


def stage_files(stage):
    require(safe_path(stage).is_dir(), "staging directory required")
    allowed = {"copy-contract.json", "experts.pack.partial", "experts.pack", "blocks.jsonl.partial",
               "receipt.json", "copy.json", "index.json"}
    for path in stage.iterdir():
        item = safe_path(path).lstat()
        require(stat.S_ISREG(item.st_mode) and item.st_nlink == 1, "stage requires unshared regular file")
        # Shared _write_json_atomic uses .<target-name>.<random> temporaries.
        temporary = any(path.name.startswith("." + name + ".") for name in
                        ("copy-contract.json", "receipt.json", "copy.json", "index.json"))
        require(path.name in allowed or temporary and item.st_size <= MAX_INDEX_BYTES,
                "unexpected staging entry")


def checkpoint(stage, contract_sha, count, data, journal, pack_hash, journal_hash):
    data.flush()
    os.fsync(data.fileno())
    journal.flush()
    os.fsync(journal.fileno())
    _write_json_atomic(stage / "receipt.json", dict(schema_version=1, contract_sha256=contract_sha,
        completed_blocks=count, pack_bytes=data.tell(), journal_bytes=journal.tell(),
        pack_sha256=pack_hash.hexdigest(), journal_sha256=journal_hash.hexdigest()))


def recover(stage, contract_sha, copied, total):
    receipt = local_json(stage / "receipt.json", 65536)
    require(set(receipt) == {"schema_version", "contract_sha256", "completed_blocks", "pack_bytes",
                            "journal_bytes", "pack_sha256", "journal_sha256"}, "receipt fields differ")
    integer(receipt["schema_version"], "receipt schema", 1, 1)
    require(receipt["contract_sha256"] == contract_sha, "receipt contract differs")
    count = integer(receipt["completed_blocks"], "completed Blocks", len(copied))
    size = integer(receipt["pack_bytes"], "durable pack bytes", total)
    journal_size = integer(receipt["journal_bytes"], "durable journal bytes", MAX_INDEX_BYTES)
    require(size == (copied[count - 1]["pack_offset"] + copied[count - 1]["stored_bytes"] if count else 0),
            "receipt prefix extent differs")
    final, partial = stage / "experts.pack", stage / "experts.pack.partial"
    require(final.exists() != partial.exists(), "require exactly one staged pack")
    data_path = final if final.exists() else partial
    require(not final.exists() or count == len(copied), "final staged pack is incomplete")
    pack_hash, journal_hash = hashlib.sha256(), hashlib.sha256()
    with closing(_SafeReader(data_path)) as data, closing(_SafeReader(stage / "blocks.jsonl.partial")) as journal:
        require(size <= data.identity.size <= total and journal_size <= journal.identity.size <= MAX_INDEX_BYTES,
                "stage extent outside bound")
        cursor = journal_cursor = 0
        for block in copied[:count]:
            line = _canonical_bytes(block) + b"\n"
            require(journal_cursor + len(line) <= journal_size and
                    journal.read_exact(journal_cursor, len(line), "durable descriptor") == line,
                    "durable descriptor differs from original source")
            journal_hash.update(line)
            journal_cursor += len(line)
            while cursor < block["pack_offset"]:
                raw = data.read_exact(cursor, min(CHUNK, block["pack_offset"] - cursor), "durable package gap")
                require(raw == bytes(len(raw)), "durable package gap differs")
                pack_hash.update(raw)
                cursor += len(raw)
            raw = data.read_exact(cursor, block["stored_bytes"], "durable Block")
            require(sha(raw) == block["sha256"], "durable Block SHA differs")
            pack_hash.update(raw)
            cursor += len(raw)
        require(journal_cursor == journal_size and cursor == size and
                pack_hash.hexdigest() == digest(receipt["pack_sha256"]) and
                journal_hash.hexdigest() == digest(receipt["journal_sha256"]), "durable prefix hash/extent differs")
        data.verify_unchanged()
        journal.verify_unchanged()
        return count, data_path, data.identity, journal.identity, receipt, pack_hash, journal_hash


def copy_owner(source_package, source_index_sha256, source_binding, source_binding_sha256,
               plan, plan_sha256, owner_count, owner_rank, owner, layers, all_layers,
               expected_blocks, max_output_bytes, output, resume_staging=None, checkpoint_blocks=8):
    integer(expected_blocks, "expected Blocks", 1 << 24, 1)
    integer(max_output_bytes, "output byte ceiling", (1 << 63) - 1, 1)
    integer(checkpoint_blocks, "checkpoint Blocks", 128, 1)
    source_package, source_binding, plan, output = map(safe_path, (source_package, source_binding, plan, output))
    require(source_package not in (output, *output.parents), "output must be outside source package")
    require(not os.path.lexists(output) and output.parent.is_dir(), "output already exists or parent absent")
    stage = None
    try:
        with ExitStack() as stack:
            readers = [stack.enter_context(closing(_SafeReader(path))) for path in
                       (source_package / "index.json", source_binding, plan)]
            pins = (source_index_sha256, source_binding_sha256, plan_sha256)
            bounds = (MAX_INDEX_BYTES, 1024**2, MAX_INDEX_BYTES)
            index, binding_value, plan_value = [read_metadata(reader, pin, limit)
                                               for reader, pin, limit in zip(readers, pins, bounds)]
            layer_ids, originals, copied, total = selection(index, plan_value, layers, all_layers, owner_count, owner_rank, owner)
            require(len(copied) == expected_blocks and total <= max_output_bytes, "explicit owner count/byte bound differs")
            integer(binding_value.get("schema_version"), "binding schema", 1, 1)
            binding = LocalBindingReceipt.from_dict(binding_value)
            require(binding.content_verified is True, "source binding has not verified content")
            expected = {"package_kind": index["package_kind"], "index_sha256": source_index_sha256,
                "model_id": index["model_id"], "revision": index["revision"], "layout_sha256": index["source_layout_sha256"],
                "owner": index["owner"], "pack_relative_path": "experts.pack", "pack_sha256": index["pack_sha256"]}
            require(all(getattr(binding, key) == value for key, value in expected.items()), "source binding/index contract differs")
            source = stack.enter_context(closing(_SafeReader(source_package / "experts.pack")))
            require(source.identity == binding.file and source.identity.size == index["pack_bytes"], "source binding has stale actual FD identity")
            contract = dict(schema_version=1, kind=KIND, source_package=str(source_package),
                source_index_sha256=source_index_sha256, source_binding=str(source_binding), source_binding_sha256=source_binding_sha256,
                source_fd=asdict(source.identity), plan=str(plan), plan_sha256=plan_sha256,
                owner_policy="expert_id_mod_owner_count", owner_count=owner_count, owner_rank=owner_rank, owner=owner,
                layers=layer_ids, all_layers=all_layers, selected_keys=[[b["layer_id"], b["expert_id"]] for b in copied],
                expected_blocks=expected_blocks, pack_bytes=total, max_output_bytes=max_output_bytes,
                checkpoint_blocks=checkpoint_blocks, output=str(output))
            contract_sha = sha(json_bytes(contract))
            if resume_staging is None:
                disk_budget(output.parent, total)
                _, stage = stage_for(output)
            else:
                stage = safe_path(resume_staging)
                require(stage.parent == output.parent and stage.name.startswith("." + output.name + ".staging-"),
                        "resume stage is outside the private output namespace")
            stage_files(stage)
            if not (stage / "copy-contract.json").exists():
                require(all(path.name.startswith(".copy-contract.json.") for path in stage.iterdir()),
                        "nonempty stage is missing its contract")
                _write_json_atomic(stage / "copy-contract.json", contract)
            with closing(_SafeReader(stage / "copy-contract.json")) as reader:
                read_metadata(reader, contract_sha, MAX_INDEX_BYTES)
            if not (stage / "receipt.json").exists():
                require(not any((stage / name).exists() for name in ("experts.pack", "copy.json", "index.json")),
                        "final artifacts have no durable receipt")
                with mutable_file(stage / "experts.pack.partial", create=not (stage / "experts.pack.partial").exists()) as data, \
                        mutable_file(stage / "blocks.jsonl.partial", create=not (stage / "blocks.jsonl.partial").exists()) as journal:
                    require(os.fstat(data.fileno()).st_size == os.fstat(journal.fileno()).st_size == 0,
                            "nonempty stage has no durable receipt")
                    checkpoint(stage, contract_sha, 0, data, journal, hashlib.sha256(), hashlib.sha256())
            count, data_path, data_identity, journal_identity, receipt, pack_hash, journal_hash = recover(stage, contract_sha, copied, total)
            resumed = count
            allocated = min(data_identity.size, data_path.stat().st_blocks * 512)
            disk = disk_budget(output.parent, total, allocated)
            with mutable_file(data_path, expected=data_identity) as data, \
                    mutable_file(stage / "blocks.jsonl.partial", expected=journal_identity) as journal:
                # Only authenticated undurable tails may be truncated, never source data.
                data.truncate(receipt["pack_bytes"])
                data.seek(receipt["pack_bytes"])
                journal.truncate(receipt["journal_bytes"])
                journal.seek(receipt["journal_bytes"])
                item = os.fstat(data.fileno())
                disk = disk_budget(output.parent, total, min(item.st_size, item.st_blocks * 512))
                for i in range(count, len(copied)):
                    original, block = originals[i], copied[i]
                    raw = source.read_exact(original["pack_offset"], original["stored_bytes"], "missing owner Block")
                    require(sha(raw) == original["sha256"], "selected source Block SHA differs")
                    while data.tell() < block["pack_offset"]:
                        gap = bytes(min(CHUNK, block["pack_offset"] - data.tell()))
                        require(data.write(gap) == len(gap), "short package-gap write")
                        pack_hash.update(gap)
                    require(data.write(raw) == len(raw), "short Block write")
                    pack_hash.update(raw)
                    line = _canonical_bytes(block) + b"\n"
                    require(journal.write(line) == len(line), "short journal write")
                    journal_hash.update(line)
                    if (i + 1) % checkpoint_blocks == 0 or i + 1 == len(copied):
                        source.verify_unchanged()
                        checkpoint(stage, contract_sha, i + 1, data, journal, pack_hash, journal_hash)
                        item = os.fstat(data.fileno())
                        disk = disk_budget(output.parent, total, min(item.st_size, item.st_blocks * 512))
                data.flush()
                os.fsync(data.fileno())
                journal.flush()
                os.fsync(journal.fileno())
            if data_path.name.endswith(".partial"):
                data_path.rename(stage / "experts.pack")
            new_index = {**index, "owner": owner, "blocks": copied, "pack_bytes": total, "pack_sha256": pack_hash.hexdigest(),
                "data_bytes": sum(b["useful_bytes"] for b in copied),
                "padding_bytes": sum(b["padding_bytes"] for b in copied) + (len(copied) - 1) * index["pack_gap_bytes"]}
            index_sha = sha(json_bytes(new_index))
            copy_receipt = dict(schema_version=1, kind=KIND, contract_sha256=contract_sha,
                source_index_sha256=source_index_sha256, source_binding_sha256=source_binding_sha256, plan_sha256=plan_sha256,
                destination_index_sha256=index_sha, destination_pack_sha256=pack_hash.hexdigest(),
                destination_pack_bytes=total, blocks=len(copied), source_pack_rehashed=False,
                source_selected_blocks_sha256_verified=True, repacked=False, worker_binding_created=False,
                resumed_blocks=resumed, source_blocks_read_this_invocation=len(copied) - resumed, disk=disk)
            _write_json_atomic(stage / "copy.json", copy_receipt)
            _write_json_atomic(stage / "index.json", new_index)  # Data durable; index last; root still absent.
            with closing(_SafeReader(stage / "experts.pack")) as final_data, closing(_SafeReader(stage / "index.json")) as final_index:
                read_metadata(final_index, index_sha, MAX_INDEX_BYTES)
                verified = verify_execution_package(stage)  # New owner package only, never original 730 GB.
                require(verified.package_sha256 == index_sha and verified.pack_sha256 == pack_hash.hexdigest() and
                        verified.blocks == len(copied) and verified.pack_bytes == total, "new owner package verification differs")
                final_data.verify_unchanged()
                read_metadata(final_index, index_sha, MAX_INDEX_BYTES)
            source.verify_unchanged()
            for reader, pin, limit in zip(readers, pins, bounds):
                read_metadata(reader, pin, limit)
            stage_files(stage)
            publish_staging_directory(stage, output)
            return dict(output=str(output), package_sha256=index_sha, copy_sha256=sha(json_bytes(copy_receipt)),
                        pack_sha256=verified.pack_sha256, pack_bytes=total, blocks=len(copied), resumed_blocks=resumed,
                        source_blocks_read_this_invocation=len(copied) - resumed, worker_binding_created=False)
    except BaseException:
        if stage is not None:
            print("Owner copy failure; private stage retained: " + str(stage), file=sys.stderr)
        raise


def bind_owner(package, copy_sha256, output):
    package, output = safe_path(package), safe_path(output)
    require(package not in (output, *output.parents), "binding output must be outside package")
    require(not os.path.lexists(output) and output.parent.is_dir(), "binding output already exists or parent absent")
    stage = None
    try:
        with ExitStack() as stack:
            reader = stack.enter_context(closing(_SafeReader(package / "copy.json")))
            receipt = read_metadata(reader, copy_sha256, MAX_INDEX_BYTES)
            integer(receipt["schema_version"], "copy receipt schema", 1, 1)
            require(receipt["kind"] == KIND and receipt["repacked"] is False and receipt["source_pack_rehashed"] is False and
                    receipt["source_selected_blocks_sha256_verified"] is True, "copy receipt contract differs")
            contract_reader = stack.enter_context(closing(_SafeReader(package / "copy-contract.json")))
            contract = read_metadata(contract_reader, receipt["contract_sha256"], MAX_INDEX_BYTES)
            integer(contract["schema_version"], "copy contract schema", 1, 1)
            require(contract["kind"] == KIND and contract["owner_policy"] == "expert_id_mod_owner_count",
                    "owner-copy contract differs")
            index_reader = stack.enter_context(closing(_SafeReader(package / "index.json")))
            index = read_metadata(index_reader, receipt["destination_index_sha256"], MAX_INDEX_BYTES)
            index_geometry(index)
            owner_count = integer(contract["owner_count"], "contract owner count", 65536, 1)
            owner_rank = integer(contract["owner_rank"], "contract owner rank", owner_count - 1)
            require(_canonical_bytes([[b["layer_id"], b["expert_id"]] for b in index["blocks"]]) == _canonical_bytes(contract["selected_keys"])
                    and len(index["blocks"]) == integer(receipt["blocks"], "receipt Blocks", 1 << 24, 1)
                    == integer(contract["expected_blocks"], "contract Blocks", 1 << 24, 1)
                    and index["pack_bytes"] == integer(receipt["destination_pack_bytes"], "receipt pack bytes", minimum=1)
                    == integer(contract["pack_bytes"], "contract pack bytes", minimum=1)
                    <= integer(contract["max_output_bytes"], "contract byte ceiling", minimum=1)
                    and index["pack_sha256"] == receipt["destination_pack_sha256"] and index["owner"] == contract["owner"],
                    "local package differs from admitted copy")
            require(all(b["expert_id"] % owner_count == owner_rank and b["layer_id"] in contract["layers"] for b in index["blocks"]),
                    "local package violates owner selection")
            data = stack.enter_context(closing(_SafeReader(package / "experts.pack")))
            require(data.identity.size == index["pack_bytes"], "local pack FD extent differs")
            disk_budget(output.parent, 0)
            verified = verify_execution_package(package)
            require(verified.package_sha256 == receipt["destination_index_sha256"], "local package index differs")
            binding = LocalBindingReceipt.from_dict(dict(schema_version=1, package_kind=index["package_kind"],
                index_sha256=verified.package_sha256, model_id=index["model_id"], revision=index["revision"],
                layout_sha256=index["source_layout_sha256"], owner=index["owner"], pack_relative_path="experts.pack",
                pack_sha256=verified.pack_sha256, content_verified=True, reader_mode=data.mode,
                resolved_path=str(data.path), file=asdict(data.identity)))
            _, stage = stage_for(output)
            _write_json_atomic(stage / "binding.json", binding.to_dict())
            data.verify_unchanged()
            for retained, pin in ((reader, copy_sha256), (contract_reader, receipt["contract_sha256"]),
                                  (index_reader, receipt["destination_index_sha256"])):
                read_metadata(retained, pin, MAX_INDEX_BYTES)
        publish_staging_directory(stage, output)
        return dict(role="routed-experts", owner=index["owner"], package_dir=str(package),
                    binding_receipt=str(output / "binding.json"), package_sha256=verified.package_sha256)
    except BaseException:
        if stage is not None:
            print("Owner binding failure; private stage retained: " + str(stage), file=sys.stderr)
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    copy = commands.add_parser("copy")
    for option in ("source-package", "source-binding", "plan", "output"):
        copy.add_argument("--" + option, type=Path, required=True)
    for option in ("source-index-sha256", "source-binding-sha256", "plan-sha256"):
        copy.add_argument("--" + option, type=digest, required=True)
    for option in ("owner-count", "owner-rank", "expected-blocks", "max-output-bytes"):
        copy.add_argument("--" + option, type=int, required=True)
    copy.add_argument("--owner", required=True)
    scope = copy.add_mutually_exclusive_group(required=True)
    scope.add_argument("--layer", dest="layers", type=int, action="append")
    scope.add_argument("--all-layers", action="store_true")
    copy.add_argument("--resume-staging", type=Path)
    copy.add_argument("--checkpoint-blocks", type=int, default=8)
    bind = commands.add_parser("bind")
    bind.add_argument("--package", type=Path, required=True)
    bind.add_argument("--copy-sha256", type=digest, required=True)
    bind.add_argument("--output", type=Path, required=True)
    args = vars(parser.parse_args(argv))
    command = args.pop("command")
    return copy_owner(**args) if command == "copy" else bind_owner(**args)


if __name__ == "__main__":
    try:
        print(json.dumps(main(), sort_keys=True, indent=2))
    except (ValueError, OSError, RuntimeError) as error:
        print(str(error), file=sys.stderr)
        raise SystemExit(1)
