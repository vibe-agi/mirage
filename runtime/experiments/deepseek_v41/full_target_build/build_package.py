"""Build one DeepSeek-V4.1 rank-local Model Package (decision D1: SPMD TP2/EP2).

Rank r's Package holds rank r's official TP2 shard of the Resident weights,
the rank-local C1 Plan, the owner-r routed Expert pool and, on rank 0 only,
both Engram tables.  Expert packs and Engram shards are EXISTING verified
payloads: never rebuilt, copied or hardlinked (a new link changes the inode's
ctime and would stale every existing Model Binding of that inode).  The
Package tree holds 0-byte placeholders at their paths; whoever binds or serves
the Package bind-mounts the real file over each placeholder (``mounts.json``)
and binding inherits the verified content identity of the very same inode.

Phases (idempotent, fail closed, writing only inside --output unless noted):
  rope      GPU, once: the 1,048,576-row compressed-attention YaRN literal under
            the official CUDA device policy, written to --rope-literal (+ .json
            receipt).  Shorter Plans use its prefix.
  prepare   model/plan.json (must equal the frozen Build plan) + control.json.
  resident  CPU: the rank's Resident pack from verified source shards.
  assemble  Expert index copy, placeholders, Engram descriptors,
            model/model.index.json, mounts.json, memory-budget.json.
  bind      inside a container with mounts.json applied: binding.json, then a
            Rule-H-sized activation.json and publication.json.

Example (Head, rank 0; see scratchpad v2 build script for the containers):
  python3 -B build_package.py --evidence E --build-plan P --rank 0 \\
    --output /tmp/mirage-dsv41-rank0-p131072 --phase prepare --source S
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
from pathlib import Path
import stat
import sys

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "src"))

from mirage.adapters.deepseek_v41_budget import deepseek_v41_memory_budget
from mirage.adapters.deepseek_v41_rank_audit import audit_rank_resident
from mirage.adapters.deepseek_v41_resident import (
    DeepseekV41ResidentCompiler,
    compile_deepseek_v41_rank_resident_recipes,
    compile_deepseek_v41_rope_literal,
)
from mirage.io_reader import BufferedPreadReader, LocalFileIdentity
from mirage.model_activation import MODEL_PAGE_TABLE_ENTRY_BYTES_V1
from mirage.model_binding import ModelBindingFile, ModelLocalBindingReceipt
from mirage.model_package import (
    describe_model_package_files,
    describe_model_runtime_package,
    verify_model_package,
)
from mirage.resident_build import ResidentBuildContract, compile_resident_package, reseal_resident_package
from mirage.rule_h import derive_rule_h, read_mem_total
from runtime.experiments.deepseek_v41.full_target_build.plan_build import (
    OWNERS,
    compile_rank_plans,
    load_contract,
)
from runtime.experiments.deepseek_v41.layer0_ffn.build_package import (
    LAYOUT_SHA,
    MODEL,
    REVISION,
    TOKENIZER_SHA,
    digest,
    encoded,
    put,
    read,
    require,
)

HASH_RECEIPT_SHA = "2c882d2594248377a89643773a6b257d32bddf803b80ab2f5d017a1c96433536"
ROPE_POSITIONS = 1_048_576
ROPE_ROW_BYTES = 32 * 2 * 4
ROPE_PREFIXES = (
    ("native-layer2-full/oracle/rope_positions0_1_fp32.bin", 512,
     "b50a45b77f4480dd8a9b214d1cd9f6ae1b94fe2c7c40dff28a6c763cde15fe4b"),
    ("native-layer24-full/oracle/rope_positions0_512_fp32.bin", 131_328,
     "a200fe1853de6354e53372e34550f6f21254660e0afd089e0675cd4cb8febc61"),
)
HASH_LITERALS = {
    "resident.engram.token_map": "token_map.i32",
    "resident.engram.primes": "primes.i64",
    "resident.engram.offsets": "offsets.i64",
    "resident.engram.multipliers": "multipliers.i64",
}
EXPERT_KERNEL = "deepseek_v41.fp4_routed_expert.v1"
EXPERT_QUANTIZATION = "fp4-e2m1-ue8m0-group32-v1"
SMALL_FILE_BYTES = 64 * 1024**2
MOUNTS_KIND = "deepseek-v41-rank-package-mounts"


def _definition(evidence: Path, build_plan_path: Path, rank: int):
    """Recompile rank ``rank``'s Plan and prove it equals the frozen Build plan."""
    require(rank in (0, 1), "rank must be 0 or 1")
    raw_build_plan = read(build_plan_path)
    build_plan = json.loads(raw_build_plan)
    require(build_plan.get("schema_version") == 1 and
            build_plan.get("kind") == "deepseek-v41-rank-package-build-plan" and
            build_plan.get("identity", {}).get("model_id") == MODEL and
            build_plan["identity"].get("revision") == REVISION and
            build_plan["identity"].get("source_layout_sha256") == LAYOUT_SHA,
            "frozen rank Build plan identity differs")
    require(digest(read(evidence / "bounded-inputs/reference/tokenizer.json")) ==
            TOKENIZER_SHA, "official tokenizer differs")
    inspection, contract = load_contract(evidence)
    max_positions = build_plan.get("target", {}).get("max_positions")
    plan = compile_rank_plans(contract, max_positions)[rank]
    frozen = build_plan["ranks"][rank]
    require(frozen.get("tp_rank") == rank and frozen.get("host") == OWNERS[rank] and
            frozen.get("plan_sha256") == digest(encoded(plan)),
            "frozen rank Build plan and compiled rank Plan differ")
    recipes = compile_deepseek_v41_rank_resident_recipes(contract, plan, rank)
    return raw_build_plan, build_plan, inspection, contract, plan, recipes


def _verify_sources(source: Path, rows: list[dict[str, object]]) -> bytes:
    """Prove each needed shard is the acquired, SHA-verified file (no rehash)."""
    payload = read(source / "acquisition.json")
    receipt = json.loads(payload)
    require(receipt.get("schema_version") == 1 and
            receipt.get("kind") == "deepseek-v41-text-source-acquisition" and
            receipt.get("model_id") == MODEL and receipt.get("revision") == REVISION,
            "source acquisition receipt differs")
    files = {item.get("path"): item for item in receipt.get("files", [])
             if isinstance(item, dict)}
    for row in rows:
        item = files.get(row["path"])
        require(item is not None and item.get("bytes") == row["bytes"] and
                item.get("sha256") == row["sha256"],
                "source acquisition content identity differs: " + str(row["path"]))
        reader = BufferedPreadReader(source / row["path"])
        try:
            identity = reader.identity
            require((identity.device, identity.inode, identity.size, identity.mtime_ns) ==
                    (item.get("device"), item.get("inode"), item.get("bytes"),
                     item.get("mtime_ns")),
                    "source file identity differs from its acquisition: " + str(row["path"]))
        finally:
            reader.close()
    return payload


def _hash_literals(evidence: Path) -> dict[str, bytes]:
    root = evidence / "native-engram-hash/oracle"
    receipt_payload = read(root / "receipt.json")
    require(digest(receipt_payload) == HASH_RECEIPT_SHA, "Engram hash Oracle receipt differs")
    receipt = json.loads(receipt_payload)
    literals = {}
    for view_id, filename in HASH_LITERALS.items():
        payload = read(root / filename)
        metadata = receipt.get("artifacts", {}).get(filename.rsplit(".", 1)[0], {})
        require(metadata.get("artifact") == filename and
                metadata.get("bytes") == len(payload) and
                metadata.get("sha256") == digest(payload),
                "Engram hash literal differs: " + filename)
        literals[view_id] = payload
    return literals


def _check_rope_prefixes(evidence: Path, rope: bytes) -> None:
    for relative, length, expected_sha in ROPE_PREFIXES:
        expected = read(evidence / relative)
        require(len(expected) == length and digest(expected) == expected_sha and
                rope[:length] == expected,
                "compressed RoPE literal differs from frozen Oracle: " + relative)


def _write_new(path: Path, payload: bytes) -> None:
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    try:
        view = memoryview(payload)
        while view:
            view = view[os.write(descriptor, view):]
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def build_rope_literal(evidence: Path, output: Path) -> dict[str, object]:
    """GPU: the full literal; prefixes of shorter direct builds must match it."""
    import torch
    require(torch.cuda.is_available(), "the RoPE literal Build requires CUDA")
    _inspection, contract = load_contract(evidence)
    rope = compile_deepseek_v41_rope_literal(contract, ROPE_POSITIONS, device="cuda")
    _check_rope_prefixes(evidence, rope)
    prefix_checks = {}
    for positions in (65_536, 131_072):
        direct = compile_deepseek_v41_rope_literal(contract, positions, device="cuda")
        require(direct == rope[:positions * ROPE_ROW_BYTES],
                f"RoPE row independence fails at {positions} positions")
        prefix_checks[str(positions)] = digest(direct)
    receipt = {
        "schema_version": 1, "kind": "deepseek-v41-compressed-rope-literal",
        "positions": ROPE_POSITIONS, "bytes": len(rope), "sha256": digest(rope),
        "row_bytes": ROPE_ROW_BYTES, "device": torch.cuda.get_device_name(),
        "torch": torch.__version__, "cuda": torch.version.cuda,
        "frozen_oracle_prefixes": [item[0] for item in ROPE_PREFIXES],
        "direct_prefix_sha256": prefix_checks,
    }
    if output.exists():
        require(read(output, limit=len(rope)) == rope, "a different RoPE literal exists")
    else:
        _write_new(output, rope)
    put(output.with_name(output.name + ".json"), receipt)
    return receipt


def _rope_prefix(evidence: Path, literal: Path, positions: int) -> tuple[bytes, str]:
    receipt_raw = read(literal.with_name(literal.name + ".json"))
    receipt = json.loads(receipt_raw)
    require(receipt.get("kind") == "deepseek-v41-compressed-rope-literal" and
            receipt.get("positions") == ROPE_POSITIONS and
            receipt.get("bytes") == ROPE_POSITIONS * ROPE_ROW_BYTES,
            "RoPE literal receipt differs")
    rope = read(literal, limit=receipt["bytes"])
    require(digest(rope) == receipt["sha256"], "RoPE literal bytes differ from receipt")
    _check_rope_prefixes(evidence, rope)
    return rope[:positions * ROPE_ROW_BYTES], digest(receipt_raw)


def _engram_descriptors(contract, build_plan: dict[str, object]) -> dict[int, dict[str, object]]:
    tables: dict[int, dict[str, object]] = {}
    for source in contract.source_tensors:
        if source.role in {"engram.embed.weight", "engram.embed.scale"}:
            tables.setdefault(source.layer_id, {})[source.role] = source.tensor
    frozen = {item["layer_id"]: item for item in build_plan["ranks"][0]["engram_tables"]}
    require(set(tables) == set(frozen) == {1, 14}, "Engram random-access table closure differs")
    result = {}
    for table_index, layer in enumerate(sorted(tables)):
        weight = tables[layer]["engram.embed.weight"]
        scale = tables[layer]["engram.embed.scale"]
        require(weight.shard == scale.shard == frozen[layer]["shard"],
                "Engram random-access shard placement differs")
        result[layer] = {
            "schema_version": 1,
            "kind": "deepseek-v41-engram-shard-store",
            "model_id": MODEL,
            "revision": REVISION,
            "source_layout_sha256": LAYOUT_SHA,
            "table": {
                "table_index": table_index,
                "layer_id": layer,
                "rows": weight.shape[0],
                "artifact_id": f"engram.layer{layer}.rows.shard",
                "weight": {"offset": weight.offset, "bytes": weight.storage_bytes,
                           "row_bytes": weight.shape[1], "dtype": weight.dtype},
                "scale": {"offset": scale.offset, "bytes": scale.storage_bytes,
                          "row_bytes": scale.shape[1], "dtype": scale.dtype},
            },
        }
    return result


def _placeholder(path: Path) -> None:
    """0-byte file that a bind mount covers; never a link to a bound inode."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        require(not path.is_symlink() and stat.S_ISREG(path.lstat().st_mode),
                "placeholder path is not a regular file: " + str(path))
        return
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    os.close(descriptor)


def _prior_records(paths: list[Path]) -> list[tuple[str, int, LocalFileIdentity]]:
    """(sha256, bytes, identity) facts of content-verified prior bindings."""
    records = []
    for path in paths:
        value = json.loads(read(path))
        require(value.get("content_verified") is True,
                "prior binding did not verify content: " + str(path))
        if value.get("binding_kind") == "mirage-model-local-binding":
            receipt = ModelLocalBindingReceipt.from_dict(value)
            records += [(item.content_sha256, item.content_bytes, item.file)
                        for item in receipt.files]
        else:
            # Standalone PackageRuntime LocalBinding (Worker owner pool export).
            file = value.get("file")
            require(isinstance(file, dict) and isinstance(value.get("pack_sha256"), str),
                    "prior binding kind is unsupported: " + str(path))
            identity = LocalFileIdentity(**{key: file[key] for key in (
                "device", "inode", "size", "mtime_ns", "ctime_ns")})
            records.append((value["pack_sha256"], identity.size, identity))
    return records


def _hash_descriptor(descriptor: int, size: int) -> str:
    result = hashlib.sha256()
    offset = 0
    while offset != size:
        payload = os.pread(descriptor, min(8 * 1024**2, size - offset), offset)
        require(payload, "short read while binding")
        result.update(payload)
        offset += len(payload)
    return result.hexdigest()


def bind_with_inheritance(package: Path, receipt_path: Path, root_sha: str,
                          prior: list[tuple[str, int, LocalFileIdentity]], *,
                          hash_large: frozenset[str] | None = frozenset(("resident-pack",))
                          ) -> ModelLocalBindingReceipt:
    """Bind every Package file; large payloads must be a previously verified inode.

    Small files and the listed roles (every role when ``hash_large`` is None)
    are hashed now; any other large payload
    (an Expert pack or Engram shard) must have exactly the identity, SHA-256
    and size of a content-verified prior binding, else binding fails closed.
    """
    verify_model_package(package, payload_hashes=False)
    known = {(sha, size, identity) for sha, size, identity in prior}
    files = []
    flags = os.O_RDONLY | os.O_NONBLOCK | os.O_CLOEXEC | os.O_NOFOLLOW
    for contract in describe_model_package_files(package):
        path = package / contract.relative_path
        descriptor = os.open(path, flags)
        try:
            observed = os.fstat(descriptor)
            require(stat.S_ISREG(observed.st_mode) and observed.st_size == contract.bytes,
                    "Package file is absent, unmounted or resized: " + contract.relative_path)
            identity = LocalFileIdentity.from_stat(observed)
            if contract.bytes <= SMALL_FILE_BYTES or hash_large is None or contract.role in hash_large:
                require(_hash_descriptor(descriptor, contract.bytes) == contract.sha256,
                        "Package file content differs: " + contract.relative_path)
            else:
                require((contract.sha256, contract.bytes, identity) in known,
                        "large payload is not a previously verified inode: " +
                        contract.relative_path)
            require(LocalFileIdentity.from_stat(os.fstat(descriptor)) == identity and
                    LocalFileIdentity.from_stat(path.stat()) == identity,
                    "Package file changed while binding: " + contract.relative_path)
            files.append(ModelBindingFile(
                file_id=contract.file_id, role=contract.role,
                relative_path=contract.relative_path, content_sha256=contract.sha256,
                content_bytes=contract.bytes, file=identity))
        finally:
            os.close(descriptor)
    require(files and files[0].content_sha256 == root_sha, "Package root identity differs")
    receipt = ModelLocalBindingReceipt(
        schema_version=1, binding_kind="mirage-model-local-binding",
        model_index_sha256=root_sha, content_verified=True, files=tuple(files))
    put(receipt_path, receipt.to_dict())
    return receipt


def _owned_closure(package: Path, plan: dict[str, object], owner: str) -> int:
    """Every Expert block of the pool is in its domain's owned range, once."""
    index = json.loads(read(package / "experts" / owner / "index.json"))
    require(index.get("owner") == owner and index.get("kernel_id") == EXPERT_KERNEL and
            index.get("quantization_id") == EXPERT_QUANTIZATION,
            "owner Expert index contract differs")
    owned = {(domain["layer_id"], expert)
             for domain in plan["routed_domains"]
             for expert in range(domain["owned_expert_start"],
                                 domain["owned_expert_start"] + domain["owned_expert_count"])}
    keys = [(block["layer_id"], block["expert_id"]) for block in index["blocks"]]
    require(len(keys) == len(set(keys)) and set(keys) == owned,
            "owner Expert pool differs from the rank Plan's owned ranges")
    return len(keys)


def run(args):
    evidence = args.evidence.resolve()
    if args.phase == "rope":
        require(args.rope_literal is not None, "--rope-literal is required")
        return build_rope_literal(evidence, args.rope_literal)
    stage = args.output.absolute()
    require(stage.parent.is_dir() and ".." not in stage.parts and
            all(not item.is_symlink() for item in (stage, *stage.parents)),
            "stage must be an explicit ordinary directory")
    rank = args.rank
    owner = OWNERS[rank]
    (raw_build_plan, build_plan, inspection, contract, plan,
     recipes) = _definition(evidence, args.build_plan.resolve(), rank)
    frozen = build_plan["ranks"][rank]
    package = stage / "model"
    control = {
        "schema_version": 1, "model_id": MODEL, "revision": REVISION,
        "source_layout_sha256": LAYOUT_SHA, "tp_rank": rank, "owner": owner,
        "build_plan_sha256": digest(raw_build_plan), "model_plan_sha256": frozen["plan_sha256"],
        "max_positions": plan["limits"]["max_positions"],
        "resident_views": frozen["resident_views"],
    }
    if args.phase == "prepare":
        package.mkdir(parents=True, exist_ok=True)
        put(package / "plan.json", plan)
        put(stage / "control.json", control)
        return control
    require(json.loads(read(stage / "control.json")) == control and
            read(package / "plan.json") == encoded(plan),
            "rank Build prepare admission is missing or differs")

    if args.phase == "resident":
        require(args.source is not None and args.rope_literal is not None,
                "--source and --rope-literal are required")
        acquisition = _verify_sources(args.source.resolve(),
                                      build_plan["sources"]["resident_shards"])
        literals = _hash_literals(evidence)
        rope, rope_receipt_sha = _rope_prefix(
            evidence, args.rope_literal, plan["limits"]["max_positions"])
        literals["resident.rope.compressed"] = rope
        result = compile_resident_package(
            package / "plan.json", inspection, args.source.resolve(), package / "resident",
            contract=ResidentBuildContract(
                compiler_id="mirage.deepseek_v41.rank_resident.v1",
                config_sha256=contract.config_canonical_sha256,
                transform_contract={
                    "source_layout_sha256": LAYOUT_SHA,
                    "transform": f"official-tp2-rank{rank}-shard-v2",
                    "engram_hash_receipt_sha256": HASH_RECEIPT_SHA,
                    "rope_literal_receipt_sha256": rope_receipt_sha,
                    "build_plan_sha256": digest(raw_build_plan),
                    "acquisition_receipt_sha256": digest(acquisition),
                }),
            recipes=recipes,
            compile_recipe=DeepseekV41ResidentCompiler(
                {item.recipe_id: item for item in recipes}, literals),
            checkpoint_recipes=8)
        headers = [(item.name, item.dtype, item.shape) for item in inspection.tensor_records]
        audit = audit_rank_resident(headers, result["views"], tp_rank=rank,
                                    compress_ratios=contract.compress_ratios)
        require(len(result["views"]) == frozen["resident_views"] and
                result["data_bytes"] == frozen["resident_bytes_before_alignment"] and
                audit["official_rank_shard_bytes"] ==
                frozen["byte_audit"]["official_rank_shard_bytes"],
                "rank Resident Package closure differs")
        put(stage / "byte-audit.json", audit)
        return {"phase": "resident", "views": len(result["views"]),
                "data_bytes": result["data_bytes"], "pack_bytes": result["pack_bytes"],
                "official_rank_shard_bytes": audit["official_rank_shard_bytes"]}

    if args.phase == "assemble":
        require(args.expert_index is not None and args.expert_pack is not None,
                "--expert-index and --expert-pack are required")
        expert_dir = package / "experts" / owner
        expert_dir.mkdir(parents=True, exist_ok=True)
        index_raw = read(args.expert_index)
        index = json.loads(index_raw)
        require(index.get("owner") == owner and
                index.get("pack_bytes") == frozen["expert_pool"]["pack_bytes"] and
                len(index.get("blocks", [])) == frozen["expert_pool"]["blocks"],
                "existing owner Expert index differs from the Build plan")
        if (expert_dir / "index.json").exists():
            require(read(expert_dir / "index.json") == index_raw,
                    "a different owner Expert index exists")
        else:
            _write_new(expert_dir / "index.json", index_raw)
        _placeholder(expert_dir / "experts.pack")
        mounts = [{"target": f"model/experts/{owner}/experts.pack",
                   "source": str(args.expert_pack), "bytes": index["pack_bytes"],
                   "sha256": index["pack_sha256"]}]
        artifacts = []
        if rank == 0:
            require(args.source is not None, "--source is required for rank 0 Engram tables")
            for layer, descriptor in _engram_descriptors(contract, build_plan).items():
                table = next(item for item in frozen["engram_tables"]
                             if item["layer_id"] == layer)
                _verify_sources(args.source.resolve(), [{
                    "path": table["shard"], "bytes": table["bytes"],
                    "sha256": table["sha256"]}])
                descriptor_path = package / "artifacts" / f"engram-layer{layer}.json"
                descriptor_path.parent.mkdir(parents=True, exist_ok=True)
                put(descriptor_path, descriptor)
                descriptor_payload = read(descriptor_path)
                shard_path = package / "artifacts" / table["shard"]
                _placeholder(shard_path)
                host_dir = args.engram_host_dir or args.source.resolve()
                mounts.append({"target": f"model/artifacts/{table['shard']}",
                               "source": str(host_dir / table["shard"]),
                               "bytes": table["bytes"], "sha256": table["sha256"]})
                artifacts += [
                    {"artifact_id": f"engram.layer{layer}.rows.descriptor",
                     "role": "random-access-index",
                     "relative_path": f"artifacts/engram-layer{layer}.json",
                     "sha256": digest(descriptor_payload), "bytes": len(descriptor_payload)},
                    {"artifact_id": f"engram.layer{layer}.rows.shard",
                     "role": "random-access-store",
                     "relative_path": f"artifacts/{table['shard']}",
                     "sha256": table["sha256"], "bytes": table["bytes"]},
                ]
        resident = json.loads(read(package / "resident/index.json"))
        root = {
            "schema_version": 1,
            "package_kind": "mirage-model-execution-package",
            "compiler_id": "mirage.deepseek_v41.rank_local_text.v1",
            "identity": plan["identity"],
            "plan": {"relative_path": "plan.json",
                     "index_sha256": digest(read(package / "plan.json"))},
            "resident": {"relative_path": "resident/index.json",
                         "index_sha256": digest(read(package / "resident/index.json"))},
            "experts": [{"owner": owner, "relative_path": f"experts/{owner}/index.json",
                         "index_sha256": digest(index_raw)}],
            **({"artifacts": artifacts} if artifacts else {}),
            "totals": {"resident_pack_bytes": resident["pack_bytes"],
                       "expert_pack_bytes": index["pack_bytes"],
                       "expert_blocks": len(index["blocks"]), "expert_packages": 1},
        }
        put(package / "model.index.json", root)
        root_sha = digest(read(package / "model.index.json"))
        verify_model_package(package, payload_hashes=False)
        blocks = _owned_closure(package, plan, owner)
        put(stage / "mounts.json", {"schema_version": 1, "kind": MOUNTS_KIND,
                                    "model_index_sha256": root_sha, "mounts": mounts})
        budget = deepseek_v41_memory_budget(
            plan, tp_rank=rank, model_index_sha256=root_sha,
            plan_sha256=frozen["plan_sha256"], resident_pack_bytes=resident["pack_bytes"],
            expert_block_count=blocks, slot_bytes=index["arena_slot_bytes"],
            resident_device_copy=not args.no_device_copy)
        put(stage / "memory-budget.json", budget)
        return {"phase": "assemble", "model_index_sha256": root_sha,
                "expert_blocks": blocks, "mounts": mounts}

    require(args.phase == "bind", "unknown phase")
    root_sha = digest(read(package / "model.index.json"))
    mounts = json.loads(read(stage / "mounts.json"))
    require(mounts.get("kind") == MOUNTS_KIND and mounts.get("model_index_sha256") == root_sha,
            "mounts.json belongs to another Package root")
    prior = _prior_records([path.resolve() for path in args.prior_binding])
    if not (stage / "binding.json").exists():
        hashed = frozenset(("resident-pack",) + (
            ("expert-pack", "random-access-store") if args.hash_large_payloads else ()))
        bind_with_inheritance(package, stage / "binding.json", root_sha, prior,
                              hash_large=hashed)
    runtime = describe_model_runtime_package(package)
    pool = runtime.expert_pools[0]
    budget_raw = read(stage / "memory-budget.json")
    budget = json.loads(budget_raw)
    require(budget.get("model_index_sha256") == root_sha,
            "memory-budget.json belongs to another Package root")
    mem_total = read_mem_total() if args.mem_total is None else args.mem_total
    rule_h = derive_rule_h(budget, mem_total_bytes=mem_total, external_bytes=args.external)
    slots, stream = rule_h["expert_slots"], rule_h["stream_slots"]
    activation = {
        "schema_version": 1,
        "runtime_abi": "mirage-model-runtime-v1",
        "target": plan["identity"],
        "model_package_dir": "model",
        "binding_receipt": "binding.json",
        "model_index_sha256": root_sha,
        "limits": {"sessions": 1, "positions": plan["limits"]["max_positions"],
                   "cuda_uma_ceiling_bytes": rule_h["cuda_uma_ceiling_bytes"]},
        # slots = the LRU cache; stream_slots = the scan-resistant prefill ring
        # (one owned layer, V7); one demand wave may fault both (queue depth).
        "expert_pools": [{"pool_id": "text-routed", "kernel_id": pool.kernel_id,
                          "quantization_id": pool.quantization_id, "slots": slots,
                          "stream_slots": stream, "demand_slots": 1, "prewarm_blocks": 0}],
        "io": {"mode": "io-uring-direct", "queue_depth": slots + stream,
               "register_files": True, "register_buffers": "disabled"},
        "integrity": {"activation": "verified-model-binding", "fault": "retained-fd"},
    }
    from mirage.model_activation import (
        parse_model_activation_manifest,
        validate_model_activation,
    )
    admitted = validate_model_activation(parse_model_activation_manifest(activation, base=stage))
    require(admitted.budget.expert_page_table_bytes ==
            runtime.expert_block_count * MODEL_PAGE_TABLE_ENTRY_BYTES_V1 and
            admitted.budget.expert_arena_bytes == (slots + stream) * pool.arena_slot_bytes,
            "activation ledger differs")
    put(stage / "activation.json", activation)
    result = {"phase": "bind", "tp_rank": rank, "model_index_sha256": root_sha,
              "activation_sha256": digest(read(stage / "activation.json")),
              "memory_budget_sha256": digest(budget_raw), "rule_h": rule_h,
              "loader_ledger": admitted.budget.to_dict(),
              "model_executed": False, "numeric_comparison_passed": False}
    put(stage / "publication.json", result)
    return result


# ---- TP4 (world 4, official 1017; docs/plans/deepseek-v41-tp4-dspark.md) -------------------
#
#   tp4-prepare   model/plan.json (must equal the frozen TP4 Build plan) + control.json
#   tp4-resident  CPU: the rank's world-4 Resident pack from the official source shards;
#                 literal views inherited verbatim from an accepted 1017 resident package
#   tp4-assemble  colsplit4 Expert index + placeholder, Engram descriptors (rank 0),
#                 model.index.json, mounts.json, memory-budget.json, tp4-profile.json
#   tp4-bind      inside a container with mounts.json applied: binding.json, activation.json
#   tp4-reseal-resident
#                 CPU, no source payload reads: re-point an existing model/resident/ at a
#                 re-prepared Plan that added no Resident operand (M6 main_hidden), proving
#                 the index is the previous Build plan's build of exactly the new Plan's views
#                 (--previous-build-plan-sha256, --previous-plan-sha256); the pack is
#                 verified, not rebuilt (docs/plans/deepseek-v41-dspark-m5-rebind.md)
#   tp4-dspark    CPU: the rank's DSpark drafter package (model/dspark/: plan-stub.json,
#                 resident/, experts/rank<r>/, byte-audit.json) from the official mtp.*
#                 shards; no target Build plan (docs/plans/deepseek-v41-dspark-integration.md M2)
#   tp4-dspark-adopt  CPU: <stage>/dspark/model/ = the loadable drafter package (M3a's rank
#                 Plan as plan.json, M2's Resident index re-pointed, hard-linked packs,
#                 root with shared_operands) + adoption.json (M3c)
#   tp4-dspark-bind   <stage>/dspark/{binding.json,activation.json} (--ceiling: the drafter's
#                 cuda_uma_ceiling_bytes from the M5 budget)
#   tp4-layer-range  CPU, no checkpoint: pipeline stage --stage of --stages ([--layer-begin,
#                 --layer-end)) of rank --rank, derived from the full TP4 stage --parent-stage
#                 by byte copies of its Resident views and Expert blocks (no links, no re-cut;
#                 deepseek_v41_tp4_layer_range, docs/plans/2026-10-27-tp-world-n.md A1); then
#                 tp4-bind (hashes the new packs) and, with --dspark, tp4-dspark-bind

TP4_LITERAL_VIEWS = ("resident.engram.token_map", "resident.engram.primes",
                     "resident.engram.offsets", "resident.engram.multipliers",
                     "resident.rope.compressed")


# The five literal views, generated from their documented official sources:
#   Engram hash tables: the checkpoint's own inference/engram.py (EngramLayout,
#     NgramHashState with the checkpoint tokenizer) over inference/config.json;
#   compressed RoPE: compile_deepseek_v41_rope_literal (the YaRN table of the
#     official precompute_freqs_cis) over the checkpoint config, 1,048,576 rows.
# Pins: tests/fixtures/deepseek_v41_engram_hash/receipt.json (same engram.py
# 11f35ecb... and tokenizer c90dfa01... as 1017) and the accepted CUDA RoPE
# literal 05106ae8...; a generated file that differs fails closed.
TP4_LITERAL_KIND = "deepseek-v41-tp4-literals"
TP4_ENGRAM_SOURCE_SHA256 = "11f35ecbead8150c35aa002b3d180ef290b05a25afe883a11884f94d476d3897"
TP4_TOKENIZER_SHA256 = "c90dfa01249db1be4245780a052ede752e1361c612ac6d08e2bdada7d599476b"
TP4_LITERAL_FILES = {  # view id: (file, bytes, sha256)
    "resident.engram.token_map": ("token_map.i32", 517_120, None),
    "resident.engram.primes": ("primes.i64", 384, None),
    "resident.engram.offsets": ("offsets.i64", 384, None),
    "resident.engram.multipliers": ("multipliers.i64", 64, None),
    "resident.rope.compressed": ("rope_compressed_p1048576.f32", 268_435_456,
                                 "05106ae8c428f59e11ea3e53aeda4e5fa8e31b554d2b30c652e0f03e074cd1e8"),
}
_ENGRAM_FIXTURE = REPO / "tests/fixtures/deepseek_v41_engram_hash/receipt.json"


def tp4_literal_pins() -> dict[str, tuple[str, int, str]]:
    """{view id: (file, bytes, sha256)}; Engram pins from the repository receipt."""
    receipt = json.loads(_ENGRAM_FIXTURE.read_bytes())
    require(digest(_ENGRAM_FIXTURE.read_bytes()) == HASH_RECEIPT_SHA and
            receipt.get("engram_source_sha256") == TP4_ENGRAM_SOURCE_SHA256 and
            receipt.get("tokenizer_json_sha256") == TP4_TOKENIZER_SHA256,
            "Engram literal pin receipt differs")
    artifacts = {row["artifact"]: row for row in receipt["artifacts"].values()}
    pins = {}
    for view_id, (name, size, sha) in TP4_LITERAL_FILES.items():
        if sha is None:
            require(name in artifacts and artifacts[name]["bytes"] == size,
                    "Engram literal pin differs: " + name)
            sha = artifacts[name]["sha256"]
        pins[view_id] = (name, size, sha)
    return pins


def official_engram_tables(engram_module, cfg: dict, token_map=None) -> dict[str, bytes]:
    """primes/offsets/multipliers (and token_map when given) via official engram.py."""
    import numpy as np
    from types import SimpleNamespace
    args = SimpleNamespace(**{key: cfg[key] for key in (
        "engram_layer_ids", "engram_vocab_size", "engram_num_embeddings", "engram_max_ngram_size",
        "engram_pad_id", "engram_compressed_vocab_size", "engram_n_heads", "engram_head_dim")},
        max_batch_size=1, max_seq_len=1)
    layout = engram_module.EngramLayout.from_args(args)
    flat = [[p for per_ngram in layer for p in per_ngram] for layer in layout.primes]
    offsets = np.array([np.cumsum([0, *sizes[:-1]]) for sizes in flat], dtype=np.int64)
    multipliers = engram_module.compute_hash_multipliers(
        layout.layer_ids, layout.max_ngram_size, args.engram_compressed_vocab_size)
    tables = {"resident.engram.primes": np.array(layout.primes, dtype=np.int64).tobytes(),
              "resident.engram.offsets": offsets.tobytes(),
              "resident.engram.multipliers": multipliers.numpy().astype(np.int64).tobytes()}
    if token_map is not None:
        tables["resident.engram.token_map"] = np.array(token_map, dtype=np.int32).tobytes()
    return tables


class OfficialTokenizerView:
    """What the official ``build_compressed_token_map`` reads of a tokenizer, without transformers.

    The function uses only ``tokenizer.backend_tokenizer`` (the Rust ``tokenizers.Tokenizer``:
    ``decode``, ``id_to_token``) and ``len(tokenizer)``. For the checkpoint's
    ``PreTrainedTokenizerFast`` (tokenizer_config.json: no tokens beyond tokenizer.json) the backend
    is ``Tokenizer.from_file(tokenizer.json)`` and ``len`` is
    ``get_vocab_size(with_added_tokens=True)`` (transformers' ``PreTrainedTokenizerFast.__len__``):
    129,280 ids. The resulting token map is checked against its pin (c60a8632...), so a different
    view fails closed; tokenizers 0.23.3 reproduces the pin (2026-10-27).
    """

    def __init__(self, tokenizer_json: Path):
        from tokenizers import Tokenizer
        self.backend_tokenizer = Tokenizer.from_file(str(tokenizer_json))

    def __len__(self) -> int:
        return self.backend_tokenizer.get_vocab_size(with_added_tokens=True)


def generate_tp4_literals(source: Path, output: Path, *, rope_device: str = "cuda") -> dict:
    """Write the five literal files + receipt from the official checkpoint sources."""
    import importlib.util
    from runtime.experiments.deepseek_v41.full_target_build.plan_build import load_tp4_source
    source = Path(source).resolve()
    engram_path, tokenizer_path = source / "inference/engram.py", source / "tokenizer.json"
    require(digest(read(engram_path)) == TP4_ENGRAM_SOURCE_SHA256, "official engram.py differs")
    require(digest(read(tokenizer_path)) == TP4_TOKENIZER_SHA256, "official tokenizer differs")
    cfg = json.loads(read(source / "inference/config.json"))
    spec = importlib.util.spec_from_file_location("official_engram_1017", engram_path)
    engram_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(engram_module)
    token_map, vocab_size = engram_module.build_compressed_token_map(OfficialTokenizerView(tokenizer_path))
    require(vocab_size == cfg["engram_compressed_vocab_size"], "compressed Engram vocab differs")
    tables = official_engram_tables(engram_module, cfg, token_map)
    _inspection, contract = load_tp4_source(source)
    tables["resident.rope.compressed"] = compile_deepseek_v41_rope_literal(
        contract, ROPE_POSITIONS, device=rope_device)
    pins = tp4_literal_pins()
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    files = {}
    for view_id, (name, size, sha) in pins.items():
        payload = tables[view_id]
        require(len(payload) == size and digest(payload) == sha,
                f"generated literal differs from its pin: {view_id}")
        _write_new(output / name, payload)
        files[view_id] = {"file": name, "bytes": size, "sha256": sha}
    receipt = {"schema_version": 1, "kind": TP4_LITERAL_KIND, "source": str(source),
               "engram_source_sha256": TP4_ENGRAM_SOURCE_SHA256,
               "tokenizer_json_sha256": TP4_TOKENIZER_SHA256,
               "inference_config_sha256": digest(read(source / "inference/config.json")),
               "rope_device": rope_device, "rope_positions": ROPE_POSITIONS, "files": files}
    put(output / "literals.json", receipt)
    return receipt


def load_tp4_literals(directory: Path, plan: dict) -> tuple[dict[str, bytes], dict]:
    """Literal view bytes of a tp4-literals directory, checked against pins and the Plan."""
    directory = Path(directory)
    raw = read(directory / "literals.json")
    receipt = json.loads(raw)
    require(receipt.get("kind") == TP4_LITERAL_KIND, "TP4 literal receipt kind differs")
    pins = tp4_literal_pins()
    operands = {item["view_id"]: item for item in plan["resident_operands"]
                if item["view_id"] in TP4_LITERAL_VIEWS}
    require(set(operands) == set(TP4_LITERAL_VIEWS) == set(receipt.get("files", {})),
            "TP4 Plan literal views differ")
    literals = {}
    for view_id, (name, size, sha) in pins.items():
        require(receipt["files"][view_id] == {"file": name, "bytes": size, "sha256": sha} and
                operands[view_id]["bytes"] == size, "literal pin differs: " + view_id)
        payload = read(directory / name, limit=size)
        require(len(payload) == size and digest(payload) == sha, "literal bytes differ: " + view_id)
        literals[view_id] = payload
    return literals, {"literals_receipt_sha256": digest(raw),
                      "views": {view_id: pin[2] for view_id, pin in pins.items()}}


def _tp4_definition(source: Path, build_plan_path: Path, rank: int):
    from runtime.experiments.deepseek_v41.full_target_build.plan_build import (
        TP4_KIND, compile_tp4_rank_plans, load_tp4_source)
    require(rank in range(4), "TP4 rank must be 0..3")
    raw = read(build_plan_path)
    build_plan = json.loads(raw)
    require(build_plan.get("schema_version") == 1 and build_plan.get("kind") == TP4_KIND,
            "frozen TP4 Build plan kind differs")
    inspection, contract = load_tp4_source(source)
    require(build_plan["identity"]["source_layout_sha256"] == inspection.layout_sha256,
            "TP4 source layout differs from the Build plan")
    plan = compile_tp4_rank_plans(contract, model_id=inspection.model_id,
                                  revision=inspection.revision)[rank]
    frozen = build_plan["ranks"][rank]
    require(frozen.get("tp_rank") == rank and frozen.get("plan_sha256") == digest(encoded(plan)),
            "frozen TP4 Build plan and compiled rank Plan differ")
    recipes = compile_deepseek_v41_rank_resident_recipes(contract, plan, rank)
    return raw, build_plan, inspection, contract, plan, recipes


def _tp4_engram_descriptors(contract, inspection) -> dict[int, dict]:
    tables: dict[int, dict] = {}
    for source in contract.source_tensors:
        if source.role in {"engram.embed.weight", "engram.embed.scale"}:
            tables.setdefault(source.layer_id, {})[source.role] = source.tensor
    require(set(tables) == {1, 14}, "Engram random-access table closure differs")
    result = {}
    for table_index, layer in enumerate(sorted(tables)):
        weight, scale = tables[layer]["engram.embed.weight"], tables[layer]["engram.embed.scale"]
        require(weight.shard == scale.shard, "an Engram table spans shards")
        result[layer] = {
            "schema_version": 1, "kind": "deepseek-v41-engram-shard-store",
            "model_id": inspection.model_id, "revision": inspection.revision,
            "source_layout_sha256": inspection.layout_sha256,
            "table": {"table_index": table_index, "layer_id": layer, "rows": weight.shape[0],
                      "artifact_id": f"engram.layer{layer}.rows.shard",
                      "weight": {"offset": weight.offset, "bytes": weight.storage_bytes,
                                 "row_bytes": weight.shape[1], "dtype": weight.dtype},
                      "scale": {"offset": scale.offset, "bytes": scale.storage_bytes,
                                "row_bytes": scale.shape[1], "dtype": scale.dtype}},
        }
    return result


def assemble_tp4_stage(stage: Path, *, plan: dict, frozen: dict, rank: int, index_raw: bytes,
                       expert_pack: Path, engram: list, engram_host_dir: Path,
                       mem_total_bytes: int | None = None, dspark_reserve_bytes: int = 0,
                       resident_device_copy: bool = True) -> dict:
    """Write the stage documents the TP group admission reads (tp_group_target.cpp).

    Needs model/plan.json and model/resident/ (tp4-prepare, tp4-resident);
    writes model/experts/rank<r>/index.json (+ the pack placeholder), rank 0's
    Engram descriptors and placeholders, model/model.index.json, mounts.json,
    memory-budget.json and tp4-profile.json (Rule H on this rank's host
    MemTotal unless ``mem_total_bytes`` is given). ``engram`` is
    [(layer, descriptor)] on rank 0 and empty elsewhere.
    """
    from mirage.adapters import deepseek_v41_nvfp4_colsplit as colsplit
    from mirage.adapters.deepseek_v41_tp_profile import derive_tp4_rank_profile
    package, owner, pool = stage / "model", f"rank{rank}", frozen["expert_pool"]
    require(bool(engram) == (rank == 0), "Engram row stores belong to rank 0 only")
    index = json.loads(index_raw)
    require(index.get("owner") == owner and index.get("kernel_id") == colsplit.TP4_EXPERTS.kernel_id and
            index.get("arena_slot_bytes") == pool["slot_bytes"] and
            index.get("pack_bytes") == pool["pack_bytes"] and
            index.get("data_bytes") == pool["data_bytes"] and
            index.get("quantization", {}).get("layout_sha256") == pool["layout_sha256"] and
            [(b["layer_id"], b["expert_id"]) for b in index.get("blocks", [])] ==
            [(layer, expert) for layer in range(40) for expert in range(384)],
            "colsplit4 Expert index differs from the TP4 Build plan")
    expert_dir = package / "experts" / owner
    expert_dir.mkdir(parents=True, exist_ok=True)
    if (expert_dir / "index.json").exists():
        require(read(expert_dir / "index.json", limit=1 << 30) == index_raw, "a different Expert index exists")
    else:
        _write_new(expert_dir / "index.json", index_raw)
    _placeholder(expert_dir / "experts.pack")
    mounts = [{"target": f"model/experts/{owner}/experts.pack", "source": str(expert_pack),
               "bytes": index["pack_bytes"], "sha256": index["pack_sha256"]}]
    artifacts = []
    for layer, descriptor in engram:
        table = next(t for t in frozen["engram_tables"] if t["layer_id"] == layer)
        descriptor_path = package / "artifacts" / f"engram-layer{layer}.json"
        descriptor_path.parent.mkdir(parents=True, exist_ok=True)
        put(descriptor_path, descriptor)
        payload = read(descriptor_path)
        _placeholder(package / "artifacts" / table["path"])
        mounts.append({"target": f"model/artifacts/{table['path']}",
                       "source": str(Path(engram_host_dir) / table["path"]), "bytes": table["bytes"],
                       "sha256": table.get("sha256")})
        artifacts += [
            {"artifact_id": f"engram.layer{layer}.rows.descriptor", "role": "random-access-index",
             "relative_path": f"artifacts/engram-layer{layer}.json",
             "sha256": digest(payload), "bytes": len(payload)},
            {"artifact_id": f"engram.layer{layer}.rows.shard", "role": "random-access-store",
             "relative_path": f"artifacts/{table['path']}", "sha256": table.get("sha256"),
             "bytes": table["bytes"]}]
    resident = json.loads(read(package / "resident/index.json"))
    root = {"schema_version": 1, "package_kind": "mirage-model-execution-package",
            "compiler_id": "mirage.deepseek_v41.rank_local_text.v1", "identity": plan["identity"],
            "plan": {"relative_path": "plan.json", "index_sha256": digest(read(package / "plan.json"))},
            "resident": {"relative_path": "resident/index.json",
                         "index_sha256": digest(read(package / "resident/index.json"))},
            "experts": [{"owner": owner, "relative_path": f"experts/{owner}/index.json",
                         "index_sha256": digest(index_raw)}],
            **({"artifacts": artifacts} if artifacts else {}),
            "totals": {"resident_pack_bytes": resident["pack_bytes"],
                       "expert_pack_bytes": index["pack_bytes"],
                       "expert_blocks": len(index["blocks"]), "expert_packages": 1}}
    put(package / "model.index.json", root)
    root_sha = digest(read(package / "model.index.json"))
    verify_model_package(package, payload_hashes=False)
    put(stage / "mounts.json", {"schema_version": 1, "kind": MOUNTS_KIND,
                                "model_index_sha256": root_sha, "mounts": mounts})
    profile = derive_tp4_rank_profile(
        plan=plan, tp_rank=rank, model_index_sha256=root_sha, plan_sha256=frozen["plan_sha256"],
        resident_pack_bytes=resident["pack_bytes"], mem_total_bytes=mem_total_bytes,
        dspark_reserve_bytes=dspark_reserve_bytes, resident_device_copy=resident_device_copy)
    put(stage / "memory-budget.json", profile["memory_budget"])
    put(stage / "tp4-profile.json", profile)
    return {"phase": "tp4-assemble", "model_index_sha256": root_sha,
            "headroom_bytes": profile["totals"]["headroom_bytes"], "mounts": mounts}


def write_tp4_activation(stage: Path) -> dict:
    """activation.json from the validated profile (after binding.json exists)."""
    from mirage.adapters.deepseek_v41_tp_profile import validate_tp4_rank_profile
    from mirage.model_activation import parse_model_activation_manifest, validate_model_activation
    root_sha = digest(read(stage / "model" / "model.index.json"))
    profile = json.loads(read(stage / "tp4-profile.json"))
    if "pipeline" in profile:  # a layer-range stage (tp4-layer-range)
        from mirage.adapters.deepseek_v41_tp4_pipeline import validate_tp4_stage_profile
        validate_tp4_stage_profile(profile)
    else:
        validate_tp4_rank_profile(profile)
    require(profile["activation"]["model_index_sha256"] == root_sha, "TP4 profile belongs to another root")
    require((stage / "binding.json").is_file(), "binding.json is missing")
    validate_model_activation(parse_model_activation_manifest(profile["activation"], base=stage))
    put(stage / "activation.json", profile["activation"])
    return {"model_index_sha256": root_sha, "activation_sha256": digest(read(stage / "activation.json"))}


def run_tp4(args):
    from mirage.adapters.deepseek_v41_tp4_audit import audit_tp4_rank_resident
    from mirage.adapters.deepseek_v41_tp_profile import TP4_DSPARK_RESERVE_BYTES
    stage = args.output.absolute()
    require(stage.parent.is_dir() and ".." not in stage.parts and
            all(not item.is_symlink() for item in (stage, *stage.parents)),
            "stage must be an explicit ordinary directory")
    if args.phase == "tp4-bind":
        # Needs only the assembled stage (rank hosts need not hold the checkpoint).
        return _bind_tp4_stage(stage, args)
    if args.phase == "tp4-dspark":
        # The drafter package has its own Plan stub; no target Build plan needed.
        return _build_tp4_dspark_stage(stage, args)
    if args.phase == "tp4-dspark-adopt":
        return _adopt_tp4_dspark_stage(stage, args)
    if args.phase == "tp4-dspark-bind":
        return _bind_tp4_dspark_stage(stage, args)
    if args.phase == "tp4-layer-range":
        return _derive_tp4_layer_range_stage(stage, args)
    require(args.source is not None, "--source (the official 1017 copy) is required")
    rank, source = args.rank, args.source.resolve()
    raw_build_plan, build_plan, inspection, contract, plan, recipes = _tp4_definition(
        source, args.build_plan.resolve(), rank)
    frozen = build_plan["ranks"][rank]
    package = stage / "model"
    control = {"schema_version": 1, "kind": "deepseek-v41-tp4-rank-build-control",
               "model_id": inspection.model_id, "revision": inspection.revision,
               "source_layout_sha256": inspection.layout_sha256, "tp_world": 4, "tp_rank": rank,
               "host": frozen["host"], "build_plan_sha256": digest(raw_build_plan),
               "model_plan_sha256": frozen["plan_sha256"],
               "max_positions": plan["limits"]["max_positions"],
               "resident_views": frozen["resident_views"]}
    if args.phase == "tp4-prepare":
        package.mkdir(parents=True, exist_ok=True)
        put(package / "plan.json", plan)
        put(stage / "control.json", control)
        return control
    require(json.loads(read(stage / "control.json")) == control and
            read(package / "plan.json") == encoded(plan), "TP4 prepare admission is missing or differs")
    headers = [(item.name, item.dtype, item.shape) for item in inspection.tensor_records]
    if args.phase in ("tp4-resident", "tp4-reseal-resident"):
        require(args.literals is not None and args.shard_receipt is not None,
                "--literals and --shard-receipt are required")
        from mirage.adapters.deepseek_v41_tp4_experts import check_shard_receipt
        shard_receipt = json.loads(read(args.shard_receipt))
        resident_shards = [row["path"] for row in build_plan["sources"]["resident_shards"]]
        check_shard_receipt(source, shard_receipt, resident_shards)
        require(all(shard_receipt["files"][row["path"]]["sha256"] == row["sha256"]
                    for row in build_plan["sources"]["resident_shards"]),
                "shard receipt and Build plan manifest pins differ")
        literals, literal_pins = load_tp4_literals(args.literals, plan)
        resident_contract = ResidentBuildContract(
            compiler_id="mirage.deepseek_v41.rank_resident.v1",
            config_sha256=contract.config_canonical_sha256,
            transform_contract={"source_layout_sha256": inspection.layout_sha256,
                                "transform": f"official-tp4-rank{rank}-shard-v1",
                                "build_plan_sha256": digest(raw_build_plan),
                                "shard_receipt_sha256": digest(read(args.shard_receipt)),
                                "literals": literal_pins})
        if args.phase == "tp4-reseal-resident":
            # The existing pack was built under the previous frozen Build plan (the
            # snapshot's control.json build_plan_sha256) for the previous Plan (the
            # snapshot's model/plan.json); only those two digests may move.
            previous_plan_sha = args.previous_plan_sha256
            require(args.previous_build_plan_sha256 is not None and previous_plan_sha is not None,
                    "--previous-build-plan-sha256 and --previous-plan-sha256 are required")
            require(args.previous_build_plan_sha256 != digest(raw_build_plan) and
                    previous_plan_sha != digest(encoded(plan)),
                    "the previous Build plan and Plan digests must differ from the current ones")
            result = reseal_resident_package(
                package / "plan.json", inspection, package / "resident",
                contract=resident_contract, recipes=recipes,
                previous=ResidentBuildContract(
                    compiler_id=resident_contract.compiler_id,
                    config_sha256=resident_contract.config_sha256,
                    transform_contract={**resident_contract.transform_contract,
                                        "build_plan_sha256": args.previous_build_plan_sha256}),
                previous_plan_sha256=previous_plan_sha, transform_keys=frozenset({"build_plan_sha256"}))
        else:
            result = compile_resident_package(
                package / "plan.json", inspection, source, package / "resident",
                contract=resident_contract, recipes=recipes,
                compile_recipe=DeepseekV41ResidentCompiler({item.recipe_id: item for item in recipes},
                                                           literals),
                checkpoint_recipes=8)
        audit = audit_tp4_rank_resident(headers, result["views"], tp_rank=rank,
                                        compress_ratios=contract.compress_ratios)
        require(len(result["views"]) == frozen["resident_views"] and
                result["data_bytes"] == frozen["resident_bytes_before_alignment"] and
                audit == frozen["byte_audit"], "TP4 rank Resident Package closure differs")
        check_shard_receipt(source, shard_receipt, resident_shards)
        put(stage / "byte-audit.json", audit)
        return {"phase": args.phase, "views": len(result["views"]),
                "data_bytes": result["data_bytes"], "pack_bytes": result["pack_bytes"],
                "plan_sha256": result["plan_sha256"],
                "build_contract_sha256": result["build_contract_sha256"]}
    if args.phase == "tp4-assemble":
        require(args.expert_index is not None and args.expert_pack is not None,
                "--expert-index and --expert-pack are required")
        engram = []
        if rank == 0:
            require(args.shard_receipt is not None, "--shard-receipt is required for rank 0 Engram tables")
            from mirage.adapters.deepseek_v41_tp4_experts import check_shard_receipt
            shard_receipt = json.loads(read(args.shard_receipt))
            check_shard_receipt(source, shard_receipt, [t["path"] for t in frozen["engram_tables"]])
            require(all(shard_receipt["files"][t["path"]]["sha256"] == t["sha256"]
                        for t in frozen["engram_tables"]), "Engram shard pins differ")
            engram = sorted(_tp4_engram_descriptors(contract, inspection).items())
        return assemble_tp4_stage(
            stage, plan=plan, frozen=frozen, rank=rank, index_raw=read(args.expert_index, limit=1 << 30),
            expert_pack=args.expert_pack, engram=engram, engram_host_dir=args.engram_host_dir or source,
            mem_total_bytes=args.mem_total,
            dspark_reserve_bytes=(TP4_DSPARK_RESERVE_BYTES if args.dspark_reserve is None
                                  else args.dspark_reserve),
            resident_device_copy=not args.no_device_copy)
    require(False, "unknown TP4 phase")


def _build_tp4_dspark_stage(stage: Path, args) -> dict:
    """tp4-dspark: rank r's DSpark drafter package under <stage>/model/dspark/
    (plan-stub.json, resident/, experts/rank<r>/, byte-audit.json), cut from the
    official ``mtp.*`` tensors with the target's TP4 conventions (adapter
    ``deepseek_v41_dspark_package``). Independent of the target Build plan; when
    the stage was tp4-prepared, control.json must name the same rank and source."""
    from mirage.adapters import deepseek_v41_dspark as dspark
    from mirage.adapters import deepseek_v41_dspark_package as dp
    from mirage.adapters.deepseek_v41_nvfp4_colsplit import TP4_EXPERTS
    from mirage.adapters.deepseek_v41_plan import deepseek_v41_workspace_bytes
    from runtime.experiments.deepseek_v41.full_target_build.plan_build import load_tp4_source
    require(args.source is not None and args.shard_receipt is not None and args.manifest is not None,
            "--source, --shard-receipt and --manifest are required")
    source = args.source.resolve()
    inspection, contract = load_tp4_source(source)
    # D4 (H8): --dspark-head-numerics fp8 stores the head quarter as E4M3 + UE8M0 32x32 views.
    inv = dataclasses.replace(dspark.load_inventory(source), head_numerics=args.dspark_head_numerics)
    records = dp.select_records(inspection.tensor_records, inv)
    identity = {"model_id": inspection.model_id, "revision": inspection.revision,
                "source_layout_sha256": inspection.layout_sha256,
                "source_manifest_sha256": digest(read(args.manifest, limit=1 << 30)),
                "config_sha256": contract.config_canonical_sha256}
    if (stage / "control.json").exists():
        control = json.loads(read(stage / "control.json"))
        require(control.get("kind") == "deepseek-v41-tp4-rank-build-control" and
                control.get("tp_rank") == args.rank and
                all(control.get(key) == identity[key]
                    for key in ("model_id", "revision", "source_layout_sha256")),
                "the stage belongs to another TP4 rank or source")
    shard_receipt = json.loads(read(args.shard_receipt))

    def progress(state: dict) -> None:
        print(json.dumps({"phase": "tp4-dspark", "tp_rank": args.rank, **state}), file=sys.stderr, flush=True)

    result = dp.build_dspark_package(
        source, stage / "model" / "dspark", args.rank, inv=inv, records=records, identity=identity,
        shard_receipt=shard_receipt,
        workspace_bytes=deepseek_v41_workspace_bytes(tp_world=4)[TP4_EXPERTS.kernel_id],
        tokenizer_sha256=TP4_TOKENIZER_SHA256, workers=args.workers, direct_io=not args.buffered_io,
        progress=progress)
    return {"phase": "tp4-dspark", **result}


def _dspark_identity(source: Path, manifest: Path, head_numerics: str = "bf16") -> tuple[dict, dict, object]:
    """(identity, HF config, inventory) of the drafter at the official source."""
    from mirage.adapters import deepseek_v41_dspark as dspark
    from runtime.experiments.deepseek_v41.full_target_build.plan_build import load_tp4_source
    inspection, contract = load_tp4_source(source)
    identity = {"model_id": inspection.model_id, "revision": inspection.revision,
                "source_layout_sha256": inspection.layout_sha256,
                "source_manifest_sha256": digest(read(manifest, limit=1 << 30)),
                "config_sha256": contract.config_canonical_sha256}
    config = json.loads(read(source / "config.json", limit=1 << 24))
    return identity, config, dataclasses.replace(dspark.load_inventory(source), head_numerics=head_numerics)


def _adopt_tp4_dspark_stage(stage: Path, args) -> dict:
    """tp4-dspark-adopt: the loadable drafter package <stage>/dspark/model/ from
    <stage>/model/dspark (tp4-dspark) and M3a's rank Plan, either compiled here against
    the official source (``--source --manifest``: ``compile_deepseek_v41_dspark_rank_plan``,
    ROPE_POSITIONS) or taken from ``--plan <plan.json>`` (M9a: a serving host without the
    official checkpoint adopts the Plan compiled on node-2 for its rank; the adoption
    verifies the Plan against the local package's stub -- operand order, identity, routed
    domains -- so a Plan of another rank or source is refused)."""
    from mirage.adapters import deepseek_v41_dspark_activation as da
    from mirage.adapters.deepseek_v41_dspark_plan import compile_deepseek_v41_dspark_rank_plan
    from mirage.model_package import validate_model_plan
    if args.plan is not None:
        require(args.source is None and args.manifest is None, "--plan excludes --source/--manifest")
        plan = json.loads(read(args.plan, limit=1 << 28))
        validation = validate_model_plan(plan)
        require(validation.identity.graph_variant.endswith(f"-rank{args.rank}"),
                f"--plan is not the drafter Plan of rank {args.rank}: {validation.identity.graph_variant}")
    else:
        require(args.source is not None and args.manifest is not None,
                "--source and --manifest are required (or --plan <plan.json>)")
        source = args.source.resolve()
        identity, config, inventory = _dspark_identity(source, args.manifest, args.dspark_head_numerics)
        plan = compile_deepseek_v41_dspark_rank_plan(config, args.rank, inventory, identity=identity,
                                                     tokenizer_sha256=TP4_TOKENIZER_SHA256,
                                                     max_positions=ROPE_POSITIONS)
    record = da.adopt_dspark_package(stage / "model" / "dspark", stage / "dspark", plan)
    return {"phase": "tp4-dspark-adopt", "plan_source": "file" if args.plan is not None else "compiled", **record}


def _bind_tp4_dspark_stage(stage: Path, args) -> dict:
    """tp4-dspark-bind: <stage>/dspark/{binding.json,activation.json}. --ceiling is the
    drafter's cuda_uma_ceiling_bytes (the M5 budget's dspark term); every file is hashed."""
    from mirage.adapters import deepseek_v41_dspark_activation as da
    require(args.ceiling is not None and args.ceiling > 0, "--ceiling (bytes) is required")
    record = json.loads(read(stage / "dspark" / "adoption.json"))
    require(record.get("kind") == da.ADOPTION_KIND and record.get("tp_rank") == args.rank,
            "the adopted drafter package belongs to another rank")
    bound = da.bind_dspark_package(stage / "dspark", cuda_uma_ceiling_bytes=args.ceiling)
    return {"phase": "tp4-dspark-bind", "tp_rank": args.rank, **bound,
            "model_executed": False, "numeric_comparison_passed": False}


def _derive_tp4_layer_range_stage(stage: Path, args) -> dict:
    """tp4-layer-range: <stage> = layers [--layer-begin, --layer-end) of --parent-stage."""
    from mirage.adapters import deepseek_v41_tp4_layer_range as lr
    from mirage.adapters.deepseek_v41_tp4_pipeline import Tp4StageSpec
    require(None not in (args.parent_stage, args.stages, args.stage, args.layer_begin, args.layer_end),
            "--parent-stage, --stages, --stage, --layer-begin and --layer-end are required")
    spec = Tp4StageSpec(args.stages, args.stage, args.layer_begin, args.layer_end)
    return {"phase": "tp4-layer-range", "tp_rank": args.rank, "pipeline": spec.to_dict(),
            **lr.derive_layer_range_stage(
                args.parent_stage, stage, spec=spec, tp_rank=args.rank, expert_pack=args.expert_pack,
                dspark=args.dspark, mem_total_bytes=args.mem_total, co_tenant_bytes=args.co_tenant_bytes,
                resident_states=args.resident_states, stream_slots=args.stream_slots,
                dry_run=args.dry_run)}


def _bind_tp4_stage(stage: Path, args) -> dict:
    """tp4-bind: binding.json and activation.json of an assembled stage, inside
    a container with mounts.json applied (the payloads at their targets)."""
    package = stage / "model"
    control = json.loads(read(stage / "control.json"))
    require(control.get("kind") == "deepseek-v41-tp4-rank-build-control" and control.get("tp_rank") == args.rank,
            "the stage belongs to another TP4 rank")
    root_sha = digest(read(package / "model.index.json"))
    mounts = json.loads(read(stage / "mounts.json"))
    require(mounts.get("kind") == MOUNTS_KIND and mounts.get("model_index_sha256") == root_sha,
            "mounts.json belongs to another Package root")
    prior = _prior_records([path.resolve() for path in args.prior_binding])
    if not (stage / "binding.json").exists():
        # A new TP4 stage has no prior binding: every file is hashed now unless
        # a prior binding vouches for the large payloads.
        # The Expert index (71 MB) is a document copied with the stage (new inode):
        # hashed like the resident pack; only the Expert pack and Engram shards
        # (77-101 GB, bind-mounted at the same inode) inherit the prior binding.
        hashed = (None if args.hash_large_payloads or not prior else frozenset(("resident-pack", "expert-index")))
        if hashed is not None and "pipeline" in control:
            # A layer-range stage's Expert pack is a new copy (tp4-layer-range): hash it;
            # only the mounted Engram shards (stage 0 rank 0) inherit the prior binding.
            hashed = hashed | {"expert-pack"}
        bind_with_inheritance(package, stage / "binding.json", root_sha, prior, hash_large=hashed)
    written = write_tp4_activation(stage)
    return {"phase": "tp4-bind", "tp_rank": args.rank, "model_index_sha256": root_sha,
            "activation_sha256": written["activation_sha256"],
            "model_executed": False, "numeric_comparison_passed": False}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--evidence", type=Path)
    parser.add_argument("--phase", required=True,
                        choices=("rope", "prepare", "resident", "assemble", "bind", "tp4-prepare",
                                 "tp4-literals", "tp4-resident", "tp4-reseal-resident", "tp4-assemble",
                                 "tp4-bind", "tp4-dspark", "tp4-dspark-adopt", "tp4-dspark-bind",
                                 "tp4-layer-range"))
    parser.add_argument("--parent-stage", type=Path,
                        help="TP4 tp4-layer-range: the full TP4 rank stage to derive from (read only)")
    parser.add_argument("--stages", type=int, help="TP4 tp4-layer-range: pipeline stages P")
    parser.add_argument("--stage", type=int, help="TP4 tp4-layer-range: this stage s (0..P-1)")
    parser.add_argument("--layer-begin", type=int, help="TP4 tp4-layer-range: first layer of the stage")
    parser.add_argument("--layer-end", type=int, help="TP4 tp4-layer-range: one past its last layer")
    parser.add_argument("--dspark", action="store_true",
                        help="TP4 tp4-layer-range: last stage carries the DSpark drafter (copied) + reserve")
    parser.add_argument("--co-tenant-bytes", type=int, default=0,
                        help="TP4 tp4-layer-range: bytes other stage processes hold on this host "
                             "(their tp4_stage_footprint_bytes; charged as external baseline)")
    parser.add_argument("--resident-states", type=int, default=3,
                        help="TP4 tp4-layer-range: resident 1M banks (1..3; today 3)")
    parser.add_argument("--stream-slots", type=int, default=384, choices=(0, 384),
                        help="TP4 tp4-layer-range: prefill stream ring slots (today 384)")
    parser.add_argument("--dry-run", action="store_true",
                        help="TP4 tp4-layer-range: print sizes, Rule H and footprint_bytes; write nothing")
    parser.add_argument("--previous-build-plan-sha256",
                        help="TP4 tp4-reseal-resident: the snapshot control.json build_plan_sha256")
    parser.add_argument("--previous-plan-sha256",
                        help="TP4 tp4-reseal-resident: sha256 of the snapshot model/plan.json")
    parser.add_argument("--manifest", type=Path,
                        help="TP4 tp4-dspark*: official-1017-manifest.json (Expert index identity)")
    parser.add_argument("--ceiling", type=int,
                        help="TP4 tp4-dspark-bind: the drafter's cuda_uma_ceiling_bytes (M5 budget)")
    parser.add_argument("--plan", type=Path,
                        help="TP4 tp4-dspark-adopt: an already compiled drafter plan.json for this rank "
                             "(hosts without the official source; excludes --source/--manifest)")
    parser.add_argument("--workers", type=int, default=8, help="TP4 tp4-dspark: expert cut threads")
    parser.add_argument("--dspark-head-numerics", choices=("bf16", "fp8"), default="bf16",
                        help="TP4 tp4-dspark / tp4-dspark-adopt: the drafter head quarter's storage "
                             "(bf16: the checkpoint rows, M12; fp8: E4M3 + UE8M0 32x32, D4 H8)")
    parser.add_argument("--buffered-io", action="store_true",
                        help="TP4 tp4-dspark: buffered writes instead of O_DIRECT")
    parser.add_argument("--literals", type=Path,
                        help="TP4: tp4-literals output directory (written by tp4-literals)")
    parser.add_argument("--rope-device", default="cuda",
                        help="TP4 tp4-literals: torch device for the RoPE table (pinned result)")
    parser.add_argument("--shard-receipt", type=Path,
                        help="TP4: colsplit verify-official-shards receipt (--all-shards)")
    parser.add_argument("--dspark-reserve", type=int,
                        help="TP4: DSpark drafter reserve in bytes (Rule H term; default: the M5 pin "
                             "deepseek_v41_tp_profile.TP4_DSPARK_RESERVE_BYTES, the only admitted value)")
    parser.add_argument("--build-plan", type=Path)
    parser.add_argument("--rank", type=int, choices=(0, 1, 2, 3), help="TP2: 0/1; TP4: 0..3")
    parser.add_argument("--output", type=Path, help="this rank's new stage directory")
    parser.add_argument("--source", type=Path, help="verified source shards (acquisition.json)")
    parser.add_argument("--rope-literal", type=Path)
    parser.add_argument("--expert-index", type=Path,
                        help="the existing owner Expert index.json to publish")
    parser.add_argument("--expert-pack", type=Path,
                        help="HOST path of the existing owner experts.pack on the serving host")
    parser.add_argument("--engram-host-dir", type=Path,
                        help="HOST directory of the Engram table shards (default: --source)")
    parser.add_argument("--prior-binding", type=Path, action="append", default=[],
                        help="content-verified binding of the mounted payload inodes")
    parser.add_argument("--mem-total", type=int, help="default: /proc/meminfo MemTotal")
    parser.add_argument("--external", type=int, help="measured baseline X_ext in bytes")
    parser.add_argument("--hash-large-payloads", action="store_true",
                        help="rehash mounted Expert/Engram payloads when no prior binding "
                             "of the same inode exists (144 GB+ of reads)")
    parser.add_argument("--no-device-copy", action="store_true",
                        help="budget a mapped Resident instead of a device copy")
    args = parser.parse_args()
    if args.phase in ("tp4-dspark", "tp4-dspark-adopt", "tp4-dspark-bind", "tp4-layer-range"):
        require(args.rank is not None and args.output is not None, "--rank and --output are required")
    elif args.phase not in ("rope", "tp4-literals"):
        require(args.build_plan is not None and args.rank is not None and
                args.output is not None, "--build-plan, --rank and --output are required")
    if args.phase == "tp4-literals":
        require(args.source is not None and args.literals is not None, "--source and --literals are required")
        print(json.dumps(generate_tp4_literals(args.source, args.literals, rope_device=args.rope_device),
                         sort_keys=True))
        return
    if args.phase.startswith("tp4-"):
        print(json.dumps(run_tp4(args), sort_keys=True))
        return
    require(args.evidence is not None and (args.phase == "rope" or args.rank in (0, 1)),
            "TP2 phases need --evidence and rank 0/1")
    print(json.dumps(run(args), sort_keys=True))


if __name__ == "__main__":
    main()
