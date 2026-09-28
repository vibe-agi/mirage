"""Offline, single-writer official full-target Build coordination (not a runtime)."""
from __future__ import annotations

import hashlib
import json
import os
import sys
from contextlib import closing
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

REPO = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(REPO / "src"), str(REPO / "runtime/backends/deepgemm_aot/tools")]

from mirage.adapters.glm_moe_dsa import GlmMoeDsaCompilerAdapter
from mirage.compiler import ModelPlanCompileRequest
from mirage.io_reader import BufferedPreadReader
from mirage.model_activation import MODEL_PAGE_TABLE_ENTRY_BYTES_V1
from mirage.model_package import validate_model_plan

GRAPH_SHA = "9e44e039587301fcb4f07961b4eb39e586e09d486be4a066aa5b5c560c1c7404"
PLAN_SHA = "f045aa815ddbaeaec2570ae59371eb140808f9738d0107f7a6cc8d4193ffd9d7"
TOKENIZER_SHA = "19e773648cb4e65de8660ea6365e10acca112d42a854923df93db4a6f333a82d"
ROPE_SHA = "8cb5e2de77b2965e66121706f1ec7235c375b90f3e2b66b8321f26361bb90133"
TARGET = ("zai-org/GLM-5.3", "187fb9fff6319062325ff825627ef6db084d9bc6")
OWNER = "node-a"
ALIGNMENT = 4096
CEILING = 96 * 1024**3


def require(ok, message):
    if not ok:
        raise ValueError(message)


def encoded(value):
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def align(size, alignment):
    return (size + alignment - 1) // alignment * alignment


def read_regular(path, limit=64*1024**2):
    # O_NONBLOCK plus fstat of the opened FD is implemented by the shared reader.
    with closing(BufferedPreadReader(path)) as reader:
        require(reader.identity.size <= limit, f"metadata exceeds finite read budget: {path}")
        raw = reader.read_exact(0, reader.identity.size, str(path)) if reader.identity.size else b""
        reader.verify_unchanged()
        return raw


def file_record(path, *, shard=False):
    """Opened-FD identity; source shards hash only their bounded safetensors header."""
    with closing(BufferedPreadReader(path)) as reader:
        size = reader.identity.size
        if shard:
            require(size >= 8, "truncated safetensors header")
            prefix = reader.read_exact(0, 8, str(path))
            header = int.from_bytes(prefix, "little")
            require(0 < header <= 64*1024**2 and header+8 <= size, "invalid source header extent")
            raw = prefix + reader.read_exact(8, header, str(path))
        else:
            require(size <= 64*1024**2, f"input metadata exceeds budget: {path}")
            raw = reader.read_exact(0, size, str(path)) if size else b""
        reader.verify_unchanged()
        return {"path":str(path), "identity":asdict(reader.identity), "hashed_bytes":len(raw),
                "sha256":sha(raw), "scope":"header-only" if shard else "entire-file"}


def json_object(raw):
    def pairs(items):
        result = {}
        for key, value in items:
            require(key not in result, "duplicate JSON field")
            result[key] = value
        return result
    result = json.loads(raw, object_pairs_hook=pairs)
    encoded(result)  # Reject nonfinite constants, including nested provenance.
    require(type(result) is dict, "JSON root must be an object")
    return result


def validate_stage_tree(path):
    """Static guard for Main-owned immutable-source/single-writer experiments.

    Existing inspectors/builders reopen paths. This is NOT a hostile concurrent
    rename sandbox, nor a promise of retained-FD use inside those inspectors.
    """
    require(".." not in path.parts and not any(p.is_symlink() for p in (path, *path.parents)),
            "symlink/traversal path rejected")
    if not path.exists():
        return
    require(path.is_dir(), "stage must be a directory")
    pending = [path]
    while pending:
        with os.scandir(pending.pop()) as entries:
            for entry in entries:
                require(not entry.is_symlink(), "symlink in staging tree")
                if entry.is_dir(follow_symlinks=False):
                    pending.append(Path(entry.path))
                else:
                    require(entry.is_file(follow_symlinks=False), "nonregular staging artifact")


def derive_full_plan(raw: bytes):
    require(sha(raw) == GRAPH_SHA, "official full graph identity differs")
    graph = json.loads(raw)
    target = graph["target"]
    require((target["model_id"], target["revision"]) == TARGET, "wrong official Target")
    plan = GlmMoeDsaCompilerAdapter().compile_model_plan(ModelPlanCompileRequest(
        graph=graph, graph_sha256=GRAPH_SHA, model_id=target["model_id"],
        revision=target["revision"], source_layout_sha256=target["layout_sha256"],
        tokenizer_sha256=TOKENIZER_SHA, checkpoint_storage_dtype="fp8", target_sm="sm_121",
        max_sessions=1, max_positions=128))
    validate_model_plan(plan)
    require(sha(encoded(plan)) == PLAN_SHA, "full Plan changed; review before building")
    return plan


def plan_budget(plan, *, expert_block_bytes: int, alignment: int = ALIGNMENT):
    """Physical final files and a conservative, explicitly incomplete run estimate."""
    summary = validate_model_plan(plan)
    require(type(expert_block_bytes) is int and expert_block_bytes > 0,
            "invalid Expert block size")
    require(type(alignment) is int and alignment > 0 and alignment & (alignment-1) == 0,
            "invalid alignment")
    operands = sum(view["bytes"] for view in plan["resident_operands"])
    resident = sum(align(view["bytes"], alignment) for view in plan["resident_operands"])
    keys = sum(domain["expert_count"] for domain in plan["routed_domains"])
    slot_bytes = align(expert_block_bytes, alignment)
    slots = plan["limits"]["max_sessions"] * max(d["top_k"] for d in plan["routed_domains"])
    # No second staging buffer is allocated by current direct-pread ModelRuntime.
    # CUDA libraries/OS/allocator slack are NOT proven by this static calculation.
    reserve = 8 * 1024**3
    buffers = sum(align(b["bytes"], b["alignment"]) for b in plan["buffers"])
    known = (resident + (buffers + summary.maximum_workspace_bytes) *
             plan["limits"]["max_sessions"] + slots*slot_bytes + keys*MODEL_PAGE_TABLE_ENTRY_BYTES_V1)
    require(known + reserve <= CEILING, "static allocation plus reserve exceeds 96 GiB")
    return {"resident_operand_bytes": operands, "resident_pack_bytes": resident,
            "expert_blocks": keys, "expert_block_bytes": slot_bytes,
            "expert_pack_bytes": keys*slot_bytes, "arena_slots": slots,
            "expert_arena_bytes": slots*slot_bytes,
            "per_session_aligned_buffer_bytes": buffers,
            "per_session_workspace_bytes": summary.maximum_workspace_bytes,
            "expert_page_table_bytes": keys*MODEL_PAGE_TABLE_ENTRY_BYTES_V1,
            "known_planned_runtime_bytes": known, "unmeasured_runtime_reserve_bytes": reserve,
            "cuda_uma_ceiling_bytes": CEILING, "native_plugin_validation": False,
            "actual_activation": False, "complete_memory_proof": False}


def _input_snapshot(source, graph_path, rope):
    index = json_object(read_regular(source / "model.safetensors.index.json"))
    weights = index.get("weight_map")
    require(type(weights) is dict and bool(weights) and
            all(type(k) is str and type(v) is str for k, v in weights.items()), "invalid weight_map")
    shards = sorted(set(weights.values()))
    for relative in shards:
        path = Path(relative)
        require(not path.is_absolute() and ".." not in path.parts and path.name.endswith(".safetensors"),
                "unsafe source shard path")
    paths = [source/"config.json", source/"model.safetensors.index.json", source/"tokenizer.json",
             graph_path, rope/"receipt.json", rope/"cos_sin_cache.bf16.bin"]
    files = [file_record(path) for path in paths]
    shard_records = [file_record(source / relative, shard=True) for relative in shards]
    # Freeze only dependencies of this coordinator. Other parallel experiments
    # do not invalidate a durable Build. Python runs from Main's immutable source
    # snapshot; this is provenance, not an authenticated Python module loader.
    code = [Path(__file__).absolute()]
    for folder in (REPO/"src/mirage", REPO/"runtime/backends/deepgemm_aot/tools"):
        code.extend(p for p in sorted(folder.rglob("*.py")) if "__pycache__" not in p.parts)
    return {"files":files, "shards":shard_records,
            "source_code":{str(p.relative_to(REPO)):sha(read_regular(p)) for p in code}}


def official_admission(source: Path, graph_path: Path, rope: Path) -> PreparedBuild:
    """Admit the actual pinned inventory, all recipes and every legal Expert key.

    No fixture escape hatch exists in the CLI. No native Plugin has been called.
    Inspectors/builders still reopen paths: Main must keep this source immutable
    and the stage single-writer for the complete phase, including publication.
    """
    import resource
    from mirage.adapters.glm_moe_dsa_compiler import (
        _load_spec, _source_roles, compile_glm_moe_dsa_fp8_expert_package,
    )
    from mirage.adapters.glm_moe_dsa_resident import (
        _derive_recipes, _load_config, _load_rope_operand, compile_glm_moe_dsa_fp8_resident_package,
    )
    from mirage.inspection import inspect_model
    from mirage.model import ExpertKey
    from mirage.ownership import plan_expert_ownership
    from mirage.physical import build_physical_manifest

    for path in (source, graph_path, rope):
        require(".." not in path.parts, "input traversal rejected")
    source, graph_path, rope = (p.absolute() for p in (source, graph_path, rope))
    graph_raw = read_regular(graph_path)
    plan = derive_full_plan(graph_raw)
    graph = json_object(graph_raw)
    config = json_object(read_regular(source / "config.json"))
    config_canonical = json.dumps(config, separators=(",", ":"), sort_keys=True, allow_nan=False).encode()
    require(sha(config_canonical) == graph["target"]["canonical_config_sha256"],
            "official config identity differs")
    snapshot = _input_snapshot(source, graph_path, rope)
    require(snapshot["files"][2]["sha256"] == TOKENIZER_SHA, "official tokenizer differs")
    require(snapshot["files"][4]["sha256"] == ROPE_SHA, "approved RoPE receipt differs")
    fd_needed = len(snapshot["shards"]) + 64
    fd_soft, _ = resource.getrlimit(resource.RLIMIT_NOFILE)
    require(fd_soft == resource.RLIM_INFINITY or fd_soft >= fd_needed,
            "source-reader FD budget exceeds soft limit")
    # Bounded source header admission above is not a concurrent rename proof.
    # Retain the existing inspector, including its actual Router content hash.
    inspection = inspect_model(source, hash_router=True)
    require(not inspection.warnings and (inspection.model_id, inspection.revision) == TARGET and
            inspection.layout_sha256 == plan["identity"]["source_layout_sha256"] and
            inspection.router_content_sha256 == graph["target"]["router_content_sha256"],
            "official full inventory/source identity differs")
    require(inspection.hidden_layers == len(graph["layers"]), "full layer inventory differs")
    opened_sizes = {str(Path(row["path"]).relative_to(source)):row["identity"]["size"]
                    for row in snapshot["shards"]}
    require(opened_sizes == inspection.shard_file_bytes, "opened shard inventory differs")
    spec = _load_config(source)
    recipes = _derive_recipes(plan, inspection, spec)
    require([v for recipe in recipes for v in recipe.view_ids] ==
            [v["view_id"] for v in plan["resident_operands"]], "full Resident recipe closure differs")
    rope_operand = next(v for v in plan["resident_operands"] if v["view_id"] == "resident.rope.cos_sin_cache")
    _load_rope_operand(rope, ROPE_SHA, inspection, spec, rope_operand)
    manifest = build_physical_manifest(inspection, plan_expert_ownership(inspection, (OWNER,)))
    keys = tuple(ExpertKey(d["layer_id"], expert) for d in plan["routed_domains"]
                 for expert in range(d["expert_id_start"], d["expert_id_start"]+d["expert_count"]))
    require(len(set(keys)) == len(keys) and set(keys) == set(inspection.expert_resident_bytes) and
            set(keys) == {block.expert for block in manifest.experts}, "complete Expert domain differs")
    expert_spec, config_sha = _load_spec(source)
    for block in manifest.experts:
        _source_roles(block, expert_spec)  # All six source tensor roles for all 19,200 keys.
    h, i = expert_spec.hidden_size, expert_spec.intermediate_size
    # Final four-view DeepGEMM layout: FP8 matrices and packed E8M0 int32
    # scales. Input activation-scale footprints (192/64B) are Plugin workspace,
    # not these weight scales. No online repack and no per-layer lookup table.
    expert_bytes = 3*h*i + 2*i*align(h//expert_spec.block_k, 4) + h*align(i//expert_spec.block_k, 4)
    budget = plan_budget(plan, expert_block_bytes=expert_bytes)
    budget.update(source_file_bytes=sum(inspection.shard_file_bytes.values()),
                  source_tensor_bytes=inspection.observed_storage_bytes,
                  source_reader_fd_budget=fd_needed, source_shards=len(snapshot["shards"]),
                  resident_recipe_count=len(recipes),
                  largest_resident_recipe_source_bytes=max(sum(r.storage_bytes for r in recipe.sources)
                                                           for recipe in recipes),
                  source_payload_full_hashed=False, actual_router_hash_verified=True)
    # A deliberately conservative offline planning allowance; not an RSS trace.
    views = {v["view_id"]:v for v in plan["resident_operands"]}
    transform_peak = 8*max(sum(r.storage_bytes for r in recipe.sources) +
                           sum(views[v]["bytes"] for v in recipe.view_ids) for recipe in recipes)
    budget["build_transform_memory_allowance_bytes"] = transform_peak + 2*1024**3
    require(budget["build_transform_memory_allowance_bytes"] <= 64*1024**3,
            "offline transform memory allowance exceeds 64 GiB")
    provenance = {"target":plan["identity"], "config_sha256":config_sha, "inputs":snapshot,
                  "resident_recipes_sha256":sha(encoded([asdict(recipe) for recipe in recipes])),
                  "physical_manifest_sha256":sha(encoded(manifest.to_dict())),
                  "expert_keys_sha256":sha(encoded([asdict(key) for key in keys])),
                  "layers":len(graph["layers"]), "nodes":len(plan["nodes"]),
                  "resident_views":len(plan["resident_operands"]), "routed_domains":len(plan["routed_domains"]),
                  "kernel_coverage":[{"kernel_id":key,
                                      "nodes":[n["node_id"] for n in plan["nodes"] if n["kernel_id"] == key],
                                      "workspace_bytes":sorted({n["workspace_bytes"] for n in plan["nodes"]
                                                                if n["kernel_id"] == key})}
                                     for key in sorted({n["kernel_id"] for n in plan["nodes"]})],
                  "source_scope":"immutable Main-owned source; stage is single-writer",
                  "native_plugin_validation":False, "actual_activation":False}

    def recheck():
        require(encoded(_input_snapshot(source, graph_path, rope)) == encoded(snapshot),
                "source/FD/code identity changed since admission")

    def resident(plan_path, output):
        return compile_glm_moe_dsa_fp8_resident_package(inspection, plan_path, source, output,
            alignment=ALIGNMENT, checkpoint_recipes=1, rope_table_dir=rope, rope_table_sha256=ROPE_SHA)

    def experts(output):
        return compile_glm_moe_dsa_fp8_expert_package(manifest, source, output, owner=OWNER,
            experts=keys, target_sm="sm_121", alignment=ALIGNMENT, checkpoint_blocks=1)

    recheck()
    return PreparedBuild(encoded(plan), encoded(provenance), encoded(budget), resident, experts, recheck)


@dataclass(frozen=True)
class PreparedBuild:
    """Private offline coordination seam. Only official_admission constructs CLI inputs.

    Immutable serialized facts are detached from caller dictionaries; compiler
    callbacks are the existing Adapter/builders, or explicit HOST-only fixtures.
    """
    plan_json: bytes
    provenance_json: bytes
    budget_json: bytes
    resident: Callable[[Path, Path], object]
    experts: Callable[[Path], object]
    recheck: Callable[[], None]


def disk_budget(parent, budget, *, existing_pack_bytes=0):
    fs = os.statvfs(parent)
    total, available = fs.f_blocks*fs.f_frsize, fs.f_bavail*fs.f_frsize
    reserve = (total*15 + 99)//100
    final = budget["resident_pack_bytes"] + budget["expert_pack_bytes"]
    # Builders rename their partial pack in place; they do not create a second
    # full copy. Existing source, evidence, and durable stage already reduce
    # statvfs availability and must not be charged as new free-space demand.
    require(0 <= existing_pack_bytes <= final, "staging pack exceeds expected output")
    auxiliary = 2*1024**3  # Journals/index/one-operand scratch + bounded reference reserve.
    needed = final-existing_pack_bytes + auxiliary
    require(available >= needed+reserve and fs.f_favail >= 300,
            "Build disk/inode reserve failed (keep 15 percent free)")
    return {"filesystem_total_bytes":total, "available_bytes":available,
            "existing_stage_pack_bytes":existing_pack_bytes, "new_peak_bytes":needed,
            "metadata_temporary_reference_reserve_bytes":auxiliary,
            "required_free_reserve_bytes":reserve, "available_inodes":fs.f_favail,
            "source_and_old_evidence_already_charged_by_statvfs":True}


def _activation(plan, root_sha, manifest, budget):
    from mirage.model_activation import ACTIVATION_INTEGRITY_V1
    slots = budget["arena_slots"]
    return {"schema_version":1, "runtime_abi":"mirage-model-runtime-v1", "target":plan["identity"],
            "model_package_dir":"model", "binding_receipt":"binding.json", "model_index_sha256":root_sha,
            "limits":{"sessions":plan["limits"]["max_sessions"], "positions":plan["limits"]["max_positions"],
                      "cuda_uma_ceiling_bytes":CEILING},
            "expert_pools":[{"pool_id":"main", "kernel_id":manifest.kernel_id,
                             "quantization_id":manifest.quantization_id, "slots":slots,
                             "demand_slots":slots, "prewarm_blocks":0}],
            "io":{"mode":"direct-pread", "queue_depth":slots, "register_files":False,
                  "register_buffers":"disabled"},
            "integrity":{"activation":ACTIVATION_INTEGRITY_V1, "fault":"sha256"}}


def run_phase(build: PreparedBuild, stage: Path, phase: str, publish_to: Path | None = None):
    """Coordinate real builders. No native validation, CUDA create or weights in RAM here."""
    from mirage.resident_build import _write_json_atomic
    require(phase in ("preflight", "resident", "experts", "publish"), "unknown phase")
    require((publish_to is not None) == (phase == "publish"), "publish requires a fresh destination")
    plan, provenance, budget = (json_object(raw) for raw in
                               (build.plan_json, build.provenance_json, build.budget_json))
    validate_model_plan(plan)
    stage = stage.absolute()
    validate_stage_tree(stage)
    require(stage.parent.is_dir() and stage.name.startswith("full-target-"),
            "explicit full-target- staging directory required")
    package = stage / "model"
    build.recheck()
    contract = {"schema_version":1, "kind":"full-target-build-static-preflight",
                "plan_sha256":sha(build.plan_json), "provenance":provenance, "budget":budget}
    if phase == "preflight":
        require(not stage.exists(), "preflight stage must be fresh")
        disk = disk_budget(stage.parent, budget)
        package.mkdir(parents=True)
        _write_json_atomic(package / "plan.json", plan)
        build.recheck()
        _write_json_atomic(stage / "preflight.json", {"contract":contract, "disk":disk,
            "native_plugin_validation":False, "actual_activation":False, "build_authorized":False})
        return {"phase":phase, "stage":str(stage), "contract":contract, "disk":disk}
    receipt = json_object(read_regular(stage / "preflight.json"))
    require(encoded(receipt["contract"]) == encoded(contract), "preflight identity changed; cannot resume")
    require(read_regular(package / "plan.json") == build.plan_json, "staged Plan mutated")
    pack_files = [package/"resident"/name for name in ("resident.pack", "resident.pack.partial")]
    pack_files += [package/"experts"/OWNER/name for name in ("experts.pack", "experts.pack.partial")]
    # Static stage scan above rejects nonregular files before legacy path consumers.
    existing = sum(min(path.stat().st_size, path.stat().st_blocks*512)
                   for path in pack_files if path.exists())
    disk_budget(stage.parent, budget, existing_pack_bytes=existing)
    if phase in ("resident", "experts"):
        if phase == "resident":
            result = build.resident(package / "plan.json", package / "resident")
            require(result["pack_bytes"] == budget["resident_pack_bytes"] and
                    len(result["views"]) == len(plan["resident_operands"]), "Resident extent differs")
        else:
            result = build.experts(package / "experts" / OWNER)
            require(result.pack_bytes == budget["expert_pack_bytes"] and
                    len(result.blocks) == budget["expert_blocks"], "Expert extent differs")
        build.recheck()
        return {"phase":phase, "plan_sha256":sha(build.plan_json), "native_execution":False}

    from aot_freeze_support import publish_staging_directory
    from mirage.model_activation import load_model_activation_manifest, validate_model_activation
    from mirage.model_binding import bind_model_package
    from mirage.model_package import verify_model_package, verify_resident_package
    from mirage.package import load_execution_package_manifest, verify_execution_package
    destination = publish_to.absolute()
    validate_stage_tree(destination)
    require(not destination.exists() and destination.parent.is_dir(), "publish destination must be fresh")
    require(stage.stat().st_dev == destination.parent.stat().st_dev, "atomic publish requires same filesystem")
    resident = verify_resident_package(package / "resident")
    expert = verify_execution_package(package / "experts" / OWNER)
    manifest = load_execution_package_manifest(package / "experts" / OWNER)
    require(resident.pack_bytes == budget["resident_pack_bytes"] and
            expert.pack_bytes == budget["expert_pack_bytes"] and
            resident.verified_views == len(plan["resident_operands"]) and
            len(manifest.blocks) == budget["expert_blocks"], "complete Package extent differs")
    index = {"schema_version":1, "package_kind":"mirage-model-execution-package",
             "compiler_id":"mirage-official-full-target-experiment-v1", "identity":plan["identity"],
             "plan":{"relative_path":"plan.json", "index_sha256":sha(build.plan_json)},
             "resident":{"relative_path":"resident/index.json",
                         "index_sha256":sha(read_regular(package/"resident/index.json"))},
             "experts":[{"owner":OWNER, "relative_path":f"experts/{OWNER}/index.json",
                         "index_sha256":sha(read_regular(package/"experts"/OWNER/"index.json", 512*1024**2))}],
             "totals":{"resident_pack_bytes":resident.pack_bytes, "expert_pack_bytes":expert.pack_bytes,
                       "expert_blocks":len(manifest.blocks), "expert_packages":1}}
    _write_json_atomic(package / "model.index.json", index)
    verified = verify_model_package(package)
    bind_model_package(package, stage / "binding.json", expected_model_index_sha256=verified.model_index_sha256)
    _write_json_atomic(stage / "activation.json", _activation(plan, verified.model_index_sha256, manifest, budget))
    admission = validate_model_activation(load_model_activation_manifest(stage / "activation.json"))
    result = {"schema_version":1, "kind":"full-target-data-publication", "verification":verified.to_dict(),
              "activation_metadata_validation":admission.to_dict(), "native_execution":False,
              "numerical_oracle":False, "actual_activation":False, "native_plugin_validation":False}
    _write_json_atomic(stage / "publication.json", result)
    build.recheck()
    validate_stage_tree(stage)
    # All failure-capable source checks precede publication. The shared publisher
    # owns file/dir fsync and rollback if the destination rename is not durable.
    publish_staging_directory(stage, destination)
    return result


def main(argv=None):
    import argparse
    import signal
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--graph", type=Path, required=True)
    parser.add_argument("--rope", type=Path, required=True)
    parser.add_argument("--stage", type=Path, required=True)
    parser.add_argument("--phase", choices=("preflight", "resident", "experts", "publish"), required=True)
    parser.add_argument("--publish-to", type=Path)
    parser.add_argument("--watchdog-seconds", type=int, default=86400)
    parser.add_argument("--authorize-build", action="store_true",
                        help="Main-only acknowledgement: F4 native descriptor/regression/capacity gates reviewed")
    args = parser.parse_args(argv)
    require(1 <= args.watchdog_seconds <= 7*86400, "finite watchdog must be 1..604800 seconds")
    require(args.phase == "preflight" or args.authorize_build,
            "static preflight is not F4 authorization; Main must explicitly authorize subsequent phases")
    # OS termination, including during native NumPy work. Real builders own
    # crash recovery. Main retains actual process exit and signal; no fake receipt.
    signal.signal(signal.SIGALRM, signal.SIG_DFL)
    signal.alarm(args.watchdog_seconds)
    try:
        build = official_admission(args.source, args.graph, args.rope)
        result = run_phase(build, args.stage, args.phase, args.publish_to)
        print(encoded(result).decode(), end="", flush=True)
    finally:
        signal.alarm(0)


if __name__ == "__main__":
    main()
