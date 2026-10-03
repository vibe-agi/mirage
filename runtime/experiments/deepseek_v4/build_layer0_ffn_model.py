"""Build a bounded official V4 layer or prefix Model Package."""

from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import json
import os
import shutil
import struct
from pathlib import Path

from mirage.adapters.deepseek_v4 import inspect_deepseek_v4_text
from mirage.adapters.deepseek_v4_fp4 import DeepseekV4Fp4ExpertBlockCompiler
from mirage.adapters.deepseek_v4_layer0_ffn import (
    LONG_CONTEXT_CAPACITIES,
    DeepseekV4ResidentCompiler,
    compile_deepseek_v4_hash_ffn_plan,
    compile_deepseek_v4_hash_prefix3_plan,
    compile_deepseek_v4_prefix4_plan,
    compile_deepseek_v4_ratio4_layer_plan,
    compile_deepseek_v4_ratio128_layer_plan,
    compile_deepseek_v4_text_plan,
    compile_deepseek_v4_window_layer_plan,
    compile_deepseek_v4_window_prefix2_plan,
    specialize_deepseek_v4_tp2_shared,
    specialize_deepseek_v4_bf16_projections,
    specialize_deepseek_v4_fp8_woa_tp2,
    specialize_deepseek_v4_fused_input_projections,
    specialize_deepseek_v4_shared_before_experts,
    specialize_deepseek_v4_shared_before_router,
    specialize_deepseek_v4_contiguous_kv,
    specialize_deepseek_v4_bf16_routed_output,
    specialize_deepseek_v4_local_argmax,
)
from mirage.execution_build import ExecutionBuildContract, compile_execution_package
from mirage.inspection import inspect_model
from mirage.model import ExpertKey
from mirage.model_activation import (MODEL_PAGE_TABLE_ENTRY_BYTES_V1,
                                     parse_model_activation_manifest,
                                     validate_model_activation)
from mirage.model_binding import bind_model_package
from mirage.model_package import describe_model_runtime_package
from mirage.ownership import plan_expert_ownership
from mirage.package import verify_execution_package
from mirage.physical import build_physical_manifest
from mirage.resident_build import (ResidentBuildContract, _write_json_atomic,
                                   compile_resident_package)
from mirage.source_reader import SourceTensorReader

MODEL_ID = "deepseek-ai/DeepSeek-V4-Flash-0731"


def digest(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def put(path: Path, value: dict[str, object]) -> None:
    payload = (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    if path.exists():
        if path.read_bytes() != payload:
            raise ValueError(f"refusing to replace different metadata: {path}")
    else:
        _write_json_atomic(path, value)


def _copy_execution_package(source: Path, destination: Path) -> None:
    """Copy a verified Package without sharing inode identity with its Binding."""
    partial = destination.with_name(destination.name + ".reuse.partial")
    allowed = {"experts.pack", "index.json"}
    if destination.exists() or destination.is_symlink():
        raise ValueError("reused Expert destination must be absent")
    if partial.exists() or partial.is_symlink():
        if partial.is_symlink() or not partial.is_dir() or {
                item.name for item in partial.iterdir()} - allowed:
            raise ValueError("unsafe reused Expert staging directory")
        for name in allowed:
            (partial / name).unlink(missing_ok=True)
        partial.rmdir()
    partial.mkdir(mode=0o700)
    try:
        for name in ("experts.pack", "index.json"):
            target = partial / name
            shutil.copyfile(source / name, target)
            os.chmod(target, 0o600)
            with target.open("rb") as stream:
                os.fsync(stream.fileno())
        descriptor = os.open(partial, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
        os.replace(partial, destination)
        descriptor = os.open(
            destination.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
    except BaseException:
        if partial.is_dir() and not partial.is_symlink():
            for name in allowed:
                (partial / name).unlink(missing_ok=True)
            partial.rmdir()
        raise


def _publish_activation(
    output: Path,
    package: Path,
    plan: dict[str, object],
    layer_ids: tuple[int, ...],
    routes: dict[int, tuple[int, ...]],
    *,
    layer_id: int,
    full_layer: bool,
    window_prefix2: bool,
    ratio4_layer: bool,
    ratio128_layer: bool,
    hash_prefix3: bool,
    prefix4: bool,
    full_text: bool,
) -> dict[str, object]:
    runtime_package = describe_model_runtime_package(package)
    expected_blocks = 256 * len(layer_ids)
    if (len(runtime_package.expert_pools) != 1 or
            runtime_package.expert_block_count != expected_blocks):
        raise ValueError("V4 text Package Expert closure differs")
    model_index_sha256 = digest((package / "model.index.json").read_bytes())
    slots = 8 * len(layer_ids)
    pool = runtime_package.expert_pools[0]
    minimum_cuda_uma_bytes = (
        runtime_package.resident_pack_bytes
        + runtime_package.plan.logical_buffer_bytes
        + runtime_package.plan.maximum_workspace_bytes
        + slots * pool.arena_slot_bytes
        + runtime_package.expert_block_count * MODEL_PAGE_TABLE_ENTRY_BYTES_V1
    )
    activation = {
        "schema_version": 1, "runtime_abi": "mirage-model-runtime-v1",
        "target": plan["identity"], "model_package_dir": "model",
        "binding_receipt": "binding.json",
        "model_index_sha256": model_index_sha256,
        "limits": {"sessions": 1, "positions": plan["limits"]["max_positions"],
                   "cuda_uma_ceiling_bytes": minimum_cuda_uma_bytes + 1024**3},
        "expert_pools": [{"pool_id": ("text" if full_text else
                                       "prefix4" if prefix4 else
                                       "hash-prefix3" if hash_prefix3 else
                                       "ratio128-layer" if ratio128_layer else
                                       "ratio4-layer" if ratio4_layer else
                                       "window-prefix2" if window_prefix2 else
                                       f"layer{layer_id}"),
                          "kernel_id": pool.kernel_id,
                          "quantization_id": pool.quantization_id,
                          "slots": slots, "demand_slots": 1,
                          "prewarm_blocks": 0}],
        "io": {"mode": "direct-pread", "queue_depth": slots,
               "register_files": False, "register_buffers": "disabled"},
        "integrity": {"activation": "verified-model-binding",
                      "fault": "retained-fd"},
    }
    admitted = validate_model_activation(
        parse_model_activation_manifest(activation, base=output))
    put(output / "activation.json", activation)
    result = {"model_index_sha256": model_index_sha256,
              "plan_sha256": digest((package / "plan.json").read_bytes()),
              "resident_pack_bytes": runtime_package.resident_pack_bytes,
              "expert_pack_bytes": runtime_package.expert_pack_bytes,
              "route_ids": ({str(layer): (list(routes[layer])
                                           if layer in routes else None)
                             for layer in layer_ids}
                            if len(layer_ids) > 1
                            else list(routes[layer_id]) if layer_id in routes
                            else None),
              "activation": admitted.to_dict(),
              "full_layer": full_layer, "layer_id": layer_id,
              "window_prefix2": window_prefix2,
              "ratio4_layer": ratio4_layer,
              "ratio128_layer": ratio128_layer,
              "hash_prefix3": hash_prefix3,
              "prefix4": prefix4,
              "full_text": full_text,
              "model_executed": False}
    put(output / "publication.json", result)
    return result


def run(model: Path, output: Path, token_id: int, *, layer_id: int = 0,
        full_layer: bool = False, window_prefix2: bool = False,
        ratio4_layer: bool = False, ratio128_layer: bool = False,
        hash_prefix3: bool = False, prefix4: bool = False,
        full_text: bool = False,
        reuse_experts: Path | None = None,
        tensor_parallel_world: int = 1,
        bf16_projections: bool = False,
        fp8_woa_tp2: bool = False, fp8_wo_tp2: bool = False,
        fused_input_projections: bool = False,
        shared_before_experts: bool = False,
        shared_before_router: bool = False,
        contiguous_kv: bool = False,
        bf16_routed_output: bool = False,
        local_argmax: bool = False,
        positions: int | None = None) -> dict[str, object]:
    model = model.resolve()
    output = output.resolve()
    if not output.parent.is_dir() or output.is_symlink():
        raise ValueError("output must be an ordinary child of an existing directory")
    inspection = inspect_model(model, hash_router=True)
    inspection = replace(
        inspection,
        model_id=MODEL_ID,
        revision=(inspection.revision or "layout-" + inspection.layout_sha256),
    )
    config = json.loads((model / "config.json").read_bytes())
    contract = inspect_deepseek_v4_text(config, inspection)
    if positions is not None and not (full_text or ratio4_layer or ratio128_layer or
                                      (full_layer and not window_prefix2 and
                                       not hash_prefix3 and not prefix4)):
        raise ValueError("--positions applies to full text and single full layers only")
    if positions in LONG_CONTEXT_CAPACITIES and not (
            tensor_parallel_world == 2 and fp8_wo_tp2 and fused_input_projections and
            contiguous_kv):
        # The long-context Plugin path is the serving TP2 path with contiguous KV.
        raise ValueError("long-context --positions requires --tensor-parallel-world 2 "
                         "--fp8-wo-tp2 --fused-input-projections --contiguous-kv")
    if full_text:
        if (not full_layer or window_prefix2 or ratio4_layer or
                ratio128_layer or hash_prefix3 or prefix4 or layer_id != 0):
            raise ValueError("full text requires full layer mode from layer 0")
        plan, recipes = compile_deepseek_v4_text_plan(
            contract, model_id=inspection.model_id,
            revision=inspection.revision, positions=positions)
        layer_ids = tuple(range(contract.num_hidden_layers))
    elif prefix4:
        if (not full_layer or window_prefix2 or ratio4_layer or
                ratio128_layer or hash_prefix3 or layer_id != 0):
            raise ValueError("prefix-4 requires full layer mode from layer 0")
        plan, recipes = compile_deepseek_v4_prefix4_plan(
            contract, model_id=inspection.model_id,
            revision=inspection.revision)
        layer_ids = (0, 1, 2, 3)
    elif hash_prefix3:
        if (not full_layer or window_prefix2 or ratio4_layer or
                ratio128_layer or layer_id != 0):
            raise ValueError("hash prefix-3 requires full layer mode from layer 0")
        plan, recipes = compile_deepseek_v4_hash_prefix3_plan(
            contract, model_id=inspection.model_id,
            revision=inspection.revision)
        layer_ids = (0, 1, 2)
    elif ratio128_layer:
        if not full_layer or window_prefix2 or ratio4_layer:
            raise ValueError("ratio-128 requires isolated full layer mode")
        plan, recipes = compile_deepseek_v4_ratio128_layer_plan(
            contract, layer_id=layer_id, model_id=inspection.model_id,
            revision=inspection.revision, positions=positions)
        layer_ids = (layer_id,)
    elif ratio4_layer:
        if not full_layer or window_prefix2:
            raise ValueError("ratio-4 requires isolated full layer mode")
        plan, recipes = compile_deepseek_v4_ratio4_layer_plan(
            contract, layer_id=layer_id, model_id=inspection.model_id,
            revision=inspection.revision, positions=positions)
        layer_ids = (layer_id,)
    elif window_prefix2:
        if not full_layer or layer_id != 0:
            raise ValueError("window prefix-2 requires full layer mode from layer 0")
        plan, recipes = compile_deepseek_v4_window_prefix2_plan(
            contract, model_id=inspection.model_id,
            revision=inspection.revision)
        layer_ids = (0, 1)
    else:
        compile_plan = (compile_deepseek_v4_window_layer_plan if full_layer
                        else compile_deepseek_v4_hash_ffn_plan)
        plan, recipes = compile_plan(
            contract, layer_id=layer_id, model_id=inspection.model_id,
            revision=inspection.revision,
            **({"positions": positions} if full_layer and positions is not None else {}))
        layer_ids = (layer_id,)
    if tensor_parallel_world == 2:
        plan, recipes = specialize_deepseek_v4_tp2_shared(
            contract, plan, recipes)
    elif tensor_parallel_world != 1:
        raise ValueError("V4 Package supports tensor-parallel world 1 or 2")
    if bf16_projections:
        plan, recipes = specialize_deepseek_v4_bf16_projections(plan, recipes)
    if fp8_woa_tp2 and fp8_wo_tp2:
        raise ValueError("choose WO-A-only or complete WO TP2, not both")
    if fp8_woa_tp2 or fp8_wo_tp2:
        plan, recipes = specialize_deepseek_v4_fp8_woa_tp2(
            plan, recipes, row_parallel_wob=fp8_wo_tp2)
    if fused_input_projections:
        if not fp8_wo_tp2:
            raise ValueError("fused input projections require --fp8-wo-tp2")
        plan, recipes = specialize_deepseek_v4_fused_input_projections(
            plan, recipes)
    if contiguous_kv:
        if not fused_input_projections:
            raise ValueError("contiguous KV state requires --fused-input-projections")
        plan, recipes = specialize_deepseek_v4_contiguous_kv(plan, recipes)
    if shared_before_experts and shared_before_router:
        raise ValueError("choose one of --shared-before-experts / --shared-before-router")
    if shared_before_experts:
        if not fused_input_projections:
            raise ValueError("shared-before-experts requires --fused-input-projections")
        plan, recipes = specialize_deepseek_v4_shared_before_experts(plan, recipes)
    if shared_before_router:
        if not fused_input_projections:
            raise ValueError("shared-before-router requires --fused-input-projections")
        plan, recipes = specialize_deepseek_v4_shared_before_router(plan, recipes)
    if bf16_routed_output:
        if not fused_input_projections:
            raise ValueError("BF16 routed output requires --fused-input-projections")
        plan, recipes = specialize_deepseek_v4_bf16_routed_output(plan, recipes)
    if local_argmax:
        if not (full_text and tensor_parallel_world == 2):
            raise ValueError("local argmax requires --full-text with TP2")
        plan, recipes = specialize_deepseek_v4_local_argmax(plan, recipes)

    tables = tuple(next(item for item in contract.source_tensors
                        if item.layer_id == layer and
                        item.role == "router.tid2eid").tensor
                   for layer in layer_ids if layer < contract.hash_layers)
    if any(table.dtype != "I64" or not 0 <= token_id < table.shape[0]
           for table in tables):
        raise ValueError("bounded hash route selector differs")
    routes: dict[int, tuple[int, ...]] = {}
    if tables:
        with SourceTensorReader(model, inspection.shard_file_bytes, tables) as reader:
            for layer, table in zip(layer_ids, tables):
                ids = struct.unpack_from("<6q", reader.read(table).payload,
                                         token_id * 6 * 8)
                if len(set(ids)) != 6 or any(not 0 <= item < 256 for item in ids):
                    raise ValueError("bounded hash route IDs differ")
                routes[layer] = ids

    package = output / "model"
    package.mkdir(parents=True, exist_ok=True)
    put(package / "plan.json", plan)
    binding = output / "binding.json"
    if binding.exists():
        return _publish_activation(
            output, package, plan, layer_ids, routes, layer_id=layer_id,
            full_layer=full_layer, window_prefix2=window_prefix2,
            ratio4_layer=ratio4_layer, ratio128_layer=ratio128_layer,
            hash_prefix3=hash_prefix3, prefix4=prefix4, full_text=full_text)
    resident = compile_resident_package(
        package / "plan.json", inspection, model, package / "resident",
        contract=ResidentBuildContract(
            compiler_id=("mirage.deepseek_v4.text_resident.v1"
                         if full_text else
                         "mirage.deepseek_v4.prefix4_resident.v1" if prefix4 else
                         "mirage.deepseek_v4.hash_prefix3_resident.v1"
                         if hash_prefix3 else
                         "mirage.deepseek_v4.ratio128_layer_resident.v1"
                         if ratio128_layer else
                         "mirage.deepseek_v4.ratio4_layer_resident.v1"
                         if ratio4_layer else
                         "mirage.deepseek_v4.window_prefix2_resident.v1"
                         if window_prefix2 else
                         "mirage.deepseek_v4.window_layer_resident.v1"
                         if full_layer else
                         "mirage.deepseek_v4.hash_ffn_resident.v1"),
            config_sha256=contract.config_canonical_sha256,
            transform_contract={"source_layout_sha256": inspection.layout_sha256,
                                "transform": (
                                    "fp8-wo-serving-fused-input"
                                    + ("-contiguous-kv" if contiguous_kv else "")
                                    + ("-shared-first" if shared_before_experts else "")
                                    + ("-shared-before-router" if shared_before_router else "")
                                    + ("-bf16-routed" if bf16_routed_output else "")
                                    + ("-local-argmax" if local_argmax else "")
                                    + (f"-p{positions}" if positions else "")
                                    + "-tp2-v1"
                                    if fused_input_projections else
                                    "fp8-wo-serving-tp2-v1"
                                    if fp8_wo_tp2 else
                                    "full-text-resident-v1"
                                              if full_text else
                                              "prefix4-resident-v1" if prefix4 else
                                              "hash-prefix3-resident-v1"
                                              if hash_prefix3 else
                                              "ratio128-layer-resident-v1"
                                              if ratio128_layer else
                                              "ratio4-layer-resident-v1"
                                              if ratio4_layer else
                                              "window-prefix2-identity-router-fp32-woa-bf16-v1"
                                              if window_prefix2 else
                                              "window-layer-identity-router-fp32-woa-bf16-v1"
                                              if full_layer else
                                              "identity-plus-router-fp32-v1"),
                                "graph_variant": plan["identity"]["graph_variant"],
                                "tensor_parallel_world": tensor_parallel_world},
            alignment=256),
        recipes=recipes,
        compile_recipe=DeepseekV4ResidentCompiler(
            {item.recipe_id: item for item in recipes}),
        checkpoint_recipes=2)
    expected_views = len(plan["resident_operands"])
    if len(resident["views"]) != expected_views:
        raise ValueError("bounded Resident view closure differs")
    if fused_input_projections:
        # The fused N=1536 launch reads WKV rows/scales directly after WQ-A's.
        # The Plugin re-checks this at activation; fail here first so a layout
        # or alignment change never publishes an unloadable Package.
        placed = {view["view_id"]: view for view in resident["views"]}
        for node in plan["nodes"]:
            if not str(node["operation_id"]).endswith(".prepare"):
                continue
            views = node["resident_views"]
            for lead, follower in ((views[4], views[9]), (views[5], views[10])):
                if (placed[follower]["offset"] !=
                        placed[lead]["offset"] + placed[lead]["length"]):
                    raise ValueError(
                        f"fused WQ-A/WKV operands are not adjacent: {lead}")

    physical = build_physical_manifest(
        inspection, plan_expert_ownership(inspection, ("local",)))
    expert_contract = ExecutionBuildContract(
        compiler_id="deepseek-v4-fp4-direct-v1",
        package_kind=("official-v4-text-full-expert-catalog"
                      if full_text else
                      "official-v4-prefix4-full-expert-catalog" if prefix4 else
                      "official-v4-hash-prefix3-full-expert-catalog"
                      if hash_prefix3 else
                      f"official-v4-layer{layer_id}-full-expert-catalog"
                      if ratio128_layer else
                      "official-v4-window-prefix2-full-expert-catalog"
                      if window_prefix2 else
                      f"official-v4-layer{layer_id}-full-expert-catalog"),
        scope=("layers0-42-all-experts" if full_text else
               "layers0-3-all-experts" if prefix4 else
               "layers0-2-all-experts" if hash_prefix3 else
               "layers0-1-all-experts" if window_prefix2 else
               f"layer{layer_id}-all-experts"),
        config_sha256=contract.config_canonical_sha256,
        target_sm="sm_121", kernel_id="deepseek_v4.fp4_routed_expert.v1",
        kernel_plugin_abi=1,
        quantization_id="fp4-e2m1-ue8m0-a128-w32-v1",
        quantization={"weight": "FP4_E2M1", "scale": "F8_E8M0",
                      "activation_group": 128, "weight_group": 32,
                      "online_repack": False},
        workspace={"bytes_per_token": 65_536, "max_tokens": 1},
        alignment=4096)
    expert_dir = package / "experts"
    expected_blocks = 256 * len(layer_ids)
    if reuse_experts is not None and not expert_dir.exists():
        source = reuse_experts.expanduser().resolve()
        check = verify_execution_package(source)
        if (check.verified_blocks != expected_blocks or
                check.pack_bytes != expected_blocks * 13_369_344):
            raise ValueError("reused Expert Package differs")
        _copy_execution_package(source, expert_dir)
    experts = compile_execution_package(
        physical, model, expert_dir, owner="local",
        experts=tuple(ExpertKey(layer, item)
                      for layer in layer_ids for item in range(256)),
        contract=expert_contract,
        compile_block=DeepseekV4Fp4ExpertBlockCompiler(contract.expert),
        checkpoint_blocks=16)
    if (len(experts.blocks) != expected_blocks or
            experts.pack_bytes != expected_blocks * 13_369_344):
        raise ValueError("complete window-layer Expert Package closure differs")

    plan_sha = digest((package / "plan.json").read_bytes())
    resident_sha = digest((package / "resident/index.json").read_bytes())
    expert_sha = digest((package / "experts/index.json").read_bytes())
    model_index = {
        "schema_version": 1,
        "package_kind": "mirage-model-execution-package",
        "compiler_id": ("mirage.deepseek_v4.text.v1"
                        if full_text else
                        "mirage.deepseek_v4.prefix4.v1" if prefix4 else
                        "mirage.deepseek_v4.hash_prefix3.v1"
                        if hash_prefix3 else
                        "mirage.deepseek_v4.ratio128_layer.v1"
                        if ratio128_layer else
                        "mirage.deepseek_v4.ratio4_layer.v1"
                        if ratio4_layer else
                        "mirage.deepseek_v4.window_prefix2.v1"
                        if window_prefix2 else
                        "mirage.deepseek_v4.window_layer.v1" if full_layer else
                        "mirage.deepseek_v4.hash_ffn.v1"),
        "identity": plan["identity"],
        "plan": {"relative_path": "plan.json", "index_sha256": plan_sha},
        "resident": {"relative_path": "resident/index.json",
                     "index_sha256": resident_sha},
        "experts": [{"owner": "local", "relative_path": "experts/index.json",
                     "index_sha256": expert_sha}],
        "totals": {"resident_pack_bytes": resident["pack_bytes"],
                   "expert_pack_bytes": experts.pack_bytes,
                   "expert_blocks": expected_blocks, "expert_packages": 1},
    }
    put(package / "model.index.json", model_index)
    model_index_sha256 = digest((package / "model.index.json").read_bytes())
    bind_model_package(package, binding,
                       expected_model_index_sha256=model_index_sha256)
    return _publish_activation(
        output, package, plan, layer_ids, routes, layer_id=layer_id,
        full_layer=full_layer, window_prefix2=window_prefix2,
        ratio4_layer=ratio4_layer, ratio128_layer=ratio128_layer,
        hash_prefix3=hash_prefix3, prefix4=prefix4, full_text=full_text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--token-id", type=int, default=671)
    parser.add_argument("--layer", type=int, default=0)
    parser.add_argument("--full-layer", action="store_true")
    parser.add_argument("--window-prefix2", action="store_true")
    parser.add_argument("--ratio4-layer", action="store_true")
    parser.add_argument("--ratio128-layer", action="store_true")
    parser.add_argument("--hash-prefix3", action="store_true")
    parser.add_argument("--prefix4", action="store_true")
    parser.add_argument("--full-text", action="store_true")
    parser.add_argument("--reuse-experts", type=Path)
    parser.add_argument("--tensor-parallel-world", type=int, choices=(1, 2),
                        default=1)
    parser.add_argument("--bf16-projections", action="store_true")
    parser.add_argument("--fp8-woa-tp2", action="store_true")
    parser.add_argument("--fp8-wo-tp2", action="store_true")
    parser.add_argument("--fused-input-projections", action="store_true")
    parser.add_argument("--shared-before-experts", action="store_true")
    parser.add_argument("--shared-before-router", action="store_true")
    parser.add_argument("--contiguous-kv", action="store_true")
    parser.add_argument("--bf16-routed-output", action="store_true")
    parser.add_argument("--local-argmax", action="store_true")
    parser.add_argument("--positions", type=int, choices=(256, *LONG_CONTEXT_CAPACITIES),
                        default=None,
                        help="admitted position capacity (default: legacy p16 graph; "
                             "512 .. 1048576 selects the long-context Plan)")
    args = parser.parse_args()
    print(json.dumps(run(args.model, args.output, args.token_id,
                         layer_id=args.layer,
                         full_layer=args.full_layer,
                         window_prefix2=args.window_prefix2,
                         ratio4_layer=args.ratio4_layer,
                         ratio128_layer=args.ratio128_layer,
                         hash_prefix3=args.hash_prefix3,
                         prefix4=args.prefix4,
                         full_text=args.full_text,
                         reuse_experts=args.reuse_experts,
                         tensor_parallel_world=args.tensor_parallel_world,
                         bf16_projections=args.bf16_projections,
                         fp8_woa_tp2=args.fp8_woa_tp2,
                         fp8_wo_tp2=args.fp8_wo_tp2,
                         fused_input_projections=args.fused_input_projections,
                         shared_before_experts=args.shared_before_experts,
                         shared_before_router=args.shared_before_router,
                         contiguous_kv=args.contiguous_kv,
                         bf16_routed_output=args.bf16_routed_output,
                         local_argmax=args.local_argmax,
                         positions=args.positions),
                     sort_keys=True))
