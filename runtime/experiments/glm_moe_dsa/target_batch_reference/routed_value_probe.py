"""OFFLINE layer-major 0..6 M1/M2 reference and routed-layer value screening."""
from __future__ import annotations

import argparse
import dataclasses
import gc
import os
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from target_batch_reference import value_probe as value
from full_generation_reference import capture as frozen
from full_target_runtime import compare_capture as compare
import prefix_extra_capture

s = value.s
PROGRESS_SHA = "a5e3c22edbc837a2949844ed81cd58c9ed0f55c370ea3444e14ddb8f32a25d04"
TERMINAL_SHA = "af37c59d31d1075d902be334e7d48f99628c7a397cd3b29a2f99c994a6610729"
POSITION_SHA = {3: "1ab7a170d8026c6b785b45b14cb96b5be89be75636a950f61c23b3c0166a5856",
                4: "fd2167e85856447d305591ea671ef8a1416291b093c0ce2866dda31219119965",
                5: "85bab1fc480e0e3a540afd20f191ada7d268837c23ef2ed23a29b529d067d058"}
PRODUCERS = (0, 1, 2, 2, 2, 2, 6)


def next_carry(actual):
    """M2 carry is exclusively actual M2 output, never joined M1 states."""
    return {"m1": {role: actual["m1p4"][role] + actual["m1p5"][role]
                   for role in ("hidden", "residual", "topk")},
            "m2": {role: actual["m2"][role] for role in ("hidden", "residual", "topk")}}


def route_summary(raw, rows):
    if rows not in (1, 2) or len(raw) != rows * 8 * 4:
        raise ValueError("actual route shape differs")
    ids = list(struct.unpack("<" + "i" * (rows * 8), raw))
    groups = [ids[i:i+8] for i in range(0, len(ids), 8)]
    if any(len(set(row)) != 8 or any(not 0 <= x < 256 for x in row) for row in groups):
        raise ValueError("actual Router IDs invalid")
    return {"rows": groups, "expert_union": len(set(ids)),
            "adjacent_overlap": len(set(groups[0]) & set(groups[1])) if rows == 2 else None}


def load_reference(root):
    files = compare._Files()
    progress = frozen.json_object(files.read(root / "progress.json", digest=PROGRESS_SHA))
    terminal = frozen.json_object(files.read(root / "receipt.json", 32 * 1024**2, TERMINAL_SHA))
    s._same(terminal["capture_completed"], True, "complete original reference")
    s._same((terminal["identity"]["model_id"], terminal["identity"]["revision"]),
            (s.pinned.MODEL_ID, s.pinned.REVISION), "reference Target")
    s._same(terminal["identity"], progress["identity"], "reference identity")
    roles, origins, _, _ = compare._specification(files)
    rows, raw = {}, {}
    for position, digest in POSITION_SHA.items():
        rows[position], _, raw[position] = compare._reference(files, root, digest, position, roles, origins)
        s._same(rows[position]["input_token"], {3: 0, 4: 358, 5: 2776}[position], "fixed input token")
        for layer, producer in enumerate(PRODUCERS):
            s._same(rows[position]["layers"][layer]["indexer_source_layer"], producer, "actual producer")
    return files, terminal, rows, raw


def shared_metadata(layer, layouts, positions):
    """Reuse actual M1 MLA metadata; only the causal two-query fields change."""
    import torch
    name = layer.self_attn.layer_name
    metadata, _ = s.forward._decode_metadata(layer, layouts, 5)
    item = dataclasses.replace(metadata[name], max_query_len=2, num_actual_tokens=2,
        query_start_loc=torch.tensor([0, 2], dtype=torch.int32, device="cuda"),
        slot_mapping=positions, req_id_per_token=torch.tensor([0, 0], dtype=torch.int32, device="cuda"),
        num_decode_tokens=2)
    return {name: item}, {name: positions}


def run(args):
    if "torch" in sys.modules:
        raise ValueError("run in a fresh worker before importing Torch")
    if not 2 <= args.warmups <= 20 or not 5 <= args.samples <= 100:
        raise ValueError("warmups must be 2..20, samples 5..100")
    files, original, rows, raw = load_reference(args.target_reference)
    source = args.source.resolve(strict=True)
    text, _, target_sources = s.pinned._validate_target(source)
    upstream = s.pinned._verify_vllm_sources(args.vllm_source.resolve(strict=True))
    output = s.pinned._safe_output_root(args.output)
    for env, folder in (("DG_JIT_CACHE_DIR", "deepgemm"), ("TRITON_CACHE_DIR", "triton")):
        (output / folder).mkdir()
        os.environ[env] = str(output / folder)

    import torch
    from vllm.config import set_current_vllm_config
    from vllm.forward_context import set_forward_context
    from vllm.v1.worker.workspace import init_workspace_manager, reset_workspace_manager

    torch.cuda.set_device(0)
    s._same(list(torch.cuda.get_device_capability(0)), [12, 1], "GB10")
    config = s.batch._make_config(source)  # Existing 128-position, real MTP K1 configuration.
    torch.cuda.reset_peak_memory_stats()
    layers = []

    def tensor(data, dtype, shape):
        return torch.frombuffer(bytearray(data), dtype=dtype).reshape(shape).to("cuda")

    def jit_files():
        return {str(p.relative_to(output)): (p.stat().st_size, p.stat().st_mtime_ns)
                for folder in ("deepgemm", "triton") for p in (output / folder).rglob("*") if p.is_file()}

    with (s.load._single_rank(config), set_current_vllm_config(config), torch.inference_mode(),
          s.reference_profile.worker_reference_profile(config, image_binding=args.image_binding,
              vllm_source=args.vllm_source.resolve(strict=True), pdl_enabled=False) as profile):
        s._same(profile.identity, original["worker_reference_profile"], "original numerical profile")
        frozen.validate_blas_configuration(prefix_extra_capture._blas_facts(torch))
        embedding = torch.cat([s.forward._read_tensor_row(source, "model.embed_tokens.weight", token)
                               .to(device="cuda", dtype=config.model_config.dtype) for token in (358, 2776)])
        carry = {branch: {"hidden": s.batch._raw(embedding), "residual": None, "topk": None} for branch in ("m1", "m2")}
        del embedding
        topk = torch.empty((128, 2048), dtype=torch.int32, device="cuda")
        reset_workspace_manager()
        init_workspace_manager(torch.device("cuda"))
        for layer_id, producer in enumerate(PRODUCERS):
            with s.forward._loaded_layer(source, layer_id, config, topk) as loaded:
                layer = loaded.module
                full_indexer, routed = producer == layer_id, layer_id >= 3
                s._same(layer.self_attn.indexer is not None, full_indexer, "indexer topology")
                s._same(s.load._is_moe_layer(text, layer_id), routed, "Router topology")
                s._same(s.json_object(s.encoded(loaded.load_receipt)), rows[3]["layers"][layer_id]["load"], "official weights")
                caches, layouts = s.forward._allocate_caches(layer, config, max_positions=128)
                ref_layer = rows[3]["layers"][layer_id]
                s._same(layouts, ref_layer["cache_layouts"], "actual cache layouts")
                owners = ref_layer["cache_roles"]
                actual, cases = {}, {}
                for name, branch, position, count in (("m1p4", "m1", 4, 1), ("m1p5", "m1", 5, 1), ("m2", "m2", 4, 2)):
                    start = (position - 4) * 12288
                    input_raw = {"hidden": carry[branch]["hidden"][start:start + count * 12288]}
                    if layer_id:
                        input_raw["residual"] = carry[branch]["residual"][start:start + count * 12288]
                    if branch == "m1":
                        value.require_bytes(input_raw, {role: raw[position][layer_id, "input_" + role] for role in input_raw})
                    initial = {owner: (actual["m1p4"][role] if name == "m1p5" else raw[3][layer_id, role])
                               for owner, role in owners.items()}
                    saved_caches = {owner: tensor(data, caches[owner].dtype, caches[owner].shape) for owner, data in initial.items()}
                    originals = {role: tensor(data, torch.bfloat16, (count, 6144)) for role, data in input_raw.items()}
                    inputs = {role: torch.empty_like(data) for role, data in originals.items()}
                    inherited = None if full_indexer else tensor(carry[branch]["topk"][(position - 4) * 8192:(position - 4 + count) * 8192], torch.int32, (count, 2048))
                    positions = torch.tensor(list(range(position, position + count)), dtype=torch.int64, device="cuda")
                    metadata, slots = (s.forward._decode_metadata(layer, layouts, position) if count == 1 else
                        s.batch._metadata(layer, layouts, s.batch.causal_descriptor([4, 5], 128)) if full_indexer else
                        shared_metadata(layer, layouts, positions))
                    case = {"saved_caches": saved_caches, "originals": originals, "inputs": inputs,
                            "inherited": inherited, "positions": positions, "metadata": metadata, "slots": slots, "count": count}
                    cases[name] = case

                    def restore(case=case):
                        for owner, cache in caches.items():
                            cache.copy_(case["saved_caches"][owner])
                        for role, data in case["inputs"].items():
                            data.copy_(case["originals"][role])
                        topk.fill_(-2)
                        if case["inherited"] is not None:
                            topk[:case["count"]].copy_(case["inherited"])

                    def execute(case=case):
                        with set_forward_context(case["metadata"], config, num_tokens=case["count"],
                                                 slot_mapping=case["slots"], skip_compiled=True):
                            return layer(case["positions"], case["inputs"]["hidden"], case["inputs"].get("residual"))

                    def read_result(result, count=count):
                        return {"hidden": s.batch._raw(result[0]), "residual": s.batch._raw(result[1]),
                                "topk": s.batch._raw(topk[:count]),
                                **{owners[owner]: s.batch._raw(cache) for owner, cache in caches.items()}}

                    restore()
                    with s.batch.full._capture_route(layer, routed) as routes, profile.observe_norms() as norms:
                        result = execute()
                        torch.cuda.synchronize()
                    for item in result:
                        s._same(tuple(item.shape), (count, 6144), "actual BF16 carry shape")
                        s._same(item.dtype, torch.bfloat16, "actual carry dtype")
                        if not bool(torch.isfinite(item).all().item()):
                            raise ValueError("actual carry is nonfinite")
                    s.batch._validate_topk(topk[:count], list(range(position + 1, position + count + 1)))
                    data = read_result(result)
                    if routed:
                        s._same(len(routes), 1, "actual Router capture count")
                        s._same(tuple(routes[0].shape), (count, 8), "actual Router capture shape")
                        s._same(routes[0].dtype, torch.int32, "actual Router dtype")
                        data["route_ids"] = s.batch._raw(routes[0])
                        route_summary(data["route_ids"], count)
                    if not full_indexer:
                        s._same(data["topk"], s.batch._raw(inherited), "real producer TopK preserved")
                    if branch == "m1":
                        value.require_bytes(data, {role: raw[position][layer_id, role] for role in data})
                    actual[name] = data
                    wanted = {role: item for role, item in data.items() if role != "route_ids"}
                    def verify(result, wanted=wanted, read_result=read_result):
                        return value.require_bytes(read_result(result), wanted)
                    case.update(restore=restore, execute=execute, verify=verify)
                    folder = output / f"layer-{layer_id:02d}" / name
                    folder.mkdir(parents=True)
                    descriptors = {}
                    captures = {**data, **{"input_" + role: item for role, item in input_raw.items()},
                                **{"before_" + owners[owner]: item for owner, item in initial.items()}}
                    for role, item in captures.items():
                        cache_role = role.removeprefix("before_")
                        if cache_role in owners.values():
                            owner = next(key for key, alias in owners.items() if alias == cache_role)
                            shape, dtype = list(caches[owner].shape), "U8"
                        else:
                            shape, dtype = [count, 8 if role == "route_ids" else 2048 if role == "topk" else 6144], "I32" if role in ("route_ids", "topk") else "BF16"
                        descriptors[role] = frozen.save_raw(folder, role, item, dtype, shape, s._contiguous_strides(shape))
                    case["artifacts"] = descriptors
                    case["norm_dispatch"] = list(norms)
                carry = next_carry(actual)
                groups = []
                if layer_id in (3, 6):
                    for _ in range(args.warmups):
                        for case in cases.values():
                            case["restore"]()
                            result = case["execute"]()
                            torch.cuda.synchronize()
                            case["verify"](result)
                    compiled = jit_files()
                    for group in range(3):
                        measurements = {name: {"gpu_ms": [], "wall_ms": []} for name in cases}
                        for sample in range(args.samples):
                            order = ("m1p4", "m1p5", "m2") if (group + sample) % 2 == 0 else ("m2", "m1p4", "m1p5")
                            for name in order:
                                case = cases[name]
                                gpu, wall, _ = value.measure(case["restore"], case["execute"], case["verify"], torch.cuda)
                                measurements[name]["gpu_ms"].append(gpu)
                                measurements[name]["wall_ms"].append(wall)
                        measurements["sum_of_two_measured_m1"] = {metric: [a+b for a, b in zip(measurements["m1p4"][metric], measurements["m1p5"][metric])]
                                                                 for metric in ("gpu_ms", "wall_ms")}
                        s._same(jit_files(), compiled, "no JIT cache changes inside measured groups")
                        groups.append({"group": group, "every_sample_verified": True,
                            "timings": {name: {metric: value.summary(items) for metric, items in metrics.items()}
                                        for name, metrics in measurements.items()}})
                memory = {"peak_allocated_bytes": torch.cuda.max_memory_allocated(), "peak_reserved_bytes": torch.cuda.max_memory_reserved(), "rss_bytes": s.load._rss_bytes()}
                if max(memory.values()) > s.MEMORY_CEILING:
                    raise ValueError("96 GiB reference counter gate exceeded")
                layers.append({"layer": layer_id, "indexer_source_layer": producer, "load": loaded.load_receipt,
                    "cases": {name: {"artifacts": case["artifacts"], "norm_dispatch": case["norm_dispatch"],
                                     "routes": route_summary(actual[name]["route_ids"], case["count"]) if routed else None}
                              for name, case in cases.items()}, "groups": groups, "memory": memory})
                frozen.validate_blas_configuration(prefix_extra_capture._blas_facts(torch))
            del loaded, layer, cases, case, restore, execute, verify, read_result, caches, result, routes
            gc.collect()
            torch.cuda.empty_cache()
            print(f"layer={layer_id} m1_old_oracle=exact m2_fresh_pair=pending", flush=True)
        reset_workspace_manager()
    files.reverify()
    receipt = {"schema_version": 1, "kind": "glm53-prefix-routed-batch-value", "status": "fresh-pair-pending",
        "scope": {"offline_reference_only": True, "layer_major": True, "layer_ids": list(range(7)),
            "M1_original_oracle_byte_exact": True, "M2_old_oracle_exists": False,
            "teacher_forced_prefix_chain": True, "M2_independent_numeric_qualified": False,
            "fresh_pair_verified": False,
            "real_M2_carry_from_previous_M2_layer": True, "canonical_topk_sort_added": False,
            "prefix_cache_restored_position": 3, "prefix_recomputed": False,
            "timed_observers_clones_restores": False, "python_dispatch_included": True,
            "M1_timing_is_sum_of_two_independent_intervals": True, "M1_wall_includes_two_final_syncs": True,
            "full_model_or_online_acceptance_or_throughput_claimed": False, "whole_model_memory_proven": False,
            "short_context_only": True}, "references": {"progress": PROGRESS_SHA, "terminal": TERMINAL_SHA, "positions": POSITION_SHA},
        "target": {"model_id": s.pinned.MODEL_ID, "revision": s.pinned.REVISION, "metadata_sources": target_sources},
        "implementation": {"upstream": upstream, "worker_profile": profile.identity,
            "source_sha256": {str(Path(module.__file__).resolve().relative_to(s.REPO)): s.pinned._file_sha(Path(module.__file__))
                              for module in (sys.modules[__name__], value, s, s.batch, s.forward, s.load,
                                             compare, frozen, s.reference_profile, prefix_extra_capture)}},
        "warmups": args.warmups, "samples_per_shape_per_group": args.samples, "layers": layers}
    with (output / "receipt.json").open("xb") as stream:
        stream.write(frozen.encoded(receipt)); stream.flush(); os.fsync(stream.fileno())
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "vllm-source", "image-binding", "target-reference", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--warmups", type=int, default=5)
    parser.add_argument("--samples", type=int, default=20)
    try:
        run(parser.parse_args())
    except (OSError, RuntimeError, ValueError, KeyError, TypeError) as error:
        print("error: " + str(error), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
