"""OFFLINE bounded K1 feedback/cost screening using the existing pinned providers.

One Target layer is loaded at a time. Source I/O, finalization, calibration,
snapshots and JIT are NOT online costs. No Mirage Runtime or numerical kernel
is added here; per-shape qualification and native dual-node acceptance remain
separate gates.
"""
from __future__ import annotations

import argparse
import dataclasses
import gc
import os
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from target_batch_reference import routed_value_probe as old
from target_batch_reference import k1_control as control

s, frozen, value, pinned = old.s, old.frozen, old.value, old.s.pinned
MTP_SHA = "3aee1d68fc20051c78054c687d916e25838414d5bc1939b6f38304e3060b39cf"
B1_SHA = "3338f54f551dc5c1e114a1cc83f720002d7869545f12b51c56e945cc93972fcf"


def tail_reference(raw):
    # _reference returns source roles, not the native observation alias "logits".
    return tuple(raw[-1, role] for role in ("final_norm", "all_logits", "greedy"))


def load_b1_state(files, root, refs):
    """Only the independently accepted B1 state, not a general checkpoint loader."""
    receipt = frozen.json_object(files.read(root / "receipt.json", 32 * 1024**2, B1_SHA))
    s._same(len(receipt["cycles"]), 1, "B1 cycle extent")
    cycle = receipt["cycles"][0]
    s._same((cycle["cycle"], cycle["position"], cycle["pending"]), (0, 4, 358), "B1 state")
    s._same([row["layer"] for row in cycle["layers"]], list(range(78)), "B1 complete layers")
    s._same(cycle["decision"]["accepted"], True, "fixed B1 accepted pair")
    states = {}
    for row in cycle["layers"]:
        index = row["layer"]
        states[index] = {}
        for owner, role in refs[3]["layers"][index]["cache_roles"].items():
            descriptor = row["cases"]["m2"]["artifacts"][role]
            shape = refs[3]["layers"][index]["cache_layouts"][owner]["shape"]
            s._same((descriptor["dtype"], descriptor["shape"], descriptor["element_strides"]),
                    ("U8", shape, s._contiguous_strides(shape)), "B1 cache layout")
            data = files.raw(root / f"cycle-00/layer-{index:02d}/m2", descriptor)
            s._same(frozen.sha(data), cycle["committed_cache_sha256"][str(index)][role], "B1 committed cache")
            states[index][role] = data
    descriptor = cycle["tail"]["m2"]["artifacts"]["hidden"]
    s._same((descriptor["dtype"], descriptor["shape"], descriptor["element_strides"]),
            ("BF16", [2, 6144], [6144, 1]), "B1 actual Target final hidden")
    hidden = files.raw(root / "cycle-00/tail/m2", descriptor)
    decision = cycle["decision"]
    queue = [(item["position"], item["input_id"],
              hidden[item["hidden_row"]*12288:(item["hidden_row"]+1)*12288])
             for item in decision["mtp_updates"]]
    return receipt, states, queue


def import_completed_layers(files, manifest_path, manifest, folder, refs, raw):
    """One-off cycle0 tail recovery; imported timings remain from the failed run."""
    s._same((manifest["kind"], manifest["layers"]),
            ("glm53-k1-complete-layers-tail-recovery", 78), "bounded recovery identity")
    s._same(len(manifest["layer_receipt_sha256"]), 78, "complete imported layer extent")
    source = manifest_path.parent / "a1" / "cycle-00"
    rows, states, carry = [], {}, None
    for index, digest in enumerate(manifest["layer_receipt_sha256"]):
        base = source / f"layer-{index:02d}"
        receipt_bytes = files.read(base / "receipt.json", digest=digest)
        row = frozen.json_object(receipt_bytes)
        s._same(row["layer"], index, "imported layer order")
        s._same(sorted(row["cases"]), ["m1p4", "m1p5", "m2"], "imported cases")
        owners, actual = refs[3]["layers"][index]["cache_roles"], {}
        for name, position, count in (("m1p4", 4, 1), ("m1p5", 5, 1), ("m2", 4, 2)):
            data, case = {}, row["cases"][name]
            expected = {"hidden", "residual", "topk", "input_hidden"} | set(owners.values())
            if index: expected.add("input_residual")
            s._same(sorted(case["artifacts"]), sorted(expected), "imported roles")
            destination = folder / f"layer-{index:02d}" / name
            destination.mkdir(parents=True)
            for role, descriptor in case["artifacts"].items():
                data[role] = files.raw(base / name, descriptor)
                saved = frozen.save_raw(destination, role, data[role], descriptor["dtype"],
                                        descriptor["shape"], descriptor["element_strides"])
                s._same(saved, descriptor, "unchanged imported artifact")
            if name != "m2":
                value.require_bytes(data, {role: raw[position][index, role] for role in data})
            else:
                for role in ("hidden", "residual") if index else ("hidden",):
                    previous = carry["m2"][role] if index else raw[4][0, "input_hidden"] + raw[5][0, "input_hidden"]
                    s._same(data["input_" + role], previous, "imported real M2 carry")
            actual[name] = data
        carry = old.next_carry(actual)
        states[index] = {role: actual["m2"][role] for role in owners.values()}
        (folder / f"layer-{index:02d}" / "receipt.json").write_bytes(receipt_bytes)
        rows.append(row)
    return rows, states, carry


def shared_metadata(layer, layouts, positions):
    """Same shared-indexer MLA provider; only the causal query length changes."""
    import torch
    end = int(positions[-1].item())
    metadata, _ = s.forward._decode_metadata(layer, layouts, end)
    name = layer.self_attn.layer_name
    count = positions.numel()
    metadata[name] = dataclasses.replace(metadata[name], max_query_len=count,
        num_actual_tokens=count, num_decode_tokens=count,
        query_start_loc=torch.tensor([0, count], dtype=torch.int32, device="cuda"),
        slot_mapping=positions, req_id_per_token=torch.zeros(count, dtype=torch.int32, device="cuda"))
    return {name: metadata[name]}, {name: positions}


def load_mtp(source, config, text, index):
    """Reuse S0's loader order and completeness check, not its final cache."""
    import torch
    from vllm.model_executor.model_loader.utils import process_weights_after_loading
    from vllm.model_executor.model_loader.weight_utils import default_weight_loader
    from vllm.models.deepseek_v32.nvidia.mtp import DeepseekV32MTP
    from vllm.utils.torch_utils import set_default_torch_dtype
    layer_id, shards, selection = pinned._select_mtp_sources(text, index)
    accounting = {"source_tensors_yielded": 0, "source_bytes_yielded": 0}
    with set_default_torch_dtype(config.model_config.dtype), torch.device("cuda"):
        model = DeepseekV32MTP(vllm_config=config)
    parameters = dict(model.named_parameters())
    loaded = model.load_weights(pinned._iter_weights(source, shards, accounting))
    for runtime_name, source_name in {
        "model.embed_tokens.weight": "model.embed_tokens.weight",
        f"model.layers.{layer_id}.shared_head.head.weight": "lm_head.weight",
    }.items():
        parameter = parameters[runtime_name]
        operand = s.batch.full._read_source_tensor(source, source_name)
        getattr(parameter, "weight_loader", default_weight_loader)(parameter, operand)
        loaded.add(runtime_name)
        del operand
    s._same(set(parameters) - loaded, set(), "complete MTP parameters")
    s._same(accounting["source_tensors_yielded"], selection["tensor_count"], "complete MTP sources")
    process_weights_after_loading(model, config.speculative_config.draft_model_config, torch.device("cuda"))
    model.eval()
    _, parameter_bytes = s.load._parameter_inventory(model)
    return model, {**selection, **accounting, "retained_parameter_bytes_including_shared_embedding_head": parameter_bytes,
                   "native_incremental_memory_claimed": False}


def run(args):
    if "torch" in sys.modules:
        raise ValueError("fresh worker required")
    if (type(args.cycles) is not int or not 1 <= args.cycles <= 4 or
        args.layers not in (7, 78) or not 2 <= args.warmups <= 5 or not 5 <= args.samples <= 20):
        raise ValueError("bounded cycles=1..4, layers=7/78, warmups=2..5, samples=5..20 required")
    files, original, rows, raw = old.load_reference(args.target_reference)
    for position in (3, 4, 5):
        tail_reference(raw[position])  # Resolve all tail roles before the expensive scan.
    recovery, recovery_bytes = None, None
    continuation, parent, parent_states, parent_queue = None, None, None, None
    if args.continue_from_b1:
        if args.completed_layer_manifest or args.completed_layer_manifest_sha256 or args.cycles > 3:
            raise ValueError("B1 feedback cannot mix tail recovery; at most three new cycles")
        parent, parent_states, parent_queue = load_b1_state(files, args.continue_from_b1, rows)
        continuation = {"parent_receipt_sha256": B1_SHA, "parent_cycle": 0,
                        "first_cycle": 1, "recomputed_parent_target": False}
    if bool(args.completed_layer_manifest) != bool(args.completed_layer_manifest_sha256):
        raise ValueError("recovery requires an externally pinned manifest SHA")
    if args.completed_layer_manifest:
        if args.cycles != 1 or args.layers != 78:
            raise ValueError("tail recovery is restricted to one complete cycle0")
        recovery_bytes = files.read(args.completed_layer_manifest, digest=args.completed_layer_manifest_sha256)
        recovery = frozen.json_object(recovery_bytes)
    mtp_receipt = frozen.json_object(files.read(args.mtp_reference / "receipt.json", digest=MTP_SHA))
    s._same(mtp_receipt["implementation"]["worker_reference_profile"], original["worker_reference_profile"], "MTP profile")
    source = args.source.resolve(strict=True)
    text, index, sources = pinned._validate_target(source)
    upstream = pinned._verify_vllm_sources(args.vllm_source.resolve(strict=True))
    request = original["identity"]["request"]
    s._same(mtp_receipt["target_reference"]["progress_sha256"], old.PROGRESS_SHA, "S0 Target origin")
    s._same(mtp_receipt["target_reference"]["terminal_receipt_sha256"], old.TERMINAL_SHA, "S0 Target terminal")
    prompt_inputs = mtp_receipt["target_reference"]["prompt_mtp_input_ids"]
    s._same(prompt_inputs, [11, 1879, 0, 358], "shifted MTP prompt")
    history_hidden = [files.raw(args.mtp_reference / f"step-{i:03d}",
        mtp_receipt["steps"][i]["artifacts"]["previous_hidden"]) for i in range(4)]
    s._same(history_hidden[3], raw[3][-1, "final_norm"], "S0 actual p3 Target hidden")
    s._same(request["prompt_ids"], [9703, 11, 1879, 0], "fixed authenticated prefix")
    output = pinned._safe_output_root(args.output)
    for env, folder in (("DG_JIT_CACHE_DIR", "deepgemm"), ("TRITON_CACHE_DIR", "triton")):
        (output / folder).mkdir()
        os.environ[env] = str(output / folder)
    started = time.monotonic()

    import torch
    from vllm.config import set_current_vllm_config
    from vllm.forward_context import set_forward_context
    from vllm.model_executor.layers.layernorm import RMSNorm
    from vllm.model_executor.model_loader.weight_utils import default_weight_loader
    from vllm.models.common.ops.fused_allreduce_rms_norm import fused_allreduce_rms_norm
    from vllm.utils.torch_utils import set_default_torch_dtype
    from vllm.v1.worker.workspace import init_workspace_manager, reset_workspace_manager

    torch.cuda.set_device(0)
    s._same(list(torch.cuda.get_device_capability(0)), [12, 1], "GB10")
    config = s.batch._make_config(source)
    torch.cuda.reset_peak_memory_stats()
    measurements = []

    def guard():
        memory = dict(allocated=torch.cuda.memory_allocated(), reserved=torch.cuda.memory_reserved(),
                      peak_allocated=torch.cuda.max_memory_allocated(), peak_reserved=torch.cuda.max_memory_reserved(),
                      rss=s.load._rss_bytes())
        if max(memory.values()) > s.MEMORY_CEILING:
            raise ValueError("96 GiB reference counter gate exceeded")
        disk = os.statvfs(output)
        if disk.f_bavail * disk.f_frsize < 16 * 1024**3 or disk.f_bavail * 100 < disk.f_blocks * 15:
            raise ValueError("diagnostic disk headroom below 16 GiB or 15 percent")
        if time.monotonic() - started > args.watchdog_seconds:
            raise ValueError("cooperative deadline exceeded; external watchdog also required")
        return memory

    def tensor(data, dtype, shape):
        return torch.frombuffer(bytearray(data), dtype=dtype).reshape(shape).to("cuda")

    def publish(path, receipt):
        s.batch.full._atomic_json(path, receipt)

    def jit_files():
        return {str(p.relative_to(output)): (p.stat().st_size, p.stat().st_mtime_ns)
                for folder in ("deepgemm", "triton") for p in (output / folder).rglob("*") if p.is_file()}

    def benchmark(restore, execute, verify):
        for _ in range(args.warmups):
            restore(); result = execute(); torch.cuda.synchronize(); verify(result)
        compiled = jit_files()
        samples = [value.measure(restore, execute, verify, torch.cuda)[:2] for _ in range(args.samples)]
        s._same(jit_files(), compiled, "no JIT cache changes during timed samples")
        return {metric: value.summary([sample[i] for sample in samples])
                for i, metric in enumerate(("gpu_ms", "wall_ms"))}

    with (s.load._single_rank(config), set_current_vllm_config(config), torch.inference_mode(),
          s.reference_profile.worker_reference_profile(config, image_binding=args.image_binding,
              vllm_source=args.vllm_source.resolve(strict=True), pdl_enabled=False) as profile):
        s._same(profile.identity, original["worker_reference_profile"], "original mathematical profile")
        frozen.validate_blas_configuration(old.prefix_extra_capture._blas_facts(torch))
        model, mtp_load = load_mtp(source, config, text, index)
        mtp = model.model.layers["78"]
        draft_caches, draft_layouts = s.forward._allocate_caches(mtp.mtp_block, config, max_positions=128)
        mtp.mtp_block.self_attn.topk_indices_buffer.fill_(-2)
        reset_workspace_manager(); init_workspace_manager(torch.device("cuda"))
        with set_default_torch_dtype(config.model_config.dtype), torch.device("cuda"):
            norm = RMSNorm(text["hidden_size"], eps=text["rms_norm_eps"])
        operand = s.batch.full._read_source_tensor(source, "model.norm.weight")
        getattr(norm.weight, "weight_loader", default_weight_loader)(norm.weight, operand)
        del operand
        topk = torch.empty((128, 2048), dtype=torch.int32, device="cuda")
        envelope = {"schema_version": 1, "kind": "glm53-offline-k1-value", "status": "diagnostic-unqualified",
            "scope": {"offline_only": True, "native_dual_node": False, "throughput_claimed": False,
                "independent_M2_numeric_qualified": False, "source_load_excluded_from_compute_timings": True,
                "M1_controls_are_forced_same_inputs_not_generation": True, "M1_intervals_measured_separately": True,
                "provider_internal_allocations_possible": True, "rejected_expert_cache_not_simulated": True},
            "target": {"model_id": pinned.MODEL_ID, "revision": pinned.REVISION, "sources": sources},
            "references": {"positions": old.POSITION_SHA, "terminal": old.TERMINAL_SHA, "mtp": MTP_SHA},
            "implementation": {"upstream": upstream, "worker_profile": profile.identity,
                "source_sha256": {str(Path(module.__file__).resolve().relative_to(s.REPO)): pinned._file_sha(Path(module.__file__))
                    for module in (sys.modules[__name__], control, old, value, s, s.batch, s.forward, s.load,
                                   old.compare, frozen, pinned, s.reference_profile, old.prefix_extra_capture)}},
            "mtp_load": mtp_load}
        if continuation is not None:
            envelope["continuation"] = continuation
        states = {layer: {role: raw[3][layer, role] for role in row["cache_roles"].values()}
                  for layer, row in enumerate(rows[3]["layers"])}

        def draft_step(position, token, hidden):
            return pinned._plain_step(model=model, layer=mtp, vllm_config=config,
                layouts=draft_layouts, position=position, input_id=token,
                previous_hidden=hidden, skip_topk=False)

        # Rebuild only the three MTP prefix positions, not the Target prefix.
        for position in range(3):
            result = draft_step(position, prompt_inputs[position], tensor(history_hidden[position], torch.bfloat16, (1, 6144)))
            s._same(s.batch._raw(result[0]), files.raw(args.mtp_reference / f"step-{position:03d}",
                mtp_receipt["steps"][position]["artifacts"]["post_final_hidden"]), "S0 prefix hidden")
        queue = [(3, 358, history_hidden[3])]
        position, pending = 4, 358
        first_cycle = 0
        if parent is not None:
            with s.batch.full._capture_route(mtp.mtp_block, True) as prefix_routes:
                result = draft_step(3, 358, tensor(history_hidden[3], torch.bfloat16, (1, 6144)))
                torch.cuda.synchronize()
            old_draft = parent["cycles"][0]["draft"]
            s._same(int(result[1].item()), old_draft["proposal"], "B1 reconstructed proposal")
            s._same(s.batch._raw(result[0]), files.raw(args.mtp_reference / "step-003",
                mtp_receipt["steps"][3]["artifacts"]["post_final_hidden"]), "B1 reconstructed MTP hidden")
            s._same([old.route_summary(s.batch._raw(route), 1) for route in prefix_routes],
                    old_draft["routes"], "B1 reconstructed MTP routes")
            s._same({name: frozen.sha(s.batch._raw(data)) for name, data in draft_caches.items()},
                    old_draft["after_cache_sha256"], "B1 reconstructed complete MTP cache")
            states, queue = parent_states, parent_queue
            position, pending = parent["cycles"][0]["decision"]["next_base"], parent["cycles"][0]["decision"]["next_pending"]
            first_cycle = 1
        end_cycle = first_cycle + args.cycles
        previous_draft_hashes = {name: frozen.sha(s.batch._raw(data)) for name, data in draft_caches.items()}
        for cycle in range(first_cycle, end_cycle):
            folder = output / f"cycle-{cycle:02d}"
            folder.mkdir()
            guard()
            # Catch-up and proposal use committed Target hiddens, never recycled draft hiddens.
            tasks = [(p, token, tensor(hidden, torch.bfloat16, (1, 6144))) for p, token, hidden in queue]
            draft_saved = {name: data.clone() for name, data in draft_caches.items()}
            s._same({name: frozen.sha(s.batch._raw(data)) for name, data in draft_saved.items()},
                    previous_draft_hashes, "MTP cache unchanged across Target execution")
            def restore_draft():
                for name, data in draft_caches.items(): data.copy_(draft_saved[name])
                mtp.mtp_block.self_attn.topk_indices_buffer.fill_(-2)
            def execute_draft():
                return [draft_step(p, token, hidden) for p, token, hidden in tasks]
            restore_draft()
            with s.batch.full._capture_route(mtp.mtp_block, True) as draft_routes:
                # Calibration only: preserve each step before the next can reuse storage.
                result = [tuple(value.detach().clone() for value in draft_step(p, token, hidden))
                          for p, token, hidden in tasks]
                torch.cuda.synchronize()
            s._same([s.batch._raw(hidden) for _, _, hidden in tasks], [hidden for _, _, hidden in queue],
                    "MTP preserves actual Target input hidden")
            s._same(len(draft_routes), len(tasks), "one MTP route per catch-up/proposal")
            draft = int(result[-1][1].item())
            wanted_draft = [tuple(s.batch._raw(v) for v in row) for row in result]
            wanted_cache = {name: s.batch._raw(data) for name, data in draft_caches.items()}
            # Capture outside timed calls; both inputs and full cache boundary are auditable.
            draft_artifacts = {"steps": [], "before_cache": {}, "after_cache": {}}
            for step, ((_, _, hidden), outputs, route) in enumerate(zip(tasks, result, draft_routes)):
                destination = folder / "draft" / f"step-{step:02d}"
                destination.mkdir(parents=True)
                draft_artifacts["steps"].append({role: pinned._save_tensor(destination, role, data)
                    for role, data in (("input_hidden", hidden), ("post_final_hidden", outputs[0]),
                                       ("greedy", outputs[1]), ("route_ids", route))})
            draft_roles = {owner: "mla_cache" if owner == mtp.mtp_block.self_attn.layer_name else "indexer_cache"
                           for owner in draft_caches}
            for label, data in (("before", draft_saved), ("after", draft_caches)):
                destination = folder / "draft" / label
                destination.mkdir()
                draft_artifacts[label+"_cache"] = {owner: pinned._save_tensor(destination, draft_roles[owner], cache)
                                                   for owner, cache in data.items()}
            def verify_draft(result):
                s._same([tuple(s.batch._raw(v) for v in row) for row in result], wanted_draft, "draft outputs")
                s._same({name: s.batch._raw(data) for name, data in draft_caches.items()}, wanted_cache, "draft caches")
                s._same([s.batch._raw(hidden) for _, _, hidden in tasks], [hidden for _, _, hidden in queue],
                        "MTP preserves actual Target input hidden")
            if cycle == 0:
                s._same(draft, 2776, "S0 first proposal")
                s._same(wanted_draft[-1][0], files.raw(args.mtp_reference / "step-003",
                    mtp_receipt["steps"][3]["artifacts"]["post_final_hidden"]), "S0 proposal hidden")
            draft_cost = benchmark(restore_draft, execute_draft, verify_draft)
            previous_draft_hashes = {name: frozen.sha(data) for name, data in wanted_cache.items()}
            draft_row = {"tasks": [{"position": p, "input_id": token, "target_hidden_sha256": frozen.sha(hidden)}
                                    for p, token, hidden in queue], "proposal": draft, "timings": draft_cost,
                "routes": [old.route_summary(s.batch._raw(route), 1) for route in draft_routes],
                "after_cache_sha256": {name: frozen.sha(data) for name, data in wanted_cache.items()},
                "before_cache_sha256": {name: frozen.sha(s.batch._raw(data)) for name, data in draft_saved.items()},
                "artifacts": draft_artifacts, "cache_layouts": draft_layouts, "cache_roles": draft_roles}
            publish(folder / "draft.json", draft_row)
            if recovery is not None:
                parent_draft = frozen.json_object(files.read(args.completed_layer_manifest.parent /
                    "a1/cycle-00/draft.json", digest=recovery["draft_sha256"]))
                for key in ("tasks", "proposal", "routes", "after_cache_sha256"):
                    s._same(draft_row[key], parent_draft[key], "reconstructed MTP " + key)
            embeddings = model.model.embed_input_ids(torch.tensor([pending, draft], dtype=torch.int64, device="cuda"))
            carry = {branch: {"hidden": s.batch._raw(embeddings), "residual": None, "topk": None} for branch in ("m1", "m2")}
            before_states = states
            states = {}
            layer_rows = []
            if recovery is not None:
                layer_rows, states, carry = import_completed_layers(files, args.completed_layer_manifest,
                    recovery, folder, rows, raw)
                (output / "layer-recovery.json").write_bytes(recovery_bytes)
                print("imported 78 authenticated layers; executing fresh tail only", flush=True)
            for layer_id in range(0 if recovery is not None else args.layers):
                guard()
                load_started = time.monotonic()
                with s.forward._loaded_layer(source, layer_id, config, topk) as loaded:
                    load_seconds = time.monotonic() - load_started
                    layer = loaded.module
                    ref = rows[3]["layers"][layer_id]
                    producer = ref["indexer_source_layer"]
                    full_indexer = producer == layer_id
                    s._same(layer.self_attn.indexer is not None, full_indexer, "indexer topology")
                    s._same(frozen.json_object(frozen.encoded(loaded.load_receipt)), ref["load"], "official load closure")
                    caches, layouts = s.forward._allocate_caches(layer, config, max_positions=128)
                    s._same(layouts, ref["cache_layouts"], "cache layouts")
                    owners, actual, records = ref["cache_roles"], {}, {}
                    for name, branch, offset, count in (("m1p4", "m1", 0, 1), ("m1p5", "m1", 1, 1), ("m2", "m2", 0, 2)):
                        current = position + offset
                        inputs_raw = {role: carry[branch][role][offset*12288:(offset+count)*12288]
                                      for role in (("hidden", "residual") if layer_id else ("hidden",))}
                        if cycle == 0 and branch == "m1":
                            value.require_bytes(inputs_raw, {role: raw[current][layer_id, "input_"+role] for role in inputs_raw})
                        initial = actual["m1p4"] if name == "m1p5" else before_states[layer_id]
                        saved = {owner: tensor(initial[role], caches[owner].dtype, caches[owner].shape) for owner, role in owners.items()}
                        originals = {role: tensor(data, torch.bfloat16, (count, 6144)) for role, data in inputs_raw.items()}
                        inputs = {role: torch.empty_like(data) for role, data in originals.items()}
                        inherited = None if full_indexer else tensor(carry[branch]["topk"][offset*8192:(offset+count)*8192], torch.int32, (count, 2048))
                        positions = torch.arange(current, current+count, dtype=torch.int64, device="cuda")
                        metadata, slots = (s.forward._decode_metadata(layer, layouts, current) if count == 1 else
                            s.batch._metadata(layer, layouts, s.batch.causal_descriptor([current, current+1], 128)) if full_indexer else
                            shared_metadata(layer, layouts, positions))
                        def restore():
                            for owner, data in caches.items(): data.copy_(saved[owner])
                            for role, data in inputs.items(): data.copy_(originals[role])
                            topk.fill_(-2)
                            if inherited is not None: topk[:count].copy_(inherited)
                        def execute():
                            with set_forward_context(metadata, config, num_tokens=count, slot_mapping=slots, skip_compiled=True):
                                return layer(positions, inputs["hidden"], inputs.get("residual"))
                        def read_result(result):
                            return {"hidden": s.batch._raw(result[0]), "residual": s.batch._raw(result[1]),
                                "topk": s.batch._raw(topk[:count]), **{role: s.batch._raw(caches[owner]) for owner, role in owners.items()}}
                        restore()
                        with s.batch.full._capture_route(layer, layer_id >= 3) as routes:
                            result = execute(); torch.cuda.synchronize()
                        for data in result:
                            s._same(tuple(data.shape), (count, 6144), "actual hidden/residual shape")
                            s._same(data.dtype, torch.bfloat16, "actual hidden/residual dtype")
                            if not bool(torch.isfinite(data).all().item()):
                                raise ValueError("nonfinite actual carry")
                        s.batch._validate_topk(topk[:count], list(range(current+1, current+count+1)))
                        if inherited is not None:
                            s._same(s.batch._raw(topk[:count]), s.batch._raw(inherited), "shared producer TopK preserved")
                        wanted = read_result(result)
                        if cycle == 0 and branch == "m1":
                            value.require_bytes(wanted, {role: raw[current][layer_id, role] for role in wanted})
                        s._same(len(routes), int(layer_id >= 3), "Router observation count")
                        if routes:
                            s._same(tuple(routes[0].shape), (count, 8), "actual route shape")
                            s._same(routes[0].dtype, torch.int32, "actual route dtype")
                        route = old.route_summary(s.batch._raw(routes[0]), count) if routes else None
                        if cycle == 0 and route is not None and branch == "m1":
                            s._same(s.batch._raw(routes[0]), raw[current][layer_id, "route_ids"], "old M1 routes")
                        def verify(result): return value.require_bytes(read_result(result), wanted)
                        timings = benchmark(restore, execute, verify)
                        actual[name] = wanted
                        dest = folder / f"layer-{layer_id:02d}" / name
                        dest.mkdir(parents=True)
                        artifacts = {}
                        for role, data in {**wanted, **{"input_"+role: data for role, data in inputs_raw.items()}}.items():
                            if role in owners.values():
                                owner = next(owner for owner, alias in owners.items() if alias == role)
                                shape, dtype = list(caches[owner].shape), "U8"
                            else:
                                shape, dtype = [count, 2048 if role == "topk" else 6144], "I32" if role == "topk" else "BF16"
                            artifacts[role] = frozen.save_raw(dest, role, data, dtype, shape, s._contiguous_strides(shape))
                        records[name] = {"artifacts": artifacts, "routes": route, "timings": timings}
                    carry = old.next_carry(actual)
                    states[layer_id] = {role: actual["m2"][role] for role in owners.values()}
                    entry = {"layer": layer_id, "indexer_source_layer": producer, "cases": records,
                        "source_load_finalize_seconds_not_inference": load_seconds, "memory": guard()}
                    publish(folder / f"layer-{layer_id:02d}" / "receipt.json", entry)
                    layer_rows.append(entry)
                    frozen.validate_blas_configuration(old.prefix_extra_capture._blas_facts(torch))
                del loaded, layer, caches, saved, originals, inputs, result, routes, restore, execute, verify, read_result
                gc.collect(); torch.cuda.empty_cache()
                print(f"cycle={cycle} layer={layer_id} M2_gpu_ms={timings['gpu_ms']['median']:.6f}", flush=True)
            if args.layers != 78:
                files.reverify()
                publish(output / "partial.json", {**envelope, "complete_target": False,
                    "cycles": [{"cycle": cycle, "position": position, "pending": pending,
                                "layers": layer_rows, "draft": draft_row, "memory": guard()}], "memory": guard()})
                return
            tail = {}
            for name, branch, offset, count in (("m1p4", "m1", 0, 1), ("m1p5", "m1", 1, 1), ("m2", "m2", 0, 2)):
                originals = [tensor(carry[branch][role][offset*12288:(offset+count)*12288], torch.bfloat16, (count, 6144)) for role in ("hidden", "residual")]
                inputs = [torch.empty_like(data) for data in originals]
                def restore_tail():
                    for data, original_data in zip(inputs, originals): data.copy_(original_data)
                def execute_tail():
                    hidden, _ = fused_allreduce_rms_norm(*inputs, norm)
                    logits = model.model.compute_logits(hidden, 0)  # shared official global BF16 head, no second norm
                    return hidden, logits, torch.argmax(logits, dim=-1)
                restore_tail(); result = execute_tail(); torch.cuda.synchronize()
                for data, shape, dtype in zip(result, ((count, 6144), (count, text["vocab_size"]), (count,)),
                                              (torch.bfloat16, torch.bfloat16, torch.int64)):
                    s._same(tuple(data.shape), shape, "tail shape")
                    s._same(data.dtype, dtype, "tail dtype")
                    if not bool(torch.isfinite(data.float()).all().item()):
                        raise ValueError("nonfinite tail")
                wanted = tuple(s.batch._raw(data) for data in result)
                if cycle == 0 and branch == "m1":
                    s._same(wanted, tail_reference(raw[position+offset]), "M1 complete tail Oracle")
                def verify_tail(result): s._same(tuple(s.batch._raw(data) for data in result), wanted, "tail bytes")
                timings = benchmark(restore_tail, execute_tail, verify_tail)
                dest = folder / "tail" / name; dest.mkdir(parents=True)
                tail[name] = {"artifacts": {role: pinned._save_tensor(dest, role, data)
                                            for role, data in zip(("hidden", "logits", "greedy"), result)}, "timings": timings}
                if name == "m2":
                    target_hidden = wanted[0]
                    target_ids = [int(token) for token in result[2].tolist()]
            # Control contract is host-tested separately; no new sampling policy.
            control_started = time.perf_counter()
            decision = control.decide(base=position, pending=pending, draft=draft,
                target_greedy=target_ids, remaining_tokens=2*(end_cycle-cycle),
                position_capacity=128, vocab_size=text["vocab_size"], eos_ids=request["eos_ids"])
            if decision["rejected_slot"] is not None:
                for layer_id, state in states.items():
                    ref = rows[3]["layers"][layer_id]
                    for owner, role in ref["cache_roles"].items():
                        layout = ref["cache_layouts"][owner]
                        shape = layout["shape"]
                        state[role] = control.restore_slot(before_states[layer_id][role], state[role],
                            kind="indexer" if role == "indexer_cache" else "mla",
                            shape=shape, strides=s._contiguous_strides(shape), dtype="U8", position=position+1)
            queue = [(item["position"], item["input_id"],
                      target_hidden[item["hidden_row"]*12288:(item["hidden_row"]+1)*12288])
                     for item in decision["mtp_updates"]]
            control_ms = (time.perf_counter() - control_started)*1000
            cycle_row = {"cycle": cycle, "position": position, "pending": pending, "draft": draft_row,
                "layers": layer_rows, "tail": tail, "decision": decision,
                "offline_host_control_and_rollback_ms_not_native": control_ms,
                "committed_cache_sha256": {str(layer): {role: frozen.sha(data) for role, data in state.items()} for layer, state in states.items()},
                "memory": guard(), "elapsed_including_source_load_seconds": time.monotonic()-started}
            publish(folder / "receipt.json", cycle_row)
            measurements.append(cycle_row)
            position = decision["next_base"]
            pending = decision["next_pending"]
            print(f"cycle={cycle} decision={decision} complete_layers=78", flush=True)
        reset_workspace_manager()
    files.reverify()
    receipt = {**envelope, "cycles": measurements, "memory": guard()}
    if recovery is not None:
        receipt["recovered_layers"] = {"manifest_sha256": frozen.sha(recovery_bytes),
            "original_run_completed": False, "layers_imported": 78, "tail_fresh": True,
            "timings_mixed_runs": True}
    publish(output / "receipt.json", receipt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "vllm-source", "image-binding", "target-reference", "mtp-reference", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--cycles", type=int, default=1)
    parser.add_argument("--layers", type=int, default=78)
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument("--watchdog-seconds", type=int, default=7200)
    parser.add_argument("--completed-layer-manifest", type=Path)
    parser.add_argument("--completed-layer-manifest-sha256")
    parser.add_argument("--continue-from-b1", type=Path,
                        help="fixed authenticated B1 state; --cycles counts NEW feedback cycles")
    args = parser.parse_args()
    try:
        run(args)
    except (OSError, RuntimeError, ValueError, KeyError, TypeError) as error:
        print("error: " + str(error), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
