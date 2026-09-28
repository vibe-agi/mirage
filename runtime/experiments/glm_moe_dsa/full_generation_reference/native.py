"""Actual pinned upstream calls for the private OFFLINE generation driver.

Only one decoder's parameters remain loaded. Native per-layer KV allocations
survive module unloading. No CUDA math is copied into this coordinator.
"""
from __future__ import annotations

import gc
import inspect
import json
import os
import sys
import time
from contextlib import ExitStack, closing
from dataclasses import asdict
from pathlib import Path

from .capture import (BLAS_ENVIRONMENT, BLAS_REFERENCE, BufferedPreadReader, encoded, generate,
                      json_object, load_input, read_regular, reattach_caches, require, save_raw,
                      sha, validate_blas_configuration)
from .resume import publish_boundary, resume_history

GRAPH_SHA = "9e44e039587301fcb4f07961b4eb39e586e09d486be4a066aa5b5c560c1c7404"
PROFILE_SHA = "c5aac5895b146506c72240ea8a467a283fdd7be98a062806ecd370ff5a82a9d1"
TOKENIZER_SHA = "19e773648cb4e65de8660ea6365e10acca112d42a854923df93db4a6f333a82d"
CEILING = 96 * 1024**3


def run(args):
    require("torch" not in sys.modules, "run this diagnostic in a fresh process before importing Torch")
    import full_model_reference as full
    import layer_forward_probe as forward
    import layer_load_probe as load
    import prefix_extra_capture as old
    import reference_profile
    import sequence_reference as sequence
    import sparse_mla_probe as pinned
    import verify_resident_operand_oracle as operands
    import kw_probe as kw
    from bridge_fixture import capture_official as official
    from lm_head_probe import probe as head_probe
    from nonzero_intermediates.capture import source_files

    output = args.output.absolute()
    require(".." not in output.parts and not any(p.is_symlink() for p in (output, *output.parents)),
            "output symlink/traversal rejected")
    require(type(args.watchdog_seconds) is int and args.watchdog_seconds > 0, "finite positive watchdog required")
    require((args.resume_from is None) == (args.resume_progress_sha256 is None),
            "resume directory and explicit progress SHA must be supplied together")
    args.model_root = args.source.resolve(strict=True)
    request = load_input(args.input_json, args.input_sha256)
    graph_raw = read_regular(args.graph)
    require(sha(graph_raw) == GRAPH_SHA, "official full graph SHA differs")
    graph = json_object(graph_raw)
    require((graph["target"]["model_id"], graph["target"]["revision"]) ==
            (official.MODEL_ID, official.MODEL_REVISION), "official Target identity differs")
    require([row["layer_id"] for row in graph["layers"]] == list(range(78)) and
            sum(row["router"] for row in graph["layers"]) == 75, "complete 78-layer/75-Router graph required")
    require(sha(read_regular(args.image_binding)) == official.REFERENCE_BINDING_SHA256,
            "reference image binding differs")
    started = time.monotonic()

    # The actual upstream loader reopens HF paths. Main must own an immutable
    # snapshot: retain the resolved blob FDs and recheck each symlink target, but
    # do not claim this protects native path opens from hostile concurrent rename.
    with ExitStack() as source_fds:
        bound, source_records, layer_bytes = [], {}, [0] * 78

        def bind_source(name, *, header=False):
            require(Path(name).name == name, "unsafe official shard name")
            logical = args.model_root / name
            resolved = logical.resolve(strict=True)  # HF snapshot -> blob is allowed only here.
            reader = source_fds.enter_context(closing(BufferedPreadReader(resolved)))
            size = reader.identity.size
            if header:
                require(size >= 8, "truncated source header")
                length = int.from_bytes(reader.read_exact(0, 8, name), "little")
                require(0 < length <= 64 * 1024**2 and 8 + length <= size, "invalid source header extent")
                raw = reader.read_exact(8, length, name)
            else:
                require(0 < size <= 64 * 1024**2, "source metadata exceeds budget")
                raw = reader.read_exact(0, size, name)
            reader.verify_unchanged()
            source_records[name] = {"logical_path": str(logical), "resolved_blob": str(resolved),
                                    "identity": asdict(reader.identity), "sha256": sha(raw),
                                    "hash_scope": "safetensors-header-only" if header else "entire-file"}
            bound.append((logical, resolved, reader))
            return raw, size

        config_raw, _ = bind_source("config.json")
        index_raw, _ = bind_source("model.safetensors.index.json")
        tokenizer_raw, _ = bind_source("tokenizer.json")
        require((sha(config_raw), sha(index_raw), sha(tokenizer_raw)) ==
                (official.CONFIG_SHA256, official.INDEX_SHA256, TOKENIZER_SHA), "official source metadata differs")
        text = load._validate_target(json_object(config_raw), 77)
        require(text["num_hidden_layers"] == 78 and text["vocab_size"] == 154880, "official full topology differs")
        weight_map = json_object(index_raw)["weight_map"]
        require(type(weight_map) is dict and bool(weight_map) and all(
            type(k) is str and type(v) is str for k, v in weight_map.items()), "invalid official weight_map")
        for shard in sorted(set(weight_map.values())):
            raw, size = bind_source(shard, header=True)
            header = json_object(raw)
            for name, owner in weight_map.items():
                if owner != shard:
                    continue
                item = header[name]
                extent = item["data_offsets"]
                require(type(extent) is list and len(extent) == 2 and all(type(x) is int for x in extent) and
                        0 <= extent[0] < extent[1] <= size - 8 - len(raw), "source tensor extent differs")
                if name.startswith("model.layers."):
                    layer_id = int(name.split(".")[2])
                    if layer_id < 78:
                        layer_bytes[layer_id] += extent[1] - extent[0]
        require(all(value > 0 for value in layer_bytes), "missing official layer tensors")

        def verify_sources():
            for logical, resolved, reader in bound:
                require(logical.resolve(strict=True) == resolved, "official HF blob link changed")
                reader.verify_unchanged()
            require(sha(read_regular(args.input_json)) == args.input_sha256 and
                    sha(read_regular(args.graph)) == GRAPH_SHA and
                    sha(read_regular(args.image_binding)) == official.REFERENCE_BINDING_SHA256,
                    "control metadata changed during capture")

        output.mkdir()  # A new exclusive experiment; never overwrite prior evidence.
        args.output = output
        (output / "positions").mkdir()
        identity = {"model_id": official.MODEL_ID, "revision": official.MODEL_REVISION,
                    "graph_sha256": GRAPH_SHA, "input_sha256": args.input_sha256,
                    "image_binding_sha256": official.REFERENCE_BINDING_SHA256, "request": request,
                    "sources": source_records, "layer_source_bytes": layer_bytes,
                    "source_path_scope": "Main-owned immutable HF snapshot; native helpers reopen paths"}
        full._atomic_json(output / "identity.json", identity)
        try:
            old._compiler_environment({})
            old.aot.require_git_revision(args.vllm_source, official.VLLM_REVISION, "vLLM")
            old.aot.require_git_revision(args.deepgemm_source, pinned.common._DEEPGEMM_REVISION, "DeepGEMM")
            upstream_sources = source_files(pinned, args)
            compiler_sources = old._pinned_compiler_sources(args)
            compile_sources = output / "compile-sources"
            compile_sources.mkdir()
            wrappers = old.install_compiler_wrappers(output / "compiler-wrappers",
                cc=Path(old._COMPILERS["cc"][0]), cc_sha256=old._COMPILERS["cc"][1],
                cuda_utils_sha256=old._COMPILER_SOURCE_PINS["triton/backends/nvidia/driver.c"],
                nvcc=Path(old._COMPILERS["nvcc"][0]), nvcc_sha256=old._COMPILERS["nvcc"][1],
                compile_sources=compile_sources)
            os.environ.update(wrappers["environment"])
            for name, relative in (("DG_JIT_CACHE_DIR", "deepgemm-cache"), ("TRITON_CACHE_DIR", "triton-cache")):
                (output / relative).mkdir()
                os.environ[name] = str(output / relative)
            for name in ("CUBLASLT_LOG_LEVEL", "CUBLASLT_LOG_MASK", "CUBLASLT_LOG_FILE"):
                require(name not in os.environ, "detailed Lt logging changes the frozen observation profile")
            require(all(name not in os.environ for name in BLAS_ENVIRONMENT),
                    "BLAS environment differs from original captures")
            os.environ.update(kw._vendor_environment(output))
            sources = old._local_sources()

            import torch
            import vllm
            from vllm.config import set_current_vllm_config
            from vllm.forward_context import set_forward_context
            from vllm.model_executor.layers import logits_processor, utils
            from vllm.model_executor.layers import vocab_parallel_embedding as embedding
            from vllm.model_executor.layers.layernorm import RMSNorm
            from vllm.model_executor.model_loader.utils import process_weights_after_loading
            from vllm.model_executor.model_loader.weight_utils import default_weight_loader
            from vllm.models.common.ops.fused_allreduce_rms_norm import fused_allreduce_rms_norm
            from vllm.utils.torch_utils import set_default_torch_dtype
            from vllm.v1.worker.workspace import init_workspace_manager, reset_workspace_manager

            torch.cuda.set_device(0)
            device = torch.cuda.get_device_properties(0)
            require([device.major, device.minor, device.multi_processor_count] == [12, 1, 48], "actual GB10 required")
            site = Path(vllm.__file__).resolve().parent.parent
            binding = official.verify_reference_installation(args.image_binding, site_root=site)
            upstream_sources = source_files(pinned, args, site, binding)
            for relative, digest in {**head_probe._NORM_SOURCES, **head_probe._HEAD_SOURCES}.items():
                require(sha(read_regular(site / relative)) == digest and
                        sha(read_regular(args.vllm_source / relative)) == digest, "actual tail source differs")
            finalizer = operands._finalizer_source(args.vllm_source, site, process_weights_after_loading)
            config = forward._make_vllm_config(args.model_root, 128, 64)
            retained, layouts, addresses, previous_cache_hashes, position_rows = {}, {}, {}, {}, []
            types = {torch.bfloat16: "BF16", torch.float32: "F32", torch.int32: "I32",
                     torch.int64: "I64", torch.uint8: "U8"}
            memory_stages = []

            def guard(label, pending=0):
                require(time.monotonic() - started < args.watchdog_seconds, "cooperative reference deadline exceeded")
                status = dict(line.split(":", 1) for line in Path("/proc/self/status").read_text().splitlines() if ":" in line)
                meminfo = dict(line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines() if ":" in line)
                counters = {"allocated_bytes": torch.cuda.memory_allocated(), "reserved_bytes": torch.cuda.memory_reserved(),
                    "peak_allocated_bytes": torch.cuda.max_memory_allocated(), "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
                    "rss_bytes": int(status["VmRSS"].split()[0]) * 1024,
                    "rss_peak_bytes": int(status["VmHWM"].split()[0]) * 1024,
                    "system_available_bytes": int(meminfo["MemAvailable"].split()[0]) * 1024}
                sequence.validate_memory_stage(counters, CEILING, pending_bytes=pending)
                disk = os.statvfs(output)
                require(disk.f_bavail * disk.f_frsize >= 16 * 1024**3, "less than 16 GiB free diagnostic disk headroom")
                require(disk.f_blocks > 0 and disk.f_bavail * 100 >= disk.f_blocks * 15,
                        "less than 15 percent free diagnostic disk headroom")
                memory_stages.append({"stage": label, "pending_bytes": pending, **counters})

            def raw(value):
                return value.detach().contiguous().reshape(-1).view(torch.uint8).cpu().numpy().tobytes()

            def save(directory, role, value):
                require(value.dtype in types and value.device.type == "cuda" and value.device.index == 0,
                        "capture must be an actual supported CUDA tensor")
                require(bool(torch.isfinite(value.float()).all().item()), "nonfinite capture: " + role)
                value = value.detach().contiguous()
                return save_raw(directory, role, raw(value), types[value.dtype], list(value.shape), list(value.stride()))

            def callable_source(function):
                function = getattr(function, "__func__", function)
                path = Path(inspect.getsourcefile(function) or "").resolve(strict=True)
                relative = path.relative_to(site)
                require(sha(read_regular(path)) == sha(read_regular(args.vllm_source / relative)), "actual callable source differs")
                return {"module": function.__module__, "qualname": function.__qualname__, "source": str(relative),
                        "source_sha256": sha(read_regular(path)), "function_sha256": sha(inspect.getsource(function).encode())}

            with (load._single_rank(config), set_current_vllm_config(config),
                  reference_profile.worker_reference_profile(config, image_binding=args.image_binding,
                      vllm_source=args.vllm_source, pdl_enabled=False) as profile):
                require(sha(old.aot.canonical_json(profile.identity)) == PROFILE_SHA, "frozen Worker profile differs")
                profile_identity = profile.identity
                initial_blas = old._blas_facts(torch)
                validate_blas_configuration(initial_blas)
                expected_resume = {"identity": identity, "worker_reference_profile": profile_identity,
                    "source_sha256": sources, "layers": graph["layers"],
                    **{name: text[name] for name in ("hidden_size", "vocab_size", "index_topk",
                                                   "num_experts_per_tok", "n_routed_experts")}}
                initial, origins, restore_payloads, restore_layers = None, [], {}, {}
                if args.resume_from is not None:
                    guard("before-history-restore")
                    restored = resume_history(args.resume_from, args.resume_progress_sha256,
                                              output, expected=expected_resume)
                    initial = json_object(restored.generation_json)
                    position_rows = json.loads(restored.positions_json)
                    origins = json.loads(restored.origins_json)
                    restore_layers = {row["layer_id"]: row for row in position_rows[-1]["layers"]}
                    restore_payloads = {(layer_id, name): data for layer_id, name, data in restored.cache_payloads}
                    previous_cache_hashes = {layer_id: {name: row["artifacts"][role]["sha256"]
                        for name, role in row["cache_roles"].items()} for layer_id, row in restore_layers.items()}
                    del restored
                    guard("after-history-restore")
                topk = torch.empty((128, text["index_topk"]), dtype=torch.int32, device="cuda:0")
                topk.fill_(-2)
                guard("before-tail-load", 8 * 1024**3)
                # Same native tail constructor/load/finalizer/processor order as
                # _finish_logits. Only lifetime and raw observation are added.
                with set_default_torch_dtype(config.model_config.dtype), torch.device("cuda:0"):
                    norm = RMSNorm(text["hidden_size"], eps=text["rms_norm_eps"])
                    head = embedding.ParallelLMHead(text["vocab_size"], text["hidden_size"],
                                                    quant_config=config.quant_config, prefix="lm_head")
                require(type(head.quant_method) is embedding.UnquantizedEmbeddingMethod, "native BF16 head provider differs")
                tail_weights = {}
                for name, parameter, expected in (
                    ("model.norm.weight", norm.weight, "4ecafb80e014a27ed61983b299f6c6344cb6a67d55c3b12259ddefade6235c6a"),
                    ("lm_head.weight", head.weight, old._HEAD_WEIGHT_SHA256)):
                    source = full._read_source_tensor(args.model_root, name)
                    source_raw = raw(source)
                    require(sha(source_raw) == expected, "official tail weight differs")
                    getattr(parameter, "weight_loader", default_weight_loader)(parameter, source)
                    require(raw(parameter) == source_raw, "native tail load changed official bytes")
                    tail_weights[name] = {"sha256": expected, "bytes": len(source_raw)}
                    del source, source_raw
                gc.collect()
                process_weights_after_loading(head, config.model_config, torch.device("cuda:0"))
                require(sha(raw(head.weight)) == old._HEAD_WEIGHT_SHA256, "finalized head weight differs")
                processor = logits_processor.LogitsProcessor(text["vocab_size"])
                require(encoded({name: getattr(processor, name) for name in
                    ("scale", "soft_cap", "vocab_size", "org_vocab_size", "logits_as_input")}) == encoded({
                    "scale": 1.0, "soft_cap": None, "vocab_size": 154880, "org_vocab_size": 154880,
                    "logits_as_input": False}) and processor.head_dtype == torch.bfloat16, "original logits policy differs")
                callables = {"final_norm": callable_source(fused_allreduce_rms_norm),
                    "head_constructor": callable_source(embedding.ParallelLMHead.__init__),
                    "head_apply": callable_source(head.quant_method.apply),
                    "processor": callable_source(processor.forward), "apply_head": callable_source(processor._apply_head)}
                reset_workspace_manager()
                init_workspace_manager(torch.device("cuda:0"))
                try:
                    def native_forward(position, token, phase):
                        directory = output / "positions" / f"position-{position:03d}"
                        directory.mkdir()
                        hidden = forward._read_tensor_row(args.model_root, "model.embed_tokens.weight", token).to(
                            device="cuda:0", dtype=config.model_config.dtype)
                        residual, producer, layer_rows = None, None, []
                        current_position = torch.tensor([position], dtype=torch.int64, device="cuda:0")
                        for graph_layer in graph["layers"]:
                            layer_id = graph_layer["layer_id"]
                            torch.cuda.reset_peak_memory_stats()
                            guard(f"p{position}.l{layer_id}.before-load", 6 * layer_bytes[layer_id])
                            with forward._loaded_layer(args.model_root, layer_id, config, topk) as loaded:
                                layer = loaded.module
                                has_indexer = layer.self_attn.indexer is not None
                                require(has_indexer == (graph_layer["indexer"] == "full") and
                                        load._is_moe_layer(text, layer_id) == graph_layer["router"], "actual native layer differs from graph")
                                if layer_id not in retained:
                                    require(position == 0 or (initial is not None and position == initial["next_position"]),
                                            "historical native KV is missing")
                                    retained[layer_id], layouts[layer_id] = forward._allocate_caches(layer, config, max_positions=128)
                                    if initial is not None:
                                        saved = restore_layers[layer_id]
                                        require(encoded(layouts[layer_id]) == encoded(saved["cache_layouts"]),
                                                "actual backend restored cache layout differs")
                                        for name, value in retained[layer_id].items():
                                            item = saved["artifacts"][saved["cache_roles"][name]]
                                            data = restore_payloads.pop((layer_id, name))
                                            require(list(value.shape) == item["shape"] and list(value.stride()) == item["element_strides"] and
                                                    types[value.dtype] == item["dtype"] and value.is_contiguous() and
                                                    value.numel() * value.element_size() == item["bytes"] == len(data),
                                                    "actual native restore storage descriptor differs")
                                            host = torch.frombuffer(bytearray(data), dtype=value.dtype).reshape(value.shape)
                                            with torch.inference_mode():
                                                value.copy_(host, non_blocking=False)
                                            torch.cuda.synchronize(0)
                                            require(sha(raw(value)) == item["sha256"], "actual restored native KV bytes differ")
                                            del data, host
                                        reattach_caches(layer, config, retained[layer_id], layouts[layer_id])
                                    addresses[layer_id] = {name: value.data_ptr() for name, value in retained[layer_id].items()}
                                else:
                                    reattach_caches(layer, config, retained[layer_id], layouts[layer_id])
                                caches, layout = retained[layer_id], layouts[layer_id]
                                before_cache = {name: sha(raw(value)) for name, value in caches.items()}
                                if position:
                                    require(before_cache == previous_cache_hashes[layer_id], "native history changed between tokens")
                                else:
                                    require(all(not any(raw(value)) for value in caches.values()), "initial native KV was not zero")
                                metadata, slots = forward._decode_metadata(layer, layout, position)
                                before_topk = None
                                if has_indexer:
                                    topk.fill_(-2)
                                else:
                                    require(producer is not None, "shared indexer has no same-token producer")
                                    before_topk = topk[0].tolist()
                                    sequence._validate_causal_topk(before_topk, position, text["index_topk"])
                                require(layer.self_attn.topk_indices_buffer.data_ptr() == topk.data_ptr(), "native TopK buffer ownership differs")
                                layer_dir = directory / f"layer-{layer_id:03d}"
                                layer_dir.mkdir()
                                artifacts = {"input_hidden": save(layer_dir, "input_hidden", hidden)}
                                residual_none = residual is None
                                if residual is not None:
                                    artifacts["input_residual"] = save(layer_dir, "input_residual", residual)
                                history = {name: value[: (position // layout[name]["storage_block_size"]) *
                                                        layout[name]["physical_blocks_per_logical_page"]].clone()
                                           for name, value in caches.items()}
                                with (full._capture_route(layer, graph_layer["router"]) as routes,
                                      profile.observe_norms() as norm_calls, torch.inference_mode(),
                                      set_forward_context(metadata, config, num_tokens=1, slot_mapping=slots, skip_compiled=True)):
                                    hidden, residual = layer(current_position, hidden, residual)
                                    torch.cuda.synchronize(0)
                                require(tuple(hidden.shape) == tuple(residual.shape) == (1, text["hidden_size"]) and
                                        hidden.dtype == residual.dtype == torch.bfloat16, "native carry shape/dtype differs")
                                sequence.validate_indexer_transition(before_topk, topk[0].tolist(), position, text["index_topk"])
                                if has_indexer:
                                    producer = layer_id
                                artifacts.update({"hidden": save(layer_dir, "hidden", hidden),
                                    "residual": save(layer_dir, "residual", residual), "topk": save(layer_dir, "topk", topk[0])})
                                cache_roles = {}
                                for name, value in caches.items():
                                    require(value.data_ptr() == addresses[layer_id][name] and
                                            torch.equal(value[:history[name].shape[0]], history[name]), "native cache pointer/completed tile changed")
                                    role = "mla_cache" if name == layer.self_attn.layer_name else "indexer_cache"
                                    require(role not in artifacts, "duplicate native cache role")
                                    artifacts[role] = save(layer_dir, role, value)
                                    cache_roles[name] = role
                                previous_cache_hashes[layer_id] = {name: artifacts[role]["sha256"] for name, role in cache_roles.items()}
                                if graph_layer["router"]:
                                    require(len(routes) == 1 and tuple(routes[0].shape) == (1, text["num_experts_per_tok"]) and
                                            routes[0].dtype == torch.int32 and torch.unique(routes[0]).numel() == text["num_experts_per_tok"] and
                                            bool(((routes[0] >= 0) & (routes[0] < text["n_routed_experts"])).all().item()),
                                            "actual Router IDs are missing/invalid")
                                    artifacts["route_ids"] = save(layer_dir, "route_ids", routes[0])
                                else:
                                    require(not routes, "dense layer emitted Router IDs")
                                layer_rows.append({"layer_id": layer_id, "input_residual_is_none": residual_none,
                                    "indexer_source_layer": producer, "cache_layouts": layout, "cache_roles": cache_roles,
                                    "prior_cache_sha256": before_cache, "cache_pointers": addresses[layer_id],
                                    "topk_pointer": topk.data_ptr(), "load": loaded.load_receipt,
                                    "norm_dispatch": norm_calls, "artifacts": artifacts})
                                guard(f"p{position}.l{layer_id}.after-forward")
                            # Do not keep the loaded weight owner in a local variable.
                            del loaded, layer, history, routes
                            gc.collect()
                            torch.cuda.empty_cache()
                        # Preserve captured layer77 state across fused in-place tail Norm.
                        with profile.observe_norms() as tail_norms, torch.inference_mode():
                            normalized, added = fused_allreduce_rms_norm(hidden.clone(), residual.clone(), norm)
                        tail_dir = directory / "tail"
                        tail_dir.mkdir()
                        tail = {"final_norm": save(tail_dir, "final_norm", normalized),
                                "final_residual": save(tail_dir, "final_residual", added)}
                        head_raw = None

                        def head_call(function, x, w, bias):
                            nonlocal head_raw
                            require(sha(raw(x)) == tail["final_norm"]["sha256"], "actual head input differs")
                            result = function(x, w, bias)
                            torch.cuda.synchronize(0)
                            head_raw = raw(result)
                            require(sha(raw(x)) == tail["final_norm"]["sha256"], "head mutated its input")
                            return result

                        with head_probe.observe_head(torch, embedding, utils, normalized, head.weight, head_call) as head_calls:
                            with torch.inference_mode():
                                logits = processor(head, normalized)
                                torch.cuda.synchronize(0)
                        require(tuple(logits.shape) == (1, text["vocab_size"]) and logits.dtype == torch.bfloat16,
                                "actual native BF16 logits differ")
                        require(head_raw == raw(logits), "processor/head raw mismatch")
                        greedy = torch.argmax(logits[0]).reshape(1)
                        tail.update(all_logits=save(tail_dir, "all_logits", logits), greedy=save(tail_dir, "greedy", greedy))
                        require(encoded(old._blas_facts(torch)) == encoded(initial_blas), "BLAS policy changed")
                        position_rows.append({"position": position, "input_token": token, "phase": phase,
                            "layers": layer_rows, "tail": tail, "tail_norm_dispatch": tail_norms, "head_calls": head_calls,
                            "blas_configuration": initial_blas, "greedy": int(greedy.item())})
                        guard(f"p{position}.tail-complete")
                        return int(greedy.item())

                    def completed(progress):
                        verify_sources()
                        require(old._local_sources() == sources, "offline helper sources changed at token boundary")
                        row = position_rows[-1]
                        publish_boundary(output, expected_resume, progress, position_rows, origins=origins)
                        print(f"full_generation_reference_position={row['position']} token={row['input_token']} greedy={row['greedy']}", flush=True)

                    progress = generate(request, native_forward, vocab_size=text["vocab_size"], completed=completed, initial=initial)
                    require(not restore_payloads, "not all historical KV storage was restored")
                    torch.cuda.synchronize(0)
                    libraries = pinned._loaded_libraries(site, binding)
                    for name, parameter in (("model.norm.weight", norm.weight), ("lm_head.weight", head.weight)):
                        require(sha(raw(parameter)) == tail_weights[name]["sha256"], "tail weight changed during sequence")
                finally:
                    torch.cuda.synchronize(0)
                    reset_workspace_manager()
                    retained.clear()
                    gc.collect()
                    torch.cuda.empty_cache()
            verify_sources()
            require(old._local_sources() == sources, "offline helper sources changed")
            require(source_files(pinned, args, site, binding) == upstream_sources, "upstream sources changed")
            compiler_artifacts = {}
            for folder in ("deepgemm-cache", "triton-cache", "compiler-wrappers", "compile-sources"):
                for path in sorted((output / folder).rglob("*")):
                    if path.is_file():
                        data = read_regular(path)
                        compiler_artifacts[str(path.relative_to(output))] = {"bytes": len(data), "sha256": sha(data)}
            compiler_review = old.verify_compiler_wrappers(output / "compiler-wrappers", wrappers["configuration"], compiler_artifacts)
            licenses = {}
            for name, (argument, relative, digest) in pinned._LICENSES.items():
                data = read_regular(getattr(args, argument) / relative)
                require(sha(data) == digest, "upstream license differs")
                with (output / name).open("xb") as stream:
                    stream.write(data)
                    stream.flush()
                    os.fsync(stream.fileno())
                licenses[name] = {"bytes": len(data), "sha256": digest}
            require(bool(read_regular(output / "cublas.log")), "actual public cuBLAS log is absent")
            receipt = {"schema_version": 1, "kind": "glm-moe-dsa-full-generation-reference",
                "status": "diagnostic-unqualified", "capture_completed": True, "numerical_accepted": False,
                "mirage_native_qualified": False, "complete_C4": False, "full_memory_proof": False,
                "fresh_pair_verified": False, "resume_supported": False, "resume_implemented": True,
                "history_origins": origins, "identity": identity,
                "generation": progress, "positions": position_rows, "worker_reference_profile": profile_identity,
                "upstream_sources": upstream_sources, "local_sources": sources, "finalizer": finalizer,
                "tail_callables": callables, "tail_weights": tail_weights, "mapped_libraries": libraries,
                "blas_reference": BLAS_REFERENCE,
                "compiler_sources": compiler_sources, "compiler_artifacts": compiler_artifacts,
                "compiler_wrapper_configuration": wrappers["configuration"], "compiler_review": compiler_review,
                "licenses": licenses, "memory_counter_stages": memory_stages,
                "watchdog": {"seconds": args.watchdog_seconds, "scope": "cooperative between operations; Main hard process watchdog required"},
                "elapsed_seconds": round(time.monotonic() - started, 6), "pid": os.getpid()}
            # Profile/distributed teardown and all retained source checks have
            # succeeded. This last marker is still explicitly NOT acceptance.
            source_fds.close()
            full._atomic_json(output / "receipt.json", receipt)
            return receipt
        except BaseException as error:
            full._atomic_json(output / "failure.json", {"capture_completed": False, "numerical_accepted": False,
                "error_type": type(error).__name__, "error": str(error), "pid": os.getpid(),
                "elapsed_seconds": round(time.monotonic() - started, 6)})
            raise
