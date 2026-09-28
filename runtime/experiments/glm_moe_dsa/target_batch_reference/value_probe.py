"""OFFLINE warm complete-layer cost screening; not Mirage throughput or MTP acceptance."""
from __future__ import annotations

import argparse
import math
import os
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from target_batch_reference import norm_rope_suffix as s


def sequential_reference(reference):
    """Read the other branch from the SAME authenticated receipt, never from M2 outputs."""
    branch = reference["receipt"]["branches"]["sequential_m1"]
    s._same(branch["directory"], "sequential-m1", "sequential directory")
    root = Path(reference["root"]) / branch["directory"]
    s._same(set(branch["artifacts"]), set(s._ARTIFACT_SPECS), "sequential artifacts")
    result = {**reference, "artifacts": {}, "caches": {}}
    for role, spec in s._ARTIFACT_SPECS.items():
        result["artifacts"][role] = s._load_typed(root, branch["artifacts"][role], spec, role)
    s._same(set(branch["caches"]), set(s._CACHE_SPECS), "sequential cache owners")
    for owner, spec in s._CACHE_SPECS.items():
        row = branch["caches"][owner]
        s._same(row["layout"], spec["layout"], owner + " layout")
        result["caches"][owner] = {"layout": row["layout"]}
        for phase in ("before", "after"):
            typed = (f"cache-{spec['ordinal']}-{phase}.bin", "U8", [spec["bytes"]], [1], spec["bytes"])
            result["caches"][owner][phase] = s._load_typed(root, row[phase], typed, owner + phase)
        s._same(result["caches"][owner]["before"], reference["caches"][owner]["before"], "shared prefix")
    return result


def require_bytes(actual, expected):
    s._same(set(actual), set(expected), "verification inventory")
    for role, value in actual.items():
        s._same(value, expected[role], "verification " + role)
    return {role: {"bytes": len(value), "sha256": s.sha(value)} for role, value in actual.items()}


def summary(values):
    if not values or any(not math.isfinite(v) or v <= 0 for v in values):
        raise ValueError("timings must be finite and positive")
    ordered = sorted(values)
    return {"median": statistics.median(values), "p95": ordered[math.ceil(.95 * len(values)) - 1],
            "minimum": ordered[0], "maximum": ordered[-1], "samples": values}


def measure(restore, execute, verify, cuda, clock=time.perf_counter):
    """One sample: restoration and verification are deliberately outside both clocks."""
    start, stop = cuda.Event(enable_timing=True), cuda.Event(enable_timing=True)
    restore()
    cuda.synchronize()
    wall = clock()
    start.record()
    result = execute()
    stop.record()
    stop.synchronize()
    wall_ms = (clock() - wall) * 1000
    gpu_ms = float(start.elapsed_time(stop))
    checked = verify(result)
    return gpu_ms, wall_ms, checked


def run(args):
    if "torch" in sys.modules:
        raise ValueError("start a fresh worker before importing Torch")
    if type(args.warmups) is not int or not 2 <= args.warmups <= 20 or type(args.samples) is not int or not 5 <= args.samples <= 100:
        raise ValueError("warmups must be 2..20 and samples 5..100")
    references = {key: s.load_reference(getattr(args, "reference_" + key), digest, key)
                  for key, digest in s.REFERENCE_RECEIPT_SHA256.items()}
    s.compare_references(references["a"], references["b"])
    sequential = {key: sequential_reference(value) for key, value in references.items()}
    s.compare_references(sequential["a"], sequential["b"])
    helpers = s._helper_identity(references["a"])
    source = args.source.resolve(strict=True)
    text, _, metadata_sources = s.pinned._validate_target(source)
    old = references["a"]["receipt"]
    s._same(metadata_sources, old["target"]["metadata_sources"], "model metadata")
    output = s.pinned._safe_output_root(args.output)
    for variable, directory in (("DG_JIT_CACHE_DIR", "deepgemm"), ("TRITON_CACHE_DIR", "triton")):
        (output / directory).mkdir()
        os.environ[variable] = str(output / directory)

    import torch
    import vllm
    from vllm.config import set_current_vllm_config
    from vllm.forward_context import set_forward_context
    from vllm.models.deepseek_v32.attention import DeepseekV32Attention
    from vllm.models.deepseek_v32.nvidia.model import DeepseekV32DecoderLayer
    from vllm.v1.attention.backends.mla.flashinfer_mla_sparse_sm120 import FlashInferMLASparseSM120Impl

    torch.cuda.set_device(0)
    s._same(list(torch.cuda.get_device_capability(0)), [12, 1], "GPU")
    s._same(text["index_topk"], s.TOPK, "TopK")
    vllm_source = args.vllm_source.resolve(strict=True)
    vllm_identity = s.pinned._verify_vllm_sources(vllm_source)
    s._same(vllm_identity, old["implementation"]["vllm"], "vLLM identity")
    config = s.boundary._make_config(source, 2)
    torch.cuda.reset_peak_memory_stats()
    with (s.load._single_rank(config), set_current_vllm_config(config), torch.inference_mode(),
          s.reference_profile.worker_reference_profile(config, image_binding=args.image_binding,
              vllm_source=vllm_source, pdl_enabled=False) as profile,
          s.boundary._canonical_topk_order(),
          s.forward._loaded_layer(source, 0, config,
              torch.empty((s.MAX_POSITIONS, s.TOPK), dtype=torch.int32, device="cuda")) as loaded):
        layer = loaded.module
        if (type(layer) is not DeepseekV32DecoderLayer or type(layer.self_attn) is not DeepseekV32Attention
                or type(layer.self_attn.impl) is not FlashInferMLASparseSM120Impl
                or layer.self_attn.indexer is None or s.load._is_moe_layer(text, 0)):
            raise ValueError("official layer-0 topology differs")
        s._same(profile.identity, old["implementation"]["worker_reference_profile"], "profile")
        s._same(s.json_object(s.encoded(loaded.load_receipt)), old["load"], "loaded weights")
        caches, layouts = s._restore_caches(torch, layer, config, references["a"])
        snapshots = {name: value.clone() for name, value in caches.items()}
        topk = layer.self_attn.topk_indices_buffer
        originals = torch.cat([s.forward._read_tensor_row(source, "model.embed_tokens.weight", token)
                              .to(device="cuda", dtype=config.model_config.dtype) for token in s.TOKENS])
        inputs = torch.empty_like(originals)
        positions = torch.tensor(s.POSITIONS, dtype=torch.int64, device="cuda")
        descriptor = s.boundary.boundary_descriptor(s.boundary.PREFIX_LENGTH, s.TOPK, s.POSITIONS)
        m2_metadata = s.batch._metadata(layer, layouts, descriptor)
        m1_metadata = [s.forward._decode_metadata(layer, layouts, position) for position in s.POSITIONS]
        calls = {"m2": [(positions, inputs, *m2_metadata)],
                 "m1x2": [(positions[i:i+1], inputs[i:i+1], *m1_metadata[i]) for i in range(2)]}
        expected = {"m2": references["a"], "m1x2": sequential["a"]}

        def restore():
            for name, value in caches.items():
                value.copy_(snapshots[name])
            topk.fill_(-2)
            inputs.copy_(originals)

        def execute(name):
            results = []
            for pos, value, metadata, slots in calls[name]:
                with set_forward_context(metadata, config, num_tokens=pos.numel(), slot_mapping=slots, skip_compiled=True):
                    results.append(layer(pos, value, None))
            return results

        def verify(name, results):
            actual = {role: s.batch._raw(torch.cat([row[index] for row in results]))
                      for index, role in enumerate(("hidden", "residual"))}
            # M1's first TopK row is overwritten by step 2, exactly as in the reference.
            actual["final_topk"] = s.batch._raw(topk[0 if name == "m1x2" else 1])
            actual.update({owner: s.batch._raw(value) for owner, value in caches.items()})
            wanted = {role: expected[name]["artifacts"][role] for role in ("hidden", "residual")}
            wanted["final_topk"] = expected[name]["artifacts"]["topk"][-s.TOPK * 4:]
            wanted.update({owner: row["after"] for owner, row in expected[name]["caches"].items()})
            return require_bytes(actual, wanted)

        calibration = {}
        for name in calls:
            restore()
            rows, selected = [], []
            for pos, value, metadata, slots in calls[name]:
                rows.append(s.boundary._execute_observed(layer, config, metadata, slots, pos, value, profile))
                selected.append(topk[:pos.numel()].clone())
            joined = tuple(torch.cat([row[i] for row in rows]) if i != 3 else None for i in range(6))
            actual = s._actual_outputs(torch, joined, caches, torch.cat(selected))
            calibration[name] = s._require_reference_outputs(actual, expected[name])
        for _ in range(args.warmups):
            for name in calls:
                restore()
                torch.cuda.synchronize()
                result = execute(name)
                torch.cuda.synchronize()
                verify(name, result)

        def cache_files():
            return {str(path.relative_to(output)): (path.stat().st_size, path.stat().st_mtime_ns)
                    for directory in ("deepgemm", "triton") for path in (output / directory).rglob("*") if path.is_file()}

        compiled = cache_files()
        groups = []
        for group in range(3):
            values = {name: {"gpu_ms": [], "wall_ms": []} for name in calls}
            checks = {}
            for sample in range(args.samples):
                for name in (("m1x2", "m2") if (sample + group) % 2 == 0 else ("m2", "m1x2")):
                    gpu, wall, checks[name] = measure(restore, lambda: execute(name), lambda result: verify(name, result), torch.cuda)
                    values[name]["gpu_ms"].append(gpu)
                    values[name]["wall_ms"].append(wall)
            s._same(cache_files(), compiled, "no compilation cache changes during samples")
            groups.append({"group": group, "timings": {name: {metric: summary(data) for metric, data in row.items()}
                           for name, row in values.items()}, "every_sample_verified": True, "outputs": checks})
        from vllm.model_executor.layers import sparse_attn_indexer as indexer
        from vllm.utils.flashinfer import flashinfer_trtllm_batch_decode_with_kv_cache_mla
        site = Path(vllm.__file__).resolve().parent.parent
        providers = {"sparse_indexer": s.batch._callable_identity(indexer.sparse_attn_indexer, site, vllm_source),
                     "sparse_mla_forward": s.boundary._installed_sm120_callable(type(layer.self_attn.impl).forward_mqa, site, vllm_source),
                     "flashinfer_wrapper": s.batch._callable_identity(flashinfer_trtllm_batch_decode_with_kv_cache_mla, site, vllm_source)}
        native = s.boundary._mapped_sparse_mla()
        s._same(providers, old["implementation"]["provider_callables"], "providers")
        s._same(native, old["implementation"]["sparse_mla_native"], "native provider")
        memory = {"peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                  "peak_reserved_bytes": torch.cuda.max_memory_reserved(), "rss_bytes": s.load._rss_bytes()}
        if max(memory.values()) > s.MEMORY_CEILING:
            raise ValueError("96 GiB reference gate exceeded")
    receipt = {"schema_version": 1, "kind": "glm53-layer0-offline-batch-value", "status": "measured",
        "scope": {"offline_reference_only": True, "mirage_runtime": False, "throughput_claimed": False,
                  "mtp_acceptance_measured": False, "prefix_recomputed": False, "layer_id": 0,
                  "timed_capture_observers": False, "timed_explicit_clones_or_restore": False,
                  "python_forward_dispatch_included": True, "canonical_topk_sort_included": True,
                  "provider_internal_allocations_possible": True, "compilation_cache_unchanged_after_warmup": True},
        "target": old["target"], "fixture": old["fixture"], "warmups_per_shape": args.warmups,
        "samples_per_shape_per_group": args.samples, "references": s.REFERENCE_RECEIPT_SHA256,
        "implementation": {"runner_sha256": s.pinned._file_sha(Path(__file__)), "helpers": helpers,
            "suffix_helper_sha256": s.pinned._file_sha(Path(s.__file__)), "vllm": vllm_identity,
            "worker_profile": profile.identity, "providers": providers, "sparse_native": native},
        "calibration": calibration, "groups": groups, "memory": memory}
    with (output / "receipt.json").open("xb") as stream:
        stream.write(s.encoded(receipt))
        stream.flush()
        os.fsync(stream.fileno())
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "vllm-source", "image-binding", "reference-a", "reference-b", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--warmups", type=int, default=5)
    parser.add_argument("--samples", type=int, default=20)
    try:
        result = run(parser.parse_args())
    except (OSError, RuntimeError, ValueError, KeyError) as error:
        print("error: " + str(error), file=sys.stderr)
        return 1
    print("status=" + result["status"] + " offline_reference_only=true")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
