"""OFFLINE layer-3 FFN boundary locator; not an independent Oracle or benchmark."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from target_batch_reference import routed_value_probe as probe
from bridge_fixture import capture_hook, capture_official

s, frozen, compare, value = probe.s, probe.frozen, probe.compare, probe.value
A1_SHA = "ebc92e233ecd297fb272154587c755bfe52970a3ba80a34c17fecd52e373d8f0"
CASES = (("m1p4", 4, 1), ("m1p5", 5, 1), ("m2", 4, 2))
BOUND_MODULES = (probe, value, s, s.batch, s.forward, s.load, compare, frozen,
                 s.reference_profile, probe.prefix_extra_capture)
FFN_WIDTHS = {"ffn_input": ("BF16", 6144), "router_logits": ("F32", 256),
              "route_ids": ("I32", 8), "route_weights": ("F32", 8),
              "routed_output": ("BF16", 6144), "shared_output": ("BF16", 6144),
              "combined_output": ("BF16", 6144)}


def checked_raw(files, folder, role, descriptor, dtype, shape):
    s._same(descriptor["file"], role + ".bin", "raw role/file binding")
    s._same(descriptor["dtype"], dtype, "raw dtype " + role)
    s._same(descriptor["shape"], shape, "raw shape " + role)
    s._same(descriptor["element_strides"], s._contiguous_strides(shape), "raw strides " + role)
    return files.raw(folder, descriptor)


def load_a1(root):
    files = compare._Files()
    a1 = frozen.json_object(files.read(root / "receipt.json", 32 * 1024**2, A1_SHA))
    s._same(a1["kind"], "glm53-prefix-routed-batch-value", "A1 kind")
    s._same((a1["target"]["model_id"], a1["target"]["revision"]),
            (s.pinned.MODEL_ID, s.pinned.REVISION), "A1 Target")
    modules = {str(Path(m.__file__).resolve().relative_to(s.REPO)): m for m in BOUND_MODULES}
    s._same(set(a1["implementation"]["source_sha256"]), set(modules), "A1 complete source inventory")
    for name, module in modules.items():
        files.read(Path(module.__file__), digest=a1["implementation"]["source_sha256"][name])
    s._same(a1["layers"][3]["layer"], 3, "A1 layer")
    s._same(a1["layers"][3]["indexer_source_layer"], 2, "A1 TopK producer")
    expected_roles = {"input_hidden", "input_residual", "hidden", "residual", "topk",
                      "before_mla_cache", "mla_cache", "route_ids"}
    result = {}
    for name, _, count in CASES:
        artifacts = a1["layers"][3]["cases"][name]["artifacts"]
        s._same(set(artifacts), expected_roles, "complete A1 layer3 roles")
        result[name] = {}
        for role, descriptor in artifacts.items():
            if role in ("before_mla_cache", "mla_cache"):
                dtype, shape = "U8", [2, 64, 656]
            else:
                dtype = "I32" if role in ("topk", "route_ids") else "BF16"
                shape = [count, 2048 if role == "topk" else 8 if role == "route_ids" else 6144]
            result[name][role] = checked_raw(files, root / "layer-03" / name, role, descriptor, dtype, shape)
        for origin, dest, dtype, width in (("hidden", "input_hidden", "BF16", 6144),
                ("residual", "input_residual", "BF16", 6144), ("topk", "topk", "I32", 2048)):
            prior = a1["layers"][2]["cases"][name]["artifacts"][origin]
            data = checked_raw(files, root / "layer-02" / name, origin, prior, dtype, [count, width])
            s._same(result[name][dest], data, "actual preceding branch carry " + dest)
        probe.route_summary(result[name]["route_ids"], count)
    s._same(result["m1p4"]["before_mla_cache"], result["m2"]["before_mla_cache"], "same prefix")
    s._same(result["m1p5"]["before_mla_cache"], result["m1p4"]["mla_cache"], "actual p4 to p5 cache")
    return files, a1, result


@contextmanager
def provider_calls():
    """Observe Python dispatch only; never replace a numerical method/provider."""
    if sys.getprofile() is not None:
        raise ValueError("an existing profiler would make this observation ambiguous")
    calls = set()

    def observe(frame, event, _arg):
        if event != "call":
            return
        code = frame.f_code
        path = code.co_filename
        if ("/vllm/model_executor/" in path and any(part in path for part in
                ("/fused_moe/experts/", "/fused_moe/prepare_finalize/", "/kernels/linear/", "/quantization/"))
                and (code.co_name in {"apply", "apply_weights", "forward", "forward_native",
                     "_quantize_input", "moe_kernel_quantize_input", "_act_mul_quant", "_select_experts_impl"}
                     or "quant_fp8" in code.co_name)):
            owner = frame.f_locals.get("self")
            cls = None if owner is None else type(owner).__module__ + "." + type(owner).__qualname__
            calls.add((path, code.co_firstlineno, code.co_name, cls))
    sys.setprofile(observe)
    try:
        yield calls
    finally:
        sys.setprofile(None)


def provider_records(calls, installed_root, checkout, files):
    if not calls:
        raise ValueError("no FP8/MoE/linear Python provider calls were observed")
    records = []
    for path, line, function, cls in sorted(calls, key=str):
        relative = Path(path).resolve(strict=True).relative_to(installed_root)
        installed = files.read(Path(path))
        s._same(files.read(checkout / relative), installed, "observed provider vs pinned checkout")
        records.append({"source": str(relative), "source_sha256": frozen.sha(installed),
                        "first_line": line, "function": function, "owner_class": cls})
    return records


def run(args):
    if "torch" in sys.modules:
        raise ValueError("run in a fresh worker before importing Torch")
    files, a1, raw = load_a1(args.a1)
    source, checkout = args.source.resolve(strict=True), args.vllm_source.resolve(strict=True)
    _, _, sources = s.pinned._validate_target(source)
    s._same(sources, a1["target"]["metadata_sources"], "A1 checkpoint metadata")
    upstream = s.pinned._verify_vllm_sources(checkout)
    s._same(upstream, a1["implementation"]["upstream"], "A1 upstream")
    output = s.pinned._safe_output_root(args.output)
    for env, name in (("DG_JIT_CACHE_DIR", "deepgemm"), ("TRITON_CACHE_DIR", "triton")):
        (output / name).mkdir()
        os.environ[env] = str(output / name)
    own_sources = {}
    for module in (sys.modules[__name__], capture_hook, capture_official):
        path = Path(module.__file__).resolve()
        own_sources[str(path.relative_to(s.REPO))] = frozen.sha(files.read(path))

    import torch
    from vllm.config import set_current_vllm_config
    from vllm.forward_context import set_forward_context
    from vllm.v1.worker.workspace import init_workspace_manager, reset_workspace_manager

    torch.cuda.set_device(0)
    s._same(list(torch.cuda.get_device_capability(0)), [12, 1], "GB10")
    config = s.batch._make_config(source)
    torch.cuda.reset_peak_memory_stats()
    cases = {}

    def tensor(data, dtype, shape):
        return torch.frombuffer(bytearray(data), dtype=dtype).reshape(shape).to("cuda")

    with (s.load._single_rank(config), set_current_vllm_config(config), torch.inference_mode(),
          s.reference_profile.worker_reference_profile(config, image_binding=args.image_binding,
              vllm_source=checkout, pdl_enabled=False) as profile):
        s._same(profile.identity, a1["implementation"]["worker_profile"], "A1 numerical profile")
        frozen.validate_blas_configuration(probe.prefix_extra_capture._blas_facts(torch))
        topk = torch.empty((128, 2048), dtype=torch.int32, device="cuda")
        reset_workspace_manager()
        init_workspace_manager(torch.device("cuda"))
        with s.forward._loaded_layer(source, 3, config, topk) as loaded:
            layer = loaded.module
            s._same(s.json_object(s.encoded(loaded.load_receipt)), a1["layers"][3]["load"], "A1 official weights")
            s._same(layer.self_attn.indexer is None, True, "shared TopK layer")
            caches, layouts = s.forward._allocate_caches(layer, config, max_positions=128)
            s._same(set(caches), {layer.self_attn.layer_name}, "one MLA cache")
            cache = caches[layer.self_attn.layer_name]
            s._same(tuple(cache.shape), (2, 64, 656), "A1 native cache shape")
            s._same(cache.dtype, torch.uint8, "A1 native cache dtype")
            mlp, gate, runner = capture_official._find_runner(layer)
            for name, position, count in CASES:
                current = raw[name]
                hidden = tensor(current["input_hidden"], torch.bfloat16, (count, 6144))
                residual = tensor(current["input_residual"], torch.bfloat16, (count, 6144))
                cache.copy_(tensor(current["before_mla_cache"], torch.uint8, cache.shape))
                topk.fill_(-2)
                topk[:count].copy_(tensor(current["topk"], torch.int32, (count, 2048)))
                positions = torch.tensor(list(range(position, position + count)), dtype=torch.int64, device="cuda")
                metadata, slots = (s.forward._decode_metadata(layer, layouts, position) if count == 1 else
                                   probe.shared_metadata(layer, layouts, positions))
                with (capture_hook.BridgeCaptureHook(mlp=mlp, gate=gate, runner=runner) as hook,
                      profile.observe_norms() as norms, provider_calls() as calls,
                      set_forward_context(metadata, config, num_tokens=count, slot_mapping=slots, skip_compiled=True)):
                    result = layer(positions, hidden, residual)
                    torch.cuda.synchronize()
                captures = hook.finish()
                s._same(set(captures), set(FFN_WIDTHS), "complete FFN boundaries")
                actual = {"hidden": s.batch._raw(result[0]), "residual": s.batch._raw(result[1]),
                          "topk": s.batch._raw(topk[:count]), "mla_cache": s.batch._raw(cache),
                          "route_ids": s.batch._raw(captures["route_ids"])}
                verified = value.require_bytes(actual, {role: current[role] for role in actual})
                s._same(s.batch._raw(captures["combined_output"]), actual["hidden"], "MLP/layer output boundary")
                s._same(list(norms), a1["layers"][3]["cases"][name]["norm_dispatch"], "A1 norm dispatch")
                folder = output / name
                folder.mkdir()
                artifacts = {}
                for role, item in captures.items():
                    dtype, width = FFN_WIDTHS[role]
                    s._same(item.dtype, {"BF16": torch.bfloat16, "F32": torch.float32, "I32": torch.int32}[dtype], "FFN dtype " + role)
                    s._same(tuple(item.shape), (count, width), "FFN shape " + role)
                    if not bool(torch.isfinite(item).all().item()):
                        raise ValueError("nonfinite FFN capture: " + role)
                    artifacts[role] = frozen.save_raw(folder, role, s.batch._raw(item), dtype,
                                                      [count, width], [width, 1])
                cases[name] = {"artifacts": artifacts, "A1_outputs_byte_exact": verified,
                    "norm_dispatch": list(norms), "python_provider_calls": provider_records(calls,
                        Path(upstream["installed_root"]), checkout, files)}
                print(name + " A1 outputs exact; FFN boundaries saved", flush=True)
            memory = {"peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                      "peak_reserved_bytes": torch.cuda.max_memory_reserved(), "rss_bytes": s.load._rss_bytes()}
            if max(memory.values()) > s.MEMORY_CEILING:
                raise ValueError("96 GiB reference counter gate exceeded")
            frozen.validate_blas_configuration(probe.prefix_extra_capture._blas_facts(torch))
        reset_workspace_manager()
    files.reverify()
    receipt = {"schema_version": 1, "kind": "glm53-layer3-ffn-difference-locator", "status": "A1-reproduced",
        "scope": {"offline_diagnostic_only": True, "layer": 3, "forwards_per_shape": 1,
            "timing_or_performance_claimed": False, "independent_numeric_oracle": False,
            "M1_M2_bit_exact_required": False, "CUDA_kernel_trace": False,
            "provider_observation": "Python dispatch only; no numerical methods replaced",
            "provider_git_blob_verified": False,
            "routed_output_boundary": "after Expert reduction, before shared addition"},
        "A1_receipt_sha256": A1_SHA, "target": a1["target"], "A1_implementation": a1["implementation"],
        "locator_source_sha256": own_sources, "cases": cases, "memory": memory}
    with (output / "receipt.json").open("xb") as stream:
        stream.write(frozen.encoded(receipt)); stream.flush(); os.fsync(stream.fileno())
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "vllm-source", "image-binding", "a1", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    try:
        run(parser.parse_args())
    except (OSError, RuntimeError, ValueError, KeyError, TypeError) as error:
        print("error: " + str(error), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
