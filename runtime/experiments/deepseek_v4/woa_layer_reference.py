"""Offline bounded-layer intervention: serving WO-A and optional TP2 WO-B.

This deliberately is NOT a whole-layer vLLM Oracle. It isolates WO integration
before changing the numerical contract of HC or Q-head normalization.
The existing TP2 FFN reference consumes this boundary to complete the layer.
"""
from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace

from freeze_woa import aot, regular, validate_reference, REFERENCE_SHA


def run(model: Path, layer: Path, woa: Path, output: Path,
        package: Path, package_sha: str, wob: Path | None = None) -> None:
    import torch
    from safetensors import safe_open
    from vllm_hc_numeric_probe import raw

    ref = validate_reference(woa)
    wob_ref = None
    providers = dict(ref["upstream"])
    if wob is not None:
        from freeze_wob import validate_reference as validate_wob, REFERENCE_SHA as WOB_SHA
        wob_ref = validate_wob(wob)
        if (wob_ref["woa_reference_sha256"] != REFERENCE_SHA or
                wob_ref["layer_reference_sha256"] != ref["reference_receipt_sha256"]):
            raise ValueError("WO-B does not consume the frozen WO-A boundary")
        for name, digest in wob_ref["upstream"].items():
            if name in providers and providers[name] != digest:
                raise ValueError("WO provider bindings disagree")
            providers[name] = digest
    for name, digest in providers.items():
        module = importlib.import_module(name)
        if aot.file_sha256(Path(module.__file__)) != digest:
            raise ValueError("installed WO provider differs: " + name)
    layer_raw = regular(layer / "receipt.json", 1024 * 1024)
    meta = json.loads(layer_raw)
    if meta["kind"] == "deepseek-v4-official-layer0-full-tp1-reference":
        # Original frozen p0/p1 receipts predate explicit single-layer fields.
        meta = {"layer_id": 0, "layer_ids": [0], "compress_ratio": 0, **meta}
    layer_id, position = meta["layer_id"], meta["position"]
    if (type(layer_id) is not int or type(position) is not int or
            meta["layer_ids"] != [layer_id] or not 0 <= layer_id < 43 or
            not 0 <= position < 128 or meta["compress_ratio"] not in (0, 4, 128)):
        raise ValueError("expected a bounded single-layer reference")
    from mirage.model_package import verify_model_package, _parse_resident_index
    if aot.sha256(regular(package / "model.index.json", 1024 * 1024)) != package_sha:
        raise ValueError("published Package root differs")
    verified = verify_model_package(package)
    if verified.model_index_sha256 != package_sha:
        raise ValueError("verified Package root differs")
    resident_json = regular(package / "resident/index.json", 1024 * 1024)
    if aot.sha256(resident_json) != verified.resident_index_sha256:
        raise ValueError("published Resident index changed")
    _, resident = _parse_resident_index(json.loads(resident_json))
    pack = regular(package / "resident" / resident["root"]["pack_relative_path"], 256 * 1024 * 1024)
    if (len(pack) != resident["pack_bytes"] or
            aot.sha256(pack) != resident["root"]["pack_sha256"]):
        raise ValueError("published Resident pack changed after verification")
    package_views = []
    def verify_operand(suffix, expected):
        view_id = f"resident.layers.{layer_id}.attn." + suffix
        view = resident["views"][view_id]
        payload = pack[view["offset"]:view["offset"] + view["length"]]
        if payload != expected or aot.sha256(payload) != view["sha256"]:
            raise ValueError("published operand differs from native reference: " + view_id)
        package_views.append({"view_id": view_id, "bytes": len(payload),
                              "sha256": aot.sha256(payload), "byte_exact": True})
    if output.exists() or output.is_symlink() or not output.parent.is_dir():
        raise ValueError("output must be new under an existing directory")
    if any(p.is_symlink() for p in (output.parent, *output.parent.parents)):
        raise ValueError("output parent contains a symlink")
    for name, key in (("config.json", "config_sha256"),
                      ("model.safetensors.index.json", "index_sha256")):
        if aot.file_sha256(model / name) != meta[key]:
            raise ValueError("checkpoint identity differs")
    source = regular(model / "inference/kernel.py", 128 * 1024)
    if (aot.sha256(source) != "59b325083d7103975cba025bd0d60ea343bb82d8fff53088afb7c04bd380c0c2" or
            aot.file_sha256(model / "inference/model.py") !=
            "c0c19e6c9fa439bac7fbb1c5bc1868232dfd5aa2f439a548d0e33dcc2a9edd3f"):
        raise ValueError("official reference source differs")
    if (meta["reference_kernel_sha256"] != aot.sha256(source) or
            meta["reference_model_sha256"] != aot.file_sha256(model / "inference/model.py")):
        raise ValueError("frozen layer source binding differs")
    old = b"T.Pipelined(K_iters, num_stages=4)"
    if source.count(old) != 1:
        raise ValueError("FP8 pipeline patch site differs")
    stage = Path(tempfile.mkdtemp(prefix=".woa-layer-reference-", dir=output.parent))
    kernel_path = stage / "kernel_stage1.py"
    kernel_path.write_bytes(source.replace(old, b"T.Pipelined(K_iters, num_stages=1)"))
    spec = importlib.util.spec_from_file_location("kernel", kernel_path)
    kernel = importlib.util.module_from_spec(spec)
    sys.modules["kernel"] = kernel
    spec.loader.exec_module(kernel)
    sys.path.insert(0, str(model / "inference"))
    import model as official
    torch.set_default_dtype(torch.bfloat16)
    torch.set_float32_matmul_precision("highest")
    official.world_size, official.rank = 1, 0
    official.default_dtype, official.scale_dtype = torch.float8_e4m3fn, torch.float8_e8m0fnu
    official.scale_fmt = "ue8m0"
    args = official.ModelArgs(**json.loads((model / "inference/config.json").read_bytes()))
    index = json.loads((model / "model.safetensors.index.json").read_bytes())["weight_map"]
    source_hashes = {}

    def tensor(suffix):
        name = f"layers.{layer_id}." + suffix
        with safe_open(model / index[name], framework="pt", device="cpu") as shard:
            value = shard.get_tensor(name).cuda()
        source_hashes[name] = aot.sha256(raw(value))
        return value

    keep = {"expanded_input_bf16", "attention_input_bf16", "wq_a_bf16",
            "q_norm_bf16", "wq_b_bf16", "wkv_bf16", "kv_norm_bf16", "window_kv_bf16",
            "sparse_q_bf16", "sparse_kv_bf16", "sparse_sink_fp32",
            "sparse_indices_i32", "sparse_output_bf16"}
    if meta["compress_ratio"]:
        keep.update(("compressor_kv_state_fp32", "compressor_score_state_fp32",
                     "compressed_kv_bf16"))
    if meta["compress_ratio"] == 4:
        keep.update(("indexer_compressor_kv_state_fp32",
                     "indexer_compressor_score_state_fp32", "indexer_kv_bf16"))
    values = {}
    for item in meta["artifacts"]:
        role = item["role"]
        if role not in keep:
            continue
        data = regular(layer / f"{role}.bin", item["bytes"])
        if len(data) != item["bytes"] or aot.sha256(data) != item["sha256"]:
            raise ValueError("frozen upstream input differs: " + role)
        dtype = getattr(torch, item["dtype"].removeprefix("torch."))
        values[role] = torch.frombuffer(bytearray(data), dtype=dtype).reshape(item["shape"]).cuda()
    if values.keys() != keep:
        raise ValueError("unchanged attention boundary closure differs")
    values["token_i64"] = torch.tensor([meta["token_id"]], dtype=torch.int64, device="cuda")
    # Re-execute the pinned providers on this layer/position, not the p0 outputs
    # used to freeze the native ABI. No new provider or rounding policy is chosen.
    from vllm.model_executor.layers.quantization.utils import fp8_utils
    from vllm.models.deepseek_v4.nvidia.ops import o_proj
    from vllm.model_executor.kernels.linear.scaled_mm import deep_gemm as mm
    from vllm.utils import deep_gemm
    if (o_proj.compute_fp8_einsum_recipe() != ((1, 1, 128), True) or
            not deep_gemm.is_deep_gemm_e8m0_used()):
        raise ValueError("serving packed UE8M0 policy differs")
    ratio = meta["compress_ratio"]
    if args.compress_ratios[layer_id] != ratio:
        raise ValueError("reference layer family differs from checkpoint")
    with torch.device("cuda"):
        frequencies = official.precompute_freqs_cis(
            args.rope_head_dim, 128, args.original_seq_len if ratio else 0,
            args.compress_rope_theta if ratio else args.rope_theta,
            args.rope_factor, args.beta_fast, args.beta_slow)
    rotary = torch.cat((frequencies.real, frequencies.imag), -1).contiguous()
    family = f"ratio{ratio}" if ratio else "window"
    rotary_id = f"resident.deepseek_v4.{family}_cos_sin_p128"
    view = resident["views"][rotary_id]
    payload = pack[view["offset"]:view["offset"] + view["length"]]
    if payload != raw(rotary) or aot.sha256(payload) != view["sha256"]:
        raise ValueError("published rotary differs from official frequencies")
    package_views.append({"view_id": rotary_id, "bytes": len(payload),
                          "sha256": aot.sha256(payload), "byte_exact": True})
    positions = torch.tensor([position], dtype=torch.int64, device="cuda")
    wa, sa = tensor("attn.wo_a.weight"), tensor("attn.wo_a.scale")
    wb, ws = tensor("attn.wo_b.weight"), tensor("attn.wo_b.scale")
    finalized, outputs, partials = {}, [], []
    if wob_ref is not None:
        from vllm import _C_stable_libtorch as ops
        if aot.file_sha256(Path(ops.__file__)) != wob_ref["native_quant_library_sha256"]:
            raise ValueError("native quantizer library differs")
    for rank in (0, 1):
        w, s = fp8_utils.deepgemm_post_process_fp8_weight_block(
            wa[rank * 4096:(rank + 1) * 4096].contiguous(),
            sa[rank * 32:(rank + 1) * 32].contiguous(), (128, 128),
            use_e8m0=True, is_bmm=True, bmm_batch_size=4)
        finalized.setdefault("wo_a.weight", []).append(raw(w))
        # Preserve column-major physical storage, not contiguous logical order.
        finalized.setdefault("wo_a.scale_deepgemm", []).append(raw(s.transpose(1, 2)))
        operand = SimpleNamespace(weight=w, weight_scale_inv=s)
        q = values["sparse_output_bf16"].reshape(1, 64, 512)[:, rank * 32:(rank + 1) * 32].contiguous()
        repeated = [o_proj.deep_gemm_fp8_o_proj(
            q, positions, rotary, operand, torch.nn.Identity(), n_groups=4,
            heads_per_group=8, nope_dim=448, rope_dim=64, o_lora_rank=1024,
            einsum_recipe=(1, 1, 128), tma_aligned_scales=True).reshape(1, 4096)
            for _ in range(3)]
        if raw(repeated[1]) != raw(repeated[2]):
            raise ValueError("WO-A current boundary is not repeatable")
        outputs.append(repeated[-1])
        if wob_ref is None:
            continue
        w, s = fp8_utils.deepgemm_post_process_fp8_weight_block(
            wb[:, rank * 4096:(rank + 1) * 4096].contiguous(),
            ws[:, rank * 32:(rank + 1) * 32].contiguous(), (128, 128), use_e8m0=True)
        finalized.setdefault("wo_b.weight_tp2", []).append(raw(w))
        finalized.setdefault("wo_b.scale_deepgemm_tp2", []).append(raw(s.T))
        aq = torch.empty((1, 4096), dtype=torch.float8_e4m3fn, device="cuda")
        backing = torch.zeros(32, dtype=torch.int32, device="cuda")
        asc = backing.as_strided((1, 8), (1, 4))  # Full 128-byte TMA footprint.
        torch.ops._C.per_token_group_fp8_quant_packed(
            outputs[-1], aq, asc, 128, 1e-10, -448.0, 448.0)
        out = torch.empty((1, 4096), dtype=torch.bfloat16, device="cuda")
        repeated = []
        for _ in range(3):
            mm._fp8_gemm_nt_op(aq, asc, w, s, out, True)
            repeated.append(raw(out))
        if repeated[1] != repeated[2]:
            raise ValueError("WO-B current boundary is not repeatable")
        partials.append(out)
    for suffix, parts in finalized.items():
        verify_operand(suffix, b"".join(parts))
    del pack
    wo = torch.cat(outputs, -1)
    serving_out = (partials[0].float() + partials[1].float()).bfloat16() if partials else None
    attn_hc = [tensor("hc_attn_" + name) for name in ("fn", "scale", "base")]
    ffn_hc = [tensor("hc_ffn_" + name) for name in ("fn", "scale", "base")]
    hc = SimpleNamespace(norm_eps=args.norm_eps, hc_mult=args.hc_mult,
                         hc_sinkhorn_iters=args.hc_sinkhorn_iters, hc_eps=args.hc_eps)
    norm = official.RMSNorm(args.dim, args.norm_eps).cuda()
    norm.weight.data.copy_(tensor("ffn_norm.weight"))
    gate = official.Gate(layer_id, args).cuda()
    gate.weight.data.copy_(tensor("ffn.gate.weight"))
    if layer_id < args.n_hash_layers:
        gate.tid2eid.data.copy_(tensor("ffn.gate.tid2eid"))
    else:
        gate.bias.data.copy_(tensor("ffn.gate.bias"))
    snapshots = []
    with torch.inference_mode():
        for _ in range(3):
            if serving_out is None:
                x, s = kernel.act_quant(wo, 128, "ue8m0", torch.float8_e8m0fnu)
                out = torch.empty((1, 4096), device="cuda", dtype=torch.bfloat16)
                kernel.fp8_gemm_kernel(4096, 8192, scale_dtype=kernel.FE8M0)(x, wb, out, s, ws)
            else:
                out = serving_out
            expanded = values["expanded_input_bf16"]
            _, post, comb = official.Block.hc_pre(hc, expanded, *attn_hc)
            residual = official.Block.hc_post(hc, out.reshape(1, 1, 4096), expanded, post, comb)
            pre, ffn_post, ffn_comb = official.Block.hc_pre(hc, residual, *ffn_hc)
            hidden = norm(pre)
            weights, ids = gate(hidden.reshape(1, 4096), values["token_i64"].flatten())
            values.update(attention_output_bf16=out.reshape(1, 1, 4096),
                ffn_residual_bf16=residual, ffn_post_fp32=ffn_post, ffn_comb_fp32=ffn_comb,
                ffn_input_bf16=hidden, input_bf16=hidden.reshape(1, 4096),
                route_weights_fp32=weights, route_ids_i32=ids.to(torch.int32))
            snapshots.append({name: raw(value) for name, value in values.items()})
    if snapshots[1] != snapshots[2]:
        raise ValueError("WO intervention reference is not repeatable")
    artifacts = []
    for name, value in values.items():
        payload = snapshots[-1][name]
        (stage / f"{name}.bin").write_bytes(payload)
        artifacts.append({"role": name, "dtype": str(value.dtype), "shape": list(value.shape),
                          "bytes": len(payload), "sha256": aot.sha256(payload)})
    result = {"schema_version": 1, "kind": "v4-layer-serving-woa-intervention",
              "scope": "Only WO-A serving FP8 semantics; other ops official control; not whole vLLM parity",
              "layer_reference_sha256": aot.sha256(layer_raw), "woa_reference_sha256": REFERENCE_SHA,
              "script_sha256": aot.file_sha256(Path(__file__)), "source_tensors": source_hashes,
              "package_sha256": package_sha, "package_operands": package_views,
              "layer_id": layer_id, "position": position, "compress_ratio": ratio,
              "upstream": providers,
              "patched_kernel_sha256": aot.file_sha256(kernel_path), "artifacts": artifacts}
    if wob_ref is not None:
        result.update(kind="v4-layer-serving-wo-intervention", wob_reference_sha256=WOB_SHA,
                      scope="Only WO-A/WO-B serving FP8 TP2 semantics; other ops official control; not whole vLLM parity")
    (stage / "receipt.json").write_bytes(aot.canonical_json(result) + b"\n")
    aot.publish_staging_directory(stage, output)
    print(json.dumps({"receipt_sha256": aot.file_sha256(output / "receipt.json")}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "layer", "woa", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--package", type=Path, required=True)
    parser.add_argument("--package-sha", required=True)
    parser.add_argument("--wob-reference", type=Path)
    args = parser.parse_args()
    run(args.model, args.layer, args.woa, args.output, args.package, args.package_sha,
        args.wob_reference)
