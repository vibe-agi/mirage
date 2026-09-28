"""Offline comparison of installed vLLM HC and attention norms to frozen inputs.

This diagnostic does not change either provider, its tolerance, or online Mirage.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors import safe_open

from hc_layer0_oracle import raw, sha


def difference(actual: torch.Tensor, expected: torch.Tensor) -> dict:
    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        raise ValueError("comparison shape/dtype differs")
    a, b = actual.flatten().double(), expected.flatten().double()
    if not torch.isfinite(a).all() or not torch.isfinite(b).all():
        raise ValueError("nonfinite comparison operand")
    return {"elements": a.numel(), "unequal": int((a != b).sum()),
            "max_abs": float((a - b).abs().max()),
            "rms_error": float((a - b).square().mean().sqrt()),
            "cosine": float(torch.dot(a, b) / (a.norm() * b.norm())),
            "actual_sha256": sha(raw(actual)), "expected_sha256": sha(raw(expected))}


def run(model: Path, reference: Path, output: Path) -> None:
    if output.exists() or output.is_symlink() or not output.parent.is_dir():
        raise ValueError("output must be a new child directory")
    ref_raw = (reference / "receipt.json").read_bytes()
    if sha(ref_raw) != "84386b8f645ab908846e6cd3b594f8ef3006684f2448fc50e1948dafde3e07bb":
        raise ValueError("frozen official layer-0/position-0 receipt differs")
    receipt = json.loads(ref_raw)
    for filename, key in (("config.json", "config_sha256"),
                          ("model.safetensors.index.json", "index_sha256"),
                          ("inference/model.py", "reference_model_sha256"),
                          ("inference/kernel.py", "reference_kernel_sha256")):
        if sha((model / filename).read_bytes()) != receipt[key]:
            raise ValueError(f"pinned model source differs: {filename}")
    rows = {item["role"]: item for item in receipt["artifacts"]}

    def frozen(role: str) -> torch.Tensor:
        row = rows[role]
        payload = (reference / f"{role}.bin").read_bytes()
        if (row["dtype"] != "bfloat16" or len(payload) != row["bytes"] or
                sha(payload) != row["sha256"]):
            raise ValueError(f"frozen input differs: {role}")
        return torch.frombuffer(bytearray(payload), dtype=torch.bfloat16).reshape(
            row["shape"]).cuda()

    from vllm.model_executor.kernels.mhc import tilelang as mhc, tilelang_kernels
    from vllm.models.deepseek_v4.common.ops import fused_q_kv_rmsnorm
    import vllm._C_stable_libtorch as native
    from vllm.v1 import kv_cache_interface
    from vllm.utils.deep_gemm import is_deep_gemm_supported

    upstream = {}
    for module, expected in (
            (mhc, "f32dd4949e21e92d9d81e9b40b6ce77aa7b08c58aabc478079a3f3eba1ec6c3e"),
            (tilelang_kernels, "96495938fcd188d514871136543ed58c246186406028b7472412a6a2e8bee470")):
        digest = sha(Path(module.__file__).read_bytes())
        if digest != expected:
            raise ValueError(f"installed vLLM source differs: {module.__name__}")
        upstream[module.__name__] = digest
    sys.path.insert(0, str(model / "inference"))
    import model as official

    torch.set_default_dtype(torch.bfloat16)
    torch.set_float32_matmul_precision("highest")
    args = official.ModelArgs(**json.loads((model / "inference/config.json").read_bytes()))
    context = SimpleNamespace(norm_eps=args.norm_eps, hc_mult=args.hc_mult,
                              hc_sinkhorn_iters=args.hc_sinkhorn_iters, hc_eps=args.hc_eps)
    index = json.loads((model / "model.safetensors.index.json").read_bytes())["weight_map"]
    source_hashes, outputs, comparisons = {}, {}, {}

    def weight(suffix: str) -> torch.Tensor:
        name = "layers.0." + suffix
        with safe_open(model / index[name], framework="pt", device="cpu") as shard:
            value = shard.get_tensor(name)
        source_hashes[name] = sha(raw(value))
        return value.cuda()

    def save_compare(name: str, actual: torch.Tensor, expected: torch.Tensor):
        outputs[name] = actual
        comparisons[name] = difference(actual, expected)

    # Minimal executable check of the diagnostic's own mismatch counter.
    unit = torch.tensor([1.0, 2.0], dtype=torch.float32, device="cuda")
    assert difference(unit, unit)["unequal"] == 0
    assert difference(unit + torch.tensor([0., 1.], device="cuda"), unit)["unequal"] == 1
    with torch.inference_mode():
        for side, input_role, norm_role in (
                ("attn", "expanded_input_bf16", "attention_input_bf16"),
                ("ffn", "ffn_residual_bf16", "ffn_input_bf16")):
            state = frozen(input_role)
            fn, scale, base = (weight(f"hc_{side}_{part}") for part in ("fn", "scale", "base"))
            norm = official.RMSNorm(args.dim, args.norm_eps).cuda()
            norm.weight.data.copy_(weight(f"{side}_norm.weight"))
            pre, post, comb = official.Block.hc_pre(context, state, fn, scale, base)
            expected = frozen(norm_role)
            if raw(norm(pre)) != raw(expected):
                raise ValueError(f"official {side} HC/norm no longer matches frozen reference")
            params = (state, fn, scale, base, args.norm_eps, args.hc_eps, args.hc_eps,
                      2.0, args.hc_sinkhorn_iters)
            for mode, options in (("unfused", {}), ("fused", {
                    "norm_weight": norm.weight.to(torch.bfloat16), "norm_eps": args.norm_eps})):
                first = mhc.mhc_pre_tilelang(*params, **options)
                second = mhc.mhc_pre_tilelang(*params, **options)
                if any(raw(a) != raw(b) for a, b in zip(first, second, strict=True)):
                    raise ValueError(f"vLLM {side}/{mode} is not repeatable")
                actual_post, actual_comb, value = second
                save_compare(f"{side}_{mode}_post", actual_post.squeeze(-1), post)
                save_compare(f"{side}_{mode}_comb", actual_comb, comb)
                if mode == "unfused":
                    save_compare(f"{side}_unfused_pre", value, pre)
                    value = norm(value)
                save_compare(f"{side}_{mode}_normalized", value, expected)
        qr, kv = fused_q_kv_rmsnorm(
            frozen("wq_a_bf16").reshape(1, 1024), frozen("wkv_bf16").reshape(1, 512),
            weight("attn.q_norm.weight"), weight("attn.kv_norm.weight"), args.norm_eps)
        save_compare("q_latent_norm", qr, frozen("q_norm_bf16").reshape_as(qr))
        save_compare("kv_norm", kv, frozen("kv_norm_bf16").reshape_as(kv))
        # Position zero has identity RoPE. Exercise the actual serving native
        # FP8-cache insertion op, using each TP2 rank's 32 real query heads.
        q_heads = frozen("wq_b_bf16").reshape(1, 64, 512)
        q_expected = frozen("sparse_q_bf16").reshape_as(q_heads)
        slots = torch.zeros(1, device="cuda", dtype=torch.int64)
        rotary = torch.cat((torch.ones(1, 32, device="cuda"),
                            torch.zeros(1, 32, device="cuda")), dim=-1).float()
        spec = kv_cache_interface.SlidingWindowMLASpec(
            block_size=64, num_kv_heads=1, head_size=512, dtype=torch.uint8,
            sliding_window=128, cache_dtype_str="fp8_ds_mla", alignment=576,
            model_version="deepseek_v4",
            kv_quant_mode=kv_cache_interface.get_kv_quant_mode("fp8_ds_mla"))
        # 576 is alignment, NOT the footprint: each token also has 8 scale bytes.
        assert spec.page_size_bytes >= spec.block_size * (448 + 128 + 8)
        for rank in (0, 1):
            q = q_heads[:, rank * 32:(rank + 1) * 32].contiguous()
            backing = torch.full((spec.page_size_bytes + 256,), 0xa5,
                                 dtype=torch.uint8, device="cuda")
            cache = backing[:spec.page_size_bytes].reshape(1, -1)
            cache.zero_()
            results = [torch.ops._C.fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert(
                q, kv, cache, slots, slots, rotary, 64, args.norm_eps, spec.block_size)
                for _ in range(2)]
            assert torch.all(backing[spec.page_size_bytes:] == 0xa5), "cache guard overwritten"
            if raw(results[0]) != raw(results[1]):
                mismatch = (results[0] != results[1]).nonzero()
                raise ValueError("native query head norm is not repeatable: " + json.dumps({
                    "shape": list(results[0].shape), "dtype": str(results[0].dtype),
                    "real_heads": difference(results[0][:, :32], results[1][:, :32]),
                    "first_indices": mismatch[:16].tolist(),
                    "padding_equal": raw(results[0][:, 32:]) == raw(results[1][:, 32:])}))
            save_compare(f"rank{rank}_query_head_norm", results[1][:, :32],
                         q_expected[:, rank * 32:(rank + 1) * 32])
            precise = (q.float() * torch.rsqrt(
                q.float().square().mean(-1, keepdim=True) + args.norm_eps)).to(q.dtype)
            save_compare(f"rank{rank}_query_head_norm_vs_fp32", results[1][:, :32], precise)
        upstream[native.__name__] = sha(Path(native.__file__).read_bytes())
        upstream[kv_cache_interface.__name__] = sha(Path(kv_cache_interface.__file__).read_bytes())
    output.mkdir()
    for name, value in outputs.items():
        (output / f"{name}.bin").write_bytes(raw(value))
    result = {"kind": "bounded-vllm-official-hc-numerical-diagnostic", "schema_version": 1,
              "script_sha256": sha(Path(__file__).read_bytes()),
              "reference_receipt_sha256": sha(ref_raw), "torch_version": torch.__version__,
              "float32_matmul_precision": torch.get_float32_matmul_precision(),
              "vllm_deep_gemm_supported": is_deep_gemm_supported(),
              "kv_page_bytes": spec.page_size_bytes, "kv_block_size": spec.block_size,
              "kv_guard_intact": True,
              "upstream_source_sha256": upstream, "weight_sha256": source_hashes,
              "comparisons": comparisons, "full_model_parity": False}
    (output / "receipt.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "reference", "output"):
        parser.add_argument(name, type=Path)
    options = parser.parse_args()
    run(options.model, options.reference, options.output)
