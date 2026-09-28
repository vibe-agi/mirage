"""Freeze installed vLLM WO-A finalization/quantization on one real input.

Offline only. This does not change Mirage's existing official BF16 reference.
"""
from __future__ import annotations

import argparse
import importlib
import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors import safe_open

from vllm_hc_numeric_probe import difference, raw, sha

sys.path.insert(0, str(Path(__file__).resolve().parents[2] /
                       "backends/deepgemm_aot/tools"))
from aot_freeze_support import publish_staging_directory


def run(model: Path, reference: Path, output: Path) -> None:
    if output.exists() or output.is_symlink() or not output.parent.is_dir():
        raise ValueError("output must be a new child directory")
    ref_raw = (reference / "receipt.json").read_bytes()
    if sha(ref_raw) != "84386b8f645ab908846e6cd3b594f8ef3006684f2448fc50e1948dafde3e07bb":
        raise ValueError("frozen layer-0/position-0 receipt differs")
    ref = json.loads(ref_raw)
    for name, key in (("config.json", "config_sha256"),
                      ("model.safetensors.index.json", "index_sha256")):
        if sha((model / name).read_bytes()) != ref[key]:
            raise ValueError("official checkpoint identity differs")
    row = next(x for x in ref["artifacts"] if x["role"] == "sparse_output_bf16")
    payload = (reference / "sparse_output_bf16.bin").read_bytes()
    if (row["shape"] != [1, 1, 64, 512] or row["dtype"] != "bfloat16" or
            len(payload) != row["bytes"] or sha(payload) != row["sha256"]):
        raise ValueError("sparse output binding differs")
    from vllm.model_executor.layers.quantization.utils import fp8_utils
    from vllm.models.deepseek_v4.nvidia.ops import o_proj
    from vllm.third_party.deep_gemm import _C as native
    quant = importlib.import_module(
        "vllm.models.deepseek_v4.common.ops.fused_inv_rope_fp8_quant")
    upstream = {}
    for module, expected in (
            (fp8_utils, "de4ea2610dcecc07c697bf71c68e9ca414df74942bbf3f2f07aa20ca2b701689"),
            (o_proj, "a9622ee7424ca81e252d29fbe28f404ea26b62fb827552cf9c5e2fc7285f031a"),
            (quant, "2d2e25380d20dddd68c521adea5d059c107af221b51b332cdf255df677c859bd"),
            (native, "e812de3bb5cb8bc8797e2c68d99c9fc51ef96dd052268b6b17d554c19bd4f3cd")):
        digest = sha(Path(module.__file__).read_bytes())
        if digest != expected:
            raise ValueError(f"installed provider differs: {module.__name__}")
        upstream[module.__name__] = digest
    index = json.loads((model / "model.safetensors.index.json").read_bytes())["weight_map"]
    source = {}
    for suffix in ("weight", "scale"):
        name = "layers.0.attn.wo_a." + suffix
        with safe_open(model / index[name], framework="pt", device="cpu") as shard:
            source[suffix] = shard.get_tensor(name)
    weight, scale = source["weight"], source["scale"]
    if (weight.shape != (8192, 4096) or weight.dtype != torch.float8_e4m3fn or
            scale.shape != (64, 32) or scale.dtype != torch.float8_e8m0fnu):
        raise ValueError("official WO-A tensor family differs")
    torch.set_float32_matmul_precision("highest")
    attention = torch.frombuffer(bytearray(payload), dtype=torch.bfloat16).reshape(
        1, 64, 512).cuda()
    position = torch.zeros(1, dtype=torch.int64, device="cuda")
    rotary = torch.cat((torch.ones(1, 32), torch.zeros(1, 32)), -1).float().cuda()
    recipe, aligned = o_proj.compute_fp8_einsum_recipe()
    if recipe != (1, 1, 128) or not aligned:
        raise ValueError("GB10 serving scale recipe differs")
    tensors, comparisons = {}, {}
    with torch.inference_mode():
        for rank in (0, 1):
            w = weight[rank * 4096:(rank + 1) * 4096].cuda()
            s = scale[rank * 32:(rank + 1) * 32].cuda()
            dense = (w.reshape(32, 128, 32, 128).float() *
                     s.float()[:, None, :, None]).reshape(4, 1024, 4096).bfloat16()
            q = attention[:, rank * 32:(rank + 1) * 32].contiguous()
            expected = torch.einsum("bhr,hdr->bhd", q.reshape(1, 4, 4096), dense)
            dw, ds = fp8_utils.deepgemm_post_process_fp8_weight_block(
                w, s, (128, 128), use_e8m0=True, is_bmm=True, bmm_batch_size=4)
            operand = SimpleNamespace(weight=dw, weight_scale_inv=ds)

            def invoke():
                return o_proj.deep_gemm_fp8_o_proj(
                    q, position, rotary, operand, torch.nn.Identity(),
                    n_groups=4, heads_per_group=8, nope_dim=448, rope_dim=64,
                    o_lora_rank=1024, einsum_recipe=recipe,
                    tma_aligned_scales=aligned).reshape(1, 4, 1024)

            invoke()  # Offline provider warmup, never part of the online path.
            actual, repeated = invoke(), invoke()
            if raw(actual) != raw(repeated):
                raise ValueError("serving WO-A output is not repeatable")
            aq, asc = quant.fused_inv_rope_fp8_quant(
                q, position, rotary, 4, 8, tma_aligned_scales=True)
            if asc.untyped_storage().nbytes() != 512:
                raise ValueError("full four-row TMA input-scale footprint differs")
            comparisons[str(rank)] = difference(actual, expected)
            for name, value in (("weight", dw), ("weight_scale", ds),
                                ("input", aq), ("input_scale", asc),
                                ("serving_output", actual), ("official_bf16_output", expected)):
                tensors[f"rank{rank}_{name}"] = value
    staging = Path(tempfile.mkdtemp(prefix=".v4-woa-probe-", dir=output.parent))
    artifacts = {}
    for name, value in tensors.items():
        # Preserve all padded storage, not merely the logical strided span.
        storage_bytes = value.untyped_storage().nbytes()
        backing = torch.empty(0, dtype=torch.uint8, device=value.device).set_(
            value.untyped_storage(), 0, (storage_bytes,), (1,))
        data = raw(backing)
        (staging / f"{name}.bin").write_bytes(data)
        artifacts[name] = {"dtype": str(value.dtype), "shape": list(value.shape),
                           "element_strides": list(value.stride()),
                           "storage_offset_bytes": value.storage_offset() * value.element_size(),
                           "storage_bytes": storage_bytes, "sha256": sha(data)}
    result = {"schema_version": 1, "kind": "deepseek-v4-vllm-woa-boundary-probe",
              "scope": "same real layer-0 sparse output, position 0, TP2; not a whole-model parity pass",
              "reference_receipt_sha256": sha(ref_raw), "upstream": upstream,
              "source_sha256": {k: sha(raw(v)) for k, v in source.items()},
              "script_sha256": sha(Path(__file__).read_bytes()),
              "comparison_helper_sha256": sha(Path(sys.modules[difference.__module__].__file__).read_bytes()),
              "torch": torch.__version__, "recipe": recipe,
              "comparisons": comparisons, "artifacts": artifacts}
    (staging / "receipt.json").write_text(json.dumps(result, sort_keys=True, indent=2) + "\n")
    publish_staging_directory(staging, output)
    print(json.dumps({"receipt_sha256": sha((output / "receipt.json").read_bytes()),
                      "comparisons": comparisons}, sort_keys=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.model, args.reference, args.output)
