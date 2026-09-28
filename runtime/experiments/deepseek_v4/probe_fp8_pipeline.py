"""Offline A/B of the pinned V4 FP8 shared GEMM pipeline stage count."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

import torch
from safetensors import safe_open


OFFICIAL_KERNEL_SHA = "59b325083d7103975cba025bd0d60ea343bb82d8fff53088afb7c04bd380c0c2"
PATTERN = "T.Pipelined(K_iters, num_stages=4)"


def sha(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def raw(tensor: torch.Tensor) -> bytes:
    return tensor.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes()


def run(model: Path, output: Path) -> None:
    if output.exists() or output.is_symlink() or not output.parent.is_dir():
        raise ValueError("pipeline probe output must be new")
    source = (model / "inference/kernel.py").read_bytes()
    if sha(source) != OFFICIAL_KERNEL_SHA or source.count(PATTERN.encode()) != 1:
        raise ValueError("official FP8 kernel source differs from the pinned input")
    index = json.loads((model / "model.safetensors.index.json").read_bytes())["weight_map"]

    def tensor(name: str, dtype: torch.dtype) -> torch.Tensor:
        with safe_open(model / index[name], framework="pt", device="cpu") as shard:
            encoded = shard.get_tensor(name)
        return encoded.view(dtype).to("cuda")

    torch.set_default_dtype(torch.bfloat16)
    w = tensor("layers.0.ffn.shared_experts.w1.weight", torch.float8_e4m3fn)
    scale = tensor("layers.0.ffn.shared_experts.w1.scale", torch.float8_e8m0fnu)
    indices = torch.arange(4096, dtype=torch.int32)
    x = (((indices * 37) % 257).float() - 128.0).div(32.0)
    x = x.to(torch.bfloat16).reshape(1, 4096).to("cuda")
    output.mkdir()
    results = {}
    for stages in (4, 2, 1, 0):
        patched = source.replace(PATTERN.encode(),
                                 f"T.Pipelined(K_iters, num_stages={stages})".encode())
        path = output / f"kernel_stage{stages}.py"
        path.write_bytes(patched)
        spec = importlib.util.spec_from_file_location(f"v4_fp8_stage{stages}", path)
        if spec is None or spec.loader is None:
            raise RuntimeError("cannot import patched offline CUDA reference")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        try:
            q, q_scale = module.act_quant(x, 128, "ue8m0", torch.float8_e8m0fnu)
            result = torch.empty((1, 2048), dtype=torch.bfloat16, device="cuda")
            kernel = module.fp8_gemm_kernel(2048, 4096, scale_dtype=module.FE8M0)
            hashes = []
            for _ in range(6):
                kernel(q, w, result, q_scale, scale)
                torch.cuda.synchronize()
                hashes.append(sha(raw(result)))
            results[str(stages)] = {"source_sha256": sha(patched),
                                    "output_sha256": hashes,
                                    "post_warm_repeatable": len(set(hashes[1:])) == 1}
        except Exception as exc:
            results[str(stages)] = {"source_sha256": sha(patched),
                                    "error": f"{type(exc).__name__}: {exc}"[:500]}
    receipt = {"schema_version": 1, "kind": "deepseek-v4-fp8-pipeline-stage-probe",
               "official_kernel_sha256": OFFICIAL_KERNEL_SHA,
               "script_sha256": sha(Path(__file__).read_bytes()),
               "input_fp8_weight_sha256": sha(raw(w)),
               "input_scale_sha256": sha(raw(scale)),
               "results": results}
    (output / "receipt.json").write_text(json.dumps(receipt, sort_keys=True, indent=2) + "\n")
    print(json.dumps(results, sort_keys=True), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.model, args.output)
