"""Freeze the official V4 layer-0 Attention CUDA kernels for GB10."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import torch

from runtime.backends.deepgemm_aot.tools.aot_freeze_support import (
    file_sha256,
    inspect_single_elf_no_ptx,
    kernel_entry_symbols,
    publish_staging_directory,
)

OFFICIAL_KERNEL_SHA = "59b325083d7103975cba025bd0d60ea343bb82d8fff53088afb7c04bd380c0c2"


def freeze(model: Path, output: Path, tilelang_license: Path,
           *, tp2_sparse_only: bool = False) -> None:
    if output.exists() or output.is_symlink() or not output.parent.is_dir():
        raise ValueError("Attention AOT output must be a new child directory")
    config = json.loads((model / "inference/config.json").read_bytes())
    expected = (4096, 1024, 64, 512, 8, 1024)
    actual = tuple(config[name] for name in
                   ("dim", "q_lora_rank", "n_heads", "head_dim", "o_groups", "o_lora_rank"))
    if (actual != expected or config.get("dtype") != "fp8" or
            config.get("scale_fmt") != "ue8m0" or
            config.get("scale_dtype", "fp8") != "fp8"):
        raise ValueError("V4 Attention source shape/quantization differs")
    source_path = model / "inference/kernel.py"
    original = source_path.read_bytes()
    stage = b"T.Pipelined(K_iters, num_stages=4)"
    if hashlib.sha256(original).hexdigest() != OFFICIAL_KERNEL_SHA or original.count(stage) != 1:
        raise ValueError("pinned V4 FP8 kernel source differs")
    patched = original.replace(stage, b"T.Pipelined(K_iters, num_stages=1)")
    begin = patched.index(b"def sparse_attn_kernel(")
    end = patched.index(b"\ndef sparse_attn(", begin)
    region = patched[begin:end]
    if region.count(b"block = 64") != 1:
        raise ValueError("pinned V4 sparse Attention tile differs")
    region = region.replace(b"block = 64", b"block = 16")
    if tp2_sparse_only:
        # FullRow needs >=8 columns per warp: H32/KV16 with eight warps
        # gives four, which is not a legal MMA tile. Four warps restores eight.
        if region.count(b"threads = 256") != 1:
            raise ValueError("pinned sparse Attention thread configuration differs")
        region = region.replace(b"threads = 256", b"threads = 128")
    patched = patched[:begin] + region + patched[end:]

    nvcc = shutil.which("nvcc")
    if nvcc is None:
        raise RuntimeError("nvcc is required for offline Attention freeze")
    cuda_home = Path(nvcc).resolve().parent.parent
    tilelang = __import__("tilelang")
    tilelang_root = Path(tilelang.__file__).parent
    includes = (tilelang_root / "src", tilelang_root / "3rdparty/cutlass/include")
    if not (includes[0] / "tl_templates/cuda/cuda_fp8.h").is_file():
        raise RuntimeError("TileLang CUDA template headers are unavailable")
    flags = ("--cubin", "-O3", "-arch=sm_121", "-std=c++20",
             *(f"-I{item}" for item in includes))
    staging = Path(tempfile.mkdtemp(prefix=".v4-attention-aot-", dir=output.parent))
    canonical = output.parent / ".v4-attention-aot-canonical"
    canonical_created = False
    try:
        generated, cubins, licenses = (staging / name for name in
                                        ("generated", "cubins", "licenses"))
        for directory in (generated, cubins, licenses):
            directory.mkdir()
        canonical.mkdir()  # Fixed input filenames make independent cubins reproducible.
        canonical_created = True
        patched_path = canonical / "kernel_stage1_sparse16.py"
        patched_path.write_bytes(patched)
        (generated / patched_path.name).write_bytes(patched)
        spec = importlib.util.spec_from_file_location("deepseek_v4_attention_aot", patched_path)
        if spec is None or spec.loader is None:
            raise RuntimeError("cannot load patched official Attention kernel")
        kernel = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(kernel)
        torch.set_default_dtype(torch.bfloat16)
        shapes = {
            "quant_q": (lambda: kernel.act_quant_kernel(
                1024, 128, scale_dtype=kernel.FE8M0, round_scale=True),
                "act_quant_kernel__kernel"),
            "quant_kv": (lambda: kernel.act_quant_kernel(
                448, 64, scale_dtype=kernel.FE8M0, round_scale=True,
                inplace=True), "act_quant_kernel__kernel"),
            "quant_wo": (lambda: kernel.act_quant_kernel(
                8192, 128, scale_dtype=kernel.FE8M0, round_scale=True),
                "act_quant_kernel__kernel"),
            "wq_a": (lambda: kernel.fp8_gemm_kernel(
                1024, 4096, scale_dtype=kernel.FE8M0), "fp8_gemm_kernel__kernel"),
            "wq_b": (lambda: kernel.fp8_gemm_kernel(
                32768, 1024, scale_dtype=kernel.FE8M0), "fp8_gemm_kernel__kernel"),
            "index_wq_b": (lambda: kernel.fp8_gemm_kernel(
                8192, 1024, scale_dtype=kernel.FE8M0), "fp8_gemm_kernel__kernel"),
            "wkv": (lambda: kernel.fp8_gemm_kernel(
                512, 4096, scale_dtype=kernel.FE8M0), "fp8_gemm_kernel__kernel"),
            "wo_b": (lambda: kernel.fp8_gemm_kernel(
                4096, 8192, scale_dtype=kernel.FE8M0), "fp8_gemm_kernel__kernel"),
            "sparse": (lambda: kernel.sparse_attn_kernel(
                64, 512, 512 ** -0.5), "sparse_attn_kernel__kernel"),
        }
        if tp2_sparse_only:
            # Only the new local-head specialization. Existing admitted cubins
            # remain immutable and need not be rebuilt for this experiment.
            shapes = {"sparse_tp2": (lambda: kernel.sparse_attn_kernel(
                32, 512, 512 ** -0.5), "sparse_attn_kernel__kernel")}
        kernels = {}
        for name, (instantiate, entry) in shapes.items():
            compiled = instantiate()
            source = canonical / f"{name}.cu"
            source.write_text(compiled.get_kernel_source())
            (generated / source.name).write_bytes(source.read_bytes())
            (generated / f"{name}.host.c").write_text(compiled.get_host_source())
            with tempfile.TemporaryDirectory(prefix="v4-attention-cubin-") as scratch_raw:
                outputs = tuple(Path(scratch_raw) / f"{index}.cubin" for index in (1, 2))
                for target in outputs:
                    result = subprocess.run([nvcc, str(source), *flags, "-o", str(target)],
                                            capture_output=True, text=True, timeout=300)
                    if result.returncode:
                        raise RuntimeError(f"V4 Attention {name} nvcc failed: {result.stderr[-3000:]}")
                if outputs[0].read_bytes() != outputs[1].read_bytes():
                    raise RuntimeError(f"V4 Attention {name} cubin is non-deterministic")
                shutil.copyfile(outputs[0], cubins / f"{name}.cubin")
            image = cubins / f"{name}.cubin"
            elf = inspect_single_elf_no_ptx(cuda_home, image, "sm_121")
            entries = kernel_entry_symbols(cuda_home, image)
            if entries != (entry,):
                raise RuntimeError(f"V4 Attention {name} CUDA entry differs: {entries}")
            kernels[name] = {"source_sha256": file_sha256(source),
                             "cubin_sha256": file_sha256(image),
                             "cubin_bytes": image.stat().st_size,
                             "entry": entry, **elf}
        if not tp2_sparse_only:
            glue = canonical / "glue.cu"
            shutil.copyfile(Path(__file__).with_name("attention_glue.cu"), glue)
            (generated / "glue.cu").write_bytes(glue.read_bytes())
            with tempfile.TemporaryDirectory(prefix="v4-attention-glue-") as scratch_raw:
                outputs = tuple(Path(scratch_raw) / f"{index}.cubin" for index in (1, 2))
                for target in outputs:
                    result = subprocess.run([nvcc, str(glue), *flags, "-o", str(target)],
                                            capture_output=True, text=True, timeout=300)
                    if result.returncode:
                        raise RuntimeError(f"V4 Attention glue nvcc failed: {result.stderr[-3000:]}")
                if outputs[0].read_bytes() != outputs[1].read_bytes():
                    raise RuntimeError("V4 Attention glue cubin is non-deterministic")
                shutil.copyfile(outputs[0], cubins / "glue.cubin")
            glue_image = cubins / "glue.cubin"
            glue_entries = kernel_entry_symbols(cuda_home, glue_image)
            expected_glue = {"deepseek_v4_weighted_rmsnorm", "deepseek_v4_head_rmsnorm",
                             "deepseek_v4_base_rope"}
            if len(glue_entries) != len(expected_glue) or set(glue_entries) != expected_glue:
                raise RuntimeError(f"V4 Attention glue CUDA entries differ: {glue_entries}")
            kernels["glue"] = {"source_sha256": file_sha256(glue),
                               "cubin_sha256": file_sha256(glue_image),
                               "cubin_bytes": glue_image.stat().st_size,
                               "entries": list(glue_entries),
                               **inspect_single_elf_no_ptx(cuda_home, glue_image, "sm_121")}
        shutil.copyfile(tilelang_license, licenses / "LICENSE.tilelang")
        shutil.copyfile(model / "LICENSE", licenses / "LICENSE.model")
        receipt = {
            "schema_version": 1, "kind": "deepseek-v4-layer0-attention-aot",
            "model": "deepseek-ai/DeepSeek-V4-Flash-0731",
            "config_sha256": file_sha256(model / "config.json"),
            "index_sha256": file_sha256(model / "model.safetensors.index.json"),
            "official_kernel_sha256": OFFICIAL_KERNEL_SHA,
            "patched_kernel_sha256": hashlib.sha256(patched).hexdigest(),
            "patches": ["FP8 GEMM pipeline stages 4 to 1",
                        "sparse Attention K tile 64 to 16 for GB10 shared memory"],
            "compiler": {"nvcc": subprocess.run([nvcc, "--version"], check=True,
                                               capture_output=True, text=True).stdout,
                         "flags": list(flags), "torch": torch.__version__,
                         "tilelang": getattr(tilelang, "__version__", "unknown")},
            "kernels": kernels,
            "licenses": {"model": file_sha256(licenses / "LICENSE.model"),
                         "tilelang": file_sha256(licenses / "LICENSE.tilelang")},
            "script_sha256": file_sha256(Path(__file__)),
        }
        if tp2_sparse_only:
            receipt.update(kind="deepseek-v4-tp2-local-sparse-aot", local_heads=32)
            receipt["patches"].append("H32/KV16 FullRow CTA 256 to 128 for legal MMA warp tile")
        (staging / "receipt.json").write_text(json.dumps(receipt, sort_keys=True, indent=2) + "\n")
        staging.chmod(0o755)
        publish_staging_directory(staging, output)
        print(json.dumps({"receipt_sha256": file_sha256(output / "receipt.json"),
                          "kernels": {name: item["cubin_sha256"]
                                      for name, item in kernels.items()}}, sort_keys=True))
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    finally:
        if canonical_created:
            shutil.rmtree(canonical)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("tilelang_license", type=Path)
    parser.add_argument("--tp2-sparse-only", action="store_true")
    args = parser.parse_args()
    freeze(args.model, args.output, args.tilelang_license, tp2_sparse_only=args.tp2_sparse_only)
