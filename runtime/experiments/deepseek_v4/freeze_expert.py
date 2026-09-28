"""Freeze official V4 M=1 FP4 Expert kernels for a pure Driver numerical gate."""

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
    publish_staging_directory,
)

OFFICIAL_KERNEL_SHA = "59b325083d7103975cba025bd0d60ea343bb82d8fff53088afb7c04bd380c0c2"
FP8_PIPELINE = b"T.Pipelined(K_iters, num_stages=4)"


def freeze(model: Path, output: Path, tilelang_license: Path, *,
           shared_tp2: bool = False) -> None:
    if output.exists() or output.is_symlink() or not output.parent.is_dir():
        raise ValueError("AOT output must be a new child of an existing directory")
    config = json.loads((model / "config.json").read_bytes())
    if (config.get("model_type") != "deepseek_v4" or
            config.get("expert_dtype") != "fp4" or
            (config.get("hidden_size"), config.get("moe_intermediate_size")) !=
            (4096, 2048)):
        raise ValueError("V4 Expert AOT shape or source family differs")
    kernel_path = model / "inference/kernel.py"
    spec = importlib.util.spec_from_file_location("deepseek_v4_official_kernel", kernel_path)
    if spec is None or spec.loader is None:
        raise ValueError("official V4 kernel source is unavailable")
    kernel = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(kernel)
    torch.set_default_dtype(torch.bfloat16)

    nvcc = shutil.which("nvcc")
    if nvcc is None:
        raise RuntimeError("CUDA Toolkit nvcc is required for offline freeze")
    tilelang = __import__("tilelang")
    tilelang_root = Path(tilelang.__file__).parent
    tilelang_include = tilelang_root / "src"
    cutlass_include = tilelang_root / "3rdparty/cutlass/include"
    if (not (tilelang_include / "tl_templates/cuda/cuda_fp8.h").is_file() or
            not (cutlass_include / "cutlass/numeric_types.h").is_file()):
        raise RuntimeError("TileLang CUDA template headers are unavailable")
    flags = ("--cubin", "-O3", "-arch=sm_121", "-std=c++20",
             f"-I{tilelang_include}", f"-I{cutlass_include}")
    toolchain = subprocess.run([nvcc, "--version"], capture_output=True,
                               text=True, check=True).stdout
    staging = Path(tempfile.mkdtemp(prefix=".v4-expert-aot-", dir=output.parent))
    try:
        generated = staging / "generated"
        cubins = staging / "cubins"
        licenses = staging / "licenses"
        for directory in (generated, cubins, licenses):
            directory.mkdir()
        results = {}
        # nvcc embeds the input filename even without -lineinfo. Use one
        # exclusive, stable path for independent freezes as well as both local
        # compilations; a concurrent freeze fails instead of changing evidence.
        canonical = output.parent / ".v4-expert-aot-canonical"
        canonical.mkdir()
        try:
            official_source = kernel_path.read_bytes()
            if (file_sha256(kernel_path) != OFFICIAL_KERNEL_SHA or
                    official_source.count(FP8_PIPELINE) != 1):
                raise RuntimeError("official FP8 pipeline source differs")
            patched_source = official_source.replace(
                FP8_PIPELINE, b"T.Pipelined(K_iters, num_stages=1)")
            patched_reference = canonical / "kernel_stage1.py"
            patched_reference.write_bytes(patched_source)
            (generated / "kernel_stage1.py").write_bytes(patched_source)
            patched_spec = importlib.util.spec_from_file_location(
                "deepseek_v4_stage1_fp8", patched_reference)
            if patched_spec is None or patched_spec.loader is None:
                raise RuntimeError("cannot load the single-change FP8 reference")
            stable_kernel = importlib.util.module_from_spec(patched_spec)
            patched_spec.loader.exec_module(stable_kernel)
            shapes = ({
                "quant_swiglu_tp2": lambda: kernel.act_quant_kernel(
                    1024, 128, scale_dtype=kernel.FE8M0, round_scale=True),
                "shared_down_tp2": lambda: stable_kernel.fp8_gemm_kernel(
                    4096, 1024, scale_dtype=stable_kernel.FE8M0),
            } if shared_tp2 else {
                "quant_hidden": lambda: kernel.act_quant_kernel(
                    4096, 128, scale_dtype=kernel.FE8M0, round_scale=True),
                "gemm_up": lambda: kernel.fp4_gemm_kernel(
                    2048, 4096, scale_dtype=kernel.FE8M0),
                "quant_swiglu": lambda: kernel.act_quant_kernel(
                    2048, 128, scale_dtype=kernel.FE8M0, round_scale=True),
                "gemm_down": lambda: kernel.fp4_gemm_kernel(
                    4096, 2048, scale_dtype=kernel.FE8M0),
                "shared_up": lambda: stable_kernel.fp8_gemm_kernel(
                    2048, 4096, scale_dtype=stable_kernel.FE8M0),
                "shared_down": lambda: stable_kernel.fp8_gemm_kernel(
                    4096, 2048, scale_dtype=stable_kernel.FE8M0),
            })

            def compile_cubin(name: str, source: Path) -> None:
                compile_source = canonical / f"{name}.cu"
                shutil.copyfile(source, compile_source)
                with tempfile.TemporaryDirectory(prefix="v4-cubin-") as scratch_raw:
                    scratch = Path(scratch_raw)
                    outputs = (scratch / "first.cubin", scratch / "second.cubin")
                    for result in outputs:
                        compiled_cubin = subprocess.run(
                            [nvcc, str(compile_source), *flags, "-o", str(result)],
                            capture_output=True, text=True, timeout=180)
                        if compiled_cubin.returncode:
                            raise RuntimeError(
                                f"V4 {name} AOT compile failed: {compiled_cubin.stderr[-4000:]}")
                    if outputs[0].read_bytes() != outputs[1].read_bytes():
                        raise RuntimeError(f"non-deterministic V4 AOT kernel: {name}")
                    shutil.copyfile(outputs[0], cubins / f"{name}.cubin")
                result = {"source_sha256": file_sha256(source),
                          "cubin_sha256": file_sha256(cubins / f"{name}.cubin"),
                          "cubin_bytes": (cubins / f"{name}.cubin").stat().st_size}
                host = generated / f"{name}.host.c"
                if host.is_file():
                    result["host_sha256"] = file_sha256(host)
                results[name] = result

            for name, instantiate in shapes.items():
                compiled = instantiate()
                source = generated / f"{name}.cu"
                source.write_text(compiled.get_kernel_source())
                (generated / f"{name}.host.c").write_text(compiled.get_host_source())
                compile_cubin(name, source)
            if not shared_tp2:
                glue = generated / "glue.cu"
                shutil.copyfile(Path(__file__).with_name("expert_glue.cu"), glue)
                compile_cubin("glue", glue)
        finally:
            shutil.rmtree(canonical)
        shutil.copyfile(tilelang_license, licenses / "LICENSE.tilelang")
        shutil.copyfile(model / "LICENSE", licenses / "LICENSE.model")
        receipt = {
            "schema_version": 1,
            "kind": ("deepseek-v4-official-shared-tp2-aot" if shared_tp2 else
                     "deepseek-v4-official-fp4-expert-aot"),
            "source": {
                "model": "deepseek-ai/DeepSeek-V4-Flash-0731",
                "config_sha256": file_sha256(model / "config.json"),
                "index_sha256": file_sha256(model / "model.safetensors.index.json"),
                "kernel_sha256": file_sha256(kernel_path),
                "fp8_pipeline_patch": {
                    "source_sha256": OFFICIAL_KERNEL_SHA,
                    "patched_sha256": hashlib.sha256(patched_source).hexdigest(),
                    "replacement": "num_stages=4 -> num_stages=1 in FP8 GEMM only",
                },
            },
            "compiler": {"nvcc_version": toolchain,
                         "flags": list(flags), "torch": torch.__version__,
                         "tilelang": getattr(tilelang, "__version__", "unknown")},
            "contract": {"hidden_size": 4096, "intermediate_size": 2048,
                         "tensor_parallel_world": 2 if shared_tp2 else 1,
                         "activation_group": 128, "weight_group": 32,
                         "scale_dtype": "F8_E8M0"},
            "kernels": results,
            "licenses": {
                "tilelang": file_sha256(licenses / "LICENSE.tilelang"),
                "model": file_sha256(licenses / "LICENSE.model"),
            },
            "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        }
        (staging / "receipt.json").write_text(json.dumps(receipt, sort_keys=True, indent=2) + "\n")
        staging.chmod(0o755)
        publish_staging_directory(staging, output)
        print(json.dumps({"receipt_sha256": file_sha256(output / "receipt.json"),
                          "kernels": results}, sort_keys=True), flush=True)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("tilelang_license", type=Path)
    parser.add_argument("--shared-tp2", action="store_true")
    args = parser.parse_args()
    freeze(args.model, args.output, args.tilelang_license,
           shared_tp2=args.shared_tp2)
