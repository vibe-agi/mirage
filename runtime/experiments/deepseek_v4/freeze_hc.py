"""Freeze the official V4 C1 HC Sinkhorn kernel as native sm_121 CUDA."""

from __future__ import annotations

import argparse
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

KERNEL_SHA = "59b325083d7103975cba025bd0d60ea343bb82d8fff53088afb7c04bd380c0c2"


def freeze(model: Path, output: Path, tilelang_license: Path) -> None:
    if output.exists() or output.is_symlink() or not output.parent.is_dir():
        raise ValueError("HC AOT output must be a new child directory")
    config = json.loads((model / "inference/config.json").read_bytes())
    if ((config.get("hc_mult"), config.get("hc_sinkhorn_iters"),
         config.get("dim")) != (4, 20, 4096)):
        raise ValueError("selected V4 HC source instance differs")
    kernel_path = model / "inference/kernel.py"
    if file_sha256(kernel_path) != KERNEL_SHA:
        raise ValueError("official V4 HC source differs")
    nvcc = shutil.which("nvcc")
    if nvcc is None:
        raise RuntimeError("nvcc is required for HC offline freeze")
    cuda_home = Path(nvcc).resolve().parent.parent
    tilelang = __import__("tilelang")
    tilelang_root = Path(tilelang.__file__).parent
    includes = (tilelang_root / "src", tilelang_root / "3rdparty/cutlass/include")
    flags = ("--cubin", "-O3", "-arch=sm_121", "-std=c++20",
             *(f"-I{item}" for item in includes))
    staging = Path(tempfile.mkdtemp(prefix=".v4-hc-aot-", dir=output.parent))
    canonical = output.parent / ".v4-hc-aot-canonical"
    canonical_created = False
    try:
        generated, cubins, licenses = (staging / name for name in
                                        ("generated", "cubins", "licenses"))
        for directory in (generated, cubins, licenses):
            directory.mkdir()
        canonical.mkdir()
        canonical_created = True
        spec = importlib.util.spec_from_file_location("deepseek_v4_hc_aot", kernel_path)
        if spec is None or spec.loader is None:
            raise RuntimeError("official HC TileLang module is unavailable")
        kernel = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(kernel)
        torch.set_default_dtype(torch.bfloat16)
        compiled = kernel.hc_split_sinkhorn_kernel(4, 20, 1e-6)
        source = canonical / "sinkhorn.cu"
        source.write_text(compiled.get_kernel_source())
        (generated / source.name).write_bytes(source.read_bytes())
        (generated / "sinkhorn.host.c").write_text(compiled.get_host_source())
        with tempfile.TemporaryDirectory(prefix="v4-hc-cubin-") as scratch_raw:
            outputs = tuple(Path(scratch_raw) / f"{index}.cubin" for index in (1, 2))
            for target in outputs:
                result = subprocess.run([nvcc, str(source), *flags, "-o", str(target)],
                                        capture_output=True, text=True, timeout=300)
                if result.returncode:
                    raise RuntimeError(f"V4 HC nvcc failed: {result.stderr[-3000:]}")
            if outputs[0].read_bytes() != outputs[1].read_bytes():
                raise RuntimeError("V4 HC cubin is non-deterministic")
            shutil.copyfile(outputs[0], cubins / "sinkhorn.cubin")
        image = cubins / "sinkhorn.cubin"
        elf = inspect_single_elf_no_ptx(cuda_home, image, "sm_121")
        entries = kernel_entry_symbols(cuda_home, image)
        if entries != ("hc_split_sinkhorn_kernel__kernel",):
            raise RuntimeError(f"V4 HC CUDA entry differs: {entries}")
        glue = canonical / "glue.cu"
        shutil.copyfile(Path(__file__).with_name("hc_glue.cu"), glue)
        (generated / "glue.cu").write_bytes(glue.read_bytes())
        with tempfile.TemporaryDirectory(prefix="v4-hc-glue-") as scratch_raw:
            outputs = tuple(Path(scratch_raw) / f"{index}.cubin" for index in (1, 2))
            for target in outputs:
                result = subprocess.run([nvcc, str(glue), *flags, "-o", str(target)],
                                        capture_output=True, text=True, timeout=300)
                if result.returncode:
                    raise RuntimeError(f"V4 HC glue nvcc failed: {result.stderr[-3000:]}")
            if outputs[0].read_bytes() != outputs[1].read_bytes():
                raise RuntimeError("V4 HC glue cubin is non-deterministic")
            shutil.copyfile(outputs[0], cubins / "glue.cubin")
        glue_image = cubins / "glue.cubin"
        glue_entries = kernel_entry_symbols(cuda_home, glue_image)
        expected_glue = {"deepseek_v4_hc_bf16_to_fp32", "deepseek_v4_hc_scale_mixes",
                         "deepseek_v4_hc_pre", "deepseek_v4_hc_post",
                         "deepseek_v4_hc_rmsnorm4096"}
        if len(glue_entries) != len(expected_glue) or set(glue_entries) != expected_glue:
            raise RuntimeError(f"V4 HC glue CUDA entries differ: {glue_entries}")
        shutil.copyfile(tilelang_license, licenses / "LICENSE.tilelang")
        shutil.copyfile(model / "LICENSE", licenses / "LICENSE.model")
        receipt = {"schema_version": 1, "kind": "deepseek-v4-layer0-hc-aot",
                   "model": "deepseek-ai/DeepSeek-V4-Flash-0731",
                   "config_sha256": file_sha256(model / "config.json"),
                   "index_sha256": file_sha256(model / "model.safetensors.index.json"),
                   "official_kernel_sha256": KERNEL_SHA,
                   "kernel": {"source_sha256": file_sha256(source),
                              "cubin_sha256": file_sha256(image),
                              "cubin_bytes": image.stat().st_size,
                              "entry": entries[0], **elf},
                   "glue": {"source_sha256": file_sha256(glue),
                            "cubin_sha256": file_sha256(glue_image),
                            "cubin_bytes": glue_image.stat().st_size,
                            "entries": list(glue_entries),
                            **inspect_single_elf_no_ptx(cuda_home, glue_image, "sm_121")},
                   "compiler": {"flags": list(flags), "torch": torch.__version__,
                                "tilelang": getattr(tilelang, "__version__", "unknown"),
                                "nvcc": subprocess.run([nvcc, "--version"], check=True,
                                                       capture_output=True, text=True).stdout},
                   "licenses": {"model": file_sha256(licenses / "LICENSE.model"),
                                "tilelang": file_sha256(licenses / "LICENSE.tilelang")},
                   "script_sha256": file_sha256(Path(__file__))}
        (staging / "receipt.json").write_text(json.dumps(receipt, sort_keys=True, indent=2) + "\n")
        staging.chmod(0o755)
        publish_staging_directory(staging, output)
        print(json.dumps({"receipt_sha256": file_sha256(output / "receipt.json"),
                          "cubin_sha256": receipt["kernel"]["cubin_sha256"],
                          "glue_sha256": receipt["glue"]["cubin_sha256"]},
                         sort_keys=True))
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
    args = parser.parse_args()
    freeze(args.model, args.output, args.tilelang_license)
