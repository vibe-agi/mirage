"""Isolated offline original-DSO TopK replay. GPU execution is Main-owned."""
from __future__ import annotations

import argparse
import ctypes
import importlib.metadata
import os
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from indexer_topk_probe import support as s


def extract_original_cubin(dso, cuda_root, staging, observed):
    """Unique on-disk DSO ELF correspondence, not a CUDA loaded-code dump."""
    tool = (cuda_root / "bin/cuobjdump").resolve(strict=True)
    tool_identity = s.artifact(tool)
    directory = staging / "private/elfs"
    directory.mkdir(mode=0o700)
    logs = []

    def inspect(arguments):
        run = subprocess.run([str(tool), *arguments], cwd=directory, capture_output=True, timeout=60, check=False)
        s.require(len(run.stdout) + len(run.stderr) <= 16 * 1024 * 1024, "cuobjdump output exceeds bound")
        logs.append({"arguments": arguments, "returncode": run.returncode,
                     "stdout": run.stdout.decode("utf-8", "replace"),
                     "stderr": run.stderr.decode("utf-8", "replace")})
        s.require(run.returncode == 0, "original DSO cuobjdump failed")
        return run.stdout.decode("utf-8", "strict")

    try:
        version = inspect(["--version"])
        listing = inspect(["-lelf", str(dso)])
        entries = re.findall(r"^\s*ELF file\s+\d+:\s+(\S+\.sm_(\d+[af]?)\.cubin)\s*$", listing, re.MULTILINE)
        s.require(entries and len(entries) <= 4096 and len({name for name, _ in entries}) == len(entries),
                  "original DSO ELF listing is empty/ambiguous")
        matches = []
        binary_version = str(observed["attributes"]["binary_version"])
        for name, arch in entries:
            s.require(Path(name).name == name and name not in (".", ".."), "unsafe extracted ELF name")
            if arch.rstrip("af") != binary_version:
                continue
            inspect(["-xelf", name, str(dso)])
            path = directory / name
            raw = s.read_regular(path, 128 * 1024 * 1024)
            s.require_cuda_elf(raw)
            symbols = inspect(["-symbols", str(path)])
            names = [line.rsplit(" ", 1)[-1] for line in symbols.splitlines()
                     if line.startswith("STT_FUNC") and "STO_ENTRY" in line]
            if observed["entry"] not in names:
                continue
            ptx = inspect(["-lptx", str(path)])
            s.require("No PTX file found" in ptx and re.search(r"^\s*PTX file\s+\d+:", ptx, re.MULTILINE) is None,
                      "matched original ELF unexpectedly contains PTX")
            matches.append((raw, arch))
        s.require(len(matches) == 1, "observed entry/binary version does not uniquely identify one original DSO cubin")
        raw, arch = matches[0]
        s.same(s.artifact(tool), tool_identity, "unchanged cuobjdump tool")
    finally:
        # Completed inspection evidence survives no-match, tool failure and a
        # later interrupted inspection. This journal is diagnostic, not acceptance.
        s.write_json(staging / "private/cuobjdump.json", logs)
        descriptor = os.open(staging / "private", os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
    # Do not emit the selected-image artifact until admission and durable
    # diagnostic preservation have both succeeded.
    s.write_new(staging / "persistent_topk.cubin", raw)
    return {"file": "persistent_topk.cubin", "bytes": len(raw), "sha256": s.digest(raw),
            "entry": observed["entry"], "elf_arch": "sm_" + arch,
            "binding_method": "unique-original-dso-entry-and-binary-version",
            "loaded_image_bytes_observed": False,
            "cuobjdump": {**tool_identity, "version": version.strip()}}


def run(args):
    reference = s.load_reference(args.measurement, args.vectors_dir)
    sources = s.source_fingerprints()
    s.same(s.digest(s.aot.canonical_json(sources)), args.sources_sha256, "worker source identity")
    staging = args.staging.resolve(strict=True)
    library = args.interposer.resolve(strict=True)
    interposer_identity = s.artifact(library, 16 * 1024 * 1024)
    s.same(os.environ.get("LD_PRELOAD"), str(library), "sole capture preload")

    # No Worker, model, checkpoint, DeepGEMM, FlashInfer or historical freezer import.
    distribution = importlib.metadata.distribution("vllm")
    dso = Path(distribution.locate_file("vllm/_C_stable_libtorch.abi3.so")).resolve(strict=True)
    s.same(s.artifact(dso), {"bytes": s.DSO_BYTES, "sha256": s.DSO_SHA256}, "original TopK DSO")
    import torch

    torch.cuda.set_device(0)
    torch.cuda.set_stream(torch.cuda.default_stream(0))
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = True
    torch.ops.load_library(str(dso))
    s.require(str(dso) in torch.ops.loaded_libraries, "original extension was not loaded by Torch")

    def profile():
        return {"torch_version": torch.__version__, "vllm_version": distribution.version,
                "torch_cuda_version": torch.version.cuda,
                "compute_capability": list(torch.cuda.get_device_capability()),
                "device_index": torch.cuda.current_device(),
                "float32_matmul_precision": torch.get_float32_matmul_precision(),
                "cuda_matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
                "cuda_matmul_allow_bf16_reduced_precision_reduction":
                    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
                "VLLM_FLOAT32_MATMUL_PRECISION": os.environ.get("VLLM_FLOAT32_MATMUL_PRECISION"),
                "multiprocessor_count": torch.cuda.get_device_properties(0).multi_processor_count}

    expected_profile = {key: reference["receipt"]["worker_reference_profile"]["runtime"][key]
                        for key in s.PROFILE_FIELDS}
    expected_profile["multiprocessor_count"] = 48
    s.same(profile(), expected_profile, "TopK-relevant original numerical profile")
    # Only the first four bytes were retained by the original observation.
    # A5 is explicitly prepared padding, never labelled original logits data.
    prepared = reference["vectors"]["valid_logits"] + bytes([0xA5]) * 1020
    backing = torch.frombuffer(bytearray(prepared), dtype=torch.uint8).to("cuda:0")
    logits = backing.view(torch.float32).view(1, 256)[:, :128]
    lengths = torch.frombuffer(bytearray(reference["vectors"]["lengths"]), dtype=torch.int32).view(1, 1).to("cuda:0")
    selected = torch.full((1, 2048), -1, dtype=torch.int32, device="cuda:0")
    workspace = torch.full((1048576,), 0xA5, dtype=torch.uint8, device="cuda:0")
    stream = torch.cuda.current_stream().cuda_stream
    s.same([list(logits.shape), list(logits.stride()), backing.numel(), stream],
           [[1, 128], [256, 1], 1024, 0], "replayed view and original stream")
    roles = {"logits_backing": backing, "selected": selected,
             "lengths": lengths, "topk_workspace": workspace}
    bindings = {"schema_version": 1, "stream": format(stream, "x"), "buffers": {
        name: {"address": format(tensor.data_ptr(), "x"), "bytes": tensor.untyped_storage().nbytes()}
        for name, tensor in roles.items()}}
    s.write_json(staging / "private/bindings.json", bindings)
    observer = ctypes.CDLL(str(library))
    begin, end = observer.mirage_topk_capture_begin, observer.mirage_topk_capture_end
    begin.argtypes, begin.restype = [ctypes.c_char_p], ctypes.c_int
    end.argtypes, end.restype = [], ctypes.c_int
    torch.cuda.synchronize()
    s.require(begin(os.fsencode(staging / "private/trace.jsonl")) == 0, "cannot begin private CUDA capture")
    try:
        # Exact original provider and scalar inputs. No new selector or logits math.
        torch.ops._C.persistent_topk(logits, lengths, selected, workspace, 2048, 128)
        torch.cuda.synchronize()
    finally:
        completed = end()
    s.require(completed == 0, "original CUDA capture is incomplete or failed")
    actual = selected.contiguous().view(torch.uint8).cpu().numpy().tobytes()
    after = backing.cpu().numpy().tobytes()
    length_after = lengths.view(torch.uint8).cpu().numpy().tobytes()
    s.require(actual == reference["vectors"]["topk"], "original TopK differs from frozen 8192 bytes")
    s.require(after == prepared and length_after == reference["vectors"]["lengths"],
              "replayed readonly input changed")
    s.write_new(staging / "selected.bin", actual)
    s.write_new(staging / "valid_logits.bin", after[:4])
    s.write_new(staging / "prepared_logits.bin", prepared)
    observed = s.normalize_trace(s.read_regular(staging / "private/trace.jsonl", 1024 * 1024), bindings)
    cubin = extract_original_cubin(dso, args.cuda_root.resolve(strict=True), staging, observed)
    s.same(profile(), expected_profile, "unchanged numerical profile")
    s.same(s.artifact(dso), {"bytes": s.DSO_BYTES, "sha256": s.DSO_SHA256}, "unchanged original DSO")
    s.same(s.artifact(library, 16 * 1024 * 1024), interposer_identity, "unchanged interposer")
    s.same(s.source_fingerprints(), sources, "unchanged worker/shared sources")
    s.require(s.load_reference(args.measurement, args.vectors_dir)["vectors"] == reference["vectors"],
              "frozen vector files changed during replay")
    s.write_json(staging / "private/worker.json", {
        "schema_version": 1, "measurement_sha256": reference["measurement_sha256"],
        "source_sha256": args.sources_sha256, "profile": profile(),
        "dso": {"relative_path": "vllm/_C_stable_libtorch.abi3.so", "bytes": s.DSO_BYTES, "sha256": s.DSO_SHA256},
        "cubin": cubin, "readonly_unchanged": True, "model_loaded": False, "original_provider_calls": 1,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("measurement", "vectors-dir", "staging", "interposer", "cuda-root"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--sources-sha256", required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
