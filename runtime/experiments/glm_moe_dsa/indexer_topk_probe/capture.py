"""Publish a new offline original persistent-TopK CUDA ABI observation."""
from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from indexer_topk_probe import support as s


def _headers(cuda_root):
    return {name: s.artifact((cuda_root / "include" / name).resolve(strict=True), 8 * 1024 * 1024)
            for name in ("cuda.h", "cuda_runtime_api.h", "driver_types.h", "vector_types.h")}


def _worker_report(staging, reference, sources_sha):
    worker = s.json_value(s.read_regular(staging / "private/worker.json", 1024 * 1024))
    s.require(isinstance(worker, dict) and set(worker) == {
        "schema_version", "measurement_sha256", "source_sha256", "profile", "dso", "cubin",
        "readonly_unchanged", "model_loaded", "original_provider_calls"}, "worker result fields differ")
    for key, expected in {"schema_version": 1, "measurement_sha256": s.MEASUREMENT_SHA256,
                          "source_sha256": sources_sha, "readonly_unchanged": True,
                          "model_loaded": False, "original_provider_calls": 1}.items():
        s.same(worker[key], expected, "worker " + key)
    expected_profile = {key: reference["receipt"]["worker_reference_profile"]["runtime"][key]
                        for key in s.PROFILE_FIELDS}
    expected_profile["multiprocessor_count"] = 48
    s.same(worker["profile"], expected_profile, "observed relevant numerical profile")
    s.same(worker["dso"], {"relative_path": "vllm/_C_stable_libtorch.abi3.so",
                           "bytes": s.DSO_BYTES, "sha256": s.DSO_SHA256}, "original DSO identity")
    for name in ("trace.jsonl", "bindings.json"):
        s.require((staging / "private" / name).stat().st_mode & 0o077 == 0,
                  "raw observation must remain owner-private")
    bindings = s.json_value(s.read_regular(staging / "private/bindings.json", 1024 * 1024))
    observed = s.normalize_trace(s.read_regular(staging / "private/trace.jsonl", 1024 * 1024), bindings)
    cubin = worker["cubin"]
    s.require(isinstance(cubin, dict) and set(cubin) == {
        "file", "bytes", "sha256", "entry", "elf_arch", "binding_method",
        "loaded_image_bytes_observed", "cuobjdump"}, "cubin evidence fields differ")
    s.same([cubin["file"], cubin["entry"], cubin["binding_method"], cubin["loaded_image_bytes_observed"]],
           ["persistent_topk.cubin", observed["entry"], "unique-original-dso-entry-and-binary-version", False],
           "original DSO cubin correspondence")
    arch = re.fullmatch(r"sm_(\d+)[af]?", str(cubin["elf_arch"]))
    s.require(arch is not None and int(arch.group(1)) == observed["attributes"]["binary_version"],
              "cubin architecture differs from the observed function")
    tool = cubin["cuobjdump"]
    s.require(isinstance(tool, dict) and set(tool) == {"bytes", "sha256", "version"}, "cuobjdump identity missing")
    s.integer(tool["bytes"], "cuobjdump bytes", positive=True)
    s.require(type(tool["sha256"]) is str and re.fullmatch(r"[0-9a-f]{64}", tool["sha256"]) is not None and
              type(tool["version"]) is str and bool(tool["version"]), "cuobjdump identity malformed")
    image = s.read_regular(staging / cubin["file"], 128 * 1024 * 1024)
    s.require_cuda_elf(image)
    s.same([len(image), s.digest(image)], [cubin["bytes"], cubin["sha256"]], "captured original cubin")
    return worker, observed


def run(measurement, vectors_dir, output, *, cuda_root=Path("/usr/local/cuda"), cxx="c++"):
    output = Path(output).expanduser().absolute()
    s.require(not output.exists() and not output.is_symlink(), "output already exists")
    output = output.parent.resolve(strict=True) / output.name
    reference = s.load_reference(measurement, vectors_dir)
    sources = s.source_fingerprints()
    sources_sha = s.digest(s.aot.canonical_json(sources))
    s.require(not os.environ.get("LD_PRELOAD"), "foreign LD_PRELOAD would invalidate original observation")
    cuda_root = Path(cuda_root).resolve(strict=True)
    resolved = shutil.which(str(cxx))
    s.require(resolved is not None, "host C++ compiler is unavailable")
    compiler = Path(resolved).resolve(strict=True)
    compiler_identity, headers = s.artifact(compiler), _headers(cuda_root)
    staging = Path(tempfile.mkdtemp(prefix=".indexer-topk-", dir=output.parent))
    private = staging / "private"
    private.mkdir(mode=0o700)

    def external(command, label, *, timeout, env=None):
        child = subprocess.run(command, capture_output=True, timeout=timeout, check=False, env=env)
        s.require(len(child.stdout) + len(child.stderr) <= 16 * 1024 * 1024, label + " output exceeds bound")
        s.write_new(private / (label + ".stdout.log"), child.stdout)
        s.write_new(private / (label + ".stderr.log"), child.stderr)
        s.require(child.returncode == 0, label + " failed; private diagnostics retained")
        return child.stdout.decode("utf-8", "replace")

    try:
        version = external([str(compiler), "--version"], "compiler-version", timeout=30)
        interposer = private / "interposer.so"
        command = [str(compiler), "-std=c++17", "-shared", "-fPIC", "-O2", "-Wall", "-Wextra", "-Werror",
                   "-I" + str(cuda_root / "include"), str(s.HERE / "trace.cpp"),
                   "-L" + str(cuda_root / "lib64/stubs"), "-lcuda", "-ldl", "-o", str(interposer)]
        external(command, "compile", timeout=120)
        interposer_identity = s.artifact(interposer, 16 * 1024 * 1024)
        s.require(interposer_identity["bytes"] > 0, "compiler emitted an empty interposer")
        env = {**os.environ, "LD_PRELOAD": str(interposer), "PYTHONDONTWRITEBYTECODE": "1",
               "VLLM_FLOAT32_MATMUL_PRECISION": "highest", "VLLM_BATCH_INVARIANT": "0"}
        worker_command = [sys.executable, "-I", "-B", str(s.HERE / "worker.py"),
                          "--measurement", str(Path(measurement).expanduser().absolute()),
                          "--vectors-dir", str(Path(vectors_dir).expanduser().absolute()),
                          "--staging", str(staging), "--interposer", str(interposer),
                          "--cuda-root", str(cuda_root), "--sources-sha256", sources_sha]
        external(worker_command, "worker", timeout=180, env=env)
        worker, observed = _worker_report(staging, reference, sources_sha)
        selected = s.read_regular(staging / "selected.bin", 8192)
        valid = s.read_regular(staging / "valid_logits.bin", 4)
        prepared = s.read_regular(staging / "prepared_logits.bin", 1024)
        s.require(selected == reference["vectors"]["topk"], "actual selected output differs from original 8192 bytes")
        s.require(valid == reference["vectors"]["valid_logits"], "actual valid logit changed")
        s.require(prepared == valid + bytes([0xA5]) * 1020, "prepared backing/defined-domain policy differs")
        s.same(s.source_fingerprints(), sources, "unchanged producer/shared sources")
        s.require(s.load_reference(measurement, vectors_dir)["vectors"] == reference["vectors"],
                  "original raw vectors changed during capture")
        s.same(s.artifact(interposer, 16 * 1024 * 1024), interposer_identity, "unchanged interposer binary")
        s.same(s.artifact(compiler), compiler_identity, "unchanged host compiler")
        s.same(_headers(cuda_root), headers, "unchanged observer SDK headers")
        normalized_command = [part.replace(str(staging), "$STAGING").replace(str(s.HERE), "$PROBE")
                              .replace(str(cuda_root), "$CUDA") for part in command]
        result = {
            "schema_version": 1, "kind": "original-persistent-topk-cuda-abi-observation",
            "capture_completed": True, "source_measurement_sha256": s.MEASUREMENT_SHA256,
            "original_reference_changed": False, "original_provider": "torch.ops._C.persistent_topk",
            "original_provider_calls": 1, "position": 0, "token_id": 42,
            "abi": observed, "dso": worker["dso"], "cubin": worker["cubin"],
            "numerical_profile_subset": worker["profile"], "full_worker_profile_recreated": False,
            "source_sha256": sources,
            "observer_build": {"compiler": {**compiler_identity, "version": version.strip()},
                               "command": normalized_command, "sdk_headers": headers,
                               "interposer": interposer_identity},
            "artifacts": {name: {"file": name + ".bin", **s.artifact(staging / (name + ".bin"))}
                          for name in ("selected", "valid_logits", "prepared_logits")},
            "logits_input": {**reference["logits"], "unobserved_padding_preparation": "1020 bytes of A5",
                             "valid_source_sha256": s.digest(valid), "logits_computed": False},
            "selected_byte_exact": True, "valid_logit_readback_byte_exact": True, "readonly_unchanged": True,
            "full_selector_qualified": False, "logits_numerical_chain_qualified": False,
            "nonshortcut_topk_qualified": False, "full_layer_qualified": False, "model_loaded": False,
            "scope": "original TopK ABI/launch on frozen position-0 defined logits; not logits/selector/N>K qualification",
        }
        s.write_json(staging / "receipt.json", result)
        # Last fallible success step. No stdout write follows publication.
        s.aot.publish_staging_directory(staging, output)
    except BaseException as error:
        if staging.is_dir():
            try:
                s.write_json(staging / "failure.json", {"capture_completed": False, "reason": str(error)})
            except (OSError, RuntimeError):
                pass
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("measurement", "vectors-dir", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--cuda-root", type=Path, default=Path("/usr/local/cuda"))
    parser.add_argument("--cxx", default="c++")
    args = parser.parse_args()
    try:
        run(args.measurement, args.vectors_dir, args.output, cuda_root=args.cuda_root, cxx=args.cxx)
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
        parser.exit(1, f"TopK ABI capture failed: {error}\n")


if __name__ == "__main__":
    main()
