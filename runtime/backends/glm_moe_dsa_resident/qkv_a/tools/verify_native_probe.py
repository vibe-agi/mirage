"""Run the isolated C++ probe against the recorded Package/native measurement."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import shutil
import struct
import subprocess
import sys
from pathlib import Path

import attest_build as build
from attest_build import _MEASUREMENT_SHA256

sys.path.insert(0, str(build._ROOT.parents[3] / "src"))
from mirage.io_reader import read_file_bytes

# The complete 55 DeepGEMM + 802 CUTLASS/CuTe inventory, independently checked
# against both projections' pinned sources. Only the one admitted header changes.
_BASE_HEADERS_SHA256 = "6218bf31d9f712b132c3b5afa54f63f36095eebfb6d5a5129a0bed371622de54"
_CORRECTED_HEADERS_SHA256 = "a386a86948969abb1f303555af05e580eb6901de31023296e54b87650a870538"


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def check_build_artifacts(directory: Path, tokens: int = 1):
    """Bind this numerical run to admitted cubins; not a linker/command trace."""
    if isinstance(tokens, bool) or tokens not in (1, 2):
        raise ValueError("QKV build token count must be 1 or 2")
    measured_raw = read_file_bytes(build._MEASUREMENT)
    if digest(measured_raw) != _MEASUREMENT_SHA256:
        raise ValueError("QKV frozen build measurement differs")
    measured = json.loads(measured_raw)
    accepted_m2 = None
    if tokens == 2:
        accepted_raw = read_file_bytes(build._M2_ACCEPTANCE)
        if digest(accepted_raw) != build._M2_ACCEPTANCE_SHA256:
            raise ValueError("QKV M=2 acceptance evidence differs")
        accepted_m2 = json.loads(accepted_raw)
    result = {}
    for kind in ("gemm", "reduce", "quant"):
        source_tokens = 1 if kind == "reduce" else tokens
        artifact = kind if source_tokens == 1 else f"{kind}_m2"
        encoded = read_file_bytes(directory / f"qkv_a_{artifact}_build.json")
        row = json.loads(encoded)
        cubin = read_file_bytes(directory / f"qkv_a_{artifact}.cubin")
        correction = row.get("header_override")
        if source_tokens == 2 and kind == "gemm" and correction is None:
            raise ValueError("QKV M=2 GEMM requires the admitted header override")
        if correction is not None:
            if kind != "gemm":
                raise ValueError("QKV only GEMM may carry a header override")
            sys.path.insert(0, str(build._ROOT.parent / "tools"))
            import sm120_stage_release_override as policy

            if build.aot.canonical_json(correction) != build.aot.canonical_json(policy.expected_provenance()):
                raise ValueError("QKV header override provenance differs")
        if kind == "quant" and source_tokens == 1:
            source = build._ROOT.parent / "cuda/shared_m1_glue.cu"
            source_sha, symbols = build._QUANT_SOURCE_SHA256, list(build._QUANT_SYMBOLS)
        elif kind == "quant":
            source = build._ROOT / "cuda/quant_m2.cu"
            source_sha, symbols = build._M2_QUANT_SOURCE_SHA256, list(build._M2_QUANT_SYMBOLS)
        elif kind == "gemm" and source_tokens == 2:
            source = build._ROOT / "cuda/gemm_m2.cu"
            source_sha = accepted_m2["generated"]["gemm_source_sha256"]
            symbols = [accepted_m2["generated"]["gemm_entry_symbol"]]
        else:
            source = build._ROOT / "cuda" / f"{kind}_m1.cu"
            kernel = measured["jit_artifacts"][0 if kind == "gemm" else 1]
            source_sha, symbols = kernel["source"]["sha256"], kernel["entry_symbols"]
        if digest(read_file_bytes(source)) != source_sha:
            raise ValueError("QKV native source differs")
        fields = {
            "schema_version": 1, "kind": "qkv-a-private-module-build", "module": kind,
            "measurement_sha256": _MEASUREMENT_SHA256 if source_tokens == 1
            else build._M2_ACCEPTANCE_SHA256,
            "source_sha256": source_sha,
            "cubin_sha256": digest(cubin), "cubin_bytes": len(cubin),
            "compiler_version": "13.0.88", "entry_symbols": symbols,
            "binary": {"elf_arch": "sm_120", "embedded_ptx": False},
            "cutlass": None if kind == "quant" else {
                "revision": build._CUTLASS_REVISION,
                "header_files": 802,
                "headers_sha256": build._CUTLASS_HEADERS_SHA256,
            },
            "compiler_command_observed_by_attester": False,
            "build_policy": None if kind != "gemm" else {
                "added_nvcc_flag": "--frandom-seed=" + (
                    "0x044b371" if source_tokens == 1 else "0xcd5ff8a"
                ),
                "resolved_source_path": str(source.resolve()),
                "same_resolved_source_path_required_for_repeated_builds": True,
                "compiler_command_observed_by_attester": False,
                "original_measurement_cubin_byte_identity_required": False,
                "original_oracle_changed": False,
            },
            "helper_source_sha256": digest(read_file_bytes(Path(build.aot.__file__))),
            "attester_source_sha256": digest(read_file_bytes(Path(build.__file__))),
            "base_header_hashes_sha256": None if kind == "quant" else _BASE_HEADERS_SHA256,
            "native_header_hashes_sha256": None if kind == "quant" else (
                _CORRECTED_HEADERS_SHA256 if correction is not None else _BASE_HEADERS_SHA256),
            "numerical_acceptance": False,
        }
        if source_tokens == 2:
            fields.update(
                tokens=2,
                header_inventory_measurement_sha256=(
                    _MEASUREMENT_SHA256 if kind != "quant" else None
                ),
            )
        for key, expected in fields.items():
            if build.aot.canonical_json(row.get(key)) != build.aot.canonical_json(expected):
                raise ValueError(f"QKV {kind} build {key} differs")
        if (not cubin or not isinstance(row.get("compiler_sha256"), str)
                or re.fullmatch(r"[0-9a-f]{64}", row["compiler_sha256"]) is None):
            raise ValueError("QKV empty cubin or invalid compiler identity")
        result[kind] = {"attestation_sha256": digest(encoded), "attestation": row}
    return result


def check_result(raw: bytes, expected: dict[str, bytes], tokens: int = 1):
    if isinstance(tokens, bool) or tokens not in (1, 2):
        raise ValueError("QKV result token count must be 1 or 2")
    if tokens == 1:
        workspace_bytes, input_bytes = 32768, 6144
        scale_offset, combined_offset, scratch_offset = 6144, 6400, 11776
        scratch_bytes, gaps = 20992, ((6336, 6400), (11648, 11776))
    else:
        workspace_bytes, input_bytes = 65024, 12288
        scale_offset, combined_offset, scratch_offset = 12288, 12544, 23040
        scratch_bytes, gaps = 41984, ((12480, 12544),)
    qkv_bytes = tokens * 5248
    if len(raw) != workspace_bytes + qkv_bytes:
        raise ValueError("QKV probe result length differs")
    for begin, end in gaps:
        if raw[begin:end] != b"\xa5" * (end - begin):
            raise ValueError("QKV workspace alignment gap was overwritten")
    pieces = {
        "input_fp8": raw[:input_bytes],
        "input_scale": raw[scale_offset : scale_offset + 192],
        "qkv_output": raw[combined_offset : combined_offset + qkv_bytes],
        "split_k_partials": raw[scratch_offset : scratch_offset + scratch_bytes],
        "split_outputs": raw[workspace_bytes:],
    }
    for role in ("input_fp8", "input_scale", "qkv_output"):
        if pieces[role] != expected[role]:
            raise ValueError(f"QKV native {role} is not byte-exact")
    component_offsets = (0, 4096, 5120)
    component_bytes = (4096, 1024, 128)
    expected_split = b"".join(
        expected["qkv_output"][token * 5248 + offset : token * 5248 + offset + width]
        for offset, width in zip(component_offsets, component_bytes)
        for token in range(tokens)
    )
    if pieces["split_outputs"] != expected_split:
        raise ValueError("QKV separate output rows differ")
    if (
        "split_k_partials" in expected
        and pieces["split_k_partials"] != expected["split_k_partials"]
    ):
        raise ValueError(
            "QKV native split-K intermediate differs from independent Oracle"
        )
    if not all(
        math.isfinite(value[0])
        for value in struct.iter_unpack("<f", pieces["split_k_partials"])
    ):
        raise ValueError("QKV split-K partial is nonfinite")
    if any(
        (value[0] & 0x7F80) == 0x7F80
        for value in struct.iter_unpack("<H", pieces["qkv_output"])
    ):
        raise ValueError("QKV BF16 output is nonfinite")
    return {
        "result_sha256": digest(raw),
        "raw_artifacts": {
            name: {"bytes": len(value), "sha256": digest(value)}
            for name, value in pieces.items()
        },
        "combined_bf16_exact_elements": tokens * 2624,
        "split_output_exact_elements": [tokens * width for width in (2048, 512, 64)],
        "fp8_and_full_192_byte_scale_exact": True,
        "split_k_partials_finite": True,
        "split_k_partials_independent_oracle": "split_k_partials" in expected,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("measurement", "probe", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--tokens", type=int, choices=(1, 2), default=1)
    parser.add_argument("--memcheck", action="store_true")
    parser.add_argument("--build-dir", type=Path, help="defaults to the probe's directory")
    parser.add_argument("--expected-measurement-sha256")
    args = parser.parse_args()
    build_dir = args.build_dir or args.probe.parent
    builds = check_build_artifacts(build_dir, args.tokens)
    measured_raw = (args.measurement / "measurement.json").read_bytes()
    measurement_sha256 = digest(measured_raw)
    expected_measurement_sha256 = args.expected_measurement_sha256
    accepted_m2 = None
    if args.tokens == 1:
        expected_measurement_sha256 = expected_measurement_sha256 or _MEASUREMENT_SHA256
        if measurement_sha256 != expected_measurement_sha256:
            raise ValueError("QKV native measurement root differs")
    else:
        accepted_raw = read_file_bytes(build._M2_ACCEPTANCE)
        if digest(accepted_raw) != build._M2_ACCEPTANCE_SHA256:
            raise ValueError("QKV M=2 acceptance evidence differs")
        accepted_m2 = json.loads(accepted_raw)
        accepted_measurements = {
            row["measurement_sha256"] for row in accepted_m2["fresh_runs"]
        }
        if measurement_sha256 not in accepted_measurements or (
            expected_measurement_sha256 is not None
            and measurement_sha256 != expected_measurement_sha256
        ):
            raise ValueError("QKV M=2 measurement is not an accepted fresh run")
    measured = json.loads(measured_raw)
    if measured.get("tokens", 1) != args.tokens:
        raise ValueError("QKV measurement token count differs")
    expected = {}
    roles = [
        "norm_output",
        "weight",
        "weight_scale",
        "input_fp8",
        "input_scale",
        "qkv_output",
    ]
    if measured.get("split_k_capture", {}).get("enabled"):
        if (
            measured["split_k_capture"]
            != {
                "allocation_lifetime_extended": True,
                "arithmetic_modified": False,
                "capture_cloned": False,
                "enabled": True,
                "observer": "TorchDispatchMode:aten.empty.memory_format",
                "retained_allocation_count": 1,
            }
            or measured["observed_jit"]["split_k"] != 2
        ):
            raise ValueError("QKV split-K capture contract differs")
        roles.append("split_k_partials")
    for role in roles:
        artifact = measured["raw_artifacts"][role]
        # The receipt is hash-bound, nevertheless keep this tool's input surface
        # to flat raw artifacts. It is not another Package parser.
        if artifact["file"] != role + ".bin":
            raise ValueError("unexpected QKV raw artifact path")
        path = args.measurement / artifact["file"]
        if path.is_symlink() or not path.is_file():
            raise ValueError("QKV raw input is not a regular file")
        raw = path.read_bytes()
        if len(raw) != artifact["bytes"] or digest(raw) != artifact["sha256"]:
            raise ValueError(f"QKV measured {role} differs")
        if args.tokens == 2:
            accepted_artifact = accepted_m2["raw_artifacts"][role]
            if {
                "bytes": len(raw), "sha256": digest(raw)
            } != accepted_artifact:
                raise ValueError(f"QKV M=2 accepted {role} differs")
        expected[role] = raw
    probe_sha = digest(args.probe.read_bytes())
    args.output.mkdir(parents=False, exist_ok=False)
    command = [str(args.probe.resolve(strict=True))]
    if args.tokens == 2:
        command += ["--tokens", "2"]
    memcheck = None
    if args.memcheck:
        executable = shutil.which("compute-sanitizer")
        if executable is None:
            raise ValueError("Compute Sanitizer is unavailable")
        memcheck = {
            "tool_sha256": digest(Path(executable).read_bytes()),
            "padding_bytes": 128,
        }
        command = [
            executable,
            "--tool",
            "memcheck",
            "--padding",
            "128",
            "--leak-check",
            "full",
            "--error-exitcode",
            "99",
            "--log-file",
            str(args.output.resolve() / "memcheck.log"),
            *command,
        ]
    run = subprocess.run(
        command,
        input=b"".join(
            expected[name] for name in ("norm_output", "weight", "weight_scale")
        ),
        capture_output=True,
        timeout=180,
        check=False,
    )
    (args.output / "stderr.log").write_bytes(run.stderr)
    if run.returncode:
        raise ValueError(f"QKV native probe failed with exit {run.returncode}")
    if args.memcheck:
        log = (args.output / "memcheck.log").read_bytes()
        if sorted(re.findall(rb"(?m)^========= (ERROR|LEAK) SUMMARY: (.*)$", log)) != [
            (b"ERROR", b"0 errors"), (b"LEAK", b"0 bytes leaked in 0 allocations")
        ]:
            raise ValueError("QKV memcheck did not report unique zero-error/zero-leak summaries")
        memcheck["log_sha256"] = digest(log)
    if digest(args.probe.read_bytes()) != probe_sha:
        raise ValueError("QKV probe binary changed during acceptance")
    if check_build_artifacts(build_dir, args.tokens) != builds:
        raise ValueError("QKV build artifacts changed during acceptance")
    result = check_result(run.stdout, expected, args.tokens)
    (args.output / "native.bin").write_bytes(run.stdout)
    result.update(
        {
            "schema_version": 1,
            "measurement_sha256": measurement_sha256,
            "probe_sha256": probe_sha,
            "verifier_sha256": digest(Path(__file__).read_bytes()),
            "build_artifacts": builds,
            "build_command_observed": False,
            "embedded_cubin_linkage_verified_by_this_tool": False,
            "workspace_bytes": 32768 if args.tokens == 1 else 65024,
            "workspace_alignment": 256,
            "interleaved_launches": 100,
            "instances": 2,
            "readonly_and_guard_checks": True,
            "scope": "isolated measured QKV-A, not ModelRuntime or a complete layer",
            "device_memcheck": args.memcheck,
            "compute_sanitizer": memcheck,
            "launch_allocation_trace": False,
        }
    )
    if args.tokens == 2:
        result.update(
            tokens=2,
            m2_acceptance_sha256=build._M2_ACCEPTANCE_SHA256,
        )
    temporary = args.output / ".receipt.json.tmp"
    temporary.write_text(
        json.dumps(result, sort_keys=True, indent=2) + "\n"
    )
    # Last fallible step: no stdout write can turn a published pass into failure.
    temporary.replace(args.output / "receipt.json")


if __name__ == "__main__":
    main()
