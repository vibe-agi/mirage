"""Main offline consumer of integrated Dense Plugin builds and real Package bytes.

Does not qualify a complete layer. The original formal receipt is historical;
this consumer binds the newer root builds without rewriting that evidence.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parents[3]
sys.path[:0] = [str(REPO / "src"), str(REPO / "runtime/experiments/glm_moe_dsa")]
import attest_build as build
import verify_resident_operand_oracle as oracle

from mirage.io_reader import read_file_bytes

NVCC_SHA = "fbb111f057786ddd10ba723d993cc7dd43abf978b6baa32fedd3c9d806dc79e1"
ATTESTER_SHA = "109787bdbd59de6a19aa871f0b0ec58c1f1b16bedc25a6a495e8d8a95a61dc5f"
AOT_SHA = "e15f2f924e1b40e8637a56932b1a93cf28ea33c81276b26c5ca59b226700e380"
MODEL_SHA = "53ac677ca1087e0d546ae1a762f6f49c244e6214ef6bcccef4630012e2f9d442"
REFERENCE_SHA = "9c52c225a345a3faf46fac47f093d702ee6e5cd786087440502665e6508c773e"


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def require(condition, label):
    if not condition:
        raise ValueError(label)


def validate_module_record(record, expected_admission, cubin):
    """Accept only the complete reviewed offline module contract, not a subset."""
    expected = {
        **expected_admission,
        "schema_version": 1,
        "kind": "dense-ffn-native-module-build",
        "compiler_version": "13.0.88",
        "compiler_sha256": NVCC_SHA,
        "cubin_sha256": sha(cubin),
        "cubin_bytes": len(cubin),
        "binary": {"elf_arch": "sm_120", "embedded_ptx": False},
        "attester_sha256": ATTESTER_SHA,
        "aot_helper_sha256": AOT_SHA,
        "numerical_acceptance": False,
        "compiler_command_observed": False,
        "build_seed": {"gate_up": "0xffd68a7", "down": "0xb2788c8"}.get(
            expected_admission["module"]
        ),
    }
    require(
        build.aot.canonical_json(record) == build.aot.canonical_json(expected),
        "complete Dense module attestation differs",
    )


def verify(args):
    require(
        not args.output.exists() and not args.output.is_symlink(),
        "output must be fresh",
    )
    require(
        sha(read_file_bytes(Path(build.__file__))) == ATTESTER_SHA,
        "current Dense attester differs",
    )
    require(
        sha(read_file_bytes(Path(build.aot.__file__))) == AOT_SHA,
        "current AOT helper differs",
    )
    source_pins = {
        "src/plugin.cpp": "5cf4756e15fa15dee07d25a033afe9cb306785bac31a33ee9077d9a0fd774e71",
        "tools/native_probe.cpp": sha(read_file_bytes(ROOT / "tools/native_probe.cpp")),
        "CMakeLists.txt": sha(read_file_bytes(ROOT / "CMakeLists.txt")),
    }
    for name, digest in source_pins.items():
        require(sha(read_file_bytes(ROOT / name)) == digest, "Dense source changed")
    encoded = read_file_bytes(args.reference / "measurement.json")
    require(sha(encoded) == REFERENCE_SHA, "original Dense reference differs")
    reference = json.loads(encoded)
    raws = {}
    for role, row in reference["raw_artifacts"].items():
        require(row["file"] == role + ".bin", "invalid reference path")
        raw = read_file_bytes(args.reference / row["file"])
        require(
            len(raw) == row["bytes"] and sha(raw) == row["sha256"],
            "original Dense raw artifact differs",
        )
        raws[role] = raw
    expected = bytearray([0xA5]) * 92928
    for offset, role in (
        (0, "gate_up_input_fp8"),
        (6144, "gate_up_full_scale"),
        (6400, "gate_up_output"),
        (55552, "activation_output"),
        (80128, "down_input_fp8"),
        (92416, "down_full_scale"),
    ):
        expected[offset : offset + len(raws[role])] = raws[role]
    expected = bytes(expected) + raws["mlp_output"]
    require(len(expected) == 105216, "complete Dense result footprint differs")
    # Close the retained-FD final check BEFORE any CUDA child or success marker.
    with oracle._verified_package(args.package, MODEL_SHA) as (_, read):
        weights = []
        for role, suffix in (
            ("gate_up_weight", "gate_up.weight"),
            ("gate_up_scale", "gate_up.inverse_scale"),
            ("down_weight", "down.weight"),
            ("down_scale", "down.inverse_scale"),
        ):
            raw = read("resident.layer.0.dense." + suffix)
            require(raw == raws[role], "actual Package operand differs from native")
            weights.append(raw)
        payload = raws["input_bf16"] + b"".join(weights)
        require(len(payload) == 228274176, "Dense input footprint differs")
    modules_by_build = {}
    for mode, path in (("release", args.release), ("sanitized", args.sanitized)):
        records = {}
        for module in build.SOURCES:
            source = (
                ROOT.parent / "cuda/shared_m1_glue.cu"
                if module == "quant"
                else ROOT / "cuda" / (module + "_m1.cu")
            )
            overlay = (
                path / "stage-release-override"
                if module in ("gate_up", "down")
                else None
            )
            admission = build.admit(module, source, args.include_root, overlay)
            cubin_path = path / ("dense_" + module + ".cubin")
            cubin = read_file_bytes(cubin_path)
            proof_raw = read_file_bytes(path / ("dense_" + module + "_build.json"))
            proof = json.loads(proof_raw)
            validate_module_record(proof, admission, cubin)
            require(
                build.aot.inspect_single_elf_no_ptx(args.cuda_root, cubin_path)
                == proof["binary"],
                "actual Dense ELF differs",
            )
            require(
                sorted(build.aot.kernel_entry_symbols(args.cuda_root, cubin_path))
                == sorted(proof["entry_symbols"]),
                "actual Dense entries differ",
            )
            original = read_file_bytes(
                args.original_release / ("dense_" + module + ".cubin")
            )
            require(cubin == original, "integrated cubin differs from formal candidate")
            records[module] = {
                "attestation_sha256": sha(proof_raw),
                "attestation": proof,
            }
        modules_by_build[mode] = records
    args.output.mkdir()
    rows = []
    for mode, memory_check in (
        ("release", False),
        ("sanitized", False),
        ("release", True),
    ):
        path = args.release if mode == "release" else args.sanitized
        binary = path / "mirage_glm_moe_dsa_dense_ffn_native_probe"
        destination = args.output / (mode + ("-memcheck" if memory_check else ""))
        destination.mkdir()
        command = [str(binary)]
        if memory_check:
            command = [
                str(args.memcheck),
                "--tool",
                "memcheck",
                "--padding",
                "128",
                "--leak-check",
                "full",
                "--error-exitcode",
                "99",
                "--log-file",
                str(destination / "memcheck.log"),
                *command,
            ]
        print("START", mode, "memcheck=" + str(memory_check), flush=True)
        child = subprocess.run(
            command, input=payload, capture_output=True, timeout=300, check=False
        )
        (destination / "native.bin").write_bytes(child.stdout)
        (destination / "stderr.log").write_bytes(child.stderr)
        row = {
            "mode": mode,
            "memcheck": memory_check,
            "returncode": child.returncode,
            "result_bytes": len(child.stdout),
            "result_sha256": sha(child.stdout),
            "binary_sha256": sha(read_file_bytes(binary)),
            "modules": modules_by_build[mode],
            "all_intermediates_outputs_and_padding_byte_exact": child.stdout
            == expected,
            "passed": child.returncode == 0 and child.stdout == expected,
        }
        if memory_check:
            log = read_file_bytes(destination / "memcheck.log")
            row["zero_errors_and_leaks"] = sorted(
                re.findall(rb"(?m)^========= (ERROR|LEAK) SUMMARY: (.*)$", log)
            ) == [
                (b"ERROR", b"0 errors"),
                (b"LEAK", b"0 bytes leaked in 0 allocations"),
            ]
            row["memcheck_log_sha256"] = sha(log)
            row["passed"] &= row["zero_errors_and_leaks"]
        rows.append(row)
        require(row["passed"], "integrated Dense numerical/device gate failed")
        print(
            json.dumps(
                {k: row[k] for k in ("mode", "memcheck", "passed", "result_sha256")}
            ),
            flush=True,
        )
    for name, digest in source_pins.items():
        require(
            sha(read_file_bytes(ROOT / name)) == digest,
            "Dense source changed during gate",
        )
    oracle._atomic_json(
        args.output / "review.json",
        {
            "schema_version": 1,
            "kind": "mirage-main-integrated-dense-ffn-native-review",
            "reference_sha256": REFERENCE_SHA,
            "model_root_sha256": MODEL_SHA,
            "input_sha256": sha(payload),
            "expected_result_sha256": sha(expected),
            "workspace_bytes": 92928,
            "rows": rows,
            "source_sha256": source_pins,
            "main_gate_source_sha256": sha(read_file_bytes(Path(__file__))),
            "package_exit_check_completed_before_cuda": True,
            "workspace_declared_in_source_package": False,
            "compiler_sdk_dependency_closure_proven": False,
            "compiler_command_observed": False,
            "full_layer_qualified": False,
            "model_runtime_qualified": False,
            "source_reference_changed": False,
            "calls_per_allocation_mode": 50,
            "instances": 2,
            "allocation_modes": ["guarded", "exact"],
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "release",
        "sanitized",
        "original-release",
        "reference",
        "package",
        "include-root",
        "cuda-root",
        "memcheck",
        "output",
    ):
        parser.add_argument("--" + name, type=Path, required=True)
    try:
        verify(parser.parse_args())
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        print(str(error), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
