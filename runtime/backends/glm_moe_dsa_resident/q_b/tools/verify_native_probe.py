"""Isolated native q_b Plugin gate with actual retained Package W/SF operands."""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parents[3] / "experiments/glm_moe_dsa"))
import q_b_probe as capture
import indexer_q_b_probe as indexer_capture
import verify_latent_bmm_native as comparison

MEASUREMENT_SHA256 = "cf93a1520c0b19402db76f8f994567135616000219279c43ea7826c69afaf01b"
INDEXER_MEASUREMENT_SHA256 = "e95935099ef2f989f695f30490cb0dbb064887da221b6bd2f20ebde83a4523f5"
_INDEXER_CAPTURE_SHA256 = "24ce7358db9765e8569cef2d3c21e6f4aca821d9517e86ccc39faff44c67f8d0"
_Q_B_CAPTURE_SHA256 = "7af9da4470074d8521a148a9e5f0a23f1c093ea1f868d22a08350e5fc45a4eba"
_M1_HELPER_SHA256 = {
    "qkv_a_probe": "3a47d51044dd835408ecdbcb90ad82b8467adda0aa589db05d8efbe4be9a8e64",
    "aot_freeze_support": "e15f2f924e1b40e8637a56932b1a93cf28ea33c81276b26c5ca59b226700e380",
    "verify_resident_operand_oracle": "d4f34de21fc5416211dcce37cca899225a9b0e9f691f7389dcc44051109d35a9",
}
M2_MEASUREMENT_SHA256 = "c9c39ab39f39df468a645a6ff52983bacc4f0e0165b761704e0f755341913f39"
M2_INDEXER_MEASUREMENT_SHA256 = "617da99433b39d2876fea3b78b027b22aba0f107f6c2e2e7b06fc3dac1ae0ede"
_M2_MEASUREMENT_SHA256_BY_RUN = {
    "q_b-a": M2_MEASUREMENT_SHA256,
    "q_b-b": "bda15c6c424e22b29a80fa2c67ecba3b0286d09d51a433f3ebc7672d090316cb",
    "indexer_q_b-a": M2_INDEXER_MEASUREMENT_SHA256,
    "indexer_q_b-b": "2d68934e958bfc0667e8eaed9b6d5da43251666c404c24b4de7015201a95d8b3",
}
_BUILD_REFERENCE = _HERE.parents[4] / "reports/glm53-753b-plan-review/q-b-measurement.json"
MODEL_ROOT_SHA256 = "1a28dd005b11bb32729ced6d8ecd520f3f5f9ced6a31798202fb33e44a3a3ee4"
_COMPARISON_SHA256 = "5bc739f5a050164eaba316ca6436c865194206c63b78fef11a2d5ea33af47cfc"
_QUANT_SHA256 = "d77d109c71d985be4222d278eb687cb054a9fddf0e1c15eaad07581097c3cc03"
_M2_QUANT_SHA256 = "e5c963345a464228a35ce8d5916c08a0a507178a73861ffb410ed1658603fa7b"
# bytes, dtype, shape, original strides, storage bytes, storage offset. The
# logical Q slices still describe the original shared output storage.
_RAW_LAYOUTS = {
    "normalized_q_c": (4096, "torch.bfloat16", [1, 2048], [2048, 1], 4096, 0),
    "weight": (33554432, "torch.float8_e4m3fn", [16384, 2048], [2048, 1], 33554432, 0),
    "weight_scale": (262144, "torch.int32", [16384, 4], [1, 16384], 262144, 0),
    "input_fp8": (2048, "torch.float8_e4m3fn", [1, 2048], [2048, 1], 2048, 0),
    "oracle_input_scale": (52, "torch.int32", [1, 4], [1, 4], 52, 0),
    "candidate_input_scale": (64, "torch.int32", [1, 4], [1, 4], None, None),
    "q_output": (32768, "torch.bfloat16", [1, 64, 256], [16384, 256, 1], 32768, 0),
    "q_nope": (24576, "torch.bfloat16", [1, 64, 192], [16384, 256, 1], 32768, 0),
    "q_pe": (8192, "torch.bfloat16", [1, 64, 64], [16384, 256, 1], 32768, 192),
}
_INDEXER_RAW_LAYOUTS = {
    **{role: _RAW_LAYOUTS[role] for role in (
        "normalized_q_c", "input_fp8", "oracle_input_scale", "candidate_input_scale")},
    "weight": (8388608, "torch.float8_e4m3fn", [4096, 2048], [2048, 1], 8388608, 0),
    "weight_scale": (65536, "torch.int32", [4096, 4], [1, 4096], 65536, 0),
    "index_q": (8192, "torch.bfloat16", [1, 32, 128], [4096, 128, 1], 8192, 0),
}
_same = capture.common._same


def _layouts(indexer, tokens=1):
    if type(indexer) is not bool:
        raise ValueError("indexer must be an explicit bool")
    if type(tokens) is not int or tokens not in (1, 2):
        raise ValueError("tokens must be exactly 1 or 2")
    if tokens == 1:
        return _INDEXER_RAW_LAYOUTS if indexer else _RAW_LAYOUTS
    rows, heads, width = (4096, 32, 128) if indexer else (16384, 64, 256)
    layouts = {
        "normalized_q_c": (8192, "torch.bfloat16", [2, 2048], [2048, 1], 8192, 0),
        "weight": (rows * 2048, "torch.float8_e4m3fn", [rows, 2048], [2048, 1], rows * 2048, 0),
        "weight_scale": (rows * 16, "torch.int32", [rows, 4], [1, rows], rows * 16, 0),
        "input_fp8": (4096, "torch.float8_e4m3fn", [2, 2048], [2048, 1], 4096, 0),
        "oracle_input_scale": (56, "torch.int32", [2, 4], [1, 4], 56, 0),
        "candidate_input_scale": (64, "torch.int32", [2, 4], [1, 4], None, None),
        "index_q" if indexer else "q_output": (
            2 * heads * width * 2, "torch.bfloat16", [2, heads, width],
            [heads * width, width, 1], 2 * heads * width * 2, 0),
    }
    if not indexer:
        layouts.update({
            "q_nope": (49152, "torch.bfloat16", [2, 64, 192], [16384, 256, 1], 65536, 0),
            "q_pe": (16384, "torch.bfloat16", [2, 64, 64], [16384, 256, 1], 65536, 192),
        })
    return layouts


def _sources():
    paths = {name: _HERE.parent / name for name in (
        "src/plugin.cpp", "include/mirage/backends/glm_moe_dsa_resident/q_b_plugin.hpp",
        "tools/native_probe.cpp", "tools/verify_native_probe.py", "tools/attest_build.py",
        "cuda/gemm_m1.cu", "cuda/gemm_m2.cu", "cuda/quant_m2.cu",
        "../cuda/shared_m1_glue.cu", "CMakeLists.txt")}
    paths.update({module.__name__: Path(module.__file__) for module in (
        capture, indexer_capture, capture.common, comparison, comparison.operands, capture.aot)})
    return {name: comparison.digest(capture.read_regular(path, 4 * 1024 * 1024))
            for name, path in paths.items()}


def _inputs(measurement, measured, package, read, *, indexer=False, tokens=1):
    layouts = _layouts(indexer, tokens)
    _same(package["verification"], measured["package_verification"], "q_b complete Package verification")
    identity = package["verification"]["identity"]
    for key, expected in {"model_id": "zai-org/GLM-5.3", "revision": "187fb9fff6319062325ff825627ef6db084d9bc6",
                          "target_sm": "sm_121", "compute_dtype": "bf16", "checkpoint_storage_dtype": "fp8",
                          "accumulation_dtype": "fp32", "kernel_plugin_abi": 1}.items():
        _same(identity.get(key), expected, "q_b Target " + key)
    _same(sorted(measured["raw_artifacts"]), sorted(layouts), "q_b exact raw roles")
    payloads = {}
    for role, (size, dtype, shape, strides, storage, offset) in layouts.items():
        row = measured["raw_artifacts"][role]
        fields = {"role": role, "file": role + ".bin", "bytes": size, "dtype": dtype,
                  "shape": shape, "element_strides": strides}
        if role == "candidate_input_scale":
            fields.update(prepared_not_observed=True, mathematical_bytes=tokens * 16,
                          padding_bytes=(4 - tokens) * 16,
                          all_padding_zero=True, uploaded_to_oracle=False)
        else:
            fields.update(device="cuda:0", storage_bytes=storage, storage_offset=offset,
                          finite=None if dtype == "torch.int32" else True,
                          byte_order="logical-contiguous" if role in ("q_nope", "q_pe") else "physical-storage")
        for key, expected in fields.items():
            _same(row.get(key), expected, f"q_b {role} {key}")
        payload = capture.read_regular(measurement / row["file"], size)
        _same([len(payload), comparison.digest(payload)], [size, row["sha256"]], "q_b raw " + role)
        payloads[role] = payload
    _same(capture.prepare_candidate_scale(payloads["oracle_input_scale"], tokens) == payloads["candidate_input_scale"],
          True, "q_b independent 64B scale candidate")
    for role, start, length in (() if indexer else (("q_nope", 0, 384), ("q_pe", 384, 128))):
        split = b"".join(
            payloads["q_output"][token * 32768 + head * 512 + start:
                                  token * 32768 + head * 512 + start + length]
            for token in range(tokens) for head in range(64))
        _same(split == payloads[role], True, "q_b full-Q/split bytes " + role)
    norm = measured["norm_input_binding"]
    if tokens == 1:
        _same(norm["receipt_sha256"], capture._NORM_RECEIPT_SHA256, "q_b bound Norm receipt")
        for key in ("role", "file", "bytes", "dtype", "shape", "element_strides", "storage_offset", "storage_bytes", "finite", "sha256"):
            _same(norm["artifact"][key], measured["raw_artifacts"]["normalized_q_c"][key], "q_b bound Norm " + key)
    else:
        if norm.get("receipt_sha256") not in capture._M2_NORM_RECEIPT_SHA256:
            raise ValueError("q_b M2 bound Norm receipt differs")
        for key, expected in {
            "bytes": 8192, "dtype": "BF16", "file": "normalized-q-c.bin",
            "shape": [2, 2048], "element_strides": [2048, 1],
            "sha256": measured["raw_artifacts"]["normalized_q_c"]["sha256"],
        }.items():
            _same(norm["artifact"].get(key), expected, "q_b M2 bound Norm " + key)
        _same(norm.get("expected_model_root_sha256"), MODEL_ROOT_SHA256, "q_b M2 Norm Package")
        _same(norm.get("physical_view"), {"element_strides": [2048, 1],
                                            "storage_bytes": 8192, "storage_offset": 0},
              "q_b M2 Norm physical view")
    normalized = payloads["normalized_q_c"]
    if any((normalized[i] | normalized[i + 1] << 8) & 0x7F80 == 0x7F80 for i in range(0, len(normalized), 2)):
        raise ValueError("q_b normalized input is nonfinite")
    selected, actual = {}, {}
    _same(sorted(measured["package_reads"]), ["weight", "weight_scale"], "q_b Package read roles")
    for role, suffix, dtype, width in (("weight", "weight", "fp8_e4m3", 1),
                                        ("weight_scale", "inverse_scale", "int32", 4)):
        view_id = ("resident.layer.0.indexer.q_b." if indexer else "resident.layer.0.q_b.") + suffix
        matches = [view for view in package["views"] if view["view_id"] == view_id]
        if len(matches) != 1:
            raise ValueError("q_b requires one actual Package " + role)
        view = matches[0]
        size, _, shape, strides, _, _ = layouts[role]
        for key, expected in {"dtype": dtype, "element_bytes": width, "shape": shape,
                              "element_strides": strides, "bytes": size, "length": size}.items():
            _same(view[key], expected, f"q_b Package {role} {key}")
        # Always upload the actual retained range, never the Oracle weight copy.
        actual[role] = read(view_id)
        _same(actual[role] == payloads[role], True, "q_b Package/finalizer bytes " + role)
        selected[role] = {"view": view, "view_relative_offset": 0, "read_bytes": len(actual[role]),
                          "raw_sha256": comparison.digest(actual[role])}
        _same(selected[role], measured["package_reads"][role], "q_b complete bound view " + role)
    return normalized + actual["weight"] + actual["weight_scale"], payloads, selected


def _build_artifacts(build_dir, measured, sources, *, tokens=1):
    encoded_m1 = capture.read_regular(_BUILD_REFERENCE, 8 * 1024 * 1024)
    _same(comparison.digest(encoded_m1), MEASUREMENT_SHA256, "q_b frozen M1 build measurement")
    measured_m1 = json.loads(encoded_m1)
    measured_for_tokens = measured_m1 if tokens == 1 else measured
    gemm_source = f"cuda/gemm_m{tokens}.cu"
    quant_source = "../cuda/shared_m1_glue.cu" if tokens == 1 else "cuda/quant_m2.cu"
    _same(sources[gemm_source], measured_for_tokens["jit_artifacts"][0]["source"]["sha256"],
          f"q_b measured M{tokens} GEMM source")
    _same(sources[quant_source], _QUANT_SHA256 if tokens == 1 else _M2_QUANT_SHA256,
          f"q_b native M{tokens} quant source")
    specs = [("gemm", "gemm", measured_m1, "cuda/gemm_m1.cu", MEASUREMENT_SHA256),
             ("quant", "quant", measured_m1, "../cuda/shared_m1_glue.cu", MEASUREMENT_SHA256)]
    if tokens == 2:
        specs += [("gemm_m2", "gemm", measured, "cuda/gemm_m2.cu", M2_MEASUREMENT_SHA256),
                  ("quant_m2", "quant", measured, "cuda/quant_m2.cu", M2_MEASUREMENT_SHA256)]
    results = {}
    for result_name, module, source_measurement, source_name, build_measurement_sha in specs:
        encoded = capture.read_regular(build_dir / ("q_b_" + result_name + "_build.json"), 1024 * 1024)
        row = json.loads(encoded)
        if module != "gemm" and row.get("header_override") is not None:
            raise ValueError("q_b quant cannot carry a GEMM header override")
        base_headers = {**source_measurement["jit_header_sha256"],
                        **source_measurement["jit_cutlass"]["header_files"]}
        effective_headers = dict(base_headers)
        if row.get("header_override") is not None:
            sys.path.insert(0, str(_HERE.parents[1] / "tools"))
            import sm120_stage_release_override as correction

            _same(row["header_override"], correction.expected_provenance(), "q_b authorized header override")
            effective_headers[correction.HEADER.as_posix()] = correction.MODIFIED_SHA256
        cubin = capture.read_regular(build_dir / ("q_b_" + result_name + ".cubin"), 8 * 1024 * 1024)
        quant_symbols = (["mirage_glm_q_b_quantize_hidden_m2"] if result_name == "quant_m2" else
                         ["mirage_glm_shared_add_m1", "mirage_glm_shared_quantize_hidden_m1",
                          "mirage_glm_shared_swiglu_quantize_m1"])
        fields = {
            "schema_version": 1, "kind": "q-b-private-module-build", "module": module,
            "measurement_sha256": build_measurement_sha, "source_sha256": sources[source_name],
            "cubin_sha256": comparison.digest(cubin), "cubin_bytes": len(cubin),
            "compiler_version": "13.0.88", "binary": {"elf_arch": "sm_120", "embedded_ptx": False},
            "helper_source_sha256": sources["aot_freeze_support"],
            "attester_source_sha256": sources["tools/attest_build.py"], "numerical_acceptance": False,
            "entry_symbols": source_measurement["jit_artifacts"][0]["entry_symbols"] if module == "gemm" else quant_symbols,
            "native_header_hashes_sha256": comparison.digest(capture.aot.canonical_json(
                effective_headers)) if module == "gemm" else None,
            "base_header_hashes_sha256": comparison.digest(capture.aot.canonical_json(
                base_headers)) if module == "gemm" else None,
        }
        for key, expected in fields.items():
            _same(row.get(key), expected, f"q_b {result_name} build {key}")
        if result_name.endswith("_m2"):
            _same(row.get("tokens"), 2, f"q_b {result_name} build tokens")
            _same(row.get("measurement_sha256_by_run"), _M2_MEASUREMENT_SHA256_BY_RUN,
                  f"q_b {result_name} repeated measurements")
        if not cubin or not isinstance(row.get("compiler_sha256"), str) or re.fullmatch(r"[0-9a-f]{64}", row["compiler_sha256"]) is None:
            raise ValueError("q_b module bytes/compiler identity missing")
        results[result_name] = {"attestation_sha256": comparison.digest(encoded), "attestation": row}
    return results


def check_result(raw: bytes, reference: dict[str, bytes], *, indexer=False, tokens=1) -> dict:
    layouts = _layouts(indexer, tokens)
    output_role = "index_q" if indexer else "q_output"
    output_bytes = layouts[output_role][0]
    workspace_bytes = tokens * 2048 + 64
    oracle_scale_bytes = 48 + tokens * 4
    if (len(raw) != workspace_bytes + output_bytes or len(reference["input_fp8"]) != tokens * 2048
            or len(reference["oracle_input_scale"]) != oracle_scale_bytes or output_role not in reference
            or len(reference[output_role]) != output_bytes):
        raise ValueError("q_b probe/reference length differs")
    scale = capture.prepare_candidate_scale(reference["oracle_input_scale"], tokens)
    pieces = {"input_fp8": raw[:tokens * 2048],
              "input_scale": raw[tokens * 2048:workspace_bytes],
              output_role: raw[workspace_bytes:]}
    metrics = {
        name: {"bitwise_equal": pieces[name] == expected, "gate_passed": pieces[name] == expected}
        for name, expected in (("input_fp8", reference["input_fp8"]), ("input_scale", scale))
    }
    metrics[output_role] = comparison._metrics(pieces[output_role], reference[output_role])
    if tokens == 2:
        metrics[output_role]["gate_passed"] = (
            metrics[output_role]["all_finite"] and metrics[output_role]["bitwise_equal"])
    gates = {"quantized_input_byte_exact": True, "complete_64_byte_scale_exact": True,
             "q_all_finite": True, "q_bitwise_equality_required": tokens == 2}
    if tokens == 1:
        gates.update(q_cosine_similarity_min=0.9999, q_normalized_rmse_max=0.01)
    return {
        "numerical_gate_passed": all(row["gate_passed"] for row in metrics.values()),
        "comparisons": metrics,
        "gates": gates,
        "result_sha256": comparison.digest(raw),
        "raw_artifacts": {name: {"bytes": len(value), "sha256": comparison.digest(value)}
                          for name, value in pieces.items()},
    }


def run(measurement: Path, package_root: Path, probe: Path, output: Path, *, build_dir: Path,
        expected_measurement_sha256: str | None = None,
        expected_model_root_sha256: str = MODEL_ROOT_SHA256, memcheck: bool = False,
        indexer: bool = False, tokens: int = 1) -> None:
    _layouts(indexer, tokens)
    if expected_measurement_sha256 is None:
        expected_measurement_sha256 = {
            (False, 1): MEASUREMENT_SHA256, (True, 1): INDEXER_MEASUREMENT_SHA256,
            (False, 2): M2_MEASUREMENT_SHA256, (True, 2): M2_INDEXER_MEASUREMENT_SHA256,
        }[(indexer, tokens)]
    if output.exists() or output.is_symlink():
        raise ValueError("output already exists")
    staging = Path(tempfile.mkdtemp(prefix=".q-b-native-", dir=output.parent))
    try:
        raw = capture.read_regular(measurement / "measurement.json", 8 * 1024 * 1024)
        _same(comparison.digest(raw), expected_measurement_sha256, "q_b external measurement SHA")
        measured = json.loads(raw)
        for key, expected in {"measurement_completed": True, "worker_execution_completed": True,
                              "full_layer_execution": False, "parity_verified": False, "aot_bundle": False,
                              "native_finalized_operands_byte_exact": True, "readonly_operands_unchanged": True,
                              "deepgemm_pdl": False, "expected_model_root_sha256": expected_model_root_sha256}.items():
            _same(measured.get(key), expected, "q_b measurement " + key)
        _same(measured.get("tokens"), None if tokens == 1 else 2, "q_b measurement tokens")
        for key, expected in {"oracle_span_bytes": 48 + tokens * 4,
                              "oracle_scale_storage_modified": False,
                              "candidate_prepared_bytes": 64,
                              "candidate_padding_bytes": (4 - tokens) * 16,
                              "candidate_scale_used_by_oracle": False}.items():
            _same(measured["quant"][key], expected, "q_b Oracle quant " + key)
        profile = measured["worker_reference_profile"]
        _same(profile["full_layer_qualified"], False, "q_b reference qualification scope")
        for key, expected in {"compute_capability": [12, 1], "dtype": "torch.bfloat16",
                              "float32_matmul_precision": "highest", "cuda_matmul_allow_tf32": False,
                              "cuda_matmul_allow_bf16_reduced_precision_reduction": True,
                              "deep_gemm.get_pdl": False}.items():
            _same(profile["runtime"][key], expected, "q_b reference runtime " + key)
        sources = _sources()
        _same(sources["verify_latent_bmm_native"], _COMPARISON_SHA256, "q_b comparison helper")
        capture_source = "indexer_q_b_probe" if indexer else "q_b_probe"
        expected_capture_source = (sources[capture_source] if tokens == 2 else
                                   (_INDEXER_CAPTURE_SHA256 if indexer else _Q_B_CAPTURE_SHA256))
        _same(measured["probe_source_sha256"], expected_capture_source, "q_b capture source")
        for name in ("qkv_a_probe", "aot_freeze_support", "verify_resident_operand_oracle"):
            measured_name = name + ".py" if indexer and name != "aot_freeze_support" else name
            expected_helper = sources[name] if tokens == 2 else _M1_HELPER_SHA256[name]
            _same(measured["helper_source_sha256"][measured_name], expected_helper,
                  "q_b helper " + name)
        builds = _build_artifacts(build_dir, measured, sources, tokens=tokens)
        probe_sha = comparison.digest(capture.read_regular(probe, 128 * 1024 * 1024))
        command = [str(probe.resolve(strict=True))]
        if indexer:
            command.append("--indexer")
        if tokens == 2:
            command.extend(("--tokens", "2"))
        sanitizer = None
        if memcheck:
            executable = shutil.which("compute-sanitizer")
            if executable is None:
                raise ValueError("Compute Sanitizer is unavailable")
            # Resolve the installed tool, then hash and execute that same file.
            # Package, measurement and build inputs still reject symlinks.
            executable = str(Path(executable).resolve(strict=True))
            sanitizer = {"resolved_tool": executable,
                         "tool_sha256": comparison.digest(capture.read_regular(Path(executable), 128 * 1024 * 1024)),
                         "padding_bytes": 128}
            command = [executable, "--tool", "memcheck", "--padding", "128", "--leak-check", "full",
                       "--error-exitcode", "99", "--log-file", str(staging.resolve() / "memcheck.log"), *command]
        with comparison.operands._verified_package(package_root, expected_model_root_sha256) as (package, read):
            native_input, reference, selected = _inputs(
                measurement, measured, package, read, indexer=indexer, tokens=tokens)
            expected_input_bytes = tokens * 4096 + (8388608 + 65536 if indexer else 33554432 + 262144)
            _same(len(native_input), expected_input_bytes, "q_b input protocol bytes")
            try:
                child = subprocess.run(command, input=native_input, capture_output=True, timeout=300, check=False)
            except subprocess.TimeoutExpired as error:
                (staging / "native.bin").write_bytes(error.stdout or b"")
                (staging / "stderr.log").write_bytes(error.stderr or b"")
                raise
            (staging / "native.bin").write_bytes(child.stdout)
            (staging / "stderr.log").write_bytes(child.stderr)
            if child.returncode:
                raise ValueError(f"q_b native probe failed with exit {child.returncode}")
            if memcheck:
                log = capture.read_regular(staging / "memcheck.log", 64 * 1024 * 1024)
                if sorted(re.findall(rb"(?m)^========= (ERROR|LEAK) SUMMARY: (.*)$", log)) != [
                    (b"ERROR", b"0 errors"), (b"LEAK", b"0 bytes leaked in 0 allocations")
                ]:
                    raise ValueError("q_b memcheck did not report zero errors and zero leaks")
                sanitizer["log_sha256"] = comparison.digest(log)
            result = check_result(child.stdout, reference, indexer=indexer, tokens=tokens)
            comparison._json(staging / "comparison.json", result)
            if not result["numerical_gate_passed"]:
                raise ValueError("q_b numerical gate failed; raw/metrics retained")
        # Successful exit closes the reader's same-FD full-pack and metadata checks.
        _same(_sources(), sources, "q_b unchanged sources")
        _same(comparison.digest(capture.read_regular(probe, 128 * 1024 * 1024)), probe_sha, "q_b unchanged binary")
        _same(comparison.digest(capture.read_regular(measurement / "measurement.json", 8 * 1024 * 1024)),
              expected_measurement_sha256, "q_b unchanged measurement")
        _same(_build_artifacts(build_dir, measured, sources, tokens=tokens), builds,
              "q_b unchanged build artifacts")
        for role, payload in reference.items():
            _same(capture.read_regular(measurement / (role + ".bin"), len(payload)) == payload, True, "q_b unchanged raw " + role)
        result.update({
            "schema_version": 1, "measurement_sha256": expected_measurement_sha256,
            "tokens": tokens, "descriptor_capacity": tokens,
            "package": package["verification"], "package_operands": selected,
            "input_artifacts": measured["raw_artifacts"], "input_bytes": len(native_input),
            "input_sha256": comparison.digest(native_input), "expected_outputs_uploaded": False,
            "oracle_weight_copies_uploaded": False, "probe_sha256": probe_sha, "source_sha256": sources,
            "build_artifacts": builds, "build_command_observed": False, "embedded_cubin_linkage_verified_by_this_tool": False,
            "reference_worker_profile": profile, "norm_input_binding": measured["norm_input_binding"],
            "oracle_scale_span_bytes": 48 + tokens * 4, "native_scale_storage_bytes": 64,
            "native_scale_padding_bytes": (4 - tokens) * 16,
            "oracle_scale_storage_modified": False, "workspace_bytes": tokens * 2048 + 64,
            "guard_bytes": 256,
            "allocation_modes": ["guarded", "exact-sized"], "instances": 2, "streams": 1, "plugin_launches": 100,
            "readonly_allocations_exact_size": True, "readonly_full_readback": True,
            "full_layer_qualified": False, "model_runtime_qualified": False, "unhooked_chain": False,
            "launch_allocation_trace": False, "device_memcheck": memcheck, "compute_sanitizer": sanitizer,
            "scope": "isolated q_b Resident Plugin on actual Package W/SF; not old Plan workspace admission or complete layer",
        })
        comparison._json(staging / "receipt.pending.json", result)
        capture.aot.publish_staging_directory(staging, output)
        (output / "receipt.pending.json").replace(output / "receipt.json")
    except BaseException as error:
        if staging.is_dir():
            comparison._json(staging / "failure.json", {"accepted": False, "reason": str(error)})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("measurement", "package-root", "probe", "output", "build-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--expected-measurement-sha256")
    parser.add_argument("--expected-model-root-sha256", default=MODEL_ROOT_SHA256)
    parser.add_argument("--indexer", action="store_true")
    parser.add_argument("--tokens", type=int, choices=(1, 2), default=1)
    parser.add_argument("--memcheck", action="store_true")
    args = parser.parse_args()
    run(args.measurement, args.package_root, args.probe, args.output, build_dir=args.build_dir,
        expected_measurement_sha256=args.expected_measurement_sha256,
        expected_model_root_sha256=args.expected_model_root_sha256, memcheck=args.memcheck,
        indexer=args.indexer, tokens=args.tokens)


if __name__ == "__main__":
    main()
