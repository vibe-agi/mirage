"""Offline M=1/M=2 QKV-A measurement; not an AOT bundle or parity gate.

Reads finalized operands from a root-hash-bound prefix-1 Model Package. GPU
execution belongs only to the fresh-cache worker, never to online Runtime.
For M=1, optional --capture-split-k retains the native F=2 scratch allocation;
M=2 requires that capture. It changes lifetime, not upstream arithmetic.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_PROFILE_SHA256 = "37bd4308080e3c6c270b6280f83ea4cf1bb8fbf7f328b1f25b09bb01afd7f245"
_DEEPGEMM_REVISION = "8b1392b978f5a03c828dd1711090d7fb50958b8a"
_DEEPGEMM_SOURCE_TREE_SHA256 = (
    "9615c2450c74dbde871bfcfd398ba8c5ed41161bdb2f30d1c861f5fa3998b44e"
)
_PACKAGE_READER_SHA256 = (
    "a7813b2f694539b9c32817ae3be11bef5baf90f689595aab60ec8872e60bac49"
)
_PACKAGE_IO_SHA256 = {
    "io_reader.py": "aed58d6107ef2cc52c7bf9cdab41567f36b472268ee543f3b5bcd8c8d5461749",
    "model_package.py": "fd0c9ff3e3bb29703267d0908caad7298efcb3f15623d0cd3bcab72b18a0b050",
    "package.py": "463181f808917367420dbb2f599c5daaac0c21269e23556c8aa0514265a21c69",
}
_NVCC_OPTIONS = (
    "-std=c++20",
    "--diag-suppress=39,161,174,177,186,940",
    "--ptxas-options=--register-usage-level=10",
    "--ptxas-options=--verbose,--warn-on-local-memory-usage",
    "-I$DEEPGEMM_INCLUDE",
    "-gencode=arch=compute_120f,code=sm_120f",
    "--compiler-options=-fPIC,-O3,-fconcepts,-Wno-deprecated-declarations,-Wno-abi",
    "-O3",
    "--expt-relaxed-constexpr",
    "--expt-extended-lambda",
)


class QkvProbeError(RuntimeError):
    """The bounded input or measured execution evidence differs."""


def _same(actual, expected, label):
    if json.dumps(actual, sort_keys=True, allow_nan=False) != json.dumps(
        expected, sort_keys=True, allow_nan=False
    ):
        raise QkvProbeError(f"{label} differs")


def _require_tokens(tokens):
    if isinstance(tokens, bool) or tokens not in (1, 2):
        raise QkvProbeError("tokens must be exactly 1 or 2")
    return tokens


def _validate_input_scale(scale, tokens):
    tokens = _require_tokens(tokens)
    _same(
        {
            "dtype": str(scale.dtype),
            "device": str(scale.device),
            "shape": list(scale.shape),
            "element_strides": list(scale.stride()),
            "storage_offset": scale.storage_offset(),
            "storage_bytes": scale.untyped_storage().nbytes(),
        },
        {
            "dtype": "torch.int32",
            "device": "cuda:0",
            "shape": [tokens, 12],
            "element_strides": [1, 4],
            "storage_offset": 0,
            "storage_bytes": 192,
        },
        "native input scale metadata",
    )


def _validate_input_scale_rows(rows, tokens):
    tokens = _require_tokens(tokens)
    if len(rows) != 4 or any(len(row) != 12 for row in rows):
        raise QkvProbeError("native input scale physical rows differ")
    _same(
        rows[tokens:],
        [[0] * 12 for _ in range(4 - tokens)],
        "input scale padding",
    )


class SplitKAllocationCapture:
    """Retain the native scratch Tensor itself, without copying or computing."""

    def __init__(self, tokens=1):
        self._tokens = _require_tokens(tokens)
        self._allocation = None

    def observe(self, allocation):
        if self._allocation is not None:
            raise QkvProbeError("multiple native split-K allocations observed")
        _same(
            {
                "dtype": str(allocation.dtype),
                "device": str(allocation.device),
                "shape": list(allocation.shape),
                "element_strides": list(allocation.stride()),
                "storage_offset": allocation.storage_offset(),
                "storage_bytes": allocation.untyped_storage().nbytes(),
            },
            {
                "dtype": "torch.float32",
                "device": "cuda:0",
                "shape": [2, 2624, self._tokens],
                "element_strides": [2624 * self._tokens, self._tokens, 1],
                "storage_offset": 0,
                "storage_bytes": 20992 * self._tokens,
            },
            "native split-K allocation metadata",
        )
        self._allocation = allocation

    def require(self):
        if self._allocation is None:
            raise QkvProbeError("native split-K allocation was not observed")
        return self._allocation


@contextmanager
def _capture_split_k(enabled, tokens=1):
    tokens = _require_tokens(tokens)
    if not enabled:
        yield None
        return

    import torch
    from torch.utils._python_dispatch import TorchDispatchMode

    capture = SplitKAllocationCapture(tokens)

    class RetainNativeScratch(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            result = func(*args, **(kwargs or {}))
            if func is torch.ops.aten.empty.memory_format:
                # Pinned sm120_fp8_fp4_gemm_1d1d.hpp allocates this one
                # FP32[2,2624,M] Tensor. Retain its real storage, not a clone.
                capture.observe(result)
            return result

    with RetainNativeScratch():
        yield capture
    capture.require()  # A bypassed/changed allocator is not captured evidence.


def qkv_package_inputs(package):
    """Select this probe's four roles from already-verified Package metadata.

    Package schema, hashes and file lifetimes remain the published reader's
    responsibility. This check narrows its valid inputs to one physical shape.
    """
    plan = package["plan"]
    for key, expected in {
        "model_id": "zai-org/GLM-5.3",
        "revision": "187fb9fff6319062325ff825627ef6db084d9bc6",
        "graph_variant": "base-text-greedy-no-mtp-prefix-1-v1",
        "target_sm": "sm_121",
        "kernel_plugin_abi": 1,
        "checkpoint_storage_dtype": "fp8",
        "compute_dtype": "bf16",
        "accumulation_dtype": "fp32",
    }.items():
        _same(plan["identity"].get(key), expected, f"Package identity {key}")
    selected = {}
    for role, name, dtype, size, shape, strides, length in (
        (
            "embedding",
            "resident.embedding.weight",
            "bf16",
            2,
            [154880, 6144],
            [6144, 1],
            1903165440,
        ),
        ("gamma", "resident.layer.0.input_norm.gamma", "bf16", 2, [6144], [1], 12288),
        (
            "weight",
            "resident.layer.0.qkv_a.weight",
            "fp8_e4m3",
            1,
            [2624, 6144],
            [6144, 1],
            16121856,
        ),
        (
            "weight_scale",
            "resident.layer.0.qkv_a.inverse_scale",
            "int32",
            4,
            [2624, 12],
            [1, 2624],
            125952,
        ),
    ):
        matches = [row for row in package["views"] if row["view_id"] == name]
        if len(matches) != 1:
            raise QkvProbeError(f"{role} must have exactly one published view")
        view = matches[0]
        for key, expected in {
            "dtype": dtype,
            "element_bytes": size,
            "shape": shape,
            "element_strides": strides,
            "bytes": length,
            "length": length,
        }.items():
            _same(view.get(key), expected, f"{role} {key}")
        selected[role] = view
    for index, (name, kernel, inputs, outputs, views, state) in enumerate(
        (
            (
                "model.embedding",
                "embedding",
                ["input.token_ids"],
                ["activation.embedding"],
                [selected["embedding"]["view_id"]],
                [],
            ),
            (
                "layer.0.input_residual_rmsnorm",
                "initialize_residual_rmsnorm",
                ["activation.embedding"],
                ["activation.layer.0.attention_input"],
                [selected["gamma"]["view_id"]],
                ["state.residual"],
            ),
            (
                "layer.0.qkv_a",
                "fp8_qkv_a",
                ["activation.layer.0.attention_input"],
                [
                    "activation.layer.0.q_c",
                    "activation.layer.0.kv_c",
                    "activation.layer.0.k_pe",
                ],
                [selected["weight"]["view_id"], selected["weight_scale"]["view_id"]],
                [],
            ),
        )
    ):
        if len(plan["nodes"]) <= index:
            raise QkvProbeError("Package lacks the embedding/norm/qkv prefix")
        for key, expected in {
            "node_id": name,
            "kernel_id": f"glm_moe_dsa.{kernel}.v1",
            "inputs": inputs,
            "outputs": outputs,
            "resident_views": views,
            "mutable_state": state,
        }.items():
            _same(plan["nodes"][index].get(key), expected, f"prefix node {key}")
    for name, width in (
        ("activation.embedding", 6144),
        ("state.residual", 6144),
        ("activation.layer.0.attention_input", 6144),
        ("activation.layer.0.q_c", 2048),
        ("activation.layer.0.kv_c", 512),
        ("activation.layer.0.k_pe", 64),
    ):
        buffers = [row for row in plan["buffers"] if row["buffer_id"] == name]
        if len(buffers) != 1:
            raise QkvProbeError(f"missing or duplicate prefix buffer: {name}")
        for key, expected in {
            "dtype": "bf16",
            "element_bytes": 2,
            "shape": [1, width],
            "element_strides": [width, 1],
            "bytes": width * 2,
        }.items():
            _same(buffers[0].get(key), expected, f"{name} {key}")
    return selected


def measurement_evidence(log: str, sources: list[str], tokens=1):
    """Accept the pinned JIT text protocol, not a predicted heuristic result.

    The caller must separately establish a fresh cache, successful CUDA sync,
    and that these are the generated source files from that worker.
    """
    tokens = _require_tokens(tokens)
    gemms = re.findall(
        r"sm120_fp8_fp4_gemm_1d1d_impl<([^>]+)>", "\n".join(sources)
    )
    expected = [
        "0",
        str(tokens),
        "6144",
        "128",
        "128",
        "1",
        "128",
        "16",
        "128",
        "128",
        "128",
        "0",
        "5",
        "128",
        "256",
        "48",
        "GemmType::Normal",
        "false",
        "cutlass::bfloat16_t",
        "epilogue::transform::EpilogueIdentity",
        "false",
        "false",
        "false",
        "true",
        "false",
        "128",
    ]
    matches = []
    for gemm in gemms:
        values = [value.strip() for value in gemm.split(",")]
        if len(values) == 27 and values[:26] == expected:
            matches.append(values)
    if len(matches) != 1:
        raise QkvProbeError("exactly one generated QKV-A SM120 source is required")
    args = matches[0]
    numeric = args[:16] + args[25:]
    if any(re.fullmatch(r"[0-9]+", value) is None for value in numeric):
        raise QkvProbeError("generated configuration must use integer literals")
    factor = int(args[26])
    if factor < 1 or factor > 48 or 48 % factor:
        raise QkvProbeError("generated split-K factor is invalid")
    if tokens == 2 and factor != 2:
        raise QkvProbeError("M=2 QKV-A requires the observed split-K factor 2")
    reductions = re.findall(r"sm120_split_k_reduce_impl<([^>]+)>", "\n".join(sources))
    if factor > 1:
        if len(reductions) != 1:
            raise QkvProbeError("split-K requires one generated reduce source")
        _same(
            [value.strip() for value in reductions[0].split(",")],
            ["cutlass::bfloat16_t", str(factor)],
            "reduce factor/dtype",
        )
    elif reductions:
        raise QkvProbeError("split-K=1 must not have a reduce source")
    configs = [line for line in log.splitlines() if line.startswith("GemmDesc(")]
    if len(configs) != 1 or not all(
        field in configs[0]
        for field in (f"m=2624, n={tokens}, k=6144,", "GemmConfig(")
    ):
        raise QkvProbeError("actual QKV config log is missing or ambiguous")
    shared_memory = re.findall(r"\bsmem_size=(\d+)\b", configs[0])
    if len(shared_memory) != 1:
        raise QkvProbeError("actual QKV shared memory is ambiguous")
    rows = re.findall(
        r"Launch kernel with \{(\d+), (\d+)\} x (\d+), shared memory: (\d+) bytes, "
        r"cluster: (\d+), pdl: (\d+), stream: (-?\d+)",
        log,
    )
    if len(rows) != 1 + int(factor > 1):
        raise QkvProbeError("actual GEMM/reduce launch count differs")
    _same(
        len(rows),
        sum(line.startswith("Launch kernel with ") for line in log.splitlines()),
        "recognized QKV launch protocol",
    )
    launches = []
    for index, row in enumerate(rows):
        x, y, threads, smem, cluster, pdl, stream = map(int, row)
        _same(
            [x, y, threads, smem, cluster, pdl],
            [
                int(args[15]),
                1,
                int(args[13]) + int(args[14]),
                int(shared_memory[0]),
                1,
                0,
            ]
            if index == 0
            else [(2624 * tokens + 255) // 256, 1, 256, 0, 0, 0],
            "actual QKV launch versus compiled source",
        )
        if index and stream != launches[0]["stream_id"]:
            raise QkvProbeError("QKV reduction changed stream")
        launches.append(
            {
                "grid": [x, y, 1],
                "block": [threads, 1, 1],
                "shared_memory_bytes": smem,
                "cluster": cluster,
                "pdl": False,
                "stream_id": stream,
            }
        )
    tma_lines = [
        line for line in log.splitlines() if line.startswith("Making TMA desc:")
    ]
    _same(len(tma_lines), 5, "actual QKV TMA count")
    expected_tma = [
        [6144, 2624, 128, 128, 6144, 128, 0, 1],
        [6144, tokens, 128, 16, 6144, 128, 0, 1],
        [2624, 12, 128, 1, 2624, 0, 0, 4],
        [4, 12, 16, 1, 4, 0, 0, 4],
        [2624, 2624, 16, 128, 2624, 0, 0, 2],
    ]
    tma = []
    for index, line in enumerate(tma_lines):
        match = re.fullmatch(
            r"Making TMA desc: global memory: (\d+) (\d+), shared memory: (\d+) (\d+), "
            r"outer stride: (\d+), swizzle: (\d+) \(base: (\d+)\), elem size: (\d+), pointer: (\d+)",
            line,
        )
        if match is None:
            raise QkvProbeError("QKV TMA log protocol differs")
        values = list(map(int, match.groups()))
        _same(values[:8], expected_tma[index], "actual QKV TMA layout")
        if values[8] == 0:
            raise QkvProbeError("QKV TMA device pointer is null")
        tma.append(
            {
                "global_dimensions": values[:2],
                "shared_dimensions": values[2:4],
                "outer_stride_elements": values[4],
                "swizzle_bytes": values[5],
                "swizzle_base": values[6],
                "element_bytes": values[7],
                "device_pointer": values[8],
            }
        )
    return {
        "api_shape_mnk": [tokens, 2624, 6144],
        "effective_shape_mnk": [2624, tokens, 6144],
        "generated_template_arguments": args,
        "actual_config_log": configs[0],
        "config_log_split_k_is_pre_selection": True,
        "split_k": factor,
        "split_k_workspace_bytes_from_observed_factor": factor * 2624 * tokens * 4
        if factor > 1
        else 0,
        "launches": launches,
        "actual_tma_log": tma_lines,
        "tma": tma,
    }


def _json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    temporary.replace(path)


def _worker(args):
    _require_tokens(args.tokens)
    # Imports are deliberately after process/cache isolation and CLI admission.
    sys.path.insert(0, str(_HERE.parents[1] / "backends/deepgemm_aot/tools"))
    sys.path.insert(0, str(_HERE.parents[2] / "src"))
    import aot_freeze_support as aot
    import layer_forward_probe as forward
    import layer_load_probe as load
    import reference_profile
    import verify_resident_operand_oracle as operands

    _same(
        aot.file_sha256(Path(reference_profile.__file__)),
        _PROFILE_SHA256,
        "Worker profile hash",
    )
    _same(
        aot.file_sha256(Path(operands.__file__)),
        _PACKAGE_READER_SHA256,
        "Package reader hash",
    )
    package_io_root = _HERE.parents[2] / "src/mirage"
    for name, digest in _PACKAGE_IO_SHA256.items():
        _same(aot.file_sha256(package_io_root / name), digest, "Package I/O " + name)
    aot.require_git_revision(args.deepgemm_source, _DEEPGEMM_REVISION, "DeepGEMM")
    # Pin the 110 actual C++/native-header files, without a Git executable in
    # the image. This digest is from the clean frozen revision, not the worker.
    deepgemm_sources = {}
    for directory in (
        args.deepgemm_source / "csrc",
        args.deepgemm_source / "deep_gemm/include/deep_gemm",
    ):
        for path in sorted(directory.rglob("*")):
            if path.is_symlink():
                raise QkvProbeError("DeepGEMM source symlink is forbidden")
            if path.is_file():
                deepgemm_sources[str(path.relative_to(args.deepgemm_source))] = (
                    aot.file_sha256(path)
                )
    _same(
        aot.sha256(aot.canonical_json(deepgemm_sources)),
        _DEEPGEMM_SOURCE_TREE_SHA256,
        "pinned DeepGEMM source tree",
    )
    _same(
        aot.file_sha256(args.model_root / "config.json"),
        operands._CONFIG_SHA256,
        "official config hash",
    )
    _same(
        aot.file_sha256(args.model_root / "model.safetensors.index.json"),
        operands._INDEX_SHA256,
        "official index hash",
    )
    source_hashes = {}
    for relative, digest in {
        "vllm/model_executor/layers/quantization/utils/fp8_utils.py": "ba29e79fa8ef4060b49111257550643223dbc8047ccde09ca66cb601d279bd90",
        "csrc/libtorch_stable/quantization/w8a8/fp8/per_token_group_quant.cu": "1ad4e18b627643a32108a40219e21e7fd517aee5ff82f04f3ff7e5e282f34105",
    }.items():
        _same(
            aot.file_sha256(args.vllm_source / relative),
            digest,
            f"native quant source {relative}",
        )
        source_hashes[relative] = digest

    cache = args.output / "deepgemm-cache"
    _same(os.environ.get("DG_JIT_CACHE_DIR"), str(cache), "fresh cache environment")
    if not cache.is_dir() or any(cache.iterdir()):
        raise QkvProbeError("worker requires an empty fresh DeepGEMM cache")
    # Do not keep the Package open while importing/initializing GPU libraries.
    # Normal exit closes the reader's retained-FD before/after integrity gate.
    payloads, inputs = {}, {}
    with operands._verified_package(args.package, args.expected_model_root_sha256) as (
        package,
        read,
    ):
        selected = qkv_package_inputs(package)
        _same(
            package["plan"]["identity"]["source_layout_sha256"],
            operands._LAYOUT_SHA256,
            "official source layout",
        )
        for role, view in selected.items():
            offset, length = (
                (42 * 12288, args.tokens * 12288)
                if role == "embedding"
                else (0, view["bytes"])
            )
            payloads[role] = read(view["view_id"], offset=offset, length=length)
            inputs[role] = {
                "view": view,
                "view_relative_offset": offset,
                "read_bytes": length,
                "raw_sha256": aot.sha256(payloads[role]),
            }
        verification = package["verification"]
    for role, payload in payloads.items():
        (args.output / f"{role}.bin").write_bytes(payload)
    _json(
        args.output / "package-inputs.json",
        {
            "expected_model_root_sha256": args.expected_model_root_sha256,
            "package_verification": verification,
            "package_reads": inputs,
        },
    )

    import torch
    import vllm
    from torch.utils.cpp_extension import CUDA_HOME
    from vllm.model_executor.layers.layernorm import RMSNorm
    from vllm.utils.deep_gemm import fp8_gemm_nt

    if not torch.cuda.is_available():
        raise QkvProbeError("measurement requires the pinned CUDA image")
    torch.cuda.set_device(0)
    config = forward._make_vllm_config(args.model_root, 128, 64)
    site_root = Path(vllm.__file__).resolve().parent.parent
    relative = "vllm/model_executor/layers/quantization/utils/fp8_utils.py"
    _same(
        aot.file_sha256(site_root / relative),
        source_hashes[relative],
        "installed packed quant wrapper",
    )
    artifacts = {}

    def remember(role, value, *, finite=True, storage_elements=None):
        if finite and not bool(torch.isfinite(value.float()).all().item()):
            raise QkvProbeError(f"nonfinite native tensor: {role}")
        # as_strided reads physical storage order; never pack a transposed scale.
        count = storage_elements if storage_elements is not None else value.numel()
        physical = torch.as_strided(value.detach(), (count,), (1,))
        raw = physical.view(torch.uint8).cpu().numpy().tobytes()
        filename = role + ".bin"
        (args.output / filename).write_bytes(raw)
        artifacts[role] = {
            **aot.artifact_receipt(role, filename, args.output),
            "dtype": str(value.dtype),
            "shape": list(value.shape),
            "element_strides": list(value.stride()),
            "storage_bytes": value.untyped_storage().nbytes(),
            "finite": True if finite else None,
        }
        return raw

    # _single_rank installs set_current_vllm_config(config) for this whole scope.
    with (
        load._single_rank(config),
        reference_profile.worker_reference_profile(
            config,
            image_binding=args.image_binding,
            vllm_source=args.vllm_source,
            pdl_enabled=False,
        ) as profile,
        torch.inference_mode(),
    ):
        dtype = {
            "embedding": torch.bfloat16,
            "gamma": torch.bfloat16,
            "weight": torch.float8_e4m3fn,
            "weight_scale": torch.int32,
        }
        tensors = {}
        for role, payload in payloads.items():
            flat = torch.frombuffer(bytearray(payload), dtype=dtype[role]).to("cuda:0")
            shape = (
                [args.tokens, 6144]
                if role == "embedding"
                else selected[role]["shape"]
            )
            strides = (
                [6144, 1] if role == "embedding" else selected[role]["element_strides"]
            )
            tensors[role] = torch.as_strided(flat, shape, strides)
            raw = remember(role, tensors[role], finite=role != "weight_scale")
            if raw != payload:
                raise QkvProbeError(f"uploaded {role} raw bytes differ")
        norm = RMSNorm(6144, eps=1e-5, dtype=torch.bfloat16).to("cuda:0")
        norm.weight.copy_(tensors["gamma"])
        with profile.observe_norms() as observed_norms:
            hidden = norm(tensors["embedding"])
        remember("norm_output", hidden)
        quantized = torch.empty(
            (args.tokens, 6144), dtype=torch.float8_e4m3fn, device="cuda:0"
        )
        scale_storage = torch.zeros(48, dtype=torch.int32, device="cuda:0")
        scales = torch.as_strided(scale_storage, (args.tokens, 12), (1, 4))
        _validate_input_scale(scales, args.tokens)
        # Exact pinned native op with the complete four-row, 192-byte TMA store.
        torch.ops._C.per_token_group_fp8_quant_packed(
            hidden,
            quantized,
            scales,
            128,
            1e-10,
            -448.0,
            448.0,
        )
        torch.cuda.synchronize(0)
        _validate_input_scale_rows(
            scale_storage.view(12, 4).transpose(0, 1).cpu().tolist(),
            args.tokens,
        )
        remember("input_fp8", quantized)
        remember("input_scale", scales, finite=False, storage_elements=48)
        output = torch.empty(
            (args.tokens, 2624), dtype=torch.bfloat16, device="cuda:0"
        )
        torch.cuda.reset_peak_memory_stats(0)
        before = torch.cuda.memory_allocated(0)
        with _capture_split_k(args.capture_split_k, args.tokens) as split_k_capture:
            fp8_gemm_nt(
                (quantized, scales),
                (tensors["weight"], tensors["weight_scale"]),
                output,
                is_deep_gemm_e8m0_used=True,
            )
        torch.cuda.synchronize(0)
        peak = torch.cuda.max_memory_allocated(0)
        remember("qkv_output", output)
        if split_k_capture is not None:
            # Both native launches have completed. The reduce kernel only
            # reads this retained Tensor; its FP32 partials are still intact.
            remember("split_k_partials", split_k_capture.require())
        profile_identity = profile.identity
        _validate_input_scale_rows(
            scale_storage.view(12, 4).transpose(0, 1).cpu().tolist(), args.tokens
        )
    # Context exit checks profile restoration and observed native dispatch.
    _same(
        aot.file_sha256(Path(operands.__file__)),
        _PACKAGE_READER_SHA256,
        "unchanged Package reader hash",
    )
    for name, digest in _PACKAGE_IO_SHA256.items():
        _same(
            aot.file_sha256(package_io_root / name),
            digest,
            "unchanged Package I/O " + name,
        )
    result = {
        "measurement_completed": False,
        "worker_execution_completed": True,
        "aot_bundle": False,
        "parity_verified": False,
        "scope": f"{args.tokens} token(s) from token42 -> native RMSNorm -> packed FP8 quant -> QKV normal_nt only; not Package Plan/layer execution",
        "tokens": args.tokens,
        "token_ids": list(range(42, 42 + args.tokens)),
        "expected_model_root_sha256": args.expected_model_root_sha256,
        "package_verification": verification,
        "package_reads": inputs,
        "worker_reference_profile": profile_identity,
        "norm_dispatch": observed_norms,
        "profile_source_sha256": _PROFILE_SHA256,
        "quant": {
            "op": "torch.ops._C.per_token_group_fp8_quant_packed",
            "source_sha256": source_hashes,
            "native_library": profile_identity["sources"]["native_library"],
            "loaded_library_path": profile_identity["sources"][
                "native_library_loaded_path"
            ],
            "logical_span_bytes": (44 + args.tokens) * 4,
            "allocated_tma_bytes": 192,
            "logical_scale_bytes": args.tokens * 48,
            "nonmathematical_padding_bytes": (4 - args.tokens) * 48,
            "physical_rows": 4,
            "active_rows": args.tokens,
            "tail_padding_zero_before_and_after_gemm": True,
            "padding_rows_zero_before_and_after_gemm": True,
            "upstream_fixed_programmatic_stream_serialization_allowed": True,
        },
        "deepgemm_pdl": False,
        "deepgemm_revision": _DEEPGEMM_REVISION,
        "deepgemm_source_files": deepgemm_sources,
        "deepgemm_source_tree_sha256": _DEEPGEMM_SOURCE_TREE_SHA256,
        "cuda_home": str(CUDA_HOME),
        "nvcc_version": aot.nvcc_version(Path(CUDA_HOME)),
        "raw_artifacts": artifacts,
        "split_k_capture": {
            "enabled": args.capture_split_k,
            "observer": "TorchDispatchMode:aten.empty.memory_format"
            if args.capture_split_k
            else None,
            "retained_allocation_count": 1 if args.capture_split_k else 0,
            "allocation_lifetime_extended": args.capture_split_k,
            "capture_cloned": False,
            "arithmetic_modified": False,
        },
        "torch_allocator_observation": {
            "before_gemm": before,
            "peak_after_gemm": peak,
            "not_a_native_workspace_budget": True,
        },
        "qkv_output_partition_elements": [2048, 512, 64],
        "native_plan_workspace_finalized": False,
        "probe_source_sha256": aot.file_sha256(Path(__file__)),
        "package_reader_source_sha256": aot.file_sha256(Path(operands.__file__)),
        "package_io_source_sha256": _PACKAGE_IO_SHA256,
    }
    _json(args.output / "worker.json", result)


def _parent(args):
    args.output.mkdir(parents=False, exist_ok=False)
    (args.output / "deepgemm-cache").mkdir()
    environment = {
        key: value for key, value in os.environ.items() if not key.startswith("DG_")
    }
    environment.update(
        {
            "DG_JIT_CACHE_DIR": str(args.output / "deepgemm-cache"),
            "DG_JIT_DEBUG": "1",
            "DG_PRINT_CONFIGS": "1",
            "DG_JIT_USE_NVRTC": "0",
            "DG_JIT_PRINT_COMPILER_COMMAND": "1",
            "VLLM_USE_DEEP_GEMM": "1",
            "VLLM_USE_DEEP_GEMM_E8M0": "1",
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
        }
    )
    try:
        with (
            (args.output / "worker.stdout.log").open("wb") as stdout,
            (args.output / "worker.stderr.log").open("wb") as stderr,
        ):
            worker = subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    *sys.argv[1:],
                    "--worker",
                ],
                env=environment,
                stdout=stdout,
                stderr=stderr,
                check=False,
            )
        if worker.returncode != 0:
            raise QkvProbeError(
                f"native worker failed: exit {worker.returncode}; see retained logs"
            )
        sys.path.insert(0, str(_HERE.parents[1] / "backends/deepgemm_aot/tools"))
        import aot_freeze_support as aot

        result = json.loads((args.output / "worker.json").read_bytes())
        _same(result.get("worker_execution_completed"), True, "worker completion")
        sources = sorted((args.output / "deepgemm-cache/cache").glob("*/kernel.cu"))
        log = (args.output / "worker.stdout.log").read_text()
        texts = [source.read_text() for source in sources]
        if any(source not in log for source in texts):
            raise QkvProbeError("cache source is absent from actual generated-code log")
        result["observed_jit"] = measurement_evidence(log, texts, args.tokens)
        _same(
            result["split_k_capture"]["enabled"],
            args.capture_split_k,
            "requested split-K capture",
        )
        if args.capture_split_k:
            _same(
                result["observed_jit"]["split_k"], 2, "captured native split-K factor"
            )
        result["actual_tma_log"] = result["observed_jit"]["actual_tma_log"]
        loaded = re.findall(r"^Loading CUBIN: (.+)$", log, re.MULTILINE)
        _same(
            sorted(loaded),
            sorted(str(source.with_name("kernel.cubin")) for source in sources),
            "actual loaded cubins/cache closure",
        )
        result["loaded_cubins"] = loaded
        commands = re.findall(r"^Running NVCC command: (.+)$", log, re.MULTILINE)
        if len(commands) != len(sources):
            raise QkvProbeError(
                "fresh cache must have one actual NVCC invocation per kernel"
            )
        result["nvcc_commands"] = commands
        result["nvcc_command_validation_scope"] = (
            "common fresh cache root and pinned compiler options; raw log retains sequential temporary/cache evidence, not a claimed per-command file mapping"
        )
        # Capture the compiler's actual include root and reconcile every native
        # DeepGEMM header with the clean pinned checkout before approving this
        # measurement. No cubin rewriting or new bundle schema is involved.
        invocations = [
            aot.validate_deepgemm_nvcc_command(
                command,
                Path(result["cuda_home"]),
                sources[0],
                sources[0].with_name("kernel.cubin"),
                aot.DeepGemmNvccPolicy(_NVCC_OPTIONS),
            )
            for command in commands
        ]
        include_roots = {entry.include_root for entry in invocations}
        if len(include_roots) != 1:
            raise QkvProbeError("JIT kernels used different include roots")
        include_root = include_roots.pop()
        result["jit_header_sha256"] = {}
        upstream_include = args.deepgemm_source / "deep_gemm/include"
        headers = sorted((upstream_include / "deep_gemm").rglob("*"))
        for header in headers:
            if not header.is_file():
                continue
            relative = header.relative_to(upstream_include)
            digest = aot.file_sha256(header)
            _same(
                digest,
                result["deepgemm_source_files"]["deep_gemm/include/" + str(relative)],
                f"unchanged pinned header {relative}",
            )
            _same(
                aot.file_sha256(include_root / relative),
                digest,
                f"JIT header {relative}",
            )
            result["jit_header_sha256"][str(relative)] = digest
        if not result["jit_header_sha256"]:
            raise QkvProbeError("pinned DeepGEMM include tree is empty")
        result["jit_artifacts"] = []
        for source in sources:
            cubin = source.with_name("kernel.cubin")
            if source.is_symlink() or cubin.is_symlink() or not cubin.is_file():
                raise QkvProbeError("generated regular source/cubin pair is missing")
            result["jit_artifacts"].append(
                {
                    "source": aot.artifact_receipt(
                        "generated_source",
                        str(source.relative_to(args.output)),
                        args.output,
                    ),
                    "cubin": aot.artifact_receipt(
                        "generated_cubin",
                        str(cubin.relative_to(args.output)),
                        args.output,
                    ),
                    "binary": aot.inspect_single_elf_no_ptx(
                        Path(result["cuda_home"]), cubin
                    ),
                    "entry_symbols": aot.kernel_entry_symbols(
                        Path(result["cuda_home"]), cubin
                    ),
                }
            )
        result["log_artifacts"] = [
            aot.artifact_receipt("raw_log", name, args.output)
            for name in ("worker.stdout.log", "worker.stderr.log")
        ]
        for artifact in result["raw_artifacts"].values():
            _same(
                aot.file_sha256(args.output / artifact["file"]),
                artifact["sha256"],
                f"retained raw artifact {artifact['file']}",
            )
        result["measurement_completed"] = True
        _json(args.output / "measurement.json", result)
    except Exception as error:
        _json(
            args.output / "failure.json",
            {
                "measurement_completed": False,
                "aot_bundle": False,
                "parity_verified": False,
                "error": str(error),
            },
        )
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "package",
        "model-root",
        "vllm-source",
        "deepgemm-source",
        "image-binding",
        "output",
    ):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--expected-model-root-sha256", required=True)
    parser.add_argument(
        "--tokens",
        type=int,
        default=1,
        help="bounded QKV-A measurement token count (default: 1)",
    )
    parser.add_argument(
        "--capture-split-k",
        action="store_true",
        help="diagnostic: retain the native F=2 scratch Tensor; no clone or arithmetic",
    )
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    try:
        _require_tokens(args.tokens)
        if args.tokens == 2 and not args.capture_split_k:
            raise QkvProbeError("tokens=2 requires --capture-split-k")
        if re.fullmatch(r"[0-9a-f]{64}", args.expected_model_root_sha256) is None:
            raise QkvProbeError("invalid external Model root SHA-256")
        for name in (
            "package",
            "model_root",
            "vllm_source",
            "deepgemm_source",
            "image_binding",
            "output",
        ):
            value = getattr(args, name)
            if value.is_symlink():
                raise QkvProbeError(f"symlink argument is forbidden: {name}")
            setattr(args, name, value.absolute())
        if not args.worker and args.output.exists():
            raise QkvProbeError("output must be a fresh nonexistent directory")
        _worker(args) if args.worker else _parent(args)
        return 0
    except Exception as error:  # noqa: BLE001 -- report external CUDA/import failures without claiming success
        print(json.dumps({"measurement_completed": False, "error": str(error)}))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
