"""Offline layer0 q_b measurement through the real pinned vLLM module.

Not an AOT bundle, numerical parity gate, or complete layer execution. Oracle
quantization is unmodified: its real M=1/M=2 scale span is observed; the
separate 64-byte candidate artifact is prepared with zero padding, never
read out of the Oracle's allocation.
"""

from __future__ import annotations

import argparse
import ctypes
import inspect
import json
import os
import re
import stat
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import qkv_a_probe as common

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parents[1] / "backends/deepgemm_aot/tools"))
import aot_freeze_support as aot

_NORM_RECEIPT_SHA256 = (
    "5005d338a990b98e9777ea5e3c65b38cad52c9e5eb612b5b41a7ff2b38bd204f"
)
_M2_NORM_RECEIPT_SHA256 = (
    "df47d010cb621daca4756695a34d59d8d845bd051cf962dc7e2c11b81fca4c36",
    "854d71fbde6d029f5aedae40e072fbcf422e9b7dc138d18635a07aa6d98d736a",
)
_M2_NORM_SOURCE_SHA256 = (
    "6808e01bb4fef8f2b5dd284693c6a92e09231addb6c8cebf9484a40c59fd40e3"
)
_M2_NORM_INPUT_SHA256 = (
    "3a1a798aca59ffcc01b66c6b1b07fd9ea20b5083420a5b105f606395f2c5e12e"
)
_MODEL_ROOT_SHA256 = "1a28dd005b11bb32729ced6d8ecd520f3f5f9ced6a31798202fb33e44a3a3ee4"
_COMMON_SHA256 = "a4431523cef9f999d63e0b6fc0ee5f84be176cc5b63c3431e5b642f9b868de8f"
_GEMM_RUNTIME_SOURCE = "csrc/jit_kernels/impls/sm120_fp8_fp4_gemm_1d1d.hpp"
_MEASURE_BEGIN = "MIRAGE_Q_B_MEASUREMENT_BEGIN"
_MEASURE_END = "MIRAGE_Q_B_MEASUREMENT_END"
_PATH_ARGS = (
    "package",
    "model_root",
    "vllm_source",
    "deepgemm_source",
    "image_binding",
    "norm_receipt",
    "output",
)
_SOURCES = {
    "vllm/model_executor/custom_op.py": "967b74c14b8a8e69af8828300414fbd3a6954ec573a253ca0f67aa02b0ed473f",
    "vllm/models/deepseek_v32/attention.py": "1f79c44a58e60bc15e00ba57790e1e4a1853df3cf03b39067e8b51e004bf9e52",
    "vllm/model_executor/layers/linear.py": "fc4e96ba5e36895513b801b99e746e2b07959d402e36d56aae7d8ad3f124cfe7",
    "vllm/model_executor/layers/quantization/fp8.py": "2be6e530b0a9ba4388b17db3a810b7dbd0bf493846b8549e0c7a41e01d026dc9",
    "vllm/model_executor/layers/quantization/input_quant_fp8.py": "b16ee19f3f75affbaad6feb2099583932f8e4d5c51616b84d8aa5316a72b6ef2",
    "vllm/model_executor/layers/quantization/utils/fp8_utils.py": "ba29e79fa8ef4060b49111257550643223dbc8047ccde09ca66cb601d279bd90",
    "vllm/model_executor/kernels/linear/__init__.py": "a387cdb277b0056c9cd160d5629f06f610f42b1f19a8fabe44c1db2098159824",
    "vllm/model_executor/kernels/linear/scaled_mm/BlockScaledMMLinearKernel.py": "26807d4a0a78dbbdcb5724c15905f3a39007924f858494cce9e88953e4cbbc76",
    "vllm/model_executor/kernels/linear/scaled_mm/deep_gemm.py": "26268c14b1597a0f733a0cc408cfc39b3f0b3454fa50e30098e15e86f47955b8",
    "vllm/model_executor/kernels/linear/scaled_mm/flashinfer.py": "ab2c9485c0ba38d99b47da1b101cbd6de239f35c800252dd4aa563d7fb1853f2",
    "vllm/utils/deep_gemm.py": "ad35146abb793b6d3e05cb4accb2dbd114b54ef9cc68b11e644f6374e28a954b",
    "vllm/utils/flashinfer.py": "cccd2d8d4eec0fec7b86bdf5649fe4939579404957d8904e5a3bff19a512c64b",
}


def read_regular(path, maximum):
    """Bounded regular-file read, including FIFO refusal before any read."""
    path = Path(path).absolute()
    if any(p.is_symlink() for p in (path, *path.parents)):
        raise common.QkvProbeError(f"symlink input: {path}")
    try:
        with os.fdopen(
            os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb"
        ) as stream:
            before = os.fstat(stream.fileno())
            if not stat.S_ISREG(before.st_mode) or not 0 <= before.st_size <= maximum:
                raise common.QkvProbeError(
                    f"input is not a bounded regular file: {path}"
                )
            payload = stream.read(maximum + 1)

            def identity(info):
                return (
                    info.st_dev,
                    info.st_ino,
                    info.st_size,
                    info.st_mtime_ns,
                    info.st_ctime_ns,
                )

            if (
                len(payload) != before.st_size
                or identity(before) != identity(os.fstat(stream.fileno()))
                or identity(before) != identity(path.lstat())
            ):
                raise common.QkvProbeError(f"input changed during read: {path}")
            return payload
    except OSError as error:
        raise common.QkvProbeError(
            f"regular input read failed: {path}: {error}"
        ) from error


def _require_tokens(tokens):
    if type(tokens) is not int:
        raise common.QkvProbeError("tokens must be exactly 1 or 2")
    return common._require_tokens(tokens)


def _norm_sha(args):
    tokens = _require_tokens(args.tokens)
    frozen = (_NORM_RECEIPT_SHA256,) if tokens == 1 else _M2_NORM_RECEIPT_SHA256
    digest = frozen[0] if args.norm_receipt_sha256 is None else args.norm_receipt_sha256
    if digest not in frozen:
        raise common.QkvProbeError(
            "requires a frozen Norm receipt SHA-256 for this token count"
        )
    return digest


def token_arguments(parser):
    parser.add_argument("--tokens", type=int, choices=(1, 2), default=1)
    parser.add_argument(
        "--norm-receipt-sha256",
        help="external receipt binding; defaults to frozen M1 or frozen M2 A",
    )


def norm_input(receipt, expected_sha, expected_root, tokens=1):
    """Read an externally bound normalized_q_c; retain the old M1 call shape."""
    tokens = _require_tokens(tokens)
    if (
        type(expected_sha) is not str
        or re.fullmatch(r"[0-9a-f]{64}", expected_sha) is None
    ):
        raise common.QkvProbeError("invalid external Norm receipt SHA-256")
    encoded = read_regular(receipt, 4 * 1024 * 1024)
    common._same(aot.sha256(encoded), expected_sha, "external Norm receipt SHA-256")
    document = json.loads(encoded)
    if tokens == 2:
        if expected_sha not in _M2_NORM_RECEIPT_SHA256:
            raise common.QkvProbeError("M2 requires a frozen Norm/RoPE suffix receipt")
        common._same(
            expected_root, _MODEL_ROOT_SHA256, "M2 readonly prefix-1 Package root"
        )
        for key, expected in {
            "schema_version": 1,
            "kind": "glm53-753b-target-layer0-m2-norm-rope-suffix-reference",
            "status": "reference-complete",
            "scope": {
                "offline_only": True,
                "online_runtime_dependency": False,
                "layer_id": 0,
                "prefix_recomputed": False,
                "real_m2_suffix_calls": 1,
                "thresholds_relaxed": False,
                "native_plugin_parity_claimed": False,
            },
            "fixture": {
                "token_ids": [358, 2776],
                "positions": [2048, 2049],
                "slot_mapping": [2048, 2049],
                "prefix_length": 2048,
            },
        }.items():
            common._same(document.get(key), expected, "M2 Norm receipt " + key)
        for key, expected in {
            "model_id": "zai-org/GLM-5.3",
            "revision": "187fb9fff6319062325ff825627ef6db084d9bc6",
        }.items():
            common._same(document["target"].get(key), expected, "M2 Norm target " + key)
        implementation = document["implementation"]
        common._same(
            implementation.get("runner_sha256"),
            _M2_NORM_SOURCE_SHA256,
            "M2 Norm/RoPE suffix source",
        )
        row = document["artifacts"]["normalized_q_c"]
        common._same(
            row,
            {
                "file": "normalized-q-c.bin",
                "dtype": "BF16",
                "shape": [2, 2048],
                "element_strides": [2048, 1],
                "bytes": 8192,
                "sha256": _M2_NORM_INPUT_SHA256,
            },
            "M2 normalized_q_c artifact",
        )
        physical = document["physical_views"]["normalized_q_c"]
        common._same(
            physical,
            {
                "element_strides": [2048, 1],
                "storage_offset": 0,
                "storage_bytes": 8192,
            },
            "M2 normalized_q_c physical view",
        )
        binding = {
            "receipt_sha256": expected_sha,
            "artifact": row,
            "physical_view": physical,
            "runner_sha256": _M2_NORM_SOURCE_SHA256,
            "fixture": document["fixture"],
            "worker_reference_profile": implementation["worker_reference_profile"],
            "expected_model_root_sha256": expected_root,
            "package_scope": "readonly prefix-1 weights; no M2 Plan execution",
        }
    else:
        row = _m1_norm_artifact(document, expected_root)
        binding = {"receipt_sha256": expected_sha, "artifact": row}
    raw = read_regular(Path(receipt).parent / row["file"], tokens * 4096)
    common._same(len(raw), tokens * 4096, "normalized_q_c raw bytes")
    common._same(aot.sha256(raw), row["sha256"], "normalized_q_c raw SHA-256")
    if any(
        (raw[i] | raw[i + 1] << 8) & 0x7F80 == 0x7F80 for i in range(0, len(raw), 2)
    ):
        raise common.QkvProbeError("nonfinite normalized_q_c")
    return binding, raw


def _m1_norm_artifact(document, expected_root):
    for key, expected in {
        "measurement_completed": True,
        "worker_execution_completed": True,
        "expected_model_root_sha256": expected_root,
    }.items():
        common._same(document.get(key), expected, "Norm receipt " + key)
    row = document["artifacts"]["normalized_q_c"]
    for key, expected in {
        "role": "normalized_q_c",
        "file": "normalized_q_c.bin",
        "bytes": 4096,
        "dtype": "torch.bfloat16",
        "shape": [1, 2048],
        "element_strides": [2048, 1],
        "storage_offset": 0,
        "storage_bytes": 4096,
        "finite": True,
    }.items():
        common._same(row.get(key), expected, "normalized_q_c " + key)
    return row


def scale_layout(tokens=1):
    tokens = _require_tokens(tokens)
    shape, strides = [tokens, 4], [1, 4]
    return {
        "shape": shape,
        "element_strides": strides,
        "logical_span_bytes": (
            1 + sum((size - 1) * stride for size, stride in zip(shape, strides))
        )
        * 4,
        "padded_tma_bytes": 4 * 4 * 4,
        "mathematical_bytes": tokens * 16,
        "padding_bytes": (4 - tokens) * 16,
    }


def prepare_candidate_scale(oracle_span, tokens=1):
    """Copy only observed active words into an independent zeroed TMA footprint."""
    layout = scale_layout(tokens)
    common._same(
        len(oracle_span), layout["logical_span_bytes"], "Oracle scale span bytes"
    )
    candidate = bytearray(64)
    for group in range(4):
        for token in range(tokens):
            offset = (group * 4 + token) * 4
            candidate[offset : offset + 4] = oracle_span[offset : offset + 4]
    if candidate[: len(oracle_span)] != oracle_span:
        raise common.QkvProbeError("Oracle scale padding was not zero")
    return bytes(candidate)


def q_b_package_inputs(package):
    """Validate the prefix-1 Package; M2 measurement reuses only its weights."""
    common.qkv_package_inputs(package)
    selected = {}
    for role, suffix, dtype, size, shape, strides, length in (
        ("weight", "weight", "fp8_e4m3", 1, [16384, 2048], [2048, 1], 33554432),
        ("weight_scale", "inverse_scale", "int32", 4, [16384, 4], [1, 16384], 262144),
    ):
        matches = [
            v
            for v in package["views"]
            if v["view_id"] == "resident.layer.0.q_b." + suffix
        ]
        if len(matches) != 1:
            raise common.QkvProbeError("q_b requires one published " + role)
        view = matches[0]
        for key, expected in {
            "dtype": dtype,
            "element_bytes": size,
            "shape": shape,
            "element_strides": strides,
            "bytes": length,
            "length": length,
        }.items():
            common._same(view.get(key), expected, f"q_b {role} {key}")
        selected[role] = view
    nodes = package["plan"]["nodes"]
    if len(nodes) < 6:
        raise common.QkvProbeError("Package lacks q_b prefix")
    for key, expected in {
        "node_id": "layer.0.norm_rope_cache",
        "kernel_id": "glm_moe_dsa.fused_norm_rope_cache.v1",
        "outputs": ["activation.layer.0.normalized_q_c"],
    }.items():
        common._same(nodes[4].get(key), expected, "q_b preceding Norm " + key)
    for key, expected in {
        "node_id": "layer.0.q_b",
        "node_kind": "resident",
        "kernel_plugin_abi": 1,
        "kernel_id": "glm_moe_dsa.fp8_q_b.v1",
        "dependencies": ["layer.0.norm_rope_cache"],
        "inputs": ["activation.layer.0.normalized_q_c"],
        "outputs": ["activation.layer.0.q"],
        "mutable_state": [],
        "resident_views": [v["view_id"] for v in selected.values()],
    }.items():
        common._same(nodes[5].get(key), expected, "q_b node " + key)
    for name, shape, strides, length in (
        ("normalized_q_c", [1, 2048], [2048, 1], 4096),
        ("q", [1, 64, 256], [16384, 256, 1], 32768),
    ):
        matches = [
            v
            for v in package["plan"]["buffers"]
            if v["buffer_id"] == "activation.layer.0." + name
        ]
        if len(matches) != 1:
            raise common.QkvProbeError("q_b requires one " + name)
        for key, expected in {
            "dtype": "bf16",
            "element_bytes": 2,
            "shape": shape,
            "element_strides": strides,
            "bytes": length,
        }.items():
            common._same(matches[0].get(key), expected, f"q_b {name} {key}")
    return selected


def jit_phases(log, sources):
    """Bind every fresh cache entry to its explicit preparation/measured phase."""
    lines = log.splitlines(keepends=True)
    indices = []
    for marker in (_MEASURE_BEGIN, _MEASURE_END):
        if log.count(marker) != 1 or lines.count(marker + "\n") != 1:
            raise common.QkvProbeError(
                "q_b requires unique exact measurement boundaries"
            )
        indices.append(lines.index(marker + "\n"))
    begin, end = indices
    if begin >= end:
        raise common.QkvProbeError("q_b measurement boundaries are reversed")
    postlude = "".join(lines[end + 1 :])
    if re.search(
        r"^(GemmDesc\(|Making TMA desc:|Launch kernel with |Loading CUBIN:|Running NVCC command:)",
        postlude,
        re.MULTILINE,
    ):
        raise common.QkvProbeError("q_b JIT/launch appeared after measured phase")
    phases, claimed = {}, set()
    for name, text in (
        ("preparation", "".join(lines[:begin])),
        ("measured", "".join(lines[begin + 1 : end])),
    ):
        loaded = re.findall(r"^Loading CUBIN: (.+)$", text, re.MULTILINE)
        commands = re.findall(r"^Running NVCC command: (.+)$", text, re.MULTILINE)
        selected = []
        for cubin in loaded:
            path = Path(cubin)
            source = path.with_name("kernel.cu")
            if (
                path.name != "kernel.cubin"
                or source not in sources
                or source in claimed
            ):
                raise common.QkvProbeError(
                    "q_b phase has unknown/duplicate loaded cubin"
                )
            if sources[source] not in text:
                raise common.QkvProbeError("q_b source is absent from its loaded phase")
            selected.append(source)
            claimed.add(source)
        common._same(len(commands), len(selected), "q_b phase fresh compiler count")
        phases[name] = {
            "log": text,
            "log_sha256": aot.sha256(text.encode()),
            "sources": selected,
            "loaded_cubins": loaded,
            "nvcc_commands": commands,
        }
    common._same(
        sorted(map(str, claimed)),
        sorted(map(str, sources)),
        "q_b complete fresh cache closure",
    )
    phases["postlude_sha256"] = aot.sha256(postlude.encode())
    return phases


def _phase_marker(marker):
    # DeepGEMM prints through C stdio; Python flush alone cannot delimit it.
    sys.stdout.flush()
    fflush = ctypes.CDLL(None).fflush
    fflush.argtypes = [ctypes.c_void_p]
    fflush.restype = ctypes.c_int
    if fflush(None) != 0:
        raise common.QkvProbeError("cannot flush native q_b log boundary")
    print(marker, flush=True)


def measurement_evidence(log, sources, tokens=1):
    """Reconcile actual JIT text with q_b; never run a kernel-selection heuristic."""
    tokens = _require_tokens(tokens)
    configs = [line for line in log.splitlines() if line.startswith("GemmDesc(")]
    if len(configs) != 1:
        raise common.QkvProbeError("q_b needs one actual GEMM config")
    config = configs[0]
    dimensions = re.search(r"\bm=(\d+), n=(\d+), k=(\d+),", config)
    if dimensions is None:
        raise common.QkvProbeError("q_b actual dimensions missing")
    effective = [int(v) for v in dimensions.groups()]
    if effective not in ([16384, tokens, 2048], [tokens, 16384, 2048]):
        raise common.QkvProbeError("q_b actual GEMM shape differs")
    m, n, _ = effective
    gemms = re.findall(r"sm120_fp8_fp4_gemm_1d1d_impl<([^>]+)>", "\n".join(sources))
    if len(gemms) != 1:
        raise common.QkvProbeError("one generated q_b GEMM is required")
    args = [v.strip() for v in gemms[0].split(",")]
    if len(args) != 27 or any(
        re.fullmatch(r"\d+", v) is None for v in args[:16] + args[25:]
    ):
        raise common.QkvProbeError("q_b generated template ABI differs")
    common._same(
        args[:6], ["0", str(n), "2048", "128", "128", "1"], "q_b generated dimensions"
    )
    common._same(
        args[16:25],
        [
            "GemmType::Normal",
            "false",
            "cutlass::bfloat16_t",
            "epilogue::transform::EpilogueIdentity",
            "false",
            "false",
            "false",
            "true",
            "false",
        ],
        "q_b generated arithmetic",
    )
    factor = int(args[26])
    if factor < 1 or factor > 4 or 4 % factor:
        raise common.QkvProbeError(
            "q_b split-K does not divide its four 512-element SF tiles"
        )
    for field, expected in {
        "block_m": int(args[6]),
        "block_n": int(args[7]),
        "block_k": int(args[8]),
        "swizzle_a_mode": int(args[9]),
        "swizzle_b_mode": int(args[10]),
        "swizzle_cd_mode": int(args[11]),
        "num_stages": int(args[12]),
        "num_tma_threads": int(args[13]),
        "num_math_threads": int(args[14]),
        "num_sms": 48,
        "num_threads": int(args[13]) + int(args[14]),
        "store_block_m": int(args[25]),
    }.items():
        values = re.findall(r"\b" + field + r"=(\d+)\b", config)
        if not values or any(int(value) != expected for value in values):
            raise common.QkvProbeError("q_b config/template differs: " + field)
    common._same(int(args[15]), 48, "q_b measured target SM count")
    reductions = re.findall(r"sm120_split_k_reduce_impl<([^>]+)>", "\n".join(sources))
    common._same(
        reductions,
        [f"cutlass::bfloat16_t, {factor}"] if factor > 1 else [],
        "q_b reduce source",
    )
    common._same(len(sources), 1 + int(factor > 1), "q_b source count")
    rows = re.findall(
        r"Launch kernel with \{(\d+), (\d+)\} x (\d+), shared memory: (\d+) bytes, "
        r"cluster: (\d+), pdl: (\d+), stream: (-?\d+)",
        log,
    )
    common._same(
        len(rows),
        sum(line.startswith("Launch kernel with ") for line in log.splitlines()),
        "q_b recognized launch protocol",
    )
    common._same(len(rows), 1 + int(factor > 1), "q_b actual launch count")
    launches = []
    smem = re.findall(r"\bsmem_size=(\d+)\b", config)
    if len(smem) != 1:
        raise common.QkvProbeError("q_b actual shared memory is ambiguous")
    for index, row in enumerate(rows):
        x, y, threads, shared, cluster, pdl, stream = map(int, row)
        common._same(
            [x, y, threads, shared, cluster, pdl],
            [48, 1, int(args[13]) + int(args[14]), int(smem[0]), 1, 0]
            if index == 0
            else [(16384 * tokens + 255) // 256, 1, 256, 0, 0, 0],
            "q_b actual launch",
        )
        if index and stream != launches[0]["stream_id"]:
            raise common.QkvProbeError("q_b reduction changed stream")
        launches.append(
            {
                "grid": [x, y, 1],
                "block": [threads, 1, 1],
                "shared_memory_bytes": shared,
                "cluster": cluster,
                "pdl": False,
                "stream_id": stream,
            }
        )
    tma_lines = [
        line for line in log.splitlines() if line.startswith("Making TMA desc:")
    ]
    common._same(len(tma_lines), 5, "q_b actual TMA count")
    tma = []
    bm, bn, bk, sa, sb, sc = map(int, args[6:12])
    aligned_m, aligned_n = (m + 3) // 4 * 4, (n + 3) // 4 * 4
    expected_tma = [
        [2048, m, sa or bk, bm, 2048, sa, 0, 1],
        [2048, n, sb or bk, bn, 2048, sb, 0, 1],
        [aligned_m, 4, bm, 1, aligned_m, 0, 0, 4],
        [aligned_n, 4, bn, 1, aligned_n, 0, 0, 4],
        [16384, m, sc // 2 if sc else bn, int(args[25]) or bm, 16384, sc, 0, 2],
    ]
    for index, line in enumerate(tma_lines):
        match = re.fullmatch(
            r"Making TMA desc: global memory: (\d+) (\d+), shared memory: (\d+) (\d+), "
            r"outer stride: (\d+), swizzle: (\d+) \(base: (\d+)\), elem size: (\d+), pointer: (\d+)",
            line,
        )
        if match is None:
            raise common.QkvProbeError("q_b TMA log protocol differs")
        values = list(map(int, match.groups()))
        common._same(values[:8], expected_tma[index], "q_b actual TMA layout")
        tma.append(
            {
                "global_dimensions": values[:2],
                "shared_dimensions": values[2:4],
                "outer_stride_elements": values[4],
                "swizzle_bytes": values[5],
                "element_bytes": values[7],
                "device_pointer": values[8],
            }
        )
    return {
        "api_shape_mnk": [tokens, 16384, 2048],
        "effective_shape_mnk": effective,
        "ab_swap": m == 16384,
        "generated_template_arguments": args,
        "actual_config_log": config,
        "config_log_split_k_is_pre_selection": True,
        "split_k": factor,
        "split_k_workspace_bytes_from_observed_factor": factor * 16384 * tokens * 4
        if factor > 1
        else 0,
        "scratch_allocation_observed": False,
        "launches": launches,
        "actual_tma_log": tma_lines,
        "tma": tma,
        "output_tensor_bytes": tokens * 32768,
        "cd_tma_extent_is_not_an_allocation_size": True,
    }


def _tensor(value):
    return {
        "dtype": str(value.dtype),
        "shape": list(value.shape),
        "element_strides": list(value.stride()),
        "storage_offset": value.storage_offset(),
        "storage_bytes": value.untyped_storage().nbytes(),
        "device": str(value.device),
        "device_pointer": value.data_ptr(),
        "storage_base_pointer": value.untyped_storage().data_ptr(),
    }


@contextmanager
def observe_gemm_workspace(tokens):
    """Observe the pinned allocator only inside the original GEMM call."""
    observations = []
    if _require_tokens(tokens) == 1:
        yield observations
        return
    import torch
    from torch.utils._python_dispatch import TorchDispatchMode

    class ObserveNativeScratch(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            result = func(*args, **(kwargs or {}))
            if func is torch.ops.aten.empty.memory_format:
                # The pinned runtime creates FP32[F,m,n] only when F > 1.
                # Metadata observation neither retains storage nor changes math.
                observations.append(_tensor(result))
            return result

    with ObserveNativeScratch():
        yield observations


def close_workspace_observation(result, measured, tokens):
    """Close actual allocation metadata against this GEMM's generated factor."""
    enabled = _require_tokens(tokens) == 2
    observation = result["workspace_observation"]
    common._same(observation.get("enabled"), enabled, "workspace observation request")
    common._same(
        observation.get("allocation_lifetime_extended"),
        False,
        "workspace observation lifetime",
    )
    rows = observation["allocations"]
    if not enabled:
        common._same(rows, [], "M1 workspace observation disabled")
        return
    factor = measured["split_k"]
    m, n, k = measured["effective_shape_mnk"]
    common._same(k, 2048, "q_b workspace packed K")
    common._same(len(rows), int(factor > 1), "actual split-K allocation count")
    for row in rows:
        for key, expected in {
            "dtype": "torch.float32",
            "device": "cuda:0",
            "shape": [factor, m, n],
            "element_strides": [m * n, n, 1],
            "storage_offset": 0,
            "storage_bytes": factor * m * n * 4,
        }.items():
            common._same(row.get(key), expected, "actual split-K allocation " + key)
        if type(row.get("device_pointer")) is not int or row["device_pointer"] <= 0:
            raise common.QkvProbeError("actual split-K allocation pointer is absent")
        common._same(
            row["device_pointer"],
            row["storage_base_pointer"],
            "actual split-K storage pointer",
        )
    observed_bytes = sum(row["storage_bytes"] for row in rows)
    common._same(
        observed_bytes,
        measured["split_k_workspace_bytes_from_observed_factor"],
        "actual split-K allocation bytes versus generated factor",
    )
    measured.update(
        {
            "scratch_allocator_observation_enabled": True,
            "scratch_allocation_observed": bool(rows),
            "split_k_workspace_bytes_observed": observed_bytes,
            "scratch_allocations": rows,
            "scratch_allocation_source": {
                "file": _GEMM_RUNTIME_SOURCE,
                "sha256": result["deepgemm_source_files"][_GEMM_RUNTIME_SOURCE],
                "allocator": "torch::empty({split_k, m, n}, d.options().dtype(torch::kFloat))",
            },
            "actual_driver_parameter_array_observed": False,
        }
    )


def _worker(args):
    # Missing/untrusted files fail before Torch import or any CUDA initialization.
    norm_binding, hidden_raw = norm_input(
        args.norm_receipt, _norm_sha(args), args.expected_model_root_sha256, args.tokens
    )
    scale = scale_layout(args.tokens)
    sys.path.insert(0, str(_HERE.parents[2] / "src"))
    import layer_forward_probe as forward
    import layer_load_probe as load
    import reference_profile
    import verify_resident_operand_oracle as operands

    helpers = {}
    for module, digest in (
        (aot, "e15f2f924e1b40e8637a56932b1a93cf28ea33c81276b26c5ca59b226700e380"),
        (common, _COMMON_SHA256),
        (reference_profile, common._PROFILE_SHA256),
        (operands, common._PACKAGE_READER_SHA256),
        (forward, "7877d9dcb5812f0b1fff82bf29c293376ee4a660cd0b142ad98109b28a45d073"),
        (load, "8236dec469467d5c10276874c898970a03b98c75923b68f8ae5926f4ee80d365"),
    ):
        observed = aot.file_sha256(Path(module.__file__))
        common._same(observed, digest, "q_b helper " + module.__name__)
        helpers[module.__name__] = observed
    for name, digest in (
        ("config.json", operands._CONFIG_SHA256),
        ("model.safetensors.index.json", operands._INDEX_SHA256),
    ):
        common._same(
            aot.file_sha256(args.model_root / name), digest, "official " + name
        )
    for relative, digest in _SOURCES.items():
        common._same(aot.file_sha256(args.vllm_source / relative), digest, relative)
    quant_source = "csrc/libtorch_stable/quantization/w8a8/fp8/per_token_group_quant.cu"
    common._same(
        aot.file_sha256(args.vllm_source / quant_source),
        "1ad4e18b627643a32108a40219e21e7fd517aee5ff82f04f3ff7e5e282f34105",
        "native quant CUDA source",
    )
    aot.require_git_revision(
        args.deepgemm_source, common._DEEPGEMM_REVISION, "DeepGEMM"
    )
    dg_sources = {}
    for directory in (
        args.deepgemm_source / "csrc",
        args.deepgemm_source / "deep_gemm/include/deep_gemm",
    ):
        for path in sorted(directory.rglob("*")):
            if path.is_symlink():
                raise common.QkvProbeError("DeepGEMM source symlink")
            if path.is_file():
                dg_sources[str(path.relative_to(args.deepgemm_source))] = (
                    aot.file_sha256(path)
                )
    common._same(
        aot.sha256(aot.canonical_json(dg_sources)),
        common._DEEPGEMM_SOURCE_TREE_SHA256,
        "DeepGEMM content identity",
    )
    cache = args.output / "deepgemm-cache"
    common._same(
        os.environ.get("DG_JIT_CACHE_DIR"), str(cache), "q_b fresh cache environment"
    )
    if not cache.is_dir() or any(cache.iterdir()):
        raise common.QkvProbeError("q_b requires an empty fresh JIT cache")
    payloads, package_reads = {}, {}
    with operands._verified_package(args.package, args.expected_model_root_sha256) as (
        package,
        read,
    ):
        selected = q_b_package_inputs(package)
        common._same(
            package["plan"]["identity"]["source_layout_sha256"],
            operands._LAYOUT_SHA256,
            "q_b official layout",
        )
        for role, view in selected.items():
            payloads[role] = read(view["view_id"])
            package_reads[role] = {
                "view": view,
                "view_relative_offset": 0,
                "read_bytes": len(payloads[role]),
                "raw_sha256": aot.sha256(payloads[role]),
            }
        verification = package["verification"]
    # The retained Package reader's before/after checks are now closed.
    import torch
    import vllm
    from torch.utils.cpp_extension import CUDA_HOME
    from vllm.model_executor.kernels.linear.scaled_mm import deep_gemm as kernel_module
    from vllm.model_executor.layers.linear import ColumnParallelLinear
    from vllm.model_executor.layers.quantization.fp8 import Fp8LinearMethod
    from vllm.model_executor.layers.quantization.input_quant_fp8 import QuantFP8
    from vllm.model_executor.layers.quantization.utils import fp8_utils
    from vllm.utils import deep_gemm as dg_support

    torch.cuda.set_device(0)
    site_root = Path(vllm.__file__).resolve().parent.parent
    for relative, digest in _SOURCES.items():
        common._same(
            aot.file_sha256(site_root / relative), digest, "installed " + relative
        )
    artifacts = {}

    def remember(role, tensor, *, finite=True, logical=False):
        metadata = _tensor(tensor)
        if finite and not bool(torch.isfinite(tensor.float()).all().item()):
            raise common.QkvProbeError("nonfinite q_b tensor: " + role)
        observed = (
            tensor.detach().contiguous()
            if logical
            else torch.as_strided(
                tensor.detach(),
                (metadata["storage_bytes"] // tensor.element_size(),),
                (1,),
                storage_offset=0,
            )
        )
        raw = observed.view(torch.uint8).cpu().numpy().tobytes()
        (args.output / (role + ".bin")).write_bytes(raw)
        artifacts[role] = {
            **aot.artifact_receipt(role, role + ".bin", args.output),
            **metadata,
            "finite": True if finite else None,
            "byte_order": "logical-contiguous" if logical else "physical-storage",
        }
        return raw

    config = forward._make_vllm_config(args.model_root, 128, 64)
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
        if args.tokens == 2:
            common._same(
                profile.identity,
                norm_binding["worker_reference_profile"],
                "q_b and normalized input Worker profile",
            )
        hidden = (
            torch.frombuffer(bytearray(hidden_raw), dtype=torch.bfloat16)
            .to("cuda:0")
            .reshape(args.tokens, 2048)
        )
        topk = torch.empty((128, 2048), dtype=torch.int32, device="cuda:0")
        with forward._loaded_layer(args.model_root, 0, config, topk) as loaded:
            projection = loaded.module.self_attn.q_b_proj
            kernel = projection.quant_method.fp8_linear
            quantizer = kernel.quant_fp8
            if (
                type(projection) is not ColumnParallelLinear
                or type(projection.quant_method) is not Fp8LinearMethod
                or type(kernel) is not kernel_module.DeepGemmFp8BlockScaledMMKernel
                or type(quantizer) is not QuantFP8
                or getattr(quantizer._forward_method, "__func__", None)
                is not QuantFP8.forward_cuda
            ):
                raise common.QkvProbeError(
                    "actual q_b selector/native quant dispatch differs"
                )
            common._same(
                [projection.tp_size, projection.bias, kernel.use_deep_gemm_e8m0],
                [1, None, True],
                "q_b single-rank/no-bias/UE8M0",
            )
            parameters = {
                "weight": projection.weight,
                "weight_scale": projection.weight_scale_inv,
            }
            for role, value in parameters.items():
                view = selected[role]
                common._same(
                    [
                        str(value.dtype),
                        list(value.shape),
                        list(value.stride()),
                        value.storage_offset(),
                        value.untyped_storage().nbytes(),
                    ],
                    [
                        "torch.float8_e4m3fn" if role == "weight" else "torch.int32",
                        view["shape"],
                        view["element_strides"],
                        0,
                        view["bytes"],
                    ],
                    "native finalized q_b " + role,
                )
                common._same(
                    remember(role, value, finite=role != "weight_scale")
                    == payloads[role],
                    True,
                    "published/native finalized q_b bytes " + role,
                )
            common._same(
                remember("normalized_q_c", hidden) == hidden_raw,
                True,
                "uploaded real normalized_q_c",
            )
            original_quant = fp8_utils.per_token_group_quant_fp8_packed_for_deepgemm
            original_gemm = kernel_module.fp8_gemm_nt
            if original_gemm is not dg_support.fp8_gemm_nt:
                raise common.QkvProbeError(
                    "q_b actual DeepGEMM wrapper binding differs"
                )
            observed_quant, observed_gemm, workspace_observations = [], [], []

            def quant(*values, **options):
                if (
                    observed_quant
                    or len(values) != 1
                    or values[0].data_ptr() != hidden.data_ptr()
                ):
                    raise common.QkvProbeError(
                        "q_b needs one original-input quant call"
                    )
                common._same(
                    options,
                    {"group_size": 128, "use_ue8m0": True},
                    "q_b actual quant options",
                )
                result = original_quant(*values, **options)
                observed_quant.append(result)
                return result

            def gemm(*values, **options):
                if observed_gemm or len(observed_quant) != 1 or len(values) != 3:
                    raise common.QkvProbeError("q_b needs one real quant-to-GEMM call")
                common._same(
                    options, {"is_deep_gemm_e8m0_used": True}, "q_b actual GEMM options"
                )
                common._same(
                    [v.data_ptr() for pair in values[:2] for v in pair],
                    [v.data_ptr() for v in (*observed_quant[0], *parameters.values())],
                    "q_b actual GEMM operand pointers",
                )
                with observe_gemm_workspace(args.tokens) as allocations:
                    result = original_gemm(*values, **options)
                workspace_observations.extend(allocations)
                observed_gemm.append(values)
                return result

            torch.cuda.synchronize(0)
            _phase_marker(_MEASURE_BEGIN)
            # Observers delegate the original call with its original arguments.
            # In particular they never replace/resize the Oracle scale tensor.
            with (
                patch.object(
                    fp8_utils, "per_token_group_quant_fp8_packed_for_deepgemm", quant
                ),
                patch.object(kernel_module, "fp8_gemm_nt", gemm),
            ):
                output, bias = projection(hidden)
            torch.cuda.synchronize(0)
            _phase_marker(_MEASURE_END)
            common._same(
                [len(observed_quant), len(observed_gemm), bias],
                [1, 1, None],
                "q_b original forward observed",
            )
            q_input, input_scale = observed_quant[0]
            for value, dtype, shape, strides, size in (
                (
                    q_input,
                    "torch.float8_e4m3fn",
                    [args.tokens, 2048],
                    [2048, 1],
                    args.tokens * 2048,
                ),
                (
                    input_scale,
                    "torch.int32",
                    scale["shape"],
                    scale["element_strides"],
                    scale["logical_span_bytes"],
                ),
                (
                    output,
                    "torch.bfloat16",
                    [args.tokens, 16384],
                    [16384, 1],
                    args.tokens * 32768,
                ),
            ):
                common._same(
                    [
                        str(value.dtype),
                        list(value.shape),
                        list(value.stride()),
                        value.storage_offset(),
                        value.untyped_storage().nbytes(),
                    ],
                    [dtype, shape, strides, 0, size],
                    "q_b actual intermediate metadata",
                )
            common._same(
                output.data_ptr(),
                observed_gemm[0][2].data_ptr(),
                "q_b returned original GEMM output",
            )
            remember("input_fp8", q_input)
            scale_raw = remember("oracle_input_scale", input_scale, finite=False)
            candidate = prepare_candidate_scale(scale_raw, args.tokens)
            (args.output / "candidate_input_scale.bin").write_bytes(candidate)
            artifacts["candidate_input_scale"] = {
                **aot.artifact_receipt(
                    "candidate_input_scale", "candidate_input_scale.bin", args.output
                ),
                "prepared_not_observed": True,
                "dtype": "torch.int32",
                "shape": scale["shape"],
                "element_strides": scale["element_strides"],
                "mathematical_bytes": scale["mathematical_bytes"],
                "padding_bytes": scale["padding_bytes"],
                "all_padding_zero": True,
                "uploaded_to_oracle": False,
            }
            q = output.view(args.tokens, 64, 256)
            q_nope, q_pe = q.split([192, 64], dim=-1)
            transposed = q_nope.transpose(0, 1)
            for value, shape, strides, offset in (
                (q, [args.tokens, 64, 256], [16384, 256, 1], 0),
                (q_nope, [args.tokens, 64, 192], [16384, 256, 1], 0),
                (q_pe, [args.tokens, 64, 64], [16384, 256, 1], 192),
                (transposed, [64, args.tokens, 192], [256, 16384, 1], 0),
            ):
                common._same(
                    [
                        list(value.shape),
                        list(value.stride()),
                        value.storage_offset(),
                        value.untyped_storage().data_ptr(),
                    ],
                    [shape, strides, offset, output.data_ptr()],
                    "q_b upstream q split view",
                )
            remember("q_output", q)
            remember("q_nope", q_nope, logical=True)
            remember("q_pe", q_pe, logical=True)
            readonly = {"normalized_q_c": hidden, **parameters}
            for role, value in readonly.items():
                before = dict(artifacts[role])
                common._same(
                    remember(role, value, finite=role != "weight_scale")
                    == (hidden_raw if role == "normalized_q_c" else payloads[role]),
                    True,
                    "q_b readonly bytes " + role,
                )
                common._same(artifacts[role], before, "q_b readonly metadata " + role)
            selector = {
                "projection": type(projection).__module__
                + "."
                + type(projection).__qualname__,
                "quant_method": type(projection.quant_method).__module__
                + "."
                + type(projection.quant_method).__qualname__,
                "kernel": type(kernel).__module__ + "." + type(kernel).__qualname__,
                "quant_dispatch": quantizer._forward_method.__func__.__qualname__,
            }
            methods = {}
            for name, function in (
                ("projection_forward", projection.forward.__func__),
                ("quant_method_apply", projection.quant_method.apply.__func__),
                ("block_scaled_apply", kernel.apply_weights.__func__),
                ("deepgemm_apply", kernel.apply_block_scaled_mm.__func__),
                ("quant_dispatch_forward", quantizer.forward.__func__),
                ("quant_forward_cuda", QuantFP8.forward_cuda),
                ("packed_quant", original_quant),
                ("gemm", original_gemm),
            ):
                path = Path(inspect.getsourcefile(function)).resolve()
                if not path.is_relative_to(site_root):
                    raise common.QkvProbeError("q_b callable is outside installed vLLM")
                relative = str(path.relative_to(site_root))
                common._same(
                    aot.file_sha256(path),
                    _SOURCES[relative],
                    "actual q_b callable source",
                )
                methods[name] = {
                    "module": function.__module__,
                    "qualname": function.__qualname__,
                    "file": relative,
                    "source_sha256": _SOURCES[relative],
                    "function_sha256": aot.sha256(inspect.getsource(function).encode()),
                }
            load_receipt = loaded.load_receipt
            transposed_metadata = _tensor(transposed)
            profile_identity = profile.identity
        # Drop retained module/tensor references before publishing worker success.
        observed_quant.clear()
        observed_gemm.clear()
        parameters.clear()
        readonly.clear()
        projection = kernel = quantizer = value = q_input = input_scale = output = q = (
            q_nope
        ) = q_pe = transposed = loaded = None
        hidden = topk = None
        torch.cuda.synchronize(0)
    common._json(
        args.output / "worker.json",
        {
            "worker_execution_completed": True,
            "measurement_completed": False,
            "aot_bundle": False,
            "parity_verified": False,
            "full_layer_execution": False,
            "scope": "one real finalized layer0 q_b forward on frozen normalized_q_c; not attention/layer execution",
            "tokens": args.tokens,
            "expected_model_root_sha256": args.expected_model_root_sha256,
            "norm_input_binding": norm_binding,
            "package_verification": verification,
            "package_reads": package_reads,
            "native_finalized_operands_byte_exact": True,
            "native_layer_load": load_receipt,
            "selector": selector,
            "methods": methods,
            "worker_reference_profile": profile_identity,
            "vllm_source_extension": _SOURCES,
            "helper_source_sha256": helpers,
            "raw_artifacts": artifacts,
            "q_nope_transposed_view": transposed_metadata,
            "readonly_operands_unchanged": True,
            "gemm_calls": 1,
            "warmup_calls": 0,
            "gemm_calls_scope": "marked q_b forward only; native layer preparation is separate",
            "workspace_observation": {
                "enabled": args.tokens == 2,
                "allocations": workspace_observations,
                "allocation_lifetime_extended": False,
                "scope": "original measured GEMM call only",
            },
            "quant": {
                "op": "torch.ops._C.per_token_group_fp8_quant_packed",
                "oracle_span_bytes": artifacts["oracle_input_scale"]["bytes"],
                "scale_layout": scale,
                "oracle_scale_storage_modified": False,
                "candidate_prepared_bytes": 64,
                "candidate_padding_bytes": scale["padding_bytes"],
                "candidate_scale_used_by_oracle": False,
                "upstream_fixed_programmatic_stream_serialization_allowed": True,
                "cuda_source": quant_source,
                "cuda_source_sha256": aot.file_sha256(args.vllm_source / quant_source),
                "native_library": profile_identity["sources"]["native_library"],
                "loaded_library_path": profile_identity["sources"][
                    "native_library_loaded_path"
                ],
            },
            "deepgemm_pdl": False,
            "deepgemm_revision": common._DEEPGEMM_REVISION,
            "deepgemm_source_files": dg_sources,
            "cuda_home": str(CUDA_HOME),
            "nvcc_version": aot.nvcc_version(Path(CUDA_HOME)),
            "native_plan_workspace_finalized": False,
            "probe_source_sha256": aot.file_sha256(Path(__file__)),
        },
    )


def _parent(args):
    scale = scale_layout(args.tokens)
    staging = Path(
        tempfile.mkdtemp(prefix=f".{args.output.name}.q_b-", dir=args.output.parent)
    )
    (staging / "deepgemm-cache").mkdir()
    environment = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith(("DG_", "CUBLAS_LOG", "CUBLASLT_LOG"))
    }
    environment.update(
        {
            "DG_JIT_CACHE_DIR": str(staging / "deepgemm-cache"),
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
    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--worker",
        "--expected-model-root-sha256",
        args.expected_model_root_sha256,
        "--tokens",
        str(args.tokens),
        "--norm-receipt-sha256",
        _norm_sha(args),
    ]
    for name in _PATH_ARGS:
        command.extend(
            [
                "--" + name.replace("_", "-"),
                str(staging if name == "output" else getattr(args, name)),
            ]
        )
    try:
        with (
            (staging / "worker.stdout.log").open("wb") as stdout,
            (staging / "worker.stderr.log").open("wb") as stderr,
        ):
            worker = subprocess.run(
                command,
                env=environment,
                stdout=stdout,
                stderr=stderr,
                check=False,
                timeout=600,
            )
        if worker.returncode:
            raise common.QkvProbeError(
                f"q_b worker failed: exit {worker.returncode}; retained {staging}"
            )
        result = json.loads(read_regular(staging / "worker.json", 8 * 1024 * 1024))
        common._same(
            result.get("worker_execution_completed"), True, "q_b worker completion"
        )
        common._same(
            result.get("measurement_completed"), False, "q_b unpublished state"
        )
        common._same(result.get("tokens"), args.tokens, "q_b measured token count")
        norm_binding, hidden = norm_input(
            args.norm_receipt,
            _norm_sha(args),
            args.expected_model_root_sha256,
            args.tokens,
        )
        common._same(
            result["norm_input_binding"], norm_binding, "unchanged bound Norm input"
        )
        expected_raw = {
            "normalized_q_c": args.tokens * 4096,
            "weight": 33554432,
            "weight_scale": 262144,
            "input_fp8": args.tokens * 2048,
            "oracle_input_scale": scale["logical_span_bytes"],
            "candidate_input_scale": 64,
            "q_output": args.tokens * 32768,
            "q_nope": args.tokens * 24576,
            "q_pe": args.tokens * 8192,
        }
        common._same(
            sorted(result["raw_artifacts"]),
            sorted(expected_raw),
            "q_b raw role closure",
        )
        retained = {}
        for role, size in expected_raw.items():
            row = result["raw_artifacts"][role]
            common._same(
                [row["role"], row["file"], row["bytes"]],
                [role, role + ".bin", size],
                "q_b raw artifact identity",
            )
            raw = read_regular(staging / row["file"], size)
            common._same(
                [len(raw), aot.sha256(raw)],
                [size, row["sha256"]],
                "q_b retained raw " + role,
            )
            if role not in ("weight", "weight_scale"):
                retained[role] = raw
        common._same(
            retained["normalized_q_c"] == hidden, True, "q_b original normalized bytes"
        )
        common._same(
            prepare_candidate_scale(retained["oracle_input_scale"], args.tokens)
            == retained["candidate_input_scale"],
            True,
            "q_b prepared candidate scale",
        )
        for role, start, length in (("q_nope", 0, 384), ("q_pe", 384, 128)):
            split = b"".join(
                retained["q_output"][head * 512 + start : head * 512 + start + length]
                for head in range(args.tokens * 64)
            )
            common._same(
                split == retained[role],
                True,
                "q_b full-output/split byte closure " + role,
            )
        sources = sorted((staging / "deepgemm-cache/cache").glob("*/kernel.cu"))
        texts = {path: read_regular(path, 65536).decode() for path in sources}
        log = read_regular(staging / "worker.stdout.log", 64 * 1024 * 1024).decode()
        phases = jit_phases(log, texts)
        target = phases["measured"]
        result["observed_jit"] = measured = measurement_evidence(
            target["log"], [texts[path] for path in target["sources"]], args.tokens
        )
        close_workspace_observation(result, measured, args.tokens)
        result["measurement_log_phase"] = {
            "begin_marker": _MEASURE_BEGIN,
            "end_marker": _MEASURE_END,
            "measured_log_sha256": target["log_sha256"],
            "postlude_sha256": phases["postlude_sha256"],
        }
        preparation = phases["preparation"]
        result["preparation_jit"] = {
            "log_sha256": preparation["log_sha256"],
            "loaded_cubins": preparation["loaded_cubins"],
            "nvcc_commands": preparation["nvcc_commands"],
            "actual_config_logs": [
                line
                for line in preparation["log"].splitlines()
                if line.startswith("GemmDesc(")
            ],
            "jit_artifacts": [],
            "scope": "original native layer preparation; not measured q_b forward",
        }
        roles = (
            ["weight", "input_fp8", "weight_scale", "oracle_input_scale", "q_output"]
            if measured["ab_swap"]
            else [
                "input_fp8",
                "weight",
                "oracle_input_scale",
                "weight_scale",
                "q_output",
            ]
        )
        common._same(
            [row["device_pointer"] for row in measured["tma"]],
            [result["raw_artifacts"][role]["device_pointer"] for role in roles],
            "q_b actual TMA pointer/operand closure",
        )
        input_scale_tma = measured["tma"][3 if measured["ab_swap"] else 2]
        common._same(
            input_scale_tma["outer_stride_elements"]
            * input_scale_tma["global_dimensions"][1]
            * input_scale_tma["element_bytes"],
            scale["padded_tma_bytes"],
            "q_b actual scale TMA footprint",
        )
        loaded = target["loaded_cubins"]
        commands = target["nvcc_commands"]
        invocations = [
            aot.validate_deepgemm_nvcc_command(
                command,
                Path(result["cuda_home"]),
                sources[0],
                sources[0].with_name("kernel.cubin"),
                aot.DeepGemmNvccPolicy(common._NVCC_OPTIONS),
            )
            for command in preparation["nvcc_commands"] + commands
        ]
        roots = {item.include_root for item in invocations}
        if len(roots) != 1:
            raise common.QkvProbeError("q_b actual JIT include roots differ")
        include_root = roots.pop()
        headers = {}
        upstream_include = args.deepgemm_source / "deep_gemm/include"
        for source in sorted((upstream_include / "deep_gemm").rglob("*")):
            if source.is_file():
                relative = str(source.relative_to(upstream_include))
                digest = aot.sha256(read_regular(source, 4 * 1024 * 1024))
                common._same(
                    digest,
                    result["deepgemm_source_files"]["deep_gemm/include/" + relative],
                    "unchanged source header",
                )
                common._same(
                    aot.sha256(read_regular(include_root / relative, 4 * 1024 * 1024)),
                    digest,
                    "q_b actual compiler header",
                )
                headers[relative] = digest
        if not headers:
            raise common.QkvProbeError("q_b empty native header tree")
        result["jit_header_sha256"] = headers
        # The actual JIT include root also owns CUTLASS/CuTe. This complete tree
        # was independently reconciled with f3fde583...; image presence alone
        # is not source provenance. No vendor source is copied by this probe.
        cutlass = {}
        for name in ("cutlass", "cute"):
            tree = include_root / name
            if tree.is_symlink() or not tree.is_dir():
                raise common.QkvProbeError("q_b CUTLASS/CuTe include tree missing")
            for path in sorted(tree.rglob("*")):
                if path.is_symlink() or not (path.is_file() or path.is_dir()):
                    raise common.QkvProbeError("q_b non-regular CUTLASS/CuTe entry")
                if path.is_file():
                    cutlass[str(path.relative_to(include_root))] = aot.sha256(
                        read_regular(path, 4 * 1024 * 1024)
                    )
        digest = aot.sha256(aot.canonical_json(cutlass))
        common._same(
            [len(cutlass), digest],
            [802, "f842ecf2ab9e67846a0504a4195f59874797bde213f0ff78f2e2004178849fb0"],
            "q_b actual CUTLASS/CuTe headers",
        )
        result["jit_cutlass"] = {
            "revision": "f3fde58372d33e9a5650ba7b80fc48b3b49d40c8",
            "header_files": cutlass,
            "headers_sha256": digest,
        }
        result["nvcc_commands"] = commands
        result["nvcc_command_validation_scope"] = (
            "common fresh cache root and compiler options; not a claimed per-command temporary/cache mapping"
        )
        result["loaded_cubins"] = loaded
        result["jit_artifacts"] = []
        for source in sources:
            cubin = source.with_name("kernel.cubin")
            read_regular(cubin, 8 * 1024 * 1024)
            symbols = aot.kernel_entry_symbols(Path(result["cuda_home"]), cubin)
            if len(symbols) != 1:
                raise common.QkvProbeError("q_b cubin must have one native entry")
            destination = (
                result["jit_artifacts"]
                if source in target["sources"]
                else result["preparation_jit"]["jit_artifacts"]
            )
            destination.append(
                {
                    "source": aot.artifact_receipt(
                        "generated_source", str(source.relative_to(staging)), staging
                    ),
                    "cubin": aot.artifact_receipt(
                        "generated_cubin", str(cubin.relative_to(staging)), staging
                    ),
                    "binary": aot.inspect_single_elf_no_ptx(
                        Path(result["cuda_home"]), cubin
                    ),
                    "entry_symbols": symbols,
                }
            )
        result["log_artifacts"] = [
            aot.artifact_receipt("raw_log", name, staging)
            for name in ("worker.stdout.log", "worker.stderr.log")
        ]
        common._same(
            aot.file_sha256(Path(__file__)),
            result["probe_source_sha256"],
            "unchanged probe",
        )
        result["measurement_completed"] = True
        common._json(staging / "measurement.json", result)
        aot.publish_staging_directory(staging, args.output)
    except Exception as error:
        # Staging is diagnostic-only; never leave its success-named receipt on failure.
        (staging / "measurement.json").unlink(missing_ok=True)
        common._json(
            staging / "failure.json",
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
    for name in _PATH_ARGS:
        parser.add_argument("--" + name.replace("_", "-"), type=Path, required=True)
    parser.add_argument("--expected-model-root-sha256", required=True)
    token_arguments(parser)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    try:
        if re.fullmatch(r"[0-9a-f]{64}", args.expected_model_root_sha256) is None:
            raise common.QkvProbeError("invalid external Model root SHA-256")
        for name in _PATH_ARGS:
            path = getattr(args, name).absolute()
            if any(p.is_symlink() for p in (path, *path.parents)):
                raise common.QkvProbeError("symlink argument: " + name)
            setattr(args, name, path)
        if not args.worker and args.output.exists():
            raise common.QkvProbeError("output must be a fresh nonexistent directory")
        _worker(args) if args.worker else _parent(args)
        return 0
    except Exception as error:  # noqa: BLE001 -- report failed CUDA/import/publication without acceptance
        print(json.dumps({"measurement_completed": False, "error": str(error)}))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
