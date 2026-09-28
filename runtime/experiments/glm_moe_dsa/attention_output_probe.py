"""Offline layer0 o-proj measurement through the unchanged pinned vLLM module.

Only the externally bound value-latent-BMM input is admitted. No attention,
dense/head, Mirage Plugin, or changed-precision Oracle runs here. The 512-byte
candidate scale is prepared separately; the Oracle keeps its 500-byte storage.
"""

from __future__ import annotations

import argparse
import ctypes
import inspect
import json
import os
import re
import subprocess
import sys
import tempfile
from contextlib import contextmanager, nullcontext
from pathlib import Path
from unittest.mock import patch

import q_b_probe as qb

common, aot = qb.common, qb.aot
_HERE = Path(__file__).resolve().parent
_INPUT_RECEIPT_SHA256 = (
    "8c87880226e1a6d8e1d4d4a0ad56524c09b37cff5ee1ace97c63e8ec34bde064"
)
_INPUT_SHA256 = "736a70692272c5f7ea7d84977bfcc9fb07181242fdcb3ec9c7ee77e0fca41719"
_MODEL_ROOT_SHA256 = "dc82c2af0f675e64ea5f56628b16f1dee47de05ac863e93b217c0396d5c0c704"
_PATH_ARGS = (
    "package",
    "model_root",
    "vllm_source",
    "deepgemm_source",
    "image_binding",
    "input_receipt",
    "input_raw",
    "output",
)
_BEGIN = "MIRAGE_ATTENTION_OUTPUT_MEASUREMENT_BEGIN"
_END = "MIRAGE_ATTENTION_OUTPUT_MEASUREMENT_END"
_HELPERS = {
    "q_b_probe.py": "7af9da4470074d8521a148a9e5f0a23f1c093ea1f868d22a08350e5fc45a4eba",
    "qkv_a_probe.py": "d2efdd27f0d6ace4aeb0d1272780b3343ec3ece17159b7ebc2943767eca08319",
    "reference_profile.py": common._PROFILE_SHA256,
    "verify_resident_operand_oracle.py": common._PACKAGE_READER_SHA256,
    "layer_forward_probe.py": "7877d9dcb5812f0b1fff82bf29c293376ee4a660cd0b142ad98109b28a45d073",
    "layer_load_probe.py": "8236dec469467d5c10276874c898970a03b98c75923b68f8ae5926f4ee80d365",
}
_QUANT_SOURCE = "csrc/libtorch_stable/quantization/w8a8/fp8/per_token_group_quant.cu"
_QUANT_SHA256 = "1ad4e18b627643a32108a40219e21e7fd517aee5ff82f04f3ff7e5e282f34105"
_NVCC_SHA256 = "fbb111f057786ddd10ba723d993cc7dd43abf978b6baa32fedd3c9d806dc79e1"
_RAW_BYTES = {
    "input_bf16": 32768,
    "weight": 100663296,
    "weight_scale": 786432,
    "input_fp8": 16384,
    "oracle_input_scale": 500,
    "candidate_input_scale": 512,
    "o_output": 12288,
    "input_bf16_after": 32768,
    "weight_after": 100663296,
    "weight_scale_after": 786432,
}
_WEIGHTS = (
    (
        "weight",
        "weight",
        "fp8_e4m3",
        1,
        [6144, 16384],
        [16384, 1],
        100663296,
        "b04bfbfda0fe93fa4896e757b966cd622f188dbfb38b47a1211e9b43a0757d42",
    ),
    (
        "weight_scale",
        "inverse_scale",
        "int32",
        4,
        [6144, 32],
        [1, 6144],
        786432,
        "46b9f88cfe6ca70032e909fcd48ec71ea6fbc784017bebc1dbe22ffc80050a2f",
    ),
)


def attention_output_package_inputs(package):
    """Narrow already root-verified metadata; the existing reader owns FDs."""
    common._same(
        package["verification"]["model_index_sha256"],
        _MODEL_ROOT_SHA256,
        "o-proj Package root",
    )
    for key, expected in {
        "model_id": "zai-org/GLM-5.3",
        "revision": "187fb9fff6319062325ff825627ef6db084d9bc6",
        "graph_variant": "base-text-greedy-no-mtp-prefix-1-v1",
        "target_sm": "sm_121",
        "kernel_plugin_abi": 1,
        "checkpoint_storage_dtype": "fp8",
        "compute_dtype": "bf16",
        "accumulation_dtype": "fp32",
        "source_layout_sha256": "395d1b9e5efbd01780a774f9461668ee70cc61a611d0479a05ada9b44bcfcbbb",
    }.items():
        common._same(package["plan"]["identity"].get(key), expected, "Package " + key)
    selected = {}
    for role, suffix, dtype, width, shape, strides, size, digest in _WEIGHTS:
        matches = [
            v
            for v in package["views"]
            if v["view_id"] == "resident.layer.0.attention_output." + suffix
        ]
        if len(matches) != 1:
            raise common.QkvProbeError("o-proj requires one published " + role)
        for key, expected in {
            "dtype": dtype,
            "element_bytes": width,
            "shape": shape,
            "element_strides": strides,
            "bytes": size,
            "length": size,
            "sha256": digest,
        }.items():
            common._same(matches[0].get(key), expected, "o-proj " + role + " " + key)
        selected[role] = matches[0]
    nodes = [
        n
        for n in package["plan"]["nodes"]
        if n["node_id"] == "layer.0.attention_output"
    ]
    if len(nodes) != 1:
        raise common.QkvProbeError("o-proj requires one node")
    for key, expected in {
        "node_kind": "resident",
        "kernel_plugin_abi": 1,
        "kernel_id": "glm_moe_dsa.fp8_attention_output.v1",
        "dependencies": ["layer.0.value_latent"],
        "inputs": ["activation.layer.0.attention_value"],
        "outputs": ["activation.layer.0.attention_output"],
        "mutable_state": [],
        "resident_views": [v["view_id"] for v in selected.values()],
    }.items():
        common._same(nodes[0].get(key), expected, "o-proj node " + key)
    for name, shape, strides, size in (
        ("attention_value", [1, 64, 256], [16384, 256, 1], 32768),
        ("attention_output", [1, 6144], [6144, 1], 12288),
    ):
        rows = [
            b
            for b in package["plan"]["buffers"]
            if b["buffer_id"] == "activation.layer.0." + name
        ]
        if len(rows) != 1:
            raise common.QkvProbeError("o-proj requires one buffer " + name)
        for key, expected in {
            "dtype": "bf16",
            "element_bytes": 2,
            "shape": shape,
            "element_strides": strides,
            "bytes": size,
        }.items():
            common._same(rows[0].get(key), expected, "o-proj buffer " + key)
    return selected


def read_model_metadata(model_root: Path, name: str) -> bytes:
    """Offline source metadata only: permit a standard same-repository HF blob.

    Package and raw-artifact inputs still reject links. The caller separately
    requires the official content SHA; this does not authorize arbitrary links.
    """
    if name not in ("config.json", "model.safetensors.index.json"):
        raise common.QkvProbeError("unsupported source metadata name")
    source = model_root / name
    if source.is_symlink():
        target = os.readlink(source)
        if (model_root.parent.name != "snapshots"
                or re.fullmatch(r"[0-9a-f]{40}", model_root.name) is None
                or re.fullmatch(r"\.\./\.\./blobs/(?:[0-9a-f]{40}|[0-9a-f]{64})", target) is None):
            raise common.QkvProbeError("source metadata link is not a standard HF blob")
        source = model_root.parent.parent / "blobs" / Path(target).name
    # Bounded nonblocking open + actual-FD regular-file/identity checks. A blob
    # symlink, FIFO or symlinked parent remains forbidden by this shared helper.
    return qb.read_regular(source, 16 * 1024**2)


def bound_input(receipt_path: Path, raw_path: Path):
    """Read the fixed external BMM input, never synthesize or recompute it."""
    encoded = qb.read_regular(receipt_path, 4 * 1024**2)
    common._same(aot.sha256(encoded), _INPUT_RECEIPT_SHA256, "external BMM receipt SHA")
    document = json.loads(encoded)
    raw = qb.read_regular(raw_path, 32768)
    common._same(len(raw), 32768, "value BMM input bytes")
    common._same(aot.sha256(raw), _INPUT_SHA256, "value BMM input SHA")
    artifact = document["raw_artifacts"]["value_latent_bmm.output.storage"]
    common._same(
        [artifact["bytes"], artifact["sha256"]],
        [32768, _INPUT_SHA256],
        "bound BMM artifact",
    )
    return {
        "receipt_sha256": _INPUT_RECEIPT_SHA256,
        "raw_sha256": _INPUT_SHA256,
        "artifact": artifact,
        "original_tensor": document["calls"][1]["result"],
        "worker_reference_profile": document["worker_reference_profile"],
        "torch_git_version": document["torch_git_version"],
        "scope": "frozen token42/position0 value-latent BMM output; no recomputation",
    }, raw


def prepare_candidate_scale(oracle_span: bytes) -> bytes:
    """Prepare, do not observe or upload, a separate four-row TMA footprint."""
    common._same(len(oracle_span), 500, "Oracle scale span bytes")
    candidate = bytearray(512)
    for offset in range(0, 500, 16):
        candidate[offset : offset + 4] = oracle_span[offset : offset + 4]
    if candidate[:500] != oracle_span:
        raise common.QkvProbeError("Oracle scale padding was not zero")
    return bytes(candidate)


@contextmanager
def observe_projection(
    hidden, parameters, quant_module, gemm_module, *, allocation_capture=None
):
    """Observe external original calls without replacing tensors or arithmetic."""
    original_quant = quant_module.per_token_group_quant_fp8_packed_for_deepgemm
    original_gemm = gemm_module.fp8_gemm_nt
    observed = {"quant": [], "gemm": [], "allocations": []}

    def quant(*values, **options):
        if (
            observed["quant"]
            or len(values) != 1
            or values[0].data_ptr() != hidden.data_ptr()
        ):
            raise common.QkvProbeError("o-proj needs one original-input quant call")
        common._same(
            options, {"group_size": 128, "use_ue8m0": True}, "o-proj quant options"
        )
        result = original_quant(*values, **options)
        observed["quant"].append(result)
        return result

    def gemm(*values, **options):
        if observed["gemm"] or len(observed["quant"]) != 1 or len(values) != 3:
            raise common.QkvProbeError("o-proj needs one quant-to-GEMM call")
        common._same(options, {"is_deep_gemm_e8m0_used": True}, "o-proj GEMM options")
        common._same(
            [v.data_ptr() for pair in values[:2] for v in pair],
            [v.data_ptr() for v in (*observed["quant"][0], *parameters.values())],
            "o-proj original GEMM pointers",
        )
        # Enter at this external native-call boundary, inside any opaque vLLM
        # custom op; an outer TorchDispatch mode can be suspended by that op.
        context = allocation_capture() if allocation_capture else nullcontext([])
        with context as allocations:
            result = original_gemm(*values, **options)
            observed["allocations"].extend(allocations)
        observed["gemm"].append(values)
        return result

    with (
        patch.object(
            quant_module, "per_token_group_quant_fp8_packed_for_deepgemm", quant
        ),
        patch.object(gemm_module, "fp8_gemm_nt", gemm),
    ):
        yield observed
        common._same(
            [len(observed["quant"]), len(observed["gemm"])],
            [1, 1],
            "o-proj original forward observed",
        )


def measurement_evidence(log: str, sources: dict):
    """Close fresh cache ownership and decode observed o-proj JIT text only."""
    lines = log.splitlines(keepends=True)
    for marker in (_BEGIN, _END):
        if log.count(marker) != 1 or lines.count(marker + "\n") != 1:
            raise common.QkvProbeError("o-proj requires unique exact phase boundaries")
    begin, end = (lines.index(marker + "\n") for marker in (_BEGIN, _END))
    if begin >= end:
        raise common.QkvProbeError("o-proj phase boundaries reversed")
    postlude = "".join(lines[end + 1 :])
    if re.search(
        r"^(GemmDesc\(|Making TMA desc:|Launch kernel with |Loading CUBIN:|Running NVCC command:)",
        postlude,
        re.MULTILINE,
    ):
        raise common.QkvProbeError("o-proj JIT/launch appeared after measured phase")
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
                    "unknown/duplicate loaded o-proj cache entry"
                )
            if sources[source] not in text:
                raise common.QkvProbeError(
                    "generated source absent from its loaded phase"
                )
            claimed.add(source)
            selected.append(source)
        common._same(len(commands), len(selected), "phase fresh compiler count")
        phases[name] = {
            "log": text,
            "log_sha256": aot.sha256(text.encode()),
            "sources": selected,
            "loaded_cubins": loaded,
            "nvcc_commands": commands,
        }
    common._same(
        sorted(map(str, claimed)), sorted(map(str, sources)), "fresh cache closure"
    )
    phases["postlude_sha256"] = aot.sha256(postlude.encode())
    target = phases["measured"]
    return {
        "phases": phases,
        "observed_jit": _measured_gemm(
            target["log"], [sources[path] for path in target["sources"]]
        ),
    }


def _measured_gemm(log, sources):
    configs = [line for line in log.splitlines() if line.startswith("GemmDesc(")]
    if len(configs) != 1:
        raise common.QkvProbeError("o-proj needs one actual GEMM config")
    config = configs[0]
    dimensions = re.search(r"\bm=(\d+), n=(\d+), k=(\d+),", config)
    effective = [] if dimensions is None else [int(v) for v in dimensions.groups()]
    if effective not in ([6144, 1, 16384], [1, 6144, 16384]):
        raise common.QkvProbeError("o-proj actual GEMM shape differs")
    m, n, k = effective
    gemms = re.findall(r"sm120_fp8_fp4_gemm_1d1d_impl<([^>]+)>", "\n".join(sources))
    if len(gemms) != 1:
        raise common.QkvProbeError("one generated o-proj GEMM is required")
    args = [v.strip() for v in gemms[0].split(",")]
    if len(args) != 27 or any(
        re.fullmatch(r"\d+", v) is None for v in args[:16] + args[25:]
    ):
        raise common.QkvProbeError("o-proj generated template ABI differs")
    common._same(
        args[:6], ["0", str(n), "16384", "128", "128", "1"], "generated dimensions"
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
        "o-proj generated arithmetic",
    )
    factor = int(args[26])
    if factor < 1 or factor > 32 or 32 % factor:
        raise common.QkvProbeError("o-proj split-K does not divide 32 SF tiles")
    fields = (
        "block_m",
        "block_n",
        "block_k",
        "swizzle_a_mode",
        "swizzle_b_mode",
        "swizzle_cd_mode",
        "num_stages",
        "num_tma_threads",
        "num_math_threads",
        "num_sms",
    )
    expected_fields = dict(zip(fields, map(int, args[6:16])))
    expected_fields.update(
        num_threads=int(args[13]) + int(args[14]), store_block_m=int(args[25])
    )
    for field, expected in expected_fields.items():
        values = re.findall(r"\b" + field + r"=(\d+)\b", config)
        if not values or any(int(v) != expected for v in values):
            raise common.QkvProbeError("o-proj config/template differs: " + field)
    common._same(int(args[15]), 48, "o-proj actual target SM count")
    reductions = re.findall(r"sm120_split_k_reduce_impl<([^>]+)>", "\n".join(sources))
    common._same(
        [[v.strip() for v in row.split(",")] for row in reductions],
        [["cutlass::bfloat16_t", str(factor)]] if factor > 1 else [],
        "reduce source",
    )
    common._same(len(sources), 1 + int(factor > 1), "o-proj source count")
    rows = re.findall(
        r"Launch kernel with \{(\d+), (\d+)\} x (\d+), shared memory: (\d+) bytes, "
        r"cluster: (\d+), pdl: (\d+), stream: (-?\d+)",
        log,
    )
    common._same(len(rows), 1 + int(factor > 1), "o-proj actual launch count")
    shared = re.findall(r"\bsmem_size=(\d+)\b", config)
    if len(shared) != 1:
        raise common.QkvProbeError("o-proj shared memory is ambiguous")
    launches = []
    for index, row in enumerate(rows):
        x, y, threads, smem, cluster, pdl, stream = map(int, row)
        common._same(
            [x, y, threads, smem, cluster, pdl],
            [48, 1, int(args[13]) + int(args[14]), int(shared[0]), 1, 0]
            if index == 0
            else [24, 1, 256, 0, 0, 0],
            "o-proj actual launch",
        )
        if index and stream != launches[0]["stream_id"]:
            raise common.QkvProbeError("o-proj reduce changed stream")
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
    common._same(len(tma_lines), 5, "o-proj actual TMA count")
    bm, bn, bk, sa, sb, sc = map(int, args[6:12])
    aligned_m, aligned_n = (m + 3) // 4 * 4, (n + 3) // 4 * 4
    expected_tma = [
        [k, m, sa or bk, bm, k, sa, 0, 1],
        [k, n, sb or bk, bn, k, sb, 0, 1],
        [aligned_m, 32, bm, 1, aligned_m, 0, 0, 4],
        [aligned_n, 32, bn, 1, aligned_n, 0, 0, 4],
        [6144, m, sc // 2 if sc else bn, int(args[25]) or bm, 6144, sc, 0, 2],
    ]
    tma = []
    for index, line in enumerate(tma_lines):
        match = re.fullmatch(
            r"Making TMA desc: global memory: (\d+) (\d+), shared memory: (\d+) (\d+), "
            r"outer stride: (\d+), swizzle: (\d+) \(base: (\d+)\), elem size: (\d+), pointer: (\d+)",
            line,
        )
        if match is None:
            raise common.QkvProbeError("o-proj TMA log protocol differs")
        values = list(map(int, match.groups()))
        common._same(values[:8], expected_tma[index], "o-proj actual TMA layout")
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
        "api_shape_mnk": [1, 6144, 16384],
        "effective_shape_mnk": effective,
        "ab_swap": m == 6144,
        "generated_template_arguments": args,
        "actual_config_log": config,
        "config_log_split_k_is_pre_selection": True,
        "split_k": factor,
        "split_k_workspace_bytes_from_observed_factor": factor * 6144 * 4
        if factor > 1
        else 0,
        "launches": launches,
        "actual_tma_log": tma_lines,
        "tma": tma,
        "tma_descriptor_raw_bytes": None,
        "tma_oob_fill_observation": "pending: not in JIT log",
        "driver_argument_values_observed": False,
        "output_tensor_bytes": 12288,
        "cd_tma_extent_is_not_an_allocation_size": True,
    }


def query_compiled_parameters(driver, cubin_bytes: bytes, symbol: str, kind: str):
    """Post-reference Driver query of an already admitted ELF; never launch it.

    The caller first checks actual loaded-cache ownership, ELF/no-PTX and entry
    identity. This new module is diagnostic-only, not the original launch handle.
    """
    sizes = {"gemm": [8] * 7 + [4] * 6 + [128] * 5, "reduce": [8] * 2 + [4] * 4}[kind]
    pointer = ctypes.c_void_p
    for name, arguments in {
        "cuModuleLoadData": [ctypes.POINTER(pointer), pointer],
        "cuModuleGetFunction": [ctypes.POINTER(pointer), pointer, ctypes.c_char_p],
        "cuFuncGetParamInfo": [
            pointer,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_size_t),
            ctypes.POINTER(ctypes.c_size_t),
        ],
        "cuModuleUnload": [pointer],
    }.items():
        function = getattr(driver, name)
        function.argtypes, function.restype = arguments, ctypes.c_int

    def checked(code, name):
        if code != 0:
            raise common.QkvProbeError(f"{name} failed: {code}")

    module, function = pointer(), pointer()
    image = ctypes.create_string_buffer(cubin_bytes)
    try:
        checked(
            driver.cuModuleLoadData(ctypes.byref(module), image), "cuModuleLoadData"
        )
        checked(
            driver.cuModuleGetFunction(ctypes.byref(function), module, symbol.encode()),
            "cuModuleGetFunction",
        )
        rows = []
        for index, expected in enumerate(sizes):
            offset, size = ctypes.c_size_t(), ctypes.c_size_t()
            checked(
                driver.cuFuncGetParamInfo(
                    function, index, ctypes.byref(offset), ctypes.byref(size)
                ),
                "cuFuncGetParamInfo",
            )
            common._same(size.value, expected, "compiled parameter size")
            if rows and offset.value < rows[-1]["offset"] + rows[-1]["size"]:
                raise common.QkvProbeError("compiled parameters overlap")
            rows.append({"ordinal": index, "offset": offset.value, "size": size.value})
        offset, size = ctypes.c_size_t(), ctypes.c_size_t()
        common._same(
            driver.cuFuncGetParamInfo(
                function, len(sizes), ctypes.byref(offset), ctypes.byref(size)
            ),
            1,
            "compiled parameter count",
        )
    finally:
        if module.value is not None:
            checked(driver.cuModuleUnload(module), "cuModuleUnload")
    return {
        "status": "observed",
        "api": "cuFuncGetParamInfo",
        "parameters": rows,
        "original_launch_argument_values_observed": False,
        "additional_kernel_launches": 0,
        "scope": "separately loaded actual captured cubin after reference completion; unloaded",
    }


def _source_admission(args):
    common._same(
        aot.file_sha256(Path(aot.__file__)),
        "e15f2f924e1b40e8637a56932b1a93cf28ea33c81276b26c5ca59b226700e380",
        "AOT helper",
    )
    for name, digest in _HELPERS.items():
        common._same(
            aot.sha256(qb.read_regular(_HERE / name, 4 * 1024**2)),
            digest,
            "helper " + name,
        )
    for name, digest in {**qb._SOURCES, _QUANT_SOURCE: _QUANT_SHA256}.items():
        common._same(
            aot.sha256(qb.read_regular(args.vllm_source / name, 4 * 1024**2)),
            digest,
            "pinned source " + name,
        )
    aot.require_git_revision(
        args.deepgemm_source, common._DEEPGEMM_REVISION, "DeepGEMM"
    )
    sources = {}
    for name in ("csrc", "deep_gemm/include/deep_gemm"):
        tree = args.deepgemm_source / name
        if tree.is_symlink() or not tree.is_dir():
            raise common.QkvProbeError("o-proj DeepGEMM source tree missing")
        for path in sorted(tree.rglob("*")):
            if path.is_symlink() or not (path.is_dir() or path.is_file()):
                raise common.QkvProbeError("non-regular DeepGEMM source")
            if path.is_file():
                sources[str(path.relative_to(args.deepgemm_source))] = aot.sha256(
                    qb.read_regular(path, 4 * 1024**2)
                )
    common._same(
        aot.sha256(aot.canonical_json(sources)),
        common._DEEPGEMM_SOURCE_TREE_SHA256,
        "original DeepGEMM content identity; no header override",
    )
    return sources


def _include_admission(include_root, sources):
    headers, cutlass = {}, {}
    for name, target in (
        ("deep_gemm", headers),
        ("cutlass", cutlass),
        ("cute", cutlass),
    ):
        tree = include_root / name
        if tree.is_symlink() or not tree.is_dir():
            raise common.QkvProbeError("native include tree missing: " + name)
        for path in sorted(tree.rglob("*")):
            if path.is_symlink() or not (path.is_dir() or path.is_file()):
                raise common.QkvProbeError("non-regular native include entry")
            if path.is_file():
                target[str(path.relative_to(include_root))] = aot.sha256(
                    qb.read_regular(path, 4 * 1024**2)
                )
    expected = {
        name.removeprefix("deep_gemm/include/"): digest
        for name, digest in sources.items()
        if name.startswith("deep_gemm/include/")
    }
    common._same(headers, expected, "actual original JIT headers; override forbidden")
    common._same(
        [len(cutlass), aot.sha256(aot.canonical_json(cutlass))],
        [802, "f842ecf2ab9e67846a0504a4195f59874797bde213f0ff78f2e2004178849fb0"],
        "actual pinned CUTLASS/CuTe tree",
    )
    return {"deepgemm": headers, "cutlass": cutlass}


@contextmanager
def _retained_gemm_allocations():
    # Only framework allocation calls inside the original DeepGEMM delegate are
    # observed. Tensor lifetimes are extended, never resized or recomputed.
    import torch
    from torch.utils._python_dispatch import TorchDispatchMode

    allocations = []

    class Retain(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            result = func(*args, **(kwargs or {}))
            if func is torch.ops.aten.empty.memory_format:
                if len(allocations) >= 16:
                    raise common.QkvProbeError("too many projection allocations")
                allocations.append(result)
            return result

    with Retain():
        yield allocations


def _worker(args):
    binding, hidden_raw = bound_input(args.input_receipt, args.input_raw)
    sources = _source_admission(args)
    sys.path.insert(0, str(_HERE.parents[2] / "src"))
    import layer_forward_probe as forward
    import layer_load_probe as load
    import reference_profile
    import verify_resident_operand_oracle as operands

    for name, digest in (
        ("config.json", operands._CONFIG_SHA256),
        ("model.safetensors.index.json", operands._INDEX_SHA256),
    ):
        common._same(
            aot.sha256(read_model_metadata(args.model_root, name)),
            digest,
            "official " + name,
        )
    common._same(
        aot.sha256(qb.read_regular(args.image_binding, 8 * 1024**2)),
        binding["worker_reference_profile"]["sources"]["image_binding_sha256"],
        "bound reference image",
    )
    cache = args.output / "deepgemm-cache"
    common._same(
        os.environ.get("DG_JIT_CACHE_DIR"), str(cache), "fresh cache environment"
    )
    if not cache.is_dir() or any(cache.iterdir()):
        raise common.QkvProbeError("o-proj requires an empty fresh cache")
    for name, digest in common._PACKAGE_IO_SHA256.items():
        common._same(
            aot.file_sha256(_HERE.parents[2] / "src/mirage" / name),
            digest,
            "published Package I/O " + name,
        )
    payloads, package_reads = {}, {}
    with operands._verified_package(args.package, _MODEL_ROOT_SHA256) as (
        package,
        read,
    ):
        selected = attention_output_package_inputs(package)
        for role, view in selected.items():
            payloads[role] = read(view["view_id"])
            package_reads[role] = {
                "view": view,
                "read_bytes": len(payloads[role]),
                "raw_sha256": aot.sha256(payloads[role]),
                "view_relative_offset": 0,
            }
        verification = package["verification"]
    # Retained-FD Package before/after integrity checks have closed before CUDA.
    import torch
    import vllm
    from torch.utils.cpp_extension import CUDA_HOME
    from vllm.model_executor.kernels.linear.scaled_mm import deep_gemm as kernels
    from vllm.model_executor.layers.linear import RowParallelLinear
    from vllm.model_executor.layers.quantization.fp8 import Fp8LinearMethod
    from vllm.model_executor.layers.quantization.input_quant_fp8 import QuantFP8
    from vllm.model_executor.layers.quantization.utils import fp8_utils
    from vllm.model_executor.model_loader.utils import process_weights_after_loading
    from vllm.utils import deep_gemm as dg_support

    torch.cuda.set_device(0)
    site = Path(vllm.__file__).resolve().parent.parent
    finalizer = operands._finalizer_source(
        args.vllm_source, site, process_weights_after_loading
    )
    common._same(
        torch.version.git_version,
        binding["torch_git_version"],
        "original Torch revision",
    )
    for name, digest in qb._SOURCES.items():
        common._same(aot.file_sha256(site / name), digest, "installed " + name)
    cuda = Path(CUDA_HOME)
    common._same(
        aot.file_sha256(cuda / "bin/nvcc"), _NVCC_SHA256, "original NVCC binary"
    )
    common._same(aot.nvcc_version(cuda), "13.0.88", "original NVCC version")
    artifacts = {}

    def remember(role, value, dtype, shape, strides, size, *, finite=True):
        metadata = qb._tensor(value)
        common._same(
            [
                metadata[k]
                for k in (
                    "dtype",
                    "shape",
                    "element_strides",
                    "storage_offset",
                    "storage_bytes",
                    "device",
                )
            ],
            [dtype, shape, strides, 0, size, "cuda:0"],
            "actual tensor " + role,
        )
        # Admission above precedes any physical read. In particular the scale
        # view reads exactly 125 int32s (500 B), never 128 int32s.
        if finite and not bool(torch.isfinite(value.float()).all().item()):
            raise common.QkvProbeError("nonfinite o-proj tensor " + role)
        flat = torch.as_strided(
            value.detach(), (size // value.element_size(),), (1,), storage_offset=0
        )
        raw = flat.view(torch.uint8).cpu().numpy().tobytes()
        common._same(len(raw), size, "captured raw bytes " + role)
        (args.output / (role + ".bin")).write_bytes(raw)
        artifacts[role] = {
            **aot.artifact_receipt(role, role + ".bin", args.output),
            **metadata,
            "finite": True if finite else None,
            "byte_order": "physical-storage",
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
        identity = profile.identity
        common._same(
            identity["runtime"],
            binding["worker_reference_profile"]["runtime"],
            "unchanged frozen input Worker profile",
        )
        dg_file = Path(identity["sources"]["deep_gemm"]["module_file"])
        include_root = dg_file.parent / "include"
        include_identity = _include_admission(include_root, sources)
        # Above check rejects any patched Oracle include before layer finalize.
        hidden = (
            torch.frombuffer(bytearray(hidden_raw), dtype=torch.bfloat16)
            .to("cuda:0")
            .reshape(1, 16384)
        )
        torch.cuda.synchronize(0)
        topk = torch.empty((128, 2048), dtype=torch.int32, device="cuda:0")
        with forward._loaded_layer(args.model_root, 0, config, topk) as loaded:
            projection = loaded.module.self_attn.o_proj
            kernel = projection.quant_method.fp8_linear
            quantizer = kernel.quant_fp8
            if (
                type(projection) is not RowParallelLinear
                or type(projection.quant_method) is not Fp8LinearMethod
                or type(kernel) is not kernels.DeepGemmFp8BlockScaledMMKernel
                or type(quantizer) is not QuantFP8
                or getattr(quantizer._forward_method, "__func__", None)
                is not QuantFP8.forward_cuda
            ):
                raise common.QkvProbeError(
                    "original o-proj selector/quant provider differs"
                )
            common._same(
                [
                    projection.tp_size,
                    projection.bias,
                    projection.reduce_results,
                    projection.input_is_parallel,
                    kernel.use_deep_gemm_e8m0,
                    kernel.use_triton,
                ],
                [1, None, False, True, True, False],
                "original o-proj policy",
            )
            parameters = {
                "weight": projection.weight,
                "weight_scale": projection.weight_scale_inv,
            }
            for role, value in parameters.items():
                view = selected[role]
                raw = remember(
                    role,
                    value,
                    "torch.float8_e4m3fn" if role == "weight" else "torch.int32",
                    view["shape"],
                    view["element_strides"],
                    view["bytes"],
                    finite=role == "weight",
                )
                common._same(
                    raw == payloads[role], True, "Package/native finalized " + role
                )
            common._same(
                remember(
                    "input_bf16",
                    hidden,
                    "torch.bfloat16",
                    [1, 16384],
                    [16384, 1],
                    32768,
                )
                == hidden_raw,
                True,
                "uploaded original BMM input",
            )
            original_gemm = kernels.fp8_gemm_nt
            if original_gemm is not dg_support.fp8_gemm_nt:
                raise common.QkvProbeError("actual DeepGEMM callable binding differs")
            methods = {}
            for name, function in (
                ("projection_forward", projection.forward.__func__),
                ("quant_method_apply", projection.quant_method.apply.__func__),
                ("block_scaled_apply", kernel.apply_weights.__func__),
                ("deepgemm_apply", kernel.apply_block_scaled_mm.__func__),
                ("quant_dispatch", quantizer._forward_method.__func__),
                (
                    "packed_quant",
                    fp8_utils.per_token_group_quant_fp8_packed_for_deepgemm,
                ),
                ("gemm", original_gemm),
            ):
                path = Path(inspect.getsourcefile(function)).resolve()
                if not path.is_relative_to(site):
                    raise common.QkvProbeError("actual callable outside installed vLLM")
                relative = str(path.relative_to(site))
                common._same(
                    aot.file_sha256(path),
                    qb._SOURCES[relative],
                    "actual callable source",
                )
                methods[name] = {
                    "module": function.__module__,
                    "qualname": function.__qualname__,
                    "file": relative,
                    "source_sha256": qb._SOURCES[relative],
                    "function_sha256": aot.sha256(inspect.getsource(function).encode()),
                }
            torch.cuda.synchronize(0)
            qb._phase_marker(_BEGIN)
            with observe_projection(
                hidden,
                parameters,
                fp8_utils,
                kernels,
                allocation_capture=_retained_gemm_allocations,
            ) as observed:
                output, bias = projection(hidden)
            torch.cuda.synchronize(0)
            qb._phase_marker(_END)
            common._same(bias, None, "original o-proj bias output")
            q_input, scale = observed["quant"][0]
            common._same(
                output.data_ptr(),
                observed["gemm"][0][2].data_ptr(),
                "returned GEMM output",
            )
            remember("o_output", output, "torch.bfloat16", [1, 6144], [6144, 1], 12288)
            remember(
                "input_fp8",
                q_input,
                "torch.float8_e4m3fn",
                [1, 16384],
                [16384, 1],
                16384,
            )
            scale_raw = remember(
                "oracle_input_scale",
                scale,
                "torch.int32",
                [1, 32],
                [1, 4],
                500,
                finite=False,
            )
            candidate = prepare_candidate_scale(scale_raw)
            (args.output / "candidate_input_scale.bin").write_bytes(candidate)
            artifacts["candidate_input_scale"] = {
                **aot.artifact_receipt(
                    "candidate_input_scale", "candidate_input_scale.bin", args.output
                ),
                "dtype": "torch.int32",
                "shape": [1, 32],
                "element_strides": [1, 4],
                "storage_bytes": 512,
                "prepared_not_observed": True,
                "uploaded_to_oracle": False,
                "all_padding_zero": True,
            }
            for role, value in {"input_bf16": hidden, **parameters}.items():
                before = artifacts[role]
                raw = remember(
                    role + "_after",
                    value,
                    before["dtype"],
                    before["shape"],
                    before["element_strides"],
                    before["storage_bytes"],
                    finite=role != "weight_scale",
                )
                common._same(
                    aot.sha256(raw), before["sha256"], "o-proj readonly bytes " + role
                )
                common._same(
                    qb._tensor(value),
                    {k: before[k] for k in qb._tensor(value)},
                    "readonly metadata",
                )
            texts = {
                p: qb.read_regular(p, 65536).decode()
                for p in sorted((cache / "cache").glob("*/kernel.cu"))
            }
            log = qb.read_regular(
                args.output / "worker.stdout.log", 64 * 1024**2
            ).decode()
            evidence = measurement_evidence(log, texts)
            measured = evidence["observed_jit"]
            allocations = observed["allocations"]
            allocation_metadata = [qb._tensor(value) for value in allocations]
            scratch = [
                value for value in allocations if str(value.dtype) == "torch.float32"
            ]
            if measured["split_k"] > 1:
                common._same(len(scratch), 1, "one retained native split-K allocation")
                f = measured["split_k"]
                m, n, _ = measured["effective_shape_mnk"]
                remember(
                    "split_k_partials",
                    scratch[0],
                    "torch.float32",
                    [f, m, n],
                    [m * n, n, 1],
                    f * m * n * 4,
                )
            elif scratch:
                raise common.QkvProbeError(
                    "unexpected FP32 allocation with observed F1"
                )
            # Only now query the separately loaded actual SASS module. No new
            # inference launch and no change to the Oracle module/provider.
            driver, compiled = ctypes.CDLL("libcuda.so.1"), {}
            for source in evidence["phases"]["measured"]["sources"]:
                cubin = source.with_name("kernel.cubin")
                aot.inspect_single_elf_no_ptx(cuda, cubin)
                symbols = aot.kernel_entry_symbols(cuda, cubin)
                if len(symbols) != 1:
                    raise common.QkvProbeError("captured cubin must have one entry")
                kind = (
                    "reduce"
                    if "sm120_split_k_reduce_impl<" in texts[source]
                    else "gemm"
                )
                payload = qb.read_regular(cubin, 8 * 1024**2)
                compiled[str(source.relative_to(args.output))] = {
                    "cubin_sha256": aot.sha256(payload),
                    "entry": symbols[0],
                    **query_compiled_parameters(driver, payload, symbols[0], kind),
                }
            selector = {
                name: type(value).__module__ + "." + type(value).__qualname__
                for name, value in (
                    ("projection", projection),
                    ("quant_method", projection.quant_method),
                    ("kernel", kernel),
                    ("quantizer", quantizer),
                )
            }
            identity, load_receipt = profile.identity, loaded.load_receipt
            custom_ops = list(config.compilation_config.custom_ops)
            observed.clear()
            allocations.clear()
            scratch.clear()
            parameters.clear()
            projection = kernel = quantizer = value = q_input = scale = output = (
                loaded
            ) = None
        hidden = topk = None
        torch.cuda.synchronize(0)
    common._same(
        _include_admission(include_root, sources),
        include_identity,
        "unchanged original include tree",
    )
    common._json(
        args.output / "worker.json",
        {
            "worker_execution_completed": True,
            "measurement_completed": False,
            "aot_bundle": False,
            "parity_verified": False,
            "full_layer_execution": False,
            "scope": "one original layer0 o-proj call on externally frozen value-BMM output",
            "expected_model_root_sha256": _MODEL_ROOT_SHA256,
            "input_binding": binding,
            "package_verification": verification,
            "package_reads": package_reads,
            "native_finalized_operands_byte_exact": True,
            "readonly_operands_unchanged": True,
            "native_layer_load": load_receipt,
            "worker_reference_profile": identity,
            "native_finalizer_source": finalizer,
            "selector": selector,
            "methods": methods,
            "compilation_custom_ops": custom_ops,
            "raw_artifacts": artifacts,
            "projection_allocations": allocation_metadata,
            "allocation_observer_scope": "aten.empty.memory_format only, inside original DeepGEMM delegate; retained Tensor lifetime extended",
            "compiled_abi_queries": compiled,
            "quant": {
                "oracle_span_bytes": 500,
                "oracle_scale_storage_modified": False,
                "candidate_prepared_bytes": 512,
                "candidate_scale_used_by_oracle": False,
                "actual_cuda_launch_parameters": None,
                "actual_cuda_launch_parameters_status": "pending",
                "native_source": _QUANT_SOURCE,
                "native_source_sha256": _QUANT_SHA256,
            },
            "deepgemm_revision": common._DEEPGEMM_REVISION,
            "deepgemm_source_files": sources,
            "vllm_source_extension": qb._SOURCES,
            "helper_source_sha256": _HELPERS,
            "jit_include_root": str(include_root),
            "jit_include_identity": include_identity,
            "cuda_home": str(cuda),
            "nvcc_version": aot.nvcc_version(cuda),
            "torch_git_version": torch.version.git_version,
            "gemm_calls": 1,
            "warmup_calls": 0,
            "native_plan_workspace_finalized": False,
            "probe_source_sha256": aot.file_sha256(Path(__file__)),
            "diagnostic_perturbation": "raw copies/sync around original call; retained framework allocations; post-reference module ABI query; no added inference launch",
        },
    )


def _publish(args, staging):
    result = json.loads(qb.read_regular(staging / "worker.json", 8 * 1024**2))
    for name, expected in {
        "worker_execution_completed": True,
        "measurement_completed": False,
        "aot_bundle": False,
        "parity_verified": False,
        "full_layer_execution": False,
        "native_finalized_operands_byte_exact": True,
        "readonly_operands_unchanged": True,
        "gemm_calls": 1,
        "warmup_calls": 0,
        "native_plan_workspace_finalized": False,
        "expected_model_root_sha256": _MODEL_ROOT_SHA256,
        "probe_source_sha256": aot.file_sha256(Path(__file__)),
    }.items():
        common._same(result.get(name), expected, "o-proj worker " + name)
    binding, hidden_raw = bound_input(args.input_receipt, args.input_raw)
    common._same(result["input_binding"], binding, "unchanged external input binding")
    sources = sorted((staging / "deepgemm-cache/cache").glob("*/kernel.cu"))
    texts = {path: qb.read_regular(path, 65536).decode() for path in sources}
    evidence = measurement_evidence(
        qb.read_regular(staging / "worker.stdout.log", 64 * 1024**2).decode(), texts
    )
    phases, measured = evidence["phases"], evidence["observed_jit"]
    target = phases["measured"]
    expected_raw = dict(_RAW_BYTES)
    if measured["split_k"] > 1:
        expected_raw["split_k_partials"] = measured[
            "split_k_workspace_bytes_from_observed_factor"
        ]
    common._same(
        sorted(result["raw_artifacts"]), sorted(expected_raw), "o-proj raw role closure"
    )
    retained = {}
    for role, size in expected_raw.items():
        row = result["raw_artifacts"][role]
        common._same(
            [row["role"], row["file"], row["bytes"]],
            [role, role + ".bin", size],
            "raw identity",
        )
        raw = qb.read_regular(staging / row["file"], size)
        common._same(
            [len(raw), aot.sha256(raw)], [size, row["sha256"]], "retained raw " + role
        )
        if role.startswith("input_bf16"):
            common._same(raw == hidden_raw, True, "original BMM input " + role)
        elif role.startswith("weight"):
            weight_role = role.removesuffix("_after")
            expected = next(v[-1] for v in _WEIGHTS if v[0] == weight_role)
            common._same(
                aot.sha256(raw), expected, "native/Package readonly weight " + role
            )
        elif role in ("oracle_input_scale", "candidate_input_scale"):
            retained[role] = raw
        if role in ("input_bf16", "input_bf16_after", "o_output") and any(
            (raw[i] | raw[i + 1] << 8) & 0x7F80 == 0x7F80 for i in range(0, size, 2)
        ):
            raise common.QkvProbeError("nonfinite retained BF16 " + role)
    common._same(
        prepare_candidate_scale(retained["oracle_input_scale"])
        == retained["candidate_input_scale"],
        True,
        "separate full-scale artifact",
    )
    # Validate pointer attribution independently of source-derived strides.
    roles = ["weight", "input_fp8", "weight_scale", "oracle_input_scale", "o_output"]
    if not measured["ab_swap"]:
        roles = [
            "input_fp8",
            "weight",
            "oracle_input_scale",
            "weight_scale",
            "o_output",
        ]
    common._same(
        [row["device_pointer"] for row in measured["tma"]],
        [result["raw_artifacts"][role]["device_pointer"] for role in roles],
        "actual TMA/operand pointer closure",
    )
    actual_sources = _source_admission(args)
    common._same(
        result["deepgemm_source_files"],
        actual_sources,
        "unchanged DeepGEMM source closure",
    )
    cuda = Path(result["cuda_home"])
    common._same(aot.file_sha256(cuda / "bin/nvcc"), _NVCC_SHA256, "actual NVCC binary")
    common._same(
        [result["nvcc_version"], aot.nvcc_version(cuda)],
        ["13.0.88", "13.0.88"],
        "actual NVCC version",
    )
    invocations = [
        aot.validate_deepgemm_nvcc_command(
            command,
            cuda,
            sources[0],
            sources[0].with_name("kernel.cubin"),
            aot.DeepGemmNvccPolicy(common._NVCC_OPTIONS),
        )
        for command in phases["preparation"]["nvcc_commands"] + target["nvcc_commands"]
    ]
    roots = {item.include_root for item in invocations}
    common._same(
        sorted(map(str, roots)),
        [result["jit_include_root"]],
        "observed compiler include root",
    )
    common._same(
        _include_admission(roots.pop(), actual_sources),
        result["jit_include_identity"],
        "unchanged actual original compiler includes",
    )
    expected_queries = sorted(str(p.relative_to(staging)) for p in target["sources"])
    common._same(
        sorted(result["compiled_abi_queries"]),
        expected_queries,
        "compiled ABI query closure",
    )
    artifacts, preparation_artifacts = [], []
    for source in sources:
        cubin = source.with_name("kernel.cubin")
        payload = qb.read_regular(cubin, 8 * 1024**2)
        entries = aot.kernel_entry_symbols(cuda, cubin)
        if len(entries) != 1:
            raise common.QkvProbeError("o-proj cubin must have one entry")
        row = {
            "source": aot.artifact_receipt(
                "generated_source", str(source.relative_to(staging)), staging
            ),
            "cubin": aot.artifact_receipt(
                "generated_cubin", str(cubin.relative_to(staging)), staging
            ),
            "entry_symbols": entries,
            "binary": aot.inspect_single_elf_no_ptx(cuda, cubin),
        }
        if source in target["sources"]:
            query = result["compiled_abi_queries"][str(source.relative_to(staging))]
            common._same(
                [
                    query["status"],
                    query["cubin_sha256"],
                    query["entry"],
                    query["original_launch_argument_values_observed"],
                    query["additional_kernel_launches"],
                ],
                ["observed", aot.sha256(payload), entries[0], False, 0],
                "compiled ABI identity",
            )
            sizes = (
                [8, 8, 4, 4, 4, 4]
                if "sm120_split_k_reduce_impl<" in texts[source]
                else [8] * 7 + [4] * 6 + [128] * 5
            )
            common._same(
                [[p["ordinal"], p["size"]] for p in query["parameters"]],
                list(map(list, enumerate(sizes))),
                "compiled ABI arity/sizes",
            )
            elf = aot._cuobjdump(cuda, "-elf", cubin)
            if not elf.strip():
                raise common.QkvProbeError("empty compiled ELF metadata")
            elf_path = cubin.with_name("kernel.elf.txt")
            elf_path.write_text(elf)
            row["compiled_elf_metadata"] = aot.artifact_receipt(
                "compiled_elf_metadata", str(elf_path.relative_to(staging)), staging
            )
            row["compiled_parameter_query"] = query
            artifacts.append(row)
        else:
            preparation_artifacts.append(row)
    result.update(
        {
            "observed_jit": measured,
            "jit_artifacts": artifacts,
            "loaded_cubins": target["loaded_cubins"],
            "nvcc_commands": target["nvcc_commands"],
            "nvcc_command_validation_scope": "same fresh cache root and exact compiler/options/includes; no claimed per-command temporary/cache mapping",
            "compiler": {"version": "13.0.88", "sha256": _NVCC_SHA256},
            "preparation_jit": {
                "log_sha256": phases["preparation"]["log_sha256"],
                "jit_artifacts": preparation_artifacts,
                "loaded_cubins": phases["preparation"]["loaded_cubins"],
                "nvcc_commands": phases["preparation"]["nvcc_commands"],
                "scope": "original layer finalization only; not measured o-proj",
            },
            "measurement_log_phase": {
                "begin_marker": _BEGIN,
                "end_marker": _END,
                "measured_log_sha256": target["log_sha256"],
                "postlude_sha256": phases["postlude_sha256"],
            },
            "source_launch_abi": {
                "source": "csrc/jit_kernels/impls/sm120_fp8_fp4_gemm_1d1d.hpp",
                "sha256": actual_sources[
                    "csrc/jit_kernels/impls/sm120_fp8_fp4_gemm_1d1d.hpp"
                ],
                "gemm_argument_names": [
                    "gmem_d",
                    "gmem_c",
                    "gmem_a_ptr",
                    "gmem_b_ptr",
                    "grouped_layout",
                    "tensor_map_buffer",
                    "gmem_workspace",
                    "m",
                    "n",
                    "k",
                    "stride_cd_m",
                    "stride_cd_n",
                    "stride_cd_batch",
                    "tensor_map_a",
                    "tensor_map_b",
                    "tensor_map_sfa",
                    "tensor_map_sfb",
                    "tensor_map_cd",
                ],
                "scope": "source-declared names/order only; compiled offsets queried separately; original Driver argument values pending",
            },
            "log_artifacts": [
                aot.artifact_receipt("raw_log", name, staging)
                for name in ("worker.stdout.log", "worker.stderr.log")
            ],
            "measurement_completed": True,
        }
    )
    common._json(staging / "measurement.json", result)
    aot.publish_staging_directory(staging, args.output)


def produce(args):
    """Fresh worker process and atomic publication; keep failed staging logs.

    Worker admission is repeated in the child; a zero exit alone is not enough
    to publish. As with the existing publisher, competing publishers to the
    same final name must be externally serialized.
    """
    if args.output.exists() or args.output.is_symlink():
        raise common.QkvProbeError("output must be a fresh nonexistent directory")
    staging = Path(
        tempfile.mkdtemp(prefix=f".{args.output.name}.o-proj-", dir=args.output.parent)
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
    ]
    for name in _PATH_ARGS:
        command += [
            "--" + name.replace("_", "-"),
            str(staging if name == "output" else getattr(args, name)),
        ]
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
                f"o-proj worker failed: exit {worker.returncode}; retained {staging}"
            )
        _publish(args, staging)
    except Exception as error:
        # Preserve the publisher's explicit indeterminate-root error if a
        # filesystem failure prevented it from retracting a published root.
        if staging.is_dir():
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


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in _PATH_ARGS:
        parser.add_argument("--" + name.replace("_", "-"), type=Path, required=True)
    parser.add_argument("--expected-model-root-sha256", required=True)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    try:
        common._same(
            args.expected_model_root_sha256,
            _MODEL_ROOT_SHA256,
            "fixed external Model root SHA",
        )
        for name in _PATH_ARGS:
            path = getattr(args, name)
            if ".." in path.parts:
                raise common.QkvProbeError("parent traversal argument: " + name)
            path = path.absolute()
            if any(p.is_symlink() for p in (path, *path.parents)):
                raise common.QkvProbeError("symlink argument: " + name)
            setattr(args, name, path)
        if not args.worker and args.output.exists():
            raise common.QkvProbeError("output must be a fresh nonexistent directory")
        bound_input(args.input_receipt, args.input_raw)
        _worker(args) if args.worker else produce(args)
        return 0
    except Exception as error:  # noqa: BLE001 -- no failed measurement is acceptance
        print(json.dumps({"measurement_completed": False, "error": str(error)}))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
