"""Offline layer0 indexer.wq_b observation through the original pinned module.

Not an AOT publisher, native/parity acceptance, or full-layer execution. The
unmodified Oracle owns its packed-scale storage; a separate zero-padded
64-byte candidate input is prepared, never supplied to the Oracle.
"""

from __future__ import annotations

import argparse
import inspect
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import q_b_probe as qb

common, aot = qb.common, qb.aot
_HERE = Path(__file__).resolve().parent
_HELPERS = {
    "q_b_probe.py": "8c30abf46f57fd5d23e312903065ab4c4a07a83de649156436491cafed34298f",
    "qkv_a_probe.py": qb._COMMON_SHA256,
    "reference_profile.py": common._PROFILE_SHA256,
    "verify_resident_operand_oracle.py": common._PACKAGE_READER_SHA256,
    "layer_forward_probe.py": "7877d9dcb5812f0b1fff82bf29c293376ee4a660cd0b142ad98109b28a45d073",
    "layer_load_probe.py": "8236dec469467d5c10276874c898970a03b98c75923b68f8ae5926f4ee80d365",
}
_QUANT_SOURCE = "csrc/libtorch_stable/quantization/w8a8/fp8/per_token_group_quant.cu"
_QUANT_SHA256 = "1ad4e18b627643a32108a40219e21e7fd517aee5ff82f04f3ff7e5e282f34105"
_RAW_BYTES = {
    "normalized_q_c": 4096,
    "weight": 8388608,
    "weight_scale": 65536,
    "input_fp8": 2048,
    "oracle_input_scale": 52,
    "candidate_input_scale": 64,
    "index_q": 8192,
}


def raw_bytes(tokens=1):
    tokens = qb._require_tokens(tokens)
    return {
        **_RAW_BYTES,
        **{
            role: _RAW_BYTES[role] * tokens
            for role in ("normalized_q_c", "input_fp8", "index_q")
        },
        "oracle_input_scale": qb.scale_layout(tokens)["logical_span_bytes"],
    }


def package_inputs(package):
    """Narrow the verified prefix Package without changing physical placement."""
    qb.q_b_package_inputs(package)
    selected = {}
    for role, suffix, dtype, width, shape, strides, size in (
        ("weight", "weight", "fp8_e4m3", 1, [4096, 2048], [2048, 1], 8388608),
        ("weight_scale", "inverse_scale", "int32", 4, [4096, 4], [1, 4096], 65536),
    ):
        matches = [
            v
            for v in package["views"]
            if v["view_id"] == "resident.layer.0.indexer.q_b." + suffix
        ]
        if len(matches) != 1:
            raise common.QkvProbeError("indexer q_b requires one published " + role)
        for key, expected in {
            "dtype": dtype,
            "element_bytes": width,
            "shape": shape,
            "element_strides": strides,
            "bytes": size,
            "length": size,
        }.items():
            common._same(matches[0].get(key), expected, f"indexer {role} {key}")
        selected[role] = matches[0]
    nodes = package["plan"]["nodes"]
    if len(nodes) < 8:
        raise common.QkvProbeError("Package lacks the indexer q_b prefix")
    for key, expected in {
        "node_id": "layer.0.indexer_q_b",
        "node_kind": "resident",
        "kernel_plugin_abi": 1,
        "kernel_id": "glm_moe_dsa.fp8_indexer_q_b.v1",
        "dependencies": ["layer.0.q_latent"],
        "inputs": ["activation.layer.0.normalized_q_c"],
        "outputs": ["activation.layer.0.raw_index_query"],
        "mutable_state": [],
        "resident_views": [v["view_id"] for v in selected.values()],
    }.items():
        common._same(nodes[7].get(key), expected, "indexer q_b node " + key)
    matches = [
        v
        for v in package["plan"]["buffers"]
        if v["buffer_id"] == "activation.layer.0.raw_index_query"
    ]
    if len(matches) != 1:
        raise common.QkvProbeError("indexer q_b requires one Plan output")
    for key, expected in {
        "dtype": "bf16",
        "element_bytes": 2,
        "shape": [1, 32, 128],
        "element_strides": [4096, 128, 1],
        "bytes": 8192,
    }.items():
        common._same(matches[0].get(key), expected, "indexer output " + key)
    return selected


def measurement_evidence(log, sources, tokens=1):
    """Admit the actual marked JIT; no call to a kernel-selection heuristic."""
    tokens = qb._require_tokens(tokens)
    phases = qb.jit_phases(log, sources)
    target = phases["measured"]
    log = target["log"]
    texts = "\n".join(sources[path] for path in target["sources"])
    configs = [line for line in log.splitlines() if line.startswith("GemmDesc(")]
    if len(configs) != 1:
        raise common.QkvProbeError("indexer q_b needs one actual GEMM config")
    config = configs[0]
    dimensions = re.search(r"\bm=(\d+), n=(\d+), k=(\d+),", config)
    if dimensions is None or list(map(int, dimensions.groups())) not in (
        [4096, tokens, 2048],
        [tokens, 4096, 2048],
    ):
        raise common.QkvProbeError("indexer actual GEMM shape differs")
    m, n, k = map(int, dimensions.groups())
    gemms = re.findall(r"sm120_fp8_fp4_gemm_1d1d_impl<([^>]+)>", texts)
    if len(gemms) != 1:
        raise common.QkvProbeError("one actual indexer GEMM source is required")
    args = [value.strip() for value in gemms[0].split(",")]
    if len(args) != 27 or any(
        re.fullmatch(r"\d+", value) is None for value in args[:16] + args[25:]
    ):
        raise common.QkvProbeError("indexer generated template ABI differs")
    common._same(
        args[:6],
        ["0", str(n), "2048", "128", "128", "1"],
        "indexer generated dimensions",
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
        "indexer generated arithmetic",
    )
    factor = int(args[26])
    if factor not in (1, 2, 4):
        raise common.QkvProbeError("indexer split-K exceeds/divides no packed K tile")
    for name, expected in {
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
        values = re.findall(r"\b" + name + r"=(\d+)\b", config)
        if not values or any(int(value) != expected for value in values):
            raise common.QkvProbeError("indexer config/template differs: " + name)
    common._same(int(args[15]), 48, "indexer measured target SM count")
    common._same(
        re.findall(r"sm120_split_k_reduce_impl<([^>]+)>", texts),
        [f"cutlass::bfloat16_t, {factor}"] if factor > 1 else [],
        "indexer reduction source",
    )
    common._same(len(target["sources"]), 1 + int(factor > 1), "indexer source count")
    rows = re.findall(
        r"Launch kernel with \{(\d+), (\d+)\} x (\d+), shared memory: (\d+) bytes, "
        r"cluster: (\d+), pdl: (\d+), stream: (-?\d+)",
        log,
    )
    common._same(
        len(rows),
        sum(line.startswith("Launch kernel with ") for line in log.splitlines()),
        "indexer recognized launch protocol",
    )
    common._same(len(rows), 1 + int(factor > 1), "indexer actual launch count")
    smem = re.findall(r"\bsmem_size=(\d+)\b", config)
    if len(smem) != 1:
        raise common.QkvProbeError("indexer actual shared memory is ambiguous")
    launches = []
    for index, row in enumerate(rows):
        x, y, threads, shared, cluster, pdl, stream = map(int, row)
        common._same(
            [x, y, threads, shared, cluster, pdl],
            [48, 1, int(args[13]) + int(args[14]), int(smem[0]), 1, 0]
            if index == 0
            else [(4096 * tokens + 255) // 256, 1, 256, 0, 0, 0],
            "indexer actual launch versus compiled source",
        )
        if index and stream != launches[0]["stream_id"]:
            raise common.QkvProbeError("indexer reduction changed stream")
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
    common._same(len(tma_lines), 5, "indexer actual TMA count")
    bm, bn, bk, sa, sb, sc = map(int, args[6:12])
    aligned_m, aligned_n = (m + 3) // 4 * 4, (n + 3) // 4 * 4
    expected_tma = [
        [k, m, sa or bk, bm, k, sa, 0, 1],
        [k, n, sb or bk, bn, k, sb, 0, 1],
        [aligned_m, 4, bm, 1, aligned_m, 0, 0, 4],
        [aligned_n, 4, bn, 1, aligned_n, 0, 0, 4],
        [4096, m, sc // 2 if sc else bn, int(args[25]) or bm, 4096, sc, 0, 2],
    ]
    tma = []
    for index, line in enumerate(tma_lines):
        match = re.fullmatch(
            r"Making TMA desc: global memory: (\d+) (\d+), shared memory: (\d+) (\d+), "
            r"outer stride: (\d+), swizzle: (\d+) \(base: (\d+)\), elem size: (\d+), pointer: (\d+)",
            line,
        )
        if match is None:
            raise common.QkvProbeError("indexer TMA log protocol differs")
        values = list(map(int, match.groups()))
        common._same(values[:8], expected_tma[index], "indexer actual TMA layout")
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
        "api_shape_mnk": [tokens, 4096, 2048],
        "effective_shape_mnk": [m, n, k],
        "ab_swap": m == 4096,
        "generated_template_arguments": args,
        "actual_config_log": config,
        "config_log_split_k_is_pre_selection": True,
        "split_k": factor,
        "split_k_workspace_bytes_from_observed_factor": factor * 4096 * tokens * 4
        if factor > 1
        else 0,
        "scratch_allocation_observed": False,
        "launches": launches,
        "actual_tma_log": tma_lines,
        "tma": tma,
        "output_tensor_bytes": tokens * 8192,
        "cd_tma_extent_is_not_an_allocation_size": True,
        "actual_driver_parameter_array_observed": False,
    }, phases


def _source_admission(args):
    """Reuse frozen pins; neither install dependencies nor invoke Git."""
    common._same(
        aot.file_sha256(Path(aot.__file__)),
        "e15f2f924e1b40e8637a56932b1a93cf28ea33c81276b26c5ca59b226700e380",
        "indexer AOT helper",
    )
    for name, digest in _HELPERS.items():
        common._same(aot.file_sha256(_HERE / name), digest, "indexer helper " + name)
    for name, digest in {**qb._SOURCES, _QUANT_SOURCE: _QUANT_SHA256}.items():
        common._same(
            aot.sha256(qb.read_regular(args.vllm_source / name, 4 * 1024**2)),
            digest,
            "indexer source " + name,
        )
    aot.require_git_revision(
        args.deepgemm_source, common._DEEPGEMM_REVISION, "DeepGEMM"
    )
    sources = {}
    for name in ("csrc", "deep_gemm/include/deep_gemm"):
        tree = args.deepgemm_source / name
        if tree.is_symlink() or not tree.is_dir():
            raise common.QkvProbeError("indexer DeepGEMM source tree missing")
        for path in sorted(tree.rglob("*")):
            if path.is_symlink() or not (path.is_dir() or path.is_file()):
                raise common.QkvProbeError("indexer non-regular DeepGEMM source")
            if path.is_file():
                sources[str(path.relative_to(args.deepgemm_source))] = aot.sha256(
                    qb.read_regular(path, 4 * 1024**2)
                )
    common._same(
        aot.sha256(aot.canonical_json(sources)),
        common._DEEPGEMM_SOURCE_TREE_SHA256,
        "indexer DeepGEMM content identity",
    )
    return sources


def _worker(args):
    # File admission precedes Torch import and all CUDA initialization.
    norm_binding, hidden_raw = qb.norm_input(
        args.norm_receipt,
        qb._norm_sha(args),
        args.expected_model_root_sha256,
        args.tokens,
    )
    expected_raw = raw_bytes(args.tokens)
    scale_layout = qb.scale_layout(args.tokens)
    dg_sources = _source_admission(args)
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
            aot.file_sha256(args.model_root / name), digest, "official " + name
        )
    cache = args.output / "deepgemm-cache"
    common._same(os.environ.get("DG_JIT_CACHE_DIR"), str(cache), "indexer fresh cache")
    if not cache.is_dir() or any(cache.iterdir()):
        raise common.QkvProbeError("indexer requires an empty fresh JIT cache")
    payloads, package_reads = {}, {}
    with operands._verified_package(args.package, args.expected_model_root_sha256) as (
        package,
        read,
    ):
        selected = package_inputs(package)
        common._same(
            package["plan"]["identity"]["source_layout_sha256"],
            operands._LAYOUT_SHA256,
            "indexer official layout",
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
    # The retained Package reader has completed both before/after checks.
    import torch
    import vllm
    from torch.utils.cpp_extension import CUDA_HOME
    from vllm.model_executor.kernels.linear.scaled_mm import deep_gemm as kernels
    from vllm.model_executor.layers.linear import ReplicatedLinear
    from vllm.model_executor.layers.quantization.fp8 import Fp8LinearMethod
    from vllm.model_executor.layers.quantization.input_quant_fp8 import QuantFP8
    from vllm.model_executor.layers.quantization.utils import fp8_utils
    from vllm.models.deepseek_v32.attention import (
        DeepseekV32Attention,
        DeepseekV32Indexer,
    )
    from vllm.utils import deep_gemm as dg_support

    torch.cuda.set_device(0)
    site = Path(vllm.__file__).resolve().parent.parent
    for name, digest in qb._SOURCES.items():
        common._same(aot.file_sha256(site / name), digest, "installed " + name)
    artifacts = {}

    def raw_tensor(value):
        metadata = qb._tensor(value)
        span = torch.as_strided(
            value.detach(),
            (metadata["storage_bytes"] // value.element_size(),),
            (1,),
            storage_offset=0,
        )
        return span.view(torch.uint8).cpu().numpy().tobytes()

    def remember(role, value, *, finite=True):
        if finite and not bool(torch.isfinite(value.float()).all().item()):
            raise common.QkvProbeError("nonfinite indexer tensor " + role)
        raw = raw_tensor(value)
        common._same(len(raw), expected_raw[role], "indexer raw bytes " + role)
        (args.output / (role + ".bin")).write_bytes(raw)
        artifacts[role] = {
            **aot.artifact_receipt(role, role + ".bin", args.output),
            **qb._tensor(value),
            "finite": True if finite else None,
            "byte_order": "physical-storage",
        }
        return raw

    def metadata(value, dtype, shape, strides, size):
        common._same(
            [
                str(value.dtype),
                list(value.shape),
                list(value.stride()),
                value.storage_offset(),
                value.untyped_storage().nbytes(),
            ],
            [dtype, shape, strides, 0, size],
            "indexer actual tensor metadata",
        )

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
        # Compare the complete profile, not only its visible BF16 switch.
        norm_receipt = (
            norm_binding
            if args.tokens == 2
            else json.loads(qb.read_regular(args.norm_receipt, 4 * 1024**2))
        )
        common._same(
            profile.identity,
            norm_receipt["worker_reference_profile"],
            "indexer and normalized input Worker profile",
        )
        hidden = (
            torch.frombuffer(bytearray(hidden_raw), dtype=torch.bfloat16)
            .to("cuda:0")
            .reshape(args.tokens, 2048)
        )
        topk = torch.empty((128, 2048), dtype=torch.int32, device="cuda:0")
        with forward._loaded_layer(args.model_root, 0, config, topk) as loaded:
            attention = loaded.module.self_attn
            if (
                type(attention) is not DeepseekV32Attention
                or type(attention.indexer) is not DeepseekV32Indexer
            ):
                raise common.QkvProbeError("actual indexer/attention type differs")
            projection = attention.indexer.wq_b
            kernel = projection.quant_method.fp8_linear
            quantizer = kernel.quant_fp8
            if (
                type(projection) is not ReplicatedLinear
                or type(projection.quant_method) is not Fp8LinearMethod
                or type(kernel) is not kernels.DeepGemmFp8BlockScaledMMKernel
                or type(quantizer) is not QuantFP8
                or getattr(quantizer._forward_method, "__func__", None)
                is not QuantFP8.forward_cuda
            ):
                raise common.QkvProbeError(
                    "actual indexer selector/native quant dispatch differs"
                )
            common._same(
                [
                    projection.input_size,
                    projection.output_size,
                    projection.bias,
                    projection.return_bias,
                    kernel.use_deep_gemm_e8m0,
                    attention.indexer.n_head,
                    attention.indexer.head_dim,
                ],
                [2048, 4096, None, True, True, 32, 128],
                "indexer projection contract",
            )
            parameters = {
                "weight": projection.weight,
                "weight_scale": projection.weight_scale_inv,
            }
            for role, value in parameters.items():
                view = selected[role]
                metadata(
                    value,
                    "torch.float8_e4m3fn" if role == "weight" else "torch.int32",
                    view["shape"],
                    view["element_strides"],
                    view["bytes"],
                )
                common._same(
                    remember(role, value, finite=role == "weight") == payloads[role],
                    True,
                    "published/native finalized indexer " + role,
                )
            metadata(
                hidden,
                "torch.bfloat16",
                [args.tokens, 2048],
                [2048, 1],
                args.tokens * 4096,
            )
            common._same(
                remember("normalized_q_c", hidden) == hidden_raw,
                True,
                "indexer original normalized input",
            )
            original_quant = fp8_utils.per_token_group_quant_fp8_packed_for_deepgemm
            original_gemm = kernels.fp8_gemm_nt
            if original_gemm is not dg_support.fp8_gemm_nt:
                raise common.QkvProbeError("indexer actual DeepGEMM binding differs")
            quant_calls, gemm_calls, workspace_observations = [], [], []

            def quant(*values, **options):
                if (
                    quant_calls
                    or len(values) != 1
                    or values[0].data_ptr() != hidden.data_ptr()
                ):
                    raise common.QkvProbeError(
                        "indexer requires one original-input quant call"
                    )
                common._same(
                    options,
                    {"group_size": 128, "use_ue8m0": True},
                    "indexer quant options",
                )
                result = original_quant(*values, **options)
                quant_calls.append(result)
                return result

            def gemm(*values, **options):
                if gemm_calls or len(quant_calls) != 1 or len(values) != 3:
                    raise common.QkvProbeError(
                        "indexer requires one original quant-to-GEMM call"
                    )
                common._same(
                    options, {"is_deep_gemm_e8m0_used": True}, "indexer GEMM options"
                )
                common._same(
                    [v.data_ptr() for pair in values[:2] for v in pair],
                    [v.data_ptr() for v in (*quant_calls[0], *parameters.values())],
                    "indexer actual GEMM pointers",
                )
                with qb.observe_gemm_workspace(args.tokens) as allocations:
                    result = original_gemm(*values, **options)
                workspace_observations.extend(allocations)
                gemm_calls.append(values)
                return result

            torch.cuda.synchronize(0)
            # Reuse the frozen Q_B marker protocol for this named indexer Q_B.
            qb._phase_marker(qb._MEASURE_BEGIN)
            with (
                patch.object(
                    fp8_utils, "per_token_group_quant_fp8_packed_for_deepgemm", quant
                ),
                patch.object(kernels, "fp8_gemm_nt", gemm),
            ):
                output, bias = projection(hidden)
            torch.cuda.synchronize(0)
            qb._phase_marker(qb._MEASURE_END)
            common._same(
                [len(quant_calls), len(gemm_calls), bias],
                [1, 1, None],
                "indexer original module call observed",
            )
            q_input, scale = quant_calls[0]
            metadata(
                q_input,
                "torch.float8_e4m3fn",
                [args.tokens, 2048],
                [2048, 1],
                args.tokens * 2048,
            )
            metadata(
                scale,
                "torch.int32",
                scale_layout["shape"],
                scale_layout["element_strides"],
                scale_layout["logical_span_bytes"],
            )
            metadata(
                output,
                "torch.bfloat16",
                [args.tokens, 4096],
                [4096, 1],
                args.tokens * 8192,
            )
            common._same(
                output.data_ptr(),
                gemm_calls[0][2].data_ptr(),
                "indexer returned original GEMM output",
            )
            output_metadata = qb._tensor(output)
            index_q = output.view(
                -1, attention.indexer.n_head, attention.indexer.head_dim
            )
            metadata(
                index_q,
                "torch.bfloat16",
                [args.tokens, 32, 128],
                [4096, 128, 1],
                args.tokens * 8192,
            )
            common._same(
                index_q.untyped_storage().data_ptr(),
                output.data_ptr(),
                "upstream index_q view shares original storage",
            )
            remember("input_fp8", q_input)
            oracle_scale = remember("oracle_input_scale", scale, finite=False)
            candidate = qb.prepare_candidate_scale(oracle_scale, args.tokens)
            (args.output / "candidate_input_scale.bin").write_bytes(candidate)
            artifacts["candidate_input_scale"] = {
                **aot.artifact_receipt(
                    "candidate_input_scale", "candidate_input_scale.bin", args.output
                ),
                "prepared_not_observed": True,
                "dtype": "torch.int32",
                "shape": scale_layout["shape"],
                "element_strides": scale_layout["element_strides"],
                "mathematical_bytes": scale_layout["mathematical_bytes"],
                "padding_bytes": scale_layout["padding_bytes"],
                "all_padding_zero": True,
                "uploaded_to_oracle": False,
            }
            remember("index_q", index_q)
            for role, value in {"normalized_q_c": hidden, **parameters}.items():
                common._same(
                    raw_tensor(value)
                    == (hidden_raw if role == "normalized_q_c" else payloads[role]),
                    True,
                    "indexer readonly bytes " + role,
                )
                common._same(
                    qb._tensor(value),
                    {key: artifacts[role][key] for key in qb._tensor(value)},
                    "indexer readonly tensor metadata",
                )
            selector = {
                name: type(value).__module__ + "." + type(value).__qualname__
                for name, value in (
                    ("projection", projection),
                    ("quant_method", projection.quant_method),
                    ("kernel", kernel),
                    ("quantizer", quantizer),
                )
            }
            selector["quant_dispatch"] = quantizer._forward_method.__func__.__qualname__
            methods = {}
            for name, function in (
                ("attention_forward_source_not_executed", attention.forward.__func__),
                ("projection_forward", projection.forward.__func__),
                ("quant_method_apply", projection.quant_method.apply.__func__),
                ("block_scaled_apply", kernel.apply_weights.__func__),
                ("deepgemm_apply", kernel.apply_block_scaled_mm.__func__),
                ("quant_dispatch_forward", quantizer.forward.__func__),
                ("quant_forward_cuda", QuantFP8.forward_cuda),
                ("packed_quant", original_quant),
                ("gemm", original_gemm),
            ):
                function = inspect.unwrap(function)
                path = Path(inspect.getsourcefile(function)).resolve()
                relative = str(path.relative_to(site))
                common._same(
                    aot.file_sha256(path),
                    qb._SOURCES[relative],
                    "indexer actual callable source",
                )
                methods[name] = {
                    "module": function.__module__,
                    "qualname": function.__qualname__,
                    "file": relative,
                    "source_sha256": qb._SOURCES[relative],
                    "function_sha256": aot.sha256(inspect.getsource(function).encode()),
                }
            load_receipt = loaded.load_receipt
            identity = profile.identity
        quant_calls.clear()
        gemm_calls.clear()
        parameters.clear()
        attention = projection = kernel = quantizer = value = q_input = scale = (
            output
        ) = index_q = loaded = None
        hidden = topk = None
        torch.cuda.synchronize(0)
    common._same(
        _source_admission(args), dg_sources, "unchanged indexer source admission"
    )
    common._json(
        args.output / "worker.json",
        {
            "worker_execution_completed": True,
            "measurement_completed": False,
            "aot_bundle": False,
            "parity_verified": False,
            "native_acceptance": False,
            "full_layer_execution": False,
            "full_layer_qualified": False,
            "scope": "one actual finalized layer0 indexer.wq_b on frozen normalized_q_c; no attention/layer execution",
            "tokens": args.tokens,
            "expected_model_root_sha256": args.expected_model_root_sha256,
            "norm_input_binding": norm_binding,
            "package_verification": verification,
            "package_reads": package_reads,
            "native_finalized_operands_byte_exact": True,
            "native_layer_load": load_receipt,
            "selector": selector,
            "methods": methods,
            "worker_reference_profile": identity,
            "vllm_source_extension": qb._SOURCES,
            "helper_source_sha256": {
                **_HELPERS,
                "aot_freeze_support": aot.file_sha256(Path(aot.__file__)),
            },
            "raw_artifacts": artifacts,
            "projection_output_view": output_metadata,
            "index_q_view_shares_projection_storage": True,
            "readonly_operands_unchanged": True,
            "gemm_calls": 1,
            "warmup_calls": 0,
            "gemm_calls_scope": "marked indexer.wq_b forward only; original layer preparation retained separately",
            "query_rope_cross_check_completed": False,
            "workspace_observation": {
                "enabled": args.tokens == 2,
                "allocations": workspace_observations,
                "allocation_lifetime_extended": False,
                "scope": "original measured GEMM call only",
            },
            "quant": {
                "op": "torch.ops._C.per_token_group_fp8_quant_packed",
                "oracle_span_bytes": artifacts["oracle_input_scale"]["bytes"],
                "scale_layout": scale_layout,
                "oracle_scale_storage_modified": False,
                "candidate_prepared_bytes": 64,
                "candidate_padding_bytes": scale_layout["padding_bytes"],
                "candidate_scale_used_by_oracle": False,
                "upstream_fixed_programmatic_stream_serialization_allowed": True,
                "cuda_source": _QUANT_SOURCE,
                "cuda_source_sha256": _QUANT_SHA256,
                "native_library": identity["sources"]["native_library"],
                "loaded_library_path": identity["sources"][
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


def _publish(args, staging):
    expected_raw = raw_bytes(args.tokens)
    result = json.loads(qb.read_regular(staging / "worker.json", 8 * 1024**2))
    for key, expected in {
        "worker_execution_completed": True,
        "measurement_completed": False,
        "aot_bundle": False,
        "parity_verified": False,
        "native_acceptance": False,
        "full_layer_execution": False,
        "full_layer_qualified": False,
        "gemm_calls": 1,
        "warmup_calls": 0,
        "query_rope_cross_check_completed": False,
        "expected_model_root_sha256": args.expected_model_root_sha256,
        "probe_source_sha256": aot.file_sha256(Path(__file__)),
        "tokens": args.tokens,
    }.items():
        common._same(result.get(key), expected, "indexer worker " + key)
    norm_binding, hidden = qb.norm_input(
        args.norm_receipt,
        qb._norm_sha(args),
        args.expected_model_root_sha256,
        args.tokens,
    )
    common._same(
        result["norm_input_binding"], norm_binding, "unchanged indexer Norm binding"
    )
    common._same(
        sorted(result["raw_artifacts"]),
        sorted(expected_raw),
        "indexer raw role closure",
    )
    retained = {}
    for role, size in expected_raw.items():
        row = result["raw_artifacts"][role]
        common._same(
            [row["role"], row["file"], row["bytes"]],
            [role, role + ".bin", size],
            "indexer raw artifact identity",
        )
        raw = qb.read_regular(staging / row["file"], size)
        common._same(
            [len(raw), aot.sha256(raw)],
            [size, row["sha256"]],
            "indexer retained raw " + role,
        )
        if role in ("weight", "weight_scale"):
            common._same(
                row["sha256"],
                result["package_reads"][role]["raw_sha256"],
                "indexer Package/read artifact closure",
            )
        else:
            retained[role] = raw
    common._same(
        retained["normalized_q_c"] == hidden, True, "indexer original normalized bytes"
    )
    common._same(
        qb.prepare_candidate_scale(retained["oracle_input_scale"], args.tokens)
        == retained["candidate_input_scale"],
        True,
        "indexer prepared scale",
    )
    sources = {
        path: qb.read_regular(path, 65536).decode()
        for path in sorted((staging / "deepgemm-cache/cache").glob("*/kernel.cu"))
    }
    common._same(
        sorted(str(p.with_name("kernel.cubin")) for p in sources),
        sorted(
            str(p) for p in (staging / "deepgemm-cache/cache").glob("*/kernel.cubin")
        ),
        "indexer fresh source/cubin closure",
    )
    log = qb.read_regular(staging / "worker.stdout.log", 64 * 1024**2).decode()
    measured, phases = measurement_evidence(log, sources, args.tokens)
    qb.close_workspace_observation(result, measured, args.tokens)
    result["observed_jit"] = measured
    target, prep = phases["measured"], phases["preparation"]
    roles = (
        ["weight", "input_fp8", "weight_scale", "oracle_input_scale", "index_q"]
        if measured["ab_swap"]
        else ["input_fp8", "weight", "oracle_input_scale", "weight_scale", "index_q"]
    )
    common._same(
        [row["device_pointer"] for row in measured["tma"]],
        [result["raw_artifacts"][role]["device_pointer"] for role in roles],
        "indexer actual TMA pointer/operand closure",
    )
    input_scale_tma = measured["tma"][3 if measured["ab_swap"] else 2]
    common._same(
        input_scale_tma["outer_stride_elements"]
        * input_scale_tma["global_dimensions"][1]
        * input_scale_tma["element_bytes"],
        qb.scale_layout(args.tokens)["padded_tma_bytes"],
        "indexer actual scale TMA footprint",
    )
    result["measurement_log_phase"] = {
        "begin_marker": qb._MEASURE_BEGIN,
        "end_marker": qb._MEASURE_END,
        "marker_protocol_reused_from_q_b": True,
        "measured_log_sha256": target["log_sha256"],
        "postlude_sha256": phases["postlude_sha256"],
    }
    result["preparation_jit"] = {
        "log_sha256": prep["log_sha256"],
        "loaded_cubins": prep["loaded_cubins"],
        "nvcc_commands": prep["nvcc_commands"],
        "actual_config_logs": [
            line for line in prep["log"].splitlines() if line.startswith("GemmDesc(")
        ],
        "jit_artifacts": [],
        "scope": "original layer preparation, not indexer.wq_b forward",
    }
    cuda = Path(result["cuda_home"])
    cache_source = next(iter(sources))
    invocations = [
        aot.validate_deepgemm_nvcc_command(
            command,
            cuda,
            cache_source,
            cache_source.with_name("kernel.cubin"),
            aot.DeepGemmNvccPolicy(common._NVCC_OPTIONS),
        )
        for command in prep["nvcc_commands"] + target["nvcc_commands"]
    ]
    roots = {item.include_root for item in invocations}
    if len(roots) != 1:
        raise common.QkvProbeError("indexer actual JIT include roots differ")
    include_root = roots.pop()
    headers = {}
    for name in ("deep_gemm", "cutlass", "cute"):
        tree = include_root / name
        if tree.is_symlink() or not tree.is_dir():
            raise common.QkvProbeError("indexer JIT header tree missing")
        for path in sorted(tree.rglob("*")):
            if path.is_symlink() or not (path.is_file() or path.is_dir()):
                raise common.QkvProbeError("indexer non-regular JIT header")
            if path.is_file():
                headers[str(path.relative_to(include_root))] = aot.sha256(
                    qb.read_regular(path, 4 * 1024**2)
                )
    dg_headers = {
        name: digest
        for name, digest in headers.items()
        if name.startswith("deep_gemm/")
    }
    expected_dg = {
        name.removeprefix("deep_gemm/include/"): digest
        for name, digest in result["deepgemm_source_files"].items()
        if name.startswith("deep_gemm/include/deep_gemm/")
    }
    common._same(
        dg_headers, expected_dg, "indexer complete native DeepGEMM header tree"
    )
    cutlass = {
        name: digest
        for name, digest in headers.items()
        if not name.startswith("deep_gemm/")
    }
    common._same(
        [len(cutlass), aot.sha256(aot.canonical_json(cutlass))],
        [802, "f842ecf2ab9e67846a0504a4195f59874797bde213f0ff78f2e2004178849fb0"],
        "indexer actual CUTLASS/CuTe headers",
    )
    result["jit_header_sha256"] = dg_headers
    result["jit_cutlass"] = {
        "revision": "f3fde58372d33e9a5650ba7b80fc48b3b49d40c8",
        "header_files": cutlass,
        "headers_sha256": aot.sha256(aot.canonical_json(cutlass)),
    }
    result["nvcc_commands"] = target["nvcc_commands"]
    result["nvcc_command_validation_scope"] = (
        "common fresh cache root and exact compiler options; no claimed temporary/cache per-command mapping"
    )
    result["loaded_cubins"] = target["loaded_cubins"]
    result["jit_artifacts"] = []
    for source in sources:
        cubin = source.with_name("kernel.cubin")
        qb.read_regular(cubin, 8 * 1024**2)
        symbols = aot.kernel_entry_symbols(cuda, cubin)
        if len(symbols) != 1:
            raise common.QkvProbeError("indexer cubin must have one native entry")
        row = {
            "source": aot.artifact_receipt(
                "generated_source", str(source.relative_to(staging)), staging
            ),
            "cubin": aot.artifact_receipt(
                "generated_cubin", str(cubin.relative_to(staging)), staging
            ),
            "binary": aot.inspect_single_elf_no_ptx(cuda, cubin),
            "entry_symbols": symbols,
        }
        if source in target["sources"]:
            # Retain the actual compiled .nv.info metadata, not a guessed
            # parameter layout derived from QKV-A or q_b's cubin.
            elf = aot._cuobjdump(cuda, "-elf", cubin)
            if not elf.strip():
                raise common.QkvProbeError("indexer compiled ELF dump is empty")
            elf_path = cubin.with_name("kernel.elf.txt")
            elf_path.write_text(elf)
            row["compiled_elf_metadata"] = aot.artifact_receipt(
                "compiled_elf_metadata", str(elf_path.relative_to(staging)), staging
            )
            row["compiled_parameter_layout_validated"] = False
            result["jit_artifacts"].append(row)
        else:
            result["preparation_jit"]["jit_artifacts"].append(row)
    runtime_source = "csrc/jit_kernels/impls/sm120_fp8_fp4_gemm_1d1d.hpp"
    result["source_launch_abi"] = {
        "source": runtime_source,
        "sha256": result["deepgemm_source_files"][runtime_source],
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
        "gemm_argument_types": ["pointer"] * 7
        + ["uint32"] * 6
        + ["CUtensorMap by value"] * 5,
        "reduce_argument_names": [
            "gmem_d",
            "workspace",
            "m",
            "n",
            "stride_cd_m",
            "stride_cd_n",
        ]
        if measured["split_k"] > 1
        else [],
        "scope": "pinned generator order; actual ELF metadata retained separately; Driver argument array not instrumented",
    }
    result["compiler"] = {
        "version": aot.nvcc_version(cuda),
        "sha256": aot.file_sha256(cuda / "bin/nvcc"),
    }
    common._same(
        result["compiler"]["version"],
        result["nvcc_version"],
        "unchanged indexer compiler",
    )
    result["log_artifacts"] = [
        aot.artifact_receipt("raw_log", name, staging)
        for name in ("worker.stdout.log", "worker.stderr.log")
    ]
    result["measurement_completed"] = True
    common._json(staging / "measurement.json", result)
    aot.publish_staging_directory(staging, args.output)


def _parent(args):
    if args.output.exists() or args.output.is_symlink():
        raise common.QkvProbeError("output must be a fresh nonexistent directory")
    staging = Path(
        tempfile.mkdtemp(
            prefix=f".{args.output.name}.indexer_q_b-", dir=args.output.parent
        )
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
        qb._norm_sha(args),
    ]
    for name in qb._PATH_ARGS:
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
            child = subprocess.run(
                command,
                env=environment,
                stdout=stdout,
                stderr=stderr,
                check=False,
                timeout=600,
            )
        if child.returncode:
            raise common.QkvProbeError(
                f"indexer q_b worker failed: exit {child.returncode}; retained {staging}"
            )
        _publish(args, staging)
    except Exception as error:
        if staging.is_dir():
            (staging / "measurement.json").unlink(missing_ok=True)
            common._json(
                staging / "failure.json",
                {
                    "measurement_completed": False,
                    "aot_bundle": False,
                    "parity_verified": False,
                    "native_acceptance": False,
                    "error": str(error),
                    "retained_directory": str(staging),
                },
            )
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in qb._PATH_ARGS:
        parser.add_argument("--" + name.replace("_", "-"), type=Path, required=True)
    parser.add_argument("--expected-model-root-sha256", required=True)
    qb.token_arguments(parser)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    try:
        if re.fullmatch(r"[0-9a-f]{64}", args.expected_model_root_sha256) is None:
            raise common.QkvProbeError("invalid external Model root SHA-256")
        for name in qb._PATH_ARGS:
            path = getattr(args, name).absolute()
            if any(p.is_symlink() for p in (path, *path.parents)):
                raise common.QkvProbeError("symlink argument: " + name)
            setattr(args, name, path)
        _worker(args) if args.worker else _parent(args)
        return 0
    except Exception as error:  # noqa: BLE001 -- never publish failed execution/retirement
        print(json.dumps({"measurement_completed": False, "error": str(error)}))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
