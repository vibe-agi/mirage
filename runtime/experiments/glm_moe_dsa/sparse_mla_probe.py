"""Offline layer0/token42/position0 sparse-indexer -> MLA measurement only.

Observe three original upstream calls; never replace results or arithmetic.
Synchronized raw copies perturb scheduling. The singleton TopK shortcut and
one-active-KV attention are not N>K, multi-KV, native, or full-layer approval.
"""

from __future__ import annotations

import argparse
import difflib
import inspect
import json
import math
import os
import struct
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import query_rope_probe as query

layer_probe, common, aot = query.layer_probe, query.common, query.aot
_PATH_ARGS = (
    *layer_probe._PATH_ARGS,
    "package",
    "deepgemm_source",
    "flashinfer_source",
)
_HELPERS = {
    **query.HELPERS,
    "query_rope_probe.py": "97cf8939880a020804fe4406527651149eef2c4b50c82df8aaa10d50a9abdaab",
}
_VLLM = {
    **query._SOURCES,
    "vllm/model_executor/layers/sparse_attn_indexer.py": "22d1d98bd475b1dc22de85d0e414d0490860de50c8bbd26371175e5ea6411116",
    "vllm/utils/deep_gemm.py": "ad35146abb793b6d3e05cb4accb2dbd114b54ef9cc68b11e644f6374e28a954b",
    "vllm/v1/attention/backends/mla/sparse_utils.py": "cd95caf494f1d2a946ac87abfb4951f738827fe7749aeefd6c0fd83d1cee072d",
    "vllm/v1/attention/backends/mla/flashinfer_mla_sparse.py": "5ce315805e3acc75256126256d7d12b92f990f9f9aa06d24cf2b9f40759f6b77",
}
_PARENT_BACKEND_SOURCE = "vllm/v1/attention/backends/mla/flashinfer_mla_sparse.py"
_PARENT_BACKEND_BINDING_ROW = {
    "path": _PARENT_BACKEND_SOURCE,
    "expected_bytes": 19606,
    "expected_sha256": _VLLM[_PARENT_BACKEND_SOURCE],
    "observed_bytes": 19601,
    "observed_sha256": "13834fa765e997d41f3955182e48e98555893b203c05d25341da62669e7f1b5c",
    "reason": "restricts-supported-kernel-block-sizes-to-64",
    "status": "allowed-mismatch",
}
_INSTALLED_VLLM = {
    **_VLLM,
    query._BACKEND_SOURCE: query._INSTALLED_SOURCES[query._BACKEND_SOURCE],
    _PARENT_BACKEND_SOURCE: _PARENT_BACKEND_BINDING_ROW["observed_sha256"],
}
_VLLM_NATIVE = {
    "csrc/libtorch_stable/topk.cu": "2d0288facc79a50569cbd76e4445e8ebf800ed1a495296aa5ac6dba9ad7e8f60",
    "csrc/libtorch_stable/persistent_topk.cuh": "18e03d5258fbe1fd8b29d2c62b1ec67ebbbe970d59d0f98e5db988a46b85e37e",
}
_FLASHINFER_REVISION = "a0a6b019b9b27d49d209f85d028a1ae5a9b347d7"
_FLASHINFER = {
    "flashinfer/mla/_core.py": "5e37936b5293adef37b2cc5825635ed70006bca20438f1da909e282965512984",
    "flashinfer/mla/_sparse_mla_sm120.py": "07c7c236349d7ef82c69fe098d61818abecdf19a4dccfa6757b0500bc6676624",
    "flashinfer/jit/mla.py": "c5262e152a05fdf13ba0d57224adced8c1b38bf35bc43216ba22252ad7d47eb5",
    "flashinfer/jit/env.py": "c3955fd0b83154356942840c1217e7c64a3602766feddbd701f814bae25ff47e",
    "flashinfer/jit/core.py": "33e49ddda268b3df5b57e3abd592ab761ece732785514aff3155dd37c6088b75",
    "flashinfer/compilation_context.py": "65d3afe9c069f9d685a9f99a15e307f02d966a7112681e2d1d5ca70c054336cd",
    "flashinfer/autotuner/autotuner.py": "d1e9ebc15f3f55e81167a7d1be3fcee7be8122d901a00acaa635e6fbde2900f3",
}
_FLASHINFER_NATIVE = {
    "csrc/sparse_mla_sm120.cu": "3c135ec47cace678ca4141e46076cac17e3f9a1787198c1b91bfc62d184e42be",
    "csrc/sparse_mla_sm120_decode_dsv3_2.cu": "a38740b891e23f3eb1c38d1fa9e3156d9a490a59adde7b57ebef726e5115d5ab",
    "csrc/sparse_mla_sm120_decode_dsv4.cu": "d8f22ccabee2cc045b0f9b7da6323b8cdd4e7bf5bef49c43a65e6b474a843f65",
    "csrc/sparse_mla_sm120_prefill.cu": "db91ab92b3f69b4cdaad27d495eb4a3f0931fb4b58c7a803eddffdfbf9b0242b",
    "csrc/sparse_mla_sm120_jit_binding.cu": "c5f0b225f0c5391c9f11fd25d8883c644c4de46a8db2a60ea9c71ff70c799b1f",
    **{
        "include/flashinfer/attention/sparse_mla_sm120/" + path: digest
        for path, digest in {
            "decode_dsv3_2_kernel.cuh": "b7860563129fbbfcf1faaab0a12195e5be1d2ce6ba64054413d7a1b2bc999ad1",
            "decode_dsv4_kernel.cuh": "014c668d9bc9b30adc98f05dbc4bb5bedd9989def585a0d88347efb57f4eed54",
            "arch/barrier.cuh": "ee7a09bcca526d626c91db5fd3765847ec76c1b52801835cff2a5ae9ef5b2c96",
            "arch/common.cuh": "bdd9f13c1d6a89cf4f6291f8f9b337f209d1f3fee622f56f3a3a5e053334b681",
            "arch/cp_async.cuh": "ec2e59216add7516db4eadcfc6d9246d4f82468d2382acae10d3580f753305c7",
            "arch/ldmatrix_sm120.cuh": "4081b48f37695947fae9f719d0c4c1f607da6b741848ede4efe9c40708536f5d",
            "arch/mma_sm120.cuh": "ab0e9962c610845f39b5bc97eba2e2264ad041b63d2971e55fcc9d20055bb486",
            "common/d2_load_b.cuh": "bcb8dec92916bc802853268a431f5ec53f8ea771fa6dab6b0f647912993a2d20",
            "common/fp8_quant.cuh": "c4c503f6139d8e80ea9d0be7e876178f5af1c0b94a225975f91e49266b6c14b4",
            "common/kv_cache_io.cuh": "f4c589ef931e311349f259e4e98f23093d71f2eae1f59485c02b8acd5931d365",
            "common/online_softmax.cuh": "4b7110122e9576d72f4f40ab9b999e4f95f33738d69cf21f8f8a5448c382c459",
            "common/q_rope.cuh": "2e7ae3932636052273574b87fab8f1dd09b9246fd7f34b1446a227b52b2c885e",
            "common/scale_mma.cuh": "cbeaa1c19d1f2aae3cb593a8f41b3308f23fd13348515189d60c3efbc6957b99",
            "common/smem_layout.cuh": "87b3b212dea1d6e112226c2b8fa58e92d14474026f641bace2ebaef2ceab8506",
            "common/xv_rope_mma.cuh": "4107bc481f98c3dc1d60cd02b30cbff5f8142a0ab9fcc0f5f96d247c151356df",
            "model/kv_cache_traits.cuh": "95499904538b2f708f596887ea1128ba45d24bdb1f491502d541d08e4439d559",
            "model/scale_convert.cuh": "d431d62d1c400f74bf4b1f9986ec7d5ff47f2669f0aac0248fd481ffb07cd82a",
            "model/model_type.h": "d8eb2cfdc3eb228f1671f37c50233ff2a0c07908799cc9dcb8848d74a33cf0e9",
        }.items()
    },
}
_DEEPGEMM = {
    "csrc/apis/attention.hpp": "027744386298b0a003544f46c6c6c7313ea4b58cec3cc27d0aa937d70a49b24c",
    "deep_gemm/include/deep_gemm/impls/sm120_fp8_paged_mqa_logits.cuh": "88bd13254c34d0a29824cc9ca702274469389e5a0a5d65d5bd61a586a07b984b",
}
_LICENSES = {
    "vllm.LICENSE": (
        "vllm_source",
        "LICENSE",
        "c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4",
    ),
    "flashinfer.LICENSE": (
        "flashinfer_source",
        "LICENSE",
        "d76ef6f903c7545978e93f91d8a4c7c7574c3f9e80fc5bfba7412f60ad730184",
    ),
    "flashinfer.NOTICE": (
        "flashinfer_source",
        "NOTICE",
        "90bb9e1dec06f26a34f8f8ce98c53ded10b4fd8e1a9e91e2360e6be354e81db3",
    ),
    "nvidia-sparse-mla-license-source.cuh": (
        "flashinfer_source",
        "include/flashinfer/attention/sparse_mla_sm120/model/kv_cache_traits.cuh",
        "95499904538b2f708f596887ea1128ba45d24bdb1f491502d541d08e4439d559",
    ),
    "deepgemm.LICENSE": (
        "deepgemm_source",
        "LICENSE",
        "6c73a30c14a2938abaa6afe98ebb19e6d81dac5bd4ace0cb05c61c20afa37b85",
    ),
}
_ORDER = ["logits", "topk", "mla"]
_CAPTURES = {
    "index_q": ("torch.float8_e4m3fn", [1, 1, 32, 128]),
    "index_cache": ("torch.uint8", [1, 64, 1, 132]),
    "weights": ("torch.float32", [1, 32]),
    "lengths": ("torch.int32", [1, 1]),
    "block_table": ("torch.int32", [1, 1]),
    "schedule": ("torch.int32", [49, 2]),
    "valid_logits": ("torch.float32", [1, 1]),
    "topk": ("torch.int32", [1, 2048]),
    "query": ("torch.bfloat16", [1, 64, 576]),
    # The actual backend passes its HND unsqueeze, not the equivalent 3D view.
    "kv_cache": ("torch.uint8", [1, 1, 64, 656]),
    "physical_indices": ("torch.int32", [1, 2048]),
    "valid_lengths": ("torch.int32", [1]),
    "active_mid_out": ("torch.bfloat16", [1, 64, 512]),
    "mid_lse": ("torch.float32", [1, 64, 32]),
    "output": ("torch.bfloat16", [1, 64, 512]),
    "out_lse": ("torch.float32", [1, 64]),
}
_WIDTHS = {
    "torch.float8_e4m3fn": 1,
    "torch.uint8": 1,
    "torch.bfloat16": 2,
    "torch.int32": 4,
    "torch.float32": 4,
}


def _checked(value, role, dtype=None, shape=None):
    return _metadata(layer_probe._tensor(value), role, dtype, shape)


def _metadata(metadata, role, dtype=None, shape=None):
    dtype, shape = _CAPTURES[role] if dtype is None else (dtype, shape)
    common._same(
        [
            metadata["dtype"],
            metadata["device"],
            metadata["shape"],
            metadata["element_bytes"],
        ],
        [dtype, "cuda:0", shape, _WIDTHS[dtype]],
        role + " geometry",
    )
    if not 0 < metadata["device_pointer"] < 2**64:
        raise common.QkvProbeError(role + " device pointer differs")
    offset, strides = metadata["storage_offset"], metadata["element_strides"]
    if (
        type(offset) is not int
        or offset < 0
        or len(strides) != len(shape)
        or any(type(value) is not int or value < 0 for value in strides)
        or (offset + 1 + sum((n - 1) * s for n, s in zip(shape, strides)))
        * _WIDTHS[dtype]
        > metadata["storage_bytes"]
        or metadata["storage_pointer"] + offset * _WIDTHS[dtype]
        != metadata["device_pointer"]
    ):
        raise common.QkvProbeError(role + " physical view exceeds backing")
    # Preserve all actual singleton strides, while rejecting non-dense operands.
    if role != "active_mid_out":
        for index, size in enumerate(shape):
            if size > 1 and metadata["element_strides"][index] != math.prod(
                shape[index + 1 :]
            ):
                raise common.QkvProbeError(role + " dense operand strides differ")
    return metadata


@contextmanager
def observe_sparse_mla(torch, indexer, sparse, attention, capture):
    """Observe the original external functions and restore hooks on every exit."""
    provider = type(attention.impl)
    runner_type = sparse._SparseMlaDecodeDsv3Runner
    if (
        provider.__module__ != query._BACKEND_MODULE
        or provider.__name__ != "FlashInferMLASparseSM120Impl"
        or attention._fp8_query is not False
        or runner_type.__module__ != "flashinfer.mla._sparse_mla_sm120"
    ):
        raise common.QkvProbeError("sparse MLA provider differs")

    def geometry():
        result = {
            name: getattr(attention.impl, name, None)
            for name in query._BACKEND_GEOMETRY
        }
        common._same(result, query._BACKEND_GEOMETRY, "sparse backend geometry")
        return result

    original_logits = indexer.fp8_fp4_paged_mqa_logits
    original_topk = torch.ops._C.persistent_topk
    original_forward = runner_type.forward
    observed = {
        "call_order": [],
        "calls": {},
        "captures": {},
        "backend_geometry": geometry(),
    }
    actual_logits = None

    def enter(name):
        if observed["call_order"] != _ORDER[: _ORDER.index(name)]:
            raise common.QkvProbeError("duplicate or out-of-order sparse call: " + name)
        geometry()
        observed["call_order"].append(name)
        stream = torch.cuda.current_stream().cuda_stream
        if type(stream) is not int or not 0 <= stream < 2**64:
            raise common.QkvProbeError("invalid observed CUDA stream")
        return stream

    def save(role, value):
        _checked(value, role)
        observed["captures"][role] = capture(role, value)

    def logits(*args, **kwargs):
        nonlocal actual_logits
        stream = enter("logits")
        bound = inspect.signature(original_logits).bind(*args, **kwargs)
        bound.apply_defaults()
        arguments = bound.arguments
        common._same(
            list(arguments),
            [
                "q",
                "kv_cache",
                "weights",
                "context_lens",
                "block_tables",
                "schedule_metadata",
                "max_model_len",
                "clean_logits",
                "indices",
            ],
            "paged MQA Python argument order",
        )
        common._same(
            [
                arguments["max_model_len"],
                arguments["clean_logits"],
                arguments["indices"],
            ],
            [128, False, None],
            "paged MQA branch",
        )
        q = arguments["q"]
        if type(q) is not tuple or len(q) != 2 or q[1] is not None:
            raise common.QkvProbeError(
                "paged MQA must use FP8 query with folded scales"
            )
        operands = {
            "index_q": q[0],
            "index_cache": arguments["kv_cache"],
            "weights": arguments["weights"],
            "lengths": arguments["context_lens"],
            "block_table": arguments["block_tables"],
            "schedule": arguments["schedule_metadata"],
        }
        input_metadata = {
            role: _checked(value, role) for role, value in operands.items()
        }
        torch.cuda.synchronize()
        common._same(operands["lengths"].item(), 1, "actual sequence length")
        common._same(operands["block_table"].item(), 0, "actual physical page")
        for role, value in operands.items():
            save(role, value)
        result = original_logits(*args, **kwargs)
        torch.cuda.synchronize()
        metadata = _checked(result, "logits", "torch.float32", [1, 128])
        common._same(metadata["element_strides"], [256, 1], "logits padded row stride")
        save("valid_logits", result[:, :1])
        observed["calls"]["logits"] = {
            "arguments": input_metadata,
            "result": metadata,
            "stream": stream,
            "q_scale": None,
            "indices": None,
            "max_model_len": 128,
            "clean_logits": False,
            "defined_domain": "row0 column0 only; no padded-logit numerical claim",
        }
        actual_logits = result
        return result

    def topk(*args, **kwargs):
        stream = enter("topk")
        if len(args) != 6 or kwargs or args[0] is not actual_logits:
            raise common.QkvProbeError("TopK did not consume the original logits")
        _, lengths, indices, workspace, k, max_len = args
        common._same([k, max_len], [2048, 128], "TopK dispatch")
        input_metadata = {
            "logits": _checked(args[0], "logits", "torch.float32", [1, 128]),
            "lengths": _checked(lengths, "lengths"),
            "indices": _checked(indices, "topk"),
        }
        workspace_metadata = _checked(
            workspace, "topk_workspace", "torch.uint8", [1048576]
        )
        torch.cuda.synchronize()
        common._same(lengths.item(), 1, "TopK actual sequence length")
        result = original_topk(*args, **kwargs)
        torch.cuda.synchronize()
        save("topk", indices)
        observed["calls"]["topk"] = {
            "arguments": input_metadata,
            "stream": stream,
            "topk": 2048,
            "max_seq_len": 128,
            "workspace": workspace_metadata,
            "shortcut": "persistent_topk seq_len<=TopK; logits not read",
        }
        return result

    def forward(self, inputs, tactic=-1, do_preparation=False, **kwargs):
        stream = enter("mla")
        if type(self) is not runner_type or self.model_type != 2:
            raise common.QkvProbeError("MLA must use the actual GLM_NSA runner")
        if (
            type(inputs) is not list
            or len(inputs) != 8
            or inputs[7] is not None
            or do_preparation is not False
            or type(tactic) is not int
            or tactic not in [-1, *range(1, 33)]
            or set(kwargs) != {"sm_scale", "kv_cache"}
        ):
            raise common.QkvProbeError("MLA runner arguments/tactic differ")
        scale = kwargs["sm_scale"]
        if type(scale) is not float or not math.isfinite(scale) or scale <= 0:
            raise common.QkvProbeError("invalid actual MLA scale")
        common._same(scale, attention.impl.scale, "MLA scale from actual backend")
        query_value, indices, mid_out, mid_lse, output, out_lse, lengths, _ = inputs
        values = {
            "query": query_value,
            "kv_cache": kwargs["kv_cache"],
            "physical_indices": indices,
            "valid_lengths": lengths,
            "mid_lse": mid_lse,
            "output": output,
            "out_lse": out_lse,
        }
        metadata = {name: _checked(value, name) for name, value in values.items()}
        metadata["mid_out"] = _checked(
            mid_out, "mid_out", "torch.bfloat16", [1, 64, 32, 512]
        )
        left, right = metadata["mid_out"], metadata["mid_lse"]
        common._same(
            [left["storage_pointer"], left["storage_bytes"]],
            [right["storage_pointer"], right["storage_bytes"]],
            "shared MLA workspace",
        )
        common._same(
            [left["storage_offset"], right["storage_offset"]],
            [0, 524288],
            "MLA workspace offsets",
        )
        torch.cuda.synchronize()
        common._same(lengths.item(), 1, "actual MLA valid length")
        for name in ("query", "kv_cache", "physical_indices", "valid_lengths"):
            save(name, values[name])
        result = original_forward(
            self, inputs, tactic=tactic, do_preparation=do_preparation, **kwargs
        )
        torch.cuda.synchronize()
        if result is not output:
            raise common.QkvProbeError("MLA runner changed its original output object")
        common._same(
            torch.cuda.current_stream().cuda_stream, stream, "unchanged MLA stream"
        )
        for name in ("mid_lse", "output", "out_lse"):
            save(name, values[name])
        save("active_mid_out", mid_out[:, :, 0, :])
        observed["calls"]["mla"] = {
            "arguments": metadata,
            "stream": stream,
            "model_type": 2,
            "tactic": tactic,
            "chunks_per_block_override": tactic,
            "resolved_chunks_per_block": tactic if tactic > 0 else None,
            "resolved_chunks_per_block_status": "observed-override"
            if tactic > 0
            else "pending-cpp-heuristic",
            "sm_scale": scale,
            "sm_scale_fp32_le_hex": struct.pack("<f", scale).hex(),
            "num_tokens": 1,
            "num_heads": 64,
            "topk": 2048,
            "num_splits": 32,
            "stride_kv_block_bytes": metadata["kv_cache"]["element_strides"][0],
            "attn_sink": None,
            "workspace_used_bytes": 2105344,
            "active_splits": [0],
            "inactive_mid_out_defined": False,
            "lse_domain": "log2",
        }
        return result

    with (
        patch.object(indexer, "fp8_fp4_paged_mqa_logits", logits),
        patch.object(torch.ops._C, "persistent_topk", topk),
        patch.object(runner_type, "forward", forward),
    ):
        yield observed
        geometry()
        common._same(observed["call_order"], _ORDER, "complete sparse call order")


def validate_capture(observed, root):
    """Validate bounded raw files and defined domains, never numerical parity.

    No CUDA import and no shared backing serialization. This is a host protocol
    seam within this producer, not a Runtime/Adapter contract.
    """
    common._same(observed["call_order"], _ORDER, "complete sparse call order")
    common._same(sorted(observed["calls"]), sorted(_ORDER), "sparse call closure")
    common._same(
        observed["backend_geometry"], query._BACKEND_GEOMETRY, "sparse backend geometry"
    )
    common._same(
        sorted(observed["captures"]), sorted(_CAPTURES), "sparse capture closure"
    )
    payloads = {}
    for role, (dtype, shape) in _CAPTURES.items():
        row = observed["captures"][role]
        _metadata(row["tensor"], role)
        expected_bytes = math.prod(shape) * _WIDTHS[dtype]
        common._same(
            [
                row["artifact"]["role"],
                row["artifact"]["file"],
                row["artifact"]["bytes"],
            ],
            [role, role + ".bin", expected_bytes],
            role + " artifact extent",
        )
        actual = aot.artifact_receipt(role, role + ".bin", root)
        common._same(actual, row["artifact"], role + " artifact bytes/hash")
        raw = (root / (role + ".bin")).read_bytes()
        common._same(
            [len(raw), aot.sha256(raw)],
            [expected_bytes, actual["sha256"]],
            role + " raw read",
        )
        finite = True
        if dtype == "torch.float32":
            finite = all(
                math.isfinite(item[0]) for item in struct.iter_unpack("<f", raw)
            )
        elif dtype == "torch.bfloat16":
            finite = all(
                (item[0] & 0x7F80) != 0x7F80 for item in struct.iter_unpack("<H", raw)
            )
        elif dtype == "torch.float8_e4m3fn":
            finite = all(byte & 0x7F != 0x7F for byte in raw)
        if not finite:
            raise common.QkvProbeError("nonfinite defined sparse artifact: " + role)
        payloads[role] = raw
    for role, expected in (
        ("lengths", struct.pack("<i", 1)),
        ("valid_lengths", struct.pack("<i", 1)),
        ("block_table", struct.pack("<i", 0)),
        ("topk", struct.pack("<i", 0) + struct.pack("<i", -1) * 2047),
        ("physical_indices", struct.pack("<i", 0) + struct.pack("<i", -1) * 2047),
    ):
        common._same(payloads[role].hex(), expected.hex(), role + " singleton domain")
    inactive = struct.pack("<f", -1e30) * 31
    for head in range(64):
        common._same(
            payloads["mid_lse"][head * 128 + 4 : (head + 1) * 128].hex(),
            inactive.hex(),
            "inactive split LSE sentinel",
        )
    calls = observed["calls"]
    for role in (
        "index_q",
        "index_cache",
        "weights",
        "lengths",
        "block_table",
        "schedule",
    ):
        common._same(
            observed["captures"][role]["tensor"],
            calls["logits"]["arguments"][role],
            "captured original logits view " + role,
        )
    for role, expected in (
        ("logits", calls["logits"]["result"]),
        ("lengths", observed["captures"]["lengths"]["tensor"]),
        ("indices", observed["captures"]["topk"]["tensor"]),
    ):
        common._same(
            calls["topk"]["arguments"][role],
            expected,
            "captured original TopK view " + role,
        )
    common._same(
        [calls[name]["stream"] for name in _ORDER],
        [calls["logits"]["stream"]] * 3,
        "actual sparse stream continuity",
    )
    common._same(
        [
            calls["logits"][key]
            for key in ("q_scale", "indices", "max_model_len", "clean_logits")
        ],
        [None, None, 128, False],
        "measured logits branch",
    )
    _metadata(calls["logits"]["result"], "logits", "torch.float32", [1, 128])
    common._same(
        calls["logits"]["result"]["element_strides"], [256, 1], "measured logits stride"
    )
    common._same(
        [calls["topk"]["topk"], calls["topk"]["max_seq_len"]],
        [2048, 128],
        "measured TopK dispatch",
    )
    _metadata(calls["topk"]["workspace"], "topk_workspace", "torch.uint8", [1048576])
    mla = calls["mla"]
    for role in (
        "query",
        "kv_cache",
        "physical_indices",
        "valid_lengths",
        "mid_lse",
        "output",
        "out_lse",
    ):
        common._same(
            observed["captures"][role]["tensor"],
            mla["arguments"][role],
            "captured original MLA view " + role,
        )
    for key, expected in {
        "model_type": 2,
        "num_tokens": 1,
        "num_heads": 64,
        "topk": 2048,
        "num_splits": 32,
        "attn_sink": None,
        "stride_kv_block_bytes": 41984,
        "workspace_used_bytes": 2105344,
        "active_splits": [0],
        "inactive_mid_out_defined": False,
        "lse_domain": "log2",
    }.items():
        common._same(mla[key], expected, "measured MLA " + key)
    tactic = mla["tactic"]
    if type(tactic) is not int or tactic not in [-1, *range(1, 33)]:
        raise common.QkvProbeError("invalid measured MLA tactic")
    common._same(mla["chunks_per_block_override"], tactic, "measured MLA override")
    common._same(
        mla["resolved_chunks_per_block"],
        tactic if tactic > 0 else None,
        "measured MLA heuristic status",
    )
    scale = mla["sm_scale"]
    if type(scale) is not float or not math.isfinite(scale) or scale <= 0:
        raise common.QkvProbeError("invalid measured MLA scale")
    common._same(
        mla["sm_scale_fp32_le_hex"],
        struct.pack("<f", scale).hex(),
        "native MLA scale conversion",
    )
    mid_out, mid_lse = mla["arguments"]["mid_out"], mla["arguments"]["mid_lse"]
    _metadata(mid_out, "mid_out", "torch.bfloat16", [1, 64, 32, 512])
    _metadata(mid_lse, "mid_lse")
    common._same(
        [mid_out["storage_offset"], mid_lse["storage_offset"]],
        [0, 524288],
        "measured scratch offsets",
    )
    common._same(
        [mid_out["storage_pointer"], mid_out["storage_bytes"]],
        [mid_lse["storage_pointer"], mid_lse["storage_bytes"]],
        "measured scratch owner",
    )
    active = observed["captures"]["active_mid_out"]["tensor"]
    common._same(
        [active["element_strides"], active["device_pointer"]],
        [[1048576, 16384, 1], mid_out["device_pointer"]],
        "active split physical slice",
    )


def parent_backend_source_evidence(binding, upstream, installed):
    """Reconcile file facts against the already externally verified image binding.

    This known block-size restriction is an identity allowance, not numerical
    approval of the parent or the SM120 attention path.
    """
    rows = [
        row
        for row in binding["python_source"]["files"]
        if row.get("path") == _PARENT_BACKEND_SOURCE
    ]
    common._same(
        rows, [_PARENT_BACKEND_BINDING_ROW], "complete parent backend binding row"
    )
    for actual, prefix in ((upstream, "expected"), (installed, "observed")):
        common._same(
            actual,
            {
                "bytes": _PARENT_BACKEND_BINDING_ROW[prefix + "_bytes"],
                "sha256": _PARENT_BACKEND_BINDING_ROW[prefix + "_sha256"],
            },
            "parent backend " + prefix + " source",
        )
    return {
        "image_binding_sha256": layer_probe.freezer.REFERENCE_BINDING_SHA256,
        "binding_row": dict(rows[0]),
        "upstream": dict(upstream),
        "installed": dict(installed),
        "attention_patch_qualification": "pending",
        "numerical_approval": False,
        "scope": "known installed parent backend identity only; restricts supported block sizes to 64",
        "diff_artifact": "parent-backend-source.diff",
    }


def _source_files(args, site=None, binding=None):
    """Known source-byte pins; not an attestation that a DSO used these files."""
    files = {
        Path(__file__).resolve().parent / name: digest
        for name, digest in _HELPERS.items()
    }
    for root, pins in (
        (args.vllm_source, {**_VLLM, **_VLLM_NATIVE}),
        (args.flashinfer_source, {**_FLASHINFER, **_FLASHINFER_NATIVE}),
        (args.deepgemm_source, _DEEPGEMM),
    ):
        files.update({root / name: digest for name, digest in pins.items()})
    files.update(
        {
            getattr(args, root) / name: digest
            for root, name, digest in _LICENSES.values()
        }
    )
    if site is not None:
        if binding is None:
            raise common.QkvProbeError(
                "installed source admission requires verified image binding"
            )
        facts = [
            {
                "bytes": (root / _PARENT_BACKEND_SOURCE).stat().st_size,
                "sha256": aot.file_sha256(root / _PARENT_BACKEND_SOURCE),
            }
            for root in (args.vllm_source, site)
        ]
        parent_backend_source_evidence(binding, *facts)
        installed = {**_INSTALLED_VLLM, **_FLASHINFER}
        files.update({site / name: digest for name, digest in installed.items()})
        files.update(
            {
                site / "flashinfer/data" / name: digest
                for name, digest in _FLASHINFER_NATIVE.items()
            }
        )
        native_header = (
            "deep_gemm/include/deep_gemm/impls/sm120_fp8_paged_mqa_logits.cuh"
        )
        files[site / "vllm/third_party" / native_header] = _DEEPGEMM[native_header]
    for path, digest in files.items():
        if not path.is_file() or path.is_symlink():
            raise common.QkvProbeError(
                "pinned source is not a regular file: " + str(path)
            )
        common._same(aot.file_sha256(path), digest, "pinned source " + str(path))
    return {str(path): digest for path, digest in files.items()}


def _loaded_libraries(site, binding):
    # Only file-backed mappings, not guessed dlopen paths or an invented DSO pin.
    mappings = set()
    maps = Path("/proc/self/maps").read_text()
    for line in maps.splitlines():
        fields = line.split(maxsplit=5)
        if len(fields) == 6 and fields[5].startswith("/"):
            mappings.add(fields[5])
    expected = {
        site / row["path"]: row["sha256"]
        for row in binding["native_artifacts"]
        if row["path"]
        in {
            "vllm/_C_stable_libtorch.abi3.so",
            "vllm/third_party/deep_gemm/_C.cpython-312-aarch64-linux-gnu.so",
        }
    }
    for name, raw in layer_probe.kw.mapped_library_paths(maps).items():
        directory = "torch/lib" if name == "libtorch_cuda.so" else "nvidia/cu13/lib"
        path = (site / directory / name).resolve(strict=True)
        common._same(
            str(Path(raw).resolve(strict=True)), str(path), "actual vendor DSO path"
        )
        expected[path] = layer_probe.kw._LIBRARIES[name]
    actual = {}
    for path, digest in expected.items():
        path = path.resolve(strict=True)
        if str(path) not in mappings:
            raise common.QkvProbeError(
                "required native library is not mapped: " + str(path)
            )
        common._same(aot.file_sha256(path), digest, "mapped native library hash")
        actual[str(path)] = {
            "bytes": path.stat().st_size,
            "sha256": digest,
            "identity": "externally-pinned-file",
        }
    mla = [Path(name) for name in mappings if Path(name).name == "sparse_mla_sm120.so"]
    if len(mla) != 1 or not mla[0].is_file():
        raise common.QkvProbeError("expected one actual mapped sparse_mla_sm120.so")
    path = mla[0].resolve(strict=True)
    actual[str(path)] = {
        "bytes": path.stat().st_size,
        "sha256": aot.file_sha256(path),
        "identity": "observed-mapped-file; external-build-attestation-pending",
    }
    return actual


def _worker(args):
    text = layer_probe._validated_metadata(args)
    initial_source = aot.file_sha256(Path(__file__))
    _source_files(args)
    for name, relative in (
        ("DG_JIT_CACHE_DIR", "deepgemm-cache"),
        ("TRITON_CACHE_DIR", "triton-cache"),
    ):
        cache = args.output / relative
        common._same(os.environ.get(name), str(cache), "fresh compiler cache " + name)
        if cache.is_symlink() or not cache.is_dir() or any(cache.iterdir()):
            raise common.QkvProbeError(
                "sparse MLA requires empty fresh compiler caches"
            )
    aot.require_git_revision(
        args.vllm_source, layer_probe.freezer.VLLM_REVISION, "vLLM"
    )
    aot.require_git_revision(
        args.deepgemm_source, common._DEEPGEMM_REVISION, "DeepGEMM"
    )
    # FlashInfer's pinned archive need not contain .git: individual file pins above
    # are the byte authority. Never infer its revision from a local directory name.
    for name in ("CUBLASLT_LOG_LEVEL", "CUBLASLT_LOG_MASK", "CUBLASLT_LOG_FILE"):
        if name in os.environ:
            raise common.QkvProbeError(
                "detailed Lt logger is forbidden in this diagnostic"
            )
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))
    import flashinfer
    import full_model_reference as full
    import layer_forward_probe as forward
    import layer_load_probe as load
    import reference_profile
    import torch
    import triton
    import verify_resident_operand_oracle as operands
    import vllm
    from bridge_fixture import capture_official as official
    from flashinfer.mla import _sparse_mla_sm120 as sparse
    from vllm.model_executor.layers import sparse_attn_indexer as indexer
    from vllm.model_executor.model_loader.utils import process_weights_after_loading
    from vllm.models.deepseek_v32.attention import DeepseekV32Attention
    from vllm.models.deepseek_v32.nvidia.model import DeepseekV32DecoderLayer
    from vllm.v1.attention.backends.mla import flashinfer_mla_sparse_sm120 as backend

    common._same(
        torch.version.git_version,
        "cf30153c4c131c8164ee7798e5022d810682e2cb",
        "Torch revision",
    )
    common._same(
        [triton.__version__, flashinfer.__version__],
        ["3.7.1", "0.6.17"],
        "compiler/FlashInfer versions",
    )
    site = Path(vllm.__file__).resolve(strict=True).parent.parent
    common._same(
        str(Path(flashinfer.__file__).resolve(strict=True).parent.parent),
        str(site),
        "FlashInfer install root",
    )
    binding = official.verify_reference_installation(args.image_binding, site_root=site)
    _source_files(args, site, binding)
    upstream = (args.vllm_source / query._BACKEND_SOURCE).read_bytes()
    installed = (site / query._BACKEND_SOURCE).read_bytes()
    reconciliation = query.backend_source_evidence(
        binding,
        {"bytes": len(upstream), "sha256": aot.sha256(upstream)},
        {"bytes": len(installed), "sha256": aot.sha256(installed)},
    )
    reconciliation["scope"] = (
        "known installed backend identity; this hooks its attention chain but does not qualify the patch"
    )
    source_artifacts = {}
    diff = "".join(
        difflib.unified_diff(
            upstream.decode().splitlines(keepends=True),
            installed.decode().splitlines(keepends=True),
            fromfile="upstream/backend.py",
            tofile="installed/backend.py",
        )
    ).encode()
    parent_upstream = (args.vllm_source / _PARENT_BACKEND_SOURCE).read_bytes()
    parent_installed = (site / _PARENT_BACKEND_SOURCE).read_bytes()
    parent_reconciliation = parent_backend_source_evidence(
        binding,
        {"bytes": len(parent_upstream), "sha256": aot.sha256(parent_upstream)},
        {"bytes": len(parent_installed), "sha256": aot.sha256(parent_installed)},
    )
    payloads = {
        "sm120-backend-source.diff": diff,
        "parent-backend-source.diff": "".join(
            difflib.unified_diff(
                parent_upstream.decode().splitlines(keepends=True),
                parent_installed.decode().splitlines(keepends=True),
                fromfile="upstream/" + _PARENT_BACKEND_SOURCE,
                tofile="installed/" + _PARENT_BACKEND_SOURCE,
            )
        ).encode(),
        **{
            name: (getattr(args, root) / relative).read_bytes()
            for name, (root, relative, _) in _LICENSES.items()
        },
    }
    for name, payload in payloads.items():
        with (args.output / name).open("xb") as stream:
            stream.write(payload)
        source_artifacts[name] = aot.artifact_receipt(name, name, args.output)
    del payloads, upstream, installed, parent_upstream, parent_installed
    finalizer = operands._finalizer_source(
        args.vllm_source, site, process_weights_after_loading
    )
    callables = {}
    installed_pins = {**_INSTALLED_VLLM, **_FLASHINFER}
    for role, function in (
        ("indexer", indexer.sparse_attn_indexer),
        ("paged_mqa_logits", indexer.fp8_fp4_paged_mqa_logits),
        ("mla_runner", sparse._SparseMlaDecodeDsv3Runner.forward),
        ("backend_forward", backend.FlashInferMLASparseSM120Impl.forward_mqa),
        ("physical_index_conversion", backend.triton_convert_req_index_to_global_index),
        ("attention_decode", DeepseekV32Attention._sparse_indexer_and_attn),
        ("layer_forward", DeepseekV32DecoderLayer.forward),
    ):
        function = inspect.unwrap(function)
        path = Path(inspect.getsourcefile(function)).resolve(strict=True)
        relative = str(path.relative_to(site))
        common._same(
            aot.file_sha256(path),
            installed_pins.get(relative),
            "actual callable " + role,
        )
        callables[role] = {
            "module": function.__module__,
            "qualname": function.__qualname__,
            "file": relative,
            "file_sha256": installed_pins[relative],
            "function_sha256": aot.sha256(inspect.getsource(function).encode()),
        }

    def capture(role, value):
        metadata = _checked(value, role)
        # Serializing this logical view, never its untyped_storage(), is essential:
        # mid_lse/active_mid_out share an approximately 394 MiB global allocation.
        raw = query._logical_bytes(value.detach().contiguous().cpu(), torch)
        with (args.output / (role + ".bin")).open("xb") as stream:
            stream.write(raw)
        return {
            "tensor": metadata,
            "artifact": aot.artifact_receipt(role, role + ".bin", args.output),
        }

    torch.cuda.set_device(0)
    properties = torch.cuda.get_device_properties(0)
    common._same(
        [properties.major, properties.minor, properties.multi_processor_count],
        [12, 1, 48],
        "SM121 device",
    )
    config = forward._make_vllm_config(args.model_root, 128, 64)
    with operands._verified_package(args.package, args.expected_model_root_sha256) as (
        package,
        read_view,
    ):
        selected = common.qkv_package_inputs(package)
        common._same(
            package["plan"]["identity"]["source_layout_sha256"],
            layer_probe.freezer.SOURCE_LAYOUT_SHA256,
            "Package source identity",
        )
        layer_views = [
            row
            for row in package["views"]
            if row["view_id"].startswith("resident.layer.0.")
        ]
        common._same(len(layer_views), 21, "published layer0 operand count")
        rope_views = [
            row
            for row in package["views"]
            if row["view_id"] == "resident.rope.cos_sin_cache"
        ]
        if len(rope_views) != 1:
            raise common.QkvProbeError("Package must contain the shared RoPE prefix")
        for key, expected in {
            "dtype": "bf16",
            "element_bytes": 2,
            "shape": [128, 64],
            "element_strides": [64, 1],
            "bytes": 16384,
            "length": 16384,
        }.items():
            common._same(rope_views[0][key], expected, "Package RoPE " + key)
        comparisons = []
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
            torch.cuda.reset_peak_memory_stats()
            topk = torch.empty((128, 2048), dtype=torch.int32, device="cuda")
            embedding = forward._read_tensor_row(
                args.model_root, "model.embed_tokens.weight", 42
            ).to(device="cuda", dtype=config.model_config.dtype)
            embedding_raw = read_view(
                selected["embedding"]["view_id"], offset=42 * 12288, length=12288
            )
            common._same(
                aot.sha256(
                    query._logical_bytes(embedding.detach().contiguous().cpu(), torch)
                ),
                aot.sha256(embedding_raw),
                "Package token42 embedding row",
            )
            global_comparisons = {
                "embedding": {
                    "view_id": selected["embedding"]["view_id"],
                    "byte_offset": 42 * 12288,
                    "bytes": 12288,
                    "sha256": aot.sha256(embedding_raw),
                    "byte_exact": True,
                }
            }
            del embedding_raw
            embedding_receipt = forward._tensor_receipt(embedding)
            with forward._loaded_layer(args.model_root, 0, config, topk) as loaded:
                layer = loaded.module
                if (
                    type(layer) is not DeepseekV32DecoderLayer
                    or type(layer.self_attn) is not DeepseekV32Attention
                    or type(layer.self_attn.impl)
                    is not backend.FlashInferMLASparseSM120Impl
                ):
                    raise common.QkvProbeError(
                        "actual layer0 attention provider differs"
                    )
                parameters = {
                    "model.layers.0." + name: value
                    for name, value in layer.named_parameters()
                }
                try:
                    spec = operands._load_config(args.model_root)
                    for view in layer_views:
                        native_name = operands._native_parameter_name(view["view_id"])
                        # Only one Package view payload is retained at a time.
                        row = operands._compare_native_operand(
                            parameters[native_name],
                            view,
                            read_view(view["view_id"]),
                            spec,
                        )
                        comparisons.append({**row, "pack_offset": view["offset"]})
                finally:
                    parameters.clear()
                rope_raw = read_view(rope_views[0]["view_id"])
                for name in ("rotary_emb", "indexer_rope_emb"):
                    prefix = getattr(layer.self_attn, name).cos_sin_cache[:128]
                    _checked(prefix, "rope", "torch.bfloat16", [128, 64])
                    common._same(
                        aot.sha256(
                            query._logical_bytes(
                                prefix.detach().contiguous().cpu(), torch
                            )
                        ),
                        aot.sha256(rope_raw),
                        "Package actual RoPE prefix " + name,
                    )
                global_comparisons["rope"] = {
                    "view_id": rope_views[0]["view_id"],
                    "bytes": 16384,
                    "sha256": aot.sha256(rope_raw),
                    "byte_exact": True,
                    "native_objects": ["rotary_emb", "indexer_rope_emb"],
                }
                del prefix, rope_raw
                with (
                    profile.observe_norms() as norm_dispatch,
                    observe_sparse_mla(
                        torch, indexer, sparse, layer.self_attn, capture
                    ) as observed,
                ):
                    carry, execution = full._execute_layer(
                        layer, full.Carry(embedding, None), topk, config, text, 0
                    )
                validate_capture(observed, args.output)
                load_receipt = loaded.load_receipt
                observed_memory = max(
                    torch.cuda.max_memory_allocated(),
                    torch.cuda.max_memory_reserved(),
                    load._rss_bytes(),
                )
                if observed_memory > 96 * 1024**3:
                    raise common.QkvProbeError(
                        "sparse diagnostic exceeded allocator/RSS ceiling"
                    )
                del carry
            del loaded, layer, embedding, topk
            libraries = _loaded_libraries(site, binding)
            identity = profile.identity
        package_verification = package["verification"]
        # The retained Pack FD is still open here, after native cleanup/profile exit.
    layer_probe._validated_metadata(args)
    sources = _source_files(args, site, binding)
    official.verify_reference_installation(args.image_binding, site_root=site)
    for path, row in libraries.items():
        common._same(
            [Path(path).stat().st_size, aot.file_sha256(Path(path))],
            [row["bytes"], row["sha256"]],
            "unchanged loaded DSO",
        )
    common._same(aot.file_sha256(Path(__file__)), initial_source, "unchanged producer")
    common._json(
        args.output / "worker.json",
        {
            "worker_execution_completed": True,
            "measurement_completed": False,
            "parity_verified": False,
            "full_layer_qualified": False,
            "full_model": False,
            "unhooked_chain": False,
            "aot_bundle": False,
            "multi_kv_qualified": False,
            "nonshortcut_topk_qualified": False,
            "attention_patch_qualification": "pending",
            "scope": "official source-reference layer0 token42 position0; original three calls only; Package operands compared before the same forward",
            "diagnostic_perturbation": "synchronized logical-view copies; no math/input/output replacement",
            "layer_id": 0,
            "token_id": 42,
            "position": 0,
            "max_positions": 128,
            "block_size": 64,
            "physical_cache_pages": 1,
            "target": {
                "model_id": layer_probe.freezer.MODEL_ID,
                "revision": layer_probe.freezer.MODEL_REVISION,
                "config_sha256": layer_probe.freezer.CONFIG_SHA256,
                "index_sha256": layer_probe.freezer.INDEX_SHA256,
            },
            "package_verification": package_verification,
            "package_layer_operands": comparisons,
            "package_global_prefixes": global_comparisons,
            "embedding": embedding_receipt,
            "load": load_receipt,
            "execution": execution,
            "norm_dispatch": norm_dispatch,
            "worker_reference_profile": identity,
            "finalizer": finalizer,
            "observation": observed,
            "actual_callables": callables,
            "loaded_libraries": libraries,
            "source_files": sources,
            "source_artifacts": source_artifacts,
            "retained_compiler_caches": {
                "deepgemm": "deepgemm-cache",
                "triton": "triton-cache",
                "scope": "original offline generated files; not an AOT bundle or source-to-DSO attestation",
            },
            "backend_source_reconciliation": reconciliation,
            "parent_backend_source_reconciliation": parent_reconciliation,
            "source_revisions": {
                "vllm": layer_probe.freezer.VLLM_REVISION,
                "flashinfer": _FLASHINFER_REVISION,
                "deepgemm": common._DEEPGEMM_REVISION,
            },
            "native_metadata_pending": [
                "FlashInfer DSO-to-source/toolchain build attestation",
                "actual raw CUDA launch resources and resolved C++ heuristic when tactic=-1",
                "DeepGEMM generated logits cubin/launch ABI capture",
            ],
            "native_topk_provider": "torch.ops._C.persistent_topk; pinned _C_stable_libtorch.abi3.so",
            "helper_source_sha256": _HELPERS,
            "probe_source_sha256": initial_source,
            "observed_allocator_rss_max_bytes": observed_memory,
            "complete_uma_budget_proven": False,
        },
    )


def _publish(args, staging, source_sha):
    aot.artifact_receipt("worker", "worker.json", staging)
    receipt = json.loads((staging / "worker.json").read_bytes())
    for key, expected in {
        "worker_execution_completed": True,
        "measurement_completed": False,
        "parity_verified": False,
        "full_layer_qualified": False,
        "full_model": False,
        "unhooked_chain": False,
        "aot_bundle": False,
        "multi_kv_qualified": False,
        "nonshortcut_topk_qualified": False,
        "attention_patch_qualification": "pending",
        "layer_id": 0,
        "token_id": 42,
        "position": 0,
        "max_positions": 128,
        "block_size": 64,
        "physical_cache_pages": 1,
        "probe_source_sha256": source_sha,
        "helper_source_sha256": _HELPERS,
    }.items():
        common._same(receipt.get(key), expected, "sparse worker " + key)
    common._same(
        receipt["package_verification"]["model_index_sha256"],
        args.expected_model_root_sha256,
        "externally bound Package root",
    )
    validate_capture(receipt["observation"], staging)
    for name, row in receipt["source_artifacts"].items():
        common._same(aot.artifact_receipt(name, name, staging), row, "source artifact")
    common._same(
        aot.file_sha256(Path(__file__)), source_sha, "unchanged parent producer"
    )
    _source_files(args)
    layer_probe._validated_metadata(args)
    receipt["log_artifacts"] = [
        aot.artifact_receipt("worker_log", name, staging)
        for name in ("worker.stdout.log", "worker.stderr.log")
    ]
    receipt["measurement_completed"] = True
    common._json(staging / "measurement.json", receipt)
    aot.publish_staging_directory(staging, args.output)


def _parent(args):
    if args.output.exists() or args.output.is_symlink():
        raise common.QkvProbeError("output must be a fresh nonexistent directory")
    source_sha = aot.file_sha256(Path(__file__))
    staging = Path(
        tempfile.mkdtemp(prefix="." + args.output.name + "-", dir=args.output.parent)
    )
    (staging / "deepgemm-cache").mkdir()
    (staging / "triton-cache").mkdir()
    environment = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith(("DG_", "TRITON_", "CUBLAS_LOG", "CUBLASLT_LOG"))
    }
    environment.update(
        {
            "DG_JIT_CACHE_DIR": str(staging / "deepgemm-cache"),
            "TRITON_CACHE_DIR": str(staging / "triton-cache"),
            "DG_JIT_DEBUG": "1",
            "DG_PRINT_CONFIGS": "1",
            "DG_JIT_USE_NVRTC": "0",
            "DG_JIT_PRINT_COMPILER_COMMAND": "1",
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
        }
    )
    # Preserve FlashInfer's existing lookup: changing WORKSPACE_BASE also changes
    # the default autotune path. The mapped prebuilt DSO is recorded separately.
    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--worker",
        "--expected-model-root-sha256",
        args.expected_model_root_sha256,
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
                timeout=900,
                check=False,
            )
        if worker.returncode:
            raise common.QkvProbeError(
                f"sparse MLA worker failed: exit {worker.returncode}; retained {staging}"
            )
        _publish(args, staging, source_sha)
    except Exception as error:
        if staging.is_dir():
            common._json(
                staging / "failure.json",
                {
                    "measurement_completed": False,
                    "parity_verified": False,
                    "error": str(error),
                    "retained_directory": str(staging),
                },
            )
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in _PATH_ARGS:
        parser.add_argument("--" + name.replace("_", "-"), type=Path, required=True)
    parser.add_argument("--expected-model-root-sha256", required=True)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    try:
        for name in _PATH_ARGS:
            value = getattr(args, name)
            if value.is_symlink():
                raise common.QkvProbeError("symlink argument is forbidden: " + name)
            setattr(args, name, value.absolute())
        layer_probe._validated_metadata(args)
        _worker(args) if args.worker else _parent(args)
        return 0
    except Exception as error:  # noqa: BLE001 -- measurement failure cannot become acceptance
        print(json.dumps({"measurement_completed": False, "error": str(error)}))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
