"""Host-only contracts for the M=2 Query/RoPE suffix observer."""

from __future__ import annotations

import inspect
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from target_batch_reference import query_rope_suffix as suffix


fused_q = object()


def _attention_forward(_self):
    return fused_q


class _Storage:
    def __init__(self, size, pointer):
        self.size, self.pointer = size, pointer

    def nbytes(self):
        return self.size

    def data_ptr(self):
        return self.pointer


class _Tensor:
    def __init__(self, shape, strides, *, dtype="torch.bfloat16", width=2,
                 offset=0, storage_bytes=None, pointer=4096):
        self.shape, self._strides = tuple(shape), tuple(strides)
        self.dtype, self.device, self.width = dtype, "cuda:0", width
        self.offset = offset
        extent = offset + 1 + sum((n - 1) * s for n, s in zip(shape, strides))
        self.storage = _Storage(storage_bytes or extent * width, pointer)

    def stride(self):
        return self._strides

    def storage_offset(self):
        return self.offset

    def untyped_storage(self):
        return self.storage

    def data_ptr(self):
        return self.storage.pointer + self.offset * self.width

    def element_size(self):
        return self.width

    def detach(self):
        return self

    def contiguous(self):
        return self

    def float(self):
        return self


class _Finite:
    def all(self):
        return self

    def item(self):
        return True


def _boundary():
    pointer = iter(range(4096, 4096 + 4096 * 32, 4096))

    def tensor(shape, strides, **kwargs):
        return _Tensor(shape, strides, pointer=next(pointer), **kwargs)

    values = {
        "positions": tensor((2,), (1,), dtype="torch.int64", width=8),
        "q_pe": tensor((2, 64, 64), (16384, 256, 1), offset=192, storage_bytes=65536),
        "rope": tensor((1_048_576, 64), (64, 1), storage_bytes=134217728),
        "index_q": tensor((2, 32, 128), (4096, 128, 1)),
        "q_latent": tensor((2, 64, 512), (512, 1024, 1), storage_bytes=131072),
        "q_scale": tensor((1,), (1,), dtype="torch.float32", width=4),
        "weights": tensor((2, 32), (160, 1), offset=128, storage_bytes=640),
        "q_pe_out": tensor((2, 64, 64), (4096, 64, 1)),
        "index_fp8": tensor((2, 32, 128), (4096, 128, 1),
                            dtype="torch.float8_e4m3fn", width=1),
        "adjusted": tensor((2, 32), (32, 1), dtype="torch.float32", width=4),
        "mla": tensor((2, 64, 576), (36864, 576, 1)),
    }
    events = []

    def original_cat(*args, **kwargs):
        events.append(("cat", args, kwargs))
        return values["mla"]

    torch = SimpleNamespace(
        cat=original_cat,
        _C=SimpleNamespace(_VariableFunctions=SimpleNamespace(cat=original_cat)),
        cuda=SimpleNamespace(synchronize=lambda: events.append("sync")),
    )

    class FlashInferMLASparseSM120Impl:
        num_heads = 64
        kv_lora_rank = 512
        qk_nope_head_dim = 192
        qk_rope_head_dim = 64
        kernel_qk_rope_head_dim = 64
        rope_pad = 0
        kv_cache_dtype = "fp8_ds_mla"
        supports_dense_mha_prefill = False
        supports_quant_query_input = False

        def forward_mqa(self, q):
            return torch.cat(q, dim=-1)

    FlashInferMLASparseSM120Impl.__module__ = suffix.query._BACKEND_MODULE
    attention = SimpleNamespace(
        impl=FlashInferMLASparseSM120Impl(),
        _fp8_query=False,
        rotary_emb=SimpleNamespace(cos_sin_cache=values["rope"]),
    )
    layer = SimpleNamespace(self_attn=attention)
    arguments = dict.fromkeys(suffix.query.ARGUMENT_NAMES, 0)
    arguments.update(
        pos_ptr=values["positions"],
        q_pe_ptr=values["q_pe"], q_pe_stride0=16384, q_pe_stride1=256,
        q_pe_cos_sin_ptr=values["rope"], q_pe_cos_sin_stride=64,
        index_q_ptr=values["index_q"], index_q_stride0=4096, index_q_stride1=128,
        index_q_cos_sin_ptr=values["rope"], index_q_cos_sin_stride=64,
        index_q_fp8_ptr=values["index_fp8"], index_q_fp8_stride0=4096,
        index_q_fp8_stride1=128,
        ql_nope_ptr=values["q_latent"], ql_nope_stride0=512, ql_nope_stride1=1024,
        mqa_q_fp8_ptr=values["q_pe_out"], mqa_q_fp8_stride0=4096,
        mqa_q_fp8_stride1=64, q_scale_ptr=values["q_scale"],
        q_pe_out_ptr=values["q_pe_out"], q_pe_out_stride0=4096, q_pe_out_stride1=64,
        index_weights_ptr=values["weights"], index_weights_stride=160,
        index_weights_softmax_scale=0.1, index_weights_head_scale=0.2,
        index_weights_out_ptr=values["adjusted"], index_weights_out_stride=32,
        **suffix.query._CONSTANTS,
    )

    def fn():
        pass

    fn.__signature__ = inspect.Signature([
        inspect.Parameter(name, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        for name in suffix.query.ARGUMENT_NAMES
    ])
    compiled = SimpleNamespace(asm={"cubin": b"\x7fELF-m2", "ptx": ".target sm_121a"})

    def original_run(*args, **kwargs):
        events.append(("run", args, kwargs))
        return compiled

    native = SimpleNamespace(fn=fn, run=original_run)
    return torch, layer, native, arguments, values, events, compiled


def _fake_capture(_torch, role, _value, metadata, *, storage):
    if role in suffix._ROPE_ROLES:
        return {
            role + "_" + form + "_part" + str(index): {
                "raw": b"R", "dtype": "U8", "shape": [1], "element_strides": [1],
                "actual_view": suffix._public(metadata),
            }
            for form in ("logical", "storage")
            for index in range(2)
        }
    result = {
        role + "_logical": {
            "raw": b"L", "dtype": "U8", "shape": [1], "element_strides": [1],
            "actual_view": suffix._public(metadata),
        }
    }
    if storage:
        result[role + "_storage"] = {
            "raw": b"S", "dtype": "U8", "shape": [1], "element_strides": [1],
            "actual_view": suffix._public(metadata),
        }
    return result


class QueryRopeSuffixTest(unittest.TestCase):
    def test_rope_table_is_split_without_weakening_its_complete_identity(self):
        metadata = {
            "dtype": "torch.bfloat16", "device": "cuda:0",
            "shape": [2, 64], "element_strides": [64, 1],
            "storage_offset": 0, "storage_bytes": 256, "element_bytes": 2,
        }
        with (
            patch.object(suffix, "_ROPE_BYTES", 256),
            patch.object(suffix, "_ROPE_ROWS", 2),
            patch.object(suffix, "_MAX_ARTIFACT", 128),
        ):
            parts = suffix._rope_parts(
                "query_q_rope_table", "logical", bytes(range(256)), metadata
            )
        self.assertEqual(list(parts), [
            "query_q_rope_table_logical_part0",
            "query_q_rope_table_logical_part1",
        ])
        self.assertEqual(b"".join(row["raw"] for row in parts.values()), bytes(range(256)))
        self.assertEqual([row["shape"] for row in parts.values()], [[1, 64], [1, 64]])
        self.assertEqual(
            [row["actual_view"]["byte_offset"] for row in parts.values()], [0, 128]
        )
        self.assertEqual(len({row["actual_view"]["complete_sha256"]
                              for row in parts.values()}), 1)

    def test_original_native_provider_rejects_overridden_run(self):
        class JITFunction:
            def run(self):
                return None

        native = JITFunction()
        kernels = SimpleNamespace(_fused_q_kernel=native, fused_q=fused_q)
        triton = SimpleNamespace(runtime=SimpleNamespace(jit=SimpleNamespace(
            JITFunction=JITFunction)))
        attention = type("Attention", (), {"forward": _attention_forward})()
        self.assertIs(
            suffix._original_native_kernel(triton, kernels, attention), native
        )
        native.run = lambda: None
        with self.assertRaisesRegex(suffix.QueryRopeSuffixError, "original Triton"):
            suffix._original_native_kernel(triton, kernels, attention)

    def test_scalar_capture_has_publishable_shape(self):
        value = _Tensor((), (), dtype="torch.float32", width=4)
        torch = SimpleNamespace(isfinite=lambda _value: _Finite())
        metadata = suffix._metadata(value, "torch.float32", None, "scale")
        with patch.object(suffix.norm.batch, "_raw", return_value=b"\x00" * 4):
            capture = suffix._capture_tensor(
                torch, "query_scale", value, metadata, storage=False
            )["query_scale_logical"]
        self.assertEqual((capture["shape"], capture["element_strides"]), ([1], [1]))
        self.assertEqual(capture["actual_view"]["shape"], [])

    def test_nonplan_m2_view_is_recorded_and_overlap_is_rejected(self):
        value = _Tensor((2, 64, 512), (512, 1024, 1), storage_bytes=131072)
        metadata = suffix._metadata(value, "torch.bfloat16", [2, 64, 512], "latent")
        self.assertEqual(metadata["element_strides"], [512, 1024, 1])
        with self.assertRaisesRegex(suffix.QueryRopeSuffixError, "overlaps"):
            suffix._metadata(_Tensor((2, 64, 512), (1, 1, 1), storage_bytes=131072),
                             "torch.bfloat16", [2, 64, 512], "latent")

    def test_original_m2_kernel_and_cat_are_preserved_and_closed(self):
        torch, layer, native, arguments, values, events, compiled = _boundary()
        original_run, original_cat = native.run, torch.cat
        source = {"identity": True}
        source_artifacts = {
            "query_artifact_kernel_source": (b"source", "upstream-kernels.py", "pinned"),
            "query_artifact_backend_diff": (b"diff", "backend.diff", "pinned"),
            "query_artifact_vllm_license": (b"vllm", "vllm.LICENSE", "pinned"),
            "query_artifact_triton_license": (b"triton", "triton.LICENSE", "pinned"),
        }
        compiler = {
            "metadata": {"extern_libs": {"libdevice": "/site/triton/backends/nvidia/lib/libdevice.10.bc"}},
            "implicit_scratch_bytes": {"global": 0, "profile": 0},
        }
        args = SimpleNamespace(vllm_source=Path("/unused"))
        with (
            patch.object(suffix, "_native_kernel", return_value=native),
            patch.object(suffix, "_source_context",
                         return_value=(source, source_artifacts, Path("/site"))),
            patch.object(suffix, "_capture_tensor", side_effect=_fake_capture),
            patch.object(suffix.query, "compiled_kernel_evidence", return_value=compiler),
            suffix._observer(args)(torch, layer) as extra,
        ):
            self.assertIs(
                native.run(**arguments, grid=(3, 2, 32), launch_pdl=False, num_warps=1),
                compiled,
            )
            self.assertIs(layer.self_attn.impl.forward_mqa(
                (values["q_latent"], values["q_pe_out"])), values["mla"])
        self.assertIs(native.run, original_run)
        self.assertIs(torch.cat, original_cat)
        self.assertEqual(extra["evidence"]["outputs"],
                         ["query_mla_query", "query_index_q_fp8", "query_adjusted_weights"])
        self.assertEqual(extra["evidence"]["compiler"], compiler)
        self.assertEqual(len(extra["evidence"]["artifacts"]), 6)
        self.assertTrue(all(role.startswith("query_") for role in extra["captures"]))
        for role in suffix._TENSOR_ARGUMENTS:
            if role in suffix._ROPE_ROLES:
                for form in ("logical", "storage"):
                    self.assertIn(role + "_" + form + "_part0", extra["captures"])
                    self.assertIn(role + "_" + form + "_part1", extra["captures"])
            else:
                self.assertIn(role + "_storage", extra["captures"])
        for role in (*suffix._KERNEL_OUTPUTS, "query_mla_query"):
            self.assertNotIn(role + "_storage", extra["captures"])
        self.assertFalse(extra["evidence"]["output_materialization"]
                         ["full_output_storage_read"])
        self.assertEqual(sum(event[0] == "run" for event in events if isinstance(event, tuple)), 1)

    def test_failure_restores_both_hooks(self):
        torch, layer, native, *_ = _boundary()
        original_run, original_cat = native.run, torch.cat
        args = SimpleNamespace(vllm_source=Path("/unused"))
        with (
            patch.object(suffix, "_native_kernel", return_value=native),
            patch.object(suffix, "_source_context", return_value=({}, {}, Path("/site"))),
            self.assertRaisesRegex(RuntimeError, "body"),
            suffix._observer(args)(torch, layer),
        ):
            raise RuntimeError("body")
        self.assertIs(native.run, original_run)
        self.assertIs(torch.cat, original_cat)


if __name__ == "__main__":
    unittest.main()
