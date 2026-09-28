"""Host-only checks for the M=2 sparse-attention suffix observer."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from target_batch_reference import attention_suffix as suffix


class _Storage:
    def __init__(self, size=64, pointer=4096):
        self.size, self.pointer = size, pointer

    def nbytes(self):
        return self.size

    def data_ptr(self):
        return self.pointer


class _Tensor:
    def __init__(self, shape, strides, *, dtype="torch.float32", width=4,
                 storage_bytes=None, offset=0, pointer=4096, values=None):
        self.shape, self._strides = tuple(shape), tuple(strides)
        self.dtype, self.device, self.width = dtype, "cuda:0", width
        self.offset = offset
        extent = offset + 1 + sum((size - 1) * stride
                                  for size, stride in zip(shape, strides))
        self.storage = _Storage(storage_bytes or extent * width, pointer)
        self.values = list(values or range(_product(shape)))

    def stride(self):
        return self._strides

    def storage_offset(self):
        return self.offset

    def untyped_storage(self):
        return self.storage

    def element_size(self):
        return self.width

    def data_ptr(self):
        return self.storage.pointer + self.offset * self.width

    def detach(self):
        return self

    def reshape(self, *_shape):
        return _Flat(self.values)

    def cpu(self):
        return self


class _Flat:
    def __init__(self, values):
        self.values = list(values)

    def cpu(self):
        return self

    def tolist(self):
        return list(self.values)


def _product(shape):
    result = 1
    for value in shape:
        result *= value
    return result


class AttentionSuffixTest(unittest.TestCase):
    def test_import_has_no_torch_runtime_dependency(self):
        self.assertNotIn("torch", suffix.__dict__)

    def test_metadata_accepts_real_nonplan_view_and_rejects_overlap(self):
        value = _Tensor((2, 64, 576), (36864, 576, 1),
                        dtype="torch.bfloat16", width=2)
        row = suffix._metadata(value, "query", "torch.bfloat16")
        self.assertEqual(row["shape"], [2, 64, 576])
        self.assertEqual(row["element_strides"], [36864, 576, 1])
        with self.assertRaisesRegex(suffix.AttentionSuffixError, "overlaps"):
            suffix._metadata(
                _Tensor((2, 64, 576), (1, 1, 1),
                        dtype="torch.bfloat16", width=2,
                        storage_bytes=2 * 2 * 64 * 576),
                "overlap", "torch.bfloat16")

    def test_defined_logits_excludes_both_inactive_tails(self):
        row = {
            "dtype": "torch.float32", "device": "cuda:0",
            "shape": [1, 2, 2112], "element_strides": [4224, 2112, 1],
            "storage_offset": 0, "storage_bytes": 16896, "element_bytes": 4,
        }
        capture = suffix._capture_defined_logits(
            object(), row, [b"A" * (2049 * 4), b"B" * (2050 * 4)]
        )["query_attention_logits_defined"]
        self.assertEqual(capture["shape"], [4099])
        self.assertEqual(len(capture["raw"]), 4099 * 4)
        self.assertFalse(capture["actual_view"]["inactive_tail_read"])
        with self.assertRaisesRegex(suffix.AttentionSuffixError, "byte extent"):
            suffix._capture_defined_logits(object(), row, [b"A", b"B"])

    def test_cache_delta_keeps_only_new_generated_cuda_artifacts(self):
        before = {"old/kernel.cu": (b"old", suffix.norm.sha(b"old"))}
        after = {
            **before,
            "new/kernel.cu": (b"source", suffix.norm.sha(b"source")),
            "new/kernel.cubin": (b"cubin", suffix.norm.sha(b"cubin")),
        }
        captures, evidence = suffix._cache_delta(before, after)
        self.assertEqual(len(captures), 2)
        self.assertEqual(
            {row["relative_path"] for row in evidence.values()},
            {"new/kernel.cu", "new/kernel.cubin"},
        )
        self.assertTrue(all(name.startswith("query_attention_") for name in captures))
        with self.assertRaisesRegex(suffix.AttentionSuffixError, "source/cubin"):
            suffix._cache_delta(before, {**before, "new/kernel.cu": after["new/kernel.cu"]})

    def test_cache_snapshot_rejects_symlink(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "kernel.cu").write_bytes(b"source")
            (root / "alias").symlink_to(root / "kernel.cu")
            with self.assertRaisesRegex(suffix.AttentionSuffixError, "symlink"):
                suffix._cache_snapshot(root)

    def test_topk_window_requires_complete_single_launch_trace(self):
        class Library:
            def __init__(self):
                self.path = None
                self.mirage_topk_capture_begin = _Callable(self.begin)
                self.mirage_topk_capture_end = _Callable(self.end)

            def begin(self, path):
                self.path = Path(os.fsdecode(path))
                return 0

            def end(self):
                rows = [
                    {"event": "begin", "schema_version": 1},
                    {"event": "memset", "status": 0},
                    {"event": "launch", "status": 0},
                    {"event": "end", "launches": 1, "memsets": 1, "errors": 0},
                ]
                self.path.write_text("".join(json.dumps(row) + "\n" for row in rows))
                return 0

        with tempfile.TemporaryDirectory() as directory:
            cache = Path(directory) / "deepgemm"
            cache.mkdir()
            library = Library()
            with (
                patch.dict(os.environ, {"DG_JIT_CACHE_DIR": str(cache)}),
                patch.object(suffix.ctypes, "CDLL", return_value=library),
                suffix._topk_window() as state,
            ):
                self.assertEqual(state, {})
            self.assertEqual(len(state["rows"]), 4)
            self.assertTrue(state["raw"].endswith(b"\n"))

    def test_topk_window_rejects_failed_cuda_status(self):
        class Library:
            def __init__(self):
                self.path = None
                self.mirage_topk_capture_begin = _Callable(self.begin)
                self.mirage_topk_capture_end = _Callable(self.end)

            def begin(self, path):
                self.path = Path(os.fsdecode(path))
                return 0

            def end(self):
                rows = [
                    {"event": "begin", "schema_version": 1},
                    {"event": "memset", "status": 0},
                    {"event": "launch", "status": 7},
                    {"event": "end", "launches": 1, "memsets": 1, "errors": 0},
                ]
                self.path.write_text("".join(json.dumps(row) + "\n" for row in rows))
                return 0

        with tempfile.TemporaryDirectory() as directory:
            cache = Path(directory) / "deepgemm"
            cache.mkdir()
            with (
                patch.dict(os.environ, {"DG_JIT_CACHE_DIR": str(cache)}),
                patch.object(suffix.ctypes, "CDLL", return_value=Library()),
                self.assertRaisesRegex(suffix.AttentionSuffixError, "closure"),
                suffix._topk_window(),
            ):
                pass

    def test_body_failure_restores_all_four_hooks(self):
        def logits(*_args, **_kwargs):
            return None

        def topk(*_args, **_kwargs):
            return None

        def select(*_args, **_kwargs):
            return None

        class _SparseMlaDecodeDsv3Runner:
            model_type = 2

            def forward(self, *_args, **_kwargs):
                return None

        _SparseMlaDecodeDsv3Runner.__module__ = "flashinfer.mla._sparse_mla_sm120"
        indexer = SimpleNamespace(fp8_fp4_paged_mqa_logits=logits)
        sparse = SimpleNamespace(_SparseMlaDecodeDsv3Runner=_SparseMlaDecodeDsv3Runner)
        attention_module = SimpleNamespace(sparse_attn_indexer=select)
        torch = SimpleNamespace(ops=SimpleNamespace(
            _C=SimpleNamespace(persistent_topk=topk)))
        provider = type("FlashInferMLASparseSM120Impl", (), {})
        provider.__module__ = suffix.legacy.query._BACKEND_MODULE
        layer = SimpleNamespace(self_attn=SimpleNamespace(
            impl=provider(), _fp8_query=False))
        originals = (indexer.fp8_fp4_paged_mqa_logits,
                     torch.ops._C.persistent_topk,
                     attention_module.sparse_attn_indexer,
                     _SparseMlaDecodeDsv3Runner.forward)
        with tempfile.TemporaryDirectory() as directory, patch.dict(
            os.environ, {"DG_JIT_CACHE_DIR": directory}
        ), patch.object(
            suffix, "_providers", return_value=(attention_module, sparse, indexer)
        ), patch.object(
            suffix, "_source_context", return_value={"fixed": True}
        ), self.assertRaisesRegex(RuntimeError, "body"), suffix._observer(
            SimpleNamespace(vllm_source=Path("/unused"))
        )(torch, layer):
            raise RuntimeError("body")
        self.assertEqual(
            (indexer.fp8_fp4_paged_mqa_logits,
             torch.ops._C.persistent_topk,
             attention_module.sparse_attn_indexer,
             _SparseMlaDecodeDsv3Runner.forward),
            originals,
        )


class _Callable:
    def __init__(self, function):
        object.__setattr__(self, "function", function)

    def __call__(self, *args):
        return self.function(*args)

    def __setattr__(self, _name, _value):
        # ctypes declarations are metadata only for this host fake.
        pass


if __name__ == "__main__":
    unittest.main()
