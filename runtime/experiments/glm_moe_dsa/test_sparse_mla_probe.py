"""Host observer/file protocol tests; no CUDA or attention implementation."""

import copy
import json
import math
import os
import struct
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import sparse_mla_probe as probe


class Tensor:
    """External tensor metadata only: no simulated logits/attention arithmetic."""

    def __init__(self, shape, dtype, strides=None, *, offset=0, storage=None, scalar=1):
        self.shape = tuple(shape)
        self.dtype, self.device = dtype, "cuda:0"
        self._width = {
            "torch.uint8": 1,
            "torch.float8_e4m3fn": 1,
            "torch.bfloat16": 2,
            "torch.int32": 4,
            "torch.float32": 4,
        }[dtype]
        self._strides = tuple(
            strides or [math.prod(shape[i + 1 :]) for i in range(len(shape))]
        )
        self._offset = offset
        self._storage = storage or SimpleNamespace(
            nbytes=lambda: (offset + math.prod(shape)) * self._width,
            data_ptr=lambda: id(self) * 256,
        )
        self.scalar, self.marker = scalar, "before"

    def stride(self):
        return self._strides

    def storage_offset(self):
        return self._offset

    def untyped_storage(self):
        return self._storage

    def element_size(self):
        return self._width

    def data_ptr(self):
        return self._storage.data_ptr() + self._offset * self._width

    def item(self):
        return self.scalar

    def __getitem__(self, indices):
        shape, strides, offset = [], [], self._offset
        for size, stride, index in zip(self.shape, self._strides, indices):
            if isinstance(index, int):
                offset += index * stride
            else:
                start, end, step = index.indices(size)
                shape.append(len(range(start, end, step)))
                strides.append(stride * step)
                offset += start * stride
        result = Tensor(
            shape, self.dtype, strides, offset=offset, storage=self._storage
        )
        result.marker = self.marker
        return result


def boundary():
    events, captures = [], {}
    bf16, f32, i32, u8 = "torch.bfloat16", "torch.float32", "torch.int32", "torch.uint8"
    scratch = SimpleNamespace(nbytes=lambda: 413138944, data_ptr=lambda: 0x100000000)
    values = {
        "index_q": Tensor([1, 1, 32, 128], "torch.float8_e4m3fn"),
        "index_cache": Tensor([1, 64, 1, 132], u8),
        "weights": Tensor([1, 32], f32),
        "lengths": Tensor([1, 1], i32),
        "block_table": Tensor([1, 1], i32, scalar=0),
        "schedule": Tensor([49, 2], i32),
        "logits": Tensor(
            [1, 128],
            f32,
            [256, 1],
            storage=SimpleNamespace(nbytes=lambda: 1024, data_ptr=lambda: 0x200000000),
        ),
        "topk": Tensor([1, 2048], i32),
        "topk_workspace": Tensor([1048576], u8),
        "query": Tensor([1, 64, 576], bf16),
        "kv_cache": Tensor([1, 1, 64, 656], u8),
        "physical_indices": Tensor([1, 2048], i32),
        "valid_lengths": Tensor([1], i32),
        "mid_out": Tensor([1, 64, 32, 512], bf16, storage=scratch),
        "mid_lse": Tensor([1, 64, 32], f32, offset=524288, storage=scratch),
        "output": Tensor([1, 64, 512], bf16),
        "out_lse": Tensor([1, 64], f32),
    }

    def logits(
        q,
        kv_cache,
        weights,
        context_lens,
        block_tables,
        schedule_metadata,
        max_model_len,
        clean_logits,
        indices=None,
    ):
        events.append("logits")
        values["logits"].marker = "original-logits"
        return values["logits"]

    def topk(*args, **kwargs):
        events.append("topk")
        values["topk"].marker = "original-topk"

    class _SparseMlaDecodeDsv3Runner:
        model_type = 2

        def forward(self, inputs, tactic=-1, do_preparation=False, **kwargs):
            events.append("mla")
            for name in ("mid_out", "mid_lse", "output", "out_lse"):
                values[name].marker = "original-mla"
            return inputs[4]

    _SparseMlaDecodeDsv3Runner.__module__ = "flashinfer.mla._sparse_mla_sm120"
    indexer = SimpleNamespace(fp8_fp4_paged_mqa_logits=logits)
    sparse = SimpleNamespace(_SparseMlaDecodeDsv3Runner=_SparseMlaDecodeDsv3Runner)
    torch = SimpleNamespace(
        ops=SimpleNamespace(_C=SimpleNamespace(persistent_topk=topk)),
        cuda=SimpleNamespace(
            synchronize=lambda: None,
            current_stream=lambda: SimpleNamespace(cuda_stream=7),
        ),
    )
    provider = type(
        "FlashInferMLASparseSM120Impl", (), dict(probe.query._BACKEND_GEOMETRY)
    )
    provider.__module__ = probe.query._BACKEND_MODULE
    provider.scale = 0.0625
    attention = SimpleNamespace(impl=provider(), _fp8_query=False)

    def capture(role, value):
        captures[role] = {
            "tensor": probe.layer_probe._tensor(value),
            "marker": value.marker,
        }
        return captures[role]

    def execute(*, tactic=-1, do_preparation=False):
        result = indexer.fp8_fp4_paged_mqa_logits(
            (values["index_q"], None),
            values["index_cache"],
            values["weights"],
            values["lengths"],
            values["block_table"],
            values["schedule"],
            max_model_len=128,
            clean_logits=False,
            indices=None,
        )
        topk_result = torch.ops._C.persistent_topk(
            result,
            values["lengths"],
            values["topk"],
            values["topk_workspace"],
            2048,
            128,
        )
        inputs = [
            values[name]
            for name in (
                "query",
                "physical_indices",
                "mid_out",
                "mid_lse",
                "output",
                "out_lse",
                "valid_lengths",
            )
        ] + [None]
        output = sparse._SparseMlaDecodeDsv3Runner().forward(
            inputs,
            tactic=tactic,
            do_preparation=do_preparation,
            sm_scale=0.0625,
            kv_cache=values["kv_cache"],
        )
        return result, topk_result, output

    return torch, indexer, sparse, attention, capture, execute, values, events, captures


class SparseMlaProbeTest(unittest.TestCase):
    def test_failed_child_retains_fresh_compiler_caches_without_foreign_overrides(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            args = SimpleNamespace(
                **{name: root / name for name in probe._PATH_ARGS},
                expected_model_root_sha256="1" * 64,
            )
            retained = []

            def child(command, **kwargs):
                staging = Path(command[command.index("--output") + 1])
                retained.append(staging)
                environment = kwargs["env"]
                for key in ("DG_NUM_SMS", "TRITON_PTXAS_PATH", "TRITON_ALWAYS_COMPILE"):
                    self.assertFalse(
                        key in environment, "unexpected compiler override: " + key
                    )
                self.assertEqual(environment["DG_JIT_USE_NVRTC"], "0")
                for key, name in (
                    ("DG_JIT_CACHE_DIR", "deepgemm-cache"),
                    ("TRITON_CACHE_DIR", "triton-cache"),
                ):
                    cache = staging / name
                    self.assertEqual(environment[key], str(cache))
                    self.assertTrue(cache.is_dir())
                    self.assertEqual(list(cache.iterdir()), [])
                    (cache / "host-only.generated").write_bytes(
                        b"external compiler fixture, not executable"
                    )
                return SimpleNamespace(returncode=3)

            with (
                patch.dict(
                    os.environ,
                    {
                        "DG_NUM_SMS": "1",
                        "DG_JIT_USE_NVRTC": "1",
                        "TRITON_PTXAS_PATH": "/foreign/ptxas",
                        "TRITON_ALWAYS_COMPILE": "1",
                    },
                    clear=True,
                ),
                patch.object(probe.subprocess, "run", side_effect=child),
                self.assertRaisesRegex(RuntimeError, "worker failed"),
            ):
                probe._parent(args)
            self.assertFalse(args.output.exists())
            self.assertTrue(
                (retained[0] / "deepgemm-cache/host-only.generated").is_file()
            )
            self.assertTrue(
                (retained[0] / "triton-cache/host-only.generated").is_file()
            )
            self.assertIs(
                json.loads((retained[0] / "failure.json").read_bytes())[
                    "measurement_completed"
                ],
                False,
            )

    def test_parent_backend_requires_the_complete_external_binding_and_both_file_facts(
        self,
    ):
        path = (
            Path(__file__).resolve().parents[3]
            / "reports/glm53-753b-vllm-reference-image.json"
        )
        self.assertEqual(
            probe.aot.file_sha256(path),
            probe.layer_probe.freezer.REFERENCE_BINDING_SHA256,
        )
        binding = json.loads(path.read_bytes())
        upstream = {
            "bytes": 19606,
            "sha256": "5ce315805e3acc75256126256d7d12b92f990f9f9aa06d24cf2b9f40759f6b77",
        }
        installed = {
            "bytes": 19601,
            "sha256": "13834fa765e997d41f3955182e48e98555893b203c05d25341da62669e7f1b5c",
        }
        result = probe.parent_backend_source_evidence(binding, upstream, installed)
        self.assertEqual(result["attention_patch_qualification"], "pending")
        self.assertIs(result["numerical_approval"], False)
        self.assertEqual(result["diff_artifact"], "parent-backend-source.diff")
        relative = "vllm/v1/attention/backends/mla/flashinfer_mla_sparse.py"
        for field, value in (
            ("reason", "unknown-change"),
            ("observed_bytes", 19606),
            ("observed_sha256", upstream["sha256"]),
            ("expected_bytes", 19601),
            ("expected_sha256", installed["sha256"]),
            ("status", "equal"),
            ("missing", None),
            ("duplicate", None),
        ):
            with self.subTest(field=field):
                changed = copy.deepcopy(binding)
                rows = changed["python_source"]["files"]
                row = next(item for item in rows if item["path"] == relative)
                if field == "missing":
                    rows.remove(row)
                elif field == "duplicate":
                    rows.append(dict(row))
                else:
                    row[field] = value
                with self.assertRaises(RuntimeError):
                    probe.parent_backend_source_evidence(changed, upstream, installed)
        for which, key in (
            ("upstream", "bytes"),
            ("upstream", "sha256"),
            ("installed", "bytes"),
            ("installed", "sha256"),
        ):
            with self.subTest(which=which, key=key):
                left, right = dict(upstream), dict(installed)
                (left if which == "upstream" else right)[key] = (
                    0 if key == "bytes" else "0" * 64
                )
                with self.assertRaises(RuntimeError):
                    probe.parent_backend_source_evidence(binding, left, right)

    def test_unknown_geometry_repeated_calls_and_native_failure_restore_every_hook(
        self,
    ):
        for case in (
            "length2",
            "model",
            "scratch",
            "duplicate",
            "preparation",
            "tactic",
            "native-error",
        ):
            with self.subTest(case=case):
                (
                    torch,
                    indexer,
                    sparse,
                    attention,
                    capture,
                    execute,
                    values,
                    events,
                    _,
                ) = boundary()
                if case == "length2":
                    values["lengths"].scalar = 2
                elif case == "model":
                    sparse._SparseMlaDecodeDsv3Runner.model_type = 1
                elif case == "scratch":
                    values["mid_out"].shape = (1, 64, 16, 512)
                elif case == "native-error":

                    def failed(*args, **kwargs):
                        raise RuntimeError("external launch failure")

                    sparse._SparseMlaDecodeDsv3Runner.forward = failed
                originals = (
                    indexer.fp8_fp4_paged_mqa_logits,
                    torch.ops._C.persistent_topk,
                    sparse._SparseMlaDecodeDsv3Runner.forward,
                )
                with (
                    self.assertRaises(RuntimeError),
                    probe.observe_sparse_mla(
                        torch, indexer, sparse, attention, capture
                    ),
                ):
                    execute(
                        tactic=33 if case == "tactic" else -1,
                        do_preparation=case == "preparation",
                    )
                    if case == "duplicate":
                        execute()
                self.assertEqual(
                    (
                        indexer.fp8_fp4_paged_mqa_logits,
                        torch.ops._C.persistent_topk,
                        sparse._SparseMlaDecodeDsv3Runner.forward,
                    ),
                    originals,
                )
                self.assertLessEqual(events.count("logits"), 1)
                self.assertLessEqual(events.count("mla"), 1)

    def test_changed_backend_scale_is_rejected_without_calling_mla(self):
        (
            torch,
            indexer,
            sparse,
            attention,
            capture,
            execute,
            _,
            events,
            _,
        ) = boundary()
        attention.impl.scale = 0.125
        originals = (
            indexer.fp8_fp4_paged_mqa_logits,
            torch.ops._C.persistent_topk,
            sparse._SparseMlaDecodeDsv3Runner.forward,
        )
        with (
            self.assertRaisesRegex(RuntimeError, "MLA scale"),
            probe.observe_sparse_mla(torch, indexer, sparse, attention, capture),
        ):
            execute()
        self.assertEqual(events, ["logits", "topk"])
        self.assertEqual(
            (
                indexer.fp8_fp4_paged_mqa_logits,
                torch.ops._C.persistent_topk,
                sparse._SparseMlaDecodeDsv3Runner.forward,
            ),
            originals,
        )

    def test_original_results_are_preserved_and_only_defined_scratch_is_captured(self):
        (
            torch,
            indexer,
            sparse,
            attention,
            capture,
            execute,
            values,
            events,
            captures,
        ) = boundary()
        originals = (
            indexer.fp8_fp4_paged_mqa_logits,
            torch.ops._C.persistent_topk,
            sparse._SparseMlaDecodeDsv3Runner.forward,
        )
        with probe.observe_sparse_mla(
            torch, indexer, sparse, attention, capture
        ) as result:
            logits, topk, output = execute()
            self.assertIs(logits, values["logits"])
            self.assertIsNone(topk)
            self.assertIs(output, values["output"])
        self.assertEqual(events, ["logits", "topk", "mla"])
        self.assertEqual(result["call_order"], events)
        self.assertEqual(
            result["calls"]["topk"]["arguments"]["lengths"]["device_pointer"],
            captures["lengths"]["tensor"]["device_pointer"],
        )
        self.assertEqual(
            result["calls"]["logits"]["arguments"]["schedule"]["element_strides"],
            [2, 1],
        )
        self.assertEqual(captures["valid_logits"]["tensor"]["shape"], [1, 1])
        self.assertEqual(captures["active_mid_out"]["tensor"]["shape"], [1, 64, 512])
        self.assertEqual(captures["active_mid_out"]["marker"], "original-mla")
        self.assertNotIn("mid_out", captures)
        self.assertNotIn("topk_workspace", captures)
        self.assertEqual(
            (
                indexer.fp8_fp4_paged_mqa_logits,
                torch.ops._C.persistent_topk,
                sparse._SparseMlaDecodeDsv3Runner.forward,
            ),
            originals,
        )

    def test_raw_validation_keeps_singleton_shortcut_and_defined_scratch_scope(self):
        torch, indexer, sparse, attention, _, execute, _, _, _ = boundary()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)

            def capture(role, value):
                payload = bytes(math.prod(value.shape) * value.element_size())
                if role in ("lengths", "valid_lengths"):
                    payload = struct.pack("<i", 1)
                elif role in ("topk", "physical_indices"):
                    payload = struct.pack("<i", 0) + struct.pack("<i", -1) * 2047
                elif role == "mid_lse":
                    payload = (
                        struct.pack("<f", 0) + struct.pack("<f", -1e30) * 31
                    ) * 64
                (root / (role + ".bin")).write_bytes(payload)
                return {
                    "tensor": probe.layer_probe._tensor(value),
                    "artifact": probe.aot.artifact_receipt(role, role + ".bin", root),
                }

            with probe.observe_sparse_mla(
                torch, indexer, sparse, attention, capture
            ) as observed:
                execute()
            probe.validate_capture(observed, root)
            self.assertEqual((root / "valid_logits.bin").stat().st_size, 4)
            self.assertEqual((root / "active_mid_out.bin").stat().st_size, 65536)
            self.assertLess(sum(path.stat().st_size for path in root.iterdir()), 300000)
            for role, malformed, refresh_hash in (
                ("physical_indices", bytes(8192), True),
                ("valid_logits", bytes(512), True),
                ("valid_logits", struct.pack("<f", float("nan")), True),
                ("output", struct.pack("<H", 0x7F80) * 32768, True),
                ("mid_lse", bytes(8192), True),
                ("weights", bytes([1]) * 128, False),
            ):
                with self.subTest(
                    role=role, bytes=len(malformed), refreshed=refresh_hash
                ):
                    path = root / (role + ".bin")
                    before = path.read_bytes()
                    original = observed["captures"][role]["artifact"]
                    path.write_bytes(malformed)
                    if refresh_hash:
                        observed["captures"][role]["artifact"] = (
                            probe.aot.artifact_receipt(role, path.name, root)
                        )
                    with self.assertRaises(RuntimeError):
                        probe.validate_capture(observed, root)
                    path.write_bytes(before)
                    observed["captures"][role]["artifact"] = original
            output_metadata = observed["captures"]["output"]["tensor"]
            before = dict(output_metadata)
            output_metadata["storage_pointer"] += 256
            output_metadata["device_pointer"] += 256
            with self.assertRaisesRegex(RuntimeError, "output"):
                probe.validate_capture(observed, root)
            output_metadata.update(before)
            (root / "valid_logits.bin").unlink()
            (root / "valid_logits.bin").symlink_to(root / "lengths.bin")
            with self.assertRaises(RuntimeError):
                probe.validate_capture(observed, root)


if __name__ == "__main__":
    unittest.main()
