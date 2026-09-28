"""External-call protocol tests; the byte fixtures are not CUDA evidence."""

import math
import struct
import unittest
from types import SimpleNamespace

import norm_rope_probe as norm
import query_rope_probe as query
import shared_indexer_capture as shared
from nonzero_intermediates.test_observe import Tensor as MetadataTensor
from nonzero_intermediates.test_observe import boundary as full_boundary


class Tensor(MetadataTensor):
    """Only the external Tensor/view/byte-copy protocol, with no arithmetic."""

    def detach(self):
        return self

    def contiguous(self):
        return self

    def cpu(self):
        return self

    def reshape(self, *_):
        return self

    def view(self, dtype):
        if dtype != "torch.uint8":
            raise AssertionError("test byte view only")
        shape = list(self.shape) or [1]
        shape[-1] *= self.element_size()
        strides = [value * self.element_size() for value in self.stride()] or [1]
        strides[-1] = 1
        value = Tensor(
            shape,
            dtype,
            strides,
            offset=self.storage_offset() * self.element_size(),
            storage=self.untyped_storage(),
        )
        value.marker = self.marker
        return value

    def numpy(self):
        def raw():
            if self.dtype == "torch.int64":
                return struct.pack("<q", self.data)
            return bytes([len(self.marker)]) * (
                math.prod(self.shape) * self.element_size()
            )

        return SimpleNamespace(tobytes=raw)

    def __getitem__(self, indices):
        if isinstance(indices, slice):
            indices = (indices,) + (slice(None),) * (len(self.shape) - 1)
        value = super().__getitem__(indices)
        value.__class__ = Tensor
        return value


def boundary(position):
    """Literal changes from the pinned wrappers' has_indexer=False branch."""
    b = full_boundary(position)
    for arguments in (b.nargs, b.qargs):
        for value in arguments.values():
            if isinstance(value, MetadataTensor):
                value.__class__ = Tensor
    for value in b.values.values():
        value.__class__ = Tensor
    b.torch.uint8 = "torch.uint8"
    b.attention.indexer = None
    b.attention.skip_topk = False
    b.attention.topk_indices_buffer = b.nargs["topk_indices_ptr"]
    b.attention.kv_cache = b.nargs["mla_cache_ptr"]
    b.attention.rotary_emb = SimpleNamespace(cos_sin_cache=b.values["rope"])
    b.attention.q_a_layernorm = SimpleNamespace(weight=b.nargs["q_rms_norm_w_ptr"])
    b.attention.kv_a_layernorm = SimpleNamespace(weight=b.nargs["kv_rms_norm_w_ptr"])
    b.nargs.update(
        HAS_INDEXER=False,
        INDEX_K_DIM=1,
        INDEX_K_BLOCK_SIZE=1,
        index_k_ptr=Tensor([1, 1], "torch.bfloat16"),
        index_k_stride=1,
        index_k_layer_norm_w_ptr=Tensor([1], "torch.float32"),
        index_k_layer_norm_bias_ptr=Tensor([1], "torch.float32"),
        indexer_cache_ptr=Tensor([0], "torch.float8_e4m3fn"),
        indexer_cache_scale_ptr=Tensor([0], "torch.float32"),
        indexer_cache_block_size=1,
        indexer_cache_stride=1,
    )
    b.qargs.update(
        HAS_INDEXER=False,
        NUM_INDEX_Q_HEADS=1,
        INDEX_Q_HEAD_DIM=1,
        index_q_ptr=Tensor([1, 1, 1], "torch.bfloat16"),
        index_q_stride0=1,
        index_q_stride1=1,
        index_q_fp8_ptr=Tensor([1, 1, 1], "torch.float8_e4m3fn"),
        index_q_fp8_stride0=1,
        index_q_fp8_stride1=1,
        index_weights_ptr=Tensor([1, 1], "torch.float32"),
        index_weights_stride=1,
        index_weights_softmax_scale=0.0,
        index_weights_head_scale=0.0,
        index_weights_out_ptr=Tensor([1, 1], "torch.float32"),
        index_weights_out_stride=1,
    )
    b.compiled = {}
    for role, native, arguments, constants, warps in (
        ("norm", b.kernels._fused_norm_rope_kernel, b.nargs, norm._CONSTANTS, 4),
        ("query", b.kernels._fused_q_kernel, b.qargs, query._CONSTANTS, 1),
    ):
        native.fn.__name__ = (
            "_fused_norm_rope_kernel" if role == "norm" else "_fused_q_kernel"
        )
        native.arg_names = list(arguments)
        signature = {
            name: "constexpr"
            if name in constants
            else (
                "*"
                + {
                    "torch.bfloat16": "bf16",
                    "torch.float32": "fp32",
                    "torch.float8_e4m3fn": "fp8e4nv",
                    "torch.int32": "i32",
                    "torch.int64": "i64",
                }[value.dtype]
                if isinstance(value, Tensor)
                else "fp32"
                if type(value) is float
                else "i32"
            )
            for name, value in arguments.items()
        }
        meta = {
            "name": native.fn.__name__,
            "target": SimpleNamespace(backend="cuda", arch=121, warp_size=32),
            "num_warps": warps,
            "num_ctas": 1,
            "shared": 48,
            "launch_pdl": False,
            "global_scratch_size": 0,
            "profile_scratch_size": 0,
        }
        compiled = SimpleNamespace(
            name=meta["name"],
            hash="host-protocol-not-a-compiled-kernel",
            src=SimpleNamespace(
                fn=native,
                signature=signature,
                constants={
                    (i,): arguments[name]
                    for i, name in enumerate(arguments)
                    if name in constants
                },
                attrs={},
            ),
            metadata=SimpleNamespace(_asdict=lambda meta=meta: meta.copy()),
            packed_metadata=(warps, 1, 48),
            asm={"cubin": b"\x7fELFhost-protocol-only", "ptx": "host diagnostic only"},
        )
        b.compiled[role] = compiled

        def run(*args, _role=role, _compiled=compiled, **kwargs):
            b.events.append(_role)
            if _role == "norm":
                b.values["normalized_q"].marker = "actual-norm"
                b.nargs["mla_cache_ptr"].marker = "actual-cache"
            else:
                b.values["q_pe_out"].marker = "actual-rotated-q"
            return _compiled

        native.run = run

    def execute():
        b.kernels._fused_norm_rope_kernel.run(**b.nargs, grid=(4, 1), launch_pdl=False)
        b.kernels._fused_q_kernel.run(
            **b.qargs, grid=(3, 1, 32), launch_pdl=False, num_warps=1
        )
        return b.attention.impl.forward_mqa((b.values["ql_nope"], b.values["q_pe_out"]))

    b.execute = execute
    return b


def observe(b, position, capture=None):
    return shared.observe_shared_indexer(
        b.torch, b.kernels, b.attention, position, capture or b.capture
    )


def hooks(b):
    return (
        b.kernels._fused_norm_rope_kernel.run,
        b.kernels._fused_q_kernel.run,
        b.torch.cat,
    )


class SharedIndexerCaptureTest(unittest.TestCase):
    def test_changed_topk_rejected_immediately_and_wrapped_view_never_copied(self):
        b = boundary(1)
        original = b.kernels._fused_norm_rope_kernel.run

        def changed_topk(*args, **kwargs):
            result = original(*args, **kwargs)
            b.attention.topk_indices_buffer.marker = "accidental clear"
            return result

        b.kernels._fused_norm_rope_kernel.run = changed_topk
        with self.assertRaisesRegex(ValueError, "TopK"), observe(b, 1) as result:
            b.execute()
        self.assertFalse(result["completed"])
        self.assertEqual(b.events, ["norm"])

        b = boundary(1)
        bad = b.attention.topk_indices_buffer
        bad.untyped_storage().data_ptr = lambda: 2**64 - 8
        with (
            self.assertRaisesRegex(ValueError, "pointer|storage|address"),
            observe(b, 1),
        ):
            b.execute()
        self.assertFalse(b.captures)
        self.assertEqual(b.events, [])

    def test_byte_oracle_reports_exact_role_offset_and_rejects_malformed_sets(self):
        expected = {
            "normalized_q": b"\x01" * 4096,
            "mla_cache": b"\x02" * 83968,
            "q_pe_out": b"\x03" * 8192,
            "query": b"\x04" * 73728,
            "inherited_topk": b"\x05" * 8192,
        }
        self.assertTrue(
            shared.compare_shared_outputs(expected, expected, position=64)["byte_exact"]
        )
        for role, raw in expected.items():
            actual = expected.copy()
            actual[role] = raw[:7] + b"\xff" + raw[8:]
            result = shared.compare_shared_outputs(actual, expected, position=64)
            self.assertFalse(result["byte_exact"])
            self.assertEqual(
                result["first_divergence"],
                {
                    "position": 64,
                    "role": role,
                    "role_byte_offset": 7,
                    "actual_byte": 255,
                    "expected_byte": raw[7],
                },
            )
        cases = (
            {name: raw for name, raw in expected.items() if name != "query"},
            {**expected, "index_q": b"\x00"},
            {**expected, "query": expected["query"][:-1]},
            {**expected, "query": expected["query"] + b"\x00"},
            {**expected, "query": bytearray(expected["query"])},
        )
        for actual in cases:
            with self.assertRaises((ValueError, TypeError)):
                shared.compare_shared_outputs(actual, expected, position=64)
            with self.assertRaises((ValueError, TypeError)):
                shared.compare_shared_outputs(expected, actual, position=64)

    def test_records_inputs_measured_resources_and_preserves_capture_snapshots(self):
        b = boundary(64)
        meta = b.compiled["query"].metadata._asdict()
        meta["global_scratch_size"] = 512
        b.compiled["query"].metadata._asdict = lambda: meta.copy()
        with observe(b, 64) as result:
            b.execute()
            b.values["q_pe_out"].marker = "later reuse with different bytes"
        self.assertEqual(
            result["compiled"]["query"]["implicit_scratch_bytes"],
            {"global": 512, "profile": 0},
        )
        self.assertFalse(result["compiled"]["query"]["native_abi_qualified"])
        self.assertEqual(result["inputs"]["inherited_topk"]["bytes"], 8192)
        self.assertEqual(result["inputs"]["rope_row"]["bytes"], 128)
        self.assertEqual(
            result["outputs"]["mla_cache"]["tensor"]["dtype"], "torch.uint8"
        )
        self.assertEqual(
            result["outputs"]["q_pe_out"]["artifact"]["marker"], "actual-rotated-q"
        )
        b.captures["q_pe_out"]["marker"] = "mutated returned descriptor"
        self.assertEqual(
            result["outputs"]["q_pe_out"]["artifact"]["marker"], "actual-rotated-q"
        )
        self.assertEqual(
            result["inherited_topk_identity"]["object_id"],
            id(b.attention.topk_indices_buffer),
        )

    def test_caught_failure_or_forged_result_cannot_qualify_and_hooks_restore(self):
        b = boundary(1)
        original = hooks(b)
        with (
            self.assertRaisesRegex(ValueError, "failed|order|duplicate"),
            observe(b, 1) as result,
        ):
            b.execute()
            with self.assertRaises(ValueError):
                b.kernels._fused_norm_rope_kernel.run(
                    **b.nargs, grid=(4, 1), launch_pdl=False
                )
            result.update(completed=True, inherited_topk_unchanged=True)
        self.assertFalse(result["completed"])
        self.assertEqual(hooks(b), original)
        self.assertEqual(b.events, ["norm", "query", "query_concat"])

        b = boundary(1)
        original = hooks(b)

        def broken_capture(role, value):
            raise RuntimeError("external artifact copy failed")

        with (
            self.assertRaisesRegex(ValueError, "failed|order"),
            observe(b, 1, broken_capture) as result,
        ):
            with self.assertRaisesRegex(RuntimeError, "copy failed"):
                b.execute()
            result["completed"] = True
        self.assertFalse(result["completed"])
        self.assertEqual(hooks(b), original)

    def test_wrong_launch_or_changed_stream_never_reaches_affected_native_call(self):
        for overrides in (
            {"grid": (3, 1)},
            {"launch_pdl": True},
            {"warmup": True},
            {"enable_fp_fusion": False},
        ):
            with self.subTest(overrides=overrides):
                b = boundary(1)
                with self.assertRaises(ValueError), observe(b, 1):
                    b.kernels._fused_norm_rope_kernel.run(
                        **b.nargs,
                        **{"grid": (4, 1), "launch_pdl": False, **overrides},
                    )
                self.assertEqual(b.events, [])
        b = boundary(1)
        with self.assertRaisesRegex(ValueError, "stream"), observe(b, 1):
            b.kernels._fused_norm_rope_kernel.run(
                **b.nargs, grid=(4, 1), launch_pdl=False
            )
            b.torch.cuda.current_stream = lambda: SimpleNamespace(cuda_stream=8)
            b.kernels._fused_q_kernel.run(
                **b.qargs, grid=(3, 1, 32), launch_pdl=False, num_warps=1
            )
        self.assertEqual(b.events, ["norm"])

    def test_rejects_different_owners_or_broken_aliases_even_with_identical_bytes(self):
        cases = (
            (
                lambda b: b.nargs.update(
                    topk_indices_ptr=Tensor([128, 2048], "torch.int32")
                ),
                [],
            ),
            (
                lambda b: b.nargs.update(
                    kv_ptr=Tensor([1, 512], "torch.bfloat16", [2624, 1])
                ),
                [],
            ),
            (
                lambda b: b.nargs.update(
                    q_rms_norm_w_ptr=Tensor([2048], "torch.bfloat16")
                ),
                [],
            ),
            (
                lambda b: setattr(
                    b.attention, "kv_cache", Tensor([2, 64, 656], "torch.uint8")
                ),
                [],
            ),
            (
                lambda b: b.qargs.update(
                    mqa_q_fp8_ptr=Tensor([1, 64, 64], "torch.bfloat16")
                ),
                ["norm"],
            ),
        )
        for index, (mutate, expected) in enumerate(cases):
            with self.subTest(case=index):
                b = boundary(1)
                mutate(b)
                with self.assertRaises((ValueError, RuntimeError)), observe(b, 1):
                    b.execute()
                self.assertEqual(b.events, expected)

        b = boundary(1)
        with self.assertRaises((ValueError, RuntimeError)), observe(b, 1):
            b.kernels._fused_norm_rope_kernel.run(
                **b.nargs, grid=(4, 1), launch_pdl=False
            )
            b.kernels._fused_q_kernel.run(
                **b.qargs, grid=(3, 1, 32), launch_pdl=False, num_warps=1
            )
            b.attention.impl.forward_mqa(
                (
                    Tensor([1, 64, 512], "torch.bfloat16", [512, 512, 1]),
                    b.values["q_pe_out"],
                )
            )
        self.assertEqual(b.events, ["norm", "query"])

    def test_rejects_full_indexer_or_unbound_compiled_artifacts_after_actual_call(self):
        def specialization(b):
            b.compiled["norm"].src.constants[(48,)] = True

        cases = (
            specialization,
            lambda b: setattr(b.compiled["norm"].src, "fn", object()),
            lambda b: b.compiled["norm"].src.signature.update(q_c_ptr="*fp32"),
            lambda b: b.compiled["norm"].asm.update(cubin=b"not ELF"),
            lambda b: setattr(
                b.compiled["norm"].metadata._asdict()["target"], "arch", 120
            ),
        )
        for index, mutate in enumerate(cases):
            with self.subTest(case=index):
                b = boundary(1)
                mutate(b)
                original = hooks(b)
                with (
                    self.assertRaises((ValueError, RuntimeError)),
                    observe(b, 1) as result,
                ):
                    b.execute()
                self.assertEqual(hooks(b), original)
                self.assertFalse(result["completed"])
                self.assertEqual(b.events, ["norm"])

    def test_rejects_wrong_shared_branch_provider_or_geometry_before_affected_call(
        self,
    ):
        cases = (
            (lambda b: setattr(b.attention, "indexer", object()), []),
            (lambda b: setattr(b.attention, "_fp8_query", True), []),
            (lambda b: setattr(b.attention.impl, "rope_pad", 1), []),
            (lambda b: b.nargs.update(HAS_INDEXER=True), []),
            (lambda b: b.nargs.update(HAS_INDEXER=0), []),
            (lambda b: b.nargs.update(INDEX_K_DIM=128), []),
            (lambda b: b.nargs.update(slot_mapping_ptr=None), []),
            (
                lambda b: b.nargs.update(
                    indexer_cache_ptr=Tensor([1], "torch.float8_e4m3fn")
                ),
                [],
            ),
            (lambda b: setattr(b.nargs["pos_ptr"], "data", 63), []),
            (
                lambda b: b.nargs.update(
                    q_c_out_ptr=Tensor([1, 2047], "torch.bfloat16", [2624, 1])
                ),
                [],
            ),
            (lambda b: b.qargs.update(HAS_INDEXER=True), ["norm"]),
            (lambda b: b.qargs.update(QUANTIZE_MQA=True), ["norm"]),
            (lambda b: b.qargs.update(index_weights_softmax_scale=1.0), ["norm"]),
            (
                lambda b: b.qargs.update(
                    index_q_ptr=Tensor([1, 32, 128], "torch.bfloat16")
                ),
                ["norm"],
            ),
        )
        for index, (mutate, expected) in enumerate(cases):
            with self.subTest(case=index):
                b = boundary(1)
                original = hooks(b)
                mutate(b)
                with (
                    self.assertRaises((ValueError, RuntimeError)),
                    observe(b, 1) as result,
                ):
                    b.execute()
                self.assertEqual(hooks(b), original)
                self.assertEqual(b.events, expected)
                if "result" in locals():
                    self.assertFalse(result["completed"])

    def test_observes_actual_shared_calls_and_only_defined_outputs_at_p0_and_nonzero(
        self,
    ):
        for position in (0, 1, 63, 64):
            with self.subTest(position=position):
                b = boundary(position)
                original = hooks(b)
                with observe(b, position) as result:
                    self.assertIs(b.execute(), b.values["query"])
                self.assertEqual(hooks(b), original)
                self.assertEqual(b.events, ["norm", "query", "query_concat"])
                self.assertTrue(result["completed"])
                self.assertFalse(result["native_parity_verified"])
                self.assertEqual(
                    {name: row["bytes"] for name, row in result["outputs"].items()},
                    {
                        "normalized_q": 4096,
                        "mla_cache": 83968,
                        "q_pe_out": 8192,
                        "query": 73728,
                    },
                )
                self.assertTrue(result["inherited_topk_unchanged"])
                self.assertFalse(
                    {"index_q", "index_k", "adjusted_weights"}.intersection(b.captures)
                )
                self.assertEqual(result["compiled"]["norm"]["shared_memory_bytes"], 48)


if __name__ == "__main__":
    unittest.main()
