"""External-call protocol tests only: no CUDA execution or numerical oracle."""

import inspect
import json
import math
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import norm_rope_probe as norm
from nonzero_intermediates.observe import observe_nonzero
from test_norm_rope_probe import compiled_fixture as norm_compiled_fixture
from test_query_rope_probe import boundary as query_boundary
from test_query_rope_probe import compiled_fixture as query_compiled_fixture


class Tensor:
    """External metadata/view double; contains no model or kernel arithmetic."""

    def __init__(
        self, shape, dtype, strides=None, *, offset=0, storage=None, data=None
    ):
        self.shape, self.dtype, self.device = tuple(shape), dtype, "cuda:0"
        self._width = {
            "torch.int64": 8,
            "torch.int32": 4,
            "torch.float32": 4,
            "torch.bfloat16": 2,
            "torch.float8_e4m3fn": 1,
            "torch.uint8": 1,
        }[dtype]
        self._strides = tuple(
            strides or [math.prod(shape[i + 1 :]) for i in range(len(shape))]
        )
        self._offset = offset
        size = (
            offset + 1 + sum((n - 1) * s for n, s in zip(shape, self._strides))
        ) * self._width
        self._storage = storage or SimpleNamespace(
            nbytes=lambda: size, data_ptr=lambda: id(self) * 256
        )
        self.data, self.marker = data, "before"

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
        return self.data

    def tolist(self):
        return self.data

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


def boundary(position):
    """One original-call trace, represented only as external protocol objects."""
    torch, kernels, attention, _, _, old_values, qargs = query_boundary()
    events, captures = [], {}
    converted = {}
    for name, old in old_values.items():
        converted[id(old)] = Tensor(
            [1048576, 64] if name == "rope" else old.shape,
            str(old.dtype),
            old.stride(),
            offset=old.storage_offset(),
        )
    for name, value in qargs.items():
        if id(value) in converted:
            qargs[name] = converted[id(value)]
    qargs["pos_ptr"].data = position
    values = {name: converted[id(value)] for name, value in old_values.items()}
    # Actual original query receipt: empty_like preserves the singleton-axis
    # stride 160 even though this FP32 output occupies only 128 physical bytes.
    values["weights_out"]._strides = (160, 1)
    qargs["index_weights_out_stride"] = 160
    values.update(
        normalized_q=Tensor([1, 2048], "torch.bfloat16", [2624, 1]),
        index_cache=Tensor([2, 64, 1, 132], "torch.uint8"),
        mla_cache=Tensor([2, 1, 64, 656], "torch.uint8"),
        lengths=Tensor([1, 1], "torch.int32", data=position + 1),
        block_table=Tensor([1, 2], "torch.int32", data=[[0, 1]]),
        schedule=Tensor([49, 2], "torch.int32"),
        logits=Tensor([1, 128], "torch.float32", [256, 1]),
        topk_full=Tensor([128, 2048], "torch.int32"),
        physical_indices=Tensor([1, 2048], "torch.int32", data=None),
        topk_workspace=Tensor([1048576], "torch.uint8"),
        valid_lengths=Tensor([1], "torch.int32", data=position + 1),
        output=Tensor([1, 64, 512], "torch.bfloat16"),
        out_lse=Tensor([1, 64], "torch.float32"),
    )
    values["topk"] = Tensor(
        [1, 2048], "torch.int32", storage=values["topk_full"].untyped_storage()
    )
    scratch = SimpleNamespace(nbytes=lambda: 2105344, data_ptr=lambda: 0x100000000)
    values["mid_out"] = Tensor([1, 64, 32, 512], "torch.bfloat16", storage=scratch)
    values["mid_lse"] = Tensor(
        [1, 64, 32], "torch.float32", offset=524288, storage=scratch
    )
    norm_kernel, nargs, _ = norm_compiled_fixture()
    qkv = SimpleNamespace(nbytes=lambda: 5248, data_ptr=lambda: 0x200000000)
    nargs.update(
        pos_ptr=values["positions"],
        q_c_ptr=Tensor([1, 2048], "torch.bfloat16", [2624, 1], storage=qkv),
        q_rms_norm_w_ptr=Tensor([2048], "torch.bfloat16"),
        q_c_out_ptr=values["normalized_q"],
        q_c_out_stride=2624,
        kv_ptr=Tensor([1, 512], "torch.bfloat16", [2624, 1], offset=2048, storage=qkv),
        kv_rms_norm_w_ptr=Tensor([512], "torch.bfloat16"),
        kpe_ptr=Tensor([1, 64], "torch.bfloat16", [2624, 1], offset=2560, storage=qkv),
        kpe_rope_cos_sin_cache_ptr=values["rope"],
        index_k_ptr=Tensor([1, 128], "torch.bfloat16", [160, 1]),
        index_k_layer_norm_w_ptr=Tensor([128], "torch.float32"),
        index_k_layer_norm_bias_ptr=Tensor([128], "torch.float32"),
        index_k_rope_cos_sin_cache_ptr=values["rope"],
        slot_mapping_ptr=Tensor([1], "torch.int64", data=position),
        indexer_cache_ptr=Tensor(
            [2, 64, 132],
            "torch.float8_e4m3fn",
            storage=values["index_cache"].untyped_storage(),
        ),
        indexer_cache_scale_ptr=Tensor(
            [2, 64, 33],
            "torch.float32",
            storage=values["index_cache"].untyped_storage(),
        ),
        mla_cache_ptr=Tensor(
            [2, 64, 656],
            "torch.float8_e4m3fn",
            storage=values["mla_cache"].untyped_storage(),
        ),
        mla_cache_scale_ptr=Tensor([1], "torch.float32"),
        mla_cache_ds_scale_ptr=Tensor(
            [2, 64, 164], "torch.float32", storage=values["mla_cache"].untyped_storage()
        ),
        mla_cache_ds_rope_ptr=Tensor(
            [2, 64, 328],
            "torch.bfloat16",
            storage=values["mla_cache"].untyped_storage(),
        ),
        topk_indices_ptr=values["topk_full"],
    )

    def norm_fn():
        pass

    norm_fn.__signature__ = inspect.Signature(
        [
            inspect.Parameter(name, inspect.Parameter.POSITIONAL_OR_KEYWORD)
            for name in norm._ARG_NAMES
        ]
    )

    def norm_run(*args, **kwargs):
        events.append("norm")
        values["normalized_q"].marker = "native-norm"
        return norm_kernel

    def query_run(*args, **kwargs):
        events.append("query_kernel")
        for name in ("q_pe_out", "index_fp8", "weights_out"):
            values[name].marker = "native-query"
        return query_compiled_fixture(qargs)

    def cat(*args, **kwargs):
        events.append("query_concat")
        values["query"].marker = "native-cat"
        return values["query"]

    kernels._fused_norm_rope_kernel = SimpleNamespace(fn=norm_fn, run=norm_run)
    kernels._fused_q_kernel.run = query_run
    torch.cat = cat
    torch.cuda.current_stream = lambda: SimpleNamespace(cuda_stream=7)
    torch.cuda.get_device_properties = lambda device: SimpleNamespace(
        major=12, minor=1, multi_processor_count=48
    )
    attention.impl.scale = 0.0625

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
        values["logits"].marker = "native-logits"
        return values["logits"]

    def topk(*args, **kwargs):
        events.append("topk")
        values["topk"].data = [list(range(position + 1)) + [-1] * (2047 - position)]
        values["topk"].marker = "native-topk"

    class _SparseMlaDecodeDsv3Runner:
        model_type = 2

        def forward(self, inputs, tactic=-1, do_preparation=False, **kwargs):
            events.append("mla")
            for name in ("mid_out", "mid_lse", "output", "out_lse"):
                values[name].marker = "native-mla"
            return inputs[4]

    _SparseMlaDecodeDsv3Runner.__module__ = "flashinfer.mla._sparse_mla_sm120"
    indexer = SimpleNamespace(fp8_fp4_paged_mqa_logits=logits)
    sparse = SimpleNamespace(_SparseMlaDecodeDsv3Runner=_SparseMlaDecodeDsv3Runner)
    torch.ops = SimpleNamespace(_C=SimpleNamespace(persistent_topk=topk))

    def capture(role, value):
        captures[role] = {
            "marker": value.marker,
            "shape": list(value.shape),
            "bytes": math.prod(value.shape) * value.element_size(),
        }
        return captures[role]

    def execute(*, tactic=-1, do_preparation=False):
        kernels._fused_norm_rope_kernel.run(**nargs, grid=(4, 1), launch_pdl=False)
        kernels._fused_q_kernel.run(
            **qargs, grid=(3, 1, 32), launch_pdl=False, num_warps=1
        )
        index_q = Tensor(
            [1, 1, 32, 128],
            "torch.float8_e4m3fn",
            storage=values["index_fp8"].untyped_storage(),
        )
        result = indexer.fp8_fp4_paged_mqa_logits(
            (index_q, None),
            values["index_cache"],
            values["weights_out"],
            values["lengths"],
            values["block_table"],
            values["schedule"],
            128,
            False,
            None,
        )
        torch.ops._C.persistent_topk(
            result,
            values["lengths"],
            values["topk"],
            values["topk_workspace"],
            2048,
            128,
        )
        query_value = attention.impl.forward_mqa(
            (values["ql_nope"], values["q_pe_out"])
        )
        values["physical_indices"].data = values["topk"].data
        inputs = (
            [query_value]
            + [
                values[name]
                for name in (
                    "physical_indices",
                    "mid_out",
                    "mid_lse",
                    "output",
                    "out_lse",
                    "valid_lengths",
                )
            ]
            + [None]
        )
        return sparse._SparseMlaDecodeDsv3Runner().forward(
            inputs,
            tactic=tactic,
            do_preparation=do_preparation,
            sm_scale=0.0625,
            kv_cache=values["mla_cache"],
        )

    return SimpleNamespace(
        torch=torch,
        kernels=kernels,
        indexer=indexer,
        sparse=sparse,
        attention=attention,
        values=values,
        nargs=nargs,
        qargs=qargs,
        capture=capture,
        execute=execute,
        captures=captures,
        events=events,
    )


def observe(b, position, capture=None):
    return observe_nonzero(
        b.torch,
        b.kernels,
        b.indexer,
        b.sparse,
        b.attention,
        position,
        capture or b.capture,
    )


def hooks(b):
    return (
        b.kernels._fused_norm_rope_kernel.run,
        b.kernels._fused_q_kernel.run,
        b.torch.cat,
        b.indexer.fp8_fp4_paged_mqa_logits,
        b.torch.ops._C.persistent_topk,
        b.sparse._SparseMlaDecodeDsv3Runner.forward,
    )


class NonzeroObserverTest(unittest.TestCase):
    def test_rejects_positions_outside_the_three_capture_boundaries(self):
        for position in (0, 2, 62, 65, 128, True, 1.0, "1", None):
            with (
                self.subTest(position=position),
                self.assertRaises(ValueError),
                observe_nonzero(None, None, None, None, None, position, None),
            ):
                self.fail("invalid position entered the native-call seam")

    def test_captures_only_defined_regions_and_preserves_original_calls(self):
        for position, logits_bytes in ((1, 8), (63, 256), (64, 260)):
            with self.subTest(position=position):
                b = boundary(position)
                original_hooks = hooks(b)
                with observe(b, position) as metadata:
                    output = b.execute()
                    self.assertFalse(metadata["completed"])
                self.assertIs(output, b.values["output"])
                self.assertTrue(metadata["completed"])
                self.assertEqual(
                    b.events,
                    ["norm", "query_kernel", "logits", "topk", "query_concat", "mla"],
                )
                self.assertEqual(
                    {name: value["bytes"] for name, value in b.captures.items()},
                    {
                        "normalized_q": 4096,
                        "query": 73728,
                        "index_q": 4096,
                        "adjusted_weights": 128,
                        "valid_logits": logits_bytes,
                        "topk": 8192,
                        "active_mid_out": 65536,
                        "mid_lse": 8192,
                        "sparse_output": 65536,
                        "out_lse": 256,
                    },
                )
                self.assertEqual(metadata["captures"], b.captures)
                self.assertEqual(
                    metadata["calls"]["logits"]["views"]["weights"]["element_strides"],
                    [160, 1],
                )
                self.assertEqual(set(metadata["compiled_kernels"]), {"norm", "query"})
                json.dumps(metadata, allow_nan=False)
                self.assertEqual(hooks(b), original_hooks)
                self.assertEqual(
                    metadata["calls"]["norm"]["views"]["topk_indices_ptr"]["shape"],
                    [128, 2048],
                )
                for role in ("q_rope_table", "index_rope_table"):
                    self.assertEqual(
                        metadata["query_concat"]["views"][role]["shape"], [1048576, 64]
                    )
                    self.assertNotIn(role, b.captures)

    def test_provider_change_is_rejected_before_any_native_call(self):
        b = boundary(64)
        with self.assertRaises(RuntimeError), observe(b, 64):
            b.attention.impl.supports_quant_query_input = True
            b.execute()
        self.assertEqual(b.events, [])

    def test_bad_norm_input_extent_is_rejected_before_the_native_call(self):
        b = boundary(64)
        b.nargs["q_c_ptr"] = Tensor([1, 16], "torch.bfloat16", [2624, 1])
        with self.assertRaises(RuntimeError), observe(b, 64):
            b.execute()
        self.assertEqual(b.events, [])

    def test_package_prefix_shapes_cannot_substitute_for_native_reference_objects(self):
        for name, shape, dtype in (
            ("kpe_rope_cos_sin_cache_ptr", [128, 64], "torch.bfloat16"),
            ("index_k_rope_cos_sin_cache_ptr", [128, 64], "torch.bfloat16"),
            ("topk_indices_ptr", [1, 2048], "torch.int32"),
        ):
            with self.subTest(name=name):
                b = boundary(64)
                b.nargs[name] = Tensor(shape, dtype)
                with self.assertRaises(RuntimeError), observe(b, 64):
                    b.execute()
                self.assertEqual(b.events, [])

    def test_query_cannot_substitute_a_prefix_view_of_the_full_native_rope_table(self):
        for name in ("q_pe_cos_sin_ptr", "index_q_cos_sin_ptr"):
            with self.subTest(name=name):
                b = boundary(64)
                b.qargs[name] = Tensor(
                    [128, 64],
                    "torch.bfloat16",
                    storage=b.values["rope"].untyped_storage(),
                )
                with self.assertRaises(RuntimeError), observe(b, 64):
                    b.execute()
                self.assertEqual(b.events, ["norm"])

    def test_position_lengths_and_identity_pages_fail_before_the_affected_call(self):
        cases = (
            ("position", lambda b: setattr(b.nargs["pos_ptr"], "data", 0), []),
            ("slot", lambda b: setattr(b.nargs["slot_mapping_ptr"], "data", 0), []),
            (
                "logits length",
                lambda b: setattr(b.values["lengths"], "data", 64),
                ["norm", "query_kernel"],
            ),
            (
                "swapped pages",
                lambda b: setattr(b.values["block_table"], "data", [[1, 0]]),
                ["norm", "query_kernel"],
            ),
            (
                "future page",
                lambda b: setattr(b.values["block_table"], "data", [[0, 2]]),
                ["norm", "query_kernel"],
            ),
            (
                "sparse length",
                lambda b: setattr(b.values["valid_lengths"], "data", 1),
                ["norm", "query_kernel", "logits", "topk", "query_concat"],
            ),
        )
        for name, change, expected in cases:
            with self.subTest(name=name):
                b = boundary(64)
                original_hooks = hooks(b)
                change(b)
                with self.assertRaises(RuntimeError), observe(b, 64) as metadata:
                    b.execute()
                self.assertFalse(metadata["completed"])
                self.assertEqual(b.events, expected)
                self.assertEqual(hooks(b), original_hooks)

    def test_cache_views_must_alias_the_actual_norm_written_two_page_cache(self):
        for name, shape in (
            ("index_cache", [2, 64, 1, 132]),
            ("mla_cache", [2, 1, 64, 656]),
        ):
            with self.subTest(name=name):
                b = boundary(64)
                b.values[name] = Tensor(shape, "torch.uint8")
                with self.assertRaises(RuntimeError), observe(b, 64):
                    b.execute()
                self.assertNotIn("mla" if name == "mla_cache" else "logits", b.events)

    def test_capture_failure_restores_every_external_hook(self):
        roles = (
            "normalized_q",
            "index_q",
            "adjusted_weights",
            "valid_logits",
            "topk",
            "query",
            "active_mid_out",
            "mid_lse",
            "sparse_output",
            "out_lse",
        )
        for failing_role in roles:
            with self.subTest(role=failing_role):
                b = boundary(64)
                original_hooks = hooks(b)

                def capture(role, tensor, failing_role=failing_role, b=b):
                    if role == failing_role:
                        raise OSError("capture write failed")
                    return b.capture(role, tensor)

                with (
                    self.assertRaisesRegex(OSError, "capture write failed"),
                    observe(b, 64, capture) as metadata,
                ):
                    b.execute()
                self.assertFalse(metadata["completed"])
                self.assertEqual(hooks(b), original_hooks)

    def test_original_native_failures_propagate_and_restore_every_hook(self):
        for failing_call in range(6):
            b = boundary(64)
            targets = (
                (b.kernels._fused_norm_rope_kernel, "run"),
                (b.kernels._fused_q_kernel, "run"),
                (b.torch, "cat"),
                (b.indexer, "fp8_fp4_paged_mqa_logits"),
                (b.torch.ops._C, "persistent_topk"),
                (b.sparse._SparseMlaDecodeDsv3Runner, "forward"),
            )
            target, attribute = targets[failing_call]
            external = getattr(target, attribute)

            def fail(*args, **kwargs):
                raise OSError("native call failed")

            fail.__signature__ = inspect.signature(external)
            with self.subTest(call=failing_call), patch.object(target, attribute, fail):
                original_hooks = hooks(b)
                with (
                    self.assertRaisesRegex(OSError, "native call failed"),
                    observe(b, 64) as metadata,
                ):
                    b.execute()
                self.assertFalse(metadata["completed"])
                self.assertEqual(hooks(b), original_hooks)

    def test_missing_or_duplicate_forward_does_not_report_completion(self):
        for count in (0, 2):
            with self.subTest(count=count):
                b = boundary(1)
                original_hooks = hooks(b)
                with self.assertRaises(RuntimeError), observe(b, 1) as metadata:
                    for _ in range(count):
                        b.execute()
                self.assertFalse(metadata["completed"])
                self.assertEqual(hooks(b), original_hooks)

    def test_stale_future_or_bad_tail_topk_is_not_consumed_by_sparse(self):
        for column, value in ((0, 64), (64, 65), (65, 0), (2047, 0)):
            with self.subTest(column=column, value=value):
                b = boundary(64)
                original = b.torch.ops._C.persistent_topk

                def topk(
                    *args, original=original, b=b, column=column, value=value, **kwargs
                ):
                    result = original(*args, **kwargs)
                    b.values["topk"].data[0][column] = value
                    return result

                b.torch.ops._C.persistent_topk = topk
                with self.assertRaises(RuntimeError), observe(b, 64):
                    b.execute()
                self.assertNotIn("mla", b.events)

    def test_sparse_returned_object_cannot_replace_the_original_output(self):
        b = boundary(64)
        runner = b.sparse._SparseMlaDecodeDsv3Runner
        original = runner.forward

        def forward(self, inputs, **kwargs):
            original(self, inputs, **kwargs)
            return Tensor([1, 64, 512], "torch.bfloat16")

        with patch.object(runner, "forward", forward):
            original_hooks = hooks(b)
            with (
                self.assertRaisesRegex(ValueError, "replaced its output"),
                observe(b, 64) as metadata,
            ):
                b.execute()
            self.assertFalse(metadata["completed"])
            self.assertEqual(hooks(b), original_hooks)

    def test_capture_callback_and_yielded_metadata_cannot_change_admission_state(self):
        b = boundary(64)
        with observe(b, 64) as metadata:
            b.execute()
            b.captures["query"]["bytes"] = 1
            metadata.update(
                position=0, context_length=1, call_order=["invented"], captures={}
            )
        self.assertEqual(metadata["position"], 64)
        self.assertEqual(metadata["context_length"], 65)
        self.assertEqual(metadata["captures"]["query"]["bytes"], 73728)
        self.assertEqual(metadata["call_order"], b.events)

    def test_only_the_actual_pinned_sparse_tactic_and_preparation_branch_are_admitted(
        self,
    ):
        for arguments in (
            {"tactic": 1},
            {"tactic": 3},
            {"tactic": True},
            {"tactic": -1.0},
            {"do_preparation": True},
        ):
            with self.subTest(arguments=arguments):
                b = boundary(64)
                original_hooks = hooks(b)
                with self.assertRaises(ValueError), observe(b, 64) as metadata:
                    b.execute(**arguments)
                self.assertFalse(metadata["completed"])
                self.assertNotIn("mla", b.events)
                self.assertEqual(hooks(b), original_hooks)

    def test_native_stream_change_is_not_accepted_as_a_valid_capture(self):
        b = boundary(64)
        original = b.kernels._fused_norm_rope_kernel.run

        def run(*args, **kwargs):
            result = original(*args, **kwargs)
            b.torch.cuda.current_stream = lambda: SimpleNamespace(cuda_stream=9)
            return result

        b.kernels._fused_norm_rope_kernel.run = run
        original_hooks = hooks(b)
        with self.assertRaises(RuntimeError), observe(b, 64) as metadata:
            b.execute()
        self.assertEqual(b.events, ["norm"])
        self.assertFalse(metadata["completed"])
        self.assertEqual(hooks(b), original_hooks)

    def test_observed_defined_sparse_span_crosses_heads_without_copying_the_tail(self):
        b = boundary(64)
        seen = {}

        def capture(role, tensor):
            seen[role] = tensor
            return b.capture(role, tensor)

        with observe(b, 64, capture) as metadata:
            b.execute()
        active = seen["active_mid_out"]
        self.assertIs(active.untyped_storage(), b.values["mid_out"].untyped_storage())
        self.assertEqual(active.stride(), (1048576, 16384, 1))
        self.assertEqual(active.storage_offset(), 0)
        self.assertEqual(metadata["calls"]["mla"]["active_splits"], [0])
        self.assertEqual(metadata["calls"]["mla"]["candidate_windows"], 2)
        self.assertFalse(metadata["calls"]["mla"]["inactive_mid_out_defined"])
        self.assertEqual(seen["valid_logits"].shape, (1, 65))
        self.assertEqual(seen["valid_logits"].stride(), (256, 1))

    def test_malformed_compiler_identity_cannot_report_observer_completion(self):
        b = boundary(64)
        original = b.kernels._fused_q_kernel.run

        def run(*args, **kwargs):
            result = original(*args, **kwargs)
            result.src.signature["pos_ptr"] = "*i32"
            return result

        b.kernels._fused_q_kernel.run = run
        original_hooks = hooks(b)
        with self.assertRaises(RuntimeError), observe(b, 64) as metadata:
            b.execute()
        self.assertFalse(metadata["completed"])
        self.assertEqual(hooks(b), original_hooks)


if __name__ == "__main__":
    unittest.main()
