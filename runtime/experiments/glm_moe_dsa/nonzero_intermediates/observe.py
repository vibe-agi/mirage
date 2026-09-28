"""Bounded, offline observation of original layer-0 calls at p=1/63/64.

This is not an executor or a numerical reference. The caller owns source/profile
admission, restored-history replay, and comparison with the frozen six states.
"""

from __future__ import annotations

import copy
import inspect
import math
from contextlib import contextmanager
from unittest.mock import patch

import norm_rope_probe as norm
import query_rope_probe as query

_ORDER = ["norm", "query_kernel", "logits", "topk", "query_concat", "mla"]
_ROLES = {
    "normalized_q",
    "query",
    "index_q",
    "adjusted_weights",
    "valid_logits",
    "topk",
    "active_mid_out",
    "mid_lse",
    "sparse_output",
    "out_lse",
}


def _view(value, dtype, shape, label, strides=None):
    result = query._checked(value, dtype, shape, label)
    expected = strides or [math.prod(shape[i + 1 :]) for i in range(len(shape))]
    norm._same(result["element_strides"], expected, label + " strides")
    return result


def _same_base(left, right, label):
    norm._same(
        [left["device_pointer"], left["storage_pointer"], left["storage_bytes"]],
        [right["device_pointer"], right["storage_pointer"], right["storage_bytes"]],
        label,
    )


def _compiled(kernel, evidence):
    return {
        **evidence,
        "cubin_sha256": query.aot.sha256(kernel.asm["cubin"]),
        "ptx_sha256": query.aot.sha256(kernel.asm["ptx"].encode()),
    }


@contextmanager
def observe_nonzero(torch, kernels, indexer, sparse, attention, position, capture):
    """Yield JSON metadata; synchronously capture ten defined logical views.

    ``capture(role, tensor)`` must read the logical tensor (not its backing
    allocation) and return a JSON artifact descriptor. It must not mutate the
    tensor. The caller runs one original layer-0 forward inside this context.
    All patches are restored on any exit. ``completed`` is not numerical parity;
    it becomes true only after every original call and observer check succeeds.
    This process-global diagnostic seam is for an isolated offline worker only.
    """
    if type(position) is not int or position not in (1, 63, 64):
        raise ValueError("nonzero capture position must be 1, 63 or 64")
    if not callable(capture):
        raise TypeError("capture must be callable")
    runner_type = sparse._SparseMlaDecodeDsv3Runner
    norm._same(
        runner_type.__module__,
        "flashinfer.mla._sparse_mla_sm120",
        "sparse runner module",
    )
    norm._same(
        runner_type.__name__, "_SparseMlaDecodeDsv3Runner", "sparse runner class"
    )
    device = torch.cuda.get_device_properties(0)
    device_facts = {
        name: getattr(device, name)
        for name in ("major", "minor", "multi_processor_count")
    }
    norm._same(
        device_facts,
        {"major": 12, "minor": 1, "multi_processor_count": 48},
        "bounded device",
    )
    native = kernels._fused_norm_rope_kernel
    original_norm, original_logits = native.run, indexer.fp8_fp4_paged_mqa_logits
    original_topk, original_forward = torch.ops._C.persistent_topk, runner_type.forward
    # Keep admission state private: changing the yielded metadata cannot alter
    # the already-checked order, offsets, lengths, or captured identities.
    metadata = {
        "schema_version": 1,
        "position": position,
        "context_length": position + 1,
        "completed": False,
    }
    order, captures, calls, compiled, query_views = [], {}, {}, {}, {}
    norm_views = {}
    actual_logits = None
    stream = None
    provider = type(attention.impl)

    def geometry():
        norm._same(type(attention.impl) is provider, True, "unchanged provider")
        norm._same(attention._fp8_query, False, "BF16 query branch")
        norm._same(
            {
                name: getattr(attention.impl, name, None)
                for name in query._BACKEND_GEOMETRY
            },
            query._BACKEND_GEOMETRY,
            "actual provider geometry",
        )
        norm._same(attention.impl.scale, 0.0625, "actual provider scale")

    def check_stream():
        actual = torch.cuda.current_stream().cuda_stream
        if type(actual) is not int or not 0 <= actual < 2**64:
            raise ValueError("invalid CUDA stream")
        if stream is not None:
            norm._same(actual, stream, "unchanged observed CUDA stream")
        return actual

    def enter(name):
        nonlocal stream
        norm._same(
            order, _ORDER[: _ORDER.index(name)], "native call order before " + name
        )
        geometry()
        current = check_stream()
        if stream is None:
            stream = current
        order.append(name)

    def save(role, value):
        if role not in _ROLES or role in captures:
            raise ValueError("unexpected or duplicate capture role: " + role)
        captures[role] = copy.deepcopy(capture(role, value))
        check_stream()

    def run_norm(*args, **kwargs):
        enter("norm")
        bound = inspect.signature(native.fn).bind(
            *args,
            **{
                name: value for name, value in kwargs.items() if name in norm._ARG_NAMES
            },
        )
        arguments = dict(bound.arguments)
        norm._same(list(arguments), norm._ARG_NAMES, "Norm source argument order")
        norm._same(list(kwargs.get("grid", ())), [4, 1], "Norm grid")
        norm._same(kwargs.get("launch_pdl"), False, "Norm PDL")
        # Original full-layer fused_norm_rope uses empty_like(q_c), preserving
        # its singleton row stride. The old isolated Package probe allocated
        # a dense [1,2048] output. Record/admit only this known scalar difference;
        # never change the actual arguments, allocation, or historical helper.
        norm._same(norm._SCALARS["q_c_out_stride"], 2048, "isolated Norm output stride")
        scalars = {**norm._SCALARS, "q_c_out_stride": 2624}
        for name, wanted in {**norm._CONSTANTS, **scalars}.items():
            norm._same(arguments[name], wanted, "Norm static argument " + name)
        for name, kind in norm._POINTER_TYPES.items():
            value = query.layer_probe._tensor(arguments[name])
            norm._same(
                [value["dtype"], value["device"]],
                [norm._TORCH_DTYPES[kind], "cuda:0"],
                "Norm pointer " + name,
            )
        for name, shape, strides in (
            ("q_c_ptr", [1, 2048], [2624, 1]),
            ("kv_ptr", [1, 512], [2624, 1]),
            ("kpe_ptr", [1, 64], [2624, 1]),
            ("index_k_ptr", [1, 128], [160, 1]),
            ("q_c_out_ptr", [1, 2048], [2624, 1]),
        ):
            norm_views[name] = _view(
                arguments[name], "torch.bfloat16", shape, name, strides
            )
        for name, dtype, shape in (
            ("pos_ptr", "torch.int64", [1]),
            ("slot_mapping_ptr", "torch.int64", [1]),
            ("q_rms_norm_w_ptr", "torch.bfloat16", [2048]),
            ("kv_rms_norm_w_ptr", "torch.bfloat16", [512]),
            ("index_k_layer_norm_w_ptr", "torch.float32", [128]),
            ("index_k_layer_norm_bias_ptr", "torch.float32", [128]),
            # Original receipt 87efa281... has full 1M-row native tables;
            # only the Package operand is a 128-row prefix. Metadata only.
            ("kpe_rope_cos_sin_cache_ptr", "torch.bfloat16", [1048576, 64]),
            ("index_k_rope_cos_sin_cache_ptr", "torch.bfloat16", [1048576, 64]),
            ("indexer_cache_ptr", "torch.float8_e4m3fn", [2, 64, 132]),
            ("indexer_cache_scale_ptr", "torch.float32", [2, 64, 33]),
            ("mla_cache_ptr", "torch.float8_e4m3fn", [2, 64, 656]),
            ("mla_cache_ds_scale_ptr", "torch.float32", [2, 64, 164]),
            ("mla_cache_ds_rope_ptr", "torch.bfloat16", [2, 64, 328]),
            # sequence_reference allocates [128,2048]; attention passes the
            # whole buffer to Norm, whose grid clears only the current row 0.
            ("topk_indices_ptr", "torch.int32", [128, 2048]),
        ):
            norm_views[name] = _view(arguments[name], dtype, shape, name)
        for left, right in (
            ("indexer_cache_ptr", "indexer_cache_scale_ptr"),
            ("mla_cache_ptr", "mla_cache_ds_scale_ptr"),
            ("mla_cache_ptr", "mla_cache_ds_rope_ptr"),
        ):
            _same_base(norm_views[left], norm_views[right], "cache reinterpretation")
        torch.cuda.synchronize()
        for name in ("pos_ptr", "slot_mapping_ptr"):
            norm._same(arguments[name].item(), position, "host/device position " + name)
        result = original_norm(*args, **kwargs)
        torch.cuda.synchronize()
        check_stream()
        with patch.object(norm, "_SCALARS", scalars):
            evidence = norm.compiled_kernel_evidence(
                result,
                arguments,
                {name: arguments[name] for name in norm._POINTER_TYPES},
                kwargs["grid"],
                kwargs["launch_pdl"],
            )
        compiled["norm"] = _compiled(result, evidence)
        save("normalized_q", arguments["q_c_out_ptr"])
        calls["norm"] = {
            "views": copy.deepcopy(norm_views),
            "grid": [4, 1],
            "launch_pdl": False,
            "actual_scalar_arguments": scalars,
        }
        return result

    def capture_query(role, value):
        description = query.layer_probe._tensor(value)
        if role == "positions":
            enter("query_kernel")
            norm._same(value.item(), position, "query host/device position")
            _same_base(description, norm_views["pos_ptr"], "same Norm/Query position")
        if role in ("q_rope_table", "index_rope_table"):
            _view(value, "torch.bfloat16", [1048576, 64], role)
            name = (
                "kpe_rope_cos_sin_cache_ptr"
                if role == "q_rope_table"
                else "index_k_rope_cos_sin_cache_ptr"
            )
            _same_base(description, norm_views[name], "same Norm/Query RoPE table")
        query_views[role] = description
        if role == "query":
            enter("query_concat")
            _view(value, "torch.bfloat16", [1, 64, 576], role)
            save(role, value)
        elif role in ("index_q_fp8", "adjusted_weights"):
            name = "index_q" if role == "index_q_fp8" else role
            _view(
                value,
                "torch.float8_e4m3fn" if name == "index_q" else "torch.float32",
                [1, 32, 128] if name == "index_q" else [1, 32],
                role,
                None if name == "index_q" else [160, 1],
            )
            save(name, value)
        return description

    def logits(*args, **kwargs):
        nonlocal actual_logits
        enter("logits")
        bound = inspect.signature(original_logits).bind(*args, **kwargs)
        bound.apply_defaults()
        arguments = bound.arguments
        norm._same(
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
            "logits arguments",
        )
        norm._same(
            [
                arguments["max_model_len"],
                arguments["clean_logits"],
                arguments["indices"],
            ],
            [128, False, None],
            "logits static branch",
        )
        q = arguments["q"]
        if type(q) is not tuple or len(q) != 2 or q[1] is not None:
            raise ValueError("expected FP8 query with folded scales")
        views = {
            "index_q": _view(q[0], "torch.float8_e4m3fn", [1, 1, 32, 128], "index_q"),
            "index_cache": _view(
                arguments["kv_cache"], "torch.uint8", [2, 64, 1, 132], "index_cache"
            ),
            "weights": _view(
                arguments["weights"], "torch.float32", [1, 32], "weights", [160, 1]
            ),
            "lengths": _view(
                arguments["context_lens"], "torch.int32", [1, 1], "lengths"
            ),
            "block_table": _view(
                arguments["block_tables"], "torch.int32", [1, 2], "block_table"
            ),
            "schedule": _view(
                arguments["schedule_metadata"], "torch.int32", [49, 2], "schedule"
            ),
        }
        _same_base(
            views["index_q"], query_views["index_q_fp8"], "actual fused index query"
        )
        _same_base(
            views["weights"], query_views["adjusted_weights"], "actual fused weights"
        )
        _same_base(
            views["index_cache"],
            norm_views["indexer_cache_ptr"],
            "actual written index cache",
        )
        torch.cuda.synchronize()
        norm._same(
            arguments["context_lens"].item(), position + 1, "logits causal length"
        )
        norm._same(
            arguments["block_tables"].tolist(), [[0, 1]], "identity two-page table"
        )
        result = original_logits(*args, **kwargs)
        torch.cuda.synchronize()
        check_stream()
        result_view = _view(result, "torch.float32", [1, 128], "logits", [256, 1])
        save("valid_logits", result[:, : position + 1])
        calls["logits"] = {
            "views": views,
            "result": result_view,
            "defined_columns": [0, position + 1],
            "max_model_len": 128,
            "clean_logits": False,
            "indices": None,
            "q_scale": None,
        }
        actual_logits = result
        return result

    def selected(value, label):
        norm._same(
            value.tolist(),
            [list(range(position + 1)) + [-1] * (2047 - position)],
            label,
        )

    def topk(*args, **kwargs):
        enter("topk")
        if len(args) != 6 or kwargs or args[0] is not actual_logits:
            raise ValueError("TopK did not consume the original logits")
        _, lengths, indices, workspace, k, max_len = args
        norm._same([k, max_len], [2048, 128], "TopK static dispatch")
        lengths_view = _view(lengths, "torch.int32", [1, 1], "TopK lengths")
        _same_base(
            lengths_view,
            calls["logits"]["views"]["lengths"],
            "same logits/TopK lengths",
        )
        indices_view = _view(indices, "torch.int32", [1, 2048], "TopK indices")
        _same_base(
            indices_view, norm_views["topk_indices_ptr"], "Norm-cleared TopK allocation"
        )
        workspace_view = _view(workspace, "torch.uint8", [1048576], "TopK workspace")
        torch.cuda.synchronize()
        norm._same(lengths.item(), position + 1, "TopK causal length")
        result = original_topk(*args, **kwargs)
        torch.cuda.synchronize()
        check_stream()
        selected(indices, "TopK causal prefix and complete tail")
        save("topk", indices)
        calls["topk"] = {
            "indices": indices_view,
            "workspace": workspace_view,
            "topk": 2048,
            "max_seq_len": 128,
            "branch": "seq_len<=TopK; logits not read",
        }
        return result

    def forward(self, inputs, tactic=-1, do_preparation=False, **kwargs):
        enter("mla")
        if type(self) is not runner_type or self.model_type != 2:
            raise ValueError("expected original GLM_NSA runner")
        if (
            type(inputs) is not list
            or len(inputs) != 8
            or inputs[7] is not None
            or do_preparation is not False
            or type(tactic) is not int
            or tactic != -1
            or set(kwargs) != {"sm_scale", "kv_cache"}
        ):
            raise ValueError("sparse runner static arguments or tactic differ")
        norm._same(kwargs["sm_scale"], 0.0625, "sparse scale")
        norm._same(attention.impl.scale, 0.0625, "provider sparse scale")
        query_value, indices, mid_out, mid_lse, output, out_lse, lengths, _ = inputs
        views = {
            "query": _view(query_value, "torch.bfloat16", [1, 64, 576], "sparse query"),
            "indices": _view(indices, "torch.int32", [1, 2048], "physical indices"),
            "cache": _view(
                kwargs["kv_cache"], "torch.uint8", [2, 1, 64, 656], "sparse cache"
            ),
            "mid_out": _view(mid_out, "torch.bfloat16", [1, 64, 32, 512], "mid_out"),
            "mid_lse": _view(mid_lse, "torch.float32", [1, 64, 32], "mid_lse"),
            "output": _view(output, "torch.bfloat16", [1, 64, 512], "sparse output"),
            "out_lse": _view(out_lse, "torch.float32", [1, 64], "out_lse"),
            "lengths": _view(lengths, "torch.int32", [1], "valid lengths"),
        }
        _same_base(views["query"], query_views["query"], "actual concatenated query")
        _same_base(
            views["cache"], norm_views["mla_cache_ptr"], "actual written MLA cache"
        )
        norm._same(
            [views["mid_out"]["storage_pointer"], views["mid_out"]["storage_bytes"]],
            [views["mid_lse"]["storage_pointer"], views["mid_lse"]["storage_bytes"]],
            "shared MLA workspace",
        )
        norm._same(
            [views["mid_out"]["storage_offset"], views["mid_lse"]["storage_offset"]],
            [0, 524288],
            "MLA workspace offsets",
        )
        torch.cuda.synchronize()
        norm._same(lengths.item(), position + 1, "sparse valid length")
        selected(indices, "physical identity-page causal prefix and tail")
        result = original_forward(
            self, inputs, tactic=tactic, do_preparation=do_preparation, **kwargs
        )
        torch.cuda.synchronize()
        check_stream()
        if result is not output:
            raise ValueError("sparse runner replaced its output object")
        for role, value in (
            ("active_mid_out", mid_out[:, :, 0, :]),
            ("mid_lse", mid_lse),
            ("sparse_output", output),
            ("out_lse", out_lse),
        ):
            save(role, value)
        calls["mla"] = {
            "views": views,
            "model_type": 2,
            "tactic": tactic,
            "do_preparation": False,
            "sm_scale": kwargs["sm_scale"],
            "num_tokens": 1,
            "num_splits": 32,
            "resolved_chunks_per_block": 3,
            "resolved_chunks_per_block_status": "pinned-source-heuristic-48sm-not-direct-observation",
            "candidate_windows": (position + 64) // 64,
            "active_splits": [0],
            "active_mid_out_element_strides": list(mid_out[:, :, 0, :].stride()),
            "inactive_mid_out_defined": False,
            "lse_domain": "log2",
            "workspace_used_bytes": 2105344,
        }
        return result

    with (
        query.observe_query_rope(
            torch, kernels, attention, capture_query
        ) as query_observed,
        patch.object(native, "run", run_norm),
        patch.object(indexer, "fp8_fp4_paged_mqa_logits", logits),
        patch.object(torch.ops._C, "persistent_topk", topk),
        patch.object(runner_type, "forward", forward),
    ):
        yield metadata
        norm._same(order, _ORDER, "complete native call order")
        norm._same(sorted(captures), sorted(_ROLES), "complete capture roles")
        check_stream()
        compiled["query"] = _compiled(
            query_observed["compiled"],
            query.compiled_kernel_evidence(
                query_observed["compiled"],
                query_observed["arguments"],
                query_observed["launch"],
            ),
        )
    completed = {
        "schema_version": 1,
        "position": position,
        "context_length": position + 1,
        "completed": True,
        "captures": captures,
        "compiled_kernels": compiled,
        "call_order": order,
        "calls": calls,
        "cuda_stream": stream,
        "device": device_facts,
        "provider": {
            "module": type(attention.impl).__module__,
            "class": type(attention.impl).__name__,
            "geometry": query_observed["backend_geometry"],
        },
        "query_concat": {
            "call_site": query_observed["concat_call_site"],
            "views": query_views,
            "relation": "original forward_mqa torch.cat((ql_nope, q_pe_out), dim=-1); actual view identities checked",
        },
        "static_flags": {
            "pdl": False,
            "has_indexer": True,
            "quantize_mqa": False,
            "identity_pages": [0, 1],
            "block_size": 64,
            "capacity": 128,
        },
        "numerical_parity": False,
    }
    # Reject non-JSON callback payloads before reporting observer completion.
    query.aot.canonical_json(completed)
    metadata.clear()
    metadata.update(copy.deepcopy(completed))
