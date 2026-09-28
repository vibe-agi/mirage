"""Observe the original layer-0 M=2 sparse-attention suffix calls.

This offline callback preserves every upstream result.  It records only
initialized tensor domains plus the compiler/native diagnostics that can be
attributed to the calls without changing their arithmetic.
"""

from __future__ import annotations

import ctypes
import inspect
import json
import math
import os
import sys
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

from target_batch_reference import norm_rope_suffix as norm

import sparse_mla_probe as legacy


_TOKENS = 2
_MAX_MODEL_LEN = 2112
_TOPK = 2048
_LENGTHS = [2049, 2050]
_CAPTURE_LIMIT = 64 * 1024**2
_DTYPES = {
    "torch.bfloat16": ("BF16", 2),
    "torch.float32": ("F32", 4),
    "torch.int32": ("I32", 4),
    "torch.uint8": ("U8", 1),
    "torch.float8_e4m3fn": ("U8", 1),
}
_SOURCE_PINS = {
    "vllm_revision": norm.pinned.VLLM_REVISION,
    "flashinfer_revision": legacy._FLASHINFER_REVISION,
    "deepgemm_revision": legacy.common._DEEPGEMM_REVISION,
}
_LICENSES = {
    "APACHE-2.0.txt": "d76ef6f903c7545978e93f91d8a4c7c7574c3f9e80fc5bfba7412f60ad730184",
    "LICENSE.deepgemm.txt": "6c73a30c14a2938abaa6afe98ebb19e6d81dac5bd4ace0cb05c61c20afa37b85",
    "LICENSE.flashinfer-sparse-mla-bsd.txt": "c0ecf38c2ec9852aa6ccfdba2d5e0aa78c0a7f07632074ecff0fc3ba2ce4ff82",
    "LICENSE.vllm.txt": "c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4",
    "NOTICE.flashinfer.txt": "90bb9e1dec06f26a34f8f8ce98c53ded10b4fd8e1a9e91e2360e6be354e81db3",
}


class AttentionSuffixError(norm.NormRopeSuffixError):
    """The observed original M=2 sparse-attention boundary differed."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise AttentionSuffixError(message)


def _contiguous(shape: list[int]) -> list[int]:
    result = [1] * len(shape)
    for index in range(len(shape) - 2, -1, -1):
        result[index] = result[index + 1] * shape[index + 1]
    return result


def _metadata(value, label: str, dtype: str | None = None) -> dict[str, object]:
    actual_dtype = str(value.dtype)
    shape, strides = list(value.shape), list(value.stride())
    storage = value.untyped_storage()
    offset, storage_bytes = value.storage_offset(), storage.nbytes()
    _require(actual_dtype in _DTYPES and (dtype is None or actual_dtype == dtype),
             label + " dtype differs")
    _require(str(value.device) == "cuda:0" and shape and len(shape) == len(strides),
             label + " device/rank differs")
    _require(all(type(size) is int and size > 0 for size in shape)
             and all(type(stride) is int and stride >= 0 for stride in strides),
             label + " geometry differs")
    covered = 1
    for stride, size in sorted((stride, size) for stride, size in zip(strides, shape)
                               if size > 1):
        _require(stride >= covered, label + " view overlaps itself")
        covered += (size - 1) * stride
    width = _DTYPES[actual_dtype][1]
    extent = offset + 1 + sum((size - 1) * stride
                              for size, stride in zip(shape, strides))
    _require(type(offset) is int and offset >= 0 and type(storage_bytes) is int
             and 0 < storage_bytes <= norm.MEMORY_CEILING
             and value.element_size() == width and extent * width <= storage_bytes,
             label + " storage extent differs")
    storage_pointer, device_pointer = storage.data_ptr(), value.data_ptr()
    _require(type(storage_pointer) is int and storage_pointer > 0
             and device_pointer == storage_pointer + offset * width,
             label + " pointer identity differs")
    return {
        "dtype": actual_dtype,
        "device": "cuda:0",
        "shape": shape,
        "element_strides": strides,
        "storage_offset": offset,
        "storage_bytes": storage_bytes,
        "element_bytes": width,
        "storage_pointer": storage_pointer,
        "device_pointer": device_pointer,
        "object_id": id(value),
    }


def _public(row: dict[str, object]) -> dict[str, object]:
    return {key: row[key] for key in (
        "dtype", "device", "shape", "element_strides", "storage_offset",
        "storage_bytes", "element_bytes")}


def _binding(row: dict[str, object]) -> dict[str, object]:
    return {
        "device_pointer": format(int(row["device_pointer"]), "x"),
        "storage_pointer": format(int(row["storage_pointer"]), "x"),
        "storage_bytes": row["storage_bytes"],
        "storage_offset": row["storage_offset"],
        "shape": row["shape"],
        "element_strides": row["element_strides"],
        "element_bytes": row["element_bytes"],
    }


def _numel(row: dict[str, object]) -> int:
    return math.prod(row["shape"])


def _capture_logical(torch, role: str, value, row: dict[str, object]):
    logical = value.detach().contiguous()
    if str(value.dtype) in {"torch.bfloat16", "torch.float32", "torch.float8_e4m3fn"}:
        _require(bool(torch.isfinite(logical.float()).all().item()), role + " is nonfinite")
    raw = norm.batch._raw(logical)
    encoded, width = _DTYPES[str(value.dtype)]
    shape = list(row["shape"])
    _require(len(raw) == math.prod(shape) * width <= _CAPTURE_LIMIT,
             role + " logical extent differs")
    return {role: {
        "raw": raw,
        "dtype": encoded,
        "shape": shape,
        "element_strides": _contiguous(shape),
        "actual_view": _public(row),
    }}


def _capture_storage(torch, role: str, value, row: dict[str, object]):
    size = int(row["storage_bytes"])
    _require(size <= _CAPTURE_LIMIT, role + " storage exceeds artifact limit")
    backing = value.untyped_storage()
    byte_view = torch.empty(0, dtype=torch.uint8, device=value.device).set_(
        backing, 0, (size,), (1,)
    )
    raw = norm.batch._raw(byte_view)
    _require(len(raw) == size, role + " storage extent differs")
    return {role: {
        "raw": raw,
        "dtype": "U8",
        "shape": [size],
        "element_strides": [1],
        "actual_view": {"kind": "complete-initialized-input-storage",
                        "source_view": _public(row)},
    }}


def _capture_defined_logits(result, row, raw_rows: list[bytes]):
    _require(len(raw_rows) == 2 and all(type(raw) is bytes for raw in raw_rows),
             "defined logits rows differ")
    raw = b"".join(raw_rows)
    _require(len(raw) == sum(_LENGTHS) * 4, "defined logits byte extent differs")
    return {"query_attention_logits_defined": {
        "raw": raw,
        "dtype": "F32",
        "shape": [sum(_LENGTHS)],
        "element_strides": [1],
        "actual_view": {
            "kind": "initialized-causal-row-prefixes",
            "source_view": _public(row),
            "row_ranges": [[0, _LENGTHS[0]], [0, _LENGTHS[1]]],
            "inactive_tail_read": False,
        },
    }}


def _flat_values(value) -> list[int]:
    return [int(item) for item in value.detach().reshape(-1).cpu().tolist()]


def _cache_snapshot(root: Path) -> dict[str, tuple[bytes, str]]:
    _require(root.is_dir() and not root.is_symlink(), "DeepGEMM cache root differs")
    rows = {}
    for path in sorted(root.rglob("*")):
        _require(not path.is_symlink(), "DeepGEMM cache symlink rejected")
        if path.is_dir():
            continue
        raw = norm.read_regular(path, _CAPTURE_LIMIT)
        relative = path.relative_to(root).as_posix()
        _require(relative not in rows, "duplicate DeepGEMM cache path")
        rows[relative] = (raw, norm.sha(raw))
    return rows


def _cache_delta(before, after):
    changed = {name: row for name, row in after.items()
               if name not in before or before[name][1] != row[1]}
    suffixes = {Path(name).suffix for name in changed}
    _require(changed and ".cu" in suffixes and ".cubin" in suffixes,
             "paged-MQA generated CUDA source/cubin are missing")
    _require(len(changed) <= 8, "paged-MQA generated artifact count is unbounded")
    captures, evidence = {}, {}
    for ordinal, (name, (raw, digest)) in enumerate(sorted(changed.items())):
        _require(raw, "empty paged-MQA generated artifact")
        role = f"query_attention_deepgemm_artifact_{ordinal}"
        captures[role] = {
            "raw": raw, "dtype": "U8", "shape": [len(raw)],
            "element_strides": [1],
            "actual_view": {"kind": "offline-generated-deepgemm-artifact",
                            "relative_path": name},
        }
        evidence[role] = {"relative_path": name, "bytes": len(raw), "sha256": digest}
    return captures, evidence


@contextmanager
def _topk_window():
    root = Path(os.environ["DG_JIT_CACHE_DIR"]).resolve(strict=True).parent
    path = root / "query-attention-topk-trace.jsonl"
    _require(not path.exists() and not path.is_symlink(), "TopK trace path is not fresh")
    library = ctypes.CDLL(None)
    try:
        begin, end = library.mirage_topk_capture_begin, library.mirage_topk_capture_end
    except AttributeError as error:
        raise AttentionSuffixError("TopK native capture preload is missing") from error
    begin.argtypes, begin.restype = [ctypes.c_char_p], ctypes.c_int
    end.argtypes, end.restype = [], ctypes.c_int
    _require(begin(os.fsencode(path)) == 0, "cannot begin TopK native capture")
    state = {}
    try:
        yield state
    finally:
        completed = end()
        if completed != 0:
            raise AttentionSuffixError("TopK native capture did not close cleanly")
        raw = norm.read_regular(path, 1024 * 1024)
        try:
            rows = [json.loads(line) for line in raw.splitlines()]
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise AttentionSuffixError("TopK native trace is malformed") from error
        _require([row.get("event") for row in rows]
                 == ["begin", "memset", "launch", "end"]
                 and rows[0] == {"event": "begin", "schema_version": 1}
                 and rows[-1] == {"event": "end", "launches": 1,
                                  "memsets": 1, "errors": 0}
                 and type(rows[1].get("status")) is int and rows[1]["status"] == 0
                 and type(rows[2].get("status")) is int and rows[2]["status"] == 0,
                 "TopK native trace closure differs")
        state.update(raw=raw, rows=rows)


def _attention_chunks_per_block() -> int:
    library = ctypes.CDLL(None)
    try:
        getter = library.mirage_attention_chunks_per_block
    except AttributeError as error:
        raise AttentionSuffixError("Sparse MLA native capture preload is missing") from error
    getter.argtypes, getter.restype = [], ctypes.c_int
    chunks = getter()
    _require(type(chunks) is int and 1 <= chunks <= 32,
             "Sparse MLA resolved chunks-per-block are unavailable")
    return chunks


def _source_context(args):
    import flashinfer
    import vllm

    site = Path(vllm.__file__).resolve(strict=True).parent.parent
    _require(Path(flashinfer.__file__).resolve(strict=True).parent.parent == site,
             "FlashInfer installation root differs")
    files = {}
    scopes = (
        ("vllm_upstream", args.vllm_source.resolve(strict=True),
         {**legacy._VLLM, **legacy._VLLM_NATIVE}),
        ("deepgemm_source", args.deepgemm_source.resolve(strict=True), legacy._DEEPGEMM),
        ("vllm_installed", site, legacy._INSTALLED_VLLM),
        ("flashinfer_installed", site, legacy._FLASHINFER),
        ("flashinfer_native", site / "flashinfer/data", legacy._FLASHINFER_NATIVE),
    )
    for scope, root, pins in scopes:
        files[scope] = []
        for relative, expected in sorted(pins.items()):
            path = root / relative
            raw = norm.read_regular(path, _CAPTURE_LIMIT)
            _require(norm.sha(raw) == expected, "attention source differs: " + relative)
            files[scope].append({"path": relative, "bytes": len(raw), "sha256": expected})
    license_root = norm.REPO / "third_party/native-kernels"
    licenses = {}
    for name, expected in _LICENSES.items():
        raw = norm.read_regular(license_root / name, _CAPTURE_LIMIT)
        _require(norm.sha(raw) == expected, "native license differs: " + name)
        licenses[name] = {"path": str((license_root / name).relative_to(norm.REPO)),
                          "bytes": len(raw), "sha256": expected}
    observer = Path(__file__).resolve(strict=True)
    helper = Path(legacy.__file__).resolve(strict=True)
    trace_sources = {
        "topk": norm.REPO / "runtime/experiments/glm_moe_dsa/indexer_topk_probe/trace.cpp",
        "sparse_mla": norm.REPO
        / "reports/glm53-753b-layer0-m2-prefix/attention-launch-trace.cpp",
    }
    source_rows = {
        "observer": {"path": "target_batch_reference/attention_suffix.py",
                     "sha256": norm.sha(norm.read_regular(observer, _CAPTURE_LIMIT))},
        "legacy_helper": {"path": "sparse_mla_probe.py",
                          "sha256": norm.sha(norm.read_regular(helper, _CAPTURE_LIMIT))},
        "trace_sources": {
            name: {"path": str(path.relative_to(norm.REPO)),
                   "sha256": norm.sha(norm.read_regular(path, _CAPTURE_LIMIT))}
            for name, path in trace_sources.items()
        },
    }
    raw_preloads = os.environ.get("LD_PRELOAD", "").replace(" ", ":").split(":")
    paths = [Path(value).resolve(strict=True) for value in raw_preloads if value]
    _require(len(paths) == 2 and len(set(paths)) == 2
             and any("topk" in path.name for path in paths)
             and any("attention" in path.name for path in paths),
             "attention diagnostic preloads differ")
    wanted = {str(path) for path in paths}
    mapped = set()
    for line in Path("/proc/self/maps").read_text().splitlines():
        fields = line.split(None, 5)
        if len(fields) == 6 and fields[5] in wanted:
            mapped.add(Path(fields[5]).resolve(strict=True))
    preloads = {}
    for path in paths:
        raw = norm.read_regular(path, _CAPTURE_LIMIT)
        _require(path in mapped, "attention diagnostic preload is not mapped")
        preloads[path.name] = {"path": str(path), "bytes": len(raw),
                               "sha256": norm.sha(raw)}
    return {"revisions": dict(_SOURCE_PINS), "files": files, "licenses": licenses,
            **source_rows, "diagnostic_preloads": preloads}


def _providers():
    import vllm.models.deepseek_v32.attention as attention_module
    from flashinfer.mla import _sparse_mla_sm120 as sparse
    from vllm.model_executor.layers import sparse_attn_indexer as indexer

    return attention_module, sparse, indexer


def _observer(args):
    @contextmanager
    def observe(torch, layer):
        attention_module, sparse, indexer = _providers()

        attention = layer.self_attn
        runner_type = sparse._SparseMlaDecodeDsv3Runner
        _require(type(attention.impl).__module__ == legacy.query._BACKEND_MODULE
                 and type(attention.impl).__name__ == "FlashInferMLASparseSM120Impl"
                 and attention._fp8_query is False
                 and runner_type.__module__ == "flashinfer.mla._sparse_mla_sm120",
                 "sparse attention provider differs")
        original_logits = indexer.fp8_fp4_paged_mqa_logits
        original_topk = torch.ops._C.persistent_topk
        original_select = attention_module.sparse_attn_indexer
        original_forward = runner_type.forward
        sources_before = _source_context(args)
        cache_root = Path(os.environ["DG_JIT_CACHE_DIR"]).resolve(strict=True)
        captures, calls, order = {}, {}, []
        extra = {"captures": {}, "evidence": {}}
        actual_logits = selected = None

        def add(rows):
            _require(not set(rows) & set(captures), "duplicate attention capture role")
            captures.update(rows)

        def enter(name):
            _require(name not in order, "duplicate attention call: " + name)
            order.append(name)
            stream = torch.cuda.current_stream().cuda_stream
            _require(type(stream) is int and 0 <= stream < 2**64,
                     "attention CUDA stream differs")
            return stream

        def logits(*call_args, **kwargs):
            nonlocal actual_logits
            stream = enter("logits")
            bound = inspect.signature(original_logits).bind(*call_args, **kwargs)
            bound.apply_defaults()
            values = bound.arguments
            _require(list(values) == ["q", "kv_cache", "weights", "context_lens",
                                      "block_tables", "schedule_metadata", "max_model_len",
                                      "clean_logits", "indices"],
                     "paged-MQA Python ABI differs")
            _require(values["max_model_len"] == _MAX_MODEL_LEN
                     and values["clean_logits"] is False and values["indices"] is None,
                     "paged-MQA branch differs")
            q = values["q"]
            _require(type(q) is tuple and len(q) == 2 and q[1] is None,
                     "paged-MQA folded query differs")
            operands = {
                "query_attention_index_q": (q[0], "torch.float8_e4m3fn"),
                "query_attention_index_cache": (values["kv_cache"], "torch.uint8"),
                "query_attention_index_weights": (values["weights"], "torch.float32"),
                "query_attention_context_lengths": (values["context_lens"], "torch.int32"),
                "query_attention_block_table": (values["block_tables"], "torch.int32"),
                "query_attention_schedule": (values["schedule_metadata"], "torch.int32"),
            }
            metadata = {role: _metadata(value, role, dtype)
                        for role, (value, dtype) in operands.items()}
            _require(_numel(metadata["query_attention_index_q"]) == 8192
                     and metadata["query_attention_index_q"]["shape"][-2:] == [32, 128],
                     "paged-MQA M=2 query geometry differs")
            _require(_numel(metadata["query_attention_index_weights"]) == 64
                     and metadata["query_attention_index_weights"]["shape"][-1] == 32,
                     "paged-MQA M=2 weights differ")
            _require(_flat_values(values["context_lens"]) == _LENGTHS,
                     "paged-MQA sequence lengths differ")
            _require(_flat_values(values["block_tables"]) == list(range(33)),
                     "paged-MQA physical page table differs")
            _require(metadata["query_attention_index_cache"]["storage_bytes"] == 278784,
                     "paged-MQA cache capacity differs")
            for role, (value, _) in operands.items():
                add((_capture_storage if role.endswith("index_cache") else _capture_logical)(
                    torch, role, value, metadata[role]))
            before = _cache_snapshot(cache_root)
            torch.cuda.synchronize()
            result = original_logits(*call_args, **kwargs)
            torch.cuda.synchronize()
            after = _cache_snapshot(cache_root)
            generated, generated_evidence = _cache_delta(before, after)
            add(generated)
            row = _metadata(result, "paged-MQA logits", "torch.float32")
            _require(row["shape"][-1] == _MAX_MODEL_LEN
                     and _numel(row) == _TOKENS * _MAX_MODEL_LEN,
                     "paged-MQA M=2 logits geometry differs")
            matrix = result.reshape(_TOKENS, _MAX_MODEL_LEN)
            add(_capture_defined_logits(
                result, row,
                [norm.batch._raw(matrix[index, :length])
                 for index, length in enumerate(_LENGTHS)],
            ))
            calls["logits"] = {"stream": stream, "arguments": {
                role: _public(meta) for role, meta in metadata.items()},
                "result": _public(row), "max_model_len": _MAX_MODEL_LEN,
                "clean_logits": False, "indices": None,
                "generated_artifacts": generated_evidence,
                "raw_launch": {"captured": False,
                    "reason": "DeepGEMM Python API does not expose module/function/grid/ABI"}}
            actual_logits = result
            return result

        def topk(*call_args, **kwargs):
            stream = enter("topk")
            _require(len(call_args) == 6 and not kwargs and call_args[0] is actual_logits,
                     "TopK did not consume original logits")
            logits_value, lengths, indices, workspace, k, max_len = call_args
            _require([k, max_len] == [_TOPK, _MAX_MODEL_LEN]
                     and _flat_values(lengths) == _LENGTHS,
                     "TopK M=2 dispatch differs")
            index_row = _metadata(indices, "TopK output", "torch.int32")
            workspace_row = _metadata(workspace, "TopK workspace", "torch.uint8")
            logits_row = _metadata(logits_value, "TopK logits", "torch.float32")
            lengths_row = _metadata(lengths, "TopK lengths", "torch.int32")
            _require(_numel(index_row) == _TOKENS * _TOPK,
                     "TopK output capacity differs")
            torch.cuda.synchronize()
            with _topk_window() as trace:
                result = original_topk(*call_args, **kwargs)
            torch.cuda.synchronize()
            add({"query_attention_topk_trace": {
                "raw": trace["raw"], "dtype": "U8", "shape": [len(trace["raw"])],
                "element_strides": [1],
                "actual_view": {"kind": "native-topk-launch-trace",
                                "format": "json-lines", "events": len(trace["rows"]),
                                "sha256": norm.sha(trace["raw"])}
            }})
            calls["topk"] = {"stream": stream, "indices": _public(index_row),
                              "workspace": _public(workspace_row), "topk": _TOPK,
                              "max_model_len": _MAX_MODEL_LEN,
                              "native_trace_captured": True,
                              "native_trace_sha256": norm.sha(trace["raw"]),
                              "runtime_bindings": {
                                  "logits": _binding(logits_row),
                                  "lengths": _binding(lengths_row),
                                  "indices": _binding(index_row),
                                  "workspace": _binding(workspace_row),
                              }}
            return result

        def select(*call_args, **kwargs):
            nonlocal selected
            result = original_select(*call_args, **kwargs)
            torch.cuda.synchronize()
            stream = enter("selector")
            q_quant = call_args[3] if len(call_args) > 3 else kwargs["q_quant"]
            _require(int(q_quant.shape[0]) == _TOKENS, "sparse selector token count differs")
            rows = result[:_TOKENS]
            row = _metadata(rows, "canonical sparse positions", "torch.int32")
            _require(list(rows.shape) == [_TOKENS, _TOPK],
                     "canonical sparse positions shape differs")
            values = _flat_values(rows)
            for index in range(_TOKENS):
                actual = values[index * _TOPK:(index + 1) * _TOPK]
                _require(len(actual) == _TOPK and actual == sorted(actual)
                         and len(set(actual)) == _TOPK
                         and 0 <= actual[0] and actual[-1] < _LENGTHS[index],
                         "canonical sparse TopK row differs")
            add(_capture_logical(torch, "query_attention_selected_positions", rows, row))
            selected = rows
            calls["selector"] = {"canonical_order": "ascending-token-index",
                                  "result": _public(row), "stream": stream}
            return result

        def forward(self, inputs, tactic=-1, do_preparation=False, **kwargs):
            stream = enter("sparse_mla")
            _require(type(self) is runner_type and self.model_type == 2
                     and type(inputs) is list and len(inputs) == 8 and inputs[7] is None
                     and do_preparation is False and type(tactic) is int
                     and tactic in [-1, *range(1, 33)]
                     and set(kwargs) == {"sm_scale", "kv_cache"},
                     "Sparse MLA call ABI differs")
            query, indices, mid_out, mid_lse, output, out_lse, lengths, _ = inputs
            values = {
                "query": (query, "torch.bfloat16"),
                "physical_indices": (indices, "torch.int32"),
                "cache": (kwargs["kv_cache"], "torch.uint8"),
                "mid_out": (mid_out, "torch.bfloat16"),
                "mid_lse": (mid_lse, "torch.float32"),
                "output": (output, "torch.bfloat16"),
                "out_lse": (out_lse, "torch.float32"),
                "valid_lengths": (lengths, "torch.int32"),
            }
            metadata = {name: _metadata(value, "Sparse MLA " + name, dtype)
                        for name, (value, dtype) in values.items()}
            _require(metadata["query"]["shape"] == [2, 64, 576]
                     and metadata["output"]["shape"] == [2, 64, 512]
                     and metadata["mid_out"]["shape"] == [2, 64, 32, 512]
                     and metadata["mid_lse"]["shape"] == [2, 64, 32]
                     and metadata["out_lse"]["shape"] == [2, 64]
                     and metadata["cache"]["storage_bytes"] == 1385472,
                     "Sparse MLA M=2 geometry differs")
            _require(_flat_values(lengths) == [_TOPK, _TOPK],
                     "Sparse MLA valid lengths differ")
            _require(selected is not None and _flat_values(indices) == _flat_values(selected),
                     "Sparse MLA physical indices differ from canonical TopK")
            _require(metadata["mid_out"]["storage_pointer"]
                     == metadata["mid_lse"]["storage_pointer"]
                     and metadata["mid_out"]["storage_bytes"]
                     == metadata["mid_lse"]["storage_bytes"]
                     and metadata["mid_lse"]["device_pointer"]
                     == metadata["mid_out"]["device_pointer"]
                     + _numel(metadata["mid_out"]) * 2,
                     "Sparse MLA shared workspace layout differs")
            scale = kwargs["sm_scale"]
            _require(type(scale) is float and math.isfinite(scale) and scale > 0
                     and scale == attention.impl.scale, "Sparse MLA scale differs")
            add(_capture_logical(torch, "query_attention_sparse_query", query,
                                 metadata["query"]))
            add(_capture_logical(torch, "query_attention_physical_indices", indices,
                                 metadata["physical_indices"]))
            add(_capture_logical(torch, "query_attention_valid_lengths", lengths,
                                 metadata["valid_lengths"]))
            add(_capture_storage(torch, "query_attention_mla_cache", kwargs["kv_cache"],
                                 metadata["cache"]))
            torch.cuda.synchronize()
            result = original_forward(self, inputs, tactic=tactic,
                                      do_preparation=do_preparation, **kwargs)
            torch.cuda.synchronize()
            _require(result is output, "Sparse MLA changed its output object")
            chunks = _attention_chunks_per_block()
            active_splits = min(32, math.ceil(math.ceil(_TOPK / 64) / chunks))
            defined_mid = mid_out[:, :, :active_splits, :]
            defined_mid_row = _metadata(
                defined_mid, "Sparse MLA initialized mid_out", "torch.bfloat16")
            add(_capture_logical(
                torch, "query_attention_sparse_mid_out_defined",
                defined_mid, defined_mid_row))
            add(_capture_logical(torch, "query_attention_sparse_mid_lse", mid_lse,
                                 metadata["mid_lse"]))
            add(_capture_logical(torch, "query_attention_sparse_output", output,
                                 metadata["output"]))
            add(_capture_logical(torch, "query_attention_sparse_out_lse", out_lse,
                                 metadata["out_lse"]))
            calls["sparse_mla"] = {
                "stream": stream, "model_type": 2, "tactic": tactic,
                "resolved_chunks_per_block": chunks,
                "resolved_chunks_source": "mirage_attention_chunks_per_block",
                "do_preparation": False, "sm_scale": scale,
                "arguments": {name: _public(row) for name, row in metadata.items()},
                "workspace": {
                    "mid_out": _public(metadata["mid_out"]),
                    "mid_lse": _public(metadata["mid_lse"]),
                    "allocated_shared_backing_bytes": metadata["mid_out"]["storage_bytes"],
                    "actual_used_bytes": None,
                    "initialized_mid_out_split_ranges": [[0, active_splits]] * _TOKENS,
                    "mid_lse_complete_initialized": True,
                    "split_formula": (
                        "ceil(ceil(valid_length/64)/resolved_chunks_per_block); "
                        "pinned decode_dsv3_2_kernel.cuh"
                    ),
                    "uninitialized_workspace_read": False,
                },
                "raw_launch": {"captured": False,
                    "reason": "owned by the independent FlashInfer launch interposer"},
                "mapped_native_provider": norm.boundary._mapped_sparse_mla(),
            }
            return result

        with (
            patch.object(indexer, "fp8_fp4_paged_mqa_logits", logits),
            patch.object(torch.ops._C, "persistent_topk", topk),
            patch.object(attention_module, "sparse_attn_indexer", select),
            patch.object(runner_type, "forward", forward),
        ):
            yield extra
            _require(order == ["logits", "topk", "selector", "sparse_mla"],
                     "sparse attention call order differs")
            _require(set(calls) == {"logits", "topk", "selector", "sparse_mla"},
                     "sparse attention call closure differs")
            sources_after = _source_context(args)
            _require(sources_after == sources_before,
                     "sparse attention sources changed during observation")
            extra["captures"] = captures
            extra["evidence"] = {
                "schema_version": 1,
                "kind": "glm53-753b-layer0-m2-original-indexer-topk-sparse-mla-observation",
                "offline_only": True,
                "original_calls_preserved": True,
                "call_order": ["logits", "topk", "selector", "sparse_mla"],
                "calls": calls,
                "sources": sources_before,
                "profile_binding": {
                    "enforced_by_outer_norm_rope_suffix": True,
                    "reference_image": norm.pinned.REFERENCE_IMAGE,
                    "reference_image_id": norm.pinned.REFERENCE_IMAGE_ID,
                },
                "native_evidence_boundary": {
                    "topk_launch_captured_here": True,
                    "deepgemm_generated_source_and_cubin_captured_here": True,
                    "deepgemm_raw_launch_pending_external_trace": True,
                    "flashinfer_raw_launch_pending_external_trace": True,
                },
                "non_deterministic_artifacts": {
                    "topk_trace": "contains process-local pointers; compare normalized ABI facts",
                    "deepgemm_generated_cubin": (
                        "fresh compiler output; model tensors and defined outputs remain the "
                        "cross-run bit-exact gate"
                    ),
                },
                "defined_domains": {
                    "logits": "causal columns only",
                    "selected_positions": "complete canonical TopK rows",
                    "sparse_output": "complete final output and out_lse",
                    "mla_intermediate_workspace": (
                        "metadata for complete backing; complete mid_lse and only native-"
                        "resolved initialized mid_out split prefixes are read"
                    ),
                },
                "diagnostic_perturbation": (
                    "synchronize and copy initialized logical inputs/outputs and complete "
                    "initialized cache storage; original math/results are unchanged"
                ),
            }

    return observe


def run(args) -> dict[str, object]:
    return norm.run(args, extra_observer=_observer(args))


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "vllm_source", "deepgemm_source", "image_binding", "reference_a",
                 "reference_b", "output"):
        parser.add_argument("--" + name.replace("_", "-"), type=Path, required=True)
    try:
        receipt = run(parser.parse_args())
    except (OSError, RuntimeError, ValueError) as error:
        print("error: " + str(error), file=sys.stderr)
        return 1
    print("status=" + str(receipt["status"]) + " attention_calls=4")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
