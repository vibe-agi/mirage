"""Bounded C2 observation of the ORIGINAL shared-indexer Norm/Query calls.

This is an offline diagnostic, not a runtime, freezer, or numerical reference.
It imports no Torch/CUDA and implements no model arithmetic. The original pinned
wrappers create tiny unused tensors AND specialize HAS_INDEXER=False. Observing
those genuine arguments is intentional; substituting them into a full-indexer
cubin is not an accepted shared implementation.

Main's native recipe (not executed by this module):

1. Admit zai-org/GLM-5.3 FP8@187fb9fff6319062325ff825627ef6db084d9bc6
   and the same installed/source
   binding as Worker 52c23f08dc5d8b8cd3abb5f62e305eb709a33297c6080b694ed65e4074c38b64
   / archive 67188427dea5ab4839d0ebc05573b43b545eddec4b5959605e344ca9349ce856.
   Reuse reference_profile.worker_reference_profile: BF16, highest FP32,
   TF32 off, original reduction policies, TP1/PP1, eager, PDL off. Authenticate
   actual wrapper/kernel/backend callables, not just files with similar names.
2. Load official layer3 with no indexer. For each p=0/1/63/64 restore its REAL
   frozen input hidden/residual, prior initialized MLA cache, and SAME-TOKEN
   layer2 TopK. First run unhooked; restore again and run one complete original
   layer3 forward inside observe_shared_indexer. Compare final states against
   that same Worker reference. A transplanted layer0 hidden/cache is not valid.
3. Keep every defined logical raw and its shape/stride/offset/hash. Do not copy
   uninitialized dummy index outputs. Capture full compiled metadata, source
   specialization/attrs and cubin bytes; independently inspect each cubin using
   aot_freeze_support.inspect_single_elf_no_ptx(expected_elf_arch="sm_121a")
   and kernel_entry_symbols. Exactly one expected original entry per child;
   PTX is diagnostic only and must not enter a native package. Actual scratch
   and launch requirements must close in the native private contract, not be
   assumed zero. The original 4-CTA/3-CTA grids are the capture baseline.
4. Preserve source + installed-backend diff + licenses/NOTICE + assembler,
   Triton/compiler and helper hashes using the existing norm_rope_probe,
   query_rope_probe and reference-profile checks. Required original files are
   kernels.py SHA9f600541c0895436526f02c0369dca6fc06b629cba75dfeb8e717760a11be7f0,
   attention.py SHA1f79c44a58e60bc15e00ba57790e1e4a1853df3cf03b39067e8b51e004bf9e52,
   vLLM revision 487ecf187d3dfe74d2cf6119a92881dba403c219 (Apache-2.0),
   vLLM LICENSE SHAc71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4,
   Triton 3.7.1 LICENSE SHA92640fb97222fd0a698ff28ce0c3782c172623f8d6c609b557636a80f28fb946.
   No upstream kernel implementation is copied into this module.
5. Repeat in TWO independent workers with empty TRITON_CACHE_DIR and
   DG_JIT_CACHE_DIR. Require identical raw inputs/outputs, profile, source,
   compiler/assembler, specialization, launch facts and cubin bytes. Compare
   raw bytes (not addresses/timestamps); retain both original receipts. Use
   existing atomic root-last publication only AFTER Main's native Oracle.

Completion here means observation only. It never implies native parity, a
whole-layer gate, the prefix0..3 gate, or an approved full-model build. The
caller owns source/profile/history admission and publication.
"""

from __future__ import annotations

import copy
import inspect
import math
import sys
from contextlib import contextmanager
from unittest.mock import patch

import norm_rope_probe as norm
import query_rope_probe as query

_NORM_CONSTANTS = {
    **norm._CONSTANTS,
    "HAS_INDEXER": False,
    "INDEX_K_DIM": 1,
    "INDEX_K_BLOCK_SIZE": 1,
}
_QUERY_CONSTANTS = {
    **query._CONSTANTS,
    "HAS_INDEXER": False,
    "NUM_INDEX_Q_HEADS": 1,
    "INDEX_Q_HEAD_DIM": 1,
}
_OUTPUT_BYTES = {
    "normalized_q": 4096,
    "mla_cache": 83968,
    "q_pe_out": 8192,
    "query": 73728,
    "inherited_topk": 8192,
}


def compare_shared_outputs(actual, expected, *, position):
    """Strict raw Oracle seam, AFTER the caller authenticates both producers.

    The four defined outputs plus the inherited TopK must be supplied as exact
    immutable bytes. The TopK raw comes from inputs.inherited_topk and the
    observer must also have completed its unchanged-buffer checks. Ordering is
    report/packing order, not a claim about the first differing CUDA operation.
    Equal bytes do not by themselves qualify the native implementation.
    """
    if type(position) is not int or position not in (0, 1, 63, 64):
        raise ValueError("shared Oracle position must be 0, 1, 63 or 64")
    snapshots = []
    for label, value in (("actual", actual), ("expected", expected)):
        if type(value) is not dict or set(value) != set(_OUTPUT_BYTES):
            raise ValueError(label + " shared Oracle roles differ")
        snapshot = value.copy()
        for role, length in _OUTPUT_BYTES.items():
            if type(snapshot[role]) is not bytes or len(snapshot[role]) != length:
                raise ValueError(label + " shared Oracle byte span differs: " + role)
        snapshots.append(snapshot)
    actual, expected = snapshots
    rows, first = [], None
    for role, length in _OUTPUT_BYTES.items():
        left, right = actual[role], expected[role]
        exact = left == right
        rows.append(
            {
                "role": role,
                "bytes": length,
                "byte_exact": exact,
                "actual_sha256": query.aot.sha256(left),
                "expected_sha256": query.aot.sha256(right),
            }
        )
        if not exact and first is None:
            offset = next(
                index
                for index, pair in enumerate(zip(left, right))
                if pair[0] != pair[1]
            )
            first = {
                "position": position,
                "role": role,
                "role_byte_offset": offset,
                "actual_byte": left[offset],
                "expected_byte": right[offset],
            }
    return {
        "position": position,
        "byte_exact": first is None,
        "roles": rows,
        "first_divergence": first,
        "native_parity_qualification_by_caller_required": True,
    }


def _same(actual, expected, label):
    if type(actual) is not type(expected) or actual != expected:
        raise ValueError("shared capture " + label + " differs")


def _view(value, dtype, shape, label, strides=None):
    if value is None or not hasattr(value, "untyped_storage"):
        raise ValueError("missing shared tensor " + label)
    expected = strides or [math.prod(shape[i + 1 :]) for i in range(len(shape))]
    if shape == [0]:
        # These are the ORIGINAL wrapper's unused zero-element caches, not
        # pointer substitutes created by this observer. Never dereference them.
        _same(
            [
                str(value.dtype),
                str(value.device),
                list(value.shape),
                list(value.stride()),
            ],
            [dtype, "cuda:0", [0], [1]],
            label + " empty tensor",
        )
        _same(value.untyped_storage().nbytes(), 0, label + " empty storage")
        return {"dtype": dtype, "shape": [0], "unused": True}
    metadata = query._checked(value, dtype, shape, label)
    _same(metadata["element_strides"], expected, label + " element strides")
    base, pointer, size, width = (
        metadata["storage_pointer"],
        metadata["device_pointer"],
        metadata["storage_bytes"],
        metadata["element_bytes"],
    )
    if (
        any(
            type(number) is not int or number <= 0
            for number in (base, pointer, size, width)
        )
        or base + size > 2**64
        or pointer >= 2**64
        or pointer != base + metadata["storage_offset"] * width
    ):
        raise ValueError("invalid or wrapped shared pointer/storage address: " + label)
    return metadata


def _validate_norm(actual, position):
    for name, expected in {
        **_NORM_CONSTANTS,
        **norm._SCALARS,
        "q_c_out_stride": 2624,
        "index_k_stride": 1,
        "indexer_cache_block_size": 1,
        "indexer_cache_stride": 1,
    }.items():
        _same(actual[name], expected, "Norm " + name)
    for name, dtype, shape, strides in (
        ("pos_ptr", "torch.int64", [1], [1]),
        ("slot_mapping_ptr", "torch.int64", [1], [1]),
        ("q_c_ptr", "torch.bfloat16", [1, 2048], [2624, 1]),
        ("q_c_out_ptr", "torch.bfloat16", [1, 2048], [2624, 1]),
        ("q_rms_norm_w_ptr", "torch.bfloat16", [2048], [1]),
        ("kv_ptr", "torch.bfloat16", [1, 512], [2624, 1]),
        ("kv_rms_norm_w_ptr", "torch.bfloat16", [512], [1]),
        ("kpe_ptr", "torch.bfloat16", [1, 64], [2624, 1]),
        ("kpe_rope_cos_sin_cache_ptr", "torch.bfloat16", [1048576, 64], [64, 1]),
        ("index_k_ptr", "torch.bfloat16", [1, 1], [1, 1]),
        ("index_k_layer_norm_w_ptr", "torch.float32", [1], [1]),
        ("index_k_layer_norm_bias_ptr", "torch.float32", [1], [1]),
        ("index_k_rope_cos_sin_cache_ptr", "torch.bfloat16", [1048576, 64], [64, 1]),
        ("indexer_cache_ptr", "torch.float8_e4m3fn", [0], [1]),
        ("indexer_cache_scale_ptr", "torch.float32", [0], [1]),
        ("mla_cache_ptr", "torch.float8_e4m3fn", [2, 64, 656], [41984, 656, 1]),
        ("mla_cache_ds_scale_ptr", "torch.float32", [2, 64, 164], [10496, 164, 1]),
        ("mla_cache_ds_rope_ptr", "torch.bfloat16", [2, 64, 328], [20992, 328, 1]),
        ("topk_indices_ptr", "torch.int32", [128, 2048], [2048, 1]),
    ):
        _view(actual[name], dtype, shape, name, strides)
    scale = actual["mla_cache_scale_ptr"]
    _view(scale, "torch.float32", [] if list(scale.shape) == [] else [1], "MLA scale")
    for name in ("pos_ptr", "slot_mapping_ptr"):
        _same(actual[name].item(), position, "actual Norm " + name)


def _validate_query(actual, position):
    scalars = {
        "q_pe_stride0": 16384,
        "q_pe_stride1": 256,
        "q_pe_cos_sin_stride": 64,
        "index_q_stride0": 1,
        "index_q_stride1": 1,
        "index_q_cos_sin_stride": 64,
        "index_q_fp8_stride0": 1,
        "index_q_fp8_stride1": 1,
        "ql_nope_stride0": 512,
        "ql_nope_stride1": 512,
        "mqa_q_fp8_stride0": 4096,
        "mqa_q_fp8_stride1": 64,
        "q_pe_out_stride0": 4096,
        "q_pe_out_stride1": 64,
        "index_weights_stride": 1,
        "index_weights_out_stride": 1,
        "index_weights_softmax_scale": 0.0,
        "index_weights_head_scale": 0.0,
    }
    for name, expected in {**_QUERY_CONSTANTS, **scalars}.items():
        _same(actual[name], expected, "Query " + name)
    for name, dtype, shape, strides in (
        ("pos_ptr", "torch.int64", [1], [1]),
        ("q_pe_ptr", "torch.bfloat16", [1, 64, 64], [16384, 256, 1]),
        ("q_pe_cos_sin_ptr", "torch.bfloat16", [1048576, 64], [64, 1]),
        ("index_q_ptr", "torch.bfloat16", [1, 1, 1], [1, 1, 1]),
        ("index_q_cos_sin_ptr", "torch.bfloat16", [1048576, 64], [64, 1]),
        ("index_q_fp8_ptr", "torch.float8_e4m3fn", [1, 1, 1], [1, 1, 1]),
        ("ql_nope_ptr", "torch.bfloat16", [1, 64, 512], [512, 512, 1]),
        ("mqa_q_fp8_ptr", "torch.bfloat16", [1, 64, 64], [4096, 64, 1]),
        ("q_pe_out_ptr", "torch.bfloat16", [1, 64, 64], [4096, 64, 1]),
        ("index_weights_ptr", "torch.float32", [1, 1], [1, 1]),
        ("index_weights_out_ptr", "torch.float32", [1, 1], [1, 1]),
    ):
        _view(actual[name], dtype, shape, name, strides)
    scale = actual["q_scale_ptr"]
    _view(scale, "torch.float32", [] if list(scale.shape) == [] else [1], "Q scale")
    _same(actual["pos_ptr"].item(), position, "actual Query position")


def _raw(torch, value):
    return query._logical_bytes(value.detach().contiguous().cpu(), torch)


def _same_storage(left, right, label, byte_offset=0):
    a, b = query.layer_probe._tensor(left), query.layer_probe._tensor(right)
    _same(
        [a["storage_pointer"], a["storage_bytes"], a["device_pointer"]],
        [b["storage_pointer"], b["storage_bytes"], b["device_pointer"] + byte_offset],
        label + " actual storage identity",
    )


def _same_view(left, right, label):
    a, b = query.layer_probe._tensor(left), query.layer_probe._tensor(right)
    a.pop("object_id")
    b.pop("object_id")
    _same(a, b, label + " actual view identity")


def _compiled(kernel, native, arguments, role, launch):
    """Record measured specialization/resources; not a native ABI freezer."""
    if kernel.src.fn is not native:
        raise ValueError("compiled shared source is not the observed original kernel")
    names = norm._ARG_NAMES if role == "norm" else query.ARGUMENT_NAMES
    constants = _NORM_CONSTANTS if role == "norm" else _QUERY_CONSTANTS
    _same(list(kernel.src.fn.arg_names), names, "compiled source argument order")
    _same(list(kernel.src.signature), names, "compiled signature argument order")
    expected_constants, signature = {}, []
    for index, name in enumerate(names):
        value, kind = arguments[name], kernel.src.signature[name]
        row = {"source_index": index, "name": name, "type": kind}
        if name in constants:
            _same(kind, "constexpr", "compiled branch " + name)
        if kind == "constexpr":
            if type(value) not in (int, float, bool):
                raise ValueError("unsupported shared constant " + name)
            expected_constants[(index,)] = value
            row["value"] = value
        elif name.endswith("_ptr"):
            expected_type = {
                "torch.int64": "i64",
                "torch.int32": "i32",
                "torch.bfloat16": "bf16",
                "torch.float32": "fp32",
                "torch.float8_e4m3fn": "fp8e4nv",
            }.get(str(value.dtype))
            _same(kind, "*" + expected_type, "compiled pointer " + name)
            row["tensor"] = (
                _view(value, str(value.dtype), [0], name)
                if list(value.shape) == [0]
                else query.layer_probe._tensor(value)
            )
        else:
            if kind not in ("i32", "i64", "fp32") or type(value) not in (int, float):
                raise ValueError("unsupported compiled shared scalar " + name)
            if not math.isfinite(value):
                raise ValueError("nonfinite compiled shared scalar")
            row["value"] = value
        signature.append(row)
    _same(set(kernel.src.constants), set(expected_constants), "specialization keys")
    for index, expected in expected_constants.items():
        _same(kernel.src.constants[index], expected, "actual compiled specialization")
    metadata = dict(kernel.metadata._asdict())
    metadata["target"] = {
        name: getattr(metadata["target"], name)
        for name in ("backend", "arch", "warp_size")
    }
    _same(
        metadata["target"],
        {"backend": "cuda", "arch": 121, "warp_size": 32},
        "compiled target",
    )
    _same(
        metadata["name"],
        "_fused_norm_rope_kernel" if role == "norm" else "_fused_q_kernel",
        "compiled entry",
    )
    _same(kernel.name, metadata["name"], "actual compiled entry")
    _same(metadata["num_warps"], 4 if role == "norm" else 1, "compiled warps")
    _same(metadata["num_ctas"], 1, "compiled CTAs")
    _same(metadata["launch_pdl"], False, "compiled PDL")
    for name in ("shared", "global_scratch_size", "profile_scratch_size"):
        if type(metadata[name]) is not int or metadata[name] < 0:
            raise ValueError("invalid measured shared compiler resource " + name)
    _same(
        list(kernel.packed_metadata),
        [metadata["num_warps"], 1, metadata["shared"]],
        "packed launch metadata",
    )
    cubin, ptx = kernel.asm["cubin"], kernel.asm["ptx"]
    if type(cubin) is not bytes or not cubin.startswith(b"\x7fELF"):
        raise ValueError("compiled shared cubin is not ELF")
    if type(ptx) is not str or not ptx:
        raise ValueError("missing diagnostic shared PTX")
    return {
        "entry": kernel.name,
        "compiled_kernel_hash": kernel.hash,
        "ordered_signature": signature,
        "constants": [
            {"index": list(key), "value": value}
            for key, value in sorted(expected_constants.items())
        ],
        "attrs": [
            {"index": list(key), "value": copy.deepcopy(value)}
            for key, value in sorted(kernel.src.attrs.items())
        ],
        "metadata": copy.deepcopy(metadata),
        "launch": copy.deepcopy(launch),
        "shared_memory_bytes": metadata["shared"],
        "implicit_scratch_bytes": {
            "global": metadata["global_scratch_size"],
            "profile": metadata["profile_scratch_size"],
        },
        "cubin_sha256": query.aot.sha256(cubin),
        "diagnostic_ptx_sha256": query.aot.sha256(ptx.encode()),
        "native_abi_qualified": False,
    }, {"cubin": cubin, "diagnostic_ptx": ptx.encode()}


@contextmanager
def observe_shared_indexer(torch, kernels, attention, position, capture):
    """Observe one real shared forward; restore hooks on every exit.

    ``capture(role, tensor)`` copies the defined logical tensor immediately and
    returns a JSON artifact descriptor. It must not mutate the tensor. The
    yielded dict is an output only, never admission state. Process-global hooks
    require an isolated, single-forward offline worker. No CUDA is run here
    until the caller enters and invokes its original layer forward.

    ``kernel_artifacts`` contains immutable cubin and diagnostic PTX bytes for
    the caller to save/hash separately; all remaining fields are receipt data.
    Floating operands need the original producer's finite-value checks. The
    mixed-format MLA cache is intentionally a uint8 capture, not FP8 arithmetic.
    """
    if type(position) is not int or position not in (0, 1, 63, 64):
        raise ValueError("shared capture position must be 0, 1, 63 or 64")
    if not callable(capture):
        raise TypeError("capture must be callable")
    provider = type(attention.impl)
    topk_owner, cache_owner = attention.topk_indices_buffer, attention.kv_cache

    def geometry():
        _same(provider.__module__, query._BACKEND_MODULE, "backend module")
        _same(provider.__name__, "FlashInferMLASparseSM120Impl", "backend class")
        _same(type(attention.impl) is provider, True, "unchanged backend")
        _same(getattr(attention, "indexer", object()) is None, True, "absent indexer")
        _same(attention._fp8_query, False, "BF16 query")
        _same(
            {
                name: getattr(attention.impl, name, None)
                for name in query._BACKEND_GEOMETRY
            },
            query._BACKEND_GEOMETRY,
            "backend geometry",
        )
        _same(attention.impl.scale, 0.0625, "backend scale")
        _same(attention.topk_indices_buffer is topk_owner, True, "TopK owner")
        _same(attention.kv_cache is cache_owner, True, "MLA cache owner")

    geometry()
    device = torch.cuda.get_device_properties(0)
    _same(
        [device.major, device.minor, device.multi_processor_count],
        [12, 1, 48],
        "GB10 device",
    )
    stream = torch.cuda.current_stream().cuda_stream
    if type(stream) is not int or not 0 <= stream < 2**64:
        raise ValueError("invalid shared capture CUDA stream")
    native_norm, native_query = (
        kernels._fused_norm_rope_kernel,
        kernels._fused_q_kernel,
    )
    original_norm, original_query, original_cat = (
        native_norm.run,
        native_query.run,
        torch.cat,
    )
    forward = inspect.unwrap(type(attention.impl).forward_mqa)
    result = {"completed": False, "native_parity_verified": False}
    outputs, inputs, compiled, order, query_arguments, artifacts = (
        {},
        {},
        {},
        [],
        {},
        {},
    )
    topk_before, norm_arguments = None, {}
    topk_identity = query.layer_probe._tensor(topk_owner)
    failed, passed = False, False

    def stage(expected):
        if failed or order != expected:
            raise ValueError("failed, duplicate or out-of-order shared call")
        geometry()
        _same(torch.cuda.current_stream().cuda_stream, stream, "CUDA stream")
        _same(
            query.layer_probe._tensor(topk_owner), topk_identity, "retained TopK view"
        )

    def unchanged_topk():
        if _raw(torch, topk_owner[:1]) != topk_before:
            raise ValueError("shared path changed the inherited TopK")

    def guard(function):
        def guarded(*args, **kwargs):
            nonlocal failed
            try:
                return function(*args, **kwargs)
            except BaseException:
                failed = True
                raise

        return guarded

    def save(role, value):
        metadata = query.layer_probe._tensor(value)
        raw = _raw(torch, value)
        _same(
            len(raw),
            math.prod(metadata["shape"]) * metadata["element_bytes"],
            role + " logical byte count",
        )
        descriptor = copy.deepcopy(capture(role, value))
        return {
            "tensor": metadata,
            "bytes": len(raw),
            "sha256": query.aot.sha256(raw),
            "artifact": descriptor,
        }

    def arguments(native, names, args, kwargs):
        if set(kwargs) - set(names) - {"grid", "launch_pdl", "num_warps", "warmup"}:
            raise ValueError("unrecognized original shared launch options")
        _same(kwargs.get("launch_pdl"), False, "launch PDL")
        _same(kwargs.get("warmup", False), False, "executed launch, not warmup")
        is_norm = native is native_norm
        _same(
            list(kwargs.get("grid", ())),
            [4, 1] if is_norm else [3, 1, 32],
            "original launch grid",
        )
        if "num_warps" in kwargs or not is_norm:
            _same(kwargs.get("num_warps"), 4 if is_norm else 1, "original launch warps")
        actual = dict(
            inspect.signature(native.fn)
            .bind(
                *args, **{key: value for key, value in kwargs.items() if key in names}
            )
            .arguments
        )
        _same(list(actual), names, "original source argument order")
        return actual

    def norm_run(*args, **kwargs):
        nonlocal topk_before
        stage([])
        actual = arguments(native_norm, norm._ARG_NAMES, args, kwargs)
        _validate_norm(actual, position)
        _same(actual["topk_indices_ptr"] is topk_owner, True, "inherited TopK argument")
        _same_storage(actual["mla_cache_ptr"], cache_owner, "layer MLA cache")
        for name in ("mla_cache_ds_scale_ptr", "mla_cache_ds_rope_ptr"):
            _same_storage(actual[name], actual["mla_cache_ptr"], name)
        _same_storage(actual["kv_ptr"], actual["q_c_ptr"], "QKV KV slice", 4096)
        _same_storage(actual["kpe_ptr"], actual["q_c_ptr"], "QKV PE slice", 5120)
        for name, owner in (
            ("q_rms_norm_w_ptr", attention.q_a_layernorm.weight),
            ("kv_rms_norm_w_ptr", attention.kv_a_layernorm.weight),
            ("kpe_rope_cos_sin_cache_ptr", attention.rotary_emb.cos_sin_cache),
            ("index_k_rope_cos_sin_cache_ptr", attention.rotary_emb.cos_sin_cache),
        ):
            _same(actual[name] is owner, True, name + " original owner")
        torch.cuda.synchronize()
        topk_before = _raw(torch, actual["topk_indices_ptr"][:1])
        for role, name in (
            ("positions", "pos_ptr"),
            ("slot_mapping", "slot_mapping_ptr"),
            ("q_c", "q_c_ptr"),
            ("kv_c", "kv_ptr"),
            ("k_pe", "kpe_ptr"),
            ("q_gamma", "q_rms_norm_w_ptr"),
            ("kv_gamma", "kv_rms_norm_w_ptr"),
        ):
            inputs[role] = save(role, actual[name])
        inputs["rope_row"] = save(
            "rope_row", actual["kpe_rope_cos_sin_cache_ptr"][position : position + 1]
        )
        inputs["inherited_topk"] = save("inherited_topk", topk_owner[:1])
        inputs["mla_cache_before"] = save(
            "mla_cache_before", actual["mla_cache_ptr"].view(torch.uint8)
        )
        kernel = original_norm(*args, **kwargs)
        torch.cuda.synchronize()
        unchanged_topk()
        compiled["norm"], artifacts["norm"] = _compiled(
            kernel,
            native_norm,
            actual,
            "norm",
            {"grid": list(kwargs["grid"]), "launch_pdl": kwargs["launch_pdl"]},
        )
        outputs["normalized_q"] = save("normalized_q", actual["q_c_out_ptr"])
        # The ds_mla allocation mixes FP8, FP32 scales and BF16 RoPE. Expose
        # it as raw uint8, never ask an artifact callback to test FP8 finiteness.
        outputs["mla_cache"] = save(
            "mla_cache", actual["mla_cache_ptr"].view(torch.uint8)
        )
        norm_arguments.update(actual)
        order.append("norm")
        return kernel

    def query_run(*args, **kwargs):
        stage(["norm"])
        actual = arguments(native_query, query.ARGUMENT_NAMES, args, kwargs)
        _validate_query(actual, position)
        _same_view(actual["pos_ptr"], norm_arguments["pos_ptr"], "same token position")
        for name in ("q_pe_cos_sin_ptr", "index_q_cos_sin_ptr"):
            _same(
                actual[name] is attention.rotary_emb.cos_sin_cache,
                True,
                name + " original owner",
            )
        _same(
            actual["mqa_q_fp8_ptr"] is actual["q_pe_out_ptr"],
            True,
            "original unused BF16 pack alias",
        )
        torch.cuda.synchronize()
        for role, name in (
            ("q_pe", "q_pe_ptr"),
            ("ql_nope", "ql_nope_ptr"),
            ("q_scale", "q_scale_ptr"),
        ):
            inputs[role] = save(role, actual[name])
        kernel = original_query(*args, **kwargs)
        torch.cuda.synchronize()
        unchanged_topk()
        compiled["query"], artifacts["query"] = _compiled(
            kernel,
            native_query,
            actual,
            "query",
            {
                "grid": list(kwargs["grid"]),
                "launch_pdl": kwargs["launch_pdl"],
                "num_warps": kwargs["num_warps"],
            },
        )
        outputs["q_pe_out"] = save("q_pe_out", actual["q_pe_out_ptr"])
        query_arguments.update(actual)
        order.append("query")
        return kernel

    def cat(*args, **kwargs):
        # guard is the sole private wrapper between us and the original caller.
        caller = sys._getframe(2)
        matched = (
            caller.f_code is forward.__code__
            and caller.f_locals.get("self") is attention.impl
        )
        del caller
        if not matched:
            return original_cat(*args, **kwargs)
        stage(["norm", "query"])
        if (
            len(args) != 1
            or type(args[0]) is not tuple
            or len(args[0]) != 2
            or kwargs != {"dim": -1}
        ):
            raise ValueError("unexpected shared backend concat")
        for actual, name in zip(args[0], ("ql_nope_ptr", "q_pe_out_ptr")):
            _same_view(actual, query_arguments[name], "concat " + name)
        value = original_cat(*args, **kwargs)
        torch.cuda.synchronize()
        _view(value, "torch.bfloat16", [1, 64, 576], "complete query", [36864, 576, 1])
        outputs["query"] = save("query", value)
        order.append("concat")
        return value

    try:
        with (
            patch.object(native_norm, "run", guard(norm_run)),
            patch.object(native_query, "run", guard(query_run)),
            patch.object(torch, "cat", guard(cat)),
        ):
            yield result
            stage(["norm", "query", "concat"])
            torch.cuda.synchronize()
            unchanged_topk()
            passed = True
    finally:
        result.clear()
        result.update(
            completed=passed,
            native_parity_verified=False,
            position=position,
            context_length=position + 1,
            call_order=order.copy(),
            inputs=copy.deepcopy(inputs),
            outputs=copy.deepcopy(outputs),
            compiled=copy.deepcopy(compiled),
            kernel_artifacts=copy.deepcopy(artifacts),
            inherited_topk_unchanged=passed,
            inherited_topk_identity=copy.deepcopy(topk_identity),
        )
