"""Compare one real layer-0 M=2 Target call with two sequential M=1 calls.

This is an offline Adapter/reference diagnostic.  It uses the pinned official
GLM-5.3 checkpoint and vLLM/GB10 implementation, starts both branches from the
same four-token causal prefix, and records differences without declaring
batch invariance.  Mirage's online Runtime never imports this module.
"""

from __future__ import annotations

import hashlib
import inspect
import os
import sys
import time
from pathlib import Path

PARENT = Path(__file__).resolve().parent.parent
REPO = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(REPO / "src"), str(PARENT)]

import full_model_reference as full
import layer_forward_probe as forward
import layer_load_probe as load
import reference_profile
from full_generation_reference.capture import encoded, save_raw, sha
from mtp_reference import capture as pinned

PREFIX_IDS = (9703, 11, 1879, 0)
SUFFIX_IDS = (358, 2776)
SUFFIX_POSITIONS = (4, 5)
CONTINUATION_ID = 264
CONTINUATION_POSITION = 6
MAX_POSITIONS = 128
BLOCK_SIZE = 64
MEMORY_CEILING = 96 * 1024**3


class TargetBatchError(RuntimeError):
    """The bounded Target batch diagnostic could not prove its inputs."""


def _fail(message: str) -> None:
    raise TargetBatchError(message)


def causal_descriptor(positions: object, max_positions: object) -> dict[str, object]:
    """Return the one-request causal decode descriptor used by this probe."""

    if (
        not isinstance(positions, (list, tuple))
        or not positions
        or any(
            isinstance(value, bool) or not isinstance(value, int) for value in positions
        )
        or isinstance(max_positions, bool)
        or not isinstance(max_positions, int)
        or max_positions <= 0
    ):
        _fail("positions must be a non-empty integer sequence within a positive limit")
    values = list(positions)
    if values[0] < 0 or values != list(range(values[0], values[0] + len(values))):
        _fail("positions must be non-negative and contiguous")
    if values[-1] >= max_positions:
        _fail("positions exceed the bounded cache")
    per_token = [position + 1 for position in values]
    return {
        "num_reqs": 1,
        "query_len": len(values),
        "query_start_loc": [0, len(values)],
        "positions": values,
        "slot_mapping": values,
        "req_id_per_token": [0] * len(values),
        "request_seq_lens": [per_token[-1]],
        "per_token_seq_lens": per_token,
        "decode_lens": [len(values)],
    }


def fixture_contract(
    prefix_ids: object,
    suffix_ids: object,
    suffix_positions: object,
    max_positions: object,
) -> dict[str, object]:
    if (
        not isinstance(prefix_ids, (list, tuple))
        or not prefix_ids
        or not isinstance(suffix_ids, (list, tuple))
        or len(suffix_ids) != 2
        or any(
            isinstance(value, bool) or not isinstance(value, int) or value < 0
            for value in (*prefix_ids, *suffix_ids)
        )
    ):
        _fail(
            "fixture requires non-negative integer prefix IDs and exactly two suffix IDs"
        )
    descriptor = causal_descriptor(suffix_positions, max_positions)
    if descriptor["positions"][0] != len(prefix_ids):
        _fail("suffix positions must immediately follow the causal prefix")
    return {
        "prefix_ids": list(prefix_ids),
        "suffix_ids": list(suffix_ids),
        "suffix": descriptor,
    }


def _make_config(model_root: Path):
    from vllm.engine.arg_utils import EngineArgs

    return EngineArgs(
        model=str(model_root),
        language_model_only=True,
        max_model_len=MAX_POSITIONS,
        max_num_seqs=1,
        max_num_batched_tokens=MAX_POSITIONS,
        block_size=BLOCK_SIZE,
        tensor_parallel_size=1,
        pipeline_parallel_size=1,
        enforce_eager=True,
        enable_prefix_caching=False,
        speculative_config={"method": "mtp", "num_speculative_tokens": 1},
        dtype="bfloat16",
        kv_cache_dtype="auto",
        disable_custom_all_reduce=True,
    ).create_engine_config()


def _metadata(layer, layouts, descriptor):
    import torch
    from vllm.utils.deep_gemm import get_paged_mqa_logits_metadata
    from vllm.utils.platform_utils import num_compute_units
    from vllm.v1.attention.backends.mla.flashinfer_mla_sparse import (
        FlashInferMLASparseMetadata,
    )
    from vllm.v1.attention.backends.mla.indexer import (
        DeepSeekV32IndexerDecodeMetadata,
        DeepseekV32IndexerMetadata,
    )

    outer = layer.self_attn
    main_name = outer.layer_name
    main_layout = layouts.get(main_name)
    if main_layout is None:
        _fail("main MLA cache layout is absent")
    indexer = outer.indexer
    if indexer is None:
        _fail("layer 0 must own the full sparse indexer")
    indexer_name = indexer.k_cache.prefix
    indexer_layout = layouts.get(indexer_name)
    if indexer_layout is None:
        _fail("sparse-indexer cache layout is absent")

    device = torch.device("cuda")
    positions = torch.tensor(descriptor["positions"], dtype=torch.int64, device=device)
    query_start = torch.tensor(
        descriptor["query_start_loc"], dtype=torch.int32, device=device
    )
    request_lens = torch.tensor(
        descriptor["request_seq_lens"], dtype=torch.int32, device=device
    )
    per_token_lens = torch.tensor(
        [descriptor["per_token_seq_lens"]], dtype=torch.int32, device=device
    )
    decode_lens = torch.tensor(
        descriptor["decode_lens"], dtype=torch.int32, device=device
    )
    main_table = torch.tensor(
        [forward._cache_block_table(main_layout, descriptor["positions"][-1])],
        dtype=torch.int32,
        device=device,
    )
    indexer_table = torch.tensor(
        [
            forward._cache_block_table(
                indexer_layout, descriptor["positions"][-1], indexer=True
            )
        ],
        dtype=torch.int32,
        device=device,
    )
    schedule = get_paged_mqa_logits_metadata(
        per_token_lens,
        int(indexer_layout["storage_block_size"]),
        num_compute_units(device.index),
    )
    count = descriptor["query_len"]
    metadata = {
        main_name: FlashInferMLASparseMetadata(
            num_reqs=1,
            max_query_len=count,
            max_seq_len=descriptor["request_seq_lens"][0],
            num_actual_tokens=count,
            query_start_loc=query_start,
            slot_mapping=positions,
            block_table=main_table,
            req_id_per_token=torch.tensor(
                descriptor["req_id_per_token"], dtype=torch.int32, device=device
            ),
            seq_lens=request_lens,
            num_decodes=1,
            num_prefills=0,
            num_decode_tokens=count,
            prefill_max_seq_len=0,
            prefill=None,
            block_size=int(main_layout["kernel_block_size"]),
            topk_tokens=int(outer.topk_indices_buffer.shape[1]),
        ),
        indexer_name: DeepseekV32IndexerMetadata(
            seq_lens=request_lens,
            max_seq_len=descriptor["request_seq_lens"][0],
            slot_mapping=positions,
            num_decodes=1,
            num_decode_tokens=count,
            num_prefills=0,
            num_prefill_tokens=0,
            prefill=None,
            decode=DeepSeekV32IndexerDecodeMetadata(
                block_table=indexer_table,
                seq_lens=per_token_lens,
                decode_lens=decode_lens,
                requires_padding=False,
                schedule_metadata=schedule,
                global_seq_lens=None,
                per_req_decode_lens=decode_lens,
                decode_is_uniform=True,
                write_max_decode_len=count,
                indices=None,
            ),
        ),
    }
    return metadata, {main_name: positions}


def _raw(value) -> bytes:
    import torch

    return (
        value.detach()
        .contiguous()
        .reshape(-1)
        .view(torch.uint8)
        .cpu()
        .numpy()
        .tobytes()
    )


def _save_tensor(directory: Path, role: str, value) -> dict[str, object]:
    import torch

    dtypes = {
        torch.bfloat16: "BF16",
        torch.float32: "F32",
        torch.int32: "I32",
        torch.int64: "I64",
        torch.uint8: "U8",
    }
    if (
        value.dtype not in dtypes
        or value.device.type != "cuda"
        or value.device.index != 0
    ):
        _fail(f"unsupported CUDA capture tensor: {role}")
    frozen = value.detach().contiguous()
    if frozen.is_floating_point() and not bool(
        torch.isfinite(frozen.float()).all().item()
    ):
        _fail(f"non-finite capture tensor: {role}")
    return save_raw(
        directory,
        role,
        _raw(frozen),
        dtypes[frozen.dtype],
        list(frozen.shape),
        list(frozen.stride()),
    )


def _save_cache_delta(directory: Path, ordinal: int, before, after, layout):
    before_raw = _raw(before)
    after_raw = _raw(after)
    if len(before_raw) != len(after_raw):
        _fail("cache extent changed within a branch")
    delta = bytes(left ^ right for left, right in zip(before_raw, after_raw))
    changed = [index for index, value in enumerate(delta) if value]
    shape = [len(delta)]
    stride = [1]
    prefix = f"cache-{ordinal}"
    return (
        {
            "layout": layout,
            "before": save_raw(
                directory, prefix + "-before", before_raw, "U8", shape, stride
            ),
            "after": save_raw(
                directory, prefix + "-after", after_raw, "U8", shape, stride
            ),
            "xor_delta": save_raw(
                directory, prefix + "-xor", delta, "U8", shape, stride
            ),
            "changed_byte_count": len(changed),
            "first_changed_byte": changed[0] if changed else None,
            "last_changed_byte": changed[-1] if changed else None,
        },
        before_raw,
        after_raw,
        delta,
    )


def _save_continuation_cache_delta(
    directory: Path, ordinal: int, suffix_after, continuation_after
):
    suffix_raw = _raw(suffix_after)
    continuation_raw = _raw(continuation_after)
    if len(suffix_raw) != len(continuation_raw):
        _fail("cache extent changed during continuation")
    delta = bytes(left ^ right for left, right in zip(suffix_raw, continuation_raw))
    changed = [index for index, value in enumerate(delta) if value]
    shape = [len(delta)]
    stride = [1]
    prefix = f"cache-{ordinal}-continuation"
    return (
        {
            "after": save_raw(
                directory,
                prefix + "-after",
                continuation_raw,
                "U8",
                shape,
                stride,
            ),
            "xor_delta": save_raw(
                directory, prefix + "-xor", delta, "U8", shape, stride
            ),
            "changed_byte_count": len(changed),
            "first_changed_byte": changed[0] if changed else None,
            "last_changed_byte": changed[-1] if changed else None,
        },
        continuation_raw,
        delta,
    )


def _validate_topk(rows, causal_lengths: list[int]) -> None:
    import torch

    if rows.dim() != 2 or rows.shape[0] != len(causal_lengths):
        _fail("TopK row count differs from the causal query length")
    for ordinal, causal_length in enumerate(causal_lengths):
        row = rows[ordinal]
        valid = row[row >= 0]
        if bool((row < -1).any().item()) or valid.numel() != causal_length:
            _fail(f"TopK row {ordinal} has an invalid causal extent")
        expected = torch.arange(causal_length, dtype=torch.int32, device=row.device)
        if not torch.equal(torch.sort(valid).values, expected):
            _fail(f"TopK row {ordinal} is not the complete causal token set")


def _execute(layer, config, metadata, slots, positions, inputs, profile):
    import torch
    from vllm.forward_context import set_forward_context

    started = torch.cuda.Event(enable_timing=True)
    finished = torch.cuda.Event(enable_timing=True)
    projected_index_keys = []

    def capture_index_keys(_module, _inputs, result):
        value = result[0] if isinstance(result, tuple) else result
        if not isinstance(value, torch.Tensor):
            _fail("indexer wk projection did not return a Tensor")
        projected_index_keys.append(value.detach().clone())

    hook = layer.self_attn.indexer.wk_weights_proj.register_forward_hook(
        capture_index_keys
    )
    wall = time.monotonic()
    started.record()
    try:
        with (
            full._capture_route(layer, False) as routes,
            profile.observe_norms() as norms,
            torch.inference_mode(),
            set_forward_context(
                metadata,
                config,
                num_tokens=int(positions.numel()),
                slot_mapping=slots,
                skip_compiled=True,
            ),
        ):
            hidden, residual = layer(positions, inputs.clone(), None)
    finally:
        hook.remove()
    finished.record()
    torch.cuda.synchronize()
    if len(projected_index_keys) != 1:
        _fail("layer call did not produce exactly one indexer wk projection")
    if routes:
        _fail("dense layer 0 unexpectedly emitted routed Expert IDs")
    if tuple(hidden.shape) != tuple(inputs.shape) or tuple(residual.shape) != tuple(
        inputs.shape
    ):
        _fail("layer output shape differs from its input")
    return (
        hidden,
        residual,
        projected_index_keys[0],
        {
            "cuda_elapsed_ms": float(started.elapsed_time(finished)),
            "wall_elapsed_seconds": time.monotonic() - wall,
            "norm_dispatch": norms,
        },
    )


def _run_branch(name, layer, config, embeddings, topk, profile, output):
    import torch
    from vllm.v1.worker.workspace import init_workspace_manager, reset_workspace_manager

    directory = output / name
    directory.mkdir()
    reset_workspace_manager()
    init_workspace_manager(torch.device("cuda"))
    caches, layouts = forward._allocate_caches(
        layer, config, max_positions=MAX_POSITIONS
    )
    if not caches or any(
        bool(torch.count_nonzero(value).item()) for value in caches.values()
    ):
        _fail(f"{name} branch did not start from fresh zero caches")

    calls = []
    for position, token_id in enumerate(PREFIX_IDS):
        topk.fill_(-2)
        metadata, slots = forward._decode_metadata(layer, layouts, position)
        hidden, residual, indexer_wk, timing = _execute(
            layer,
            config,
            metadata,
            slots,
            torch.tensor([position], dtype=torch.int64, device="cuda"),
            embeddings[token_id],
            profile,
        )
        _validate_topk(topk[:1], [position + 1])
        calls.append({"phase": "prefix-m1", "position": position, **timing})
        del hidden, residual, indexer_wk

    cache_before = {key: value.detach().clone() for key, value in caches.items()}
    suffix_descriptor = causal_descriptor(SUFFIX_POSITIONS, MAX_POSITIONS)
    if name == "sequential-m1":
        hidden_rows, residual_rows, topk_rows, indexer_wk_rows = [], [], [], []
        for position, token_id in zip(SUFFIX_POSITIONS, SUFFIX_IDS):
            topk.fill_(-2)
            metadata, slots = forward._decode_metadata(layer, layouts, position)
            hidden, residual, indexer_wk, timing = _execute(
                layer,
                config,
                metadata,
                slots,
                torch.tensor([position], dtype=torch.int64, device="cuda"),
                embeddings[token_id],
                profile,
            )
            _validate_topk(topk[:1], [position + 1])
            hidden_rows.append(hidden)
            residual_rows.append(residual)
            topk_rows.append(topk[0].detach().clone())
            indexer_wk_rows.append(indexer_wk)
            calls.append({"phase": "suffix-m1", "position": position, **timing})
        hidden = torch.cat(hidden_rows)
        residual = torch.cat(residual_rows)
        suffix_topk = torch.stack(topk_rows)
        suffix_indexer_wk = torch.cat(indexer_wk_rows)
    elif name == "batched-m2":
        topk.fill_(-2)
        metadata, slots = _metadata(layer, layouts, suffix_descriptor)
        suffix_inputs = torch.cat([embeddings[token_id] for token_id in SUFFIX_IDS])
        hidden, residual, suffix_indexer_wk, timing = _execute(
            layer,
            config,
            metadata,
            slots,
            torch.tensor(SUFFIX_POSITIONS, dtype=torch.int64, device="cuda"),
            suffix_inputs,
            profile,
        )
        suffix_topk = topk[:2].detach().clone()
        _validate_topk(suffix_topk, suffix_descriptor["per_token_seq_lens"])
        calls.append(
            {"phase": "suffix-m2", "positions": list(SUFFIX_POSITIONS), **timing}
        )
    else:
        _fail("unknown diagnostic branch")

    suffix_hidden = hidden.detach().clone()
    suffix_residual = residual.detach().clone()
    suffix_topk = suffix_topk.detach().clone()
    suffix_cache_after = {
        key: value.detach().clone() for key, value in caches.items()
    }

    topk.fill_(-2)
    continuation_metadata, continuation_slots = forward._decode_metadata(
        layer, layouts, CONTINUATION_POSITION
    )
    (
        continuation_hidden,
        continuation_residual,
        continuation_indexer_wk,
        continuation_timing,
    ) = _execute(
        layer,
        config,
        continuation_metadata,
        continuation_slots,
        torch.tensor([CONTINUATION_POSITION], dtype=torch.int64, device="cuda"),
        embeddings[CONTINUATION_ID],
        profile,
    )
    continuation_topk = topk[:1].detach().clone()
    _validate_topk(continuation_topk, [CONTINUATION_POSITION + 1])
    continuation_cache_after = {
        key: value.detach().clone() for key, value in caches.items()
    }

    artifacts = {
        "hidden": _save_tensor(directory, "hidden", suffix_hidden),
        "residual": _save_tensor(directory, "residual", suffix_residual),
        "topk": _save_tensor(directory, "topk", suffix_topk),
        "indexer_wk": _save_tensor(directory, "indexer-wk", suffix_indexer_wk),
    }
    continuation_artifacts = {
        "hidden": _save_tensor(
            directory, "continuation-hidden", continuation_hidden
        ),
        "residual": _save_tensor(
            directory, "continuation-residual", continuation_residual
        ),
        "topk": _save_tensor(directory, "continuation-topk", continuation_topk),
        "indexer_wk": _save_tensor(
            directory, "continuation-indexer-wk", continuation_indexer_wk
        ),
    }
    cache_rows = {}
    raw_cache = {}
    for ordinal, key in enumerate(sorted(caches)):
        row, before_raw, after_raw, delta = _save_cache_delta(
            directory,
            ordinal,
            cache_before[key],
            suffix_cache_after[key],
            layouts[key],
        )
        continuation_row, continuation_raw, continuation_delta = (
            _save_continuation_cache_delta(
                directory,
                ordinal,
                suffix_cache_after[key],
                continuation_cache_after[key],
            )
        )
        row["continuation"] = continuation_row
        cache_rows[key] = row
        raw_cache[key] = {
            "before": before_raw,
            "suffix_after": after_raw,
            "suffix_delta": delta,
            "continuation_after": continuation_raw,
            "continuation_delta": continuation_delta,
        }
    return {
        "receipt": {
            "directory": name,
            "fresh_zero_cache": True,
            "calls": calls,
            "artifacts": artifacts,
            "continuation": {
                "position": CONTINUATION_POSITION,
                "token_id": CONTINUATION_ID,
                "call": continuation_timing,
                "artifacts": continuation_artifacts,
            },
            "caches": cache_rows,
            "routing": {
                "available": False,
                "reason": "official layer 0 is dense and has no MoE Router",
            },
        },
        "hidden": suffix_hidden.cpu(),
        "residual": suffix_residual.cpu(),
        "topk": suffix_topk.detach().cpu(),
        "indexer_wk": suffix_indexer_wk.detach().cpu(),
        "continuation": {
            "hidden": continuation_hidden.detach().cpu(),
            "residual": continuation_residual.detach().cpu(),
            "topk": continuation_topk.detach().cpu(),
            "indexer_wk": continuation_indexer_wk.detach().cpu(),
        },
        "cache": raw_cache,
    }


def _tensor_difference(left, right) -> dict[str, object]:
    import torch

    if left.dtype != right.dtype or tuple(left.shape) != tuple(right.shape):
        _fail("comparison tensor dtype/shape differs")
    left_raw, right_raw = _raw(left), _raw(right)
    different = int(torch.count_nonzero(left != right).item())
    row = {
        "dtype": str(left.dtype),
        "shape": list(left.shape),
        "byte_exact": left_raw == right_raw,
        "differing_elements": different,
        "left_sha256": sha(left_raw),
        "right_sha256": sha(right_raw),
    }
    if left.is_floating_point():
        lhs, rhs = left.float().reshape(-1), right.float().reshape(-1)
        row.update(
            max_abs=float(torch.max(torch.abs(lhs - rhs)).item()),
            cosine=float(torch.nn.functional.cosine_similarity(lhs, rhs, dim=0).item()),
        )
    return row


def _byte_difference(left: bytes, right: bytes) -> dict[str, object]:
    if len(left) != len(right):
        _fail("comparison byte extent differs")
    changed = [index for index, (a, b) in enumerate(zip(left, right)) if a != b]
    return {
        "bytes": len(left),
        "byte_exact": not changed,
        "differing_bytes": len(changed),
        "first_differing_byte": changed[0] if changed else None,
        "last_differing_byte": changed[-1] if changed else None,
        "left_sha256": sha(left),
        "right_sha256": sha(right),
    }


def _callable_identity(function, site: Path, source: Path) -> dict[str, object]:
    function = inspect.unwrap(getattr(function, "__func__", function))
    path = Path(inspect.getsourcefile(function) or "").resolve(strict=True)
    try:
        relative = path.relative_to(site)
    except ValueError as error:
        raise TargetBatchError(
            "vLLM callable is outside the bound installation"
        ) from error
    installed_sha = pinned._file_sha(path)
    upstream = source / relative
    if not upstream.is_file() or pinned._file_sha(upstream) != installed_sha:
        _fail(f"installed/check-out callable source differs: {relative}")
    return {
        "module": function.__module__,
        "qualname": function.__qualname__,
        "source": str(relative),
        "source_sha256": installed_sha,
        "callable_sha256": hashlib.sha256(
            inspect.getsource(function).encode()
        ).hexdigest(),
    }


def run(args) -> dict[str, object]:
    if "torch" in sys.modules:
        _fail(
            "run the Target batch reference in a fresh process before importing Torch"
        )
    fixture = fixture_contract(PREFIX_IDS, SUFFIX_IDS, SUFFIX_POSITIONS, MAX_POSITIONS)
    output = pinned._safe_output_root(args.output)
    for variable, name in (
        ("DG_JIT_CACHE_DIR", "deepgemm-cache"),
        ("TRITON_CACHE_DIR", "triton-cache"),
    ):
        directory = output / name
        directory.mkdir()
        os.environ[variable] = str(directory)
    model_root = args.source.resolve(strict=True)
    text, _, target_sources = pinned._validate_target(model_root)

    import torch
    import vllm
    from vllm.config import set_current_vllm_config
    from vllm.models.deepseek_v32.attention import DeepseekV32Attention
    from vllm.models.deepseek_v32.nvidia.model import DeepseekV32DecoderLayer
    from vllm.v1.attention.backends.mla.flashinfer_mla_sparse_sm120 import (
        FlashInferMLASparseSM120Impl,
    )

    torch.cuda.set_device(0)
    if torch.cuda.get_device_capability(0) != (12, 1):
        _fail("Target batch gate requires GB10 sm_121")
    vllm_source = args.vllm_source.resolve(strict=True)
    vllm_identity = pinned._verify_vllm_sources(vllm_source)
    config = _make_config(model_root)
    started = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    with (
        load._single_rank(config),
        set_current_vllm_config(config),
        reference_profile.worker_reference_profile(
            config,
            image_binding=args.image_binding,
            vllm_source=vllm_source,
            pdl_enabled=False,
        ) as profile,
    ):
        if profile.identity["sources"]["image_id"] != pinned.REFERENCE_IMAGE_ID:
            _fail("container image differs from the pinned reference")
        topk = torch.empty(
            (MAX_POSITIONS, int(text["index_topk"])),
            dtype=torch.int32,
            device="cuda",
        )
        with forward._loaded_layer(model_root, 0, config, topk) as loaded:
            layer = loaded.module
            if (
                type(layer) is not DeepseekV32DecoderLayer
                or type(layer.self_attn) is not DeepseekV32Attention
                or type(layer.self_attn.impl) is not FlashInferMLASparseSM120Impl
                or layer.self_attn.indexer is None
                or load._is_moe_layer(text, 0)
            ):
                _fail("actual layer-0/provider topology differs")
            embeddings = {
                token_id: forward._read_tensor_row(
                    model_root, "model.embed_tokens.weight", token_id
                ).to(device="cuda", dtype=config.model_config.dtype)
                for token_id in (*PREFIX_IDS, *SUFFIX_IDS, CONTINUATION_ID)
            }
            sequential = _run_branch(
                "sequential-m1", layer, config, embeddings, topk, profile, output
            )
            batched = _run_branch(
                "batched-m2", layer, config, embeddings, topk, profile, output
            )
            for key in sequential["cache"]:
                if (
                    sequential["cache"][key]["before"]
                    != batched["cache"][key]["before"]
                ):
                    _fail(
                        f"fresh branches have different four-token prefix cache: {key}"
                    )
            site = Path(vllm.__file__).resolve(strict=True).parent.parent
            callables = {
                "decoder_forward": _callable_identity(layer.forward, site, vllm_source),
                "attention_forward": _callable_identity(
                    layer.self_attn.forward, site, vllm_source
                ),
                "sparse_indexer_and_attention": _callable_identity(
                    layer.self_attn._sparse_indexer_and_attn, site, vllm_source
                ),
            }
            load_receipt = loaded.load_receipt
            provider = {
                "decoder": type(layer).__module__ + "." + type(layer).__name__,
                "attention": type(layer.self_attn).__module__
                + "."
                + type(layer.self_attn).__name__,
                "attention_impl": type(layer.self_attn.impl).__module__
                + "."
                + type(layer.self_attn.impl).__name__,
                "indexer": type(layer.self_attn.indexer).__module__
                + "."
                + type(layer.self_attn.indexer).__name__,
            }
        cache_comparison = {
            key: {
                "after_suffix": _byte_difference(
                    sequential["cache"][key]["suffix_after"],
                    batched["cache"][key]["suffix_after"],
                ),
                "suffix_xor_delta": _byte_difference(
                    sequential["cache"][key]["suffix_delta"],
                    batched["cache"][key]["suffix_delta"],
                ),
                "after_continuation": _byte_difference(
                    sequential["cache"][key]["continuation_after"],
                    batched["cache"][key]["continuation_after"],
                ),
                "continuation_xor_delta": _byte_difference(
                    sequential["cache"][key]["continuation_delta"],
                    batched["cache"][key]["continuation_delta"],
                ),
            }
            for key in sequential["cache"]
        }
        comparison = {
            "hidden": _tensor_difference(sequential["hidden"], batched["hidden"]),
            "residual": _tensor_difference(sequential["residual"], batched["residual"]),
            "topk": _tensor_difference(sequential["topk"], batched["topk"]),
            "indexer_wk": _tensor_difference(
                sequential["indexer_wk"], batched["indexer_wk"]
            ),
            "continuation": {
                role: _tensor_difference(
                    sequential["continuation"][role],
                    batched["continuation"][role],
                )
                for role in ("hidden", "residual", "topk", "indexer_wk")
            },
            "caches": cache_comparison,
        }
        worker_profile = profile.identity
        memory = {
            "allocated_bytes": torch.cuda.memory_allocated(),
            "reserved_bytes": torch.cuda.memory_reserved(),
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
            "rss_bytes": load._rss_bytes(),
        }
        if max(memory.values()) > MEMORY_CEILING:
            _fail("bounded Target batch reference exceeded the 96 GiB gate")

    receipt = {
        "schema_version": 1,
        "kind": "glm53-753b-target-layer0-m2-reference",
        "status": "diagnostic-complete",
        "scope": {
            "offline_only": True,
            "online_runtime_dependency": False,
            "layer_id": 0,
            "real_m2_call": True,
            "m2_implemented_as_loop": False,
            "batch_invariance_claimed": False,
            "thresholds_relaxed": False,
        },
        "target": {
            "model_id": pinned.MODEL_ID,
            "revision": pinned.REVISION,
            "config_sha256": pinned.CONFIG_SHA256,
            "index_sha256": pinned.INDEX_SHA256,
            "metadata_sources": target_sources,
        },
        "fixture": {
            **fixture,
            "continuation": {
                "token_id": CONTINUATION_ID,
                "position": CONTINUATION_POSITION,
            },
        },
        "implementation": {
            "runner_sha256": pinned._file_sha(Path(__file__).resolve()),
            "reference_image": pinned.REFERENCE_IMAGE,
            "reference_image_id": pinned.REFERENCE_IMAGE_ID,
            "vllm": vllm_identity,
            "worker_reference_profile": worker_profile,
            "provider": provider,
            "callables": callables,
            "cuda_device": torch.cuda.get_device_name(0),
            "cuda_capability": list(torch.cuda.get_device_capability(0)),
            "torch_version": torch.__version__,
        },
        "load": load_receipt,
        "branches": {
            "sequential_m1": sequential["receipt"],
            "batched_m2": batched["receipt"],
        },
        "comparison": comparison,
        "memory": memory,
        "memory_ceiling_bytes": MEMORY_CEILING,
        "elapsed_seconds": time.monotonic() - started,
    }
    raw = encoded(receipt)
    with (output / "receipt.json").open("xb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    descriptor = os.open(output, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
    return receipt


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--vllm-source", type=Path, required=True)
    parser.add_argument("--image-binding", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        receipt = run(args)
    except (TargetBatchError, OSError, RuntimeError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print(
        "status="
        + str(receipt["status"])
        + " hidden_byte_exact="
        + str(receipt["comparison"]["hidden"]["byte_exact"])
        + " topk_byte_exact="
        + str(receipt["comparison"]["topk"]["byte_exact"])
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
