"""Qualify real Target M=2..5 at GLM-5.3's first TopK boundary."""

from __future__ import annotations

import hashlib
import inspect
import os
import sys
import time
from contextlib import contextmanager
from pathlib import Path

PARENT = Path(__file__).resolve().parent.parent
REPO = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(REPO / "src"), str(PARENT)]

import layer_forward_probe as forward
import layer_load_probe as load
import reference_profile
from full_generation_reference.capture import encoded
from mtp_reference import capture as pinned
from target_batch_reference import capture as batch

PREFIX_LENGTH = 2048
PREFIX_PALETTE = (9703, 11, 1879, 0)
TARGET_TOKEN_IDS = (358, 2776, 264, 220, 98360, 4666)
MAX_POSITIONS = 2112
BLOCK_SIZE = 64
MEMORY_CEILING = 96 * 1024**3
SPARSE_MLA_NATIVE = {
    "bytes": 997184,
    "sha256": "2f1c8752be9142895ec01c10f6a0f5eb3d1323fe9eff66b714667a4fa185a4df",
}
SM120_BACKEND_SOURCE = {
    "path": "vllm/v1/attention/backends/mla/flashinfer_mla_sparse_sm120.py",
    "upstream": {
        "bytes": 5660,
        "sha256": "dad776336da92d0a7f65cf1b6f1f53221a35e2c1236045057a8e963a36614808",
    },
    "installed": {
        "bytes": 7159,
        "sha256": "d665ef2109b0183d48e3541ecd24e9fa8e1dc3e410983bc29b8d997af9d7cd01",
    },
}


def boundary_descriptor(
    prefix_length: object, topk: object, suffix_positions: object
) -> dict[str, object]:
    if (
        isinstance(prefix_length, bool)
        or not isinstance(prefix_length, int)
        or isinstance(topk, bool)
        or not isinstance(topk, int)
        or prefix_length != topk
        or topk <= 0
    ):
        raise batch.TargetBatchError("the boundary prefix must equal positive TopK")
    descriptor = batch.causal_descriptor(suffix_positions, MAX_POSITIONS)
    if descriptor["positions"][0] != prefix_length:
        raise batch.TargetBatchError("suffix must start at the first ranking boundary")
    return descriptor


def target_fixture(batch_size: object) -> dict[str, object]:
    if isinstance(batch_size, bool) or not isinstance(batch_size, int):
        raise batch.TargetBatchError("Target batch size must be an integer")
    if not 2 <= batch_size <= 5:
        raise batch.TargetBatchError("Target batch size must be in [2, 5]")
    positions = tuple(range(PREFIX_LENGTH, PREFIX_LENGTH + batch_size))
    continuation_position = positions[-1] + 1
    if continuation_position >= MAX_POSITIONS:
        raise batch.TargetBatchError("Target fixture exceeds the admitted positions")
    return {
        "batch_size": batch_size,
        "suffix_ids": TARGET_TOKEN_IDS[:batch_size],
        "suffix_positions": positions,
        "continuation_id": TARGET_TOKEN_IDS[batch_size],
        "continuation_position": continuation_position,
    }


def _make_config(model_root: Path, batch_size: int):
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
        speculative_config={
            "method": "mtp",
            "num_speculative_tokens": batch_size - 1,
        },
        dtype="bfloat16",
        kv_cache_dtype="auto",
        disable_custom_all_reduce=True,
    ).create_engine_config()


def _ranked_topk(rows, causal_lengths: list[int], width: int) -> None:
    import torch

    if rows.dim() != 2 or rows.shape != (len(causal_lengths), width):
        raise batch.TargetBatchError("ranked TopK shape differs")
    for ordinal, causal_length in enumerate(causal_lengths):
        row = rows[ordinal]
        valid = row[row >= 0]
        expected = min(causal_length, width)
        if (
            bool((row < -1).any().item())
            or valid.numel() != expected
            or bool((valid >= causal_length).any().item())
            or torch.unique(valid).numel() != expected
        ):
            raise batch.TargetBatchError(
                f"TopK row {ordinal} is not a valid causal ranking"
            )


def _cache_digest(caches: dict[str, object]) -> str:
    digest = hashlib.sha256()
    for name in sorted(caches):
        raw = batch._raw(caches[name])
        digest.update(name.encode())
        digest.update(b"\0")
        digest.update(len(raw).to_bytes(8, "little"))
        digest.update(raw)
    return digest.hexdigest()


def _mapped_sparse_mla() -> dict[str, object]:
    paths = set()
    for line in Path("/proc/self/maps").read_text().splitlines():
        fields = line.split(maxsplit=5)
        if len(fields) == 6 and Path(fields[5]).name == "sparse_mla_sm120.so":
            paths.add(fields[5])
    if len(paths) != 1:
        raise batch.TargetBatchError("expected one mapped sparse_mla_sm120.so")
    path = Path(paths.pop()).resolve(strict=True)
    actual = {"bytes": path.stat().st_size, "sha256": pinned._file_sha(path)}
    if actual != SPARSE_MLA_NATIVE:
        raise batch.TargetBatchError("mapped sparse_mla_sm120.so identity differs")
    return {"path": str(path), **actual}


def _installed_sm120_callable(function, site: Path, source: Path) -> dict[str, object]:
    function = inspect.unwrap(getattr(function, "__func__", function))
    path = Path(inspect.getsourcefile(function) or "").resolve(strict=True)
    try:
        relative = str(path.relative_to(site))
    except ValueError as error:
        raise batch.TargetBatchError(
            "SM120 callable is outside the bound image"
        ) from error
    if relative != SM120_BACKEND_SOURCE["path"]:
        raise batch.TargetBatchError("SM120 callable source path differs")
    installed = {"bytes": path.stat().st_size, "sha256": pinned._file_sha(path)}
    upstream_path = source / relative
    upstream = {
        "bytes": upstream_path.stat().st_size,
        "sha256": pinned._file_sha(upstream_path),
    }
    if (
        installed != SM120_BACKEND_SOURCE["installed"]
        or upstream != SM120_BACKEND_SOURCE["upstream"]
    ):
        raise batch.TargetBatchError("SM120 backend source identity differs")
    return {
        "module": function.__module__,
        "qualname": function.__qualname__,
        "source": relative,
        "callable_sha256": hashlib.sha256(
            inspect.getsource(function).encode()
        ).hexdigest(),
        "reconciliation": {
            "status": "allowed-mismatch",
            "reason": "adds-valid-topk-length-empty-row-and-no-dense-prefill-handling",
            "upstream": upstream,
            "installed": installed,
        },
    }


@contextmanager
def _canonical_topk_order():
    """Make the selected sparse-attention set deterministic before reduction."""

    import torch
    import vllm.models.deepseek_v32.attention as attention

    original = attention.sparse_attn_indexer

    def canonical(*args, **kwargs):
        result = original(*args, **kwargs)
        q_quant = args[3] if len(args) > 3 else kwargs["q_quant"]
        rows = result[: int(q_quant.shape[0])]
        sentinel = torch.iinfo(rows.dtype).max
        ordered = torch.where(rows == -1, sentinel, rows).sort(dim=-1).values
        rows.copy_(torch.where(ordered == sentinel, -1, ordered))
        return result

    attention.sparse_attn_indexer = canonical
    try:
        yield
    finally:
        attention.sparse_attn_indexer = original


@contextmanager
def _observe_sparse_attention(layer):
    """Freeze the logits and exact query consumed by sparse MLA."""

    import torch
    from vllm.model_executor.layers import sparse_attn_indexer as indexer

    provider = type(layer.self_attn.impl)
    original_logits = indexer.fp8_fp4_paged_mqa_logits
    original_forward = provider.forward_mqa
    observed = {"logits": [], "mqa_q": []}

    def logits(*args, **kwargs):
        result = original_logits(*args, **kwargs)
        if not isinstance(result, torch.Tensor) or observed["logits"]:
            raise batch.TargetBatchError("sparse indexer logits call differs")
        observed["logits"].append(result.detach().clone())
        return result

    def forward_mqa(instance, q, *args, **kwargs):
        if instance is layer.self_attn.impl:
            if observed["mqa_q"]:
                raise batch.TargetBatchError("sparse MLA query call differs")
            value = torch.cat(q, dim=-1) if isinstance(q, tuple) else q
            observed["mqa_q"].append(value.detach().clone())
        return original_forward(instance, q, *args, **kwargs)

    indexer.fp8_fp4_paged_mqa_logits = logits
    provider.forward_mqa = forward_mqa
    try:
        yield observed
    finally:
        provider.forward_mqa = original_forward
        indexer.fp8_fp4_paged_mqa_logits = original_logits


def _execute_observed(layer, config, metadata, slots, positions, inputs, profile):
    import torch

    with _observe_sparse_attention(layer) as observed:
        result = batch._execute(
            layer, config, metadata, slots, positions, inputs, profile
        )
    if len(observed["logits"]) != 1 or len(observed["mqa_q"]) != 1:
        raise batch.TargetBatchError("sparse attention observation count differs")
    logits = observed["logits"][0].reshape(-1, observed["logits"][0].shape[-1])
    if logits.dim() != 2 or logits.shape[0] != positions.numel():
        raise batch.TargetBatchError("sparse indexer logits rank differs")
    with torch.inference_mode():
        for row, position in enumerate(positions.tolist()):
            causal_length = int(position) + 1
            if not 0 < causal_length <= logits.shape[1]:
                raise batch.TargetBatchError("sparse indexer causal extent differs")
            logits[row, causal_length:] = 0
    return (*result, logits, observed["mqa_q"][0])


def _build_prefix(layer, config, embeddings, topk, profile):
    import torch
    from vllm.v1.worker.workspace import init_workspace_manager, reset_workspace_manager

    reset_workspace_manager()
    init_workspace_manager(torch.device("cuda"))
    caches, layouts = forward._allocate_caches(
        layer, config, max_positions=MAX_POSITIONS
    )
    if not caches or any(
        bool(torch.count_nonzero(value).item()) for value in caches.values()
    ):
        raise batch.TargetBatchError("prefix did not start from fresh zero caches")
    started = time.monotonic()
    cuda_ms = 0.0
    for position in range(PREFIX_LENGTH):
        topk.fill_(-2)
        metadata, slots = forward._decode_metadata(layer, layouts, position)
        hidden, residual, indexer_wk, timing = batch._execute(
            layer,
            config,
            metadata,
            slots,
            torch.tensor([position], dtype=torch.int64, device="cuda"),
            embeddings[PREFIX_PALETTE[position % len(PREFIX_PALETTE)]],
            profile,
        )
        cuda_ms += timing["cuda_elapsed_ms"]
        del hidden, residual, indexer_wk
    _ranked_topk(topk[:1], [PREFIX_LENGTH], int(topk.shape[1]))
    snapshots = {name: value.detach().clone() for name, value in caches.items()}
    return (
        caches,
        layouts,
        snapshots,
        {
            "calls": PREFIX_LENGTH,
            "cuda_elapsed_ms": cuda_ms,
            "wall_elapsed_seconds": time.monotonic() - started,
            "cache_sha256": _cache_digest(snapshots),
        },
    )


def _clone_prefix(layer, config, snapshots):
    import torch
    from vllm.v1.worker.workspace import init_workspace_manager, reset_workspace_manager

    reset_workspace_manager()
    init_workspace_manager(torch.device("cuda"))
    caches, layouts = forward._allocate_caches(
        layer, config, max_positions=MAX_POSITIONS
    )
    if set(caches) != set(snapshots):
        raise batch.TargetBatchError("cloned cache inventory differs")
    for name, value in caches.items():
        value.copy_(snapshots[name])
    if _cache_digest(caches) != _cache_digest(snapshots):
        raise batch.TargetBatchError("cloned prefix cache differs")
    return caches, layouts


def _run_suffix(
    name,
    mode,
    layer,
    config,
    embeddings,
    topk,
    profile,
    output,
    caches,
    layouts,
    prefix,
    fixture,
):
    import torch

    directory = output / name
    directory.mkdir()
    suffix_ids = fixture["suffix_ids"]
    suffix_positions = fixture["suffix_positions"]
    continuation_id = fixture["continuation_id"]
    continuation_position = fixture["continuation_position"]
    descriptor = boundary_descriptor(
        PREFIX_LENGTH, int(topk.shape[1]), suffix_positions
    )
    if mode == "sequential-m1":
        hidden_rows, residual_rows, topk_rows, indexer_wk_rows, calls = (
            [],
            [],
            [],
            [],
            [],
        )
        logits_rows, mqa_q_rows = [], []
        for position, token_id in zip(suffix_positions, suffix_ids):
            topk.fill_(-2)
            metadata, slots = forward._decode_metadata(layer, layouts, position)
            hidden, residual, indexer_wk, timing, logits, mqa_q = _execute_observed(
                layer,
                config,
                metadata,
                slots,
                torch.tensor([position], dtype=torch.int64, device="cuda"),
                embeddings[token_id],
                profile,
            )
            topk_row = topk[0].detach().clone()
            _ranked_topk(topk_row.unsqueeze(0), [position + 1], int(topk.shape[1]))
            hidden_rows.append(hidden)
            residual_rows.append(residual)
            indexer_wk_rows.append(indexer_wk)
            logits_rows.append(logits)
            mqa_q_rows.append(mqa_q)
            topk_rows.append(topk_row)
            calls.append({"position": position, **timing})
        hidden = torch.cat(hidden_rows)
        residual = torch.cat(residual_rows)
        indexer_wk = torch.cat(indexer_wk_rows)
        indexer_logits = torch.cat(logits_rows)
        mqa_query = torch.cat(mqa_q_rows)
        suffix_topk = torch.stack(topk_rows)
    elif mode == "batched-target":
        topk.fill_(-2)
        metadata, slots = batch._metadata(layer, layouts, descriptor)
        hidden, residual, indexer_wk, timing, indexer_logits, mqa_query = (
            _execute_observed(
                layer,
                config,
                metadata,
                slots,
                torch.tensor(suffix_positions, dtype=torch.int64, device="cuda"),
                torch.cat([embeddings[token_id] for token_id in suffix_ids]),
                profile,
            )
        )
        suffix_topk = topk[: len(suffix_ids)].detach().clone()
        _ranked_topk(suffix_topk, descriptor["per_token_seq_lens"], int(topk.shape[1]))
        calls = [{"positions": list(suffix_positions), **timing}]
    else:
        raise batch.TargetBatchError("unknown suffix mode")

    suffix_hidden = hidden.detach().clone()
    suffix_residual = residual.detach().clone()
    suffix_indexer_wk = indexer_wk.detach().clone()
    suffix_cache = {key: value.detach().clone() for key, value in caches.items()}

    topk.fill_(-2)
    metadata, slots = forward._decode_metadata(layer, layouts, continuation_position)
    (
        continuation_hidden,
        continuation_residual,
        continuation_wk,
        continuation_timing,
        continuation_logits,
        continuation_mqa_query,
    ) = _execute_observed(
        layer,
        config,
        metadata,
        slots,
        torch.tensor([continuation_position], dtype=torch.int64, device="cuda"),
        embeddings[continuation_id],
        profile,
    )
    continuation_topk = topk[:1].detach().clone()
    _ranked_topk(continuation_topk, [continuation_position + 1], int(topk.shape[1]))
    continuation_cache = {key: value.detach().clone() for key, value in caches.items()}

    artifacts = {
        "hidden": batch._save_tensor(directory, "hidden", suffix_hidden),
        "residual": batch._save_tensor(directory, "residual", suffix_residual),
        "indexer_wk": batch._save_tensor(directory, "indexer-wk", suffix_indexer_wk),
        "indexer_logits": batch._save_tensor(
            directory, "indexer-logits", indexer_logits
        ),
        "mqa_query": batch._save_tensor(directory, "mqa-query", mqa_query),
        "topk": batch._save_tensor(directory, "topk", suffix_topk),
    }
    continuation_artifacts = {
        "hidden": batch._save_tensor(
            directory, "continuation-hidden", continuation_hidden
        ),
        "residual": batch._save_tensor(
            directory, "continuation-residual", continuation_residual
        ),
        "indexer_wk": batch._save_tensor(
            directory, "continuation-indexer-wk", continuation_wk
        ),
        "indexer_logits": batch._save_tensor(
            directory, "continuation-indexer-logits", continuation_logits
        ),
        "mqa_query": batch._save_tensor(
            directory, "continuation-mqa-query", continuation_mqa_query
        ),
        "topk": batch._save_tensor(directory, "continuation-topk", continuation_topk),
    }
    cache_receipts, raw_cache = {}, {}
    for ordinal, key in enumerate(sorted(caches)):
        row, before_raw, suffix_raw, suffix_delta = batch._save_cache_delta(
            directory, ordinal, prefix[key], suffix_cache[key], layouts[key]
        )
        continuation_row, continuation_raw, continuation_delta = (
            batch._save_continuation_cache_delta(
                directory, ordinal, suffix_cache[key], continuation_cache[key]
            )
        )
        row["continuation"] = continuation_row
        cache_receipts[key] = row
        raw_cache[key] = {
            "before": before_raw,
            "suffix_after": suffix_raw,
            "suffix_delta": suffix_delta,
            "continuation_after": continuation_raw,
            "continuation_delta": continuation_delta,
        }
    return {
        "receipt": {
            "directory": name,
            "calls": calls,
            "artifacts": artifacts,
            "continuation": {
                "position": continuation_position,
                "token_id": continuation_id,
                "call": continuation_timing,
                "artifacts": continuation_artifacts,
            },
            "caches": cache_receipts,
        },
        "hidden": suffix_hidden.cpu(),
        "residual": suffix_residual.cpu(),
        "indexer_wk": suffix_indexer_wk.cpu(),
        "indexer_logits": indexer_logits.detach().cpu(),
        "mqa_query": mqa_query.detach().cpu(),
        "topk": suffix_topk.cpu(),
        "continuation": {
            "hidden": continuation_hidden.detach().cpu(),
            "residual": continuation_residual.detach().cpu(),
            "indexer_wk": continuation_wk.detach().cpu(),
            "indexer_logits": continuation_logits.detach().cpu(),
            "mqa_query": continuation_mqa_query.detach().cpu(),
            "topk": continuation_topk.detach().cpu(),
        },
        "cache": raw_cache,
    }


def _topk_set_difference(left, right) -> dict[str, object]:
    rows = []
    for lhs, rhs in zip(left.tolist(), right.tolist()):
        left_set, right_set = set(lhs), set(rhs)
        rows.append(
            {
                "left_only": sorted(left_set - right_set),
                "right_only": sorted(right_set - left_set),
                "same_membership": left_set == right_set,
                "same_order": lhs == rhs,
            }
        )
    return {
        "rows": rows,
        "all_membership_equal": all(r["same_membership"] for r in rows),
    }


def run(args) -> dict[str, object]:
    if "torch" in sys.modules:
        raise batch.TargetBatchError("run the boundary probe before importing Torch")
    fixture = target_fixture(args.batch_size)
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
        raise batch.TargetBatchError("TopK boundary gate requires GB10 sm_121")
    if int(text["index_topk"]) != PREFIX_LENGTH:
        raise batch.TargetBatchError("official index_topk differs from boundary")
    vllm_source = args.vllm_source.resolve(strict=True)
    vllm_identity = pinned._verify_vllm_sources(vllm_source)
    config = _make_config(model_root, fixture["batch_size"])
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
        _canonical_topk_order(),
        forward._loaded_layer(
            model_root,
            0,
            config,
            torch.empty(
                (MAX_POSITIONS, PREFIX_LENGTH), dtype=torch.int32, device="cuda"
            ),
        ) as loaded,
    ):
        layer = loaded.module
        topk = layer.self_attn.topk_indices_buffer
        if (
            type(layer) is not DeepseekV32DecoderLayer
            or type(layer.self_attn) is not DeepseekV32Attention
            or type(layer.self_attn.impl) is not FlashInferMLASparseSM120Impl
            or load._is_moe_layer(text, 0)
            or layer.self_attn.indexer is None
        ):
            raise batch.TargetBatchError("official layer-0 topology differs")
        if (
            profile.identity["sources"]["image_id"] != pinned.REFERENCE_IMAGE_ID
            or profile.identity["runtime"]["batch_invariant"] is not False
        ):
            raise batch.TargetBatchError("frozen Worker profile differs")
        token_ids = set(
            PREFIX_PALETTE + fixture["suffix_ids"] + (fixture["continuation_id"],)
        )
        embeddings = {
            token_id: forward._read_tensor_row(
                model_root, "model.embed_tokens.weight", token_id
            ).to(device="cuda", dtype=config.model_config.dtype)
            for token_id in token_ids
        }
        prefix_caches, prefix_layouts, prefix, prefix_receipt = _build_prefix(
            layer, config, embeddings, topk, profile
        )
        del prefix_caches, prefix_layouts
        sequential_caches, sequential_layouts = _clone_prefix(layer, config, prefix)
        sequential = _run_suffix(
            "sequential-m1",
            "sequential-m1",
            layer,
            config,
            embeddings,
            topk,
            profile,
            output,
            sequential_caches,
            sequential_layouts,
            prefix,
            fixture,
        )
        del sequential_caches, sequential_layouts
        batched_caches, batched_layouts = _clone_prefix(layer, config, prefix)
        batched_name = "batched-m" + str(fixture["batch_size"])
        batched = _run_suffix(
            batched_name,
            "batched-target",
            layer,
            config,
            embeddings,
            topk,
            profile,
            output,
            batched_caches,
            batched_layouts,
            prefix,
            fixture,
        )
        comparison = {
            role: batch._tensor_difference(sequential[role], batched[role])
            for role in (
                "hidden",
                "residual",
                "indexer_wk",
                "indexer_logits",
                "mqa_query",
                "topk",
            )
        }
        comparison["topk_sets"] = _topk_set_difference(
            sequential["topk"], batched["topk"]
        )
        comparison["continuation"] = {
            role: batch._tensor_difference(
                sequential["continuation"][role], batched["continuation"][role]
            )
            for role in (
                "hidden",
                "residual",
                "indexer_wk",
                "indexer_logits",
                "mqa_query",
                "topk",
            )
        }
        comparison["continuation"]["topk_sets"] = _topk_set_difference(
            sequential["continuation"]["topk"],
            batched["continuation"]["topk"],
        )
        comparison["caches"] = {
            key: {
                "after_suffix": batch._byte_difference(
                    sequential["cache"][key]["suffix_after"],
                    batched["cache"][key]["suffix_after"],
                ),
                "suffix_xor_delta": batch._byte_difference(
                    sequential["cache"][key]["suffix_delta"],
                    batched["cache"][key]["suffix_delta"],
                ),
                "after_continuation": batch._byte_difference(
                    sequential["cache"][key]["continuation_after"],
                    batched["cache"][key]["continuation_after"],
                ),
                "continuation_xor_delta": batch._byte_difference(
                    sequential["cache"][key]["continuation_delta"],
                    batched["cache"][key]["continuation_delta"],
                ),
            }
            for key in sequential["cache"]
        }
        memory = {
            "allocated_bytes": torch.cuda.memory_allocated(),
            "reserved_bytes": torch.cuda.memory_reserved(),
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
            "rss_bytes": load._rss_bytes(),
        }
        if max(memory.values()) > MEMORY_CEILING:
            raise batch.TargetBatchError("boundary reference exceeded 96 GiB")
        worker_profile = profile.identity
        load_receipt = loaded.load_receipt
        site = Path(vllm.__file__).resolve(strict=True).parent.parent
        callable_identity = batch._callable_identity(
            layer.self_attn._sparse_indexer_and_attn, site, vllm_source
        )
        from vllm.model_executor.layers import sparse_attn_indexer as indexer
        from vllm.utils.flashinfer import (
            flashinfer_trtllm_batch_decode_with_kv_cache_mla,
        )

        provider_identities = {
            "sparse_indexer": batch._callable_identity(
                indexer.sparse_attn_indexer, site, vllm_source
            ),
            "sparse_mla_forward": _installed_sm120_callable(
                type(layer.self_attn.impl).forward_mqa, site, vllm_source
            ),
            "flashinfer_wrapper": batch._callable_identity(
                flashinfer_trtllm_batch_decode_with_kv_cache_mla,
                site,
                vllm_source,
            ),
        }
        sparse_mla_native = _mapped_sparse_mla()

    receipt = {
        "schema_version": 1,
        "kind": (
            "glm53-753b-target-layer0-m" + str(fixture["batch_size"]) + "-topk-boundary"
        ),
        "status": "diagnostic-complete",
        "scope": {
            "offline_only": True,
            "layer_id": 0,
            "target_batch_size": fixture["batch_size"],
            "causal_topk_ranking_exercised": True,
            "canonical_topk_order": True,
            "batch_invariance_claimed": False,
            "thresholds_relaxed": False,
        },
        "target": {
            "model_id": pinned.MODEL_ID,
            "revision": pinned.REVISION,
            "metadata_sources": target_sources,
        },
        "fixture": {
            "prefix_length": PREFIX_LENGTH,
            "prefix_palette": list(PREFIX_PALETTE),
            "suffix_ids": list(fixture["suffix_ids"]),
            "suffix": boundary_descriptor(
                PREFIX_LENGTH, PREFIX_LENGTH, fixture["suffix_positions"]
            ),
            "continuation_id": fixture["continuation_id"],
            "continuation_position": fixture["continuation_position"],
        },
        "implementation": {
            "runner_sha256": pinned._file_sha(Path(__file__).resolve()),
            "reference_image": pinned.REFERENCE_IMAGE,
            "reference_image_id": pinned.REFERENCE_IMAGE_ID,
            "vllm": vllm_identity,
            "worker_reference_profile": worker_profile,
            "sparse_indexer_callable": callable_identity,
            "provider_callables": provider_identities,
            "sparse_mla_native": sparse_mla_native,
            "helper_source_sha256": {
                "capture": pinned._file_sha(Path(batch.__file__).resolve()),
                "layer_forward_probe": pinned._file_sha(
                    Path(forward.__file__).resolve()
                ),
                "layer_load_probe": pinned._file_sha(Path(load.__file__).resolve()),
                "reference_profile": pinned._file_sha(
                    Path(reference_profile.__file__).resolve()
                ),
            },
            "persistent_topk_source_sha256": pinned._file_sha(
                vllm_source / "csrc/libtorch_stable/persistent_topk.cuh"
            ),
            "topk_order": {
                "kind": "ascending-token-index",
                "invalid_index": -1,
                "selection_membership_unchanged": True,
            },
            "indexer_logits_capture": {
                "valid_causal_prefix_preserved": True,
                "inactive_tail": "zeroed-after-provider-return",
                "live_provider_output_changed": False,
            },
            "cuda_device": torch.cuda.get_device_name(0),
            "cuda_capability": list(torch.cuda.get_device_capability(0)),
            "torch_version": torch.__version__,
        },
        "load": load_receipt,
        "prefix": prefix_receipt,
        "branches": {
            "sequential_m1": sequential["receipt"],
            "batched_target": batched["receipt"],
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
    parser.add_argument("--batch-size", type=int, choices=range(2, 6), required=True)
    parser.add_argument("--vllm-source", type=Path, required=True)
    parser.add_argument("--image-binding", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        receipt = run(args)
    except (batch.TargetBatchError, OSError, RuntimeError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print(
        "status="
        + str(receipt["status"])
        + " target_batch_size="
        + str(receipt["scope"]["target_batch_size"])
        + " topk_membership_equal="
        + str(receipt["comparison"]["topk_sets"]["all_membership_equal"])
        + " continuation_hidden_exact="
        + str(receipt["comparison"]["continuation"]["hidden"]["byte_exact"])
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
