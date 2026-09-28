"""Official native prefix 0..6 diagnostics for 65--128 supplied token IDs.

Seven actual pinned vLLM layers stay loaded with independent persistent native KV
caches. Every token starts from its official embedding and a fresh residual;
hidden/residual and shared indexer output flow through the complete prefix. The
same KV allocations are reset before replaying the complete sequence. This is
reference-only: not generation, full-model execution, Mirage acceptance, a UMA
ledger, or proof of the indexer's N > 2048 selection path. New captures remain
diagnostic until the complete Worker numerical profile is qualified.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections.abc import Callable
from contextlib import ExitStack
from importlib.metadata import version
from pathlib import Path

import layer_forward_probe as support
import layer_load_probe as load_support
from reference_profile import worker_reference_profile


class SequenceReferenceError(support.ForwardProbeError):
    """Raised when the bounded continuous sequence cannot prove its contract."""


# Source / pre-finalize / finalized bytes from the pinned official single-token
# receipt. Capacity calibration only: no numerical tensors come from this table.
_LOAD_PROFILE = (
    *((401_208_448, 401_995_200, 434_381_824),) * 3,
    *((9_872_030_144, 9_872_030_144, 9_976_062_976),) * 3,
    (9_881_601_152, 9_882_387_904, 9_986_484_224),
)


def prefix_memory_plan(memory_ceiling_bytes: int) -> dict[str, object]:
    """Reject an undersized run before importing Torch or loading native layers.

    Allow the finalized prefix plus one whole-layer FP8 source, its original
    native parameters, a BF16 conversion copy, and 16 GiB for runtime/KV/capture
    overhead. This conservative estimate is not a unique-owner UMA measurement.
    """
    if (
        isinstance(memory_ceiling_bytes, bool)
        or not isinstance(memory_ceiling_bytes, int)
        or not 0 < memory_ceiling_bytes <= 96 * 1024**3
    ):
        raise SequenceReferenceError(
            "counter ceiling must be positive and at most 96 GiB"
        )
    source = max(item[0] for item in _LOAD_PROFILE)
    before = max(item[1] for item in _LOAD_PROFILE)
    native = sum(item[2] for item in _LOAD_PROFILE)
    overhead = 16 * 1024**3
    peak = native + source + before + 2 * source + overhead
    if peak > memory_ceiling_bytes:
        raise SequenceReferenceError(
            f"prefix load estimate {peak} exceeds ceiling {memory_ceiling_bytes}; scope is fixed"
        )
    return {
        "native_parameter_bytes": native,
        "source_fp8_copy_bytes": source,
        "pre_finalize_copy_bytes": before,
        "bf16_conversion_copy_bytes": 2 * source,
        "runtime_kv_capture_allowance_bytes": overhead,
        "peak_estimate_bytes": peak,
        "uma_peak_measured": False,
        "calibration_receipt": "reports/glm53-753b-full-reference-repeat.json",
        "calibration_receipt_sha256": "e18f24330de984fb8726a2a4be2cbebb6f340061b4d100a603e80f620686f451",
    }


def validate_memory_stage(
    counters: dict[str, int], memory_ceiling_bytes: int, *, pending_bytes: int = 0
) -> None:
    """Stop before a pending native load; counters deliberately may overcount UMA."""
    if (
        any(
            counters[name] > memory_ceiling_bytes
            for name in (
                "peak_allocated_bytes",
                "peak_reserved_bytes",
                "rss_peak_bytes",
            )
        )
        or counters["reserved_bytes"] + counters["rss_bytes"] + pending_bytes
        > memory_ceiling_bytes
    ):
        raise SequenceReferenceError(
            "bounded reference counter/load reserve exceeded ceiling"
        )
    if counters["system_available_bytes"] < pending_bytes + 16 * 1024**3:
        raise SequenceReferenceError(
            "insufficient system headroom for bounded reference"
        )


def run_token_prefix(
    position: int,
    embedding: object,
    execute: Callable[
        [int, int, object, object | None], tuple[object, object, dict[str, object]]
    ],
) -> list[dict[str, object]]:
    """Schedule the fixed native prefix; the callback is the GPU boundary."""
    hidden, residual = embedding, None
    receipts = []
    for layer_id in range(7):
        hidden, residual, receipt = execute(layer_id, position, hidden, residual)
        receipts.append(receipt)
    return receipts


def _validate_tokens(value: object, max_positions: int, vocab_size: int) -> list[int]:
    if (
        isinstance(max_positions, bool)
        or not isinstance(max_positions, int)
        or not 65 <= max_positions <= 128
    ):
        raise SequenceReferenceError("sequence capacity must be between 65 and 128")
    load_support._positive_int(vocab_size, "vocab_size")
    if not isinstance(value, list) or not 65 <= len(value) <= max_positions:
        raise SequenceReferenceError(
            "supply 65--128 consecutive token IDs within capacity"
        )
    if any(
        isinstance(token, bool)
        or not isinstance(token, int)
        or not 0 <= token < vocab_size
        for token in value
    ):
        raise SequenceReferenceError("token IDs must be integers inside the vocabulary")
    return list(value)


def _validate_causal_topk(values: list[int], position: int, top_k: int) -> None:
    # ponytail: N <= 128 < K; a separate N > 2048 fixture must prove sparse selection.
    if (
        isinstance(position, bool)
        or not isinstance(position, int)
        or isinstance(top_k, bool)
        or not isinstance(top_k, int)
        or len(values) != top_k
        or not 0 <= position < top_k
        or any(
            isinstance(value, bool) or not isinstance(value, int) or value < -1
            for value in values
        )
        or sorted(value for value in values if value >= 0) != list(range(position + 1))
    ):
        raise SequenceReferenceError(
            f"invalid complete causal Top-K at position {position}"
        )


def validate_indexer_transition(
    before: list[int] | None, after: list[int], position: int, top_k: int
) -> None:
    """A producer emits current causal IDs; a consumer must preserve them exactly."""
    _validate_causal_topk(after, position, top_k)
    if before is not None:
        _validate_causal_topk(before, position, top_k)
        if before != after:
            raise SequenceReferenceError(
                f"shared indexer modified producer state at position {position}"
            )


def _run_twice(
    tokens: list[int],
    reset: Callable[[], None],
    step: Callable[[int, int], dict[str, object]],
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    passes = []
    for _ in range(2):
        reset()
        passes.append([step(position, token) for position, token in enumerate(tokens)])
    for position, (first, repeat) in enumerate(zip(*passes)):
        if first != repeat:
            raise SequenceReferenceError(f"reset replay differs at position {position}")
    return passes[0], passes[1]


def run_reference(
    model_root: Path,
    tokens_json: Path,
    image_binding: Path,
    output_root: Path,
    *,
    vllm_source: Path,
    max_positions: int = 128,
    memory_ceiling_bytes: int = 96 * 1024**3,
    capture_route_ids: bool = True,
) -> dict[str, object]:
    """Optionally omit only the Router ID hook for offline qualification.

    Other diagnostic state capture remains enabled; disabled route IDs cannot
    be validated or compared with reset replay. There is no CLI switch.
    """
    if type(capture_route_ids) is not bool:
        raise SequenceReferenceError("capture_route_ids must be a bool")
    # Reuse the authenticated official identity/install verifier; never a Mirage
    # numerical implementation. Import lazily so host scheduling tests need no Torch.
    import full_model_reference as full_reference
    from bridge_fixture import capture_official as official

    memory_plan = prefix_memory_plan(memory_ceiling_bytes)
    root = official._validate_model_root(model_root)
    binding = official.verify_reference_installation(image_binding)
    config = load_support._load_object(root / "config.json", "official config")
    text = load_support._validate_target(config, 6)
    tokens_payload = tokens_json.read_bytes()
    tokens = _validate_tokens(
        json.loads(tokens_payload),
        max_positions,
        load_support._positive_int(text.get("vocab_size"), "vocab_size"),
    )
    top_k = load_support._positive_int(text.get("index_topk"), "index_topk")
    if top_k <= max_positions or load_support._is_moe_layer(text, 0):
        raise SequenceReferenceError(
            "prefix sequence Oracle requires dense layer 0 and N < K"
        )
    output_root.mkdir(parents=True, exist_ok=False)

    import torch
    from safetensors.torch import save_file
    from vllm.config import set_current_vllm_config
    from vllm.forward_context import set_forward_context
    from vllm.v1.worker.workspace import init_workspace_manager, reset_workspace_manager

    if (
        torch.__version__ != binding["runtime"]["torch_version"]
        or version("vllm") != binding["runtime"]["vllm_version"]
    ):
        raise SequenceReferenceError("installed reference runtime versions differ")
    torch.cuda.set_device(0)
    if torch.cuda.get_device_capability(0) != (12, 1):
        raise SequenceReferenceError("official sequence gate requires SM121")
    vllm_config = support._make_vllm_config(root, max_positions, 64)
    torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    memory_stages = []

    def record_memory(stage: str, *, pending_bytes: int = 0) -> None:
        # CUDA and RSS can overlap on UMA. Adding current reserved + RSS is a
        # conservative stop signal, not unique ownership accounting. VmHWM and
        # CUDA peaks retain transient loading/finalization spikes between samples;
        # MemAvailable also exposes host-wide pressure/reclaimable file pages.
        process = {
            line.split()[0]: int(line.split()[1]) * 1024
            for line in Path("/proc/self/status").read_text().splitlines()
            if line.startswith(("VmRSS:", "VmHWM:"))
        }
        available = next(
            int(line.split()[1]) * 1024
            for line in Path("/proc/meminfo").read_text().splitlines()
            if line.startswith("MemAvailable:")
        )
        counters = {
            "allocated_bytes": torch.cuda.memory_allocated(),
            "reserved_bytes": torch.cuda.memory_reserved(),
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
            "rss_bytes": process["VmRSS:"],
            "rss_peak_bytes": process["VmHWM:"],
            "system_available_bytes": available,
        }
        memory_stages.append(
            {"stage": stage, "pending_load_reserve_bytes": pending_bytes, **counters}
        )
        diagnostic = {
            "status": "in-progress-not-accepted",
            "scope": "native prefix 0..6; counters are not a UMA ledger",
            "estimate": memory_plan,
            "stages": memory_stages,
        }
        try:
            validate_memory_stage(
                counters, memory_ceiling_bytes, pending_bytes=pending_bytes
            )
        except SequenceReferenceError:
            diagnostic["status"] = "aborted-counter-guard-not-accepted"
            support._atomic_json(output_root / "memory-stages.json", diagnostic)
            raise
        if ".load." in stage or stage.endswith("kv-ready"):
            support._atomic_json(output_root / "memory-stages.json", diagnostic)

    with (
        load_support._single_rank(vllm_config),
        set_current_vllm_config(vllm_config),
        worker_reference_profile(
            vllm_config, image_binding=image_binding, vllm_source=vllm_source
        ) as profile,
    ):
        topk_buffer = torch.empty(
            max_positions, top_k, dtype=torch.int32, device="cuda"
        )
        with ExitStack() as stack:
            loaded_layers = []
            layer_caches = []
            layer_layouts = []
            indexer_sources = []
            producer = None
            for layer_id, load_profile in enumerate(_LOAD_PROFILE):
                # Free only inactive allocator cache, never retained layer/KV
                # allocations. Peak counters still include the previous finalize.
                torch.cuda.empty_cache()
                remaining = _LOAD_PROFILE[layer_id:]
                pending = (
                    sum(item[2] for item in remaining)
                    + max(3 * item[0] + item[1] for item in remaining)
                    + memory_plan["runtime_kv_capture_allowance_bytes"]
                )
                record_memory(f"layer.{layer_id}.load.before", pending_bytes=pending)
                loaded = stack.enter_context(
                    support._loaded_layer(root, layer_id, vllm_config, topk_buffer)
                )
                observed = (
                    loaded.load_receipt["source_selection"]["source_bytes_yielded"],
                    loaded.load_receipt["before_finalize"]["parameter_bytes"],
                    loaded.load_receipt["after_finalize"]["parameter_bytes"],
                )
                record_memory(f"layer.{layer_id}.load.finalized")
                if any(actual > bound for actual, bound in zip(observed, load_profile)):
                    raise SequenceReferenceError(
                        "native load exceeded pinned capacity calibration"
                    )
                layer = loaded.module
                if layer.self_attn.indexer is not None:
                    producer = layer_id
                if producer is None:
                    raise SequenceReferenceError(
                        "prefix starts without a native indexer producer"
                    )
                indexer_sources.append(producer)
                caches, layouts = support._allocate_caches(
                    layer, vllm_config, max_positions=max_positions
                )
                loaded_layers.append(loaded)
                layer_caches.append(caches)
                layer_layouts.append(layouts)
                record_memory(f"layer.{layer_id}.kv-ready")
            if indexer_sources != [0, 1, 2, 2, 2, 2, 6]:
                raise SequenceReferenceError(
                    "native prefix indexer-sharing profile differs"
                )
            caches = {
                name: value for cache in layer_caches for name, value in cache.items()
            }
            layouts = {
                name: value
                for layout in layer_layouts
                for name, value in layout.items()
            }
            embeddings = {
                token: support._read_tensor_row(
                    root, "model.embed_tokens.weight", token
                ).to(device="cuda", dtype=vllm_config.model_config.dtype)
                for token in sorted(set(tokens))
            }
            record_memory("embeddings-ready")
            addresses = {name: cache.data_ptr() for name, cache in caches.items()}
            contexts = vllm_config.compilation_config.static_forward_context
            snapshots: list[dict[str, torch.Tensor]] = [{}, {}]
            pass_index = -1

            def reset() -> None:
                nonlocal pass_index
                pass_index += 1
                for name, cache in caches.items():
                    if contexts[name].kv_cache.data_ptr() != addresses[name]:
                        raise SequenceReferenceError(
                            "reset replaced a native KV allocation"
                        )
                    cache.zero_()
                topk_buffer.fill_(-2)
                torch.cuda.synchronize()
                if any(torch.count_nonzero(cache).item() for cache in caches.values()):
                    raise SequenceReferenceError("reset did not clear native KV state")
                record_memory(f"pass.{pass_index}.reset")

            def execute(layer_id, position, input_hidden, input_residual):
                layer = loaded_layers[layer_id].module
                caches = layer_caches[layer_id]
                layouts = layer_layouts[layer_id]
                metadata, slot_mapping = support._decode_metadata(
                    layer, layouts, position
                )
                # A write in tile 1 must not rewrite tile 0. Native packing is
                # opaque inside a tile, so compare complete historical tiles.
                history = {
                    name: cache[
                        : (position // int(layouts[name]["storage_block_size"]))
                        * int(layouts[name]["physical_blocks_per_logical_page"])
                    ].clone()
                    for name, cache in caches.items()
                }
                has_indexer = indexer_sources[layer_id] == layer_id
                before_topk = None
                if has_indexer:
                    topk_buffer.fill_(-2)
                else:
                    before_topk = topk_buffer[0].tolist()
                    _validate_causal_topk(before_topk, position, top_k)
                tensors = {"input_hidden": input_hidden.detach().clone()}
                if input_residual is not None:
                    tensors["input_residual"] = input_residual.detach().clone()
                is_moe = load_support._is_moe_layer(text, layer_id)
                with (
                    full_reference._capture_route(
                        layer, is_moe, capture=capture_route_ids
                    ) as route_captures,
                    profile.observe_norms() as norm_dispatch,
                    torch.inference_mode(),
                    set_forward_context(
                        metadata,
                        vllm_config,
                        num_tokens=1,
                        slot_mapping=slot_mapping,
                        skip_compiled=True,
                    ),
                ):
                    hidden, residual = layer(
                        torch.tensor([position], dtype=torch.long, device="cuda"),
                        input_hidden,
                        input_residual,
                    )
                    torch.cuda.synchronize()
                if hidden.shape != input_hidden.shape or residual.shape != hidden.shape:
                    raise SequenceReferenceError(
                        f"layer {layer_id} output/residual shape differs"
                    )
                row = topk_buffer[0]
                validate_indexer_transition(before_topk, row.tolist(), position, top_k)
                tensors.update(
                    {
                        "hidden": hidden,
                        "residual": residual,
                        "topk": row,
                        **caches,
                    }
                )
                if is_moe and capture_route_ids:
                    expected_k = load_support._positive_int(
                        text.get("num_experts_per_tok"), "num_experts_per_tok"
                    )
                    experts = load_support._positive_int(
                        text.get("n_routed_experts"), "n_routed_experts"
                    )
                    if len(route_captures) != 1 or tuple(route_captures[0].shape) != (
                        1,
                        expected_k,
                    ):
                        raise SequenceReferenceError(
                            f"layer {layer_id} route capture shape differs"
                        )
                    ids = route_captures[0]
                    if torch.unique(ids).numel() != expected_k or bool(
                        ((ids < 0) | (ids >= experts)).any().item()
                    ):
                        raise SequenceReferenceError(
                            f"layer {layer_id} route IDs are invalid"
                        )
                    tensors["route_ids"] = ids
                elif route_captures:
                    raise SequenceReferenceError(
                        f"dense layer {layer_id} emitted routes"
                    )
                receipt = {
                    name: support._tensor_receipt(value)
                    for name, value in tensors.items()
                }
                if not all(value["finite"] for value in receipt.values()):
                    raise SequenceReferenceError(
                        f"non-finite state at position {position}, layer {layer_id}"
                    )
                for name, cache in caches.items():
                    if (
                        contexts[name].kv_cache.data_ptr() != addresses[name]
                        or not receipt[name]["nonzero_count"]
                    ):
                        raise SequenceReferenceError(
                            "native KV allocation changed or stayed empty"
                        )
                    if not torch.equal(cache[: history[name].shape[0]], history[name]):
                        raise SequenceReferenceError(
                            "native cache rewrote a completed history tile"
                        )
                for name, value in tensors.items():
                    snapshots[pass_index][
                        f"position.{position}.layer.{layer_id}.{name}"
                    ] = value.detach().contiguous().cpu().clone()
                record_memory(f"pass.{pass_index}.position.{position}.layer.{layer_id}")
                return (
                    hidden,
                    residual,
                    {
                        "layer_id": layer_id,
                        "is_moe": is_moe,
                        "indexer_source_layer": indexer_sources[layer_id],
                        "input_residual_is_none": input_residual is None,
                        "norm_dispatch": norm_dispatch,
                        "tensors": receipt,
                    },
                )

            def step(position: int, token: int) -> dict[str, object]:
                # The actual checkpoint embedding enters layer 0 on *each* token.
                # The scheduler starts its residual afresh, without resetting KV.
                receipts = run_token_prefix(
                    position, embeddings[token].clone(), execute
                )
                return {"position": position, "token_id": token, "layers": receipts}

            reset_workspace_manager()
            init_workspace_manager(torch.device("cuda"))
            try:
                first, repeat = _run_twice(tokens, reset, step)
            finally:
                reset_workspace_manager()
            artifact_receipts = {}
            for name, values in zip(("first", "reset-replay"), snapshots):
                path = output_root / f"{name}.safetensors"
                save_file(values, path)
                artifact_receipts[name] = {
                    "file": path.name,
                    "bytes": path.stat().st_size,
                    "sha256": load_support._file_sha256(path),
                }
            record_memory("capture-saved")
            result = {
                "schema_version": 1,
                "kind": "glm-moe-dsa-prefix-sequence-reference",
                "status": "diagnostic-profile-pending-not-mirage-accepted",
                "fixed_gate": {
                    "all_states_finite": True,
                    "causal_topk_contains_each_position_once": True,
                    "shared_indexer_preserves_producer_order": True,
                    "token_residual_starts_fresh": True,
                    "completed_cache_tiles_preserved": True,
                    "reset_replay_tensors": "byte-exact at every position",
                    "route_ids_validated_and_reset_compared": capture_route_ids,
                },
                "scope": {
                    "layer_ids": list(range(7)),
                    "representative_layers": [0, 3, 6],
                    "official_embedding_and_native_prefix": True,
                    "all_seven_layers_remain_loaded": True,
                    "consecutive_supplied_tokens": True,
                    "native_kv_retained_between_tokens": True,
                    "same_allocation_reset_replay": True,
                    "full_model": False,
                    "generated_tokens": False,
                    "sparse_selection_n_gt_2048": False,
                    "whole_model_uma_budget_proven": False,
                },
                "target": {
                    "model_id": official.MODEL_ID,
                    "revision": official.MODEL_REVISION,
                    "config_sha256": official.CONFIG_SHA256,
                    "index_sha256": official.INDEX_SHA256,
                },
                "implementation": {
                    "route_ids_capture_enabled": capture_route_ids,
                    "worker_reference_profile": profile.identity,
                    "image_id": official.REFERENCE_IMAGE_ID,
                    "image_binding_sha256": load_support._file_sha256(image_binding),
                    "vllm_revision": binding["runtime"]["vllm_revision"],
                    "source_sha256": {
                        module.__name__: load_support._file_sha256(
                            Path(module.__file__)
                        )
                        for module in (support, load_support, official, full_reference)
                    },
                    "runner_sha256": load_support._file_sha256(Path(__file__)),
                    "torch_version": torch.__version__,
                    "vllm_version": version("vllm"),
                    "cuda_capability": [12, 1],
                },
                "fixture": {
                    "token_ids": tokens,
                    "max_positions": max_positions,
                    "block_size": 64,
                    "token_ids_sha256": support._canonical_sha256(tokens),
                    "tokens_file_sha256": hashlib.sha256(tokens_payload).hexdigest(),
                    "loads": [loaded.load_receipt for loaded in loaded_layers],
                    "indexer_source_layers": indexer_sources,
                    "cache_layouts": layouts,
                    "first": first,
                    "first_sha256": support._canonical_sha256(first),
                    "reset_replay_sha256": support._canonical_sha256(repeat),
                    "reset_replay_bitwise_equal": True,
                    "tile_boundary": [63, 64],
                    "reset_count": 1,
                },
                "artifacts": artifact_receipts,
                "resources": {
                    "counter_guard_only": True,
                    "counter_ceiling_bytes": memory_ceiling_bytes,
                    "preflight_estimate": memory_plan,
                    "memory_stages": memory_stages,
                    "system_headroom_minimum_bytes": 16 * 1024**3,
                    "uma_unique_owner_ledger": False,
                    "page_cache_peak_measured": False,
                    "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                    "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
                    "rss_bytes": load_support._rss_bytes(),
                    "elapsed_seconds": round(time.monotonic() - started, 6),
                },
            }
    # The receipt remains the sole publication marker; finish diagnostics first.
    support._atomic_json(
        output_root / "memory-stages.json",
        {
            "status": result["status"],
            "scope": "native prefix 0..6; counters are not a UMA ledger",
            "estimate": memory_plan,
            "stages": memory_stages,
        },
    )
    support._atomic_json(output_root / "receipt.json", result)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument(
        "--tokens-json",
        type=Path,
        required=True,
        help="JSON array of 65--128 token IDs",
    )
    parser.add_argument("--image-binding", type=Path, required=True)
    parser.add_argument("--vllm-source", type=Path, required=True)
    parser.add_argument(
        "--output-root", type=Path, required=True, help="must not already exist"
    )
    parser.add_argument("--max-positions", type=int, default=128)
    parser.add_argument("--memory-ceiling-bytes", type=int, default=96 * 1024**3)
    args = parser.parse_args()
    result = run_reference(
        args.model,
        args.tokens_json,
        args.image_binding,
        args.output_root,
        vllm_source=args.vllm_source,
        max_positions=args.max_positions,
        memory_ceiling_bytes=args.memory_ceiling_bytes,
    )
    print(f"status={result['status']} tokens={len(result['fixture']['token_ids'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
