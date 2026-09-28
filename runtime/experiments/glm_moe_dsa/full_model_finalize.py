"""Strictly finalize a completed layer-streamed GLM-5.3 reference state.

This offline recovery tool exists so that an expensive, immutable 78-layer
reference run is not discarded when only its final norm/logits stage fails. It
accepts no partial prefix: the original runner identity, all durable carry
receipts, and every layer receipt must close before the official vLLM output
head is loaded. Mirage's online Runtime never imports this module.
"""

from __future__ import annotations

import argparse
import time
from importlib.metadata import version
from pathlib import Path

import full_model_reference as reference
import layer_forward_probe as support
import layer_load_probe as load_support


def _require_dict(value: object, label: str) -> dict[str, object]:
    if not isinstance(value, dict):
        raise support.ForwardProbeError(f"{label} is not an object")
    return value


def _require_tensor_receipt(
    value: object,
    label: str,
    expected_shape: list[int],
) -> dict[str, object]:
    receipt = _require_dict(value, label)
    digest = receipt.get("sha256")
    if (
        receipt.get("shape") != expected_shape
        or receipt.get("finite") is not True
        or not isinstance(digest, str)
    ):
        raise support.ForwardProbeError(f"{label} is not a closed finite receipt")
    load_support._validate_sha256(digest, f"{label} hash")
    return receipt


def _validate_complete_layers(
    layers: object,
    text: dict[str, object],
    layer_count: int,
) -> list[dict[str, object]]:
    if not isinstance(layers, list) or len(layers) != layer_count:
        raise support.ForwardProbeError("reference does not contain every main layer")
    hidden_size = load_support._positive_int(text.get("hidden_size"), "hidden_size")
    expert_count = load_support._positive_int(
        text.get("n_routed_experts"), "n_routed_experts"
    )
    route_width = load_support._positive_int(
        text.get("num_experts_per_tok"), "num_experts_per_tok"
    )
    index_topk = load_support._positive_int(text.get("index_topk"), "index_topk")
    result: list[dict[str, object]] = []
    for layer_id, raw in enumerate(layers):
        row = _require_dict(raw, f"layer {layer_id}")
        expected_moe = load_support._is_moe_layer(text, layer_id)
        if row.get("layer_id") != layer_id or row.get("is_moe") is not expected_moe:
            raise support.ForwardProbeError(
                f"layer {layer_id} identity or dense/MoE classification is invalid"
            )
        execution = _require_dict(row.get("execution"), f"layer {layer_id} execution")
        hidden = _require_tensor_receipt(
            execution.get("hidden"), f"layer {layer_id} hidden", [1, hidden_size]
        )
        residual = _require_tensor_receipt(
            execution.get("residual"), f"layer {layer_id} residual", [1, hidden_size]
        )
        if (
            hidden.get("dtype") != "torch.bfloat16"
            or residual.get("dtype") != "torch.bfloat16"
        ):
            raise support.ForwardProbeError(f"layer {layer_id} carry dtype is invalid")

        load = _require_dict(row.get("load"), f"layer {layer_id} load")
        selection = _require_dict(
            load.get("source_selection"), f"layer {layer_id} source selection"
        )
        tensor_count = selection.get("tensor_count")
        yielded_count = selection.get("source_tensors_yielded")
        yielded_bytes = selection.get("source_bytes_yielded")
        if (
            selection.get("layer_id") != layer_id
            or isinstance(tensor_count, bool)
            or not isinstance(tensor_count, int)
            or tensor_count <= 0
            or yielded_count != tensor_count
            or isinstance(yielded_bytes, bool)
            or not isinstance(yielded_bytes, int)
            or yielded_bytes <= 0
        ):
            raise support.ForwardProbeError(
                f"layer {layer_id} source-load receipt is incomplete"
            )
        for stage in ("before_finalize", "after_finalize"):
            inventory = _require_dict(
                load.get(stage), f"layer {layer_id} {stage} inventory"
            )
            for key in ("parameter_count", "parameter_bytes"):
                value = inventory.get(key)
                if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                    raise support.ForwardProbeError(
                        f"layer {layer_id} {stage} {key} is invalid"
                    )
            digest = inventory.get("inventory_sha256")
            if not isinstance(digest, str):
                raise support.ForwardProbeError(
                    f"layer {layer_id} {stage} hash is invalid"
                )
            load_support._validate_sha256(
                digest, f"layer {layer_id} {stage} inventory hash"
            )

        attention = _require_dict(
            execution.get("attention"), f"layer {layer_id} attention"
        )
        if attention.get("topk_valid_buffer_positions") != [0] or attention.get(
            "topk_valid_token_indices"
        ) != [0]:
            raise support.ForwardProbeError(
                f"layer {layer_id} sparse-token state is not position zero"
            )
        topk = _require_tensor_receipt(
            attention.get("topk_token_indices"),
            f"layer {layer_id} top-k state",
            [index_topk],
        )
        if topk.get("dtype") != "torch.int32":
            raise support.ForwardProbeError(f"layer {layer_id} top-k dtype is invalid")

        has_indexer = attention.get("has_indexer")
        if not isinstance(has_indexer, bool):
            raise support.ForwardProbeError(f"layer {layer_id} indexer flag is invalid")
        layouts = _require_dict(
            attention.get("cache_layouts"), f"layer {layer_id} cache layouts"
        )
        main_layouts = [
            value
            for name, value in layouts.items()
            if isinstance(name, str) and not name.endswith(".indexer.k_cache")
        ]
        index_layouts = [
            value
            for name, value in layouts.items()
            if isinstance(name, str) and name.endswith(".indexer.k_cache")
        ]
        if len(main_layouts) != 1 or len(index_layouts) != int(has_indexer):
            raise support.ForwardProbeError(
                f"layer {layer_id} cache-layout ownership is invalid"
            )
        main_layout = _require_dict(main_layouts[0], f"layer {layer_id} main layout")
        main_shape = main_layout.get("shape")
        if not isinstance(main_shape, list) or not all(
            isinstance(value, int) and not isinstance(value, bool) and value > 0
            for value in main_shape
        ):
            raise support.ForwardProbeError(f"layer {layer_id} main layout is invalid")
        main_cache = _require_tensor_receipt(
            attention.get("main_kv_cache"), f"layer {layer_id} main KV", main_shape
        )
        if (
            main_cache.get("finite") is not True
            or isinstance(main_cache.get("nonzero_count"), bool)
            or not isinstance(main_cache.get("nonzero_count"), int)
            or int(main_cache["nonzero_count"]) <= 0
            or main_cache.get("dtype") != main_layout.get("dtype")
        ):
            raise support.ForwardProbeError(f"layer {layer_id} main KV did not advance")
        index_cache = attention.get("indexer_kv_cache")
        if has_indexer:
            index_layout = _require_dict(
                index_layouts[0], f"layer {layer_id} indexer layout"
            )
            index_shape = index_layout.get("shape")
            if not isinstance(index_shape, list):
                raise support.ForwardProbeError(
                    f"layer {layer_id} indexer layout is invalid"
                )
            index_receipt = _require_tensor_receipt(
                index_cache, f"layer {layer_id} indexer KV", index_shape
            )
            if (
                index_receipt.get("dtype") != index_layout.get("dtype")
                or isinstance(index_receipt.get("nonzero_count"), bool)
                or not isinstance(index_receipt.get("nonzero_count"), int)
                or int(index_receipt["nonzero_count"]) <= 0
            ):
                raise support.ForwardProbeError(
                    f"layer {layer_id} indexer KV did not advance"
                )
        elif index_cache is not None:
            raise support.ForwardProbeError(
                f"layer {layer_id} has indexer KV without an indexer"
            )
        route = execution.get("route")
        if expected_moe:
            route_receipt = _require_tensor_receipt(
                route, f"layer {layer_id} route", [1, route_width]
            )
            sample = route_receipt.get("sample")
            if (
                not isinstance(sample, list)
                or len(sample) != route_width
                or any(
                    isinstance(item, bool)
                    or not isinstance(item, (int, float))
                    or int(item) != item
                    or not 0 <= int(item) < expert_count
                    for item in sample
                )
                or len({int(item) for item in sample}) != route_width
            ):
                raise support.ForwardProbeError(
                    f"layer {layer_id} route sample is not a valid Expert set"
                )
        elif route is not None:
            raise support.ForwardProbeError(f"dense layer {layer_id} has a route")
        result.append(row)
    return result


def _validate_final_carry_receipts(
    progress: dict[str, object], layers: list[dict[str, object]]
) -> None:
    carry = _require_dict(progress.get("carry"), "progress carry")
    if set(carry) != {"hidden", "residual", "topk"}:
        raise support.ForwardProbeError("final progress carry is not closed")
    execution = _require_dict(layers[-1].get("execution"), "last layer execution")
    attention = _require_dict(execution.get("attention"), "last layer attention")
    expected = {
        "hidden": execution.get("hidden"),
        "residual": execution.get("residual"),
        "topk": attention.get("topk_token_indices"),
    }
    for name, layer_receipt in expected.items():
        durable = _require_dict(carry.get(name), f"final carry {name}")
        source = _require_dict(layer_receipt, f"last layer {name}")
        if durable.get("sha256") != source.get("sha256"):
            raise support.ForwardProbeError(
                f"final carry {name} does not match the last layer"
            )


def _preflight_complete_progress(
    state_dir: Path,
    expected_identity: dict[str, object],
    layer_count: int,
) -> tuple[dict[str, object], list[int]]:
    progress = load_support._load_object(
        state_dir / "progress.json", "reference progress"
    )
    identity = _require_dict(progress.get("identity"), "reference identity")
    if progress.get("schema_version") != 1:
        raise support.ForwardProbeError("reference progress schema is invalid")
    if set(identity) != set(expected_identity) | {"cuda_capability"}:
        raise support.ForwardProbeError("reference identity is not closed")
    if any(identity.get(key) != value for key, value in expected_identity.items()):
        raise support.ForwardProbeError("reference identity differs from invocation")
    capability = identity.get("cuda_capability")
    if (
        not isinstance(capability, list)
        or len(capability) != 2
        or any(
            isinstance(value, bool) or not isinstance(value, int) or value < 0
            for value in capability
        )
    ):
        raise support.ForwardProbeError("reference CUDA capability is invalid")
    layers = progress.get("layers")
    if (
        progress.get("next_layer") != layer_count
        or not isinstance(layers, list)
        or len(layers) != layer_count
    ):
        raise support.ForwardProbeError(
            f"reference is partial: {progress.get('next_layer')}/{layer_count} layers"
        )
    return progress, capability


def _finish_logits_exact(
    model_root: Path,
    vllm_config: object,
    carry: reference.Carry,
) -> dict[str, object]:
    """Mirror ``DeepseekV2ForCausalLM`` norm/head construction exactly."""
    import torch
    from vllm.model_executor.layers.layernorm import RMSNorm
    from vllm.model_executor.layers.logits_processor import LogitsProcessor
    from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
    from vllm.model_executor.model_loader.utils import process_weights_after_loading
    from vllm.model_executor.model_loader.weight_utils import default_weight_loader
    from vllm.models.common.ops.fused_allreduce_rms_norm import (
        fused_allreduce_rms_norm,
    )
    from vllm.utils.torch_utils import set_default_torch_dtype

    config = vllm_config.model_config.hf_config
    torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    with set_default_torch_dtype(vllm_config.model_config.dtype), torch.device("cuda"):
        norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        head = ParallelLMHead(
            config.vocab_size,
            config.hidden_size,
            quant_config=vllm_config.quant_config,
            prefix="lm_head",
        )
    norm_source = reference._read_source_tensor(model_root, "model.norm.weight")
    head_source = reference._read_source_tensor(model_root, "lm_head.weight")
    getattr(norm.weight, "weight_loader", default_weight_loader)(
        norm.weight, norm_source
    )
    getattr(head.weight, "weight_loader", default_weight_loader)(
        head.weight, head_source
    )
    del norm_source, head_source
    process_weights_after_loading(head, vllm_config.model_config, torch.device("cuda"))

    # This is deliberately identical to DeepseekV2ForCausalLM.__init__. The
    # pinned official config omits ``logit_scale``; vLLM's 1.0 constructor
    # default is therefore the authoritative behavior.
    processor = LogitsProcessor(config.vocab_size)
    with torch.inference_mode():
        normalized, _ = fused_allreduce_rms_norm(carry.hidden, carry.residual, norm)
        logits = processor(head, normalized)
    torch.cuda.synchronize()
    if logits is None or tuple(logits.shape) != (1, config.vocab_size):
        raise support.ForwardProbeError("final logits shape is invalid")
    if not bool(torch.isfinite(logits).all().item()):
        raise support.ForwardProbeError("final logits contain non-finite values")
    top_values, top_ids = torch.topk(logits[0].float(), k=10)
    return {
        "normalized_hidden": support._tensor_receipt(normalized),
        "logits": support._tensor_receipt(logits),
        "greedy_token_id": int(torch.argmax(logits[0]).item()),
        "top10_token_ids": [int(value) for value in top_ids.tolist()],
        "top10_logits": [float(value) for value in top_values.tolist()],
        "elapsed_seconds": round(time.monotonic() - started, 6),
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
        "rss_bytes": load_support._rss_bytes(),
    }


def run(
    model_root: Path,
    state_dir: Path,
    output: Path,
    token_id: int,
    max_positions: int,
    block_size: int,
    memory_ceiling_bytes: int,
    model_id: str,
    revision: str,
    expected_config_sha256: str,
    expected_index_sha256: str,
    expected_reference_runner_sha256: str,
    expected_forward_support_sha256: str,
    expected_load_support_sha256: str,
    container_image: str,
    container_image_id: str,
) -> dict[str, object]:
    model_root = model_root.resolve(strict=True)
    config_path = model_root / "config.json"
    index_path = model_root / "model.safetensors.index.json"
    config = load_support._load_object(config_path, "Target config")
    text = load_support._validate_target(config, 0)
    load_support._validate_identity(model_id, revision)
    for digest, label in (
        (expected_config_sha256, "expected config hash"),
        (expected_index_sha256, "expected index hash"),
        (expected_reference_runner_sha256, "expected reference runner hash"),
        (expected_forward_support_sha256, "expected forward support hash"),
        (expected_load_support_sha256, "expected load support hash"),
    ):
        load_support._validate_sha256(digest, label)
    actual_sources = {
        "runner_sha256": load_support._file_sha256(Path(reference.__file__).resolve()),
        "forward_support_sha256": load_support._file_sha256(
            Path(support.__file__).resolve()
        ),
        "load_support_sha256": load_support._file_sha256(
            Path(load_support.__file__).resolve()
        ),
    }
    expected_sources = {
        "runner_sha256": expected_reference_runner_sha256,
        "forward_support_sha256": expected_forward_support_sha256,
        "load_support_sha256": expected_load_support_sha256,
    }
    if actual_sources != expected_sources:
        raise support.ForwardProbeError("reference source hashes do not match")
    config_sha256 = load_support._file_sha256(config_path)
    index_sha256 = load_support._file_sha256(index_path)
    if config_sha256 != expected_config_sha256 or index_sha256 != expected_index_sha256:
        raise support.ForwardProbeError("Target metadata differs from snapshot receipt")

    layer_count = load_support._positive_int(
        text.get("num_hidden_layers"), "num_hidden_layers"
    )
    expected_identity = {
        **expected_sources,
        "model_id": model_id,
        "revision": revision,
        "config_sha256": config_sha256,
        "index_sha256": index_sha256,
        "token_id": token_id,
        "max_positions": max_positions,
        "block_size": block_size,
        "num_hidden_layers": layer_count,
        "container_image": container_image,
        "container_image_id": container_image_id,
        "memory_ceiling_bytes": memory_ceiling_bytes,
    }
    progress_path = state_dir / "progress.json"
    progress, expected_capability = _preflight_complete_progress(
        state_dir, expected_identity, layer_count
    )
    progress_sha256 = load_support._file_sha256(progress_path)

    import torch
    from vllm.config import set_current_vllm_config

    torch.cuda.set_device(0)
    capability = torch.cuda.get_device_capability(0)
    if list(capability) != expected_capability:
        raise support.ForwardProbeError(
            "reference CUDA capability differs from finalizer device"
        )
    identity = {
        **expected_identity,
        "cuda_capability": expected_capability,
    }
    vllm_config = support._make_vllm_config(model_root, max_positions, block_size)
    started = time.monotonic()
    with load_support._single_rank(vllm_config), set_current_vllm_config(vllm_config):
        topk_buffer = torch.empty(
            max_positions,
            load_support._positive_int(text.get("index_topk"), "index_topk"),
            dtype=torch.int32,
            device="cuda",
        )
        resumed = reference._load_progress(state_dir, identity, topk_buffer)
        if resumed is None:
            raise support.ForwardProbeError("reference progress is absent")
        next_layer, carry, layers = resumed
        closed_layers = _validate_complete_layers(layers, text, layer_count)
        _validate_final_carry_receipts(progress, closed_layers)
        if load_support._file_sha256(progress_path) != progress_sha256:
            raise support.ForwardProbeError("reference progress changed while loading")
        final = _finish_logits_exact(model_root, vllm_config, carry)
        observed = max(
            int(final["peak_allocated_bytes"]),
            int(final["peak_reserved_bytes"]),
            int(final["rss_bytes"]),
        )
        if observed > memory_ceiling_bytes:
            raise support.ForwardProbeError("final head exceeded memory ceiling")
        if load_support._file_sha256(progress_path) != progress_sha256:
            raise support.ForwardProbeError(
                "reference progress changed during finalization"
            )
        receipt = {
            "schema_version": 1,
            "kind": "glm-moe-dsa-layer-streamed-full-model-reference",
            "status": "pass",
            "completion_mode": "strict-recovery-finalizer",
            "identity": identity,
            "finalizer": {
                "sha256": load_support._file_sha256(Path(__file__).resolve()),
                "progress_sha256": progress_sha256,
                "next_layer": next_layer,
            },
            "environment": {
                "cuda_device": torch.cuda.get_device_name(0),
                "cuda_capability": list(capability),
                "torch_version": torch.__version__,
                "vllm_version": version("vllm"),
            },
            "next_layer": next_layer,
            "layers": closed_layers,
            "final": final,
            "elapsed_seconds_this_process": round(time.monotonic() - started, 6),
        }
        reference._atomic_json(output, receipt)
        return receipt


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--state-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--token-id", type=int, default=42)
    parser.add_argument("--max-positions", type=int, default=128)
    parser.add_argument("--block-size", type=int, default=64)
    parser.add_argument("--memory-ceiling-bytes", type=int, default=96 * 1024**3)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--expected-config-sha256", required=True)
    parser.add_argument("--expected-index-sha256", required=True)
    parser.add_argument("--expected-reference-runner-sha256", required=True)
    parser.add_argument("--expected-forward-support-sha256", required=True)
    parser.add_argument("--expected-load-support-sha256", required=True)
    parser.add_argument("--container-image", required=True)
    parser.add_argument("--container-image-id", required=True)
    args = parser.parse_args()
    if (
        args.token_id < 0
        or args.max_positions <= 0
        or args.block_size <= 0
        or args.memory_ceiling_bytes <= 0
    ):
        parser.error("token must be non-negative; sizes must be positive")
    try:
        run(
            args.model,
            args.state_dir,
            args.output,
            args.token_id,
            args.max_positions,
            args.block_size,
            args.memory_ceiling_bytes,
            args.model_id,
            args.revision,
            args.expected_config_sha256,
            args.expected_index_sha256,
            args.expected_reference_runner_sha256,
            args.expected_forward_support_sha256,
            args.expected_load_support_sha256,
            args.container_image,
            args.container_image_id,
        )
    except load_support.ReferenceProbeError as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
