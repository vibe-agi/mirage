"""Finalize logits from a completed layer-streamed reference checkpoint.

This recovery tool deliberately has its own content identity.  It lets a fully
durable 0..N decoder-layer reference remain useful when final-head code fails,
without rewriting the original progress identity or pretending that two source
versions were one uninterrupted run.
"""

from __future__ import annotations

import argparse
from importlib.metadata import version
from pathlib import Path

import full_model_reference as full
import layerwise_reference as support


def _require_dict(value: object, name: str) -> dict[str, object]:
    if not isinstance(value, dict):
        raise support.ReferenceProbeError(f"{name} must be a JSON object")
    return value


def run(
    model_root: Path,
    state_dir: Path,
    output: Path,
    container_image: str,
    container_image_id: str,
    memory_ceiling_bytes: int,
) -> dict[str, object]:
    import torch
    from safetensors.torch import load_file
    from vllm.config import set_current_vllm_config

    model_root = model_root.resolve(strict=True)
    config_path = model_root / "config.json"
    index_path = model_root / "model.safetensors.index.json"
    config = support._load_object(config_path, "Target config")
    text = support._text_config(config)
    layer_types = text.get("layer_types")
    if not isinstance(layer_types, list) or not layer_types:
        raise support.ReferenceProbeError("Target layer_types must be non-empty")

    progress_path = state_dir / "progress.json"
    progress = support._load_object(progress_path, "reference progress")
    if progress.get("schema_version") != 1:
        raise support.ReferenceProbeError("unsupported progress schema")
    identity = _require_dict(progress.get("identity"), "progress identity")
    expected_identity = {
        "model_root_basename": model_root.name,
        "config_sha256": support._file_sha256(config_path),
        "index_sha256": support._file_sha256(index_path),
        "num_hidden_layers": len(layer_types),
        "container_image": container_image,
        "container_image_id": container_image_id,
        "memory_ceiling_bytes": memory_ceiling_bytes,
    }
    mismatches = {
        key: {"expected": expected, "actual": identity.get(key)}
        for key, expected in expected_identity.items()
        if identity.get(key) != expected
    }
    if mismatches:
        raise support.ReferenceProbeError(
            f"progress identity mismatch: {mismatches}"
        )

    layers = progress.get("layers")
    next_layer = progress.get("next_layer")
    if not isinstance(layers, list) or not all(
        isinstance(row, dict) for row in layers
    ):
        raise support.ReferenceProbeError("progress layers must be JSON objects")
    if next_layer != len(layer_types) or len(layers) != len(layer_types):
        raise support.ReferenceProbeError("decoder-layer progress is incomplete")
    if [row.get("layer_id") for row in layers] != list(range(len(layer_types))):
        raise support.ReferenceProbeError("decoder-layer progress is not contiguous")

    loads = [
        _require_dict(row.get("load"), f"layer {index} load")
        for index, row in enumerate(layers)
    ]
    executions = [
        _require_dict(row.get("execution"), f"layer {index} execution")
        for index, row in enumerate(layers)
    ]
    expected_routes = sum(bool(load.get("is_moe")) for load in loads)
    observed_routes = sum(
        execution.get("route") is not None for execution in executions
    )
    if observed_routes != expected_routes:
        raise support.ReferenceProbeError(
            f"route receipt count is {observed_routes}, expected {expected_routes}"
        )
    final_execution = executions[-1]
    if any(final_execution.get(name) is not None for name in ("residual", "post", "comb")):
        raise support.ReferenceProbeError("final layer did not contract mHC carry")

    carry_file = progress.get("carry_file")
    carry_receipts = _require_dict(progress.get("carry"), "carry receipts")
    if not isinstance(carry_file, str) or Path(carry_file).name != carry_file:
        raise support.ReferenceProbeError("unsafe or missing carry filename")
    carry_path = state_dir / carry_file
    tensors = load_file(carry_path, device="cpu")
    if set(tensors) != {"hidden"} or set(carry_receipts) != {"hidden"}:
        raise support.ReferenceProbeError("final carry must contain only hidden")
    hidden_receipt = support._tensor_receipt(tensors["hidden"])
    if hidden_receipt != carry_receipts["hidden"]:
        raise support.ReferenceProbeError("final carry receipt mismatch")
    if hidden_receipt != final_execution.get("hidden"):
        raise support.ReferenceProbeError("final carry disagrees with layer receipt")

    torch.cuda.set_device(0)
    capability = torch.cuda.get_device_capability(0)
    block_size = support._required_block_size(text, capability[0])
    if identity.get("cuda_capability") != list(capability):
        raise support.ReferenceProbeError("CUDA capability differs from layer run")
    if identity.get("block_size") != block_size:
        raise support.ReferenceProbeError("cache block size differs from layer run")
    max_positions = identity.get("max_positions")
    if isinstance(max_positions, bool) or not isinstance(max_positions, int):
        raise support.ReferenceProbeError("invalid max_positions in progress identity")
    vllm_config = support._make_vllm_config(
        model_root, max_positions, block_size
    )
    hidden = tensors["hidden"].to(device="cuda")
    with support._single_rank(vllm_config), set_current_vllm_config(vllm_config):
        final = full._finish_logits(model_root, vllm_config, hidden)
    observed = max(int(final["peak_reserved_bytes"]), int(final["rss_bytes"]))
    if observed > memory_ceiling_bytes:
        raise support.ReferenceProbeError(
            f"final head exceeded memory ceiling: {observed} > {memory_ceiling_bytes}"
        )

    receipt = {
        "schema_version": 1,
        "status": "pass",
        "probe": "layer-streamed-reference-final-head-recovery",
        "source_progress": {
            "sha256": support._file_sha256(progress_path),
            "carry_sha256": support._file_sha256(carry_path),
            "layer_runner_sha256": identity.get("runner_sha256"),
            "finalizer_sha256": support._file_sha256(Path(__file__).resolve()),
            "finalizer_support_sha256": support._file_sha256(
                Path(full.__file__).resolve()
            ),
            "layers": len(layers),
            "route_receipts": observed_routes,
        },
        "identity": expected_identity,
        "environment": {
            "gpu": torch.cuda.get_device_name(0),
            "cuda_capability": list(capability),
            "torch": torch.__version__,
            "vllm": version("vllm"),
        },
        "final_hidden": hidden_receipt,
        "final": final,
    }
    full._atomic_json(output, receipt)
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument("--state-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--container-image", required=True)
    parser.add_argument("--container-image-id", required=True)
    parser.add_argument(
        "--memory-ceiling-bytes", type=int, default=64 * 1024 * 1024 * 1024
    )
    args = parser.parse_args()
    if args.memory_ceiling_bytes <= 0:
        parser.error("--memory-ceiling-bytes must be positive")
    try:
        run(
            args.model_root,
            args.state_dir,
            args.output,
            args.container_image,
            args.container_image_id,
            args.memory_ceiling_bytes,
        )
    except support.ReferenceProbeError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
