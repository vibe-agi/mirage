"""Bounded official-FP8 layer loader for the pinned vLLM reference image.

This is an offline, model-specific acceptance tool. It constructs one
``glm_moe_dsa`` decoder layer, streams only that layer's checkpoint tensors
through the upstream vLLM loaders/finalizers, records the resulting CUDA operand
inventory, and unloads it. Mirage's online Runtime never imports this module.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import re
import socket
import time
from collections import defaultdict
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch


class ReferenceProbeError(RuntimeError):
    """Raised when the bounded reference cannot prove its contract."""


@dataclass(frozen=True)
class SourceSelection:
    layer_id: int
    tensor_count: int
    shard_count: int
    tensor_names_sha256: str
    shards: tuple[str, ...]


def _canonical_sha256(value: object) -> str:
    payload = json.dumps(value, separators=(",", ":"), sort_keys=True).encode()
    return hashlib.sha256(payload).hexdigest()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(16 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _load_object(path: Path, label: str) -> dict[str, object]:
    try:
        raw = json.loads(path.read_bytes())
    except FileNotFoundError as exc:
        raise ReferenceProbeError(f"missing {label}: {path}") from exc
    except json.JSONDecodeError as exc:
        raise ReferenceProbeError(f"invalid {label}: {exc.msg}") from exc
    if not isinstance(raw, dict):
        raise ReferenceProbeError(f"{label} must be an object")
    return raw


def _positive_int(value: object, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ReferenceProbeError(f"{label} must be a positive integer")
    return value


def _validate_identity(model_id: str, revision: str) -> None:
    if re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", model_id) is None:
        raise ReferenceProbeError("model_id must be a Hugging Face owner/repository")
    if re.fullmatch(r"[0-9a-f]{40}", revision) is None:
        raise ReferenceProbeError("revision must be an immutable 40-hex commit")


def _validate_sha256(value: str, label: str) -> None:
    if re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise ReferenceProbeError(f"{label} must be a lowercase SHA-256")


def _validate_target(config: dict[str, object], layer_id: int) -> dict[str, object]:
    text = config.get("text_config", config)
    if not isinstance(text, dict):
        raise ReferenceProbeError("Target text config must be an object")
    architectures = config.get("architectures", text.get("architectures"))
    model_type = text.get("model_type", config.get("model_type"))
    if architectures != ["GlmMoeDsaForCausalLM"] or model_type != "glm_moe_dsa":
        raise ReferenceProbeError("Target is not official glm_moe_dsa causal LM")
    layers = _positive_int(text.get("num_hidden_layers"), "num_hidden_layers")
    if layer_id < 0 or layer_id >= layers:
        raise ReferenceProbeError(f"layer {layer_id} is outside base graph 0..{layers - 1}")
    return text


def _is_moe_layer(text: dict[str, object], layer_id: int) -> bool:
    first = _positive_int(
        text.get("first_k_dense_replace"), "first_k_dense_replace"
    )
    frequency = _positive_int(text.get("moe_layer_freq", 1), "moe_layer_freq")
    experts = text.get("n_routed_experts")
    if experts is None:
        return False
    _positive_int(experts, "n_routed_experts")
    return layer_id >= first and layer_id % frequency == 0


def _select_layer_sources(
    model_root: Path, layer_id: int
) -> tuple[SourceSelection, dict[str, tuple[str, ...]]]:
    index = _load_object(
        model_root / "model.safetensors.index.json", "safetensors index"
    )
    raw_map = index.get("weight_map")
    if not isinstance(raw_map, dict):
        raise ReferenceProbeError("safetensors weight_map must be an object")
    prefix = f"model.layers.{layer_id}."
    by_shard: dict[str, list[str]] = defaultdict(list)
    for name, shard in raw_map.items():
        if not isinstance(name, str) or not isinstance(shard, str):
            raise ReferenceProbeError("safetensors weight_map must map strings")
        if name.startswith(prefix):
            if Path(shard).name != shard:
                raise ReferenceProbeError(f"unsafe shard path in index: {shard}")
            by_shard[shard].append(name)
    if not by_shard:
        raise ReferenceProbeError(f"checkpoint has no tensors for layer {layer_id}")
    frozen = {
        shard: tuple(sorted(names)) for shard, names in sorted(by_shard.items())
    }
    names = tuple(name for values in frozen.values() for name in values)
    inspection = _load_object(model_root / "config.json", "Target config")
    _validate_target(inspection, layer_id)
    return (
        SourceSelection(
            layer_id=layer_id,
            tensor_count=len(names),
            shard_count=len(frozen),
            tensor_names_sha256=_canonical_sha256(names),
            shards=tuple(frozen),
        ),
        frozen,
    )


def _runtime_name(source_name: str) -> str:
    if not source_name.startswith("model.layers."):
        raise ReferenceProbeError(f"unexpected source tensor name: {source_name}")
    return source_name


def _iter_layer_weights(
    model_root: Path,
    by_shard: dict[str, tuple[str, ...]],
    accounting: dict[str, int],
    source_parameters: list[dict[str, object]] | None = None,
) -> Iterator[tuple[str, torch.Tensor]]:
    from safetensors import safe_open

    for shard, names in by_shard.items():
        shard_path = model_root / shard
        if not shard_path.is_file():
            raise ReferenceProbeError(f"missing checkpoint shard: {shard_path}")
        with safe_open(shard_path, framework="pt") as tensors:
            available = set(tensors.keys())
            for source_name in names:
                if source_name not in available:
                    raise ReferenceProbeError(
                        f"index/header mismatch for {source_name} in {shard}"
                    )
                value = tensors.get_tensor(source_name)
                accounting["source_tensors_yielded"] += 1
                accounting["source_bytes_yielded"] += (
                    value.numel() * value.element_size()
                )
                if source_parameters is not None:
                    source_parameters.append(_tensor_record(source_name, value))
                yield _runtime_name(source_name), value


def _tensor_record(name: str, value: object) -> dict[str, object]:
    size = value.numel() * value.element_size()
    return {
        "name": name,
        "shape": list(value.shape),
        "dtype": str(value.dtype),
        "bytes": size,
    }


def _free_tcp_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as stream:
        stream.bind(("127.0.0.1", 0))
        return int(stream.getsockname()[1])


@contextmanager
def _single_rank(vllm_config: object) -> Iterator[None]:
    from vllm.config import set_current_vllm_config
    from vllm.distributed import (
        destroy_distributed_environment,
        destroy_model_parallel,
        init_distributed_environment,
        initialize_model_parallel,
    )

    with set_current_vllm_config(vllm_config):
        init_distributed_environment(
            world_size=1,
            rank=0,
            distributed_init_method=f"tcp://127.0.0.1:{_free_tcp_port()}",
            local_rank=0,
            backend="nccl",
        )
        initialize_model_parallel(1, 1)
        try:
            yield
        finally:
            destroy_model_parallel()
            destroy_distributed_environment()


def _make_vllm_config(model_root: Path, max_positions: int) -> object:
    from vllm.engine.arg_utils import EngineArgs

    return EngineArgs(
        model=str(model_root),
        language_model_only=True,
        max_model_len=max_positions,
        max_num_seqs=1,
        max_num_batched_tokens=max_positions,
        tensor_parallel_size=1,
        pipeline_parallel_size=1,
        enforce_eager=True,
        enable_prefix_caching=False,
        speculative_config=None,
        dtype="bfloat16",
        kv_cache_dtype="auto",
        disable_custom_all_reduce=True,
    ).create_engine_config()


def _rss_bytes() -> int:
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("VmRSS:"):
            fields = line.split()
            if len(fields) == 3 and fields[2] == "kB":
                return int(fields[1]) * 1024
    raise ReferenceProbeError("cannot read process RSS")


def _parameter_inventory(module: object) -> tuple[list[dict[str, object]], int]:
    records: list[dict[str, object]] = []
    total = 0
    for name, value in sorted(module.named_parameters()):
        size = value.numel() * value.element_size()
        total += size
        records.append(
            {
                "name": name,
                "shape": list(value.shape),
                "dtype": str(value.dtype),
                "bytes": size,
            }
        )
    return records, total


def _atomic_json(path: Path, value: dict[str, object]) -> None:
    payload = json.dumps(value, indent=2, sort_keys=True) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("w") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)
    descriptor = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def run_probe(
    model_root: Path,
    layer_id: int,
    max_positions: int,
    memory_ceiling_bytes: int,
    model_id: str,
    revision: str,
    expected_config_sha256: str,
    expected_index_sha256: str,
    container_image: str,
    container_image_id: str,
) -> dict[str, object]:
    import torch
    from vllm.config import set_current_vllm_config
    from vllm.model_executor.model_loader.utils import process_weights_after_loading
    from vllm.models.deepseek_v32.nvidia.model import (
        DeepseekV32DecoderLayer,
        DeepseekV32Model,
    )
    from vllm.utils.torch_utils import set_default_torch_dtype

    model_root = model_root.resolve(strict=True)
    config_path = model_root / "config.json"
    index_path = model_root / "model.safetensors.index.json"
    config = _load_object(config_path, "Target config")
    _validate_identity(model_id, revision)
    _validate_sha256(expected_config_sha256, "expected config hash")
    _validate_sha256(expected_index_sha256, "expected index hash")
    config_sha256 = _file_sha256(config_path)
    index_sha256 = _file_sha256(index_path)
    if config_sha256 != expected_config_sha256:
        raise ReferenceProbeError("Target config differs from snapshot receipt")
    if index_sha256 != expected_index_sha256:
        raise ReferenceProbeError("Target index differs from snapshot receipt")
    text = _validate_target(config, layer_id)
    selection, by_shard = _select_layer_sources(model_root, layer_id)
    torch.cuda.set_device(0)
    capability = torch.cuda.get_device_capability(0)
    vllm_config = _make_vllm_config(model_root, max_positions)
    accounting = {"source_tensors_yielded": 0, "source_bytes_yielded": 0}
    source_parameters: list[dict[str, object]] = []
    torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    layer = None
    shell = None
    try:
        with _single_rank(vllm_config), set_current_vllm_config(vllm_config):
            with set_default_torch_dtype(
                vllm_config.model_config.dtype
            ), torch.device("cuda"):
                topk = torch.empty(
                    max_positions,
                    _positive_int(text.get("index_topk"), "index_topk"),
                    dtype=torch.int32,
                    device="cuda",
                )
                layer = DeepseekV32DecoderLayer(
                    vllm_config=vllm_config,
                    prefix=f"model.layers.{layer_id}",
                    topk_indices_buffer=topk,
                )
                shell = torch.nn.Module()
                shell.config = vllm_config.model_config.hf_config
                shell.num_redundant_experts = 0
                shell.model = torch.nn.Module()
                shell.model.layers = torch.nn.ModuleDict({str(layer_id): layer})

            before, before_bytes = _parameter_inventory(shell)
            expected_parameters = {item["name"] for item in before}
            loaded = DeepseekV32Model.load_weights(
                shell,
                _iter_layer_weights(
                    model_root, by_shard, accounting, source_parameters
                ),
            )
            missing = sorted(expected_parameters - loaded)
            if accounting["source_tensors_yielded"] != selection.tensor_count:
                raise ReferenceProbeError("not every selected source tensor was yielded")
            if len(source_parameters) != selection.tensor_count:
                raise ReferenceProbeError("source descriptor count differs from selection")
            if sum(row["bytes"] for row in source_parameters) != accounting[
                "source_bytes_yielded"
            ]:
                raise ReferenceProbeError("source descriptor bytes do not reconcile")
            if missing:
                raise ReferenceProbeError(
                    f"layer {layer_id} has {len(missing)} missing parameters: "
                    f"{missing[:3]}"
                )
            process_weights_after_loading(
                shell, vllm_config.model_config, torch.device("cuda")
            )
            torch.cuda.synchronize()
            after, after_bytes = _parameter_inventory(shell)
            observed_memory = max(
                torch.cuda.max_memory_reserved(),
                torch.cuda.max_memory_allocated(),
                _rss_bytes(),
            )
            if observed_memory > memory_ceiling_bytes:
                raise ReferenceProbeError(
                    f"layer {layer_id} exceeded memory ceiling: "
                    f"{observed_memory} > {memory_ceiling_bytes}"
                )
            is_moe = _is_moe_layer(text, layer_id)
            return {
                "schema_version": 1,
                "kind": "glm-moe-dsa-layer-load-reference",
                "target": {
                    "model_id": model_id,
                    "revision": revision,
                    "source": f"hf://{model_id}@{revision}",
                    "config_sha256": config_sha256,
                    "index_sha256": index_sha256,
                },
                "implementation": {
                    "container_image": container_image,
                    "container_image_id": container_image_id,
                    "runner_sha256": _file_sha256(Path(__file__).resolve()),
                    "cuda_device": torch.cuda.get_device_name(0),
                    "cuda_capability": list(capability),
                    "torch_version": torch.__version__,
                },
                "layer": {
                    "layer_id": layer_id,
                    "is_moe": is_moe,
                    "has_indexer": layer.self_attn.indexer is not None,
                    "source_selection": {
                        **asdict(selection),
                        **accounting,
                        "source_inventory_sha256": _canonical_sha256(
                            source_parameters
                        ),
                        "source_parameters": source_parameters,
                    },
                    "loaded_parameter_records": len(loaded),
                    "before_finalize": {
                        "parameter_count": len(before),
                        "parameter_bytes": before_bytes,
                        "inventory_sha256": _canonical_sha256(before),
                        "parameters": before,
                    },
                    "after_finalize": {
                        "parameter_count": len(after),
                        "parameter_bytes": after_bytes,
                        "inventory_sha256": _canonical_sha256(after),
                        "parameters": after,
                    },
                },
                "resources": {
                    "elapsed_seconds": round(time.monotonic() - started, 6),
                    "allocated_bytes": torch.cuda.memory_allocated(),
                    "reserved_bytes": torch.cuda.memory_reserved(),
                    "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                    "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
                    "rss_bytes": _rss_bytes(),
                    "memory_ceiling_bytes": memory_ceiling_bytes,
                },
            }
    finally:
        shell = None
        layer = None
        gc.collect()
        torch.cuda.empty_cache()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--layer", type=int, required=True)
    parser.add_argument("--max-positions", type=int, default=128)
    parser.add_argument("--memory-ceiling-bytes", type=int, default=96 * 1024**3)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--expected-config-sha256", required=True)
    parser.add_argument("--expected-index-sha256", required=True)
    parser.add_argument("--container-image", required=True)
    parser.add_argument("--container-image-id", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.max_positions <= 0 or args.memory_ceiling_bytes <= 0:
        parser.error("max positions and memory ceiling must be positive")
    result = run_probe(
        args.model,
        args.layer,
        args.max_positions,
        args.memory_ceiling_bytes,
        args.model_id,
        args.revision,
        args.expected_config_sha256,
        args.expected_index_sha256,
        args.container_image,
        args.container_image_id,
    )
    _atomic_json(args.output, result)
    layer = result["layer"]
    resources = result["resources"]
    print(
        f"layer={args.layer} is_moe={layer['is_moe']} "
        f"source_bytes={layer['source_selection']['source_bytes_yielded']} "
        f"peak_reserved_bytes={resources['peak_reserved_bytes']} "
        f"output={args.output}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
