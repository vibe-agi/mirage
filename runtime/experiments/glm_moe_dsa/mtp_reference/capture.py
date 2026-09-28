"""Freeze the pinned official GLM-5.3 MTP draft path on a bounded history.

This is an offline Adapter/reference tool.  It loads only the official nextn
layer plus the shared embedding/lm_head, replays the already-authenticated
target hidden states, and records the actual upstream vLLM CUDA results.  It is
never imported by Mirage's online Runtime.
"""

from __future__ import annotations

import gc
import hashlib
import inspect
import json
import math
import os
import re
import statistics
import sys
import time
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

PARENT = Path(__file__).resolve().parent.parent
REPO = Path(__file__).resolve().parents[4]
sys.path[:0] = [
    str(REPO / "src"),
    str(PARENT),
    str(REPO / "runtime/backends/deepgemm_aot/tools"),
]

import aot_freeze_support
import full_model_reference as full
import layer_forward_probe as forward
import layer_load_probe as load
from full_generation_reference.capture import (
    encoded,
    json_object,
    load_raw,
    read_regular,
    require,
    save_raw,
    sha,
)

MODEL_ID = "zai-org/GLM-5.3"
REVISION = "187fb9fff6319062325ff825627ef6db084d9bc6"
CONFIG_SHA256 = "3ac72612095574542f7fff847ada8e59d9199dd8af44bdf625d7e02615572e69"
INDEX_SHA256 = "e0fe7f28c1f853d4824e4d796374e3dacf1fe470988773952c79b063768134bf"
REFERENCE_IMAGE = "ghcr.io/miaai-lab/glm-5.3-flash-2x-dgx-sparks:exl3"
REFERENCE_IMAGE_ID = (
    "sha256:6d19a1f1449fbd5a7a4fa525136311b9b3f5ce4c1e4e717d6823e625e1dcbdfa"
)
VLLM_REVISION = "487ecf187d3dfe74d2cf6119a92881dba403c219"
VLLM_SOURCES = {
    "vllm/models/deepseek_v32/common/kernels.py": (
        "9f600541c0895436526f02c0369dca6fc06b629cba75dfeb8e717760a11be7f0"
    ),
    "vllm/models/deepseek_v32/nvidia/glm52_low_latency_gemm.py": (
        "912e0d144520205c2606e62c5e1db64091a4c75b273bac8dccc6b54eaa8a262a"
    ),
    "vllm/models/deepseek_v32/nvidia/model.py": (
        "e3b329da4d411ae9ef54043a3a664dc5defef1271a9aae4ff77267165a9e8574"
    ),
    "vllm/models/deepseek_v32/nvidia/mtp.py": (
        "135ee8347ea0769f13e17abcde2f5de90d6505be6b5b9c9ea6293f8bf84c8d24"
    ),
    "vllm/v1/spec_decode/llm_base_proposer.py": (
        "b9c26acf8b77cb56f062213aa6b9eebab58dc69980e78430da027493fc757237"
    ),
    "vllm/v1/worker/gpu/spec_decode/mtp/speculator.py": (
        "1fcffbf5e5a85e4c901bd71c65a73da814e7273627276dbdfebf367720a0bc1a"
    ),
}
MAX_POSITIONS = 128
BLOCK_SIZE = 64
MEMORY_CEILING = 96 * 1024**3


class MTPReferenceError(RuntimeError):
    """The bounded MTP reference could not prove its contract."""


def _fail(message: str) -> None:
    raise MTPReferenceError(message)


def _canonical(value: object) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


def _file_sha(path: Path) -> str:
    return sha(read_regular(path, 2 * 1024**3))


def _validate_sha(value: object, label: str) -> str:
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        _fail(f"{label} is not a lowercase SHA-256")
    return value


def _safe_output_root(path: Path) -> Path:
    path = path.absolute()
    if ".." in path.parts or path.exists() or any(p.is_symlink() for p in path.parents):
        _fail("output must be a new non-symlink directory without traversal")
    if not path.parent.is_dir():
        _fail("output parent does not exist")
    path.mkdir(mode=0o755)
    return path


def _validate_target_history(
    root: Path, draft_steps: int
) -> tuple[
    dict[str, object],
    list[dict[str, object]],
    list[bytes],
    list[int],
    list[int],
    dict[str, object],
]:
    """Admit the immutable target history and extract the causal MTP inputs."""

    if isinstance(draft_steps, bool) or not 1 <= draft_steps <= 8:
        _fail("draft_steps must be in 1..8")
    root = root.absolute()
    progress_raw = read_regular(root / "progress.json")
    receipt_raw = read_regular(root / "receipt.json")
    progress = json_object(progress_raw)
    terminal = json_object(receipt_raw)
    identity = progress.get("identity")
    generation = progress.get("generation")
    if not isinstance(identity, dict) or not isinstance(generation, dict):
        _fail("target reference identity/generation is absent")
    if (identity.get("model_id"), identity.get("revision")) != (MODEL_ID, REVISION):
        _fail("target reference model identity differs")
    if terminal.get("capture_completed") is not True:
        _fail("target reference is not a terminal completed capture")
    request = identity.get("request")
    steps = generation.get("steps")
    if not isinstance(request, dict) or not isinstance(steps, list):
        _fail("target request/history is malformed")
    prompt = request.get("prompt_ids")
    if (
        not isinstance(prompt, list)
        or not prompt
        or any(isinstance(v, bool) or not isinstance(v, int) for v in prompt)
        or len(steps) < len(prompt) + draft_steps
    ):
        _fail("target history is too short for the requested MTP gate")

    hidden_payloads: list[bytes] = []
    position_receipts: list[dict[str, object]] = []
    prior_greedy = None
    for position, row in enumerate(steps):
        phase = "prefill" if position < len(prompt) else "decode"
        token = prompt[position] if phase == "prefill" else prior_greedy
        expected_row = {
            "position": position,
            "input_token": token,
            "phase": phase,
            "greedy": row.get("greedy") if isinstance(row, dict) else None,
        }
        if not isinstance(row, dict) or row != expected_row:
            _fail(f"target history position {position} is not contiguous/causal")
        if (
            isinstance(row["greedy"], bool)
            or not isinstance(row["greedy"], int)
            or not 0 <= row["greedy"] < 154880
        ):
            _fail(f"target history position {position} has invalid greedy token")
        prior_greedy = row["greedy"]
        position_dir = root / "positions" / f"position-{position:03d}"
        position_raw = read_regular(position_dir / "receipt.json")
        position_receipt = json_object(position_raw)
        if any(position_receipt.get(key) != row[key] for key in row):
            _fail(f"position receipt {position} differs from target history")
        tail = position_receipt.get("tail")
        descriptor = tail.get("final_norm") if isinstance(tail, dict) else None
        if not isinstance(descriptor, dict) or descriptor != {
            "file": "final_norm.bin",
            "dtype": "BF16",
            "shape": [1, 6144],
            "element_strides": [6144, 1],
            "bytes": 12288,
            "sha256": descriptor.get("sha256") if isinstance(descriptor, dict) else None,
        }:
            _fail(f"position {position} final target hidden descriptor differs")
        _validate_sha(descriptor["sha256"], "target hidden hash")
        hidden_payloads.append(load_raw(position_dir / "tail", descriptor))
        position_receipts.append(
            {
                "position": position,
                "receipt_sha256": sha(position_raw),
                "final_norm_sha256": descriptor["sha256"],
            }
        )

    prompt_input_ids = [
        prompt[position + 1]
        if position + 1 < len(prompt)
        else int(steps[position]["greedy"])
        for position in range(len(prompt))
    ]

    expected = []
    for position in range(len(prompt), len(prompt) + draft_steps):
        row = steps[position]
        if (
            not isinstance(row, dict)
            or row.get("position") != position
            or row.get("phase") != "decode"
            or isinstance(row.get("greedy"), bool)
            or not isinstance(row.get("greedy"), int)
        ):
            _fail(f"target comparison position {position} is malformed")
        expected.append(row["greedy"])

    provenance = {
        "progress_sha256": sha(progress_raw),
        "terminal_receipt_sha256": sha(receipt_raw),
        "input_sha256": identity.get("input_sha256"),
        "prompt_ids": prompt,
        "prompt_mtp_input_ids": prompt_input_ids,
        "positions": position_receipts,
    }
    return request, steps, hidden_payloads, prompt_input_ids, expected, provenance


def _read_hf_metadata(model_root: Path, name: str, maximum: int) -> tuple[bytes, dict[str, object]]:
    if Path(name).name != name:
        _fail("unsafe Target metadata name")
    logical = model_root / name
    resolved = logical.resolve(strict=True)
    raw = read_regular(resolved, maximum)
    return raw, {
        "name": name,
        "logical_file": name,
        "resolved_name": resolved.name,
        "bytes": len(raw),
        "sha256": sha(raw),
    }


def _validate_target(
    model_root: Path,
) -> tuple[dict[str, object], dict[str, str], list[dict[str, object]]]:
    config_raw, config_source = _read_hf_metadata(
        model_root, "config.json", 64 * 1024**2
    )
    index_raw, index_source = _read_hf_metadata(
        model_root, "model.safetensors.index.json", 256 * 1024**2
    )
    if sha(config_raw) != CONFIG_SHA256 or sha(index_raw) != INDEX_SHA256:
        _fail("official Target config/index differs from the pinned snapshot")
    config = json_object(config_raw)
    text = config.get("text_config", config)
    index = json_object(index_raw).get("weight_map")
    if not isinstance(text, dict) or not isinstance(index, dict):
        _fail("Target config/index shape differs")
    expected = {
        "architectures": ["GlmMoeDsaForCausalLM"],
        "model_type": "glm_moe_dsa",
        "num_hidden_layers": 78,
        "num_nextn_predict_layers": 1,
        "index_share_for_mtp_iteration": True,
        "hidden_size": 6144,
        "vocab_size": 154880,
        "n_routed_experts": 256,
        "num_experts_per_tok": 8,
        "index_topk": 2048,
    }
    if any(text.get(key) != value for key, value in expected.items()):
        _fail("Target MTP architecture contract differs")
    if not all(isinstance(k, str) and isinstance(v, str) for k, v in index.items()):
        _fail("Target weight map is not string-to-string")
    return text, index, [config_source, index_source]


def _verify_vllm_sources(vllm_source: Path) -> dict[str, object]:
    source = vllm_source.resolve(strict=True)
    try:
        aot_freeze_support.require_git_revision(source, VLLM_REVISION, "vLLM")
    except (OSError, RuntimeError, ValueError) as error:
        raise MTPReferenceError(f"cannot authenticate vLLM checkout: {error}") from error
    revision = VLLM_REVISION

    import vllm

    site = Path(vllm.__file__).resolve(strict=True).parent.parent
    rows = []
    for relative, expected in sorted(VLLM_SOURCES.items()):
        upstream = source / relative
        installed = site / relative
        upstream_sha = _file_sha(upstream)
        installed_sha = _file_sha(installed)
        if upstream_sha != expected or installed_sha != expected:
            _fail(f"pinned vLLM source differs: {relative}")
        rows.append({"path": relative, "sha256": expected, "bytes": upstream.stat().st_size})
    return {
        "revision": revision,
        "installed_root": str(site),
        "files": rows,
    }


def _select_mtp_sources(
    text: dict[str, object], index: dict[str, str]
) -> tuple[int, dict[str, tuple[str, ...]], dict[str, object]]:
    layer_id = int(text["num_hidden_layers"])
    if int(text["num_nextn_predict_layers"]) != 1:
        _fail("bounded gate requires exactly one MTP layer")
    prefix = f"model.layers.{layer_id}."
    by_shard: dict[str, list[str]] = defaultdict(list)
    for name, shard in index.items():
        if name.startswith(prefix):
            if Path(shard).name != shard:
                _fail("unsafe checkpoint shard path")
            by_shard[shard].append(name)
    frozen = {name: tuple(sorted(values)) for name, values in sorted(by_shard.items())}
    names = tuple(item for values in frozen.values() for item in values)
    required = {
        f"{prefix}eh_proj.weight",
        f"{prefix}enorm.weight",
        f"{prefix}hnorm.weight",
        f"{prefix}shared_head.norm.weight",
    }
    if not required.issubset(names):
        _fail("MTP layer source closure is missing required operands")
    expert_prefix = f"{prefix}mlp.experts."
    expert_tensors = sum(name.startswith(expert_prefix) for name in names)
    if expert_tensors != int(text["n_routed_experts"]) * 6:
        _fail("MTP routed Expert tensor closure differs")
    return layer_id, frozen, {
        "tensor_count": len(names),
        "shard_count": len(frozen),
        "tensor_names_sha256": hashlib.sha256(_canonical(names)).hexdigest(),
        "expert_tensor_count": expert_tensors,
        "shards": list(frozen),
    }


def _iter_weights(model_root: Path, by_shard: dict[str, tuple[str, ...]], accounting: dict[str, int]):
    from safetensors import safe_open

    for shard, names in by_shard.items():
        path = model_root / shard
        if not path.is_file():
            _fail(f"missing MTP checkpoint shard: {shard}")
        with safe_open(path, framework="pt") as tensors:
            available = set(tensors.keys())
            for name in names:
                if name not in available:
                    _fail(f"checkpoint index/header mismatch: {name}")
                value = tensors.get_tensor(name)
                accounting["source_tensors_yielded"] += 1
                accounting["source_bytes_yielded"] += value.numel() * value.element_size()
                yield name, value


def _make_config(model_root: Path, draft_steps: int):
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
        speculative_config={"method": "mtp", "num_speculative_tokens": draft_steps},
        dtype="bfloat16",
        kv_cache_dtype="auto",
        disable_custom_all_reduce=True,
    ).create_engine_config()


def _tensor_bytes(value) -> bytes:
    import torch

    return value.detach().contiguous().reshape(-1).view(torch.uint8).cpu().numpy().tobytes()


def _save_tensor(directory: Path, role: str, value) -> dict[str, object]:
    import torch

    types = {
        torch.bfloat16: "BF16",
        torch.float32: "F32",
        torch.int32: "I32",
        torch.int64: "I64",
        torch.uint8: "U8",
    }
    if value.dtype not in types or value.device.type != "cuda" or value.device.index != 0:
        _fail(f"unsupported capture tensor for {role}")
    value = value.detach().contiguous()
    if value.is_floating_point() and not bool(torch.isfinite(value.float()).all().item()):
        _fail(f"non-finite capture: {role}")
    return save_raw(
        directory,
        role,
        _tensor_bytes(value),
        types[value.dtype],
        list(value.shape),
        list(value.stride()),
    )


def _callable_source(function) -> dict[str, object]:
    function = inspect.unwrap(getattr(function, "__func__", function))
    path = Path(inspect.getsourcefile(function) or "").resolve(strict=True)
    return {
        "module": function.__module__,
        "qualname": function.__qualname__,
        "path": str(path),
        "source_sha256": _file_sha(path),
        "callable_sha256": sha(inspect.getsource(function).encode()),
    }


def _capture_step(
    *,
    model,
    layer,
    vllm_config,
    layouts,
    position: int,
    input_id: int,
    previous_hidden,
    skip_topk: bool,
    output: Path,
    phase: str,
    expected_token: int | None,
    profile,
) -> tuple[object, int, dict[str, object]]:
    import torch
    import vllm.models.deepseek_v32.nvidia.mtp as mtp_source
    from vllm.forward_context import set_forward_context

    block = layer.mtp_block
    block.self_attn.skip_topk = skip_topk
    metadata, slot_mapping = forward._decode_metadata(block, layouts, position)
    position_tensor = torch.tensor([position], dtype=torch.long, device="cuda")
    input_ids = torch.tensor([input_id], dtype=torch.long, device="cuda")
    wall_started = time.monotonic()
    cuda_started = torch.cuda.Event(enable_timing=True)
    cuda_finished = torch.cuda.Event(enable_timing=True)
    cuda_started.record()
    inputs_embeds = model.model.embed_input_ids(input_ids)
    observed: dict[str, object] = {}

    original_eh = mtp_source.fused_eh_norm
    original_plan = mtp_source.run_glm52_plan
    original_block = block.forward
    original_norm = layer.shared_head.norm.forward

    def capture_eh(*args, **kwargs):
        result = original_eh(*args, **kwargs)
        observed["eh_input"] = result.detach().clone()
        return result

    def capture_plan(*args, **kwargs):
        result = original_plan(*args, **kwargs)
        if result is not None:
            observed["eh_projected"] = result.detach().clone()
            observed["eh_projection_provider"] = "glm52-low-latency-plan"
        return result

    def capture_fallback(_module, _args, result):
        if "eh_projected" in observed:
            _fail("both MTP eh projection providers executed")
        observed["eh_projected"] = result.detach().clone()
        observed["eh_projection_provider"] = "torch-linear-fallback"

    def capture_block(*args, **kwargs):
        result = original_block(*args, **kwargs)
        observed["pre_final_hidden"] = result[0].detach().clone()
        observed["pre_final_residual"] = result[1].detach().clone()
        return result

    def capture_norm(*args, **kwargs):
        result = original_norm(*args, **kwargs)
        observed["post_final_hidden"] = result[0].detach().clone()
        return result

    with ExitStack() as stack:
        stack.enter_context(patch.object(mtp_source, "fused_eh_norm", capture_eh))
        stack.enter_context(patch.object(mtp_source, "run_glm52_plan", capture_plan))
        stack.enter_context(patch.object(block, "forward", capture_block))
        stack.enter_context(patch.object(layer.shared_head.norm, "forward", capture_norm))
        projection_hook = layer.eh_proj.register_forward_hook(capture_fallback)
        stack.callback(projection_hook.remove)
        route = stack.enter_context(full._capture_route(block, True))
        norm_dispatch = stack.enter_context(profile.observe_norms())
        with (
            torch.inference_mode(),
            set_forward_context(
                metadata,
                vllm_config,
                num_tokens=1,
                slot_mapping=slot_mapping,
                skip_compiled=True,
            ),
        ):
            last_hidden, recycle_hidden = layer(
                input_ids,
                position_tensor,
                previous_hidden,
                inputs_embeds,
                0,
            )
            logits = model.model.compute_logits(last_hidden, 0)
        cuda_finished.record()
        torch.cuda.synchronize()
    cuda_elapsed_ms = float(cuda_started.elapsed_time(cuda_finished))
    wall_compute_seconds = time.monotonic() - wall_started

    if len(route) != 1 or tuple(route[0].shape) != (1, 8):
        _fail(f"MTP position {position} emitted an invalid routed Expert set")
    required = {
        "eh_input",
        "eh_projected",
        "pre_final_hidden",
        "pre_final_residual",
        "post_final_hidden",
    }
    if set(observed) != required | {"eh_projection_provider"}:
        _fail(f"MTP position {position} intermediate capture differs: {sorted(observed)}")
    if not torch.equal(last_hidden, recycle_hidden) or not torch.equal(
        last_hidden, observed["post_final_hidden"]
    ):
        _fail("MTP post-final-norm recycle contract differs")
    greedy = int(torch.argmax(logits[0]).item())
    step_dir = output / f"step-{position:03d}"
    step_dir.mkdir()
    artifacts = {
        "input_embedding": _save_tensor(step_dir, "input_embedding", inputs_embeds),
        "previous_hidden": _save_tensor(step_dir, "previous_hidden", previous_hidden),
        "route_ids": _save_tensor(step_dir, "route_ids", route[0]),
        "topk": _save_tensor(step_dir, "topk", block.self_attn.topk_indices_buffer[0]),
        "logits": _save_tensor(step_dir, "logits", logits),
        "greedy": _save_tensor(
            step_dir,
            "greedy",
            torch.tensor([greedy], dtype=torch.int64, device="cuda"),
        ),
    }
    for name in sorted(required):
        artifacts[name] = _save_tensor(step_dir, name, observed[name])
    return recycle_hidden.detach().clone(), greedy, {
        "position": position,
        "phase": phase,
        "input_id": input_id,
        "skip_topk": skip_topk,
        "eh_projection_provider": observed["eh_projection_provider"],
        "greedy": greedy,
        "expected_target_token": expected_token,
        "matches_target": expected_token is None or greedy == expected_token,
        "capture_instrumented_cuda_elapsed_ms": cuda_elapsed_ms,
        "capture_instrumented_wall_compute_seconds": wall_compute_seconds,
        "norm_dispatch": norm_dispatch,
        "artifacts": artifacts,
    }


def _plain_step(
    *,
    model,
    layer,
    vllm_config,
    layouts,
    position: int,
    input_id,
    previous_hidden,
    skip_topk: bool,
):
    """Run the same native path without capture clones or host token sync."""

    import torch
    from vllm.forward_context import set_forward_context

    block = layer.mtp_block
    block.self_attn.skip_topk = skip_topk
    metadata, slot_mapping = forward._decode_metadata(block, layouts, position)
    positions = torch.tensor([position], dtype=torch.long, device="cuda")
    if isinstance(input_id, int):
        input_ids = torch.tensor([input_id], dtype=torch.long, device="cuda")
    else:
        input_ids = input_id.to(dtype=torch.long).reshape(1)
    inputs_embeds = model.model.embed_input_ids(input_ids)
    with (
        torch.inference_mode(),
        set_forward_context(
            metadata,
            vllm_config,
            num_tokens=1,
            slot_mapping=slot_mapping,
            skip_compiled=True,
        ),
    ):
        last_hidden, recycle_hidden = layer(
            input_ids, positions, previous_hidden, inputs_embeds, 0
        )
        logits = model.model.compute_logits(last_hidden, 0)
        greedy = torch.argmax(logits, dim=-1)
    return recycle_hidden, greedy


def _percentile(values: list[float], fraction: float) -> float:
    if not values or not 0.0 < fraction <= 1.0:
        _fail("percentile requires samples and a fraction in (0, 1]")
    ordered = sorted(values)
    # Nearest-rank percentile: rank is one-based, so p95 of 20 samples is
    # sample 19 (zero-based index 18), not the maximum.
    return ordered[math.ceil(len(ordered) * fraction) - 1]


def _benchmark_native_drafts(
    *,
    model,
    layer,
    vllm_config,
    layouts,
    prompt_inputs: list[int],
    hidden: list[object],
    iterations: int,
    draft_steps: int,
    expected_drafts: list[int],
) -> dict[str, object]:
    """Measure a warm proposal cycle; reference metadata setup stays included."""

    import torch

    if isinstance(iterations, bool) or not 5 <= iterations <= 200:
        _fail("benchmark_iterations must be in 5..200")

    # Establish positions before the proposal point once. Position base is
    # recomputed in every measured cycle, exactly as draft step zero requires.
    layer.mtp_block.self_attn.topk_indices_buffer.fill_(-2)
    for position, input_id in enumerate(prompt_inputs[:-1]):
        _plain_step(
            model=model,
            layer=layer,
            vllm_config=vllm_config,
            layouts=layouts,
            position=position,
            input_id=input_id,
            previous_hidden=hidden[position],
            skip_topk=False,
        )
    torch.cuda.synchronize()

    cuda_samples: list[float] = []
    wall_samples: list[float] = []
    last_drafts = None
    base = len(prompt_inputs) - 1
    for _ in range(iterations + 2):
        started = torch.cuda.Event(enable_timing=True)
        finished = torch.cuda.Event(enable_timing=True)
        wall_started = time.monotonic()
        started.record()
        recycle, greedy = _plain_step(
            model=model,
            layer=layer,
            vllm_config=vllm_config,
            layouts=layouts,
            position=base,
            input_id=prompt_inputs[-1],
            previous_hidden=hidden[-1],
            skip_topk=False,
        )
        drafts = [greedy]
        for draft_index in range(1, draft_steps):
            recycle, greedy = _plain_step(
                model=model,
                layer=layer,
                vllm_config=vllm_config,
                layouts=layouts,
                position=base + draft_index,
                input_id=drafts[-1],
                previous_hidden=recycle,
                skip_topk=True,
            )
            drafts.append(greedy)
        finished.record()
        torch.cuda.synchronize()
        actual = [int(value.item()) for value in drafts]
        if actual != expected_drafts:
            _fail(f"uncaptured MTP benchmark changed draft IDs: {actual}")
        last_drafts = actual
        if len(cuda_samples) < iterations and _ >= 2:
            cuda_samples.append(float(started.elapsed_time(finished)))
            wall_samples.append((time.monotonic() - wall_started) * 1000.0)
    return {
        "kind": "warm-native-proposal-reference-with-python-metadata",
        "iterations": iterations,
        "draft_steps": draft_steps,
        "draft_token_ids": last_drafts,
        "cuda_ms": {
            "median": statistics.median(cuda_samples),
            "p95": _percentile(cuda_samples, 0.95),
            "minimum": min(cuda_samples),
            "maximum": max(cuda_samples),
        },
        "wall_ms": {
            "median": statistics.median(wall_samples),
            "p95": _percentile(wall_samples, 0.95),
            "minimum": min(wall_samples),
            "maximum": max(wall_samples),
        },
        "scope": {
            "capture_clones": False,
            "raw_writes": False,
            "fresh_weight_load": False,
            "jit_warmups_excluded": 2,
            "python_metadata_setup_included": True,
            "mirage_native_runtime_measurement": False,
        },
    }


def _target_conditioned_input(
    request: dict[str, object], steps: list[dict[str, object]], position: int
) -> int:
    prompt = request["prompt_ids"]
    if not isinstance(prompt, list):
        _fail("validated prompt unexpectedly differs")
    if position + 1 < len(prompt):
        return int(prompt[position + 1])
    return int(steps[position]["greedy"])


def _accepted_prefix(actual: list[int], expected: list[int]) -> int:
    return next(
        (
            index
            for index, (candidate, target) in enumerate(zip(actual, expected))
            if candidate != target
        ),
        len(actual),
    )


def _scan_target_conditioned_acceptance(
    *,
    model,
    layer,
    vllm_config,
    layouts,
    caches,
    request: dict[str, object],
    history: list[dict[str, object]],
    hidden: list[object],
    draft_steps: int,
) -> dict[str, object]:
    """Teacher-force each eligible target boundary and measure draft acceptance."""

    import torch

    prompt = request["prompt_ids"]
    if not isinstance(prompt, list):
        _fail("validated prompt unexpectedly differs")
    first_base = len(prompt) - 1
    last_base = len(history) - draft_steps - 1
    if last_base < first_base:
        _fail("target history has no complete MTP acceptance window")
    rows = []
    counts = {value: 0 for value in range(draft_steps + 1)}
    for base in range(first_base, last_base + 1):
        for cache in caches.values():
            cache.zero_()
        layer.mtp_block.self_attn.topk_indices_buffer.fill_(-2)
        recycle = None
        first = None
        for position in range(base + 1):
            recycle, first = _plain_step(
                model=model,
                layer=layer,
                vllm_config=vllm_config,
                layouts=layouts,
                position=position,
                input_id=_target_conditioned_input(request, history, position),
                previous_hidden=hidden[position],
                skip_topk=False,
            )
        if recycle is None or first is None:
            _fail("target-conditioned replay produced no proposal")
        drafts = [first]
        for draft_index in range(1, draft_steps):
            recycle, greedy = _plain_step(
                model=model,
                layer=layer,
                vllm_config=vllm_config,
                layouts=layouts,
                position=base + draft_index,
                input_id=drafts[-1],
                previous_hidden=recycle,
                skip_topk=True,
            )
            drafts.append(greedy)
        torch.cuda.synchronize()
        actual = [int(value.item()) for value in drafts]
        expected = [
            int(history[base + offset]["greedy"])
            for offset in range(1, draft_steps + 1)
        ]
        accepted = _accepted_prefix(actual, expected)
        counts[accepted] += 1
        rows.append(
            {
                "base_target_position": base,
                "mtp_input_id": _target_conditioned_input(request, history, base),
                "draft_token_ids": actual,
                "expected_target_tokens": expected,
                "accepted_prefix_length": accepted,
            }
        )
    mean = sum(key * value for key, value in counts.items()) / len(rows)
    return {
        "kind": "sequential-target-conditioned-mtp-acceptance-scan",
        "draft_steps": draft_steps,
        "window_count": len(rows),
        "accepted_prefix_histogram": {str(key): value for key, value in counts.items()},
        "mean_accepted_prefix_length": mean,
        "mean_tokens_per_target_verification_upper_bound": mean + 1.0,
        "windows": rows,
        "scope": {
            "frozen_target_hidden_teacher_forcing": True,
            "fresh_zeroed_mtp_kv_per_window": True,
            "step_zero_indexer_recomputed": True,
            "later_draft_indexer_reused": True,
            "target_batched_verification_executed": False,
            "server_batched_prefill_equivalence_claimed": False,
        },
    }


def run(args) -> dict[str, object]:
    if "torch" in sys.modules:
        _fail("run the MTP reference in a fresh process before importing Torch")
    output = _safe_output_root(args.output)
    started = time.monotonic()
    request, history, hidden_raw, prompt_inputs, expected, target_provenance = (
        _validate_target_history(args.target_reference, args.draft_steps)
    )
    model_root = args.source.resolve(strict=True)
    text, index, target_sources = _validate_target(model_root)

    import torch
    from vllm.config import set_current_vllm_config
    from vllm.model_executor.model_loader.utils import process_weights_after_loading
    from vllm.model_executor.model_loader.weight_utils import default_weight_loader
    from vllm.models.deepseek_v32.nvidia.mtp import DeepseekV32MTP
    from vllm.utils.torch_utils import set_default_torch_dtype
    from vllm.v1.worker.workspace import init_workspace_manager, reset_workspace_manager
    import reference_profile

    torch.cuda.set_device(0)
    if torch.cuda.get_device_capability(0) != (12, 1):
        _fail("MTP gate requires GB10 sm_121")
    source_identity = _verify_vllm_sources(args.vllm_source)
    layer_id, by_shard, selection = _select_mtp_sources(text, index)
    config = _make_config(model_root, args.draft_steps)
    accounting = {"source_tensors_yielded": 0, "source_bytes_yielded": 0}
    torch.cuda.reset_peak_memory_stats()
    with (
        load._single_rank(config),
        set_current_vllm_config(config),
        reference_profile.worker_reference_profile(
            config,
            image_binding=args.image_binding,
            vllm_source=args.vllm_source,
            pdl_enabled=False,
        ) as profile,
    ):
        with set_default_torch_dtype(config.model_config.dtype), torch.device("cuda"):
            model = DeepseekV32MTP(vllm_config=config)
        before_names = set(dict(model.named_parameters()))
        loaded = model.load_weights(_iter_weights(model_root, by_shard, accounting))
        manual = {
            "model.embed_tokens.weight": "model.embed_tokens.weight",
            f"model.layers.{layer_id}.shared_head.head.weight": "lm_head.weight",
        }
        parameters = dict(model.named_parameters())
        for runtime_name, source_name in manual.items():
            parameter = parameters.get(runtime_name)
            if parameter is None:
                _fail(f"MTP runtime parameter is absent: {runtime_name}")
            source = full._read_source_tensor(model_root, source_name)
            getattr(parameter, "weight_loader", default_weight_loader)(parameter, source)
            loaded.add(runtime_name)
            del source
        missing = sorted(before_names - loaded)
        if missing:
            _fail(f"MTP parameter load is incomplete: {missing[:8]}")
        if accounting["source_tensors_yielded"] != selection["tensor_count"]:
            _fail("not every selected MTP source tensor was yielded")
        process_weights_after_loading(
            model, config.speculative_config.draft_model_config, torch.device("cuda")
        )
        model.eval()
        torch.cuda.synchronize()
        reset_workspace_manager()
        init_workspace_manager(torch.device("cuda"))
        layer = model.model.layers[str(layer_id)]
        caches, layouts = forward._allocate_caches(
            layer.mtp_block, config, max_positions=MAX_POSITIONS
        )
        layer.mtp_block.self_attn.topk_indices_buffer.fill_(-2)

        hidden = [
            torch.frombuffer(bytearray(raw), dtype=torch.bfloat16)
            .reshape(1, int(text["hidden_size"]))
            .to(device="cuda")
            for raw in hidden_raw
        ]
        steps: list[dict[str, object]] = []
        recycle = None
        for position, input_id in enumerate(prompt_inputs):
            recycle, _, row = _capture_step(
                model=model,
                layer=layer,
                vllm_config=config,
                layouts=layouts,
                position=position,
                input_id=input_id,
                previous_hidden=hidden[position],
                skip_topk=False,
                output=output,
                phase="target-history-prefill",
                expected_token=(expected[0] if position == len(prompt_inputs) - 1 else None),
                profile=profile,
            )
            steps.append(row)
        if recycle is None:
            _fail("MTP prefill produced no recycled hidden")
        drafts = [steps[-1]["greedy"]]
        for draft_index in range(1, args.draft_steps):
            position = len(prompt_inputs) - 1 + draft_index
            recycle, greedy, row = _capture_step(
                model=model,
                layer=layer,
                vllm_config=config,
                layouts=layouts,
                position=position,
                input_id=int(drafts[-1]),
                previous_hidden=recycle,
                skip_topk=True,
                output=output,
                phase="mtp-recycled-draft",
                expected_token=expected[draft_index],
                profile=profile,
            )
            drafts.append(greedy)
            steps.append(row)
        torch.cuda.synchronize()
        acceptance_scan = _scan_target_conditioned_acceptance(
            model=model,
            layer=layer,
            vllm_config=config,
            layouts=layouts,
            caches=caches,
            request=request,
            history=history,
            hidden=hidden,
            draft_steps=args.draft_steps,
        )
        prompt_hidden = hidden[: len(prompt_inputs)]
        benchmark_k1 = _benchmark_native_drafts(
            model=model,
            layer=layer,
            vllm_config=config,
            layouts=layouts,
            prompt_inputs=prompt_inputs,
            hidden=prompt_hidden,
            iterations=args.benchmark_iterations,
            draft_steps=1,
            expected_drafts=[int(drafts[0])],
        )
        benchmark_full = _benchmark_native_drafts(
            model=model,
            layer=layer,
            vllm_config=config,
            layouts=layouts,
            prompt_inputs=prompt_inputs,
            hidden=prompt_hidden,
            iterations=args.benchmark_iterations,
            draft_steps=args.draft_steps,
            expected_drafts=[int(value) for value in drafts],
        )
        cache_receipts = {
            name: _save_tensor(output, f"cache-{ordinal}", value)
            for ordinal, (name, value) in enumerate(sorted(caches.items()))
        }
        memory = {
            "allocated_bytes": torch.cuda.memory_allocated(),
            "reserved_bytes": torch.cuda.memory_reserved(),
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
            "rss_bytes": load._rss_bytes(),
        }
        if max(memory.values()) > MEMORY_CEILING:
            _fail("bounded MTP reference exceeded the 96 GiB execution gate")
        callable_sources = {
            "mtp_forward": _callable_source(layer.forward),
            "mtp_compute_logits": _callable_source(model.model.compute_logits),
            "mtp_block_forward": _callable_source(layer.mtp_block.forward),
        }
        worker_profile = profile.identity

    receipt = {
        "schema_version": 1,
        "kind": "glm53-753b-official-mtp-sequential-reference",
        "status": "diagnostic-complete",
        "scope": {
            "offline_only": True,
            "online_runtime_dependency": False,
            "sequential_target_history_replay": True,
            "server_batched_prefill_equivalence_claimed": False,
            "target_verification_executed": False,
        },
        "target": {
            "model_id": MODEL_ID,
            "revision": REVISION,
            "config_sha256": CONFIG_SHA256,
            "index_sha256": INDEX_SHA256,
            "mtp_layer_id": layer_id,
            "metadata_sources": target_sources,
        },
        "implementation": {
            "runner_sha256": _file_sha(Path(__file__).resolve()),
            "reference_image": REFERENCE_IMAGE,
            "reference_image_id": REFERENCE_IMAGE_ID,
            "vllm": source_identity,
            "worker_reference_profile": worker_profile,
            "callables": callable_sources,
            "cuda_device": torch.cuda.get_device_name(0),
            "cuda_capability": list(torch.cuda.get_device_capability(0)),
            "torch_version": torch.__version__,
        },
        "target_reference": target_provenance,
        "source_selection": {**selection, **accounting},
        "request": request,
        "draft_steps": args.draft_steps,
        "expected_target_tokens": expected,
        "draft_token_ids": drafts,
        "accepted_prefix_length": next(
            (index for index, (actual, wanted) in enumerate(zip(drafts, expected)) if actual != wanted),
            len(drafts),
        ),
        "all_drafts_match_target": drafts == expected,
        "acceptance_scan": acceptance_scan,
        "benchmark": {"k1": benchmark_k1, f"k{args.draft_steps}": benchmark_full},
        "steps": steps,
        "cache_layouts": layouts,
        "final_caches": cache_receipts,
        "memory": memory,
        "elapsed_seconds": round(time.monotonic() - started, 6),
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
    parser.add_argument("--target-reference", type=Path, required=True)
    parser.add_argument("--vllm-source", type=Path, required=True)
    parser.add_argument("--image-binding", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--draft-steps", type=int, default=4)
    parser.add_argument("--benchmark-iterations", type=int, default=20)
    args = parser.parse_args()
    try:
        receipt = run(args)
    except (MTPReferenceError, OSError, RuntimeError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print(
        "status="
        + str(receipt["status"])
        + " drafts="
        + json.dumps(receipt["draft_token_ids"])
        + " accepted_prefix="
        + str(receipt["accepted_prefix_length"])
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
