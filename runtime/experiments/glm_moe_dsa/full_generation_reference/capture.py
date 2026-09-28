"""OFFLINE official GLM-5.3 layer-streamed generation diagnostics, never a runtime."""
from __future__ import annotations

import json
import hashlib
import os
import re
import sys
from contextlib import closing
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(REPO / "src"), str(Path(__file__).resolve().parent.parent)]
from mirage.io_reader import BufferedPreadReader

_WIDTHS = {"BF16": 2, "F32": 4, "I32": 4, "I64": 8, "U8": 1}
_LIMIT = 64 * 1024**2
# Actual old observations, not settings requested by this new capture. Both
# authenticated workers recorded this exact configuration at all 128 calls.
BLAS_REFERENCE = {
    "p0_pair_receipt_sha256": "b614d6ce6bfefdecd029d42181500c52391a0698b5264ebf7837eba3851f7718",
    "p0_first_worker_sha256": "c0feeabb1d49687a52c85f476288aacdb26100a904599c557562e7304f94a7d8",
    "p0_second_worker_sha256": "c6aee4f1df3fc08c549051b7218beee254c13ff1b20bb742bc0fdf9c69667171",
    "pair_receipt_sha256": "ffb41cd4cb43cac8cfb28865945712d995fb69193cba8b5963342a5909810681",
    "first_worker_sha256": "55d5dc8cbef8f72b14b86d1cf5044ab8fd6e5517598106f057986aebfa6a445e",
    "second_worker_sha256": "25b629d17d92b7a52ee6325b59fa891ebbc33be98eaa3f6afc77552a33c44087",
    "canonical_configuration_sha256": "75a8381d9d52256b3b8a529e53fa9e7e29f21b68dddacccf5c07868d2cf304a5",
}
BLAS_ENVIRONMENT = ("CUBLASLT_WORKSPACE_SIZE", "CUBLAS_WORKSPACE_CONFIG", "NVIDIA_TF32_OVERRIDE",
                    "TORCH_ALLOW_TF32_CUBLAS_OVERRIDE", "TORCH_BLAS_PREFER_CUBLASLT",
                    "TORCH_CUBLASLT_UNIFIED_WORKSPACE")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def encoded(value):
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def validate_blas_configuration(value):
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    require(type(value) is dict and sha(raw) == BLAS_REFERENCE["canonical_configuration_sha256"],
            "actual configuration differs from frozen BLAS observations")


def json_object(raw):
    def pairs(values):
        result = {}
        for key, value in values:
            require(key not in result, "duplicate JSON field")
            result[key] = value
        return result
    result = json.loads(raw, object_pairs_hook=pairs)
    require(type(result) is dict, "JSON object required")
    encoded(result)
    return result


def read_regular(path, maximum=_LIMIT):
    path = Path(path)
    require(".." not in path.parts and not any(p.is_symlink() for p in (path, *path.parents)),
            "symlink/traversal input rejected")
    with closing(BufferedPreadReader(path)) as reader:
        require(reader.identity.size <= maximum, "input exceeds bounded extent")
        raw = reader.read_exact(0, reader.identity.size, path.name) if reader.identity.size else b""
        reader.verify_unchanged()
        return raw


def _raw_extent(dtype, shape, strides):
    require(type(dtype) is str and dtype in _WIDTHS and type(shape) is list and bool(shape) and
            len(shape) <= 8 and type(strides) is list and len(strides) == len(shape),
            "typed raw metadata differs")
    count = 1
    for dimension, stride in reversed(list(zip(shape, strides))):
        require(type(dimension) is int and dimension > 0 and type(stride) is int and stride == count,
                "typed raw must have positive contiguous shape/strides")
        count *= dimension
    require(count * _WIDTHS[dtype] <= _LIMIT, "typed raw exceeds bounded extent")
    return count * _WIDTHS[dtype]


def save_raw(directory, role, raw, dtype, shape, element_strides):
    """Write one actual capture, exclusively; the enclosing receipt publishes last."""
    require(type(role) is str and re.fullmatch(r"[a-z][a-z0-9_.-]{0,127}", role) is not None,
            "invalid raw role")
    size = _raw_extent(dtype, shape, element_strides)
    require(type(raw) is bytes and len(raw) == size, "raw length differs from typed extent")
    name = role + ".bin"
    with (Path(directory) / name).open("xb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    return {"file": name, "dtype": dtype, "shape": list(shape), "element_strides": list(element_strides),
            "bytes": size, "sha256": sha(raw)}


def load_raw(directory, record):
    """Authenticate the opened regular FD; return detached immutable bytes."""
    require(type(record) is dict and set(record) == {
        "file", "dtype", "shape", "element_strides", "bytes", "sha256"}, "raw record fields differ")
    record = json_object(encoded(record))  # The caller cannot mutate the admitted descriptor during I/O.
    name = record["file"]
    require(type(name) is str and re.fullmatch(r"[a-z][a-z0-9_.-]{0,127}\.bin", name) is not None,
            "invalid raw filename")
    size = _raw_extent(record["dtype"], record["shape"], record["element_strides"])
    require(type(record["bytes"]) is int and record["bytes"] == size, "record length differs")
    raw = read_regular(Path(directory) / name, size)
    require(len(raw) == size and sha(raw) == record["sha256"], "raw bytes/hash differ")
    return raw


def reattach_caches(layer, config, caches, layouts):
    """Bind retained CUDA storage to a freshly loaded *upstream* layer.

    Metadata mirrors the existing _allocate_caches algorithm; no tensor is
    allocated, copied or cleared. Validate every actual backend spec first.
    """
    prefix = f"model.layers.{layer.layer_idx}.self_attn"
    modules = {name: module for name, module in config.compilation_config.static_forward_context.items()
               if name.startswith(prefix) and hasattr(module, "get_kv_cache_spec")}
    require(bool(modules) and set(modules) == set(caches) == set(layouts), "retained cache owners differ")
    for name, module in modules.items():
        spec, backend = module.get_kv_cache_spec(config), module.get_attn_backend()
        storage = getattr(spec, "storage_block_size", spec.block_size)
        sizes = [value for value in backend.get_supported_kernel_block_sizes()
                 if isinstance(value, int) and value > 0 and storage % value == 0]
        require(bool(sizes), "native cache has no supported kernel tile")
        tile = max(sizes)
        physical, pages = storage // tile, (128 + storage - 1) // storage
        dtype_name = getattr(spec, "cache_dtype_str", None) or "auto"
        shape = backend.get_kv_cache_shape(pages * physical, tile, getattr(spec, "num_kv_heads", 1),
                                          spec.head_size, dtype_name)
        expected = {"backend": backend.get_name(), "shape": list(shape), "dtype": str(spec.dtype),
                    "page_size_bytes": spec.page_size_bytes, "storage_block_size": storage,
                    "kernel_block_size": tile, "physical_blocks_per_logical_page": physical,
                    "cache_dtype_str": dtype_name, "logical_pages": pages, "max_positions": 128}
        value = caches[name]
        require(encoded(layouts[name]) == encoded(expected), "new native cache layout differs from retained layout")
        require(tuple(value.shape) == tuple(shape) and value.dtype == spec.dtype and
                value.device.type == "cuda" and value.device.index == 0 and value.is_contiguous() and
                value.numel() * value.element_size() == pages * spec.page_size_bytes and value.data_ptr() != 0,
                "retained actual CUDA cache extent differs")
    for name, module in modules.items():
        module.kv_cache = caches[name]


def validate_request(request, vocab_size):
    require(type(request) is dict and set(request) == {
        "prompt_ids", "eos_ids", "max_new_tokens", "max_positions"}, "generation request fields differ")
    require(type(vocab_size) is int and vocab_size > 0, "invalid vocabulary size")
    for role in ("prompt_ids", "eos_ids"):
        require(type(request[role]) is list and all(
            type(token) is int and 0 <= token < vocab_size for token in request[role]),
            role + " must be integer vocabulary IDs")
    require(bool(request["prompt_ids"]), "Prompt must not be empty")
    require(len(set(request["eos_ids"])) == len(request["eos_ids"]), "duplicate EOS IDs")
    require(type(request["max_new_tokens"]) is int and request["max_new_tokens"] > 0,
            "max_new_tokens must be positive")
    require(type(request["max_positions"]) is int and request["max_positions"] == 128,
            "this reference is bounded to 128 positions")
    require(len(request["prompt_ids"]) + request["max_new_tokens"] - 1 <= 128,
            "generation forward budget exceeds 128 positions")
    return json.loads(json.dumps(request))


def load_input(path, expected_sha256):
    require(type(expected_sha256) is str and re.fullmatch(r"[0-9a-f]{64}", expected_sha256) is not None,
            "input SHA must be explicit")
    raw = read_regular(path, 64 * 1024)
    require(sha(raw) == expected_sha256, "input SHA differs")
    return validate_request(json_object(raw), 154880)


def validate_boundary(request, state, *, vocab_size):
    """Authenticate supplied control history without invoking any forward."""
    request = validate_request(request, vocab_size)
    require(type(state) is dict, "complete token boundary must be an object")
    state = json_object(encoded(state))
    steps, prompt, generated = state.get("steps"), request["prompt_ids"], []
    require(type(steps) is list and 0 < len(steps) < 128, "complete token history required")
    for position, row in enumerate(steps):
        require(type(row) is dict and type(row.get("greedy")) is int and 0 <= row["greedy"] < vocab_size,
                "invalid historical greedy")
        phase = "prefill" if position < len(prompt) else "decode"
        token = prompt[position] if phase == "prefill" else generated[-1]
        require(encoded(row) == encoded({"position": position, "input_token": token, "phase": phase,
                                         "greedy": row["greedy"]}), "generation history is not contiguous/causal")
        if position >= len(prompt) - 1:
            generated.append(row["greedy"])
            require(row["greedy"] not in request["eos_ids"] and len(generated) < request["max_new_tokens"],
                    "completed generation cannot resume")
    expected = {"generated_ids": generated, "steps": steps, "prefill_steps": min(len(prompt), len(steps)),
                "decode_steps": max(0, len(steps) - len(prompt)), "next_position": len(steps),
                "stop_reason": "not_finished", "complete": False}
    require(encoded(state) == encoded(expected), "complete token boundary/control fields differ")
    return state


def generate(request, forward, *, vocab_size, completed=None, initial=None):
    """Control seam: forward(position, actual_input_id, phase) is the external GPU.

    The literal host fixture and actual native 78-layer forward use this same
    driver. A return value proves control completion, never numerical acceptance.
    """
    request = validate_request(request, vocab_size)
    result = (validate_boundary(request, initial, vocab_size=vocab_size) if initial is not None else
              {"generated_ids": [], "steps": [], "prefill_steps": 0, "decode_steps": 0,
               "next_position": 0, "stop_reason": "not_finished", "complete": False})
    prompt, limit = request["prompt_ids"], request["max_new_tokens"]
    while not result["complete"]:
        position = result["next_position"]
        phase = "prefill" if position < len(prompt) else "decode"
        token = prompt[position] if phase == "prefill" else result["generated_ids"][-1]
        greedy = forward(position, token, phase)
        require(type(greedy) is int and 0 <= greedy < vocab_size,
                "native greedy is outside the vocabulary")
        result["steps"].append({"position": position, "input_token": token,
                                "phase": phase, "greedy": greedy})
        result[phase + "_steps"] += 1
        result["next_position"] += 1
        if result["next_position"] >= len(prompt):
            result["generated_ids"].append(greedy)
            if greedy in request["eos_ids"]:
                result.update(stop_reason="eos", complete=True)
            elif len(result["generated_ids"]) == limit:
                result.update(stop_reason="max_new_tokens", complete=True)
        if completed is not None:
            completed(json.loads(json.dumps(result)))
    return result


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "image-binding", "vllm-source", "deepgemm-source", "flashinfer-source",
                 "graph", "input-json", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--input-sha256", required=True)
    parser.add_argument("--resume-from", type=Path)
    parser.add_argument("--resume-progress-sha256")
    parser.add_argument("--watchdog-seconds", type=int, required=True,
                        help="finite cooperative deadline; Main must also enforce a hard process watchdog")
    args = parser.parse_args()
    if (args.resume_from is None) != (args.resume_progress_sha256 is None):
        parser.error("--resume-from and --resume-progress-sha256 must be supplied together")
    from full_generation_reference.native import run
    receipt = run(args)
    print("status=" + receipt["status"] + " generated=" + str(receipt["generation"]["generated_ids"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
