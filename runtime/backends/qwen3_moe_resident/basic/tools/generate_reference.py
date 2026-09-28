#!/usr/bin/env python3
"""Offline GPU reference fixtures for the existing Qwen basic native probe.

This tool is never imported by Mirage Runtime. GPU execution belongs to Main.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.util
import inspect
import json
import math
import os
from pathlib import Path
import re
import stat
import sys

MODEL_REVISION = "d206ba732169f29bb77fbf80fc2c4b81d4d30782"
VLLM_REVISION = "487ecf187d3dfe74d2cf6119a92881dba403c219"
TORCH_VERSION = "2.13.0+cu130"
MOE_EXTENSION = "vllm._moe_C_stable_libtorch"
SOURCE_PINS = {
    "ir/ops/layernorm.py": "65d33dcb96404ddde273acf84ef901151a8155a2cffc144bdd0c49fe1d576a22",
    "ir/op.py": "fd0355b398c0d96235bb6aba0c9c08f73c199429bd8ec2aed227178c297c1eb2",
    "_custom_ops.py": "5ca3b8955ff2dca446813057e6678065a44ec283d73db4a9d8fd24328cb4ed07",
    # The already-admitted image includes the two reviewed platform patches
    # documented in REFERENCE.md; do not replace it with the upstream file.
    "platforms/cuda.py": "654e62487ecc059feefe204897012622ec4ea85907775d37b9dde5fec47e3e7e",
}
WITNESS_SHA256 = "e76fe2b74ca1cceec1a2c495ef2f059ff2aa05268737677c225726a7de75dac2"
GAMMA_PARAMETER = "model.layers.0.input_layernorm.weight"
ROUTER_PARAMETER = "model.layers.0.mlp.gate.weight"
H, E, V, K = 2048, 128, 151936, 8
BATCH_CAPACITY = 1024
CHUNK_BYTES = 8 * 1024 * 1024


def require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def digest_string(value: str) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def read_file(path: Path, *, keep: bool = False, maximum: int = 8 << 30) -> tuple[dict, bytes | None]:
    """Hash one bounded regular open object; no symlink or changing-file receipt."""
    fd = os.open(path, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        before = os.fstat(fd)
        require(stat.S_ISREG(before.st_mode) and 0 <= before.st_size <= maximum,
                f"not a bounded regular file: {path}")
        digest = hashlib.sha256()
        blocks = [] if keep else None
        count = 0
        while block := os.read(fd, CHUNK_BYTES):
            count += len(block)
            require(count <= before.st_size, f"file grew during read: {path}")
            digest.update(block)
            if blocks is not None:
                blocks.append(block)
        after = os.fstat(fd)
        identity = lambda s: (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)
        require(identity(before) == identity(after) and count == before.st_size,
                f"file changed during read: {path}")
        return {"path": str(path), "bytes": count, "sha256": digest.hexdigest()}, (
            b"".join(blocks) if blocks is not None else None)
    finally:
        os.close(fd)


def verify_source(path: Path, expected: str) -> dict:
    require(digest_string(expected), "source pin must be lowercase SHA-256")
    row, _ = read_file(path)
    require(row["sha256"] == expected, f"source/library SHA-256 differs: {path}")
    return row


def witness_entry(document: dict, parameter: str, shape: tuple[int, ...]) -> dict:
    require(document.get("model_revision") == MODEL_REVISION, "witness Target revision differs")
    matches = [row for row in document.get("view_witnesses", []) if row.get("parameter") == parameter]
    require(len(matches) == 1, "witness parameter is missing or duplicated")
    row = matches[0]
    strides = [math.prod(shape[i + 1:]) for i in range(len(shape))]
    count = math.prod(shape) * 2
    require(all(type(row.get(name)) is int for name in
                ("element_bytes", "bytes", "logical_bytes", "storage_bytes", "storage_offset_elements")) and
            isinstance(row.get("shape"), list) and isinstance(row.get("element_strides"), list) and
            all(type(value) is int for value in row["shape"] + row["element_strides"]),
            "witness sizes/strides must be integer metadata, not booleans")
    require(row.get("dtype") == "torch.bfloat16" and row.get("shape") == list(shape) and
            row.get("element_strides") == strides and row.get("element_bytes") == 2 and
            row.get("bytes") == count and row.get("logical_bytes") == count and
            row.get("storage_bytes") == count and row.get("storage_offset_elements") == 0 and
            row.get("expert") is None, "witness BF16 physical layout differs")
    name = row.get("file")
    require(isinstance(name, str) and re.fullmatch(r"[A-Za-z0-9_-]+\.bin", name) is not None,
            "witness file must be a local basename")
    require(digest_string(row.get("sha256")), "witness raw SHA-256 is missing or malformed")
    return row


def write_bytes(path: Path, raw: bytes | memoryview) -> dict:
    view = memoryview(raw).cast("B")
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_CLOEXEC | os.O_NOFOLLOW, 0o600)
    try:
        digest = hashlib.sha256()
        offset = 0
        while offset < view.nbytes:
            count = os.write(fd, view[offset:offset + CHUNK_BYTES])
            if count <= 0:
                raise OSError("short fixture write")
            digest.update(view[offset:offset + count])
            offset += count
        os.fsync(fd)
        return {"file": path.name, "bytes": view.nbytes, "sha256": digest.hexdigest()}
    finally:
        os.close(fd)


def write_json(path: Path, value: dict) -> dict:
    return write_bytes(path, (json.dumps(value, sort_keys=True, indent=2) + "\n").encode())


def case_plan(group: str, *, batch_tokens: int | None = None) -> list[dict]:
    require(group in {"all", "norm", "top8", "token", "linear"}, "unknown fixture group")
    require(batch_tokens is None or type(batch_tokens) is int and 1 <= batch_tokens <= BATCH_CAPACITY,
            "batch tokens must be an integer in [1,1024]")
    result = []
    for operation in ("initialize_residual_rmsnorm", "input_residual_rmsnorm",
                      "post_attention_residual_rmsnorm", "final_rmsnorm"):
        for variant in ("varying", "half_ulp"):
            result.append({"name": f"{operation}-{variant}", "group": "norm",
                           "operation": operation, "variant": variant})
    for variant in ("varying", "equal", "near_ties"):
        result.append({"name": f"top8-{variant}", "group": "top8",
                       "operation": "router_softmax_top8", "variant": variant})
    for variant in ("0", "997", str(V - 1)):
        result.append({"name": f"embedding-{variant}", "group": "token",
                       "operation": "embedding", "variant": variant})
    for variant in ("first_tie", "last_max", "signed_zero", "equal_negative"):
        result.append({"name": f"greedy-{variant}", "group": "token",
                       "operation": "greedy_argmax", "variant": variant})
    for operation in ("router_gate", "lm_head"):
        result.append({"name": operation, "group": "linear", "operation": operation, "variant": "varying"})
    for case in result:
        case["kernel_id"] = f"qwen3_moe.{case['operation']}.v1"
    selected = [case for case in result if group == "all" or case["group"] == group]
    if batch_tokens is None:
        return selected  # Preserve the original twenty M1 cases verbatim.
    # One varying case per selected ID, not a new Cartesian qualification
    # matrix. Main chooses the actual T; head/greedy still compute one row.
    unique = {}
    for case in selected:
        unique.setdefault(case["operation"], case)
    return [{**case, "name": f"{case['name']}-c1024-t{batch_tokens}",
             "capacity": BATCH_CAPACITY, "tokens": batch_tokens} for case in unique.values()]


def reference_environment(plan: list[dict], moe_sha: str | None) -> tuple[object, dict, dict]:
    """Actual installed reference operations, with no candidate backend import."""
    require(sys.byteorder == "little", "raw fixture format requires little endian")
    spec = importlib.util.find_spec("vllm")
    require(spec is not None and spec.origin is not None, "the pinned vLLM installation is required")
    root = Path(spec.origin).resolve().parent
    needed = set()
    if any(case["group"] == "norm" for case in plan):
        needed.update(("ir/ops/layernorm.py", "ir/op.py"))
    if any(case["group"] == "top8" for case in plan):
        needed.update(("_custom_ops.py", "platforms/cuda.py"))
    sources = {name: verify_source(root / name, SOURCE_PINS[name]) for name in sorted(needed)}
    # Imports/GPU initialization occur only when Main invokes generation, never
    # at module import or during the pure-stdlib host tests/list-cases command.
    import torch
    import vllm

    require(str(torch.__version__) == TORCH_VERSION, "Torch differs from the admitted reference image")
    require(VLLM_REVISION[:9] in str(vllm.__version__), "vLLM version lacks the pinned commit")
    require(torch.cuda.is_available(), "reference generation requires the actual CUDA device")
    torch.cuda.set_device(0)
    properties = torch.cuda.get_device_properties(0)
    require(torch.cuda.get_device_capability(0) == (12, 1) and properties.multi_processor_count == 48,
            "reference generation requires the admitted SM121/48-SM device")
    implementations = {}
    if any(case["group"] == "norm" for case in plan):
        module = importlib.import_module("vllm.ir.ops.layernorm")
        for name in ("rms_norm", "fused_add_rms_norm"):
            impl = getattr(module, name).impls["native"]
            function = impl.impl_fn
            require(impl.provider == "native" and not impl.inplace and callable(function) and
                    function.__name__ == name and
                    Path(inspect.getsourcefile(function)).resolve() == (root / "ir/ops/layernorm.py").resolve(),
                    "registered norm native implementation differs from pinned source")
            implementations[name] = function
    moe = None
    if any(case["group"] == "top8" for case in plan):
        require(digest_string(moe_sha), "Top8 requires Main's admitted --moe-dso-sha256")
        # The fixed platform loader uses the stable-libtorch extension; its
        # Python module name differs from the `_moe_C` torch.ops namespace.
        moe_spec = importlib.util.find_spec(MOE_EXTENSION)
        require(moe_spec is not None and moe_spec.origin is not None, "actual stable-libtorch MoE library is missing")
        moe_path = Path(moe_spec.origin).resolve()
        moe = verify_source(moe_path, moe_sha)
        library = importlib.import_module(MOE_EXTENSION)
        require(Path(library.__file__).resolve() == moe_path, "import selected a different MoE library")
        ops = importlib.import_module("vllm._custom_ops")
        require(Path(inspect.getsourcefile(ops.topk_softmax)).resolve() == (root / "_custom_ops.py").resolve(),
                "Top8 wrapper differs from pinned source")
        require(torch._C._dispatch_has_kernel_for_dispatch_key("_moe_C::topk_softmax", "CUDA"),
                "Top8 has no registered actual CUDA kernel")
        implementations["top8"] = ops.topk_softmax
        moe["extension_module"] = MOE_EXTENSION
        moe["operator_schema"] = str(torch.ops._moe_C.topk_softmax.default._schema)
    # Recheck source after imports; do not accept a replacement in the window.
    for name in needed:
        verify_source(root / name, SOURCE_PINS[name])
    environment = {"vllm_revision": VLLM_REVISION, "vllm_version": str(vllm.__version__),
                   "torch_version": str(torch.__version__), "torch_git_version": torch.version.git_version,
                   "torch_cuda_version": torch.version.cuda, "sources": sources, "moe_library": moe,
                   "device": {"name": properties.name, "capability": [12, 1],
                              "multiprocessors": properties.multi_processor_count, "total_bytes": properties.total_memory},
                   "math_settings_observed_not_changed": {
                       "allow_tf32": torch.backends.cuda.matmul.allow_tf32,
                       "allow_bf16_reduced_precision_reduction": torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
                       "float32_matmul_precision": torch.get_float32_matmul_precision()}}
    return torch, implementations, environment


def tensor_artifact(torch, path: Path, tensor) -> dict:
    require(tensor.device.type == "cuda" and tensor.is_contiguous(), "reference artifact must be contiguous CUDA storage")
    cpu_bytes = tensor.detach().view(torch.uint8).cpu()
    row = write_bytes(path, memoryview(cpu_bytes.numpy()).cast("B"))
    return {**row, "dtype": str(tensor.dtype), "shape": list(tensor.shape),
            "element_strides": list(tensor.stride()), "producer_device": str(tensor.device)}


def load_witness(directory: Path | None, expected: str) -> tuple[dict | None, dict | None]:
    if directory is None:
        return None, None
    manifest, raw = read_file(directory / "witness.json", keep=True, maximum=8 << 20)
    require(manifest["sha256"] == expected and digest_string(expected), "post-load witness manifest SHA differs")
    document = json.loads(raw)
    return document, manifest


def witnessed_weight(torch, directory: Path, document: dict, parameter: str, shape: tuple[int, ...]):
    row = witness_entry(document, parameter, shape)
    identity, raw = read_file(directory / row["file"], keep=True, maximum=math.prod(shape) * 2)
    require(identity["sha256"] == row["sha256"] and identity["bytes"] == row["bytes"], "post-load witness operand SHA/length differs")
    tensor = torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).clone().reshape(shape).cuda()
    require(bool(torch.isfinite(tensor).all().item()), "witness operand is nonfinite")
    return tensor, {"kind": "existing-post-load-witness", "parameter": parameter, **identity}


def activation(torch, phase: int = 0, rows: int = 1):
    indices = torch.arange(rows * H, device="cuda", dtype=torch.int32)
    return (((indices * 37 + 19 + phase) % 257 - 128).float() / 64).to(torch.bfloat16).reshape(rows, H)


def synthetic_matrix(torch, rows: int, phase: int):
    result = torch.empty((rows, H), device="cuda", dtype=torch.bfloat16)
    columns = torch.arange(H, device="cuda", dtype=torch.int32).reshape(1, H)
    # Full official shape, bounded generation scratch; no checkpoint/model load.
    for start in range(0, rows, 1024):
        index = torch.arange(start, min(start + 1024, rows), device="cuda", dtype=torch.int32).reshape(-1, 1)
        result[start:start + 1024] = (((index * 17 + columns * 31 + phase) % 251 - 125).float() / 128).to(torch.bfloat16)
    return result


def top8_logits(torch, variant: str, rows: int = 1):
    index = torch.arange(rows * E, device="cuda", dtype=torch.int32)
    if variant == "equal":
        return torch.full((rows, E), 0.75, device="cuda", dtype=torch.bfloat16)
    if variant == "near_ties":
        result = torch.full((rows, E), -2.0, device="cuda", dtype=torch.bfloat16)
        positions = torch.tensor([0, 1, 31, 32, 63, 64, 70, 71, 126, 127], device="cuda")
        scores = torch.tensor([1, 1 + 1 / 128, 1, 1 - 1 / 128, 1 + 1 / 128,
                               1, 1 - 1 / 128, 1, 1 + 1 / 128, 1], device="cuda", dtype=torch.bfloat16)
        result[:, positions] = scores
        return result
    return (((index * 19 + 7) % 43 - 21).float() / 8).to(torch.bfloat16).reshape(rows, E)


def greedy_logits(torch, variant: str):
    index = torch.arange(V, device="cuda", dtype=torch.int32)
    result = (-3 - (index % 31).float() / 16).to(torch.bfloat16).reshape(1, V)
    if variant == "first_tie":
        result[0, 0] = result[0, V - 1] = 4.0
    elif variant == "last_max":
        result[0, V - 1] = 4.0
    elif variant == "signed_zero":
        result[0, 17] = 0.0
        result[0, 503] = -0.0
    elif variant == "equal_negative":
        result.fill_(-0.75)
    return result


def loaded_libraries() -> list[dict]:
    """Record actual Linux mappings, not every similarly named DSO on disk."""
    paths = set()
    for line in Path("/proc/self/maps").read_text().splitlines():
        fields = line.split(maxsplit=5)
        if len(fields) != 6 or not fields[5].startswith("/"):
            continue
        name = Path(fields[5]).name
        if any(name.startswith(prefix) for prefix in ("_moe_C", "libtorch_cuda", "libtorch_cpu", "libcublas")):
            require(not fields[5].endswith(" (deleted)"), "a loaded reference library was deleted/replaced")
            paths.add(Path(fields[5]).resolve())
    require(any(path.name.startswith("libtorch_cuda") for path in paths), "actual Torch CUDA library mapping is missing")
    return [read_file(path)[0] for path in sorted(paths)]


def generate(output: Path, plan: list[dict], torch, implementations: dict, environment: dict,
             witness_dir: Path | None, witness_sha: str) -> dict:
    document, witness_identity = load_witness(witness_dir, witness_sha)
    output.mkdir()  # Existing output/reference trees are never accepted.
    (output / "operands").mkdir()
    completed = []
    cache = {}
    writer_identity, _ = read_file(Path(__file__).resolve(), maximum=2 << 20)
    write_json(output / "started.json", {"reference_generation_complete": False, "plan": plan,
                                         "generator": writer_identity, "environment": environment})

    def weight(key: str):
        if key not in cache:
            if key == "gamma":
                if document is not None:
                    value, source = witnessed_weight(torch, witness_dir, document, GAMMA_PARAMETER, (H,))
                else:
                    index = torch.arange(H, device="cuda", dtype=torch.int32)
                    value = (0.75 + (index * 11 % 97).float() / 128).to(torch.bfloat16)
                    source = {"kind": "deterministic-nonzero-synthetic", "formula": "0.75+((i*11)%97)/128"}
            elif key == "router" and document is not None:
                value, source = witnessed_weight(torch, witness_dir, document, ROUTER_PARAMETER, (E, H))
            else:
                rows, phase = (E, 29) if key == "router" else (V, 17 if key == "embedding" else 73)
                value = synthetic_matrix(torch, rows, phase)
                source = {"kind": "deterministic-nonzero-synthetic", "phase": phase,
                          "formula": "(((row*17+column*31+phase)%251)-125)/128 narrowed to BF16"}
            canonical = output / "operands" / f"{key}.bin"
            metadata = {**tensor_artifact(torch, canonical, value), "source": source}
            cache[key] = value, canonical, metadata
        return cache[key]

    try:
        with torch.inference_mode():
            for case in plan:
                directory = output / case["name"]
                fixture, expected = directory / "fixture", directory / "expected"
                fixture.mkdir(parents=True)
                expected.mkdir()
                inputs, outputs = {}, {}
                weight_key = None
                operation, variant = case["operation"], case["variant"]
                capacity, active_tokens = case.get("capacity", 1), case.get("tokens", 1)
                singleton_readout = operation in {"lm_head", "greedy_argmax"}
                rows = 1 if singleton_readout else active_tokens
                provider = ""
                if case["group"] == "norm":
                    x = activation(torch, 3, rows)
                    residual = activation(torch, 47, rows) / 2
                    residual = residual.to(torch.bfloat16)
                    if variant == "half_ulp":
                        index = torch.arange(rows * H, device="cuda", dtype=torch.int32)
                        sign = (1 - 2 * (index % 2)).float()
                        x = (sign / 256).to(torch.bfloat16).reshape(rows, H)
                        residual = (sign * (1 + ((index * 13) % 64).float() / 128)).to(torch.bfloat16).reshape(rows, H)
                    gamma, _, _ = weight("gamma")
                    weight_key = "gamma"
                    inputs["input0.bin"] = x
                    if operation == "initialize_residual_rmsnorm":
                        inputs["state0.bin"] = torch.full_like(x, float("nan"))
                        outputs["output0.bin"] = implementations["rms_norm"](x, gamma, 1e-6)
                        outputs["state0.bin"] = x.clone()
                        provider = "vllm.ir.ops.layernorm.rms_norm.impls[native].impl_fn + specified residual copy"
                    else:
                        # Only the last active row feeds the final readout. Do
                        # not accidentally reference row zero or capacity-1.
                        final = operation == "final_rmsnorm"
                        normalized, summed = implementations["fused_add_rms_norm"](
                            x[-1:] if final else x, residual[-1:] if final else residual, gamma, 1e-6)
                        outputs["output0.bin"] = normalized
                        if operation == "final_rmsnorm":
                            inputs["input1.bin"] = residual
                        else:
                            inputs["state0.bin"] = residual
                            outputs["state0.bin"] = summed
                        provider = "vllm.ir.ops.layernorm.fused_add_rms_norm.impls[native].impl_fn"
                elif operation == "router_softmax_top8":
                    logits = top8_logits(torch, variant, rows)
                    scores = torch.empty((rows, K), device="cuda", dtype=torch.float32)
                    ids = torch.empty((rows, K), device="cuda", dtype=torch.int32)
                    source_rows = torch.empty_like(ids)
                    # Keep BF16 input: an FP32 cast selects a different native
                    # specialization/reduction layout and is not this oracle.
                    implementations["top8"](scores, ids, source_rows, logits, True, None, None)
                    torch.cuda.synchronize()
                    actual_ids = ids.cpu().tolist()
                    require(all(len(set(row)) == K and all(0 <= index < E for index in row) for row in actual_ids),
                            "actual vLLM Top8 produced invalid ordered IDs")
                    inputs["input0.bin"] = logits
                    outputs = {"output0.bin": ids, "output1.bin": scores}
                    provider = "actual vllm._custom_ops.topk_softmax -> _moe_C CUDA; BF16, renormalize=True"
                elif operation == "greedy_argmax":
                    logits = greedy_logits(torch, variant)
                    inputs["input0.bin"] = logits
                    outputs["output0.bin"] = torch.argmax(logits, dim=-1)
                    provider = "actual CUDA torch.argmax(BF16, dim=-1)"
                elif operation == "embedding":
                    value, _, _ = weight("embedding")
                    weight_key = "embedding"
                    if capacity == 1:
                        token_ids = torch.tensor([int(variant)], device="cuda", dtype=torch.int64)
                    else:
                        token_ids = (torch.arange(rows, device="cuda", dtype=torch.int64) * 997) % V
                        if rows > 1:
                            token_ids[-1] = V - 1
                    inputs["input0.bin"] = token_ids
                    outputs["output0.bin"] = torch.nn.functional.embedding(token_ids, value)
                    provider = "actual CUDA torch.nn.functional.embedding(BF16 weight)"
                elif operation in {"router_gate", "lm_head"}:
                    weight_key = "router" if operation == "router_gate" else "head"
                    value, _, _ = weight(weight_key)
                    x = activation(torch, 11, rows)
                    inputs["input0.bin"] = x
                    outputs["output0.bin"] = torch.mm(x, value.t())
                    require(outputs["output0.bin"].dtype == torch.bfloat16, "torch.mm did not return BF16")
                    provider = "actual CUDA torch.mm(BF16 hidden, BF16 row-major weight.t())"
                else:
                    raise ValueError("unimplemented reference operation")
                torch.cuda.synchronize()
                for value in outputs.values():
                    require(bool(torch.isfinite(value).all().item()), "reference output is nonfinite")
                if capacity > 1 and not singleton_readout:
                    # Provider arithmetic is only on the real T rows. Capacity
                    # padding is storage, not a fake prompt, and its expected
                    # bytes come from the probe's unchanged-buffer contract.
                    for name, value in inputs.items():
                        padded = torch.full((capacity, *value.shape[1:]),
                            -1 if value.dtype == torch.int64 else float("nan"), device="cuda", dtype=value.dtype)
                        padded[:rows].copy_(value)
                        inputs[name] = padded
                    for name, value in outputs.items():
                        if operation == "final_rmsnorm":
                            continue
                        if name == "state0.bin":
                            padded = inputs[name].clone()
                        else:
                            padded = torch.empty((capacity, *value.shape[1:]), device="cuda", dtype=value.dtype)
                            padded.view(torch.uint8).fill_(0xcc)
                        padded[:rows].copy_(value)
                        outputs[name] = padded
                input_rows = {name: tensor_artifact(torch, fixture / name, value) for name, value in inputs.items()}
                if weight_key:
                    _, canonical, metadata = weight(weight_key)
                    os.link(canonical, fixture / "weight0.bin")  # Generated immutable output only, never original source files.
                    input_rows["weight0.bin"] = {**metadata, "file": "weight0.bin"}
                expected_rows = {name: tensor_artifact(torch, expected / name, value) for name, value in outputs.items()}
                row = {**case, "schema_version": 1, "reference_provider": provider,
                       "inputs": input_rows, "expected": expected_rows, "epsilon": 1e-6 if case["group"] == "norm" else None,
                       "synthetic_activation_fixture": True, "full_model_executed": False,
                       "native_candidate_executed": False, "numerical_qualification_passed": False}
                write_json(directory / "reference.json", row)
                completed.append(row)
                print(f"generated independent reference: {case['name']}", file=sys.stderr, flush=True)
        torch.cuda.synchronize()
        libraries = loaded_libraries()
        if environment["moe_library"]:
            expected_moe = environment["moe_library"]
            require(any(row["path"] == expected_moe["path"] and row["sha256"] == expected_moe["sha256"]
                        for row in libraries), "actual mapped MoE library differs from the admitted DSO")
        result = {"schema_version": 1, "kind": "qwen3-basic-independent-offline-gpu-reference",
                  "model_revision": MODEL_REVISION, "generator": writer_identity, "environment": environment,
                  "loaded_libraries": libraries, "post_load_witness": witness_identity, "cases": completed,
                  "reference_generation_complete": True, "full_model_executed": False,
                  "native_candidate_executed": False, "numerical_qualification_passed": False,
                  "scope": "deterministic nonzero single-operator fixtures using independent actual reference operators; not a replacement full-model reference"}
        write_json(output / "reference.json", result)
        return result
    except BaseException as error:
        write_json(output / "failure.json", {"reference_generation_complete": False,
                   "completed_cases": [row["name"] for row in completed],
                   "error_type": type(error).__name__, "error": str(error)})
        raise


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="new output directory; never overwritten")
    parser.add_argument("--group", choices=("norm", "top8", "token", "linear", "all"), default="norm")
    parser.add_argument("--moe-dso-sha256", help="Main-admitted _moe_C_stable_libtorch DSO SHA; required for top8/all")
    parser.add_argument("--witness", type=Path, help="existing post-load witness directory for gamma/router")
    parser.add_argument("--witness-sha256", default=WITNESS_SHA256)
    parser.add_argument("--batch-tokens", type=int,
                        help="C=1024 active-prefix fixture, T in [1,1024]; one case per selected ID")
    parser.add_argument("--list-cases", action="store_true", help="CPU-only plan listing; imports neither Torch nor vLLM")
    args = parser.parse_args(argv)
    if args.batch_tokens is not None and not 1 <= args.batch_tokens <= BATCH_CAPACITY:
        parser.error("--batch-tokens must be in [1,1024]")
    if not args.list_cases:
        if args.output is None:
            parser.error("--output is required")
        if args.group in {"top8", "all"} and not digest_string(args.moe_dso_sha256):
            parser.error("top8/all requires --moe-dso-sha256 from the admitted reference installation")
        if args.witness and not digest_string(args.witness_sha256):
            parser.error("--witness-sha256 must be lowercase SHA-256")
        if args.output.exists() or args.output.is_symlink():
            parser.error("output already exists; reference trees are immutable")
    return args


def main(argv=None) -> int:
    args = arguments(argv)
    plan = case_plan(args.group, batch_tokens=args.batch_tokens)
    if args.list_cases:
        print(json.dumps(plan, indent=2))
        return 0
    torch, implementations, environment = reference_environment(plan, args.moe_dso_sha256)
    result = generate(args.output, plan, torch, implementations, environment, args.witness, args.witness_sha256)
    print(json.dumps({"reference_generation_complete": True, "output": str(args.output),
                      "case_count": len(result["cases"]), "numerical_qualification_passed": False}))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"Qwen basic reference generation failed: {error}", file=sys.stderr)
        raise SystemExit(1)
