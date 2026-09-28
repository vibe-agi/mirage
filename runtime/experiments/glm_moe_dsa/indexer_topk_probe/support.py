"""Private, source-bound I/O for the one original persistent-TopK observation."""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import stat
import struct
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT / "src"))
from mirage import errors, io_reader

sys.path.insert(0, str(ROOT / "runtime/backends/deepgemm_aot/tools"))
import aot_freeze_support as aot

MEASUREMENT_SHA256 = "68d82b4136345397d9ddb103cfcd076d9d8f4c6932e79a951067c2fd3b7ddb8f"
DSO_SHA256 = "cd14cceedf7799afff915fcfe52afb051b5d6c7e9040bd936bc8ad23bb5d4ae0"
DSO_BYTES = 76336536
SHARED_PINS = {
    "src/mirage/io_reader.py": "aed58d6107ef2cc52c7bf9cdab41567f36b472268ee543f3b5bcd8c8d5461749",
    "src/mirage/errors.py": "2520de54bceb890a4e419c2c82bbbab1b7d0d74db76d35e35ddd8b3c07c4f2d3",
    "runtime/backends/deepgemm_aot/tools/aot_freeze_support.py":
        "e15f2f924e1b40e8637a56932b1a93cf28ea33c81276b26c5ca59b226700e380",
}
VECTOR_BYTES = {"valid_logits": 4, "lengths": 4, "topk": 8192}
PROFILE_FIELDS = (
    "torch_version", "vllm_version", "torch_cuda_version", "compute_capability", "device_index",
    "float32_matmul_precision", "cuda_matmul_allow_tf32",
    "cuda_matmul_allow_bf16_reduced_precision_reduction", "VLLM_FLOAT32_MATMUL_PRECISION",
)


class CaptureError(RuntimeError):
    """No accepted observation can be published from these inputs."""


def require(condition, message):
    if not condition:
        raise CaptureError(message)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def read_regular(path, maximum):
    """Bound the shared nonblocking FD reader and close its pathname identity."""
    path = Path(path).expanduser().absolute()
    require(type(maximum) is int and maximum >= 0, "invalid input byte ceiling")
    require(not any(part.is_symlink() for part in (path, *path.parents)),
            f"symlink input is forbidden: {path}")
    try:
        reader = io_reader.BufferedPreadReader(path)
        try:
            require(reader.identity.size <= maximum, f"input exceeds byte ceiling: {path}")
            raw = reader.read_exact(0, reader.identity.size, str(path)) if reader.identity.size else b""
            reader.verify_unchanged()
            current = path.lstat()
            require(stat.S_ISREG(current.st_mode) and
                    io_reader.LocalFileIdentity.from_stat(current) == reader.identity and
                    not any(part.is_symlink() for part in (path, *path.parents)),
                    f"input path changed during read: {path}")
            return raw
        finally:
            reader.close()
    except (OSError, errors.MirageError) as error:
        raise CaptureError(f"regular input read failed: {path}: {error}") from error


def json_value(raw):
    def pairs(items):
        value = {}
        for key, item in items:
            require(key not in value, f"duplicate JSON field: {key}")
            value[key] = item
        return value

    def nonfinite(value):
        raise CaptureError(f"nonfinite JSON number: {value}")

    try:
        result = json.loads(raw, object_pairs_hook=pairs, parse_constant=nonfinite)
        json.dumps(result, allow_nan=False)
        return result
    except (ValueError, UnicodeError) as error:
        raise CaptureError(f"invalid observation JSON: {error}") from error


def same(actual, expected, label):
    require(aot.canonical_json(actual) == aot.canonical_json(expected), label + " differs")


def verify_shared_sources():
    modules = (io_reader, errors, aot)
    for (relative, expected), module in zip(SHARED_PINS.items(), modules):
        path = ROOT / relative
        same(str(Path(module.__file__).resolve()), str(path), "loaded shared helper path")
        same(digest(read_regular(path, 4 * 1024 * 1024)), expected,
             "pinned shared helper " + relative)


def load_reference(measurement, vectors_dir):
    verify_shared_sources()
    encoded = read_regular(measurement, 8 * 1024 * 1024)
    same(digest(encoded), MEASUREMENT_SHA256, "original measurement SHA-256")
    receipt = json_value(encoded)
    for field, expected in {"measurement_completed": True, "worker_execution_completed": True,
                            "position": 0, "token_id": 42, "layer_id": 0,
                            "nonshortcut_topk_qualified": False}.items():
        same(receipt[field], expected, "original measurement " + field)
    call = receipt["observation"]["calls"]["topk"]
    same([call["topk"], call["max_seq_len"], call["stream"]], [2048, 128, 0],
         "original TopK invocation")
    tensor = call["arguments"]["logits"]
    same([tensor["shape"], tensor["element_strides"], tensor["storage_bytes"]],
         [[1, 128], [256, 1], 1024], "original logits view/backing")
    vectors = {}
    for role, size in VECTOR_BYTES.items():
        row = receipt["observation"]["captures"][role]["artifact"]
        same([row["role"], row["file"], row["bytes"]], [role, role + ".bin", size],
             "original raw artifact " + role)
        raw = read_regular(Path(vectors_dir) / row["file"], size)
        same([len(raw), digest(raw)], [size, row["sha256"]], "original raw bytes " + role)
        vectors[role] = raw
    same(vectors["lengths"].hex(), "01000000", "original position-0 length")
    return {"measurement_sha256": digest(encoded), "receipt": receipt, "vectors": vectors,
            "logits": {"shape": [1, 128], "element_strides": [256, 1],
                       "backing_bytes": 1024, "defined_bytes": 4, "padding_observed": False}}


def integer(value, label, *, positive=False, maximum=(1 << 64) - 1):
    require(type(value) is int and (1 if positive else 0) <= value <= maximum,
            "invalid integer: " + label)
    return value


def pointer(value, label):
    require(type(value) is str and re.fullmatch(r"(?:0|[1-9a-f][0-9a-f]{0,15})", value) is not None,
            "invalid private address: " + label)
    return int(value, 16)


def normalize_trace(raw, bindings):
    """Validate an external trace, retaining observations without ASLR identity."""
    require(isinstance(bindings, dict) and set(bindings) == {"schema_version", "stream", "buffers"},
            "private binding fields differ")
    same(bindings["schema_version"], 1, "private binding schema")
    same(pointer(bindings["stream"], "stream"), 0, "original default stream")
    sizes = {"logits_backing": 1024, "selected": 8192, "lengths": 4, "topk_workspace": 1048576}
    same(sorted(bindings["buffers"]), sorted(sizes), "private buffer roles")
    addresses = {}
    for role, size in sizes.items():
        row = bindings["buffers"][role]
        require(isinstance(row, dict) and set(row) == {"address", "bytes"}, "private buffer fields differ")
        same(row["bytes"], size, "private buffer extent " + role)
        begin = pointer(row["address"], role)
        require(begin > 0 and begin <= (1 << 64) - 1 - size, "invalid private range " + role)
        for previous, other in addresses.items():
            require(not (begin < other + sizes[previous] and other < begin + size),
                    "private buffer roles alias")
        addresses[role] = begin
    rows = [json_value(line) for line in raw.splitlines()]
    require(len(rows) == 4 and all(isinstance(row, dict) for row in rows),
            "trace must contain one bounded original call")
    same(rows[0], {"event": "begin", "schema_version": 1}, "trace start")
    same(rows[-1], {"event": "end", "launches": 1, "memsets": 1, "errors": 0}, "trace completion")
    clear, launch = rows[1:3]
    require(set(clear) == {"event", "api", "destination", "stream", "value", "bytes", "status"},
            "memset trace fields differ")
    require(set(launch) == {"event", "api", "name", "grid", "block", "shared_bytes", "stream",
                            "status", "attributes", "parameters"}, "launch trace fields differ")
    same([clear["event"], launch["event"], launch["api"]],
         ["memset", "launch", "__cudaLaunchKernel"], "original API order")
    require(clear["api"] in ("cudaMemsetAsync", "cudaMemsetAsync_ptsz"), "unexpected memset API")
    same([clear["status"], launch["status"], clear["value"]], [0, 0, 0], "original CUDA return/zero")
    same([clear["stream"], launch["stream"]], [bindings["stream"]] * 2, "same original stream handle")
    name = launch["name"]
    require(type(name) is str and len(name) <= 2048 and "persistent_topk_kernel" in name and
            re.fullmatch(r"[A-Za-z0-9_.$]+", name) is not None, "unexpected original kernel entry")
    for field in ("grid", "block"):
        require(type(launch[field]) is list and len(launch[field]) == 3, "invalid CUDA geometry")
        for value in launch[field]:
            integer(value, field, positive=True, maximum=(1 << 31) - 1)
        same(launch[field][1:], [1, 1], "original one-dimensional " + field)
    attributes = launch["attributes"]
    require(isinstance(attributes, dict) and set(attributes) == {
        "binary_version", "ptx_version", "registers", "static_shared_bytes",
        "max_threads_per_block", "max_dynamic_shared_bytes"}, "compiled attribute fields differ")
    for key, value in attributes.items():
        integer(value, key, maximum=(1 << 31) - 1)
    integer(attributes["binary_version"], "binary version", positive=True)
    shared = integer(launch["shared_bytes"], "dynamic shared bytes")
    require(math.prod(launch["block"]) <= attributes["max_threads_per_block"] and
            shared <= attributes["max_dynamic_shared_bytes"], "launch exceeds compiled function attributes")
    require(type(launch["parameters"]) is list and len(launch["parameters"]) == 1,
            "original TopK must expose its one by-value parameter")
    parameter = launch["parameters"][0]
    require(isinstance(parameter, dict) and set(parameter) == {"index", "offset", "size", "hex"},
            "compiled parameter fields differ")
    same([parameter["index"], parameter["size"]], [0, 56], "actual by-value struct size")
    integer(parameter["offset"], "compiled parameter offset", maximum=4096)
    require(type(parameter["hex"]) is str and re.fullmatch(r"[0-9a-f]{112}", parameter["hex"]) is not None,
            "captured by-value bytes differ")
    # Layout comes from the pinned C++ type; every value is decoded from the
    # intercepted bytes, and pointer fields must match the worker's live tensors.
    values = struct.unpack("<QQQQIIIIII", bytes.fromhex(parameter["hex"]))
    fields = {}
    for key, role, observed in zip(("input", "output", "lengths", "row_states"), sizes, values[:4]):
        same(observed, addresses[role], "actual pointer role " + key)
        fields[key] = {"role": role, "offset": 0}
    fields.update(zip(("num_rows", "stride", "top_k", "chunk_size", "ctas_per_group", "max_seq_len"), values[4:]))
    for key, expected in {"num_rows": 1, "stride": 256, "top_k": 2048, "max_seq_len": 128}.items():
        same(fields[key], expected, "observed reference scalar " + key)
    ctas = integer(fields["ctas_per_group"], "CTAs per group", positive=True)
    integer(fields["chunk_size"], "chunk size", positive=True)
    require(launch["grid"][0] % ctas == 0, "observed group geometry differs")
    groups = launch["grid"][0] // ctas
    require(1 <= groups <= fields["num_rows"], "observed row-group capacity differs")
    zeroed = integer(clear["bytes"], "observed memset extent", positive=True, maximum=sizes["topk_workspace"])
    # A consistency check on observed bytes, not a fabricated memset event.
    same(zeroed, groups * 3088, "original RadixRowState memset footprint")
    same(pointer(clear["destination"], "memset"), addresses["topk_workspace"], "row-state destination")
    return {
        "entry": name, "launch_api": launch["api"], "grid": launch["grid"], "block": launch["block"],
        "shared_bytes": shared, "attributes": attributes,
        "compiled_parameters": [{"index": parameter["index"], "offset": parameter["offset"],
                                 "size": parameter["size"], "by_value": True}],
        "parameter_arity_basis": "pinned one-struct entry; no out-of-range CUDA query",
        "field_layout_basis": "pinned LP64 C++ layout; intercepted bytes checked against live tensor roles",
        "fields": fields,
        "stream": {"role": "reference_default_stream", "handle_is_zero": True},
        "row_state_memset": {"api": clear["api"], "destination": {"role": "topk_workspace", "offset": 0},
                             "bytes": zeroed, "value": 0, "same_stream_handle": True},
        "raw_trace_sha256": digest(raw), "opaque_pointer_identity_used": False,
    }


def source_fingerprints():
    verify_shared_sources()
    paths = {name: HERE / name for name in ("capture.py", "worker.py", "support.py", "trace.cpp")}
    paths.update({name: ROOT / name for name in SHARED_PINS})
    return {name: digest(read_regular(path, 4 * 1024 * 1024)) for name, path in paths.items()}


def write_new(path, raw):
    """Create this invocation's private artifact, never overwrite an old one."""
    path = Path(path)
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)
    try:
        view = memoryview(raw)
        while view:
            count = os.write(descriptor, view)
            require(count > 0, "short artifact write")
            view = view[count:]
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def write_json(path, value):
    write_new(path, aot.canonical_json(value) + b"\n")


def artifact(path, maximum=128 * 1024 * 1024):
    raw = read_regular(path, maximum)
    return {"bytes": len(raw), "sha256": digest(raw)}


def require_cuda_elf(raw):
    require(len(raw) >= 64 and raw[:7] == b"\x7fELF\x02\x01\x01" and
            struct.unpack_from("<HH", raw, 16) == (2, 190),
            "captured image is not an original ELF64 NVIDIA CUDA executable")
