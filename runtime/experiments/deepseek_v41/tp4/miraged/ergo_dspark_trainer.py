"""Real Ergo DSpark M3 Adapter Codec (`M3DA` v1) & Offline Draft-OPD Trainer (`miraged.ergo_dspark_trainer`).

Pure Python stdlib (zero numpy/torch dependency, safe under `miraged.service`'s `MemoryMax=300M`).
Shares the exact bit-for-bit `M3DA` v1 binary specification with `dgpp-serve`'s
`src/engine/dspark_adapter.hpp` for zero-VRAM, zero-CUDA-graph-recapture, `<0.2 ms` runtime hot-swap.

M3DA v1 binary layout (little-endian, hard cap <= 16 MiB):
  Header (48 bytes):
    [0..3]   magic = b"M3DA"
    [4..7]   version = 1 (uint32)
    [8..15]  vocab_hash (uint64; 0 = wildcard in unit tests)
    [16..19] vocab_size (uint32; e.g. 262144 for Ergo)
    [20..23] markov_rank (uint32; e.g. 256 for Ergo)
    [24..27] hidden_size (uint32; e.g. 8192 for Ergo)
    [28..31] flags (uint32: 1=confidence, 2=norm, 4=w1_rows, 8=w2_rows)
    [32..35] w1_row_count (uint32, 0..8192)
    [36..39] w2_row_count (uint32, 0..8192)
    [40..47] payload_fnv1a64 (uint64 FNV-1a over bytes [48..EOF))
  Payload sections (contiguous, strictly in flag order):
    1. (flags & 1): conf_weight uint16[hidden_size + markov_rank] + conf_bias uint16[1]
    2. (flags & 2): norm_weight uint16[hidden_size]
    3. (flags & 4): w1_row_count * (uint32 token_id + uint16[markov_rank]), sorted unique < vocab_size
    4. (flags & 8): w2_row_count * (uint32 token_id + uint16[markov_rank]), sorted unique < vocab_size
"""
from __future__ import annotations

import array
import collections
import hashlib
import json
import math
import os
import shutil
import signal
import struct
import subprocess
import time
from typing import Any, Callable, Sequence

M3DA_MAGIC = b"M3DA"
M3DA_VERSION = 1
M3DA_HEADER_FMT = "<4sIQIIIIIIQ"
M3DA_HEADER_BYTES = struct.calcsize(M3DA_HEADER_FMT)  # 48 bytes
M3DA_MAX_BYTES = 16 * 1024 * 1024                     # 16 MiB hard wire/disk cap
M3DA_MAX_ROWS = 8192
MAX_SAFETENSORS_HDR_BYTES = 16 * 1024 * 1024          # 16 MiB header OOM guard
MAX_PYTHON_TRAIN_ROWS = 1024                          # Safe under miraged MemoryMax=300M
MAX_PYTHON_BIGRAMS = 100_000                          # Bound bigram table memory
NATIVE_TRAIN_TIMEOUT_S = 1800.0                       # 30-min wall-clock cap on native C++20 trainer

FLAG_CONFIDENCE = 1
FLAG_NORM = 2
FLAG_W1_ROWS = 4
FLAG_W2_ROWS = 8
VALID_FLAGS_MASK = FLAG_CONFIDENCE | FLAG_NORM | FLAG_W1_ROWS | FLAG_W2_ROWS

FNV1A64_OFFSET = 0xCBF29CE484222325
FNV1A64_PRIME = 0x100000001B3
FNV1A64_MASK = 0xFFFFFFFFFFFFFFFF


class M3DAError(ValueError):
    """Raised on invalid or corrupted M3DA v1 binary adapter payloads."""


def fnv1a64(data: bytes | memoryview) -> int:
    h = FNV1A64_OFFSET
    for b in data:
        h ^= b
        h = (h * FNV1A64_PRIME) & FNV1A64_MASK
    return h


def f32_to_bf16(val: float) -> int:
    """IEEE-754 float32 -> bfloat16 uint16 with round-to-nearest-even (safe on Inf & float64 overflow)."""
    f = float(val)
    if math.isnan(f):
        return 0x7FC0
    if math.isinf(f):
        return 0xFF80 if f < 0.0 else 0x7F80
    try:
        bits = struct.unpack("<I", struct.pack("<f", f))[0]
    except OverflowError:
        return 0xFF80 if f < 0.0 else 0x7F80
    lsb = (bits >> 16) & 1
    rounding_bias = 0x7FFF + lsb
    return ((bits + rounding_bias) >> 16) & 0xFFFF


def bf16_to_f32(bits: int) -> float:
    return struct.unpack("<f", struct.pack("<I", (int(bits) & 0xFFFF) << 16))[0]


def floats_to_bf16_bytes(vals: Sequence[float], *, reject_non_finite: bool = False) -> bytes:
    if reject_non_finite:
        for v in vals:
            if not math.isfinite(float(v)):
                raise M3DAError(f"non-finite float weight encountered during M3DA encoding: {v!r}")
    return struct.pack(f"<{len(vals)}H", *(f32_to_bf16(v) for v in vals))


def bf16_bytes_to_floats(raw: bytes | memoryview) -> list[float]:
    if len(raw) % 2 != 0:
        raise M3DAError(f"BF16 byte buffer length {len(raw)} is not even")
    n = len(raw) // 2
    u16s = struct.unpack(f"<{n}H", raw)
    return [struct.unpack("<f", struct.pack("<I", u << 16))[0] for u in u16s]


def bf16_bytes_to_f32_array(raw: bytes | memoryview) -> array.array:
    return array.array("f", bf16_bytes_to_floats(raw))


def _check_bf16_finite(raw: bytes | memoryview, label: str) -> None:
    if len(raw) % 2 != 0:
        raise M3DAError(f"{label} byte length {len(raw)} is not even")
    n = len(raw) // 2
    for u in struct.unpack(f"<{n}H", raw):
        if (u & 0x7F80) == 0x7F80:
            raise M3DAError(f"non-finite BF16 weight ({u:#06x}) in {label}")


def encode_m3da(
    *,
    vocab_hash: int,
    vocab_size: int,
    markov_rank: int,
    hidden_size: int,
    conf_weight_bf16: bytes | None = None,
    conf_bias_bf16: bytes | None = None,
    norm_weight_bf16: bytes | None = None,
    w1_rows: list[tuple[int, bytes]] | None = None,
    w2_rows: list[tuple[int, bytes]] | None = None,
) -> bytes:
    """Serialize validated adapter sections into an exact M3DA v1 byte blob."""
    if vocab_size <= 0 or markov_rank <= 0 or hidden_size <= 0:
        raise M3DAError("vocab_size, markov_rank, and hidden_size must be positive")
    flags = 0
    payload = bytearray()

    if conf_weight_bf16 is not None or conf_bias_bf16 is not None:
        exp_cw = (hidden_size + markov_rank) * 2
        if conf_weight_bf16 is None or len(conf_weight_bf16) != exp_cw:
            raise M3DAError(f"conf_weight_bf16 length must be {exp_cw}")
        if conf_bias_bf16 is None or len(conf_bias_bf16) != 2:
            raise M3DAError("conf_bias_bf16 length must be 2")
        _check_bf16_finite(conf_weight_bf16, "conf_weight_bf16")
        _check_bf16_finite(conf_bias_bf16, "conf_bias_bf16")
        flags |= FLAG_CONFIDENCE
        payload.extend(conf_weight_bf16)
        payload.extend(conf_bias_bf16)

    if norm_weight_bf16 is not None:
        exp_nw = hidden_size * 2
        if len(norm_weight_bf16) != exp_nw:
            raise M3DAError(f"norm_weight_bf16 length must be {exp_nw}")
        _check_bf16_finite(norm_weight_bf16, "norm_weight_bf16")
        flags |= FLAG_NORM
        payload.extend(norm_weight_bf16)

    row_bytes = markov_rank * 2
    w1_count = 0
    if w1_rows:
        if len(w1_rows) > M3DA_MAX_ROWS:
            raise M3DAError(f"w1_rows exceeds cap {M3DA_MAX_ROWS}")
        sorted_w1 = sorted(w1_rows, key=lambda x: x[0])
        prev_tok = -1
        for tok, rb in sorted_w1:
            if not (0 <= tok < vocab_size):
                raise M3DAError(f"w1 token_id {tok} out of range [0, {vocab_size})")
            if tok <= prev_tok:
                raise M3DAError(f"duplicate w1 token_id {tok}")
            if len(rb) != row_bytes:
                raise M3DAError(f"w1 row byte length {len(rb)} != {row_bytes}")
            _check_bf16_finite(rb, f"w1_rows[{tok}]")
            prev_tok = tok
            payload.extend(struct.pack("<I", tok))
            payload.extend(rb)
        flags |= FLAG_W1_ROWS
        w1_count = len(sorted_w1)

    w2_count = 0
    if w2_rows:
        if len(w2_rows) > M3DA_MAX_ROWS:
            raise M3DAError(f"w2_rows exceeds cap {M3DA_MAX_ROWS}")
        sorted_w2 = sorted(w2_rows, key=lambda x: x[0])
        prev_tok = -1
        for tok, rb in sorted_w2:
            if not (0 <= tok < vocab_size):
                raise M3DAError(f"w2 token_id {tok} out of range [0, {vocab_size})")
            if tok <= prev_tok:
                raise M3DAError(f"duplicate w2 token_id {tok}")
            if len(rb) != row_bytes:
                raise M3DAError(f"w2 row byte length {len(rb)} != {row_bytes}")
            _check_bf16_finite(rb, f"w2_rows[{tok}]")
            prev_tok = tok
            payload.extend(struct.pack("<I", tok))
            payload.extend(rb)
        flags |= FLAG_W2_ROWS
        w2_count = len(sorted_w2)

    if M3DA_HEADER_BYTES + len(payload) > M3DA_MAX_BYTES:
        raise M3DAError(f"encoded M3DA exceeds {M3DA_MAX_BYTES} bytes")

    checksum = fnv1a64(payload)
    header = struct.pack(
        M3DA_HEADER_FMT,
        M3DA_MAGIC,
        M3DA_VERSION,
        int(vocab_hash) & FNV1A64_MASK,
        int(vocab_size),
        int(markov_rank),
        int(hidden_size),
        int(flags),
        int(w1_count),
        int(w2_count),
        checksum,
    )
    return header + bytes(payload)


def decode_m3da(raw: bytes) -> dict[str, Any]:
    """Strictly parse and verify an M3DA v1 binary adapter payload."""
    if not isinstance(raw, (bytes, bytearray)) or len(raw) < M3DA_HEADER_BYTES:
        raise M3DAError("M3DA payload too short for 48-byte header")
    if len(raw) > M3DA_MAX_BYTES:
        raise M3DAError(f"M3DA payload exceeds {M3DA_MAX_BYTES} bytes")
    (
        magic,
        version,
        vocab_hash,
        vocab_size,
        markov_rank,
        hidden_size,
        flags,
        w1_count,
        w2_count,
        payload_hash,
    ) = struct.unpack(M3DA_HEADER_FMT, raw[:M3DA_HEADER_BYTES])

    if magic != M3DA_MAGIC:
        raise M3DAError(f"invalid M3DA magic: {magic!r}")
    if version != M3DA_VERSION:
        raise M3DAError(f"unsupported M3DA version: {version}")
    if vocab_size == 0 or markov_rank == 0 or hidden_size == 0:
        raise M3DAError("zero geometry field in M3DA header")
    if flags & ~VALID_FLAGS_MASK:
        raise M3DAError(f"unknown M3DA flags: {flags:#x}")
    if w1_count > M3DA_MAX_ROWS or w2_count > M3DA_MAX_ROWS:
        raise M3DAError("row count exceeds M3DA cap")
    if bool(flags & FLAG_W1_ROWS) != (w1_count > 0):
        raise M3DAError("FLAG_W1_ROWS inconsistent with w1_row_count")
    if bool(flags & FLAG_W2_ROWS) != (w2_count > 0):
        raise M3DAError("FLAG_W2_ROWS inconsistent with w2_row_count")

    payload = memoryview(raw)[M3DA_HEADER_BYTES:]
    if fnv1a64(payload) != payload_hash:
        raise M3DAError("M3DA payload FNV-1a checksum mismatch")

    pos = 0
    conf_w: bytes | None = None
    conf_b: bytes | None = None
    norm_w: bytes | None = None
    w1_rows: list[tuple[int, bytes]] = []
    w2_rows: list[tuple[int, bytes]] = []

    if flags & FLAG_CONFIDENCE:
        cw_len = (hidden_size + markov_rank) * 2
        if pos + cw_len + 2 > len(payload):
            raise M3DAError("truncated confidence_head section")
        conf_w = bytes(payload[pos : pos + cw_len])
        pos += cw_len
        conf_b = bytes(payload[pos : pos + 2])
        pos += 2
        _check_bf16_finite(conf_w, "conf_weight_bf16")
        _check_bf16_finite(conf_b, "conf_bias_bf16")

    if flags & FLAG_NORM:
        nw_len = hidden_size * 2
        if pos + nw_len > len(payload):
            raise M3DAError("truncated norm section")
        norm_w = bytes(payload[pos : pos + nw_len])
        pos += nw_len
        _check_bf16_finite(norm_w, "norm_weight_bf16")

    rec_len = 4 + markov_rank * 2
    for flag_bit, count, dest, label in (
        (FLAG_W1_ROWS, w1_count, w1_rows, "w1"),
        (FLAG_W2_ROWS, w2_count, w2_rows, "w2"),
    ):
        if flags & flag_bit:
            if pos + count * rec_len > len(payload):
                raise M3DAError(f"truncated {label} section")
            prev = -1
            for _ in range(count):
                tok = struct.unpack("<I", payload[pos : pos + 4])[0]
                pos += 4
                if tok >= vocab_size or tok <= prev:
                    raise M3DAError(f"invalid or unsorted {label} token_id {tok}")
                prev = tok
                rb = bytes(payload[pos : pos + markov_rank * 2])
                pos += markov_rank * 2
                _check_bf16_finite(rb, f"{label}_rows[{tok}]")
                dest.append((tok, rb))

    if pos != len(payload):
        raise M3DAError(f"trailing bytes in M3DA payload: {len(payload) - pos}")

    return {
        "version": version,
        "vocab_hash": vocab_hash,
        "vocab_size": vocab_size,
        "markov_rank": markov_rank,
        "hidden_size": hidden_size,
        "flags": flags,
        "has_confidence": bool(flags & FLAG_CONFIDENCE),
        "has_norm": bool(flags & FLAG_NORM),
        "w1_row_count": w1_count,
        "w2_row_count": w2_count,
        "payload_fnv1a64": payload_hash,
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "conf_weight_bf16": conf_w,
        "conf_bias_bf16": conf_b,
        "norm_weight_bf16": norm_w,
        "w1_rows": w1_rows,
        "w2_rows": w2_rows,
    }


def inspect_m3da_file(path: str) -> dict[str, Any]:
    with open(path, "rb") as fh:
        raw = fh.read(M3DA_MAX_BYTES + 1)
    doc = decode_m3da(raw)
    return {
        k: doc[k]
        for k in (
            "version",
            "vocab_hash",
            "vocab_size",
            "markov_rank",
            "hidden_size",
            "flags",
            "has_confidence",
            "has_norm",
            "w1_row_count",
            "w2_row_count",
            "payload_fnv1a64",
            "bytes",
            "sha256",
        )
    }


# ---- Streaming SafeTensors BF16 Reader (Bounded O(K) RAM, Bounds-Validated) ----

def _resolve_safetensors_shard(safetensors_path: str, tensor_name: str) -> str:
    """Resolve a single `.safetensors` file or sharded directory (`model.safetensors.index.json`)."""
    real = os.path.realpath(safetensors_path)
    if os.path.isfile(real):
        return real
    if not os.path.isdir(real):
        raise FileNotFoundError(f"safetensors path not found: {safetensors_path}")
    single = os.path.join(real, "model.safetensors")
    if os.path.isfile(single):
        return single
    index_path = os.path.join(real, "model.safetensors.index.json")
    if os.path.isfile(index_path):
        with open(index_path, "r", encoding="utf-8") as fh:
            idx = json.load(fh)
        wmap = idx.get("weight_map") if isinstance(idx, dict) else None
        if isinstance(wmap, dict) and tensor_name in wmap:
            shard_rel = str(wmap[tensor_name])
            shard_real = os.path.realpath(os.path.join(real, shard_rel))
            if not (shard_real == real or shard_real.startswith(real + os.sep)):
                raise ValueError(f"safetensors shard escapes checkpoint dir: {shard_rel}")
            if not os.path.isfile(shard_real):
                raise FileNotFoundError(f"safetensors shard missing: {shard_real}")
            return shard_real
        raise KeyError(f"tensor not found in safetensors index: {tensor_name}")
    raise FileNotFoundError(f"no model.safetensors or model.safetensors.index.json in {real}")


def read_safetensors_bf16_rows(
    safetensors_path: str,
    tensor_name: str,
    row_indices: list[int],
) -> tuple[list[int], dict[int, list[float]]]:
    """Read ONLY requested BF16 rows from a `.safetensors` file or sharded dir with strict bounds & OOM checks."""
    shard_path = _resolve_safetensors_shard(safetensors_path, tensor_name)
    with open(shard_path, "rb") as fh:
        file_size = os.fstat(fh.fileno()).st_size
        if file_size < 10:
            raise ValueError("safetensors file too small")
        raw_len = fh.read(8)
        if len(raw_len) != 8:
            raise ValueError("truncated safetensors header length")
        hdr_len = struct.unpack("<Q", raw_len)[0]
        if hdr_len == 0 or hdr_len > MAX_SAFETENSORS_HDR_BYTES or 8 + hdr_len > file_size:
            raise ValueError(f"invalid safetensors header length: {hdr_len} (file_size={file_size})")
        hdr_raw = fh.read(hdr_len)
        if len(hdr_raw) != hdr_len:
            raise ValueError("truncated safetensors JSON header")
        hdr = json.loads(hdr_raw.decode("utf-8"))
        if not isinstance(hdr, dict):
            raise ValueError("safetensors header must be a JSON object")
        meta = hdr.get(tensor_name)
        if not isinstance(meta, dict):
            raise KeyError(f"tensor not found in safetensors: {tensor_name}")
        if meta.get("dtype") != "BF16":
            raise ValueError(f"expected BF16 tensor for {tensor_name}, got {meta.get('dtype')}")
        raw_shape = meta.get("shape")
        if not isinstance(raw_shape, list) or len(raw_shape) not in (1, 2):
            raise ValueError(f"unsupported shape for {tensor_name}: {raw_shape!r}")
        shape = [int(x) for x in raw_shape]
        if any(d <= 0 for d in shape):
            raise ValueError(f"non-positive shape dimension for {tensor_name}: {shape}")
        offsets = meta.get("data_offsets")
        if not isinstance(offsets, list) or len(offsets) != 2:
            raise ValueError(f"invalid data_offsets for {tensor_name}")
        start_off, end_off = int(offsets[0]), int(offsets[1])
        data_region = file_size - (8 + hdr_len)
        num_elems = shape[0] if len(shape) == 1 else (shape[0] * shape[1])
        expected_bytes = num_elems * 2
        if start_off < 0 or end_off < start_off or end_off > data_region or (end_off - start_off) != expected_bytes:
            raise ValueError(
                f"invalid data_offsets [{start_off}, {end_off}] for {tensor_name} "
                f"(expected {expected_bytes} B within {data_region} B)"
            )
        base_off = 8 + hdr_len + start_off
        if len(shape) == 1:
            row_bytes = shape[0] * 2
            fh.seek(base_off)
            raw = fh.read(row_bytes)
            if len(raw) != row_bytes:
                raise ValueError(f"short read for {tensor_name}")
            return shape, {0: bf16_bytes_to_floats(raw)}
        rows_total, row_width = shape[0], shape[1]
        row_bytes = row_width * 2
        out: dict[int, list[float]] = {}
        for idx in sorted(set(row_indices)):
            if not (0 <= idx < rows_total):
                continue
            fh.seek(base_off + idx * row_bytes)
            raw = fh.read(row_bytes)
            if len(raw) != row_bytes:
                raise ValueError(f"short read for {tensor_name}[{idx}]")
            out[idx] = bf16_bytes_to_floats(raw)
        return shape, out


# ---- Real Draft-OPD Sparse Markov + Confidence Trainer ----

def _fallback_tokenize(text: str, vocab_size: int) -> list[int]:
    """Deterministic byte-chunk fallback tokenizer (used ONLY in offline synthetic unit tests)."""
    if not text:
        return []
    toks: list[int] = []
    buf = text.encode("utf-8", errors="replace")
    i = 0
    n = len(buf)
    while i < n:
        step = min(4, n - i)
        chunk = buf[i : i + step]
        h = hashlib.blake2b(chunk, digest_size=4).digest()
        tid = int.from_bytes(h, "little") % max(16, vocab_size)
        toks.append(tid)
        i += step
    return toks


def _extract_weighted_bigrams(
    traces: list[dict[str, Any]],
    *,
    vocab_size: int,
    tokenize_fn: Callable[[str], list[int]] | None = None,
    should_stop_fn: Callable[[], bool] | None = None,
) -> tuple[dict[tuple[int, int], float], list[float], bool]:
    """Extract Draft-OPD rejection-weighted `(prev_tok, next_tok) -> weight` pairs and acceptance rates."""
    bigrams: dict[tuple[int, int], float] = collections.defaultdict(float)
    acc_rates: list[float] = []
    for rec in traces:
        if should_stop_fn is not None and should_stop_fn():
            return bigrams, acc_rates, True
        gen = max(1, int(rec.get("generated_tokens", 1)))
        rej = max(0, int(rec.get("rejected_positions", 0)))
        opd_w = 1.0 + 2.0 * min(1.0, rej / float(gen))
        tr = rec.get("trace") if isinstance(rec.get("trace"), dict) else {}
        text = str(tr.get("response_text") or "") or str(tr.get("prompt_preview") or "")
        if not text:
            continue
        ids = tokenize_fn(text) if tokenize_fn is not None else _fallback_tokenize(text, vocab_size)
        clean_ids = [int(t) for t in ids if 0 <= int(t) < vocab_size]
        for a, b in zip(clean_ids, clean_ids[1:]):
            pair = (a, b)
            if pair in bigrams or len(bigrams) < MAX_PYTHON_BIGRAMS:
                bigrams[pair] += opd_w
        vs = int(rec.get("verify_steps") or 0)
        acc = int(rec.get("accepted_tokens") or 0)
        if vs > 0 and acc >= 0:
            tau = max(1.0, min(8.0, acc / float(vs)))
            acc_rates.append(min(0.95, max(0.15, (tau - 1.0) / 7.0)))
    return bigrams, acc_rates, False


def _validate_real_path(
    path: str | None,
    *,
    must_exec: bool = False,
    allow_dir: bool = False,
    allowed_exact: set[str] | None = None,
) -> str | None:
    if not path:
        return None
    s = str(path).strip()
    if not s or s.startswith("-"):
        raise ValueError(f"invalid trainer path: {path!r}")
    real = os.path.realpath(s)
    if allowed_exact is not None and real not in allowed_exact:
        raise PermissionError(f"trainer executable not in allowlist: {real}")
    if allow_dir:
        if not (os.path.isfile(real) or os.path.isdir(real)):
            return None
    elif not os.path.isfile(real):
        return None
    if must_exec and not os.access(real, os.X_OK):
        raise PermissionError(f"trainer executable is not executable: {real}")
    return real


def _maybe_wrap_systemd_scope(cmd: list[str], *, memory_max: str = "4G") -> list[str]:
    """Isolate heavy native C++20 trainer outside miraged.service's MemoryMax=300M cgroup when systemd-run is available."""
    if os.environ.get("MIRAGE_DISABLE_SYSTEMD_RUN") == "1":
        return cmd
    sd_run = shutil.which("systemd-run")
    xdg = os.environ.get("XDG_RUNTIME_DIR", "")
    if not sd_run or not xdg:
        return cmd
    if not (os.path.exists(os.path.join(xdg, "systemd", "private")) or os.path.exists(os.path.join(xdg, "bus"))):
        return cmd
    return [
        sd_run,
        "--user",
        "--scope",
        "--collect",
        "--quiet",
        "-p",
        f"MemoryMax={memory_max}",
        "-p",
        "Nice=15",
        "--",
        *cmd,
    ]


def train_ergo_dspark_m3da(
    *,
    work_dir: str,
    traces: list[dict[str, Any]],
    out_path: str,
    vocab_hash: int = 0,
    vocab_size: int = 262144,
    markov_rank: int = 256,
    hidden_size: int = 8192,
    max_rows: int = 1024,
    total_steps: int = 24,
    resume_step: int = 0,
    lr: float = 0.08,
    l2_anchor: float = 0.02,
    base_safetensors: str | None = None,
    tokenizer_path: str | None = None,
    dgpp_serve_bin: str | None = None,
    allowed_bins: set[str] | None = None,
    tokenize_fn: Callable[[str], list[int]] | None = None,
    should_stop_fn: Callable[[], bool] | None = None,
    progress_fn: Callable[[float, str], None] | None = None,
    log_fn: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Train a real Draft-OPD M3DA v1 adapter (C++20 native accelerator when available, else pure Python)."""
    if not (math.isfinite(float(lr)) and 0.0 < float(lr) <= 10.0):
        raise ValueError(f"lr must be finite in (0, 10.0], got {lr!r}")
    if not (math.isfinite(float(l2_anchor)) and 0.0 <= float(l2_anchor) <= 10.0):
        raise ValueError(f"l2_anchor must be finite in [0, 10.0], got {l2_anchor!r}")
    lr_f = float(lr)
    l2_f = float(l2_anchor)

    os.makedirs(work_dir, exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    native_ckpt_path = os.path.join(work_dir, "m3da_ckpt_native.json")
    ckpt_path = os.path.join(work_dir, "m3da_ckpt_py.json")
    report_path = os.path.join(work_dir, "m3da_report.json")

    def _log(msg: str) -> None:
        if log_fn is not None:
            log_fn(msg)

    valid_bin = _validate_real_path(dgpp_serve_bin, must_exec=True, allowed_exact=allowed_bins)
    valid_sf = _validate_real_path(base_safetensors, allow_dir=True)
    if base_safetensors and not valid_sf:
        raise FileNotFoundError(f"configured base_safetensors path does not exist: {base_safetensors}")
    valid_tok = _validate_real_path(tokenizer_path)

    # Path A: Native C++20 multi-threaded trainer in `dgpp-serve --train-dspark-adapter`
    if valid_bin and valid_sf and valid_tok:
        traces_jsonl = os.path.join(work_dir, "clean_train_traces.jsonl")
        native_log = os.path.join(work_dir, "native_trainer.log")
        acc_rates_native: list[float] = []
        with open(traces_jsonl, "w", encoding="utf-8") as fh:
            for rec in traces:
                row_out = dict(rec)
                tr = rec.get("trace") if isinstance(rec.get("trace"), dict) else {}
                if not row_out.get("text") and not row_out.get("response") and not row_out.get("prompt"):
                    txt = str(tr.get("response_text") or "") or str(tr.get("prompt_preview") or "")
                    if txt:
                        row_out["text"] = txt
                fh.write(json.dumps(row_out, ensure_ascii=False) + "\n")
                vs = int(rec.get("verify_steps") or 0)
                acc = int(rec.get("accepted_tokens") or 0)
                if vs > 0 and acc >= 0:
                    tau = max(1.0, min(8.0, acc / float(vs)))
                    acc_rates_native.append(min(0.95, max(0.15, (tau - 1.0) / 7.0)))
        cmd = [
            valid_bin,
            "--train-dspark-adapter",
            "--base-safetensors", valid_sf,
            "--tokenizer", valid_tok,
            "--traces", traces_jsonl,
            "--output", out_path,
            "--report", report_path,
            "--steps", str(max(1, int(total_steps))),
            "--lr", f"{lr_f:.6g}",
            "--l2", f"{l2_f:.6g}",
            "--max-rows", str(max(16, min(int(max_rows), M3DA_MAX_ROWS))),
            "--threads", "2",
            "--resume", native_ckpt_path,
        ]
        if acc_rates_native:
            mean_acc_native = sum(acc_rates_native) / len(acc_rates_native)
            cmd.extend(["--conf-target-rate", f"{mean_acc_native:.4f}"])
        launch_cmd = _maybe_wrap_systemd_scope(cmd, memory_max="4G")
        _log(f"[Ergo-M3] launching native C++20 trainer ({len(traces)} traces, steps={total_steps})")
        stopped = False
        t0 = time.monotonic()
        last_hb = t0
        # Redirect stdout/stderr to a file so pipes NEVER deadlock at 64 KiB and RSS stays tiny!
        with open(native_log, "wb") as log_fh:
            proc = subprocess.Popen(launch_cmd, stdout=log_fh, stderr=subprocess.STDOUT)
            while proc.poll() is None:
                now_m = time.monotonic()
                if should_stop_fn is not None and should_stop_fn():
                    stopped = True
                    proc.send_signal(signal.SIGTERM)
                    try:
                        proc.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait(timeout=5)
                    break
                if (now_m - t0) > NATIVE_TRAIN_TIMEOUT_S:
                    proc.kill()
                    proc.wait(timeout=5)
                    raise RuntimeError(f"native --train-dspark-adapter timed out after {int(NATIVE_TRAIN_TIMEOUT_S)}s")
                if progress_fn is not None and (now_m - last_hb) >= 5.0:
                    last_hb = now_m
                    progress_fn(45.0, "native_m3_training")
                time.sleep(0.1)
        if stopped:
            r_step = resume_step
            if os.path.exists(native_ckpt_path):
                try:
                    with open(native_ckpt_path, encoding="utf-8") as fh:
                        raw_ck = json.load(fh)
                    if isinstance(raw_ck, dict):
                        r_step = int(raw_ck.get("step", resume_step))
                except (OSError, ValueError, TypeError, AttributeError):
                    pass
            return {"completed": False, "stopped": True, "resume_step": r_step, "ckpt_path": native_ckpt_path}
        if proc.returncode != 0:
            tail = ""
            try:
                with open(native_log, "r", encoding="utf-8", errors="replace") as fh:
                    tail = fh.read()[-400:]
            except OSError:
                pass
            raise RuntimeError(f"native --train-dspark-adapter failed rc={proc.returncode}: {tail}")
        rep: dict[str, Any] = {}
        if os.path.exists(report_path):
            with open(report_path, encoding="utf-8") as fh:
                loaded_rep = json.load(fh)
                if isinstance(loaded_rep, dict):
                    rep = loaded_rep
        if rep.get("interrupted"):
            r_step = int(rep.get("steps_completed", rep.get("final_step", resume_step)))
            return {"completed": False, "stopped": True, "resume_step": r_step, "ckpt_path": native_ckpt_path}
        info = inspect_m3da_file(out_path)
        return {
            "completed": True,
            "stopped": False,
            "trainer_backend": "native_cpp20",
            "m3da_path": out_path,
            "ckpt_path": native_ckpt_path,
            "final_step": int(rep.get("steps_completed", rep.get("final_step", total_steps))),
            "loss_before": float(rep.get("loss_before", 0.0)),
            "loss_after": float(rep.get("loss_after", 0.0)),
            "final_loss": float(rep.get("loss_after", 0.0)),
            "m3da_info": info,
        }

    # Path B: Pure-Python Stdlib L2-Anchored Draft-OPD Sparse Markov + Confidence Optimizer
    # Uses compact `array.array("f")` rows + capped row/bigram budgets so RSS stays well under 300M.
    bigrams, acc_rates, stopped_early = _extract_weighted_bigrams(
        traces, vocab_size=vocab_size, tokenize_fn=tokenize_fn, should_stop_fn=should_stop_fn
    )
    if stopped_early:
        return {"completed": False, "stopped": True, "resume_step": resume_step, "ckpt_path": ckpt_path}

    cap_rows = max(8, min(int(max_rows), MAX_PYTHON_TRAIN_ROWS))
    src_mass: dict[int, float] = collections.defaultdict(float)
    dst_mass: dict[int, float] = collections.defaultdict(float)
    for (a, b), w in bigrams.items():
        src_mass[a] += w
        dst_mass[b] += w

    top_w1 = sorted(src_mass.keys(), key=lambda t: (-src_mass[t], t))[:cap_rows]
    top_w2 = sorted(dst_mass.keys(), key=lambda t: (-dst_mass[t], t))[:cap_rows]
    w1_set = set(top_w1)
    w2_set = set(top_w2)
    active_pairs = [(a, b, w) for (a, b), w in bigrams.items() if a in w1_set and b in w2_set]

    if not top_w1:
        top_w1 = [1, 2]
        top_w2 = [2, 3]
        active_pairs = [(1, 2, 1.0), (2, 3, 1.0)]

    base_w1: dict[int, array.array] = {}
    base_w2: dict[int, array.array] = {}
    base_conf_w: list[float] | None = None
    base_conf_b: float | None = None
    if valid_sf:
        s1, raw_w1 = read_safetensors_bf16_rows(valid_sf, "markov_head.markov_w1.weight", top_w1)
        s2, raw_w2 = read_safetensors_bf16_rows(valid_sf, "markov_head.markov_w2.weight", top_w2)
        if s1 != [vocab_size, markov_rank] or s2 != [vocab_size, markov_rank]:
            raise ValueError(
                f"safetensors Markov geometry mismatch: w1={s1}, w2={s2}, expected [{vocab_size}, {markov_rank}]"
            )
        base_w1 = {t: array.array("f", v) for t, v in raw_w1.items()}
        base_w2 = {t: array.array("f", v) for t, v in raw_w2.items()}
        try:
            _, cw_map = read_safetensors_bf16_rows(valid_sf, "confidence_head.proj.weight", [0])
            _, cb_map = read_safetensors_bf16_rows(valid_sf, "confidence_head.proj.bias", [0])
            if 0 in cw_map and len(cw_map[0]) == hidden_size + markov_rank and 0 in cb_map and len(cb_map[0]) >= 1:
                base_conf_w = cw_map[0]
                base_conf_b = float(cb_map[0][0])
        except (KeyError, ValueError, OSError, IndexError):
            pass

    def _det_row(seed_tag: int, tok: int) -> array.array:
        row = array.array("f", [0.0] * markov_rank)
        for j in range(min(8, markov_rank)):
            idx = (tok * 31 + seed_tag * 17 + j * 13) % markov_rank
            row[idx] = 0.05 if ((tok + j) % 2 == 0) else -0.05
        return row

    for tok in top_w1:
        if tok not in base_w1:
            base_w1[tok] = _det_row(1, tok)
    for tok in top_w2:
        if tok not in base_w2:
            base_w2[tok] = _det_row(2, tok)

    steps = max(1, int(total_steps))
    w1: dict[int, array.array] = {t: array.array("f", v) for t, v in base_w1.items()}
    w2: dict[int, array.array] = {t: array.array("f", v) for t, v in base_w2.items()}
    start_step = 0
    if int(resume_step) > 0 and os.path.exists(ckpt_path):
        try:
            with open(ckpt_path, encoding="utf-8") as fh:
                ck = json.load(fh)
            if (
                isinstance(ck, dict)
                and int(ck.get("vocab_hash", -1)) == int(vocab_hash)
                and int(ck.get("markov_rank", -1)) == int(markov_rank)
            ):
                new_w1: dict[int, array.array] = {}
                new_w2: dict[int, array.array] = {}
                for k, v in (ck.get("w1") or {}).items():
                    ti = int(k)
                    if ti in w1 and isinstance(v, list) and len(v) == markov_rank:
                        vals = [float(x) for x in v]
                        if not all(math.isfinite(x) for x in vals):
                            raise ValueError("non-finite w1 in checkpoint")
                        new_w1[ti] = array.array("f", vals)
                for k, v in (ck.get("w2") or {}).items():
                    ti = int(k)
                    if ti in w2 and isinstance(v, list) and len(v) == markov_rank:
                        vals = [float(x) for x in v]
                        if not all(math.isfinite(x) for x in vals):
                            raise ValueError("non-finite w2 in checkpoint")
                        new_w2[ti] = array.array("f", vals)
                w1.update(new_w1)
                w2.update(new_w2)
                start_step = max(0, min(steps, int(ck.get("step", 0))))
        except (OSError, ValueError, TypeError, AttributeError):
            start_step = 0

    by_src: dict[int, list[tuple[int, float]]] = collections.defaultdict(list)
    for a, b, w in active_pairs:
        by_src[a].append((b, w))
    neg_pool = sorted(top_w2)[: min(64, len(top_w2))]
    total_w = sum(w for _, _, w in active_pairs) or 1.0

    def _eval_and_step(do_update: bool) -> float:
        loss_sum = 0.0
        g1: dict[int, array.array] = {}
        g2: dict[int, array.array] = {}
        for a, targets in by_src.items():
            va = w1[a]
            cands = list({b for b, _ in targets} | set(neg_pool))
            dots = [sum(va[d] * w2[c][d] for d in range(markov_rank)) for c in cands]
            m = max(dots)
            exps = [math.exp(max(-30.0, min(30.0, x - m))) for x in dots]
            z = sum(exps) or 1.0
            probs = [e / z for e in exps]
            c_idx = {c: i for i, c in enumerate(cands)}
            src_tot = sum(w for _, w in targets)
            for b, w in targets:
                p_b = max(1e-9, probs[c_idx[b]])
                loss_sum += -w * math.log(p_b)
            if not do_update:
                continue
            ga = g1.setdefault(a, array.array("f", [0.0] * markov_rank))
            t_map = {b: w for b, w in targets}
            for c, p_c in zip(cands, probs):
                coeff = (src_tot * p_c - t_map.get(c, 0.0)) / total_w
                if abs(coeff) < 1e-12:
                    continue
                vc = w2[c]
                gc = g2.setdefault(c, array.array("f", [0.0] * markov_rank))
                for d in range(markov_rank):
                    ga[d] += coeff * vc[d]
                    gc[d] += coeff * va[d]
        if do_update:
            for a, ga in g1.items():
                va = w1[a]
                ba = base_w1[a]
                for d in range(markov_rank):
                    va[d] -= lr_f * (ga[d] + l2_f * (va[d] - ba[d]))
            for c, gc in g2.items():
                vc = w2[c]
                bc = base_w2[c]
                for d in range(markov_rank):
                    vc[d] -= lr_f * (gc[d] + l2_f * (vc[d] - bc[d]))
        return loss_sum / total_w

    loss_before = _eval_and_step(do_update=False)
    cur_loss = loss_before
    for step in range(start_step + 1, steps + 1):
        if should_stop_fn is not None and should_stop_fn():
            tmp_ckpt = ckpt_path + ".tmp"
            with open(tmp_ckpt, "w", encoding="utf-8") as fh:
                json.dump(
                    {
                        "step": step - 1,
                        "total_steps": steps,
                        "vocab_hash": int(vocab_hash),
                        "markov_rank": int(markov_rank),
                        "loss": round(cur_loss, 6),
                        "w1": {str(k): list(v) for k, v in w1.items()},
                        "w2": {str(k): list(v) for k, v in w2.items()},
                    },
                    fh,
                )
            os.replace(tmp_ckpt, ckpt_path)
            _log(f"[Ergo-M3] checkpoint flushed at step {step - 1}/{steps}")
            return {"completed": False, "stopped": True, "resume_step": step - 1, "ckpt_path": ckpt_path}
        cur_loss = _eval_and_step(do_update=True)
        if progress_fn is not None and (step % max(1, steps // 4) == 0 or step == steps):
            progress_fn(25.0 + 45.0 * (step / float(steps)), f"m3_step_{step}/{steps}")

    loss_after = _eval_and_step(do_update=False)

    conf_w_bytes: bytes | None = None
    conf_b_bytes: bytes | None = None
    if base_conf_w is not None and base_conf_b is not None:
        new_bias = base_conf_b
        if acc_rates:
            mean_acc = sum(acc_rates) / len(acc_rates)
            target_logit = math.log(mean_acc / max(1e-6, 1.0 - mean_acc))
            delta_b = max(-0.35, min(0.35, 0.25 * (target_logit - base_conf_b)))
            new_bias = base_conf_b + delta_b
        conf_w_bytes = floats_to_bf16_bytes(base_conf_w, reject_non_finite=True)
        conf_b_bytes = floats_to_bf16_bytes([new_bias], reject_non_finite=True)

    w1_enc = [(tok, floats_to_bf16_bytes(w1[tok], reject_non_finite=True)) for tok in sorted(w1.keys())]
    w2_enc = [(tok, floats_to_bf16_bytes(w2[tok], reject_non_finite=True)) for tok in sorted(w2.keys())]
    blob = encode_m3da(
        vocab_hash=vocab_hash,
        vocab_size=vocab_size,
        markov_rank=markov_rank,
        hidden_size=hidden_size,
        conf_weight_bf16=conf_w_bytes,
        conf_bias_bf16=conf_b_bytes,
        w1_rows=w1_enc,
        w2_rows=w2_enc,
    )
    tmp_out = out_path + ".tmp"
    with open(tmp_out, "wb") as fh:
        fh.write(blob)
    os.replace(tmp_out, out_path)
    info = inspect_m3da_file(out_path)
    summary = {
        "completed": True,
        "stopped": False,
        "trainer_backend": "pure_python_stdlib",
        "m3da_path": out_path,
        "ckpt_path": ckpt_path,
        "final_step": steps,
        "loss_before": round(loss_before, 6),
        "loss_after": round(loss_after, 6),
        "final_loss": round(loss_after, 6),
        "active_bigrams": len(active_pairs),
        "m3da_info": info,
    }
    tmp_rep = report_path + ".tmp"
    with open(tmp_rep, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, sort_keys=True, indent=2)
    os.replace(tmp_rep, report_path)
    _log(
        f"[Ergo-M3] trained M3DA v1 adapter ({info['bytes']} B, w1={info['w1_row_count']}, "
        f"w2={info['w2_row_count']}, loss {loss_before:.4f} -> {loss_after:.4f}) -> {out_path}"
    )
    return summary
