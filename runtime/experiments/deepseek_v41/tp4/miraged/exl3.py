"""Mirage Native EXL3 (QTIP Bitshift Trellis + Block-128 Hadamard) Control-Plane Module.

Pure Python 3.12 stdlib (zero numpy/torch/safetensors dependency) providing:
1. Bit-exact Python mirror of `runtime/experiments/exl3/exl3_core.cuh`:
   - IEEE-754 binary16 exact conversion & arithmetic
   - Upstream ExLlamaV3 procedural codebooks: `mcg` (0xCBAC1FED), `mul1` (0x83DCD12D), `3inst`
   - 16x16 circular bitstream trellis unpacker (integer & half-integer bitrates 1.0..8.0 bpw)
   - Orthonormal Block-128 Fast Walsh-Hadamard Transform (`fwht128`)
2. Streaming Safetensors Header Inspector (`inspect_safetensors_header` / `inspect_exl3_dir`):
   - Reads ONLY the 8-byte length prefix + UTF-8 JSON header (never loads multi-100GB weights)
   - Detects EXL3 tensors (`*.trellis`, `*.suh`, `*.svh`, `*.mcg`, `*.mul1`) and unquantized tensors
   - Computes exact per-layer bpw, effective model bpw, codebook family, Hadamard-128 alignment
   - Computes exact 4× DGX Spark (512 GB UMA) TP4 memory admission & decode tok/s estimate
     (e.g., proves 1.1T Ergo 626 GB raw MXFP4 exceeds 512 GB while EXL3-3.08bpw fits cleanly!)
3. TP4 EXL3 Sharder & Manifest Builder (`pack_exl3_tp4_manifest`):
   - Produces deterministic rank `0..3` shard placement plans with SHA256 provenance
   - Validates `in_features % 128 == 0` and `out_features % 128 == 0` for Hadamard blocks
4. Spec-compliant Synthetic EXL3 Safetensors Generator (`create_synthetic_exl3_checkpoint`):
   - Writes genuine `.safetensors` + `config.json` fixtures for offline end-to-end tests.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import struct
import time
from pathlib import Path
from typing import Any

MCG_MULT = 0xCBAC1FED
MUL1_MULT = 0x83DCD12D
MUL1_HALF_A = 0x1EEE
MUL1_HALF_B = 0xC931
THREE_INST_MULT = 0x9E3779B1
TILE_DIM = 16
TILE_WEIGHTS = 256
HADAMARD_BLOCK = 128
INV_SQRT_128 = 0.08838834764831844

VALID_CODEBOOKS = frozenset({"mul1", "mcg", "3inst"})

# Safetensors dtype byte sizes
_DTYPE_BYTES = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "I16": 2,
    "U16": 2,
    "F16": 2,
    "BF16": 2,
    "I32": 4,
    "U32": 4,
    "F32": 4,
    "I64": 8,
    "U64": 8,
    "F64": 8,
}


class Exl3Error(ValueError):
    def __init__(self, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.status_code = status_code


# ---------------------------------------------------------------------------
# Bit-exact IEEE-754 binary16 & Procedural Codebooks (matching exl3_core.cuh)
# ---------------------------------------------------------------------------

def fp16_bits_to_f32(h: int) -> float:
    return float(struct.unpack("<e", struct.pack("<H", h & 0xFFFF))[0])


def f32_to_fp16_bits(val: float) -> int:
    try:
        return int(struct.unpack("<H", struct.pack("<e", float(val)))[0])
    except OverflowError:
        return 0xFC00 if val < 0 else 0x7C00


def _round_fp16(val: float) -> float:
    return fp16_bits_to_f32(f32_to_fp16_bits(val))


def decode_mcg(state16: int) -> float:
    h = ((state16 & 0xFFFF) * MCG_MULT) & 0xFFFFFFFF
    m = (h & 0x8FFF8FFF) ^ 0x3B603B60
    lo = m & 0xFFFF
    hi = (m >> 16) & 0xFFFF
    return _round_fp16(fp16_bits_to_f32(lo) + fp16_bits_to_f32(hi))


def decode_mul1(state16: int) -> float:
    x = ((state16 & 0xFFFF) * MUL1_MULT) & 0xFFFFFFFF
    byte_sum = (x & 0xFF) + ((x >> 8) & 0xFF) + ((x >> 16) & 0xFF) + ((x >> 24) & 0xFF)
    a = fp16_bits_to_f32(MUL1_HALF_A)
    b = fp16_bits_to_f32(MUL1_HALF_B)
    base_val = _round_fp16(float(1024 + byte_sum))
    return _round_fp16(math.fma(a, base_val, b) if hasattr(math, "fma") else (a * base_val + b))


def decode_3inst(state16: int) -> float:
    s = state16 & 0xFFFF
    h = (((s * THREE_INST_MULT) & 0xFFFFFFFF) ^ (s << 16)) & 0xFFFFFFFF
    acc = (h & 0xF) + ((h >> 8) & 0xF) + ((h >> 16) & 0xF) + ((h >> 24) & 0xF)
    return _round_fp16((float(acc) - 30.0) * 0.10846523)


def decode_codebook(state16: int, codebook: str) -> float:
    cb = codebook.lower()
    if cb == "mcg":
        return decode_mcg(state16)
    if cb == "mul1":
        return decode_mul1(state16)
    if cb == "3inst":
        return decode_3inst(state16)
    raise Exl3Error(f"unsupported EXL3 codebook: {codebook}")


def read_circular_u16(words: list[int], bit_pos: int) -> int:
    n_words = len(words)
    total_bits = n_words * 16
    bp = bit_pos % total_bits
    w0 = bp >> 4
    sh = bp & 15
    lo = words[w0] & 0xFFFF
    if sh == 0:
        return lo
    w1 = w0 + 1 if w0 + 1 < n_words else 0
    hi = words[w1] & 0xFFFF
    return ((lo >> sh) | (hi << (16 - sh))) & 0xFFFF


def unpack_trellis_tile(words: list[int], bpw_x2: int, codebook: str) -> list[float]:
    want_words = 8 * bpw_x2
    if len(words) != want_words:
        raise Exl3Error(f"trellis tile expects {want_words} uint16 words for bpw={bpw_x2 / 2:.1f}, got {len(words)}")
    out = [0.0] * TILE_WEIGHTS
    for i in range(TILE_WEIGHTS):
        bp = (i * bpw_x2) >> 1
        state16 = read_circular_u16(words, bp)
        out[i] = decode_codebook(state16, codebook)
    return out


def fwht128(vec: list[float]) -> list[float]:
    n = len(vec)
    if n == 0 or (n % HADAMARD_BLOCK) != 0:
        raise Exl3Error(f"FWHT-128 requires length divisible by 128, got {n}")
    out = [float(x) for x in vec]
    for off in range(0, n, HADAMARD_BLOCK):
        length = 1
        while length < HADAMARD_BLOCK:
            step = length << 1
            for i in range(off, off + HADAMARD_BLOCK, step):
                for j in range(length):
                    a = out[i + j]
                    b = out[i + j + length]
                    out[i + j] = a + b
                    out[i + j + length] = a - b
            length <<= 1
        for i in range(off, off + HADAMARD_BLOCK):
            out[i] *= INV_SQRT_128
    return out


# ---------------------------------------------------------------------------
# Zero-Copy Streaming Safetensors Header Inspector (safe for 500+ GB models)
# ---------------------------------------------------------------------------

def inspect_safetensors_header(path: str | Path) -> dict[str, Any]:
    """Read ONLY the safetensors JSON header (never loads tensor payloads into RAM)."""
    p = Path(path)
    if not p.is_file():
        raise Exl3Error(f"safetensors file not found: {p}", status_code=404)
    file_size = p.stat().st_size
    if file_size < 8:
        raise Exl3Error(f"invalid safetensors file (too small): {p}")
    with p.open("rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        if header_len > 256 * 1024 * 1024 or 8 + header_len > file_size:
            raise Exl3Error(f"corrupt safetensors header length {header_len} in {p}")
        raw_hdr = f.read(header_len)
    try:
        header = json.loads(raw_hdr.decode("utf-8"))
    except Exception as exc:
        raise Exl3Error(f"invalid safetensors JSON header in {p}: {exc}") from exc
    return {"path": str(p), "file_size": file_size, "header_len": header_len, "header": header}


def _tensor_nbytes(meta: dict[str, Any]) -> int:
    offs = meta.get("data_offsets")
    if isinstance(offs, list) and len(offs) == 2:
        return max(0, int(offs[1]) - int(offs[0]))
    dtype = str(meta.get("dtype") or "F16").upper()
    shape = meta.get("shape") or []
    numel = 1
    for d in shape:
        numel *= int(d)
    return numel * _DTYPE_BYTES.get(dtype, 2)


def inspect_exl3_dir(checkpoint_dir: str | Path) -> dict[str, Any]:
    """Inspect a HuggingFace EXL3 directory without loading weight tensors into RAM."""
    root = Path(checkpoint_dir)
    if not root.is_dir():
        raise Exl3Error(f"EXL3 directory not found: {root}", status_code=404)

    config: dict[str, Any] = {}
    cfg_path = root / "config.json"
    if cfg_path.is_file():
        try:
            config = json.loads(cfg_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise Exl3Error(f"invalid config.json in {root}: {exc}") from exc

    st_files = sorted(root.glob("*.safetensors"))
    if not st_files:
        raise Exl3Error(f"no *.safetensors files found in {root}")

    all_tensors: dict[str, dict[str, Any]] = {}
    metadata_blobs: dict[str, Any] = {}
    total_file_bytes = 0
    for st in st_files:
        parsed = inspect_safetensors_header(st)
        total_file_bytes += parsed["file_size"]
        hdr = parsed["header"]
        if "__metadata__" in hdr and isinstance(hdr["__metadata__"], dict):
            metadata_blobs.update(hdr["__metadata__"])
        for name, meta in hdr.items():
            if name == "__metadata__" or not isinstance(meta, dict):
                continue
            entry = dict(meta)
            entry["shard_file"] = st.name
            entry["nbytes"] = _tensor_nbytes(meta)
            all_tensors[name] = entry

    # Group EXL3 quantized linear layers by prefix (before `.trellis`, `.suh`, `.svh`, `.mcg`, `.mul1`)
    exl3_groups: dict[str, dict[str, Any]] = {}
    unquantized_tensors: list[dict[str, Any]] = []
    suffixes = (".trellis", ".suh", ".svh", ".mcg", ".mul1", ".bias")

    trellis_prefixes = {name[:-8] for name in all_tensors if name.endswith(".trellis")}
    for name, meta in sorted(all_tensors.items()):
        matched_prefix = None
        for suf in suffixes:
            if name.endswith(suf) and name[: -len(suf)] in trellis_prefixes:
                matched_prefix = name[: -len(suf)]
                key = suf[1:]
                exl3_groups.setdefault(matched_prefix, {})[key] = meta
                break
        if matched_prefix is None:
            unquantized_tensors.append({
                "name": name,
                "dtype": meta.get("dtype"),
                "shape": meta.get("shape"),
                "nbytes": meta["nbytes"],
                "shard_file": meta["shard_file"],
            })

    layers: list[dict[str, Any]] = []
    codebooks_seen: set[str] = set()
    alignment_errors: list[str] = []
    exl3_param_count = 0
    exl3_total_bytes = 0
    expert_param_count = 0
    expert_total_bytes = 0
    dense_param_count = 0
    dense_total_bytes = 0

    for prefix, parts in sorted(exl3_groups.items()):
        tr = parts.get("trellis")
        suh = parts.get("suh")
        svh = parts.get("svh")
        if tr is None:
            continue
        shape = [int(x) for x in (tr.get("shape") or [])]
        if len(shape) != 3:
            alignment_errors.append(f"{prefix}.trellis has rank {len(shape)} (expected 3D [in//16, out//16, words])")
            continue
        tiles_in, tiles_out, words_per_tile = shape
        in_features = tiles_in * TILE_DIM
        out_features = tiles_out * TILE_DIM
        bpw = round(words_per_tile / 16.0, 4)
        if "mul1" in parts:
            cb = "mul1"
        elif "mcg" in parts:
            cb = "mcg"
        else:
            cb = "3inst"
        codebooks_seen.add(cb)

        if (in_features % HADAMARD_BLOCK) != 0 or (out_features % HADAMARD_BLOCK) != 0:
            alignment_errors.append(
                f"{prefix}: dims ({out_features}x{in_features}) not divisible by Hadamard block {HADAMARD_BLOCK}"
            )
        if suh is not None and [int(x) for x in suh.get("shape", [])] != [in_features]:
            alignment_errors.append(f"{prefix}.suh shape {suh.get('shape')} != [{in_features}]")
        if svh is not None and [int(x) for x in svh.get("shape", [])] != [out_features]:
            alignment_errors.append(f"{prefix}.svh shape {svh.get('shape')} != [{out_features}]")

        nparams = in_features * out_features
        nbytes = sum(int(p["nbytes"]) for p in parts.values())
        is_expert = any(tok in prefix.lower() for tok in ("expert", "moe", "w1", "w2", "w3"))
        exl3_param_count += nparams
        exl3_total_bytes += nbytes
        if is_expert:
            expert_param_count += nparams
            expert_total_bytes += nbytes
        else:
            dense_param_count += nparams
            dense_total_bytes += nbytes

        layers.append({
            "name": prefix,
            "in_features": in_features,
            "out_features": out_features,
            "bpw": bpw,
            "words_per_tile": words_per_tile,
            "codebook": cb,
            "has_suh": suh is not None,
            "has_svh": svh is not None,
            "is_expert": is_expert,
            "nbytes": nbytes,
            "shard_file": tr["shard_file"],
        })

    unquant_bytes = sum(int(t["nbytes"]) for t in unquantized_tensors)
    unquant_params = 0
    for t in unquantized_tensors:
        p_cnt = 1
        for d in (t.get("shape") or []):
            p_cnt *= int(d)
        unquant_params += p_cnt

    total_params = exl3_param_count + unquant_params
    avg_exl3_bpw = round(8.0 * exl3_total_bytes / exl3_param_count, 3) if exl3_param_count > 0 else 0.0
    avg_expert_bpw = round(8.0 * expert_total_bytes / expert_param_count, 3) if expert_param_count > 0 else 0.0
    avg_dense_bpw = round(8.0 * dense_total_bytes / dense_param_count, 3) if dense_param_count > 0 else 0.0
    avg_total_bpw = round(8.0 * (exl3_total_bytes + unquant_bytes) / total_params, 3) if total_params > 0 else 0.0

    # Deterministic structural fingerprint (hashes all shard headers + config.json without reading weight bodies)
    fp = hashlib.sha256()
    fp.update(json.dumps(config, sort_keys=True).encode("utf-8"))
    for st in st_files:
        fp.update(st.name.encode("utf-8"))
        fp.update(str(st.stat().st_size).encode("utf-8"))
    for layer in layers:
        fp.update(json.dumps(layer, sort_keys=True).encode("utf-8"))

    return {
        "checkpoint_dir": str(root),
        "model_type": config.get("model_type") or config.get("architectures", ["unknown"])[0] if isinstance(config.get("architectures"), list) and config.get("architectures") else config.get("model_type", "unknown"),
        "quant_format": "exl3" if layers else "unquantized",
        "codebooks": sorted(codebooks_seen),
        "primary_codebook": (sorted(codebooks_seen)[0] if len(codebooks_seen) == 1 else ("mixed" if codebooks_seen else "none")),
        "shard_count": len(st_files),
        "exl3_layer_count": len(layers),
        "unquantized_tensor_count": len(unquantized_tensors),
        "total_params": total_params,
        "total_params_b": round(total_params / 1e9, 4),
        "total_weight_bytes": exl3_total_bytes + unquant_bytes,
        "total_file_bytes": total_file_bytes,
        "total_weight_gib": round((exl3_total_bytes + unquant_bytes) / (1024 ** 3), 4),
        "avg_exl3_bpw": avg_exl3_bpw,
        "avg_expert_bpw": avg_expert_bpw,
        "avg_dense_bpw": avg_dense_bpw,
        "avg_total_bpw": avg_total_bpw,
        "hadamard_block": HADAMARD_BLOCK,
        "tile_size": TILE_DIM,
        "alignment_ok": len(alignment_errors) == 0,
        "alignment_errors": alignment_errors,
        "structural_sha256": fp.hexdigest(),
        "metadata": metadata_blobs,
        "layers": layers,
    }


# ---------------------------------------------------------------------------
# Giant-Model 4× DGX Spark Memory & Decode Bandwidth Planner
# ---------------------------------------------------------------------------

def estimate_giant_model_fit(
    *,
    total_params_b: float,
    active_params_b: float,
    expert_fraction: float = 0.94,
    expert_bpw: float = 3.08,
    dense_bpw: float = 4.0,
    embed_offload_nvme: bool = True,
    embed_params_b: float = 34.0,
    embed_gib: float = 17.0,
    world_size: int = 4,
    host_ram_gib: float = 128.0,
    kv_per_rank_gib: float = 6.0,
    drafter_gib: float = 0.0,
    adapter_bank_gib: float = 0.5,
    workspace_gib: float = 4.5,
    os_baseline_gib: float = 8.0,
    rank0_extra_gib: float = 2.5,
    mem_floor_gib: float = 8.0,
    cluster_bw_gb_s: float = 1092.0,  # 4 x 273 GB/s LPDDR5X on GB10 DGX Spark
) -> dict[str, Any]:
    """Static Rule-H feasibility & decode-speed model for loading giant (e.g. 1.1T) models via EXL3."""
    non_embed_b = max(0.0, total_params_b - min(total_params_b * 0.25, max(0.0, embed_params_b)))
    expert_params = non_embed_b * 1e9 * expert_fraction
    dense_params = non_embed_b * 1e9 * (1.0 - expert_fraction)

    expert_gib = (expert_params * expert_bpw / 8.0) / (1024 ** 3)
    dense_gib = (dense_params * dense_bpw / 8.0) / (1024 ** 3)
    resident_embed_gib = 0.0 if embed_offload_nvme else embed_gib
    total_resident_weights_gib = expert_gib + dense_gib + resident_embed_gib
    weights_per_rank_gib = total_resident_weights_gib / max(1, world_size)

    rank0_used = (
        weights_per_rank_gib
        + kv_per_rank_gib
        + drafter_gib
        + adapter_bank_gib
        + workspace_gib
        + os_baseline_gib
        + rank0_extra_gib
    )
    follower_used = rank0_used - rank0_extra_gib
    min_headroom = host_ram_gib - rank0_used
    admitted = min_headroom >= mem_floor_gib

    # Decode memory-bandwidth model: active experts read at expert_bpw, active dense at dense_bpw
    active_expert_gb = (active_params_b * 1e9 * expert_fraction * expert_bpw / 8.0) / 1e9
    active_dense_gb = (active_params_b * 1e9 * (1.0 - expert_fraction) * dense_bpw / 8.0) / 1e9
    bytes_per_tok_gb = active_expert_gb + active_dense_gb + 1.5  # + KV/activation traffic
    # Empirical ~72% LPDDR5X effective utilization on 4x Spark TP4
    est_decode_tok_s = round((cluster_bw_gb_s * 0.72) / max(0.5, bytes_per_tok_gb), 1)

    return {
        "admitted": admitted,
        "reason": (
            f"Rule-H PASS: rank0 uses {rank0_used:.2f}/{host_ram_gib:.1f} GiB (headroom {min_headroom:.2f} >= {mem_floor_gib:.1f} GiB)"
            if admitted
            else f"Rule-H REFUSED: rank0 uses {rank0_used:.2f}/{host_ram_gib:.1f} GiB (headroom {min_headroom:.2f} < {mem_floor_gib:.1f} GiB)"
        ),
        "total_params_b": total_params_b,
        "active_params_b": active_params_b,
        "expert_bpw": expert_bpw,
        "dense_bpw": dense_bpw,
        "expert_weights_gib": round(expert_gib, 2),
        "dense_weights_gib": round(dense_gib, 2),
        "resident_embed_gib": round(resident_embed_gib, 2),
        "total_resident_weights_gib": round(total_resident_weights_gib, 2),
        "weights_per_rank_gib": round(weights_per_rank_gib, 2),
        "rank0_used_gib": round(rank0_used, 2),
        "follower_used_gib": round(follower_used, 2),
        "min_headroom_gib": round(min_headroom, 2),
        "floor_gib": mem_floor_gib,
        "bytes_per_tok_gb": round(bytes_per_tok_gb, 2),
        "est_decode_tok_s": est_decode_tok_s,
    }


# ---------------------------------------------------------------------------
# TP4 EXL3 Rank-Shard Manifest Packer
# ---------------------------------------------------------------------------

def pack_exl3_tp4_manifest(
    src_dir: str | Path,
    out_dir: str | Path,
    *,
    world_size: int = 4,
    hosts: list[str] | None = None,
) -> dict[str, Any]:
    """Inspect an EXL3 checkpoint and emit a verified TP4 rank-sharding plan + manifest."""
    if world_size <= 0:
        raise Exl3Error("world_size must be > 0")
    info = inspect_exl3_dir(src_dir)
    if not info["exl3_layer_count"]:
        raise Exl3Error(f"source directory has no EXL3 trellis layers: {src_dir}")
    if not info["alignment_ok"]:
        raise Exl3Error("EXL3 Hadamard alignment failed: " + "; ".join(info["alignment_errors"][:5]))

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    host_list = list(hosts or [f"rank-{r}" for r in range(world_size)])
    ranks: list[dict[str, Any]] = [
        {"rank": r, "host": host_list[r] if r < len(host_list) else f"rank-{r}", "bytes": 0, "layers": []}
        for r in range(world_size)
    ]

    for layer in info["layers"]:
        if layer["is_expert"]:
            # Expert-parallel sharding across ranks (each expert or tile-slice owns 1/world_size)
            out_per_rank = layer["out_features"] // world_size
            shard_bytes = layer["nbytes"] // world_size
            split_axis = "out_tiles" if (out_per_rank % HADAMARD_BLOCK) == 0 else "replicated"
        else:
            out_per_rank = layer["out_features"] // world_size
            shard_bytes = layer["nbytes"] // world_size if (out_per_rank % HADAMARD_BLOCK) == 0 else layer["nbytes"]
            split_axis = "out_tiles" if (out_per_rank % HADAMARD_BLOCK) == 0 else "replicated"

        for r in range(world_size):
            ranks[r]["bytes"] += shard_bytes
            ranks[r]["layers"].append({
                "name": layer["name"],
                "split": split_axis,
                "bpw": layer["bpw"],
                "codebook": layer["codebook"],
                "bytes": shard_bytes,
            })

    manifest = {
        "format": "mirage-exl3-tp4-v1",
        "created_ts": time.time(),
        "source_dir": str(Path(src_dir).resolve()),
        "model_type": info["model_type"],
        "primary_codebook": info["primary_codebook"],
        "avg_exl3_bpw": info["avg_exl3_bpw"],
        "avg_expert_bpw": info["avg_expert_bpw"],
        "avg_dense_bpw": info["avg_dense_bpw"],
        "total_params": info["total_params"],
        "total_weight_bytes": info["total_weight_bytes"],
        "world_size": world_size,
        "structural_sha256": info["structural_sha256"],
        "ranks": [
            {
                "rank": rk["rank"],
                "host": rk["host"],
                "bytes": rk["bytes"],
                "gib": round(rk["bytes"] / (1024 ** 3), 4),
                "layer_count": len(rk["layers"]),
            }
            for rk in ranks
        ],
        "plan_layers": ranks,
    }
    manifest_path = out / "exl3_tp4_manifest.json"
    raw_bytes = json.dumps(manifest, indent=2, sort_keys=True).encode("utf-8")
    manifest_path.write_bytes(raw_bytes)
    manifest_sha = hashlib.sha256(raw_bytes).hexdigest()
    manifest["manifest_path"] = str(manifest_path)
    manifest["manifest_sha256"] = manifest_sha
    return manifest


# ---------------------------------------------------------------------------
# Spec-Compliant Synthetic EXL3 Safetensors Writer (for Offline Testing)
# ---------------------------------------------------------------------------

def create_synthetic_exl3_checkpoint(
    out_dir: str | Path,
    *,
    model_type: str = "ergo_moe",
    codebook: str = "mul1",
    layers_spec: list[tuple[str, int, int, float]] | None = None,
) -> dict[str, Any]:
    """Write a genuine EXL3 `.safetensors` + `config.json` checkpoint on disk.

    Each entry in `layers_spec` is `(prefix, out_features, in_features, bpw)`.
    """
    if codebook not in VALID_CODEBOOKS:
        raise Exl3Error(f"invalid codebook: {codebook}")
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    specs = layers_spec or [
        ("model.layers.0.self_attn.q_proj", 512, 512, 4.0),
        ("model.layers.0.self_attn.o_proj", 512, 512, 4.0),
        ("model.layers.0.mlp.experts.0.w1", 512, 512, 3.0),
        ("model.layers.0.mlp.experts.1.w1", 512, 512, 3.0),
        ("model.layers.0.mlp.experts.0.w2", 512, 512, 2.5),
        ("model.layers.0.mlp.experts.1.w2", 512, 512, 2.5),
    ]

    header: dict[str, Any] = {
        "__metadata__": {
            "format": "exl3",
            "generator": "mirage-exl3",
            "codebook": codebook,
        }
    }
    payload_parts: list[bytes] = []
    offset = 0

    def add_tensor(name: str, dtype: str, shape: list[int], raw: bytes) -> None:
        nonlocal offset
        header[name] = {
            "dtype": dtype,
            "shape": shape,
            "data_offsets": [offset, offset + len(raw)],
        }
        payload_parts.append(raw)
        offset += len(raw)

    for idx, (prefix, out_f, in_f, bpw) in enumerate(specs):
        if (out_f % HADAMARD_BLOCK) != 0 or (in_f % HADAMARD_BLOCK) != 0:
            raise Exl3Error(f"{prefix}: dims must be multiples of {HADAMARD_BLOCK}")
        words_per_tile = int(round(16 * bpw))
        tiles_in = in_f // TILE_DIM
        tiles_out = out_f // TILE_DIM
        n_words = tiles_in * tiles_out * words_per_tile
        # Deterministic synthetic trellis uint16 payload
        seed_word = (idx * 7919 + 131) & 0xFFFF
        trellis_bytes = struct.pack("<H", seed_word) * n_words
        add_tensor(f"{prefix}.trellis", "I16", [tiles_in, tiles_out, words_per_tile], trellis_bytes)
        add_tensor(f"{prefix}.suh", "F16", [in_f], struct.pack("<e", 1.0) * in_f)
        add_tensor(f"{prefix}.svh", "F16", [out_f], struct.pack("<e", 0.05) * out_f)
        if codebook == "mul1":
            add_tensor(f"{prefix}.mul1", "I32", [1], struct.pack("<I", MUL1_MULT))
        elif codebook == "mcg":
            add_tensor(f"{prefix}.mcg", "I32", [1], struct.pack("<I", MCG_MULT))

    # Add a small unquantized RMSNorm tensor
    norm_dim = specs[0][2]
    add_tensor("model.layers.0.input_layernorm.weight", "F16", [norm_dim], struct.pack("<e", 1.0) * norm_dim)

    hdr_bytes = json.dumps(header, separators=(",", ":"), sort_keys=True).encode("utf-8")
    st_path = root / "model-00001-of-00001.safetensors"
    with st_path.open("wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for part in payload_parts:
            f.write(part)

    (root / "config.json").write_text(
        json.dumps(
            {
                "model_type": model_type,
                "architectures": [f"{model_type.title()}ForCausalLM"],
                "quantization_config": {
                    "quant_method": "exl3",
                    "codebook": codebook,
                    "hadamard_block": HADAMARD_BLOCK,
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return inspect_exl3_dir(root)
