"""S3.2 Usage-Aware Per-Expert Mixed-Precision EXL3 Streaming Repacker & Verifier (`miraged.exl3_repack`).

Stitches a complete, valid Ergo EXL3 checkpoint with per-expert bitwidths (e.g., Top-20% Hot 4bpw,
Mid-30% Warm 3bpw, Bottom-50% Cold 2bpw) from bitwidth-matched EXL3 source directories without
ever loading full model weights into RAM (bounded streaming buffer + filtered compact index,
safe under `miraged.service`'s `MemoryMax=300M`).

Matches `dgpp-serve`'s `ErgoConfig::from_checkpoint_dir` (`expert_bits.json`),
`src/models/ergo/binding.cpp`, `src/loaders/safetensors.hpp`, and `src/loaders/exl3_build.hpp`
verbatim:
  - `expert_bits.json` emits EITHER `per_expert_bits` (symmetric) OR `up_bits` + `down_bits`
    (asymmetric) — NEVER both (enforced by `ErgoConfig::apply_expert_bits`).
  - Routed expert tensors: `layers.{l}.feed_forward.{up_proj,down_proj}.{e}.{trellis,suh,svh,mul1}`
  - `trellis`: `I16 [K/16, N/16, 16*bits]`, `suh`: `F16 [K]`, `svh`: `F16 [N]`,
    `mul1`: `I32 []` with exact marker value `-2082680531` (`0x83DCD12D`).
"""
from __future__ import annotations

import collections
import datetime
import hashlib
import json
import os
import re
import shutil
import stat
import struct
import uuid
from typing import Any

VALID_EXL3_BITS = frozenset({2, 3, 4, 5, 6, 8})
EXL3_TILE = 16
EXL3_MUL1_MARKER = -2082680531  # 0x83DCD12D signed int32 required by dgpp-serve exl3_build.hpp
MAX_SAFETENSORS_HDR_BYTES = 32 * 1024 * 1024
DEFAULT_SHARD_MAX_BYTES = 4 * 1024 * 1024 * 1024  # 4 GiB per output shard
STREAM_CHUNK_BYTES = 4 * 1024 * 1024              # 4 MiB constant RAM streaming copy
MAX_OPEN_SRC_FDS = 16

_DTYPE_BYTES: dict[str, int] = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "U16": 2,
    "I16": 2,
    "F16": 2,
    "BF16": 2,
    "U32": 4,
    "I32": 4,
    "F32": 4,
    "U64": 8,
    "I64": 8,
    "F64": 8,
}

_ROUTED_EXPERT_RE = re.compile(
    r"^layers\.(\d+)\.feed_forward\.(up_proj|down_proj)\.(\d+)\.(trellis|suh|svh|mul1)$"
)
_COPY_META_FILES = (
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "generation_config.json",
    "chat_template.jinja",
    "LICENSE",
    "LICENSE.md",
)


class Exl3RepackError(ValueError):
    """Raised when mixed-precision EXL3 repacking or verification fails."""


def parse_routed_expert_tensor(name: str) -> tuple[int, str, int, str] | None:
    """Return `(layer, proj, expert, suffix)` if `name` is an Ergo routed expert EXL3 tensor."""
    m = _ROUTED_EXPERT_RE.match(name or "")
    if not m:
        return None
    return int(m.group(1)), m.group(2), int(m.group(3)), m.group(4)


def _hf_hub_blobs_dir(root_real: str) -> str | None:
    """If `root_real` is a HuggingFace Hub `.../snapshots/<rev>` dir, return its sibling `blobs/` realpath."""
    parent = os.path.dirname(root_real)
    if os.path.basename(parent) != "snapshots":
        return None
    cand = os.path.realpath(os.path.join(os.path.dirname(parent), "blobs"))
    return cand if os.path.isdir(cand) else None


def _ensure_contained_regular_file(
    root_real: str,
    path: str,
    label: str,
    *,
    allow_hf_blobs: bool = False,
) -> str:
    """Reject symlinks (except optional HF Hub sibling blobs), non-regular files, and paths escaping `root_real`."""
    abs_path = os.path.abspath(path)
    if not (abs_path == root_real or abs_path.startswith(root_real + os.sep)):
        raise Exl3RepackError(f"{label} escapes directory '{root_real}': {path}")
    if os.path.islink(abs_path):
        if not allow_hf_blobs:
            raise Exl3RepackError(f"symlink refused for {label}: {path}")
        blobs_dir = _hf_hub_blobs_dir(root_real)
        real = os.path.realpath(abs_path)
        if blobs_dir is None or not (real == blobs_dir or real.startswith(blobs_dir + os.sep)):
            raise Exl3RepackError(f"symlink refused for {label}: {path}")
    else:
        real = os.path.realpath(abs_path)
        if not (real == root_real or real.startswith(root_real + os.sep)):
            raise Exl3RepackError(f"{label} escapes directory '{root_real}': {path}")
    try:
        st = os.lstat(real)
    except OSError as exc:
        raise Exl3RepackError(f"missing {label}: {path}") from exc
    if not stat.S_ISREG(st.st_mode):
        raise Exl3RepackError(f"{label} is not a regular file: {path}")
    return real


def _sha256_file_stream(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            blk = fh.read(STREAM_CHUNK_BYTES)
            if not blk:
                break
            h.update(blk)
    return h.hexdigest()


def _atomic_write_bytes(path: str, data: bytes) -> str:
    tmp = f"{path}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}"
    try:
        with open(tmp, "wb") as fh:
            fh.write(data)
        os.replace(tmp, path)
    except Exception:
        try:
            if os.path.exists(tmp):
                os.unlink(tmp)
        except OSError:
            pass
        raise
    return hashlib.sha256(data).hexdigest()


def _read_safetensors_header(path: str) -> tuple[int, int, dict[str, Any]]:
    """Return `(data_base_offset, file_size, header_dict)` with strict bounds & error wrapping."""
    try:
        with open(path, "rb") as fh:
            fsize = os.fstat(fh.fileno()).st_size
            if fsize < 10:
                raise Exl3RepackError(f"safetensors file too small: {path}")
            raw_len = fh.read(8)
            if len(raw_len) != 8:
                raise Exl3RepackError(f"truncated safetensors header length in {path}")
            hdr_len = struct.unpack("<Q", raw_len)[0]
            if hdr_len == 0 or hdr_len > MAX_SAFETENSORS_HDR_BYTES or 8 + hdr_len > fsize:
                raise Exl3RepackError(f"invalid safetensors header length {hdr_len} in {path}")
            hdr = json.loads(fh.read(hdr_len).decode("utf-8"))
    except Exl3RepackError:
        raise
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        raise Exl3RepackError(f"failed to read safetensors header in {path}: {exc}") from exc
    if not isinstance(hdr, dict):
        raise Exl3RepackError(f"safetensors header must be object in {path}")
    return 8 + hdr_len, fsize, hdr


def _parse_int_strict(val: Any, label: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise Exl3RepackError(f"{label} must be an integer, got {val!r}")
    return val


def _validate_tensor_meta(tname: str, meta: Any, data_region: int, sf: str) -> tuple[str, tuple[int, ...], int, int]:
    if not isinstance(meta, dict):
        raise Exl3RepackError(f"malformed tensor entry '{tname}' in {sf}")
    dtype = str(meta.get("dtype") or "")
    width = _DTYPE_BYTES.get(dtype)
    if width is None:
        raise Exl3RepackError(f"unsupported dtype '{dtype}' for '{tname}' in {sf}")
    raw_shape = meta.get("shape")
    if not isinstance(raw_shape, list):
        raise Exl3RepackError(f"invalid shape for '{tname}' in {sf}")
    shape: list[int] = []
    elems = 1
    for dim in raw_shape:
        di = _parse_int_strict(dim, f"shape dim of {tname}")
        if di < 0:
            raise Exl3RepackError(f"negative shape dim {di} for '{tname}' in {sf}")
        shape.append(di)
        elems *= di
    offsets = meta.get("data_offsets")
    if not isinstance(offsets, list) or len(offsets) != 2:
        raise Exl3RepackError(f"invalid data_offsets for '{tname}' in {sf}")
    s0 = _parse_int_strict(offsets[0], f"data_offsets[0] of {tname}")
    s1 = _parse_int_strict(offsets[1], f"data_offsets[1] of {tname}")
    if s0 < 0 or s1 < s0 or s1 > data_region:
        raise Exl3RepackError(f"out-of-bounds offsets [{s0}, {s1}] for '{tname}' in {sf}")
    nbytes = s1 - s0
    if elems * width != nbytes:
        raise Exl3RepackError(
            f"byte size mismatch for '{tname}' in {sf}: shape={shape} dtype={dtype} expects {elems * width} B, got {nbytes} B"
        )
    return dtype, tuple(shape), s0, nbytes


def index_safetensors_dir(
    ckpt_dir: str,
    *,
    filter_fn: Any | None = None,
    allow_hf_blobs: bool = False,
) -> tuple[list[str], dict[str, tuple[int, str, tuple[int, ...], int, int]]]:
    """Index tensors in a single-file or sharded `.safetensors` directory using compact tuples.

    Returns `(shard_files, {tensor_name: (file_idx, dtype, shape_tuple, abs_offset, nbytes)})`.
    Strict symlink/containment checks and `prod(shape) * dtype_size == nbytes` are enforced.
    """
    real_dir = os.path.realpath(ckpt_dir)
    if not os.path.isdir(real_dir):
        raise Exl3RepackError(f"checkpoint directory not found: {ckpt_dir}")

    shard_files: list[str] = []
    idx_path = os.path.join(real_dir, "model.safetensors.index.json")
    single_path = os.path.join(real_dir, "model.safetensors")
    if os.path.exists(idx_path):
        idx_real = _ensure_contained_regular_file(
            real_dir, idx_path, "model.safetensors.index.json", allow_hf_blobs=allow_hf_blobs
        )
        try:
            with open(idx_real, "r", encoding="utf-8") as fh:
                idx = json.load(fh)
        except (OSError, UnicodeDecodeError, ValueError) as exc:
            raise Exl3RepackError(f"invalid index JSON {idx_real}: {exc}") from exc
        wmap = idx.get("weight_map") if isinstance(idx, dict) else None
        if not isinstance(wmap, dict) or not wmap:
            raise Exl3RepackError(f"invalid weight_map in {idx_real}")
        seen: set[str] = set()
        for rel in sorted(set(str(v) for v in wmap.values())):
            fp = _ensure_contained_regular_file(
                real_dir, os.path.join(real_dir, rel), f"shard '{rel}'", allow_hf_blobs=allow_hf_blobs
            )
            if fp not in seen:
                seen.add(fp)
                shard_files.append(fp)
    elif os.path.exists(single_path):
        shard_files.append(
            _ensure_contained_regular_file(real_dir, single_path, "model.safetensors", allow_hf_blobs=allow_hf_blobs)
        )
    else:
        for fn in sorted(os.listdir(real_dir)):
            if fn.endswith(".safetensors"):
                shard_files.append(
                    _ensure_contained_regular_file(real_dir, os.path.join(real_dir, fn), fn, allow_hf_blobs=allow_hf_blobs)
                )
    if not shard_files:
        raise Exl3RepackError(f"no .safetensors shards found in {ckpt_dir}")

    tensor_index: dict[str, tuple[int, str, tuple[int, ...], int, int]] = {}
    for file_idx, sf in enumerate(shard_files):
        base_off, fsize, hdr = _read_safetensors_header(sf)
        data_region = fsize - base_off
        for tname, meta in hdr.items():
            if tname == "__metadata__":
                continue
            if tname in tensor_index:
                raise Exl3RepackError(f"duplicate tensor '{tname}' across shards in {ckpt_dir}")
            dtype, shape, s0, nbytes = _validate_tensor_meta(tname, meta, data_region, sf)
            if filter_fn is not None and not filter_fn(tname):
                continue
            tensor_index[tname] = (file_idx, dtype, shape, base_off + s0, nbytes)
    return shard_files, tensor_index


def normalize_expert_bits_table(
    per_expert_bits: Any,
    *,
    num_hidden_layers: int,
    num_dense_blocks: int,
    num_experts: int,
) -> dict[int, list[int]]:
    """Validate and map `[num_moe_layers][E]` or `[num_hidden_layers][E]` -> `{layer_idx: [bits...]}`."""
    num_moe = num_hidden_layers - num_dense_blocks
    if num_moe <= 0 or num_experts <= 0 or num_dense_blocks < 0:
        raise Exl3RepackError("invalid Ergo layer/expert counts")
    if not isinstance(per_expert_bits, list):
        raise Exl3RepackError("per_expert_bits must be a 2D list")
    if len(per_expert_bits) == num_moe:
        offset = num_dense_blocks
    elif len(per_expert_bits) == num_hidden_layers:
        offset = 0
    else:
        raise Exl3RepackError(
            f"per_expert_bits row count {len(per_expert_bits)} != num_moe_layers ({num_moe}) or num_hidden_layers ({num_hidden_layers})"
        )
    out: dict[int, list[int]] = {}
    for row_idx, row in enumerate(per_expert_bits):
        layer = row_idx + offset if offset else row_idx
        if layer < num_dense_blocks:
            continue
        if not isinstance(row, list) or len(row) != num_experts:
            raise Exl3RepackError(f"layer {layer} bitwidth row length != {num_experts}")
        clean: list[int] = []
        for e, b in enumerate(row):
            bi = _parse_int_strict(b, f"bitwidth at layer {layer} expert {e}")
            if bi not in VALID_EXL3_BITS:
                raise Exl3RepackError(f"unsupported EXL3 bitwidth {bi} at layer {layer} expert {e}")
            clean.append(bi)
        out[layer] = clean
    return out


def build_expert_bits_sidecar(
    *,
    up_bits_by_layer: dict[int, list[int]],
    down_bits_by_layer: dict[int, list[int]] | None = None,
    num_hidden_layers: int,
    num_dense_blocks: int,
    num_experts: int,
    model_family: str = "ergo",
) -> dict[str, Any]:
    """Build canonical `expert_bits.json` matching `dgpp-serve` `ErgoConfig::apply_expert_bits`.

    Strictly emits EITHER `per_expert_bits` (symmetric) OR `up_bits` + `down_bits` (asymmetric) — NEVER both.
    """
    down_map = down_bits_by_layer if down_bits_by_layer is not None else up_bits_by_layer
    up_rows: list[list[int]] = []
    down_rows: list[list[int]] = []
    for layer_idx in range(num_dense_blocks, num_hidden_layers):
        if layer_idx not in up_bits_by_layer or layer_idx not in down_map:
            raise Exl3RepackError(f"missing MoE layer {layer_idx} in bitwidth plan")
        ur = [_parse_int_strict(x, f"up_bits[{layer_idx}]") for x in up_bits_by_layer[layer_idx]]
        dr = [_parse_int_strict(x, f"down_bits[{layer_idx}]") for x in down_map[layer_idx]]
        if len(ur) != num_experts or len(dr) != num_experts:
            raise Exl3RepackError(f"layer {layer_idx} width count mismatch")
        up_rows.append(ur)
        down_rows.append(dr)
    is_symmetric = up_rows == down_rows
    hist: dict[str, int] = {}
    up_hist: dict[str, int] = {}
    down_hist: dict[str, int] = {}
    for ur, dr in zip(up_rows, down_rows):
        for b in ur:
            k = str(b)
            up_hist[k] = up_hist.get(k, 0) + 1
            hist[k] = hist.get(k, 0) + 1
        for b in dr:
            k = str(b)
            down_hist[k] = down_hist.get(k, 0) + 1
            if not is_symmetric:
                hist[k] = hist.get(k, 0) + 1
    doc: dict[str, Any] = {
        "version": 1,
        "model_family": model_family,
        "num_hidden_layers": int(num_hidden_layers),
        "num_dense_blocks": int(num_dense_blocks),
        "num_moe_layers": len(up_rows),
        "num_experts": int(num_experts),
        "bitwidth_histogram": hist,
        "histogram_unit": "expert" if is_symmetric else "matrix",
    }
    if is_symmetric:
        doc["per_expert_bits"] = up_rows
    else:
        doc["up_bits"] = up_rows
        doc["down_bits"] = down_rows
        doc["up_bitwidth_histogram"] = up_hist
        doc["down_bitwidth_histogram"] = down_hist
    return doc


def _read_i32_scalar(sf_path: str, abs_offset: int) -> int:
    with open(sf_path, "rb") as fh:
        fh.seek(abs_offset)
        raw = fh.read(4)
        if len(raw) != 4:
            raise Exl3RepackError(f"short read on mul1 marker in {sf_path}")
        return struct.unpack("<i", raw)[0]


def _validate_routed_expert_quad(
    *,
    layer: int,
    proj: str,
    expert: int,
    want_bits: int,
    hidden_size: int,
    moe_inter: int,
    shard_files: list[str],
    t_index: dict[str, tuple[int, str, tuple[int, ...], int, int]],
    check_mul1_value: bool = True,
) -> None:
    k_dim, n_dim = (hidden_size, moe_inter) if proj == "up_proj" else (moe_inter, hidden_size)
    base = f"layers.{layer}.feed_forward.{proj}.{expert}"
    expectations: tuple[tuple[str, str, tuple[int, ...]], ...] = (
        (base + ".trellis", "I16", (k_dim // EXL3_TILE, n_dim // EXL3_TILE, EXL3_TILE * want_bits)),
        (base + ".suh", "F16", (k_dim,)),
        (base + ".svh", "F16", (n_dim,)),
        (base + ".mul1", "I32", ()),
    )
    for tname, exp_dt, exp_shape in expectations:
        ent = t_index.get(tname)
        if ent is None:
            raise Exl3RepackError(f"missing routed expert tensor '{tname}'")
        fidx, dtype, shape, abs_off, _ = ent
        if dtype != exp_dt or shape != exp_shape:
            raise Exl3RepackError(
                f"routed expert tensor '{tname}' mismatch: expected {exp_dt} {list(exp_shape)}, got {dtype} {list(shape)}"
            )
        if check_mul1_value and tname.endswith(".mul1"):
            mv = _read_i32_scalar(shard_files[fidx], abs_off)
            if mv != EXL3_MUL1_MARKER:
                raise Exl3RepackError(f"invalid EXL3 mul1 marker on '{tname}': {mv} != {EXL3_MUL1_MARKER}")


def _write_safetensors_shard(
    out_path: str,
    entries: list[tuple[str, str, str, tuple[int, ...], int, int]],
) -> tuple[str, int]:
    """Stream tensors into a single output shard using a bounded 16-fd LRU cache and O(4 MiB) RAM.

    Each entry is `(tensor_name, src_file_path, dtype, shape_tuple, abs_offset, nbytes)`.
    """
    hdr: dict[str, Any] = {"__metadata__": {"format": "pt", "repacked_by": "miraged.exl3_repack"}}
    cur = 0
    for tname, _, dtype, shape, _, nbytes in entries:
        hdr[tname] = {"dtype": dtype, "shape": list(shape), "data_offsets": [cur, cur + nbytes]}
        cur += nbytes
    hdr_bytes = json.dumps(hdr, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    pad = (8 - (len(hdr_bytes) % 8)) % 8
    if pad:
        hdr_bytes += b" " * pad

    tmp_path = f"{out_path}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}"
    sha = hashlib.sha256()
    total_written = 0
    fd_lru: collections.OrderedDict[str, Any] = collections.OrderedDict()
    try:
        with open(tmp_path, "wb") as dst:
            len_prefix = struct.pack("<Q", len(hdr_bytes))
            dst.write(len_prefix)
            sha.update(len_prefix)
            dst.write(hdr_bytes)
            sha.update(hdr_bytes)
            total_written += 8 + len(hdr_bytes)

            for _, sf, _, _, abs_off, nbytes in entries:
                src_fh = fd_lru.get(sf)
                if src_fh is None:
                    if len(fd_lru) >= MAX_OPEN_SRC_FDS:
                        _, old_fh = fd_lru.popitem(last=False)
                        old_fh.close()
                    src_fh = open(sf, "rb")
                    fd_lru[sf] = src_fh
                else:
                    fd_lru.move_to_end(sf)
                src_fh.seek(abs_off)
                rem = nbytes
                while rem > 0:
                    chunk = src_fh.read(min(STREAM_CHUNK_BYTES, rem))
                    if not chunk:
                        raise Exl3RepackError(f"unexpected EOF while streaming from {sf}")
                    dst.write(chunk)
                    sha.update(chunk)
                    rem -= len(chunk)
                    total_written += len(chunk)
        os.replace(tmp_path, out_path)
    except Exception:
        try:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)
        except OSError:
            pass
        raise
    finally:
        for fh in fd_lru.values():
            try:
                fh.close()
            except OSError:
                pass
    return sha.hexdigest(), total_written


def repack_ergo_mixed_exl3(
    *,
    reference_dir: str,
    source_dirs_by_bits: dict[int, str],
    per_expert_bits: list[list[int]],
    out_dir: str,
    down_per_expert_bits: list[list[int]] | None = None,
    shard_max_bytes: int = DEFAULT_SHARD_MAX_BYTES,
) -> dict[str, Any]:
    """Build a verified mixed-precision Ergo EXL3 checkpoint directory from bitwidth-matched source packs."""
    ref_real = os.path.realpath(reference_dir)
    out_real = os.path.realpath(out_dir)
    if out_real == ref_real:
        raise Exl3RepackError("out_dir must differ from reference_dir")
    for b, sdir in source_dirs_by_bits.items():
        if os.path.realpath(sdir) == out_real:
            raise Exl3RepackError(f"out_dir must differ from source_dirs_by_bits[{b}]")

    cfg_path = _ensure_contained_regular_file(
        ref_real, os.path.join(ref_real, "config.json"), "config.json", allow_hf_blobs=True
    )
    try:
        with open(cfg_path, "r", encoding="utf-8") as fh:
            cfg = json.load(fh)
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        raise Exl3RepackError(f"invalid config.json: {exc}") from exc
    if not isinstance(cfg, dict):
        raise Exl3RepackError("config.json must be a JSON object")

    num_layers = _parse_int_strict(cfg.get("num_hidden_layers", 64), "num_hidden_layers")
    raw_dense = cfg.get("num_dense_blocks")
    num_dense = 1 if raw_dense is None else _parse_int_strict(raw_dense, "num_dense_blocks")
    num_experts = _parse_int_strict(cfg.get("num_experts", 256), "num_experts")
    hidden_size = _parse_int_strict(cfg.get("hidden_size", 8192), "hidden_size")
    moe_inter = _parse_int_strict(cfg.get("moe_intermediate_size", 4096), "moe_intermediate_size")
    if hidden_size <= 0 or moe_inter <= 0 or (hidden_size % EXL3_TILE) != 0 or (moe_inter % EXL3_TILE) != 0:
        raise Exl3RepackError(f"invalid EXL3 hidden/moe dimensions: hidden={hidden_size}, moe_inter={moe_inter}")

    up_map = normalize_expert_bits_table(
        per_expert_bits, num_hidden_layers=num_layers, num_dense_blocks=num_dense, num_experts=num_experts
    )
    down_map = (
        normalize_expert_bits_table(
            down_per_expert_bits, num_hidden_layers=num_layers, num_dense_blocks=num_dense, num_experts=num_experts
        )
        if down_per_expert_bits is not None
        else up_map
    )

    needed_bits = {b for row in up_map.values() for b in row} | {b for row in down_map.values() for b in row}
    for b in sorted(needed_bits):
        if b not in source_dirs_by_bits:
            raise Exl3RepackError(f"bitwidth {b} requested by plan but missing from source_dirs_by_bits")

    # Memory-bounded filtered indexing (safe under MemoryMax=300M even on 129K-tensor 1.1T checkpoints):
    # - `ref_index` keeps ONLY non-routed resident tensors (+ routed byte total for savings accounting).
    # - Each `src_indices[b]` keeps ONLY routed expert tensors actually assigned bitwidth `b`!
    ref_routed_bytes = 0

    def _want_in_ref(tname: str) -> bool:
        return parse_routed_expert_tensor(tname) is None

    # First index reference non-routed tensors + count reference total bytes cleanly
    ref_files, ref_full = index_safetensors_dir(ref_real, allow_hf_blobs=True)
    ref_total_bytes = sum(ent[4] for ent in ref_full.values())
    non_routed: dict[str, tuple[str, str, tuple[int, ...], int, int]] = {}
    for tname, (fidx, dt, sh, off, nb) in ref_full.items():
        if _want_in_ref(tname):
            non_routed[tname] = (ref_files[fidx], dt, sh, off, nb)
        else:
            ref_routed_bytes += nb
    del ref_full

    src_shards: dict[int, list[str]] = {}
    src_indices: dict[int, dict[str, tuple[int, str, tuple[int, ...], int, int]]] = {}
    for b in sorted(needed_bits):
        want_b = b

        def _want_for_b(tname: str, target_b: int = want_b) -> bool:
            p = parse_routed_expert_tensor(tname)
            if p is None:
                return False
            layer, proj, expert, _ = p
            if layer < num_dense or layer not in up_map or not (0 <= expert < num_experts):
                return False
            assigned = up_map[layer][expert] if proj == "up_proj" else down_map[layer][expert]
            return assigned == target_b

        s_files, s_idx = index_safetensors_dir(source_dirs_by_bits[b], filter_fn=_want_for_b, allow_hf_blobs=True)
        src_shards[b] = s_files
        src_indices[b] = s_idx

    # Validate EVERY expected routed expert quad (all 63 x 256 x 2 x 4 tensors!) BEFORE writing anything!
    resolved: list[tuple[str, str, str, tuple[int, ...], int, int]] = []
    new_total_bytes = 0
    for tname in sorted(non_routed.keys()):
        sf, dt, sh, off, nb = non_routed[tname]
        resolved.append((tname, sf, dt, sh, off, nb))
        new_total_bytes += nb
    del non_routed

    for layer_idx in range(num_dense, num_layers):
        for e in range(num_experts):
            for proj in ("up_proj", "down_proj"):
                want_b = up_map[layer_idx][e] if proj == "up_proj" else down_map[layer_idx][e]
                _validate_routed_expert_quad(
                    layer=layer_idx,
                    proj=proj,
                    expert=e,
                    want_bits=want_b,
                    hidden_size=hidden_size,
                    moe_inter=moe_inter,
                    shard_files=src_shards[want_b],
                    t_index=src_indices[want_b],
                    check_mul1_value=True,
                )
                base = f"layers.{layer_idx}.feed_forward.{proj}.{e}"
                for suffix in ("trellis", "suh", "svh", "mul1"):
                    tname = f"{base}.{suffix}"
                    fidx, dt, sh, off, nb = src_indices[want_b][tname]
                    resolved.append((tname, src_shards[want_b][fidx], dt, sh, off, nb))
                    new_total_bytes += nb
    resolved.sort(key=lambda x: x[0])

    # Partition resolved tensors into bounded output shards
    cap = max(1024, int(shard_max_bytes))
    shards: list[list[tuple[str, str, str, tuple[int, ...], int, int]]] = []
    cur_shard: list[tuple[str, str, str, tuple[int, ...], int, int]] = []
    cur_bytes = 0
    for item in resolved:
        nb = item[5]
        if cur_shard and (cur_bytes + nb > cap):
            shards.append(cur_shard)
            cur_shard = []
            cur_bytes = 0
        cur_shard.append(item)
        cur_bytes += nb
    if cur_shard:
        shards.append(cur_shard)

    os.makedirs(out_real, exist_ok=True)
    # Remove any stale shard/index files in out_dir (including non-model-*.safetensors like top.safetensors)
    for existing in os.listdir(out_real):
        if existing == "model.safetensors.index.json" or existing.endswith(".safetensors"):
            ep = os.path.join(out_real, existing)
            if os.path.isfile(ep) and not os.path.islink(ep):
                os.unlink(ep)

    n_shards = len(shards)
    weight_map: dict[str, str] = {}
    sha_lines: list[str] = []
    shard_summaries: list[dict[str, Any]] = []

    for i, entries in enumerate(shards, start=1):
        fname = "model.safetensors" if n_shards == 1 else f"model-{i:05d}-of-{n_shards:05d}.safetensors"
        fpath = os.path.join(out_real, fname)
        digest, fbytes = _write_safetensors_shard(fpath, entries)
        sha_lines.append(f"{digest}  {fname}")
        shard_summaries.append({"file": fname, "sha256": digest, "bytes": fbytes, "tensors": len(entries)})
        for tname, *_ in entries:
            weight_map[tname] = fname

    if n_shards > 1:
        idx_doc = {"metadata": {"total_size": new_total_bytes}, "weight_map": weight_map}
        raw_idx = json.dumps(idx_doc, indent=2, sort_keys=True).encode("utf-8")
        idx_sha = _atomic_write_bytes(os.path.join(out_real, "model.safetensors.index.json"), raw_idx)
        sha_lines.append(f"{idx_sha}  model.safetensors.index.json")

    # Copy non-weight metadata files safely (symlink-checked, atomic, streamed SHA-256)
    for fn in _COPY_META_FILES:
        src_cand = os.path.join(ref_real, fn)
        if os.path.exists(src_cand):
            src_real = _ensure_contained_regular_file(ref_real, src_cand, fn, allow_hf_blobs=True)
            dst_f = os.path.join(out_real, fn)
            tmp_f = f"{dst_f}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}"
            try:
                shutil.copy2(src_real, tmp_f)
                os.replace(tmp_f, dst_f)
            except Exception:
                try:
                    if os.path.exists(tmp_f):
                        os.unlink(tmp_f)
                except OSError:
                    pass
                raise
            sha_lines.append(f"{_sha256_file_stream(dst_f)}  {fn}")

    # Write canonical `expert_bits.json` (strictly mutually exclusive `per_expert_bits` OR `up_bits`+`down_bits`)
    eb_doc = build_expert_bits_sidecar(
        up_bits_by_layer=up_map,
        down_bits_by_layer=down_map,
        num_hidden_layers=num_layers,
        num_dense_blocks=num_dense,
        num_experts=num_experts,
    )
    raw_eb = (json.dumps(eb_doc, indent=2, sort_keys=True) + "\n").encode("utf-8")
    eb_sha = _atomic_write_bytes(os.path.join(out_real, "expert_bits.json"), raw_eb)
    sha_lines.append(f"{eb_sha}  expert_bits.json")

    _atomic_write_bytes(os.path.join(out_real, "SHA256SUMS"), ("\n".join(sha_lines) + "\n").encode("utf-8"))

    saved_bytes = max(0, ref_total_bytes - new_total_bytes)
    manifest = {
        "version": 1,
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "reference_dir": ref_real,
        "source_dirs_by_bits": {str(k): os.path.realpath(v) for k, v in sorted(source_dirs_by_bits.items())},
        "out_dir": out_real,
        "tensors": len(resolved),
        "shards": shard_summaries,
        "bitwidth_histogram": eb_doc["bitwidth_histogram"],
        "reference_tensor_bytes": ref_total_bytes,
        "repacked_tensor_bytes": new_total_bytes,
        "saved_bytes_total": saved_bytes,
        "saved_gib_per_rank_tp4": round((saved_bytes / 4.0) / (1024.0 ** 3), 3),
    }
    _atomic_write_bytes(
        os.path.join(out_real, "repack_manifest.json"),
        (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8"),
    )
    return manifest


def verify_mixed_exl3_pack(pack_dir: str, *, verify_sha256: bool = True) -> dict[str, Any]:
    """Independently verify a mixed-precision Ergo EXL3 pack: schema, all expert quads, mul1 markers & SHA256SUMS."""
    real = os.path.realpath(pack_dir)
    if not os.path.isdir(real):
        raise Exl3RepackError(f"pack_dir not found: {pack_dir}")

    cfg_path = _ensure_contained_regular_file(real, os.path.join(real, "config.json"), "config.json")
    eb_path = _ensure_contained_regular_file(real, os.path.join(real, "expert_bits.json"), "expert_bits.json")
    try:
        with open(cfg_path, "r", encoding="utf-8") as fh:
            cfg = json.load(fh)
        with open(eb_path, "r", encoding="utf-8") as fh:
            eb = json.load(fh)
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        raise Exl3RepackError(f"failed to parse config/expert_bits JSON: {exc}") from exc
    if not isinstance(cfg, dict) or not isinstance(eb, dict):
        raise Exl3RepackError("config.json and expert_bits.json must be JSON objects")

    # Enforce dgpp-serve's exact metadata & mutual-exclusion contract in ErgoConfig::apply_expert_bits
    if "version" in eb:
        ver = _parse_int_strict(eb["version"], "expert_bits.version")
        if ver != 1:
            raise Exl3RepackError(f"unsupported expert_bits.json version {ver} (expected 1)")
    if "model_family" in eb:
        mf = eb["model_family"]
        if not isinstance(mf, str) or mf != "ergo":
            raise Exl3RepackError(f"unsupported expert_bits.json model_family {mf!r} (expected 'ergo')")

    # Match ErgoConfig::apply_expert_bits key-presence check (explicit null also rejected!)
    has_shared = "per_expert_bits" in eb
    has_up = "up_bits" in eb
    has_down = "down_bits" in eb
    if has_shared and (has_up or has_down):
        raise Exl3RepackError("expert_bits.json cannot specify both 'per_expert_bits' and 'up_bits'/'down_bits'")
    if not has_shared and not (has_up and has_down):
        raise Exl3RepackError("expert_bits.json must specify either 'per_expert_bits' or both 'up_bits' and 'down_bits'")

    num_layers = _parse_int_strict(cfg.get("num_hidden_layers", 64), "config.num_hidden_layers")
    raw_dense = cfg.get("num_dense_blocks")
    num_dense = 1 if raw_dense is None else _parse_int_strict(raw_dense, "config.num_dense_blocks")
    num_experts = _parse_int_strict(cfg.get("num_experts", 256), "config.num_experts")
    hidden_size = _parse_int_strict(cfg.get("hidden_size", 8192), "config.hidden_size")
    moe_inter = _parse_int_strict(cfg.get("moe_intermediate_size", 4096), "config.moe_intermediate_size")

    if "num_hidden_layers" in eb:
        if _parse_int_strict(eb["num_hidden_layers"], "expert_bits.num_hidden_layers") != num_layers:
            raise Exl3RepackError("expert_bits.json num_hidden_layers disagrees with config.json")
    if "num_dense_blocks" in eb:
        if _parse_int_strict(eb["num_dense_blocks"], "expert_bits.num_dense_blocks") != num_dense:
            raise Exl3RepackError("expert_bits.json num_dense_blocks disagrees with config.json")
    if "num_moe_layers" in eb:
        if _parse_int_strict(eb["num_moe_layers"], "expert_bits.num_moe_layers") != (num_layers - num_dense):
            raise Exl3RepackError("expert_bits.json num_moe_layers disagrees with config.json")
    if "num_experts" in eb:
        if _parse_int_strict(eb["num_experts"], "expert_bits.num_experts") != num_experts:
            raise Exl3RepackError("expert_bits.json num_experts disagrees with config.json")

    up_map = normalize_expert_bits_table(
        eb["per_expert_bits"] if has_shared else eb["up_bits"],
        num_hidden_layers=num_layers,
        num_dense_blocks=num_dense,
        num_experts=num_experts,
    )
    down_map = (
        up_map
        if has_shared
        else normalize_expert_bits_table(
            eb["down_bits"],
            num_hidden_layers=num_layers,
            num_dense_blocks=num_dense,
            num_experts=num_experts,
        )
    )

    shard_files, idx = index_safetensors_dir(real)
    # 1. Verify EVERY expected routed expert quad exists with exact dtype, shape, bits, and mul1 marker!
    checked_quads = 0
    for layer_idx in range(num_dense, num_layers):
        for e in range(num_experts):
            for proj in ("up_proj", "down_proj"):
                want_b = up_map[layer_idx][e] if proj == "up_proj" else down_map[layer_idx][e]
                _validate_routed_expert_quad(
                    layer=layer_idx,
                    proj=proj,
                    expert=e,
                    want_bits=want_b,
                    hidden_size=hidden_size,
                    moe_inter=moe_inter,
                    shard_files=shard_files,
                    t_index=idx,
                    check_mul1_value=True,
                )
                checked_quads += 1

    # 2. Reject any stray out-of-range routed expert tensors in shards
    for tname in idx.keys():
        parsed = parse_routed_expert_tensor(tname)
        if parsed is None:
            continue
        layer_idx, _, e, _ = parsed
        if layer_idx < num_dense or layer_idx >= num_layers or not (0 <= e < num_experts):
            raise Exl3RepackError(f"out-of-range routed expert tensor '{tname}' in pack")

    # 3. Verify SHA256SUMS covers ALL shards + config.json + expert_bits.json (+ index.json if sharded)
    verified_files = 0
    if verify_sha256:
        sums_path = _ensure_contained_regular_file(real, os.path.join(real, "SHA256SUMS"), "SHA256SUMS")
        required = {os.path.basename(sf) for sf in shard_files} | {"config.json", "expert_bits.json"}
        if os.path.exists(os.path.join(real, "model.safetensors.index.json")):
            required.add("model.safetensors.index.json")
        covered: set[str] = set()
        with open(sums_path, "r", encoding="utf-8") as fh:
            for raw_ln in fh:
                ln = raw_ln.strip()
                if not ln:
                    continue
                parts = ln.split(None, 1)
                if len(parts) != 2:
                    raise Exl3RepackError(f"malformed SHA256SUMS line: {ln}")
                exp_sha, fname = parts[0], parts[1].strip()
                fp = _ensure_contained_regular_file(real, os.path.join(real, fname), fname)
                actual_sha = _sha256_file_stream(fp)
                if actual_sha != exp_sha:
                    raise Exl3RepackError(f"SHA256 mismatch on {fname}: expected {exp_sha}, got {actual_sha}")
                covered.add(fname)
                verified_files += 1
        missing_cov = sorted(required - covered)
        if missing_cov:
            raise Exl3RepackError(f"SHA256SUMS incomplete; missing entries: {missing_cov}")

    return {
        "valid": True,
        "pack_dir": real,
        "total_tensors": len(idx),
        "checked_expert_trellises": checked_quads,
        "verified_sha256_files": verified_files,
        "bitwidth_histogram": eb.get("bitwidth_histogram") or {},
    }
