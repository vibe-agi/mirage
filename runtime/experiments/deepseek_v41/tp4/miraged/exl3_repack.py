"""S3.2 Usage-Aware Per-Expert Mixed-Precision EXL3 Streaming Repacker & Verifier (`miraged.exl3_repack`).

Stitches a complete, valid Ergo EXL3 checkpoint with per-expert bitwidths (e.g., Top-20% Hot 4bpw,
Mid-30% Warm 3bpw, Bottom-50% Cold 2bpw) from bitwidth-matched EXL3 source directories without
ever loading full model weights into RAM (constant O(4 MiB) streaming buffer, pure Python stdlib).

Matches `dgpp-serve`'s `ErgoConfig::from_checkpoint_dir` (`expert_bits.json`) and
`src/models/ergo/binding.cpp` tensor naming verbatim:
  - `layers.{l}.feed_forward.up_proj.{e}.{trellis,suh,svh,mul1}`
  - `layers.{l}.feed_forward.down_proj.{e}.{trellis,suh,svh,mul1}`
  - Every `trellis` tensor has dtype `I16` and `shape[2] == 16 * bits`.
"""
from __future__ import annotations

import datetime
import hashlib
import json
import os
import re
import shutil
import struct
from typing import Any

VALID_EXL3_BITS = frozenset({2, 3, 4, 5, 6, 8})
EXL3_TILE = 16
MAX_SAFETENSORS_HDR_BYTES = 32 * 1024 * 1024
DEFAULT_SHARD_MAX_BYTES = 4 * 1024 * 1024 * 1024  # 4 GiB per output shard
STREAM_CHUNK_BYTES = 4 * 1024 * 1024              # 4 MiB constant RAM streaming copy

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


def _read_safetensors_header(path: str) -> tuple[int, int, dict[str, Any]]:
    """Return `(data_base_offset, file_size, header_dict)` after strict header bounds validation."""
    with open(path, "rb") as fh:
        fsize = os.fstat(fh.fileno()).st_size
        if fsize < 10:
            raise Exl3RepackError(f"safetensors file too small: {path}")
        hdr_len = struct.unpack("<Q", fh.read(8))[0]
        if hdr_len == 0 or hdr_len > MAX_SAFETENSORS_HDR_BYTES or 8 + hdr_len > fsize:
            raise Exl3RepackError(f"invalid safetensors header length {hdr_len} in {path}")
        hdr = json.loads(fh.read(hdr_len).decode("utf-8"))
        if not isinstance(hdr, dict):
            raise Exl3RepackError(f"safetensors header must be object in {path}")
        return 8 + hdr_len, fsize, hdr


def index_safetensors_dir(ckpt_dir: str) -> dict[str, dict[str, Any]]:
    """Index all tensors in a single-file or sharded `.safetensors` directory without loading weights."""
    real_dir = os.path.realpath(ckpt_dir)
    if not os.path.isdir(real_dir):
        raise Exl3RepackError(f"checkpoint directory not found: {ckpt_dir}")

    shard_files: list[str] = []
    idx_path = os.path.join(real_dir, "model.safetensors.index.json")
    single_path = os.path.join(real_dir, "model.safetensors")
    if os.path.isfile(idx_path):
        with open(idx_path, "r", encoding="utf-8") as fh:
            idx = json.load(fh)
        wmap = idx.get("weight_map") if isinstance(idx, dict) else None
        if not isinstance(wmap, dict) or not wmap:
            raise Exl3RepackError(f"invalid weight_map in {idx_path}")
        seen: set[str] = set()
        for rel in sorted(set(str(v) for v in wmap.values())):
            fp = os.path.realpath(os.path.join(real_dir, rel))
            if not (fp == real_dir or fp.startswith(real_dir + os.sep)) or not os.path.isfile(fp):
                raise Exl3RepackError(f"invalid or missing shard '{rel}' in {real_dir}")
            if fp not in seen:
                seen.add(fp)
                shard_files.append(fp)
    elif os.path.isfile(single_path):
        shard_files.append(single_path)
    else:
        for fn in sorted(os.listdir(real_dir)):
            if fn.endswith(".safetensors"):
                fp = os.path.realpath(os.path.join(real_dir, fn))
                if os.path.isfile(fp):
                    shard_files.append(fp)
    if not shard_files:
        raise Exl3RepackError(f"no .safetensors shards found in {ckpt_dir}")

    tensor_index: dict[str, dict[str, Any]] = {}
    for sf in shard_files:
        base_off, fsize, hdr = _read_safetensors_header(sf)
        data_region = fsize - base_off
        for tname, meta in hdr.items():
            if tname == "__metadata__":
                continue
            if not isinstance(meta, dict):
                raise Exl3RepackError(f"malformed tensor entry '{tname}' in {sf}")
            offsets = meta.get("data_offsets")
            if not isinstance(offsets, list) or len(offsets) != 2:
                raise Exl3RepackError(f"invalid data_offsets for '{tname}' in {sf}")
            s0, s1 = int(offsets[0]), int(offsets[1])
            if s0 < 0 or s1 < s0 or s1 > data_region:
                raise Exl3RepackError(f"out-of-bounds offsets [{s0}, {s1}] for '{tname}' in {sf}")
            if tname in tensor_index:
                raise Exl3RepackError(f"duplicate tensor '{tname}' across shards in {ckpt_dir}")
            tensor_index[tname] = {
                "file": sf,
                "dtype": str(meta.get("dtype") or ""),
                "shape": [int(d) for d in (meta.get("shape") or [])],
                "abs_offset": base_off + s0,
                "nbytes": s1 - s0,
            }
    return tensor_index


def normalize_expert_bits_table(
    per_expert_bits: list[list[int]],
    *,
    num_hidden_layers: int,
    num_dense_blocks: int,
    num_experts: int,
) -> dict[int, list[int]]:
    """Validate and map `[num_moe_layers][E]` or `[num_hidden_layers][E]` -> `{layer_idx: [bits...]}`."""
    num_moe = num_hidden_layers - num_dense_blocks
    if num_moe <= 0 or num_experts <= 0:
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
            bi = int(b)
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
    """Build the canonical `expert_bits.json` consumed by `dgpp-serve`'s `ErgoConfig::from_checkpoint_dir`."""
    down_map = down_bits_by_layer if down_bits_by_layer is not None else up_bits_by_layer
    up_rows: list[list[int]] = []
    down_rows: list[list[int]] = []
    hist: dict[str, int] = {}
    for l in range(num_dense_blocks, num_hidden_layers):
        if l not in up_bits_by_layer or l not in down_map:
            raise Exl3RepackError(f"missing MoE layer {l} in bitwidth plan")
        ur = [int(x) for x in up_bits_by_layer[l]]
        dr = [int(x) for x in down_map[l]]
        if len(ur) != num_experts or len(dr) != num_experts:
            raise Exl3RepackError(f"layer {l} width count mismatch")
        up_rows.append(ur)
        down_rows.append(dr)
        for b in ur:
            k = str(b)
            hist[k] = hist.get(k, 0) + 1
    doc: dict[str, Any] = {
        "version": 1,
        "model_family": model_family,
        "num_hidden_layers": int(num_hidden_layers),
        "num_dense_blocks": int(num_dense_blocks),
        "num_moe_layers": len(up_rows),
        "num_experts": int(num_experts),
        "up_bits": up_rows,
        "down_bits": down_rows,
        "bitwidth_histogram": hist,
    }
    if up_rows == down_rows:
        doc["per_expert_bits"] = up_rows
    return doc


def _write_safetensors_shard(
    out_path: str,
    entries: list[tuple[str, dict[str, Any]]],
) -> tuple[str, int]:
    """Stream tensors from their source safetensors files into a single new shard (O(4 MiB) RAM)."""
    hdr: dict[str, Any] = {"__metadata__": {"format": "pt", "repacked_by": "miraged.exl3_repack"}}
    cur = 0
    for tname, info in entries:
        nbytes = int(info["nbytes"])
        hdr[tname] = {"dtype": info["dtype"], "shape": info["shape"], "data_offsets": [cur, cur + nbytes]}
        cur += nbytes
    hdr_bytes = json.dumps(hdr, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    pad = (8 - (len(hdr_bytes) % 8)) % 8
    if pad:
        hdr_bytes += b" " * pad

    tmp_path = out_path + ".tmp"
    sha = hashlib.sha256()
    total_written = 0
    try:
        with open(tmp_path, "wb") as dst:
            len_prefix = struct.pack("<Q", len(hdr_bytes))
            dst.write(len_prefix)
            sha.update(len_prefix)
            dst.write(hdr_bytes)
            sha.update(hdr_bytes)
            total_written += 8 + len(hdr_bytes)

            open_src_path = ""
            open_src_fh: Any = None
            try:
                for _, info in entries:
                    sf = info["file"]
                    if sf != open_src_path:
                        if open_src_fh is not None:
                            open_src_fh.close()
                        open_src_fh = open(sf, "rb")
                        open_src_path = sf
                    open_src_fh.seek(info["abs_offset"])
                    rem = int(info["nbytes"])
                    while rem > 0:
                        chunk = open_src_fh.read(min(STREAM_CHUNK_BYTES, rem))
                        if not chunk:
                            raise Exl3RepackError(f"unexpected EOF while streaming from {sf}")
                        dst.write(chunk)
                        sha.update(chunk)
                        rem -= len(chunk)
                        total_written += len(chunk)
            finally:
                if open_src_fh is not None:
                    open_src_fh.close()
        os.replace(tmp_path, out_path)
    except Exception:
        try:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)
        except OSError:
            pass
        raise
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

    cfg_path = os.path.join(ref_real, "config.json")
    if not os.path.isfile(cfg_path):
        raise Exl3RepackError(f"config.json not found in reference_dir: {ref_real}")
    with open(cfg_path, "r", encoding="utf-8") as fh:
        cfg = json.load(fh)
    num_layers = int(cfg.get("num_hidden_layers") or 64)
    num_dense = int(cfg.get("num_dense_blocks") or 1)
    num_experts = int(cfg.get("num_experts") or 256)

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

    # Index reference + every needed bitwidth source directory
    needed_bits = {b for row in up_map.values() for b in row} | {b for row in down_map.values() for b in row}
    src_indices: dict[int, dict[str, dict[str, Any]]] = {}
    for b in sorted(needed_bits):
        if b not in source_dirs_by_bits:
            raise Exl3RepackError(f"bitwidth {b} requested by plan but missing from source_dirs_by_bits")
        src_indices[b] = index_safetensors_dir(source_dirs_by_bits[b])
    ref_index = index_safetensors_dir(ref_real)

    # Resolve every tensor in exact deterministic order & verify trellis bitwidths BEFORE writing anything!
    resolved: list[tuple[str, dict[str, Any]]] = []
    ref_total_bytes = 0
    new_total_bytes = 0
    for tname in sorted(ref_index.keys()):
        ref_info = ref_index[tname]
        ref_total_bytes += int(ref_info["nbytes"])
        parsed = parse_routed_expert_tensor(tname)
        if parsed is None:
            resolved.append((tname, ref_info))
            new_total_bytes += int(ref_info["nbytes"])
            continue
        layer, proj, expert, suffix = parsed
        if layer < num_dense or layer not in up_map or not (0 <= expert < num_experts):
            raise Exl3RepackError(f"unexpected routed expert tensor '{tname}' for model geometry")
        want_bits = up_map[layer][expert] if proj == "up_proj" else down_map[layer][expert]
        cand = src_indices[want_bits].get(tname)
        if cand is None:
            raise Exl3RepackError(f"tensor '{tname}' missing from {want_bits}-bit source dir")
        if suffix == "trellis":
            shape = cand["shape"]
            if cand["dtype"] != "I16" or len(shape) != 3 or shape[2] != EXL3_TILE * want_bits:
                raise Exl3RepackError(
                    f"trellis bitwidth mismatch for '{tname}': expected {want_bits}b (dim2={EXL3_TILE * want_bits}), "
                    f"got dtype={cand['dtype']} shape={shape}"
                )
        resolved.append((tname, cand))
        new_total_bytes += int(cand["nbytes"])

    # Partition resolved tensors into bounded output shards (<= shard_max_bytes)
    cap = max(1024, int(shard_max_bytes))
    shards: list[list[tuple[str, dict[str, Any]]]] = []
    cur_shard: list[tuple[str, dict[str, Any]]] = []
    cur_bytes = 0
    for item in resolved:
        nb = int(item[1]["nbytes"])
        if cur_shard and (cur_bytes + nb > cap):
            shards.append(cur_shard)
            cur_shard = []
            cur_bytes = 0
        cur_shard.append(item)
        cur_bytes += nb
    if cur_shard:
        shards.append(cur_shard)

    os.makedirs(out_real, exist_ok=True)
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
        for tname, _ in entries:
            weight_map[tname] = fname

    if n_shards > 1:
        idx_doc = {"metadata": {"total_size": new_total_bytes}, "weight_map": weight_map}
        idx_path = os.path.join(out_real, "model.safetensors.index.json")
        raw_idx = json.dumps(idx_doc, indent=2, sort_keys=True).encode("utf-8")
        with open(idx_path, "wb") as fh:
            fh.write(raw_idx)
        sha_lines.append(f"{hashlib.sha256(raw_idx).hexdigest()}  model.safetensors.index.json")

    # Copy non-weight metadata files verbatim from reference_dir
    for fn in _COPY_META_FILES:
        src_f = os.path.join(ref_real, fn)
        if os.path.isfile(src_f):
            dst_f = os.path.join(out_real, fn)
            shutil.copy2(src_f, dst_f)
            with open(dst_f, "rb") as fh:
                sha_lines.append(f"{hashlib.sha256(fh.read()).hexdigest()}  {fn}")

    # Write canonical `expert_bits.json`
    eb_doc = build_expert_bits_sidecar(
        up_bits_by_layer=up_map,
        down_bits_by_layer=down_map,
        num_hidden_layers=num_layers,
        num_dense_blocks=num_dense,
        num_experts=num_experts,
    )
    raw_eb = (json.dumps(eb_doc, indent=2, sort_keys=True) + "\n").encode("utf-8")
    with open(os.path.join(out_real, "expert_bits.json"), "wb") as fh:
        fh.write(raw_eb)
    sha_lines.append(f"{hashlib.sha256(raw_eb).hexdigest()}  expert_bits.json")

    with open(os.path.join(out_real, "SHA256SUMS"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(sha_lines) + "\n")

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
    with open(os.path.join(out_real, "repack_manifest.json"), "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2, sort_keys=True)
    return manifest


def verify_mixed_exl3_pack(pack_dir: str, *, verify_sha256: bool = True) -> dict[str, Any]:
    """Independently verify a mixed-precision Ergo EXL3 pack against `expert_bits.json` and `SHA256SUMS`."""
    real = os.path.realpath(pack_dir)
    eb_path = os.path.join(real, "expert_bits.json")
    if not os.path.isfile(eb_path):
        raise Exl3RepackError(f"expert_bits.json missing in {real}")
    with open(eb_path, "r", encoding="utf-8") as fh:
        eb = json.load(fh)
    num_layers = int(eb.get("num_hidden_layers") or 64)
    num_dense = int(eb.get("num_dense_blocks") or 1)
    num_experts = int(eb.get("num_experts") or 256)
    up_map = normalize_expert_bits_table(
        eb.get("up_bits") or eb.get("per_expert_bits"),
        num_hidden_layers=num_layers,
        num_dense_blocks=num_dense,
        num_experts=num_experts,
    )
    down_map = normalize_expert_bits_table(
        eb.get("down_bits") or eb.get("per_expert_bits"),
        num_hidden_layers=num_layers,
        num_dense_blocks=num_dense,
        num_experts=num_experts,
    )

    idx = index_safetensors_dir(real)
    checked_trellises = 0
    for tname, info in idx.items():
        parsed = parse_routed_expert_tensor(tname)
        if parsed is None:
            continue
        layer, proj, expert, suffix = parsed
        if suffix != "trellis":
            continue
        want_bits = up_map[layer][expert] if proj == "up_proj" else down_map[layer][expert]
        shape = info["shape"]
        if info["dtype"] != "I16" or len(shape) != 3 or shape[2] != EXL3_TILE * want_bits:
            raise Exl3RepackError(
                f"verification failed on '{tname}': expected {want_bits}b, got dtype={info['dtype']} shape={shape}"
            )
        checked_trellises += 1

    verified_files = 0
    if verify_sha256:
        sums_path = os.path.join(real, "SHA256SUMS")
        if not os.path.isfile(sums_path):
            raise Exl3RepackError(f"SHA256SUMS missing in {real}")
        with open(sums_path, "r", encoding="utf-8") as fh:
            for raw_ln in fh:
                ln = raw_ln.strip()
                if not ln:
                    continue
                parts = ln.split(None, 1)
                if len(parts) != 2:
                    raise Exl3RepackError(f"malformed SHA256SUMS line: {ln}")
                exp_sha, fname = parts[0], parts[1].strip()
                fp = os.path.realpath(os.path.join(real, fname))
                if not (fp == real or fp.startswith(real + os.sep)) or not os.path.isfile(fp):
                    raise Exl3RepackError(f"SHA256SUMS file missing or invalid: {fname}")
                h = hashlib.sha256()
                with open(fp, "rb") as rf:
                    while True:
                        blk = rf.read(STREAM_CHUNK_BYTES)
                        if not blk:
                            break
                        h.update(blk)
                if h.hexdigest() != exp_sha:
                    raise Exl3RepackError(f"SHA256 mismatch on {fname}: expected {exp_sha}, got {h.hexdigest()}")
                verified_files += 1

    return {
        "valid": True,
        "pack_dir": real,
        "total_tensors": len(idx),
        "checked_expert_trellises": checked_trellises,
        "verified_sha256_files": verified_files,
        "bitwidth_histogram": eb.get("bitwidth_histogram") or {},
    }
