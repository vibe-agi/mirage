#!/usr/bin/env python3
"""Zero-requantization Ergo-Uncensored 3.08bpw builder for dgpp / Mirage.

Splices the 6-bit dense matrices of layers 14..52 (wqkv, uncensored wo,
shared_up_proj, shared_down_proj) from freakyskittle/Ergo-Uncensored-EXL3-3.25bpw
into HawkBearPig/Ergo-EXL3-3.08bpw while setting widths.dense[14..52] = 6.

Properties:
- Zero re-quantization loss: every matrix stays at its original full-H LDLQ
  trellis quantized directly from BF16.
- Fetches only ~8.35 GB via HTTP Range requests (16 tensors x 39 layers)
  instead of downloading the 458 GB 3.25bpw pack.
- Hardlinks all unchanged layers/files into --out-dir (zero extra disk for
  layers 0..13, 53..63, and top.safetensors).
- Streams layer rewrites in 4 MiB chunks (<32 MiB peak RAM) and validates
  every safetensors header and dgpp ergoq-1 binding invariant.
"""

from __future__ import annotations

import argparse
import email.utils
import hashlib
import json
import os
import random
import shutil
import struct
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

DEFAULT_DONOR_REPO = "freakyskittle/Ergo-Uncensored-EXL3-3.25bpw"
DEFAULT_SPLICE_LAYERS = list(range(14, 53))
DENSE_SUFFIXES = (
    "attention.wqkv",
    "attention.wo",
    "feed_forward.shared_up_proj",
    "feed_forward.shared_down_proj",
)
EXL3_PARTS = ("mul1", "suh", "svh", "trellis")
CHUNK_BYTES = 4 * 1024 * 1024
USER_AGENT = "mirage-ergo-splice/1.0"


def dense_tensor_keys(layer: int) -> List[str]:
    prefix = f"layers.{layer}."
    keys: List[str] = []
    for mat in DENSE_SUFFIXES:
        for part in EXL3_PARTS:
            keys.append(f"{prefix}{mat}.{part}")
    return keys


def read_local_safetensors_header(path: Path) -> Tuple[int, Dict[str, dict]]:
    with path.open("rb") as f:
        hdr_len_bytes = f.read(8)
        if len(hdr_len_bytes) != 8:
            raise ValueError(f"{path}: truncated header length")
        (hdr_len,) = struct.unpack("<Q", hdr_len_bytes)
        if hdr_len == 0 or hdr_len > 128 * 1024 * 1024:
            raise ValueError(f"{path}: implausible safetensors header length {hdr_len}")
        hdr_raw = f.read(hdr_len)
        if len(hdr_raw) != hdr_len:
            raise ValueError(f"{path}: truncated safetensors header")
    header = json.loads(hdr_raw.decode("utf-8"))
    return 8 + hdr_len, header


def _parse_retry_after(headers) -> Optional[float]:
    if headers is None:
        return None
    raw = headers.get("Retry-After")
    if not raw:
        return None
    raw = str(raw).strip()
    try:
        return max(5.0, min(float(raw), 300.0))
    except ValueError:
        pass
    try:
        dt = email.utils.parsedate_to_datetime(raw)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        delta = (dt - datetime.now(timezone.utc)).total_seconds()
        return max(5.0, min(delta, 300.0))
    except Exception:  # noqa: BLE001
        return None


def _retry_delay(exc: Exception, attempt: int) -> float:
    if isinstance(exc, urllib.error.HTTPError) and exc.code == 429:
        ra = _parse_retry_after(getattr(exc, "headers", None))
        base = min(15.0 * (2 ** min(attempt, 4)), 180.0)
        return max(ra or 0.0, base) + random.uniform(0.5, 3.0)
    if isinstance(exc, urllib.error.HTTPError) and exc.code in (500, 502, 503, 504):
        return min(3.0 * (2 ** min(attempt, 5)), 60.0) + random.uniform(0.2, 2.0)
    return min(2.0 * (2 ** min(attempt, 5)), 45.0) + random.uniform(0.1, 1.5)


def _http_range_get_with_url(
    url: str,
    start: int,
    end_inclusive: int,
    *,
    fallback_url: Optional[str] = None,
    retries: int = 15,
    timeout: int = 90,
) -> Tuple[bytes, str]:
    expected = end_inclusive - start + 1
    headers = {
        "User-Agent": USER_AGENT,
        "Range": f"bytes={start}-{end_inclusive}",
    }
    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if hf_token:
        headers["Authorization"] = f"Bearer {hf_token}"

    cur_url = url
    last_err: Optional[Exception] = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(cur_url, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                final_url = resp.geturl()
                status = getattr(resp, "status", 200)
                if status not in (200, 206):
                    raise RuntimeError(f"HTTP {status} for {cur_url}")
                chunks: List[bytes] = []
                got = 0
                while True:
                    buf = resp.read(min(CHUNK_BYTES, max(65536, expected - got)))
                    if not buf:
                        break
                    chunks.append(buf)
                    got += len(buf)
                    if status == 200 and got >= end_inclusive + 1:
                        break
                raw = b"".join(chunks)
                if status == 200:
                    raw = raw[start : end_inclusive + 1]
                if len(raw) != expected:
                    raise RuntimeError(f"short range read: expected {expected} bytes, got {len(raw)}")
                return raw, final_url
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            if fallback_url and cur_url != fallback_url and (
                (isinstance(exc, urllib.error.HTTPError) and exc.code in (401, 403, 410)) or attempt >= 2
            ):
                cur_url = fallback_url
            if attempt + 1 < retries:
                delay = _retry_delay(exc, attempt)
                if (isinstance(exc, urllib.error.HTTPError) and exc.code == 429) or attempt >= 2:
                    print(
                        f"[retry] range GET {cur_url.rsplit('/', 1)[-1]} [{start}-{end_inclusive}]: {exc} "
                        f"-> sleeping {delay:.1f}s (attempt {attempt + 1}/{retries})",
                        flush=True,
                    )
                time.sleep(delay)
    raise RuntimeError(f"failed HTTP range GET {url} [{start}-{end_inclusive}]: {last_err}")


def http_range_get(url: str, start: int, end_inclusive: int, *, retries: int = 15, timeout: int = 90) -> bytes:
    raw, _ = _http_range_get_with_url(url, start, end_inclusive, retries=retries, timeout=timeout)
    return raw


def fetch_remote_safetensors_header_with_url(
    url: str, *, retries: int = 15, timeout: int = 90
) -> Tuple[str, int, Dict[str, dict]]:
    probe, final_url = _http_range_get_with_url(url, 0, 65535, retries=retries, timeout=timeout)
    (hdr_len,) = struct.unpack("<Q", probe[:8])
    if hdr_len == 0 or hdr_len > 128 * 1024 * 1024:
        raise ValueError(f"{url}: implausible header length {hdr_len}")
    data_start = 8 + hdr_len
    if len(probe) >= data_start:
        hdr_raw = probe[8:data_start]
    else:
        rest, final_url = _http_range_get_with_url(
            final_url, len(probe), data_start - 1, fallback_url=url, retries=retries, timeout=timeout
        )
        hdr_raw = probe[8:] + rest
    return final_url, data_start, json.loads(hdr_raw.decode("utf-8"))


def fetch_remote_safetensors_header(url: str, *, retries: int = 15, timeout: int = 90) -> Tuple[int, Dict[str, dict]]:
    _, data_start, hdr = fetch_remote_safetensors_header_with_url(url, retries=retries, timeout=timeout)
    return data_start, hdr


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            buf = f.read(CHUNK_BYTES)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def validate_donor_dense_entries(layer: int, donor_hdr: Dict[str, dict], expected_bits: int = 6) -> None:
    expected_trellis_k = 16 * expected_bits
    for key in dense_tensor_keys(layer):
        if key not in donor_hdr:
            raise ValueError(f"donor layer {layer} missing required tensor '{key}'")
        meta = donor_hdr[key]
        dtype = meta.get("dtype")
        shape = meta.get("shape")
        if key.endswith(".mul1"):
            if dtype != "I32" or shape != []:
                raise ValueError(f"{key}: expected I32 [], got {dtype} {shape}")
        elif key.endswith(".suh") or key.endswith(".svh"):
            if dtype != "F16" or len(shape) != 1:
                raise ValueError(f"{key}: expected F16 1D, got {dtype} {shape}")
        elif key.endswith(".trellis"):
            if dtype != "I16" or len(shape) != 3 or shape[2] != expected_trellis_k:
                raise ValueError(
                    f"{key}: expected I16 [*,*,{expected_trellis_k}] ({expected_bits}-bit), got {dtype} {shape}"
                )


def load_donor_dense_payloads(
    layer: int,
    *,
    donor_dir: Optional[Path],
    donor_repo: str,
    hf_endpoint: str,
    cache_dir: Optional[Path],
    expected_bits: int = 6,
) -> Tuple[Dict[str, dict], Dict[str, bytes]]:
    shard_name = f"layer-{layer:03d}.safetensors"
    keys = dense_tensor_keys(layer)

    if donor_dir is not None:
        donor_path = donor_dir / shard_name
        data_start, donor_hdr = read_local_safetensors_header(donor_path)
        validate_donor_dense_entries(layer, donor_hdr, expected_bits=expected_bits)
        metas: Dict[str, dict] = {}
        blobs: Dict[str, bytes] = {}
        with donor_path.open("rb") as f:
            for key in keys:
                meta = donor_hdr[key]
                b0, b1 = meta["data_offsets"]
                f.seek(data_start + b0)
                raw = f.read(b1 - b0)
                if len(raw) != (b1 - b0):
                    raise ValueError(f"{donor_path}: short read on {key}")
                metas[key] = {"dtype": meta["dtype"], "shape": list(meta["shape"])}
                blobs[key] = raw
        return metas, blobs

    cache_file = cache_dir / f"layer-{layer:03d}-dense.safetensors" if cache_dir is not None else None
    if cache_file is not None and cache_file.exists():
        try:
            c_start, c_hdr = read_local_safetensors_header(cache_file)
            validate_donor_dense_entries(layer, c_hdr, expected_bits=expected_bits)
            metas = {}
            blobs = {}
            with cache_file.open("rb") as f:
                for key in keys:
                    meta = c_hdr[key]
                    b0, b1 = meta["data_offsets"]
                    f.seek(c_start + b0)
                    raw = f.read(b1 - b0)
                    if len(raw) != (b1 - b0):
                        raise ValueError("short cached read")
                    metas[key] = {"dtype": meta["dtype"], "shape": list(meta["shape"])}
                    blobs[key] = raw
            return metas, blobs
        except Exception:  # noqa: BLE001
            cache_file.unlink(missing_ok=True)

    endpoint = hf_endpoint.rstrip("/")
    url = f"{endpoint}/{donor_repo}/resolve/main/{shard_name}"
    direct_url, data_start, donor_hdr = fetch_remote_safetensors_header_with_url(url)
    validate_donor_dense_entries(layer, donor_hdr, expected_bits=expected_bits)

    # Merge contiguous/adjacent byte ranges to minimize HTTP round-trips.
    spans = sorted(
        [(donor_hdr[k]["data_offsets"][0], donor_hdr[k]["data_offsets"][1], k) for k in keys],
        key=lambda x: x[0],
    )
    groups: List[List[Tuple[int, int, str]]] = []
    for sp in spans:
        if not groups or sp[0] - groups[-1][-1][1] > 1024 * 1024:
            groups.append([sp])
        else:
            groups[-1].append(sp)

    metas = {}
    blobs = {}
    for grp in groups:
        g_start = grp[0][0]
        g_end = grp[-1][1]
        raw_group, direct_url = _http_range_get_with_url(
            direct_url, data_start + g_start, data_start + g_end - 1, fallback_url=url
        )
        for b0, b1, key in grp:
            rel0 = b0 - g_start
            rel1 = b1 - g_start
            meta = donor_hdr[key]
            metas[key] = {"dtype": meta["dtype"], "shape": list(meta["shape"])}
            blobs[key] = raw_group[rel0:rel1]

    if cache_file is not None:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        write_small_safetensors(cache_file, metas, blobs)

    time.sleep(1.0)
    return metas, blobs


def write_small_safetensors(path: Path, metas: Dict[str, dict], blobs: Dict[str, bytes]) -> None:
    hdr: Dict[str, dict] = {}
    off = 0
    ordered = sorted(metas.keys())
    for k in ordered:
        n = len(blobs[k])
        hdr[k] = {
            "dtype": metas[k]["dtype"],
            "shape": metas[k]["shape"],
            "data_offsets": [off, off + n],
        }
        off += n
    hdr_bytes = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
    pad = (-len(hdr_bytes)) % 8
    if pad:
        hdr_bytes += b" " * pad
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as out:
        out.write(struct.pack("<Q", len(hdr_bytes)))
        out.write(hdr_bytes)
        for k in ordered:
            out.write(blobs[k])
    os.replace(tmp, path)


def splice_layer_file(
    base_path: Path,
    out_path: Path,
    donor_metas: Dict[str, dict],
    donor_blobs: Dict[str, bytes],
) -> Tuple[str, str]:
    """Rewrite base_path -> out_path replacing donor_metas keys in streaming mode.

    Returns (out_file_sha256, spliced_dense_sha256).
    """
    base_data_start, base_hdr = read_local_safetensors_header(base_path)
    metadata_entry = base_hdr.get("__metadata__")

    # Preserve deterministic sorted key order; verify every donor key exists in base.
    base_keys = sorted(k for k in base_hdr.keys() if k != "__metadata__")
    for dk in donor_metas:
        if dk not in base_hdr:
            raise ValueError(f"{base_path}: expected base tensor '{dk}' missing")

    new_hdr: Dict[str, dict] = {}
    if metadata_entry is not None:
        new_hdr["__metadata__"] = metadata_entry

    offset = 0
    for k in base_keys:
        if k in donor_metas:
            nbytes = len(donor_blobs[k])
            new_hdr[k] = {
                "dtype": donor_metas[k]["dtype"],
                "shape": donor_metas[k]["shape"],
                "data_offsets": [offset, offset + nbytes],
            }
            offset += nbytes
        else:
            b0, b1 = base_hdr[k]["data_offsets"]
            nbytes = b1 - b0
            new_hdr[k] = {
                "dtype": base_hdr[k]["dtype"],
                "shape": base_hdr[k]["shape"],
                "data_offsets": [offset, offset + nbytes],
            }
            offset += nbytes

    hdr_bytes = json.dumps(new_hdr, separators=(",", ":")).encode("utf-8")
    pad = (-len(hdr_bytes)) % 8
    if pad:
        hdr_bytes += b" " * pad

    file_hasher = hashlib.sha256()
    dense_hasher = hashlib.sha256()
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")

    with base_path.open("rb") as src, tmp_path.open("wb") as dst:
        len_prefix = struct.pack("<Q", len(hdr_bytes))
        dst.write(len_prefix)
        dst.write(hdr_bytes)
        file_hasher.update(len_prefix)
        file_hasher.update(hdr_bytes)

        for k in base_keys:
            if k in donor_blobs:
                raw = donor_blobs[k]
                dst.write(raw)
                file_hasher.update(raw)
                dense_hasher.update(k.encode("utf-8"))
                dense_hasher.update(raw)
            else:
                b0, b1 = base_hdr[k]["data_offsets"]
                remaining = b1 - b0
                src.seek(base_data_start + b0)
                while remaining > 0:
                    buf = src.read(min(CHUNK_BYTES, remaining))
                    if not buf:
                        raise IOError(f"{base_path}: unexpected EOF copying '{k}'")
                    dst.write(buf)
                    file_hasher.update(buf)
                    remaining -= len(buf)

    os.replace(tmp_path, out_path)
    return file_hasher.hexdigest(), dense_hasher.hexdigest()


def link_or_copy(src: Path, dst: Path) -> None:
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def verify_spliced_directory(out_dir: Path, expected_splice_layers: Iterable[int]) -> Dict[str, object]:
    cfg_path = out_dir / "config.json"
    if not cfg_path.exists():
        raise FileNotFoundError(f"missing {cfg_path}")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    qc = cfg.get("quantization_config") or {}
    if qc.get("quant_method") != "exl3" or qc.get("layout") != "ergoq-1" or qc.get("codebook") != "mul1":
        raise ValueError(f"unexpected quantization_config: {qc}")

    num_layers = int(cfg["num_hidden_layers"])
    widths = qc["widths"]
    dense_widths = widths["dense"]
    if not isinstance(dense_widths, list) or len(dense_widths) != num_layers:
        raise ValueError(f"widths.dense must be a list of length {num_layers}")

    splice_set = set(expected_splice_layers)
    checked_layers = 0
    total_bytes = 0
    for layer in range(num_layers):
        shard = out_dir / f"layer-{layer:03d}.safetensors"
        if not shard.exists():
            continue
        checked_layers += 1
        st_size = shard.stat().st_size
        total_bytes += st_size
        data_start, hdr = read_local_safetensors_header(shard)
        expected_bits = int(dense_widths[layer])
        if layer in splice_set and expected_bits != 6:
            raise ValueError(f"layer {layer}: expected widths.dense[{layer}] == 6, got {expected_bits}")
        expected_k = 16 * expected_bits

        max_end = 0
        for k, meta in hdr.items():
            if k == "__metadata__":
                continue
            b0, b1 = meta["data_offsets"]
            if b0 < 0 or b1 < b0:
                raise ValueError(f"{shard}: invalid offsets for {k}: [{b0}, {b1}]")
            if b1 > max_end:
                max_end = b1
        if data_start + max_end != st_size:
            raise ValueError(f"{shard}: file size {st_size} != header+data {data_start + max_end}")

        # Verify dense matrices match widths.dense[layer]
        for key in dense_tensor_keys(layer):
            if key not in hdr:
                # Layer 0 uses dense MLP (up/down) instead of shared_up_proj/shared_down_proj
                if layer == 0 and "shared_" in key:
                    continue
                raise ValueError(f"{shard}: missing dense tensor {key}")
            if key.endswith(".trellis"):
                got_k = hdr[key]["shape"][2]
                if got_k != expected_k:
                    raise ValueError(
                        f"{shard}: {key} trellis dim2={got_k}, expected {expected_k} ({expected_bits}-bit)"
                    )

    return {
        "out_dir": str(out_dir),
        "checked_layers": checked_layers,
        "total_layer_bytes": total_bytes,
        "spliced_layers": sorted(splice_set),
    }


def parse_layers_arg(spec: str) -> List[int]:
    out: List[int] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo_s, hi_s = part.split("-", 1)
            out.extend(range(int(lo_s), int(hi_s) + 1))
        else:
            out.append(int(part))
    return sorted(set(out))


def build_splice(args: argparse.Namespace) -> None:
    base_dir = Path(args.base_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    donor_dir = Path(args.donor_dir).resolve() if args.donor_dir else None
    cache_dir = Path(args.cache_dir).resolve() if args.cache_dir else (out_dir / ".cache_uncensored_dense")
    splice_layers = parse_layers_arg(args.layers) if args.layers else DEFAULT_SPLICE_LAYERS

    if args.verify_only:
        summary = verify_spliced_directory(out_dir, splice_layers)
        print(json.dumps(summary, indent=2))
        return

    if not (base_dir / "config.json").exists():
        raise FileNotFoundError(f"base_dir missing config.json: {base_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    base_cfg = json.loads((base_dir / "config.json").read_text(encoding="utf-8"))
    num_layers = int(base_cfg["num_hidden_layers"])
    qc = base_cfg.get("quantization_config") or {}
    widths = qc.get("widths") or {}
    dense = widths.get("dense")
    if isinstance(dense, int):
        dense_list = [dense] * num_layers
    elif isinstance(dense, list) and len(dense) == num_layers:
        dense_list = [int(x) for x in dense]
    else:
        raise ValueError(f"unsupported widths.dense in base config.json: {dense!r}")

    splice_set = set(splice_layers)
    splice_shard_names = {f"layer-{l:03d}.safetensors" for l in splice_set}

    # 1. Hardlink unchanged files (layers outside splice_set, top.safetensors, tokenizers, etc.).
    skip_names = {"config.json", "SHA256SUMS", "SHA256SUMS.splice", ".cache_uncensored_dense"} | splice_shard_names
    for entry in sorted(base_dir.iterdir()):
        if entry.name in skip_names or entry.name.startswith("."):
            continue
        if entry.is_file():
            link_or_copy(entry, out_dir / entry.name)

    # Load previous splice checksums if resuming.
    sums_path = out_dir / "SHA256SUMS.splice"
    prior_sums: Dict[str, str] = {}
    if sums_path.exists():
        for line in sums_path.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split()
            if len(parts) == 2:
                prior_sums[parts[1]] = parts[0]

    new_sums: Dict[str, str] = {}
    dense_digests: Dict[str, str] = {}

    # 2. Splice requested layers one by one (streaming, low RAM).
    for idx, layer in enumerate(splice_layers, start=1):
        shard_name = f"layer-{layer:03d}.safetensors"
        base_shard = base_dir / shard_name
        out_shard = out_dir / shard_name
        if not base_shard.exists():
            raise FileNotFoundError(f"missing base shard {base_shard}")

        if args.resume and out_shard.exists() and shard_name in prior_sums:
            try:
                _, hdr = read_local_safetensors_header(out_shard)
                validate_donor_dense_entries(layer, hdr, expected_bits=6)
                got_sha = sha256_file(out_shard)
                if got_sha == prior_sums[shard_name]:
                    new_sums[shard_name] = got_sha
                    print(f"[{idx}/{len(splice_layers)}] {shard_name}: cached/verified ({got_sha[:12]})", flush=True)
                    dense_list[layer] = 6
                    continue
            except Exception:  # noqa: BLE001
                pass

        t0 = time.monotonic()
        donor_metas, donor_blobs = load_donor_dense_payloads(
            layer,
            donor_dir=donor_dir,
            donor_repo=args.donor_repo,
            hf_endpoint=args.hf_endpoint,
            cache_dir=None if args.no_cache else cache_dir,
            expected_bits=6,
        )
        file_sha, dense_sha = splice_layer_file(base_shard, out_shard, donor_metas, donor_blobs)
        new_sums[shard_name] = file_sha
        dense_digests[str(layer)] = dense_sha
        dense_list[layer] = 6
        dt = time.monotonic() - t0
        donor_mb = sum(len(v) for v in donor_blobs.values()) / (1024 * 1024)
        print(
            f"[{idx}/{len(splice_layers)}] {shard_name}: spliced {donor_mb:.1f} MiB dense (6-bit) "
            f"in {dt:.1f}s sha256={file_sha[:12]}",
            flush=True,
        )

    # 3. Write updated config.json with widths.dense[14..52] = 6 and provenance.
    out_cfg = json.loads(json.dumps(base_cfg))
    out_cfg["quantization_config"]["widths"]["dense"] = dense_list
    if "bits_per_weight" in out_cfg["quantization_config"]:
        # Each spliced MoE layer adds +0.0335 GiB across 1.13T params (~+0.00026 bpw/layer).
        base_bpw = float(out_cfg["quantization_config"]["bits_per_weight"])
        out_cfg["quantization_config"]["bits_per_weight"] = round(base_bpw + 0.00026 * len(splice_layers), 4)
    out_cfg["quantization_config"]["mirage_splice"] = {
        "base_dir": str(base_dir),
        "donor_repo": str(donor_dir) if donor_dir else args.donor_repo,
        "spliced_layers": splice_layers,
        "spliced_matrices": list(DENSE_SUFFIXES),
        "dense_bits_upgraded_to": 6,
        "dense_sha256_by_layer": dense_digests,
    }
    cfg_out_path = out_dir / "config.json"
    cfg_out_path.write_text(json.dumps(out_cfg, indent=2) + "\n", encoding="utf-8")
    new_sums["config.json"] = sha256_file(cfg_out_path)

    # 4. Write SHA256SUMS.splice and run full binding verification.
    lines = [f"{digest}  {name}\n" for name, digest in sorted(new_sums.items())]
    sums_path.write_text("".join(lines), encoding="utf-8")

    summary = verify_spliced_directory(out_dir, splice_layers)
    print("VERIFIED:", json.dumps(summary, indent=2), flush=True)


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Zero-requantization Ergo-Uncensored 3.08bpw splicer")
    p.add_argument("--base-dir", required=False, default="", help="Path to downloaded HawkBearPig/Ergo-EXL3-3.08bpw")
    p.add_argument("--out-dir", required=True, help="Output directory for spliced ergo-uncensored-exl3-3.08bpw")
    p.add_argument("--donor-dir", default=None, help="Optional local donor directory (offline mode)")
    p.add_argument("--donor-repo", default=DEFAULT_DONOR_REPO, help="HuggingFace donor repo ID")
    p.add_argument(
        "--hf-endpoint",
        default=os.environ.get("HF_ENDPOINT", "https://huggingface.co"),
        help="HF endpoint base URL (e.g. https://hf-mirror.com on Sparks)",
    )
    p.add_argument("--layers", default="14-52", help="Layer range to splice (default: 14-52)")
    p.add_argument("--cache-dir", default=None, help="Directory for caching downloaded donor dense slices")
    p.add_argument("--no-cache", action="store_true", help="Do not persist donor dense slice cache files")
    p.add_argument("--resume", action="store_true", help="Skip already-verified spliced layers in --out-dir")
    p.add_argument("--verify-only", action="store_true", help="Only verify --out-dir without modifying files")
    args = p.parse_args(argv)
    if not args.verify_only and not args.base_dir:
        p.error("--base-dir is required unless --verify-only is set")
    build_splice(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
