#!/usr/bin/env python3
"""
Phase 0 Lean HTTP-Range Slice Fetcher & Pure-Python Ergo BPE Tokenizer (zero external deps).
Uses persistent HTTP/1.1 Keep-Alive (http.client.HTTPSConnection) + direct CDN URL resolution
so even over a ~1-2 MB/s link every slice completes reliably without connection-reset storms.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import http.client
import json
import os
import ssl
import struct
import threading
import time
import urllib.parse
import urllib.request

BASE_BF16 = "https://huggingface.co/Amazon-FMR/Ergo-bf16/resolve/main"
BASE_UNC = "https://huggingface.co/OpenUncensored/Ergo-Uncensored/resolve/main"
BASE_EXL3 = "https://huggingface.co/freakyskittle/Ergo-Uncensored-EXL3-3.25bpw/resolve/main"

_SSL_CTX = ssl.create_default_context()


def resolve_cdn_url(url: str) -> str:
    """Resolve HuggingFace 302 redirect ONCE to the direct CDN object URL."""
    class NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, req, fp, code, msg, headers, newurl):
            return None

    opener = urllib.request.build_opener(NoRedirect)
    cur = url
    for _ in range(5):
        req = urllib.request.Request(cur, headers={"Range": "bytes=0-0", "User-Agent": "mirage-phase0"})
        try:
            with opener.open(req, timeout=30) as resp:
                return resp.geturl()
        except urllib.error.HTTPError as e:
            if e.code in (301, 302, 303, 307, 308) and "Location" in e.headers:
                cur = urllib.parse.urljoin(cur, e.headers["Location"])
                continue
            raise
    return cur


class KeepAliveRangeClient:
    """Thread-local persistent HTTPS Keep-Alive Range fetcher."""

    def __init__(self, url: str):
        self.direct_url = resolve_cdn_url(url)
        u = urllib.parse.urlparse(self.direct_url)
        self.host = u.hostname
        self.port = u.port or 443
        self.path = u.path + (f"?{u.query}" if u.query else "")
        self._tls = threading.local()

    def _conn(self):
        c = getattr(self._tls, "conn", None)
        if c is None:
            c = http.client.HTTPSConnection(self.host, self.port, timeout=60, context=_SSL_CTX)
            self._tls.conn = c
        return c

    def _reset(self):
        c = getattr(self._tls, "conn", None)
        if c is not None:
            try:
                c.close()
            except Exception:
                pass
            self._tls.conn = None

    def get_range(self, start: int, end_inclusive: int, retries: int = 5) -> bytes:
        expected = end_inclusive - start + 1
        for attempt in range(retries):
            try:
                conn = self._conn()
                conn.request(
                    "GET",
                    self.path,
                    headers={
                        "Range": f"bytes={start}-{end_inclusive}",
                        "User-Agent": "mirage-phase0",
                        "Connection": "keep-alive",
                    },
                )
                resp = conn.getresponse()
                data = resp.read()
                if resp.status not in (200, 206) or len(data) != expected:
                    raise IOError(f"HTTP {resp.status}, got {len(data)} != {expected}")
                return data
            except Exception:
                self._reset()
                if attempt + 1 == retries:
                    raise
                time.sleep(1.0 * (attempt + 1))
        raise RuntimeError("unreachable")

    def get_range_parallel(self, start: int, end_inclusive: int, chunk_mb: int = 8, workers: int = 4) -> bytes:
        total = end_inclusive - start + 1
        chunk = chunk_mb * 1024 * 1024
        if total <= chunk:
            return self.get_range(start, end_inclusive)
        ranges = []
        pos = start
        while pos <= end_inclusive:
            hi = min(end_inclusive, pos + chunk - 1)
            ranges.append((pos, hi))
            pos = hi + 1
        out = bytearray(total)
        t0 = time.time()
        done = 0

        def _fetch(r):
            lo, hi = r
            buf = self.get_range(lo, hi)
            out[lo - start : hi - start + 1] = buf
            return len(buf)

        with ThreadPoolExecutor(max_workers=workers) as ex:
            for n in ex.map(_fetch, ranges):
                done += n
                dt = max(0.01, time.time() - t0)
                if total >= 24 * 1024 * 1024:
                    print(f"    {done/1e6:6.1f}/{total/1e6:6.1f} MB ({done/1e6/dt:4.2f} MB/s)", flush=True)
        return bytes(out)

    def fetch_st_header(self):
        raw = self.get_range(0, 65535)
        hlen = struct.unpack("<Q", raw[:8])[0]
        if 8 + hlen > len(raw):
            raw = self.get_range(0, 8 + hlen - 1)
        hdr = json.loads(raw[8 : 8 + hlen].decode("utf-8"))
        return 8 + hlen, hdr


def write_safetensors(path: str, tensors: dict):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    header = {"__metadata__": {"format": "pt"}}
    offset = 0
    order = []
    for k, (dt, sh, buf) in tensors.items():
        n = len(buf)
        header[k] = {"dtype": dt, "shape": list(sh), "data_offsets": [offset, offset + n]}
        offset += n
        order.append(buf)
    hbytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(hbytes) % 8)) % 8
    hbytes += b" " * pad
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(struct.pack("<Q", len(hbytes)))
        f.write(hbytes)
        for buf in order:
            f.write(buf)
    os.replace(tmp, path)


class SimpleErgoBPE:
    def __init__(self, tokenizer_json_path: str):
        with open(tokenizer_json_path, "r", encoding="utf-8") as f:
            tok = json.load(f)
        self.vocab = tok["model"]["vocab"]
        self.unk_id = self.vocab.get("<unk>", 3)
        self.bos_id = self.vocab.get("<bos>", 2)
        self.merges = {}
        for rank, pair in enumerate(tok["model"]["merges"]):
            a, b = pair.split(" ", 1) if isinstance(pair, str) else (pair[0], pair[1])
            self.merges[(a, b)] = rank

    def encode(self, text: str):
        s = text.replace(" ", "▁")
        symbols = []
        for ch in s:
            if ch in self.vocab:
                symbols.append(ch)
            else:
                for b in ch.encode("utf-8"):
                    bt = f"<0x{b:02X}>"
                    symbols.append(bt if bt in self.vocab else "<unk>")
        while len(symbols) > 1:
            best_rank = None
            best_pair = None
            for i in range(len(symbols) - 1):
                p = (symbols[i], symbols[i + 1])
                r = self.merges.get(p)
                if r is not None and (best_rank is None or r < best_rank):
                    best_rank = r
                    best_pair = p
            if best_pair is None:
                break
            merged = best_pair[0] + best_pair[1]
            out = []
            i = 0
            while i < len(symbols):
                if i + 1 < len(symbols) and symbols[i] == best_pair[0] and symbols[i + 1] == best_pair[1]:
                    out.append(merged)
                    i += 2
                else:
                    out.append(symbols[i])
                    i += 1
            symbols = out
        return [self.vocab.get(x, self.unk_id) for x in symbols]


PROMPTS = [
    (
        "english_reasoning",
        "Explain why a variance-preserving residual gate using sigmoid and softplus prevents "
        "activation explosion across a 64-layer sparse Mixture-of-Experts transformer with "
        "hybrid sliding-window attention and NoPE global layers.",
    ),
    (
        "chinese_technical",
        "在四台 NVIDIA DGX Spark GB10 组成的推理集群上，如果模型总参数达到 1.1T 且需要保留尽可能高的智能，"
        "应当如何在 EXL3 量化精度、KV Cache 显存预算以及 DSpark 投机解码之间取得最优平衡？",
    ),
    (
        "systems_code",
        "```cpp\n__global__ void relu2_down_proj_kernel(const half* __restrict__ h, "
        "const uint16_t* __restrict__ trellis, float* __restrict__ out, int K, int N) {\n"
        "  int tid = threadIdx.x;\n"
        "  float acc = 0.0f;\n"
        "  for (int k = 0; k < K; k += 16) {\n"
        "    if (all_zero_tile(h + k)) continue;\n"
        "    acc += dot_tile(h + k, trellis, k, N);\n"
        "  }\n"
        "  out[blockIdx.x * 16 + tid] = acc;\n"
        "}\n```",
    ),
    (
        "tool_call_json",
        '{"tool_calls": [{"id": "call_01", "type": "function", "function": {"name": "cluster_health_check", '
        '"arguments": {"nodes": ["spark-0", "spark-1", "spark-2", "spark-3"], "check_nvme_wear": true, '
        '"min_mem_available_gib": 8.0, "active_model": "ergo-exl3-high-iq"}}}]}',
    ),
]


def cmd_embed(cache_dir: str):
    out_bin = os.path.join(cache_dir, "embed_rows.bin")
    if os.path.exists(out_bin):
        print(f"[embed] Already exists: {out_bin} ({os.path.getsize(out_bin)/1e6:.2f} MB)")
        return
    tok_path = os.path.join(cache_dir, "uncensored", "tokenizer.json")
    bpe = SimpleErgoBPE(tok_path)
    all_ids, seg_ids, prompt_meta = [], [], []
    for sidx, (name, text) in enumerate(PROMPTS):
        ids = [bpe.bos_id] + bpe.encode(text)
        prompt_meta.append({"seg": sidx, "name": name, "len": len(ids)})
        all_ids.extend(ids)
        seg_ids.extend([sidx] * len(ids))
        print(f"  seg {sidx} ({name}): {len(ids)} tokens")
    T = len(all_ids)
    uniq_ids = sorted(set(all_ids))
    print(f"[embed] Fetching {len(uniq_ids)} unique F32 rows ({len(uniq_ids)*32.8/1000:.2f} MB) via Keep-Alive...", flush=True)

    client = KeepAliveRangeClient(f"{BASE_UNC}/model-00001-of-00065.safetensors")
    base_off, hdr = client.fetch_st_header()
    emb_base = base_off + hdr["tok_embeddings.weight"]["data_offsets"][0]
    row_bytes = 8192 * 4

    row_cache = {}
    t0 = time.time()

    def _get(tid):
        off = emb_base + tid * row_bytes
        return tid, client.get_range(off, off + row_bytes - 1)

    with ThreadPoolExecutor(max_workers=6) as ex:
        for idx, (tid, buf) in enumerate(ex.map(_get, uniq_ids), 1):
            row_cache[tid] = buf
            if idx % 50 == 0 or idx == len(uniq_ids):
                print(f"  rows {idx}/{len(uniq_ids)} ({time.time()-t0:.1f}s)", flush=True)

    with open(out_bin + ".tmp", "wb") as f:
        f.write(struct.pack("<iii", T, 8192, 1))
        for tid in all_ids:
            f.write(row_cache[tid])
        f.write(struct.pack(f"<{T}i", *seg_ids))
    os.replace(out_bin + ".tmp", out_bin)
    with open(os.path.join(cache_dir, "prompts_meta.json"), "w") as f:
        json.dump({"T": T, "unique": len(uniq_ids), "prompts": prompt_meta, "token_ids": all_ids}, f, indent=2)
    print(f"[embed] Wrote {out_bin} ({os.path.getsize(out_bin)/1e6:.2f} MB)")


def cmd_l0_wo_bf16(cache_dir: str):
    out_path = os.path.join(cache_dir, "uncensored", "l0_wo_bf16.safetensors")
    if os.path.exists(out_path):
        print(f"[l0-wo] Already exists: {out_path}")
        return
    client = KeepAliveRangeClient(f"{BASE_UNC}/model-00002-of-00065.safetensors")
    base_off, hdr = client.fetch_st_header()
    k = "layers.0.attention.wo.weight"
    v = hdr[k]
    b0, b1 = v["data_offsets"]
    print(f"[l0-wo] Fetching {k} ({(b1-b0)/1e6:.1f} MB)...", flush=True)
    buf = client.get_range_parallel(base_off + b0, base_off + b1 - 1, chunk_mb=8, workers=4)
    write_safetensors(out_path, {k: (v["dtype"], v["shape"], buf)})
    print(f"[l0-wo] Wrote {out_path}")


def cmd_l1_exl3_nonrouted(cache_dir: str):
    out_path = os.path.join(cache_dir, "exl3-3.25", "l1_exl3_nonrouted.safetensors")
    if os.path.exists(out_path):
        print(f"[l1-exl3-nr] Already exists: {out_path}")
        return
    client = KeepAliveRangeClient(f"{BASE_EXL3}/layer-001.safetensors")
    base_off, hdr = client.fetch_st_header()
    tensors = {}
    tot_mb = 0.0
    keys = [
        k for k in sorted(hdr.keys())
        if k != "__metadata__"
        and ".feed_forward.up_proj." not in k
        and ".feed_forward.down_proj." not in k
    ]
    print(f"[l1-exl3-nr] Fetching {len(keys)} non-routed L1 EXL3 tensors...", flush=True)
    for k in keys:
        v = hdr[k]
        b0, b1 = v["data_offsets"]
        sz = b1 - b0
        tot_mb += sz / 1e6
        if sz >= 1_000_000:
            print(f"  {k:55s} {sz/1e6:6.2f} MB", flush=True)
        buf = client.get_range_parallel(base_off + b0, base_off + b1 - 1, chunk_mb=8, workers=4) if sz > 0 else b""
        tensors[k] = (v["dtype"], v["shape"], buf)
    write_safetensors(out_path, tensors)
    print(f"[l1-exl3-nr] Wrote {out_path} ({tot_mb:.1f} MB)")


def cmd_fidelity(cache_dir: str, layer: int, expert: int):
    fdir = os.path.join(cache_dir, "fidelity_samples")
    os.makedirs(fdir, exist_ok=True)
    shard_num = layer + 2
    shard_name = f"model-{shard_num:05d}-of-00065.safetensors"
    exl_name = f"layer-{layer:03d}.safetensors"
    tag = f"L{layer}_e{expert}"

    p_bf = os.path.join(fdir, f"{tag}_bf16.safetensors")
    if not os.path.exists(p_bf):
        c = KeepAliveRangeClient(f"{BASE_BF16}/{shard_name}")
        base_off, hdr = c.fetch_st_header()
        tensors = {}
        for proj in ("up_proj", "down_proj"):
            k = f"layers.{layer}.feed_forward.{proj}"
            v = hdr[k]
            sh = v["shape"]
            exp_bytes = sh[1] * sh[2] * 2
            off = base_off + v["data_offsets"][0] + expert * exp_bytes
            print(f"  [BF16] {tag} {proj} {sh[1:]} ({exp_bytes/1e6:.1f} MB)...", flush=True)
            buf = c.get_range_parallel(off, off + exp_bytes - 1, chunk_mb=8, workers=4)
            tensors[proj] = (v["dtype"], sh[1:], buf)
        write_safetensors(p_bf, tensors)

    p_mx = os.path.join(fdir, f"{tag}_mxfp4.safetensors")
    if not os.path.exists(p_mx):
        c = KeepAliveRangeClient(f"{BASE_UNC}/{shard_name}")
        base_off, hdr = c.fetch_st_header()
        tensors = {}
        for proj in ("up_proj", "up_proj_scale", "down_proj", "down_proj_scale"):
            k = f"layers.{layer}.feed_forward.{proj}"
            v = hdr[k]
            sh = v["shape"]
            exp_bytes = sh[1] * sh[2]
            off = base_off + v["data_offsets"][0] + expert * exp_bytes
            print(f"  [MXFP4] {tag} {proj} {sh[1:]} ({exp_bytes/1e6:.2f} MB)...", flush=True)
            buf = c.get_range_parallel(off, off + exp_bytes - 1, chunk_mb=8, workers=4)
            tensors[proj] = (v["dtype"], [1, sh[1], sh[2]], buf)
        write_safetensors(p_mx, tensors)

    p_ex = os.path.join(fdir, f"{tag}_exl3.safetensors")
    if not os.path.exists(p_ex):
        c = KeepAliveRangeClient(f"{BASE_EXL3}/{exl_name}")
        base_off, hdr = c.fetch_st_header()
        tensors = {}
        for proj in ("up_proj", "down_proj"):
            for part in ("trellis", "suh", "svh", "mul1"):
                k = f"layers.{layer}.feed_forward.{proj}.{expert}.{part}"
                v = hdr[k]
                b0, b1 = v["data_offsets"]
                sz = b1 - b0
                if sz >= 1_000_000:
                    print(f"  [EXL3] {tag} {proj}.{part} {v['shape']} ({sz/1e6:.2f} MB)...", flush=True)
                buf = c.get_range_parallel(base_off + b0, base_off + b1 - 1, chunk_mb=8, workers=4) if sz > 0 else b""
                tensors[f"{proj}.{part}"] = (v["dtype"], v["shape"], buf)
        write_safetensors(p_ex, tensors)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["embed", "l0-wo", "l1-exl3-nr", "fidelity"])
    ap.add_argument("--cache", default="/workspace/.cache/ergo-phase0")
    ap.add_argument("--layer", type=int, default=1)
    ap.add_argument("--expert", type=int, default=0)
    args = ap.parse_args()
    if args.cmd == "embed":
        cmd_embed(args.cache)
    elif args.cmd == "l0-wo":
        cmd_l0_wo_bf16(args.cache)
    elif args.cmd == "l1-exl3-nr":
        cmd_l1_exl3_nonrouted(args.cache)
    elif args.cmd == "fidelity":
        cmd_fidelity(args.cache, args.layer, args.expert)


if __name__ == "__main__":
    main()
