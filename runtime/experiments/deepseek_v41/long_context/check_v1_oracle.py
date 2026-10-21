"""Gate the V4.1 long-context kernels on V1's official-reference layer oracles.

V1 (`runtime/experiments/deepseek_v41/official_reference/reference.py --dump-layers all
--detail --record-scores`) writes, per layer and decode row, the official inputs and outputs of the
Indexer and of sparse_attn. This script feeds those inputs to the Mirage kernels
(libmirage_deepseek_v41_long_context.so, ctypes) and requires exact equality of:
  partial   rank{r}_index_score_partial  == mirage_v41_indexer_partial_scores (each rank)
  scores    index_score (all-reduced)    == mirage_v41_indexer_scores (both ranks fused)
  blocks    L20 candidate_blocks         == mirage_v41_candidate_blocks
  indices   the official index list      == mirage_v41_index_topk + mirage_v41_attention_list
            (layers 24/28/32/36 from their compact candidate scores)
  attention rank{r}_sparse_out           == mirage_v41_sparse_attention (the CSA2 twin) over the
            window ring + compressed rows rebuilt from injected_state and the emitted rows,
            addressed through Mirage's own list (window slots + translated compressed rows)
The runs must use the pinned library (`*-ridx`, contract R-idx) and the owner index-key policy
(R-own); `*-einsum` runs are reported only (the official einsum differs from R-idx at some c).

World N (receipt ``world``, absent = 2; M1's world-N reference, tpn.py): every per-rank role is
read for ranks 0 .. N - 1 (``rank{r}_*``), a rank holds 32 / N index heads and 64 / N attention
heads (sinks [64 r / N, 64 (r + 1) / N)), the partials come from
mirage_v41_indexer_partial_scores_heads(32 / N, ...), the all-reduced scores from
mirage_v41_indexer_scores[_candidates] (N = 2) or mirage_v41_indexer_scores[_candidates]_world
(N = 4: the R4 fold of the four 8-head partials) and the attention from
mirage_v41_sparse_attention_split_heads(64 / N, ...). This is the TP4 attention-side part of G1.

usage: python3 check_v1_oracle.py --library LIB --checkpoint-index INDEX_JSON --shards DIR RUN...
"""

from __future__ import annotations

import argparse
import ctypes
import json
import struct
import sys
from pathlib import Path

import numpy as np
import torch

DEV = "cuda"
DTYPES = {
    "bfloat16": np.uint16,
    "float32": np.float32,
    "int32": np.int32,
    "int64": np.int64,
}
WINDOW = 128


def ratio_of(layer: int) -> int:
    return 0 if layer < 2 else (2 if layer < 20 else 1)


def kv_source(layer: int) -> int:
    return 2 + (layer - 2) // 6 * 6 if layer < 20 else 20


def index_source(layer: int) -> int:
    return kv_source(layer) if layer < 20 else 20 + (layer - 20) // 4 * 4


class Run:
    def __init__(self, path: Path):
        self.path = path
        self.receipt = json.loads((path / "receipt.json").read_text())
        self.roles = self.receipt["roles"]
        self.layers = self.receipt["layers"]

    def role(self, layer: int, name: str):
        key = f"L{layer:02d}/{name}.bin"
        info = self.roles.get(key)
        if info is None:
            return None
        data = np.fromfile(
            self.path / "layers" / f"L{layer:02d}" / f"{name}.bin",
            dtype=DTYPES[info["dtype"]],
        )
        if info["kind"] == "rows":
            if data.size != int(np.prod(info["shape"])):
                # Per-row widths differ (the rank partial scores: c of each row, rows
                # concatenated); split by index_rows.
                widths = self.role(layer, "index_rows").astype(np.int64)
                cuts = np.concatenate([[0], np.cumsum(widths)])
                return [data[cuts[i] : cuts[i + 1]] for i in range(len(widths))]
            return data.reshape(info["shape"])
        offsets = np.fromfile(
            self.path / "layers" / f"L{layer:02d}" / f"{name}.offsets.bin",
            dtype=np.int64,
        )
        shape = list(info["element_shape"])
        return [
            data[offsets[i] : offsets[i + 1]].reshape([-1, *shape])
            for i in range(len(offsets) - 1)
        ]

    def injected(self, layer: int, buffer: str, width: int):
        path = self.path / "injected_state" / f"L{layer:02d}" / f"{buffer}.bin"
        if not path.exists():
            return np.zeros((0, width), np.uint16)
        return np.fromfile(path, dtype=np.uint16).reshape(-1, width)


class Lib:
    def __init__(self, path: str):
        self.lib = ctypes.CDLL(path)
        vp, i32, i64, u64 = (
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_longlong,
            ctypes.c_ulonglong,
        )
        sig = {
            "mirage_v41_indexer_partial_scores": [
                vp,
                vp,
                i32,
                vp,
                i32,
                i32,
                vp,
                i64,
                i32,
                i32,
                vp,
                i32,
                vp,
            ],
            "mirage_v41_indexer_scores": [
                vp,
                vp,
                vp,
                vp,
                i32,
                vp,
                i32,
                i32,
                vp,
                i64,
                i32,
                i32,
                vp,
                i32,
                vp,
            ],
            "mirage_v41_indexer_scores_candidates": [
                vp,
                vp,
                vp,
                vp,
                i32,
                vp,
                i32,
                i32,
                vp,
                i64,
                vp,
                i32,
                vp,
                i32,
                vp,
                i32,
                vp,
            ],
            "mirage_v41_candidate_blocks": [
                vp,
                i32,
                i32,
                i32,
                i32,
                vp,
                i64,
                vp,
                u64,
                vp,
                i32,
                vp,
                vp,
            ],
            "mirage_v41_index_topk": [
                vp,
                i32,
                vp,
                i32,
                vp,
                i32,
                i32,
                i32,
                vp,
                i64,
                vp,
                u64,
                vp,
                i32,
                vp,
                vp,
            ],
            "mirage_v41_attention_list": [
                vp,
                i32,
                vp,
                i32,
                vp,
                i64,
                i64,
                i64,
                vp,
                i32,
                vp,
                i32,
                vp,
            ],
            "mirage_v41_sparse_attention": [
                vp,
                vp,
                vp,
                vp,
                vp,
                i32,
                i32,
                i32,
                vp,
                u64,
                vp,
            ],
            # World N entries (TP4): leading head count / world.
            "mirage_v41_indexer_partial_scores_heads": [
                i32, vp, vp, i32, vp, i32, i32, vp, i64, i32, i32, vp, i32, vp,
            ],
            "mirage_v41_indexer_scores_world": [
                i32, vp, vp, i32, vp, i32, i32, vp, i64, i32, i32, vp, i32, vp,
            ],
            "mirage_v41_indexer_scores_candidates_world": [
                i32, vp, vp, i32, vp, i32, i32, vp, i64, vp, i32, vp, i32, vp, i32, vp,
            ],
            "mirage_v41_sparse_attention_split_heads": [
                i32, vp, vp, i32, vp, i32, vp, vp, vp, i32, i32, vp, u64, vp,
            ],
        }
        for name, args in sig.items():
            fn = getattr(self.lib, name)
            fn.argtypes = args
            fn.restype = ctypes.c_int
        for name in (
            "mirage_v41_candidate_scratch_bytes",
            "mirage_v41_index_topk_scratch_bytes",
            "mirage_v41_sparse_attention_scratch_bytes",
        ):
            fn = getattr(self.lib, name)
            fn.argtypes = [i32, i32]
            fn.restype = u64

    def __call__(self, name: str, *args):
        status = getattr(self.lib, "mirage_v41_" + name)(*args)
        if status != 0:
            raise RuntimeError(f"mirage_v41_{name} -> cudaError {status}")

    def bytes(self, name: str, a: int, b: int) -> int:
        return int(getattr(self.lib, f"mirage_v41_{name}_scratch_bytes")(a, b))


def dev(array: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(array)).to(DEV)


def ptr(t: torch.Tensor | None):
    return None if t is None else ctypes.c_void_p(t.data_ptr())


def read_sinks(index_json: str, shards: str, layer: int) -> np.ndarray:
    name = f"layers.{layer}.attn.attn_sink"
    shard = json.loads(Path(index_json).read_text())["weight_map"][name]
    with open(Path(shards) / shard, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
        entry = header[name]
        start, end = entry["data_offsets"]
        f.seek(8 + n + start)
        return np.frombuffer(f.read(end - start), dtype=np.float32).copy()


def pointers(tensors) -> ctypes.c_void_p:
    """A device-pointer array (host memory) as the `const void* const*` argument."""
    array = (ctypes.c_void_p * len(tensors))(*[t.data_ptr() for t in tensors])
    return ctypes.cast(array, ctypes.c_void_p)  # keeps `array` alive (ctypes _objects)


def check_run(lib: Lib, run: Path, sinks_of) -> tuple[int, int, list[str]]:
    r = Run(run)
    gated = "ridx" in run.name and r.receipt.get("index_k_policy") == "owner"
    world = int(r.receipt.get("world", 2))
    if world not in (2, 4):
        raise SystemExit(f"{run}: world {world} is not 2 or 4")
    index_heads, heads = 32 // world, 64 // world
    checks, failures, notes = 0, 0, []

    def expect(ok: bool, what: str) -> None:
        nonlocal checks, failures
        checks += 1
        if not ok:
            failures += 1
            notes.append(what)

    positions = {layer: r.role(layer, "positions") for layer in r.layers}
    stale_rows = [0]
    topk_of: dict[int, list[np.ndarray]] = {}
    blocks_of: dict[int, list[torch.Tensor]] = {}
    for layer in r.layers:
        ratio = ratio_of(layer)
        if ratio == 0 or index_source(layer) != layer:
            continue
        owner = kv_source(layer)
        history = r.injected(owner, "attn.indexer.k_cache", 128)
        emitted = r.role(owner, "index_k")
        keys = dev(np.concatenate([history, *emitted]) if emitted else history)
        q = [r.role(layer, f"rank{k}_index_q") for k in range(world)]
        w = [r.role(layer, f"rank{k}_index_weights") for k in range(world)]
        partial = [r.role(layer, f"rank{k}_index_score_partial") for k in range(world)]
        score_ref = r.role(layer, "index_score")
        indices = r.role(layer, "indices")
        rows = r.role(layer, "index_rows")
        topk_of[layer], blocks_of[layer] = [], []
        for i, p in enumerate(positions[layer]):
            p, c = int(p), int(rows[i])
            qd = [dev(q[k][i]) for k in range(world)]
            wd = [dev(w[k][i]) for k in range(world)]
            for k in range(world):
                out = torch.empty(c, dtype=torch.int16, device=DEV)
                lib(
                    "indexer_partial_scores_heads",
                    index_heads,
                    ptr(qd[k]),
                    ptr(wd[k]),
                    1,
                    ptr(keys),
                    c,
                    ratio,
                    None,
                    p,
                    0,
                    c,
                    ptr(out),
                    0,
                    None,
                )
                ref = partial[k][i]
                n = min(len(ref), c)
                expect(
                    np.array_equal(out.cpu().numpy()[:n].view(np.uint16), ref[:n]),
                    f"L{layer} p={p} rank{k} partial",
                )
            fused = torch.empty(c, dtype=torch.int16, device=DEV)
            if world == 2:
                lib(
                    "indexer_scores",
                    ptr(qd[0]),
                    ptr(wd[0]),
                    ptr(qd[1]),
                    ptr(wd[1]),
                    1,
                    ptr(keys),
                    c,
                    ratio,
                    None,
                    p,
                    0,
                    c,
                    ptr(fused),
                    0,
                    None,
                )
            else:
                lib("indexer_scores_world", world, pointers(qd), pointers(wd), 1, ptr(keys), c,
                    ratio, None, p, 0, c, ptr(fused), 0, None)
            if score_ref is not None and len(score_ref[i]):
                expect(
                    np.array_equal(fused.cpu().numpy().view(np.uint16), score_ref[i]),
                    f"L{layer} p={p} scores",
                )
            scratch_t = torch.empty(
                lib.bytes("index_topk", 1, c), dtype=torch.uint8, device=DEV
            )
            topk = torch.empty(512, dtype=torch.int32, device=DEV)
            count = torch.empty(1, dtype=torch.int32, device=DEV)
            if layer == 20:
                scratch_c = torch.empty(
                    lib.bytes("candidate", 1, c), dtype=torch.uint8, device=DEV
                )
                blocks = torch.empty(2048, dtype=torch.int32, device=DEV)
                nblocks = torch.empty(1, dtype=torch.int32, device=DEV)
                lib(
                    "candidate_blocks",
                    ptr(fused),
                    c,
                    1,
                    c,
                    1,
                    None,
                    p,
                    ptr(scratch_c),
                    scratch_c.numel(),
                    ptr(blocks),
                    2048,
                    ptr(nblocks),
                    None,
                )
                ref = r.role(20, "candidate_blocks")
                if ref is not None:
                    got = blocks[: int(nblocks.item())].cpu().numpy()
                    expect(
                        np.array_equal(got, ref[i][ref[i] >= 0]),
                        f"L20 p={p} candidate blocks",
                    )
                blocks_of[20].append((blocks, nblocks))
                lib(
                    "index_topk",
                    ptr(fused),
                    c,
                    None,
                    0,
                    None,
                    1,
                    c,
                    1,
                    None,
                    p,
                    ptr(scratch_t),
                    scratch_t.numel(),
                    ptr(topk),
                    512,
                    ptr(count),
                    None,
                )
            elif layer > 20:
                blocks, nblocks = blocks_of[20][i]
                compact = torch.empty(2048 * 8, dtype=torch.int16, device=DEV)
                if world == 2:
                    lib(
                        "indexer_scores_candidates",
                        ptr(qd[0]),
                        ptr(wd[0]),
                        ptr(qd[1]),
                        ptr(wd[1]),
                        1,
                        ptr(keys),
                        c,
                        1,
                        None,
                        p,
                        ptr(blocks),
                        2048,
                        ptr(nblocks),
                        2048,
                        ptr(compact),
                        2048 * 8,
                        None,
                    )
                else:
                    lib("indexer_scores_candidates_world", world, pointers(qd), pointers(wd), 1,
                        ptr(keys), c, 1, None, p, ptr(blocks), 2048, ptr(nblocks), 2048,
                        ptr(compact), 2048 * 8, None)
                lib(
                    "index_topk",
                    ptr(compact),
                    2048 * 8,
                    ptr(blocks),
                    2048,
                    ptr(nblocks),
                    1,
                    c,
                    1,
                    None,
                    p,
                    ptr(scratch_t),
                    scratch_t.numel(),
                    ptr(topk),
                    512,
                    ptr(count),
                    None,
                )
            else:
                lib(
                    "index_topk",
                    ptr(fused),
                    c,
                    None,
                    0,
                    None,
                    1,
                    c,
                    ratio,
                    None,
                    p,
                    ptr(scratch_t),
                    scratch_t.numel(),
                    ptr(topk),
                    512,
                    ptr(count),
                    None,
                )
            got = topk[: int(count.item())].cpu().numpy()
            n_window, n_compressed = int(indices[i][0]), int(indices[i][1])
            expect(
                np.array_equal(
                    got, indices[i][2 + n_window : 2 + n_window + n_compressed]
                ),
                f"L{layer} p={p} top-k",
            )
            topk_of[layer].append(got)
    # Attention. (1) kernel: the twin on V1's gathered rows (attended_kv; the -1
    # entries of the list at their official places) gives rank{r}_sparse_out;
    # (2) addressing: the Mirage list over the rebuilt per-rank state gathers the
    # same rows; (3) end to end where (2) is complete. V1's injected window ring is
    # the ring after its steps: slots overwritten by its later steps are excluded
    # from (2)/(3) and reported.
    for layer in r.layers:
        ratio = ratio_of(layer)
        if ratio and index_source(layer) not in topk_of:
            continue
        q = [r.role(layer, f"rank{k}_q") for k in range(world)]
        out_ref = [r.role(layer, f"rank{k}_sparse_out") for k in range(world)]
        attended = r.role(layer, "attended_kv")
        if q[0] is None or out_ref[0] is None or attended is None:
            continue
        sinks = sinks_of(layer)
        ring = r.injected(layer, "attn.window_kv_cache", 512).copy()
        window_kv = r.role(layer, "window_kv")
        if ratio:
            src = kv_source(layer)
            emitted = r.role(src, "compressed_kv")
            compressed = np.concatenate(
                [r.injected(src, "attn.compress_kv_cache", 512), *emitted]
            )
        else:
            compressed = np.zeros((0, 512), np.uint16)
        indices = r.role(layer, "indices")
        run_positions = [int(x) for x in positions[layer]]
        scratch = torch.empty(
            lib.bytes("sparse_attention", 1, 640), dtype=torch.uint8, device=DEV
        )

        def attend(kv, lst, k, i, sinks=sinks, q=q, scratch=scratch):
            kvd = dev(kv)
            ld = torch.from_numpy(np.ascontiguousarray(lst, dtype=np.int32)).to(DEV)
            sink = torch.from_numpy(sinks[heads * k : heads * k + heads]).to(DEV)
            out = torch.empty(heads * 512, dtype=torch.int16, device=DEV)
            # One KV base: every row is a "window" row (split = n, no compressed base).
            lib(
                "sparse_attention_split_heads",
                heads,
                ptr(sink),
                ptr(kvd),
                kvd.shape[0],
                None,
                0,
                ptr(out),
                ptr(dev(q[k][i])),
                ptr(ld),
                len(lst),
                1,
                ptr(scratch),
                scratch.numel(),
                None,
            )
            return out.cpu().numpy().view(np.uint16)

        for i, p in enumerate(run_positions):
            ring[p % WINDOW] = window_kv[i]
            if ratio:
                sel = torch.from_numpy(
                    topk_of[index_source(layer)][i].astype(np.int32)
                ).to(DEV)
                count = torch.tensor([sel.numel()], dtype=torch.int32, device=DEV)
            lst = torch.empty(640, dtype=torch.int32, device=DEV)
            length = torch.empty(1, dtype=torch.int32, device=DEV)
            lib(
                "attention_list",
                ptr(sel) if ratio else None,
                512,
                ptr(count) if ratio else None,
                1,
                None,
                p,
                0,
                WINDOW,
                ptr(lst),
                640,
                ptr(length),
                0,
                None,
            )
            mine = lst[: int(length.item())].cpu().numpy()
            # Official list as positions: window positions, then compressed ids.
            n_window, n_compressed = int(indices[i][0]), int(indices[i][1])
            window_pos = indices[i][2 : 2 + n_window]
            slots = mine[:WINDOW] if p else mine[:1]
            slot_pos = np.array(
                [p - ((p - s) % WINDOW) if s >= 0 else -1 for s in slots]
            )
            expect(
                np.array_equal(slot_pos[slot_pos >= 0], window_pos[window_pos >= 0]),
                f"L{layer} p={p} window",
            )
            expect(
                np.array_equal(
                    mine[len(slots) :] - WINDOW,
                    indices[i][2 + n_window : 2 + n_window + n_compressed],
                ),
                f"L{layer} p={p} list",
            )
            valid = mine >= 0
            official_rows = np.full(len(mine), -1, np.int32)
            official_rows[valid] = np.arange(int(valid.sum()), dtype=np.int32)
            for k in range(world):  # (1)
                expect(
                    np.array_equal(
                        attend(attended[i], official_rows, k, i),
                        out_ref[k][i].reshape(-1),
                    ),
                    f"L{layer} p={p} rank{k} attention (V1 rows)",
                )
            state = np.concatenate([ring, compressed])
            later = {x % WINDOW for x in run_positions[i + 1 :]}
            stale = np.array(
                [0 <= m < WINDOW and int(m) in later for m in mine[valid]], dtype=bool
            )
            same = (state[mine[valid]] == attended[i]).all(axis=1)
            expect(bool(np.all(same | stale)), f"L{layer} p={p} gathered rows")
            stale_rows[0] += int((~same & stale).sum())
            if bool(np.all(same)):  # (3): every gathered row is the reference's
                for k in range(world):
                    expect(
                        np.array_equal(
                            attend(state, mine, k, i), out_ref[k][i].reshape(-1)
                        ),
                        f"L{layer} p={p} rank{k} attention (Mirage state)",
                    )
    torch.cuda.synchronize()
    if stale_rows[0]:
        notes.append(
            f"note: {stale_rows[0]} window rows skipped (V1 injected ring holds later steps)"
        )
    return checks, failures, notes if gated else [f"(reported only) {x}" for x in notes]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--library", required=True)
    ap.add_argument("--checkpoint-index", required=True)
    ap.add_argument("--shards", required=True)
    ap.add_argument("runs", nargs="+")
    args = ap.parse_args()
    lib = Lib(args.library)
    cache: dict[int, np.ndarray] = {}

    def sinks_of(layer: int) -> np.ndarray:
        if layer not in cache:
            cache[layer] = read_sinks(args.checkpoint_index, args.shards, layer)
        return cache[layer]

    bad = 0
    for run in args.runs:
        path = Path(run)
        gated = "ridx" in path.name
        checks, failures, notes = check_run(lib, path, sinks_of)
        status = "PASS" if failures == 0 else ("FAIL" if gated else "differs")
        print(
            f"{path.name}: {checks} checks, {failures} mismatches -> {status}",
            flush=True,
        )
        for note in notes[:12]:
            print("   ", note)
        bad += failures if gated else 0
    print("PASSED" if bad == 0 else f"FAILED ({bad})")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
