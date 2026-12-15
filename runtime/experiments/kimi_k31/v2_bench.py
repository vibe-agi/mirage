"""4-rank V2 Kimi K3.1 Pro accuracy and performance benchmark harness.

Launches `k31_v2` across 4 ranks, performs the dual-ring RoCE handshake,
verifies greedy AR vs DFlash2 token-for-token equivalence and 21.8K
Needle-in-a-Haystack retrieval, and measures:
  - 2,048-token cold prefill (tok/s, TTFT)
  - 21,832-token cold NiH prefill (tok/s, TTFT, 3-needle passkey check)
  - Short-context pure AR and DFlash2 decode (code + Chinese)
  - Full 1M-context (1,048,000) pure AR and DFlash2 decode
  - Per-rank MemAvailable and board temperature
"""

from __future__ import annotations

import argparse
import json
import math
import random
import shlex
import struct
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from chat import Prompt  # noqa: E402
from tokenizer import END, EOS, Tokenizer  # noqa: E402
from worker_pipe import WorkerError, WorkerPipe  # noqa: E402

WORLD = 4


def _ssh_opts(root: str) -> list[str]:
    known = Path(root) / "stage_hosts"
    opts = [
        "-o",
        "BatchMode=yes",
        "-o",
        "ConnectTimeout=10",
    ]
    if known.is_file():
        opts += ["-o", f"UserKnownHostsFile={known}", "-o", "StrictHostKeyChecking=yes"]
    return opts


def _remote_cmd(host: str, root: str, args: list[str]) -> list[str]:
    if host == "-":
        return args
    cmd = f"cd {shlex.quote(root)} && exec " + " ".join(shlex.quote(a) for a in args)
    return ["ssh", "-T", *_ssh_opts(root), "--", host, cmd]


def _probe_host_stats(host: str, root: str = "") -> dict[str, float]:
    script = (
        "awk '/MemAvailable:/{m=$2/1048576.0} END{printf \"%.2f \", m}' /proc/meminfo; "
        "cat /sys/class/hwmon/hwmon*/temp1_input 2>/dev/null | "
        "awk 'BEGIN{mx=0} $1>mx{mx=$1} END{printf \"%.1f\\n\", mx/1000.0}'"
    )
    if host == "-":
        cmd = ["bash", "-lc", script]
    else:
        cmd = ["ssh", *_ssh_opts(root), "--", host, script]
    out = subprocess.check_output(cmd, text=True, timeout=15).strip().split()
    return {
        "mem_avail_gib": float(out[0]) if len(out) >= 1 else -1.0,
        "temp_c": float(out[1]) if len(out) >= 2 else -1.0,
    }


class V2Cluster:
    def __init__(
        self,
        hosts: list[str],
        root: str,
        binary: str,
        tp4_dir: str,
        col_dir: str,
        capacity: int = 1048576,
        snapshots: int = 3,
        draft: bool = True,
        w8a8: int = 0,
        extra_env: dict[str, str] | None = None,
    ):
        if len(hosts) != WORLD:
            raise ValueError("expected 4 hosts")
        self.hosts = hosts
        self.root = root
        self.capacity = capacity
        self.pipes: list[WorkerPipe] = []
        self.stderr_lines: list[list[str]] = [[] for _ in range(WORLD)]
        self.workers = [ThreadPoolExecutor(max_workers=1) for _ in range(WORLD)]
        self._stderr_threads: list[threading.Thread] = []

        env_kv = [
            "CUDA_CACHE_DISABLE=1",
            "MIRAGE_V41_RDMA_PDL=1",
            "MIRAGE_GLM53_PDL=0",
            f"MIRAGE_K31_PREFILL_W8A8={int(w8a8)}",
        ]
        if extra_env:
            for k, v in extra_env.items():
                env_kv.append(f"{k}={v}")

        try:
            for r, host in enumerate(hosts):
                args = [
                    "env",
                    *env_kv,
                    binary,
                    f"{tp4_dir}/rank{r}",
                    f"{col_dir}/rank{r}",
                    str(r),
                    str(capacity),
                    str(snapshots),
                    str(int(draft)),
                ]
                wp = WorkerPipe(
                    _remote_cmd(host, root, args),
                    cwd=root if host == "-" else None,
                )
                self.pipes.append(wp)
                t = threading.Thread(
                    target=self._drain_stderr, args=(r, wp.p.stderr), daemon=True
                )
                t.start()
                self._stderr_threads.append(t)
            self._handshake()
        except BaseException:
            self.close()
            raise

    def _drain_stderr(self, rank: int, stream) -> None:
        if stream is None:
            return
        try:
            for raw in stream:
                line = raw.decode("utf-8", errors="replace").rstrip()
                self.stderr_lines[rank].append(line)
                if rank == 0 or "fatal" in line.lower() or "READY" in line:
                    print(f"  [stderr r{rank}] {line}", flush=True)
        except Exception:
            pass

    def _handshake(self) -> None:
        # EngineV2 opens two rings (decode_ring, bulk_ring): 3 exchange rounds each = 6 rounds.
        deadline = time.monotonic() + 420
        for ring_idx in range(2):
            for step in range(3):
                data = bytearray()
                for r, wp in enumerate(self.pipes):
                    hdr = wp.line(deadline).split()
                    if len(hdr) != 2 or hdr[0] != b"link" or not hdr[1].isdigit():
                        raise WorkerError(
                            f"rank {r} bad handshake ring={ring_idx} step={step}: {hdr!r}"
                        )
                    sz = int(hdr[1])
                    if sz > 65536 or (sz == 0) != (step == 2):
                        raise WorkerError(f"rank {r} bad handshake size={sz}")
                    data.extend(struct.pack("<I", sz))
                    if sz:
                        data.extend(wp.read(sz, deadline))
                for wp in self.pipes:
                    wp.send(data, deadline)
        # Wait for initial `ok 0 ...` after startup CUDA Graph capture
        for r, wp in enumerate(self.pipes):
            self._read_reply(wp, deadline, rank=r)

    def _read_reply(
        self, wp: WorkerPipe, deadline: float, rank: int = 0
    ) -> tuple[int, list[int], float, int, int, int]:
        line = wp.line(deadline).decode("utf-8", errors="replace").strip()
        parts = line.split()
        if len(parts) < 7 or parts[0] != "ok":
            raise WorkerError(f"rank {rank} unexpected reply: {line!r}")
        pos = int(parts[1])
        cnt = int(parts[2])
        ms = float(parts[3])
        rounds = int(parts[4])
        prop = int(parts[5])
        acc = int(parts[6])
        ids: list[int] = []
        if cnt:
            raw = wp.read(cnt * 4, deadline)
            ids = list(struct.unpack(f"<{cnt}i", raw))
        return pos, ids, ms, rounds, prop, acc

    def call_all(
        self, cmd: str, payload: bytes = b"", timeout: float = 300.0
    ) -> tuple[int, list[int], float, int, int, int]:
        deadline = time.monotonic() + timeout
        msg = (cmd + "\n").encode() + payload

        def _one(r: int, wp: WorkerPipe):
            wp.send(msg, deadline)
            return self._read_reply(wp, deadline, rank=r)

        futs = [w.submit(_one, r, wp) for r, (w, wp) in enumerate(zip(self.workers, self.pipes))]
        results = [f.result() for f in futs]
        pos0, ids0, ms0, rd0, pr0, ac0 = results[0]
        # F returns the full FP32 head on rank 0 only. Keep the raw bits to
        # compare repeated prefills without tolerance or NaN normalization.
        expected = [] if cmd.startswith("F ") else ids0
        for r in range(1, WORLD):
            if results[r][0] != pos0 or results[r][1] != expected:
                raise WorkerError(
                    f"rank {r} diverged from rank 0: pos={results[r][0]} vs {pos0}, "
                    f"len={len(results[r][1])} vs {len(ids0)}"
                )
        max_ms = max(res[2] for res in results)
        return pos0, ids0, max_ms, rd0, pr0, ac0

    def reset(self) -> None:
        self.call_all("R", timeout=60.0)

    def save_snap(self, slot: int) -> None:
        self.call_all(f"S {slot}", timeout=60.0)

    def load_snap(self, slot: int) -> None:
        self.call_all(f"L {slot}", timeout=60.0)

    def fill_synthetic(self, pos: int) -> None:
        self.call_all(f"Z {pos}", timeout=180.0)

    def prefill(
        self, pos: int, ids: list[int], logits: bool = True, chunk_sz: int = 1024
    ) -> tuple[int, int, float, float]:
        op = "G" if logits else "P"
        payload = struct.pack(f"<{len(ids)}i", *ids)
        t0 = time.monotonic()
        new_pos, out_ids, eng_ms, _, _, _ = self.call_all(
            f"{op} {pos} {len(ids)} {chunk_sz}", payload, timeout=600.0
        )
        wall_ms = (time.monotonic() - t0) * 1000.0
        return new_pos, (out_ids[0] if out_ids else -1), eng_ms, wall_ms

    def decode_ar(
        self, first_tok: int, steps: int, eos_id: int = END
    ) -> tuple[list[int], float, float]:
        t0 = time.monotonic()
        _, ids, eng_ms, _, _, _ = self.call_all(
            f"A {first_tok} {steps} {eos_id}", timeout=300.0
        )
        wall_ms = (time.monotonic() - t0) * 1000.0
        return ids, eng_ms, wall_ms

    def decode_spec(
        self, first_tok: int, max_tokens: int, eos_id: int = END
    ) -> tuple[list[int], float, float, int, int, int]:
        t0 = time.monotonic()
        _, ids, eng_ms, rounds, prop, acc = self.call_all(
            f"M {first_tok} {max_tokens} {eos_id}", timeout=300.0
        )
        wall_ms = (time.monotonic() - t0) * 1000.0
        return ids, eng_ms, wall_ms, rounds, prop, acc

    def close(self) -> None:
        for wp in self.pipes:
            try:
                wp.send(b"Q\n", time.monotonic() + 2.0)
            except Exception:
                pass
        for wp in self.pipes:
            try:
                wp.close()
            except Exception:
                pass
        for w in self.workers:
            w.shutdown(wait=False)


def decode_tokens(tok: Tokenizer, ids: list[int]) -> str:
    buf = bytearray()
    for tid in ids:
        if 0 <= tid < len(tok.pieces):
            buf.extend(tok.pieces[tid])
        elif tid in (END, EOS):
            break
    return buf.decode("utf-8", errors="replace")


def build_exact_prompt(tok: Tokenizer, target_tokens: int, seed: int = 816) -> tuple[list[int], str]:
    rng = random.Random(seed)
    n_rows = max(400, target_tokens // 6)
    rows = [(f"warehouse_{i:04d}", rng.randrange(1000000, 9999999)) for i in range(n_rows)]
    start = (
        "Read the following inventory records. Return only the numbers for the three IDs "
        "requested after the records, in the specified order, separated by spaces.\n"
    )

    def _make(count: int, extra: str = ""):
        i0 = max(2, count // 20)
        i1 = max(i0 + 1, count // 2)
        i2 = max(i1 + 1, (count * 92) // 100)
        idxs = [i0, i1, i2]
        wanted = " ".join(str(rows[i][1]) for i in idxs)
        end = (
            "\nFind "
            + ", ".join(rows[i][0] for i in idxs)
            + ". No explanation. Output numbers only."
        )
        text = start + "".join(f"{k} -> {v}\n" for k, v in rows[:count]) + extra + end
        ids = Prompt(tok, {"messages": [{"role": "user", "content": text}]}).ids
        return ids, wanted

    lo, hi = 20, n_rows
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if len(_make(mid)[0]) <= target_tokens:
            lo = mid
        else:
            hi = mid

    # Numeric suffixes can add two tokens at a time. Never silently report a
    # shorter measurement as the target size.
    for pad in (" note", " x", " 0"):
        for extra_n in range(96):
            ids, wanted = _make(lo, pad * extra_n)
            if len(ids) == target_tokens:
                return ids, wanted
            if len(ids) > target_tokens:
                break
    raise ValueError(f"cannot construct a {target_tokens}-token retrieval prompt")


def check_repeated_prefill(clu, ids, repeats, chunk_sz):
    """Stress DSA beyond its dense window. Matching the winner alone can hide a race."""
    from pipeline import VOCAB

    reference = None
    for attempt in range(repeats):
        clu.reset()
        pos = 0
        while pos < len(ids) - 1:
            end = min(len(ids) - 1, pos + chunk_sz)
            pos, _, _, _ = clu.prefill(pos, ids[pos:end], logits=False, chunk_sz=chunk_sz)
            if pos != end:
                raise WorkerError("short cold prefill")
        pos, bits, *_ = clu.call_all(f"F {pos} 1 {chunk_sz}", struct.pack("<i", ids[-1]))
        if pos != len(ids) or len(bits) != VOCAB:
            raise WorkerError("bad cold logit reply")
        raw = struct.pack(f"<{VOCAB}i", *bits)
        if not all(map(math.isfinite, struct.unpack(f"<{VOCAB}f", raw))):
            raise FloatingPointError("non-finite cold logits")
        if reference is not None and raw != reference:
            raise RuntimeError(f"cold logits changed on repetition {attempt + 1}")
        reference = raw
    print(f"[REPEAT] {repeats} cold passes at {len(ids)} tokens matched all {VOCAB} logits", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--hosts", nargs=4, required=True, help="4 SSH hosts (or '-' for local rank 0)")
    ap.add_argument("--root", required=True, help="Remote runtime root directory")
    ap.add_argument("--binary", default="./experiments/kimi_k31/k31_v2")
    ap.add_argument("--tp4-dir", default="tp4")
    ap.add_argument("--col-dir", default="tp4_v2_col")
    ap.add_argument("--raw-dir", required=True, help="Local path to raw/ containing tiktoken.model")
    ap.add_argument("--capacity", type=int, default=1048576)
    ap.add_argument("--chunk-sz", type=int, default=4096)
    ap.add_argument("--w8a8", type=int, default=0)
    ap.add_argument("--skip-1m", action="store_true")
    ap.add_argument("--skip-21k", action="store_true")
    ap.add_argument("--repeat-cold", type=int, default=0, metavar="N",
                    help="only compare all logits across N cold passes with a non-aligned tail")
    ap.add_argument("--profile-only", action="store_true")
    ap.add_argument("--also-profile", action="store_true")
    ap.add_argument("--decode-steps", type=int, default=128)
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()

    if args.chunk_sz <= 0:
        ap.error("chunk size must be positive")
    if args.repeat_cold and (args.repeat_cold < 2 or args.capacity < 10674):
        ap.error("--repeat-cold requires N >= 2 and capacity >= 10674")
    tok = Tokenizer(args.raw_dir)
    report: dict[str, object] = {
        "capacity": args.capacity,
        "chunk_sz": args.chunk_sz,
        "w8a8": args.w8a8,
    }

    print(f"=== Launching k31_v2 (cap={args.capacity}, w8a8={args.w8a8}, chunk={args.chunk_sz}) ===", flush=True)
    t_boot = time.monotonic()
    clu = V2Cluster(
        hosts=args.hosts,
        root=args.root,
        binary=args.binary,
        tp4_dir=args.tp4_dir,
        col_dir=args.col_dir,
        capacity=args.capacity,
        snapshots=3,
        draft=True,
        w8a8=args.w8a8,
    )
    boot_s = time.monotonic() - t_boot
    report["boot_s"] = round(boot_s, 2)
    print(f"=== Engine READY in {boot_s:.1f}s ===", flush=True)

    try:
        stats_ready = [_probe_host_stats(h, args.root) for h in args.hosts]
        report["host_stats_ready"] = stats_ready
        print("Host stats after load:", json.dumps(stats_ready), flush=True)

        if args.repeat_cold:
            # Two full 4K commands plus 2,481 rows in the sparse-attention path.
            ids, _ = build_exact_prompt(tok, 10674)
            check_repeated_prefill(clu, ids, args.repeat_cold, args.chunk_sz)
            return 0

        if args.profile_only:
            # Verify Fib AR vs SPEC exact parity first!
            fib_prompt = (
                "Write a clean Python function fib(n) that returns the nth Fibonacci number "
                "using dynamic programming, with type hints and 3 assert tests."
            )
            fib_ids = Prompt(tok, {"messages": [{"role": "user", "content": fib_prompt}]}).ids
            clu.reset()
            _, f_ar, _, _ = clu.prefill(0, fib_ids, logits=True, chunk_sz=args.chunk_sz)
            ar_t, ar_ms, _ = clu.decode_ar(f_ar, 128)
            clu.reset()
            _, f_sp, _, _ = clu.prefill(0, fib_ids, logits=True, chunk_sz=args.chunk_sz)
            sp_t, sp_ms, _, rd, pr, ac = clu.decode_spec(f_sp, 128)
            exact = f_ar == f_sp and ar_t == sp_t
            print(
                f"[PARITY] fib AR={len(ar_t)/(ar_ms/1e3):.2f} SPEC={len(sp_t)/(sp_ms/1e3):.2f} "
                f"({ac}/{pr}) exact={exact}",
                flush=True,
            )
            for m, p in [(0, 0), (99, 64), (99, 1048000), (1, 64), (1, 1048000), (5, 64), (5, 1048000), (args.chunk_sz, 0), (args.chunk_sz, 16384)]:
                clu.call_all(f"T {m} {p}", timeout=180.0)
            return int(not exact)

        # Warmup 1 tiny request
        warm_ids = Prompt(tok, {"messages": [{"role": "user", "content": "Say OK."}]}).ids
        clu.reset()
        _, t0_id, _, _ = clu.prefill(0, warm_ids, logits=True, chunk_sz=args.chunk_sz)
        clu.decode_ar(t0_id, 4)
        clu.reset()
        _, t0_id, _, _ = clu.prefill(0, warm_ids, logits=True, chunk_sz=args.chunk_sz)
        clu.decode_spec(t0_id, 8)

        # 1. Python Fibonacci (AR vs DFlash2 parity + speed)
        fib_prompt = (
            "Write a clean Python function fib(n) that returns the nth Fibonacci number "
            "using dynamic programming, with type hints and 3 assert tests."
        )
        fib_ids = Prompt(tok, {"messages": [{"role": "user", "content": fib_prompt}]}).ids
        clu.reset()
        _, first_ar, pf_ms, pf_wall = clu.prefill(0, fib_ids, logits=True, chunk_sz=args.chunk_sz)
        clu.save_snap(0)
        ar_toks, ar_ms, _ = clu.decode_ar(first_ar, args.decode_steps)
        ar_full = [first_ar] + ar_toks
        ar_tps = len(ar_toks) / (ar_ms / 1000.0) if ar_ms > 0 else 0.0

        clu.load_snap(0)
        sp_toks, sp_ms, _, sp_rounds, sp_prop, sp_acc = clu.decode_spec(first_ar, args.decode_steps)
        sp_full = [first_ar] + sp_toks
        sp_tps = len(sp_toks) / (sp_ms / 1000.0) if sp_ms > 0 else 0.0
        n_cmp = min(len(ar_full), len(sp_full))
        fib_exact = ar_full == sp_full
        fib_text = decode_tokens(tok, ar_full)
        report["fib"] = {
            "prompt_tokens": len(fib_ids),
            "prefill_ms": round(pf_ms, 2),
            "ar_tokens": len(ar_toks),
            "ar_ms": round(ar_ms, 2),
            "ar_tok_s": round(ar_tps, 2),
            "spec_tokens": len(sp_toks),
            "spec_ms": round(sp_ms, 2),
            "spec_tok_s": round(sp_tps, 2),
            "spec_rounds": sp_rounds,
            "spec_proposed": sp_prop,
            "spec_accepted": sp_acc,
            "spec_accept_rate": round(sp_acc / max(1, sp_prop), 4),
            "spec_tok_per_round": round(len(sp_toks) / max(1, sp_rounds), 3),
            "exact_match": fib_exact,
            "preview": fib_text[:240],
        }
        print(
            f"[FIB] prompt={len(fib_ids)} AR={ar_tps:.2f} tok/s ({ar_ms/max(1,len(ar_toks)):.2f} ms/tok) | "
            f"DFlash2={sp_tps:.2f} tok/s ({sp_acc}/{sp_prop}={100*sp_acc/max(1,sp_prop):.1f}%, "
            f"{len(sp_toks)/max(1,sp_rounds):.2f} tok/rd) | exact={fib_exact}",
            flush=True,
        )
        if not fib_exact:
            for idx in range(n_cmp):
                if ar_full[idx] != sp_full[idx]:
                    print(
                        f"  MISMATCH at idx={idx}: AR={ar_full[idx]} vs SPEC={sp_full[idx]}",
                        flush=True,
                    )
                    break

        # 2. Chinese reasoning (AR vs DFlash2 parity + speed)
        zh_prompt = (
            "请用简洁清晰的中文分析：在四机张量并行推理系统中，为什么降低跨机通信频率"
            "并结合CUDA Graph能够显著提升解码吞吐？请分三点说明。"
        )
        zh_ids = Prompt(tok, {"messages": [{"role": "user", "content": zh_prompt}]}).ids
        clu.reset()
        _, z_first_ar, _, _ = clu.prefill(0, zh_ids, logits=True, chunk_sz=args.chunk_sz)
        z_ar, z_ar_ms, _ = clu.decode_ar(z_first_ar, args.decode_steps)
        z_ar_tps = len(z_ar) / (z_ar_ms / 1000.0) if z_ar_ms > 0 else 0.0

        clu.reset()
        _, z_first_sp, _, _ = clu.prefill(0, zh_ids, logits=True, chunk_sz=args.chunk_sz)
        z_sp, z_sp_ms, _, z_rd, z_pr, z_ac = clu.decode_spec(z_first_sp, args.decode_steps)
        z_sp_tps = len(z_sp) / (z_sp_ms / 1000.0) if z_sp_ms > 0 else 0.0
        z_ar_full = [z_first_ar] + z_ar
        z_sp_full = [z_first_sp] + z_sp
        zh_exact = z_ar_full == z_sp_full
        report["zh"] = {
            "prompt_tokens": len(zh_ids),
            "ar_tok_s": round(z_ar_tps, 2),
            "spec_tok_s": round(z_sp_tps, 2),
            "spec_accept_rate": round(z_ac / max(1, z_pr), 4),
            "spec_tok_per_round": round(len(z_sp) / max(1, z_rd), 3),
            "exact_match": zh_exact,
            "preview": decode_tokens(tok, z_ar_full)[:200],
        }
        print(
            f"[ZH ] prompt={len(zh_ids)} AR={z_ar_tps:.2f} tok/s | "
            f"DFlash2={z_sp_tps:.2f} tok/s ({z_ac}/{z_pr}={100*z_ac/max(1,z_pr):.1f}%) | exact={zh_exact}",
            flush=True,
        )

        # 3. Cold 2,048-token prefill
        p2k_ids, p2k_wanted = build_exact_prompt(tok, 2048, seed=2048)
        clu.reset()
        _, p2k_first, p2k_ms, p2k_wall = clu.prefill(
            0, p2k_ids, logits=True, chunk_sz=args.chunk_sz
        )
        p2k_gen, _, _ = clu.decode_ar(p2k_first, 32)
        p2k_text = decode_tokens(tok, [p2k_first] + p2k_gen).strip()
        p2k_tps = len(p2k_ids) / (p2k_ms / 1000.0)
        p2k_pass = all(num in p2k_text for num in p2k_wanted.split())
        report["prefill_2k"] = {
            "tokens": len(p2k_ids),
            "eng_ms": round(p2k_ms, 2),
            "wall_ms": round(p2k_wall, 2),
            "tok_s": round(p2k_tps, 2),
            "wanted": p2k_wanted,
            "got": p2k_text[:120],
            "passkey_ok": p2k_pass,
        }
        print(
            f"[2K ] tokens={len(p2k_ids)} eng={p2k_ms:.1f}ms ({p2k_tps:.1f} tok/s) "
            f"wall={p2k_wall:.1f}ms | passkey={p2k_pass} (wanted={p2k_wanted!r} got={p2k_text[:60]!r})",
            flush=True,
        )

        # 4. Cold 21,832-token retrieval prefill
        if not args.skip_21k and args.capacity >= 22000:
            p21k_ids, p21k_wanted = build_exact_prompt(tok, 21832, seed=21832)
            clu.reset()
            _, p21k_first, p21k_ms, p21k_wall = clu.prefill(
                0, p21k_ids, logits=True, chunk_sz=args.chunk_sz
            )
            p21k_gen, _, _ = clu.decode_ar(p21k_first, 36)
            p21k_text = decode_tokens(tok, [p21k_first] + p21k_gen).strip()
            p21k_tps = len(p21k_ids) / (p21k_ms / 1000.0)
            p21k_pass = all(num in p21k_text for num in p21k_wanted.split())
            report["prefill_21k"] = {
                "tokens": len(p21k_ids),
                "eng_ms": round(p21k_ms, 2),
                "wall_ms": round(p21k_wall, 2),
                "tok_s": round(p21k_tps, 2),
                "wanted": p21k_wanted,
                "got": p21k_text[:120],
                "passkey_ok": p21k_pass,
            }
            print(
                f"[21K] tokens={len(p21k_ids)} eng={p21k_ms:.1f}ms ({p21k_tps:.1f} tok/s) "
                f"wall={p21k_wall:.1f}ms | passkey={p21k_pass} (wanted={p21k_wanted!r} got={p21k_text[:60]!r})",
                flush=True,
            )

        # 5. Full 1M-context (1,048,000) Pure AR & DFlash2 Decode
        if not args.skip_1m and args.capacity >= 1048576:
            target_1m = 1048000
            clu.fill_synthetic(target_1m)
            # Prefill Fibonacci prompt at position 1,048,000 so KDA + DFlash2 + Top-2048 over 1M are all live!
            _, f1m_tok, pf1m_ms, _ = clu.prefill(
                target_1m, fib_ids, logits=True, chunk_sz=args.chunk_sz
            )
            clu.save_snap(0)
            ar1m_toks, ar1m_ms, _ = clu.decode_ar(f1m_tok, 128)
            ar1m_tps = len(ar1m_toks) / (ar1m_ms / 1000.0) if ar1m_ms > 0 else 0.0

            clu.load_snap(0)
            sp1m_toks, sp1m_ms, _, rd1m, pr1m, ac1m = clu.decode_spec(f1m_tok, 128)
            sp1m_tps = len(sp1m_toks) / (sp1m_ms / 1000.0) if sp1m_ms > 0 else 0.0
            exact_1m = ar1m_toks == sp1m_toks
            report["decode_1m"] = {
                "context_pos": target_1m + len(fib_ids),
                "prefill_tail_ms": round(pf1m_ms, 2),
                "ar_tokens": len(ar1m_toks),
                "ar_ms": round(ar1m_ms, 2),
                "ar_ms_per_tok": round(ar1m_ms / max(1, len(ar1m_toks)), 2),
                "ar_tok_s": round(ar1m_tps, 2),
                "spec_tokens": len(sp1m_toks),
                "spec_ms": round(sp1m_ms, 2),
                "spec_tok_s": round(sp1m_tps, 2),
                "spec_rounds": rd1m,
                "spec_accept_rate": round(ac1m / max(1, pr1m), 4),
                "spec_tok_per_round": round(len(sp1m_toks) / max(1, rd1m), 3),
                "exact_match": exact_1m,
            }
            print(
                f"[1M ] pos={target_1m + len(fib_ids)} AR={ar1m_tps:.2f} tok/s "
                f"({ar1m_ms/max(1,len(ar1m_toks)):.2f} ms/tok) | "
                f"DFlash2={sp1m_tps:.2f} tok/s ({ac1m}/{pr1m}={100*ac1m/max(1,pr1m):.1f}%, "
                f"{len(sp1m_toks)/max(1,rd1m):.2f} tok/rd) | exact={exact_1m}",
                flush=True,
            )

        stats_end = [_probe_host_stats(h, args.root) for h in args.hosts]
        report["host_stats_end"] = stats_end
        print("Host stats after bench:", json.dumps(stats_end), flush=True)

        if args.also_profile:
            for m, p in [(0, 0), (99, 64), (99, 1048000), (1, 64), (1, 1048000), (5, 64), (5, 1048000), (2048, 0), (4096, 16384)]:
                clu.call_all(f"T {m} {p}", timeout=180.0)
    finally:
        clu.close()

    if args.out_json:
        args.out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print("\n=== SUMMARY JSON ===")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return int(any(
        not case.get("exact_match", True) or not case.get("passkey_ok", True)
        for case in report.values() if isinstance(case, dict)
    ))


if __name__ == "__main__":
    raise SystemExit(main())
