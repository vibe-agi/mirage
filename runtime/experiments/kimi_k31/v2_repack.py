"""4-rank launcher for `k31_v2_repack` (lossless EP4 -> TP4 JANGT RoCE repacker)."""

from __future__ import annotations

import argparse
import shlex
import struct
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

WORLD = 4


def _ssh_opts(root: str) -> list[str]:
    known = Path(root) / "stage_hosts"
    opts = ["-o", "BatchMode=yes", "-o", "ConnectTimeout=10"]
    if known.is_file():
        opts += ["-o", f"UserKnownHostsFile={known}", "-o", "StrictHostKeyChecking=yes"]
    return opts


def _remote_cmd(host: str, root: str, args: list[str]) -> list[str]:
    if host == "-":
        return args
    cmd = f"cd {shlex.quote(root)} && exec " + " ".join(shlex.quote(a) for a in args)
    return ["ssh", "-T", *_ssh_opts(root), "--", host, cmd]


def _read_exact(stream, n: int) -> bytes:
    out = bytearray()
    while len(out) < n:
        chunk = stream.read(n - len(out))
        if not chunk:
            raise RuntimeError(f"unexpected EOF (wanted {n}, got {len(out)})")
        out += chunk
    return bytes(out)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--hosts", nargs=4, required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--binary", default="./experiments/kimi_k31/k31_v2_repack")
    ap.add_argument("--tp4-dir", default="tp4")
    ap.add_argument("--out-dir", default="tp4_v2_exp")
    args = ap.parse_args()

    procs: list[subprocess.Popen] = []
    t0 = time.monotonic()
    for r, h in enumerate(args.hosts):
        tp4_path = f"{args.tp4_dir}/rank{r}"
        out_path = f"{args.out_dir}/rank{r}"
        cmd = _remote_cmd(h, args.root, [args.binary, tp4_path, out_path, str(r)])
        p = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=args.root if h == "-" else None,
        )
        procs.append(p)

        def _pump(rk=r, err=p.stderr):
            for raw in iter(err.readline, b""):
                sys.stderr.write(raw.decode("utf-8", "replace"))
                sys.stderr.flush()

        threading.Thread(target=_pump, daemon=True).start()

    try:
        # 3-step RoCE bulk_ring handshake (addresses -> QP info -> ready barrier)
        for step in range(3):
            blobs: list[bytes] = []
            for p in procs:
                line = p.stdout.readline().decode("utf-8", "replace").strip()
                parts = line.split()
                if len(parts) != 2 or parts[0] != "link":
                    raise RuntimeError(f"handshake step {step} unexpected line: {line!r}")
                n = int(parts[1])
                blobs.append(_read_exact(p.stdout, n) if n else b"")
            payload = b"".join(struct.pack("<I", len(b)) + b for b in blobs)
            for p in procs:
                p.stdin.write(payload)
                p.stdin.flush()

        with ThreadPoolExecutor(max_workers=WORLD) as ex:
            futs = [ex.submit(p.stdout.readline) for p in procs]
            lines = [f.result().decode("utf-8", "replace").strip() for f in futs]
        for r, ln in enumerate(lines):
            if not ln.startswith("ok"):
                raise RuntimeError(f"rank {r} failed: {ln!r}")
        for r, p in enumerate(procs):
            rc = p.wait(timeout=30)
            if rc != 0:
                raise RuntimeError(f"rank {r} exited {rc}")
        print(f"Repack complete across 4 ranks in {time.monotonic() - t0:.1f}s", flush=True)
        return 0
    finally:
        for p in procs:
            if p.poll() is None:
                p.kill()


if __name__ == "__main__":
    raise SystemExit(main())
