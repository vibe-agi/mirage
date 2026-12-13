"""Launch four pre-staged K3.1 probes. SSH exchanges bootstrap frames and collects test outputs."""

import argparse
import asyncio
import shlex
import struct
from pathlib import Path


async def frame(proc, rank):
    while line := await proc.stdout.readline():
        if line.startswith(b"@exchange "):
            n = int(line.split()[1])
            if not 0 <= n <= 1 << 20:
                raise ValueError("invalid bootstrap frame size")
            return struct.pack("<I", n) + await proc.stdout.readexactly(n)
        print(f"[{rank}]", line.decode().rstrip(), flush=True)
    raise RuntimeError(f"rank {rank} stopped during ring setup or gather")


async def run(args):
    procs = []
    try:
        for rank, host in enumerate(args.hosts):
            # Read the final vector only if the remote CPU / CUDA comparison passed.
            cmd = (
                f"cd {shlex.quote(args.directory)} && "
                f"timeout 60 ./kimi_k31/k31_probe_ring --ep-rank {rank} rank{rank}.safetensors 1 ring{rank}.f32 "
                f"&& printf '@result\\n' && cat ring{rank}.f32"
            )
            p = await asyncio.create_subprocess_exec(
                "ssh",
                "-T",
                "-o",
                "BatchMode=yes",
                "-o",
                "ConnectTimeout=8",
                "--",
                host,
                cmd,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
            )
            procs.append(p)
        # Addresses, connection records, connected barrier, completion barrier.
        for _ in range(4):
            frames = await asyncio.gather(*(frame(p, i) for i, p in enumerate(procs)))
            for p in procs:
                p.stdin.write(b"".join(frames))
            await asyncio.gather(*(p.stdin.drain() for p in procs))
        results = []
        for i, p in enumerate(procs):
            log, sep, data = (await p.stdout.read()).partition(b"@result\n")
            if (
                await p.wait() != 0
                or not sep
                or len(data) != (7168 if i == 0 else 3584) * 4
            ):
                raise RuntimeError(f"incomplete result on rank {i}")
            print(f"[{i}]", log.decode().strip())
            results.append(data)
        if not results[1] == results[2] == results[3]:
            raise RuntimeError("ranks disagree on the reduced latent vector")
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "output.f32").write_bytes(results[0])
        (args.out / "latent.f32").write_bytes(results[1])
        print("RDMA gather complete, matching latent sums on ranks 1..3")
    finally:
        for p in procs:
            if p.returncode is None:
                p.kill()
                await p.wait()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("hosts", nargs=4, help="SSH destinations in logical rank order")
    parser.add_argument(
        "--directory",
        required=True,
        help="remote directory containing the binary and samples",
    )
    parser.add_argument("--out", type=Path, required=True)
    asyncio.run(asyncio.wait_for(run(parser.parse_args()), timeout=90))
