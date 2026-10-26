"""D4: drafter weight-numerics candidates, emulated in the reference (offline tooling).

Drafts are not bit-gated: the verify keeps a draft only when it equals the target's own token, so
the drafter's numerics change acceptance (tokens per verify), never the output. A cheaper head or
Markov head pays only if the acceptance it loses costs less than the time it saves. This module
fake-quantizes a weight (quantize, then dequantize to the parameter's dtype) so
``dspark_reference.py record --head-numerics/--markov-numerics`` measures that loss on recorded
traces, paired anchor by anchor with the unmodified recording (``dspark_reference.py paired``).

Formats (``parse(spec)``):

* ``bf16``: unchanged (the M12 head / the checkpoint's Markov head).
* ``fp8:RxC:fp32`` / ``fp8:RxC:ue8m0``: E4M3 values, one scale per R x C block of the [out, in]
  weight; the FP32 scale is amax / 448, the UE8M0 scale the next power of two at or above it (the
  checkpoint's convention, so no value saturates). ``fp8:1x128:ue8m0`` is a per-row-segment head,
  ``fp8:32x32:ue8m0`` the drafter attention's weight format, ``fp8:128x128:fp32`` DeepSeek's.
* ``mxfp4``: E2M1 values, UE8M0 scale per 1 x 32 (the drafter experts' format).
* ``nvfp4``: E2M1 values, E4M3 scale per 1 x 16 times one FP32 global scale (amax / (448 * 6)).

Rounding is round-to-nearest-even on the element grid. The dequantized weight must be exactly
representable in the parameter's dtype (FP32 heads always are; a BF16 Markov head is with UE8M0
scales or E2M1 x E4M3 x power-of-two products, and ``apply`` refuses otherwise), so the reference
computes with exactly the values a native kernel would read.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

E4M3_MAX = 448.0
E2M1_MAX = 6.0
E2M1_GRID = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


@dataclass(frozen=True)
class Numerics:
    kind: str                 # "bf16" | "fp8" | "mxfp4" | "nvfp4"
    block: tuple[int, int] = (1, 1)
    scale: str = "none"       # "fp32" | "ue8m0" | "e4m3" | "none"

    def spec(self) -> str:
        if self.kind == "fp8":
            return f"fp8:{self.block[0]}x{self.block[1]}:{self.scale}"
        return self.kind

    def bytes_for(self, rows: int, cols: int) -> int:
        """Stored bytes of a [rows, cols] weight in this format (values + scales)."""
        if self.kind == "bf16":
            return rows * cols * 2
        r, c = self.block
        blocks = -(-rows // r) * -(-cols // c)
        if self.kind == "fp8":
            return rows * cols + blocks * (4 if self.scale == "fp32" else 1)
        return rows * cols // 2 + blocks + (4 if self.kind == "nvfp4" else 0)


def parse(spec: str) -> Numerics:
    if spec in ("bf16", "none"):
        return Numerics("bf16")
    if spec == "mxfp4":
        return Numerics("mxfp4", (1, 32), "ue8m0")
    if spec == "nvfp4":
        return Numerics("nvfp4", (1, 16), "e4m3")
    parts = spec.split(":")
    if len(parts) == 3 and parts[0] == "fp8" and parts[2] in ("fp32", "ue8m0"):
        dims = parts[1].split("x")
        if len(dims) == 2 and all(d.isdigit() and int(d) > 0 for d in dims):
            return Numerics("fp8", (int(dims[0]), int(dims[1])), parts[2])
    raise ValueError(f"unknown drafter numerics {spec!r} (bf16, fp8:RxC:fp32|ue8m0, mxfp4, nvfp4)")


def _blocks(w: torch.Tensor, block: tuple[int, int]) -> tuple[torch.Tensor, tuple[int, int]]:
    """[rows, cols] FP32 -> [rows/r, r, cols/c, c] (padded with zeros to whole blocks)."""
    rows, cols = w.shape
    r, c = block
    pr, pc = -(-rows // r) * r, -(-cols // c) * c
    if (pr, pc) != (rows, cols):
        w = torch.nn.functional.pad(w, (0, pc - cols, 0, pr - rows))
    return w.view(pr // r, r, pc // c, c), (rows, cols)


def _unblock(b: torch.Tensor, shape: tuple[int, int]) -> torch.Tensor:
    n, r, m, c = b.shape
    return b.reshape(n * r, m * c)[: shape[0], : shape[1]]


def _pow2_at_least(x: torch.Tensor) -> torch.Tensor:
    """The smallest power of two >= x (x > 0), exactly."""
    mantissa, exponent = torch.frexp(x)  # x = mantissa * 2^exponent, mantissa in [0.5, 1)
    exponent = torch.where(mantissa == 0.5, exponent - 1, exponent)
    return torch.ldexp(torch.ones_like(x), exponent)


def _round_e4m3(x: torch.Tensor) -> torch.Tensor:
    return x.clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn).to(torch.float32)


def _round_e2m1(x: torch.Tensor) -> torch.Tensor:
    """Nearest E2M1 value, ties to the even code (0, 1, 2, 4: mantissa bit 0)."""
    grid = torch.tensor(E2M1_GRID, dtype=torch.float32, device=x.device)
    mids = (grid[1:] + grid[:-1]) / 2
    mag = x.abs().clamp(max=E2M1_MAX)
    index = torch.bucketize(mag, mids)                    # mids[i-1] < mag <= mids[i]: ties go down
    tie = (index < mids.numel()) & (mag == mids[index.clamp(max=mids.numel() - 1)])
    index = torch.where(tie & (index % 2 == 1), index + 1, index)    # a tie takes the even code
    return torch.copysign(grid[index], x)


def fake_quantize(weight: torch.Tensor, numerics: Numerics) -> torch.Tensor:
    """The dequantized FP32 values a kernel reading ``weight`` in ``numerics`` would use."""
    w = weight.detach().to(torch.float32)
    if numerics.kind == "bf16":
        return w.clone()
    if w.dim() != 2:
        raise ValueError("drafter numerics apply to 2-D [out, in] weights")
    b, shape = _blocks(w, numerics.block)
    amax = b.abs().amax(dim=(1, 3), keepdim=True)
    if numerics.kind == "fp8":
        scale = (amax / E4M3_MAX).clamp(min=torch.finfo(torch.float32).tiny)
        if numerics.scale == "ue8m0":
            scale = _pow2_at_least(scale)
        q = _round_e4m3(b / scale) * scale
    elif numerics.kind == "mxfp4":
        scale = _pow2_at_least((amax / E2M1_MAX).clamp(min=torch.finfo(torch.float32).tiny))
        q = _round_e2m1(b / scale) * scale
    elif numerics.kind == "nvfp4":
        global_scale = float(w.abs().max()) / (E4M3_MAX * E2M1_MAX)
        global_scale = global_scale if global_scale > 0 else 1.0
        block_scale = _round_e4m3(amax / E2M1_MAX / global_scale)
        scale = block_scale * global_scale
        safe = torch.where(scale > 0, scale, torch.ones_like(scale))
        q = torch.where(scale > 0, _round_e2m1(b / safe) * safe, torch.zeros_like(b))
    else:
        raise ValueError(f"unknown numerics kind {numerics.kind}")
    return _unblock(q, shape)


@torch.no_grad()
def apply(param: torch.nn.Parameter | torch.Tensor, numerics: Numerics, row_shards: int = 4) -> dict:
    """Replace ``param`` in place by its fake-quantized values; refuses a result the parameter's
    dtype cannot hold exactly. ``row_shards``: the weight is quantized per equal row shard (TP4
    holds a vocab quarter per rank, 32,320 rows: a 128-row block never straddles two ranks).
    Returns {spec, shape, bytes, max_abs_error, rel_rms_error}."""
    if numerics.kind == "bf16":
        return {"spec": "bf16", "shape": list(param.shape)}
    if param.dim() != 2 or param.shape[0] % row_shards:
        raise ValueError("drafter numerics need a 2-D weight with equal row shards")
    original = param.detach().to(torch.float32).clone()  # an FP32 param would alias otherwise
    q = torch.cat([fake_quantize(s, numerics) for s in original.chunk(row_shards, dim=0)])
    stored = q.to(param.dtype)
    if not torch.equal(stored.to(torch.float32), q):
        raise ValueError(f"{numerics.spec()} values are not exact in {param.dtype}")
    param.data.copy_(stored)
    diff = q - original
    norm = original.pow(2).mean().sqrt().item()
    rows = param.shape[0] // row_shards
    return {
        "spec": numerics.spec(),
        "shape": list(param.shape),
        "bytes_per_shard": numerics.bytes_for(rows, param.shape[1]),
        "bf16_bytes_per_shard": rows * param.shape[1] * 2,
        "max_abs_error": diff.abs().max().item(),
        "rel_rms_error": diff.pow(2).mean().sqrt().item() / norm if norm > 0 else 0.0,
    }


def paired(accepted_a: list[int], accepted_b: list[int]) -> dict:
    """Paired difference of per-anchor accepted counts (b - a): mean, its standard error and the
    number of anchors where they differ (most anchors are identical, so the paired error is far
    below either recording's own sampling error)."""
    if len(accepted_a) != len(accepted_b) or not accepted_a:
        raise ValueError("paired recordings differ in length")
    n = len(accepted_a)
    d = [b - a for a, b in zip(accepted_a, accepted_b)]
    mean = sum(d) / n
    var = sum((x - mean) ** 2 for x in d) / (n - 1) if n > 1 else 0.0
    return {"anchors": n, "differing": sum(x != 0 for x in d), "mean_delta": mean,
            "se_delta": (var / n) ** 0.5}
