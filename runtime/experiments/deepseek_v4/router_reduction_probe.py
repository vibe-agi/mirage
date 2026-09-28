"""Find the six-value CUDA sum order used by the pinned Torch Gate."""

from __future__ import annotations

import torch


def main() -> None:
    torch.manual_seed(20260925)
    selected = torch.rand((128, 6), dtype=torch.float32, device="cuda") * 3
    # Gate.forward sees one token at a time in this bounded control.
    reference = torch.cat([row.sum(dim=-1) for row in selected.split(1, dim=0)])
    a = [selected[:, i] for i in range(6)]
    interleaved = ((a[0] + a[4]) + a[2]) + ((a[1] + a[5]) + a[3])
    exact = int((interleaved == reference).sum())
    print({"interleaved_exact_rows": exact, "rows": selected.shape[0]})
    if exact != selected.shape[0]:
        raise RuntimeError("pinned Torch CUDA six-value reduction differs")


if __name__ == "__main__":
    main()
