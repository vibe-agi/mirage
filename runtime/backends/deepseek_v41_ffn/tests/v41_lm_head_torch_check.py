"""Which cuBLAS configuration of v41_lm_head_order_probe does torch's F.linear match?

The official ParallelHead at world 4: logits = F.linear(x.float(), head.weight.float()) on one
rank's 32,320-row quarter (FP32, torch's default cuBLAS handle). Reads the probe's --dump
directory and prints, per data kind, how many of the 32,320 outputs differ from each cuBLAS
configuration the probe ran (index order of the probe's `configs`).

usage (GB10, a torch with CUDA): python3 v41_lm_head_torch_check.py DUMP_DIR
"""
import sys
from pathlib import Path

import numpy as np
import torch

ROWS, K = 32320, 5120


def bf16_file(path: Path, shape) -> torch.Tensor:
    raw = np.fromfile(path, dtype=np.uint16).astype(np.uint32) << 16
    return torch.from_numpy(raw.view(np.float32).reshape(shape))


def main() -> int:
    root = Path(sys.argv[1])
    torch.backends.cuda.matmul.allow_tf32 = False
    print("torch", torch.__version__, "cuda", torch.version.cuda)
    for kind in range(3):
        w = bf16_file(root / f"kind{kind}.w.bf16", (ROWS, K)).cuda()
        x = bf16_file(root / f"kind{kind}.x.bf16", (1, K)).cuda()
        y = torch.nn.functional.linear(x, w)[0].cpu().numpy().view(np.uint32)
        for path in sorted(root.glob(f"kind{kind}.cublas*.f32")):
            ref = np.fromfile(path, dtype=np.uint32)
            print(f"kind {kind} {path.name}: {int((ref != y).sum())} of {ROWS} differ from torch")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
