#!/usr/bin/env python3
"""Offline unit tests for build_ergo_uncensored_308.py."""

from __future__ import annotations

import hashlib
import json
import os
import struct
import tempfile
import unittest
from pathlib import Path

import build_ergo_uncensored_308 as splicer


def _make_mock_layer(path: Path, layer: int, dense_bits: int, fill_byte: int, expert_byte: int) -> None:
    metas = {}
    blobs = {}
    k = 16 * dense_bits
    for mat in splicer.DENSE_SUFFIXES:
        prefix = f"layers.{layer}.{mat}"
        metas[f"{prefix}.mul1"] = {"dtype": "I32", "shape": []}
        blobs[f"{prefix}.mul1"] = struct.pack("<i", 1)
        metas[f"{prefix}.suh"] = {"dtype": "F16", "shape": [128]}
        blobs[f"{prefix}.suh"] = bytes([fill_byte]) * 256
        metas[f"{prefix}.svh"] = {"dtype": "F16", "shape": [128]}
        blobs[f"{prefix}.svh"] = bytes([fill_byte ^ 0x0F]) * 256
        metas[f"{prefix}.trellis"] = {"dtype": "I16", "shape": [4, 4, k]}
        blobs[f"{prefix}.trellis"] = bytes([fill_byte]) * (4 * 4 * k * 2)

    # Non-dense tensors (norms + mock expert) that MUST survive byte-for-byte unchanged.
    metas[f"layers.{layer}.attention_norm.weight"] = {"dtype": "F32", "shape": [16]}
    blobs[f"layers.{layer}.attention_norm.weight"] = bytes([expert_byte]) * 64
    metas[f"layers.{layer}.feed_forward.up_proj.0.trellis"] = {"dtype": "I16", "shape": [4, 4, 48]}
    blobs[f"layers.{layer}.feed_forward.up_proj.0.trellis"] = bytes([expert_byte]) * (4 * 4 * 48 * 2)
    splicer.write_small_safetensors(path, metas, blobs)


class TestErgoUncensoredSplice(unittest.TestCase):
    def test_splice_preserves_experts_updates_dense_and_hardlinks_unchanged(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            base = root / "base308"
            donor = root / "donor325"
            out = root / "out308_unc"
            base.mkdir()
            donor.mkdir()

            cfg = {
                "model_type": "ergo",
                "num_hidden_layers": 4,
                "quantization_config": {
                    "quant_method": "exl3",
                    "codebook": "mul1",
                    "layout": "ergoq-1",
                    "bits_per_weight": 3.0808,
                    "widths": {
                        "dense": [6, 5, 5, 5],
                        "head": 6,
                        "expert_up": [3, 3, 3, 3],
                        "expert_down": [3, 3, 3, 3],
                    },
                },
            }
            (base / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
            (base / "tokenizer.json").write_text('{"mock": true}', encoding="utf-8")

            # Layers 0..3 in base (layers 1..2 will be spliced from donor).
            _make_mock_layer(base / "layer-000.safetensors", 0, dense_bits=6, fill_byte=0x10, expert_byte=0xA0)
            _make_mock_layer(base / "layer-001.safetensors", 1, dense_bits=5, fill_byte=0x11, expert_byte=0xA1)
            _make_mock_layer(base / "layer-002.safetensors", 2, dense_bits=5, fill_byte=0x12, expert_byte=0xA2)
            _make_mock_layer(base / "layer-003.safetensors", 3, dense_bits=5, fill_byte=0x13, expert_byte=0xA3)

            # Donor layers 1..2 with 6-bit uncensored dense matrices and DIFFERENT experts (which must NOT be copied!).
            _make_mock_layer(donor / "layer-001.safetensors", 1, dense_bits=6, fill_byte=0x71, expert_byte=0xFF)
            _make_mock_layer(donor / "layer-002.safetensors", 2, dense_bits=6, fill_byte=0x72, expert_byte=0xFE)

            rc = splicer.main([
                "--base-dir", str(base),
                "--out-dir", str(out),
                "--donor-dir", str(donor),
                "--layers", "1-2",
            ])
            self.assertEqual(rc, 0)

            # 1. Unchanged layers & tokenizer must be hardlinked (same inode).
            self.assertEqual(
                (base / "layer-000.safetensors").stat().st_ino,
                (out / "layer-000.safetensors").stat().st_ino,
            )
            self.assertEqual(
                (base / "layer-003.safetensors").stat().st_ino,
                (out / "layer-003.safetensors").stat().st_ino,
            )
            self.assertEqual(
                (base / "tokenizer.json").stat().st_ino,
                (out / "tokenizer.json").stat().st_ino,
            )

            # 2. config.json must update widths.dense[1..2] = 6 while keeping [0]=6, [3]=5.
            out_cfg = json.loads((out / "config.json").read_text(encoding="utf-8"))
            self.assertEqual(out_cfg["quantization_config"]["widths"]["dense"], [6, 6, 6, 5])
            self.assertEqual(out_cfg["quantization_config"]["mirage_splice"]["spliced_layers"], [1, 2])

            # 3. Spliced layers 1..2 must have donor dense bytes (6-bit, 0x71/0x72) and base expert bytes (0xA1/0xA2).
            for layer, exp_dense, exp_expert in ((1, 0x71, 0xA1), (2, 0x72, 0xA2)):
                shard = out / f"layer-{layer:03d}.safetensors"
                data_start, hdr = splicer.read_local_safetensors_header(shard)
                wo_meta = hdr[f"layers.{layer}.attention.wo.trellis"]
                self.assertEqual(wo_meta["shape"], [4, 4, 96])
                with shard.open("rb") as f:
                    b0, b1 = wo_meta["data_offsets"]
                    f.seek(data_start + b0)
                    self.assertEqual(f.read(b1 - b0), bytes([exp_dense]) * (4 * 4 * 96 * 2))

                    e0, e1 = hdr[f"layers.{layer}.feed_forward.up_proj.0.trellis"]["data_offsets"]
                    f.seek(data_start + e0)
                    self.assertEqual(f.read(e1 - e0), bytes([exp_expert]) * (4 * 4 * 48 * 2))

            # 4. --verify-only and --resume must both succeed cleanly.
            self.assertEqual(
                splicer.main(["--out-dir", str(out), "--layers", "1-2", "--verify-only"]),
                0,
            )
            self.assertEqual(
                splicer.main([
                    "--base-dir", str(base),
                    "--out-dir", str(out),
                    "--donor-dir", str(donor),
                    "--layers", "1-2",
                    "--resume",
                ]),
                0,
            )


if __name__ == "__main__":
    unittest.main()
