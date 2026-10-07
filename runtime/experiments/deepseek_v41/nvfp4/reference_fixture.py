"""Generate versioned binary fixtures from the Python reference quantizer."""
from __future__ import annotations
import argparse, hashlib, json, struct
from pathlib import Path
try:
    from .reference import reference_quantize
except ImportError:  # Executed directly by CMake/prepare_activations.py.
    from reference import reference_quantize

MAGIC = b"MIRAGE_NVFP4_RF1"  # 16 bytes
VERSION = 1

def _bf16(value: float) -> int:
    raw = struct.unpack("<I", struct.pack("<f", float(value)))[0]
    # Round to nearest-even exactly as BF16 conversion does.
    low = raw & 0xFFFF
    if low > 0x8000 or (low == 0x8000 and ((raw >> 16) & 1)):
        raw += 0x10000
    return (raw >> 16) & 0xFFFF

def write_fixture(values: list[float], scale: float, output: Path, reference_sha256: str) -> None:
    bf16 = b"".join(struct.pack("<H", _bf16(x)) for x in values)
    bf_values = [struct.unpack("<f", struct.pack("<I", x << 16))[0] for x in struct.unpack(f"<{len(values)}H", bf16)]
    codes, scales = reference_quantize(bf_values, scale)
    header = MAGIC + struct.pack("<I", VERSION) + reference_sha256.encode("ascii")
    header += struct.pack("<II", len(bf_values), len(scales))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(header + bf16 + codes + scales)
    (output.with_suffix(".json")).write_text(json.dumps({
        "schema_version": VERSION, "reference_sha256": reference_sha256,
        "values": len(bf_values), "scales": len(scales), "input_scale": scale,
        "fixture_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
    }, sort_keys=True) + "\n")

def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--reference-sha256", required=True)
    p.add_argument("--input", type=Path)
    p.add_argument("--scale", type=float, default=1.0)
    args = p.parse_args(argv)
    if args.input:
        raw = args.input.read_bytes()
        if len(raw) % 2 or not raw: raise SystemExit("input must be nonempty BF16 bytes")
        values = [struct.unpack("<f", struct.pack("<I", x << 16))[0] for x in struct.unpack(f"<{len(raw)//2}H", raw)]
    else:
        values = ([0.0, -0.0, .75, 1.75, 3.5, 6.0, .25, 1.25, 2.5, 5.0, -.75, -1.75, -3.5, 0.0, 0.0, 0.0] * 8)
    write_fixture(values, args.scale, args.output, args.reference_sha256)

if __name__ == "__main__": main()
