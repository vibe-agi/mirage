"""D1: a fine-tuned DSpark drafter -> the source format ``build_package.py --phase tp4-dspark`` reads.

The package builder cuts the drafter from an official checkpoint directory (``--source``) whose
shards a receipt has verified (``--shard-receipt``). A fine-tune changes only the bytes of some
``mtp.*`` tensors, never a name, dtype or shape, so the trained drafter ships as a **patched source
directory** and every builder, check and Plan step stays as it is:

1. ``patch --overrides ft.pt --checkpoint CKPT --output ft-patch.safetensors`` (torch; the NGC
   image): dspark_train.py's overrides, checked against the checkpoint (each a drafter tensor, not a
   routed expert or the shared embed / head, same dtype and shape), keeping only the tensors whose
   bytes differ from the checkpoint; plus ``ft-patch.json`` (per tensor: shard, dtype, shape, the
   old and new sha256).
2. ``source --checkpoint CKPT --patch ft-patch.safetensors --receipt shards.json --output DIR``
   (torch-free): DIR holds a **symlink** to every checkpoint entry except the shards that hold a
   patched tensor; those are copied and patched in place (same header, same offsets: the tensor
   layout and ``source_layout_sha256`` are unchanged). Symlinks, never hard links: a hard link
   changes the inode's ctime, which the live shard receipts and bindings record. DIR/shards.json is
   the receipt for DIR: the old receipt's entries (a symlink stats as its target: same identity)
   with the patched shards re-hashed; DIR/ft-source.json records the provenance.
3. ``tp4-dspark --source DIR --shard-receipt DIR/shards.json --manifest <the official manifest>``
   (h8_bc70.sh with ``SOURCE=DIR RECEIPT=DIR/shards.json FT_PATCH=ft-patch.json``): the package
   identity (model id, revision, layout, manifest digest, config) is the official one, so the
   Expert index is byte-identical; only resident views whose source tensor is patched change bytes.
   ``check-package --old <H8 resident/index.json> --new <FT resident/index.json> --patch
   ft-patch.json`` proves that (same views, offsets, lengths, dtypes, shapes, pack bytes; changed
   digests only where the source is patched). Sizes are unchanged, so the drafter reserve is the
   H8 one (no re-pin).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import struct
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

PATCH_KIND = "mirage.d1.dspark-ft-patch"
SOURCE_KIND = "mirage.d1.dspark-ft-source"
SHARD_RECEIPT_KIND = "mirage.v41.official-shard-verification"  # deepseek_v41_tp4_experts
ELEMENT_BYTES = {"BF16": 2, "F32": 4, "F16": 2, "F8_E4M3": 1, "F8_E8M0": 1, "U8": 1, "I8": 1}
TORCH_DTYPES = {"bfloat16": "BF16", "float32": "F32", "float16": "F16", "float8_e4m3fn": "F8_E4M3",
                "float8_e8m0fnu": "F8_E8M0", "uint8": "U8", "int8": "I8"}
FROZEN = ("embed.", "head.")


def require(value: bool, reason: str) -> None:
    if not value:
        raise ValueError(reason)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(16 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def identity(path: Path) -> dict[str, int]:
    """deepseek_v41_tp4_experts._identity: what a shard receipt pins (os.stat follows symlinks)."""
    st = os.stat(path)
    return {"device": st.st_dev, "inode": st.st_ino, "size": st.st_size,
            "mtime_ns": st.st_mtime_ns, "ctime_ns": st.st_ctime_ns}


# ---- safetensors (torch-free) -----------------------------------------------------------------

def read_header(path: Path) -> tuple[dict, int]:
    """(header without __metadata__, data offset) of a safetensors file."""
    with Path(path).open("rb") as stream:
        size = struct.unpack("<Q", stream.read(8))[0]
        require(0 < size <= 1 << 26, f"{path}: invalid safetensors header")
        header = json.loads(stream.read(size))
    header.pop("__metadata__", None)
    return header, 8 + size


def write_safetensors(path: Path, tensors: list[tuple[str, str, list[int], bytes]], metadata: dict | None = None):
    """(name, dtype, shape, raw bytes) in the given order, 8-byte aligned header."""
    header: dict = {"__metadata__": {k: str(v) for k, v in (metadata or {}).items()}}
    offset = 0
    for name, dtype, shape, data in tensors:
        count = 1
        for dim in shape:
            count *= dim
        require(len(data) == count * ELEMENT_BYTES[dtype], f"{name}: {len(data)} bytes for {dtype} {shape}")
        header[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [offset, offset + len(data)]}
        offset += len(data)
    raw = json.dumps(header, separators=(",", ":")).encode()
    raw += b" " * ((-len(raw)) % 8)
    with Path(path).open("wb") as stream:
        stream.write(struct.pack("<Q", len(raw)))
        stream.write(raw)
        for _, _, _, data in tensors:
            stream.write(data)


def read_tensor_bytes(path: Path, name: str) -> tuple[dict, bytes]:
    header, data_offset = read_header(path)
    entry = header[name]
    begin, end = entry["data_offsets"]
    with Path(path).open("rb") as stream:
        stream.seek(data_offset + begin)
        data = stream.read(end - begin)
    require(len(data) == end - begin, f"{path}: short read of {name}")
    return entry, data


# ---- 1. patch (torch) ---------------------------------------------------------------------------

def check_name(name: str) -> None:
    require(name.startswith("mtp.") and ".ffn.experts." not in name and not name.startswith(FROZEN),
            f"{name}: not a trainable drafter tensor (routed experts and the shared embed / head are frozen)")


def build_patch(overrides: dict, checkpoint_tensor, checkpoint_entry) -> tuple[list, list]:
    """(safetensors entries, report rows) of the overrides whose bytes differ from the checkpoint.
    ``checkpoint_tensor(name)`` -> raw bytes; ``checkpoint_entry(name)`` -> (shard, dtype, shape)."""
    import torch

    entries, report = [], []
    for name in sorted(overrides):
        check_name(name)
        value = overrides[name].contiguous().cpu()
        dtype = TORCH_DTYPES.get(str(value.dtype).removeprefix("torch."))
        shard, ck_dtype, ck_shape = checkpoint_entry(name)
        require(dtype == ck_dtype and list(value.shape) == list(ck_shape),
                f"{name}: {dtype} {list(value.shape)} differs from the checkpoint's {ck_dtype} {list(ck_shape)}")
        data = value.view(torch.uint8).numpy().tobytes() if value.numel() else b""
        old = checkpoint_tensor(name)
        changed = data != old
        report.append({"name": name, "shard": shard, "dtype": dtype, "shape": list(value.shape), "bytes": len(data),
                       "sha256_old": sha256_bytes(old), "sha256_new": sha256_bytes(data), "changed": changed})
        if changed:
            entries.append((name, dtype, list(value.shape), data))
    return entries, report


def _cli_patch(ns) -> int:
    import torch

    from official_source import Checkpoint

    overrides = torch.load(ns.overrides, map_location="cpu", weights_only=True)
    checkpoint = Checkpoint(ns.checkpoint)

    def entry(name):
        require(checkpoint.has(name), f"{name}: not in the checkpoint")
        _handle, item = checkpoint._entry(name)
        return checkpoint.weight_map[name], item["dtype"], item["shape"]

    def tensor(name):
        return checkpoint.tensor(name).contiguous().view(torch.uint8).numpy().tobytes()

    entries, report = build_patch(overrides, tensor, entry)
    require(entries, "the overrides change no checkpoint bytes")
    meta = {"kind": PATCH_KIND, "overrides_sha256": sha256_file(ns.overrides)}
    write_safetensors(ns.output, entries, meta)
    summary = {"kind": PATCH_KIND, "schema": 1, "overrides": str(ns.overrides),
               "overrides_sha256": meta["overrides_sha256"], "checkpoint": str(ns.checkpoint),
               "patch": str(ns.output), "patch_sha256": sha256_file(ns.output),
               "tensors": report, "changed": sum(r["changed"] for r in report),
               "changed_bytes": sum(r["bytes"] for r in report if r["changed"])}
    Path(str(ns.output.with_suffix("")) + ".json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: summary[k] for k in ("patch", "patch_sha256", "changed", "changed_bytes")}))
    return 0


# ---- 2. source (torch-free) ---------------------------------------------------------------------

def build_source(checkpoint: Path, patch: Path, receipt: dict, output: Path) -> dict:
    checkpoint, output = Path(checkpoint).resolve(), Path(output)
    require(not output.exists(), f"{output} exists: the source directory is built once")
    require(receipt.get("kind") == SHARD_RECEIPT_KIND, "not a shard verification receipt")
    weight_map = json.loads((checkpoint / "model.safetensors.index.json").read_bytes())["weight_map"]
    patch_header, _ = read_header(patch)
    by_shard: dict[str, list[str]] = {}
    for name in patch_header:
        check_name(name)
        require(name in weight_map, f"{name}: not in the checkpoint index")
        by_shard.setdefault(weight_map[name], []).append(name)
    for shard in by_shard:
        require(shard in receipt.get("files", {}), f"{shard} is not in the receipt: verify the checkpoint first")
        require(identity(checkpoint / shard) == receipt["files"][shard]["identity"],
                f"{shard} changed since the receipt verified it")
    output.mkdir(parents=True)
    for entry in sorted(checkpoint.iterdir()):
        if entry.name not in by_shard:
            os.symlink(entry, output / entry.name)
    shards = {}
    for shard, names in sorted(by_shard.items()):
        target = output / shard
        shutil.copyfile(checkpoint / shard, target)
        header, data_offset = read_header(target)
        tensors = []
        with target.open("r+b") as stream:
            for name in sorted(names):
                p_entry, data = read_tensor_bytes(patch, name)
                c_entry = header[name]
                require(c_entry["dtype"] == p_entry["dtype"] and c_entry["shape"] == p_entry["shape"],
                        f"{name}: the patch's dtype / shape differ from the shard's")
                begin, end = c_entry["data_offsets"]
                require(end - begin == len(data), f"{name}: byte extent differs")
                stream.seek(data_offset + begin)
                stream.write(data)
                tensors.append({"name": name, "bytes": len(data), "sha256": sha256_bytes(data)})
            stream.flush()
            os.fsync(stream.fileno())
        shards[shard] = {"sha256_old": receipt["files"][shard]["sha256"], "sha256_new": sha256_file(target),
                         "bytes": target.stat().st_size, "tensors": tensors}
    new_receipt = json.loads(json.dumps(receipt))
    for shard, row in shards.items():
        new_receipt["files"][shard] = {"bytes": row["bytes"], "sha256": row["sha256_new"],
                                       "identity": identity(output / shard)}
    new_receipt["d1_ft"] = {"base_receipt_sha256": sha256_bytes(json.dumps(receipt, sort_keys=True).encode()),
                            "patch_sha256": sha256_file(patch), "patched_shards": sorted(shards)}
    (output / "shards.json").write_text(json.dumps(new_receipt, indent=1))
    source = {"kind": SOURCE_KIND, "schema": 1, "checkpoint": str(checkpoint), "patch": str(patch),
              "patch_sha256": sha256_file(patch), "shards": shards, "receipt": str(output / "shards.json")}
    (output / "ft-source.json").write_text(json.dumps(source, indent=1))
    return source


def _cli_source(ns) -> int:
    receipt = json.loads(ns.receipt.read_text())
    source = build_source(ns.checkpoint, ns.patch, receipt, ns.output)
    print(json.dumps({"output": str(ns.output), "patched_shards": sorted(source["shards"]),
                      "receipt": source["receipt"]}))
    return 0


# ---- 3. check-package (torch-free) --------------------------------------------------------------

def check_package(old: dict, new: dict, patched: set[str]) -> dict:
    """The fine-tuned resident index against the current one: identical views (ids, offsets,
    lengths, dtypes, shapes) and pack size; a view's bytes may differ only when its source tensor
    is patched. ``old`` may also be the M12 (BF16 head) index: the FT (H8) index then carries the
    two FP8 head views after it, cut from the same (frozen) head source."""
    keys = ("view_id", "offset", "length", "dtype", "shape")
    count = len(old["views"])
    require([{k: v[k] for k in keys} for v in old["views"]] == [{k: v[k] for k in keys} for v in new["views"][:count]],
            "the resident views moved or changed shape: sizes differ from the current drafter")
    extra = new["views"][count:]
    if extra:
        head = old["views"][-1]["sources"][0]
        require(len(extra) == 2 and extra[0]["view_id"].startswith("resident.head.fp8.") and
                extra[1]["view_id"].startswith("resident.head.scale.") and
                all(v["sources"][0]["sha256"] == head["sha256"] for v in extra) and
                extra[0]["offset"] == old["pack_bytes"],
                "views beyond the old index are not the H8 FP8 head of the same head source")
    else:
        require(old["pack_bytes"] == new["pack_bytes"], "the resident pack size differs")
    changed, unchanged_patched = [], []
    for a, b in zip(old["views"], new["views"]):
        source = b["sources"][0]["name"]
        if a["sha256"] != b["sha256"]:
            require(source in patched, f"{b['view_id']} changed but its source {source} is not patched")
            changed.append(b["view_id"])
        elif source in patched:
            unchanged_patched.append(b["view_id"])
    return {"views": len(new["views"]), "changed": changed, "patched_but_identical": unchanged_patched,
            "pack_bytes": new["pack_bytes"], "old_pack_bytes": old["pack_bytes"]}


def _cli_check_package(ns) -> int:
    patch = json.loads(ns.patch.read_text())
    require(patch.get("kind") == PATCH_KIND, "not an ft-patch.json")
    patched = {r["name"] for r in patch["tensors"] if r["changed"]}
    result = check_package(json.loads(ns.old.read_text()), json.loads(ns.new.read_text()), patched)
    print(json.dumps(result))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("patch", help="overrides.pt -> ft-patch.safetensors (+ .json); torch")
    p.add_argument("--overrides", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    s = sub.add_parser("source", help="the patched source directory + its shard receipt")
    s.add_argument("--checkpoint", type=Path, required=True)
    s.add_argument("--patch", type=Path, required=True)
    s.add_argument("--receipt", type=Path, required=True, help="the checkpoint's shard receipt (shards.json)")
    s.add_argument("--output", type=Path, required=True)
    c = sub.add_parser("check-package", help="FT resident index vs the current one")
    c.add_argument("--old", type=Path, required=True)
    c.add_argument("--new", type=Path, required=True)
    c.add_argument("--patch", type=Path, required=True, help="ft-patch.json")
    ns = parser.parse_args(argv)
    return {"patch": _cli_patch, "source": _cli_source, "check-package": _cli_check_package}[ns.command](ns)


if __name__ == "__main__":
    raise SystemExit(main())
