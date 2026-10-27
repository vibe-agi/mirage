#!/usr/bin/env python3
"""Host-side helpers of `mirage_cluster.py build-packages` (standard library only).

Run on a cluster host by the scripts mirage_packages.py renders (host python3, like the
`check` probe; every model build phase runs in the cluster's image instead):

  host_tools.py verify-checkpoint --checkpoint DIR --manifest M [--only REL ...] [--sizes-only-safetensors]
      sizes of every manifest file; git blob sha1 (`oid`) or sha256 of every non-safetensors file
      (the safetensors shards are hashed by colsplit verify-official-shards, which also records
      their inode identities in the shard receipt). --only restricts to a subset (the rank-0 host's
      Engram shards + tokenizer), which is then hashed in full.
  host_tools.py download --checkpoint DIR --manifest M --repo ID --revision REV [--endpoint URL]
      fetch the missing manifest files from the Hugging Face hub (resumable .part files, each
      verified before it is renamed into place; an existing file that differs is never replaced).
  host_tools.py ship-manifest --out FILE [--stage DIR [--skip-adopted]] [--file PATH] [--known-manifest M --known-root DIR]
      the ringcopy manifest {absolute path without the leading '/': {size, oid, sha256}} of the
      files a destination host receives. Large packs take the digest their index document
      records (written while the pack was written); Engram shards the official manifest's;
      everything else is hashed here.
  host_tools.py mounts --stage DIR        one docker --mount argument per mounts.json entry (sizes checked)
  host_tools.py check-reference --reference REF --rank R (--experts INDEX | --resident INDEX | --dspark DIR)
  host_tools.py view --stage DIR --rank R --out DIR [--activation FILE] [--profile FILE]
      the target-stage document view tp4_target.py reads (never overwrites a differing file).
  host_tools.py report --unit ID=STAGE_DIR ...    one REPORT line of digests per rank stage
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
import urllib.request
from pathlib import Path

CHUNK = 16 << 20
LARGE = 256 << 20  # files above this take a recorded digest where one exists


class ToolError(Exception):
    pass


def _require(ok: bool, message: str) -> None:
    if not ok:
        raise ToolError(message)


def _drop(fd: int) -> None:
    if hasattr(os, "posix_fadvise"):
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        except OSError:
            pass


def file_hash(path: Path, kind: str = "sha256") -> str:
    """sha256, or 'oid' (the git blob sha1 the hub lists for non-LFS files). Drops the page cache behind."""
    size = os.path.getsize(path)
    h = hashlib.sha256() if kind == "sha256" else hashlib.sha1(b"blob %d\0" % size)
    fd = os.open(path, os.O_RDONLY)
    try:
        offset = 0
        while True:
            block = os.pread(fd, CHUNK, offset)
            if not block:
                break
            h.update(block)
            offset += len(block)
            if offset % (1 << 30) < CHUNK:
                _drop(fd)
        _drop(fd)
    finally:
        os.close(fd)
    return h.hexdigest()


def manifest_digest(entry: dict) -> tuple[str, str]:
    """(kind, expected digest) of a manifest entry."""
    if entry.get("sha256"):
        return "sha256", entry["sha256"]
    _require(isinstance(entry.get("oid"), str) and len(entry["oid"]) == 40, "manifest entry has no digest")
    return "oid", entry["oid"]


def _safe_rel(rel: str) -> str:
    _require(bool(rel) and not rel.startswith("/") and ".." not in rel.split("/"), f"unsafe manifest path {rel!r}")
    return rel


# ---- checkpoint ------------------------------------------------------------------------------------------
def verify_checkpoint(checkpoint: Path, manifest: dict, only=None, hash_safetensors: bool = False) -> dict:
    names = sorted(only) if only else sorted(manifest)
    problems, hashed = [], 0
    for rel in names:
        _require(rel in manifest, f"{rel} is not in the official manifest")
        entry, path = manifest[rel], checkpoint / _safe_rel(rel)
        if not path.is_file() or path.is_symlink():
            problems.append(f"{rel}: missing")
            continue
        if path.stat().st_size != entry["size"]:
            problems.append(f"{rel}: {path.stat().st_size} bytes, manifest {entry['size']}")
            continue
        if rel.endswith(".safetensors") and not (only or hash_safetensors):
            continue
        kind, want = manifest_digest(entry)
        got = file_hash(path, kind)
        hashed += entry["size"]
        if got != want:
            problems.append(f"{rel}: {kind} {got}, manifest {want}")
    return {"files": len(names), "hashed_bytes": hashed, "problems": problems}


def download(checkpoint: Path, manifest: dict, repo: str, revision: str, endpoint: str,
             token: str | None = None, log=print) -> dict:
    """Missing files from {endpoint}/{repo}/resolve/{revision}/{path}; each verified before rename."""
    fetched, kept = 0, 0
    for rel in sorted(manifest, key=lambda r: manifest[r]["size"]):
        entry, final = manifest[rel], checkpoint / _safe_rel(rel)
        kind, want = manifest_digest(entry)
        if final.exists():
            _require(final.stat().st_size == entry["size"] and file_hash(final, kind) == want,
                     f"{final} exists and differs from the official manifest; refusing to replace it")
            kept += 1
            continue
        final.parent.mkdir(parents=True, exist_ok=True)
        part = final.with_name(final.name + ".part")
        for attempt in range(8):
            have = part.stat().st_size if part.exists() else 0
            if have == entry["size"]:
                break
            request = urllib.request.Request("%s/%s/resolve/%s/%s" % (endpoint.rstrip("/"), repo, revision, rel))
            if have:
                request.add_header("Range", "bytes=%d-" % have)
            if token:
                request.add_header("Authorization", "Bearer " + token)
            try:
                with urllib.request.urlopen(request, timeout=120) as response, open(part, "ab" if have else "wb") as out:
                    if have and response.status != 206:
                        out.truncate(0)  # the server ignored the range: start over
                    while True:
                        block = response.read(CHUNK)
                        if not block:
                            break
                        out.write(block)
            except OSError as error:
                log(f"download {rel}: attempt {attempt + 1}: {error}")
                time.sleep(min(60, 5 * (attempt + 1)))
        _require(part.exists() and part.stat().st_size == entry["size"], f"{rel}: download incomplete")
        got = file_hash(part, kind)
        if got != want:
            part.unlink()
            raise ToolError(f"{rel}: downloaded {kind} {got}, manifest {want} (removed the .part)")
        os.rename(part, final)
        fetched += 1
        log(f"downloaded {rel} {entry['size']} B")
    return {"fetched": fetched, "kept": kept}


# ---- shipping ----------------------------------------------------------------------------------------------
def _recorded_digest(path: Path, size: int):
    """The pack digest the index.json next to ``path`` records, if it describes this file."""
    index = path.parent / "index.json"
    if not index.is_file():
        return None
    try:
        doc = json.loads(index.read_bytes())
    except ValueError:
        return None
    name = doc.get("pack_relative_path", "experts.pack" if path.name == "experts.pack" else None)
    if name == path.name and doc.get("pack_bytes") == size and isinstance(doc.get("pack_sha256"), str):
        return doc["pack_sha256"]
    return None


def stage_files(stage: Path, skip_adopted: bool = False) -> list[Path]:
    """Every file of a rank stage a destination needs before binding: not binding.json /
    activation.json (made by the bind there) and, with ``skip_adopted``, not the adopted drafter
    package ``dspark/`` (its packs are hard links of model/dspark/: the destination adopts the
    shipped Plan itself, then binds)."""
    files = []
    for path in sorted(stage.rglob("*")):
        rel = path.relative_to(stage)
        _require(not path.is_symlink(), f"{path} is a symlink")
        if path.is_dir():
            continue
        if skip_adopted and rel.parts[0] == "dspark":
            continue
        if rel.name in ("binding.json", "activation.json") and (len(rel.parts) == 1 or rel.parts[:-1] == ("dspark",)):
            continue
        files.append(path)
    return files


def ship_manifest(files: list[Path], known_manifest: dict | None = None, known_root: Path | None = None,
                  log=print) -> dict:
    out = {}
    for path in files:
        path = Path(path).absolute()
        _require(path.is_file() and not path.is_symlink(), f"{path} is not a regular file")
        size = path.stat().st_size
        digest = None
        if size > LARGE:
            digest = _recorded_digest(path, size)
            if digest is None and known_manifest is not None and known_root is not None:
                try:
                    rel = str(path.relative_to(known_root))
                except ValueError:
                    rel = None
                if rel in known_manifest and known_manifest[rel].get("sha256") and known_manifest[rel]["size"] == size:
                    digest = known_manifest[rel]["sha256"]
        if digest is None:
            if size > LARGE:
                log(f"hashing {path} ({size} B): no recorded digest")
            digest = file_hash(path)
        out[str(path)[1:]] = {"size": size, "oid": "", "sha256": digest}
    return out


# ---- binding, references, views, report --------------------------------------------------------------------
def mount_args(stage: Path) -> list[str]:
    mounts = json.loads((stage / "mounts.json").read_bytes())["mounts"]
    out = []
    for m in mounts:
        source = Path(m["source"])
        _require(source.is_file() and source.stat().st_size == m["bytes"],
                 f"mount source {source} is absent or has another size than {m['bytes']}")
        _require("," not in str(source) + str(stage), "a mount path contains a comma")
        out.append("type=bind,src=%s,dst=%s/%s,readonly" % (source, stage, m["target"]))
    return out


def check_reference(reference: dict, rank: int, *, experts=None, resident=None, dspark=None) -> list[str]:
    row = reference["ranks"][rank]
    _require(row["tp_rank"] == rank, "reference rank order differs")
    checks = []
    if experts is not None:
        checks.append(("expert pack", json.loads(Path(experts).read_bytes()), row["expert_pack"]))
    if resident is not None:
        checks.append(("resident pack", json.loads(Path(resident).read_bytes()), row["resident_pack"]))
    if dspark is not None:
        base = Path(dspark)
        checks.append(("drafter resident pack", json.loads((base / "resident/index.json").read_bytes()),
                       row["dspark_fp8"]["resident_pack"]))
        checks.append(("drafter expert pack", json.loads((base / f"experts/rank{rank}/index.json").read_bytes()),
                       row["dspark_fp8"]["expert_pack"]))
    lines = []
    for name, doc, want in checks:
        got = (doc["pack_bytes"], doc["pack_sha256"])
        _require(got == (want["bytes"], want["sha256"]),
                 f"rank {rank} {name} {got[1]} ({got[0]} B) differs from the 4-Spark reference "
                 f"{want['sha256']} ({want['bytes']} B)")
        lines.append(f"rank {rank} {name} {got[1]} = reference")
    return lines


VIEW_FILES = ("control.json", "model/plan.json", "model/model.index.json", "tp4-profile.json")


def write_view(stage: Path, rank: int, out: Path, activation: Path | None = None,
               profile: Path | None = None) -> list[str]:
    pairs = [((profile if profile and rel == "tp4-profile.json" else stage / rel), out / rel) for rel in VIEW_FILES]
    rel = f"model/experts/rank{rank}/index.json"
    pairs.append((stage / rel, out / rel))
    pairs.append((activation or stage / "activation.json", out / "activation.json"))
    written = []
    for src, dst in pairs:
        payload = src.read_bytes()
        if dst.exists():
            _require(dst.read_bytes() == payload, f"{dst} exists and differs; refusing to overwrite")
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(dst.name + ".part")
        tmp.write_bytes(payload)
        os.rename(tmp, dst)
        written.append(str(dst))
    return written


def unpack_wheels(out: Path, wheels: list[tuple[Path, str]]) -> list[str]:
    """Unpack pinned wheels (zip archives) into ``out`` for a read-only PYTHONPATH mount: no pip, no
    derived image. Each wheel's sha256 must equal its pin; members must stay inside ``out``."""
    import zipfile
    _require(not out.exists(), f"{out} exists")
    part = out.with_name(out.name + ".part")
    if part.exists():
        shutil.rmtree(part)
    part.mkdir(parents=True)
    names = []
    for path, sha in wheels:
        got = file_hash(path)
        _require(got == sha, f"{path}: sha256 {got}, pinned {sha}")
        with zipfile.ZipFile(path) as z:
            for member in z.namelist():
                _require(not member.startswith("/") and ".." not in member.split("/"), f"unsafe member {member}")
            z.extractall(part)
        names.append(path.name)
    os.rename(part, out)
    return names


def literal_digests(directory: Path) -> dict:
    """{file: {bytes, sha256}} of a literals directory (the report compares them with the pins)."""
    receipt = json.loads((directory / "literals.json").read_bytes())
    out = {}
    for view, row in sorted(receipt["files"].items()):
        path = directory / row["file"]
        out[view] = {"file": row["file"], "bytes": path.stat().st_size, "sha256": file_hash(path)}
    return {"rope_device": receipt.get("rope_device"), "files": out}


def _sha_file(path: Path):
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


def report_unit(unit: str, stage: Path) -> dict:
    def doc(rel):
        p = stage / rel
        return json.loads(p.read_bytes()) if p.is_file() else None
    control = doc("control.json") or {}
    rank = control.get("tp_rank")
    resident = doc("model/resident/index.json") or {}
    expert = doc(f"model/experts/rank{rank}/index.json") or {}
    terms = doc("dspark/m9a-terms.json") or {}
    drafter = doc("dspark/activation.json")
    return {
        "unit": unit, "stage_dir": str(stage), "tp_rank": rank, "pipeline": control.get("pipeline"),
        "model_index_sha256": _sha_file(stage / "model/model.index.json"),
        "binding_sha256": _sha_file(stage / "binding.json"),
        "activation_sha256": _sha_file(stage / "activation.json"),
        "resident_pack_sha256": resident.get("pack_sha256"), "expert_pack_sha256": expert.get("pack_sha256"),
        "expert_blocks": len(expert.get("blocks", [])),
        "layer_range": doc("layer-range.json") and doc("layer-range.json")["parent"],
        "overlay": (doc("overlay.json") or {}).get("resident_pack_sha256"),
        "dspark_activation_sha256": _sha_file(stage / "dspark/activation.json"),
        "dspark_ceiling_bytes": drafter and drafter["limits"]["cuda_uma_ceiling_bytes"],
        "dspark_bank_bytes": terms.get("bank_bytes"),
        "dspark_resident_pack_sha256": (doc("dspark/model/resident/index.json") or {}).get("pack_sha256"),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("verify-checkpoint")
    v.add_argument("--checkpoint", type=Path, required=True)
    v.add_argument("--manifest", type=Path, required=True)
    v.add_argument("--only", action="append")
    d = sub.add_parser("download")
    d.add_argument("--checkpoint", type=Path, required=True)
    d.add_argument("--manifest", type=Path, required=True)
    d.add_argument("--repo", required=True)
    d.add_argument("--revision", required=True)
    d.add_argument("--endpoint", default=os.environ.get("HF_ENDPOINT", "https://huggingface.co"))
    s = sub.add_parser("ship-manifest")
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--stage", type=Path, action="append", default=[])
    s.add_argument("--adopted-stage", type=Path, action="append", default=[],
                   help="a stage whose dspark/ is re-adopted at the destination (skipped)")
    s.add_argument("--file", type=Path, action="append", default=[])
    s.add_argument("--known-manifest", type=Path)
    s.add_argument("--known-root", type=Path)
    m = sub.add_parser("mounts")
    m.add_argument("--stage", type=Path, required=True)
    c = sub.add_parser("check-reference")
    c.add_argument("--reference", type=Path, required=True)
    c.add_argument("--rank", type=int, required=True)
    c.add_argument("--experts", type=Path)
    c.add_argument("--resident", type=Path)
    c.add_argument("--dspark", type=Path)
    w = sub.add_parser("view")
    w.add_argument("--stage", type=Path, required=True)
    w.add_argument("--rank", type=int, required=True)
    w.add_argument("--out", type=Path, required=True)
    w.add_argument("--activation", type=Path)
    w.add_argument("--profile", type=Path, help="a tp4-profile.json from elsewhere (a paged profile derived on its host)")
    r = sub.add_parser("report")
    r.add_argument("--unit", action="append", default=[], help="ID=STAGE_DIR")
    r.add_argument("--literals", type=Path, help="the build's literals directory (build machine)")
    u = sub.add_parser("unpack-wheels")
    u.add_argument("--out", type=Path, required=True)
    u.add_argument("--wheel", action="append", required=True, help="PATH=SHA256")
    a = ap.parse_args(argv)
    try:
        if a.cmd == "unpack-wheels":
            pairs = [(Path(w.rpartition("=")[0]), w.rpartition("=")[2]) for w in a.wheel]
            print(json.dumps({"unpacked": unpack_wheels(a.out, pairs), "into": str(a.out)}))
            return 0
        if a.cmd == "verify-checkpoint":
            result = verify_checkpoint(a.checkpoint, json.loads(a.manifest.read_bytes()), a.only)
            print(json.dumps(result))
            return 1 if result["problems"] else 0
        if a.cmd == "download":
            print(json.dumps(download(a.checkpoint, json.loads(a.manifest.read_bytes()), a.repo, a.revision,
                                      a.endpoint, os.environ.get("HF_TOKEN"),
                                      log=lambda m: print(m, file=sys.stderr, flush=True))))
            return 0
        if a.cmd == "ship-manifest":
            files = [f for st in a.stage for f in stage_files(st)]
            files += [f for st in a.adopted_stage for f in stage_files(st, skip_adopted=True)]
            files += a.file
            known = json.loads(a.known_manifest.read_bytes()) if a.known_manifest else None
            out = ship_manifest(files, known, a.known_root, log=lambda m: print(m, file=sys.stderr, flush=True))
            a.out.parent.mkdir(parents=True, exist_ok=True)
            tmp = a.out.with_name(a.out.name + ".part")
            tmp.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
            os.rename(tmp, a.out)
            print(json.dumps({"files": len(out), "bytes": sum(e["size"] for e in out.values())}))
            return 0
        if a.cmd == "mounts":
            print("\n".join(mount_args(a.stage)))
            return 0
        if a.cmd == "check-reference":
            for line in check_reference(json.loads(a.reference.read_bytes()), a.rank, experts=a.experts,
                                        resident=a.resident, dspark=a.dspark):
                print(line)
            return 0
        if a.cmd == "view":
            for path in write_view(a.stage, a.rank, a.out, a.activation, a.profile):
                print(path)
            return 0
        if a.cmd == "report":
            for item in a.unit:
                unit, _, stage = item.partition("=")
                print("REPORT " + json.dumps(report_unit(unit, Path(stage)), sort_keys=True))
            if a.literals is not None:
                print("REPORT-LITERALS " + json.dumps(literal_digests(a.literals), sort_keys=True))
            return 0
    except (ToolError, OSError, ValueError, KeyError) as error:
        print("host_tools: %s" % error, file=sys.stderr)
        return 1
    return 2


if __name__ == "__main__":
    sys.exit(main())
