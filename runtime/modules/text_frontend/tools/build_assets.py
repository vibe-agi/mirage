"""Offline publisher for the pinned official GLM-5.3 tokenizer (not Runtime)."""

import argparse
import hashlib
import json
import os
import stat
import tempfile
from pathlib import Path

MODEL_ID = "zai-org/GLM-5.3"
REVISION = "187fb9fff6319062325ff825627ef6db084d9bc6"
MODEL_VOCAB_SIZE = 154880
LICENSE_SHA256 = "96e1622099fc9d6b70c9760f007d99e66d7497eec636b63c60fe208401e9170c"
SOURCE_PINS = {
    "tokenizer.json": (
        20217442,
        "19e773648cb4e65de8660ea6365e10acca112d42a854923df93db4a6f333a82d",
    ),
    "tokenizer_config.json": (
        761,
        "98b1271574f41abf89427ae2dda030d94dc9478f0edc5a8bd240db213c6fd5fc",
    ),
    "generation_config.json": (
        194,
        "ac76b43d8683d3b930126870fc8be73d8679308fe752fa1f381096d8354f6a55",
    ),
}


def read_sources(source_dir: Path) -> dict[str, bytes]:
    """Authenticate actual opened regular FDs, including before/after identity."""
    directory = os.open(
        source_dir, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
    )
    result = {}
    try:
        for name, (length, expected_sha) in SOURCE_PINS.items():
            descriptor = os.open(
                name,
                os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC,
                dir_fd=directory,
            )
            try:
                before = os.fstat(descriptor)
                if not stat.S_ISREG(before.st_mode) or before.st_size != length:
                    raise ValueError(
                        f"{name}: expected a regular file of {length} bytes"
                    )
                chunks = []
                remaining = length
                while remaining:
                    chunk = os.read(descriptor, min(remaining, 1024 * 1024))
                    if not chunk:
                        raise ValueError(f"{name}: short read")
                    chunks.append(chunk)
                    remaining -= len(chunk)
                raw = b"".join(chunks)
                after = os.fstat(descriptor)
                fields = (
                    "st_dev",
                    "st_ino",
                    "st_mode",
                    "st_size",
                    "st_mtime_ns",
                    "st_ctime_ns",
                )
                if any(
                    getattr(before, field) != getattr(after, field) for field in fields
                ):
                    raise ValueError(f"{name}: source changed while reading")
                if hashlib.sha256(raw).hexdigest() != expected_sha:
                    raise ValueError(
                        f"{name}: source SHA-256 differs from the pinned checkpoint"
                    )
                result[name] = raw
            finally:
                os.close(descriptor)
    finally:
        os.close(directory)
    return result


def metadata_for(sources: dict[str, bytes]) -> dict:
    """Offline target Adapter: derive the online metadata from pinned assets."""
    tokenizer = json.loads(sources["tokenizer.json"])
    generation = json.loads(sources["generation_config.json"])
    config = json.loads(sources["tokenizer_config.json"])
    if (
        tokenizer["model"]["type"] != "BPE"
        or config["tokenizer_class"] != "TokenizersBackend"
    ):
        raise ValueError("unexpected official tokenizer family")
    vocab = dict(tokenizer["model"]["vocab"])
    for token in tokenizer["added_tokens"]:
        vocab[token["content"]] = token["id"]
    special = sorted(
        (
            {"id": token["id"], "content": token["content"]}
            for token in tokenizer["added_tokens"]
            if token["special"]
        ),
        key=lambda row: row["id"],
    )
    eos = generation["eos_token_id"]
    if (
        not isinstance(eos, list)
        or not eos
        or len(set(eos)) != len(eos)
        or any(type(value) is not int for value in eos)
        or not set(eos).issubset({token["id"] for token in special})
        or len(vocab) != 154856
        or len(set(vocab.values())) != len(vocab)
        or max(vocab.values()) >= MODEL_VOCAB_SIZE
    ):
        raise ValueError("official vocabulary/EOS metadata is inconsistent")
    return {
        "schema_version": 1,
        "kind": "mirage-text-assets",
        "tokenizer": {
            "sha256": SOURCE_PINS["tokenizer.json"][1],
            "bytes": len(sources["tokenizer.json"]),
            "vocab_size": len(vocab),
        },
        "model_vocab_size": MODEL_VOCAB_SIZE,
        "eos_token_ids": eos,
        "special_tokens": special,
        "source": {
            "model_id": MODEL_ID,
            "revision": REVISION,
            "tokenizer_config_sha256": SOURCE_PINS["tokenizer_config.json"][1],
            "generation_config_sha256": SOURCE_PINS["generation_config.json"][1],
        },
    }


def _publish_file(directory: Path, name: str, raw: bytes) -> None:
    descriptor, temporary = tempfile.mkstemp(prefix=f".{name}.", dir=directory)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        # link is atomic and refuses any existing destination, including symlinks.
        os.link(temporary, directory / name)
    finally:
        os.unlink(temporary)
    descriptor = os.open(directory, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def build_assets(source_dir: Path, output_dir: Path) -> dict:
    sources = read_sources(source_dir)
    license_text = (
        Path(__file__).resolve().parents[1] / "licenses" / "GLM-5.3-LICENSE"
    ).read_bytes()
    if hashlib.sha256(license_text).hexdigest() != LICENSE_SHA256:
        raise ValueError("pinned original GLM-5.3 license differs")
    metadata = (
        json.dumps(metadata_for(sources), indent=2, sort_keys=True) + "\n"
    ).encode("utf-8")
    # A failed partial build is preserved; never overwrite it or publish a root
    # before the exact tokenizer copy has been made durable.
    output_dir.mkdir()
    parent = os.open(output_dir.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
    try:
        os.fsync(parent)
    finally:
        os.close(parent)
    _publish_file(output_dir, "tokenizer.json", sources["tokenizer.json"])
    _publish_file(output_dir, "LICENSE", license_text)
    _publish_file(output_dir, "metadata.json", metadata)
    return {
        "metadata_sha256": hashlib.sha256(metadata).hexdigest(),
        "tokenizer_sha256": SOURCE_PINS["tokenizer.json"][1],
        "license_sha256": LICENSE_SHA256,
        "output_dir": str(output_dir),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(build_assets(args.source_dir, args.output_dir), sort_keys=True))


if __name__ == "__main__":
    main()
