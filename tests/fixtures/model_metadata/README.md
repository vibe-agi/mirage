# Frozen model metadata

These 15 original JSON files make the GLM, Qwen3 and DeepSeek-V4.1 contract
tests reproducible from a clean checkout. They contain model configuration,
tensor/header inventories and retained native proof receipts; no model weights
or credentials are included. Existing numerical and frozen digest assertions
remain authoritative. These fixtures do not qualify new GPU execution.

`manifest.json` maps each logical name to its repository file, compression,
original byte length and SHA-256, and the read-only recovery source. The source
host/path is provenance only: tests never contact that host or read its cache.
The Qwen config comes from revision
`d206ba732169f29bb77fbf80fc2c4b81d4d30782` and retains its original
`d33c579e6a0f520344712e22dfb9d6fa49ed23e43ce3f32f12daea43597eddae` digest.

JSON larger than 100,000 bytes is stored as gzip with an empty header filename
and `mtime=0`; all other JSON is stored verbatim. Manifest identities describe
the decompressed bytes, including original whitespace. To reproduce compression
with Python, write the recovered bytes through
`gzip.GzipFile(filename="", mode="wb", fileobj=output, mtime=0)` using the
default compression level (9), then verify decompressed length and SHA-256.
Never regenerate expected receipts or rewrite JSON to update a failing test.

`tests/frozen_metadata.py` exposes `read_frozen(name)` and
`materialize_frozen(name, destination)`. Both verify the original identity
before returning or writing bytes, and identify missing or corrupt files.
For direct test imports, use `PYTHONPATH=src:tests`.
