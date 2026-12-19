"""Compare a real Kimi V2 prefix's layer-zero KDA state to a sequential CPU scan.

Read-only. Pass the exact prefix IDs as little-endian uint32 and all four
worker-local files for the same prefix, in rank order. No GPU or serving code.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from fetch import MANIFEST_SHA256
from verify_attention import Shard, bf, rms, sigmoid


LOCAL_HEADS, DIM = 24, 128
STATE_BYTES = LOCAL_HEADS * DIM * DIM * 4
LAYER_BYTES = STATE_BYTES + 3 * LOCAL_HEADS * DIM * 4 * 2


def read_state(stream, rank, length, key):
    """Check the prefix identity and the entire file, even the unused layers."""
    header = stream.readline(256)
    if header != f"K31-V2 {rank} {length} 1 {key}\n".encode():
        raise ValueError("wrong rank, prefix, model, draft or worker binary")
    first = stream.read(LAYER_BYTES)
    if len(first) != LAYER_BYTES:
        raise ValueError("truncated first layer")
    digest = hashlib.sha256(header)
    digest.update(first)
    tail = b""
    while chunk := stream.read(4 << 20):
        data = tail + chunk
        digest.update(memoryview(data)[:-32])
        tail = data[-32:]
    if digest.digest() != tail:
        raise ValueError("invalid prefix checksum")
    state = np.frombuffer(first, "<f4", count=STATE_BYTES // 4).reshape(LOCAL_HEADS, DIM, DIM)
    conv = np.frombuffer(first, "<u2", offset=STATE_BYTES).reshape(3, LOCAL_HEADS, DIM, 4)
    return state, (conv.astype("<u4") << 16).view("<f4")


def scan(key, value, decay, beta, initial=None):
    """Token order FP32 delta rule, independent of the GPU chunked WY scan."""
    rows, heads, dim = key.shape
    state = np.zeros((heads, dim, dim), dtype="f") if initial is None else initial.copy()
    for i in range(rows):
        state *= decay[i, :, :, None]
        prediction = np.einsum("hij,hi->hj", state, key[i])
        state += key[i, :, :, None] * ((value[i] - prediction) * beta[i, :, None])[:, None, :]
    return state


def difference(expected, observed):
    if expected.shape != observed.shape or not all(np.isfinite(a).all() for a in (expected, observed)):
        raise ValueError("incompatible state or non-finite value")
    norm = np.linalg.norm(expected.astype("d").reshape(len(expected), -1), axis=1)
    delta = np.linalg.norm((expected.astype("d") - observed).reshape(len(expected), -1), axis=1)
    if np.any(norm == 0):
        raise ValueError("zero reference norm")
    relative = delta / norm
    return dict(
        different_elements=int(np.count_nonzero(expected != observed)),
        total_elements=int(expected.size),
        median_relative_l2=float(np.median(relative)),
        max_relative_l2=float(relative.max()),
        worst_head=int(relative.argmax()),
    )


def project(x, weights, key, cols, mode):
    if mode == "original":
        return bf(x @ weights(key + ".weight", cols).T)
    w = weights(key + ".q8_weight", cols).astype("f")
    scale = weights(key + ".q8_scale", cols).astype("f")
    if mode == "bf16_weights":
        return bf(x @ bf(w * scale[:, None]).T)
    if mode == "q8_row_scale":
        return bf((x @ w.T) * scale)
    raise ValueError("unknown projection mode")


def reference(embedding, positions, weights, mode):
    """No tensor parallelism, kernel fusion, WY decomposition or speculative steps."""
    x = bf(rms(embedding) * weights("input_layernorm.weight"))
    fa = bf(x @ weights("self_attn.f_a_proj.weight").T)
    beta = bf(sigmoid(bf(x @ weights("self_attn.b_proj.weight").T)))
    rate = np.exp(weights("self_attn.A_log")[:96])
    state = np.empty((96, DIM, DIM), dtype="f")
    history = np.empty((3, 96, DIM, 4), dtype="f")
    # Project each distinct embedding once. Working memory is bounded by
    # four heads, independent of the number of ranks in the serving process.
    for start in range(0, 96, 4):
        heads = slice(start, start + 4)
        cols = slice(start * DIM, (start + 4) * DIM)
        for j, name in enumerate("qkv"):
            key = f"self_attn.{name}_proj"
            raw = project(x, weights, key, cols, mode)
            history[j, heads] = raw[positions[-4:]].T.reshape(4, DIM, 4)
            if name == "q":
                continue  # Queries never enter the persisted delta state.
            kern = weights(f"self_attn.{name}_conv1d.weight", cols)[:, 0]
            rows = np.pad(raw[positions], ((3, 0), (0, 0)))
            conv = bf(sum(rows[i:i + len(positions)] * kern[:, i] for i in range(4)))
            values = bf(conv * sigmoid(conv)).reshape(len(positions), 4, DIM)
            if name == "k":
                keys = values / np.sqrt((values * values).sum(-1, keepdims=True) + 1e-6)
        f = bf(fa @ weights("self_attn.f_b_proj.weight", cols).T)
        f += weights("self_attn.dt_bias", cols)
        decay = np.exp(-5 * sigmoid(f.reshape(len(x), 4, DIM) * rate[heads, None]))
        state[heads] = scan(keys, values, decay[positions], beta[positions, heads])
    return state, history


def prefix_key(binary, ids):
    h = hashlib.sha256(
        b"K31-V2" + hashlib.sha256(binary.read_bytes()).digest()
        + b"v2-tp4-dcp4-bf16-1" + MANIFEST_SHA256.encode() + bytes([1])
    )
    h.update(ids.astype("<u4", copy=False).tobytes())
    return h.hexdigest()


def compare(embedding, positions, weights, state, history, original=None):
    result = {}

    def compare_pair(name, target, conv, observed, observed_conv):
        result[name] = dict(
            state=difference(target, observed),
            convolution=difference(conv.swapaxes(0, 1), observed_conv.swapaxes(0, 1)),
        )

    effective = reference(embedding, positions, weights, "bf16_weights")
    compare_pair("bf16_weights", *effective, state, history)
    unrounded = reference(embedding, positions, weights, "q8_row_scale")
    compare_pair("q8_row_scale", *unrounded, state, history)
    compare_pair("cpu_weight_rounding", *unrounded, *effective)
    if original is not None:
        # Keep the embeddings and the sequential scan fixed. These metrics
        # describe only layer zero, never full-model quantization quality.
        source = reference(embedding, positions, original, "original")
        compare_pair("cpu_source_to_jangt", *source, *unrounded)
        compare_pair("cpu_source_to_bf16_weights", *source, *effective)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tokens", type=Path, required=True)
    p.add_argument("--worker", type=Path, required=True)
    p.add_argument("--layer", type=Path, required=True, help="raw JANGT shard 1")
    p.add_argument("--source-layer", type=Path, help="optional Moonshot layer-zero BF16 shard")
    p.add_argument("--embeddings", type=Path, required=True, help="raw JANGT shard 94")
    p.add_argument("--prefix", type=Path, nargs=4, required=True)
    args = p.parse_args()
    size = args.tokens.stat().st_size
    if size % 4 or not 1024 * 4 <= size <= 32768 * 4:
        p.error("expected 1024..32768 complete uint32 tokens")
    ids = np.fromfile(args.tokens, "<u4")
    if ids.max() >= 163840:
        p.error("invalid token id")
    key = prefix_key(args.worker, ids)
    snapshots = []
    for rank, path in enumerate(args.prefix):
        with path.open("rb") as f:
            snapshots.append(read_state(f, rank, len(ids), key))
    states, conv = zip(*snapshots)
    layer, vocab = Shard(args.layer, 0), Shard(args.embeddings, 0)
    layer.prefix = "language_model.model.layers.0."
    vocab.prefix = "language_model.model."
    original = None
    if args.source_layer:
        source = Shard(args.source_layer, 0)
        source.prefix = layer.prefix
        original = source.tensor
    unique, positions = np.unique(ids, return_inverse=True)
    result = compare(vocab.tensor("embed_tokens.weight", unique), positions, layer.tensor,
                     np.concatenate(states), np.concatenate(conv, axis=1), original)
    print(json.dumps(dict(tokens=len(ids), layer=0, heads=96, measurements=result),
                     allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
