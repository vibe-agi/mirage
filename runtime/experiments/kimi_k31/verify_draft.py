"""Compare DFlash2 proposals to an independent CPU calculation, including prefix KV."""

import argparse
from pathlib import Path

import numpy as np
from pipeline import HIDDEN, LAYERS, Stage, frame_width
from tokenizer import SEP
from verify_attention import Shard, bf, rms, sigmoid


def features():
    n = frame_width(LAYERS, True)
    return (((np.arange(n) * 73 + 19) % 256 - 128) / 128).astype("<f4")


def replay(directory):
    s = Stage("-", directory, LAYERS, LAYERS, 1 << 20, 2, True, True)
    try:
        s.response()
        empty = s.propose(SEP)
        values = features().tobytes()
        s.forward(values, 1, 0, "P")
        s.call("S 0")
        guesses = s.propose(SEP)
        s.forward(values, 1, 1, "P")
        s.call("L 0")
        assert s.propose(SEP) == guesses
        s.call("R")
        assert s.propose(SEP) == empty
        print("proposal reset", empty, "with prefix", guesses)
        while s.pos < 1022:
            n = min(32, 1022 - s.pos)
            s.forward(values * n, n, s.pos, "P")
        before = s.propose(SEP)
        s.call("S 1")
        tail = [(features() + i * 0.05).tobytes() for i in range(4)]
        s.forward(b"".join(tail), 4, 1022, "P")
        after = s.propose(SEP)
        s.call("L 1")
        if s.propose(SEP) != before:
            raise RuntimeError("draft snapshot across wrap")
        for row in tail:
            s.forward(row, 1, s.pos, "P")
        if s.propose(SEP) != after:
            raise RuntimeError("draft batch disagreement across ring wrap")
        print("draft wrap PASS", s.pos)
        return guesses
    finally:
        s.close()


def oracle(raw):
    d = Shard(raw / "dflash2/model.safetensors", 0)
    d.prefix = ""
    m = Shard(raw / "model-00094-of-00096.safetensors", 0)
    m.prefix = "language_model."

    def mat(model, key, x):
        # Stream the head, embedding and FC matrices in bounded row tiles.
        data = model.header[model.prefix + key]
        a = np.memmap(
            model.path,
            mode="r",
            dtype="<u2",
            shape=tuple(data["shape"]),
            offset=model.start + data["data_offsets"][0],
        )

        def dec(v):
            return (v.astype("<u4") << 16).view("<f4")

        if x is None:
            return dec(a[[SEP] + [163824] * 4])
        return np.hstack(
            [bf(x) @ dec(a[j : j + 4096]).T for j in range(0, len(a), 4096)]
        )

    x = mat(m, "model.embed_tokens.weight", None)
    ctx = rms(mat(d, "fc.weight", features()[-6 * HIDDEN :][None])) * d.tensor(
        "hidden_norm.weight"
    )

    def rotary(v, positions):
        t = np.arange(32)
        lo, hi = np.log(32768 / (2 * np.pi * np.array([32, 1]))) * 32 / np.log(50000)
        mask = np.clip((t - np.floor(lo)) / (np.ceil(hi) - np.floor(lo)), 0, 1)
        angle = np.outer(positions, (50000 ** (-t / 32)) * (1 - mask + mask / 32))
        cis = np.exp(1j * angle).astype("complex64")
        c = v[..., -64:].copy().view("complex64")
        v[..., -64:] = (c * cis[:, None, :]).view("f")

    for i in range(5):
        base = f"layers.{i}."

        def tensor(key, base=base):
            return d.tensor(base + key)

        def linear(key, x, base=base):
            return mat(d, base + key + ".weight", x)

        def conv(name, x, base=base):
            delta = mat(d, base + name + ".kernel_projection.weight", x).reshape(
                5, 2, 2, -1
            )
            coeff = delta.repeat(16, axis=3) + d.tensor(base + name + ".base_kernel")

            def apply(side, y):
                return coeff[:, side, 0] * y + coeff[:, side, 1] * np.vstack(
                    [np.zeros_like(y[:1]), y[:-1]]
                )

            return apply(0, x), lambda out: apply(1, out)

        h, post = conv("attention_conv", rms(x) * tensor("input_layernorm.weight"))
        a = linear("self_attn.q_a_proj", h)
        q = linear(
            "self_attn.q_b_proj", rms(a) * tensor("self_attn.q_a_layernorm.weight")
        ).reshape(5, 96, 192)
        rotary(q, np.arange(1, 6))
        kv = linear("self_attn.kv_a_proj_with_mqa", np.vstack([ctx, h]))
        kv[:, :512] = rms(kv[:, :512]) * tensor("self_attn.kv_a_layernorm.weight")
        rotary(kv[:, None, :], np.arange(6))
        kv = bf(kv)
        # Expand full per-head K/V here, unlike the absorbed latent CUDA implementation.
        w = tensor("self_attn.kv_b_proj.weight")
        k, v = np.split((kv[:, :512] @ w.T).reshape(6, 96, 256), 2, axis=-1)
        scores = np.einsum("ihd,jhd->hij", q[:, :, :128], k) + np.einsum(
            "ihd,jd->hij", q[:, :, 128:], kv[:, 512:]
        )
        scores *= (1 + 0.1 * np.log(32)) ** 2 / np.sqrt(192)
        scores[:, np.triu_indices(5, 2, 6)[0], np.triu_indices(5, 2, 6)[1]] = -np.inf
        probs = np.exp(scores - scores.max(-1, keepdims=True))
        att = np.einsum("hij,jhd->ihd", probs / probs.sum(-1, keepdims=True), v)
        x += post(linear("self_attn.o_proj", att.reshape(5, -1)))
        h, post = conv("mlp_conv", rms(x) * tensor("post_attention_layernorm.weight"))
        g = linear("mlp.gate_proj", h)
        x += post(linear("mlp.down_proj", g * sigmoid(g) * linear("mlp.up_proj", h)))
    h = rms(x[1:]) * d.tensor("norm.weight")
    logits = mat(m, "lm_head.weight", h)
    state = mat(d, "candidate_selector.hidden_projection.weight", h)
    prev = d.tensor("candidate_selector.predecessor_codebook")
    succ = d.tensor("candidate_selector.successor_codebook")
    ids = [SEP]
    for scores, hidden in zip(logits, state):
        top = np.argsort(-scores, kind="stable")[:32]
        rerank = scores[top] + succ[top] @ (hidden * prev[ids[-1]])
        ids.append(int(top[rerank.argmax()]))
    return ids[1:]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path("."))
    args = ap.parse_args()
    gpu = replay(args.root)
    cpu = oracle(args.root / "raw")
    print("CPU", cpu)
    assert gpu == cpu
