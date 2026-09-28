# Official Target layer-0 M=2 diagnostic

This offline probe compares two real execution branches from identical fresh
four-token prefixes (`9703, 11, 1879, 0`): suffix tokens `358, 2776` are run as
two sequential M=1 calls, then as one true M=2 layer call at positions 4 and 5.
It freezes hidden/residual outputs, both causal TopK rows, and complete
before/after/XOR cache artifacts. Both branches then execute the same token at
position 6 as a real M=1 continuation, freezing its output and post-continuation
cache. This distinguishes a harmless current-output difference from state that
can contaminate later decode. Differences are reported, not waived: the frozen
Worker profile explicitly says `batch_invariant=false`.

The probe also freezes the unquantized `wk_weights_proj` output. This locates
whether any FP8 indexer-cache difference originates in the batch-shaped linear
projection or in the later per-token norm/RoPE/cache-write kernel. Short causal
rows do not qualify TopK ranking because `index_topk=2048`; a separate boundary
probe at causal length 2049 remains required.

`boundary.py` is that separate gate. It builds a 2048-token sequential prefix
once, clones the complete byte-identical cache into both branches, and compares
two sequential M=1 calls with one real M=2 call at positions 2048/2049. Both
branches then execute the same M=1 continuation at position 2050. This is the
first causal length where the 2048-wide indexer output must rank and exclude a
token rather than return the complete history.

The upstream persistent TopK kernel selects the correct set but collects its
indices through atomics, so their order is not stable across fresh processes.
Because sparse attention reduction observes that order, an unordered reference
cannot satisfy Mirage's exact gate. The boundary probe therefore canonicalizes
the already-selected set by ascending token index before attention. It does not
change membership or relax any floating-point threshold; Mirage's native TopK
path must implement the same ordering contract.

Both branches are allocated from independent clones of the same prefix and
start with a reset workspace. The boundary receipt also freezes valid causal
indexer logits and the exact query consumed by sparse MLA, and binds the
upstream source, the image's admitted SM120 source patch, and the mapped native
provider. Provider logits outside each row's causal extent are undefined; only
the detached evidence copy has that inactive tail zeroed.

Host-only contract tests:

```sh
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=runtime/experiments/glm_moe_dsa \
python3 -m unittest target_batch_reference.test_capture -v
```

The CUDA probe must run in the pinned image on GB10 with the official snapshot,
image binding and pinned vLLM checkout mounted read-only. It is diagnostic only;
it does not change Mirage Runtime, ABI, Plan or AOT packages.
