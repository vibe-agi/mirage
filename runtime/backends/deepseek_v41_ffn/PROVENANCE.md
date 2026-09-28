# DeepSeek-V4.1 native artifacts

- Target: `deepseek-ai/DeepSeek-V4.1-Flash`
- Revision: `dba1be0a40aa45a94ad051997016db3960a90277`
- GPU contract: `sm_121`, NVIDIA GB10
- FP4 and FP8 GEMM/quantize cubins: frozen from the admitted TileLang-generated
  sources under `reports/deepseek-v41-flash-admission-20260919`.
- Layer-24 Indexer query GEMM: frozen from the same pinned official kernel;
  its generated-source and combined AOT receipts are under
  `native-layer24-reindex/aot`.
- Glue and Reindex kernels: Mirage-owned CUDA sources in `cuda/glue.cu` and
  `cuda/reindex.cu`, compiled AOT during build.
- TileLang license: copied into the build output as
  `LICENSES/TileLang-Apache-2.0.txt`.

Every imported cubin is SHA-256 gated by `CMakeLists.txt`; the online Plugin
loads embedded ELF cubins only and performs no JIT or weight repack.

2026-09-22: the Mirage-owned base-RoPE kernel now follows the pinned provider's
FP32 positive-pow, reciprocal, then position-multiply order. This replaces the
algebraically equivalent negative-pow expression without importing source or
changing the Plugin ABI. The [continuation evidence](../../../reports/deepseek-v41-flash-admission-20260919/prefill-decode-state/README.md)
records the provider/cubin identities, first divergent element and regression gates.

Historical fixed-two-chunk artifact: `cuda/glue_c16.cu` admitted C16 at
position 16: absolute causal indices and candidate masks, without changing
the original position-zero arithmetic. Two independent sm_121 AOT builds
produce SHA-256
`27a00a00150342a6776b61fd346cda197243e7ae1bea751a102ac4798efa3694`
(30,416 bytes, one ELF, no PTX). The private Plugin appends window/compressed
state and reuses the no-longer-live MHC `flat` scratch on the same stream;
workspace and Package/Plugin ABI v1 remain unchanged. This artifact identity
is not itself numerical qualification of repeated chunks.

2026-09-23: the aligned-C16 candidate supports every aligned start within the
existing 512-position implementation limit. It stages old ring rows before
commit and keeps per-query window index order. Its block-level candidate mask
matches the pinned provider's partial-newest-block rule. The new CMake-gated
34,272-byte sm_121 ELF has SHA-256
`b73fdc0c387fd4f0e059ea7aeab3df526a117cb46f9d72ce5b54d8f6e79e6bfa`;
two independent compilations agree, with no PTX and four expected CUDA entries.
This is Mirage-owned glue; upstream operators and licenses are unchanged.
[The aligned evidence](../../../reports/deepseek-v41-flash-admission-20260919/aligned-prefill/README.md)
separates passed primitive/native-replay checks from pending full-model gates.

2026-09-24: the model-private C16 Owner subset now groups rows with the same
Expert ID and passes their original FP8/FP4 operands to the already-admitted
up/down cubins with `M≤16`; C1/C2 keep the prior path. Mirage-owned glue packs
rows, applies the same weighted SwiGLU arithmetic, and scatters FP32 partials
in ascending Expert-ID order. No Package/Plugin ABI or online repack changed.
The `glue.cu` source SHA-256 is
`8b664120979a684d9878cddca28f49ded9a9017022ddfd170754912c38cd885b`;
two independent `sm_121` cubins match at
`7b27f3de25d722965adbfc79a155a58dd6b42fce962c9b450749ef94808f1053`
(one ELF, no PTX). The Owner-subset C1/C2/C16 Oracle, OwnerExecutor C16 gate,
CUDA memcheck and complete 40-layer C16 final-output hashes pass. Full details
and the measured end-to-end gain are in the
[performance evidence](../../../reports/deepseek-v41-flash-admission-20260919/aligned-prefill/grouped-state-only-performance.md).

2026-09-24: Mirage-owned `cuda/reindex.cu` source SHA-256
`f3a3f87c81aa062bcfd9401a165ca0044f40f925a2b8bb903b56f2a16be23532`
adds a bounded count/stride reduction entry for 512+1 Indexer scoring.
Two independent fixed-toolchain `sm_121` cubins are byte-identical at
`b81b30876ec5f46b7f4f7e334321e23249a531673a9dd7ed8a41bc7b919cb135`;
the CMake-generated cubin and embedded header match that hash. The ELF has
four expected CUDA entries and no PTX. Worker directly loaded the new cubin
and reproduced the pinned layer-24 global BF16 score byte-for-byte with
512+1 reduction. The separate full-model candidate SHA-256
`ed13c5d3e203e5a13b25ed177f9e046450bbb8e1945dfc2c543a9d96fddb45ef`
also passed the fixed 513-input cold/reset numerical gate: its full native
diagnostic directories are byte-for-byte equal to the prior candidate and
the position-512 official reference artifacts are exact. Its own complete
cold/reset CUDA memory gate exited 0 with zero errors, zero leaked bytes and
sanitized numerical outputs byte-for-byte equal to the ordinary run. This
bounded result still does not grant arbitrary long-context admission.
