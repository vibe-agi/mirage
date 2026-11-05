# Drafter mHC twins: candidate and window plan (2026-11-05)

Candidate `cand/mhc-20261105` (4ef3364) = main 1d45567 + `exp/mhc-sn5` (8ed155f, 1815c8c, 5276c31) +
`exp/mhc-split-pdl` (77e81c7). Two switches, both default off; with both off the serve runs today's kernels.

| Switch | Replaces | Where | Bits |
| --- | --- | --- | --- |
| `MIRAGE_V41_DSPARK_MHC_SN=1` | `cublasGemmEx(T, N, 24, 5, 20480)` FP32 pedantic = cuBLAS 13.0.2.14 `gemmSN_TN_kernel<float,128,16,2,4,6,7,false>`, 3 CTAs, ~157 us L2-cold | the DSpark drafter only: `launch_dspark_mhc` (3 attention stages) and `launch_mhc` at 5 rows (3 ffn_prepare): 6 calls per draft step, ~0.9 ms | the same order, 48 CTAs, one PDL launch (`mirage_v41_mhc_dot_sn`); drafts must stay identical |
| `MIRAGE_V41_MHC_SPLIT_TWIN=1` | the admitted Sinkhorn split cubin (`hc_split_sinkhorn_kernel__kernel`), the one non-PDL kernel of the span's mHC chain | the verify span (`mhc_split`, 80 per span), `launch_mhc`, the drafter (6 per draft step) | the same instructions plus the PDL pair (`mirage_v41_mhc_split`) |

Expected: SN ~0.8 ms per draft step (~1.8 % of a cycle); split 0.1-0.25 ms per span if the removed launch gaps
are real (R2's router PDL measured as noise, so this one may be below resolution).

## Done offline (no GPU)

- **cuBLAS identity.** The serve maps `libcublasLt.so.13.0.2.14` (sha256 62bb7cc5..), copied read-only from the
  rank 3 process; the n = 5 order is derived from that build's sm_120 cubin (`gemmSN_TN`, 8 rows x 16 K lanes
  per CTA, 256-wide K steps, per step `acc = +0; 16 ascending fma`, `S_l += acc` in shared memory, then
  `S_0 + .. + S_15` sequentially, `+ 0`). Fable derived it; reviewed against the SASS here (the six 16-FFMA chains
  from the zeroed accumulators with their shared/global offsets, the fold, the lane sum's LDS.128 layout).
- **Split twin identity.** Rebuilding `aot/sources/mhc.cu` with the pinned nvcc 13.0.88 + TileLang 0.1.12 headers
  reproduces production's cubin SASS (bc70 `out/native/resident-aot/cubins/mhc.cubin`, 7672b90b..); the twin
  object (plugin flags, sm_121a) is that kernel's 493 instructions + PREEXIT/ACQBULK (`aot/sass_equiv.py`: first
  16 as a multiset, the other 477 identical, 186 FP instructions). Re-checked on the merged candidate.
- **SN twin SASS** (sm_121a): 320 FFMA in 20 chains from RZ, 192 FADD, no FMUL / FTZ / local memory, PDL pair.
- **Compiles** with nvcc 13.0.88 (`-Xcompiler=-Wall,-Wextra,-Werror`): decode_twins_v41.cu, mhc_split_v41.cu,
  prefill_mhc_v41.cu, both new tests; plugin.cpp + both `.inc` with g++ `-fsyntax-only -Werror` (stub cubin
  headers). Not done: the CMake build and link, any GPU run.

## Window (needs the service; ~2-2.5 h, the first ~40 min fully down)

Paths: `T=/home/null/mirage-q/work/build/mirage` (bootstrap tree on bc70), `OUT=$T/out/native`,
`B=$OUT/backends/deepseek_v41_ffn`, image = the bootstrap image (R1 used `c5cfdf9f11e4`; take the ID from the
tree's `image` receipt), `R=runtime/experiments/deepseek_v41/tp4/autoresearch/redeploy.sh`.

1. **Snapshot + stop** (down from here): `$R snapshot pre-mhc-20261105`; stop the unit.
2. **Source + build** (bc70, ~10 min): `tar cf $T/source-pre-mhc.tar -C $T src`; apply
   `git diff main cand/mhc-20261105 -- runtime/backends/deepseek_v41_ffn` to `$T/src`; `$T/build.sh
   mirage_deepseek_v41_serve mirage_deepseek_v41_mhc_sn_test mirage_deepseek_v41_mhc_split_twin_test
   mirage_deepseek_v41_decode_twins_test mirage_deepseek_v41_prefill_attention_test
   mirage_deepseek_v41_dspark_attention_test` (must be `-Werror` clean).
3. **GPU tests** (bc70, service stopped, ~15 min), each as
   `docker run --rm --network none --gpus all --memory=20g --user 1000:1000 -e HOME=/tmp [-e ENV=V] -v $OUT:$OUT:ro
   -w $B --entrypoint /bin/bash IMAGE -c "./TEST ARGS"`:
   - the image's cuBLAS: `sha256sum /usr/local/cuda-13.0/targets/sbsa-linux/lib/libcublasLt.so.13.0.2.14` =
     62bb7cc5.. (else the derivation does not apply: stop);
   - `mirage_deepseek_v41_mhc_sn_test`: `61 cases, 0 failing`, `orders matching cuBLAS on every case: derived`,
     counters at zero, timing; again with `MIRAGE_V41_PDL=0 ... --no-time`; and with `CUBLASLT_LOG_LEVEL=5
     ... --no-time` to record the kernel cuBLAS picks;
   - `mirage_deepseek_v41_mhc_split_twin_test` (PDL on, then `MIRAGE_V41_PDL=0`), then `--time`: bit-identical;
   - `mirage_deepseek_v41_decode_twins_test` (unchanged n = 1 twin): green;
   - `MIRAGE_V41_MHC_SPLIT_TWIN=1 mirage_deepseek_v41_prefill_attention_test --components`: the span mHC through
     the twin vs the decode reference (cubin), bit for bit;
   - `mirage_deepseek_v41_dspark_attention_test` with both switches on: green as with them off;
   - `$R gates` (the standard kernel gates).
   Any mismatch: restore `source-pre-mhc.tar`, start the unchanged release (nothing deployed), stop.
4. **Deploy the candidate serve, switches off** (`SERVE_PATH=$OUT/.../mirage_deepseek_v41_serve $R release`, ~3 min).
5. **Replay: drafts identical** (two restarts, ~15 min): `EXTRA_RANK_ENV` +=
   `MIRAGE_V41_DSPARK_REPLAY=/home/null/mirage-tp4/trace/code-trace.bin:/home/null/mirage-tp4/trace/prose-trace.bin`
   `MIRAGE_V41_DSPARK_REPLAY_OUT=/home/null/mirage-tp4/trace/mhc-off` (switches off), then `.../mhc-on` with both
   switches on. Per rank and trace: `dspark_replay.py check mhc-off/X.native-rankR.bin mhc-on/X.native-rankR.bin`
   must print `"identical": true` (draft tokens and confidence equal; the files' step_ms differ by design), the
   JSONs' acceptance equal, and the drafter footprint line within its reserve (the SN scratch adds 0.6 MB).
   Then drop the two REPLAY entries.
6. **Release gate, switches on**: `ops/gate.sh gate-mhc-20261105` (harness, joint identity, 16K / 50K, 30 s pause,
   44 replays, health; ~30 min).
7. **Same-binary A/B** (`autoresearch/arm.sh`, ~50 min, nobody else on the service): A (both off), S
   (`MIRAGE_V41_DSPARK_MHC_SN=1`), SP (both on), A' (both off); harness clean runs + the seeded sampled probe,
   outputs identical in every arm.
8. **Decide** (per switch): keep SN if S beats A/A' by >= 1 % with every guard PASS; keep the split twin only
   if SP is not below S (it is exact, so a neutral result costs nothing, but a slower one is reverted). Keep: add
   the kept switches to `ops/cluster.ours.json`, re-render `production.conf`, `$R snapshot rel-mhc-20261105`,
   release record + tag. Discard: unset the switches (same binary) or restore.

## Rollback

- Same binary: remove the switches from `EXTRA_RANK_ENV` and restart (~3 min); with both off the code paths are
  today's (cuBLAS, the admitted cubin).
- Previous release: `$R restore rel-r1-20261104` (serve 7fb87749 + `MIRAGE_V41_RDMA_PDL=1`, frontend 9223c9b5),
  ~5 min. bc70's bootstrap source: `tar xf source-pre-mhc.tar`, then rebuild before any later release.
- Model weights, packages, stages and the drafter bundle are not touched: no payload re-validation.
