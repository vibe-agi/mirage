# Native parity: remaining measured GPU work

2026-09-13 status: this parity subtask is **paused, not achieved**. The final
compact control remains51.7957 vs normal-vLLM53.3542tok/s. The one matched
Nsight/warmup audit is complete at bounded major-kernel extent; no single
proven cause warrants another blind sweep. Continue the user-authorized
[exact demand-cache capacity experiment](qwen3-demand-cache-pivot.md).
Older acceptance and negative tile results below remain historical evidence.

2026-09-12. Continue the same fully resident official Qwen3-30B-A3B-FP8
control on one GB10. Retained native48.6499 vs normal Graph vLLM53.0947tok/s
in three interleaved groups. Parity remains open. The official GLM753B/N-node
capacity target is not replaced; its former Goal remains paused.

## Non-negotiable contracts

Keep Adapter -> CUDA-ready Package -> Generic ModelRuntime -> v1 Plugins ->
native CUDA. Preserve original Package/Binding/Activation, frozen reference,
precision, rounding, Expert IDs and original-order reduction. No online JIT,
repack, Python/Torch/vLLM, or launch allocation. No commits/pushes. Keep each
qualified binary and failed experiment immutable; Main schedules GPU work.

## This bounded sequence

1. Strengthen the real ResidentExpertWindow public-interface regression from
   six errors to every one of the eight route ordinals, exact error flags,
   all-invalid indices, untouched output/guards, and same-context Oracle
   recovery after every error. Run first against the retained serial helper.
2. Parallelize only the existing actual Router/PageTable validator, whose
   measured mean duration is0.488ms/decode. Keep generation/address/ready and
   sticky status checks; never trap or skip an Expert. Two deterministic AOT
   builds, unchanged GEMM products, full valid/negative Oracle and memcheck.
3. Independently inspect heavy-GEMM launch/TMA/cache contracts rather than
   guessing from equal shape. The C1024-overread hypothesis is already ruled
   out. Check actual upstream cache-hint semantics if a mismatch is suspected.
4. If useful, examine exact-order Norm reduction and proven workspace liveness
   at existing Plugin seams. Do not conflate bytes avoided with speedup, use
   uninitialized inputs, change floating-point reduction order, or expand a
   general scheduler. Keep each candidate separable.
5. Retain a change only after real complete1024/256/reset and tail generation,
   fixed intermediate operator references, native Release/SAN/device checks,
   and three interleaved current-vs-candidate runs. Recheck normal graph-enabled
   vLLM before a parity claim. Profile timings alone cannot close the target.

## Ownership and acceptance

Main exclusively owns shared contracts/CMake, build scripts, integration,
reference comparison and GPU scheduling. Scoped agent work is non-overlapping:
one owns only routed validation glue and its native public-interface probe;
another performs read-only workspace/reference liveness review. No broad new
infrastructure is authorized by these tasks.

- [x] Retained serial helper passes expanded66-case/8-ordinal GPU test.
- [x] Parallel helper AOT/native/66-case/memcheck pass without reduced checks.
- [ ] Actual cache/TMA contracts checked; discard unsupported explanations.
- [x] Parallel/Norm/trim/direct-GQA candidate complete generation/reset and
  three-pair measurement:48.9169→51.5178tok/s. The prior normal-vLLM53.0947
  is not yet matched; a fresh reference comparison remains necessary.
- [ ] Necessary exact-preserving follow-up, followed by independent review.
- [ ] Normal-vLLM performance parity plus unchanged correctness gates.

Full-model intermediate/Router qualification and complete physical UMA
accounting remain separately open; generated-ID equality is not substituted.

## Next large kernel slice: explicit BM32 tiles

Two AOT-only candidates: BM32/BN128/S3 and BM32/BN256/S2, both128 math plus
128 TMA threads, EpiSubM32, unchanged FP8/FP32/BF16 semantics and K traversal.
Conservative source-derived dynamic shared-memory bounds71680/92672B, not
claimed as upstream observations. Exact ELF launch bounds must be256 threads.

Physical workspace stays512 rows in eight64-row slots. A private scheduler
wrapper enumerates256 virtual rows and doubles the returned M-block index;
this avoids the naive BM32 mapping that leaves24/48 persistent CTAs idle.
All eight real Expert IDs remain authoritative. Restore full scratch clear for
these candidates so every unused output/padded row remains exactly zero.
The entire original consumer/MMA/epilogue source suffix remains byte-identical;
record the changed scheduler wrapper and stricter geometry guard honestly.

- [x] Exact template/TMA/guard/wrapper source checks and CLI RED→GREEN.
- [x] Two independent AOT builds per tile; same binaries/header and actual
  256-thread ELF bounds. Native numerical/complete-model gates are next.
- [x] Both tiles pass all fixed active-row intermediates, full padding-zero,
 66 negative cases/recoveries and CUDA memcheck before whole-model timing.
- [x] Both complete model/reset/tail pass. Single full-run observations are
 50.77tok/s (BN128/S3) and48.36 (BN256/S2), slower than the51.52 paired retained
 compact candidate. Neither BM32 variant is promoted; no numeric gate waived.
- [x] One follow-up candidate keeps BM64/eight math warps: BN256/S2/EpiSubM32,
 full512 physical rows/original scheduler, source-derived101120B conservative
 shared allocation. Check actual device admission, fixed Oracle and complete
 timing before considering this wider tile. It passed all gates but regressed
 to48.98tok/s with actual register spills; not promoted.
- [x] Final bounded tile BN192/S2/Epi32: no ptxas spills, unchanged real W2
 N2048 with its TMA tail, all Oracle/padding/66/memcheck and full/reset/tail
 generation pass; single run51.70tok/s is near compact, not a proven gain.
- [x] Three fresh interleaved compact/BN192/normal-vLLM groups completed:
 51.7957/51.4603/53.3542tok/s. Compact wins every native pair and reaches97.079%
 of normal vLLM; parity and first-token latency remain open.
 Select only from these two already-correct candidates; no additional tile
 sweep this round. No new general autotuner. Next compare actual kernel/fusion
 paths with equal profiler/warmup conditions before selecting another change.

One discarded explanation: no-CUPTI SDK timing shows Graph CPU submission
median4144ns across510 calls, not the approximately0.9ms profiler number.
Do not continue optimizing host Graph submission based on that inflated trace.
