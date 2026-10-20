# 1017 performance and recoverable serving

User approval: after reviewing the measured ~18 tok/s service and the defects in `8edf0bd`, the user requested that we proceed with optimization. This authorizes the implementation, measurements and necessary controlled deployment. Preserve a working service while preparing changes; retain rollback before switching.

**Authorization update, 2026-10-20:** the user is now using the restored service
and requests approval before the next deployment. This supersedes the earlier
permission for automatic deployment: continue code work and offline validation,
but ask before deployment, restart, live configuration changes, or disruptive
experiments. Apply the incremental-validation agreement in `AGENTS.md`; unchanged
model bytes must not be rehashed merely because runtime code was rebuilt.

## Selected approach

Keep official1017 + the selected1017 drowzeys overlay, original MXFP4/FP8 arithmetic, attention Q/DQ, default thinking, four1M histories and exact rollback. The fast service already uses the95ed native binaries with explicit runtime settings. Remove the unqualified replicated-expert/implicit-placement experiment introduced by8edf; it is not needed to reproduce the speed gain. Do not translate1017 to oldNVFP4 or disable source/target validation.

Introduce an optional, closed, native-only `performance` generation policy. It is independent of the immutable model-stage `scheduling` policy; a runtime performance change must not rewrite accepted stage receipts, weights or their memory ledger. The existing default is byte-compatible when the field is absent. A selected policy must be emitted identically after supervisor recovery and included in operator policy identity.

The first admitted policy is explicit about `resident_device_copy`, `shared_split`, `lookahead`, `lookahead_k`, and prefill mode/quantum/duty/contended quantum. Boolean types are exact; lookahead_k is an integer1..6. Prefill uses existing backend limits: fixed or adaptive; quantum8192,16384,32768; duty75 or100; adaptive contended quantum8192. No speculation/joint decode changes. Default comparison matches current fixed16384/duty75; evaluate adaptive32768/duty100 separately. The existing8GiB reserve and activation ceiling remain enforced.

RDMA requires more than four environment variables. Add an optional native host transport closure with pinned ordinary library/provider/config files, explicit runtime destinations, allowed RDMA device nodes with observed type/major/minor identity, and memlock limits. Verify bytes before mounting and include loaded libraries in the existing full runtime-file verification. Bind the closure and hardware selection to the policy and require both hosts agree on logical settings. Do not grant privileged containers, broad device-directory writes or arbitrary loader paths. Socket mode remains available and unchanged without a transport closure.

## Verification and measurement

Add a real CPU regression proving a self-declared full expert plan cannot admit missing/mismatched activation or composition data. Test performance validation, generated native/frontend environments, immutable package identity, normal socket compatibility and operator recovery policy equality. Test RDMA closure construction and rejection without needing a GPU, then verify actual transport on both machines.

Use current95ed binary + measured configuration as the baseline. Freeze synthetic short,16K and64K inputs; use identical sampling, default thinking, output limits and controlled cold/warm cache conditions across candidates. Report TTFT, first visible text, prefill throughput, decode throughput, cache reads and complete-task latency separately. Preserve original failed quality observations. Compare deterministic output/oracles on math, dependencies and tool continuation; do not use success at transport/protocol tests as proof of model quality.

Prepare all code/builds/recipes before stopping the live pair. Reuse the existing accepted3b model stages and original approvals. New runtime releases must contain actual new source/build/evidence identities. After promotion verify API/Claude, cache, identity, measured speed, graceful restart and supervisor recovery. Keep old source/build/model data and an executable rollback recipe. No workstation-specific home paths or credential values in tracked changes. Do not push or merge to another branch without a new instruction.

Complete this iteration with a committed, supervised deployment that retains the measured decode gain and with controlled evidence for any further selected prefill/cache improvement. List residual optimization and quality work honestly; never claim there is nothing left to optimize.
