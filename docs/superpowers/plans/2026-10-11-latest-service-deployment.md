# Deploy the latest service implementation

User authorization: deploy the latest NVFP4 service to both Sparks, keeping the
generic model/session implementation, 1M capacity and four resident slots.

- [x] Reproduce the checkpoint overflow in the shared TP2 session replica;
  bound each layer-major transaction by the active slot's checkpoint budget.
  Verify both ranks, slots with different budgets, rollback and exact tokens.
- [x] Build native and frontend artifacts from the full latest committed tree
  on both machines; retain the existing model/patch weights and previous build.
- [x] Start a fresh generation at `0.0.0.0:18971`; verify model identity,
  real generation, repeated and concurrent requests, and an external Tailscale
  request. Record the exact source/build identity and remaining test limits.

Ruling: the earlier composition plan's prohibition on live changes is superseded
by the user's explicit deployment request. Preserve unrelated dirty reports.
Ruling: the existing transaction guard does not bound checkpoint fan-out;
reproduce and fix that shared scheduling cause before deploying the new binary.
No extended 1M soak is required for this immediate deployment; the user asked to
defer very long tests and needs an accessible service.

Checkpoint regression: observed the exact overflow failure before the fix.
After splitting, an adjacent-hint case exposed the resident protocol's minimum
of two prefill rows; single-row pieces now use the existing step/checkpoint
commands. Focused regression and the complete TP2/session-state CPU suites pass.
Independent review found no remaining Critical/Important issue. Its coverage
note is retained: toy state tests do not prove real store eviction behavior;
legacy one-buffer replacement is unsupported and is not deployed or claimed.

Deployment completed from source `dd6e5c0e79de83a024f040cf0bd28d768023a01f`.
The first full Spark build exposed two GCC 13 JSON/string comparison errors;
explicit string extraction fixed both and the target-manifest CPU test passed.
Both full-source native/frontend builds and their tests passed. Rebuilt AOT
bytes and receipt identities were republished in a fresh release; no old AOT
qualification was transferred. The final generation passed eight external real
requests, including streaming, four concurrent requests and a 7,348-token
multi-turn prompt plus cached continuation. See the [deployment report](../../reports/2026-10-11-latest-service-deployment.md).
