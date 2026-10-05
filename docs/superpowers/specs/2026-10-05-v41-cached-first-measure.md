# Short hardware comparison for cached first-token scheduling

This executes the measured follow-up in [the reviewed candidate evidence](../../research/2026-10-05-v41-cached-first-token.md). The user prioritizes usable1M concurrency and speed, postpones long soaks, and already authorizes service windows, SDD execution and local merges. Baseline frontend15759422/source2f6d9d6 remains the qualified service; candidate product3c5ca10 is reviewed and CPU-tested, not hardware-qualified.

## Workload and evidence

Compare baseline and candidate with nativeff1a019, official weights/tokenizer,4x1048576 states,q4096,duty50,speculation/overlap/lookahead off. Use the same frozen short body (BR/http4-business-service-fixtures/request-a.json,237prompt/128output budget) and long body (v41-prefill-duty/http2-duty50-mixed-fixtures/request-a.json,16053prompt/128output budget). Confirm counts before load testing and retain hashes. Role/affinity metadata selects independent main sessions; request bodies, sampling and cache preparation are identical across versions.

Each fresh service case first records isolated short/long references, flushes the long owner's cache with a distinct short history, and retains/rewarms the short owner's original history. Start cold long work, observe its first native Yield, then submit the warm short continuation. Record actual admission and first content. Require short cache reuse=prompt-1, no replay Yield before its first token, and native short admission before long completion; insufficient coverage is not PASS. Do not require the implementation to meet a timing result through a simulated clock.

Also exercise cancellation after two independent streams each produce at least2content chunks: close one bounded4096-output-budget stream, verify its native cancellation and retirement, and require the surviving128-output-budget request to match its isolated reference. Cancelled requests count as completed/retired under the existing service statistic; do not repeat the old13-versus14 assertion mistake. Bound HTTP reads, frame/trace sizes, every wait and total case duration; preserve partial evidence on failure.

Use three repetitions per version in order A1,B1,B2,A2,A3,B3. Compare exact public content/usage/stop behavior plus native generated tokens, positions and digests against isolated references and across versions. Verify every normal request and intentional cancellation joins public/native/service evidence once; do not drop unsuccessful repetitions. Record warm TTFT and native accepted-to-first-token, full elapsed and gaps, long completion/progress, cancellation delay, both-machine temperature/frequency/memory/thermal counters and clean paired native shutdown.

A measured win requires all correctness/coverage/operating checks to pass, median warm TTFT at least20% lower, median long elapsed no more than10% higher, and cancellation retirement<=1s. Report all samples and tradeoffs. A missed threshold is a valid negative result; do not tune thresholds after measurement or claim deployment acceptance from metadata alone.

## Service handoff and recovery

Current passive controller1300259 is identity-pinned and would restoreint12 on a normal termination signal. Never terminate it as a shortcut. Both current1M native containers are retained (not auto-remove). Capture fresh frontend argv/environment/cwd/executable and launcher hashes, PID/startticks, container IDs/images/boot and current identity files without printing secrets. Confirm no active/queued/cancelling user request immediately before the window.

A separately reviewed bounded handoff may suspend only the captured controller using a verified pidfd/SIGSTOP, then stop both captured1M ranks with the existing identity-safe helper. The controller must be confirmed stopped before touching the service. Existing per-case paired controllers guard the GPU runs; root owns the complete window and recovery. No remote mutation by implementation/review agents.

The restoration target is this fresh capture of the current1M service. Keep its retained container IDs and pinned baseline executable/launcher. Start the retained worker, then the captured baseline frontend; preserve prior identity evidence before atomically updating its live frontend-identity record to the new verified PID/startticks. Preserve log history. Confirm both native ranks, hashes,1M/four-slot health, boot/links and unchanged thermal counters before SIGCONT of the original controller. Verify its current process identity and a new healthy passive observation. Restore the baseline even after a measured candidate win; promotion is a separate evidence-based operation.

Idempotent cleanup must distinguish already-restored state, absent/stopped test containers, unknown identity and failed stop. Do not resume a stale controller or start another model while a test rank could still run. A safety incident or unreachable/unknown rank leaves explicit recovery-pending evidence rather than a false restoration claim. No reboot, firmware/power/clock change or oldint12 capture as current rollback authority.

## Bounds and delivery

Prepare and review all changed helpers before suspending the service. Reuse the frozen HTTP/SSE/native observer, case factory and paired controller where their contracts fit; no new scheduling framework or product change. Build the ARM candidate from a frozen archive with the existing offline toolchain/cache only after model memory is released, preserving the baseline binary. Measure on the original hardware, not a CPU speed surrogate.

Budget the maintenance window to1500seconds including build, six short cases and restoration reserve; abort further cases in time to restore the1M baseline. No full1M fill,2h/24hsoak or replacement-weight payload download. Preserve failures and real artifact hashes, write the measured report, merge passing owned harness/docs and remove only this owned branch/worktree. Local harness quality and runtime performance are separate verdicts.
