# NVFP4 source acquisition gate — 2026-10-08

The archived two-Spark expert probes satisfy the approved prerequisite for
downloading the full NVIDIA checkpoint. This is a **compute-only acquisition
decision**, not a whole-model speed, quality, deployment or stability result.

Source: `nvidia/DeepSeek-V4.1-Flash-NVFP4` at
`3431dde3247c13b5957f682b1e3c6fcae2566079`. The three metadata files and 48 shards
total **527,309,019,882 bytes**. Acquisition uses `https://hf-mirror.com` and the
reviewed resumable downloader at `86c546c`; every file must pass the existing
size, pinned hash and shard-header checks before a completed receipt is written.

The historical native probes identify source commit `8310200`, hardware compute
capability 12.1, native `sm_121a` code, 3,366 synchronized projection launches per
host, reference-code equality, FP64 projection checks and row invariance across
512 distinct captured rows. The two linked binaries differ, while PTX and
normalized SASS hashes match. These are historical measurements; this review did
not rerun or relabel them as results from the current implementation.

Fresh-at-`8310200` layer-0/expert-0, 300-input-token capture results, medians of
three timing repetitions (milliseconds per full expert):

| Host | Rows | NVFP4 | Retained W4A8 | NVFP4 time change |
| --- | ---: | ---: | ---: | ---: |
| spark-2a59 | 1 | 0.123571 | 0.044147 | +180% |
| spark-33bb | 1 | 0.116525 | 0.040282 | +189% |
| spark-2a59 | 256 | 0.214179 | 0.273098 | −21.6% |
| spark-33bb | 256 | 0.260157 | 0.321437 | −19.1% |
| spark-2a59 | 512 | 0.389552 | 0.489507 | −20.4% |
| spark-33bb | 512 | 0.355834 | 0.502758 | −29.2% |

Every recorded NVFP4 timing at rows 256/512 is faster than every matching
baseline timing on its host. **All fresh rows 1–128 medians regress.** This is
sufficient for the plan's one-improved-workload acquisition gate, but decode
and aggregate prefill performance remain unqualified. The current routed
prefill implementation must also use expert row batching to realize the
component's large-row benefit; component throughput cannot be reported as
whole-request throughput.

The older three-layer/two-prompt matrix corroborates large-row gains, but its
Worker receipts lack the integrated binary identity fields. The integrated
receipts cover only layer 0/input 300. FP64 checks cover the first row of each
projection, and the independent guard summaries are retained; this archive does
not contain the original full telemetry, executable files or cross-host output
payloads. Three timing repetitions do not establish a production latency SLA.

[Machine-readable evidence](2026-10-08-v41-nvfp4-acquisition-gate.metrics.json)
contains the exact fresh receipts, baseline receipts, binary identity, their
raw-byte hashes, a 73-file historical evidence manifest, every fresh full-expert
measurement and the explicit `promotion_qualified: false` gate. The separate
[routed correctness report](2026-10-08-v41-nvfp4-routed-correctness.md) records the
later bounded integration fixes and tests; it does not replace these performance
measurements. Full-source assembly, overlay, public release build and the frozen
model/client qualification remain required before any production claim.
