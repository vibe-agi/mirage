# V4.1 EP2 versus colsplit prefill attribution — 2026-10-12

The EP2 gate repair in `ca84312ca2e7bfb884145fbd014b6c659bd14718` passes on
both Sparks. With production transport/owner settings, three subsequent
in-process 16K prefills have median **17.061 s for EP2 and 17.498 s for
colsplit (+2.56% wall time)**. All 56 retained rank/case records have identical
logits, state, checkpoints, generated-step/final-state hashes and next token.

The profile does not support attributing the regression solely to the new
all-gather. Colsplit replaces the old routed all-reduce and roughly doubles
projection/quantization/initialization launch counts. The next optimization
should address that repeated work before changing the communication format.
This round changes diagnostic tooling and documentation, not inference kernels.

## Evidence and scope

[Raw logs, build receipts and summaries](data/2026-10-12-v41-prefill-profile/)
include both ranks, successful closes, failed-step counts and all output
hashes. `summarize.py` validates the complete pairs and regenerates
`comparison.json`. The native ELF hashes were checked against the two build
receipts; both builds' native/CPU/frontend phases passed.

- Same `ca84312` binaries for both package layouts; NVFP4 backend, 8 GiB host
  reserve in the stage profiles, 4,094 EP2 or 8,187 colsplit arena slots.
- Synthetic seed 671, prefix 0, 16,384 prompt tokens, `mode=layer`, checkpoints
  at 5,461/8,192/10,922/16,383, one subsequent generated token (223).
- W2 staging and prefill overlap enabled. Diagnostic resident-state count and
  joint width are 0; this is not the HTTP four-history workload. `layer` also
  differs from serving's CED path.
- Production settings explicitly set batched owner/shared split to 1,
  `NCCL_PROTO=^LL128`, and `NCCL_MAX_NCHANNELS=2`, over IB/RoCE.
- The first run in each process is retained separately: CUDA lazy loading,
  cold expert state and rank activation skew affect it. Subsequent runs reset
  model state, retaining code/expert-cache state. They are not all-cache-hit
  claims and do not measure cold HTTP TTFT.

The first measurements (`CXE1/2/3`, `CXC1/2/3`, `CXEN`, `CXCN`) used the
historical intent's defaults: Simple/16 channels, batched owner/shared split
off. Those matched diagnostic comparisons are retained separately. Their
five later-run samples per arm show +2.18% median wall time. They must not be
silently labeled production settings. `CXEP/CXCP` and `CXEPN/CXCPN` are the
explicit production-setting follow-up.

## Uninstrumented production-setting comparison

`CXEP` then `CXCP`, four runs per process. Each entry is the larger of the two
ranks' reported times, in milliseconds. The first sample is excluded from
the later-run median, but retained in the data.

| Run | EP2 | colsplit |
|---|---:|---:|
| First in fresh process | 19,508.1 | 21,850.0 |
| Subsequent 1 | 17,061.4 | 17,435.4 |
| Subsequent 2 | 17,041.7 | 17,506.0 |
| Subsequent 3 | 17,085.4 | 17,498.3 |
| Subsequent median | **17,061.4** | **17,498.3** |

One fresh process per production-setting arm and one fixed synthetic prompt
are sufficient to locate a next experiment, not to replace the earlier HTTP
benchmark or claim a universal regression percentage. No inference speedup
was introduced in this round.

## GPU and host attribution

`CXEPN/CXCPN` profile both ranks with nsys, using a single layer-mode case.
`prefill_profile.py` reads the SQLite exports. Its GPU window begins at
`expand_rows`, after the embedding all-reduce, and ends at the first greedy
argmax (the final prompt token). It excludes activation, the initial rank
rendezvous, post-prefill state hashing, and the subsequent generated token.

This boundary matters: the earlier `CXCN` Worker spent **4.710 s** in the
entry collective, waiting for the Head to finish activation; production
`CXCPN` has **1.847 s** of the same entry wait. The two ranks' windows after
that collective agree within 0.1 ms. Counting the entry wait as communication
overhead of the split would be incorrect.

Times below are milliseconds. Kernel sums can overlap other streams. Host
API totals also overlap GPU execution and cannot be added to the GPU totals.

| Production-setting trace | EP2 rank 0 / 1 | colsplit rank 0 / 1 |
|---|---:|---:|
| GPU window after entry | 18,675.50 / 18,675.52 | 19,014.74 / 19,014.76 |
| GPU busy interval union | 16,933.65 / 17,616.99 | 17,143.97 / 17,711.46 |
| GPU idle inside window | 1,741.85 / 1,058.54 | 1,870.77 / 1,303.30 |
| CUTLASS GEMM kernel sum | 2,458.12 / 2,600.00 | 2,467.57 / 2,449.85 |
| Quantization kernel sum | 259.20 / 267.75 | 548.48 / 559.39 |
| GPU memset sum | 51.86 / 62.34 | 112.44 / 106.41 |
| All-gather kernel sum | 123.09 / 83.06 | 1,687.79 / 2,194.94 |
| All NCCL kernel sum | 3,388.79 / 3,749.19 | 2,985.24 / 3,483.47 |
| CUDA kernel launch calls | 88,519 / 91,524 | 171,712 / 171,712 |
| CUDA async memset calls | 45,618 / 47,394 | 92,745 / 92,745 |
| CUDA async copy calls | 6,685 / 6,974 | 13,464 / 13,464 |

Rank 0's kernel-launch host API sum grows 2.024 → 3.297 s; its memset API sum
grows 1.029 → 1.825 s. These are diagnostic totals, not exclusive CPU or
critical-path savings available to an optimization. Quantization adds about
0.29 s per rank; split activation permutation adds about 0.155 s, with other
split combine/initialization work and some offsetting savings. The GEMM total
is nearly unchanged on rank 0, and smaller on rank 1.

The approximately 1.7 s rank-0 all-gather measurement includes waiting for
the peer and other gathers in this bounded window. It is not pure wire time,
nor 1.7 s of net extra work: the former routed all-reduce has disappeared.
In this pair, the total NCCL kernel sum is lower with colsplit on both ranks.
The measured post-entry window is 0.339 s longer, while the uninstrumented
later-run median increases by 0.437 s. They describe different cache/loading
and instrumentation conditions and should not be forced into one budget.

## Next implementation experiment

`launch_colsplit_wave` visits all experts on each rank and invokes the
existing gathered projections for each half. W1/W3 still quantize full hidden
inputs; W2 quantizes the gathered full intermediate. Those repeated operations
explain why half-width matrix math does not halve launch/quantization work.

1. Prototype fewer projection initialization calls, preserving padded FP4
   codes/scales and per-projection non-finite flag behavior. The current
   `nvfp4_project_gathered` separately clears the padded input area and error
   word for every large projection. A contiguous initialization layout is a
   small first candidate; its benefit is unmeasured.
2. If needed, batch projection/quantization launches across experts while
   retaining per-expert input scales, gathered row order, K accumulation order
   and the existing output contract.
3. Revisit activation communication overlap/quantized gathers only after
   measuring the above. Quantized gathers must preserve the cross-rank W2
   error flag semantics; current data does not justify bypassing that contract.

Before deployment, each candidate still needs both-host projection and
colsplit prefill GPU gates, generated token/proof identity, matched native
prefill comparisons and real HTTP checks. No candidate kernel is shipped here.

## Diagnostic fixes

The completed backend gate fix assigns `config.expert_backend` for EP2 as
well as colsplit. The paired runner now propagates either rank's failure,
requires PASS and a clean terminal record on both hosts, preserves literal
arguments and full hashes, and explicitly applies production overrides.
Single-mode `match=yes` is documented as self-comparison.

Four CPU tests cover both ranks, either-rank failures/missing terminal
records, shell argument preservation, interval union, startup/decode exclusion
and incomplete traces. They pass, as does shell syntax validation.

## Service restoration

The service is restored using the existing `llc2-7f43478ed55f-operator.py`
and its previously validated colsplit stages. Restoration evidence and HTTP
checks are retained alongside the profile data.

At 2026-10-12 08:43:50 UTC, generation `afc6979ecf40…` is `ready`, health is
`ok`, the supervisor is active and the maintenance pause is removed. Capacity
remains four 1,048,576-position slots. All 13 HTTP requests completed, with
zero failures, desynchronizations or sampling mismatches.

| Restoration HTTP check | Result |
|---|---|
| First 22-token prompt, 128 output | 12.07 decode tok/s |
| Two warm repeats | 21.88 / 21.72 decode tok/s |
| Fresh 16K prefill, short output | 1,234 prefill tok/s |
| Fresh 16K prefill, 128 output | 1,292 prefill tok/s; 15.05 decode tok/s |
| Four concurrent requests | 512 output tokens; 12.15 aggregate tok/s |
| Fixed identity prompts | Both 16,411-token prompts plus a short prompt, each 128 output tokens, exactly match both retained EP2 and colsplit texts |

All fixed identity requests report zero cached input tokens. These checks
confirm recovery of the existing service; they are not a newly optimized
inference result, a filled-1M test or a long-duration stability qualification.
