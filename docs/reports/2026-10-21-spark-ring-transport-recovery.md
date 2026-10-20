# Four-Spark ring transport recovery — 2026-10-21

The new nodes' roughly 13 Gb/s outbound RDMA limit recovered after each node
rebooted with the final QSFP cables connected and its peers powered. Individual
logical paths now reach approximately 109 Gb/s. Two concurrent paths over the
same C–D physical link achieved **98.04 + 98.04 = 196.08 Gb/s**.

This is transport and small GPU-collective qualification, not a four-host model benchmark. The unchanged
two-host model service remained online. Four-host model execution, numerical
comparison, memory admission and inference timing are separate pending gates.

## Topology and scope

| Label | Host | Physical port 0 peer | Physical port 1 peer |
| --- | --- | --- | --- |
| A | spark-2a59 | B | D |
| B | spark-33bb | A | C |
| C | spark-bc70 | D | B |
| D | spark-c4e4 | C | A |

Each physical port reports 200,000 Mb/s. Its two logical paths use separate
PCIe Gen5 x4 functions. The paths are `rocep1s0f0` / `roceP2p1s0f0` on port 0
and `rocep1s0f1` / `roceP2p1s0f1` on port 1. MTU is 9000.

All 16 directed jumbo-ping checks passed after the persistent ring profiles were
installed. Existing A–B port-0 profiles were retained. User-executed setup changes
and rollback are recorded in the task-local `mirage-ring-setup-20261020.py`.

## Intervention and measured results

Tests used host-memory `ib_write_bw`, one QP, 1 MiB messages, `-D 5 -f 1 -F`,
`--report_gbits`, explicit source addresses and the matching IPv4 RoCEv2 GID.
There was no GPU workload in these tests. Servers had bounded lifetimes and
were collected after each test.

| Payload direction | Before reboot, Gb/s | After source reboot, Gb/s |
| --- | ---: | ---: |
| C → D, primary path | 13.27 | 109.23 |
| C → D, secondary path | 13.18 | 109.17 |
| C → B, primary path | 13.28 | 109.27 |
| C → B, secondary path | Not measured before | 109.29 |
| D → C, primary path | 13.24 | 109.28 |
| D → C, secondary path | Not measured before | 109.29 |
| D → A, primary path | 13.24 | 109.26 |
| D → A, secondary path | Not measured before | 109.26 |

After C alone rebooted, C's two physical ports recovered while unchanged D → C
remained at 13.25 Gb/s. This was the decisive affected-control comparison.
B → C stayed at 109.25 Gb/s. Following D's reboot, A → D secondary and B → C
secondary measured 109.23 and 109.35 Gb/s respectively.

Physical NIC TX counters independently corroborated the post-C-reboot difference:
about 69.4 GB from C versus 8.54 GB from unchanged D during comparable roughly
6.3-second whole-process windows. These windows include benchmark setup and
warmup; they are not the benchmark's steady-state interval. The receiver's printed
perftest bandwidth is not an independent measurement because the sender's result
is exchanged with it.

Finally, two C → D clients ran concurrently, one per PCIe path on physical port 0.
Both reported 98.04 Gb/s, totaling 196.08 Gb/s. This is a single physical link's
aggregate test, not a sum of sequential results or a four-node collective.

All final probes exited successfully and their transient server units stopped.
The original A–B results, 109.27–109.28 Gb/s per logical path, remain the unchanged
control; their port-0 configuration was not modified.

## What was localized, and what remains unknown

Before reboot, RDMA Read separated the requester from the payload source:

- B reading C: 13.25 Gb/s, with payload traveling C → B.
- C reading B: 109.34 Gb/s, with payload traveling B → C.
- A/B Read control: 109.26 Gb/s.

The limit followed the new node as the source of payload, rather than only its
CPU posting loop. CPU affinity to a large core, temporary CUDA activity, and
8 MiB writes did not remove the limit.

The old and new nodes had matching kernel, GPU driver, NIC firmware, verbs
libraries and perftest binary. Privileged PCIe captures on A and C showed the
same 32 GT/s x4 link, 512-byte maximum payload/read request, and disabled ASPM.
Relevant NIC error and congestion counters were zero. The 27 W PCIe warning
also appeared on healthy A, so that warning does not distinguish the failure.

Boot history showed C/D initially had inactive links and NIC reinitialization.
Their root-port runtime-suspended counters were nonzero, whereas A's were zero.
Those observations and the controlled reboot recovery support a reset-sensitive
host/NIC initialization state. They do **not** identify a specific firmware,
power-management or kernel defect.

Comparable first-hand reports describe the same asymmetric limit and recovery
with final cabling connected: [NVIDIA forum observation](https://forums.developer.nvidia.com/t/379303/13),
[independent reproduction](https://forums.developer.nvidia.com/t/379303/14),
and [Spark report](https://forums.developer.nvidia.com/t/363461/10).
These are corroborating reports, not vendor confirmation of the mechanism.

No PCIe register, firmware, kernel, IOMMU, clock or security setting was changed
as part of recovery.

## New-pair GPU collective check

The existing `runtime/experiments/deepseek_v4/nccl_allreduce_probe.cpp` was compiled
from commit `107d5d9` in the same pinned native build image used by the old head,
then run with D as rank 0 and C as rank 1. Each GPU supplied FP32 values of
`rank + 1`; the probe checked every returned element was exactly `3.0`.

| Payload | Warmup calls | Measured calls | GPU time/call | Wall time/call |
| --- | ---: | ---: | ---: | ---: |
| 40,960 B | 10 | 1,000 | 26.406 µs | 26.409–26.410 µs |
| 1,048,576 B | 10 | 1,000 | 116.686–116.688 µs | 116.689–116.692 µs |

Both ranks exited zero with empty stderr at both sizes. NCCL logs identify
`rocep1s0f0:1/RoCE`, `Using network IB`, and both send/receive channels using
`NET/IB/0`. This check used one logical path, at most two channels, and
`NCCL_PROTO=^LL128`, matching the existing pair's channel/protocol policy.
Its explicit new-pair GID was 5. It did not test simultaneous use of both HCAs
by NCCL, nor the eventual four-host model critical path.

The first attempt correctly failed because the bare build image lacked
`libibverbs.so.1`. The working two-host service supplies its host RDMA dependencies
through read-only mounts. Reusing that exact mount set resolved initialization:
`/etc/libibverbs.d`, the verbs provider directory, and the host `libibverbs`,
`libmlx5`, `libnl-3`, and `libnl-route-3` libraries. The image and host libraries
were not upgraded. NCCL is version 2.28.3.

The native probe binary is 76,008 bytes, SHA256
`b4f2438f0399df99600b47cb65758c0910fb4cf4bf912f7509b8e437257b862e`.
The source SHA256 is
`5d6b317edf3cedd2acbb12b2a2b63b30c9d6d7359366ebfd20c415939971f607`.
Both hosts verified the transferred binary. The GPU checks used task-owned
containers with a 60-second process deadline, explicit RDMA devices, unlimited
memlock and 256 MiB shared memory, without privileged mode or extra capabilities.
All probe containers were removed after evidence collection.

## Operational consequences

1. Keep final high-speed links connected and peers powered during a planned node
   boot. If the asymmetric 13 Gb/s symptom recurs, capture the direction matrix
   and then reset the affected idle node; do not assume a topology bottleneck.
2. Validate the actual IPv4 RoCEv2 GID per HCA and selected source address. A/B
   port 0 currently uses index 3; new port-1 links and C/D port 0 use index 5.
   A fixed global index is incorrect. Empty GID-table slots may expose sysfs
   attributes that return `EINVAL`; only an exact populated address/type match
   is accepted.
3. Record boot identity with transport evidence. C changed to
   `f933e097-38bc-4ebb-8009-d20f98b5d248`; D changed to
   `920abcc0-edd1-47cd-ae53-c61c823ba4b6`. D did not reconnect within the initial
   150-second poll, but subsequently became reachable through both LAN SSH and
   Tailscale. A failed reconnect deadline alone is not proof the reboot failed.
4. Before promoting the model, measure the actual stage collectives and boundary
   transfers. Low average link utilization does not exclude latency, copies,
   synchronization or burst communication from the critical path.

The [LuZ network audit](2026-10-21-luz045-ring-network-research.md) supplies useful
comparison points for later NCCL experiments. Its custom NCCL source is absent,
and its fixed-GID script is unsuitable for these observed interfaces. No LuZ
binary, privileged launcher or environment bundle was deployed.

## Local evidence

Task-local, ignored evidence is under `reports/v41-1017-four-spark-20261020/`:

- `rdma-ring-results.json`, `rdma-direction-results.json`: original direction matrix.
- `rdma-read-preboot-results.json`: requester/source discrimination.
- `rdma-c-reboot-results.json`: C-only intervention and physical counters.
- `rdma-final-results.json`: remaining affected paths after D reboot.
- `rdma-dual-rail-results.json`: concurrent physical-link aggregate.
- `new-pair-nccl-40960-results.json`: failed bare-image dependency check.
- `new-pair-nccl-{40960,1048576}-rdma-results.json`: successful GPU collectives
  and actual IB transport logs after supplying the existing dependency mounts.
- `spark-*-preboot-state.json`, `spark-c4e4-after-reboot.json`: initialization,
  firmware, interfaces and boot identities.

The corresponding bounded probe scripts and captured stdout/stderr remain beside
these files. No model payload was read or rehashed for this diagnosis.
