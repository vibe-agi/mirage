# Four-Spark stage subsets and native admission

The four destination packages now exist and pass the C++ pipeline admission
reader on their actual hosts. This qualifies package identity and memory
accounting; it does not establish GPU execution, performance, or a running
four-host service. The existing two-host endpoint remains available.

## Package evidence

Materialization and destination verification used source `c1a3e2d`. The original
1017 source revision and dedicated patch remain unchanged. Selected parent
extents were checked while copying; each new destination was verified once and
received a local binding from that same verification pass. Later profile and
C++ admission checks used metadata and retained file identities without
rescanning model payloads.

| Global rank | Host | Layers | TP rank | Final payload bytes | Expert cache slots |
| --- | --- | --- | --- | ---: | ---: |
| 0 | spark-2a59 | 0–19 | 0 | 278,819,792,480 | 3,840 |
| 1 | spark-33bb | 0–19 | 1 | 75,746,713,600 | 3,840 |
| 2 | spark-c4e4 | 20–39 | 0 | 75,384,352,768 | 3,840 |
| 3 | spark-bc70 | 20–39 | 1 | 75,384,352,768 | 3,840 |

Rank 0 includes the two large Engram backing files. Their disk size is distinct
from the bounded Engram lookup/cache memory charged by the runtime profile.
All four profiles preserve four histories of 1,048,576 positions, the 192-slot
stream ring, the 8-GiB OS floor and the additional 8-GiB host reserve. Full expert
residency fits the derived budget on every host; actual GPU residency remains a
later runtime gate.

The two stage-1 packages took 280.55 and 283.59 seconds to materialize on the
original pair. Source B's stage-0 package took 297.74 seconds; source A's larger
stage-0 package took 1,125.58 seconds. These are data-preparation times, not
inference benchmarks.

Stage-1 transfer B→C completed in 154.28 seconds and A→D in 215.98 seconds while
other disk work continued. Each destination's one-time verification took about
66 seconds. Initial transfer attempts stopped at strict host-key checking
because the operator omitted the pinned host alias; adding the existing alias
fixed the configuration without weakening verification. Temporary SFTP
authorizations and their task-created source keys were then removed.

## Actual native admission

The ARM64 C++ admission executable built from `c1a3e2d` accepted ranks 0–3,
each reporting `cache=3840`; elapsed times were 1.57–1.84 seconds, with empty
stderr. This gate retained and checked the actual destination binding,
metadata and payload descriptors. No generic fixture stood in for native
payload acceptance.

The first operator target incorrectly copied the composed plan's layout digest
into the original-source field and was rejected. The corrected target uses
`source-lock.json.audit.source_layout_sha256`. The composed native plan layout
remains a separate identity. This was an operator metadata correction; no model
file, binding or runtime binary was changed or reverified by hashing.

These admission candidates declare bounded TCP transport and the existing
closed 16K/75% scheduling policy. They start no links or inference service.
They are not the final transport or performance configuration. Before release,
qualify actual transport allocations and compare the current two-host adaptive
32K/100% behavior with the pipeline's scheduling choices; changing these
runtime policies does not require rebuilding or rehashing unchanged subsets.

Evidence is stored in the task-local `reports/v41-1017-four-spark-20261020/`
directory: per-host materialization/verification statuses, source and
destination local-binding pins, `real-admission-tcp-target.json`, binary pins
and per-host native-admission results. The six completed CPU worker containers
were removed after log collection. Source-side stage-1 copies remain
temporary until downstream GPU qualification permits their cleanup.

At 2026-10-20 21:10:51 UTC, the existing API returned HTTP 200, status `ok`,
no backend failure, model alias `deepseek-v4.1-flash`, and maximum context
1,048,576. Four-host execution, GPU equality, API behavior and measured speed
remain the next gates.
