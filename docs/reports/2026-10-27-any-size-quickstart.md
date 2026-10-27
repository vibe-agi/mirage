# DeepSeek-V4.1 on 1, 2, 4 or 8 Sparks: quickstart validation (2026-10-27)

Goal (user, 2026-10-27): a DGX Spark cluster of 1, 2, 4 or 8 machines goes from the official
DeepSeek-V4.1-Flash-1017 checkpoint to a working Claude-compatible endpoint by following only the README
quickstart (one cluster config file, documented commands, no hard-coded hosts or paths); every size passes the
release gate byte-identical to the 4-Spark reference; the README reports measured speed and known limits.

Quickstart: `runtime/experiments/deepseek_v41/tp4/README.md`. Plan: `docs/plans/2026-10-27-tp-world-n.md`.

## What ran (our four Sparks, official weights, fresh work root /home/null/mirage-q/work)

| Size | Commands (README) | Serve built from | Packages | Gate | Speed |
| --- | --- | --- | --- | --- | --- |
| 4 | bootstrap all → distribute-toolchain → build-packages → deploy → gate | tree 102a88 (d8eb776) | 36 min, report PASS (payloads = reference digests) | full: public 13/13, joint identity, 16K/50K, 30 s pause, health | 65.6 / code 76.2 tok/s |
| 8 (8 processes on 4 Sparks) | build-packages → deploy → gate | tree 80c2eba | 43 min, report PASS | full, all 8 processes | functional only: not a speed figure |
| 2 (bc70 + 33bb) | build-packages → deploy → gate | tree 80c2eba | 28 min, report PASS | reduced: public 13/13, health | 5.6 / 5.6 tok/s (pool 40 %) |
| 1 (bc70) | build-packages → deploy → gate | tree 80c2eba | 38 min, report PASS | reduced: public 13/13, health | 2.75 / 2.71 tok/s (pool 9 %) |

The reference (`gates/reference/public-official-1017.json`) was recorded on the 4-Spark service with the
pre-existing official stages and production features (recorded twice, 13/13 equal). The adopter-built 4-Spark
deployment reproduced it byte for byte, so the reference does not depend on hand-built stages.

Fixes found by running the path (all committed): CUDA base from nvcr.io first (Docker Hub unreachable from our
network); bootstrap re-exports sources when the tree changes; drafter only for one TP4 group (memory on co-located
stages); paging after binding; per-generation target-stage paths; per-step resume keys; source shipped once and
relayed over the ring; an endpoint-policy test after same-host lanes.

After these runs a clean-room reader (a fresh agent with only the README and its linked docs) wrote cluster files
for 1/2/4/8 and ran validate, check and every dry run; its 12 findings (step order, one status table, relay
recipe, placeholders that fail validation, deploy dry run before bootstrap, check probes, log location, …) were
fixed (b27aa57). The commands themselves were unchanged by that pass; the step order and the docs around them
changed, and the full sequence was not re-executed on hardware afterwards.

## Not covered

- Real 8-Spark hardware (and its speed); speculation across pipeline stages; speculation with paged experts.
- A second operator network: every run here used the same operator machine and the same 4 Sparks.
