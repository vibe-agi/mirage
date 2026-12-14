# Mirage

> [English](README.md) | [简体中文](README.zh-CN.md)

**High-efficiency private MoE inference stack, multi-tenant OpenAI/Anthropic gateway, zero-dependency control plane, and lossless self-evolution runtime engineered for multi-node NVIDIA DGX Spark (GB10 / Blackwell `sm_121`, 512 GiB Unified Memory).**

Full-Memory Resident 1.1T MoE · 1M Context Window · Dual-rail Ring-RoCE / NCCL TP4 · Native EXL3 (`sm_121`) · Lossless Self-Evolution (M1–M4 / S1–S4) · Multi-Tenant Gateway & Cost Ledger · NVMe write monitoring

---

## Core Engineering Principles

The following targets guide runtime changes. Measurements depend on the recipe, concurrency and workload.

1. **Zero Intelligence Degradation**: Target model weights stay **100% frozen** during serving and self-evolution. Every speculative draft token (DSpark / DFlash2 / suffix lookup / M3 adapters) is mathematically verified against the frozen target model. Usage-aware mixed-precision EXL3 upgrades hot routed experts (`3 → 4 bpw`) while compressing only cold tail experts (`< 5%` traffic) with zero expert pruning.
2. **Monotonic Speed (`>= 1.00×`)**: No memory-saving or self-evolution feature ships if it degrades decode or prefill throughput. On resident 4× GB10 models where single-layer decode is `0.57–1.45 ms`, synchronous/async NVMe expert offloading is explicitly kept disabled in favor of resident Mixed-BPW EXL3 and zero-VRAM confidence-adaptive speculation.
3. **Memory headroom and hardware longevity**. Check the memory budget before switching recipes and monitor available memory on each rank. The board temperature target is 89°C. The control plane targets less than 10 MB of writes per day. Check observed temperatures and process writes against both targets.

---

## Supported Models & Verified Hardware Benchmarks

All numbers below are measured on a **4× NVIDIA DGX Spark (GB10, 128 GiB UMA/node, 512 GiB cluster, 200 GbE RDMA)** cluster or verified in offline unit/CUDA suites.

| Model (Canonical Alias) | Engine & Quantization | Footprint / Rank | Context & Concurrency | Verified Real-Silicon Performance & Capabilities |
| :--- | :--- | :---: | :---: | :--- |
| **Amazon Ergo 1.1T** (`ergo`) | Mirage-patched `dgpp-serve` 0.3.4 (Native Dual-Rail Ring-RoCE Bulk, zero `libnccl`) · EXL3 `3.08 bpw` + 39-layer 6-bit splice (`ergo-uncensored-308`) or stock (`ergo-exl3-308`) | `102.55 GiB` weights · `8.6 GiB` FP8 KV · `0.54 GiB` DSpark 4-bit | **1M ctx** (`1,048,576`) · 2 slots (up to `6–8` with S3.2 mixed-BPW) | **39–41 s** warm boot (resident cache) · **P1 Native Dual-Rail RoCE Bulk (`0.375 M/link` Ring RS + Split-Relay AR/AG)**: **`669.8–674.2 tok/s`** 41.5K cold prefill (`+5.8%..+6.5%` vs hybrid NCCL `633.1`, `-3.6..4.0 s`), **`654.3 tok/s`** 2.6K cold prefill (`+10.9%`), **`40.16 tok/s`** 8-task decode (`+2.5%`), **`+450–500 MiB/rank`** extra free memory (39/39 NVMe entries adopted) · **Phase D** 48 KiB dual-CTA + fused `up+relu2+rot` + tiered grouped EXL3 MoE · **S4.3-A** zero-VRAM adaptive speculation · **M3** zero-VRAM DSpark hot-swap (**`30.3 µs`**) · **M2** cross-session suffix memory · **512 tools** · **S3.1/S3.2** mixed-BPW EXL3 (`-11.97 GiB/rank` at `2.70 bpw`) |
| **GLM-5.3-Flash** (`glm-5.3-flash`) | Mirage Native TP4 CUDA Engine (`runtime/backends/glm53_flash` + shared L1 `rdma_fabric` + L2 `cuda_core`) · ModelOpt **FP8** (`glm53-fp8`) & **NVFP4** (`glm53-nvfp4-2x1m`) | `72.0 GiB` (FP8) · `44.0 GiB` (NVFP4) · `1.8 GiB` DFlash2 | **`2×1M` slots** (`12.57 GiB` KV/slot) | **Phase A+B + P2 Streaming Overlap & mHC SP**: **`955 tok/s`** 16K FP8 prefill (`20.68s → 17.14s`, **`+20.6%`** over Phase B / **`+22.7%`** over legacy, `16,368/16,368` bit-exact `max|dlp|=0`, **`-219.91 MiB/rank`** mHC SP) · **`74.2 tok/s`** solo DFlash2 (`-394` graph nodes in `execV`, `0` idx-ring errors) · **`124.0 tok/s`** 2-way joint greedy / **`110.8 tok/s`** 2-way joint sampled (`0` rank mismatches) · **`-56 MiB/rank`** transport + **M1 `IDX_RING`** (`-5.93 GiB/slot/rank`) · **`coolidle`** (`1,100% → 0.2%` idle CPU, `11–17 W`) · native vision tower · [thermal governor](runtime/experiments/deepseek_v41/tp4/ops/thermal/README.md) |
| **DeepSeek-V4.1-Flash** (`deepseek-v4.1-flash`) | **`dgpp-serve` Native Ring-RoCE MXFP4/FP8** (`dsv41-1214-uncensored`: `OpenUncensored/DeepSeek-V4.1-Flash-1214-Uncensored`, natively uncensored, zero overlay, Engram `[1,14]` + DSpark H5) | `72.94 GiB` resident + `197 GiB` NVMe Engram (`16.7 GiB` free/node) | **1M ctx** · **6 slots** | **27 s** warm boot (resident cache) · **`3,351–3,424 tok/s`** 31.3K cold prefill (`9.13–9.36 s`) · **`0.178 s`** 31.3K warm replay (`31,232/31,266` cached) · **`86.9–87.2 tok/s`** 6-task decode (`code_rename` `102–108`, `math_step` `104.1`, `100%` greedy repeatable, P1 50ms idle park `+1.4%` avg decode across identical tasks + `+450 MiB/rank` free) · `/data/dgpp-nvme-cache/dsv41-1214-unc` + S4.3-A schedule |
| **[Kimi K3.1 Pro CYBER-JANGT](runtime/experiments/kimi_k31/README.md)** (`kimi-k3.1-pro`) | **Mirage Native V2 Turbo CUDA (`kimi-k31-v2`)** on shared L1 `rdma_fabric` + L2 `cuda_core` + L3 `native_serve`: 100% own C++/CUDA `TP4 + EP4 + DCP4` + dual-rail RoCE + CUDA Graph + W4A16 sharded DFlash2 + lossless BF16 prefill (`w8a8=0`). Legacy PP4/32K TP4 recipes retained as optional Studio fallbacks. | `95.5 GiB` weights · `4.54 GiB` DCP4 FP8 DSA KV · `0.55 GiB` DFlash2 (`9.14–9.74 GiB` free/node) | **1 × 1M ctx** (`1,048,576`) | **`576.2–577.4 tok/s`** 21.8K cold prefill (**+16.6% faster than publisher `494 tok/s`**) · **`591.3 tok/s`** 2K cold prefill · **`12.04 tok/s`** pure AR (`11.99` code) · **`33.99–34.37 tok/s`** DFlash2 code (**`124.1 ms/rd`** vs publisher `126.5 ms/rd`) · **1M decode (`pos=1,048,049`)**: `10.58 tok/s` AR / `28.61 tok/s` DFlash2 · **100% bit-exact (`T99 = 0.00e+00` across all 187 checkpoints short & 1M, `FIB/ZH/1M exact=True`, `2K/21.8K passkey=True`)** · native vision, tools, and **DCP=4 NVMe prefix cache** (survives full Studio restart: `2,411` tok disk hit in `2.68 s`) |
| **Native EXL3 Kernel (`sm_121`)** | Standalone C++20 / Blackwell CUDA (`runtime/experiments/exl3`) | `1.0–8.0 bpw` | — | ExLlamaV3 `16×16` Circular Trellis + `fwht128` + `mul1`/`mcg`/`3inst` codebooks · GB10 CUDA verified **`12/12`** (`max_diff = 1.49e-8 .. 1.86e-8` vs CPU reference) |

---

## Unified 4-Node Runtime Refactor (Phases A–D, 2026-12-14)

Mirage converges its native multi-node inference infrastructure into three shared, model-agnostic layers — **L1 Collective Fabric** ([runtime/modules/tp2_serving/README.md](runtime/modules/tp2_serving/README.md)), **L2 `sm_121a` Compute Substrate** ([runtime/modules/cuda_core/README.md](runtime/modules/cuda_core/README.md)), and **L3 Native Serving Shell** ([runtime/modules/native_serve/README.md](runtime/modules/native_serve/README.md)) — plus targeted GB10 EXL3 MoE optimizations inside the lightweight `dgpp-serve` patch. All A/B comparisons below were measured on the same 4× DGX Spark cluster with frozen target weights, `0` accuracy diffs, `MemAvailable >= 8 GiB` (GLM/Kimi), and board temperatures `<= 89°C`.

| Phase & Layer | Shared Module / Target | Model Verified | Before | After | Gain & Exactness Gate |
| :--- | :--- | :--- | ---: | ---: | :--- |
| **Phase A** (L1 Fabric) | `tp2_serving/rdma_fabric.{hpp,cu}` (dual-ring RoCE, Split-Relay AG/A2A, 2-phase RS+AG, 1-warp wait, `coolidle`) | GLM-5.3-Flash FP8 (`16K` prefill / DFlash2) · Kimi K3.1 V2 | `778.6` / `71.0 tok/s` | **`866.2`** / **`72.4 tok/s`** (`577.4` Kimi 21.8K) | **`+11.3%`** prefill (`-56 MiB/rank`), **`+2.0%`** decode, `16,368/16,368` bit-exact · Kimi `T99 = 0.00e+00` (`187/187`), deleted `v2_rdma.{hpp,cu}` |
| **Phase B** (L2 CUDA Core) | `cuda_core/{sm121_ptx,moe_expert_loop,dflash_core,sparse_mla_core}.cuh` (0 B lmem spill across all 7 kernels) | GLM-5.3-Flash FP8 (`16K` / solo / 2-way joint) · Kimi K3.1 V2 | `861` / `73.1` / `68.7 tok/s` | **`909`** / **`74.0`** / **`72.2 tok/s`** (`576.2` Kimi 21.8K) | **`+16.8%`** cum. prefill (`-3.02 s`), **`+4.2%`** cum. solo (`-394` `execV` nodes), **`+5.1%`** 2-way joint, `100%` bit-exact (`0` rank mismatches) |
| **Phase C** (L3 Serving Shell) | `native_serve/{worker_pipe,deploy_utils,vision_worker,prefix_cache,verify_harness}.py` + `arm_sha256.cpp` | Kimi K3.1 V2 / PP4 / TP4 + GLM front tests | Duplicated per-engine infra | Unified stdlib shell | `45/45` pytest + `29/29` Kimi frontend + GLM front tests PASS; deleted duplicate `prefix_sha.cpp` |
| **Phase D** (Ergo EXL3 MoE) | `dgpp-switchless-nccl.patch` (48 KiB 2-CTA/SM full-`K=128` `exl3::Core`, fused `up+relu2+rot`, tiered `kMT∈{1,2,4}` grouped MoE) | Amazon Ergo 1.1T (`3.08 bpw`, 1M, 2 slots) | `637.8` / `601.9` / `39.12 tok/s` | **`662.7`** / **`614.9`** / **`39.12 tok/s`** | **`+3.91%`** 38.5K cold prefill (`-2.27 s`), **`+2.16%`** 2.4K cold prefill, **`+4.0%..+11.1%`** short TTFT (`8/8`), `0/8` greedy mismatches, `std::memcmp == 0` (`ergo_kernels_test` `14/14`, `pdl_wait_audit` `534/534`) |
| **Track P1** (Native RoCE Bulk) | `dgpp-switchless-nccl.patch` (74 MiB native dual-rail RoCE bulk skipping `libnccl`, `0.375 M/link` 3-hop Ring RS, Split-Relay AR/AG, `50 ms` idle park) | Amazon Ergo 1.1T (`41.5K` / `2.6K` / decode) · DSV4.1-1214 | `633.1` / `590.0` / `39.17 tok/s` | **`669.8–674.2`** / **`654.3`** / **`40.16 tok/s`** | Ergo: **`+5.8%..+6.5%`** 41.5K prefill, **`+10.9%`** 2.6K prefill, **`+2.5%`** decode, **`AG +25.8%`**, **`+450–500 MiB/rank`** free (`615/615` `unit_tests`, `543/543` PDL) · DSV4.1-1214: **`3,351–3,424 tok/s`** 31.3K cold, `0.178 s` replay, **`+1.4%`** avg decode on 5/5 exact tasks |
| **Track P2** (Streaming RS+AG & mHC SP) | `tp2_serving/rdma_fabric.{hpp,cu}` + `glm53_flash` (`MIRAGE_GLM53_PF_OVERLAP=1`, `MHC_SP=1`, `IDX_OWNER+MLA_CHUNK`) | GLM-5.3-Flash FP8 (`16K` prefill / solo / 2-way joint) | `792` / `73.9 tok/s` (Phase B) | **`955`** / **`74.2`** / **`124.0` (greedy) `110.8` (sampled)** | **`+20.6%`** over Phase B (**`+22.7%`** over legacy, `-3.53 s`), **`-219.91 MiB/rank`** mHC SP, **`16,368/16,368` bit-exact (`max\|dlp\|=0.000e+00`)**, `0` rank mismatches, `0` idx-ring errors |

---

## Four-node measurements on 2026-12-12

Four GB10s ran the Ring-RoCE recipes from `2e80477`. Each model received the same synthetic Python code at rank 0 with temperature zero. Their tokenizers differ. Each row covers one cold request with one output token and zero cache hits, then one replay of the same prompt. Prefill uses engine tokens computed divided by engine prefill time. TTFT uses the first nonempty delta at the client.

| Recipe | Cold input | Cold prefill | Cold TTFT | Cached on replay | Replay TTFT |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Ergo EXL3 3.08 | 34,705 | 553.6 tok/s | 62.721 s | 34,699 | 0.182 s |
| DeepSeek V4.1 MXFP4 | 26,081 | 3,502.6 tok/s | 7.473 s | 25,984 | 0.234 s |

**Claude Code prefix reuse**. Two synthetic turns on the same four-node service used different `cch` values. With the old translator, turn two recomputed all 7,894 tokens and took 13.793 s to first output. The translator now removes only recognized Claude Code attribution at the start of the system prompt. Turn two reused 7,833 of 7,858 tokens and took 0.356 s. The first cold request still pays for full prefill.

**Experimental two-slot Ergo 1M pool**. Set `DGPP_ERGO_LAZY_KV=1` on test containers to opt in. The default is off. The full virtual range, FP8 format and admission budget stay unchanged. Initially 12,288 of 16,384 blocks have K/V data pages, saving 2 GiB. Both slots and cached prefixes share the pool. Above 786,432 reserved tokens, backing grows in units of 32,768 tokens and stays allocated until teardown. Savings reach zero at full occupancy. An isolated GB10 test grew two slots to 1M total, checked the last block and replayed a CUDA graph. Allocating all remaining 2 GiB at once took about 75 ms.

The four-node comparison returned identical text on all six greedy requests. For the deployed build and native candidate `0d3cfb2eae37`, respectively, the minimum available node memory sampled every five seconds was 0.05 / 1.71 GiB and peak server process swap was about 101 / 0 MiB. Median prefill across three cold 7,594-token prompts was 564.4 / 570.3 tok/s. TTFT on a separate cold 34,702-token prompt was 61.652 / 61.151 s. The candidate run peaked at 90.8°C board temperature. The comparison establishes the memory benefit for this workload. Sustained full-context performance remains unverified.

The candidate adopted 10/10 NVMe entries written by the original build. After restart it reused 34,696 of 34,702 prompt tokens, returned the same greedy output and took 0.383 s to first output. In a separate rank-0 Nsight Systems prefill trace with a 786,432-token diagnostic pool, NCCL accounted for about 47% of summed kernel time and grouped EXL3 MoE products for 29%. Forcing NCCL Simple changed the median from 570.3 to 571.0 tok/s. The default protocol selection is unchanged.

### Recabled cluster check on 2026-12-12 and 2026-12-13

All four `ergo-uncensored-308` containers used build `1718820bde02` with `DGPP_ERGO_LAZY_KV=1` on a dual-rail ring. The staging script keeps the option off by default. The live gateway received two synthetic coding requests with different Claude Code attribution headers.

| Request | Input tokens | Cached | Computed | TTFT |
| :--- | ---: | ---: | ---: | ---: |
| First turn | 31,433 | 0 | 31,433 | 55.427 s |
| Follow-up | 31,457 | 31,434 | 23 | 0.402 s |

All four ranks adopted 11 NVMe entries at startup. A separate short request raised the pool reservation to 13,027 blocks, crossing the initial 12,288-block boundary. Four-second samples showed at least 1.46 GiB available per host and zero server process swap. Greedy output text matched on two fixed inputs before and after changing the allocation policy on the same ring. Full-length 1M prefill under sustained load remains untested.

**Telemetry storage**. Schema 6 appends new one-minute and five-minute summaries to `telemetry_blocks` with lossless column compression. Existing `t1` and `t2` rows follow the original retention rules. Use `/api/telemetry/series` for history spanning both formats. A replay of 365,340 real summaries on a RAM filesystem reduced SQLite writes including WAL and checkpoints from 516.39 MB to 6.31 MB. Reading eight 24-hour series took 22.5 ms versus 5.7 ms previously. Full-day control-plane writes also depend on requests and operations.

### Ergo prefill and editing on 2026-12-13

Four GB10s ran `ergo-uncensored-308` with 1M context, two slots and lazy KV. We compared `1718820bde02` and `ca0fa6d1b93a` on synthetic requests, one at a time, using separate 12 GiB disk caches. The new build avoids a redundant reduction on uneven prefill chunks. Its recipe distributes the bulk transfer across both PCI domains without changing ring order. DSpark handles edits within its 4,096-token window. Lookup still proposes distant copies and full 64-token suffix matches. The target verifies the proposals at depths 1, 4 or 7.

| Measurement | Previous | New |
|---|---:|---:|
| Cold prefill, 31,282 tokens | 565.3 tok/s | 659.9 tok/s |
| First nonempty delta, cold / replay | 55.368 / 0.171 s | 47.438 / 0.181 s |
| Single-request decode, 11 tasks combined | 42.1 tok/s | 44.9 tok/s |
| Rename a function / generate a diff | 48.7 / 46.3 tok/s | 65.9 / 63.1 tok/s |

Both replays reused 31,276 tokens. Decode divides 2,773 tokens after the first deltas by total engine step time. Greedy text matched across all 11 tasks and the long request pair. Results varied by workload. Nearby verbatim copying went from 70.7 to 68.4 tok/s. These are single runs under thermal control. [Existing cache settings](docs/QUICKSTART.md) matter when changing depth.

### Incremental builds on a Spark

Use dgpp `8bb8791` with the [Mirage patch](runtime/experiments/ergo/patches/dgpp-switchless-nccl.patch) applied. Run this command locally. The first run transfers source files and subsequent runs reuse the same Spark's CMake build tree. It builds with video decoding disabled and prints the binary path and SHA-256. Deployment is a separate step. Allow memory for the first build. One CUDA compiler process alone reached about 7.5 GiB.

```bash
runtime/experiments/ergo/scripts/build_dgpp_native.sh mirage@node-3 /path/to/patched-dgpp
```

## Historical production telemetry (before Wave-2)

Real aggregated telemetry captured by `miraged` on a live **4× NVIDIA DGX Spark (GB10)** cluster running daily multi-turn **Claude Code** long-context engineering workloads (**`849` requests**, **`201.86M` total tokens**, **`~237K` average context per turn**):

| Live Production Recipe | Requests / Total Tokens | Avg Context | KV Cache Hit Rate | TTFT (`P50`) | Decode `tok/s` (`P50 / P95 / Avg`) | TPOT (`P50`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **All Models Combined** | `849` / **`201.86M`** | `~237K` | **`98.82%`** (`198.97M` cached) | **`1.93 s`** | **`53.0 / 71.1 / 72.0`** | `18.85 ms` |
| **GLM-5.3-Flash FP8 (`2×1M`)** | `627` / `175.27M` | `~279K` | **`99.12%`** | **`2.00 s`** | **`54.3 / 69.6 / 84.0`** | `18.42 ms` |
| **GLM-5.3-Flash NVFP4 (`2×1M`)** | `61` / `10.49M` | `~172K` | **`96.15%`** | **`1.45 s`** | **`63.6 / 85.4 / 66.5`** | `15.73 ms` |
| **Ergo 1.1T EXL3 `3.08 bpw` (`1M`)** | `144` / `16.10M` | `~111K` | **`97.28%`** | **`2.16 s`** | **`16.0 / 43.6 / 21.7`** *(short-ctx C1 `44.2`, C2 agg `41.9`)* | `62.45 ms` |

- **KV Prefix Cache & Restart Continuity**: `98.82%` real-world cache hit rate avoided re-prefilling `198.97M` tokens (`$37.08` cached-input savings alone; `$29.66` Claude Sonnet / `$59.32` Claude Opus equivalent across the logged window). On Ergo 1.1T maintenance restarts, resident weight cache reloads in **`39.2 s`** (`1.26 s` warm CUDA graph capture) with **`10/10` NVMe KV entries (`1.77 GiB`)** auto-adopted.
- **Zero-VRAM Hot-Swap & Bit-Exact Scaling**: Live M3 DSpark adapter hot-swap measured at **`30.3 µs`** (100% bit-exact Arm A == Arm B); DeepSeek-V4.1-Flash native TP4 verified **`13/13` byte-identical** across 1/2/4/8 Sparks (`65.6 tok/s` median / `76.2 tok/s` code on 4 Sparks, `44/44` Claude CLI sessions identical).
- **Temperature and writes (pre-upgrade baseline)**. In the 2026-12-12 pre-upgrade audit (prior to the 5 s early-trim governor and Schema 6 `telemetry_blocks` rollout), the highest board sample over 24 hours was 91.5°C under the old 30-second-average-only governor, and after ~57 hours on `low` the control process had written 2.12 GB (~0.89 GB/day including SQLite WAL and checkpoints). The governor now samples more frequently under heat. Schema 6 stores compressed `telemetry_blocks`.

---

## System Architecture

```mermaid
flowchart TB
    CLI["Claude Code / Codex / OpenAI & Anthropic SDKs\n(Canonical Aliases: ergo · glm-5.3-flash · deepseek-v4.1-flash)"]
    OP["Browser / mirage-ctl\n(Mirage Studio Web Console)"]

    subgraph HUB["Hub Node — miraged Control Plane (~35 MiB RSS, Pure Python Stdlib)"]
        GW["Multi-Tenant Streaming Gateway (:18970)\nSHA-256 Auth · OpenAI & Anthropic Translation\nHead-Prefix KV Keys · Pricing & TTFT/TPOT Telemetry"]
        STUDIO["Mirage Studio API & SPA (:18980)\nOverview · Models · Usage & Keys · Jobs · Evolution · Ops"]
        EVO["Self-Evolution & Repack Engine\nM1 TraceVault · KV-Safe Playbook · Trajectory RSI\nM3/M4 Paired Replay · S3.1 Router Stats · S3.2 EXL3 Repacker"]
        DB[("SQLite WAL + 6h RAM ring\nProcess write monitoring")]
    end

    subgraph CLUSTER["4× NVIDIA DGX Spark GB10 Cluster (512 GiB Unified Memory · 200GbE RDMA/NCCL)"]
        R0["Rank 0 Inference Frontend (:18971)\nOpenAI + Anthropic + Internal Evolution/Router APIs"]
        DGPP["dgpp-serve 0.3.4 (Dual-Rail Ring-RoCE / NCCL)\nErgo 1.1T (Phase D Dual-CTA + Fused/Tiered EXL3 MoE) · DeepSeek-V4.1 MXFP4 & EXL3\nS2 CoW Prefix & NVMe KV · M2 Suffix · M3 Hot-Swap · S4.3-A"]
        NATIVE["Mirage Unified Native Stack (L1 rdma_fabric · L2 cuda_core · L3 native_serve)\nGLM-5.3-Flash (FP8/NVFP4 2×1M + DFlash2 + coolidle)\nKimi K3.1 Pro V2 (TP4+EP4+DCP4 1M + DFlash2 + Vision)\nDeepSeek-V4.1-Flash (MXFP4 + Engram + Rust Agent)"]
    end

    CLI --> GW
    OP --> STUDIO
    GW --> DB
    STUDIO --> DB
    EVO --> DB
    GW --> R0
    EVO -.->|"Zero-VRAM Hot-Swap / Router Poll"| R0
    R0 --> DGPP
    R0 --> NATIVE
```

---

## Key Subsystems

### 1. Mirage Studio Control Plane (`:18980`) & Multi-Tenant Gateway (`:18970`)
- **Zero External Dependencies**: Pure Python standard library (`>= 3.9`) + single SQLite WAL, running under `systemd --user` with `MemoryMax=300M` (~35 MiB steady-state RSS).
- **Canonical Base-Model Routing**: Clients configure a stable base alias once (`ergo`, `glm-5.3-flash`, `deepseek-v4.1-flash`); operators switch underlying quantization recipes from Studio with atomic 4-node orchestration, Rule-H memory admission checks, and automatic rollback.
- **Unified OpenAI + Anthropic Protocol**: Serves `/v1/chat/completions`, `/v1/completions`, `/v1/responses`, `/v1/models`, and Anthropic `/v1/messages` + `/v1/messages/count_tokens` across all engines — including transparent Anthropic ↔ OpenAI streaming, thinking-block, and tool-calling translation (`anthropic_compat.py`) for OpenAI-only backends.
- **Per-Tenant Analytics & Cost Savings Ledger**: SHA-256 hashed `sk-mirage-...` tokens (no plaintext stored), live in-flight request tracking, per-user/per-model KV hit rate, Decode `tok/s` (Avg/P50/P95), Prefill `tok/s`, TTFT, TPOT, and official API cost-savings equivalence (`pricing.py`).
- **Writes and KV maintenance**. A six-hour RAM ring holds ten-second samples. The default `low` tier flushes rollups every ten minutes. Studio shows measured process writes. Maintenance restarts check the cache binding and adopted entry count, leaving other directories intact by default.

### 2. Lossless Self-Evolution & Inference Optimization Stack (M1–M4 + S1–S4)

| Layer | Capability | Target Weights | VRAM Cost | Key Guarantee |
| :--- | :--- | :---: | :---: | :--- |
| **M1** | `TraceVault` secret-redacted telemetry + KV-safe per-tenant `ExpertMemoryStore` (`session_playbook_pins`) | Frozen | `0 B` | 0% KV cache invalidation mid-session; strict tenant isolation (`off`/`isolated`/`shared`) |
| **M2** | Cross-session, tenant-isolated `PersistentSuffixMemory` in `dgpp-serve` (`<= 8` tenants, `<= 131K` tok/tenant) | Frozen | `0 B` | 100% target-verified bit-exact; TP4 journal lockstep |
| **M3 / M4** | Zero-VRAM per-tenant DSpark runtime adapters (`M3DA` v1, `< 0.2 ms` hot-swap, native C++20 offline Draft-OPD trainer) + `PairedReplayEvaluator` & watchdog rollback | Frozen | `0 B` | No CUDA graph recapture; live verified `30.3 µs` swap, bit-exact Arm A == Arm B |
| **S2** | Gateway head-prefix `prompt_cache_key` + `dgpp-serve` keyed attach, cold-head subagent coalescing & NVMe restore-first wakeup | Frozen | `0 B` | Claude Code attribution is excluded during translation. System instructions and user text are preserved |
| **S3.1 / S3.2** | Zero-overhead 63×256 MoE router telemetry + convergence/drift gating + streaming `O(4 MiB)` RAM Mixed-BPW EXL3 repacker (`exl3_repack.py`) + `2/3/4/5/6/8-bit` mixed kernels | Re-packed (`4/3/2 bpw`) | **`-11.97 GiB/rank`** | Upgrades hot top-20% experts (`3 → 4 bpw`), 0 experts deleted, uniform `resident_image_key` unchanged |
| **S4.1 / S4.2** | Multi-turn causal `TrajectoryRSIEngine` (EN+ZH correction mining, polarity conflict guard, Dream-RSI holdout gate) + idle auto-RSI & 30-day stale rule pruning | Frozen | `0 B` | Session-pinned rollout; zero empty-DB churn |
| **S4.3-A** | Online conditional Platt confidence calibration + concurrency-bucketed `lambda` EWMA + sublinear MoE marginal row-cost model + optional DSpark gated `markov_select` stop | Frozen | `0 B` *(core 3)* | 100% deterministic TP4 IEEE-754 double math; bit-exact target output; all knobs opt-in |

---

## 5-Minute Quickstart

> Full deployment & troubleshooting guide: [docs/QUICKSTART.md](docs/QUICKSTART.md)

### Prerequisites
- 1, 2, or 4 Linux nodes with NVIDIA GPUs (built for DGX Spark GB10, Ubuntu 24.04 + CUDA 13.0 + Docker + NVIDIA Container Toolkit)
- Python `>= 3.9`
- Passwordless SSH from your workstation/hub to all cluster nodes (`ssh-copy-id <user>@<host>`)
- User systemd lingering enabled on the hub node so `miraged` survives reboots:
  ```bash
  sudo loginctl enable-linger "$USER"
  ```

### Step 1: Configure Cluster & Pre-Flight Check
```bash
git clone <your-repo-url> mirage
cd mirage
./scripts/setup-cluster.sh
```
The interactive wizard validates SSH, Docker, GPU, lingering, and disk headroom across nodes, generating a gitignored local manifest at `runtime/experiments/deepseek_v41/tp4/ops/cluster.local.json`.

### Step 2: Install Control Plane, Gateway & Hardening
```bash
./scripts/deploy.sh install           # Install miraged (:18980), gateway (:18970), and autorestore
./scripts/deploy.sh governor          # Optional: closed-loop GPU thermal governor (<= 89°C board)
./scripts/deploy.sh ssd-protect       # Optional: system-level NVMe endurance protection
./scripts/verify.sh http://<hub-ip>:18980
```

### Step 3: Connect Claude Code or Codex in 30 Seconds
1. Open **`http://<hub-ip>:18980`** → **`用量与密钥` (Usage & Keys)** → **`API 密钥与租户`** → generate a personal `sk-mirage-...` token.
2. Point your CLI at the gateway using a **canonical model alias** (switch underlying quantizations anytime from Studio without editing client config):
   - **Claude Code**:
     ```bash
     export ANTHROPIC_BASE_URL="http://<hub-ip>:18970"
     export ANTHROPIC_AUTH_TOKEN="sk-mirage-<your-token>"
     export ANTHROPIC_MODEL="ergo"   # or glm-5.3-flash / deepseek-v4.1-flash
     claude
     ```
   - **Codex / OpenAI SDK**:
     ```bash
     export OPENAI_BASE_URL="http://<hub-ip>:18970/v1"
     export OPENAI_API_KEY="sk-mirage-<your-token>"
     ```

### Day-2 CLI Cheat Sheet (`mirage-ctl`)
```bash
mirage-ctl ps                                       # Cluster overview: active model, 4-node temps/clocks/RAM/NVMe
mirage-ctl ls                                       # Installed models & memory admission headroom
mirage-ctl use ergo-uncensored-308                  # Atomic 4-node switch with rollback
mirage-ctl usage --hours 24                         # 24h per-tenant token, KV-hit, speed & cost-savings report
mirage-ctl exl3 plan --params-b 1100 --expert-bpw 2.75
./scripts/deploy.sh update                          # Hot-reload miraged (~2 s, 0 s GPU inference interruption)
```

---

## Repository Structure

```text
mirage/
├── scripts/                                        # Interactive setup wizard, deploy, SSD protection & smoke verifier
├── runtime/
│   ├── backends/
│   │   ├── glm53_flash/                            # GLM-5.3-Flash native CUDA kernels (FP8/NVFP4/M1/B1/coolidle/Vision)
│   │   ├── deepseek_v41_ffn/                       # DeepSeek-V4.1 native TP4 CUDA kernels
│   │   └── deepseek_v4_ffn/                        # Shared CUDA token sampler & prefill GEMVx primitives
│   ├── experiments/
│   │   ├── ergo/                                   # Ergo 1.1T splice/fetch/validate scripts, deploy configs & dgpp-serve patch
│   │   ├── exl3/                                   # Native GB10 sm_121 EXL3 C++20/CUDA kernels & parity tests
│   │   ├── glm53_flash/engine/                     # GLM-5.3-Flash TP4 runtime & OpenAI/Anthropic frontend
│   │   ├── kimi_k31/                               # Kimi K3.1 Pro V2 Turbo (TP4+EP4+DCP4 1M) engine, vision & frontend
│   │   └── deepseek_v41/tp4/
│   │       ├── miraged/                            # Zero-dependency control plane, gateway, evolution engine & Studio SPA
│   │       └── ops/                                # Cluster templates (cluster.example.json) & GPU thermal governor
│   ├── services/deepseek_v41_agent/                # DeepSeek-V4.1 native Rust OpenAI/Anthropic frontend
│   ├── host/                                       # Host C++20 runtime & unit tests (CMake)
│   └── modules/                                    # Shared L1 tp2_serving (rdma_fabric), L2 cuda_core (sm_121a), L3 native_serve
├── src/mirage/                                     # Exact EVM simulator, packaging, Rule-H memory admission & adapters
├── docs/                                           # Architecture, QUICKSTART, EXL3 & operations guides
├── tests/                                          # Offline pytest suite (2,450+ tests incl. anti-leak sanitization gate)
├── AGENTS.md                                       # Complete contributor & AI-agent engineering handbook
├── README.md                                       # English documentation
└── README.zh-CN.md                                 # 简体中文文档
```

---

## Offline Development, Testing & Security Hygiene

No GPU is required to run the control plane, gateway, self-evolution, EXL3, host C++20, Rust, UI syntax, and anti-leak verification suites locally:

```bash
# 1. Anti-leak sanitization gate + core control-plane, gateway, EXL3 & evolution suites
python3 -m pytest -v \
  tests/test_sanitization.py \
  tests/test_cluster_scripts.py \
  tests/test_exl3.py \
  tests/test_miraged.py \
  tests/test_gateway_usage.py \
  tests/test_gateway_anthropic_compat.py \
  tests/test_self_evolution_v2.py \
  tests/test_m3_m4_dspark_evolution.py \
  tests/test_s2_s3_s4_control_plane.py \
  tests/test_s32_s42_repack_and_warroom.py

# 2. Full Python test suite + Ergo scripts + thermal governor + Studio JS syntax check
python3 -m pytest tests/ runtime/experiments/ergo/scripts/ runtime/experiments/deepseek_v41/tp4/ops/thermal/test_governor.py
node --check runtime/experiments/deepseek_v41/tp4/miraged/ui/app.js

# 3. Host C++20 & Rust frontend suites
cmake -S runtime/host -B build/host -DCMAKE_BUILD_TYPE=Debug && cmake --build build/host -j && ctest --test-dir build/host --output-on-failure
cargo test --locked --manifest-path runtime/services/deepseek_v41_agent/Cargo.toml
```

### Security & Sanitization Guarantees
- All committed configs, scripts, patches, and tests use placeholder hostnames (`node-0..3`), RFC-1918 example IPs (`10.0.0.1..4` / `127.0.0.1`), and synthetic test tokens — zero real hostnames, Tailscale/RDMA IPs, personal paths, or live keys.
- `.gitignore` blocks `*.local.json`, `*.ours.json`, `production.conf`, `*.key`, `api-key`, `*.pem`, and `.env*`.
- `tests/test_sanitization.py` runs as a mandatory CI gate on every push and pull request.
- Contributors and AI agents should read [AGENTS.md](AGENTS.md) before making changes or proposing deployments.
