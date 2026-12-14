# L1 Unified Collective Fabric (`runtime/modules/tp2_serving`)

Shared 4-node RoCE v2 collective transport for Mirage native TP4/EP4/DCP4 engines on NVIDIA DGX Spark (GB10 / `sm_121a`, 200 GbE switchless dual-rail ring).

## Components

| File | Role |
| :--- | :--- |
| `rdma_fabric.{hpp,cu}` | **Unified L1 fabric** shared by **Kimi K3.1 V2** and **GLM-5.3-Flash**: dual-ring RoCE (`decode_ring` + `bulk_ring`), Split-Relay AllGather & AllToAll, standalone `reduce_scatter_f32_to_bf16` & `allgather_bf16`, token-aligned streamed `allreduce_f32_to_bf16_rs_ag_streamed` with per-wave CUDA events (P2: GLM-5.3 16K prefill `792 -> 955 tok/s`, `-219.91 MiB/rank`, `max|dlp|=0`), 1-warp SM-free completion wait, `DevView` device-side fused producer+staging, and built-in `RdmaIdleGate` (`coolidle`) proxy parking. |
| `rdma_idle_gate.hpp` | Lock-free idle gate allowing RDMA proxy threads to park cleanly under quiet windows (`1,100% -> 0.2%` idle CPU, `11–17 W`). |
| `rdma_gather.{hpp,cu}`, `rdma_gather_plan.hpp` | Legacy one-hop ring gather preserved untouched behind the U8 gated-diff contract (`tests/rdma_gather_gated_diff.py`) and runtime fallback (`MIRAGE_GLM53_RDMA_FABRIC=0`). |
| `tests/rdma_fabric_test.cpp` | Offline host C++20 unit suite covering ring topology, Split-Relay chunk geometry, 2-phase RS+AG bounds, `DevView` layout, and `coolidle` parking transitions. |

## Verification

```bash
cmake -S runtime/host -B build/host -DCMAKE_BUILD_TYPE=Debug
cmake --build build/host -j
ctest --test-dir build/host -R "rdma_fabric|rdma_gather_plan|rdma_bulk_proxy" --output-on-failure
python3 -I runtime/modules/tp2_serving/tests/rdma_gather_gated_diff.py
```
