# L2 Shared `sm_121a` Compute Substrate (`runtime/modules/cuda_core`)

Header-only Blackwell (`sm_121a` / GB10) CUDA compute primitives shared across Mirage native inference engines (**GLM-5.3-Flash** and **Kimi K3.1 V2**). Every kernel is engineered for **zero local-memory spills** (`ptxas -v` `0 bytes stack frame / 0 bytes spill`) and **100% bitwise exactness** against the frozen target model.

## Headers

| Header | Shared Primitives & Consumers |
| :--- | :--- |
| `sm121_ptx.cuh` | Shared Blackwell PTX & warp primitives: `cp.async`, `ldmatrix`, `mma.sync` (`m16n8k16` BF16/FP16/FP8), warp reductions, and `DevView` fused RDMA staging helpers (`GLM-5.3-Flash`, `Kimi K3.1 V2`). |
| `moe_expert_loop.cuh` | L2-resident reverse-scheduled MoE expert-loop tiling (`gg_gate_up_eloop`, `gg_down_eloop`, `fp4_gate_up_eloop`, `fp4_down_eloop` in `GLM-5.3-Flash`; `k_gu8_loop` / `k_dn8_loop` in `Kimi K3.1 V2`). Keeps expert weights resident in GB10's 24 MiB L2 across contiguous token groups while preserving exact per-token MMA order. |
| `dflash_core.cuh` | In-graph DFlash2 speculative verification & GQA4 shared-KV draft attention primitives (`draft_attn_part_gqa4` in `GLM-5.3-Flash`; graph-resident `R=5` DFlash2 in `Kimi K3.1 V2`). |
| `sparse_mla_core.cuh` | DCP=4 distributed sparse MLA & zero-copy chunk projection helpers (`sparse_mla_chunk` in `GLM-5.3-Flash`; DCP=4 FP8 DSA attention in `Kimi K3.1 V2`). |

## Verification

```bash
cmake -S runtime/host -B build/host -DCMAKE_BUILD_TYPE=Debug
cmake --build build/host -j
ctest --test-dir build/host -R "cuda_core" --output-on-failure
```
