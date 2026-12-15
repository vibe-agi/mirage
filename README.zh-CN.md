# Mirage

> [English](README.md) | [简体中文](README.zh-CN.md)

**专为多机 NVIDIA DGX Spark（GB10 / Blackwell `sm_121`，512 GiB 统一内存）打造的高效私有 MoE 推理引擎、多租户 OpenAI/Anthropic 网关、零依赖统一控制面与无损自进化运行时。**

1.1T 全内存驻留 · 1M 超长上下文 · 双轨 Ring-RoCE / NCCL TP4 · 原生 EXL3（`sm_121`） · 无损自进化（M1–M4 / S1–S4） · 多租户用量与省钱账本 · NVMe 写入监控

---

## 三条核心工程铁律

以下目标用于评估运行时优化。实测结果取决于配方、并发和请求内容。

1. **绝不降智（Zero Intelligence Degradation）**：推理与自进化全程保持目标模型主权重 **100% 冻结**；所有投机草稿 token（DSpark / DFlash2 / 后缀记忆 / M3 适配器）均由冻结目标模型严格校验。Usage-Aware 混合精度 EXL3 将高频热专家从 `3 → 4 bpw` 升精，仅对极冷长尾专家（`< 5%` 流量）降位宽压缩，**0 专家硬裁剪**。
2. **只提速不降速（`>= 1.00×`）**：任何省内存或自进化机制若导致 Decode 或 Prefill 掉速均不予上线。在 4× GB10 已可全内存驻留的场景下（Ergo 1.1T 单层 Decode 仅 `0.57–1.45 ms`），默认禁用会引起掉速的 NVMe 专家换页，优先采用常驻混合精度 EXL3 与零显存自适应投机。
3. **内存和硬件寿命**。模型切换前检查内存预算，运行时跟踪各节点可用内存。主板目标温度为 89°C，控制面写入目标为每天低于 10 MB。请以实测温度和进程写入量判断是否达标。

---

## 支持模型与真机实测数据

以下所有数据均实测自 **4× NVIDIA DGX Spark（GB10，单机 128 GiB 统一内存，集群 512 GiB，200 GbE RDMA）** 或离线单测/CUDA 验证：

| 模型（客户端母体别名） | 推理引擎与量化配方 | 单卡显存占用 | 上下文与并发 | 真机实测性能与核心特性 |
| :--- | :--- | :---: | :---: | :--- |
| **Amazon Ergo 1.1T**（`ergo`） | Mirage 定制 `dgpp-serve` 0.3.4（原生双轨 Ring-RoCE Bulk，零 `libnccl`）· EXL3 `3.08 bpw` + 39 层 6-bit 无重量化拼接（`ergo-uncensored-308`）或原版（`ergo-exl3-308`） | `102.46 GiB` 权重 · `8.6 GiB` FP8 KV · `0.54 GiB` DSpark 4-bit（每卡余量 `2.33–2.65 GiB`） | **1M ctx**（`1,048,576`）· 2 并发（S3.2 混合精度可扩至 `6–8` 并发） | **36.5 s** 驻留缓存热启动（58/58 NVMe 条目继承）· **Apex 稀疏 `ReLU²` 激活交换（`engine.ergo_activation_gather` 走 4 轨 `ring_bulk`）+ `dspark_markov_stop` + 零 `drain()` 查找 + PR #225**：31.3K 引擎 Prefill **`762.1 tok/s`**（峰值 **`783 tok/s`**、`1.25 ms/tok`，**`+15.5%..+18.6%`**）、8.6K 引擎 Prefill **`771.9 tok/s`**（`+20.6%`）、1.1K **`679 tok/s`**（`+38.0%`）· 贪心代码 **`58.2–58.5 tok/s`**（逐位一致）、采样 `T=0.7` **`31.1 tok/s`**（`+7.7%`）、逐字复制 **`67.6–69.0 tok/s`**（`+43.9%..+46.9%`，逐位一致）、PR #225 约束工具调用 **`55.6–56.2 tok/s`**（约 `4.9×` 提速）· **默认 TP 路径亦支持 `S=4` 列分块 `down_proj` + 1-Warp 3-Hop Ring RS**（`677–696 tok/s`，逐位一致）· **M2/M3/S3.1/S3.2/S4.3-A** |
| **GLM-5.3-Flash**（`glm-5.3-flash`） | Mirage 原生 TP4 CUDA 引擎（`runtime/backends/glm53_flash` + 共享 L1 `rdma_fabric` + L2 `cuda_core`）· ModelOpt **FP8**（`glm53-fp8`）与 **NVFP4**（`glm53-nvfp4-2x1m`） | `72.0 GiB`（FP8）· `44.0 GiB`（NVFP4）· `1.8 GiB` DFlash2（每卡余量 `9.8–12.9 GiB`） | **`2×1M` 双槽**（每槽 `12.57 GiB` KV，**20 槽分层快照池**） | **Apex Wave 1+2（零 `DT_NEEDED` `dlopen` `deq+cuBLAS` BF16 TC + Chunk-32 WY Dual-TF32 KDA + `n_pend>0` 块内直刷 + M7b 候选交换验证 + 后缀查表 `execV_nodraft`）**：24.5K 冷 Prefill **`1,210 tok/s` 端到端（引擎 `1,252 tok/s`）**（较 P2 `967.9` 提速 **`+25.0%`** / 较旧版 **`+55%`**）、多轮增量热 Prefill **`611–681 tok/s`**（每轮 `+2.47K` 仅 `3.63–4.05 s`，较旧版 `execR` 退化提速 **`~4.2–4.5×`**）、单路贪心 **`78–84 tok/s`**、单路采样 M7b **`42.8–43.3 tok/s`**、逐字复制 **`95–102 tok/s`**、双路贪心 **`64.1 tok/s`**（`+14.3%`）、双路采样 **`62.0 tok/s`** · **20 槽分层快照（`2R+6M+2T/槽`，步长 `32K`）** · **M1 `IDX_RING`** · **`coolidle`** · 原生视觉塔 · [温控守护](runtime/experiments/deepseek_v41/tp4/ops/thermal/README.md) |
| **DeepSeek-V4.1-Flash**（`deepseek-v4.1-flash`） | **`dgpp-serve` 原生 Ring-RoCE MXFP4/FP8**（`dsv41-1214-uncensored`：`OpenUncensored/DeepSeek-V4.1-Flash-1214-Uncensored`，原生无审查零 overlay、Engram `[1,14]` + DSpark H5） | `72.94 GiB` 常驻 + `197 GiB` NVMe Engram + `6 GiB` 三级 Engram 内存缓存（每卡余量 `15.0–15.4 GiB`） | **1M ctx** · **6 并发** | **26.6 s** 驻留缓存热启动 · **Apex 三级 Engram 内存层级（`1.43 GiB` 常驻尺度表 + `4.57 GiB` 无锁 2-Way `O_DIRECT` 热行缓存 + 16 持久线程）+ 零主机同步 Prefill + `2×2560` 列分块 `moe_a8w4` AR 重叠 + PR #225**：49.2K 冷 Prefill **`3,300 tok/s`**（`0.30 ms/tok`）、28K 第二轮冷提示 **`3,357 tok/s`**（Tier-2 Engram 命中峰值 **`3,571 tok/s` / `0.28 ms/tok`**）、49.2K 热重放 **`137 ms`**（较 `191 ms` 快 **`+39.4%`**）、贪心代码 **`121.7–123.3 tok/s`**（消除首请求冷 NVMe 停顿：`5.58 s → 2.60 s`）、逐字复制 **`137.4 tok/s`**、PR #225 工具调用 **`104.0 tok/s`**、采样 `T=0.7` **`77.2 tok/s`**（6/6 项 SHA-256 逐位一致） |
| **[Kimi K3.1 Pro CYBER-JANGT](runtime/experiments/kimi_k31/README.md)**（`kimi-k3.1-pro`） | **Mirage 原生 V2 Turbo CUDA（`kimi-k31-v2`）**（构建于共享 L1 `rdma_fabric` + L2 `cuda_core` + L3 `native_serve`）：100% 自研 C++/CUDA `TP4 + EP4 + DCP4` + 双环 RoCE + CUDA Graph + W4A16 分片 DFlash2 + 无损 BF16 Prefill（`w8a8=0`）；旧版 PP4 / 32K TP4 配方保留在 Studio 可选回退 | `95.5 GiB` 权重 · `4.54 GiB` DCP4 FP8 DSA KV · `0.55 GiB` DFlash2（每卡实测余量 `9.25–9.44 GiB`） | **1 × 1M ctx**（`1,048,576`） | **Apex 图内无损 GPU 采样 DFlash2（Top-32 Philox Leviathan 拒绝采样）+ 后缀查表混合（`R=5/9`）+ AttnRes 序列并行（省 `420 MiB` 临时显存）**：4K 冷 Prefill **`580.2 tok/s`**（与同长度旧版相比节省 `134 ms/4K`）、贪心 DFlash2 代码 **`28.6–34.4 tok/s`**（100% 逐位一致）、GPU 采样 `T=0.7` **`32.94 tok/s`**（较 GPU AR1 `11.30` 提速 **`2.92×`**、较旧版 Python 采样提速 **`~3.5–4×`**）、逐字复制 **`36.67 tok/s`** 贪心 / **`38.56 tok/s`** 采样 · **1M 末端解码（`pos=1,048,049`）**：AR `10.58` / DFlash2 `28.61 tok/s` · **36.5K 3/3 口令全中 · `T99 = 0.00e+00`（187/187）** · 原生视觉、工具与 **DCP=4 NVMe 前缀缓存** |
| **原生 EXL3 Kernel（`sm_121`）** | 独立 C++20 / Blackwell CUDA（`runtime/experiments/exl3`） | `1.0–8.0 bpw` | — | ExLlamaV3 `16×16` Circular Trellis + `fwht128` + `mul1`/`mcg`/`3inst` 码本 · GB10 CUDA 实测 **`12/12`** 全过（相对 CPU 最大误差 `1.49e-8 .. 1.86e-8`） |

---

## 2026-12-14 四机统一自研底座重构（Phase A → D 实测）

Mirage 将多机原生推理基础设施系统收敛为三层共享底座——**L1 统一通信底盘**（[runtime/modules/tp2_serving/README.md](runtime/modules/tp2_serving/README.md)）、**L2 共享 `sm_121a` 计算底座**（[runtime/modules/cuda_core/README.md](runtime/modules/cuda_core/README.md)）、**L3 统一原生服务壳**（[runtime/modules/native_serve/README.md](runtime/modules/native_serve/README.md)）——同时保持 Ergo `dgpp-switchless-nccl.patch` 轻量化解耦并定点反哺 GB10 EXL3 MoE 算子。以下全部对比均在同一套 4× DGX Spark 集群、目标权重 100% 冻结、零降智且温控 `<= 89°C` 下实测：

| 阶段与层级 | 共享底座 / 改动核心 | 验收模型 | 优化前 | 优化后 | 收益与零降智门禁 |
| :--- | :--- | :--- | ---: | ---: | :--- |
| **Phase A**（L1 通信底盘） | `tp2_serving/rdma_fabric.{hpp,cu}`（双环 RoCE、Split-Relay AG/A2A、2-Phase RS+AG、1-Warp Wait、内建 `coolidle`） | GLM-5.3-Flash FP8（16K / DFlash2）· Kimi K3.1 V2 | `778.6` / `71.0 tok/s` | **`866.2`** / **`72.4 tok/s`**（Kimi 21.8K `577.4`） | Prefill **`+11.3%`**（省 `56 MiB/卡`）、Decode **`+2.0%`**、`16,368/16,368` 逐位一致 · Kimi `T99 = 0.00e+00`（`187/187`），删除重复 `v2_rdma.{hpp,cu}` |
| **Phase B**（L2 计算底座） | `cuda_core/{sm121_ptx,moe_expert_loop,dflash_core,sparse_mla_core}.cuh`（7 个新核全部 `0 B` 局部内存溢出） | GLM-5.3-Flash FP8（16K / 单路 / 双路 Joint）· Kimi K3.1 V2 | `861` / `73.1` / `68.7 tok/s` | **`909`** / **`74.0`** / **`72.2 tok/s`**（Kimi 21.8K `576.2`） | 16K Prefill 累计 **`+16.8%`**（省 `3.02 s`）、单路累计 **`+4.2%`**（`execV` 省 `394` 图节点）、双路 Joint **`+5.1%`**、`0` rank 漂移、100% 逐位一致 |
| **Phase C**（L3 原生服务壳） | `native_serve/{worker_pipe,deploy_utils,vision_worker,prefix_cache,verify_harness}.py` + `arm_sha256.cpp` | Kimi K3.1 V2 / PP4 / TP4 + GLM 前端单测 | 各模型各自维护重复壳代码 | 零依赖共享标准库底座 | `45/45` pytest + `29/29` Kimi 前端 + GLM 前端测试全过；删除重复 `prefix_sha.cpp` |
| **Phase D**（Ergo EXL3 MoE） | `dgpp-switchless-nccl.patch`（满宽 `K=128` 48 KiB 2 CTA/SM + 融合 `up+relu2+rot` + 分档 `kMT∈{1,2,4}` 分组 MoE） | Amazon Ergo 1.1T（`3.08 bpw`，1M 双槽） | `637.8` / `601.9` / `39.12 tok/s` | **`662.7`** / **`614.9`** / **`39.12 tok/s`** | 38.5K 冷 Prefill **`+3.91%`**（省 `2.27 s`）、2.4K 冷 Prefill **`+2.16%`**、8 组短提示 TTFT **`+4.0%..+11.1%`**、`0/8` 贪心差异、`std::memcmp == 0`（`ergo_kernels_test` `14/14`、`pdl_wait_audit` `534/534`） |
| **Track P1**（原生双轨 RoCE Bulk） | `dgpp-switchless-nccl.patch`（74 MiB 原生双轨 RoCE Bulk 跳过 `libnccl`、`0.375 M/link` 3-Hop 双向 Ring RS、Split-Relay AR/AG、`50 ms` 解码休眠） | Amazon Ergo 1.1T（41.5K / 2.6K / Decode）· DSV4.1-1214 | `633.1` / `590.0` / `39.17 tok/s` | **`669.8–674.2`** / **`654.3`** / **`40.16 tok/s`** | Ergo：41.5K Prefill **`+5.8%..+6.5%`**、2.6K **`+10.9%`**、Decode **`+2.5%`**、**`AG +25.8%`**、每卡净省 **`450–500 MiB`**（`615/615` 单测、`543/543` PDL）；DSV4.1-1214：31.3K 冷 **`3,351–3,424 tok/s`**、重放 `0.178 s`、5/5 一致任务平均 Decode **`+1.4%`** |
| **Track P2**（流式 RS+AG 与 mHC SP） | `tp2_serving/rdma_fabric.{hpp,cu}` + `glm53_flash`（`MIRAGE_GLM53_PF_OVERLAP=1`、`MHC_SP=1`、`IDX_OWNER+MLA_CHUNK`） | GLM-5.3-Flash FP8（16K / 单路 / 双路 Joint） | `792` / `73.9 tok/s`（Phase B） | **`955`** / **`74.2`** / **`124.0`（贪心）`110.8`（采样）** | 较 Phase B **`+20.6%`**（较旧版 **`+22.7%`**，省 `3.53 s`）、mHC SP 每卡省 **`219.91 MiB`**、**`16,368/16,368` 逐位一致（`max\|dlp\|=0.000e+00`）**、`0` rank 漂移、`0` idx-ring 错误 |
| **Apex 2026-12-15**（全模型硬件撞墙压榨） | GLM Wave 1+2（`dlopen` `deq+cuBLAS` BF16 TC + Chunk-32 WY Dual-TF32 KDA + `n_pend>0` 块内直刷 + 20 槽分层快照 + M7b + 后缀查表）· Ergo（`ergo_activation_gather` 稀疏 `ReLU²` + `dspark_markov_stop` + 零 `drain()` 查找 + PR #225）· Kimi V2（图内 GPU 采样 DFlash2 + 后缀查表 + AttnRes SP）· DSV4.1-1214（6 GiB 三级 Engram 内存层级 + 零同步 Prefill + `2×2560` 列分块 AR） | 全线 4 个生产模型（4× DGX Spark，全常驻） | GLM `968` / 多轮 `~150` · Ergo `660` / 复制 `47.0` · Kimi 采样 `~9` / 4K `572.6` · DSV4.1 热重放 `191 ms` | **GLM `1,210–1,252` / 多轮 `611–681` · Ergo `762–783` / 复制 `67.6–69.0` / 工具 `56.2` · Kimi 采样 `32.94` / 复制 `38.56` / 4K `580.2` · DSV4.1 峰值 `3,571` / 代码 `123.3` / 重放 `137 ms`** | GLM 冷 Prefill **`+25–28%`**、多轮热 Prefill **`~4.2–4.5×`**；Ergo Prefill **`+15.5–20.6%`**、复制 **`+44–47%`**、工具 **`~4.9×`**（58/58 NVMe 保留）；Kimi GPU 采样 **`2.92×` vs AR1（`~3.5–4×` vs Python）**；DSV4.1 重放 **`+39.4%`**、6/6 SHA-256 逐位一致；全线 `<= 85°C`、零降智 |

### 2026-12-15 后续修复与调优

- **GLM-5.3-Flash**（[engine/README.md](runtime/experiments/glm53_flash/engine/README.md)）：对长度 `>= 1,024` token 的纯文本后缀补充近末尾回退点（不改动显式边界与多模态请求），避免尾部追加触发全量重算；OpenAI `usage.prompt_tokens_details.cached_tokens` 改为上报引擎真实命中数。
- **Ergo 与 DeepSeek-V4.1**（[docs/QUICKSTART.md](docs/QUICKSTART.md)）：Ergo 稀疏激活传输按 8 KiB 分段裁剪并在有空槽时保留文档最后一个完整分块（`16,296` token 冷输入 `787 → 810 tok/s`，尾部追加首字 `6.06 → 3.34 s`，代码解码中位数 `55.3 → 56.4 tok/s`）；DeepSeek-V4.1 对未命中的 Engram 行批量异步读取并支持可选 `lookup_tail=2`（`21,994` token 检索 `2,761 → 2,951 tok/s`，复制解码中位数 `139.6 → 157.1 tok/s`，单机最低可用内存 `12.4 GiB`）。
- **Kimi K3.1 V2**（[kimi_k31/README.md](runtime/experiments/kimi_k31/README.md)）：并行化验证阶段专家路由规划（`14.5 → 4.1 µs`，`400` 组规划逐字节一致）并收紧短预填充网格上界；修复 DSA 索引器中 `block_sum_256` 共享内存归约竞争（Compute Sanitizer racecheck `2 → 0`，`--repeat-cold 5` 全部 `163,840` 个 FP32 logit 逐位一致）；在 `V2Pipeline` 增加尾部编辑备用检查点（`0ac2ee9d`，已通过离线 `frontend_test.py`，待上线部署）。

---

## 2026-12-12 四机复测

在四台 GB10 上使用 `2e80477` 的 Ring-RoCE 配方，向 rank 0 顺序发送同一份合成 Python 代码。两种模型分词不同。每行各测一次冷请求和一次完全相同的重放，温度为 0。冷请求只生成 1 个 token，缓存命中为 0。Prefill 速率按引擎计算的 token 数和耗时计算，首字时间按客户端收到首个非空增量计算。

| 配方 | 冷输入 | 冷 Prefill | 冷首字 | 重放命中 | 重放首字 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Ergo EXL3 3.08 | 34,705 | 553.6 tok/s | 62.721 s | 34,699 | 0.182 s |
| DeepSeek V4.1 MXFP4 | 26,081 | 3,502.6 tok/s | 7.473 s | 25,984 | 0.234 s |

**Claude Code 多轮复用**。在同一组四机服务上，用改动前后的转换器各构造两轮请求。两轮的 `cch` 不同。原先第二轮 7,894 个 token 全需重算，首字 13.793 秒。转换器现在仅从系统提示开头移除匹配 Claude Code 格式的计费元数据。第二轮 7,858 个 token 中命中 7,833 个，首字 0.356 秒。这是前缀复用的收益，首次冷请求仍需完整 Prefill。

**Ergo 1M 双槽实验**。在测试容器上设置 `DGPP_ERGO_LAZY_KV=1` 可启用按需分配，默认关闭。保留完整地址空间、FP8 格式和整池准入预算，先为 12,288 / 16,384 个块分配 K/V 数据页，节约 2 GiB。两槽和前缀共享同一池。超过 786,432 个已预留 token 后，按 32,768 个 token 为单位追加，进程内保留已分配页。满池时不再节省内存。独立 GB10 测试覆盖了双槽扩到 1M、最后一块读写和图重放，一次补足 2 GiB 约耗时 75 ms。

四机对照使用 6 个相同的贪心请求，输出文本逐条一致。每 5 秒采样一次，现有版与候选版的节点最低可用内存分别为 0.05 / 1.71 GiB，推理进程最大 swap 约 101 / 0 MiB。三次 7,594 token 冷请求的 Prefill 中位数为 564.4 / 570.3 tok/s。另一次 34,702 token 冷请求的首字为 61.652 / 61.151 秒。候选为原生构建 `0d3cfb2eae37`，实测主板峰值 90.8°C。该对照用于评估内存压力，未验证持续满上下文时的性能。

候选版重启后接回原版写入的 10/10 条 NVMe 缓存，重放时命中 34,696 / 34,702 个 token，首字 0.383 秒，贪心输出文本相同。另用 786,432 token 的诊断池在 rank 0 采集 Nsight Systems 剖面，Prefill 阶段 NCCL 占内核累计时间约 47%，分组 EXL3 MoE 矩阵乘法占 29%。强制使用 NCCL Simple 后，中位数从 570.3 变为 571.0 tok/s，因此保留默认协议选择。

### 2026-12-12 至 13 日新环路验收

在双轨直连环上使用 `1718820bde02`，四台 `ergo-uncensored-308` 容器均启用 `DGPP_ERGO_LAZY_KV=1`。部署脚本默认保持关闭。通过正式网关发送两轮合成代码请求，两轮的 Claude Code 计费头不同。

| 请求 | 输入 token | KV 命中 | 实际重算 | 首字 |
| :--- | ---: | ---: | ---: | ---: |
| 首轮 | 31,433 | 0 | 31,433 | 55.427 s |
| 追加问题 | 31,457 | 31,434 | 23 | 0.402 s |

启动时四台均恢复 11 条 NVMe 缓存。另一次短请求将全池预留量推到 13,027 块，跨过初始 12,288 块边界。每 4 秒采样，最低可用内存 1.46 GiB，推理进程 swap 为 0。两组固定输入在同一环路上切换分配策略前后的贪心输出文本一致。该测试覆盖预留扩容，完整 1M 输入的持续负载仍待验证。

**监控存储**。从 schema 6 起，新的 1 分钟和 5 分钟汇总按列无损压缩并追加到 `telemetry_blocks`。原 `t1`、`t2` 保留到各自过期。请用 `/api/telemetry/series` 查询跨版本历史。用 365,340 条真实汇总在内存文件系统回放，包含 WAL 和检查点的 SQLite 写入从 516.39 MB 降到 6.31 MB。8 条全天曲线查询由 5.7 ms 增至 22.5 ms。整日控制面写入还取决于请求和运维活动。

### 2026-12-13 Ergo 长提示和代码编辑实测

四台 GB10 运行 `ergo-uncensored-308`，保留 1M 上下文、双槽和按需分配 KV。用隔离的 12 GiB 磁盘缓存，逐个发送合成请求，对比 `1718820bde02` 与 `ca0fa6d1b93a`。新版在 Prefill 尾块不能均分时省去一次重复归约，保持环路顺序，让两个 PCI 域分担大块通信。4,096 token 窗口内的局部修改优先由 DSpark 提议，远处的复制和完整匹配 64 token 后缀的连续复制仍可查历史。目标模型按 1、4 或 7 的深度验证草稿。

| 指标 | 原版 | 新版 |
|---|---:|---:|
| 31,282 token 冷 Prefill | 565.3 tok/s | 659.9 tok/s |
| 冷请求 / 重放首字 | 55.368 / 0.171 秒 | 47.438 / 0.181 秒 |
| 11 个单并发任务合计 Decode | 42.1 tok/s | 44.9 tok/s |
| 函数改名 / 生成补丁 | 48.7 / 46.3 tok/s | 65.9 / 63.1 tok/s |

两次重放均命中 31,276 token。Decode 按各请求扣除首个 token 后的 2,773 个 token 除以引擎总步耗时计算。11 个任务及长提示冷、热两次请求的贪心文本均一致。每项在温控开启时各测一次，收益随任务变化，近距离逐字复制从 70.7 降到 68.4 tok/s。改变验证深度时请核对[旧缓存设置](docs/QUICKSTART.md)。

### 在 Spark 上增量编译

使用已应用 [Mirage 补丁](runtime/experiments/ergo/patches/dgpp-switchless-nccl.patch) 的 dgpp `8bb8791` 源码目录。在本机执行下列命令，首次同步源码，后续复用同一台 Spark 上的 CMake 构建目录。脚本只编译，输出二进制路径和 SHA-256，视频解码默认关闭。首次完整构建期间请在编译节点预留内存，单个 CUDA 编译进程实测占用约 7.5 GiB。

```bash
runtime/experiments/ergo/scripts/build_dgpp_native.sh mirage@node-3 /path/to/patched-dgpp
```

## 历史生产数据（早于 Wave-2）

以下为 4× NVIDIA DGX Spark（GB10）生产集群上 `miraged` 真实记录的日常多轮 **Claude Code** 长上下文编码流量汇总（累计 **`849` 次请求**、**`201.86M` 总 Tokens**、**平均单次上下文约 `~237K` Tokens**）：

| 线上生产配方 | 真实请求 / 总 Tokens | 平均上下文 | KV 缓存命中率 | TTFT（`P50`） | Decode `tok/s`（`P50 / P95 / 均值`） | TPOT（`P50`） |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **全模型汇总** | `849` / **`201.86M`** | `~237K` | **`98.82%`**（命中 `198.97M`） | **`1.93 s`** | **`53.0 / 71.1 / 72.0`** | `18.85 ms` |
| **GLM-5.3-Flash FP8（`2×1M`）** | `627` / `175.27M` | `~279K` | **`99.12%`** | **`2.00 s`** | **`54.3 / 69.6 / 84.0`** | `18.42 ms` |
| **GLM-5.3-Flash NVFP4（`2×1M`）** | `61` / `10.49M` | `~172K` | **`96.15%`** | **`1.45 s`** | **`63.6 / 85.4 / 66.5`** | `15.73 ms` |
| **Ergo 1.1T EXL3 `3.08 bpw`（`1M`）** | `144` / `16.10M` | `~111K` | **`97.28%`** | **`2.16 s`** | **`16.0 / 43.6 / 21.7`** *（短 ctx C1 `44.2`，C2 聚合 `41.9`）* | `62.45 ms` |

- **KV 缓存复用与维护重启连续性**：实测 `98.82%` 缓存命中率直接免去近 `1.99 亿` Token 重复计算（仅 KV 缓存复用即省 `$37.08`；该窗口内等效 Claude Sonnet `$29.66` / Claude Opus `$59.32`）。Ergo 1.1T 维护重启借助驻留缓存仅需 **`39.2 s`**（CUDA Graph 捕获 `1.26 s`），NVMe KV 实测 **`10/10` 条（`1.77 GiB`）自动继承**。
- **零显存热切与多机位级一致**：M3 租户级 DSpark 适配器真机热切耗时 **`30.3 µs`**（Arm A/B 100% Bit-Exact）；DeepSeek-V4.1-Flash 原生 TP4 在 1/2/4/8 台 Spark 实测 **`13/13` 字节级一致**（4 机中位 `65.6 tok/s` / 代码 `76.2 tok/s`，`44/44` 组 Claude CLI 会话完全一致）。
- **温控与写盘（升级前基线）**。2026-12-12 升级前复核（早于 5 秒早切限频与 Schema 6 `telemetry_blocks` 上线）时，旧版纯 30 秒均值温控下过去 24 小时主板最高采样为 91.5°C；控制面在 `low` 档运行约 57 小时累计进程写入 2.12 GB（折合约 0.89 GB/天，含 SQLite WAL 与检查点）。当前代码按温度调整采样间隔，Schema 6 使用列压缩块存储。

---

## 整体架构

```mermaid
flowchart TB
    CLI["Claude Code / Codex / OpenAI & Anthropic SDK\n(客户端固定母体别名：ergo · glm-5.3-flash · deepseek-v4.1-flash · kimi-k3.1-pro)"]
    OP["浏览器 / mirage-ctl\n(Mirage Studio Web 控制台)"]

    subgraph HUB["Hub 节点 — miraged 控制面（~35 MiB 内存，纯 Python 标准库）"]
        GW["多租户流式 API 网关 (:18970)\nSHA-256 鉴权 · OpenAI & Anthropic 透明互转\n前缀 KV 键锚定 · 计费折算与 TTFT/TPOT 测速"]
        STUDIO["Mirage Studio 控制台 (:18980)\n总览 · 模型 · 用量与密钥 · 任务 · 自进化 · 运维"]
        EVO["自进化与混合精度重打包引擎\nM1 TraceVault · KV-Safe 经验库 · 轨迹级 RSI\nM3/M4 配对回放 · S3.1 路由遥测 · S3.2 EXL3 重打包"]
        DB[("SQLite WAL + 6h 内存环\n进程写入监控")]
    end

    subgraph CLUSTER["4× NVIDIA DGX Spark GB10 集群（512 GiB 统一内存 · 200GbE RDMA/NCCL）"]
        R0["Rank 0 推理前端 (:18971)\nOpenAI + Anthropic + 内部自进化/遥测接口"]
        DGPP["dgpp-serve 0.3.4（双轨 Ring-RoCE / NCCL）\nErgo 1.1T（Phase D 2-CTA + 融合/分档 EXL3 MoE）· DeepSeek-V4.1 MXFP4 & EXL3\nS2 前缀共享与 NVMe KV · M2 后缀记忆 · M3 热切 · S4.3-A"]
        NATIVE["Mirage 统一原生底座（L1 rdma_fabric · L2 cuda_core · L3 native_serve）\nGLM-5.3-Flash（FP8/NVFP4 2×1M + DFlash2 + coolidle）\nKimi K3.1 Pro V2（TP4+EP4+DCP4 1M + DFlash2 + 视觉）\nDeepSeek-V4.1-Flash（MXFP4 + Engram + Rust 前端）"]
    end

    CLI --> GW
    OP --> STUDIO
    GW --> DB
    STUDIO --> DB
    EVO --> DB
    GW --> R0
    EVO -.->|"零显存热切 / 路由遥测采集"| R0
    R0 --> DGPP
    R0 --> NATIVE
```

---

## 核心子系统

### 1. Mirage Studio 统一控制面（`:18980`）与多租户网关（`:18970`）
- **零外部依赖、极低内存**：纯 Python 标准库（`>= 3.9`）+ 单 SQLite WAL，以 `systemd --user` 托管并硬限 `MemoryMax=300M`（常驻仅约 35 MiB）。
- **母体模型别名路由**：Claude Code / Codex 等客户端只需固定填写官方基础模型名（`ergo`、`glm-5.3-flash`、`deepseek-v4.1-flash`、`kimi-k3.1-pro`），底层量化版本与模型切换全部在 Studio 网页完成——支持主副两行**快速切换**（二次确认、切换态锁定与进度跳转）、4 机原子切换、内存准入校验与故障自动回滚。当多个别名指向同一运行配方时，`miraged` 会在 SQLite 中持久化唯一选中的 `active_alias`（页面仅高亮当前选中项，同实例切换选中不重启推理容器），网关仍对所有匹配别名保持可路由。
- **OpenAI + Anthropic 双协议全兼容**：统一对外提供 `/v1/chat/completions`、`/v1/completions`、`/v1/responses`、`/v1/models` 以及 Anthropic `/v1/messages`、`/v1/messages/count_tokens`，对仅支持 OpenAI 的后端自动完成流式、思考块与工具调用的透明互转（`anthropic_compat.py`）。
- **多用户用量、测速与省钱账本**：个人 `sk-mirage-...` Token 仅存 SHA-256 摘要，精准统计按用户/按模型的 Prompt / KV 缓存命中率 / Output Tokens、Decode `tok/s`（均/P50/P95）、Prefill `tok/s`、TTFT、TPOT 及按官网定价折算的等效 API 节省金额（`pricing.py`）。
- **写入监控与 KV 维护重启**。10 秒遥测保留在 6 小时内存环内，`low` 档每 10 分钟写入聚合数据。Studio 展示实测进程写入量。维护重启会核对缓存绑定和恢复条数，默认保留其他目录。

### 2. 全栈无损自进化与推理加速体系（M1–M4 + S1–S4）

| 层级 | 核心能力 | 主模型权重 | 新增显存 | 核心保障 |
| :--- | :--- | :---: | :---: | :--- |
| **M1** | 脱敏 `TraceVault` 轨迹采集 + KV 安全租户经验库（`session_playbook_pins`） | 冻结 | `0 B` | 会话首轮锁定版本，0% KV 缓存失效；租户隔离（`off`/`isolated`/`shared`） |
| **M2** | `dgpp-serve` 跨会话、按租户隔离的持久化后缀记忆（`<= 8` 租户、`<= 131K` tok/租户） | 冻结 | `0 B` | 100% 目标模型校验位级一致；TP4 日志锁步同步 |
| **M3 / M4** | 零显存租户级 DSpark 运行时适配器（`M3DA` v1、`< 0.2 ms` 热切、C++20 离线 Draft-OPD 训练器）+ 真实配对回放门禁与自动回滚 | 冻结 | `0 B` | 0 CUDA Graph 重捕获；真机实测 `30.3 µs` 热切，Arm A/B 输出完全一致 |
| **S2** | 网关自动锚定系统提示 + 工具头 `prompt_cache_key` + `dgpp-serve` 子代理冷头合并与 NVMe 恢复优先唤醒 | 冻结 | `0 B` | 协议转换时排除 Claude Code 的请求计费头，保留系统指令和用户正文 |
| **S3.1 / S3.2** | 零开销 63×256 MoE 路由遥测 + 收敛/漂移门禁 + `O(4 MiB)` 流式混合精度 EXL3 重打包与四元组校验（`exl3_repack.py`）+ `2/3/4/5/6/8-bit` 混合算子 | 重打包（`4/3/2 bpw`） | **净省 `11.97 GiB/卡`** | 热 Top-20% 专家升至 `4 bpw`，0 专家删除，均匀包 `resident_image_key` 字节兼容 |
| **S4.1 / S4.2** | 多轮因果轨迹复盘 `TrajectoryRSIEngine`（中英纠偏提取、极性冲突检测、Dream-RSI 留出回放门禁）+ 空闲自动 RSI 与 30 天过期规则清理 | 冻结 | `0 B` | 会话锁版本无痛上线，空库零无效轮询 |
| **S4.3-A** | 在线条件 Platt 置信度校准 + 按并发分桶 `lambda` EWMA + MoE 专家重叠次线性行开销 + 可选 DSpark `markov_select` 帧内早停 | 冻结 | `0 B` *（核心 3 项）* | TP4 确定性 IEEE-754 双精度计算，100% Bit-Exact，全部参数默认关闭按需启用 |

---

## 5 分钟极速部署

> 完整图文与排障手册见 [docs/QUICKSTART.md](docs/QUICKSTART.md)。

### 前置条件
- 1 / 2 / 4 台 Linux + NVIDIA GPU 节点（推荐 DGX Spark GB10，Ubuntu 24.04 + CUDA 13.0 + Docker + NVIDIA Container Toolkit）
- Python `>= 3.9`
- 控制机/Hub 已配置到各节点的免密 SSH（`ssh-copy-id <user>@<host>`）
- Hub 节点开启用户级常驻（确保重启后自动拉起）：
  ```bash
  sudo loginctl enable-linger "$USER"
  ```

### 第 1 步：配置集群与环境预检
```bash
git clone <你的仓库地址> mirage
cd mirage
./scripts/setup-cluster.sh
```
向导会自动检查各节点 SSH / Docker / GPU / Linger / 磁盘余量，并生成被 `.gitignore` 保护的本地文件 `runtime/experiments/deepseek_v41/tp4/ops/cluster.local.json`。

### 第 2 步：一键安装控制面、网关与加固组件
```bash
./scripts/deploy.sh install           # 安装 miraged (:18980)、多租户网关 (:18970) 与开机自恢复
./scripts/deploy.sh governor          # 可选：4 机 GPU 闭环温控守护（主板 <= 89°C）
./scripts/deploy.sh ssd-protect       # 可选：系统级 NVMe 寿命保护
./scripts/verify.sh http://<Hub-IP>:18980
```

### 第 3 步：30 秒接入 Claude Code / Codex
1. 浏览器访问 **`http://<Hub-IP>:18980`** → **`用量与密钥`** → **`API 密钥与租户`** → 生成个人 `sk-mirage-...` Token。
2. 客户端终端配置环境变量（直接填母体别名，后续在网页切底层量化版本无需改客户端）：
   - **Claude Code**：
     ```bash
     export ANTHROPIC_BASE_URL="http://<Hub-IP>:18970"
     export ANTHROPIC_AUTH_TOKEN="sk-mirage-<你的Token>"
     export ANTHROPIC_MODEL="ergo"   # 或 glm-5.3-flash / deepseek-v4.1-flash / kimi-k3.1-pro
     claude
     ```
   - **Codex / OpenAI SDK**：
     ```bash
     export OPENAI_BASE_URL="http://<Hub-IP>:18970/v1"
     export OPENAI_API_KEY="sk-mirage-<你的Token>"
     ```

### 常用运维命令（`mirage-ctl`）
```bash
mirage-ctl ps                                       # 一眼看全集群：当前模型、4 机温度/频率/内存/NVMe
mirage-ctl ls                                       # 查看已安装模型与单卡内存准入余量
mirage-ctl use ergo-uncensored-308                  # 4 机原子切换模型（含失败自动回滚）
mirage-ctl usage --hours 24                         # 查看近 24h 按用户拆分的用量、速度与省钱统计
mirage-ctl exl3 plan --params-b 1100 --expert-bpw 2.75
./scripts/deploy.sh update                          # 热更新 miraged（~2 秒，0 秒中断 GPU 推理）
```

---

## 仓库目录结构

```text
mirage/
├── scripts/                                        # 集群配置向导、一键部署、SSD 保护与冒烟验证脚本
├── runtime/
│   ├── backends/
│   │   ├── glm53_flash/                            # GLM-5.3-Flash 原生 CUDA Kernels (FP8/NVFP4/M1/B1/coolidle/Vision)
│   │   ├── deepseek_v41_ffn/                       # DeepSeek-V4.1 原生 TP4 CUDA Kernels
│   │   └── deepseek_v4_ffn/                        # 共享 CUDA 采样器与 Prefill GEMVx 基础原语
│   ├── experiments/
│   │   ├── ergo/                                   # Ergo 1.1T 拼接/拉取/验收脚本、部署模板与 dgpp-serve 补丁
│   │   ├── exl3/                                   # 原生 GB10 sm_121 EXL3 C++20/CUDA 算子与精度单测
│   │   ├── glm53_flash/engine/                     # GLM-5.3-Flash TP4 运行时与 OpenAI/Anthropic 前端
│   │   ├── kimi_k31/                               # Kimi K3.1 Pro V2 Turbo（TP4+EP4+DCP4 1M）引擎、视觉与前端
│   │   └── deepseek_v41/tp4/
│   │       ├── miraged/                            # 零依赖控制面、多租户网关、自进化引擎与 Studio SPA
│   │       └── ops/                                # 集群模板 (cluster.example.json) 与 GPU 温控守护
│   ├── services/deepseek_v41_agent/                # DeepSeek-V4.1 原生 Rust OpenAI/Anthropic 前端
│   ├── host/                                       # 主机 C++20 运行时与单元测试 (CMake)
│   └── modules/                                    # 共享 L1 tp2_serving (rdma_fabric)、L2 cuda_core (sm_121a)、L3 native_serve
├── src/mirage/                                     # Exact EVM 模拟器、打包器、内存准入与模型适配器
├── docs/                                           # 架构文档、快速入门、EXL3 与运维手册
├── tests/                                          # 离线自动化测试套件（2,450+ 用例，含防泄露脱敏门禁）
├── AGENTS.md                                       # 开发者与 AI Agent 完整协作与开发规范
├── README.md                                       # English README
└── README.zh-CN.md                                 # 简体中文文档
```

---

## 离线开发、测试与安全脱敏

无需 GPU 即可在本地跑通控制面、多租户网关、自进化、EXL3、主机 C++20、Rust 前端、Studio JS 语法及仓库脱敏门禁：

```bash
# 1. 仓库脱敏门禁 + 核心控制面、网关、EXL3 与自进化测试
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

# 2. 全量 Python 测试 + Ergo 脚本测试 + 温控单测 + Studio JS 语法校验
python3 -m pytest tests/ runtime/experiments/ergo/scripts/ runtime/experiments/deepseek_v41/tp4/ops/thermal/test_governor.py
node --check runtime/experiments/deepseek_v41/tp4/miraged/ui/app.js

# 3. 主机 C++20 与 Rust 前端测试
cmake -S runtime/host -B build/host -DCMAKE_BUILD_TYPE=Debug && cmake --build build/host -j && ctest --test-dir build/host --output-on-failure
cargo test --locked --manifest-path runtime/services/deepseek_v41_agent/Cargo.toml
```

### 安全与脱敏承诺
- 仓库内所有配置模板、脚本、补丁与测试均已彻底脱敏（仅含 `node-0..3`、`10.0.0.1..4` / `127.0.0.1` 等占位值，无真实主机名、内网/Tailscale IP、私密路径或 API Key）；
- `.gitignore` 默认拦截 `*.local.json`、`*.ours.json`、`production.conf`、`*.key`、`api-key`、`*.pem` 与 `.env*`；
- `tests/test_sanitization.py` 作为 CI 强制门禁运行；所有开发者与 AI Agent 动手前请先阅读 [AGENTS.md](AGENTS.md)。
