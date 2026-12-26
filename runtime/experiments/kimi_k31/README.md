# 在四台 DGX Spark 上运行 Kimi K3.1 Pro JANGT

在 Studio 中选择一个配方，等四台机器就绪后再使用对应的客户端别名。

| 用途 | Studio 配方 | 客户端别名 | 本地前缀目录 |
|---|---|---|---|
| **V2 Turbo `TP4 + EP4 + DCP4`（1M、无损 BF16、CUDA Graph + 双环 RoCE，推荐默认）** | `kimi-k31-v2` | `kimi-k3.1-pro` | `prefix-cache-v2` |
| 保留逐行 FP32 乘加顺序（PP4 基线） | `kimi-k31-jangt` | `kimi-k3.1-pro`（可在 Studio 切换） | `prefix-cache` |
| 加速长文本预填充（PP4 Tensor Core，可选） | `kimi-k31-jangt-tensor` | `kimi-k3.1-pro-fast` | `prefix-cache-tensor` |
| 早期 32K TP4 + EP4 实验配方（已被 V2 取代） | `kimi-k31-jangt-tp4` | `kimi-k3.1-pro-tp4` | `prefix-cache-tp4` |

四种配方使用相同版本的 JANGT 权重（全部 82,432 个路由专家 100% 保留、零裁剪、零目标权重重量化），分别校验和保存缓存。`kimi-k31-v2` 与两种流水线配方支持完整 **1,048,576（1M）** 上下文，早期 TP4 配方支持 32,768 个位置。每种配方均为单会话槽位，输入与输出共用上下文预算。客户端统一使用官方母体别名 `kimi-k3.1-pro`，在 Studio 页面按需切换后端配方。启用 `--prefix-cache` 后，重启或切模可从四机本地 NVMe 恢复工具定义和系统提示前缀。

使用 [DealignAI 的 Kimi K3.1 Pro JANGT 权重](https://huggingface.co/dealignai/Kimi-K3.1-Pro-CYBER-JANGT/tree/806d2d0c1b9ec5c0fb3e8001f6b20bfe09b911ac)，格式为 `jangt_l12_v2_ragged`。计算参考该版本的 [JANGT 位流和码本](https://huggingface.co/dealignai/Kimi-K3.1-Pro-CYBER-JANGT/blob/806d2d0c1b9ec5c0fb3e8001f6b20bfe09b911ac/runtime/cuda_jangt/jangt_ext.py)、[专家投影与 SiTU](https://huggingface.co/dealignai/Kimi-K3.1-Pro-CYBER-JANGT/blob/806d2d0c1b9ec5c0fb3e8001f6b20bfe09b911ac/runtime/vllm_jangt_plugin.py) 和 [SGLang Kimi K3 的潜空间归一化顺序](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/models/kimi_k3.py)。只读取 safetensors 数据。构建使用本仓库的 C++、CUDA 和 RDMA 源码，无需下载模型仓库的 Python 模块或预编译引擎。

## 四机服务

### 流水线并行（PP4）

两种 1M 配方按连续层号组成四级流水线。默认通过 SSH 和容器标准输入输出传递激活。加速配方可选 RoCE，在启动时通过原有通道交换各机的 RoCE v2 地址和连接信息。引擎根据实际接线识别邻居，直接发送到下一分区，跨对角线时由相邻节点中继。不需要新的监听端口。下文的单层 EP4 程序独立验证专家并行。

| Rank | 层号（从 0 开始） | KDA | DSA | 主干与词表分片 | 其他权重 |
|---|---|---:|---:|---:|---|
| 0 | 0–23 | 18 | 6 | 94.32 GiB | MoonViT 和投影层 0.83 GiB |
| 1 | 24–47 | 18 | 6 | 95.55 GiB | |
| 2 | 48–71 | 18 | 6 | 97.00 GiB | |
| 3 | 72–92 | 15 | 6 | 90.35 GiB | DFlash2 5.19 GiB |

共享专家下投影按张量读取。第 54–59 和 68–70 层保留 BF16，其余 MoE 层读取 Q6。

每张卡的六个 DSA 层各保留 576 个 BF16 潜向量分量和 128 个 BF16 索引分量，满容量共 8.25 GiB。KDA 的递归状态和卷积历史按检查点保存。四个长期检查点优先保留工具定义、前置系统提示和最近请求的末尾，另有四个临时检查点用于草稿回滚。临时检查点中只保存一份完整的 KDA 状态，后续位置保留重新执行递归所需的数据。一次回退同时恢复四台机器的 KDA 状态、DSA 有效长度及草稿模型的滑动窗口。

长文本连续预填充。纯文本段待处理位置达到 1,024 且结束位置不超过 65,536 时，前端按长度发送批次，FP32 最多 512 行，加速版最多 1,024 行，跨检查点保持四级流水线工作。引擎复用尚未写入的 DSA 缓存尾部作为临时空间，按专家分组执行投影，逐位置推进递归状态。小批次、空间不足或更长的上下文沿用原路径。草稿模型只需在每个保存点保留最后 1,024 个位置。加速版向上对齐到 128 行进行矩阵计算，只按实际行数更新 KDA、草稿窗口和检查点。选中同一个专家的相邻两个 16 行组可以合并读取权重。

加速版对大矩阵使用 BF16 Tensor Core 和 FP32 累加，另算输入的 BF16 舍入残差。Q6 和 JANGT 投影也补偿权重的第一阶舍入误差。小投影和路由计算保留 FP32 路径。所有层和专家均保留，输入和权重的低位残差相乘项省略，累加顺序也有变化。两种配方的路由和最终输出可能不同。

启用 RoCE 后，每个分区有一个 3 MiB 的收发缓冲区，承担中继的分区另有一个独立缓冲区。1,048,576 个位置的配置下，64 行以上、结束位置不超过 65,536 的纯文本大批次通过 RoCE 分段传输。每段带位置和长度，接收方逐段核对。短批次、解码和控制指令仍走原通道。链路初始化失败会中止启动，在途批次出错后丢弃该次流水线，避免读取部分状态。

贪心生成可由 DFlash2 每轮提出四个候选，主模型逐个验证，在第一个不一致处发出主模型的选择并回退多算的状态。采样请求直接使用主模型分布。贪心一致性在同一配方、相同的预填充状态下比较。

### 张量并行和专家并行（TP4 + EP4）

第三种配方让四台机器一起计算每一层。每台负责 24 个注意力头和 224 个路由专家。大矩阵按输出行切分，每行的点积仍在同一台机器上完成。路由结果在四机相同，各机只传输自己算出的专家向量，接收后按原始 top-16 顺序做 FP32 加权。小投影、稀疏索引和 24 层 DSA 的 KV 在每台机器上各存一份。第 3 号分区（rank 3）额外持有词嵌入、词表投影和 DFlash2，视觉塔仍在第 0 号分区。

解码时四台通过两条 RoCE 通道交换激活。贪心推测解码一次验证一个已选 token 和四个草稿，复用词表权重。临时回滚点与大批量预填充共用空间，持久检查点单独存放。长提示按 256 或 512 行做补偿计算。原始输入短或命中大部分前缀时，TP4 的解码收益更明显。长输入的首字等待优先使用 PP4 加速版。两者的浮点计算和分批边界存在差异，不能保证任意提示跨配方逐字一致。

### 工具和系统提示缓存

工具较长时，首次请求仍需计算全部输入。从第二次开始，即使 Claude Code 在用户提问之后追加一条环境信息，前面的工具和系统提示也有独立检查点。只有与新请求逐 token 匹配的前缀才能复用。新问题之后的环境信息依赖前面的计算，需要重新处理。

从早期版本升级时，需要为四个工作容器增加缓存挂载，并重新安装前端服务单元。通过 `deploy.py` 创建的配方会启用 `--prefix-cache`，由每台工作机将状态保存到 `$ROOT` 下对应配方的前缀目录，目录权限为 0700。独立运行前端时默认关闭。每台每个配方最多保留两个前缀文件，分别对应工具和前置系统边界。每个边界须有 1,024 到 32,768 个 token。只有完整纯文本前缀能保存，不存用户消息、回复、原文或原始 token ID。KV 和递归状态仍可能包含系统提示信息，按本地模型缓存管理。关闭服务后删除该目录内的 `prefix-0.bin` 与 `prefix-1.bin` 可清除缓存。

每次恢复核对输入 token 序列摘要、模型清单、引擎二进制和各分区的 SHA-256 校验。任一台缺失或校验失败就放弃该长度的缓存，尝试更短的共同边界或重新计算。旧模型或旧程序生成的状态不会复用。前端 `/metrics` 的 `mirage_k31_prefix_disk_*` 计数器分别记录成功恢复次数、恢复的 token 总量、写入次数和失败次数。

### V2 Turbo 引擎（`TP4 + EP4 + DCP4` · 1M 上下文 · 100% 自研 C++/CUDA）

启用 `--prefix-cache` 且租户允许暂存时，V2 在切换长文本任务时会在各 rank 的内存中暂存最多两个提示末端。`learning_mode=off` 仍禁止保存这类快照。只有需要回退至少 4,096 个 token、检查点长度不超过 131,072 且全部为文本时才尝试保存。每个 rank 的缓存映射和交换缓冲区合计上限为 896 MiB，分配前检查系统可用内存，预留 8 GiB。此限制只影响复用机会，仍可使用完整上下文。暂存包含 KDA、DSA、索引和 DFlash 状态，前端保留对应的 token 用于逐项匹配。该层不写入 NVMe 前缀文件，进程退出后失效。

升级与回滚时同时切换 `v2_pipeline.py` 和全部四个 `k31_v2` worker。旧 worker 收到未知命令会退出。命中时若还需要保存当前会话，先向全部 rank 发送只读检查 `X?`。全部同意后才通过 `X` 分块交换，每块最多 4 MiB。预检被拒时优先用 `I` 恢复原有快照。实际执行仍需检查可用内存，部分交换后失败时通过 `D` 清除两个槽并重置四个 rank。

恢复前校验租户范围和完整 token 前缀，四个 rank 必须同时命中。部分导入失败时统一重置，并从可验证的前缀重算。`mirage_k31_turn_hits_total` 和 `mirage_k31_turn_tokens_total` 单独统计内存恢复。等待中的流式请求按进入推理队列的顺序执行，Messages 发 ping，Chat 发 SSE 注释。排队耗时与取消次数见 `mirage_k31_queue_wait_seconds_sum` 和 `mirage_k31_queue_cancellations_total`。

`kimi-k31-v2`（源码：`k31_v2.cu`、`v2_kernels.cuh`、`v2_prefill.cuh`、`v2_dsa.cuh`、`v2_dflash.cuh`、`v2_pipeline.py`，底层复用共享三层底座 `runtime/modules/tp2_serving/rdma_fabric.{hpp,cu}`、`runtime/modules/cuda_core/`、`runtime/modules/native_serve/`）将 93 层模型（69 层 KDA + 24 层 DSA）全面重构为四机 **TP4 + EP4 + DCP4** 架构，零第三方预编译二进制、零目标权重重量化：

- **显存与 1M 上下文**：采用 **DCP=4（Distributed Context Parallel）FP8 DSA KV 缓存**（每卡仅存 1/4 历史 token，1M 上下文仅占 `4.54 GiB/rank`），叠加词表分片（`embed` / `lm_head` 四卡均分）、NVFP4 W4A16 分片 DFlash2 草稿模型（`0.55 GiB/rank`，目标验证仍 100% 精确）、零码本 SMEM 3-op 寄存器 JANGT 解包，实现 **1M 全量常驻 + 四机实测空闲 `9.36–9.61 GiB`（`Rule-H PASS` 最低余量 `11.16 GiB >= 8.00 GiB`）**。
- **通信与计算重叠**：双环 RoCE v2（`decode_ring` + `bulk_ring`）支持 Split-Relay AllGather、AllToAll、2-Phase RS+AG 流式重叠以及 GEMV+RDMA 融合 Staging；Decode（`R=1` 纯 AR 与 `R=5` DFlash2 验证）全程捕获为单流 **CUDA Graph**，将验证步、KDA 状态提交、DFlash2 环写入与下一轮 4-token 草稿生成全部收拢到单次图启动内，零 Python/SSH 轮间往返。
- **无损 BF16 Prefill**：支持 `chunk=4096` 无损 BF16 Tensor Core 预填充（`w8a8=0`）、原生 `N=8` MMA 分组专家 `k_gu8_loop` / `k_dn8_loop`、列向 Reduce-Scatter 重叠共享下投影以及滑动窗口 KDA 卷积与 WY 融合内核。

#### 2026-12-14 V2 Turbo 四机实测与网关全链路验收

同一套四台 DGX Spark（GB10，200 GbE RoCE），原生 `-Werror all-warnings` 编译（0 警告），完整 `1M` 上下文、无损 BF16 Prefill（`w8a8=0`，`chunk=4096`），`v2_bench.py` 与正式网关实测结果如下：

| 指标（4× DGX Spark） | Codex V1 (`82715352`) | 发布方参考（DealignAI） | **Mirage V2 (`kimi-k31-v2`)** | 对比与一致性 |
|---|---:|---:|---:|---|
| **21.8K 冷 Prefill** (`21,832` tok) | — | `494.0 tok/s` (`44.19 s`) | **`572.5 tok/s`** (`38.14 s`) | 三处检索通过，发布方独立测量 |
| **2K 冷 Prefill** (`2,042` tok) | `99.1 / 172.3 tok/s` | `598.9 tok/s` (`3.419 s`) | **`592.9 tok/s`** (`3.444 s`) | **提升 3.4–6.0× vs V1**，`passkey=True` |
| **短文纯 AR Decode** | `6.14 tok/s` (32K) | `12.13 tok/s` (`82.4 ms`) | **`12.05 tok/s`** (ZH) / **`11.98 tok/s`** (Fib `83.5 ms`) | **提升 2.0× vs V1**，距发布方 0.7% |
| **DFlash2 代码 Decode** | `12.34 tok/s` (32K) | `34.89 tok/s` (`126.5 ms/rd`) | **`34.37 tok/s`** (**`124.1 ms/rd`**，30 轮，`83.3%` 接受) | **单轮延迟快于发布方 2.4 ms**，**提升 2.79× vs V1**，`exact=True` |
| **1M 末端 Decode** (`pos=1,048,049`) | 仅 32K (TP4) | 1M | **AR `10.58 tok/s` · DFlash2 `28.61 tok/s`** | 合成前缀，仅比对前 64 个输出 token |
| **R=1 vs R=5 逐层一致性 (`T99`)** | — | — | **短文与 1M 全部 187 检查点 `0.00e+00`** | **100% 逐位一致**，无降智 |
| **四机可用内存 / 峰值主板温度** | `8.93 GiB` / `86.7°C` | — | **`9.36–9.61 GiB`** / **`84.8°C`** | 满足 `>= 8 GiB` 与 `<= 89°C` |

**正式网关全链路 E2E 验收（统一官方别名 `kimi-k3.1-pro` → `kimi-k31-v2`）**：
- Studio 切换就绪耗时 **`122.8 s`**，`Rule-H PASS`（最低余量 `11.16 GiB`），健康检查 `status=ok`，零告警。
- OpenAI `/v1/chat/completions`（流式与非流式输出完全一致，流式首字 `1.08 s`）与 Anthropic `/v1/messages` SSE 流式（中文首字 `1.79 s`）均返回 HTTP 200。
- 视觉验收：64×64 纯红/纯蓝 PNG 正确识别，损坏 JPEG 稳定返回 HTTP 400 且服务保持健康。
- 工具调用验收：`/v1/messages` `tools` 完整走通 `tool_use` → `tool_result` → 正确汇总回复。
- 网关长文检索：2K（`1,762` tok，`4.74 s`）与 21.8K（`18,772` tok，`35.19 s`，端到端 `533.5 tok/s`）均精确召回 7 位口令。
- **DCP=4 NVMe 前缀缓存重启命中**：`2,439` token 系统提示写入四机本地 NVMe（`mirage_k31_prefix_disk_writes_total=1`），经 Studio 完整重启清空显存后重发请求，直接从磁盘恢复 **`2,411` token**（`mirage_k31_prefix_disk_hits_total=1`，`cache_read_input_tokens=2411`，端到端从 `7.45 s` 降至 **`2.68 s`**）。

#### 2026-12-15 V2 Apex 硬件撞墙优化实测（GPU 采样 DFlash2 + 后缀查表 + AttnRes SP）

在 V2 Turbo 基础上新增四项无损硬件压榨，并在 4× DGX Spark 实机完成 A/B 验收（零目标权重改动、`MemAvail = 9.25–9.44 GiB`、主板 `<= 85°C`）：
- **图内无损 GPU 采样 DFlash2（`temperature > 0`）**：将 163,840 词表纯 Python 排序替换为 CUDA Graph 内 Top-32 重排 Softmax + 确定性 Philox-4x32-10 Leviathan 拒绝采样（仅单次 `800 KiB` `decode_ring->gather`），`temp=0.7, top_p=0.95` 实测 **`32.94 tok/s`**（较 GPU AR1 `11.30 tok/s` 提速 **`2.92×`**，较旧版 Python 采样 `~8–10 tok/s` 提速 **`~3.5–4×`**，同种子 100% 确定性复现）。
- **后缀查表 + DFlash2 混合验证（`R=5/9`）**：O(1) 4-gram 提示后缀匹配跳过草稿模型直入外部草稿图 `gx_ver5_ext` / `gx_ver9_ext`，逐字代码复制实测 **`36.67 tok/s`**（贪心）/ **`38.56 tok/s`**（采样 `T=0.7`，同 SHA 精确一致）。
- **AttnRes 序列并行（`MIRAGE_K31_ATTNRES_SP=1`）+ DSA 索引重叠 + 4-Warp 块三角 WY**：4K 冷 Prefill 从 `572.6` 提升至 **`580.2 tok/s`**（`-134 ms/4K`，临时显存净省 `420 MiB`，36.5K 3/3 口令全中）。经实机消融，`k_gu8_loop_smem` 与 `q8_mm_pipe4` 因 DRAM 竞争回退已默认关闭（严守 `>= 1.00×` 铁律）。

#### 2026-12-15 路由与吞吐复测

GPU 按每个专家的行掩码同时计算槽位和行号，保留原来的首次出现顺序和每行的 top-16 归约顺序。短续聊的工作区和网格上界取 `min(896, 16 × 输入行数)`。在 4 台 GB10 同一进程内交替运行前后版本，使用 64K 容量和相同的 80 个代码输出 token。4 次测量的引擎中位吞吐为 `31.25 → 31.61 tok/s`。同批次试验的长提示专家排序因收益不稳定已移除。单卡 R=5 路由规划耗时 `14.5 → 4.1 µs`，R=2、5、9、16 共 400 组规划逐字节相同。

瓶颈随输入变化。R=5 短上下文的 69 层 KDA 输入投影在 rank 0 每次读取约 6.28 GB 权重，基线 CUDA 事件耗时 27.41 ms，按权重字节数折算约 229 GB/s。同机 512 MiB 连续读测试峰值 240.6 GB/s。这个估算只覆盖输入投影。16K 输入中的 4K 预填充分块仍有约 42% 时间花在路由专家上。持续运行时温控会改变时钟上限，复测应同时记录温度和频率。

`v2_bench.py` 现在要求分词长度与目标一致，逐项比较完整输出序列，检索或对照失败返回非零退出码。1M 测试在合成历史尾部用相同的生成预算比较两条路径。

#### 长提示一致性检查

索引器先计算均值，再用同一组线程计算方差。旧的 `block_sum_256` 让第一个 warp 在其他 warp 读完前覆写共享结果，可能改变稀疏注意力选中的位置。修复后每个 warp 从同样的八个部分和计算结果，读完后同步，仍按原顺序求和。

在既有的 `v2_bench.py` 四机命令上加 `--repeat-cold 5`，可单独运行 10,674 token 的重复冷输入检查。前两次 4K 命令之后还有 2,481 个稀疏注意力输入行，再单独运行末尾 token。首字的 163,840 个 FP32 分数中只要有一项与首轮逐位不一致或出现非有限值，检查就会失败。旧版的 `T99` 或只检查生成文字都可能漏掉这个问题。升级时请保留原缓存备份，让新二进制按自己的缓存标识重新预填充。

在 1M 容量、四机同一构建下，使用另一份带 20 个工具的 13,857 token 请求重跑 5 次。修复前有一次分歧从第 39 层的 DSA 索引开始，最大 logit 差 4.92。修复后 5 次的全部分数一致，独立 DSA 量化核的 Compute Sanitizer racecheck 从 2 个错误降为 0。连续冷输入期间吞吐从 589 降到 499 tok/s，最热节点的频率上限降至 1,400 MHz。

另在 `V2Pipeline` 中补充了尾部编辑备用检查点（`0ac2ee9d`）：仅当 `len(checkpoints) + 3 <= slots`（即不挤占提示末端与完整回复槽位）时，在最后一个完整预填充分块边界额外保存一次，且不拆分原有 4K 分块。该改动已由 `frontend_test.py` 离线单测覆盖，尚未上线部署到生产容器。

#### V2 部署步骤

完成基础 `raw` 下载与 TP4 分片后，构建 V2 权重打包与引擎并注册到 Studio：

```bash
cd "$ROOT"
# 1. 在 rank 0 原生编译 k31_v2 与 k31_v2_repack 并分发到全部节点
make -C experiments/kimi_k31 -j2 k31_v2 k31_v2_repack k31_vision
for host in node-1 node-2 node-3; do
    scp experiments/kimi_k31/k31_v2 "$host:$ROOT/experiments/kimi_k31/"
done
# 2. 在各节点创建只读 V2 容器（使用本地运行镜像 $IMAGE）
python3 experiments/kimi_k31/deploy.py worker --v2 --root "$ROOT" --rank "$RANK" --image "$IMAGE"
# 3. 仅在 rank 0 安装 systemd 用户服务并向 Hub 注册到统一别名 kimi-k3.1-pro
python3 experiments/kimi_k31/deploy.py unit --v2 --root "$ROOT" \
  --hosts node-0 node-1 node-2 node-3 --listen 10.0.0.1:18971 --key-file "$KEY_FILE"
python3 experiments/kimi_k31/deploy.py register --v2 --root "$ROOT" \
  --hosts node-0 node-1 node-2 node-3 --control http://10.0.0.2:18980
```

### 2026-12-13 TP4 + EP4 验收（历史基线）

版本 `f88acc1a`，同一套四机和温控配置。Studio 从 GLM FP8 切到新配方用时 120.3 秒，计时不含在下表的请求时延里。上下文上限为 32,768 个位置，输入与生成共享，无并发槽位。

| 43 token 的迭代 Fibonacci 函数 | PP4 加速版 | TP4 + EP4 |
|---|---:|---:|
| 冷输入 55 token，DFlash2，客户端首字 | 3.98 s | 2.81 s |
| 热缓存普通贪心解码 | 2.41 tok/s | 6.14 tok/s |
| 热缓存 DFlash2 解码 | 5.27 tok/s | 12.34 tok/s |

正式网关三次返回相同函数，分别检查了冷请求、热缓存普通贪心和热缓存推测解码。草稿接受率为 34/36，生成速度按首字后剩余的 42 个 token 计。单独的容器中文分析测试取前 128 个 token，接受 79/185 个草稿，DFlash2 为 6.84 tok/s，普通贪心为 6.14 tok/s。两者输出逐字一致。模型切换前保存的 1,287 个前缀 token 经重启后从本地 NVMe 恢复，1,316 token 的测试请求全程 3.14 秒。

同一轮正式网关验收还测了 Mac 上的 Claude Code 2.1.283，空目录、20 个内建工具，无第三方 MCP。三个结果均正确。

| Claude Code 请求 | 输入 / 命中 | 服务端首 token | 客户端全程 |
|---|---:|---:|---:|
| 首次请求 | 13,863 / 0 | 139.96 秒，99.05 tok/s | 141.22 秒 |
| 另起进程重复请求 | 13,863 / 13,862 | 0.22 秒 | 1.49 秒 |
| 更换问题 | 13,869 / 11,952 | 23.03 秒 | 24.28 秒 |

换题时前缀来自 NVMe。正式网关还通过了截断 JPEG 拒绝、红蓝换图和工具往返检查。整个验收期间最低系统可用内存为 8.93 GiB，最高主板采样 86.7°C，Studio 触发过 85°C 温度告警。吞吐受输入长度、温控和草稿接受率影响。32K 是容量配置，未完整填满 32K 做压力测试。

四机独立服务测试中，16,384 token 库存检索的客户端首字为 154.52 秒，106.03 tok/s，零命中，三处检索都正确。该次测试在接入图像、NVMe 和复用草稿临时空间之前进行。五个代表层（0、1、3、54、92）比较了单 token、五行验证、16 行、256 行和 512 行批次。与对应计算路径的完整层输出逐字节一致。128 行曾观察到小幅舍入差异，长提示实现使用 256 行或 512 行，尾部补齐只用于矩阵计算。

### 2026-12-13 加速配方与 RoCE

在同一套四机上，使用 `3951f8ae` 和 `--tensor --roce`。等待服务就绪及各机频率上限恢复后分别测两组冷请求。切入模型用时 115.8 秒，单独计时。温控保持开启，最高主板采样 87.5°C，最低可用内存 8.85 GiB。每种场景各测一次。

| 场景 | 输入 / 命中 | 服务端首 token | 客户端 |
|---|---:|---:|---:|
| Claude Code 2.1.283，20 个内建工具 | 13,861 / 0 | 80.45 秒，172.29 tok/s | 全程 82.69 秒 |
| 重复同一请求 | 13,861 / 13,860 | 0.51 秒 | 全程 2.72 秒 |
| 另起进程，更改问题 | 13,867 / 11,952 | 19.65 秒 | 全程 21.86 秒 |
| 三处库存检索，网关 SSE | 16,384 / 0 | 82.61 秒，198.32 tok/s | 首字 82.64 秒，198.26 tok/s |

Claude Code 用空目录、默认工具、无第三方 MCP，三次返回 3、3、5，未执行工具。库存检索的三个答案均正确。测试覆盖模型常驻且没有前缀命中的冷请求。尚未达到持续 200 tok/s。

对照时仅改变跨机传输方式，1,024 行批次下，同一道 16K 检索的引擎内部首 token 从 105.71 降到 94.95 秒，首个位置全词表分数逐字节一致。后续内核合并同一专家的两个 16 行组，稀疏索引改为每 8 个线程计算一个分数。八个代表层通过不规则分批、跨越 2,048 位置和回滚续写检查。

`497e8482` 使用同一套解码内核，热缓存 43 token 代码任务普通贪心 2.41 tok/s，DFlash2 5.27 tok/s，草稿接受 34/36，三次返回的代码一致。两次独立的 16K 网关冷请求分别为 198.68 和 190.06 tok/s。另一次并行编译时只有 178.84 tok/s，可用内存降至 7.44 GiB，主板一度达到 89.2°C。编译应与这套大模型分开运行。

`3951f8ae` 在 aarch64 的 RoCE 构建中使用 Arm SHA2 指令校验缓存，保持原有文件格式和校验内容。缓存仍绑定引擎二进制，更新版本后须重新计算前缀。四个分区分别用真实权重测试了重启恢复、续写和损坏缓存拒绝。此次未计时完整四机重启后的客户端请求。

### 2026-12-13 早期加速配方实测

四台 GB10，版本 `3bb2be77`，DFlash2 打开，通用温控 `dda71176`。服务就绪后单请求执行，切模用时 117.1 秒，另计。下表的冷速度按输入 token 数除以服务端首 token 时间计算，内存和磁盘命中数都为零。

| 冷请求 | 输入 token | 服务端首 token | 冷速度 | 客户端 |
|---|---:|---:|---:|---|
| Claude Code 默认工具集 | 13,861 | 121.75 s | 113.84 tok/s | 全程 124.48 s，正确返回 3 |
| 三处库存检索 | 16,384 | 123.05 s | 133.15 tok/s | 首字 123.08 s，133.12 tok/s，三个值全对 |

这是 Mac 上 Claude Code 2.1.283 直接发起的请求。空目录、20 个内建工具、无第三方 MCP，工具未实际执行。重复请求命中 13,860 个 token，服务端首 token 0.59 秒，客户端全程 3.28 秒。新进程换一个问题后，13,867 个输入中命中 11,952 个，重算 1,915 个。服务端首 token 36.69 秒，客户端全程 39.29 秒，正确返回 5。

两组冷请求在四机均恢复至满频上限后分别开始。最高主板采样为 87.8°C，最低可用内存 8.08 GiB。最低值离 8 GiB 余量要求很近，测试时没有其他 GPU 任务。Studio 的主板温度告警阈值为 85°C，测试中触发过告警。冷速度随长度、散热和起始温度变化，以上两次测量不能外推到短输入、连续高负载或百万 token。

同一条 43 token 的 Python 代码，热缓存普通贪心为 2.01 tok/s，DFlash2 为 4.41 tok/s，接受了 36 个草稿中的 34 个。输出与冷请求及普通贪心逐字一致。

前一版加速引擎在两轮持续负载下，同一检索题客户端速度为 98.24 和 97.26 tok/s，最高采样分别为 89.2°C 和 88.5°C。新版将相邻四个线程的权重读取合并。来自第 1 层的 84 个专家覆盖全部五种位宽，优化前后两次投影的输出逐字节相同。新旧整机测试时温度和频率也有变化，不能把全部增益归给一个内核。

数值和回答抽查有局限。对上一版加速引擎与 FP32 配方使用相同提问，4,397 token 检索都答对。两版都算出了嵌套函数的结果 64，也都违反了只回一个整数的格式要求。要求找第一个重复元素时，FP32 版生成了对数时间的二分查找，加速版生成的代码在命中后向左扫描。明确指定最坏 O(log n) 后，加速版使用了对数时间算法。有限样本无法证明两种计算方式在所有任务上质量相同。

### 2026-12-13 早期 FP32 长提示对照

同一套四机，逐条通过 Mirage 网关发送 Anthropic 流式请求。首字时间从客户端发送请求开始，到第一个非空文本增量为止。冷速度按未命中的输入 token 数除以服务端计算首 token 的时间。两版的模型权重、上下文容量和工具定义相同。下表为单次测量。

| 请求 | `1c48b855` 首字 | `0e6c89fc` 首字 | 冷速度 |
|---|---:|---:|---:|
| 20 个内建工具，13,857 token，冷缓存 | 925.07 s | 510.34 s | 14.98 → 27.15 tok/s |
| 同一个请求，命中 13,856 个 token | 0.57 s | 0.57 s | |
| 再问一句，重算 31 个 token | 3.32 s | 3.38 s | |
| Python 源码，1,358 token，冷缓存 | 87.28 s | 47.23 s | 15.56 → 28.76 tok/s |

工具请求来自 Claude Code 2.1.283 在空工作目录、默认内建工具、无第三方 MCP 配置下产生的消息。对照时保留工具和全部消息，设为贪心，最多输出 18 个 token。它将环境说明放在用户问题后面。修改问题后的请求有 13,847 个输入 token，命中 11,950 个，重算 1,897 个，首字 73.89 秒。旧版只在第 13,847 个位置保存系统边界，这次修改早于该位置。旧版换题耗时未单独测量。

后续版本 `4fc13277` 保持同一个 GPU 引擎，将最后一个 token 的计算和各分区保存检查点的操作重叠。四个推理进程重启后，Mac 上的 Claude Code 通过网关实际调用了两次，均返回正确的数字 3。以下数据没有把切模等待计入请求耗时。

| 场景 | 输入 | 命中 | 结果 |
|---|---:|---:|---|
| 进程重启后，客户端首次请求 | 13,857 | 11,950（磁盘） | 服务端首 token 72.37 s，客户端全程 74.95 s |
| 客户端再次发相同请求 | 13,857 | 13,856（内存） | 客户端全程 3.10 s |
| 同一工具请求追加一句 | 13,895 | 13,864 | 首字 2.88 s |
| Python 源码冷请求 | 1,358 | 0 | 首字 45.62 s，29.78 tok/s |
| Python 源码追加一句 | 1,395 | 1,365 | 首字 2.57 s |

版本 `6633b0bf` 将贪心解码和草稿验证的最大值选择移到最后一个分区，返回一个 token ID，采样和完整分数测试仍返回全词表。升级后首次由 Claude Code 直接发出 13,857 token 的请求，服务端首 token 507.74 秒（27.29 tok/s），客户端全程 510.28 秒。重复请求全程 3.10 秒，追加一句的网关首字 2.97 秒。再次重启推理进程后，客户端发出同一请求，命中 11,950 个磁盘 token，服务端首 token 72.23 秒，客户端全程 74.84 秒。在四机频率上限均为 2,418 MHz 时复测下文的 43 token Python 代码，热缓存普通贪心为 2.01 tok/s，DFlash2 为 4.40 tok/s，输出逐字一致，草稿接受数为 34/36。

重启后复用的是本次测试运行留下的同一组工具和系统提示。不同客户端版本、插件、MCP 和项目设置可能改变前缀。第一次使用自己的工具集仍可能要等几分钟。四机此次缓存合计约 1.57 GiB，每台约 382–409 MiB。长提示测试期间可用内存最低采样约 8.46 GiB。温控守护全程开启，持续运行时各机频率不同。第一台主板温度最高采样为 89.6°C，超过 89°C 目标后自动降频并回落。

当时使用的路径保留标量实现的 FP32 累加顺序。8 个真实层通过混合批量与逐行执行的逐字节对照。试验过的 W8A16 路径将输入取整到 BF16，在第 1 层 Q 投影的 196,608 个 BF16 输出中有 83,755 个与原路径不同，因此未启用。

以下命令在网关已有 Kimi 服务时复测源码、重复请求和续聊。环境变量 `KIMI_MODEL` 应与已激活的客户端别名一致，默认使用 `kimi-k3.1-pro`。加 `--request` 可以提供本地 Anthropic 请求 JSON，并通过 `--follow-up` 指定续聊内容。脚本不执行模型请求的工具，运行时请让网关保持空闲。

```bash
python3 experiments/kimi_k31/benchmark_prefill.py --url "$ANTHROPIC_BASE_URL" --key-file "$TENANT_KEY_FILE"
```

单独复测 16K 冷请求时，在前端机器的 `$ROOT` 下运行下列命令。脚本使用本地分词表生成恰好 16,384 个输入 token 的库存表，校验三处检索结果、实际输入数和缓存命中数。网关首字按第一个非空文本增量计时。重复同一请求会命中缓存，脚本将拒绝该次测量，可先发一条无关的短问题再测。

```bash
KIMI_MODEL=kimi-k3.1-pro-fast python3 experiments/kimi_k31/benchmark_prefill.py \
  --needle raw --url "$ANTHROPIC_BASE_URL" --key-file "$TENANT_KEY_FILE"
```

### 2026-12-13 首次四机验收

Studio 从 GLM FP8 切换到 Kimi 用时 115.4 秒。四个进程共加载 69 层 KDA 和 24 层 DSA。前端与视觉塔就绪后，四台的 `MemAvailable` 分别为 10.10、10.08、8.64、10.20 GiB。容量测试覆盖全额分配和最后一个缓存位置，尚未完整预填充一百万个真实 token。

通过 Mirage 网关发送同一个 55 token 提示，要求写一个迭代版 `fib(n)`。下表为单次串行测量，温度为 0。三次返回的 Python 代码完全相同且通过语法解析。输出计数包括 XTML 结构和结束标记。首字时间从请求发出算到首个非空文本增量，生成速率用后续 42 个 token 除以从首字到流结束的时间。

| 模式 | 命中 | 首字 | 全程 | 生成速率 |
|---|---:|---:|---:|---:|
| 冷请求，DFlash2 | 0 | 5.048 s | 14.814 s | 4.30 tok/s |
| 重放，普通贪心 | 54 | 0.519 s | 21.555 s | 2.00 tok/s |
| 重放，DFlash2 | 54 | 0.514 s | 10.347 s | 4.27 tok/s |

这段短代码的两次推测解码都接受了 36 个草稿中的 34 个。其他提示的接受率和速度会变。Claude Code 2.1.283 使用 `--bare`、空工具列表和一句系统提示。首轮验收连续两次回答相同问题，冷请求 474 个输入 token，客户端用时 37.5 秒。第二次命中 473 个输入 token，用时 2.9 秒。冷预填充仍是主要瓶颈，完整工具集或长项目上下文的等待会更长。

通过 Anthropic 接口发送两张相同尺寸、内容不同的 56×56 PNG，分别得到 `Red.` 和 `Blue.`。必选工具在关闭思考时以 XTML 工具标签作为生成前缀。流式与非流式请求都返回了带两个整数参数的 `add` 调用。回传工具结果后，模型引用了正确的结果，复用了 82 个输入 token。

### 2026-12-13 稳定性复测

四机运行同一个原生编译的 `k31_stage`。该版本切入用时 115.6 秒。第三台机器（rank 2）就绪后可用约 8.59 GiB。按每台的实际分片和附加模型计算，最低预计余量为 8.38 GiB，仍需要留意同机的其他负载。

- 对真实服务程序的第 0、1、3、24、54、92 层逐层比较新残差，四行批量与逐行调用输出逐字节一致。独立 NumPy 结果与 GPU 输出的最大相对 L2 误差约为 `1.11e-4`。DFlash2 通过位置 1,022 到 1,026 的环形缓存回滚和重放。
- 通过网关提交截断 JPEG 得到 HTTP 400，随后的红图和蓝图都得到正确的单词回答。单独停止视觉容器后，文本工具往返成功，下一次图片请求可重新启动视觉容器。
- 对同一组五个视觉输入比较编码向量，使用共享内存分块后与旧版逐字节相同。单个 1080p 网格（10,764 个图块）编码从 11.46 秒降至 8.65 秒，不含语言模型处理 2,691 个视觉向量的耗时。
- 将流水线一次提交的预填充上限从 48 增至 128，并让草稿模型按四行投影 KV。Claude Code 2.1.283 精简模式同一条 474 token 请求，本轮冷请求用时 33.71 秒，第二次命中 473 个输入 token，用时 2.90 秒。两轮各测一次，未测完整工具集的长会话或持续并发负载。
- 网关按上游套接字连续静默 1,800 秒超时。下游保活不会延长上游超时。原生 Messages 流在排队和预填充时共享一次消息开始事件，每 60 秒在安全边界发送一次进度。进度不计为生成，也不提前计算首字延迟。非流式客户端要等整个响应结束才能收到结果。
- `miraged` 和 Kimi 需要同时带上 `reasoning_guard.py`，先更新 Hub 再更新前端。Kimi 在 XTML 解析后按思考块检测重复，命中时丢弃未完成回复，返回 `reasoning_loop`。同一 Claude Code 会话在 15 秒内原样切换 SSE 或 JSON 重试会在网关被拒绝。可从最近一次已确认的结论和当前目标另起会话，保留原会话供查阅。长历史跨模型复用时，默认仍按请求保留思考。

### 构建和下载

在四台基于 GB10 的机器上准备相同的仓库路径、CUDA 13、C++20、Python 3.12 和 curl。前端另需 Pillow。以下示例在每台机器的仓库根目录下执行，`RANK` 按 Studio 集群清单取 0、1、2、3。下载总量约 383 GiB。生产部署建议把运行目录放在模型盘，避免把权重放进源代码目录。

```bash
export ROOT=/data/models/k31-runtime
mkdir -p "$ROOT"
rsync -aR --exclude 'k31_*' --exclude '__pycache__' --exclude '*.o' \
  runtime/./experiments/kimi_k31 runtime/./experiments/ergo/ergo_safetensors.hpp \
  runtime/./experiments/deepseek_v41/tp4/miraged/{anthropic_compat,reasoning_guard}.py \
  runtime/./modules/tp2_serving/rdma_gather_plan.hpp runtime/./backends/glm53_flash "$ROOT/"
cd "$ROOT"
# 在 rank 0 编译后分发同一份引擎。四台的目录须提前建好。
if [ "$RANK" = 0 ]; then
    make -C experiments/kimi_k31 -B k31_stage k31_stage_tensor k31_vision
    for host in node-1 node-2 node-3; do
        scp experiments/kimi_k31/k31_stage experiments/kimi_k31/k31_stage_tensor "$host:$ROOT/experiments/kimi_k31/"
    done
fi
python3 experiments/kimi_k31/fetch.py "$RANK" raw
python3 experiments/kimi_k31/deploy.py check --root "$ROOT" --rank "$RANK"
```

选用 RoCE 时，编译机还需 `libibverbs` 开发包，运行镜像需提供 `libibverbs.so.1` 和 mlx5 驱动。四台机器使用本仓库支持的四机直连环，每条物理链路的各接口使用独立 /24 子网。在上面的 `make` 和 `scp` 列表里分别加入 `k31_stage_roce` 和 `experiments/kimi_k31/k31_stage_roce`，将同一个可执行文件分发给其余三台。

注册前会核对四机的引擎 SHA-256。各节点独立编译的可执行文件摘要可能不同。下载脚本按固定版本和仓库中固定的 106 项规范化文件清单摘要取数据，支持分段续传。首次校验 LFS 文件的 SHA-256 和小文件的 Git blob ID。复查时仅对长度、修改时间或校验记录有变化的文件重新计算摘要。想运行单层抽样程序时另需仓库里的 `experiments/ergo/scripts`。

### 接入 Mirage Studio

前端主机和 Hub 需要能通过已验证主机密钥的 SSH 访问其他节点。可选的 `$ROOT/stage_hosts` 使用 OpenSSH known_hosts 格式。以下操作一次性创建四个独立容器和前端服务。容器使用本地已有的 Ubuntu 24.04 ARM64 运行环境，只需系统动态库、Shell 和 NVIDIA 容器支持。挂载本机的 CUDA 库、只读数据和刚编译的程序。二进制激活通过无日志的私有管道传递。

下文示例安装默认配方。要安装加速版，给 `deploy.py` 的 `check`、`worker`、`unit` 和 `register` 子命令分别加上 `--tensor`。启用 RoCE 时，这四处都使用 `--tensor --roce`，仍使用相同的加速配方和客户端别名。容器保持只读和 `--network none`，额外挂载本机的 `/dev/infiniband/uverbs*` 设备并允许锁定传输缓冲区。切换传输方式需要在配方停用时更新四个工作容器和 rank 0 的服务单元，随后重新注册。已有部署需先保留原容器和单元文件，`worker` 和 `unit` 均按新建方式运行。回退时恢复同一版本的程序、容器及单元，再用原参数注册。安装两套时共用原有的 `raw` 目录。

每台执行一次，`IMAGE` 设为该节点已有的运行镜像。

```bash
cd "$ROOT"
python3 experiments/kimi_k31/deploy.py worker --root "$ROOT" --rank "$RANK" --image "$IMAGE"
```

仅在 rank 0 上安装服务。使用和当前 Mirage 上游一致的监听地址与 API 密钥文件。下例中的主机顺序和地址请替换成集群清单中的值。

```bash
python3 experiments/kimi_k31/deploy.py unit --root "$ROOT" \
  --hosts node-0 node-1 node-2 node-3 --listen 10.0.0.1:18971 --key-file "$KEY_FILE"
```

只在 Hub 注册。Hub 和前端需使用同版 Mirage。注册命令通过 `POST /api/recipes/register-bundle` 在一个事务里登记权重、草稿模型、配方和别名，并保留当前运行的模型。准入按各节点分别计算，`mem_floor_gib` 和 `mem_crit_gib` 都为 8。

```bash
python3 experiments/kimi_k31/deploy.py register --root "$ROOT" \
  --hosts node-0 node-1 node-2 node-3 --control http://10.0.0.2:18980
```

在 Studio 的模型列表中激活 `kimi-k31-jangt` 或 `kimi-k31-jangt-tensor`。等待四个容器都运行且健康检查通过。需要回退时在同一列表激活之前的配方，例如 `glm53-fp8`。请通过 Studio 切模，避免手动并行启动两套常驻权重。

### 可选的 TP4 + EP4 部署

先按上文准备好四台机器上对应的原始 `raw` 分区。TP4 额外占用每台约 94 GiB 磁盘。保留来源、顺序和全部专家，不重新量化。请在没有模型常驻的维护窗口编译和分片。除常规构建文件外，还需要把 `runtime/./modules/tp2_serving/rdma_gather.cu` 和该目录的 `rdma_*.hpp` 一起同步到每台机器的 `$ROOT/modules/tp2_serving/`。需要支持两条 RoCE 通道及 Arm SHA2 的 GB10 和有 mlx5 驱动的容器镜像。

在第 0 号分区执行以下命令。四台使用相同的绝对路径，主机名顺序与 PP4 配方一致。

```bash
cd "$ROOT"
make -C experiments/kimi_k31 k31_tp k31_vision
for host in node-1 node-2 node-3; do
    scp experiments/kimi_k31/k31_tp "$host:$ROOT/experiments/kimi_k31/"
done
```

在可通过 SSH 访问其他节点的 Hub 上生成四套分片。构建会检查固定版本及原始文件的校验记录，按层传输，在接收端重新读取并比对 SHA-256。重复执行会跳过校验记录与本地文件相符的分片。已存在但记录异常的文件会报错，避免覆盖。使用 `check --full` 可主动重算本节点全部分片的摘要。

```bash
python3 "$ROOT/experiments/kimi_k31/tp_pack.py" build --root "$ROOT" --hosts node-0 node-1 node-2 node-3
```

再按上文的顺序创建容器、服务和配方，使用独立的 `--tp4` 参数。每个工作容器只读挂载本机分片，使用独立的缓存目录。首次切换前先停止手工运行的测试进程，避免它和 Studio 同时占用 GPU。

```bash
# 每台节点
python3 "$ROOT/experiments/kimi_k31/deploy.py" worker --tp4 --root "$ROOT" --rank "$RANK" --image "$IMAGE"
# 第 0 号分区
python3 "$ROOT/experiments/kimi_k31/deploy.py" unit --tp4 --root "$ROOT" \
  --hosts node-0 node-1 node-2 node-3 --listen 10.0.0.1:18971 --key-file "$KEY_FILE"
# Hub
python3 "$ROOT/experiments/kimi_k31/deploy.py" register --tp4 --root "$ROOT" \
  --hosts node-0 node-1 node-2 node-3 --control http://10.0.0.2:18980
```

### 客户端与验收

```bash
export ANTHROPIC_BASE_URL=http://10.0.0.2:18970
export ANTHROPIC_MODEL=kimi-k3.1-pro  # PP4 加速版填 kimi-k3.1-pro-fast，TP4 填 kimi-k3.1-pro-tp4
export KIMI_MODEL="$ANTHROPIC_MODEL"
export ANTHROPIC_API_KEY="$(cat "$TENANT_KEY_FILE")"
claude --model "$ANTHROPIC_MODEL"
python3 experiments/kimi_k31/smoke.py --url "$ANTHROPIC_BASE_URL" --key-file "$TENANT_KEY_FILE"
```

- `/v1/messages` 与 `/v1/messages/count_tokens` 共用真实分词和图片布局。支持流式文本、思考、工具调用和工具结果。Claude Code 可以传入 base64 静态图片。
- `/v1/chat/completions` 支持函数工具和 `data:image/…;base64,…` 类型的 `image_url`。默认贪心，设置 `temperature` 可采样。通过 `chat_template_kwargs.enable_thinking` 开启思考。使用 `speculative: false` 可对照普通贪心生成。
- 视觉塔每 2×2 个 14 像素图块合并为一个视觉向量。历史图片通过完整内容摘要和行号参与前缀比较，换图后不能复用旧图的状态。单张内联静态图片最多 16,777,216 个原始像素和 20,480 个填充后图块，每次请求准备的 RGB 总量最多 128 MiB。超过限制返回 HTTP 400。视觉进程在首次需要时由隔离容器启动。
- `smoke.py` 通过 `/metrics` 检查草稿计数确实增加，使用固定测试请求比较普通与推测解码、核对缓存命中和 SSE，再分别检查两种颜色及一轮加法工具调用。不会调用外部工具。

### 定向测试

```bash
# rank 0
python3 experiments/kimi_k31/frontend_test.py --raw raw
make -C experiments/kimi_k31 k31_attention
experiments/kimi_k31/k31_attention raw 3 /tmp/k31-tail.f32 1048576 --tail
python3 experiments/kimi_k31/stage_test.py 1
python3 experiments/kimi_k31/prefix_test.py 1
# 默认 FP32 引擎的批量与逐行一致性
python3 experiments/kimi_k31/cold_test.py 3 4
python3 experiments/kimi_k31/verify_stage.py 0 1 3
python3 experiments/kimi_k31/verify_vision.py raw /tmp/k31-vision.f32 --generate

# rank 1 和 rank 2 分别选择第 24 层和第 54 层
# rank 3
python3 experiments/kimi_k31/verify_stage.py 92
python3 experiments/kimi_k31/verify_draft.py
```

数值对照程序使用 NumPy。`--tail` 用固定非零数据初始化历史 KV，执行末尾两个位置、全索引选择和越界拒绝，只测容量边界。

## 单层 MoE 对照

从本目录执行。基础测试只依赖 C++20。下载脚本使用 Python 3、支持 `%header{content-range}` 的 curl 和公网模型文件。数值对照另需 NumPy。

```bash
make test all
python3 sample.py --out /tmp/k31-weights --split
python3 verify.py /tmp/k31-weights/sample.safetensors 1
```

`sample.py` 读取第 2 个分片内的第 1 层（从 0 开始计数）。它只取固定输入会命中的 16 个专家、5 个位宽样本及相应的路由、投影和共享分支。208 个张量约 250 MiB，输出按固定 SHA-256 校验。可用 `--local /path/to/model-00002-of-00096.safetensors` 替代 HTTP，也可用 `--endpoint` 选择已有的模型镜像。权重保留原编码。

默认测试向量为 `x[i] = ((73*i+19) % 256 - 128) / 128`。早期单层探针只支持共享投影全部为 Q6 的层，混合 BF16 的层使用上文的 `verify_stage.py`。在包含该层所有专家的原始分片上，可用 `verify.py SHARD LAYER --input x.f32` 检查其他输入。输入文件须含 7,168 个小端 FP32 值。紧凑样本只包含指定专家，选择未收录的专家会报错。

### 单台 GB10

```bash
make cuda
./k31_probe_cuda /tmp/k31-weights/sample.safetensors 1
```

CPU 和 CUDA 各自计算 896 路打分，校正偏置只用于排序，混合系数由原始 sigmoid 分数在选中的 16 路内归一化。程序核对专家顺序和系数后，再用选中的压缩权重进行投影。五档专家位宽为 0.75、1、1.25、1.5、2 bpw。共享分支用分组 Q6，路由分支的输入与输出映射用逐行 Q8。计算使用 FP32 激活，CPU 的点积用双精度累加。该路径用于数值检查，包含 CPU 对照和数据装载时间。

### 四机 EP4

每个逻辑 rank 负责连续的 224 个专家 ID。每台只需对应的 `rankN.safetensors`，其中含该 rank 命中的专家。rank 0 另有共享分支。以下示例要求四台已配好双轨 RoCE 直连环、CUDA 13、libibverbs 开发包和 SSH，已有同一版本仓库。请替换 SSH 目标与仓库绝对路径，选择独立的实验目录。

```bash
hosts=(node-0 node-1 node-2 node-3)
work=/tmp/k31-probe
repo=/path/to/mirage
for r in 0 1 2 3; do
    h=${hosts[$r]}
    ssh "$h" "mkdir -p $work/kimi_k31 && cd $repo/runtime/experiments/kimi_k31 && make ring && cp k31_probe_ring $work/kimi_k31/"
    scp "/tmp/k31-weights/rank$r.safetensors" "$h:$work/"
done
python3 ring.py "${hosts[@]}" --directory "$work" --out /tmp/k31-result
python3 verify.py /tmp/k31-weights/sample.safetensors 1 --ring /tmp/k31-result
```

启动器用 SSH 传递连接信息、同步队列对和取回测试结果。每个 rank 在 GPU 上形成 3,584 维部分和，由 Mirage 的 [RdmaGather](../../modules/tp2_serving/rdma_gather.hpp) 在真实环路上传输每台 14 KiB。GPU 按 rank 顺序累加，rank 0 只做一次 RMSNorm、上投影和共享分支相加。其余三台的归并向量必须逐位一致。

另可用 `./k31_probe_cuda --ep-rank N rankN.safetensors 1 rankN.f32` 单独计算各 rank 的部分和，将四个结果放入同一目录，给 `verify.py` 添加 `--partials 目录`。同时指定 `--ring` 时还会逐位比对离线相加与 RDMA 归并。

### 2026-12-13 单层结果

四台 GB10，单个固定输入，真实第 1 层权重。相对误差按向量差的 L2 范数除以参考向量的 L2 范数计算，验收上限为 `2e-5`。

| 对照 | 相对误差 |
|---|---:|
| C++ 单层输出与 NumPy | 8.16e-8 |
| 单卡 CUDA 与本机 C++ | 3.90e-7 |
| 四机 RDMA 归并向量与 NumPy | 3.62e-7 |
| 四机最终输出与 NumPy | 3.94e-7 |

两次独立启动得到的归并向量和最终输出逐位一致。对照基准是独立实现的同一量化格式。该对照没有使用 Moonshot 的未量化原始权重。
