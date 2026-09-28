# Exact Expert Virtual Memory 与 CUDA Build：一手源码 Prior Art 核查

> 核查日期：2026-09-02  
> 范围：Swap-MoE、MoE-Infinity、moe-stream，以及 2025–2026 年最接近的
> SpecPrefetch、DuoServe-MoE、OD-MoE。本文是工程 prior-art review，不是专利
> 新颖性检索或法律意见。

## 结论先行

Mirage 的新方向是对的，但需要把“已有机制”和“真正差异”说得更精确。

1. **Exact Expert Virtual Memory 的基本思想不是空白。** 真实 Target Router
   决定 Expert，miss 后再从慢层级装入，命中则直接执行，这条 correctness path
   已分别出现在 Swap-MoE、MoE-Infinity、moe-stream、DuoServe-MoE 和 OD-MoE
   中。Swap-MoE 甚至就是现成的 OS-page-fault 版 Exact EVM。
2. **“预测只影响预取、Target Router 仍决定实际执行”也不是 Mirage 独有。**
   SpecPrefetch 对这个契约给出了几乎完全相同的正式定义；DuoServe-MoE 和
   OD-MoE 也会在预测错误时重新加载真实 Router 选中的 Expert。因此 Mirage
   的 Predictive Mode 应定位为可替换 prefetch policy，而不是研究新颖性的核心。
3. **Prefill / Decode 分治不是新点。** DuoServe-MoE 在 Prefill 使用通信/计算
   双 CUDA stream，在 Decode 使用预测预取；OD-MoE 在 Prefill 关闭预测并做
   Expert 并行与 mini-batch。Mirage 应吸收这一设计，而不能把“Prefill 要单独
   调度”作为独占贡献。
4. **Distributed on-demand loading 也已有论文级先例。** OD-MoE 用 main、shadow
   和多组 worker，在不同节点间流水化未来层 Expert load 和当前层 Expert
   compute，并传递 activation。故“两机 + activation 移动 + 动态 Expert”本身
   不能支撑新颖性声明。
5. **宽泛的“CUDA Build”同样不独有。** MoE-Infinity 已有 4 KiB 对齐的离线
   tensor store、物理 offset index、C++/CUDA Dispatcher、预编译 Triton artifact、
   FP4/FP8 CUDA 路径；GGUF 本身也是离线量化/布局格式。只说“提前转换 checkpoint
   并编译 CUDA kernel”只是一种实现选择。
6. **Mirage 仍有清晰且有价值的差异空间，但应定义为一个更强的组合：**

   ```text
   bounded-host NVMe source of truth
       + Target-exact fault fallback
       + GB10/SM121 kernel-native Expert Block layout
       + per-node owner-specific packs
       + fixed Expert Arena / device-visible Page Table ABI
       + resident-core image + kernel/graph metadata + integrity binding
       + two-node DGX Spark transport and ownership
   ```

   在本次核查的项目中，没有一个公开实现同时具备上述完整组合。但这只能说明
   **差异化明确、值得实现**，不能在更广泛论文/专利检索前声称“全球首次”。

因此，对“CUDA Build 是不是我们特有的”的准确回答是：

> **部分重叠，不是单独的新概念。** 如果 CUDA Build 只表示“重排权重、生成索引、
> 预编译 kernel”，答案是否定的；如果它特指“为 SM121、双机 Ownership、固定
> Arena/Page-Table ABI 生成一个无需运行时解析/重排/反量化重建的不可变 execution
> package”，则它是本次核查中尚未出现的实质性工程差异，也是 Mirage 最值得深挖
> 的主轴。

## 核查口径与版本

本文把论文设计、README 声称和当前源码行为分开处理。源码结论固定在以下
snapshot，避免快速演进项目之后改代码导致引用漂移。

| 项目 | 核查版本 | 证据成熟度 | 许可证 / 活跃度 |
|---|---|---|---|
| Swap-MoE | [`50459bb`](https://github.com/ek15072809/Swap-MoE/tree/50459bb422a01c0ba2e1da08b4d932f652f3e413) | 可应用到固定 llama.cpp commit 的单一 patch；仓库技术报告，不是同行评审论文 | [MIT](https://github.com/ek15072809/Swap-MoE/blob/50459bb422a01c0ba2e1da08b4d932f652f3e413/LICENSE)；tip 为 [2026-08-29](https://github.com/ek15072809/Swap-MoE/commit/50459bb422a01c0ba2e1da08b4d932f652f3e413)，新且实验性强 |
| MoE-Infinity | [`b766f8f`](https://github.com/EfficientMoE/MoE-Infinity/tree/b766f8f1f6379fac6cd23594713ba6f4c7650ad9) | [论文 v3](https://arxiv.org/html/2401.14361) + 大量公开 C++/CUDA/Python 源码；论文系统与当前 main 并非完全相同 | [Apache-2.0](https://github.com/EfficientMoE/MoE-Infinity/blob/b766f8f1f6379fac6cd23594713ba6f4c7650ad9/LICENSE)；tip 为 [2026-08-17](https://github.com/EfficientMoE/MoE-Infinity/commit/b766f8f1f6379fac6cd23594713ba6f4c7650ad9)，仍快速演进；README 说明 PyPI 仍是 placeholder（[安装说明](https://github.com/EfficientMoE/MoE-Infinity/blob/b766f8f1f6379fac6cd23594713ba6f4c7650ad9/README.md#L104-L114)） |
| moe-stream | [`b3024b3`](https://github.com/GOBA-AI-Labs/moe-stream/tree/b3024b332505fa75c29010e0a10ae762a932c860) | 可读 Rust/Metal/Candle 实现；较小、以 Apple Silicon 为主的实验项目 | [MIT/Apache-2.0 双许可证](https://github.com/GOBA-AI-Labs/moe-stream/tree/b3024b332505fa75c29010e0a10ae762a932c860)；tip 为 [2026-02-23](https://github.com/GOBA-AI-Labs/moe-stream/commit/b3024b332505fa75c29010e0a10ae762a932c860) |
| SpecPrefetch | [`54c3295`](https://github.com/wei390/SpecPrefetch/tree/54c3295b832de9bc4b4f5e12584e15385fd41f96) | [论文 v2](https://arxiv.org/html/2607.24787) + Predictor 训练/评估代码；公开仓库不含论文中的移动端 offload data plane | snapshot 中没有 LICENSE 文件，不能据此复用代码；tip 为 [2026-08-25](https://github.com/wei390/SpecPrefetch/commit/54c3295b832de9bc4b4f5e12584e15385fd41f96) |
| DuoServe-MoE | [arXiv:2509.07379v2](https://arxiv.org/html/2509.07379) | 论文级证据；论文没有给出公开源码链接，本次未找到作者官方仓库 | 只能引用论文思想，不能直接复用实现 |
| OD-MoE | [arXiv:2512.03927v1](https://arxiv.org/html/2512.03927) | 论文级证据；文中所谓开源地址仍是 `Anonymous/DoubleBlind`，承诺发表后公开（[原文](https://arxiv.org/html/2512.03927#S1)） | 当前无法审计或复用实现 |

命名还需要避免一个歧义：本文的 **Swap-MoE** 指 2026 年的 llama.cpp SSD
patch；它不是 ACL 2024 的 **SwapMoE**。后者通过 Virtual Expert 映射在内存预算
下牺牲少量质量，不是本文讨论的精确 SSD page-fault runtime（[ACL Anthology
原文](https://aclanthology.org/2024.acl-long.363/)）。

## Mirage 的比较对象

本文按 Mirage 当前拟定的强版本比较，而不是只比较一个抽象口号：

```text
Offline Builder
  Target checkpoint
    ├── resident.core                # embed / attention / norm / router / shared
    ├── owner-0.experts              # kernel-native packed blocks
    ├── owner-1.experts
    ├── expert.map                   # key → owner/file/offset/length/layout
    ├── arena.abi                    # slot shape/alignment/generation
    ├── kernels.sm121{,a}            # exact target architecture
    ├── graph.meta
    └── checksums + model/config/tokenizer hash

Online Exact Runtime
  real Target Router
    → device-visible Expert Page Table
    → acquire(keys)
      → HIT, or bounded Expert Fault from NVMe
    → stable Arena slot
    → CUDA Expert kernel
    → release(lease)

Optional policy
  predictor → prefetch hint only
  prediction miss → exact acquire/fault; output is unchanged

Dual-node
  owner-specific block store + activation/result transport
```

这里的核心约束是：Host RAM 也必须有上限，NVMe 是权威慢层级；不能在运行一段
时间后悄悄把所有 Expert 镜像到 Host RAM。

## 能力对照

| 能力 | Swap-MoE | MoE-Infinity | moe-stream | SpecPrefetch | DuoServe-MoE | OD-MoE | Mirage 目标 |
|---|---|---|---|---|---|---|---|
| 真实 Target Router 最终裁决 | 是 | 是 | 是 | 是 | 是，错预测重载 | 是，错预测重载 | 是 |
| Predictor 只作为预取提示 | 可选上一 token 启发式 | 论文/部分 runtime 支持 | 计划项 | **核心贡献** | Decode 支持 | SEP 支持 | 可插拔策略 |
| 模型大于 Host RAM 仍有显式边界 | 依赖 OS reclaim，非确定 | **否：论文要求完整模型进 DRAM；main 也预装全部 sparse 到 Host** | mmap 可超过 RAM | 移动端论文实验是 NVMe，但公开 repo 无 data plane | 否，CPU Expert cache | 否，worker 各有 192 GB DRAM | **是，硬预算** |
| 自管 I/O / completion | 否，OS page fault | O_DIRECT/pread + thread pool + CUDA event | 主要 mmap/madvise | 论文中异步 transfer，代码未公开 | pinned Host + CUDA streams | CPU→GPU + 网络流水 | 显式 BlockStore/Fault state machine |
| 显式有界 GPU Expert cache/arena | 否，OS page cache | 有 GPU cache；按 Expert 动态分配 | SSD mode 主要用 OS cache | 依赖底层 runtime | Top-k 大小 GPU cache | cacheless，立即回收 | 固定 Arena + lease |
| Prefill / Decode 不同策略 | 否 | 有部分不同路径，但不是核心契约 | 没有成熟的双策略 | 主要研究 Decode | **是** | **是** | **是** |
| 独立机器 distributed on-demand | 否 | 否，只有单机多 GPU | 否 | 否 | 否 | **是，10-node 论文系统** | 是，2×DGX Spark |
| 物理离线权重 pack/index | 沿用 GGUF，无新增 build | 有通用 aligned tensor store/index | 沿用 GGUF；启动时 Metal packing | 无 | 未报告 | 未报告 | owner-specific Expert Blocks |
| Kernel-native、硬件绑定的完整 execution package | 否 | **部分**：kernel artifact 与 tensor store 分离，live path 仍运行时重建 | 否 | 否 | 否 | 否 | **目标差异** |
| DGX Spark / GB10 UMA 与 SM121 专门设计 | 否 | 否；当前 build 主要是 dGPU/SM120 假设 | 否 | 否 | 否 | 否 | **是** |

## Swap-MoE：最纯粹的 A0 Baseline

### 它确实实现了 Exact EVM 的核心语义

Swap-MoE 识别标准 GGUF 名称中的 routed Expert `.weight`，排除 shared Expert；
Router 和 shared 部分仍走正常加载路径（[tensor 分类源码](https://github.com/ek15072809/Swap-MoE/blob/50459bb422a01c0ba2e1da08b4d932f652f3e413/llama.cpp-expert-streaming.patch#L374-L421)）。
Loader 仍给 Expert tensor 设置 mmap buffer 指针，但跳过读取和 tensor 校验，保留
文件页未驻留状态（[loader patch](https://github.com/ek15072809/Swap-MoE/blob/50459bb422a01c0ba2e1da08b4d932f652f3e413/llama.cpp-expert-streaming.patch#L1620-L1692)）。

它没有自己的 fault handler。llama.cpp 现有 MoE 图在真实 Router 的 Top-K 结果下
访问对应 Expert slice，CPU 触碰 mmap 页面时由 OS page fault 拉入。因此语义是：

```text
Target Router → selected GGUF slice → OS page fault → page cache → CPU Expert GEMM
```

这足以证明“预测为零时仍然正确、miss 只会变慢”的基础结构可行。

### Resident、I/O 和 cache 都是 OS 语义，不是 Runtime ABI

所谓 Resident Core 只是“没有被 Expert 名称规则命中的普通 GGUF tensors”，没有
单独的 resident image。Streaming 还会强制 mmap 并关闭 mlock（[配置 patch](https://github.com/ek15072809/Swap-MoE/blob/50459bb422a01c0ba2e1da08b4d932f652f3e413/llama.cpp-expert-streaming.patch#L55-L81)），
所以 Router/dense 是正常热页，不是 Mirage 意义上的硬驻留保证。

默认 cache 完全交给 OS。上一轮 Expert ID 被后台线程用于下一轮预取，操作只是
`posix_madvise(WILLNEED)` / Windows `PrefetchVirtualMemory`（[prefetch worker](https://github.com/ek15072809/Swap-MoE/blob/50459bb422a01c0ba2e1da08b4d932f652f3e413/llama.cpp-expert-streaming.patch#L822-L1010)）。
`--expert-keep-recent` 维护每层最近 ID；`--expert-cache-size` 则不是严格 LRU，
也不测真实 RSS，而是从“全部 Expert bytes”开始估算，并按高层到低层发 eviction
hint（[实现](https://github.com/ek15072809/Swap-MoE/blob/50459bb422a01c0ba2e1da08b4d932f652f3e413/llama.cpp-expert-streaming.patch#L639-L661)）。

这里还有一个会直接影响 DGX Spark/Linux 的缺陷：patch 调用
`posix_madvise(..., POSIX_MADV_DONTNEED)`（[源码](https://github.com/ek15072809/Swap-MoE/blob/50459bb422a01c0ba2e1da08b4d932f652f3e413/llama.cpp-expert-streaming.patch#L569-L583)），
而 Linux man-pages 明确说明 glibc 从 2.6 起把这个 advice 实现为 no-op
（[`posix_madvise(3)` VERSIONS](https://man7.org/linux/man-pages/man3/posix_madvise.3.html#VERSIONS)）。
因此 Linux 上 lazy fault 仍成立，但主动回收、`cache-size` 和 keep-recent 不能提供
文档暗示的硬边界，只能等待内核自行 reclaim。这正是 Mirage 需要显式 Arena 与
eviction state machine 的有力理由。

### 它没有 CUDA Build

Swap-MoE 直接使用 GGUF 中已有的 `file_idx + offset`，根据 tensor shape 推导每个
Expert slice，并在每次启动时重建内存索引（[region 构建](https://github.com/ek15072809/Swap-MoE/blob/50459bb422a01c0ba2e1da08b4d932f652f3e413/llama.cpp-expert-streaming.patch#L453-L538)）。
它没有额外的：

- owner-specific repack；
- CUDA operand interleave/transpose/padding；
- 持久化 Expert Block index 与 checksum；
- device-visible page table 或固定 Arena slot；
- CUDA completion event 和 deadline queue；
- NCCL/RDMA/多机 transport。

Patch 没有新增 `.cu` kernel；Fixation 只是一个 CPU `GGML_OP_MAP_CUSTOM1`，覆盖
Top-K ID 而不是执行 Expert（[graph node](https://github.com/ek15072809/Swap-MoE/blob/50459bb422a01c0ba2e1da08b4d932f652f3e413/llama.cpp-expert-streaming.patch#L1500-L1544)）。
公开 benchmark 也是 CPU-only，且真实覆盖的是 Q4_K_M、Q2_K、IQ1_M，不是
BF16/FP8/NVFP4 CUDA Target（[benchmark 与限制](https://github.com/ek15072809/Swap-MoE/blob/50459bb422a01c0ba2e1da08b4d932f652f3e413/README.md#L426-L496)）。

**判断：** Swap-MoE 与 Mirage 的 correctness abstraction 高度重合，但数据面几乎
完全不同。把它命名为 `Baseline A0 — OS-paged Exact EVM` 最准确。

## MoE-Infinity：最接近的 CUDA Baseline，但不是 bounded-NVMe Runtime

### 论文首先是 Host→GPU Expert cache

论文描述的是：完整模型驻留 Host DRAM，dense/attention/KV 常驻 GPU，真实 Router
后查 Expert buffer，miss 时按需 H2D（[论文 §2](https://arxiv.org/html/2401.14361#S2)）。
其评估还明确为不同模型配备足以容纳完整模型的 Host memory，最大 Arctic 使用
1 TB DRAM（[论文实验设置](https://arxiv.org/html/2401.14361#S5.SS1)）。所以论文
本身没有证明“模型连 Host RAM 也放不下时，NVMe 仍是稳态权威层级”。

论文的 EAM/EAMC 会按 request 匹配历史稀疏激活，用于预取和 cache priority
（[§4.5–4.7](https://arxiv.org/html/2401.14361#S4.SS5)）。这与 Mirage 的预测模块
有重叠，但论文也强调 demand fetch 是 correctness fallback。

### 当前 main 的真实路径需要再区分 generic 与 DeepSeek-V4 专用实现

Generic wrapper 会用真实 gate 得到 mask，再从实际 mask 求本层 Expert union 并
enqueue（[DeepSeek wrapper](https://github.com/EfficientMoE/MoE-Infinity/blob/b766f8f1f6379fac6cd23594713ba6f4c7650ad9/moe_infinity/models/deepseek.py#L70-L140)、
[dispatch](https://github.com/EfficientMoE/MoE-Infinity/blob/b766f8f1f6379fac6cd23594713ba6f4c7650ad9/moe_infinity/distributed/expert_executor.py#L187-L243)）。
C++ Dispatcher 对 GPU hit 直接执行，对 miss 走 fetch queue、evict、copy stream 和
CUDA event（[hit/miss](https://github.com/EfficientMoE/MoE-Infinity/blob/b766f8f1f6379fac6cd23594713ba6f4c7650ad9/core/parallel/expert_dispatcher.cpp#L190-L249)、
[fetch/execute](https://github.com/EfficientMoE/MoE-Infinity/blob/b766f8f1f6379fac6cd23594713ba6f4c7650ad9/core/parallel/expert_dispatcher.cpp#L434-L643)）。

但在当前 snapshot 的 topology 初始化中，代码给**每个 sparse node**分配 Host
buffer，并按 partition 顺序把所有 routed Expert 从 offload store 读入 pinned
Host memory（[源码 L629–731](https://github.com/EfficientMoE/MoE-Infinity/blob/b766f8f1f6379fac6cd23594713ba6f4c7650ad9/core/model/model_topology.cpp#L629-L731)）。
因此常态 miss 是 Host→GPU，不是 bounded RAM 下的 NVMe Expert Fault。

DeepSeek-V4 专用路径更接近 Mirage：它保留官方 MLA、attention、gate 和 shared
Expert，只替换 routed Expert forward（[设计说明](https://github.com/EfficientMoE/MoE-Infinity/blob/b766f8f1f6379fac6cd23594713ba6f4c7650ad9/moe_infinity/models/deepseek_v4/README.md#L15-L35)）。
真实 gate 先产生 indices，再 prefetch/get 对应 Expert（[adapter L209–247](https://github.com/EfficientMoE/MoE-Infinity/blob/b766f8f1f6379fac6cd23594713ba6f4c7650ad9/moe_infinity/models/deepseek_v4/official_offload_adapter.py#L209-L247)）。
然而它的 `_host` dict 在首次访问时从 safetensors 读 Expert 后永久保留，只有 GPU
侧 `OrderedDict` 有界（[Host/GPU store L20–138](https://github.com/EfficientMoE/MoE-Infinity/blob/b766f8f1f6379fac6cd23594713ba6f4c7650ad9/moe_infinity/models/deepseek_v4/official_offload_adapter.py#L20-L138)）。
访问集合扩张后，Host footprint 也会持续扩张。这仍不是 Mirage 所要求的 bounded
Host page cache。

### 它已经有离线 store、物理 index 和 CUDA data plane

第一次加载 checkpoint 时，MoE-Infinity 把 tensor 原始 payload 按 4 KiB 对齐写入
最多 10 GiB 的 `archer_param_N` partition；index 保存
`file_id/offset/size/shape/dtype`（[StoreTensor](https://github.com/EfficientMoE/MoE-Infinity/blob/b766f8f1f6379fac6cd23594713ba6f4c7650ad9/core/aio/archer_tensor_handle.cpp#L57-L100)、
[index schema](https://github.com/EfficientMoE/MoE-Infinity/blob/b766f8f1f6379fac6cd23594713ba6f4c7650ad9/core/aio/archer_tensor_index.h#L17-L47)）。
读取使用 `O_DIRECT + pread`，经过 4 KiB 对齐 pinned bounce buffer，再进入 Host
buffer（[open flags](https://github.com/EfficientMoE/MoE-Infinity/blob/b766f8f1f6379fac6cd23594713ba6f4c7650ad9/core/aio/archer_aio_utils.cpp#L16-L25)、
[read path](https://github.com/EfficientMoE/MoE-Infinity/blob/b766f8f1f6379fac6cd23594713ba6f4c7650ad9/core/aio/archer_prio_aio_handle.cpp#L63-L129)）。
Disk→Host 与 Host→GPU 可以按 tensor 流水并通过 `cudaMemcpyAsync` 连接
（[Node::SetDevice](https://github.com/EfficientMoE/MoE-Infinity/blob/b766f8f1f6379fac6cd23594713ba6f4c7650ad9/core/model/model_topology.cpp#L59-L170)），
且 I/O queue 区分 demand 与 prefetch priority（[scheduler](https://github.com/EfficientMoE/MoE-Infinity/blob/b766f8f1f6379fac6cd23594713ba6f4c7650ad9/core/aio/archer_prio_aio_handle.cpp#L243-L300)）。

这意味着“offline pack + physical index + CUDA dispatcher”已是直接 prior art，不能
笼统称为 Mirage 独有。

### 但它还不是一个完整的 kernel-native execution package

现有 store 基本保留原 tensor 的 shape/dtype/order，是通用 tensor container；
Expert JIT helper 可以产生 `expert.pt`（[compile.py](https://github.com/EfficientMoE/MoE-Infinity/blob/b766f8f1f6379fac6cd23594713ba6f4c7650ad9/moe_infinity/runtime/compile.py#L18-L29)），
但 C++ `RegisterExpert` 中加载 JIT module 的代码已被注释（[源码](https://github.com/EfficientMoE/MoE-Infinity/blob/b766f8f1f6379fac6cd23594713ba6f4c7650ad9/core/parallel/expert_dispatcher.cpp#L268-L283)）。

仓库也有 Triton AOT 工具，可保存按 architecture 区分的 binary、JSON metadata 和
manifest（[artifact writer](https://github.com/EfficientMoE/MoE-Infinity/blob/b766f8f1f6379fac6cd23594713ba6f4c7650ad9/scripts/compile_kernels.py#L496-L596)）。
但当前 source-wide 调用关系中，AOT loader 没有 live kernel wrapper caller；它仍是
可选 artifact 工具，而不是权重 package 的强制 ABI。同样，`CudaGraphRunner`
实现了固定 batch 的 decode capture/replay（[模块](https://github.com/EfficientMoE/MoE-Infinity/blob/b766f8f1f6379fac6cd23594713ba6f4c7650ad9/moe_infinity/serving/cuda_graph.py#L33-L149)），
但仓库自己的计划文档也标注 serving graph 是 scaffolded but uncalled
（[状态说明](https://github.com/EfficientMoE/MoE-Infinity/blob/b766f8f1f6379fac6cd23594713ba6f4c7650ad9/docs/plans/gpt-oss-dflash-support.md#L84-L84)）。

DeepSeek-V4 native FP4 路径并不是直接 FP4 Tensor Core GEMM。每次 Expert forward
都会把 w1/w2/w3 解成新的 BF16 tensor，然后调用 matmul（[binding L57–77](https://github.com/EfficientMoE/MoE-Infinity/blob/b766f8f1f6379fac6cd23594713ba6f4c7650ad9/extensions/kernel/v4_fp4/v4_fp4_binding.cpp#L57-L77)）；
README 也说明 direct CUTLASS block-scaled FP4 MMA 没有成为 shipping path
（[说明](https://github.com/EfficientMoE/MoE-Infinity/blob/b766f8f1f6379fac6cd23594713ba6f4c7650ad9/moe_infinity/models/deepseek_v4/README.md#L90-L133)）。
同一 binding 的 `set_scales` 还是明确的 no-op stub（[L106–124](https://github.com/EfficientMoE/MoE-Infinity/blob/b766f8f1f6379fac6cd23594713ba6f4c7650ad9/extensions/kernel/v4_fp4/v4_fp4_binding.cpp#L106-L124)）；
注意 generic `_store.expert_dispatcher` 另有真正的 FP8 `SetScales`，所以不能把这个
stub 误说成所有 FP8 路径都失效。

### Cache、模型和拓扑

当前 native Dispatcher 的 fallback victim 选择按 `incache_visit_count` 最小的空闲
Expert，更接近 LFU 而非严格 LRU（[FindExpertEvict](https://github.com/EfficientMoE/MoE-Infinity/blob/b766f8f1f6379fac6cd23594713ba6f4c7650ad9/core/parallel/expert_dispatcher.cpp#L338-L358)）。
Python 层另有 LRU/ARC 类型与预测器；但 live generic speculative prefetch 的默认
实现实际上是把当前层 logits 对 token 求均值，为下一层预取最多两个 Expert
（[expert_prefetcher.py](https://github.com/EfficientMoE/MoE-Infinity/blob/b766f8f1f6379fac6cd23594713ba6f4c7650ad9/moe_infinity/memory/expert_prefetcher.py#L225-L292)），
不应把论文 EAMC 与当前所有运行路径视为同一实现。

模型矩阵包括 DeepSeek V2/V3/V4、Mixtral、Qwen3/3.5、GLM-5.2、GPT-OSS、DBRX、
Jamba、OLMoE、NLLB，但大量条目仅是 implemented/experimental，官方矩阵本身也
明确区分验证等级（[兼容矩阵](https://github.com/EfficientMoE/MoE-Infinity/blob/b766f8f1f6379fac6cd23594713ba6f4c7650ad9/docs/model-compatibility.md#L17-L31)）。

它支持单主机多 GPU，Expert 以 `expert_id % visible_gpus` round-robin；DeepSeek-V4
是单机 MP4 特殊路径（[multi-GPU guide](https://github.com/EfficientMoE/MoE-Infinity/blob/b766f8f1f6379fac6cd23594713ba6f4c7650ad9/docs/multi-gpu.md#L1-L65)）。
跨独立机器明确不受支持（[同一文档](https://github.com/EfficientMoE/MoE-Infinity/blob/b766f8f1f6379fac6cd23594713ba6f4c7650ad9/docs/multi-gpu.md#L93-L98)）；
虽然源码有 torch RPC scaffold，但官方架构说明它未经过 production test
（[源码](https://github.com/EfficientMoE/MoE-Infinity/blob/b766f8f1f6379fac6cd23594713ba6f4c7650ad9/moe_infinity/distributed/expert_executor.py#L293-L369)、
[状态](https://github.com/EfficientMoE/MoE-Infinity/blob/b766f8f1f6379fac6cd23594713ba6f4c7650ad9/ARCHITECTURE.md#L234-L246)）。

**判断：** MoE-Infinity 是 Mirage 最有价值的代码矿藏与 CUDA Baseline，但不能
直接当作 DGX Spark 的最终 runtime。它已覆盖了大量通用 Build/Dispatcher 工作；
Mirage 的价值必须落在 bounded NVMe、GB10 UMA、SM121 layout、固定 Arena ABI 和
双机 package/transport 上。

## moe-stream：另一个真实 Router→SSD slice 的实现证据

moe-stream 不是与 Mirage 同等级的 CUDA runtime，但源码清楚地证明了另一条
Exact SSD 路径：它常驻 Router gate，真实计算 Top-K，构造本层 unique Expert
集合（[route 与 union](https://github.com/GOBA-AI-Labs/moe-stream/blob/b3024b332505fa75c29010e0a10ae762a932c860/moe-stream-core/src/model/layer.rs#L750-L1107)），
然后只对这些 GGUF Expert slices 发 `MADV_WILLNEED` 并加载
（[prefetch/load split](https://github.com/GOBA-AI-Labs/moe-stream/blob/b3024b332505fa75c29010e0a10ae762a932c860/moe-stream-core/src/model/layer.rs#L1130-L1181)）。
Reader 直接从 stacked GGUF tensor 计算 Expert 的 byte range
（[expert_slice_data](https://github.com/GOBA-AI-Labs/moe-stream/blob/b3024b332505fa75c29010e0a10ae762a932c860/moe-stream-core/src/gguf/reader.rs#L389-L443)）。

其 Hybrid/SSD 模式把 attention/router 与 Expert 区分，但非 resident Expert 主要在
CPU 上执行；项目甚至主动在 SSD 模式禁用解量化 Expert LRU，改用 OS 对 GGUF
量化页的 page cache（[模式和 cache 决策](https://github.com/GOBA-AI-Labs/moe-stream/blob/b3024b332505fa75c29010e0a10ae762a932c860/moe-stream-core/src/model/engine.rs#L492-L562)）。
项目的自定义 GPU kernel 是 Metal；CUDA feature 使用 Candle backend，并明确没有
自定义 CUDA kernel（[README CUDA 段](https://github.com/GOBA-AI-Labs/moe-stream/blob/b3024b332505fa75c29010e0a10ae762a932c860/README.md#cuda-linux)）。

它的 GPU-resident Metal 路径会在启动时把每层所有 MXFP4 Experts 打进连续 buffer
并预上传 offsets，但那不是 SSD dynamic path，也不是离线持久化 execution package
（[packing source](https://github.com/GOBA-AI-Labs/moe-stream/blob/b3024b332505fa75c29010e0a10ae762a932c860/moe-stream-core/src/model/engine.rs#L1103-L1252)）。

**判断：** 可作为 `A0b — explicit Expert-slice Exact EVM` 参考，但不适合作为
Mirage 的 CUDA/双机基础。

## 2025–2026 更近邻：Mirage 的新颖性边界需要继续收紧

### SpecPrefetch：几乎就是 Mirage Mode B 的正式化

SpecPrefetch 明确把两条路径分开：轻量 adapter 只为下一层 Expert 排优先级并触发
异步 transfer；冻结的 native Router 独立决定最终执行集合。漏预测的 Expert 在
真实路由后 demand-load，因此错误只影响效率、不影响输出
（[方法 §3.1–3.3](https://arxiv.org/html/2607.24787#S3)）。

它还不是“盲目扩大候选集”：系统先 profile 从预测时刻到下一 MoE 执行时刻的
overlap window，再设最大 transfer budget；已可用/正在传输的 Expert 会被排除，
剩余候选按 priority 异步加载（[window-aware budgeting](https://arxiv.org/html/2607.24787#S3.SS3)）。
这与 Mirage 所说的 deadline-aware speculative materialization 高度重合。

论文在 Snapdragon 8 Elite 上用物理 NVMe 运行 4-bit DeepSeek-VL2-Tiny，并报告
bounded budget 的 ReadyRecall/throughput；它还显示候选更多不一定更快，过度预取
会增加 I/O pressure（[on-device 实验](https://arxiv.org/html/2607.24787#S4.SS4)）。

公开 repo 真实包含 FutureExpertPredictor、冻结 teacher router recorder 和预测评估
（[predictor/teacher code](https://github.com/wei390/SpecPrefetch/blob/54c3295b832de9bc4b4f5e12584e15385fd41f96/model/modeling_deepseek_vl2.py#L628-L718)），
但所谓 prefetch 验证只是 Python `LRUExpertCache` 仿真
（[simulator](https://github.com/wei390/SpecPrefetch/blob/54c3295b832de9bc4b4f5e12584e15385fd41f96/eval/verify_expert_prefetch.py#L35-L72)、
[应用预测](https://github.com/wei390/SpecPrefetch/blob/54c3295b832de9bc4b4f5e12584e15385fd41f96/eval/verify_expert_prefetch.py#L225-L265)）；
论文里的移动端 NVMe runtime 没有在该 snapshot 开源。仓库也没有 LICENSE，现阶段
只能借鉴论文契约，不能复制代码。

**对 Mirage 的影响：** `predictor → prefetch only → exact Router fallback`、
`ReadyRecall` 和 window budget 均不能作为新点。Mirage 应把 predictor 做成兼容
SpecPrefetch 类策略的 plugin，并把独特性放到 data plane/package。

### DuoServe-MoE：Prefill/Decode 分治与双流 pipeline 已有完整设计

DuoServe-MoE 把所有 non-MoE 权重放 GPU、所有 Expert 放 CPU cache，并把 GPU
Expert cache 限为 Top-k 大小（[runtime §V-A](https://arxiv.org/html/2509.07379#S5.SS1)）。
Prefill 中多 token 的 Expert union 接近 dense，所以它不用预测；先按 Expert 聚合
token，然后用 communication stream 与 compute stream 交错 fetch/execute，GPU
中始终维持一个计算、一个加载的 Expert slot
（[§V-B](https://arxiv.org/html/2509.07379#S5.SS2)）。

Decode 才启用离线训练的层级 predictor，并另设 prediction stream。真实 gate 会
核对 GPU cache；如果预测不一致，就重新从 CPU 取正确 Expert 后才执行
（[§V-C](https://arxiv.org/html/2509.07379#S5.SS3)）。因此它也是 exact fallback，
不是让预测改变模型结果。

论文实现基于 vLLM、CUDA pinned memory 与 CUDA streams，评估的是单机 A5000/
A6000、Host DRAM→GPU，以及 Mixtral AWQ、Qwen FP8、DeepSeekMoE 等
（[implementation/evaluation](https://arxiv.org/html/2509.07379#S6.SS1)）。论文
没有 SSD source-of-truth、双机 Ownership 或 CUDA execution package，也没有提供
可审计的官方代码地址。

**对 Mirage 的影响：** phase-aware scheduler、Prefill 的双 slot/双 stream 和
Decode 的 predictor corrective load 都是 prior art。Mirage 应直接把它们当 baseline
和实现要求，而不是贡献声明。

### OD-MoE：多机 on-demand 与 activation transport 也已有先例

OD-MoE 的 main node 常驻 attention/gate/norm 等 non-expert；shadow node 运行量化
完整模型做多层 ahead prediction；worker nodes 动态加载并执行 Experts
（[架构 §3.1](https://arxiv.org/html/2512.03927#S3.SS1)）。Worker 按 group 轮转：
一组计算当前层时，其余组并行加载未来层；当前 Expert 输出 activation 回 main，
main 完成下一层 dense/router 后再把 activation 发给下一 worker group
（[调度时序](https://arxiv.org/html/2512.03927#S3.SS1)）。这已经覆盖了“移动
activation，不在请求中移动整池 Expert”的核心想法。

SEP 本质上也是低精度 shadow model 预测高精度 Target route。真实 main Router
仍做最终核对；少数错预测会退化为等待正确 Expert reload
（[fallback](https://arxiv.org/html/2512.03927#S3.SS1)）。论文 testbed 是 1 个 main、
1 个 shadow、8 个 RTX 3090 worker，以 1 Gbps LAN 相连，worker 各有 192 GB
DRAM（[硬件](https://arxiv.org/html/2512.03927#S4.SS1)）。因此它是 CPU→GPU
offload 的多机扩带宽方案，不是每节点 bounded NVMe，也不是两台 UMA SoC。

OD-MoE 同样把 Prefill 单独处理：关闭预测/on-demand，把一层全部 Experts 分散到
workers，并用 mini-batch 流水隐藏网络传输（[§3.3](https://arxiv.org/html/2512.03927#S3.SS3)）。

论文声称开源，但 v1 的地址仍是匿名占位符，因此本次无法验证其 checkpoint
layout、CUDA kernel、容错或真实网络协议实现（[开源声明](https://arxiv.org/html/2512.03927#S1)）。

**对 Mirage 的影响：** “多机动态 Expert + shadow predictor + activation transport
+ exact reload”不是新点。Mirage 与它的实质差别只能是：两节点而非十节点、
NVMe/Host 都硬有界、静态 owner-specific store、GB10 UMA/SM121 专用 data plane、
以及无需 shadow model 也能运行的完整 Exact Mode。

## DGX Spark 会放大现有实现的错配

NVIDIA 明确说明 DGX Spark 的 GB10 是 CPU/iGPU 共用 128 GB LPDDR5X 的动态 UMA，
不需要传统 dGPU 意义上的 CPU RAM→VRAM 冗余副本
（[DGX Spark Porting Guide：System Overview](https://docs.nvidia.com/dgx/dgx-spark-porting-guide/overview.html#gpu)）。
这与 MoE-Infinity 的离散内存假设不同：后者分别建立 HostMemoryPool 和
DeviceMemoryPool，并从 pinned Host buffer 做 `cudaMemcpyHostToDevice`
（[memory pools](https://github.com/EfficientMoE/MoE-Infinity/blob/b766f8f1f6379fac6cd23594713ba6f4c7650ad9/core/memory/memory_pool.cpp#L20-L157)、
[copy path](https://github.com/EfficientMoE/MoE-Infinity/blob/b766f8f1f6379fac6cd23594713ba6f4c7650ad9/core/model/model_topology.cpp#L101-L170)）。
在 Spark 上同时保留 Host Expert 和 Device Expert 会消耗同一物理 128 GB，并且
`cudaMemGetInfo` 也不能完整表达可回收 UMA 内存；NVIDIA 要求 UMA-aware memory
accounting（[官方优化指南](https://docs.nvidia.com/dgx/dgx-spark-porting-guide/optimization.html#memory-reporting-on-uma-systems-including-dgx-spark)）。

第二个错配是 ISA。NVIDIA 把 GB10 列为 Compute Capability 12.1
（[官方 GPU 表](https://developer.nvidia.com/cuda/gpus)），并建议 CMake 以
`121-real` 为 DGX Spark 编译（[官方编译指南](https://docs.nvidia.com/dgx/dgx-spark-porting-guide/porting/compilation.html#cmake)）。
MoE-Infinity 的 generic extensions 只列 sm80/sm90/可选 sm120，而 V4 FP4 extension
把 sm120 替换为 **architecture-specific `sm_120a`**
（[setup.py](https://github.com/EfficientMoE/MoE-Infinity/blob/b766f8f1f6379fac6cd23594713ba6f4c7650ad9/setup.py#L289-L378)）。
CUDA Programming Guide 说明 `a` 后缀 binary 只能运行在编译时的**精确 compute
capability**；`compute_120a` 不是 GB10 的 12.1 binary
（[feature-set compatibility](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/compute-capabilities.html#feature-set-compiler-targets)）。

因此 MoE-Infinity 的 SM120 native V4 路径不是可以原样搬到 Spark 的现成答案。
Mirage 的 Build 应把 `sm_121`/必要时 `sm_121a`、ARM64、UMA allocation model 和
273 GB/s 共享带宽都当作 package ABI 的组成部分，而不是运行时猜测。

## “CUDA Build”究竟哪里重叠、哪里还能形成实质差异

### 已被覆盖的部分

以下单项都已有直接 prior art，不能单独作为 Mirage 的独特性：

- checkpoint 转 GGUF、MP safetensors 或 aligned tensor partitions；
- `tensor/expert → file + offset + size + dtype` 物理 index；
- C++/CUDA Expert Dispatcher 和异步 copy/execute streams；
- FP4/FP8 以压缩形式跨 I/O 边界，在 GPU 上 dequant；
- 预编译架构相关 kernel binary 和 launch metadata；
- GPU Expert cache、LRU/LFU/prediction-aware eviction；
- native Router demand fallback；
- predictor-only prefetch、overlap-window budget；
- Prefill/Decode 分治；
- distributed worker 上按需加载并传 activation。

### 尚未在本次公开实现中看到的强组合

Mirage 应把 Build contract 写成下面这样，才能从“又一个 checkpoint converter”
变成一个真正较深的系统模块：

1. **Kernel-native Expert Block。** Build 输出已经是目标 SM121 Expert kernel 的
   operand layout，包括 interleave、transpose、scale placement、padding、alignment
   与 tile shape；fault 后不再运行 Python/safetensors 解析、per-Expert reshape 或
   FP4→BF16 权重重建。
2. **统一 package ABI。** Resident Core、owner packs、Expert Map、Arena ABI、
   kernel binary、launch metadata、graph compatibility 与校验哈希必须来自同一次
   atomic build，加载时逐项 fail closed。
3. **Owner 是物理构建属性。** `owner-0` 与 `owner-1` 只包含该节点负责的 blocks，
   并按实测共现/I/O locality 排列；不是运行时拿完整 checkpoint 后再
   `expert_id % n`。
4. **固定 Arena + device page table。** Kernel 通过稳定 slot/page-table indirection
   取权重；materializer 只更新 generation/address/readiness，避免动态 Torch tensor
   指针重绑破坏 CUDA Graph。
5. **真正 bounded Host。** NVMe pack 是 source of truth；Host staging、OS page
   cache、device/UMA arena、in-flight I/O 都计入同一硬预算，长请求不会逐渐镜像
   完整 Expert pool。
6. **Exact Mode 是独立产品路径。** 没有 predictor、predictor 0% recall 或
   predictor crash 时仍能完成请求；只增加 Expert Fault latency。
7. **GB10-native。** 对 SM121 与 UMA 单独 build/profile，而不是复用 dGPU 的
   Host→PCIe→VRAM 心智模型。

这个定义下，CUDA Build 是**架构差异**，而不仅是部署脚本。但仍应避免在 README
写“首创”；更稳妥的表述是：

> Mirage explores a hardware-bound execution package for exact, bounded-host,
> multi-node Expert Virtual Memory on DGX Spark.

## 建议的 Baseline 与开发顺序

### Baseline 层级

```text
A0  Swap-MoE
    OS mmap/page fault + Target Router + CPU execution

A1  MoE-Infinity
    Target Router + Host-resident experts + GPU cache/CUDA dispatcher

A2  Mirage single-node Exact
    bounded NVMe + explicit fault state machine + fixed UMA/CUDA Arena

B   Mirage + SpecPrefetch-compatible policy
    predictor only supplies prefetch hints; report ReadyRecall and waste

C   Mirage dual-node
    owner packs + activation/result transport + failure-safe exact fallback
```

必须先让 A2 在一个 Spark 上正确且可测，再做 B/C。否则 predictor 或网络会掩盖
Block Store、Arena 和 kernel ABI 的根因。

### 值得直接吸收的机制

- 从 Swap-MoE 吸收 Router/shared/routed 分类与真实 Top-K hook；不要照搬
  `posix_madvise(DONTNEED)` 或伪 byte-budget。
- 从 MoE-Infinity 吸收 tensor index、Demand/Prefetch 两级 I/O queue、Expert
  Dispatcher 状态机、CUDA event 依赖、FP4/FP8 loader 与 cache telemetry；重写其
  Host/GPU memory model 和 package binding。
- 从 SpecPrefetch 吸收 `ReadyRecall`、window-derived budget 与 predictor-only
  correctness contract。
- 从 DuoServe-MoE 吸收 Prefill 的双 slot/双 stream pipeline，以及 Prefill/Decode
  两套独立策略。
- 从 OD-MoE 吸收 shadow token/KV alignment 风险、worker group pipeline 和
  activation transport cost model；不要照搬十节点、每节点巨量 DRAM 的前提。

### 第一个可证伪的里程碑

单 Spark、无 Predictor、无双机，完成以下闭环：

```text
one real Target layer
  → exact Target Router
  → generated SM121 Expert blocks
  → fixed-size Arena with 1–N slots
  → cold NVMe Expert Fault
  → execute native kernel
  → compare bitwise/tolerance against resident reference
```

同时测量：

- block bytes 与 fault amplification；
- NVMe→usable-operand latency；
- mmap/HMM、O_DIRECT+pinned、managed/device allocation 三条 GB10 路径；
- fault coalescing、cache hit、eviction correctness；
- FP4/FP8 block 是否能直接进入 kernel，还是仍产生 BF16 临时副本；
- Arena slot 替换后 CUDA Graph 能否稳定 replay。

如果这个里程碑不能在严格 Host/UMA 预算下胜过 A0/A1，双机与 predictor 都不应
提前推进。若它成立，Mirage 的价值就不是“我们也会 SSD load Expert”，而是：

> **把一个普通 MoE checkpoint 编译成可被精确 fault、受硬预算约束、可跨节点
> ownership、并由 SM121 CUDA kernel 直接消费的执行镜像。**
