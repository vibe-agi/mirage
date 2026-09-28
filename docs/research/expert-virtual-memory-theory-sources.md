# Exact Expert Virtual Memory：理论依据与一手来源

核查日期：2026-09-06。范围是 Mirage 的理论可行性与性能边界；不把其他模型、硬件或近似算法的 benchmark 当成 Mirage 的结果。本文的公式推导均为本次分析，论文与官方文档负责提供架构事实和可复核的前提。

**判断：把权重容量与瞬时执行所需内存解耦，在理论上成立；只由 Target Router 决定执行、预测仅负责提前搬运，也有正确性证明。能否以可接受的时延运行完整目标模型，需要全模型实验。** 容量可行、模型等价、位级可复现和速度可用是四个不同命题。

## 1. MoE 稀疏计算提供机会，但没有消除权重 I/O

Mixtral 原论文将层输出定义为选中专家输出的加权和，并明确区分总参数和激活参数：8 个专家中每 token 选 2 个；47B 总参数、13B 激活参数。论文同时明确说明，激活参数分析不包括内存成本与硬件利用率，常规 serving 的权重内存仍与总参数相关。它还直接描述了 Expert Parallelism：将 token 发往专家所在 GPU，执行后返回结果，并指出负载均衡困难。[Mixtral 原论文 §2.1、§3](https://arxiv.org/html/2401.04088v1)

因此可支持以下推导。令每层有 E 个 routed experts、每 token 选择 k 个，单专家最终物理大小为 S；相同形状下，专家计算量随 k 增长，所有专家的存储量随 E 增长，而 cold decode 的专家读取量约为 kS。**k/E 很小只说明相对整个专家库读取得少，不能说明 kS 的绝对值足够小。** S 必须采用实际执行布局，计入 scales、padding 和对齐，不能直接以参数量乘名义位宽替代。

Batch 或 prefill 会增大实际专家并集。在“每 token 独立、均匀选 k 个专家”的示例分布下，b 个 token 涉及的专家数满足

\[
\mathbb{E}[U_b]=E\left[1-(1-k/E)^b\right].
\]

这由每个专家至少被选中一次的指示变量求和得到，并不是对真实路由分布的保证。b 增大时，U 接近 E；另一方面，一个专家可复用于多个 token，矩阵计算的算术强度提高。因而 prefill 与 decode 应分别建模，不能用单 token 的 k/E 推导整个 prompt 的 I/O 节省。

## 2. 已有成果分别证明了什么

| 一手来源 | 已有机制 / 观察 | 对 Mirage 的适用边界 |
| --- | --- | --- |
| [MoE-Infinity 原论文 §2、§5.1](https://arxiv.org/html/2401.14361) | Router 选专家后检查缓存，缺失则按需载入；预取和稀疏缓存可改善性能。 | 论文明确要求完整参数装入 Host memory；Arctic 的测试使用 1 TB DRAM。它证明 CPU→GPU 专家 offload 有效，不能证明 bounded-host NVMe 路径同样快。 |
| [Fiddler 原论文](https://arxiv.org/abs/2402.07033) | 用 CPU/GPU 调度处理专家，避免不划算的数据搬运。 | 支撑“移动计算到数据”的选择空间；CPU 执行与 CUDA owner 执行不是相同数据面，也不是完整模型不驻留 Host 的证明。 |
| [Swap-MoE 作者仓库，固定 commit](https://github.com/ek15072809/Swap-MoE/blob/50459bb422a01c0ba2e1da08b4d932f652f3e413/README.md) | Routed weights 使用 mmap/OS page fault 按需从 SSD 进入 RAM，router/shared 部分正常加载。 | 这是作者实现说明，非同行评审性能证明。其可选 Expert Fixation 会冻结路由，是近似模式；仅 streaming 与保留原生路由的预取可作为 exact 思路参照。不能把开启 Fixation 的加速算作 exact 的证据。 |
| [SpecPrefetch 原论文 §3.1–3.3](https://arxiv.org/html/2607.24787) | 原生 Router 决定最终 Top-k，预测只负责预取；未命中则 demand load。预算受可重叠时间窗限制。 | 对 Mirage 的“预测不改变路由”契约是直接先例。文中设备结果属于其模型与移动平台，不能外推为 GLM-5.3 / Spark 的加速比例。 |
| [OD-MoE 原论文 §3、§4.1](https://arxiv.org/html/2512.03927) | Main 执行 non-expert，shadow 预测，worker 按需加载和执行专家，传递 activation。 | 测试用 10 个节点、每 worker 192 GB DRAM、1 Gbps LAN。证明了分布式 on-demand 的研究可行性，不是两台 Spark + NVMe 的实测；其具体速度不可直接移植。 |

这些结果说明整体抽象并非空白。Mirage 的贡献需要由具体交付性质支撑，例如严格 Host 内存上界、最终 CUDA 布局、完整执行闭包、真实 NVMe 时延，以及可复验的正确性。

## 3. 可以证明的正确性命题

令参考模型的第 l 个 MoE 层为

\[
y_l=A_l\!\left(x_l,\{(e,g_{l,e},F_{l,e}(x_l;W_{l,e})):e\in R_l(x_l)\}\right),
\]

其中 R 是原生路由，g 是原生组合权重，A 包括组合与残差。将磁盘、Arena、远程 owner 看作 W 的不同存放位置。

若满足以下前提，改变权重驻留位置不会改变模型计算：

1. 每次执行使用同一个模型身份、完整权重与 scale、同一个实际 R 和 g。
2. 缺页只等待；不能跳过、代用或重复提交一个专家结果。
3. 权重读取完整且经身份校验，发布后可见；Lease 未释放时不得复用或改写对应 Arena 字节。
4. F、A、Resident Core、KV 更新均遵循已定义的参考语义。

证明是按执行图依赖的归纳：上一节点输入相同，Router 输出相同；Fault 最终提供同一专家算子，因此当前节点输出相同，进而下一节点输入相同。Prefetch 仅插入不改变逻辑状态的搬运步骤，预测内容不出现在模型函数中。因此 **prediction 可以与模型正确性解耦**。

这是有条件的语义证明，不是对现有代码的形式验证。要保证终止，还须有有限且最终完成的 I/O、公平 demand 调度、足够 Arena 容量和失败传播；无限预取占满队列可能造成饥饿，不能仅靠“原生 Router 未改”推出 liveness。

**语义等价不能自动升级为位级等价。** NVIDIA 的浮点说明展示了 FMA 与分离乘加、串行与并行归约即使各步均合法，也可能产生不同最终位模式。[NVIDIA 浮点说明 §2–3](https://docs.nvidia.com/cuda/floating-point/index.html) cuBLAS 的可复现保证也限制了 Toolkit、GPU 架构/SM 数、stream 与 workspace 条件，且不保证跨版本一致。[cuBLAS 12.5.1 Results Reproducibility](https://docs.nvidia.com/cuda/archive/12.5.1/cublas/index.html#results-reproducibility)

因此须分别验证“相同 runtime/kernel 的 fault 与 resident 位级一致”和“Mirage 与外部框架数值一致”。离线重排若只改变存放顺序可保持权重，但若改变了反量化精度、scale 表示、GEMM 算法、累加顺序或 Top-k tie-break，必须重新建立数值契约。生成 token 一致比局部误差小更强；在路由或采样决策边界附近，很小的误差也能改变后续轨迹。

## 4. 容量的充分条件，以及性能的必要条件

只要执行图能分解为有限大小的专家块、慢存储包含全部块，有限内存可执行比 RAM 大的专家库。工程上需要对**峰值**满足

\[
M_{core}+M_{KV}+M_{activation}+M_{arena}+M_{inflight}+M_{metadata}+M_{OS}\le M_{physical}.
\]

最小 Arena 取决于执行契约：可逐专家计算并安全累计的实现可能只需最大专家块加工作区；若一次 acquire 全部 Top-k 才执行，则至少要容纳该事务全部块及执行工作区。不能把一种调度的容量证明移植到另一种。固定 Arena 也不能单独证明全进程或全系统有界，page cache、staging、pinned buffers、KV 与临时算子空间都要计入。

Roofline 以算术强度 I=F/Q 和峰值计算/带宽给出性能上界 P≤min(Pmax,BI)，用来区分计算与数据搬运限制；理论上界不能当作可达到的速度。[Roofline 作者所在 Berkeley Lab 的说明](https://amcr.lbl.gov/departments/computer-science-department/ppan/roofline-performance-model/)

对覆盖完整相关搬运的测量区间，可写出更直接的资源守恒下界：

\[
T\ge\max\left(F/P_{max},Q_{DRAM}/B_{DRAM},Q_{NVMe}/B_{NVMe},Q_{net}/B_{net}\right).
\]

这里 Q 是各层级**实际跨越边界的字节**；不能把逻辑激活参数数目当成实际 DRAM 读流量。网络应按每条链路、每个方向分别计算 Q/B，再取最大值；不能将双向流量之和除以单向线速。这个 max 只是必要条件，路由依赖、同步和不可重叠阶段会使时间更长。长期稳定吞吐还必须满足 r·平均每 token 实际 NVMe 字节≤可持续 NVMe 带宽。若某 token 的数据已在测量前预取，不能再将这些字节的读取时间下界强加给那个 token；应计入完整请求或稳定区间。

对已知可提前 W 秒预取、带宽为 B、缺失量为 Q 的局部任务，至少 max(0,Q−BW) 字节无法在该时间窗完成。这说明高 recall 不足以证明快：专家必须在 deadline 前 Ready，且错误候选不能挤占 demand I/O。

反例是：下一步路由独立均匀选择专家，容量 C 个专家的缓存对 E 个专家的期望命中率只有 C/E；不存在仅凭 MoE 稀疏性就保证高命中的缓存或预测器。另一个反例是 Resident Core 已快到预取窗小于一次专家读取，即使预测完全准确，仍藏不住全部 I/O。

## 5. DGX Spark 的官方硬件事实

官方表列出 128 GB LPDDR5x unified memory、256-bit 接口、273 GB/s 内存带宽。[硬件规格](https://docs.nvidia.com/dgx/dgx-spark/hardware.html) 官方移植指南明确 CPU/GPU 共享同一物理内存，UMA 可以避免 RAM 与独立 VRAM 之间的重复复制。[UMA 说明](https://docs.nvidia.com/dgx/dgx-spark-porting-guide/overview.html)

这为 Mirage 的 mapped Arena 消除独立 H2D copy 提供架构依据；但 NVMe 数据仍需进入内存，CPU/GPU/DMA 也共享内存资源。273 GB/s 是内存规格，不是 SSD 读取速度，也不能直接当成算子的可持续带宽。可分配容量须按实际 OS 字节账本计量，不把产品的“128 GB”未经核验直接代入“128 GiB”。

官方网络指南列出两个 QSFP 端口，每口最高 200 Gb/s；连接类型为 Ethernet，NIC 到 SoC 使用两条独立 PCIe Gen5 x4 链路。[ConnectX-7 网络指南](https://docs.nvidia.com/dgx/dgx-spark/spark-clustering.html) 200 Gb/s 的线速换算为 25 GB/s；payload 吞吐还受协议、PCIe、消息尺寸与软件路径限制，不能按网口数量直接承诺线性叠加。

若 hidden dimension 为 d、activation 元素占 a 字节，远程执行一个专家的输入加结果约为 2da，而移动其权重是 S。只要 S≫2da，移动 activation 有明确的通信字节优势；一个 owner 上的多个专家还可合并请求和部分结果。但跨节点往返时延、层间依赖、owner 负载偏斜仍可主导总时间。按权重字节平衡 ownership 不等于按实际访问热度平衡。

## 6. GLM-5.3 在线核验范围

本次可直接访问 [zai-org 官方 main config](https://huggingface.co/zai-org/GLM-5.3/blob/main/config.json)，看到 `hidden_size=6144`、`first_k_dense_replace=3`、`moe_intermediate_size=2048`、`n_routed_experts=256`、`n_shared_experts=1`、`num_experts_per_tok=8`、`num_hidden_layers=78`、`topk_method=noaux_tc` 与 FP8 quantization 配置。它支持当前模型拓扑的交叉核验。

项目指定的 `187fb9fff6319062325ff825627ef6db084d9bc6` config 的 raw/blob 链接本次浏览工具均无法成功获取。这仅意味着该固定 revision **本次未能独立在线核验**，不意味着仓库或模型不存在。main 是可变引用，不能替代项目 pinned snapshot 的内容证明。精确 Resident Core、KV、最终 Expert Block、辅助层与总字节数应由本地固定快照审计和执行布局证明导出，本笔记不沿用历史 Flash 或旧 KV 公式。

## 7. 全模型验收才能回答的问题

理论与 prior art 尚不能回答：完整 GLM-5.3 是否已正确闭合，指定上下文和并发是否满足 RAM 上界，冷/暖启动 TTFT、稳定 decode 时延、长尾、热降频与多机效率是否可接受。离线 final layout 可以消除已明确的在线重排步骤，但也可能增加物理字节和模型/SM/kernel 组合的构建成本。

最小实证闭环应同时报告：固定模型与 runtime 身份；完整 Resident/KV/Expert 账本；fault/resident 与外部 Oracle 的两级正确性；冷/暖 prefill 和 decode；每 token 实际 NVMe 字节与 Ready deadline miss；实测 I/O、整层、整模型时间的分别统计；峰值 RAM；预测开关对照；多机各 owner 的字节、负载和通信等待。

单 GEMM、单专家、单层的正确性与 I/O 成果是必要里程碑，不能替代 full-model benchmark；用它们做上下界外推时必须写明模型、布局、缓存状态和重叠假设。
