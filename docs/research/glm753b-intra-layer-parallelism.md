# GLM753B 双 Spark：把“发出去—并行算—收回来”用在正确的位置

2026-09-13。仅新增本研究笔记；未改运行时、未上机、未启动 GPU、未 commit。

## 结论

**方向成立，但它在 GPU 推理里的具体形式是层内 Tensor Parallel、Expert Parallel
和依赖允许的计算/通信重叠，不需要引入一套 MapReduce 框架。当前已有 EP，缺的是
Head 常驻计算的分摊与调度，而不是再包装一次“发送—执行—收集”。**

本地零 Expert 读盘短测中位数为 **4.0996 tok/s**。同工作负载的插桩 warm decode
将 Head 的常驻流 kernel 归因为131.69ms（内含0.174ms routed归约）、本地 Expert
78.65ms；其中 O projection 已占常驻流50.00ms，latent BMM20.82ms。
Worker 大部分时间无 GPU 工作。两端时钟未对齐、取样集合不同，不能把 Worker
77.22ms再加进 Head 时间线，也不能把空闲直接等同于可兑现加速。
来源：[本地实测与限制](../../reports/glm53-753b-dual-node/zero-fault-diagnosis/README.md)。

## 四种划分不要混为一谈

| 方法 | 可以同时算什么 | 对当前单序列 decode 的含义 |
|---|---|---|
| EP：按专家分 | 同层真实 Top8 中不同专家 | 已有；两端 Expert 耗时接近，简单多塞给 Worker 会拉长较慢端 |
| TP：按矩阵/张量分 | 同一层的一次大投影等 | 可分摊 Head 常驻热点，但每次都要付传输、同步与较小 kernel 的代价 |
| PP：按层分 | 不同请求或 microbatch 所处的不同层段 | 单个 token 仍先经过前半层再后半层；不能让两段同时处理同一 token |
| DP：按请求分 | 不同请求 | 提高服务吞吐，不直接缩短这一条回答的逐 token 延迟 |

TP/PP/EP/DP 的定义见 [Megatron 并行策略](https://docs.nvidia.com/megatron-core/developer-guide/latest/user-guide/parallelism-guide.html)。
vLLM 在推理中实现 TP/PP，并允许专家层采用不同并行策略；其跨节点 TP 文档明确强调
高速通信的重要性。[vLLM 推理并行](https://docs.vllm.ai/en/latest/serving/parallelism_scaling/)

**这里的依赖推论：** 本地普通自回归路径要先完成 token t 的所有层并选出下一个
token，才能开始 token t+1；第 L+1 层又依赖第 L 层输出。因此不能把78层当78个
独立 map 任务同时发出。PP 的多请求吞吐收益不能当作单序列时延收益；这不是否定
PP 的容量或通信优势，也不讨论改变解码算法的投机执行。

## “收回来”有两种不同数学含义

GPU 集体通信已有 Broadcast、Gather/AllGather、Reduce/AllReduce、ReduceScatter、
AlltoAll 等原语。Gather 拼接不同块；Reduce 才对相应元素做求和等运算。
AllGather/AllReduce 会把结果分发给全部参与端；如果下一步仍仅在 Head 执行，
并不天然需要两端都拿到完整结果。[NCCL 原语语义](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/collectives.html)

以 `y = W x` 为例（以下为线性代数推论，不是已实现方案）：

- **按输出通道切 W：** 两端拿同一个 x，各算不同 y 分量，Head按原通道位置拼接。
  每个输出仍可保留完整 K 维点积；相较于 K 切分，不必增加跨机浮点求和。
- **按 K 切 W 和 x：** 两端各算同一输出的部分和，然后求和。实数代数等价不代表
  浮点逐位等价，局部累加、舍入点及归约树会改变。

所以，对本地50ms的 O projection，**输出通道切分是值得先做最小对照的候选**，
但不是“拼接就保证正确”：分片后的 kernel shape、FP8 scale布局、BF16输出转换
和打包规则仍须匹配原合同并通过冻结 Oracle。即使理想地把该组耗时减半，也只在
这50ms项上节省25ms；不能由此推出全模型两倍加速，更不能承诺20tok/s。

## Shared overlap：有先例，不是已有性能证明

Megatron 文档列出 shared-expert 计算与 EP token transfer 并行；其源码将 shared
forward 的通信、FC1、FC2、结果取得拆开，放到独立 CUDA stream，并显式等待所需
输入/结果。[MoE 文档](https://docs.nvidia.com/megatron-core/developer-guide/0.15.0/user-guide/features/moe.html)、
[shared_experts.py](https://github.com/NVIDIA/Megatron-LM/blob/main/megatron/core/transformer/moe/shared_experts.py)

**对本项目的候选推论：** 若 shared 和 routed 都只依赖同一份已就绪输入，可以先
启动 shared，最后保持原有加法次序再合并。必须逐 buffer 核实依赖、生命周期与
stream event；另开 stream 不保证同时执行，同 GPU 的内存/算力竞争也可能抵消收益。
把 shared 搬去 Worker 同样可能与其 routed Expert 争资源。上述 Megatron 资料主要
讲训练；其中跨 microbatch 的前向/反向 overlap 不能照搬为本次单 token 推理加速证据。

## 最小下一步

1. 先对已有 O projection 和 Expert W13/W2 的 M=1 kernel 做同数学、同权重对照；
   分布式调度不能替代单个热点 kernel 的效率检查。
2. 在现有 native seam 内各自验证 shared 合法重叠、单个 O projection 输出通道
   分片；不要同时改整套图，也不要先迁入另一推理框架。
3. 候选只有在端到端关键路径变短、原 Oracle与资源/Lease检查通过、未插桩重复测量
   稳定后才算收益；再返回原长请求检查缓存与容量影响。Worker增加常驻权重若挤占
   Expert Arena，会重新引入读盘，不能只看热短测。

适用边界：保留 Adapter → Package → Generic ModelRuntime → v1 Plugin → native
分层；不降精度、不少算Top8、不改归约合同。上述排序来自本地归因，不是对两台
DGX Spark 的普遍性能上限判断。
