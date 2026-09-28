# vLLM DeepSeek V4.1 多机 MoE 对 Mirage 静态 Expert ownership 的启示

> 核查日期：2026-09-22  
> 范围：vLLM 官方 GitHub issue、PR、文档与源码；不使用二手博客、论坛或第三方实现。  
> 状态口径：本文的 Open / Closed / Merged 是核查日的 GitHub 状态；`main`
> 文档与源码会继续变化，真正实现时仍需固定 commit。

## 结论先行

Mirage 的第一版双机门应继续采用**每层 384 个 routed Expert 的静态、连续、
192/192 唯一 ownership**，中央 Head 保留已经验证的 TP2 Resident、Router、Engram、
shared Expert 与最终 reduction；Worker 只绑定自己的 owner Package 和有界
ExpertStore。请求只发送命中远端 owner 的 activation/route，远端按需 fault 自己的
Expert block，再返回结果。第一门不要引入全局 all-to-all、EPLB、Expert replication、
运行时 weight migration 或弹性缩容。

这个结论不是说 vLLM 的 Expert Parallel 没有价值，而是两者解决的问题不同：

| 维度 | vLLM 默认 EP / EPLB | Mirage 当前目标 |
|---|---|---|
| 权重驻留 | 每个 rank 持有自己的 local physical Expert；启用 EPLB 时还要能把 logical Expert 装进可重排 physical slot | owner pack 是本机慢层级真相；GPU/UMA 只保留有界 demand-set，miss 从 owner-local ExpertStore fault |
| 数据面 | 多个对称 rank 都进入 dispatch/combine collective；默认可用 all-gather/reduce-scatter，DeepEP 是另一套高性能后端 | 一个中央 Resident 执行链把少量 selected rows 发给唯一 owner，再收回结果；不要求两个节点拥有相同输入或同时进入同一 collective |
| placement | `linear` / `round_robin` 初始 placement；EPLB 根据窗口统计重排并可增加 redundant physical Expert | v1 ownership 是 Package/manifest 身份的一部分，请求期间不可变；预测只可预取，不能改真实 Router 或 owner |
| weight movement | EPLB 会在 rank 间移动已格式化权重与 scale | v1 不在网络上传 Expert 权重；每个 owner 只读自己的不可变 Package |
| 故障模型 | collective 成员共同推进；部分 DeepEP 路径开始提供 peer-fault detection / shrink | 有中央协调者的有界 request/reply；远端失败使当前 request/session fail closed，不能补零、重归一化或偷偷换 owner |

因此，可复用的是 vLLM 已验证的**边界与不变量**：明确 dispatch/compute/combine、
显式 layout、权重与 scale 同生共死、所有参与者一致的 epoch、变更前 drain、故障时
拒绝脏输出。不能照搬的是为常驻权重、对称 rank 和高速互联设计的具体 collective、
EPLB 状态机或 backend 名称。

建议按以下顺序落地：

1. 固定 owner manifest、协议版本、Package/kernel/quant identity 与 session epoch；
   Head、Worker 在 ready handshake 时逐项一致才接请求。
2. 先做有界 point-to-point request/reply。Head 一次只发送远端 owner 真正需要的
   row、route 与 activation，Worker 只从本地 ExpertStore fault，网络上没有权重。
3. DeepSeek V4.1 不能照搬 Qwen 的“未加权逐 route 输出回 Head”合同。route weight
   在 `weighted_swiglu` 中、down projection 之前进入算术；每个 owner 必须按 Expert
   ID 升序执行自己的 routes，并生成 FP32 `[tokens,5120]` partial。Head 最后严格做
   一次 `rank0 += rank1`。wire 传原始 FP32 weight bits，不能改结合顺序或把权重延后。
4. 先用现有 layer-0 C1 owner-partial Oracle 过门，再通过 C2/C16 精确、冷暖 replay、
   空工作轮次、断线/超时/重启和有界资源门。只有 trace 证明网络成为主瓶颈，才评估
   DeepEP、combine overlap 或 grouped Expert kernel。

### 对现有 ClusterStore seam 的直接约束

当前可参考的实现是 Qwen 私有实验
[`cluster_store.cpp`](../../runtime/experiments/qwen3_moe/dual_node/cluster_store.cpp)，
不是可原样改常量的 DeepSeek 实现。vLLM 证据支持复用它的控制结构，但不支持复用
Qwen 的模型参数和 placement：

| ClusterStore 行为 | 决策 | DeepSeek C2 约束 |
|---|---|---|
| 固定 deployment/connection/activation digest、认证 frame、单调 sequence、统一绝对 deadline、authenticated close | **Keep** | deployment closure 还必须绑定两端 owner-map、DeepSeek Package、kernel/quant/ABI/receipt identity 和 `token_capacity=2`。任一项不同不 Ready。 |
| 一个 serialized dispatch、一个 pending slot；任一异常 quarantine 整条连接，完成前不 release staging/Lease | **Keep** | 首门保持单 session；remote 失败后不重试同一 generation，也不允许部分 FFN 输出进入 Resident continuation。 |
| Worker 返回未加权、带原 route ordinal 的逐 route 输出；Head 再加权归约 | **Avoid** | 这是 Qwen 合同，不符合 DeepSeek V4.1 已冻结算术。DeepSeek Worker 必须消费原始 FP32 weight bits，在 down projection 前加权并返回 owner-local FP32 partial；Head 只做固定一次 `rank0 += rank1`。 |
| 先发送 remote、再计算 local、最后接收 remote | **Keep** | 这是不改变结果的有限 overlap；local/remote 都成功后才 enqueue reduction。不要在首门叠加 shared-Expert overlap 或 async combine。 |
| Qwen 固定 48 层、128 Expert、Top-8、Qwen hidden/block/kernel/workspace，并以 `expert_id % owner_count` 分 owner | **Avoid** | DeepSeek 必须从 Plan/Package 读取 40 层、384 Expert、Top-6、C2 buffer 与 FP4 contract；owner 按冻结的连续 192/192 manifest 查表，绝不能沿用 modulo striped placement。 |
| TCP 与 RDMA compile-time 二选一，无 runtime fallback | **Keep / Defer** | 保留“一个已准入 transport、失败不换路”的原则；第一门先用已测的 bounded TCP 路径。RDMA/DeepEP 在 TCP correctness/lifecycle gate 后单独准入。 |
| statistics 只在 completed forward 之间读取，dispatch 热路径不构造 JSON | **Keep** | 记录 local/remote routes、fault/read bytes、send/receive/kernel/reduction 时间；统计耗尽或读取失败不得改变数值路径。 |

换言之，DeepSeek ClusterStore 应是现有 `ExpertStorePort` 后面的另一个**私有、固定
contract composition**；不要为了接 vLLM 风格 EP/EPLB 扩大 Generic ModelRuntime API。

## 1. DeepSeek V4.1 支持：已合入不等于 GB10 双机可用

| 官方证据与状态 | 上游事实 | Mirage 建议 |
|---|---|---|
| [DeepSeek V4.1 tracking #56400](https://github.com/vllm-project/vllm/issues/56400) — **Closed** | vLLM 把 `DeepseekV41ForCausalLM` 明确定义为区别于 V4 的 architecture，拥有独立 model tree、config、tokenizer mode 和 parser。tracker 声称验证硬件是 H200、GB200、GB300、MI350X，没有 GB10。 | **Keep**：V4.1 继续是独立 Adapter/Plan/Package 身份；**Avoid**：不能把 tracker 关闭解释成 SM121 或 Mirage 双机已被上游证明。 |
| [Model support #56214](https://github.com/vllm-project/vllm/pull/56214) — **Merged**；[model definitions #56228](https://github.com/vllm-project/vllm/pull/56228) — **Merged** | registry、config、tokenizer wiring 和模型定义已进入 vLLM。 | **Keep**：可作为结构与字段交叉检查；数值权威仍是 Mirage 固定的官方 revision/reference receipt，不能把快速变化的 `main` 当 Package identity。 |
| [官方 DeepSeek-V4.1-Flash recipe](https://github.com/vllm-project/recipes/blob/main/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml) — **main source，非 PR** | 当前 recipe 记录 routed Expert 为 MXFP4、dense 为 MXFP8、scale 为 UE8M0、embedding/lm-head 为 BF16；Blackwell 单机配置选择 `deep_gemm_mega_moe`。其中的 GB200 1P1D 是 Prefill/Decode 两个 TP4 role 与 KV transfer，不是两机 EP owner 分片。 | **Keep**：用于校验 checkpoint dtype/shape 与量化语义；**Avoid**：不能把 1P1D recipe 当成“两台 DGX Spark 静态 Expert ownership”证据，也不能仅凭 backend 名称替换 Mirage 已冻结的 SM121 AOT artifact。 |
| [SM120/SM121 V4.1 failure #56461](https://github.com/vllm-project/vllm/issues/56461) — **Open** | GB10 在进入 serving 前就会因 SWA 32/64 page geometry 和 ratio-1 indexer `block_kv=128` 对 DeepGEMM SM120 只支持 64 的冲突失败；裁成 ratio-2-only 后才可启动并跑 MXFP4 MoE。 | **Keep**：每个 physical kernel key 在加载大 Package 前做真实 SM121 warmup/admission；**Avoid**：不能用 dummy load、短 endpoint smoke 或“Blackwell 支持”代替完整 40 层 shape 证明。 |
| [V4.1 kernel tracker #56217](https://github.com/vllm-project/vllm/issues/56217) — **Open** | Mega-Gate、Mega-mHC、sparse indexer、DeepSelect、FlashMLA 等仍作为一组持续集成/优化工作推进。 | **Defer**：这些是性能候选，不是静态双机正确性门的前置依赖。 |
| [Mega-Gate #56266](https://github.com/vllm-project/vllm/pull/56266) — **Merged** | fused gate/selection 会复用 metadata，但上游明确只在 `M > 16` 使用，小 M 反而更慢。 | **Defer**：Mirage C2 不为该优化改 Router ABI；等真实较大 bucket profile 后再评估。 |
| [Mega-mHC #56255](https://github.com/vllm-project/vllm/pull/56255) — **Closed，未合入** | 原型曾缺 SM120 与 Engram 支持。 | **Avoid**：未合入、未覆盖目标硬件/子图的原型不能进入双机 evidence chain。 |
| [sparse indexer #56254](https://github.com/vllm-project/vllm/pull/56254) — **Merged**；[DeepSelect #56464](https://github.com/vllm-project/vllm/pull/56464) — **Merged** | 说明 V4.1 的 Router 之外还有独立 sparse-attention selection/index 路径。 | **Keep**：静态 Expert ownership 只切 routed FFN，不把 indexer/candidate/Engram 状态顺手切到 Worker；这些仍由中央 Resident Plan 拥有。 |
| [Engram all-to-all #56435](https://github.com/vllm-project/vllm/pull/56435) — **Open** | PR 要把 sequence-parallel embedding row 分发到 token owner，再恢复 head 顺序；描述中的历史 GPU 验证只到单节点 TP2×DP2，最新 rebase 没有重跑完整 GPU/model。 | **Defer**：首个双机门让 Engram 留在 Head；不要仅因为也叫 all-to-all 就把它并入 Expert transport。 |

## 2. Multi-node EP：保留 placement 语义，不复制对称 collective

vLLM 的[官方 Expert Parallel deployment 文档](https://github.com/vllm-project/vllm/blob/main/docs/serving/expert_parallel_deployment.md)
（**main source，非 PR**）给出了一条成熟但不同的路线：Expert 分散在 EP ranks，
默认 `allgather_reducescatter`；`deepep_high_throughput` 面向多机 Prefill，
`deepep_low_latency` 面向多机 Decode。DeepEP/DeepGEMM、NCCL/NVSHMEM、网络接口、
locked memory 和容器权限都成为部署合同；文档还提醒高吞吐/低延迟模式主要针对
disaggregated serving，混合 workload 未必更好。

[parallel config source](https://github.com/vllm-project/vllm/blob/main/vllm/config/parallel.py)
（**main source，非 PR**）把初始 Expert placement 分成 `linear` 连续范围和
`round_robin`，并解释了 TP 输入在 attention all-reduce 后被复制、EP 可能因此重复
计算/通信，故某些组合需要 sequence-parallel MoE。对 Mirage 的翻译是：

- **Keep** `linear` 的概念：连续 0–191 / 192–383 有利于 manifest 简单、磁盘局部性
  和审计。但真正权威是每层 owner manifest 的完整 key 集与 digest，不是运行时阈值。
- **Avoid** 对称 rank 假设：Head 已有一个中央 TP2 Resident continuation，Worker
  不是另一个完整 attention/Router rank；复制 hidden、top-k IDs、top-k weights 给
  所有 rank，再 reduce-scatter，会传输和同步大量不需要的数据。
- **Defer** DeepEP：只有 point-to-point baseline 在真实两机链路上通过数值与故障门，
  且 trace 证明通信开销值得替换时，才把 DeepEP 放到同一 transport interface 后面。

对应的失败证据必须保留在验收清单中：

| 官方证据与状态 | 上游事实 | Mirage 建议 |
|---|---|---|
| [naive multi-node all-to-all #23448](https://github.com/vllm-project/vllm/issues/23448) — **Closed as not planned** | 两节点 DeepSeek V3 的默认 naive backend 出现 hang/crash；报告同时指出没有 IB 时不能简单切换 PPLX/DeepEP。关闭不表示旧拓扑已被证明正确。 | **Avoid**：首门不以全局 collective 为唯一数据面；必须有 bounded message、deadline、request identity 与明确错误传播。 |
| [PPLX over AWS EFA #27633](https://github.com/vllm-project/vllm/issues/27633) — **Closed as not planned** | 2×p5、16×H100 上 PPLX/NVSHMEM 初始化静默失败，而 all-gather/reduce-scatter 可以运行；当前 vLLM 已移除旧 PPLX backend。 | **Avoid**：不要把 NVSHMEM/IB 拓扑假设写进 Mirage 协议；先验证实际两台 Spark 的链路并保留简单 request/reply baseline。 |
| [DeepEP v2 combine overlap #52744](https://github.com/vllm-project/vllm/issues/52744) — **Closed**；[fix #52781](https://github.com/vllm-project/vllm/pull/52781) — **Merged** | 上游在 2 节点 EP8 GB300 识别出同步 combine 浪费 shared-Expert overlap 窗口，随后合入 event-ordered async finalize；其验证集中在 DeepSeek-R1、GB300/NVLink 与 decode。 | **Defer**：这是已验证的后续优化思路，不是 Mirage C2 correctness gate；首门 shared Expert 在 Head 精确执行一次，待真实链路 profile 后再用独立 receipt 准入 overlap。 |

## 3. All-to-all payload 与 reduction：先固定算术边界

vLLM 的
[modular fused-MoE design](https://github.com/vllm-project/vllm/blob/main/docs/design/fused_moe_modular_kernel.md)
与
[implementation](https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/layers/fused_moe/modular_kernel.py)
（均为 **main source，非 PR**）把 MoE 明确拆成 prepare/dispatch、Expert apply、
finalize/combine。不同 communicator 会产生完全不同的 activation layout：普通连续
`(M,K)`，或按 Expert padding 的 batched layout。top-k weight 与 reduction 可以位于
Expert/finalize 边界的不同一侧，但必须只有一个 owner。

[all-to-all source](https://github.com/vllm-project/vllm/blob/main/vllm/distributed/device_communicators/all2all.py)
（**main source，非 PR**）进一步显示：all-gather/reduce-scatter backend 会 dispatch
hidden、top-k weight 和 top-k ID，再对 hidden 结果 reduce-scatter；DeepEP low-latency
则根据每 rank 最大 token 数、hidden width、EP ranks、global/local Expert 数预分配
RDMA buffer。所有 rank 必须对 capacity 有一致认识。

这些接口给 Mirage 的最重要结论不是“也做 all-to-all”，而是 wire contract 必须完整：

```text
RequestHeader
  protocol/package/model/owner-map/kernel identity
  session_epoch + request_id + generation + layer_id
  token_capacity + row_count + route_count
  activation dtype/layout/shape/byte_count/checksum

Route[row_id, topk_slot, expert_id, router_weight-or-weight-owner]
  + row activation sent once per destination owner

Response
  same identity and epoch
  exact returned route keys + dtype/layout/byte_count/checksum
  or one terminal error; never a partial-success success frame
```

DeepSeek V4.1 的第一版必须把 `router_weight` 作为原始 FP32 bits 发送给 Worker。
每个 owner 按 Expert ID 升序执行其 route subset，在 `weighted_swiglu` 内、down
projection 之前应用原 ordinal 对应的 weight，并累加为 FP32 `[tokens,5120]`
partial。Worker 返回 route echo 与该 partial；Head 将本地 partial 作为 rank0、远端
partial 作为 rank1，严格执行一次现有 `deepseek_v41_add_fp32`。shared Expert 仍在
Head 独立执行并只合入一次。这个边界来自 Mirage 已冻结的真实插件与 layer-0 Oracle，
不是从 vLLM 的通用 MoE finalize 结构推导出来的偏好。

必须拒绝以下模糊情况：

- weight 在两端各乘一次，或两端都以为对方会乘；
- response 只靠数组位置隐含 row/slot，网络重排后仍被接受；
- 同一 row 的重复 Expert、跨 row 的相同 Expert 被错误去重；
- remote 为空时跳过协议完成，或 remote 非空却把 missing route 当零；即使本 owner
  没有 route，也必须显式完成该 layer/step 的 no-work 轮次并生成零 partial；
- timeout 后的旧 response 落入复用 buffer，污染下一 layer/generation；
- batch/route 超过 handshake 的固定 capacity 后仍尝试 launch。

上游已有四个与这条 wire/算术边界直接相关的反例：

| 官方证据与状态 | 上游事实 | Mirage 约束 |
|---|---|---|
| [zero-token rank collective drift #43547](https://github.com/vllm-project/vllm/issues/43547) — **Open** | 某 rank 本步没有 token 时跳过协调，collective 序列逐步漂移，最终死锁。 | 每层、每步都发送 execute 或显式 no-work completion；不能用“没有远端 route 就什么都不做”表达完成。 |
| [unchanged EPLB cycle completion #51791](https://github.com/vllm-project/vllm/issues/51791) — **Open** | 只跳过无变化层会丢失整个异步 cycle 的完成事件。 | work 与 completion 是两个概念；no-work 必须是协议中的真实终态，不伪装成一次传输。 |
| [multi-token scale stride #53338](https://github.com/vllm-project/vllm/issues/53338) — **Open** | `num_tokens>=2` 时忽略 column-major scale stride，随机输入不一定暴露错误。 | C2/C16 用固定 scale/route fixture 验证完整 physical footprint、stride 与 changed-input，不只看 finite/tolerance。 |
| [equivalent route ordering changes MoE output #52525](https://github.com/vllm-project/vllm/issues/52525) — **Open** | 语义等价的 route 排列会改变 kernel 内浮点 reduction 顺序并传播到生成。 | owner 内 Expert ID 顺序、原 ordinal 取 weight、rank0/rank1 FP32 相加顺序全部冻结并做 byte Oracle。 |

## 4. Placement、replication 与 EPLB：静态 ownership 不是常驻 replication

vLLM 的
[EPLB state source](https://github.com/vllm-project/vllm/blob/main/vllm/distributed/eplb/eplb_state.py)
（**main source，非 PR**）区分 logical Expert、redundant Expert、device 上实例化的
physical Expert 和 local physical Expert。所有 rank 必须共同参与统计/重排步骤，
`rebalanced` 状态不一致会让 collective 挂起。

更直接的差异来自
[default loader](https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/model_loader/default_loader.py)
（**main source，非 PR**）：普通 EP 的 weight filter 可以在读盘前跳过非本地 Expert；
但启用 EPLB 时 filter 被关闭，因为 redundant physical slot 未来可能承载任意 logical
Expert，loader 需要看到全部 logical Expert 权重。这证明 EPLB 是“加载并重排
physical slots”的模型，不是 Mirage 的“owner-local NVMe 真相 + bounded demand fault”。

| 官方证据与状态 | 上游事实 | Mirage 建议 |
|---|---|---|
| [sync EPLB hang #38986](https://github.com/vllm-project/vllm/issues/38986) — **Closed** | DP8+EP B200 在 startup profile 重排成功，但第一次真实 serving 重排时 NCCL deadlock。 | **Keep**：验收必须覆盖真实请求期间的路径，startup smoke 不够；**Avoid**：v1 请求期间不重排 owner/weight。 |
| [E8M0 transport bug #51567](https://github.com/vllm-project/vllm/issues/51567) — **Open**；[byte-view fix #51568](https://github.com/vllm-project/vllm/pull/51568) — **Open** | MXFP4 Marlin 的 E8M0 scale 进入 NCCL all-gather 时 dtype 不受支持；修复用 storage-preserving `view(uint8)` 搬精确字节，明确不能用执行数值转换的 `to(uint8)`。PR 的双 H20 测试覆盖 profile 和真实 rearrangement，但尚未合入。 | **Keep**：packed weight、scale、layout descriptor 和 checksum 作为一个不可分割 Expert block；任何传输都按 opaque bytes；**Avoid**：不能在 I/O/网络层做 dtype conversion。v1 更简单：根本不跨机搬权重。 |
| [expert pool #56175](https://github.com/vllm-project/vllm/issues/56175) — **Open，无 upstream PR** | 提议 pinned-CPU weights、共享 GPU bank 与 device LRU，范围限 ModelOpt NVFP4 Marlin，明确不含 EP/DP/SP。 | **Defer**：这是与 ExpertStore 接近的观察对象，不是可直接复用的多机实现或正确性证据。 |
| [expert-granular residency RFC #57794](https://github.com/vllm-project/vllm/issues/57794) — **Open** | 提议根据 EPLB 统计在两个 residency bank 间分 hot/cold Expert；它强调 split 要在 post-load quant repack 后进行，config/scale 也必须和各 bank 一致，否则可能产生看似合理的错误输出。RFC 基于 vLLM throughput/CUDA-graph 目标反对 per-token swap。 | **Keep**：只缓存完整、postprocessed、identity-bound Expert block，请求执行中不改 active bank；**Defer**：adaptive hot/cold 与动态 placement。其性能判断不否定 Mirage 的 correctness-first demand store，因为目标、内存约束和拓扑不同。 |
| [platform-independent EPLB RFC #49702](https://github.com/vllm-project/vllm/issues/49702) — **Open** | 当前 EPLB 仍把 routing、communication、weight movement 和 async execution 与 CUDA 式平台假设耦合。 | **Avoid**：不要把 EPLB 状态机提升成 Mirage 通用 Runtime API；ExpertStore/transport 只消费 Adapter/Package 声明的通用 key、view、lease 与 message contract。 |

Mirage v1 的 ownership invariant 应固定为：每层 384 个 logical routed Expert 恰好出现
一次；两个 owner 各 192；没有 redundant physical owner；Package activation 后 owner
不可变；请求期间只改变 owner 内 bounded Arena 的 resident/fault 状态。ownership 与
residency 是两个字段，不能用“当前缓存在哪”反推“谁有权执行”。

[multithread loader filter bug #48827](https://github.com/vllm-project/vllm/issues/48827)
还证明了 owner 过滤必须发生在读取 tensor bytes **之前**：如果某个 loader 分支漏传
local Expert filter，数值仍正确，但每个 rank 会读全量 Expert，I/O 被放大约 N 倍。
Mirage 当前共享 Package loader 会在创建 `ExpertStorePort` 前准入全量 catalog，因此
首个双机门只能诚实地证明“分布式计算”；要证明 owner-local 存储，后续必须增加
pre-read sparse catalog/admission，而不是在 `ClusterStore` 内读完再丢弃。

## 5. FP4 / DeepGEMM Expert kernel：通信 layout 与 kernel 必须成对准入

[kernel config source](https://github.com/vllm-project/vllm/blob/main/vllm/config/kernel.py)
（**main source，非 PR**）显示 backend 名称本身不代表同一种数值合同：普通
`deep_gemm` 主要是 FP8 block-quantized 路线，FP4 还有 FlashInfer/CUTLASS 路线，
MegaMoE 又是另一套接口；某些 EP Mega backend 可以直接消费 MXFP4 checkpoint。
因此 Mirage 不能记录一个模糊的 `DeepGEMM` 字符串就认为 Expert kernel 可互换。

必须整体准入的 tuple 至少是：

```text
(target SM/build identity,
 activation dtype/layout/shape/stride,
 packed weight layout + scale dtype/layout,
 expert/top-k geometry,
 dispatch/combine mode,
 accumulator/output dtype and reduction order,
 workspace bytes/alignment/lifetime,
 exact native artifact + receipt)
```

| 官方证据与状态 | 上游事实 | Mirage 建议 |
|---|---|---|
| [DeepEP batched-layout × NVFP4 backend gap #46745](https://github.com/vllm-project/vllm/issues/46745) — **Open** | communicator 产生 batched Expert layout 后，NVFP4 kernel 的 activation/quant 语义可能没有可用组合；“通信可用”和“kernel 可用”分别成立仍不足以运行。 | **Keep**：按完整 tuple 做 admission；混合 local/remote route 必须走同一被证明的 physical contract。**Avoid**：运行时 backend auto-fallback。 |
| [missing per-Expert scale → NaN #45212](https://github.com/vllm-project/vllm/issues/45212) — **Open** | 缺少某些 Expert 的 `input_scale` 时槽位保留为零，取倒数后变成 `inf`，表现成 prompt-dependent NaN；loader 没有及早拒绝。 | **Keep**：Build/activation 对每个 Expert 的全部 scale 做 complete-set、非零、finite、shape、owner 和 checksum 检查；缺一项就在 launch 前失败。 |
| [SM120 NVFP4 + EP failure #32826](https://github.com/vllm-project/vllm/issues/32826) — **Closed as not planned** | SM120 环境曾同时遇到缺 CUDA header/JIT 和 CUTLASS kernel initialization failure。 | **Avoid**：不在线 JIT、不因架构同属 Blackwell 就复用别的 cubin；只接受 Mirage 已冻结并在真实 GB10/SM121 上通过的 AOT artifact。 |
| [V4.1 GB10 geometry #56461](https://github.com/vllm-project/vllm/issues/56461) — **Open** | 同一模型里 ratio-1/ratio-2/SWA 的物理 page/block geometry 不同，错误的一个全局常量会在 warmup 失败。 | **Keep**：每层 Plan 发出自己的 physical key；双机 handshake 还要比较两端 kernel table/receipt digest，不能只比较模型名。 |
| [DSV4 SM12x metadata/launch split #53635](https://github.com/vllm-project/vllm/issues/53635) — **Open** | 只禁止不支持的 metadata 构建、却仍执行 launch，会把早期 assert 变成延迟的 illegal memory access。 | **Keep**：Activation 必须对 capability、metadata、workspace、entry resolve 与 launch 整条路径一次性准入；任一不满足就拒绝，不能半启用。 |
| [Mega-Gate #56266](https://github.com/vllm-project/vllm/pull/56266) — **Merged** 与 [Mega-mHC #56255](https://github.com/vllm-project/vllm/pull/56255) — **Closed，未合入** | 新 fused kernel 的有效 batch 区间和硬件/Engram 覆盖并不一致。 | **Defer**：先保持当前 C2 精确 FP4 Expert 与中央 mHC 路径；每种 fused 替代都需要自己的 shape、workspace、changed-input 与完整输出 receipt。 |

## 6. Distributed failure 与 lifecycle：检测不是恢复

vLLM `main` 的
[parallel config](https://github.com/vllm-project/vllm/blob/main/vllm/config/parallel.py)、
[all-to-all implementation](https://github.com/vllm-project/vllm/blob/main/vllm/distributed/device_communicators/all2all.py)
和
[async fault handling](https://github.com/vllm-project/vllm/blob/main/vllm/v1/worker/gpu/async_utils.py)
（均为 **main source，非 PR**）已经出现可选 fault-tolerance 配置、DeepEP shrink/
active-mask 查询，以及 dispatch/combine 发现 peer fault 后抛错。该能力默认关闭，
受 backend 和 server 配置限制；它证明“先检测并阻止 corrupted output”是正确方向，
不证明任意 communicator、EPLB 或整台 rank 死亡都能自动恢复。

| 官方证据与状态 | 上游事实 | Mirage 建议 |
|---|---|---|
| [DeepEP all-to-all fault tolerance #43637](https://github.com/vllm-project/vllm/pull/43637) — **Merged** | 特定 all-to-all backend 可以报告 peer fault/active mask，避免继续使用损坏结果。 | **Keep**：错误必须成为 terminal request/session error，不能把缺失 partial 当零；**Defer**：自动 shrink 后继续生成，直到 Mirage 有新的 topology/Oracle/Package identity。 |
| [routed-Expert capture RFC #38079](https://github.com/vllm-project/vllm/issues/38079) — **Closed**；[implementation #39568](https://github.com/vllm-project/vllm/pull/39568) — **Merged** | 旧 shm/flock 与每步 GPU→CPU 同步会阻塞 EngineCore 并放大跨节点 collective timeout；合入方案把每 batch 快照随 ModelRunnerOutput 传递，用 pinned async copy，并处理 abort/preemption/slot reuse。 | **Keep**：route telemetry 不能在热路径引入全局锁或阻塞控制面；每个请求/epoch 的 payload immutable，slot 复用前等待 completion。 |
| [unplanned-rank failure/EPLB #39942](https://github.com/vllm-project/vllm/issues/39942) — **Closed as not planned** | 任一 rank 在 collective 前死亡仍可令 EPLB collective hang；计划内 elastic rank 变化不等于意外故障恢复。 | **Keep**：所有网络操作有 deadline，Head 有 owner heartbeat/readiness；**Avoid**：不依赖无界 collective timeout。 |
| [fault-tolerant EPLB proposal #40567](https://github.com/vllm-project/vllm/issues/40567) — **Closed as not planned** | 提案指出 NCCL/Gloo control-plane collective 可能被 rank failure poison，建议 store heartbeat/timeout，但没有落地。 | **Defer**：v1 只做可证明的 fail-fast/restart，不声称自动恢复或降级服务。 |
| [EPLB source-rank loss #41204](https://github.com/vllm-project/vllm/issues/41204) — **Closed as not planned** | EPLB weight movement 假设 source rank 活着；host/NIXL backup 只是提案，没有第二权重来源的已合入实现。 | **Avoid**：不能在 owner 掉线后从错误节点猜一个 Expert 或继续重归一化；**Defer**：replica/backup 直到有不可变第二 artifact 和确定性恢复 Oracle。 |
| [NIXL EPLB communicator #45013](https://github.com/vllm-project/vllm/pull/45013) — **Merged** | elastic group 替换前必须 drain pending async transfer，并等待所有 layer；延迟 remote setup 用来避免初始化 deadlock。 | **Keep**：任何未来 owner-map/session-epoch 变化前先停止接收、drain 全部 in-flight、销毁旧连接，再发布新 epoch；v1 请求期间根本不改 ownership。 |
| [serving-time EPLB hang #38986](https://github.com/vllm-project/vllm/issues/38986) — **Closed** | startup profile 成功仍可能在真实 serving 的第一次 rearrangement hang。 | **Keep**：故障测试必须在真实 C2 layer execution 中注入，不能只测进程启动和 ping。 |

对 Mirage v1，推荐的失败语义是：

- Head/Worker 只有完成 identity handshake 才进入 Ready；任一 digest/capacity 不同即拒绝。
- 每条 request 绑定 `session_epoch + request_id + generation + layer_id`。duplicate 可幂等
  返回同一完成结果或明确拒绝；旧 epoch、未来 layer、越界 route 一律拒绝。
- timeout/EOF/短包/checksum 错误后，本 generation 不做任何 FFN accumulation；session
  被 poison 或显式 reset。迟到结果只可丢弃，不能落入已复用 workspace。
- Worker 重启产生新 epoch；Head 必须 drain/取消旧请求并重新 handshake。不能沿用旧
  CUDA pointer、Arena lease、FD 或 warmed-residency 假设。
- v1 不做 degraded serving。owner 不可用时立即失败，不把 top-6 改成 top-5、不重新
  softmax、不在 Head 临时加载 Worker Expert。

## 7. 最小双机协议与验收门

### 7.1 数据流

```text
Head: central TP2 Resident + Router + local ExpertStore + shared Expert
  1. Router produces exact top-6 per row.
  2. Validate all 12 C2 routes; partition by immutable owner manifest.
  3. Send remote ordinal/expert/FP32-weight bits plus each row activation once.
  4. Execute local owner subset through Head's bounded ExpertStore and form rank0 FP32 partial.

Worker: remote owner Package + bounded ExpertStore + admitted FP4 kernel
  5. Validate identity/epoch/layer/row/route and that every expert is locally owned.
  6. Fault missing blocks, execute routes in canonical Expert-ID order, apply weights before
     down projection, and return route echo plus rank1 FP32 partial. Empty work still completes.

Head:
  7. Require the exact requested key set once each and validate the full partial payload.
  8. Execute exactly one rank0 += rank1 FP32 add per row, including rank1=zero.
  9. Add shared Expert exactly once; continue the central Resident graph.
```

一次 row 同时命中同一 owner 的多个 Expert 时，activation 可在 wire 上只发一次并附
route list；这是 byte-level coalescing，不改变逐 route 算术。跨 row 重复 Expert 只可
共享 immutable weight lease，不能合并两个 row 的输出或 route identity。

### 7.2 必须通过的 correctness tests

1. **Manifest closure**：40 层逐层验证 Expert 0–383 恰好一个 owner、192/192、无重复/
   空洞；两端 owner-map digest、model revision、Package root、kernel/quant/ABI 一致。
2. **C1/C2 exact route**：先用现有 layer-0 C1 rank0/rank1/final partial Oracle；随后
   C2 覆盖同一 Expert 跨两 row 重复、同一 row 的 local+remote 混合、all-local、
   all-remote、remote-empty；route key 与官方 Oracle 完整相等，不只比较最终 token。
3. **Reduction ownership**：证明 router weight 只应用一次、shared Expert 只执行/
   相加一次、owner 内 Expert-ID 顺序与最终 rank0/rank1 accumulation 顺序固定；最终
   每层 hidden、final hidden、logits 与 greedy token 对冻结 Oracle 精确一致。
4. **Wire adversarial**：row/slot/expert 重排、duplicate、missing、extra、越界 ID、
   wrong owner、错误 dtype/shape/byte count/checksum、截断 frame、超过 capacity 均在
   CUDA launch 和 accumulation 前 fail closed。
5. **Demand-store behavior**：cold run 只 fault 实际命中的 owner-local blocks；warm
   replay 新增文件读取为零；网络抓取证明无 Expert weight/scale bytes；Arena、host
   staging、socket buffers 均不随请求数无界增长。
6. **Kernel state completeness**：每个 selected Expert 的 packed weight 和全部 scale
   同时存在、非零/finite、layout/stride/offset/checksum 正确；两端真实 SM121 launch、
   memcheck 和 changed-input test 通过。

### 7.3 必须通过的 lifecycle tests

1. Worker 未启动、握手中退出、identity 不同、ready 后但 layer 前退出。
2. Worker 在 Expert fault、kernel execution、response body 各阶段退出；Head 有界时间
   返回错误，且该 layer 没有部分 accumulation。
3. response timeout 后迟到、duplicate response、上一 generation/epoch response；全部
   不得写入复用 buffer。
4. Worker 单独重启、Head 单独重启、两端同时重启；每次都建立新 epoch，并从不可变
   Package/FD/Arena 状态重新绑定。
5. cold → warm → reset → replay 与 fresh-process replay；输出逐字节相同，reset 不继承
   旧 route、lease、completion 或 socket frame。
6. 双机真实执行期间断开网络，而非只在 startup/healthcheck 阶段注入故障。

### 7.4 正确性通过后再看的性能指标

- 每层 request/response bytes、RTT、serialization、remote kernel、local/remote fault
  时间分别计量；不要只报端到端 token/s。
- 记录每 row 的 local/remote route 数与跨 row Expert reuse，判断先做 activation
  coalescing、grouped Expert kernel、通信/计算 overlap，还是更大 prompt bucket。
- 对比同一 C2/C16 Oracle 的 sequential central baseline；任何优化先保持完全相同的
  Package、route 与算术边界。
- 只有 point-to-point 已是主要瓶颈且实际网络/driver/NCCL/DeepEP 组合通过独立
  failure test，才试 DeepEP。动态 EPLB、redundant Expert、elastic shrink 和自适应
  residency 都是后续独立 feature，不与第一版静态 ownership 一起上线。

## 最终 Keep / Avoid / Defer 清单

**Keep**

- 每层静态连续 192/192 unique ownership，以完整 manifest/digest 为权威。
- 明确 dispatch → owner compute → combine seam；wire 上携带完整 identity、bounds、
  route keys、dtype/layout/bytes/checksum。
- DeepSeek owner 内按已冻结顺序应用 weight 并形成 FP32 partial；Head 只做一次
  rank0/rank1 add，shared Expert 仍独立执行一次。
- owner-local bounded ExpertStore；packed weight、scale、descriptor 作为 opaque、不可分割
  block；无在线 JIT/repack/dtype conversion。
- deadline、epoch、fail-closed、drain-before-change；检测到 peer fault 后绝不发布部分输出。
- C2 exact、cold/warm、fresh-process、memcheck 与真实 serving 中故障注入。

**Avoid**

- 把 vLLM 常驻 EP/EPLB 当成 Mirage demand paging 的实现模板。
- 首门全局 all-gather/reduce-scatter、DeepEP/NVSHMEM 硬依赖或 runtime backend auto。
- 请求期间移动权重、重排 ownership、增加 replica，或在失败后补零/重归一化/换 owner。
- 用“V4.1 已支持”“Blackwell recipe 可跑”代替 GB10/SM121、两节点、全 40 层证据。
- 模糊 `DeepGEMM` 名称、startup smoke、同 greedy token 或 finite output 代替精确 receipt。

**Defer**

- DeepEP high-throughput/low-latency、grouped Expert kernel、combine/shared overlap。
- EPLB、adaptive placement、redundant Expert、expert pool/hot-cold residency。
- elastic shrink、自动恢复、备份 owner 与 degraded serving。
- Mega-Gate/Mega-mHC 等 fused 优化和更大 prompt bucket；先完成静态双机 C2 gate。
