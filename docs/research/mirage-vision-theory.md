# Mirage 愿景的数学与工程论证

日期：2026-09-06。分析对象是当前工作区，包含未提交内容。

**判断：支持“以有限内存精确执行超出内存容量的 MoE”这一愿景；它有条件性的正确性证明和很强的容量依据。“同时获得流畅交互速度”仍取决于真实路由复用、存储吞吐、算子和调度，现有单层结果不足以证明。**

这份文档区分数学推导、仓库实验和工程假设。数学推导不是对 C++/CUDA 程序的形式化验证；下文的吞吐数字是条件上界，不能当作完整 753B 模型的实测性能。外部一手资料另见 [理论依据核查](expert-virtual-memory-theory-sources.md)。

关于当前实现是否已接近性能最优，见 [架构与读盘策略审查](runtime-io-optimality-review.md)。

## 1. 项目实际在做什么

Mirage 的核心是一个针对 MoE 的显式虚拟内存系统：Resident Core 推进模型状态；真实 Target Router 决定 Expert；缺失的 Expert 从持久 Block Store 进入有界 Arena；Kernel 通过持有 Lease 的 Block 执行。预测器只请求提前加载。[愿景](../../README.md)、[Exact-first ADR](../adr/0001-exact-expert-virtual-memory-first.md)

其工程边界有三层：

| 层 | 职责 | 核心义务 |
|---|---|---|
| Offline Compiler | 把 checkpoint 编译为绑定模型、精度、SM、Kernel ABI 的 Execution Package | 编译后的 operand 与声明的数值参考语义一致 |
| PackageRuntime | 管理 Expert 身份、I/O、Arena、generation、Lease | 返回正确且执行期间不会被覆盖的 Block |
| ModelRuntime / Plugins | 执行 Resident 图、真实 Router、Expert 和会话状态更新 | 保持算子、依赖、路由、归约与状态语义 |

Source Owner Pack 只是物理重排，Execution Package 才是可直接执行的边界。这一划分把重复的权重重建与重排移到离线，而把在线路径约束为读取、发布和执行。Compiler/Plugin 的共同证明义务是：对约定输入域，\(K_{\rm ABI}(x;C_{\rm ABI}(W))=E_{\rm reference}(x;W)\)。权重文件 hash 一致只能证明内容身份，不能独自证明这个算子等式。[架构](../architecture.md)、[Package 格式](../execution-package-format.md)

## 2. 定理一：只改变权重驻留位置，可以保持模型语义

令 \(s\) 包含 hidden state、KV/cache、位置以及采样时的 RNG 状态。一层 MoE 的核心计算可写为：

\[
S_l(s)=\operatorname{TopK}(R_l(s)),\qquad
y_l=\sum_{e\in S_l(s)}g_{l,e}(s)E_{l,e}(x_l;W_{l,e}).
\]

其前后还有 Resident 运算、shared Expert 和状态更新。权重的存储地址不是模型函数的参数。

固定参考实现及其数值策略，假设：

1. 每个 \((l,e)\) 总是映射到同一 Target revision 的正确编译字节；没有改变权重精度来替代 Target。
2. 输入、Resident 运算、Router、Expert 运算、归约顺序及状态更新均与参考一致；要求逐位一致时，还须固定相关浮点执行行为与 tie-breaking。
3. `acquire` 只交付完整、可见、身份匹配的 Block；读失败或校验失败不允许继续用替代 Expert 计算。
4. Lease 覆盖 GPU 实际执行期间；Kernel 完成前，slot 不得被淘汰或覆盖。
5. 预测器只修改加载时序和驻留集合，不修改模型状态、实际路由或输出。

**证明。** 把虚拟内存实现的完整状态映射到模型状态的函数记为 \(\pi\)，它忽略缓存、slot 和 I/O 队列。一次 fault、prefetch 或 eviction 不改变模型状态，因此：

\[
\pi(v_{i+1})=\pi(v_i).
\]

一次真正的算子执行因上述假设，与参考执行同一步模型状态转移。初始状态相同，归纳可得每层、每个 token 的模型状态相同。Fault 只是插入若干等待步骤；如果执行完成，最终输出相同。预测命中率没有出现在证明中，因此 **0% 预测召回也不会迫使系统采用近似结果**。

源码中，generation 与 pin 检查对应条件 3/4；ModelRuntime 在 routed launch 后等待 completion，再释放 Lease。[Arena](../../runtime/src/arena.cpp)、[acquire 与发布](../../runtime/src/package_runtime.cpp)、[执行与完成等待](../../runtime/modules/model_runtime/model_runtime.cpp)

这里证明的是一个条件性的语义保持命题。还需另证“能完成”：存储可用、I/O 最终返回、资源准入可满足、调度不会让 demand 饥饿。当前 `prefetch` 与 `acquire` 共用有界 Demand context，loading slot 不可淘汰，资源不足会报错。因此未来异步预测调度必须保留 demand 所需容量、限制预取或等待可回收资源；仅有“预测不改 Router”不能推出任意并发条件下请求必然成功。[当前实现](../../runtime/src/package_runtime.cpp)

### 数值精确是额外的证明义务

浮点加法不满足结合律。相同权重、相同数学公式，用不同 reduction、FMA、量化或 Kernel 策略，结果仍可能不同。[NVIDIA 浮点说明](https://docs.nvidia.com/cuda/floating-point/index.html)

设一层实际用于选 Top-k 的分数为 \(z\)，另一实现的误差满足 \(\|\hat z-z\|_\infty\le\epsilon\)。若排序边界间隔

\[
\Delta=z_{(k)}-z_{(k+1)}>2\epsilon,
\]

则选中集合保持不变：任意已选分数下降至多 \(\epsilon\)，未选分数上升至多 \(\epsilon\)，两者仍不能交换。若没有 margin 条件，小误差也可能改变路由；logits 的 argmax 同理。

所以高 cosine、低 RMSE、Router 权重 hash 相同，都不能单独证明所有输入的 route 或生成 token 相同。必须分别验证：存储切换等价、算子数值等价、完整状态轨迹等价。官方 FP8 与 BF16 各自匹配各自参考；二者不必输出相同。[当前验收计划](../plans/glm53-753b-exact-mode.md)

## 3. 定理二：容量由同时存活的工作集决定

定义：\(R\) 为编译后的 Resident operand，\(K(T)\) 为上下文/会话状态，\(A\) 为 Expert Arena，\(W\) 为其他同时存活的激活与 workspace，\(I\) 为独立 I/O staging，\(H\) 为元数据和系统预留。

在所有分配均按该预算有界、没有隐藏全量副本的条件下，一个充分的物理容量条件是：

\[
R+K(T)+A+W+I+H\le M_{\rm physical}.
\]

单会话逐层调度、一次获取整个 Top-k 时，还须满足：

\[
A\ge\max_l\sum_{e\in S_l}b_{l,e}.
\]

然后可以构造一个执行：算 Resident 和 Router；释放此前已完成的 Lease；淘汰无用 Block；加载当前 Top-k；计算；重复。因此**权重 payload 的内存要求可以依赖单步工作集，而不依赖全部 Expert 权重之和**。Page Table 等元数据仍随 Expert 数量增长，不能声称总内存严格与模型规模无关。

若未来改为逐 Expert 执行并保持所需归约语义，Arena 下界还能减小。但当前 `acquire(Top-8)` 合同需要容纳整个 demand，不能拿单 Expert 的理论下界替代当前实现要求。多会话则须对所有同时 pinned/loading 的 Block 做准入。

### 代入项目的 753B FP8 数据

| 项目 | 数值 | 证据边界 |
|---|---:|---|
| Routed 层 / 每层 Expert / Top-k | 75 / 256 / 8 | 本地固定快照审计 |
| 主图 routed source bytes | 724,952,678,400 B | 不含 MTP |
| 主图 Resident source bytes | 20,631,829,056 B | checkpoint 字节，不是最终分配 |
| 编译后的 Resident operand 总量 | 21,909,778,432 B，约 20.41 GiB | 当前结构 Plan；未完成全模型物理验收 |
| 单个编译 Expert Block | 38,043,648 B | 已有实际 Block 对齐证据 |
| 当前 Top-8 Arena 最小 payload | 304,349,184 B，约 290.25 MiB | 未包含其他运行开销 |
| 全部 19,200 个编译 Expert payload | 730,438,041,600 B，约 680.27 GiB | 由固定 block 大小推导，非完整 Build 完成声明 |

来源：[FP8 审计](../../reports/glm53-753b-fp8-inspection.json)、[当前结构 Plan](../../reports/glm53-753b-dense-workspace-model-plan-contracts.json)、[实际 Expert ABI](../execution-package-format.md)。本次公开网站核查没有重新确认 pinned revision 的全部 shard 字节，精确字节账本以这些本地收据为依据。

主图 source 权重中 routed Experts 占 \(724.953/(724.953+20.632)\approx97.23\%\)。这证明该 Target 的分区很适合 Expert 虚拟化：可换出的部分很大，必须常驻的部分相对小。

若选 64 GiB Arena，则它加上约 20.41 GiB Resident operand 后，在项目 96 GiB Runtime 分配上限内，还留下约 11.59 GiB 给其他 Runtime 开销；OS 预留在该 Runtime 上限之外另计。这是容量预算空间，并非已经实测整个模型峰值通过。

DGX Spark 的 CPU/GPU 共享物理内存，不能把 Host 和 CUDA 副本当成两个互不相干的容量池，也不能把同一个 mapped Arena 计算两次。[NVIDIA UMA 说明](https://docs.nvidia.com/dgx/dgx-spark-porting-guide/overview.html)

### 长上下文会与 Expert 缓存争容量

旧图谱按 BF16 估算每 position 95,232 B，1,048,576 positions 为 93 GiB。当前 Adapter 的 native cache ABI 已改为：

\[
K_{\rm cache}(T)=64\lceil T/64\rceil(78\times656+21\times132)
=64\lceil T/64\rceil\times53{,}940\ \mathrm B.
\]

1M positions 的 cache payload 约 **52.68 GiB**，还需加其他会话状态、随长度变化的 RoPE/工作区等。不能把旧 93 GiB 当作当前 Plan 的必需缓存，也不能仅凭 52.68 GiB 便宣称 1M 全流程可用。固定 64 GiB Arena 与该缓存和 Resident operand 的和已经超过 96 GiB，需要重新分配预算。此外，当前 Adapter 仅为两页×64 的 native selector specialization 提供经过测量的 workspace；其他容量没有可接受的该 Plugin 执行契约。上述 1M 数字只是结构容量外推，缩小 Arena 也不能直接使当前 Runtime 支持 1M。[当前 Adapter 公式与限制](../../src/mirage/adapters/glm_moe_dsa_plan.py)、[历史 BF16 估算](glm53-753b-full-model-graph.md)

## 4. 定理三：稀疏计算不能消除必须读取的字节

对一段稳态运行，令 \(D\) 为每输出 token 平均实际读取的存储字节，\(B\) 为该负载能持续得到的存储吞吐，则由字节守恒：

\[
r_{\rm tokens/s}\le\frac{B}{D}.
\]

并行 I/O、CUDA Graph、预测和更多线程都不能违反这个不等式。它们可以让系统更接近上界、改变读量或把等待移出局部关键路径。单次请求若使用了提前读好的权重，则可有更低的可见延迟；此前的 I/O 时间必须计入总体资源消耗。

这是对存储层的带宽上界推导，与 Roofline 用数据搬运限制可达性能的思路一致；计算量、内存流量、网络和图依赖也各自给出约束，完整性能受这些约束共同限制。[Roofline 作者所在 Berkeley Lab 的说明](https://amcr.lbl.gov/departments/computer-science-department/ppan/roofline-performance-model/)

### 当前 Target 的冷读取量

每个 token 经过 \(75\times8=600\) 个不同 layer/Expert Key。按最终可执行 Block，而非 source Block 计算：

\[
D_0=75\times8\times38{,}043{,}648
=22{,}826{,}188{,}800\ \mathrm B
\approx22.826\ \mathrm{GB/token}.
\]

历史 Flash 单层实验读取 201,392,128 B 的 p50 为 13.87065 ms，对应 14.5193 GB/s。这里 **13.87 ms 是报告的 `io.p50_ms`**；它不是完整 753B 一层或一个 token 的时间。另一个代表样本的 `cold_exposed_ms_total` 为 15.6228 ms，包含该实验层的更多开销。[配对 I/O 报告](../../reports/package-runtime-v1-real-top8-paired.json)、[单层样本](../../reports/package-runtime-v1-layer.json)

**条件外推：若 753B 工作负载能持续获得同样 14.5193 GB/s 带宽**，零缓存复用的平均存储服务需求为：

\[
D_0/B\approx1.572\ \mathrm{s/token},\qquad
r\le0.636\ \mathrm{token/s}.
\]

空缓存、没有提前读取的单 token 执行也至少要支付这段读取时间。这个外推还没有支付 Resident/Expert 计算、路由依赖、调度和网络开销；实测小范围带宽也不是长期介质带宽的数学保证。完整 Build 更大的访问范围、持续读时长及 UMA 争用都需要重新测量。

### 想达到目标速度，必须省掉多少物理 I/O

令 \(h\) 为需要的 Expert 字节中，**通过缓存复用而不需要新磁盘读取**的比例；\(w\ge0\) 为每 token 误预取、重复加载等额外读量。在没有额外读放大的理想条件下：

\[
D=(1-h)D_0+w,\qquad
r\le\frac{B}{(1-h)D_0+w}.
\]

以下先取 \(w=0\)：

| 无需新读取的字节复用率 \(h\) | 平均 I/O 服务时间 | 仅存储给出的吞吐上界 |
|---:|---:|---:|
| 0% | 1.572 s/token | 0.636 token/s |
| 50% | 0.786 s/token | 1.272 token/s |
| 80% | 0.314 s/token | 3.180 token/s |
| 90% | 0.157 s/token | 6.361 token/s |
| 95% | 0.079 s/token | 12.722 token/s |

反解一个示例目标 \(r_*\)：

\[
h\ge\max\left(0,1-\frac{B}{r_*D_0}\right).
\]

| 示例目标，不是新增项目验收门 | 必要字节复用率 |
|---:|---:|
| 1 token/s | 至少 36.39% |
| 2 token/s | 至少 68.20% |
| 5 token/s | 至少 87.28% |
| 10 token/s | 至少 93.64% |

这些只是必要条件。不能重叠的计算与调度开销、I/O 资源争用会提高实际要求；计算也可能形成独立瓶颈。若计算完全被 I/O 遮盖且不争用资源，则不一定提高上述复用率门槛。若实测路由达不到目标所需读量，继续微调 I/O 提交路径无法弥补差距；应评估缓存策略、批处理、更多独立存储带宽，或重新选择目标速度。

![给定带宽下的理论存储吞吐上界，非完整模型实测](figures/mirage-io-ceiling.png)

## 5. 预测准确、缓存复用和按时就绪是三件事

**预测可以消除 demand 时的等待，但不自动减少磁盘工作量。** 一个 Expert 虽然在使用时 ready，若刚由预取从 NVMe 读入，这次读仍必须算入 \(D\)，不能直接记为上节的 \(h\)。

设一个预取任务要读 \(b_i\) 字节，可用提前量为 \(\delta_i\)，至少需要 \(b_i/B\le\delta_i\)；有排队、提交和发布开销时条件更严格。对任意时间区间，该区间内必须完成且无法移到区间外的读量也不能超过 \(B\Delta t\)。已读入而未使用的权重同时必须装进 Arena。这些是必要条件，不能单凭预测 recall 宣称满足 deadline。

下一层真实 Router 依赖当前层输出，连续生成的下一 token 也依赖当前 token 的结果。因此跨层、跨 token 的可用提前量不是无限的；没有预测时，当前 demand fallback 会暴露这种依赖链。

数学上也无法从“每 token 只选 8/256”推出高缓存命中：

- 若每层连续 token 总选同样 8 个 Expert，整个重复工作集只有 600 块，约 21.26 GiB；充分预热后 64 GiB Arena 可以全部保留。
- 若各层跨 token 独立均匀选择，在固定逐层 cache 配额、没有额外预读的基线下，\(h=\sum_l c_l/(75\times256)\)。64 GiB 只能容纳 1,806 块，对应约 9.41% 的平均命中。这是特定分布/策略的对照模型，不是所有动态策略的通用上界。
- 若访问循环的工作集大于 cache，LRU 甚至可能持续抖动。模型的 Top-k 稀疏结构本身不排除这样的访问模式。

此外，假设 600 次 Expert 需求的按时就绪事件独立，每次 ready 概率为 \(q\)，则整 token 完全不发生等待的概率为 \(q^{600}\)。\(q=99\%\) 时仅约 0.24%。真实事件通常相关，这个例子说明微平均 recall 不能替代整个请求的尾延迟；不是对真实 GLM 路由的概率预测。

Exact Mode 下，低 `full_path_coverage` 也不等于项目失败：缺失能够正确补齐时，产品取舍应由实际 bytes/token、暴露等待、p95 token 间隔等决定。[已有 coverage 定义](../metrics.md)

当前 simulator 对 group 内 Expert 做集合 union，然后按预算选择；它没有模拟跨组缓存状态、I/O 队列和完成 deadline。因此容量/coverage 曲线不能直接给出上述实际 \(h\) 或 tokens/s。[Simulator 源码](../../src/mirage/simulator.py)

## 6. Prefill 的 union 饱和，不代表每 token 都要读全层

为说明数量级，假设每个 token 独立均匀地从 \(N\) 个 Expert 中选择 \(k\) 个。对 \(n\) 个 token，一层的期望 unique Expert 数为：

\[
\mathbb E[U_n]=N\left[1-(1-k/N)^n\right].
\]

推导：单个 Expert 未被一次 token 选中的概率为 \(1-k/N\)，连续 \(n\) 次未选中为其 \(n\) 次方；对 \(N\) 个 indicator 求期望即可，不要求同一 token 内的各 Expert 独立。

代入 \(N=256,k=8\)：

| 一个 prefill slice 的 token 数 | 期望 Expert union | 若每块仅加载一次，摊到每 token 的 Expert 读取数 |
|---:|---:|---:|
| 8 | 57.42 | 7.18 |
| 32 | 163.31 | 5.10 |
| 128 | 251.60 | 1.97 |
| 1,024 | 约 256 | 约 0.25 |

因此 request union 接近全模型，只能反驳“整请求 Expert 一次全部驻留”的策略。按层、按 slice 路由后按 Expert 聚合 token，可以重复使用一次读取的权重。其代价是保存更多 activation、处理批量计算和延迟；反复切很小的 slice 又会增加重复读取。最后一列是聚合调度的理想读量，**不是当前 batch-1 ModelRuntime 已实现的性能**。[Prefill/decode 架构方向](../architecture.md)

## 7. 两台机器的合理边界：让计算靠近 Expert 权重

对 hidden size 6,144 的 BF16 activation，一次输入加一次输出为：

\[
2\times6{,}144\times2=24{,}576\ \mathrm B.
\]

单个 Expert Block 为 38,043,648 B，是它的 **1,548 倍**。所以权重固定在 owner，传 activation/result 在数据规模上有明确依据。若多 Expert 共享输入还可以合并传输，但归约位置和顺序必须满足所选数值参考。[本地维度](../../reports/glm53-753b-fp8-graph.json)、[Expert ABI](../execution-package-format.md)

第 \(l\) 层的 I/O 完成时间至少受最忙 owner 约束：

\[
T_{l,\rm IO}\ge\max_j D_{l,j}/B_j.
\]

两节点只有在独立存储、实际路由负载均衡且传输与协调开销足够小时，才能接近两倍存储吞吐。两份 owner pack 在同一 NVMe 上不等于两份带宽；按 Expert 字节数平衡 ownership 也不证明每个 Top-8 都 4:4。比如同速磁盘、相同 Block 大小、全部 cold miss 且没有提前 I/O 的 6:2 路由，相对单盘读 8 块，该层存储服务时间的加速上限为 \(8/6\approx1.33\) 倍。存在缓存命中时，应比较各 owner 的实际 miss bytes，不能仅看 route 数量。

此外，按 owner 先合并部分结果会改变浮点 reduction tree；若承诺位级一致，必须保持约定归约语义。网络正确传回 activation 本身不能替代这项检查。

## 8. 当前工程证据证明到了哪里

| 命题 | 现有证据 | 能作出的结论 |
|---|---|---|
| Fault/hit/eviction 能保持同一层的结果 | 历史 Flash 真 Router 单层 cold/warm/resident 等价 | 有实际闭环；不能外推完整 753B |
| Arena 和 I/O 状态能有界 | generation/Lease/回滚；10,000 次 stress 无新增 RSS 页 | 有边界内压力证据；不是任意并发的形式化证明 |
| I/O 优化有收益 | 120 对配对试验，16.791 → 13.871 ms | 17.39% 改善；原 20% 相对门未通过，已由 owner 接受修订 |
| 753B Source 能编译为正确 operand | 实际 Expert Block 与若干 Resident/operator native gates | 编译和 Kernel 子问题已有强证据 |
| 完整 753B Mirage 能连续精确生成 | 当前工作计划仍在完成 0/3/6 代表层和相关门槛 | 尚未完成 |
| 预测提高目标 workload 的最终吞吐 | 目前主要是 correspondence/coverage 工具 | 尚需真正带时序和 I/O 的测量 |

来源：[单层验收](../experiments/package-runtime-v1.md)、[stress 收据](../../reports/package-runtime-v1-stress.json)、[当前 native workplan](../plans/glm53-753b-native-execution-workplan.md)。历史 layer-streamed vLLM 完整参考是数值基准，不是 Mirage 完整 Runtime 的验收替代品。

工程上支持现有优先级：冻结一致参考 → 真实 Package/ModelRuntime 代表层 → 全图及连续 token → 全部资源与性能测量 → 再评价预测/分布式。无需为这份理论分析改变现有验收门或扩建另一套 Runtime。

## 9. 如何把愿景变为可证伪的工程结论

在已有完整正确性门通过之后，最有判别力的是一组固定权重、精度、输入和数值参考的实验：

1. **语义对照：** 同一 Mirage 数值实现，在全驻留/小 Arena/强制 fault 条件下比较 route、逐层状态、KV、logits、token；再独立与固定官方参考比较。
2. **峰值预算：** 对 Resident、Arena、KV、workspace、I/O、metadata 和系统预留做完整峰值账本；覆盖 eviction、取消、失败和最长验收窗口。
3. **读量与吞吐：** 对连续生成记录实际 storage bytes/token、缓存复用、预取浪费、完成 deadline 和 p50/p95；报告冷启动、prefill、decode 与总时长。
4. **策略对照：** demand-only、实际 cache、离线知道未来的策略、可实现预测器，在相同预算下比较。若连基于已证明最小读量和乐观带宽的性能上界都达不到目标，就可排除该条件下的目标速度；单个未经证明最优的离线策略失败，不能作这种断言。理想条件通过而实际策略不通过，则说明还有策略空间需要检验。
5. **第二个模型家族：** 用同一 Runtime 承接不同 Adapter/Plugin，证明接口抽象确实复用。通过单一 GLM 不能独自证明通用性。

这些是未来实验的判别原则，不要求在当前代表层 scope lock 之外立即实现。

建议长期以这句话表达愿景：

> **在明确的内存预算和数值契约下，让超出物理内存容量的 MoE 保持 Target 语义执行，并用实际路由复用、I/O 调度和 Expert ownership，把性能推进到可测量的硬件边界。**

它的价值由“可执行容量、语义透明、资源可控、实际性能”共同决定。数学支持前两项的条件性设计；工程验收负责证明实现满足条件；市场价值与普遍速度优势不能由这些定理代替。

## 10. 复算与本次验证范围

以下只用 Python 标准库，可复算上文关键数字。\(B\) 来自历史 Flash I/O 配对报告，使用它外推 753B 是显式假设。

```python
import json
from pathlib import Path

r = json.loads(Path("reports/package-runtime-v1-real-top8-paired.json").read_text())
B = r["bytes_per_demand"] / (r["io_uring"]["io"]["p50_ms"] / 1000)
block = 38_043_648  # docs/execution-package-format.md 的最终 operand ABI
D0 = 75 * 8 * block
print("bandwidth GB/s", B / 1e9)
print("cold GB/token", D0 / 1e9, "IO seconds/token", D0 / B)
for h in (0, .5, .8, .9, .95):
    print(h, D0 * (1 - h) / B, B / (D0 * (1 - h)))
for rate in (1, 2, 5, 10):
    print("necessary reuse", rate, max(0, 1 - B / (rate * D0)))
for n in (8, 32, 128, 1024):
    union = 256 * (1 - (1 - 8 / 256) ** n)
    print("prefill", n, union, union / n)
print("native 1M KV GiB", (78 * 656 + 21 * 132) * 1_048_576 / 2**30)
```

本次本地执行了现有 Python EVM/simulator/mapping 测试，共 18 项通过；另以 Clang C++20 编译运行现有 C++ Arena 测试，结果 PASS。完整 GPU、NVMe 与 753B 模型没有在本次分析中重新运行，相关结果来自仓库收据。

## 11. 后续讨论采用的双 Spark 预算情景

用户在后续讨论中选择按以下情景估算：官方 753B FP8、单人持续开发 Mirage、两台 DGX Spark，每层以 24 个 Expert 的缓存容量为中间档，并暂以 80% 字节复用率试算。**24 个是缓存预算，80% 是待验证假设；二者都不是官方公布或已实测的开发任务热点性质。**

NVIDIA 官方规格为每台 128 GB UMA，支持通过 ConnectX-7 连接多台设备；两台机器仍需分别核算本地内存，并由 Runtime 处理远程执行。[硬件规格](https://docs.nvidia.com/dgx/dgx-spark/hardware.html)、[官方网络说明](https://docs.nvidia.com/dgx/dgx-spark/spark-clustering.html)

假设缓存权重按 owner 均分，为避免低估 Resident 开销，下面在每台都预留完整 Resident operand。这是预算算例，不是最终的 Resident/KV 放置方案：

| 项目 | 每台预算 |
|---|---:|
| 全图 1,800 个缓存 Expert 的一半 | 31.89 GiB |
| 完整 Resident operand 预留 | 20.41 GiB |
| 以上小计 | 52.29 GiB |
| 若沿用 96 GiB Runtime 预算，留给 KV/workspace/其他 Runtime 分配 | 43.71 GiB |

OS 预留另计；这里没有承诺任意上下文长度。若每台各配 64 GiB Expert Arena，则每台 Arena 加上述 Resident 约 84.41 GiB，两台合计可容纳 3,612 个 Expert，平均每层约 48 个；可用缓存更多，不代表复用率必然达到某个比例。全库编译 Expert payload 仍约 680.27 GiB，均分后每台约 340.14 GiB 存放在 NVMe；source checkpoint、构建峰值和其他文件另外预算。

80% 复用时，新读量为 4.565 GB/token。若两台各自持续获得历史单盘 14.5193 GB/s 的带宽，且实际 miss bytes 能理想并行分担，则平均 I/O 服务需求下界约 0.157 s/token，存储吞吐上界约 6.36 token/s。逐层路由依赖、每层 owner 负载偏斜、算子和网络开销都会限制实际速度；6.36 不是预测的完整模型 tokens/s。

该情景支持“双机的权重缓存与有限会话状态容量有充分预算空间”，尚不能证明“实际开发任务达到 80% 复用”或“完整 753B 双机服务已经可用”。继续沿用现有正确性优先次序；本次容量讨论不改变代表层、完整模型和后续 transport 的验收顺序。

## 12. 用户现有的内存驻留速度基线

用户随后报告：纯内存运行 `DeepSeek-V4-Flash-0731` 的速度约 50–60 token/s。这是用户提供的观察，本次没有独立复测；实际框架、权重格式、上下文与推测解码开关仍待确认。它应作为个人开发体验的对照基线，不自动改写项目已冻结的正确性验收门。

官方 V4-Flash-0731 config 写明 43 个主层、每 token 每 Expert 层选 6 个、`expert_dtype=fp4`；模型卡明确附带 DSpark 推测解码模块，但附带模块不等于用户已启用。当前 Mirage Target 则是 GLM-5.3 的 78 个主层、75 个 routed 层、Top-8、FP8 Expert。因此这里同时存在模型、执行精度、算子和可能的推测解码差异，不能把速度差全部归因于 SSD。[官方 DeepSeek 配置](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-0731/blob/main/config.json)、[官方模型卡](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-0731/blob/main/README.md)

继续沿用前述 **GLM batch-1、逐 token、无推测解码/批量验证复用** 的存储模型，假设双盘合计可持续带宽 29.0386 GB/s、无额外读放大及浪费，则逼近上述体验基线至少需要：

| 目标速度 | 每输出 token 的平均时间预算 | 最多允许的新读取量 | 必要字节复用率 |
|---:|---:|---:|---:|
| 10 token/s | 100 ms | 2.904 GB/token | 87.28% |
| 20 token/s | 50 ms | 1.452 GB/token | 93.64% |
| 50 token/s | 20 ms | 0.581 GB/token | 97.46% |
| 60 token/s | 16.67 ms | 0.484 GB/token | 97.88% |

50–60 token/s 意味着全部 75 个 routed 层每输出 token 合计，平均最多新读约 13–15 个当前 Block；其余约 600 次 Block 需求必须通过复用避免新读取。这个条件仍只约束存储：完整计算路径、同步及网络也必须满足目标时间预算。未来若引入推测解码并批量验证多个候选，须重新计算每个实际接受 token 的物理读量；通用字节守恒关系不变，但不能原样沿用上述 600-Block 分母。

所以“80% 命中 + 两台 Spark”的 6.36 token/s 存储上界，不能作为已经满足 50–60 token/s 开发体验的论据。容量愿景仍有依据；日常开发价值还须以实际任务成功率、总完成时间、交互等待和资源使用来验证，不能预设 GLM 的更大参数量足以补偿速度差。
