# 动态 Expert 预测文档：公式、预算与因果边界复核

日期：2026-09-07。独立核验后经 Main 全文与源码复核。没有训练、GPU/SSH、NVMe 或预测器性能实验，没有修改 Target Router、权重、完整性策略或 Runtime。Main 将文末采纳决定写回执行计划；不同候选算法没有实测 winner。

核验对象为 [dynamic-expert-prediction-algorithms.md](dynamic-expert-prediction-algorithms.md)，本次读取时 SHA `80ef380f32c347f240087679f0617e48b23dd2887d7ab287d2f6e6ac19cec593`。总体判断：文中的状态量、uniform recall 和全负标签 accuracy 算术正确；带遗忘计数的非精确后验限定、embedding/上下文/未知未来 token 的区分也正确。需要吸收的是时间轴、全层预测成本，以及 utility 与整组等待之间的边界。

## 1. 带遗忘 Beta 计数：公式成立，但先说明时钟

令 `s0=f0=0`、`alpha0>0`、`beta0>0`、`0<lambda<=1`，且本文的 `w_t` 为条件事件指示量 0/1。递推展开为：

\[
s_t=\sum_{i=1}^{t}\lambda^{t-i}w_i y_i,\qquad
f_t=\sum_{i=1}^{t}\lambda^{t-i}w_i(1-y_i).
\]

所以原文的 `(alpha0+s_t)/(alpha0+beta0+s_t+f_t)` 确实是加入固定先验后的衰减频率估计。原文衰减的是数据计数，**不是连先验一起衰减**。Beta 密度和 Bernoulli 似然相乘，在 lambda=1、固定条件下独立 Bernoulli 样本且 w 为取样指示量时，得到精确的静态共轭后验。lambda<1 时可写成指数加权的 likelihood-power 形式，但不能因此宣称已经定义了真实 `theta_t` 的动态状态转移或得到其精确后验。[Stan 的 Beta 定义](https://mc-stan.org/docs/functions-reference/continuous_distributions_on_0_1.html#beta-distribution)、[Bernoulli 定义](https://mc-stan.org/docs/functions-reference/binary_distributions.html#bernoulli-distribution)

需要补三项实施前限定：

- **t 的单位。** 建议明确为某会话、某层的一次已观察路由事件；不能一处按 token、另一处按整批 prefill 或毫秒解释同一个 lambda。若要按实际时间遗忘，应另外定义与时间间隔有关的衰减，而不是默认此式已有该含义。
- **条件不成立不是失败。** 对 `P(B|A)`，A 不出现时 w=0，不应给 B 增加负样本；但按当前式子 s/f 仍会衰减。因此这是按全局事件时钟老化，不是“仅在 A 出现时才走一步”的条件事件时钟。长时间没有 A 会使估计回到先验，这是一项策略选择。
- **不把折扣质量当成独立样本数。** `n_t=s_t+f_t=lambda*n_(t-1)+w_t`。若每步 w=1，lambda<1 时 n 的极限为 `1/(1-lambda)`；lambda=0.99 时为 100，半衰期约 68.97 次更新。该 100 只是权重质量；时序相关、折扣及先验下的区间并不自动具有校准覆盖率。

原文已正确说“预测下一次需求只使用已观察的 y_t”。针对当前层当前 token 的预测必须使用它揭示之前的状态；不能先用该次真实 Top-K 更新，再把结果算作对同一次需求的预测。

当前 [mapping.py](../../src/mirage/mapping.py#L19) 只按配对 trace 的 Proxy candidate 集与 Target selected 集统计共同出现次数，再除以 support，并作阈值/候选数过滤；没有上述在线衰减状态。配对键是 `(request_id, token_index, layer_id)`，并拒绝重复/不匹配键。[EventKey](../../src/mirage/model.py#L15)、[pairing](../../src/mirage/pairing.py#L17)。更新时钟和完整反馈是新候选方法的要求，不能说现有离线拟合器已经实现。

## 2. 计数状态大小与“小 MLP”的总预算

[FP8 inspection 原始收据](../../reports/glm53-753b-fp8-inspection.json) 给出 75 routed 层、每层 256 Experts、每 token 选 8 个。

| 条件情景 | 元素/参数数量 | 原始存储量 |
|---|---:|---:|
| 每层每 Expert 两个 FP32 计数 | 75×256=19,200 项 | 153,600 B = 150 KiB = 0.146484375 MiB |
| Proxy/Target 每层各 256、每配对两个 FP32 计数 | 75×256×256=4,915,200 项 | 39,321,600 B = 37.5 MiB |
| 每层独立 `6144→2048→256` 两层线性权重 | 75×(6144×2048+2048×256)=983,040,000 参数 | BF16 为 1,966,080,000 B = 1.96608 GB ≈1.83105 GiB |

前两行与原文一致，但只包含计数字段。每会话维护独立状态时还要乘会话数；先验、时间戳、稀疏索引、特征、logits、请求身份和运行时对象未计入。配对表的 256×256 是假设尺寸，不是当前真实 Proxy 配置或实际分配的断言。

最后一行是 Main 提出的**条件预算筛查**，不是现有 Predictor 实现；未包含 bias、上下文编码器、激活/训练状态或数据搬运。它说明层内称“小”不能免去全层合计的容量和执行代价。[Pre-Attention 原论文 §4.3](https://arxiv.org/html/2511.10676v1#S4.SS3) 的两种结构含 GELU/SiLU 等非线性，不能误认为两线性层必然可直接合并；论文 §7.2 仍把端到端集成列为后续工作。

可将窄 hidden/rank、共享投影或有限层/窗口作为预算对照，但其召回和时延必须重新验证；这里既不否定 MLP，也不判定这些变体胜出。只知道小计数表便宜，不能推出其预测信息更充分。

## 3. Uniform recall 与 96.875% accuracy

假设真实集合是 N 个 Expert 中均匀抽取的 k 个不同项，且独立于预测时可用的全部信息；预测集合含 m 个不同项。由期望线性性：

\[
\mathbb E|S_{\rm true}\cap S_{\rm pred}|=\sum_{e\in S_{\rm pred}}\Pr(e\in S_{\rm true})=m k/N,
\quad \mathbb E[\mathrm{recall}]=m/N.
\]

不需要假设同一 Top-K 内各 Expert 独立。N=256、k=8、m=24 时，期望命中 0.75 个、recall=9.375%，原文正确。私有随机化须与真实集合独立；若 m 可变，应相应使用 `E[m]/N`。这是无信息反例，不是实际 GLM、缓存复用或及时就绪的预测。

均匀模型下整组覆盖则是 `C(m,k)/C(N,k)`（m<k 时为零），本例约 `1.7953e-9`。它与平均 recall 不是同一指标；此数同样不是 GLM 实测。

每个真实集合恰好 8 个正标签、248 个负标签，因此全预测“不激活”的逐标签 accuracy 为 `248/256=96.875%`，但召回为零。原文警告成立。固定候选 bytes/数量的 recall、整组覆盖、deadline 就绪、无用读取及真实端到端时间必须分列，不能将论文或实现中不同定义的 accuracy 混着比较。

Top-K 的固定基数也意味着标签之间存在依赖。在同一已知信息 I 下，真实条件边际概率满足 `sum_e P(e selected | I)=8`，不是 1；独立 sigmoid/Beta 估计不自动保证这个关系，更不提供联合 Top-K 概率。逐分类器的边际校准也不自动给出每次请求的联合校准。仍可将其用作排序分数，但需要校准和组级评价。[当前 simulator](../../src/mirage/simulator.py#L37) 聚合的是 rank/softmax evidence 与对应概率的乘积和；它不是经过上述约束校准的联合后验，也不是完整在线 cache/deadline 回放。

## 4. U_e 的量纲与组级效用

原文 `U_e = p_e^timely * DeltaT_e - lambda_B*S_e - C_e^eviction` 可作为明确标注的启发式。若 U/DeltaT/C 采用毫秒，则 p 无量纲、S 为 bytes、lambda_B 必须为 **ms/B**；若采用秒则统一为 s/B。lambda_B 是把资源占用折算成目标代价的系数，不天然等于 `1/磁盘GB/s`，也不是实测排队延迟。

`p_e^timely` 应是“需要、完成且保留到 deadline”的联合事件，或者用有条件概率链表达；不能无依据将独立分类器的 `P(need)` 与一个无条件“完成概率”直接相乘。S 应计去重、对齐及已有状态之后实际新增提交的字节，不能再次给 Ready/同一在途读取计完整新读量。[实际 acquire 的 Ready/Loading/absent 分支](../../runtime/src/package_runtime.cpp#L868)。

两个需要补强的边界：

1. **整 Top-K 等待不是单 Expert 收益之和。** 一个合法反例：两块缺失数据可并行完成，且耗时同为 T，必须全部就绪才能继续。只预取其中一块，另一块仍让整组等待 T；两块都预取才省 T。将每块收益都固定写成 T 会重复计量；将两个单独动作的零边际收益相加也会遗漏组合收益。实际应考察给定已选预取集合 P 时的边际暴露等待变化 `F(P∪{e})-F(P)`，并包括队列、其他未就绪块和淘汰。该反例不是实际两盘性能假设，也没有证明贪心最优。
2. **“没全赶上 deadline”不等于没收益。** 仅作机制例子：读取耗时 2.62 ms、提前 1 ms 开始、无争用且数据会被使用，需求时尚未 Ready，但等待可从 2.62 降到 1.62 ms。若 p^timely 只计完整按时完成，式子的第一项会遗漏这类部分重叠收益。它可以继续作为简化排名量，却不能被称为完整期望时延收益；后者需对实际等待减少取期望。

当前 [PackageRuntime](../../runtime/src/package_runtime.cpp#L917) 要收齐并验证这批读取后再发布，且 [ModelRuntime](../../runtime/modules/model_runtime/model_runtime.cpp#L1262) acquire 完整 Demand Set 后执行；这使组级尾部和完整性处理尤其不能从 utility 中消失。原文已说明该式不保证全局最优，建议保留这一限定。

## 5. Embedding、上下文与未来 token：原区分正确

当前 [Adapter](../../src/mirage/adapters/glm_moe_dsa_plan.py#L508) 的 embedding 节点只由 token IDs 查表产生 `activation.embedding`；同一 token 的该向量不含本次前文。真实 [Router 输入](../../src/mirage/adapters/glm_moe_dsa_plan.py#L807) 则来自 attention output、残差与 post-attention norm 后的 `ffn_input`。因此在原始 embedding 上应用 Router 或独立预测头只是提示，不等于运行真实 Router。

原文的以下区分应保留：

- Prefill 的整段已收到 prompt 可用于预取规划，包括后续已知 slice；它不能进入 Target 不允许的因果 attention 路径。已知 prompt 后部与尚未生成的回答不是同一种“未来”。
- Decode 中 x_t 已经被上一步确定后，可预测**以 x_t 为输入的这次 forward**的后续层路由；这次 forward 产生下一个 token，不能在 x_(t+1) 尚未确定时把其真实 embedding 当成已知特征。
- 上下文编码器必须只使用预测时可获得的前缀/状态，并计入编码成本。训练时把完整答案或尚未揭示的 Target hidden/route 放入特征，不能伪装成在线 decode 提前预测。
- 在线顺序是先预测、后揭示当前真实路由、再更新。完整 Target Top-K 为每个 Expert 提供激活/未激活标签；无需为了取得标签加载其他 Expert，但预取动作的时延反事实并不因此自动可观测。

同层 pre-attention 预测的 **lead window 必须在目标路径实测**：窗口起点是特征已可用，终点是真实 Demand 截止点；还要扣除特征转移、预测、排队、读取和校验/发布。不能用一整层或整 token 的时长代替，也不能直接套用其他模型的 attention 时间。

由 [历史配对 I/O receipt](../../reports/package-runtime-v1-real-top8-paired.json) 与 [当前 Block bytes](../../reports/glm53-753b-layer3-expert0-package-oracle.json) 复算，一块约 2.6202 ms、四块约 10.4808 ms 的字节服务需求，原文 2.62/10.48 正确；这不是当前 GLM 单块延迟、完整 ExpertFault、同层 lead window 或预测器时延测量。前述 1 ms 例子也只说明部分重叠，未声称真实平台能达到该收益。

## 6. 可吸收优先级与结论

1. **P1：** 补全层两线性头 1.96608 GB BF16 条件预算及 same-layer lead-window 门；不能因“层内小”推断预测开销免费。
2. **P1：** 明确 U 的 ms/B 或 s/B 单位，以及整组等待、部分重叠收益和资源争用；不要将单页分数和视为全局收益。
3. **P2：** 说明遗忘更新的会话/层/时间单位、w=0 仍衰减、先验参数正值，以及当前目标标签不能用于预测自身。
4. **P2：** 保留 uniform recall 和 96.875% accuracy 的限定，并分开平均召回、整组覆盖、物理复用、及时率和端到端收益。

当前 primary 源码与计算支持“这些候选值得在明确预算和因果边界下比较”，不支持计数、DBN/HMM、embedding predictor 或小型 MLP 已胜出。也不支持改变真实 Router、减少真实 Demand、改变精度或跳过完整性来换取表面预测收益。Main 的具体推进调整如下，原有正确性门不变。

## 7. Main：现有工具不能直接作为在线预测实验

以下限制不是否定旧工具，而是它们各自 Interface 的实际范围：

1. `ExecutionMap` 不仅记录概率，还强制概率等于 `coactivations/support`，并禁止跨层 map。不能把 Beta 平滑结果或 MLP 分数写入同一字段，再虚构计数让校验通过。新的预测方法应诚实记录方法、参数、训练身份和特征切点；必要契约仍保持 v1，不另造在线框架。[map 校验](../../src/mirage/model.py#L120)
2. `request_fingerprint` 只哈希请求 ID。当前 train/eval ID 防重有用，却不能识别改名后的重复输入、相邻对话片段或同一模板族。新实验须按真实会话/内容族分组，单独留最终测试集；不能反复用最终测试集选择 lambda、阈值或候选预算。[请求标识](../../src/mirage/pairing.py#L12)、[现有防重](../../src/mirage/simulator.py#L173)
3. simulator 先汇总整个 request/layer/window 的 Proxy 事件，再计算容量和集合覆盖。它没有 `available_at`、deadline、I/O 完成或跨窗口缓存状态，不能在 decode 窗口起点声称已经知道后续事件。`softmax` 只归一化捕获的候选；当前 vLLM importer 的分数还是数组顺序生成的 `top_k-rank`，不是原始 Router logits。[聚合](../../src/mirage/simulator.py#L181)、[人工 rank 分数](../../src/mirage/vllm_adapter.py#L114)
4. 当前采集器明确是 prompt-only、`max_tokens=1`，并校验捕获 token 数等于 prompt token 数。它不能直接提供连续 decode 的因果预测数据；Python EVM 也只是同步语义参考，不是可上线的 native 预取调度器。[采集](../../src/mirage/capture_client.py#L90)、[EVM](../../src/mirage/evm.py#L64)
5. 本层 `ffn_input` 是 attention/residual/postnorm 后的真实 Router 输入。若声明切点是 embedding 后或同层 pre-attention，却读取这个同 token 的输入，就是未来特征泄漏；等它真的可用再使用并非非法，但须按其实际、更短的提前量计量。[真实图连接](../../src/mirage/adapters/glm_moe_dsa_plan.py#L807)

原论文核对：Pre-Attention 的小预测头思路可借鉴，但其 §7.2 仍列端到端集成为后续工作，且未测试此 GLM/GB10/NVMe 组合；ExpertFlow 的确使用 T5 与逐层预测头，不是免费读取一个静态 embedding；CasMoE 摘要包含效率/质量权衡，不能把其结果直接当 Exact Mode 保证。[Pre-Attention](https://arxiv.org/html/2511.10676v1#S7.SS2)、[ExpertFlow](https://arxiv.org/html/2410.17954v1#S3.SS1)、[CasMoE](https://ojs.aaai.org/index.php/AAAI/article/view/39816)

## 8. 采纳到 Mirage 的最小实验顺序

- **先建立因果基线。** 使用冻结 Target/profile 的真实路由，明确 phase、token/layer、特征切点与可用时间。公开证据先用公开 fixture；真实私人会话若获准使用，其原文/可还原 token/特征不进入 public Git。已有短 prefix 仅用于验证回放工具，不冒充完整 753B 复用结论。
- **先分开测保留与预取。** LRU、前一 token 同层路由、衰减热度及带先验计数是首批低成本对照。各次先预测、评分，后揭示真实路由再更新；相同字节和在途预算下比较 retention-only、prefetch-only、两者结合。已有 offline union coverage 保留为诊断项。
- **再比较更有信息的特征。** 原始 embedding 作为低信息对照，加入有预算的上下文编码或较早 hidden state；先窄线性/小 MLP 与有限层/提前窗口，再决定是否组合。计入整个模型的预测头、特征存储/搬运、预测时间和资源竞争，而非只报单层 FLOPs 或小计数表大小。
- **按收益筛选，不按算法名字。** 记录固定候选预算 recall、整 Top-K 覆盖、按时就绪、未全赶上但实际减少的等待、实际 bytes/token、无用预取、TTFT、decode p50/p95 和总请求时间。需要额外证据时再试局部 DBN/HMM 或更复杂控制器，不预设贝叶斯或 MLP 必胜。
- **最后接 native 调度。** 保留真实 Router 的决定权、缺失补齐及原有数值/完整性门。后台预取不能耗尽真实 demand 的 contexts/slots，不能直接删除 completion 或在取消时释放仍被 DMA/GPU 使用的空间。神经预测器若进入在线链，同样需 native 实现、预分配和无 Python/JIT 的约束。[完整调度复核](runtime-io-optimality-review-verification.md#9-main-源码复核与采纳决定)

性能可行性与有预算的离线回放可前移，不必等全量 Build；接入真实 native 流水线仍以已通过的代表层作为对照。本轮只是采纳计划，没有训练或实现预测器，也没有新的命中率/token/s 结果。

### 核验源身份

| 本地 primary source | SHA-256 |
|---|---|
| `src/mirage/mapping.py` | `ef111c7612c6d68ce48cf28b547f87d4aae471334a02def7583b5514f306f21e` |
| `src/mirage/simulator.py` | `619550ee656904e76ca4be9e945aff25c4a0746d088473213f0ff60d8703e7c9` |
| `src/mirage/adapters/glm_moe_dsa_plan.py` | `5c034085196252f53ecb559c55ff1df61308de5dc88d38303b695484ec2be4f9` |
| `reports/glm53-753b-fp8-inspection.json` | `1a9bcd67e37ba8431085023d58fdab21109030e8b5d0e8ff93193cccd349a07a` |
