# 完整常驻模型：先对齐vLLM，定位主要效率差距

状态：2026-09-11，用户明确调整后的当前主线。停止继续为旧753B单/双机20%
指标抠局部优化；先回答同一完整模型无换入时Mirage和成熟引擎差在哪里。
旧结果/Package/参考/未完成门保留，不冒称旧Goal完成，不重建730GB权重。

**2026-09-12最新：**真实批量Prefill已完成整模首跑：1024输入只执行一次forward，
256输出和reset重放均与旧Mirage/vLLM生成IDs相同。首字等待32.416→0.332s，
整请求40.590→8.598s；decode仍30.85tok/s，计时权重读取/Fault增量仍0。
这直接证实第一大项是串行Prefill，不是容量或磁盘。三组交错复测已完成：
新Mirage/vLLM中位TTFT0.332/0.186s、decode30.99/52.71tok/s，输出IDs均相同。
随后已打通独立Block跨Expert grouped Decode：新同包三组31.03→37.57tok/s，
吞吐+21.09%、耗时-17.41%，输出/零换入条件保持；[新报告](../../reports/qwen3-fully-resident-control/indirect-decode.md)。
后续完成点与device权重驻留实验已到44.97tok/s（三组中位），仍低于vLLM52.71。
数据与额外内存代价见[驻留报告](../../reports/qwen3-fully-resident-control/device-residency.md)。
余下大项继续依据实际GPU/kernel/访存与host空隙定位，不恢复旧微优化队列。
完整中间数值/路由资格仍不由生成IDs一致代替。
[本轮结果](../../reports/qwen3-fully-resident-control/batch-prefill.md)、[当前批量切片](qwen3-batched-prefill.md)。

**此前首份诊断：**完整控制包已发布，真实48层/6144 Experts全常驻，
1024输入/256输出及reset重放均完成，生成IDs与vLLM相同、计时权重读取/Fault增量0。
首次诊断31.194 vs53.154 tok/s，TTFT32.416 vs0.183 s；约90.5%的请求时间差
位于prefill。一轮完整decode时间线也已取得。下一工程重点是真正batched/chunked
prefill，然后是grouped Expert和实测host/GPU空洞；不是继续复做单算子移植。
[完整证据与尚未关闭的门](../../reports/qwen3-fully-resident-control/initial-diagnostic.md)。

## 历史纠偏：以完整对照为交付，不以单算子验收数量为进度

本节保留9月11日纠偏时的调查状态；其中“尚未运行/尚未量化”不代表顶部的最新结果。

用户再次指出：先找大头，停止继续抠小优化。Main 复核后确认，本计划方向虽然
已经调整，实际工作仍停留在新模型的分散算子移植，**尚无 Mirage/vLLM 双边
完整模型结果**。vLLM 的53.1544 tok/s不能与旧753B的1.12/1.44 tok/s相除来
评价引擎，也不能把vLLM自身的算子占比当作Mirage差距的排序。

- 已暂停两个尚在扩展 QK/RoPE 和 routed Expert 的并行任务，保留所有文件。
  已结束的 Basic GPU 检查只归档，不由一个检查自动派生下一轮移植/测量任务。
- 不再换控制模型、重做已通过的下载/参考，或扩建新的 freezer、Oracle、
  验证框架。剩余开发仅限让**现有真实 Package → ModelRuntime 的完整48层**
  能运行的必要缺口：QK/RoPE、routed执行、Resident recipes/Plan和入口组合。
- 先做最小完整链的诊断试跑，发现具体缺失或第一处数值差异后再补局部证据。
  诊断试跑不等于数值验收；固定参考、边界/生命周期、96GiB及正式比较门不降低。
  不把所有独立算子的扩展矩阵全部做完作为第一次完整集成的前置。
- 第一份主要交付必须回答：完整同模型的prefill/decode各差多少，最大的
  可解释时间差在哪里。此前不恢复753B缓存、网络、SHA和单点百分比优化队列。

本轮后续已只恢复上述必要接入，不恢复横向扩展：完整 Plan、Resident compiler、
原生 QK/RoPE 与 routed Plugin、完整入口均已实现；统一原生入口在 Head 编译通过。
正在用既有 Build 生成完整控制包。当前仍未交付完整模型执行或双边性能结果。

### 当前已经知道什么，仍不知道什么

| 项目 | 目前证据 | 结论边界 |
|---|---|---|
| Prefill粒度 | 当前生成入口遍历Prompt，每次`session.run(1)`执行完整图，并回读greedy | 已确认缺少真正批量prefill；中间Prompt位置也执行输出头/回读，是结构性执行差距。尚未量化同模型的时间损失 |
| Expert执行组织 | 既有routed实现逐route调用w13/activation/w2；Qwen参考实际用grouped GEMM | 是待测的组织/利用率差异，不凭launch次数认定其为最大瓶颈 |
| CPU/GPU等待 | Runtime逐node完成边界存在；旧E2a减少完成点后未稳定提速 | 必须看GPU时间线中的实际空洞，不能将CPU等待GPU的累计时长都当可消除开销 |
| 容量与I/O | 旧753B实验decode仍平均读取约6.741GB文件字节/token | 旧数据混有容量问题，不能代替新全常驻引擎对照；文件读量也不等于NVMe设备流量 |

源码：[生成入口](../../runtime/experiments/glm_moe_dsa/full_target_runtime/generation.cpp)、
[通用执行循环](../../runtime/modules/model_runtime/model_runtime.cpp)、
[既有逐route执行](../../runtime/backends/deepgemm_aot/routed/src/routed_executor.cpp)。
反例与读量：[E2a](../../reports/glm53-753b-dual-node/d5-engineering-stream/README.md)、
[E2b](../../reports/glm53-753b-dual-node/d5-engineering-overlap/README.md)。

### 首份完整比较报告的验收

1. 同一台Spark、完整官方Qwen FP8、同revision/精度/输入IDs/KV、单请求；
   全部6144 Experts及Resident权重预装，计时区间Fault/eviction/权重读取为零。
2. 固定1024输入/256输出，先核相同token history、路由及数值，再至少三组
   交错配对；分别报启动、prefill/TTFT、decode每token延迟和稳定吞吐。
   vLLM正常图/融合不关闭，MTP与prefix reuse双方关闭。单列Mirage串行prefill，
   不把它包装成已经实现批量prefill，也不为缩小差距限制vLLM。
3. 无profiler的计时作为成绩；另用同工作量的GPU/host trace诊断。
   输出按**绝对时间差**排序的大项：GPU计算、launch间空洞、复制、Runtime调度。
   同一关键路径内归因，重叠区间不重复相加，未解释的差额明确保留。
4. 只有据此选出的首要改动才进入优化；报告该项即便完全消除时的加速上限。
   不用容易修改或单算子百分比漂亮代替端到端收益依据。

## 控制模型与最小实现

首选官方 `Qwen/Qwen3-30B-A3B-FP8`，revision
`d206ba732169f29bb77fbf80fc2c4b81d4d30782`。源tensor约32.445GB/30.217GiB，
完整48层/128 Experts/Top8，不裁层、不删Experts、不用另一个量化版本充数。
来源、备用GLM-4.7-Flash BF16及预算详见[已完成研究](../research/fully-resident-vllm-control.md)。

当前Mirage不是drop-in支持：只有GLM MoE-DSA完整执行链。必须先明确Qwen所需
family Adapter、GQA/RoPE/QK norm/Router及FP8 Expert operand兼容差异，复用
既有native库/算子，只补缺口。不得把新模型分支加进Generic Runtime，ABI保持v1。
不以接入新模型为由扩建无关框架，不以单层或剪裁模型替代完整模型对照。

## 当前推进状态（2026-09-11）

- 官方完整 snapshot 已在 Head 下载并由现有 verifier 全量校验：17 文件、
  32,468,972,422 B；这是下载准入的一次校验，不进入 inference 计时区间。
  [冻结 receipt](../../reports/qwen3-fully-resident-control/metadata/snapshot-receipt.json)、
  [下载验证](../../reports/qwen3-fully-resident-control/metadata/acquisition-verified.json)、
  [实际 tensor inventory](../../reports/qwen3-fully-resident-control/metadata/tensor-inventory.json)。
- 现有镜像的 GB10 capability=12.1 / CUDA13 GPU 环境检查通过；完整 vLLM
  1,024 输入 / 256 输出已实际 exit0：单边平均 decode 53.1544 tok/s，调度到
  首 token 0.182683s。保留首个诊断 RPC 失败，不将单边样本当两引擎对照。
- 已阅读并 Review [最小适配缺口](../research/qwen3-mirage-adaptation-gaps.md) 与
  [统一数值契约](../research/qwen3-resident-numeric-contract.md)。当前确实缺
  Qwen family Adapter、GQA/QK norm/softmax Router 和相应 FP8 shape 实例。
  不把“已有 native GEMM”说成“完整模型已支持”；本轮未改 Runtime/Plugin。
- 已实现并由 Main Review 的 Offline 家族源契约，通过 9 项新测试、15 项
  inspection 与 10 项 compiler 回归；完整官方 inventory 的独立检查通过。
  未注册一个缺少执行能力的假 Adapter，Qwen 仍不能在 Mirage 完整运行。
- 新正常路径 native witness/profile 已实际 exit0。12 个代表性权重/scale
  用现有离线转换得到与 vLLM post-load **逐字节一致**的结果；这不替代
  activation-scale 完整 TMA footprint、workspace 和执行输出的验收。
  参考 GPU profile 中 Expert GEMM 占 prefill 约67%、decode 约44%；这些是
  vLLM 的分布，不能冒充 Mirage 瓶颈。见[完整当前证据](../../reports/qwen3-fully-resident-control/README.md)。

诊断优先检查逐 token prefill、每节点 CPU completion、逐 route Expert kernel
以及数据搬运，但**这些是候选，不是已量化的大头**。此前 GLM 换入条件下的
[E2a 合并完成点实验](../../reports/glm53-753b-dual-node/d5-engineering-stream/README.md)
没有稳定收益，不能忽略此反例，再凭同步次数宣称根因。新的常驻对照要提供真实
GPU 时间线与 host 空洞；`acquire_ns` 含已重叠的计算，也不能直接当纯 I/O 时间。

不为结束旧 Goal 的 20% 指标继续实验。旧 Goal 记录未完成不代表授权恢复它；
本计划与用户最新“先找大头”的指令优先。后续首份成绩必须明确区分参考侧单边
样本、完整两引擎对照、profile 诊断；不把单边启动或一次输出当最终验收。

## 交付顺序与验收

1. **准入和差距表。** 确认DGX上可用vLLM build/kernel路径；固定完整官方权重、
   tokenizer/revision、FP8/BF16/casts、KV dtype。产出Mirage所缺功能和可复用实现清单，
   不开始优化。短序列先按batch1、总序列≤8K规划，实际startup及运行均≤96GiB。
2. **最小完整运行。** vLLM原生GPU路径成功；Mirage补齐完整模型执行。预装全部权重，
   不仅预热当前路由会用到的Experts；无CPU推理、无weight/KV offload。Mirage在线
   不引入Python/Torch/vLLM、JIT、repack或launch cudaMalloc。
3. **同模型对照。** 同一台Spark交错跑，TP1/单请求；固定token IDs、输入长度、
   256生成token与EOS策略。先核数值、Router和输出，不把不同生成路径当同工作量。
   计时区间必须实证Expert Fault/eviction/weight-file reads为0，KV无preemption。
4. **定位大头。** 主成绩使用vLLM正常优化（含CUDA Graph/融合），双方先关MTP与
   prefix reuse；可另跑eager诊断，但不能关闭vLLM优化制造有利对照。分别报告
   startup、prefill、decode p50/p95以及GPU kernel/CPU调度/同步/复制/页表耗时。
   基于profile定位最大耗时或最大差距，再做最小修复；不凭某个小项更快就换方向。

首个关键交付是**完整同模型、无换入的性能分解报告**，不是又一份微优化补丁。
若算子本身慢，查kernel/provider/布局；若算子接近而整体慢，查Runtime组织；
单机接近后才做双机，并明确双方TP/EP/attention placement差异。

## 不混淆的结论

- 全常驻排除容量不足和NVMe换入，不排除DRAM带宽/访问方式；后者也是要测的工程差距。
- 慢数倍必须查清，不再以模型装不下解释；略慢不自动等于架构错误。
- 本控制组不是最终1M/753B容量需求的替代。找准执行大头后，再回到大模型/双机。
- 所有旧D6设备脚本仍为未启动草稿；没有新授权前不续跑旧微优化队列。
- 不commit/push；保留用户dirty worktree和所有已生成证据。
