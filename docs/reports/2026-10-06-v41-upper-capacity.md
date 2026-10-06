# V4.1 并发上限 4–8 有限筛选（2026-10-06）

本轮保留 **4 份驻留历史、最多 4 个活跃请求**（`RETAIN4_SCREEN_SELECTED`）。五个候选与独立的「分配8份、最多4活跃」诊断均通过输出/历史、实际工作量、两 rank 有限运行及精确 owned closure 验收；5–8 活跃候选各有时延门限失败，只有4可行。本轮8份容量减少了 followup 重放、提高聚合吞吐，但没有满足预定的逐请求时延约束。按合同全部 confirmation 为 **NOTRUN**；未做生产提升，完整业务资格仍 **OPEN**。

[指标 JSON](2026-10-06-v41-upper-capacity.metrics.json)保留每请求实际输入/cache/creation/输出、HTTP时间与内容间隔、native保留/重放/输出/历史指纹、全部64个门限及余量、实际接纳/终止顺序、两rank计数、profile和证据完整哈希。

## 可比较的实际工作与选择

候选 allocated=active=4/5/6/7/8；每份实际分配 **1,048,576 positions**，实际 capability 与 frontend cap 交叉绑定。每 case 为 cold-4/cached-4/mixed-8/followup-8 四阶段，分别4/4/8/8测量请求；四条长输入各16,057 tokens，短输入237/334/430/525 tokens，greedy生成各128输出。每 case实际24测量请求/3,072输出，另16次单输出reset+8次单输出prime，共48次接受/3,096输出；六case实际288次接受/18,576输出（144测量请求/18,432输出）。无测量提前EOS、HTTP错误、native拒绝或输出/历史不一致。

执行顺序固定 **4 → 8×4诊断 → 8 → 6 → 5 → 7**，每项仅一次。下表每个单元为「整阶段秒 / 实际聚合输出tok/s」。

| allocated / active | cold-4 | cached-4 | mixed-8 | followup-8 | 归一化得分 | 通过门限 |
|---|---:|---:|---:|---:|---:|---:|
| 4 / 4 | 197.558 / 2.592 | 35.301 / 14.504 | 205.079 / 4.993 | 198.591 / 5.156 | 0.795770 | 64/64 |
| 5 / 5 | 198.794 / 2.576 | 35.486 / 14.428 | 192.451 / 5.321 | 205.932 / 4.973 | 0.798918 | 54/64 |
| 6 / 6 | 203.957 / 2.510 | 35.277 / 14.514 | 206.973 / 4.948 | 176.929 / 5.788 | 0.810855 | 54/64 |
| 7 / 7 | 210.529 / 2.432 | 36.438 / 14.051 | 199.923 / 5.122 | 146.742 / 6.978 | 0.843445 | 45/64 |
| 8 / 8 | 221.645 / 2.310 | 37.184 / 13.769 | 219.437 / 4.666 | 84.919 / 12.058 | 0.927994 | 45/64 |

得分是各phase速率除以该phase最佳候选速率后的等权几何平均，诊断不参与归一化。先要求每phase elapsed≤4活跃基准的110%；再要求cached/mixed/followup每个同标签请求的TTFT、nearest-rank p95及最大content gap增量≤`max(基准10%, 0.25s)`。从可行者中选择得分达到最佳可行得分95%的最小N。4/5/6/7/8分别失败 **0/10/10/19/19** 个门限；8还失败cold elapsed，5/6/7的失败均为逐请求时延。实际screen receipt与原规则重算完全一致，仅4可行，因此没有更高N→4确认对，也没有重试/调参挑选赢家。

这些是**相对4的回退约束，不是绝对业务SLA**；4与自身比较通过不证明用户等待足够短。TTFT从HTTP提交到首段非空内容，包含admission、预处理、排队及prefill。聚合tok/s为该phase实际输出数除以HTTP客户端整阶段单调墙钟；单用户速率为该请求输出数/请求耗时。两者都包含prefill和协议时间，不是GPU kernel decode速度，SSE内容chunk也不等同token。

| 活跃上限 | cached TTFT范围秒 | mixed TTFT范围秒 | followup TTFT范围秒 | 最差失败项：实测 > 门限（秒） |
|---:|---:|---:|---:|---|
| 4 | 0.056–0.354 | 16.266–196.196 | 0.116–186.393 | 无 |
| 5 | 0.058–0.218 | 0.060–179.363 | 3.243–193.977 | followup-8/long-a/ttft：193.977 > 53.577 |
| 6 | 0.058–0.224 | 0.085–190.751 | 0.118–162.673 | mixed-8/long-a/ttft：155.872 > 122.375 |
| 7 | 0.059–0.225 | 0.061–188.266 | 0.123–136.328 | mixed-8/long-d/ttft：188.266 > 166.667 |
| 8 | 0.061–0.228 | 0.060–197.508 | 0.146–0.795 | mixed-8/long-b/ttft：197.508 > 135.321 |

## 分配8份、最多4活跃的独立诊断

诊断保持4活跃并使用8份历史，检验容量/缓存成本，**不进入候选选择**。它的输出和历史与基准全部48生命周期精确一致，cached-4逻辑复用也一致。

| phase | 诊断秒 / tok/s | elapsed相对4基准 |
|---|---:|---:|
| cold-4 | 220.246 / 2.325 | +11.48% |
| cached-4 | 36.600 / 13.989 | +3.68% |
| mixed-8 | 211.400 / 4.844 | +3.08% |
| followup-8 | 84.958 / 12.053 | -57.22% |

followup从基准5.156提高到12.053聚合tok/s；实际uncached从65,230降到8、cached从524增到65,746（均1,024输出），与更好历史保留相伴。cold/cached/mixed耗时却分别增加11.48%/3.68%/3.08%；这个诊断收益不能绕过selector。

## 实际缓存、profile与工作成本

cached-4四个短请求在全部case中分别复用236/333/429/524输入tokens，各1 uncached、0 creation，保持相同逻辑复用。mixed/followup允许容量相关保留或replay，下表展示实际cache/uncached输入；全部creation为0。native每请求prefilled(position,reused)、progress位置与重放输入位置保留在JSON，不能用名义prompt长度替代实际工作。

| allocated / active | mixed cache / uncached | followup cache / uncached |
|---|---:|---:|
| 4 / 4 | 0 / 65,754 | 524 / 65,230 |
| 5 / 5 | 1,286 / 64,468 | 0 / 65,754 |
| 6 / 6 | 762 / 64,992 | 16,816 / 48,938 |
| 7 / 7 | 1,522 / 64,232 | 32,636 / 33,118 |
| 8 / 8 | 1,522 / 64,232 | 65,746 / 8 |
| 8 / 4 | 1,522 / 64,232 | 65,746 / 8 |

| 分配份数 | rank0 / rank1 expert cache slots | rank0 / rank1 state-bank预算GiB | stream slots（每rank） |
|---:|---:|---:|---:|
| 4 | 4141 / 4188 | 12.587 / 12.587 | 192 |
| 5 | 4141 / 4188 | 15.725 / 15.725 | 192 |
| 6 | 4015 / 4066 | 18.863 / 18.863 | 192 |
| 7 | 3835 / 3885 | 22.001 / 22.001 | 192 |
| 8 | 3654 / 3705 | 25.138 / 25.138 | 192 |

slot配置与两rank实际加载profile匹配；每expert slot为18,800,640 bytes，prewarm限制在cache slots内。state-bank数值为预算admission ceiling，非独立测量设备payload。固定逐rank有效外部allowance为7,266,263,569 / 7,383,470,609 bytes，各含声明1GiB guard band，用于全部N，公共预算默认未更改；Rule H算术残量与实际MemAvailable分别记录。

下列计数为首snapshot到clean-close的**整case rank累计差值**，包含reset/prime/warmup/replay；JSON另存首/末原始计数组。每格为rank0 / rank1，输入positions不等同逻辑prompt总数。

| allocated / active | host prefill输入positions | host prefill累计秒 | one-row forward累计秒 | expert I/O busy秒 | expert decode stall秒 |
|---|---:|---:|---:|---:|---:|
| 4 / 4 | 198,448 / 198,448 | 313.931 / 313.910 | 214.181 / 213.305 | 281.452 / 272.066 | 30.031 / 27.597 |
| 5 / 5 | 197,686 / 197,686 | 309.998 / 309.953 | 212.228 / 210.895 | 279.282 / 270.123 | 29.104 / 26.024 |
| 6 / 6 | 181,408 / 181,408 | 294.969 / 294.943 | 214.843 / 213.847 | 268.120 / 259.910 | 30.214 / 28.297 |
| 7 / 7 | 164,828 / 164,828 | 280.146 / 280.112 | 223.405 / 222.533 | 261.989 / 256.486 | 35.324 / 33.355 |
| 8 / 8 | 131,718 / 131,718 | 237.359 / 237.329 | 233.342 / 232.185 | 236.824 / 226.814 | 41.889 / 38.683 |
| 8 / 4 | 131,718 / 131,718 | 236.383 / 236.363 | 232.288 / 231.494 | 232.968 / 226.650 | 41.485 / 38.416 |

host_work包含setup/replay/warmup，无每请求或GPU独占归因；one-row call也不是输出token。I/O busy是本rank读区间并集，bulk busy是重叠subset；I/O可与host prefill/forward和prewarm重叠，不能把这些计数或两个rank相加作wall time。首次snapshot前activation计数不在delta中；clean-close早于Expert/Engram teardown，未宣称覆盖全部待退休预取。snapshot成本不含序列化/写入。rank1的Engram不可用，不解释为零。Docker capture为post-stop观察，不是native Begin或GPU时间。

固定 **prefill duty=50%**：代码在实际成功prefill exchange后，用其耗时计算下一次prefill eligibility等待；50%时等待与exchange耗时相同，实际replay同样受paced规则约束，cached-first-step保留例外。因此这些数据没有建立硬件最大可能prefill吞吐，也没有测量提高duty的收益。实现见[等待计算](../../runtime/services/deepseek_v41_agent/src/resident_scheduler.rs#L420)与[exchange后计费](../../runtime/services/deepseek_v41_agent/src/resident_scheduler.rs#L1213)。

## 有限运行、实际构建和模型身份

| allocated / active | rank0 / rank1最高温度°C | 最低MemAvailable GiB | SM观测范围MHz | 完整观察区间秒 |
|---|---:|---:|---:|---:|
| 4 / 4 | 70 / 70 | 13.427 / 13.150 | 2398–2411 / 2398–2411 | 740.379 / 743.625 |
| 5 / 5 | 67 / 70 | 10.219 / 9.997 | 2398–2411 / 2405–2411 | 746.189 / 751.413 |
| 6 / 6 | 68 / 69 | 9.248 / 8.989 | 2398–2411 / 2405–2411 | 732.953 / 735.931 |
| 7 / 7 | 67 / 70 | 9.285 / 9.023 | 2398–2411 / 2405–2411 | 717.323 / 722.524 |
| 8 / 8 | 64 / 69 | 9.238 / 8.616 | 2398–2411 / 2405–2411 | 678.296 / 681.266 |
| 8 / 4 | 64 / 67 | 9.313 / 9.046 | 2398–2411 / 2405–2411 | 667.383 / 670.397 |

两rank所有已观测温度低于85°C、available memory不少于8GiB；boot/link/thermal counters未新增，未见OOM，native metrics完整关闭，每个case的两份精确owned实例已停止。区间包含idle/loading；有限采样不能证明样本间瞬态、long soak或独立failover/recovery。

冻结可执行源码`b22664b44b4f…`，两rank新native raw executable分别`9e52d98f1ca1…`/`031ccc9a68bb…`，raw bytes不同；stripped哈希同为`9eff8efacfff…`。新编译harness`0228b8c039c9…`与frontend`3b84ed144c2c…`的既有实际测试/独立观察/加载绑定均已核验；未重跑或叠加focused/full-suite计数。原first-build失败与旧记录保持。源码正确性、实际构建身份、模型等价、有限性能分别成立。

实际测量为`drowzeys/DeepSeek-V4.1-Flash-Abliterated-Cybersecurity-Unleashed` overlay：revision `87bb9850e6f4…`，官方基底`deepseek-ai/DeepSeek-V4.1-Flash` revision `dba1be0a40aa…`；补丁`wo_b_l10_35.safetensors` SHA256 `5a777976d86d…`，overlay manifest `bca328eac32b…`。JSON给出全部base/patch/layout/tokenizer/两rankbuild/profile/receipt哈希。固定overlap0、threshold3072、quantum4096、duty50%、workspace32768、stream192；lookahead/speculation/parked side slots/aux positions关闭，shared-expert side forks保持开启。数值kernel、权重、量化、协议、sampling及默认配置未由本轮容量筛选改变。

原reference8 **FAIL保留**（旧first-terminal判据拒绝部分长请求进展）。已批准的离线observed-sharing重分析PASS覆盖34生命周期/3,916 native generated及17个4/8共享签名，没有重跑模型或覆盖FAIL。原concurrent公共TTFT仍为3.401–169.407秒；它只建立该有限工作下输出/历史和已观测sharing，不证明bounded fairness、绝对latency SLA或parallel GPU decode。

## 复现与仍待验证的目标

公开部署示例继续使用官方`deepseek-ai/DeepSeek-V4.1-Flash`，按[operator文档](../operations/v41-cursor-serving.md)准备每rank匹配的1M profile及兼容构建；以下仅为本轮保留配置的显式选择项，非已通过独立部署的完整启动命令：

```sh
# 两个native rank分别设置，profile与官方模型身份须匹配
export MIRAGE_V41_RESIDENT_STATES=4
# frontend选择项
export MIRAGE_CURSOR_MAX_ACTIVE=4
export MIRAGE_CURSOR_QUANTUM=4096
export MIRAGE_CURSOR_PREFILL_DUTY_PERCENT=50
```

该官方复现实例不把本次overlay结果改写成官方权重测量。resident mode仍需双方显式opt-in；unset/0不自动启用或增加默认count。

协议/代码支持每整数1..8、实际加载4/5/6/7/8、每份1M分配、bounded16K同权重输出/历史测试是不同主张。**多条填满1M、ablated filled1M自然语言质量、长期稳定与恢复、自然真实Claude Code subagent overlap、独立产品部署均OPEN**；一条物理lane的交错执行不是batch或parallel GPU decode。此前下区间1..4报告每case40请求，本轮48请求，不能合成相同工作量1..8实验。

一次固定顺序screen限制因果与统计推断，不能声称普适最优、微小差异显著或数值质量分。后续优先核查mixed/followup实际历史保留与replay，再将prefill pacing、one-row forward与expert cache miss/stall/loading计数对齐，分别设计受控的cache policy、prefill/decode及expert-loading实验；这些是证据支持的研究方向，当前没有新policy或duty的实测收益。
