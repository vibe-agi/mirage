# V4.1 联合解码：有限验证与可配置并发

本轮完成四状态配置的有限验证，冻结选择结果为 **RETAIN_SCALAR，联合宽度 0**。J2/J4/J3 都通过正确性、运行边界和独立关闭检查，但均未通过全部性能门槛。J-confirm、A-confirm 因没有合格候选而 **NOTRUN**。实验性联合路径保留，两个公开 joint 设置仍默认 0；默认关闭时保持严格 schema3/resident-v1 行为。

本次每个 rank 分配 **4 个独立状态，每状态容量 1,048,576，最多 4 个活跃请求**。联合宽度 2/3/4 表示一次模型步处理的独立输入行数；mixed-8/followup-8 表示提交 8 个作业，活跃上限仍为 4。实际最长输入只有 **16,057 tokens**，每个测量请求输出 128；容量声明不代表填满 1M 的质量或速度已经验证。

四模式固定 rank0/rank1 Expert cache 4141/4188、LRU、prefill quantum4096、duty50%、prefetch3072、overlap0；共享专家 forks 开启，parked side/aux、speculation/lookahead 关闭。native cap4 不变，frontend cap 按 A0/J2/J4/J3 为 0/2/4/3；状态、cache 与 activation 的实际加载哈希均与冻结 recipe 核对。

用户选择在此收尾：交付可配置 1..8 槽位，由操作者选择并发与速度的取舍，停止继续寻找最优数量。本轮之后不安排 5..8 平衡或新优化实验。四状态/active4 是测量示例和起点，不是新硬编码默认值或普遍最优值。改变原生状态数必须生成各 rank 匹配的内存预算与 activation，两个 rank 的 N 一致，并成对重启后端和前端；`MIRAGE_CURSOR_MAX_ACTIVE <= N`，单改它不会分配状态。具体设置见[运行说明](../operations/v41-cursor-serving.md)。窗口结束时服务均已停止，没有持续运行端点。

以下时间按原始阶段顺序 cold-4、cached-4、mixed-8、followup-8 计算。每模式 48 次生命周期：24 次测量、8 次 prime、16 次 reset；有效输出 3,072，另有 24 个设置阶段输出。四模式共 192 次生命周期、96 个测量请求、12,288 个有效输出。有效分母只累加四个测量阶段；完整工作负载分母包含 reset/prime 和编排，分别由原始起止时间计算。表内显示可舍入，判定使用未舍入原值。

| 模式 | 有效测量秒 | 3072 输出 / 有效秒 | 相对 A0 | 完整工作负载秒 | 未通过性能边界 |
| --- | --- | --- | --- | --- | --- |
| A0 | 657.618586209 | 4.671400816 | +0.000% | 713.631999458 | - |
| J2 | 620.167821919 | 4.953497894 | +6.039% | 653.079729360 | 20/127 |
| J4 | 575.335264875 | 5.339495400 | +14.302% | 607.791904565 | 18/127 |
| J3 | 631.235303706 | 4.866647955 | +4.180% | 663.693127245 | 11/127 |

| 测量阶段：秒 / 输出数 | A0（标量） | J2 | J4 | J3 |
| --- | --- | --- | --- | --- |
| cold-4 | 199.945105245 / 512 | 204.937724967 / 512 | 199.819651720 / 512 | 202.227639661 / 512 |
| cached-4 | 35.390674012 / 512 | 41.632116938 / 512 | 36.511090848 / 512 | 38.195190020 / 512 |
| mixed-8 | 218.952151510 / 1024 | 212.089691324 / 1024 | 185.225761084 / 1024 | 197.051309307 / 1024 |
| followup-8 | 203.330655442 / 1024 | 161.508288690 / 1024 | 153.778761223 / 1024 | 193.761164718 / 1024 |

冻结门槛要求有效吞吐至少 +5%、完整工作负载不超过 A0 的 1.05 倍、每阶段不超过 1.10 倍、cached-4 至少快 5%（上限 33.705403821s）。六个事先声明的 cohort 为 cold-4/long-cold、cached-4/short-cached、mixed-8/long-cold、mixed-8/short-primed、followup-8/long-followup、followup-8/short-followup。各 cohort 分别排序 TTFT/完成时间/p95/最大间隔后逐位比较，不能事后重排 cohort；前两项容差 max(10%,2s)，后两项 max(10%,0.5s)，每请求累计大间隔上限为 A0 同 cohort 最大值加 max(10%,1s)。合格候选本应取最快者 5% 范围内的最小宽度，再按 J-confirm→A-confirm 确认；本轮无合格者，未触发确认。

完整[机器指标](2026-10-07-v41-joint-decode.metrics.json)包含全部 96 个请求、六组成员及每项阈值/余量。TTFT 是从 HTTP 请求开始到首个内容 SSE 的接收时间；完成时间到请求接收结束。表中 decode 速率明确定义为 127 / 首末 128 个内容块之间的秒数，是客户端接收速率。间隔采用 native observer 的逐 token 时间，p95 为 nearest-rank ceil(0.95*n)，累计 stall 是所有 >1s 间隔的完整时长之和，不是超出 1s 的差值。SSE 内容块与模型 token 概念独立，本批原始记录恰好每请求均为 128 个内容块。

| 模式 | TTFT 范围 s | 完成范围 s | 首末内容间速率范围 tok/s | 单请求最高 p95 / 最大间隔 s | 单请求最高累计 >1s 间隔 s |
| --- | --- | --- | --- | --- | --- |
| A0 | 0.060–208.450 | 23.243–218.952 | 2.504–12.099 | 0.353 / 6.095 | 19.792 |
| J2 | 0.060–197.438 | 38.766–212.087 | 1.971–8.670 | 0.418 / 6.055 | 32.053 |
| J4 | 0.125–172.467 | 33.664–199.819 | 1.933–12.189 | 2.592 / 6.197 | 37.561 |
| J3 | 0.174–171.998 | 38.057–202.227 | 2.159–6.090 | 0.558 / 6.221 | 31.231 |

聚合收益不能直接解释为内核加速。J2 比 A0 多命中 16,625 个输入，减少相同数量的 prefill；followup 节省 41.822366752s，大于总节省 37.450764290s，其余三阶段合计反而增加 4.371602462s。J4 多命中 17,149 个输入。cached-4 的输入工作量在四模式完全相同，但三个联合候选均变慢。mixed/followup 的合法保留和重放情况逐请求记录如下，未把不等量 prefill 当成纯 kernel 对照。

| 模式 | cached-4 缓存 / 新输入 | mixed-8 缓存 / 新输入 | followup-8 缓存 / 新输入 |
| --- | --- | --- | --- |
| A0 | 1522 / 4 | 0 / 65754 | 0 / 65754 |
| J2 | 1522 / 4 | 569 / 65185 | 16056 / 49698 |
| J4 | 1522 / 4 | 857 / 64897 | 16292 / 49462 |
| J3 | 1522 / 4 | 0 / 65754 | 953 / 64801 |

联合实现执行共享多行 embedding、Engram gate、Router/共享及路由 FFN、dense head；attention 仍逐行使用独立状态，在同一物理 lane 上完成。它不是把多个完整标量 forward 包进一组 RPC。命令记录、实际 native driver 和双 rank 计数相互对应；全程 head 调用/行与下表全程联合调用/行相同。每个进程额外有启动诊断 2 次联合调用、6 行，未算作测量吞吐；因此 A0 也有启动联合计数。

| 模式 | 测量宽度:调用数 | 测量联合调用 / 输入行 | 每 rank 全程联合调用 / 行 | 每 rank 全程 Router 调用 / 行 | 每 rank 全程单行 attention 调用 |
| --- | --- | --- | --- | --- | --- |
| A0 | 无 | 0 / 0 | 2 / 6 | 80 / 240 | 240 |
| J2 | 2:1400 | 1400 / 2800 | 1402 / 2806 | 56080 / 112240 | 112240 |
| J4 | 2:188, 3:286, 4:332 | 806 / 2562 | 808 / 2568 | 32320 / 102720 | 102720 |
| J3 | 2:390, 3:563 | 953 / 2469 | 955 / 2475 | 38200 / 99000 | 99000 |

以下 Expert 数字是各 rank 原生累计结束快照，包含启动、reset、prime 和测量。`required_experts` 是各层 owned unique union 的累计，不是全局不同专家 ID 数；不能从它推导全模型唯一专家数。所有 host forward/prefill、SSD busy、stall 时间及两 rank 区间可能重叠，不能相加成总耗时或 GPU kernel 时间。初始和结束快照、prefill/Engram 读写与等待、预测及缓存计数在机器指标中保留；未把它们归属于单一 HTTP phase。

| 模式 / rank | 全程 Expert 读取次数 / 字节 | decode hits / misses | 全程 owned required Expert 累计 |
| --- | --- | --- | --- |
| A0/0 | 165388 / 3109400248320 | 344521 / 12008 | 610 |
| A0/1 | 163062 / 3065669959680 | 374791 / 11711 | 590 |
| J2/0 | 153353 / 2883134545920 | 325505 / 12187 | 304369 |
| J2/1 | 150792 / 2834986106880 | 350660 / 11832 | 325644 |
| J4/0 | 151432 / 2847018516480 | 308340 / 12136 | 259223 |
| J4/1 | 149406 / 2808928419840 | 329047 / 11900 | 275009 |
| J3/0 | 164171 / 3086519869440 | 315454 / 12651 | 255328 |
| J3/1 | 161499 / 3036284559360 | 337210 / 12394 | 272814 |

本轮 Expert spec/prefill_spec 的 issued/used/promoted/cancelled/wasted 全为 0。Head 有真实 Engram 计数，Worker 的 `available=false,counters=null` 保留为不可用，不伪造零。没有独立 GPU kernel 计时或全局 unique expert ID 观测，原生计数不能补足这两项。性能窗口没有启用同步数值诊断；累计日志及 host observer 仍有开销，本轮未做关闭这些观测后的性能确认。

正确性证据来自新的双 rank 实际编译及执行：各 16 个 native target、10 个注册测试加显式 resident gate；ARM frontend 254 通过、0 失败、10 个已有 ignored，另有真实 legacy-child 1 项通过。CTest 列表每 rank 的 66 条未构建 target 提示属于未执行的其他目标，不计作通过；没有其他匹配到的编译警告。7 个 GPU component 检查通过，FFN 每 rank 1,672,200 个原始值零不匹配；独立 Engram 因原始表仅在 Head 而只在 Head 跑 10 个 layer/width case。TP2 整模两 rank 都跑宽度 1..4 × 3 场景，各 2,670 个原始 buffer（含完整 logits、状态和 canary）零不匹配/非有限值，9 个 collective guard 通过，GPU/pinned allocation delta 均为 0。component 的 width8 通过不等于八状态整模验证。

8 项短生命周期检查覆盖 widths2/4/3 精确输出、idle-source fork、checkpoint restore、保留续写、cancel-one/finish-peers、EOS/max-new-token；实际非零温度各行 sampling 和 history 与参考一致。默认禁用的 schema3 与 schema4 标量参考精确一致。所有测量请求 tokens、最终 history、HTTP body/content 指纹与 A0 完全相同。故意在安全边界终止 owned Worker 的失败测试用 1.741360526s fail-stop，没有发布事件，Head exit4/Worker137；它不验证任意设备异常恢复。

| 模式 | 样本数 / rank | 最高 °C，rank0 / rank1 | 最低 MemAvailable 字节，rank0 / rank1 |
| --- | --- | --- | --- |
| A0 | 452 | 74 / 74 | 14345494528 / 14132731904 |
| J2 | 415 | 72 / 75 | 14284083200 / 14117056512 |
| J4 | 380 | 70 / 74 | 14355128320 / 14128140288 |
| J3 | 408 | 68 / 75 | 14351060992 / 14140194816 |

四窗口温度最高 75°C，均低于 85°C；两机 MemAvailable 全程至少 8 GiB。采样 SM 时钟位于 2392–2411MHz，各模式/rank 离散值保存在指标中；boot、link、thermal counter 没有变化，OOM/Expert I/O/Head Engram read error 均为 0。每模式都有两 rank 的干净 native close 和另一次独立 owned stop/status，容器 exit0、前端停止。此结论只覆盖已采样的有限窗口。

历史失败与修正全部保留：初次 FFN 夹具包含故意非有限量和极端输入，有限检查正确拒绝；新夹具保留原对抗测试并限制有限输入。随后 Engram 在算术前遇到 io_uring EPERM，独立容器改用既有服务的 syscall 配置。再后整模遇到合法的 owned Expert 空集合，修正只跳过空集合 acquire、保留 collective 参与；原始日志没有记录确切失败层。下一次 12 个数值 case 全部精确，但 finite-flag guard 的空 stream 被现有 collective 拒绝，改为显式 legacy stream；同时修正读取 stdout 而非 stderr 的独立消费者问题。消费者在执行前审查中还发现矛盾重复 PASS 可被接收，随后加入严格 multiplicity。最后旧 T 的 A0 在提交任何工作负载前因 observer 无权读 root0600 metrics 失败，改为有限 owned-container copy，未放宽权限；新 U 完整重做规定资格检查后才产生本报告数据。原 J/K/R/S/T 失败均未改写成通过。

更早 controller Rust 普通并行包测试停滞原因仍未查明；后续真实 ARM 包通过不构成该停滞的根因解释。J2 后 Root 只读算术核对曾因采用 JSON 字典顺序求和而断言失败，已保留原失败并按原始 phase 顺序修正评估器，没有重跑模型或容差掩盖。机器指标的 `historical_failures` 和 `reporting_source_sha256` 标明各失败归档及修正报告哈希。

测量源码 `5a8b6886ba4885caec1e4478d8c040218366ecb6`；两 rank 实际 native 的 stripped SHA256 相同，为 `c7a56c03e73fece5b122e29f56e540d156198d25886a57b35aab185fb2156bb4`，未 strip 的各 rank 哈希、frontend、镜像、实际 profile/metadata/bound-file 哈希均在指标中。实际 frontend SHA256 `69c421ea1b793731f4e1ff02654f74cdff2aff1136eaceaa96d3e18f7fe3f0df`；镜像 `sha256:091778405b17fe042096e53ac20f21b4d220e5398ffbf752548f529a4536c834`。实际模型是 `drowzeys/DeepSeek-V4.1-Flash-Abliterated-Cybersecurity-Unleashed`，revision `87bb9850e6f49fd20ad9c8516b7817215cbbf5fc`，manifest `bca328eac32b1c4f946258b1eb1b6c61ed19893b7af3e3b05954c65527c9b643`，tokenizer `c90dfa01249db1be4245780a052ede752e1361c612ac6d08e2bdada7d599476b`；没有改动权重、tokenizer 或量化。公开部署示例仍使用官方 `deepseek-ai/DeepSeek-V4.1-Flash`，不把本次 overlay 数据当成官方模型实测。

主要证据根为归档内 `v41-joint-decode-20261007-metrics1/`；`artifact_sha256` 提供 647 项文件的相对路径与内容哈希，包括原始 HTTP、native trace/counters、采样、加载身份、独立关闭和 Root 命令回执。`selection.json` SHA256 `74bfb0a7597f979f645cd49a4dc4ab763c162b57652fa996d8f84a50c5acff76`；`root-performance-terminal-outcome.json` SHA256 `ca2f9d330f0ab74a9c0a8a910038a26f86dfde12d484d79db67c9d9b6e7144a0`；冻结 operations manifest SHA256 `f40b3628e20a1d8241382e8901629bc3b0e5ad8c5b99080739b4c6421cfc8439`。原始大数组和日志留在证据归档，不复制进公开报告。

尚未验证并按本次收尾决定延期：填满的 ablated 1M 会话、多条同时填满的 1M 历史、真实自然客户端协作、长时间稳定性/任意故障恢复、独立干净 OSS 部署，以及八状态整模 proof。源码支持 1..8 配置、component width8、四状态短窗口和文档步骤都不能替代这些验证；本报告也不声称已有一键 clean-room 部署。Task6 独立报告审查、整分支最终审查、main 合并和完整证据归档/清理由 Root 另行完成。
