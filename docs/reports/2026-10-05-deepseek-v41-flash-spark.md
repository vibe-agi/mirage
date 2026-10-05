# DeepSeek-V4.1-Flash：双 DGX Spark 验收与性能报告

日期：2026-10-05，新加坡时间。当前结论：**原入口已开放每会话上限 1,048,576 token、4 个并发会话槽的功能试用，实际业务验收通过。** 两路实际填满 1M、四路短请求、真实 Claude Code 主／子任务分别有实机证据。24 小时长测按用户要求后置，服务保持运行。

## 使用方式

已有连接方式不变。在启动 Claude Code 的终端设置：

```sh
export CLAUDE_CODE_MAX_CONTEXT_TOKENS=1048576
```

若需重新建立本地入口，在一个终端保持 SSH 转发：

```sh
ssh -N -L 18971:127.0.0.1:18971 null@spark-2a59
```

另一个终端沿用项目的模型映射：

```sh
export ANTHROPIC_BASE_URL=http://127.0.0.1:18971
export ANTHROPIC_AUTH_TOKEN=mirage-local
export ANTHROPIC_MODEL=deepseek-v4.1-flash
export ANTHROPIC_DEFAULT_OPUS_MODEL=deepseek-v4.1-flash
export ANTHROPIC_DEFAULT_SONNET_MODEL=deepseek-v4.1-flash
export ANTHROPIC_DEFAULT_HAIKU_MODEL=deepseek-v4.1-flash
export ANTHROPIC_SMALL_FAST_MODEL=deepseek-v4.1-flash
export CLAUDE_CODE_SUBAGENT_MODEL=deepseek-v4.1-flash
export CLAUDE_CODE_GATEWAY_HINT_HEADERS=1
export CLAUDE_CODE_MAX_CONTEXT_TOKENS=1048576
export NO_PROXY="127.0.0.1,localhost${NO_PROXY:+,$NO_PROXY}"
export no_proxy="$NO_PROXY"
claude
```

1M 是输入与预留输出的总窗口。主、子、独立会话具有相同容量上限；同一会话串行，不同会话交错调度。两台机器组成一个 TP2 实例，共用一条模型执行通道，尚未实现批量 decode，因此 4 路并发不等于 4 倍总吞吐。原入口仍只监听 Head 的 loopback，原认证配置未变。

## 业务验收

| 项目 | 实测结果 |
| --- | --- |
| 双路实际 1M | 两条独立历史各 1,048,560 输入＋16 输出，最终位置 1,048,575；32 个增长检查点的 token、位置、digest 与同输入参考一致 |
| 边界与续接 | 超出输出预算 1 token 返回 HTTP 400，原生状态未变；满历史重放与主／子角色重放精确一致 |
| 满 1M 交错解码 | 满历史主／子重放中，首个请求结束前两路分别实际生成 15／14 个原生 token；公开流也重叠。最后一次增长的短输出未重叠，原记录保留 |
| 六组真实 Claude Code 业务 | 6/6：报告、代码修复、恢复会话、辅助请求、三个子任务和 20 轮会话；61 个生成请求全部关联服务记录 |
| 真实长主／子业务 | 2/2：实际输入峰值 195,867／174,647；19 次完整文件 Read，无压缩事件，正确完成并继续主会话 |
| 三个真实子任务同时生成 | 补充报告任务通过；最终报告分别 386／400／358 词，首个报告结束前原生生成 1,133／755／519 token。默认首请求组合仍失败，不能把所有组合说成通过 |
| 全部真实客户端记录 | 96 个生成请求、14,912 输出 token；96 完成，失败／缓存错乱／采样不一致／额外外联均为 0；两端正常退出且原生关闭证明一致 |
| 原使用入口 | 四路独立和主／子组合实际交错输出，均与逐路运行内容一致；共 13 个正常完成请求和 1 个主动取消请求 |
| 取消隔离 | 两路已有实际输出时断开一路，约 0.126 秒后通过健康记录观察到取消退役；另一路 128 token 在 10.093 秒完成，内容与隔离执行一致 |

原入口脚本最后的统计断言曾失败：它错误地期待 `stats.completed=13`，而源码在正常完成和取消确认时都会增加该计数，所以实测为 14。原始失败、原始 SSE、前后健康记录均保留；独立的只读核对验证了 **14 个已退役请求＝13 正常完成＋1 主动取消**，没有改产品代码或重跑模型来掩盖该失败。

## 性能

下面是真实 Claude Code 请求观测，前端为本次最终版本。TTFT 指第一个内容事件（思考、文本或工具），不一定是第一个可见答案。生成速度按输出 token 数与首末内容事件间隔计算，包含并发调度等待，不代表纯 GPU 速度。

| 工作负载 | 生成请求／输出 token | TTFT 中位数／P95 | 每请求生成速度中位数 | 每请求总耗时中位数 |
| --- | ---: | ---: | ---: | ---: |
| 六组常规业务 | 61／5,491 | 1.973／37.734 秒 | 14.21 token/s | 6.388 秒 |
| 长主／子工具业务 | 23／2,780 | 41.976／43.971 秒 | 16.54 token/s | 47.609 秒 |
| 三子任务报告工作负载 | 12／6,641 | 5.628／45.348 秒 | 4.47 token/s | 101.911 秒 |

常规业务有 60/61 个可测 TTFT 和 57/61 个可测生成速度；其余两组全部可测。P95 使用最近秩。长业务每轮读取大量新增文本，三子任务共享执行通道，以上三行不能直接作为同条件速度比较。

原入口四路各输出 128 token 的单轮观测：独立并发总耗时 **32.993 秒、合计 15.52 token/s**；主／子组合 **37.933 秒、合计 13.50 token/s**。包含预填充、等待与解码，阶段间缓存热度不同，不宣称相对旧 int12 的提速。

双路从小历史逐步增长至各 1M，并检查边界与重放，耗时 **93.199 分钟**，另加 token 计数准备 53.644 秒。计时包含服务端 50% 预填充节奏，没有人为插入冷却等待。这不是从空缓存一次提交 1M 的首字延迟。已缓存满 1M 的两路短重放，首字 **0.915／1.037 秒**，32 个输出合计 **2.797 秒**。

已完成的同条件优化对照（较早 b308 前端，原生相同，各 3 轮）显示：分块 256→4096 后，16K 独立首字中位数 **99.516→30.347 秒**，混合负载 **79.669→28.658 秒**；代价是并发短请求总耗时 **14.006→15.364 秒**、最长 token 间隔 **1.448→3.866 秒**。本次采用 4096；这些旧构建对照不改标成最终版本测速。

## 稳定性、温度与可用性

| 当前最终版本窗口 | Head／Worker 最高温度 | 最低 SM 时钟 | 最低可用内存 | 新增热限频／重启／链路中断 |
| --- | ---: | ---: | ---: | --- |
| 双路实际 1M 验收 | 68／75°C | 2398／2392 MHz | 13.817／15.522 GiB | 均无 |
| 全部真实客户端验收 | 69／74°C | 2398／2398 MHz | 13.543／13.634 GiB | 均无 |

两个验收窗口均无 OOM、原生失败步骤或异常退出。本轮没有观察到重启后的持续低频或新增热限频。历史累计热计数不为零，历史机器失联根因仍未证明。环境为约 25°C 家庭环境、原装电源；Head 在带风扇机箱内，Worker 在外并有顶部辅助散热。

同一最终前端另有 **30 分钟混合检查点通过**：1,807.583 秒、258 请求、18,800 输出 token。此前用户要求停止长轮，故不能称为 2 小时／24 小时混合稳定性通过；今日约 93 分钟容量测试也不等同于该长期混合验收。

本次从停止旧服务（14:39:33）到新入口 ready（17:11:11）约 **2 小时 31 分 38 秒维护窗口**，包含容量和业务测试。原入口请求实测完成后保持新服务运行。两台共同组成一个实例，没有热备，无法承诺无停机切换。

当前保留被动双机检查，监测温度、内存、热限频、boot、链路、进程和 HTTP 状态；不生成测试流量，也不会到时自动停止服务。故障时先停止两个已确认身份的候选，仅在安全条件满足后恢复本次捕获的 int12；身份不明或远程失联时留下待恢复记录。控制端被强杀／失联无法执行该清理，1M 服务的重启后持久恢复尚未验收。

## 21时后的短维护补充

缓存续接优化的首个短窗口在候选构建／测速前因操作脚本兼容性问题中止；**没有新的提速结论**。当前1M、4槽原服务已恢复，原128-token参考输出完全一致，同一监控已恢复新鲜双机检查；窗口23分40秒，无新增热限频。随后第二个窗口完成候选ARM构建，但一项HTTP并发检查失败，依规则在GPU测速前中止；6分28秒内再次恢复同一1M前端，参考输出一致、监控正常、无新增热限频。两次均没有运行A/B测速。后续已修正该HTTP测试缺少明确请求进入条件的问题，本地200项和ARM10项检查通过；这仍不代表GPU提速对照通过。[验收修正证据](../research/2026-10-05-v41-http-admission-check.md)。此次证明的是计划停机后的同版本恢复，不能取代自主故障恢复或长期稳定性验收。[完整窗口记录](2026-10-05-v41-cached-first-comparison.md)。

## 交付范围与后续

已达到当前功能目标：**实际双路 1M、四路短流并发、真实多子任务、原入口可用**。尚未证明四路同时填满 1M、自然语言 1M 质量、从空缓存单次提交 1M 的延迟或 24 小时可靠性。

后续性能重点是新增长文本预填充、并发尾延迟和共享执行通道效率。继续使用 Superpowers 计划及独立审查，先做不占用服务的分析；不再把超长轮作为用户开始使用的前置条件。消融候选现已完成drowzeys原生1.09GB补丁的下载、完整SHA和52张量布局核对，文件保存在隔离目录。尚未接入、测量或验证业务能力保持，当前服务仍使用官方权重。[候选核查记录](../research/2026-10-05-v41-drowzeys-overlay.md)。

## 版本与证据

- 产品来源 `2f6d9d6afbaa951fcd1b97b44fbc8a1f85a14c5c`，前端 SHA256 `157594223c9b24519f7e034670a08954883682c9b22ed9c259967d168e06b6cb`；原生 `ff1a019b34468887bcd15862121e15df0cd76bc1`。产品代码已在本地 main；本轮补齐最终版本的业务验收与部署记录。
- 当前配置：4 槽 × 1M，预填充分块 4096、占空比 50%，speculation／overlap／lookahead 关闭。接入原 `127.0.0.1:18971`，tokenizer 和认证沿用捕获配置。
- [Superpowers 执行计划](../superpowers/plans/2026-10-05-v41-business-ready.md)。主操作证据目录：`/home/developer/.cache/mirage-ops/v41-business-ready-20261005/`。
- [实际双路 1M 验收](/home/developer/.cache/mirage-ops/v41-business-ready-20261005/gate-http2-business-capacity/qualification-result.json)、[满历史交错证据](/home/developer/.cache/mirage-ops/v41-business-ready-20261005/gate-http2-business-capacity/full-1m-native-decode-assessment.json)。
- [全部真实客户端验收](/home/developer/.cache/mirage-ops/v41-business-ready-20261005/gate-http4-business-clients/qualification-result.json)、[当前客户端性能统计](/home/developer/.cache/mirage-ops/v41-business-ready-20261005/final-client-performance.json)。
- [原入口实测核对](/home/developer/.cache/mirage-ops/v41-business-ready-20261005/user-route-validation/assessment.json)、[原始脚本失败记录](/home/developer/.cache/mirage-ops/v41-business-ready-20261005/user-route-validation/failure.json)。
- [部署与回退依据](/home/developer/.cache/mirage-ops/v41-business-ready-20261005/business-activation.json)、[入口 ready 配置](/home/developer/.cache/mirage-ops/v41-business-ready-20261005/business-service-controller/ready-health.json)。
- 历史完整报告保留于 `/home/developer/.cache/mirage-ops/v41-delivery-20261004/PERFORMANCE_REPORT.history-20261005-before-business-ready.md`，包含旧构建失败、修复、对照及恢复记录，不以新结果覆盖旧结果。

## 缓存续接优化的实机进展（10月6日）

已完成A1/B1/B2三例短对照：16K预填充中的缓存短请求首字为12.129/0.056/0.061秒，总耗时30.443/10.886/10.991秒，长请求未变慢；三例正确性与双机运行检查均通过。A2/A3/B3尚待补齐，当前保持已验收的原1M服务，不把部分样本宣称为完整性能结论。第三次窗口843.342秒内恢复，同一参考输出精确一致，无新增热限频。详情见[实机对照记录](2026-10-05-v41-cached-first-comparison.md)。
