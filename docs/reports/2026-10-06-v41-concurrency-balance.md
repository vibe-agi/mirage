# V4.1 active 并发 1–4 有限筛选（2026-10-06）

本轮在固定四份、每份 1,048,576 positions 的历史容量上，保留 **active=4**，结果为 `RETAIN4_SCREEN_SELECTED`。四个 case 的输出、历史、缓存、终止、两 rank 运行与关闭检查均 PASS；只有 active=4 满足全部 28 项时延/耗时门槛。这是该模型、配置和固定请求突发的下区间选择，完整业务资格仍为 **OPEN**。

完整逐请求时间、实际输出计数、缓存/重放工作、native 接纳顺序与占用、门槛余量、rank 累计计数和证据哈希见[脱敏指标 JSON](2026-10-06-v41-concurrency-balance.metrics.json)。

## 范围与身份

实际加载模型为 `drowzeys/DeepSeek-V4.1-Flash-Abliterated-Cybersecurity-Unleashed`，revision 为 `87bb9850e6f49fd20ad9c8516b7817215cbbf5fc+native.bca328eac32b1c4f946258b1eb1b6c61ed19893b7af3e3b05954c65527c9b643`。身份由两 rank 的已加载 activation、health/stop 和既有固定 overlay 交叉绑定；native capability 中的官方模型名称是模型族标签。Root 摘要的空 `model_id` 来自字段未传递，不表示加载了未知模型。

固定 overlap=0、prefetch threshold=3072、quantum=4096、prefill duty=50%、workspace=32768、stream slots=192；只改变 frontend active limit。四份已分配历史始终保留，实际 native 最大占用分别为 1/2/3/4；active=4 不表示 batch decode 或单请求四倍吞吐。

Frontend 源码为 `d61563e0bc5d8a9daecb166fc8ce83aee25bacb2`，实际选用的 ARM executable SHA256 为 `d64c6e835f7b49202cd841e9a8cb02ec2e049c645df9041347d8a316a9dea25f`；native 源码为 `5a2f78c6db07415feda8f49913e7a2b6eae38fa7`，两 rank executable 哈希另列 JSON。源码验证、实际构建验证和模型运行是三层独立证据。

首次 ARM 构建因源文件 mtime=0 与复制的 Cargo 缓存返回旧 executable，缺少新增测试，Root 在任何模型启动前撤销其自动验收。原 receipt、旧 binary 和失败证据保留。修正通过附加 manifest/批准执行 owned package 的离线 clean/build，独立观察新 executable 并完成两端 supersession；原 recipe、原构建脚本预期及批准未改写。修正后 ARM lib/server/interop/HTTP 共 **156 项不同测试 PASS、2 项原有 ignored**；7 项新增 active-limit 测试另行执行 PASS，已包含在 lib 的不同测试数内。Task 1 的源码 CPU 207 PASS/10 ignored 属于另一轮验证，不能代替实际 ARM 或模型证据。

## 实际工作与筛选

先完成六阶段 reference：18 次 native 接纳，含 1 次预期取消；17 次正常输出/历史与既有 reference 精确一致。随后按 **4→1→3→2** 各测一次，每个 case 为 16 个测量请求、16 个 reset、8 个 prime。64 个测量请求均实际输出 **128 tokens**，合计 8,192；96 个 setup 请求实际输出 96，全部 performance 共 8,288。每个 case 的 2,072 outputs 包含 24 个 setup outputs，吞吐均按实际输出计数计算。

| Active limit | cold4 / cached4 / mixed2 / mixed4 聚合 output tokens/s | 归一化得分 | 相对 active4 得分 | 门槛通过 |
| ---: | --- | ---: | ---: | ---: |
| 1 | 2.5429 / 14.6764 / 4.6286 / 4.6044 | 0.913889 | −6.332% | 22/28 |
| 2 | 2.6786 / 14.5638 / 5.2158 / 5.4546 | 0.993276 | +1.804% | 25/28 |
| 3 | 2.7308 / 14.4631 / 5.1810 / 5.4089 | 0.992589 | +1.734% | 27/28 |
| 4 | 2.5938 / 14.3140 / 5.2123 / 5.3393 | 0.975671 | 基准 | 28/28 |

得分为四阶段实际聚合速率分别除以该阶段最高实测值后的等权几何平均。预定规则先要求每阶段耗时 ≤ active4 的 110%，再要求 cached/mixed 每个短请求的 TTFT、nearest-rank p95/max content gap 增量 ≤ `max(active4 的 10%, 0.25 s)`；最后在可行者中选与最佳可行得分相差 ≤5% 的最小 cap。Active2/3 的描述性得分略高，但各有短请求时延失败，因此未入选。所有 confirmation 按预定分支为 **NOTRUN**，没有复测、调参或挑选赢家。

| Active limit | cached4 短请求 TTFT 范围（s） | 失败项及最差超限余量 |
| ---: | ---: | --- |
| 1 | 0.0579–26.9631 | cached short-a/c/d TTFT；mixed2/4 耗时；mixed4 short-d TTFT（超限 56.2675 s） |
| 2 | 0.0576–18.4228 | cached short-b/d、mixed4 short-d TTFT（超限 19.4530 s） |
| 3 | 0.0574–27.4519 | cached short-c TTFT：27.4519 s > 0.4764 s，超限 26.9755 s |
| 4 | 0.0589–0.2264 | 无失败 |

较低 cap 的 cached 短请求可等待约 10–27 s 才收到首段内容，即使该阶段聚合速率略高。TTFT 和 completion 从 HTTP 客户端单调时钟计时，包含 admission、预处理和排队；JSON 保留每个请求的提交/首段/末段/terminal/completion、实际 outputs/elapsed 速率及所有 content gap。Docker 时间是 stdout 捕获观察，不能拆出纯排队、native Begin 或 GPU 时间。相同客户端 barrier 不保证相同 native 到达顺序。

## 有限运行与解释边界

| Active limit | rank0 / rank1 温度范围（°C） | rank0 / rank1 最低 available memory（GiB） |
| ---: | --- | --- |
| 1 | 57–73 / 53–71 | 13.490 / 13.183 |
| 2 | 52–67 / 52–72 | 13.356 / 13.246 |
| 3 | 57–71 / 52–72 | 13.465 / 13.227 |
| 4 | 54–73 / 56–72 | 13.117 / 13.278 |

所有 performance case 最高观测 73°C，各 host 最低 available memory ≥13.117 GiB；SM 时钟观测范围 2398–2411 MHz。没有新增 thermal/boot/link/OOM 事件，两 rank metrics 均 start→close 完整关闭。采样包含 idle 与 load，只证明这五个有限 case 的运行边界。最终五个 owned pair 全部停止、frontend 已退出、legacy guard 保持 paused，无模型/controller/job 留在运行。

Rank 累计计数包括 warmup、reset、prime 和共享请求，不能按请求归因；one-row forward call 不是 output token，host prefill/forward 时间不是 GPU 独占时间。Expert I/O busy 是本 rank 读区间并集，bulk 为可重叠子集，与 host work 也可能重叠，不能相加为墙钟耗时。close 在 Expert/Engram teardown 前记录，不保证覆盖之后全部预取退休；snapshot 成本不含序列化/写入。Rank1 不拥有 Engram，缺失值不能解释为零。缓存为应用 resident history，未声称 OS/SSD 冷缓存。

一次固定顺序、未随机化的筛选及不同 native arrival 限制因果与统计推断；不能由微小速率差宣称显著提速。下一阶段 native5..8 比较需先固定并验证新的容量/内存包与实际 capability，保留同权重输出/历史和同工作量，再测逐请求队列时延、缓存/重放、聚合速率、两 rank 内存/温度与关闭，按预定选择规则及必要反序确认评价。**5..8、填满 1M 的自然语言质量、同时填满长历史、长期稳定/恢复、真实客户端 overlap、独立产品部署均 OPEN**。既有真实 Claude Code 59 请求通过及 report overlap 失败仍是独立证据，不能归因于本次 active-limit 控制。四份 1M 分配不等于 filled1M 质量验证；公开部署默认仍为官方模型，整体目标继续 active。
