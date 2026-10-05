# DeepSeek V4.1 Flash：四状态 resident 性能与累计诊断

2026-10-06，新加坡时间。**实际 drowzeys TP2、四个已分配的 1M 状态，在两次关闭诊断的测量中，冷长输入端到端总吞吐为 3.466–3.572 tok/s；缓存短请求由单路 15.559–15.669 增至四路 18.000–18.175 tok/s，但首内容等待随并发增加。当前最大的可观察优化方向是 prefill Expert 读取与阻塞获取；本次新增诊断，没有证明后端提速。**

四个完整新进程按 OFF1→ON1→ON2→OFF2 顺序完成。同权重公开结果、全部原生输出与终态一致，运行检查通过；继承的真实客户端最终报告交错及质量失败仍开放，native runtime qualification 仍为 **OPEN**。对应的[机器可读摘要](2026-10-06-v41-resident-performance.metrics.json)保留每次、每阶段、每个请求标签的时延与实际计数，以及可复算的累计计数和证据哈希。

## 配置、改动与证据边界

使用 drowzeys 消融模型版本 `87bb9850e6f49fd20ad9c8516b7817215cbbf5fc`，官方基座版本 `dba1be0a40aa45a94ad051997016db3960a90277`；模型内容清单 SHA256 为 `bca328eac32b1c4f946258b1eb1b6c61ed19893b7af3e3b05954c65527c9b643`。包、tokenizer、既有预热 profile、算术和量化保持不变，原始与继承文件只读；未重新量化或下载模型。完整模型、两 rank 包、publication 与旧／新二进制哈希见 JSON identity。对外默认部署仍为官方原版；这里描述选定 drowzeys 实验。

新增 opt-in、每 rank 累计 native 指标，默认关闭。只在已有成功 forward／prefill 完成边界采样，输出独占创建、0600、容量受限的普通 JSONL 文件；未新增线程、同步、collective、协议或调度／数学改变。关闭时不调用诊断时钟或 provider；开启后日志失败会禁用诊断并提示，不改变推理结果或掩盖模型错误。详见[操作说明](../operations/v41-cursor-serving.md)与[测量规格](../superpowers/specs/2026-10-06-v41-resident-performance.md)。

| 固定项 | 值 |
| --- | --- |
| 状态分配／活跃宽度 | 4×1,048,576；活跃请求分组 1／2／4，始终同一四状态 bank |
| TP／prefill | 双 rank；q4096，duty50%；32,768 行 workspace |
| Expert resident／stream 槽 | Head 4,141／192；Worker 4,188／192 |
| I/O queue depth | Head 4,333；Worker 4,380 |
| speculation／prefill overlap／lookahead | 均关闭；同权重、profile、种子、固定请求与预算 |
| 诊断 ON | 最小采样间隔 1,000 ms；每 rank 上限 16 MiB |

新 source 为 `5a2f78c6db07415feda8f49913e7a2b6eae38fa7`。双机 ARM/CUDA native 构建通过；两个实际 raw binary 哈希分别为 `7848a119a89bf1f0f02d96bbc2a47dfe2e28f86eccff27570d82654525fcefb7`、`8a087c8759ec30532434181e549668f91a10b68e040f6fb55da373b47e74af13`。raw 文件不同，strip 后均为 `20b59c21a3cd1ad5a699faff0905fdcf6fb7cb49b055b950f4dd4e5084dba935`；不能把两份 raw 二进制称为逐字节相同。

首次 ARM Release 构建 **FAIL**：FORTIFY 将未消费 `ftruncate` 返回值的警告作为错误。两行修正分别检查 `ftruncate` 与 `lseek` 返回值，保留 `-Werror` 和原有诊断失败语义；新 source 的全新双机构建随后 **PASS**。旧参考 controller 曾因相对 argv 与 stop 客户端的绝对路径校验不一致，在任何 stop 写入前失败；经独立审查的精确身份校正后，两 rank 停止并收集成功。这些是构建／控制操作失败，未发生该轮推理失败或重启；失败尝试保留。Task1 的十二项针对性 CPU 用例、四个相关目标及 portability 修复检查均通过，独立 source review 通过。

## 固定工作量与缓存条件

每阶段四个固定 job，每个实际输出 128 token，即 512 token。cold、cached、mixed 各按宽度 1／2／4 测量，共 36 个 measured 请求、4,608 输出。每个完整 case 另含 36 次 reset、18 次 prime，共 **90 请求、4,662 输出**。四个 case 共 360 请求、18,648 原生输出；这些 setup 计数与 measured 性能分母分开。

cold 的 long A／B／C／D 实际各 16,057 输入 token，测量时 cache-read 为 0。short A／B／C／D 各 237／334／430／525 token，经 prime 后分别复用 236／333／429／524，只剩 1 个 uncached token，cache-creation 均为 0。mixed 固定 longA＋shortB＋longC＋shortD，两个长请求不复用，两个短请求分别复用 333／524。每阶段先重置四 owner；prime 在 measured 区间外。这里的“冷”只描述应用 resident 上下文，无 OS／SSD 冷缓存保证。

**语料限制：四份 long fixture 是重复单字符 padding 加末尾任务，只有标签区别，不是四份多样的自然语言或真实源码 16K 文档。** 当前输出、token 数和 counters 都来自实际执行，但低 consumed-prefetch 比例不能推广到真实代码。这个限制也约束下面的瓶颈判断与下一实验。

每阶段 elapsed 为该阶段各 measured batch 最早 HTTP start 至最后 HTTP end，包含 batch 间实际时间、prefill、排队、duty50 冷却、调度与协议；输出速率为实际 512／elapsed。TTFT 在本文指 HTTP 首个内容 SSE 延迟，包含排队与传输；SSE chunk 数没有当作 token 数，速率不是 GPU decode kernel 速率。

## 关闭诊断的实际性能：两次重复

下表为两个 OFF 测量；TTFT 单位秒，范围后括号为四请求中位数。宽度 1 是四个 job 逐个执行，宽度 2 是两批，宽度 4 是一批；工作量相同。

| 阶段 | OFF1 elapsed s | OFF2 elapsed s | OFF1 tok/s | OFF2 tok/s | OFF1 TTFT s | OFF2 TTFT s |
| --- | --- | --- | --- | --- | --- | --- |
| cold-1 | 147.472 | 147.730 | 3.472 | 3.466 | 27.980–28.789（28.260） | 28.355–28.576（28.490） |
| cold-2 | 143.983 | 144.189 | 3.556 | 3.551 | 53.102–62.521（57.726） | 53.438–62.502（57.956） |
| cold-4 | 143.321 | 144.379 | 3.572 | 3.546 | 101.242–128.074（114.648） | 102.895–129.330（116.082） |
| cached-1 | 32.907 | 32.675 | 15.559 | 15.669 | 0.054–0.058（0.057） | 0.054–0.057（0.056） |
| cached-2 | 28.484 | 28.084 | 17.975 | 18.231 | 0.059–0.117（0.087） | 0.056–0.112（0.083） |
| cached-4 | 28.444 | 28.170 | 18.000 | 18.175 | 0.058–0.217（0.138） | 0.059–0.222（0.142） |
| mixed-1 | 89.438 | 89.612 | 5.725 | 5.714 | 0.057–31.006（14.011） | 0.057–31.175（14.253） |
| mixed-2 | 73.700 | 74.195 | 6.947 | 6.901 | 0.058–31.180（14.193） | 0.056–31.287（14.496） |
| mixed-4 | 74.703 | 73.697 | 6.854 | 6.947 | 0.078–64.872（28.111） | 0.058–64.044（27.646） |

缓存短请求宽度 1／2／4 的总吞吐分别为 **15.559–15.669／17.975–18.231／18.000–18.175 tok/s**，对应 TTFT 总范围 **0.054–0.058／0.056–0.117／0.058–0.222 s**。冷长请求从宽度 1 到 4 总吞吐改善有限，而首内容等待从约 28 s 增到约 101–129 s；这体现同一执行通道上的吞吐与单路等待取舍，不能用四份 1M 容量分配推断四份填满 1M 的性能。

mixed 的长／短首内容等待分开如下，不能用四请求混合中位数掩盖差异。每组两个 job；逐标签 elapsed／TTFT 在 JSON 中。

| mixed 阶段 | OFF1 长 TTFT s | OFF2 长 TTFT s | OFF1 缓存短 TTFT s | OFF2 缓存短 TTFT s |
| --- | --- | --- | --- | --- |
| mixed-1 | 27.964–31.006 | 28.448–31.175 | 0.057–0.057 | 0.057–0.058 |
| mixed-2 | 28.328–31.180 | 28.934–31.287 | 0.058–0.058 | 0.056–0.057 |
| mixed-4 | 56.088–64.872 | 55.167–64.044 | 0.078–0.134 | 0.058–0.124 |

## ON 与 OFF：描述性的诊断开销对照

两个描述性配对为 ON1−OFF1、ON2−OFF2。四进程次序预先固定，未随机；仅每条件两次重复，阶段次序、预热、温度与缓存演变仍是混杂因素。表中百分比为 100×(ON elapsed／对应 OFF elapsed−1)。正数表示该配对更慢，负数表示该配对更快。

| 阶段 | ON1 elapsed s | ON2 elapsed s | ON1 tok/s | ON2 tok/s | 配对1 Δelapsed | 配对2 Δelapsed | OFF／ON 两次elapsed跨度 s |
| --- | --- | --- | --- | --- | --- | --- | --- |
| cold-1 | 147.684 | 148.194 | 3.467 | 3.455 | +0.144% | +0.314% | 0.258 / 0.510 |
| cold-2 | 142.720 | 142.304 | 3.587 | 3.598 | -0.877% | -1.307% | 0.206 / 0.416 |
| cold-4 | 142.106 | 143.273 | 3.603 | 3.574 | -0.848% | -0.766% | 1.058 / 1.167 |
| cached-1 | 32.645 | 32.901 | 15.684 | 15.562 | -0.797% | +0.692% | 0.232 / 0.256 |
| cached-2 | 28.050 | 28.484 | 18.253 | 17.975 | -1.522% | +1.425% | 0.400 / 0.434 |
| cached-4 | 28.098 | 28.466 | 18.222 | 17.986 | -1.217% | +1.052% | 0.274 / 0.368 |
| mixed-1 | 90.234 | 90.016 | 5.674 | 5.688 | +0.889% | +0.451% | 0.174 / 0.218 |
| mixed-2 | 73.506 | 74.482 | 6.965 | 6.874 | -0.264% | +0.386% | 0.495 / 0.976 |
| mixed-4 | 73.406 | 73.866 | 6.975 | 6.931 | -1.737% | +0.230% | 1.006 / 0.461 |

| case | 九 measured 阶段 elapsed 之和 s | 4,608／阶段 elapsed 之和 tok/s |
| --- | --- | --- |
| OFF1 | 762.453 | 6.044 |
| ON1 | 758.449 | 6.076 |
| ON2 | 761.987 | 6.047 |
| OFF2 | 762.731 | 6.041 |

九阶段合计的 ON−OFF elapsed 差为 **−0.525%／−0.098%**，速率差为 **+0.031903／+0.005900 tok/s**。OFF elapsed 两次相差 0.278 s，ON 相差 3.538 s；单阶段差异有正有负。小的负差值与固定次序不能证明日志加速、零开销或统计确定性。上述合计分母是九个 measured 阶段 elapsed 的和，**不是 90 请求整 case 墙钟吞吐**；reset／prime、加载和空闲不计入该速率。所有 ON 的逐标签 TTFT 和完整配对差值也在 JSON 中。

## 每 rank 累计 native 诊断与瓶颈

以下为 clean start→close 的累计差值，涵盖初始 snapshot 后所有成功工作，包括 warmup／reset／prime 与交错请求。开始 snapshot 已有的加载／prewarm 计数不包含在差值中。两个 rank 同时协作，不把其 host 秒数相加为 case 墙钟。指标是 host 调用时间，未测 exclusive GPU 或通信时间；prefill host 时间包括后端等待，排除前端 pacing。q4096／duty50 在 prefill 后施加冷却，仍只有一个物理执行通道。

| case | rank | prefill runs | prefill 输入token | prefill host s | one-row calls | one-row host s | host ms/call |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ON1 | 0 | 127 | 296651 | 360.038 | 4664 | 259.413 | 55.620 |
| ON1 | 1 | 127 | 296651 | 359.972 | 4664 | 258.160 | 55.352 |
| ON2 | 0 | 127 | 296651 | 361.036 | 4664 | 259.966 | 55.739 |
| ON2 | 1 | 127 | 296651 | 360.985 | 4664 | 257.982 | 55.314 |

每 rank 的 4,664 one-row calls 包含末 prompt／warmup 等非输出工作，**不等于 4,664 生成 token**。每 case 的实际生成 token 是单独原生与公开 accounting 验证的 4,662。

| case | rank | decode lookup | hit | miss | hit % | 阻塞获取 s |
| --- | --- | --- | --- | --- | --- | --- |
| ON1 | 0 | 533152 | 530041 | 2850 | 99.416 | 8.922 |
| ON1 | 1 | 586208 | 583274 | 2700 | 99.499 | 7.363 |
| ON2 | 0 | 533152 | 530044 | 2845 | 99.417 | 8.770 |
| ON2 | 1 | 586208 | 583303 | 2673 | 99.504 | 7.279 |

| case | rank | prefill lookup | cache hit | hit % | 逻辑read bytes | read数 | prefetched | used | used % | 阻塞获取 s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ON1 | 0 | 203338 | 142207 | 69.936 | 3140590510080 | 167047 | 167047 | 60648 | 36.306 | 155.851 |
| ON1 | 1 | 212174 | 150214 | 70.798 | 3096879022080 | 164722 | 164722 | 61568 | 37.377 | 129.815 |
| ON2 | 0 | 203338 | 141907 | 69.789 | 3144914657280 | 167277 | 167277 | 60879 | 36.394 | 161.926 |
| ON2 | 1 | 212174 | 150232 | 70.806 | 3098759086080 | 164822 | 164822 | 61579 | 37.361 | 129.006 |

| case | rank | 总Expert逻辑read bytes | read数 | I/O union busy s | 其中bulk subset s | I/O errors |
| --- | --- | --- | --- | --- | --- | --- |
| ON1 | 0 | 3250367447040 | 172886 | 292.626 | 285.945 | 0 |
| ON1 | 1 | 3213330186240 | 170916 | 284.243 | 278.857 | 0 |
| ON2 | 0 | 3260989808640 | 173451 | 294.093 | 287.547 | 0 |
| ON2 | 1 | 3205753528320 | 170513 | 285.148 | 279.722 | 0 |

Expert bytes 是 store 交付的逻辑读取字节，**不是独立测得的物理 NVMe 流量／带宽**。io_busy 是引擎存在 active read 的墙钟区间并集；bulk 是与其重叠的 stream／prewarm 子集，也可能与 forward／prefill host 时间重叠，不能相加或把差额标成 GPU／通信独占成本。阻塞获取时间同样不是可直接相加的独占分解。

这份重复 padding 语料中，prefill host 约 360–361 s／rank，明显大于 one-row host 约 258–260 s；prefill 获取等待约 129–162 s，而 decode 等待约 7–9 s、decode 命中约 99.4–99.5%。prefill 仅约 36–37% 的预取读取被首次 pin 标为 used；未消费部分是读取策略的可检验假设，不是精确可删除的物理浪费或已证明的提速。重复输入可能压窄 Expert 路由集合；必须在多样代码／文本上确认后再采纳。

Head Engram 的累计差值如下；rank1 不拥有 Engram，明确 unavailable，不能填零假装测量。

| case | row refs | cache hits | row reads | read I/Os | read bytes | fill wait s | fills | window restarts | backlog high-water | read errors |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ON1 | 14463120 | 14414546 | 48574 | 97148 | 62233088 | 0.241 | 9726 | 2068 | 6960 | 0 |
| ON2 | 14463120 | 14414546 | 48574 | 97148 | 62233088 | 0.237 | 9726 | 2074 | 5856 | 0 |

两次 Head 都提交 301,315 positions、filled 14,463,120 rows，planner-capacity waits 与 evictions 为 0。fill wait 约 0.24 s，当前证据优先支持检查 prefill Expert 读取，未支持先改 Engram 或 decode prediction。high-water 是峰值，不是累加工作量；其余标量在 JSON 中。

## 指标完整性、采样成本与运行观察

| case | rank | samples | 文件bytes | start→close s | snapshot min／median／max μs | snapshot合计 ms | 完整／cap／error |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ON1 | 0 | 370 | 704092 | 973.875 | 34.592 / 49.344 / 65.105 | 18.266 | PASS／无cap／无error |
| ON1 | 1 | 370 | 501835 | 973.886 | 26.720 / 38.584 / 98.704 | 14.556 | PASS／无cap／无error |
| ON2 | 0 | 374 | 711972 | 1001.428 | 33.758 / 49.303 / 67.949 | 18.382 | PASS／无cap／无error |
| ON2 | 1 | 374 | 507352 | 1001.515 | 29.760 / 38.849 / 55.763 | 14.637 | PASS／无cap／无error |

四个 ON rank 日志均有 start、连续 sequence、可用 snapshot 与 clean close，未触及 16 MiB 上限，无日志错误。snapshot-only 测量约 14.6–18.4 ms／rank，**排除 JSON 序列化与写入成本**，不能用它替代 ON／OFF 总开销对照。采样只发生在成功工作边界，长 prefill 期间可能稀疏，没有 timer 填补；不做逐请求／逐阶段归因。first-last boundary 闭合只证明已观察 counters 的完整性，不证明所有后台／speculative 工作已退休。

| case | rank | controller samples | 采样跨度 s | 含端点观察跨度 s | max °C | min SM MHz | min可用 GiB | 热／boot／link／OOM |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| OFF1 | 0 | 377 | 979.015 | 985.802 | 72 | 2398 | 13.472 | PASS |
| OFF1 | 1 | 377 | 978.986 | 986.712 | 72 | 2398 | 13.307 | PASS |
| ON1 | 0 | 389 | 998.698 | 1005.599 | 65 | 2398 | 13.482 | PASS |
| ON1 | 1 | 389 | 998.700 | 1006.467 | 70 | 2405 | 13.290 | PASS |
| ON2 | 0 | 398 | 1026.198 | 1032.982 | 66 | 2398 | 13.466 | PASS |
| ON2 | 1 | 398 | 1026.279 | 1033.888 | 70 | 2405 | 13.198 | PASS |
| OFF2 | 0 | 387 | 992.708 | 999.404 | 65 | 2398 | 13.426 | PASS |
| OFF2 | 1 | 387 | 992.674 | 1000.300 | 70 | 2405 | 13.279 | PASS |

观察包括加载和空闲，与 measured 阶段分母、native snapshot 窗口分别记录。所有 case 无新增热计数、boot／链路变化或 OOM；Worker 历史软件热计数 **235,324 μs** 未变。实测保持低于 85°C、可用内存至少 8 GiB。有限采样不能解释历史关机原因，也不能证明连续 uptime、无泄漏或长期稳定性；本轮没有重启、改固件／功耗／时钟或长 soak。

## 正确性与尚未关闭的门槛

旧 source 与新 source、诊断关闭、相同权重的独立参考各执行 14 请求（13 正常＋1 有意取消），各 1,804 输出。13 个正常结果的公开内容和原生 token／position／digest／stop／completion 完全一致；各自 timestamped trace 验证 concurrent／family 推进及取消隔离。取消退休 old／new 为 0.233／0.224 s。

性能补充验证另将每 case 全部 90 个公开请求 ID 与收集的权威 Head native stdout 逐一 join，检查唯一接受与终态、实际生成 ID、position／digest／stop／completion，并验证四 case 全量相等；每 case 4,662 输出。裸 stdout 没有带时间的交错证据，不从它推断重叠、inter-token 时延或取消响应；这些属于独立 14 请求 reference。native 与 HTTP 证据同时绑定实际 source、可执行文件和模型加载证明，**HTTP 200 单独不构成 exactness**。

| 项目 | 状态／范围 |
| --- | --- |
| Task1 source／针对性CPU检查；新双机native build | PASS |
| old／new-disabled 同权重14请求reference | PASS；含并发、family、取消隔离 |
| 四case公开accounting／内容与native全量exactness | PASS；各90请求／4,662输出 |
| 四case operating与ON诊断完整性 | PASS；有限采样／累计scope |
| 首次ARM构建；旧reference相对controller stop校验 | FAIL保留；分别经修复后PASS |
| 此前真实客户端六类业务 | PASS，继承旧native结果 |
| 真实客户端实际最终报告交错；简短委派质量对照 | FAIL，继承开放；没有改判 |
| 当前新native真实CLI业务重跑 | NOT RUN；只有合成跨binary exactness |
| 1M自然语言质量／填满1M／四份同时完整1M | NOT RUN；本轮最大输入16,057，不等于容量填满 |
| 8状态／长soak／生产晋升 | NOT RUN；现source仅支持1／2／4状态 |
| native runtime qualification／整体性能目标 | OPEN；报告或source合并不等于生产promotion／总目标完成 |

继承业务与交错／质量失败的具体证据、剩余业务／产品化门槛见[前一报告](2026-10-06-v41-native-overlay.md)及[产品目标规格](../superpowers/specs/2026-10-06-v41-product-target.md)。本报告没有重新执行失败客户端提示词或恢复官方实验服务，没有用合成 exactness 代替真实客户端验收。

## 选定的下一项实验

只比较 **`MIRAGE_V41_PREFETCH_MIN_ROWS=3072` 与 `32769`**，保持 q4096／duty50、四状态、所有预算、profile、权重与其余开关不变。32769 超过 32,768 行 workspace 最大 run，关闭整层 owned-set 预取；现有 native 路由路径仍会先请求实际 touched Experts，不需在本报告改 generic default 或数学实现。当前 counters 支持测试少读未消费 blocks，**没有证明该设置提速**。

风险是失去跨层预取 lead time，可能增加 acquisition stall、TTFT 与短请求等待。下个有界计划须预先固定 practical 回归阈值，在多样真实代码／自然语言文档上确认，并同时通过 cached／mixed 公平性、完整输出／状态 exactness 与 operating gates，才能采纳为该 selected-model 的固定设置。两种非重复代码包、两份不同技术文本的 bounded 16K 确认要求已写入架构假设；不能把 padding-only 结果转移为真实代码收益。更大 quantum、arrival-order overlap、prediction、kernel／collective 优化是后续独立选择，不在本次同时切换。

## 输入证据索引

下列 SHA256 固定本报告实际消费的输入版本。内部 receipt 的机器路径、请求内容／token IDs、容器／进程／boot 标识和大型 artifact tree 不公开；公开 JSON 是白名单数值投影。数值复算使用 JSON cases／comparisons，链路和完整 provenance 由对应 receipt 哈希绑定。

| 输入 | bytes | SHA256 |
| --- | --- | --- |
| `resident-performance-analysis.json` | 8464793 | `24aae5334e9a9389c1703a000fca5075000d938de61281e1b4fcc3f0f9853995` |
| `performance-native-exactness.json` | 278814 | `0fac935ea0f03aa36fbfa647374f9b9b7cea37d408a9a215b72637055445d4b5` |
| `native-reference-acceptance.json` | 54691 | `35ee4c6d721426a780333f1446e77c601b72907775849e6eaab7fb4a58cb622d` |
| `build-pair-accepted.json` | 3059 | `435cfc00e8ed292587b8cbbfb8ac2fe5e562a222acc231aebd8f0bf6f091d06a` |
| `deployment-recipe.json` | 9893 | `7f9c54491045b608b05771cd64c25ff1016dc79a4470f1192f836bf58bb6ce13` |
| `performance-fixtures/schedule.json` | 2853 | `371c2167d25f1d6d2c634e2a33d690c884f399f0bcd4c6a6d9c716c3250e22ce` |
| `performance-fixtures/manifest.json` | 4942 | `66695d8b52f48a5ab09012b13ed9783408f37280062f77de27cbefeaccfb9bcc` |
| `next-prefill-optimization-hypotheses.md` | 16566 | `007a1a4efc5683183f7d7899d82bff9866e769ea9e008f652038ff3346b9b8f6` |
| `relative-controller-stop-review.md` | 2799 | `0bb9d2ff3e3322ff9c1ca10c6e3e9cf2fce9a5d8f99ea67d744e531f7483c832` |
| `docs/superpowers/specs/2026-10-06-v41-resident-performance.md` | 4107 | `e51b1667cf17366d743440871ecf444530059a827d0f409716aa5bf52d0972b9` |
| `docs/superpowers/plans/2026-10-06-v41-resident-performance.md` @ `5529b5a368e9a57cb477041a4390c2da24bf7aa3` | 8359 | `49c7b509c55209f0f21c22b51cb9ba9d359e4b44a68670120ba61642fbadee64` |
| `docs/reports/2026-10-06-v41-native-overlay.md` | 12169 | `1dc0e56c712da306982a4e0594e874ce412d1a9d169d90031405aabdf4e9a75b` |
| `docs/reports/2026-10-06-v41-native-overlay.metrics.json` | 7590 | `89f292755132087683204d5c3ff23f6a7307444514b021810185d6b085e6e1ef` |
| `.superpowers/sdd/2026-10-06-v41-resident-performance/task-1-report.md` | 10605 | `e922c0e560b999246ce4378dd23ac1fa34c452f7eae5d35e4e9ee989a391d0e5` |
| `.superpowers/sdd/2026-10-06-v41-resident-performance/task-1-review.md` | 7656 | `0e52a366bb7033666c5f2e46a5e021891d9e0ee11a0a5b477e621c1016fed41e` |
| `.superpowers/sdd/2026-10-06-v41-resident-performance/task-1-arm-build-fix-report.md` | 4536 | `cd01d76409152bc22e9f163e8aa09481f84daa7ca8d45e85f9d0d61e9a30922a` |
| `.superpowers/sdd/2026-10-06-v41-resident-performance/task-1-arm-build-fix-review.md` | 2356 | `13ce993cc9181a58c84b0f6a526a1734831cd5ab9206e4aa8dbc223007b4e387` |
