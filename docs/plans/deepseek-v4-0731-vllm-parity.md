# DeepSeek-V4-Flash-0731 全常驻 vLLM 对齐计划

状态：2026-09-28，当前 Goal。此计划只处理官方
`deepseek-ai/DeepSeek-V4-Flash-0731` 在两台 DGX Spark 上的全常驻执行对齐；
不扩建通用基础设施，不切换模型，不用 MTP、并发或缓存命中掩盖标量引擎差距。

## 2026-09-28 晚间进展（本轮，优先于下方上午交接快照）

本轮只做逐位不变的提交/放置优化，未改任何 kernel 数学；每项都过了
layer 0/2/3 真实 Package → ModelRuntime 的零容差 sequential oracle（两 rank、
serial/graph/graph+overlap）。全模型测速为同 Package、同 seed=671、16-token、
Graph 模式、三组交错；序列均为旧 Mirage 序列（第 7 token 仍与 vLLM 分歧），
计时区 faults=0、filesystem_bytes=0。

| 配置（累积） | 三次 warm decode tok/s | 中位数 | 相对 baseline |
| --- | ---: | ---: | ---: |
| baseline 135d287 | 18.63 / 18.70 / 18.77 | 18.70 | — |
| cand2：测速路径关闭 trace 拷贝；Router top-k 并行化；WO-A 前 set_position/16 KB memset 删除 | 19.79 / 19.84 / 19.87 | 19.84 | +6.1% |
| cand2 + Resident 权重 activation 期拷入 device 内存 | 22.52 / 22.58 / 22.60 | 22.58 | +20.8% |

改动与依据：

- 旧测速二进制无条件传入调试 trace 指针，每 token 约 850 次 D2D、50 MB 拷贝
  都算在成绩里；`--generate/--prefill-scalar/--smoke/--serve-stdio` 现在传空指针，
  Oracle 模式不变。
- `learned_route` 原为单线程串行扫 256 个 Expert（65 µs/层 × 40 层 ≈ 2.6 ms/token）；
  新实现 256 线程各算一个 Expert 的 rank，保持"分数降序、同分 id 小者优先、
  NaN/-inf 不入选"和原 warp shuffle 求和顺序，116,000 组随机/对抗用例四个输出
  逐位一致，compute-sanitizer 无错误；新 CTest `mirage_deepseek_v4_router_topk_test`。
- Resident pack 原走 `MemoryKind::host_mapped`（`cudaHostRegister`），同一 WO
  DeepGEMM kernel 比 vLLM 慢约 30%（104.5 vs 77.9 µs）。V4 harness 新增 opt-in
  `MIRAGE_V4_RESIDENT_DEVICE_COPY`：activation 期 `cuMemAlloc` + 拷贝 + 逐字节回读，
  沿用 Qwen `ResidentImageFactory` 先例，不是 launch-time 分配；Activation Manifest
  需把 `cuda_uma_ceiling_bytes` 提高 10 GiB（DGX 上各 Package 旁的
  `activation-devcopy.json`）。loader 仍保留 mapped 源镜像，后续可在通用层释放。

cand3b（cand2 之上）：HC 的 scale_mixes+sinkhorn、hc_pre+rmsnorm 各融成一个 kernel
（20,725,000 值 0 失配，含 TileLang sinkhorn 的 SASS 级 expf/FMA 复现）；shared
gate+up 合成一次 N=2048 launch、wq_a+wkv 合成一次 N=1536 launch（复用现有 cubin，
M=1 时 N 只出现在受 `row < M` 保护的 C 寻址中），需要新的 `-fused-input-projections`
Package（resident pack 字节数不变 8,958,681,088，两机 plan_sha256 一致）。
layer 0/2/3 × serial/graph/graph+overlap 共 9 组新 Package 零容差门 + 2 组旧 Package
兼容门全部通过（两 rank）；两机 CTest 24/24（含新增 router/HC 单测）。

第二轮交错测速（同上口径；每次运行前在两机 drop page cache + compact，原因见下）：

| 配置 | 三次 tok/s | 中位数 | 相对 cand2+device |
| --- | ---: | ---: | ---: |
| cand2 + device 放置（锚点） | 22.52 / 22.52 / 22.60 | 22.52 | — |
| cand3b + 旧 Package + device（= HC 融合） | 22.91 / 22.83 / 22.85 | 22.85 | +1.5% |
| cand3b + 融合投影 Package + device | 23.97 / 23.91 / 23.82 | **23.91** | +6.2% |

23.91 tok/s 为 vLLM FP8-KV control（26.216）的 **91.2%**，首次过 90% 阶段门；仍是
p16 有界图上的 16-token 口径，256-token 正式门和真 Prefill 尚未做。相对上午
baseline 18.70 累计 +27.9%。

测量环境注意：两机各拷贝 147 GB expert pack 之后的首个运行，cand2+device 只测到
17.68 tok/s（同 binary、同 Package、序列一致），下一运行 22.96，`echo 3 >
drop_caches; echo 1 > compact_memory` 后回到 22.64。UMA 上回收几十 GB page cache
与 90 GB GPU 分配同时发生时会争用带宽；此后每次计时前统一清缓存，且不与
Package 构建、sanitizer 构建或大文件传输并发。

attention overlap（`MIRAGE_V4_ATTENTION_OVERLAP`）在融合投影 Package 上的交错 A/B
（cand3b + device 放置，三轮，清缓存）：

| 变体 | 三次 tok/s | 中位数 |
| --- | ---: | ---: |
| graph | 23.85 / 24.03 / 23.83 | 23.85 |
| graph + attention overlap | 24.79 / 24.77 / 24.90 | **24.79** |

+3.9%，超过 3% 保留门，采用。上一版 overlap 候选未过门，是因为当时 wkv 在辅助流
上排在 compressor 之后；融合投影后 wkv 随 wq_a 在主流一次发射，辅助流只剩
compressor 尾部，两路更均衡。24.79 = vLLM 26.216 的 94.6%。

cand4b（cand4 + indexer cache 槽位修复）：两机 CTest 26/26；4 组旧/qkva Package 兼容门 +
12 组全开关 layer Package 零容差门（serial/graph/graph+overlap × shared overlap 开关）全部
通过。修复的 bug：KV 连续化后 ratio4 prepare 只有 6 个 mutable state，而
`score_ratio4_indices` 仍读 `states[6]`（越界野指针，GPU 执行失败）。

第三轮交错测速（cand4b，device 放置，graph + attention overlap，三轮清缓存；同时记录
含 token 上传/回读的整循环 wall 口径 `warm_loop_tok_s`，两口径差 <0.03%）：

| 配置 | 三次 tok/s | 中位数 | 备注 |
| --- | ---: | ---: | --- |
| A：qkva Package | 24.95 / 24.82 / 24.86 | **24.86** | 6/6 次运行序列正确，**当前采用** |
| B：全开关 Package | 25.20 / 25.03 / 失败 | — | 第 3 轮冷/暖两遍生成不一致，偶发非确定性，不采用 |
| C：全开关 + shared∥router 侧流 | 24.81 / 24.91 / 25.03 | 24.91 | 低于 B，侧流不采用 |

B 独有、且 layer 门覆盖不到的特性（contiguous-kv 的整模型组合、Plan 顺序
router→shared→experts、BF16 routed、只在 full Package 里的 local argmax）之一存在偶发
问题，正在复现与二分。24.86 = vLLM 26.216 的 94.8%。

B 的复现（2026-09-29 凌晨，cand4b + 全开关 Package，每次运行前清缓存）：8 次有效运行
全部序列正确（`7380b861`），未复现失败。

| 变体 | tok/s |
| --- | --- |
| graph + overlap + device 放置 | 24.98 / 24.97 / 25.02 |
| graph + device 放置 | 24.15 / 24.29 / 24.04 |
| graph + overlap + mapped Resident | 22.51 / 22.41 |

另有 1 次运行在启动时被测试脚本改动打断，不计入。累计 B 全开关 11 次有效运行、1 次失败；
失败那次两 rank 同时报 cold/warm 序列不同，但旧 harness 没有打印两条序列。harness 现在
失配时打印两条序列，并新增不计时的压力模式：`MIRAGE_V4_GENERATE_REPEATS=N`
在同一 session 里重放 N 遍，逐遍与 cold 序列比较；再加 `MIRAGE_V4_GENERATE_REOPEN=1`
时，每遍重新开 session、重新捕获 graph。一次加载就能检几十遍。在复现或排除之前，
仍采用 A。

**非确定性已复现，而且不限于 B（2026-09-29 04:00–04:50）。** 压力模式另外对每一步的
final hidden 做 FNV 哈希，所以任何数值差异都能抓到，不只是 argmax 翻转。结果如下
（cand4c/cand5，graph，device 放置，16 token 一遍）：

| 配置 | 遍数 | hidden 不同的遍数 | token 不同的遍数 | 首个不同 step |
| --- | ---: | ---: | ---: | --- |
| B graph+overlap | 42 | — | 1 | 6 |
| B graph+overlap | 100 | 2 | 2 | 3、6 |
| B graph（无 attention overlap） | 100 | 1 | 1 | 1（序列从第 2 个 token 起完全不同） |
| B graph+overlap，每遍重开 session | 22 + 50 | — / 1 | 1 / 1 | 6 |
| A graph+overlap | 42 | — | 0 | — |
| A graph+overlap | 100 | **6** | 2 | 7、7、10、13、14、15 |

合计约 3% 的遍出现数值差异。其余遍 16 步的 hidden 全部逐位相同，所以这是罕见的竞态，
不是每次都有的累加顺序噪声。已排除的方向：
- B 独有特性：A 同样出现。
- compressor 侧流：无 attention overlap 时同样出现。
- PDL：DeepGEMM 在任何 TMA 读之前调用 `cudaGridDependencySynchronize`；WO-A quant 在读
  `w.sparse` 之前执行 `griddepcontrol.wait`。

第 7 个 token 是 16038 / 6287 / 11534 三者近乎平局（vLLM 取 6287），最容易翻转。但也见过
第 2 个 token 就大幅偏离的情况，所以扰动有时很大。

当前头号嫌疑是 B12X W4A16 fused MoE（b12x 0.15.3，A、B 共用）的网格级 sense-reversal
屏障：非最后到达的 CTA 用 relaxed `atom.global.add` 计数，之前没有 release fence。只有
最后到达者做了 `membar.gl`。因此一个 CTA 刚写的 fc1 tile，可能在别的 CTA 越过屏障读取时
仍未对全 GPU 可见。fc1 与 fc2 共用同一块 `fc` 缓冲，而且跨 43 层复用，读到的会是旧值。

单独压测：同一层权重，两组输入交替，两台机各 2×60,000 次发射，全部逐位一致。所以孤立
运行时复现不了。已用同一 b12x 源码加一行 `threadfence()` 重新冻结：
- 冻结工具链可复现。原版重新冻结出来的 4 个产物与已接纳的逐字节相同。
- 加 fence 版只有 `fused.o` 不同（`1c142f14…`，多 48 字节），头文件与 Top-K sum 不变。

CMake 同时接受两个 fused object。全模型验证（fenced，A/B 各 150 遍）正在进行。

**更可能的根因在 harness。** 代码审查发现，generate 循环、压力 pass 和 Oracle 循环每一步都用
`cuMemcpyHtoD` 从 pageable 栈变量上传 token，走的是 legacy 默认流。随后 graph 在 non-blocking
的 session stream 上发射，两者之间没有任何排序。按 CUDA 文档，pageable H2D 拷进 staging 就会
返回，DMA 未必完成。所以 embedding 偶尔会读到上一步的 token，例如 step 1 读到种子 671，第 2 个
token 就大幅偏离。这与所有观察一致：罕见、与配置和 overlap 无关、有时扰动很大。服务路径每次
上传后都做 `synchronize_inputs`，不受影响。

harness 现在在上传与计时起点之间加 `cuCtxSynchronize()`，`warm_decode` 口径不变。

**已证实。** cand6h 用的是 admitted B12X（未加 fence），只加了这次同步：

| 配置 | 遍数 | token 失配 | hidden 失配 | warm_decode tok/s |
| --- | ---: | ---: | ---: | ---: |
| A graph+overlap | 150 | 0 | 0 | 25.38 |
| B graph+overlap | 150 | 0 | 0 | 25.58 |

修复前 A 为 6/100。若问题仍在，150 遍全过的概率约为 1e-4。所以非确定性来自 harness，runtime
和各 kernel 是确定的；服务路径一直有同步，不受影响。B 配置因此不再有正确性顾虑。

B12X 屏障 fence 不是这个问题的原因。它在内存模型上仍是更严谨的写法，fenced 冻结产物保留
待定，不影响默认构建。

## 2026-09-29 凌晨：逐位不变的 kernel 替换（cand5 / cand6）

Profile 与关键路径分析（stage7 的 sqlite，Mirage 与 vLLM 逐层对照）：43 层合计 Mirage 37.36 ms，
vLLM 31.94 ms，多出 +5.42 ms。层内两边 GPU 空闲都只有约 0.5 ms，差距全是多出的 kernel 时间。
各层均值的主要差距如下（ratio4 / ratio128）：

| 差距来源 | µs/层 |
| --- | --- |
| Q 路 | +109 / +43。qkv_a 12 CTA，与 compressor GEMV 抢带宽时 163 µs，单独 48 µs |
| shared expert 串行 | +94 / +95。vLLM 与 router 链并发 |
| join 之后的 indexer | +65（仅 ratio4） |
| act_quant | 每步 172 次、共 879 µs 在关键路径上；vLLM 为 202 µs |

改动全部逐位不变。以下每项都与冻结 cubin 在随机和边界输入上逐字节比较，并跑了 11 组
layer 0/2/3 零容差门（qkva、旧、全开关三种 Package；serial、graph、graph+overlap）：

- **act_quant 单行孪生**（cand5）：`graph_glue.cu` 的 `act_quant_row` / `act_fake_quant_kv` 覆盖
  hidden 4096、q 1024、kv 448、wo 8192、shared 1024/2048 六种形状。
  - 另有三个融合：`hc_pre_norm`+quant、weighted_rmsnorm(1024)+quant_q、kv_norm_rope+quant_kv。
  - 约 5,000 万个值 0 失配，Inf/NaN 输入也一致（scale 走 `__nv_fp8_e8m0` 同一转换）。
  - 单次发射 6.15 → 2.05 µs。
  - `MIRAGE_V4_AOT_ACT_QUANT=1` 回退到冻结 cubin。
- **M=1 fp8 GEMM 孪生**（cand6，`fp8_gemv.cu`）：每个输出列使用同一条
  `mma.sync.m16n8k32.e4m3` 链、同一片段位置、同一 `fma(C, sa*sb, acc)` 推进。
  - 每 warp 8 列，4 级 cp.async 环，让 N=1536 用 48 个 CTA 而不是 12 个。
  - 7 种调用形状 0 失配。
  - L2 热微基准：qkva/wq_a/wkv/w13 为 24.6 → 8–10 µs；wq_b 为 14.0 → 16.4 µs（更慢）。
  - `MIRAGE_V4_AOT_FP8_GEMM=1` 回退。

测速用新的**进程内 A/B**：`MIRAGE_V4_AB_VARIANTS` 按变体掩码切换 kernel，每轮重开 session、
重新捕获 graph，交错计时，并校验 token 与 hidden 哈希。配置 A 每变体 6 轮的中位数：

| 变体 | tok/s |
| --- | ---: |
| AOT act_quant + AOT fp8_gemm（等价 cand4c） | 24.90 |
| act_quant 孪生（cand5） | 25.27（+1.5%） |
| + fp8 GEMM 孪生（cand6） | 25.27（持平；按 kernel 的 profile 待看） |

跨进程两轮复核（cand4c vs cand6）：24.88 / 24.77 vs 24.97 / **25.37**，约 +1.4%；25.37 为 vLLM
26.216 的 96.8%。

配置 B 中 shared 与 router / experts 并行都没有收益（25.57 / 25.50 / 25.50）。原因是 shared 的
launch 在 fork 后立刻 join，从未真正并行，已修复待重测。另外 B12X 144 个 CTA 带网格屏障，
几乎占满 SM，能否与 shared 真正并行也有疑问。

**后续测量（cand6h/cand7，2026-09-29 06:00–06:20）：**

- **shared 真正并行。** fork 后不在 launch 内 join，改由 routed launch 或 FFN combine 负责 join。
  进程内 6 轮中位数：
  - 关：25.50
  - join 在 routed launch：25.46
  - **shared 与 routed Experts 并行（join 在 combine）：25.73（+0.9%）**

  每轮都稳定领先，0 失配。进一步把 shared 排到 router 之前需要新的 Plan 顺序：
  `specialize_deepseek_v4_shared_before_router`，构建开关 `--shared-before-router`，已有单测。
  p16/p256 全量包已在两机构建（SBR，plan_sha256 `3211c83a…`）。
- **fp8 GEMM 孪生的 profile 结论**（cand6h，AOT 对孪生，同一二进制）：
  - K=4096 的小 grid 形状收益大：qkva 126.6 → 73.7 µs，w13 58.5 → 50.2 µs。
  - 但 qkva 腾出的带宽被主流拿走，侧流上 compressor 的 cuBLAS GEMV 变慢：1024 行 63 → 91 µs，
    512 行 35 → 62 µs，侧流成了关键路径。
  - K=1024 的 wq_b 在孪生下更慢（85.8 → 107.3 µs）。
  - 因此 cand7 只对 K=4096 形状用孪生，变体位 128 可强制全用。
- **graph 对无 graph**（进程内）：24.81 对 23.31，+6.4%。
- **cuBLAS gemvx 已逐位复刻**（subagent 读 cublasLt 13.1.1 的 sm_120 SASS；GB10 上与 cuBLAS
  对比 175/175 逐位一致）：
  - 每行由 Tx 个线程承担。线程 t 从 +0 起，按 k = t, t+Tx, … 升序做 `fma(A, x, acc)`。
  - 然后在 shared memory 里做对半树 `s[t] + s[t+w/2]`，输出 `fma(α, s, +0) + 0`。
  - cuBLAS 选 Tx 的规则：m ≥ 16384 与 768–1024 用 16；≤448 与 1536–8192 用 32；512–640 用
    (16, 8)。
  - HC 的 `dot_kernel` + `reduce_1Block` 两段式也已复刻。
- **LM head 孪生**：`bf16_gemv.cu`，16 字节行加载并经 per-warp tile 转置，算术相同。64640×4096
  分片从 3.10 ms 降到 2.28 ms，已到纯读带宽上限（2.31 ms）。约省 0.8 ms/token，在 cand8 中
  验证；`MIRAGE_V4_AOT_LM_HEAD=1` 或变体位 256 回退到 cuBLAS。
  - cand8 单测：m ∈ {64640, 129280, 1024}（Tx16）与 {256, 4096}（Tx32）× 四类数据，全部逐位
    一致；两机 29/29 CTest 通过。微基准（Head）cuBLAS 3009 µs，孪生 2183 µs。
  - **整模型进程内 A/B**（stage17c，SBR Package + shared overlap，8 轮交错）：孪生中位
    **26.57**，cuBLAS 26.03，**+2.1%**。孪生最慢一轮 26.41，仍快于 cuBLAS 最快一轮 26.12。
    两 rank 的 token 与逐步 hidden 哈希 0 失配，序列 md5 `7380b861`。注意变体 0/256 都清掉了
    位 4，即这两组 shared 没有与 Experts 并行。
  - 同一进程首个 session（默认开关，含 shared 与 Experts 并行）：warm decode **27.03 tok/s**
    （554.8 ms / 15 token），cold 首 token 40.5–67.7 ms。旧 vLLM 对照为 26.216，同日对照见
    stage19。

**SBR（shared FFN 排到 router 之前，cand8，stage18，2026-09-29 07:21–08:06）：**

- 零容差门 6/6 通过（SBR layer Package）：
  - layer 0/2/3 graph+overlap（shared overlap + shared 与 Experts 并行）；
  - layer 2 graph+overlap 不开两种 shared 并行；
  - layer 3 serial；layer 2 graph + shared overlap。
- 压力：60 次重复生成，token 与逐步 hidden 哈希 0 失配，warm decode 27.01 tok/s。
- 跨进程 3 轮交错（device copy，shared overlap + shared 与 Experts 并行，每次运行前清 cache）：

  | 配置 | r1 | r2 | r3 | 中位 |
  | --- | ---: | ---: | ---: | ---: |
  | B（all Package） | 26.24 | 26.41 | 26.33 | 26.33 |
  | **SBR Package** | 26.80 | 26.77 | 26.85 | **26.80**（+1.8%） |

  16 token 口径下，SBR 比旧 vLLM 16-token 对照（26.19）快 2.3%。
- **256-token（p256 SBR Package，3 次）：25.64 / 25.66 / 25.53 tok/s，中位 25.64**。
  - prefix16 与 p16 序列一致，256 token md5 `3dc8163a`，三次相同。
  - 这个数比 vLLM 的 256-token 对照 26.216 **慢 2.2%**。vLLM 从 16 token 到 256 token 不变
    （26.19 → 26.216），Mirage 却从 26.8 降到 25.6。
  - 原因待查：stage18b 会测 p256 Package 只跑 16 token 的速度，并对 256-token 运行做 nsys，
    按位置统计每步时间和逐 kernel 早晚对比。
  - **正式门以 256-token 为准，所以此时对齐尚未达成。**
- **同日 vLLM FP8-KV 对照**（stage19，2026-09-29 08:18，按 2026-09-28 的启动参数重建容器；
  prompt `[671]`，greedy，1 次预热 + 3 次，取中位）：

  | tokens | vLLM 各次 steady tok/s | vLLM 中位 | Mirage cand8 SBR 中位 | Mirage / vLLM |
  | ---: | --- | ---: | ---: | ---: |
  | 16 | 26.03 / 26.33 / 26.24 | 26.24 | 26.80 | **+2.1%** |
  | 256 | 26.01 / 26.06 / 26.01 | 26.01 | 25.64 | **−1.4%** |

  vLLM 自己从 16 到 256 token 也慢了 0.9%，Mirage 慢了 4.3%。vLLM 的 256-token 序列在第 7 个
  token 与 Mirage 分叉（vLLM 6287，Mirage 16038；这里是三方近似平票，此前已记录）。之后两边
  生成不同的续写，但每步工作量相同。Mirage 的序列与官方参考逐位一致。
- **p256 变慢的原因**（stage18b，cand8）：
  - p256 Package 只跑 16 token：26.55 tok/s，比 p16 Package 慢 0.9%。这部分来自固定容量：
    sparse attention 的 topk 为 128+64，Indexer 按 64 行打分。
  - 256-token 运行的 nsys 按 16 步分桶，每步从 38.66 ms（第 0–15 步）涨到 41.56 ms（第
    240–255 步）。增长几乎全部来自两个 kernel：
    - `ratio4_scored_indices`：3.5 → 84.4 µs/次，21 次/步，末段 +1.70 ms/步。它由单个线程对
      count = (p+1)/4 行做选择排序，复杂度 O(count²)。
    - `sparse_attn_kernel`：30.4 → 56.3 µs，43 次/步，末段 +1.11 ms/步。它只有一个 CTA，窗口和
      压缩行变为有效后，每个 16 行块都要真正加载 KV。
  - 修复：`ratio4_scored_indices` 改为每个线程并行计算自己的名次。没有 NaN 时，（分数降序、同分
    行号降序）是严格全序，结果与原选择排序逐位相同；出现 NaN 时仍走原选择排序。已有的
    `position_kernels_test` 在 capacity 4/64 的全部位置上与冻结 cubin 比对。sparse attention
    的逐位孪生（双缓冲 KV、跳过全遮蔽块）由子任务开发。

**cand8 SBR profile 关键路径**（子任务分析，全文见 scratchpad `cp18/REPORT.md`）：

| 每层 µs | Mirage cand8 | vLLM | 差 |
| --- | ---: | ---: | ---: |
| ratio4 | 916.4 | 814.4 | +102.0 |
| ratio128 | 745.0 | 691.2 | +53.7 |

- ratio4 的 compressor 侧分支是关键路径：
  - join 等待 41.8 µs；
  - wq_b 发射前还有 20.3 µs 停顿，因为 cuBLAS gemvx g256 每块 164 寄存器，占满寄存器堆；
  - join 之后 Indexer 还有 66.4 µs。
- FFN（SBR）：
  - router 链从 28 µs 涨到 55.6 µs，`learned_route`/`checked_routes` 与 w13 并行时慢 4–5 倍；
  - B12X 慢 10.5%；
  - shared down-GEMM 与 B12X 争 SM，要等 66–70 µs 才能上 SM。
- 整层带宽利用约 160 GB/s，字节下限约 26 ms/步，实测 38.3 ms。

**cand9 合集（2026-09-29 上午，全部逐位不变，验证见 stage20h）**：

| 改动 | 开关 / A/B 位 | 单测 |
| --- | --- | --- |
| compressor 投影改为一次 grouped gemvx 孪生：ratio4 为 1024/1024/256/256，ratio128 为 512×2，Tx 按 cuBLAS 规则 | `MIRAGE_V4_AOT_COMPRESSOR_GEMV`；位 512 回 cuBLAS | 两组 × 4 类数据 0 失配。L2 冷：ratio4 134.9 → 107.5 µs，ratio128 57.7 → 40.1 µs |
| ratio4 的 Indexer query（index WQ-B + rope + hadamard + quant）挪到 compressor join 之前，放在主流上；侧分支的 pooled index 行改用 index_logits 暂存 | `MIRAGE_V4_INDEX_AFTER_JOIN`；位 1024 回旧顺序 | layer 门 |
| ratio4 compressor 侧流改用最高优先级（-5）；graph 按节点优先级实例化（`cudaGraphInstantiateFlagUseNodePriority`，通用 runtime，默认优先级下行为不变） | `MIRAGE_V4_SIDE_PRIORITY`；位 2048 | 探针：捕获节点保留 -5，高优先级分支 80 µs 完成（普通优先级 875 µs） |
| compressor 行在两个 TP rank 间对半切，第二个 NCCL communicator 在侧流上做原位 all-gather（Tx 仍按完整 m 取） | `MIRAGE_V4_SPLIT_COMPRESSOR=1`；位 4096 关 | layer 门 |
| `checked_routes`/`hash_route` 先一次发出全部 load | 无开关（输出相同） | layer 门 |
| `ratio4_scored_indices`：单线程选择排序改为每线程并行算名次；出现 NaN 时仍走原选择排序 | 无开关 | `position_kernels_test` 对冻结 cubin，capacity 4/64 全部位置通过 |
| HC 系数链 4 次 launch 合成 2 次：点积孪生直接读 bf16 state，再做 reduce_1Block 孪生 + scale/sinkhorn | `MIRAGE_V4_AOT_HC_COEFF`；位 131072 回旧链 | `hc_coeff_test` 480 组 0 失配；14.4 → 10.3 µs/链 |
| sparse attention 孪生：2 个 cluster × 8 CTA、cp.async 双缓冲、全遮蔽块照原样处理（NaN、±0 与 cubin 一致） | `MIRAGE_V4_AOT_SPARSE`；位 8192 回 cubin | 25,200 组 0 字节失配；23.6–39.6 → 4.4–5.8 µs |
| L2 预取道：HC 时预取 WQ-A\|WKV，sparse 前预取 WO-A，WO-A 时预取 WO-B | `MIRAGE_V4_L2_PREFETCH=mask`（默认关）；位 14/15/16 | 微基准：12 MiB 预取使后续 16 MiB 流读 54 → 28 µs |

stage20h（cand9 二进制 `/tmp/mirage-v4-cand9-20260929`，10:02–11:xx）：

- 两机构建，Head 31/31 CTest。
- 零容差 layer 门 16/16 全过（SBR Package）。覆盖默认配置、侧流优先级、TP 切分（graph、serial，
  以及切分 + 优先级）、L2 预取 7（layer 0/2/3）和旧调度，含 graph、serial、graph+overlap 各路径。
- 压力（切分开）：60 次，token 与逐步 hidden 哈希 0 失配，warm decode **29.20 tok/s**。
- **256-token（p256 SBR）：切分开 29.08 tok/s，切分关 28.01。** md5 `3dc8163a`，与 cand8 相同。
- 进程内 A/B（16 token，都开位 4，每组 8 轮取中位，全部 0 失配）：

  | 变体 | 含义 | tok/s | 相对默认 |
  | --- | --- | ---: | ---: |
  | 4 | 新默认（含切分，不预取） | 29.10 | — |
  | 4100 | 不切分 | 28.09 | 切分 **+3.6%** |
  | 516 | cuBLAS compressor（不切分） | 27.74 | grouped 孪生 +1.3%（对 4100） |
  | 1028 | Indexer 在 join 之后 | 28.66 | 提前 **+1.5%** |
  | 2052 | 侧流最高优先级 | 29.07 | ≈0，不采用 |
  | 5636 | cand8 的调度 | 27.59 | 调度合计 **+5.5%** |
  | 131076 | 不融合的 HC 链 | 28.87 | HC 融合 +0.8% |
  | 8196 | cubin sparse attention | 28.37 | sparse 孪生 **+2.6%** |
  | 132 | K=1024 也用 fp8 孪生 | 28.68 | −1.4%，不采用 |
  | 16388 | L2 预取 WQ-A\|WKV | 29.36 | +0.9% |
  | 32772 | L2 预取 WO-A | 29.15 | +0.2% |
  | 49156 | 预取两者 | 29.65 | +1.9% |
  | **114692** | **三处全部预取** | **29.89** | **+2.7%** |

- 跨进程交错（cand9 开切分、不预取；device copy；每次运行前清 cache）：

  | tokens | cand8 | cand9 | 提升 | 对同日 vLLM |
  | ---: | --- | --- | ---: | ---: |
  | 16 | 26.81 / 26.96 / 26.72（中位 26.81） | 29.39 / 29.13 / 29.27（中位 **29.27**） | +9.2% | +11.5%（vLLM 26.24） |
  | 256 | 25.73 / 25.68 | 28.92 / 29.10（约 **29.01**） | +12.9% | +11.5%（vLLM 26.01） |

  所有运行的序列 md5 都与参考一致（16 token 为 `7380b861`，256 token 为 `3dc8163a`）。
- 结论：最终配置为 cand9 + `MIRAGE_V4_SPLIT_COMPRESSOR=1` + `MIRAGE_V4_L2_PREFETCH=7`。

**正式复核（stage21，11:32–12:41，最终配置）**：

- 压力：16 token 60 次、256 token 5 次，token 与逐步 hidden 哈希全部 0 失配；warm decode 分别为 30.19
  和 29.92 tok/s。
- 三轮交错，每次运行前清 cache：

  | tokens | 最终配置 | cand8 | 同日 vLLM（12:38 重测） | Mirage / vLLM |
  | ---: | --- | --- | ---: | ---: |
  | **256** | **29.91 / 29.92 / 29.91** | 25.71 / 25.73 / 25.73 | 26.36 | **+13.5%** |
  | 16 | 30.08 / 29.97 / 29.76（中位 29.97） | — | 26.22 | **+14.3%** |

  序列 md5：256 token 为 `3dc8163a`，16 token 为 `7380b861`，每次都与参考一致。
- **结论：V4-0731 全常驻 TP2 decode 在正式 256-token 口径下比同日 vLLM 快 13.5%，且与冻结参考逐位
  一致。"对齐并超越 vLLM" 的目标达成。**
- 同日 vLLM prefill 探针（原始 token prompt，流式）：

  | prompt | TTFT | prefill tok/s | 之后 decode tok/s |
  | ---: | ---: | ---: | ---: |
  | 2,048 | 1.28 s | 1598 | 31.7 |
  | 8,192 | 3.78 s | 2166 | 27.4 |
  | 32,768 | 21.8 s | 1504 | 26.6 |
  | 131,072 | 74.5 s | 1759 | 29.8 |

  这是 agent 服务工程中 prefill 的对标目标（见 `deepseek-v4-0731-agent-serving.md`）。

ASan/UBSan（RelWithDebInfo + `-fsanitize=address,undefined`，cand4 源码）层门：
qkva Package 的 layer 0/2/3 graph+overlap 与旧 Package 的 layer 2 serial 四组，两 rank
exit 0、数值门通过、0 sanitizer 错误。Graph 变体只报 libcuda 在 `cuGraphUpload` 内部
保留的 200 字节（`cudaGraphExecDestroy` 后驱动不释放，Mirage 侧模板 graph/exec 释放
路径核对完整），已加带注释的 LSan suppression；LeakSanitizer 在 atexit 钩子里
`_exit` 会吞掉 stdout 缓冲，harness 判定行改为显式 flush。

cand4（cand3b 之上，五个并行子任务合并，全部逐位不变，待 GPU 验证）：KV 窗口与
压缩行合并为一块 state（去掉每 token 80 次 D2D）、Q/KV 的 norm+rope 融合、routed
输出直接 BF16、LM head local argmax（16 字节 all-reduce 代替 517 KB）、shared FFN
与 router 链并行且不与 B12X 重叠（Plan 顺序改为 router → shared → experts）、
device copy 后释放 mapped 源镜像、plugin 拒绝时报 node/kernel_id、launch 路径不再
每次 cuInit、256-position Package 支持（p16 Plan 逐字节不变）。结果见后续追加。

DeepGEMM provider 迁移的准备（未执行，代码在工作区外的 worktree 补丁中）：按 WO-B 链路
解码出 packed-UE8M0 激活量化、`[K/512][M]` int32 scale words、每个编译期 M 一个 cubin、
5 个 TMA 描述符 + PDL 的通用化；修正后的预期只有约 1.5–2 ms/token（约 4%）：wq_b
（16 MB，107.7 → 约 80 µs）是唯一大项，indexer wq_b 约 0.3 ms，shared 合计 ≤0.3 ms，
而 wq_a+wkv 的融合 launch（45 µs）已经快于 vLLM 的 DeepGEMM 实例。这是数值契约
变化（累加顺序不同），需要像 WO-A 那样单独绑定 provider 参考；在 cand4 的新
profile 出来之前不执行。

同工作量 vLLM/Mirage 逐算子对照（已有 sqlite，未新跑）：vLLM 每 step 1,764 个
kernel，10.6 ms 重叠几乎全部来自 Q 路 ∥ compressor/indexer 路和 shared ∥ router
链的跨流并发，PDL 只占 0.65 ms；vLLM 同输入投影全部融合，所有 FP8 线性层用
DeepGEMM sm120 1d1d；LM head 后 AllGather 再 1 个 CTA argmax，并非 local argmax。
剩余大项依次为：wq_b/shared/compressor 等 provider（数值会变，需按 WO-A 先例
单独冻结 provider 参考）、indexer 移到 join 之前、Q/KV norm/rope/quant 融合、
sparse attention split-KV。

## 2026-09-28 交接快照（上午；优先于下方历史阶段描述）

当前是源码 checkpoint，不是验收完成或正式发布。两机均已构建最新代码；
模型为 V4 **0731**、43 层、H4096、每层 E256、实际 Top-6、TP2。
packed routed Expert 每 rank 保留全部 256 个 ID 的 I1024 shard；计时内全常驻、
零 Expert fault/权重文件 I/O，不再是旧的 E128/I2048 owner-split 性能路径。

| 路径 | warm decode | 证据范围 |
| --- | ---: | --- |
| FP8 WO + local-head Attention，无 Graph | 17.3035 tok/s | 三个有效样本 17.3073 / 17.2988 / 17.3035；16-token 有界，全序列相同、零 I/O |
| 动态 position CUDA Graph | 18.7013 tok/s | 单个未 profile 首样；保持同一 16-token 序列，尚非三组交错验收 |
| Graph + compressor/Q 分支重叠 | 19.1297 tok/s | 前一版候选单样；较 Graph 首样约 +2.29%，未达到 3% 保留门 |
| Graph + compressor/KV 对 Q 的重叠 | 未测完整模型速度 | **当前代码**；仅 layer 2 p0–3、reset/replay、双 rank 数值门通过 |
| vLLM FP8 KV，MTP 关闭 | 26.2164 tok/s | 三次 256-token 中位数；相同 16-token 控制中位数 26.1927 |

17.3035 与 18.7013 的比值仅描述样本差异，不能代替交错因果实验。
上述旧 19.1297 数字不能归到最新扩展 KV 分支的代码上。所有候选仍受原数值与
性能门约束；新 Graph/overlap 尚未完成 ASan/UBSan 和完整 layer 0/2/3 重验。
最新构建的两机 CTest 各先通过 21 项，另 1 项因容器缺少 io_uring 权限失败；
补齐 GPU/seccomp 运行条件后，该项在两机单独通过。不是一次完整 22/22 新跑。

当前 Mirage 生成序列：

```text
201,290,982,818,8308,32,16038,25050,1718,8308,32,5118,10767,22653,1192,1623
```

vLLM 为 `201,290,982,818,8308,32,6287,...`，第 7 token 仍分歧；不能把
与旧 Mirage 一致当成与 vLLM 一致。HC fused norm 方差与 Q-head norm 舍入
差异已有定位，但完整因果/统一参考尚未闭合。旧官方参考与 serving provider
参考分别保存，不改门槛、不暗改参考。

当前大项不是磁盘：无 Graph 的 warm trace 每 token kernel 总和约 51.02 ms，
只有一个执行 stream，时间跨度约 58.67 ms；vLLM trace 总和约 47.32 ms，
跨度约 38.43 ms，存在 GEMM/GEMV 等独立分支重叠。它们是不同 trace 中的
诊断值，不是正式成绩；kernel 总和、重叠、CPU 等待不能直接相加。
只加 shared/routed 双 stream 的前一实验反而慢 1.46%，已撤回；该实验 seed=1，
不能与此处 seed=671 混算。后续应依赖 critical-path profile，而不是泛化
“多 stream 一定快”。

接手顺序：

1. Review `graph_glue.cu`、`layer0_plugin.cpp` 与
   `layer0_ffn_model_runtime.cpp` 的动态位置、workspace、stream/event 生命周期。
2. 用当前代码重跑完整 layer 0/2/3、reset/replay、Release/ASan/UBSan 数值门。
3. 同 binary、同 Package、seed=671、16-token，交错测无 Graph / Graph /
   Graph+attention-overlap，每项至少三次；新候选低于 3% 收益就不作为已采用优化。
4. Graph trace 必须加 `--cuda-graph-trace=node`；之前漏此参数的 profile
   没有 Kernel 表，不能据此计算 GPU 空洞。先找 provider/数据依赖的大项。
5. 闭合统一数值参考，再扩展独立 Package 的 position/state 至 256；现有
   p16/ratio-4 四槽状态不能直接强跑 256，也未验证 ratio-128 的 p127 边界。
6. scalar 正确性与性能门后推进真 C16/C128/C512 Prefill，最后服务化/MTP。

源码快照保留 opt-in `MIRAGE_V4_DEVICE_GRAPH` 和
`MIRAGE_V4_ATTENTION_OVERLAP`，不改公共 v1 ABI。冻结 AOT/Oracle、Profile、
机器绑定和模型仍在本地工作区/原 DGX，不随源码快照全部提交；当前 CMake
需要这些固定 SHA 的产物，缺失时必须恢复或按原 freezer 重建，不能移除 SHA 门。

## 目标与当前差距

- 拓扑：2× DGX Spark / GB10 / `sm_121`，TP2，直连 RoCE。
- Mirage：真实 Package → Generic `ModelRuntime` → V4 Plugin → native CUDA；
  43 层、全部 routed Expert 和 Resident 权重常驻，计时区间 Expert fault、淘汰、
  权重文件读取均为 0。
- 原 Mirage control：fresh 10.826 tok/s warm scalar decode；C1 串行 Prefill 下界
  11.63 input tok/s。43 层 packed TP 首样为 12.018 tok/s；GPU 路由三组交错复测
  中位数 13.558 tok/s，对照 11.196 tok/s，提升 21.1%。这仍是 16-token 有界
  scalar 结果，尚非最终 256-token 性能验收。
- BF16 投影窄存三组交错测试中位数 **15.070 tok/s**，同二进制旧 Package 为
  13.575 tok/s，提升 **11.0%**；六轮序列相同、零 I/O。保留该候选，但当前只
  达到 vLLM scalar 的 57.5%，尚未完成最终数值、256-token 或 Prefill 验收。
  新 warm profile 的 GEMV 合计从 24.39 降到 17.23 ms/token，与端到端收益方向
  一致；本段没有 allocation/JIT/module-load API。下一大项仍是 attention
  数据面和执行重叠，不再继续微调这次窄存。
- 当前 vLLM scalar control：NVFP4 KV median 25.923 tok/s；新增 FP8 KV median
  26.216 tok/s（256-token、三次）。MTP=5 的 50–52 tok/s 只作为后续
  独立实验，不能作为本 Goal 分母。
- 首要目标：相同模型、输入、精度语义和 TP2 条件下，Mirage scalar decode 与
  真正 batched Prefill 均达到当次 vLLM 中位数的至少 90%。按现有 decode 基线，
  匹配 FP8 KV control 的速度门为 23.595 tok/s，等价于不高于约 42.38 ms/token。

匹配的 Nsight 证据把当前最大差距定位为 routed Expert 的物理布局。Mirage 当前
每个 rank 保存 128 个完整 `I=2048` Expert；vLLM 每个 rank 保存全部 256 个 Expert，
但把每个 Expert 沿 intermediate 维切为 `I=1024`。两者每 rank 权重字节相同，后者
却让两个 rank 处理完全相同的六条 route，并使用 serving `packed` W4A16 布局。真实
layer-0 probe 中，Mirage owner-split 为 0.573 ms/layer，TP modelopt-direct 为
0.280 ms/layer，TP packed 为 0.194 ms/layer，分别获得 2.05× 和 2.95× 加速。

同工作量 vLLM trace 中，routed B12X 约 8.50 ms/token，Mirage 为 24.83 ms/token；
BF16/GEMV 约 10.28 对 22.24 ms/token；BF16 NCCL 约 3.33 对 7.16 ms/token；FP8
GEMM 则约 18.0 对 19.9 ms/token，已接近。因此主矛盾依次是 packed TP routed
Expert、Resident GEMV 数据面和重复 collective，不是磁盘、SHA、Expert cache、
RPC 或 FP8 GEMM。Generic ModelRuntime 仍保持 model-generic；所有 V4 特化只进入
Adapter、Package 与 Kernel Plugin。

packed TP 的 warm-only profile 已将 routed Kernel 降至 9.07 ms/token，接近
vLLM 的 8.50。此时 GPU GEMV 合计仍约 24.67 ms/token，BF16 collective 包含
rank 等待约 14.97 ms/token；CPU 每层两次同步读取路由还造成 16 token 约
130 万次事件查询。下一项复用已有 `try_dispatch_resident` seam：在 GPU 校验并
安全化真实路由，只在 token 提交前检查 sticky error；不增加通用 Runtime 分支。
API 等待和 GPU Kernel 时间可能重叠，不能相加冒充 wall time。

GPU 路由通过后的新 profile：BF16 collective 已降至 **3.92 ms/token**，routed
B12X 为 **8.82 ms/token**，FP8 GEMM 为 **19.59 ms/token**；GEMV 仍合计
**24.39 ms/token**。因此下一实现优先级调整为定位首处数值分歧后，修正 Resident
投影的物理 dtype/provider（包括 LM head 和 compressor），然后处理 attention
TP/WO 投影与独立分支重叠。保留正确 TP 的架构目标，但不再把 NCCL 调参当主线：
此次大幅下降来自消除 rank 到达时间差，而不是网络带宽变快。

进一步按操作核对发现，FP8 kernel 类别总时间接近并不代表相同操作已经接近：
当前 vLLM 的 `wo_a` 是 inverse-RoPE+FP8 activation quant → grouped FP8 einsum，
Mirage 则把该权重离线展开 BF16 后做 BF16 batched GEMV；vLLM 的 FP8 类别因此
还包含 Mirage 没有的 `wo_a` 工作。新旧 Resident 投影交错测量完成后，下一有界门
固定为同一真实 sparse-output 输入下的 `wo_a` 量化、权重 finalizer、输出和成本
核对，再处理 local-head / row-parallel `wo_b`。必须先显式冻结 serving 精度契约，
不把新增 activation 量化当作与旧官方 BF16 路径逐字节等价。

## 固定对照合同

所有性能结论必须同时满足下表；不满足的运行只记为诊断。

| 维度 | 固定值 / 规则 |
| --- | --- |
| 模型 | 官方 `DeepSeek-V4-Flash-0731`，同一本地 snapshot/layout identity |
| 硬件 | 同两台 Spark、同 RoCE 接口、同电源/时钟状态；机器上无其他 GPU 工作 |
| 并行 | TP2、PP1、单请求、`max-num-seqs=1`；不以并发聚合吞吐代替单流速度 |
| 算法 | greedy，MTP/DSpark speculative 关闭，prefix reuse 关闭或冷暖结果分列 |
| 输入 | 固定 token IDs；decode 固定强制生成 256 token，忽略 EOS；Prefill 用固定 16/128/512-token buckets |
| 计时 | 1 次 warmup，至少 3 次交错测量；报告中位数、范围、TTFT、decode 和 Prefill，不用 profiler 数字当成绩 |
| 常驻 | 计时区间权重文件读取、Expert fault 和 eviction 均为 0；不得用只预热本次路由替代完整常驻 |
| 数值 | 先冻结 vLLM logits/Top-K/greedy 参考；最终 16-token greedy 序列需一致，低 margin 也不能掩盖真实 Top-K 漂移 |
| 在线边界 | 无 Python/PyTorch/vLLM runtime、JIT、repack、checkpoint 解析或 launch-time allocation |

Mirage 的 `p16` graph 可用于 scalar 引擎隔离，但不能冒充 Agent/长上下文服务。
达到 scalar 与 C16/C128/C512 计算门后，另行扩展真实 KV/state 上限并做端到端 API
测量。Generic Runtime 和 v1 ABI 只有在现有描述能力被证明不足时才允许修改；
V4 特有 shape、量化和算子选择仍留在 Adapter/Plugin。

2026-09-28 审核补充：当前 vLLM control 使用 `nvfp4_ds_mla`，而 Mirage
`freeze_attention.py` 冻结的是官方 64-element block-scaled FP8 KV 量化，
量化后的值保存在 BF16 state 中。二者不是相同 KV 精度语义。因此既有 vLLM
成绩继续保留为性能目标，但原始 greedy 差异不能直接归因于 TP bug。必须补充
相同 FP8 KV 语义的 vLLM 数值对照（或在 Mirage 中实现并验证相同 NVFP4 KV），
再定位第一处数值偏差；不能通过放宽 greedy 门、挑选低速分母来宣告追平。

同日 FP8 control 已完成：三次 256-token steady decode 中位数 **26.216 tok/s**，
各轮输出一致；其前 16 个 token 与原 NVFP4 control 完全一致，仍在第 7 个生成
token 与 Mirage 分歧（vLLM 6287，Mirage 11534）。所以 KV 格式不能解释此次分歧；
下一门是使用同一冻结输入，依计算顺序检查 HC/norm、attention、FFN 的实际
provider/舍入，而非把两个不同参考各自通过当作整体数值一致。

有界核对已定位两类具体差异：vLLM 融合 HC+norm 使用舍入前的方差，layer-0
attention 输入有 1/4096 值不同；其 FP32 Q-head norm 与官方 BF16 中间舍入路径
有 9635/32768 值不同（max abs 0.0625）。两次独立进程的 receipt 完全一致。
Q latent norm 和 KV norm 则逐字节一致。上述发现定位了计算语义差异，尚未证明
哪一项单独导致第 7 token 分歧。旧官方参考不改写；服务端 provider 的数值参考
必须单独绑定，不复制疑似融合错误来换取 greedy 一致。下一项权重窄存优化只
取消 BF16→FP32 的无损扩存，仍用 FP32 累加/输出，并要求通过原有有界数值门。

## 执行顺序

### P0 — 重新冻结公平基线

1. 用当前 pinned vLLM image 启动 TP2 scalar control，唯一功能差异是移除
   `--speculative-config`，并固定 `max-num-seqs=1`。
2. 保存完整启动参数、image digest、model/layout identity、GPU/NCCL 信息和三次
   decode/Prefill 原始输出。
3. 对 vLLM 与当前 Mirage 各取一份相同工作量的 Nsight trace；按 kernel class、
   collective、launch gap 和 host wait 生成一张同口径差距表。

验收：两边输出可复现；vLLM scalar 中位数和既有约 26 tok/s 证据一致，否则以
新鲜结果更新动态目标；Mirage 再现约 10.8 tok/s 和零 I/O。

### P1 — 修正 TP 数据流，而不是继续微调

按真实依赖重排 V4 Plugin 的 rank-local operand：

- attention/MLA：column/head-local projection → rank-local attention → row-parallel
  output；只在残差依赖边界归约；
- shared FFN：column-parallel up/gate → local activation → row-parallel down，
  不在 shared 节点内部归约；
- routed Expert：废弃全常驻基线中的 rank-owner/full-width block；每个 rank 保存
  全部 256 个 Expert 的 intermediate TP shard（`I=1024`），离线生成 B12X serving
  `packed` 布局，六条真实 route 在两 rank 对称执行；rank-owner 只保留为未来放不下
  权重时的非全常驻策略，不参与本 Goal 的 vLLM 对齐；
- shared 与 routed 在 rank-local partial 语义正确后再用独立 CUDA stream 并行，
  两个 partial 先相加，FFN 边界只归约一次；
- vocabulary：保持 vocab shard 上的 local argmax，只归约 `(score, token_id)`，
  不重建完整重复 logits，除非数值 Oracle 明确要求；
- 删除当前仅为临时 output-row split 而存在的 full-tensor replication 和中间
  AllReduce。

首个门只改一个完整 layer 的物理数据流，逐个中间值对齐现有冻结参考；通过后再
机械扩展至 43 层。实现顺序固定为：先用同步的正确 TP 证明数值，再加入双 stream
重叠，避免并行掩盖错误。目标是每 routed layer 只有 attention、FFN 两个依赖
边界 collective，而不是当前 5 个 BF16 collective。

验收：单层 packed TP B12X 不高于 0.22 ms，固定输入的 route ID、中间输出和最终
logits 通过数值门；16-token greedy 与 vLLM 一致；零 I/O；无新增通用 Runtime
分支；完整 decode 至少 18 tok/s，否则先重新 profile，不进入小优化。

### P2 — 对齐 native provider 和提交方式

只有 P1 profile 确认仍是大项后，依次处理：

1. 让 Resident GEMM/GEMV 使用与实际 shape 匹配的 pinned CUTLASS/cuBLASLt/
   DeepGEMM provider，离线冻结 kernel/layout；
2. 合并可证明独立或连续的 elementwise/reduction，减少 launch storm；
3. 在稳定的固定 shape 上捕获 CUDA Graph；Graph 不得引入 JIT、在线分配或隐藏
   同步；
4. 若 routed B12X 仍显著高于 vLLM，再比较同一物理 block、同一 M=1 的纯 native
   kernel，而不是先改缓存或传输。

每个改动必须在三次交错测量中获得至少 3% 端到端收益且通过数值门；否则删除。
验收：scalar decode 达到当次 vLLM 的 90%，并报告尚未解释的绝对毫秒差。

### P3 — 真正 batched Prefill

不再用 16 次 `run_state_only(1)` 冒充 Prefill。复用同一图语义，为 M=16/128/512
冻结必要的 native provider 和 workspace；Router 按 token 批次形成 Expert rows，
同 Expert 的 token 一次 grouped dispatch，KV/state 一次提交。

验收：三个 bucket 的最终 hidden/logits/route 与统一参考满足固定数值门；每个
Prompt 只执行相应批次 forward，不逐 token 重跑完整图；零在线权重 I/O；
Prefill 吞吐各自达到同口径 vLLM 的 90%。

### P4 — 服务化与 MTP（必须后置）

在 scalar decode 与 Prefill 均过门后，才扩大 position/KV package、接 V4 tokenizer
和 Agent API，并测端到端 TTFT/ITL。MTP 是独立性能层：先验证 draft 接受率与质量，
再与 vLLM MTP=5 比较；不得用它替 scalar 路径补差。

## Todo 与证据门

- [x] P0：冻结新鲜 vLLM scalar/Prefill 参数与原始结果。
- [x] P0：取得 vLLM 相同工作量的 Nsight profile。
- [x] P0：重跑当前 Mirage，绑定当前执行身份与零 I/O 证据。
- [x] P0：生成按绝对 ms/token 排序的双边差距表。
- [x] P1：单层证明 E256/I1024 packed TP B12X 为 0.194 ms，对 owner-split 提速 2.95×。
- [x] P1：冻结 packed TP B12X native AOT，并用纯 C++ harness 复现单层数值和性能门。
- [x] P1：真实 layer 0 Package → ModelRuntime → TP2 packed Expert，rank-local shared/routed 合并后单次 FFN 归约通过；两次 reset/run 的所有中间值和最终输出满足原数值门，零权重 I/O。
- [x] 全常驻 GPU 路由：复用现有 seam，范围/重复/NaN/Inf/sticky-reset 测试和双机完整层 Release、ASan/UBSan 数值检查通过。
- [x] 全常驻 GPU 路由：三组交错全 43 层复测，中位数提升 21.1%，六次序列相同，零 I/O；保留候选。
- [x] 全常驻 GPU 路由：新 warm-only profile 确认 collective 等待已收敛，下一大项是 Resident GEMV，而不是缓存或网络调参。
- [x] 数值口径：补充 vLLM `fp8_ds_mla` control，保留原 NVFP4 成绩和序列；本序列两种 KV 输出相同，仍未取得 Mirage greedy 一致性。
- [x] 数值口径：从冻结 layer-0 输入定位 HC 融合与 Q-head norm 的实际 provider/舍入分歧，不静默替换官方参考。
- [x] Resident 投影：Adapter 生成独立 BF16 权重/FP32 输出 Package，Router/HC 不变；真实 layer 2 的四个连续位置和 reset 重跑通过原有中间值门。
- [x] Resident 投影：真实 head.weight 两个 TP 分片、129,280 个 FP32 投影值与旧 provider 一致；这不是最终 hidden/logits 的全模型 Oracle。
- [x] Resident 投影：完整 43 层独立 Package、原序列/零 I/O 检查、三组交错端到端测速及 layer-2 ASan/UBSan 门；中位数提升 11.0%，保留候选。
- [ ] Resident 投影：长于当前 p16 图的 ratio-128 压缩边界另行验证，不以四个位置的 gate 代替。
- [x] WO-A：冻结真实 sparse-output 输入下的 vLLM finalizer、FP8 activation 量化、完整 TMA scale footprint 和输出；两个独立进程/独立 cache 的 receipt 一致，旧 BF16 参考保留。
- [x] WO-A：两个独立 DeepGEMM cache 的 cubin 仅局部符号名不同；共享规范化后逐字节一致。纯 Driver 对两个 TP 分片各 4,096 个 BF16 输出逐字节通过，完整输入 scale 为 512 bytes，17 个非法描述符拒绝。
- [x] WO-A：离线冻结现有 vLLM inverse-RoPE/FP8 quant 原生 cubin；两个独立 cache 产物一致。真实 sparse 输入复用在位置 0/1/3/127，Head、Worker 上 FP8、完整 scale 和 WO-A 输出均逐字节一致，Release/ASan/UBSan 通过。此处非零位置是算子 fixture，不是完整生成轨迹或压缩边界验收。
- [x] WO-A：3,232 次原生 launch 的 Nsight 证据中，首个至最后一个 kernel 之间无 allocation、module/library load、JIT/link；原 Runtime Release 22/22 和相关 Python 8/8 回归通过。
- [x] WO-A：新独立 Package → ModelRuntime → 原生 FP8 WO-A 的 layer-0/position-0 完整层双机门通过；实际权重/scale/rotary 与 native reference 逐字节一致，两次 reset/run、两机 Release 22/22、双机 ASan/UBSan（含泄漏检查）通过。此时 WO-B 和中间归约仍保留对照路径，参考明确只干预 WO-A，不是整层 vLLM 等价。
- [x] WO-B：两次独立 native 测量和 AOT freeze 一致；完整输入 scale 为 128 bytes，拒绝 116-byte 逻辑跨度。复用已有原生 quantizer，两个 TP 分片在两机 Release/ASan/UBSan Driver 上 FP8/scale/BF16 逐字节通过，guard 和非法描述符检查通过。
- [x] WO-A/WO-B：新独立 row-parallel Package 在双机 layer-0/position-0 完整层通过；实际 Package 两组权重/scale 与 native finalizer 一致，移除 WO-A 中间归约，零权重 I/O；两机 Release 22/22、完整层 ASan/UBSan 含泄漏检查、旧 WO-A-only 分支回归通过。仍只是 WO 数值干预，不宣称整层 vLLM 等价或新整模型速度。
- [x] Head-local Attention：H32 native cubin 两次独立 freeze 一致；两机 Release/ASan/UBSan Driver 在冻结 p0/p1 输入逐字节一致；真实 WO Package 的 layer-0/p0 双机完整层、两次 reset/run、零 I/O、sanitizer 含泄漏检查和 Release 22/22 通过。每 rank 只计算 32 heads，不再归约重建 64-head 中间值；复用同一 WO 数值参考，不改 Runtime/ABI。
- [x] WO/Head-local Attention：真实 Package 的 layer 0（p0–1）、ratio-4 layer 2（p0–3，含首次压缩）、ratio-128 layer 3（p0–3）完整层双机 Release/ASan/UBSan 通过；每项两次 reset/run、原中间值门和零 I/O。现有参考工具用同一 pinned provider 计算每个真实位置，p0 全部产物与旧参考逐字节一致；两机新 Package identity 一致，Release 22/22。ratio-128 的 p127 压缩边界仍未验收。
- [ ] WO/Head-local Attention：新 43 层 Package 已开始构建；与保留的 BF16-WO 对照交错测量，检查完整序列、常驻/零 I/O 和新的 warm profile。不从单层/算子结果推算整模型速度。
- [ ] 数值口径：闭合这些语义差异的单项因果与全模型参考，保持最终 greedy 验收门。
- [ ] P1：完成单层 dependency-correct column/row TP 数值 Oracle。
- [ ] P1：单层 shared/routed 双 stream 与单次 FFN 归约通过数值和生命周期门。
- [ ] P1：扩展 43 层，collective 从 5/layer 降到不超过 2/layer。
- [ ] P1：固定 16-token greedy 与 vLLM 对齐，decode 达到中间门 18 tok/s。
- [ ] P2：只按新 profile 处理最大的 native provider/launch gap。
- [ ] P2：三次交错 scalar decode 达到 vLLM 中位数的 90%。
- [ ] P3：C16/C128/C512 真 Prefill 数值与性能门通过。
- [ ] P4：扩大 KV/state 并完成端到端 V4 Agent 服务验收。
- [ ] P4：scalar 完成后再单独评估 MTP。

停止条件：如果正确 TP 后仍无法达到 90%，报告硬件 kernel/collective 的可测下界
与剩余绝对差，不用近似路由、减少 Top-K、降低精度或并发吞吐改写 Goal。任何一次
性能试验若没有同工作量对照、数值证据和零 I/O 证据，均不进入正式结果。
