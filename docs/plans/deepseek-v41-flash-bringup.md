# DeepSeek-V4.1-Flash：当前主线与验收

更新：2026-09-23。用户明确终止 GLM 主线并授权清除其权重和生成产物。
本计划取代 GLM 753B 的后续执行队列；未完成的旧门不标记为通过。
保留通用 Runtime、源码、测试、许可证及小型历史说明，清除 GLM 数据大文件。
不 commit / push，不把清理动作冒称旧 Goal 已完成。

## 2026-09-29 阶段 A 进展（V4-0731 对齐线迁移过来的两项）

用户目标顺序：先在全常驻的 V4-0731 上追平并超越 vLLM，再让本模型按需加载 Expert 跑好。
V4-0731 线上已验证有效、可直接迁移到 V4.1 的两项已在工作树实现：

- Router 并行 top-6：原 `deepseek_v41_router_top6` 单线程串行扫 384 个 Expert；新 kernel
  384 线程各算一个 Expert 的唯一名次（分数降序、同分低 ID 优先、NaN/-inf 永不入选、
  原 warp shuffle 求和顺序），由 CMake 从源码编译（sm_121 ELF，无 PTX）。Head 上
  114,688 组随机/对抗用例对冻结 glue cubin 逐位一致（ids/score/selection/weight 全 0 失配），
  每次 launch 127.04 µs → 6.15 µs。
- Resident device 放置：`native_main.cpp` 新增 opt-in `MIRAGE_V41_RESIDENT_DEVICE_COPY`
  （activation 期 `cuMemAlloc` + 拷贝 + 逐块回读，放置后释放 mapped 源镜像）；V4-0731 上
  同一做法带来 +13.5%。需要 `activation-devcopy.json`（ceiling +14 GiB）。

尚未做：512 位置续写门和双机门在新二进制下的复跑。Expert Arena 仍是 mapped host 内存，按需换入的
device Arena、GPU 侧查页表与预取属于阶段 B。

**阶段 A 实测**（2026-09-29 08:35–08:55，Head 中央执行，`/tmp/mirage-dsv41-c16-qualified-v3`）：

- 运行方式：qualified-v3 根目录中 5 个大文件（resident/experts pack 与两个 Engram 分片）是 0 字节的
  挂载占位文件。运行时须把 `/tmp/mirage-dsv41-full-target-v2/model/...` 的同 inode 文件 bind mount
  上去，与 `mirage-dsv41-c16-candidate-*` 容器的挂载一致，否则 Binding 报
  `stale Model Binding file identity`。
- 回归门在 mapped Resident（A）和 device Resident（B）下都通过：c1 3 个、c2 6 个、c16 24 个、
  generation16 1 个冻结输出逐位一致。device copy 放置 12,546,117,632 B，回读逐字节一致。
- 续写门 A/B：reset 后 36 个 capture 逐位一致，冻结 C16 前缀保持不变。
- warm C1（100% 命中的 reset 回放），3 轮交错：

  | 配置 | r1 | r2 | r3 | 中位 |
  | --- | ---: | ---: | ---: | ---: |
  | A mapped Resident + 并行 Router | 176.96 | 178.62 | 179.40 | 178.62 ms |
  | B device Resident + 并行 Router | 168.42 | 168.52 | 167.67 | **168.42 ms（−5.7%）** |

  对照 184.85 ms 的旧基线，A 列的差距来自并行 Router。
- generation16 A/B 序列相同，greedy 27318；warm 360.3 → 351.6 ms。
- device Resident 在 V4.1 上只省 5.7%，而 V4-0731 上省了约 14%。原因是 V4.1 的时间主要花在
  FP4 routed（Expert Arena 仍在 mapped 内存）和 FP8 shared（18–40 个 CTA，受延迟限制）。
- **FP8 M=1 孪生**已合入工作树（子任务）：
  - 覆盖 shared_up/down、q_a、q_b、kv、wo_b、index_q、engram_wkv 共 8 种投影。
  - 288 组用例、2,101,248 个 BF16 输出对冻结 cubin 0 失配，compute-sanitizer 干净。
  - 单独测速快 1.6–3.8 倍，估计每 token 省约 23.6 ms。
  - tokens == 1 时启用，`MIRAGE_V41_AOT_FP8_GEMM=1` 回退。
  - 整模型验证（stage14v，09:02–09:08，device Resident）：
    - 回归门 c1/c2/c16/generation16 冻结输出逐位一致；续写门 36 个 capture 逐位一致；
    - Head 上 FP8 孪生 CTest 为 192 组、1,400,832 个值 0 失配，Router top-6 门也通过；
    - warm C1 两轮交错：孪生 147.48 / 140.59 ms，AOT 171.12 / 171.34 ms，约 **−16%**；
    - generation16 序列不变，warm 331.8 ms（不开孪生时 351.6 ms）。
  - **V4.1 warm decode 累计**：184.85 ms（旧基线）→ 168.42 ms（device Resident + 并行 Router）→
    约 144 ms（再加 FP8 孪生）/token。
- **FP4 routed M=1 孪生**（子任务，已合入）：
  - 实现：`cuda/fp4_gemv_m1.{cu,cuh}`，每个 token 的 12 个 gate/up GEMV 合成一次 launch；6 个 down GEMV
    与按 expert 顺序的 FP32 累加合成一次 launch。
  - 适用条件：tokens == 1 且不开逐 expert trace。`MIRAGE_V41_AOT_FP4_GEMM=1` 回退。
  - 对冻结 cubin：82,250 组用例、560,896,000 个值 0 失配，负对照可检出。
  - routed 阶段每 token 每层 1879.5 → 494.1 µs，已到带宽上限（约 244 GB/s）。
- **FP4 孪生接入双机 owner-subset 路径**（子任务，2026-09-29 13:55 合入）：
  - `launch_twin_token` 支持 1–6 个 route，由 C1 路径和 owner-subset 共用。
  - owner-subset 在 tokens == 1 时走孪生：沿用原循环的按 expert id 插入排序和 `slot = ordinal % 6`，
    结果累加到单个 FP32 partial。0 个 route 时保持已清零的 partial；tokens > 1 仍走原来的 AOT 路径。
  - 与原循环唯一的差别是 combine 末尾多一次 `rank0 + (+0)`，结果仍逐位相同：rank0 从 +0 开始、不做 FTZ，
    不会出现 −0。
  - Worker GPU 验证：
    - CTest 通过；
    - 250 轮 stress 共 133,000 组、820,736,000 个值，0 失配，其中 owner-subset A/B 占 49,000 组
      （两个 owner × 0–6 个 route，capacity 1 和 16）；
    - 负对照可检出。
  - tokens = 1、L2 冷时的中位耗时：

    | 入口 | AOT | 孪生 | 加速 |
    | --- | ---: | ---: | ---: |
    | owner-subset，1 route | 319.0 µs | 106.9 µs | 2.98× |
    | owner-subset，3 route | 947.7 µs | 263.7 µs | 3.59× |
    | owner-subset，6 route | 1893.9 µs | 509.3 µs | 3.72× |
    | `launch_routed` | 1904.9 µs | 500.1 µs | 3.81× |

  - 双机整模型门和 decode 计时还没跑，要排在 V4-0731 服务线的 GPU 作业之后。
- **FP8 + FP4 孪生整模型**（stage16v/16w，09:13–10:01，device Resident）：
  - 回归门 c1/c2/c16/generation16 冻结输出逐位一致，续写门也通过。带 trace 的用例仍走 AOT FP4，
    generation16 走孪生。
  - warm C1，两轮交错：

    | 配置 | r1 | r2 |
    | --- | ---: | ---: |
    | 全 AOT | 168.83 | 170.38 ms |
    | 只开 FP8 孪生 | 145.66 | 148.79 ms |
    | **FP8 + FP4 孪生** | **92.16** | **92.79 ms** |

  - 三种配置两轮共 6 次的 final_hidden/logits/greedy 逐字节相同（digest `5bf092c5cb94`）。
  - generation16 序列不变，warm 271.2 ms。
  - **V4.1 全命中 warm decode：184.85 → 92.5 ms/token（5.4 → 10.8 tok/s，约 2 倍）。**
  - 之后大头是：FP32 LM head 11.5 ms（可改 bf16 存储）、o_lora 分组 GEMV 11.5 ms（已接近带宽），
    以及阶段 B 的缺页 I/O。
- **阶段 B 第一次计量**（stage17v，12:43–12:50，Head 中央执行，device Resident + 两个孪生，`direct-pread`）：
  - 负载 W2：prompt 671,4787，再生成 128 token，两次结果一致；序列 digest `92eecee1`，greedy 18524。
  - `native_main` 新增输出每步耗时（`generation_step_ms`），以及可选的逐 dispatch 时间线
    （`MIRAGE_V41_EXPERT_TIMELINE=文件`）。
  - decode 每步均值约 204 ms、中位约 183 ms，平均每步 43 次缺页，最后 32 步降到 27 次、约 167 ms。
    线性拟合：每步 ≈ 110–120 ms + 约 2.0 ms × 缺页次数，相当于每个 18.8 MB 的 expert 约 9.4 GB/s。
  - 129 步共 5,905 次缺页、111 GB。结束时 4,096 个 slot 已满，开始驱逐。
  - io-uring-direct 的兄弟 activation 被加载器拒绝（"retained Catalog activation settings are invalid"），
    要查清组合约束后再测。
  - 设计分析与分级计划见 scratchpad `v41_phaseB_design.md`：io_uring、双机两块 NVMe、Arena 扩容、
    shared 与缺页重叠、异步预取。
- warm C1 profile（stage13v，device Resident、不含 FP8 孪生，GPU 忙 163.5 ms / 171.5 ms）：
  - FP4 routed：gemm_up 480 次 × 127.7 µs = 61.3 ms，gemm_down 15.5 ms；
  - FP8：共 55.3 ms，已由孪生处理；
  - FP32 LM head：cuBLAS gemvx 11.7 ms。权重是 bf16 提升上来的 FP32，改用 bf16 存储加上 FP32
    累加的孪生可逐位不变地减半；
  - 一组 cuBLAS gemvx（grid 256×32）：80 次，共 11.9 ms。
  - 下一步：FP4 孪生加 6 路合批（子任务在做），然后是 LM head。

## Target 与不变约束

- 官方 `deepseek-ai/DeepSeek-V4.1-Flash`，revision
  `dba1be0a40aa45a94ad051997016db3960a90277`；镜像只作为传输源。
- 使用官方混合格式：FP8 dense、FP4 routed Expert、FP8 Engram；不另行砍 Top-K。
- 两台 GB10 / sm_121；先保留每节点 96 GiB 执行预算，再按实测调整。
- Adapter → CUDA-ready Package → Generic ModelRuntime → Plugin → Native CUDA。
  模型行为留在 Adapter/Plugin；通用 Runtime 不增加模型名、尺寸或 dtype 分支。
- Package/Plan/ABI 仍为 v1。在线无 Python/Torch/vLLM、checkpoint 解析、repack、JIT。
- 初始数值参考为 pinned 官方完整 forward；近似 SWA bounded replay 单独评估，
  不将其收益或输出混入 Exact 基线。FP4 KV packed-storage 与 reference 的
  quantize/dequantize buffer 表达分开验证。
- 四台 Spark 不自动等于全常驻：按权重、layout padding、Resident 复制、
  KV、workspace、OS 和缓存预算做逐节点装箱，不能只比较 510 与 512 GB。

## 执行与验收矩阵

| 阶段 | 最小工作 | 验收 / 停止条件 |
| --- | --- | --- |
| D0 清理与切换 | 停止 GLM 任务；记录明确目标路径和磁盘前后值；删除 GLM 权重、Pack、raw/profile/build 产物 | 不删 Qwen、旧 DeepSeek、通用源码或整个 cache；确认无活跃句柄占用；按实际释放量报告 |
| D1 身份与完整静态图 | 冻结 snapshot、config、index、48 shard headers、encoding/reference 源；逐 tensor 分类 | revision/hash/范围/shape/dtype 闭合；分清 FP4 packed 物理布局、Engram、共享/路由/视觉/draft；不能用参数估算冒充字节审计 |
| D2 原生可行性 | 一个官方 FP4 Expert、少量 Engram 行、代表性 CSA2/mHC 路径 | GB10 真机数值与固定参考对齐；直接消费最终布局；无在线 JIT/repack/分配；记录 workspace 和实际带宽 |
| D3 最小完整功能 | family Adapter/Build；完整 text Plan；Engram 精确行预读；双机 ownership 与生命周期 | 真实 Package → ModelRuntime，覆盖 Full/Reindex/Reuse、Engram 层和 encoder/decoder 交界；先短上下文，不引入新通用框架 |
| D4 整体运行 | 准入通过后下载并构建主图全部必要权重；完整 40 层，短 prompt +16 token、reset/restart | 固定参考逐层定位第一数值差；资源有界、无漏 Expert；报告实际读量/命中/TTFT/decode，不能以退出 0 代替正确性 |
| D5 可用性与性能 | batched prefill、长上下文阶梯到 1M、真实双机缓存与 I/O；再考虑 DSpark | 同输入/质量合同与冷暖状态对照；先 profile 大头；不承诺未经测量的 12.7/20 tok/s；4 机仅做预算，不冒称实测 |

## Todos

- [x] 用户批准新 Target；读取官方配置、源码、报告，识别 Engram 与近似 replay 差异。
- [x] 两机 SSH 可达，未运行模型推理；发现旧 GLM 数据的大容量占用。
- [x] D0 明确路径清单、删除、磁盘后检和[清理记录](../../reports/target-switch-20260919/README.md)。
- [x] D1 pinned snapshot / 完整 header inventory：48 shards / 96,085 tensors，字节闭合。
- [x] D2 输入准备：官方单 Expert 的 6 tensors、两张 Engram 表首尾行及 12 个 reference 文件；[证据](../../reports/deepseek-v41-flash-admission-20260919/README.md)。
- [x] D2 官方单 FP4 Expert：两次纯 CUDA Driver 全链逐中间产物 BF16/FP8 bit-exact；AOT cubin 可复现、`sm_121` only、无 PTX、在线无 JIT/repack/分配。
- [x] D2 Engram bounded row：两张表首/尾行 64 位地址闭合；4×256 native BF16 bit-exact，AOT device ELF 可复现且无 PTX。
- [x] D2 Engram n-gram hash：官方 tokenizer compression、masked/dead 边界与跨 prefill/decode cache；528 个 native hash ID bit-exact，AOT device ELF 可复现且无 PTX。
- [x] D2 完整 Engram 代表门：layer 1 的 24-row gather/dequant、FP8 WKV、四路 normalized-dot gate 与 residual 全链；WKV 及 gate bit-exact，最终 BF16 仅 2/20,480 元素差 `2^-14`，通过 `2^-13` 门。
- [x] D2 CSA2/mHC：GB10 上两次 16-head CSA2 launch 与 mHC 全链逐字节等于官方参考；冻结 TP2 rank 内 32→2×16 head 的 Adapter/Plan/Plugin 物理合同。
- [x] D2 官方 layer 0 完整 FFN：真实 BF16 Router → sqrt-softplus Top-6 → TP2
  owner 分组的 6 个 FP4 Expert → FP8 shared Expert → 合并输出。54 个中间/最终
  产物两次 Release 与一次 ASan/UBSan 均逐字节等于官方参考；复用既有 FP4 AOT，
  新增 cuBLAS Router、FP8 shared AOT 与最小 CUDA glue，在线无 JIT/repack/分配。
- [x] DeepSeek family FP4 Expert 子合同与零重排 Offline finalizer：官方 40×384×6 inventory 严格准入，小型 Generic Build 测试通过。
- [x] D1 family source contract：由 config 推导并严格消费 text 93,418、vision 266、DSpark 2,401，共 96,085 个 tensor；缺失、多余及 shape/dtype/category 漂移 fail closed。
- [x] D1 text/decode TP2 结构编译器：官方 40 层展开为 247 nodes / 40 routed domains；
  attention 为 2 window、4 full、4 reindex、30 reuse。首个 correctness runtime 在 Head
  Plugin 内顺序执行两个 TP rank，因此 v1 是一个 1,443-view central Resident：4K 包为
  12,549,647,616 bytes / 18,427,904 bytes session state，1M 包为
  12,817,034,496 bytes / 3,370,164,224 bytes session state。`lm_head` 按官方
  `ParallelHead` 提升到 FP32，而不是直接消费 checkpoint BF16。Engram 202.8 GB 行表不进入
  Resident，CSA2 仍严格执行两个 rank 的 `32 → 2×16 heads`；真正 rank-local Resident
  留到完整数值闭环后的性能阶段。
- [x] D1 可执行 Plan 冻结：各类 Plugin 的真实 workspace 已由代表 schedule 执行闭合，
  verified sparse Engram row-store 也已绑定进 Model Package；编译器拒绝缺失/多余
  workspace。这里冻结的是执行合同，不冒充完整 checkpoint 内容已 Build。
- [x] D2 原生可行性门完成；其中 layer 0 FFN 已闭环，但仍不代表 attention、norm、
  mHC residual 在同一真实 Package/ModelRuntime 中组成了完整 layer。
- [x] D3a 首个真实 Package/Runtime 闭环：完整 layer-0 Expert domain（384 blocks）
  与 8 个 Resident view 已发布；Generic `ModelRuntime` 执行 Router → Top-6 FP4
  Experts → FP8 shared Expert → combine。两次 fresh Release 与 ASan/UBSan 均
  bit-exact，cold 6 faults、reset 后新增读盘为 0；
  [证据](../../reports/deepseek-v41-flash-admission-20260919/modelruntime-layer0-ffn/README.md)。
- [x] D3b 完整官方 layer 0：34 个 Resident view、全部 384 Expert 与 6 个真实节点
  已接成同一个 Package → `ModelRuntime` 计算图。attention/mHC/Router/FFN 三个
  公共输出逐字节对齐；冷 fault 6 个 Expert，reset 后零新增读盘；Release 18/18，
  关键路径 ASan/UBSan 通过；[证据](../../reports/deepseek-v41-flash-admission-20260919/modelruntime-layer0-full/README.md)。
- [x] D3c：沿用同一 Package/Runtime/Plugin seam，按真实 schedule
  验证 layer 1（window + Engram）、layer 2（full）、layer 3（reuse）与 layer 24
  （reindex）。先为每类只取必要官方 shard/range 并固定参考；全部通过前不启动
  510GB 全量 Build，也不扩建旁支基础设施。
  - [x] layer 2 的 position 0/1 官方 TP2 Oracle 已两次逐字节复现；第二步真实触发
    ratio-2 compressor、compressed KV 与 index key；[证据](../../reports/deepseek-v41-flash-admission-20260919/native-layer2-full/README.md)。
  - [x] 同一 Oracle 已落到真实 layer-2 Package → `ModelRuntime`：46 个 Resident
    view、384 个 Expert、六份 mutable state 与 Router 精确闭合；最终 hidden 仅
    1/40,960 个 BF16 元素相差 `2^-19`，FP32 pre-mix 最大 1 ULP；冷 11 faults、
    reset 后零新增读盘，Release 与 ASan/UBSan/LSan 通过；
    [证据](../../reports/deepseek-v41-flash-admission-20260919/modelruntime-layer2-full/README.md)。
  - [x] layer 3 Reuse 已用独立真实 Package 消费冻结的 layer-2 compressed KV 与
    index Top-K：35 个 Resident view、384 个 Expert；两步最终 hidden、Router 与
    三份状态逐字节一致，FP32 pre-mix 最大 2 ULP；冷 11 faults、reset 后零新增
    读盘，Release 与 ASan/UBSan/LSan 通过；
    [证据](../../reports/deepseek-v41-flash-admission-20260919/modelruntime-layer3-reuse/README.md)。
    该独立门之后的同 session 接线见下项。
  - [x] layer 2 Full → layer 3 Reuse 已接成同一 12-node Package 与 `ModelSession`；
    layer 3 直接消费 layer 2 当步产生的 compressed KV / Top-K，Harness 不做 state
    upload。两步 hidden bit-exact、pre-mix 最大 2 ULP；冷 22 faults、24-slot arena
    暖重放零新增读盘；Release、ASan/UBSan 与 18/18 CTest 通过；
    [证据](../../reports/deepseek-v41-flash-admission-20260919/modelruntime-layer23-chain/README.md)。
  - [x] layer 24 Reindex 已用独立真实 Package 在 position 512 消费 513 个候选并
    产生精确 Top-512；完整 attention、Router、shared/routed FFN、最终 hidden 与
    状态均对齐。修复了把 main-attention 512-stride RoPE 误用于 128-stride Indexer
    的根因；冷 6 faults、reset 后零新增读盘，Release 与 ASan/UBSan 通过；
    [证据](../../reports/deepseek-v41-flash-admission-20260919/modelruntime-layer24-reindex/README.md)。
  - [x] layer 1 的 bounded position-0 Engram + Window 已落到同一个 7-node 真实
    Package → `ModelRuntime`：Engram 中间输出、最终 hidden、pre-mix、Router 与
    Window KV 全等；冷 6 faults、reset 后零新增读盘，Release、ASan/UBSan 与
    18/18 CTest 通过；
    [证据](../../reports/deepseek-v41-flash-admission-20260919/modelruntime-layer1-engram/README.md)。
    该门使用真实 24 行但仍是 literal-row acceptance；D3c 剩余工作是把动态
    verified sparse-row store、tokenizer/hash 和 Expert Package 绑定成同一运行时
    激活，而不是重复验证 layer 数学。
  - [x] layer 1 的动态读取 seam 已落到同一个 8-node Package → `ModelRuntime`：
    token ID 经 native hash 得到真实 24 行，retained FD 首次执行精确 `pread`
    48 次 / 6,336 bytes；reset 重放命中 demand-set cache，新增行读取为 0。
    Engram、hidden、pre-mix、Router 与 Window KV 全等，Release、ASan/UBSan 和
    非普通文件快速拒绝门通过；
    [证据](../../reports/deepseek-v41-flash-admission-20260919/modelruntime-layer1-engram-streamed/README.md)。
    该份早期证据仍是只填充 24 行的 production-layout sparse fixture，且 row store
    当时由 harness 持有；正式 Binding 所有权由下一项独立闭合。
  - [x] 同一 sparse row store 已作为三个通用 immutable artifact 正式进入 Model
    Package/Binding；native loader 保活已验证 FD，DeepSeek Plugin 不再按路径重开。
    Release 与 ASan/UBSan 数值仍全等，symlink/FIFO 快速拒绝，Runtime 销毁后资源
    归零；[证据](../../reports/deepseek-v41-flash-admission-20260919/modelruntime-layer1-engram-bound/README.md)。
    该门闭合 D3c 的运行时接线，但 sparse fixture 不是两张完整官方表；完整 row-store
    Build 属于 D4 全量构建的前置门。
  - [x] layer 1 的完整官方 `model-00047-of-00048.safetensors` 已经独立完整校验，
    在同盘原子晋升为 Package artifact，并由 Binding 保活同一 FD；Runtime 只按
    预编译 descriptor 的绝对 offset 读取，不在线解析 checkpoint。Release、
    ASan/UBSan 数值全等，symlink/FIFO fail closed；
    [证据](../../reports/deepseek-v41-flash-admission-20260919/modelruntime-layer1-engram-official-shard/README.md)。
  - [x] Worker 上 layer-14 官方 shard 已通过精确 size/SHA acquisition；表首/尾
    weight/scale 均从完整 shard 直接读取并与既有独立 range 证据一致，两个端点的
    native dequant 也均 BF16 bit-exact。该门只闭合 64-bit offset、完整 shard 与
    表布局，不冒称完整 layer-14 Runtime 已通过。
- [x] D4 Build preflight：精确选择 44/48 个 text shard（501,393,044,880 bytes），
  排除 vision 与 DSpark；冻结 192/192 每层 Expert ownership、一个 central TP2
  Resident 输出，并让两张 Engram artifact 先随 central Runtime 留在 Head。Head 峰值
  上界 802,720,522,896 bytes，现有磁盘足够，因此复用既有 crash-safe builder，不新增
  逐 shard Build 框架。旧 rank-local dry-run 与现有顺序 TP2 Plugin 不兼容，已由新的
  v1 Plan 直接替换；
  [计划与预算](../../reports/deepseek-v41-flash-admission-20260919/full-target-build/README.md)。
- [x] D4 首个完整 position-0 门：真实 CUDA-ready Package → Generic
  `ModelRuntime` 已连续执行全部 40 层，layer 14 Engram 包含在同一执行链中；最终
  BF16 hidden、129,280 个 FP32 logits 与 greedy token 均逐字节等于官方 TP2
  Oracle。默认运行不分配或回传逐层 trace；三次热执行中位数 184.330 ms，冷 240
  Expert faults 后重放零新增文件读取；
  [证据](../../reports/deepseek-v41-flash-admission-20260919/modelruntime-full-position0/README.md)。
- [x] D4 native 自回馈执行已消费 prompt `671,4787` 并连续生成 16 token；末步约
  375 ms（约 2.66 step/s）。重新生成的官方 17-position TP2 Oracle 在 Head/Worker
  均退出 0；去掉 prompt 内第二个 supplied token 之前的首个预测后，后续 16 个
  `int64` token 与 native 结果逐字节一致；
  [证据](../../reports/deepseek-v41-flash-admission-20260919/modelruntime-generation16/README.md)。
- [x] 首个 agent 协议门已贯通真实 Anthropic HTTP → DeepSeek V4.1 frontend →
  token backend → 完整 Package/ModelRuntime：health、非流式、SSE、强制结构化
  `tool_use` 与携带 `tool_result` 的第二轮均通过。修复了终止 EOS 泄漏进正文及
  EOS/空正文的 completion accounting。该门仍是 Head 单进程、单 session，Package
  分配 4096 positions；后续审查确认完整模型实际硬上限为 512，不能把分配量当成
  已支持上下文。286-token 工具 prompt + 34-token 输出耗时 91.82 s，337-token
  tool-result prompt + 14-token 输出耗时 90.43 s，已明确暴露逐 token Prefill 为当前
  首要性能阻塞，不冒称 agent 已可日常使用。
- [ ] D4 剩余：实现真实 multi-token Prefill；验证 reset/restart；随后接双机
  Expert ownership 和性能门。不能把协议跑通或
  position-0 smoke 当成双机可用服务。
  - multi-token Prefill 先以 prompt 全行执行 L0-L39 作为 exact correctness
    baseline，并与同一官方参考的首 token 及持久状态对齐；当前逐 token 17-position
    Oracle 只证明 decode-style 顺序执行，不证明 batched Prefill。
    - [x] 官方 TP2 batched-Prefill-2 基准已冻结：`The quick` 的末行预测为
      `13769`（` brown`），Head/Worker 的 hidden、logits、routes 均一致。旧 streaming
      路径对同一前缀预测 `1613`（`...`），不能继续充当 Prefill；
      [证据](../../reports/deepseek-v41-flash-admission-20260919/modelruntime-batched-prefill2/README.md)。
    - [x] C2 Package → `ModelRuntime` batched Prefill 已通过：两次 fresh process、
      reset/warm replay、全部 40 层 hidden、最终 hidden/logits/greedy 与 420 个唯一
      Expert route 均和官方 TP2 Oracle 精确一致；正式重发 Package root 为
      `c487e7e3519ccca0aea51842b806a59a9eec9d87d8376306bb26aa6760ddaeb1`。
      Release CTest 20/20，完整 C2 CUDA memcheck 为零错误；
      [证据](../../reports/deepseek-v41-flash-admission-20260919/modelruntime-batched-prefill2-native/README.md)。
    - [x] 下一门先测量一个实际 prompt chunk bucket 的官方 provider/shape，再扩展
      Package/Plan/Plugin；不把 C2 专用 launch 猜测性外推到 4K，也不引入上游的
      SM100、近似 replay、graph/speculative 或在线 JIT 路径。
      - [x] 首个 C16 官方 TP2 数值参考已冻结；16 行在 40 层共触达 1,737 个唯一
        `(layer, Expert)`，每层 25–61 个。两个 rank 的 route/output 一致；
        [证据](../../reports/deepseek-v41-flash-admission-20260919/modelruntime-batched-prefill16/README.md)。
      - [x] 已测量 C16 的 cuBLAS/DeepGEMM/reduction 物理 provider、workspace 与完整
        Expert arena 上界，并生成独立 C16 Plan/Package；C2 正式包未被修改。
        每个准入 key 必须包含 SM、精确 shape/page、量化/scale 布局、执行模式、
        workspace 和 build identity，并在 GB10 上实际执行；Activation 在接收 session
        前加载并解析全部 cubin/entry，在线缺 key 或首次模块加载均 fail closed。
        - [x] 两个 rank 的完整 cuBLAS 调用签名已观测一致：Router、ratio-2/ratio-1
          compressor、index-K、`wo_a` 与 TP 分片 LM head 的 shape/dtype/algo 已闭合，
          官方 handle workspace 为 32 MiB；[诊断记录](../../reports/deepseek-v41-flash-admission-20260919/modelruntime-batched-prefill16-provider/README.md)。
          logger 运行最终触发 rank 数值分叉，因此只作为 provider 枚举，不作为 C16
          数值 receipt。
        - [x] C16 reduction/RMS/pool、CSA 24/32 宽度及复用 AOT cubin 的 target
          execution 已随完整 40 层 native 路径通过。两次 fresh process 的 24 个 trace
          文件逐字节一致；固定官方参考为 16/16 greedy 一致，独立官方轨迹为 15/16，
          且两次官方全程本身并非 byte-exact。当前 service-capable qualified
          Package root 为
          `90c67ffaee4dc922dd78a21831ea8534569c94445bdd49487a60a2bc9f62fffa`；
          [证据](../../reports/deepseek-v41-flash-admission-20260919/modelruntime-batched-prefill16-native/README.md)。
          首版 routed Expert 保持 serial-M1，未引入按 Expert 聚合、gather/scatter 或
          新的 Generic Runtime 抽象。
      - [x] qualified C16 Package 已在同一进程连续完成两次请求，并经全新容器/进程
        restart 再次完成 16-token Prompt；每次均只报告一个 forward step。当前只批处理
        position-0 的首个 C16 chunk，后续 Prompt 保持 exact C1 tail，未冒充已支持任意
        position 的重复 C16 chunk。
      - [x] 同一 Package 已贯通现有 Anthropic `/v1/messages` frontend：真实模板的
        50-token Prompt 执行一个 C16 prefix 加 34 个 exact C1 tail，HTTP 200 并返回
        一个 output token；新 completion-accounting 合同通过。
      - [x] 静态双机实现前已核查 vLLM 官方 issue/PR，并冻结
        [Keep/Avoid/Defer 决策](../research/vllm-deepseek-v41-multinode-moe-20260922.md)：
        保持现有 `ExpertStorePort` 与通用 transport；DeepSeek 私有 owner-subset 路径按
        Expert ID 顺序生成 FP32 rank partial，Head 只做一次 `rank0 += rank1`；空 owner
        也显式完成 no-work 轮次；owner 过滤必须在读盘前发生；SM121 capability、
        metadata、workspace、entry 和 launch 整体准入。首门不引入 DeepEP/EPLB、
        dynamic placement、CUDA graph 或 grouped kernel。
      - [x] 静态双机 Expert ownership 的真实 40 层 C16 门已通过：两边分别消费
        自己的 192-ID Expert 半区，最终 hidden/logits/16 个 greedy ID 与冻结的
        central C16 结果逐字节一致；冷 arena 分别 866/868 faults，reset 后两边
        均零新增 Expert I/O，authenticated close 完成。C16 Package 上 T=1 的
        40 层冷/暖重放也已通过；不把它冒称旧 C1/C2 Package 已支持双机。
        OwnerExecutor C1 Oracle、C2/C16 原生对照和 GPU memcheck 均通过，
        transport/lifecycle Release 与 ASan/UBSan 通过。
        [证据与当前边界](../../reports/deepseek-v41-flash-admission-20260919/dual-node-owners/README.md)。
      - [x] 同一双机运行时贯通真实 Anthropic tool_use/tool_result/SSE：模型请求
        `add(17,25)`，客户端计算并返回 42，模型回答 42；独立 SSE 请求返回 READY。
        299-token 首轮 + 86-token 工具回执轮 + SSE 合计 303.99 s，协议通过但性能
        仍不足以称为日常 Agent 可用，不能据此勾选整个 Goal。
      - [x] 双机服务同进程、相同请求暖重放再次通过：共 96.319 s，三次请求分别
        76.266 / 17.587 / 2.465 s。确认冷暖影响显著，但没有据 HTTP 结果宣称
        每次请求 100% Expert cache hit。
      - [x] 跨 shape 数值回归定位与修复：C16 的单 warp Engram 归约误用于
        T=1/2，改变 FP32 加法顺序，导致 layer 1 单个 BF16 差异、后续 Router
        分叉及生成错误。恢复 T=1/2 的 128-thread 路径，T=16 保持冻结的 32-thread
        路径；真实 C16 Package 上 C1/C2/C16 与连续 16-token 的 34 项冻结产物
        重新逐字节一致。历史 C16 receipt 不再代替当前二进制的 C1/C2 回归；
        [复现检查与证据](../../reports/deepseek-v41-flash-admission-20260919/cross-shape-regression/README.md)。
      - [x] 服务能力报告与 Plugin 的 512-position 硬上限统一；共享入口在调用
        inference 前拒绝超限请求。512 只是当前实现边界，不代表已验收完整长度，
        1M 目标不变。
      - [x] 修复后二进制已用两组全新 Head/Worker 进程重跑连续生成：每组 17 步、
        每 owner 680 层请求，16 个 greedy ID 符合官方参考，最终 hidden/logits
        与当前 central 执行及两次重启互相逐字节一致；两端 authenticated close
        后均退出 0。原 C2 Package 的修复后完整 CUDA memcheck 为 0 错误/0 泄漏。
      - [x] 修复后真实双机 agent 工具回合、工具回执、SSE 均通过；同进程重放
        再次通过，合计 104.342 / 88.392 s。服务如实报告 512 positions，超限
        请求在入队前返回 HTTP 400，不再触发客户端的服务错误重试。
      - [x] 有界 C16-prefix → C1-decode 持久状态验收：固定相同 18 个输入与
        provider，比较位置 16/17 的逐层 hidden、路由及 KV/Engram 状态。
        此门不代表支持重复 C16 chunk 或一般长上下文。
        已完成同一 Session 的 C16→p16→p17 诊断链与 reset：36 项产物逐字节
        一致、无新增 Expert I/O，完整混合链 CUDA memcheck 为 0 错误/0 泄漏；
        旧 34 项回归及 Release/sanitizer 各 3 项检查均通过。另一次独立启动绑定了
        当前 binary/activation 的执行前后 hash，仍复现全部 36 项。首次官方双机
        参考跑完 120 层步骤后因 TP2 ranks 不一致而拒绝发布 receipt；当前保存
        两个 rank 的逐层诊断来定位首次分叉，不放宽门槛，不把 native 自一致性
        冒称 numerical qualification。
        诊断已定位官方 C16 的首次双 rank 差异到 layer 3/token 0/channel 2995
        的四路残差（最大差 0.905），不是普通末位舍入。前 0–2 层及该层输入/KV/
        Expert 集合相同。下一步限定在该边界的原生算子与 collective 交接，不改
        generic Runtime，也不以 traced 运行偶然一致替换失败参考。4 层 racecheck
        两卡 0 hazards、基础 NCCL 各 3,000 次 SUM 正确，均不能代替这道数值门。
        新的低扰动 mixed 路径两次独立运行均双 rank 成功，36 项状态与边界重复
        一致，C16 的 40 层和全部 12 项产物与 native bit-exact；历史参考失败仍保留。
        p16 layer 1 首次差异已定位到 base inverse RoPE：同一 sparse 输出上只有
        1 个 BF16 元素不同，后续 O-LoRA 扩散为 62 个元素。负指数改为 provider
        的正指数→FP32 倒数→乘位置，保持所有调用点和 ABI 不变。修正后混合链
        的全部 36 项产物与官方 TP2 参考 bit-exact（含 40 层有序路由/KV/hidden），
        reset 零新增 Expert I/O，旧 34 项回归继续通过。RoPE 同一真实输入的
        512 位置/双方向、含正负零的位比较也通过；这不是完整 512/1M 数值资格。
        独立重复官方参考双 rank 退出 0，完整 reference receipt 字节一致；两端
        各 180 个边界产物重算 hash 也一致。新参考与 native 再比对，36 项仍全部
        bit-exact；新设备 memcheck 为 0 错误/0 泄漏。不抹掉历史不同 tracing
        模式的失败记录，也不将固定输入续接门推广为任意长度支持。
        [当前状态与复现](../../reports/deepseek-v41-flash-admission-20260919/prefill-decode-state/README.md)。
      - [x] 固定重复 C16 门：`[C16@0,C16@16,C1@32,C1@33]` 共 34 个固定输入，
        40 层输出、所记录的 KV/Engram 状态、有序 Expert 路由及 reset/memcheck
        已通过。这里只验收 32-token 前缀及两步固定输入续接；
        不代表任意长度、窗口换环或重复分块服务已通过。更长上下文及双机 agent
        回归见下一未完成项，仍不直接取消 position guard，不新开 Runtime/ABI。
        以下保留本门的失败、定位与独立重复过程：
        实测确认 pinned 官方 provider 原实现仅支持 position-0 批处理和非零位置
        单 token；第二个 C16 的对照必须明确标为离线 position/cache/mask Adapter，
        不称为未修改的官方执行。旧 provider/driver 保持原 hash。原生第二块追加
        和 workspace 生命周期复用已实现，预算不增加；10 项离线参考合同测试、
        3 项检查器测试、Release 与 ASan/UBSan 各 3 项通过，尚待真机数值门。
        新二进制真实 `[C16,C16,C1,C1]` 的 48 项产物在 reset 后逐字节一致，
        且无新增 Expert I/O；旧 C1/C2/C16/16-token 生成的 34 项回归也通过。
        这些是 native 自一致性与旧基准检查，尚不勾选第二块的参考数值验收。
        独立未修改 C32 参考已在原 TP2 equality gate 失败；先保存已有 CPU 逐层
        数据定位，不改运算、不增加前向 clone，不用失败数据生成合格 receipt。
        新的双块参考两 rank 虽通过内部一致性，却在原首块第 20 层偏离冻结基准，
        因此第二块数值门仍未通过。L20 仅延长张量存活的边界探针又与原生完全
        一致，不能用此探针替换失败轨迹。非均匀 FP32 归约后立即消费小测试每卡
        512 次通过；下一步只对离线参考做同步执行对照，先解决参考的调度/生命周期
        敏感性，不让原生实现去追逐漂移结果，不为在线服务添加同步开销。
        仅设置离线参考 `CUDA_LAUNCH_BLOCKING=1` 的受控运行，两 rank 退出 0，
        与未加同步的原生执行 **48/48 产物逐字节一致**；模型精度/算子源码没有
        再改。确切异步缺陷 API 尚未证明，独立重复与新完整 memcheck 仍是前置门。
        [对比](../../reports/deepseek-v41-flash-admission-20260919/prefill-decode-state/chunk32-blocking-comparison.json)
        及 [环境控制](../../reports/deepseek-v41-flash-admission-20260919/prefill-decode-state/chunk32-blocking-environment.json)。
        独立重复已否决“同步即可修复”：同 image/source/precision/env 下再次双 rank
        退出 0，却从首块第 6 层漂移。保留两次证据，不据单次 48/48 宣告通过。
        接下来限定检查参考的有效写入/初始化、实际 Router 与按需权重加载一致性；
        原生完整 memcheck 独立推进，不能用原生自一致性替代稳定的外部参考。
        原生新整链 memcheck 已退出 0、0 错误/0 泄漏，48 项与普通执行完全一致；
        量化核 210 个逻辑 M/width/variant 用例、420 次双哨兵执行均通过写边界
        和未写满输出检查。下一步审参考的双重 Router：首次选择用于加载和记录，
        MoE 内部却重新选择，可能执行未加载 Expert。先观测/强制实际调用与加载
        集合闭合，再让加载与执行共享一次真实路由；尚不能断言这是漂移根因。
        单次 Router 加载/执行闭合已修复；加离线 cuBLAS workspace 控制的首轮
        TP2 成功，独立重复仍在首块第 21 层出现 rank 分叉，不能宣布根因已修。
        Main Review 同时纠正“全链浮点必须全部 bit-exact”的过严解读：原 C16
        门使用固定 hidden/末行 logits/greedy/唯一 Expert union 指标，阈值不变；
        canonical replay、前 12 层、单次 TP2 一致性与状态检查仍保持各自严格门。
        相同真实 norm 输入的 KV 隔离 Oracle 已覆盖四个边界、40 层，KV 值、
        历史保留、source reuse 与 padding 全部 bit-exact；它不验证 Indexer 或
        完整 attention。Head/Worker 相同 FFN 输入的 shared Expert 各 40×16
        次重放均等于冻结原生输出；Worker 只对所选 240 个张量做跨机 hash 校验，
        不宣称整个来源 shard 已重新校验。下一步仅检查首次第 21 层分叉边界，
        不重复扩建框架，不将这些局部门代替双块整链资格。
        第 21 层的提前保留与仅函数尾部保留两种截断诊断均双 rank 通过，前 22
        层 input/hidden 与 native 一致，仍没有复现完整轨迹的失败。原失败的
        第 21 层仅 token 0 偏离，有序路由仍相同。新通信日志确认实际加载的是
        NCCL 2.30.7，默认 Socket/Ring/LL128；现以 `NCCL_PROTO=^LL128` 跑同一
        完整参考作受控对照，日志已确认改用 Simple。尚未将通信协议判为根因，
        也未改在线路径；若通过必须独立重复后再审双块资格。
        此控制首轮已两端退出 0，全部 48 项与 native bit-exact；控制记录绑定实际
        动态库 hash、环境与日志。相同控制的全新双机独立重复也两端退出 0，
        48/48 再次 bit-exact，完整参考 receipt 字节一致；每端每轮的 240 个
        额外边界文件重算 hash 也一致。当前 norm 诊断二进制的完整 memcheck 也
        退出 0，0 错误/0 泄漏；48 项重放仍 bit-exact 且零新增 Expert I/O。Main
        据此通过固定 34 输入门，并冻结此参考环境供下一步使用。仍不据此宣布
        LL128 的具体缺陷已定位，也不宣称重复分块服务或 1M 已可用。
      - [ ] 双块门完成后，不逐个新增 position-32/48 特例；在私有 Adapter/Plugin
        内实现现有 512-position 边界内的统一 aligned-C16 算法。先保留旧 window
        的仍被早期 query 使用的行，再追加新 KV；逐 query 同时限制窗口下界与
        因果上界。窗口换环时不能先覆盖仍被本 chunk 使用的旧槽。
        - [x] 统一算法与容量界已实现：最多 655 行 KV、640 项/query 索引，合计
          711,680 bytes，复用既有 1,310,720-byte MHC scratch；Plan 预算不增。
          96 个窗口/索引用例、64 个 GPU 候选 mask 用例，以及真实 provider CPU
          窗口/候选块语义检查通过。新二进制保留旧 48 项精确结果，64+2 原生
          冷/重放的 72 项一致；两次独立双机参考均 72/72 bit-exact，完整参考
          receipt 字节相同，两端每轮 360 个边界文件重算 hash 也一致。64+2 的
          固定数值/重放门通过。144+2 跨窗口原生冷/重放也已完成，132 项逐字节
          一致，实际触达 3,747 个唯一 Expert，reset 无新增 I/O。首轮双机参考
          与独立复验均 132/132 bit-exact，两轮完整 receipt 字节相同；两端每轮
          660 个边界文件及 132 个核心诊断文件重算 hash、重放一致。144+2 固定
          数值/重放门通过。补充的原生对参考边界检查：64+2 为 224/224，144+2
          两轮均为 404/404，排除未写入的占位字段。512 与 496+16 两个原生冷/reset 日程现已完成，分别
          384/564 项产物逐字节重放；最大日程有真实 Expert 重载，不声称零 I/O。
          首轮双机 512 参考已退出 0：382/384 核心记录及 1152/1152 已写入边界
          记录逐字节一致；两处路由记录仅有离线复算选择分数逐位相同的 Expert
          顺序互换；原生 Router cubin + cuBLAS 的直接探针已在两个受影响层各
          重现 16 行原生 route，读回的两对选择分数逐位相同。20480 个 token-layer
          Top-6 集合全部相同。496+16 双机参考也已退出 0：563/564 核心与
          1756/1756 边界产物逐字节一致，唯一差异是同一处 position-460 tie；
          最后 16 个 scalar 位置的 route/KV/hidden/logits/greedy 全部一致。
          严格检查仍记录原始 route 文件差异。完整 512-C16 sanitizer 已退出 0，
          报告 0 错误/0 泄漏，冷/reset 的 384 项逐字节一致；496+16 scalar-tail
          sanitizer 也退出 0，报告 0 错误/0 泄漏，冷/reset 的 564 项逐字节一致，
          对 TP2 为 563/564 核心及 1756/1756 已写边界，仅有原先确认的
          position-460 Router 同分排序。新服务二进制的双机 496-token C16 Prompt 在同一进程
          重复两次，各 31 个 forward、官方 greedy token 671，两端退出 0；
          Mac 经 Tailscale 的真实 Anthropic 工具回合与 SSE 已通过，28.65 秒
          流式请求有两次 idle ping 后正常 `message_stop`。按请求拆分的 Expert
          I/O 与 1M 仍待验收，不能勾选整个 Goal。
          Head 容器停止曾落到 SIGKILL；已在既有 Rust frontend 接 SIGTERM/SIGINT，
          关闭后端 stdin 并 wait，避免 PID 1 忽略默认信号。主机测试曾抓到
          未释放管道句柄导致的 EOF 挂起，现修正并通过本地 Debug/Head Release
          7/7；新二进制 `0daa85b8…` 经两组全新双机容器与 Mac Tailscale
          实际请求验证：两次均返回 `READY`，Head/Worker 均退出 0 且认证
          关闭。旧版 `1fb444d…` 保留用于对照；服务容器在验收后已停止。
          此次 warm 496-token Prompt 为 51.70 s（约 9.59 prefill tok/s）；
          双机累计 Expert faults 与冻结路由的不同层-Expert 数完全相等，说明
          重复执行时 I/O 不再是主要解释。若吞吐不变，1M Prefill 约需 30 小时，
          故不能把“解除 512 guard”当作 Agent 可用。完整内存门之后先按现有
          域计时区分 attention/Expert/transport，再决定大批次与并行化改动。
          静态热路径还发现结构性开销：Owner Plugin 对每条 route 顺序执行
          M=1 的两次 up GEMM、SwiGLU、量化、down GEMM 和 add，至少 6 次
          CUDA launch/route。冻结 496-token 路由与双机计数一致：单请求
          Head/Worker 为 60,012/59,028 条 route，合计约 714,240 次 Expert
          kernel launch；按 Expert 分组仍有 24,886/25,434 个组。已用
          相同权重/输入做 Expert 算子级原生对照，也已用有界 C16 层验
          grouped Expert 的数值与耗时。整模 vLLM 同模型对照以其能在两台
          Spark 上执行为前提：V4.1 官方 checkpoint 为 510.3 GB，不能把
          旧 V4 Flash 约 200 GB 的 1000 tok/s 当作严格同模型基线。
          不先调缓存或仅加大 batch 后仍逐 route 跑 M=1。
          现有 frozen FP4 up/down cubin 的 ABI 已有运行时 `M` 参数，生成源码
          按 32 行 tile 处理；共享 Expert 路径也已实际以 `M=16` 调用同型接口。
          因而先试“同一 Expert 的 C16 行打包→M≤16 GEMM→按原 Expert 顺序
          scatter/add”，不先引入新 GEMM 框架；必须验证逐行 quant、权重、
          SwiGLU 与 FP32 累加次序的 bit-exact，并实测 Owner 耗时。冻结路由中
          每组平均 2.41/2.32 行，所以仅同 Expert 分组不是 100× 解法；
          若收益不足，再验证跨 Expert persistent/grouped kernel 与 CED Plan。
          首个 Worker GB10 原生微实验已通过：现有 up/down cubin 在重复及
          不同行输入下，M=1 分别执行与 M=2/4/8/16 成组执行逐字节一致；
          M=16 单算子约快 13–16×，但真实组平均仅 2.3–2.4 行，不能宣称
          整模有同等收益。C16 Owner 全链、Compute Sanitizer、双机完整
          496-token 对照均已通过：warm 51.70→41.45 s，Owner 计算/回读
          两侧累计约 39/39→17/17 s。通用 Runtime 按 Plan 识别仅输出的
          末尾 3 节点，并在服务中间 Prompt 分块按 Session 跳过；warm 再到
          19.18 s；加入跨步输出依赖 fail-closed 检查后的最终二进制重测
          18.68 s（约 26.56 tok/s），greedy 仍为官方 671。主机 Runtime/
          generation Release 与 ASan/UBSan 通过。最终二进制从 Mac 经
          Tailscale 再跑真实工具回合，`add(17,25)` → `42` 与 SSE `READY`
          均通过，共 51.16 s；Agent 协议可用，但时延及 1M/双并发仍未达标。
          [端到端与 profiler 证据](../../reports/deepseek-v41-flash-admission-20260919/aligned-prefill/grouped-state-only-performance.md)。
          [原始测量与边界](../../reports/deepseek-v41-flash-admission-20260919/aligned-prefill/fp4-batch-probe.md)。
          [实现、证据与未完成矩阵](../../reports/deepseek-v41-flash-admission-20260919/aligned-prefill/README.md)。
        - 重新推导最大 scratch/top-k/KV footprint，确认生命周期重用与 Plan
          预算闭合；若预算变化，重发 Package，不修改旧 Package。
        - CPU ring/state/mask 检查后，以 64、跨 128 窗口的 144、再到 512 的
          完整链验证；按相同同步离线参考检查 hidden、KV、路由与连续生成。
        - 之后才接双机 owner + Anthropic 工具回合，检查 cold/warm、reset/restart
          及 CUDA 内存安全，测真实 Prompt 延迟；再从 Mac 经 Tailscale 调用
          health、`/v1/messages`、SSE 和工具回合，确认外部 Agent 可接入。
          512 仍只是阶段门，不替代 1M。
          服务复用已有生成驱动，C16 通过后再调整 Backend 的单批次上限，C2
          保留原限制。新增连续分块/尾段/反馈/中间 EOS/reset 主机测试已通过
          Release 与 ASan/UBSan；私有 Backend 的 C16 重复分块策略已在源码接线，
          独立 Release 服务构建及主机生成测试已通过，旧数值二进制保持不变；
          真实双机服务、Mac Tailscale 工具回合、SSE 和干净重启均已验收；
          新的 grouped/state-only 性能候选尚未升级为长期服务配置。
          Anthropic SSE 的 15 秒空闲 ping 和 `message_stop` 结果确认已通过主机
          Debug/Release 和真实 Mac→Head 流式请求。
      - [ ] 1M 需要另行闭合真实大范围 Indexer/candidate/top-k、长位置 RoPE/KV
        Package 和有界调度，不能沿用当前短范围“所有 compressed key 均可纳入”
        的条件，也不能通过只提高服务声明值来假装支持。
        私有生成驱动的主机轨迹预检已按实际批次、尾段和 decode 步数预留，合计
        上限 64 MiB；Release/ASan/UBSan 已验证 1M/C16 主机预检可达首次上传，
        并注入上传失败而未执行模型，同时验证超大轨迹在分配前拒绝。此项不代表
        原生模型 1M 已通过，当前数值实验继续使用未改动的既有二进制。
        在现有 512 与双机服务门后，按以下依赖收敛，不新增通用框架或 v2：
        - [ ] 将固定 513-candidate 的 Indexer 评分/选择接为实际长度合同，Full/
          Reindex 输出原始 Top-512 行 ID，Reuse 必须消费该状态。先测 ratio1 的
          第 513 token、ratio2 的第 1026 token，覆盖并列分数、因果 mask 和同形状输出。
          容量根因已明确：当前 C1 Attention workspace 只有 5 MiB，独立
          CUDA Toolkit CUB 的 1M Top-512 探针临时区实测 8,515,071 B；
          `launch_index_logits` 仍固定 513 列，若直接构造双 rank 的
          `16×1M` BF16 logits 会占 64 MiB。实现须按块评分并把分数汇入
          有界全局缓冲，选择器使用 Plan 预分配 workspace，不在 launch 时
          分配或保留整张 logits；以真实数值和内存峰值回填 Adapter Plan。
          首个算子级证据：Worker 上同一官方 layer-24 513-candidate Oracle
          的 GEMM 分成 `256+257` 与 `512+1` 后，两种 logits 均逐字节等于
          原完整 GEMM，后续 Score/Top-512 仍通过。扩展探针用真实两 rank
          Query 与重复的真实 Index K 测 20K/1M 行：`512`/`4096` 分块
          logits 均逐字节等于同宽度整块 cuBLAS。真实长历史的 Score、
          candidate mask、Top-K 及在线 workspace 仍未验证。
          私有 Plugin 已用一条 `512+1` 评分循环替代 Full/Reindex 重复实现；
          新版 Reindex cubin 两次编译及 CMake 嵌入哈希一致，Worker 单算子
          得分与官方 Oracle 逐字节相同。新整模二进制的固定 513-input
          冷/reset 已完成，全部原生诊断目录逐字节等于旧候选，严格官方
          checker 的 394/396 核心与 1,192 边界结果完全相同；新版独立
          完整冷/reset CUDA memcheck 已退出 0、零错误零泄漏，数值产物
          逐字节等于该版普通运行。
          已确认现有 C16 Package 实际预留 4096 positions，故前两道边界可
          复用旧 Expert/Resident payload。position-512 候选已在模型私有 Plugin
          接入真实 513-candidate 评分/Top-512、Reuse 选集与 641-row KV；
          两台 Spark 的官方 `32×C16+1×C1` TP2 参考均退出 0，双 rank
          receipt 相互一致；原生冷/reset 也退出 0。新增 p512 的 12/12
          核心产物（含 40 层 KV、hidden、全 logits、路由）与参考逐字节一致，
          前 512 输入的全部产物和两处历史 Router 同分差异保持原样。
          这是**固定输入数值门**，不是任意 513-position 服务资格；旧候选完整
          冷/reset CUDA memcheck 已退出 0、零错误零泄漏，数值产物与普通运行
          一致。新的分块评分整模二进制也已单独通过固定输入数值与完整内存门。
          不要为了这个单 token 门单独把服务
          guard 提到 513；下一开发门是可变宽度 Indexer、ratio2 p1026 和
          Plan 工作区闭合，之后再做真实服务边界/超界测试。当前服务 guard
          保持 512。
          [当前验收记录](../../reports/deepseek-v41-flash-admission-20260919/boundary513/README.md)。
        - [ ] 实现 layer20 的评分选块，超过 2048 个可达 8-position 块时不再全选；
          测非平凡选块、不完整尾块与后续 Reindex 对候选 mask 的真实消费。
          独立 CUB/PyTorch 合成 FP32 探针已在 16,385 与 1M 宽度验证
          Top-2,048、最新不完整块强制保留和不可达块剔除；真实 BF16 layer20
          评分、模型私有 Plugin 接线及后续 Reindex 消费仍未通过。另以冻结
          layer-24 的真实 BF16 分数重复成 1M 历史，CUB 与 PyTorch CUDA
          在同分密集的三组可达范围中仍得到相同选块；此输入不是官方
          layer-20 长历史 Oracle。
        - [ ] 长历史使用有界 KV 寻址/暂存，不能全量复制压缩历史或假设 C16 的
          Top-512 并集仍只有 512 行；闭合 workspace、原始 ID 与 AOT 参数。已有
          CSA2 的动态长度/64-bit 地址能力优先复用，先测高位行、不同 query 选集和越界。
        - [ ] 现有 Adapter 已能表达 1M state/RoPE；实际重发对应 Plan/Resident/
          Package 并验收高位 RoPE、ratio2 奇偶尾状态、共享状态、reset，不能继承
          旧 C16 Package 的数值资格。独立 Worker Oracle 已证明离线生成的完整
          1M RoPE literal（268,435,456 B）在官方 CUDA 默认设备策略下逐字节
          等于 pinned 官方函数；尚未作为 1M Resident Package 发布或被 Runtime
          消费。无须新 Adapter 或重新构建未变 Expert 权重。
        - [ ] 最后同步执行 guard、C16 glue 与服务能力报告；真实消费到 1M 边界并
          完成双机连续生成、超界拒绝与 Agent 验收，再宣称 1M 可用。
      - [ ] 至少两路并发需同一服务上两个真实 Session、隔离的 KV/activation/
        路由、两个同时进行的双机 Owner 连接/请求、每节点内存预算与取消/
        重启门。当前 Package/服务只有单 Session、单 Worker 连接；不把
        多个串行请求或两个独立进程冒充并发通过。
        官方 1M C16 Plan 的逻辑预算：Resident 12,811,791,616 B，
        每 Session 的 state/scratch/output/max-workspace 合计
        3,514,211,200 B；当前 4096-slot Expert arena 为 77,007,421,440 B。
        Head 两 Session 合计约 90.20 GiB，距 96 GiB 执行门仅约
        6.23 GB，尚未计入 transport/allocator/OS 与峰值。硬件并非显然
        无法容纳两路，但必须实测物理占用与 cache 退化，不能仅凭逻辑和数准入。
      - [ ] 性能仍未到基本可用：纯 warm C1 reset 重放约 184.85 ms/token，
        Nsight 的最后 185 ms 内 GPU kernel 忙 176.86 ms、无 `pread`；
        活跃 kernel 时间主要是 FP4 routed（42.5%）和 FP8 shared（37.4%）。
        不同反馈 token 的 525 ms 第二步有约 340 ms `pread`，不能误称
        100% hit。现有双机 warm 496-token Prompt 仅 26.56 tok/s；即使
        乐观地假设该速率在长序列不降，填满 1M 也约需 11 小时，不能把
        长度可寻址直接当成可用。Prefill 后续先验证更大且数值正确的分块、跨 Expert
        kernel/模型原生 CED；decode 后续评估已有 DSpark，并对每项以
        Agent warm tok/s 与正式质量门做取舍，不承诺 1000 tok/s 推断值。
        B12X 0.15.3 的 W4A16 C1/Top-6 候选已做有界否决实验：H=5120、
        I=2304 的 E6 与 E192 AOT 导出均可两次逐字节复现，但纯 C++ C ABI
        首次执行即发生非法全局读；E6 同输入的 Python/JIT 路径可执行。
        Compute Sanitizer 在 E192 native probe 报告 14,448 个错误，因此该
        provider 未接入 Runtime，也没有用 JIT 绕过在线禁令。除非先修复并通过
        native AOT/memcheck 门，否则不沿这条支线继续扩建。
  - V4.1 的 CED 优化由 Adapter 编译为独立 Plan variant；Generic Runtime 只执行
    phase、row selection 与 state dependency。不能在 Runtime 写死 20/40/128。
  - 精确 decoder tail 至少覆盖 `128 + 18*127 = 2414` 行依赖 halo（可按物理
    schedule 向上取整）；只保留最后 128 行属于近似策略，不能混入 Exact 模式。
    采用前须用固定首-token/state Oracle 重新过门。
- [ ] D3–D5 按上述依赖继续，不提前标记通过。

研究依据：[适配调查](../research/deepseek-v41-flash-fit.md)。
