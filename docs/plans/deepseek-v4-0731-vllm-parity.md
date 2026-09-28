# DeepSeek-V4-Flash-0731 全常驻 vLLM 对齐计划

状态：2026-09-28，当前 Goal。此计划只处理官方
`deepseek-ai/DeepSeek-V4-Flash-0731` 在两台 DGX Spark 上的全常驻执行对齐；
不扩建通用基础设施，不切换模型，不用 MTP、并发或缓存命中掩盖标量引擎差距。

## 2026-09-28 交接快照（优先于下方历史阶段描述）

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
