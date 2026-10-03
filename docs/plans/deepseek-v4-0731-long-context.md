# DeepSeek-V4-Flash-0731：1M 位置的单 token decode（M2）

更新：2026-09-29。目标：任意位置 p < 1,048,576 的单 token decode 与官方 `inference/model.py`
逐位一致（Indexer 打分按合同 R-idx，见第 3 节），graph 模式按实际长度做 O(count) 的工作。上位计划见
`deepseek-v4-0731-agent-serving.md`（M2）。参考环境为官方参考所用的镜像：torch 2.11.0+cu130、cuBLAS 13.1。

## 1. 状态布局与容量

新的 long-context Plan：`--positions N`，N 为 512 … 1,048,576 的 2 的幂。p16/p256 的 Plan、表和
workspace 逐字节不变（adapter 只在 N > 256 时走新分支；Python 单测断言 legacy Plan 不含新名字和新
workspace）。long-context Plan 只支持 serving TP2 形态（`--tensor-parallel-world 2 --fp8-wo-tp2
--fused-input-projections --contiguous-kv`），builder 和 Plugin 都会检查。

| 层（数量） | session state（每 rank；两 rank 各存一份，MQA KV 不按 head 切） |
| --- | --- |
| ratio4（21） | `window_kv` [128 + N/4, 512] bf16（128 行窗口环 + 全部压缩行，contiguous）；`indexer_kv` [N/4, 128] bf16；compressor/indexer tail 80 KiB |
| ratio128（20） | `window_kv` [128 + N/128, 512] bf16；compressor tail 512 KiB |
| window（2） | `window_kv` [128, 512] bf16 |

RoPE 表（resident，每 rank 一份，按视图 ID 去重）：

- `yarn_rope_frequencies_pN` (N, 32, 2) fp32：compress_rope_theta=160000 + YaRN（factor 16、
  original 65536、beta 32/1），ratio4 与 ratio128 两族共用（官方两族是同一个 `precompute_freqs_cis`）。
  由 builder 在 CUDA 上用与官方相同的 torch 算子序列生成（`outer(arange, freqs)` → `polar`），第 i 行与表长无关，
  所以 p16/p256 表就是它的前缀。
- `yarn_cos_sin_pN` (N, 64)：同一张表的 [cos×32 | sin×32] 布局，给 WO-A quant cubin 做逆 RoPE。
- `window_cos_sin_pN` (N, 64)：window 层的逆 RoPE 表（theta 10000、无 YaRN）；window 层 Q/KV 的
  RoPE 仍按现有做法在 kernel 里 `sincosf(p·f)`。

| 每 rank 显存 | N = 4096 | N = 131072 | N = 1048576 |
| --- | ---: | ---: | ---: |
| ratio4 state | 21 × 1.45 MiB = 30 MiB | 21 × 40.2 MiB = 844 MiB | 21 × 320.2 MiB = 6.57 GiB |
| ratio128 state | 20 × 0.66 MiB = 13 MiB | 20 × 1.62 MiB = 32 MiB | 20 × 8.62 MiB = 172 MiB |
| window state | 2 × 128 KiB | 2 × 128 KiB | 2 × 128 KiB |
| RoPE 表（resident，跨 session 共享） | 3 MiB | 96 MiB | 768 MiB |
| workspace（每 session 一份，取各节点最大） | 7.7 MiB | 7.7 MiB | 7.7 MiB |
| 合计（p256 Package 的 state 为 39 MiB） | ≈ 0.05 GiB | ≈ 0.96 GiB | ≈ 7.5 GiB |

每 session 的部分只有 state 和 workspace（128K：≈ 0.88 GiB；1M：≈ 6.75 GiB），全部按 Plan 的容量
分配，所以第二个 32K session 与大 session 共用权重和 RoPE 表时只多出自己的 state。builder 的
`cuda_uma_ceiling_bytes` 已按 Plan 的 buffer 字节自动计入；device copy 用的 `activation-devcopy.json`
需在此基础上照旧加 10 GiB。

long-context workspace（8,100,096 B）= ratio4 布局（5,743,360 B）+ 设备游标（8 B，serial 路径用）+
列表长度（4 B）+ top-k 直方图（1 KiB）+ attention 索引列表（8448 × int32）+ Indexer 分数
（2^18 × bf16）+ long sparse scratch（1,797,376 B，topk ≤ 8320；多 CTA top-k 的 196 KiB scratch
也借用这块，它在 sparse attention 写入之前用完）。

### 1.1 可变尾部状态与截断（给 M8）

| 状态 | 位置 | 1M 下每层大小 | 内容 |
| --- | --- | ---: | --- |
| 窗口环 | `mutable_state[0]`（`window_kv`）第 0–127 行 | 128 KiB（43 层都有） | 位置 q 的 KV 在槽 q % 128 |
| ratio4 主 compressor 尾 | `mutable_state[1]`、`[2]`（kv/score，fp32 [8][1024]） | 各 32 KiB | 当前块和上一块（overlap）的未池化行 |
| ratio4 Indexer compressor 尾 | `mutable_state[3]`、`[4]`（fp32 [8][256]） | 各 8 KiB | 同上 |
| ratio128 compressor 尾 | `mutable_state[1]`、`[2]`（fp32 [128][512]） | 各 256 KiB | 当前未满 128 的块 |
| 游标 | 不在 state 里：graph 用 runtime 的设备游标，serial 路径每次重写 workspace 的 `lc_cursor` | — | — |

只追加的数组：`window_kv` 第 128 行起的压缩行（ratio4 N/4 行，ratio128 N/128 行）和 ratio4 的
`indexer_kv`（contiguous 布局下是 `mutable_state[5]`）。第 g 行只依赖位置 < (g+1)·ratio 的 token。

截断到位置 P（保留 0…P−1）：

- 只追加数组只需把逻辑长度（session 位置）退回 P。行 g < ⌊P/ratio⌋ 仍然有效；更后面的行不会被读
  （每个 kernel 的行数都由位置算出），重新生成时会被同样的位写回。
- 尾部状态不能靠退长度恢复：窗口环的槽已被 ≥ P 的位置覆盖，compressor 尾里是 ≥ P 位置的部分块。
  做法（M8 已实现，见 `deepseek-v4-0731-session-rollback.md`）：在某个位置 C ≤ P 对上表的尾部状态做快照
  （每个快照 43 × 128 KiB + 21 × 80 KiB + 20 × 512 KiB ≈ 17.0 MiB，与容量无关；C 为 128 的倍数时 ratio128
  尾只含已池化的块，可不存，约 7.0 MiB），回滚时恢复快照、把位置设为 C，再按契约 R 用分块 prefill 重算
  C … P − 1；重算写回的压缩行与原来逐位相同。
  - 更正：原先的第二种方案“把尾部状态置为 reset 值，从 Q = max(0, min(P − 128, 128·⌊P/128⌋, 4·⌊P/4⌋ − 4))
    起只凭 token 重算到 P − 1”不精确。第 l > 0 层位置 q 的 KV 取决于第 l − 1 层在窗口位置 q − 127 … q 上的
    注意力，而这些位置的环槽在 128 个位置之后就被覆盖；重算位置 Q 需要 Q 时刻的窗口环，截断后已不存在。
    只有第 0 层能单凭 token 重建，所以重算必须从一个快照开始。

## 2. 位置相关语义（逐条对官方）

- **窗口索引顺序（decode，`get_window_topk_idxs`）**：p = 0 → `[0]`；1 ≤ p < 127 → `[0..p]` 后接 -1；
  p ≥ 127 → `[(p % 128) + 1 .. 127, 0 .. p % 128]`（最旧的在前）。
  - 旧的 p16/p256 kernel（graph 的 `indices`/`ratio4_scored_indices`，serial 的冻结 glue
    `window_indices`/`ratio4_indices`）在 p ≥ 128 时输出 `[0..127]`。sparse attention 按 16 个 key
    一块做 online softmax，顺序不同结果就不逐位相同，所以旧 p256 Package 在 p = 128…255 与官方不逐位一致。
  - 现在所有 Package（p16、p256、long-context）的 serial 和 graph 路径都用官方顺序
    （`long_context.cu: mirage_deepseek_v4_lc_indices`，位置可来自设备游标或 host 参数）。
    `MIRAGE_V4_LEGACY_INDEX_LISTS=1`（或 A/B 位 262144，即 bit 18；bit 14–16 已用于 L2 预取）只让 p16/p256 节点回到旧列表，用于 A/B 归因。
- **压缩行**：ratio4 在 p % 4 == 3 时写第 p/4 行，ratio128 在 (p+1) % 128 == 0 时写第 p/128 行，RoPE 取表的
  p+1−ratio 行（现有 graph kernel，行号放大后同一代码）。
- **列表长度**：官方列表长度就是 topk。ratio4 为 `base + min(512, (p+1)/4)`，ratio128 为 `base + (p+1)/128`，
  window 为 `base`，其中 base 在 p = 0 时是 1，否则是 128。
  - long-context 路径把长度写进 workspace，sparse attention 按这个长度执行，不补 -1。
  - p16/p256 路径仍按 Package 的固定长度（graph：128 + capacity；serial：128 + 行数）补 -1，与之前相同。

## 3. Indexer（ratio4）：合同 R-idx

官方（decode）：`index_score = einsum("bshd,btd->bsht", q, kv_cache[:, :c])`、`relu_()`、乘
`weights_proj(x) * (128^-0.5 * 64^-0.5)`、`.sum(dim=2)`、`topk(min(512, c))`，c = (p+1)//4。

### 3.1 为什么要 pin 打分

官方的 bf16 einsum 由 cuBLAS 按 c 选 kernel，结果随 c 变（M1 与 M2 独立测得，GB10、cuBLAS 13.1）：

- 同一 (query, row) 对的 logit 至少有 6 种不同结果；前 1,099 个 c 中有 1,083 处换了数值类别；
- M2 的逐 T 日志（`cublasLtTSTMatmul` 的 algo 行）与候选算术对照：
  - k16 MMA 链（本合同的算术）：algo 21（多种 tile）、algo 24 32×32、algo 67 opt16，以及 T = 350、4097、
    20000、262144 等；
  - k8 MMA 链：algo 24 64×128/128×64（T = 19999、262143）；
  - split-K 2、bf16 partial（`bf16(bf16(P0)+bf16(P1))`，REDUCTION_SCHEME_OUTPUT_TYPE）：奇数 T ≥ 351；
  - algo 67 opt29 64×32 split-K 4（T = 184…248、2048）、algo 67 opt17（T = 256…1024）、algo 23（T = 300、340）
    还有未复现的变体；
- 旧 Mirage 用 `CUBLAS_COMPUTE_32F_PEDANTIC`、m = capacity（graph）或 count（serial），与上述任何一种都不
  保证相同。

按 c 模仿 cuBLAS 需要 26 万个 c 的表加每个 kernel 的孪生，还依赖库版本和 workspace，prefill 也无法批量。
主会话决定（2026-09-29）采用方案 P：**打分 pin 成一个与行、列、批无关的 kernel**，其余照官方。

### 3.2 合同

- `logit[s][h][t] = cvt.rn.bf16.f32(D)`，D 为 8 条 `mma.sync.m16n8k16.row.col.f32.bf16.bf16.f32`
  按 k 块 [16i, 16i+16)、i = 0…7 依次链接，累加器初值 +0.0。每个元素只取决于 q[s][h][:] 与 k[t][:]。
- `x[h] = bf16(relu(logit[h]) · bf16(w[h] · fl(128^-0.5·64^-0.5)))`；relu 保留 NaN（torch `clamp_min`）。
- `score[t] = bf16(Σ_h x[h])`，求和顺序按 torch 对 [1,1,64,c] 做 dim 2 求和
  （`gpu_reduce_kernel<bf16, bf16, vt0=4>`，由 `setReduceConfig` 推得，M1 的 `indexer_order.py` 同样结论）：
  - c = 1：lane 树，先 x_t + x_{t+32}，再按 16、8、4、2、1 相加；
  - c % 4 == 0 且 c ≥ 128：a_i(y) = Σ_j x[y+4i+16j]，P_y = ((a0+a1)+a2)+a3，结果为 (P0+P2)+(P1+P3)；
  - 其余：acc_i = Σ_j x[i+4j]，结果为 ((acc0+acc1)+acc2)+acc3；最后按 c10::BFloat16 舍入（NaN→0x7fc0）。
- 列表 = 128 个窗口项（官方顺序）+ `128 + topk(min(512, c))`，顺序与 torch 2.11 CUDA 相同：
  - radix select 第 k 大的 key（`TopKTypeConfig<bf16>`：NaN 最大，−0 < +0），先按行号收集 [> kth]，
    再按行号收集前 (k − G) 个 [== kth]；
  - k ≤ 32：`SmallBitonicSort`（32 槽、16 线程、GTOp、不稳定网络，逐步复刻）；
  - 33 ≤ k ≤ 128 的 WarpMergeSort 和 k ≥ 129 的 radix sort 都稳定。本合同的分数不会是 −0、NaN 只有一种
    编码，所以两者都等价于（key 降序，行号升序）。c > 512 时 k = 512，这就是一个全序。
- `mirage_v4_indexer_contract()` 返回这段合同的单行文本，写进参考的 receipt。

在 FP4 网格上的实际输入（q 与 index key 都是 fp4 模拟值）里，只要 4 个 32 元块的 scale 指数之和相差不超过
11，逐块乘积和精确落在 fp32 内，k16 链就等于精确点积舍入一次，与 cuBLAS 的所有 fp32 累加 kernel 相同；
只有 bf16 partial 的 split-K 和极端 scale 分布会不同。所以 R-idx 与官方的差别集中在少数 c 和少数行上。

### 3.3 实现与 C ABI（`src/indexer_score.cu`，头文件 `indexer_score.h`）

| 函数 | 用途 |
| --- | --- |
| `mirage_v4_indexer_logits(q, queries, keys, rows, logits, stream)` | 只算 pinned logits，[queries][64][rows] |
| `mirage_v4_indexer_score(q, kv, out, queries, heads, rows, stream)` | M1 `official_reference/reference.py --indexer-score-lib` 约定的 einsum 替身，任意 head 数（TP2 每 rank 32），返回 cudaError_t 值 |
| `mirage_v4_indexer_scores(q, weights, queries, keys, rows, cursor, position, scores, stride, mask_to, histogram, stream)` | 分数；query s 的位置 = (cursor ? *cursor : position) + s，c_s = min((p+1)/4, rows)；[c_s, mask_to) 写 −inf；单 query 时可同时出 key 高字节直方图 |
| `mirage_v4_indexer_list(scores, stride, histogram, queries, rows, cursor, position, list, list_stride, length, pad_to, scratch, stream)` | 窗口 + top-k 列表、−1 补齐、列表长度 |
| `mirage_v4_indexer_list_scratch_bytes()` | 多 CTA top-k 的 scratch 字节数（200,704） |

所有入口在检查指针之前先把空问题（没有 query，或没有行也没有要写 −inf 的列）当作 no-op 返回 cudaSuccess：
torch 对空张量给出空指针，官方 Indexer 在位置 0–2 对 0 行做 einsum（stage24 的 layer 2 oracle 因此报
CUDA error 1）。`indexer_score_hook.py` 对空输出也直接返回。`long_context_test --library=<.so>` 用 dlopen
对共享库本身检查这些情况和结果一致性。
| `mirage_v4_indexer_prefill_scorer(...)` | 与 prefill 的 `MirageV4IndexScorer` 签名相同（多 query、各自的 c、columns 以内补 −inf、不改 weights） |

- decode 打分：96 个 CTA grid-stride 遍历 64 行一块的 c 行，2 级 cp.async 流水，query 分片常驻寄存器，同时
  累计 top-k 直方图。
- 多 query 打分：CTA = 64 行 key × 8 个 query，key 分片常驻寄存器，query 逐个经 smem 进入，key 作 A 操作数，
  与 decode 的 MMA 链逐条相同。
- 列表：c ≤ 512 时一个 CTA（c ≤ 32 一个 warp 复刻 bitonic 网络；否则按（key 降序，行号升序）排名）。
  c > 512 时两趟 96 CTA 的选择（低字节直方图；收集 > kth 的行和每块前若干个 == kth 的行），最后一个 CTA 按
  块前缀取前 take 个 == kth 的行并排名。没有 scratch 时退回单 CTA 的三趟扫描，结果相同。
- `libmirage_deepseek_v4_indexer_score.so`（CMake 目标，静态 CUDA runtime）供 ctypes 使用；
  `runtime/experiments/deepseek_v4/indexer_score_hook.py` 给出 `PinnedIndexerScore.einsum(q, kv)`
  （调用 `mirage_v4_indexer_score`，与 M1 的 `reference.py` 是同一个入口）。
  `layer0_full_oracle.py --indexer-score-library` 用它替换 einsum，receipt 的 kind 加 `-r-idx`，并记录
  合同文本和库的 sha256；long-position 模式必须带这个参数。

### 3.4 旧规则的改动

旧 p16/p256 路径是 cuBLAS pedantic GEMM（m = capacity 或 count）+ `ratio4_scored_indices`（按 head 顺序
求和、fmaxf relu、同分按行号降序）+ 窗口 slot 顺序。现在 p16/p256 的 serial 与 graph 路径都用 R-idx 的
`mirage_v4_indexer_scores/list` 和官方窗口顺序（分数放在 logits scratch 的 +4096 处，Package 与 workspace
不变）。旧 kernel 和 `position_kernels_test` 对冻结 cubin 的比对保留，只在 A/B 开关下使用。

### 3.5 验证（`mirage_deepseek_v4_long_context_test`，全部要求 0 差异）

- pinned logits：对照独立实现的朴素 kernel（每 warp 从全局内存直接取 fragment 做同一条链），24 个行数 × 4 类
  数据；平移行（换 tile 与 tile 内位置）、换行数、单 query 与 8 query 批，逐元素不变；
- 分数：decode kernel（游标位置、capacity > c、−inf 补齐、直方图）和多 query kernel（每个 query 自己的 c），
  对照 host 上由 pinned logits 按 torch 顺序求和的参考，覆盖 c = 1…262,144 的各类；
- 列表：对照 torch 2.11 topk 的 host 模拟，包括打分结果、同分密集集合（含 NaN）、多 CTA 与单 CTA 两种路径、
  批量 query、p16/p256 几何下的全部位置（graph 与 serial）；
- prefill 打分入口对照 M3 内置的 prefill scorer：逐位相同（两者 A/B 操作数角色相反，说明 MMA 的元素结果与
  操作数角色无关）；
- ratio128/window 列表到 1,048,575，游标与 host 位置两种；graph 重放。
- `--torch=DIR`：`indexer_topk_reference.py` 在参考 torch 中导出 einsum（relu 前的 logits）/sum/topk；检查
  torch 自己的 logits 按本文的求和顺序得到 torch 的分数、topk 与 torch 相同，并报告 pinned/cuBLAS logits 与
  torch einsum 的差异数。2026-09-29 的导出（T = 1…262,144 共 29 个 T，随机正态数据）：求和顺序、topk、同分
  topk 全部 0 差异（含 T = 1）。pinned logits 与 torch einsum 的差异：T ≤ 128 时为 0–2 个；T = 1000：7；
  T = 19,999：22；T = 262,143：383；奇数 T = 511/513（bf16 partial split-K）约 37%。这就是合同要写明的替换。
- ctypes 钩子在参考 torch 容器中可用（静态 CUDA runtime）：64 head 与 32 head、1–7 个 query、1–4096 行，
  逐 query 与平移行都不变。
- 旧 p16/p256 的 cuBLAS pedantic GEMM 与 pinned 链（随机正态 + 宽指数数据）：m = 1、2、4、5、8、16 时 0 差异，
  m = 3：1/384，m = 64：3/8192，m = 1024：13/131072（仅报告）。

## 4. 长列表 sparse attention（topk ≤ 8320）

admitted TP2 cubin（`sparse_attn_kernel__kernel`，128 线程）对任意 topk 按 16 个 index 一块顺序做
online softmax，smem 固定 51,696 B，所以任意长度下它本身就是参考。官方 block=64 的版本在 GB10 上因
141 KB smem 无法运行，冻结参考改成了 block=16。

- **长度 ≤ 256**：沿用现有的 cluster twin（2 簇 × 8 CTA）。long-context Plan 从设备读取精确长度，16 块
  smem 方案覆盖所有长度，不补 -1。
- **长度 > 256**：三趟，每一步都是 cubin 的指令序列，只改调度：
  1. `long_scores`：每个 8-key tile 算 16 head 的 32 步 MMA 链（种子为 0 或 −inf），乘 softmax scale 写
     S[32][L]，并写 16-key chunk 的 max（fmaxf，与顺序无关）。全 −1 的 tile 直接取 −inf（等价性论证同短 twin）。
  2. `long_softmax`：每个（head, chunk）一个线程。m_t = max(−inf, CM[0..t])（与顺序无关）。
     scale = expf(m_{t−1} − m_t)，p = expf(S − m_t)，P = bf16(p)，16 值求和树与 cubin 相同。
  3. `long_pv`：16 个 CTA，每个负责 32 列，两个 head 组各一个 warp。
     - 按 chunk 顺序执行 O = mma(O·scale_t, P_t, V_t)。V 行除 0 ≤ idx < n 外置零；被 mask 的 chunk 也照字面相乘
       （P = 0、V = 0），不再需要"跳过整段"的论证。
     - 第三个 warp 按顺序算 l = fma(scale, l, sum)，最后加 sink 项 fma(2^k, e, l)，输出 bf16(O / l)。
- **调度**：`mirage_deepseek_v4_sparse_attention_tp2_dynamic` 一次发射短 twin 加三趟 kernel，由设备上的长度
  决定哪一方工作，另一方立即返回。graph 捕获一次即可覆盖所有位置。
- **验证**：`mirage_deepseek_v4_sparse_attention_long_test` 对照 admitted cubin，输出要求 0 字节差异。
  - 列表：官方 ratio4（128 窗口 + 512 行 scored）和 ratio128（128 窗口 + 最多 8192 个连续行）的 decode 列表、
    早期窗口 −1、随机 mask、整块 mask、重复、越界、单个有效值，长度 1…8320。
  - 数值：7 类值分布，与现有 `sparse_attention_test` 相同。

## 5. Graph 模式的动态计数

long-context 节点的所有位置相关 kernel 都从设备游标读取位置。graph 模式读 runtime cursor；serial 路径先把
host position 写进 workspace 游标，再走同一组 kernel。p16/p256 节点的列表 kernel 直接接受游标或 host 位置。因此：

- Indexer 打分、top-k、列表和 sparse attention 的工作量都与 count 成正比。grid 按容量固定，多余的 CTA
  立即返回，或用 grid-stride 循环；c ≤ 512 时多 CTA top-k 的两趟立即返回；
- 不再像旧 graph 路径那样每步对全部 capacity 行做 cuBLAS GEMM。
- 捕获时 host 算出的量（host 位置推出的 topk/count）会被固定在 graph 里，所以 long-context 节点在 graph 中
  不能用它们决定任何长度。计算路径只用设备长度；实验 trace 的 index 列表拷贝在 graph 中固定为整个 trace 前缀
  （compressed 层 640 项，window 层 128 项）。2026-09-29 的 p4096 layer 3 graph 门在位置 3 的 byte 4 失败，
  原因是这份拷贝按捕获时 p = 0 的 topk = 1 只拷了 1 项；decode 计算本身不受影响（生成时不拷 trace）。
- long-context Plan 必须是 serving WO-A/WO-B（本地 head 的 sparse attention）：只有它有设备长度的发射，
  其余 sparse 发射用 host topk。Plugin 在 validate 中检查。

## 6. 实测 kernel 时间与估算速度

GB10 Worker 单卡，其余 GPU 空闲，取 20 次的中位数。decode 时每个 ratio4 层做一次打分和一次列表：

| 位置（行数） | 打分 | 列表（多 CTA） | 列表（单 CTA） | graph 合计 |
| --- | ---: | ---: | ---: | ---: |
| 4,095（1,024） | 7.7 µs | 24.8 µs | 14.8 µs | 26.1 µs |
| 131,071（32,768） | 15.8 µs（8 MiB 在 L2 内） | 25.0 µs | 33.3 µs | 36.5 µs |
| 1,048,575（262,144） | 293 µs（64 MiB，≈ 229 GB/s） | 29.2 µs | 336 µs | 321 µs |

单 CTA 列表在 1M 时要 336 µs，所以超过 512 行的 Package 改走多 CTA 选择。

多 query 打分（prefill 入口），2048 个 query：

| 行数 | R-idx | M3 内置 scorer |
| ---: | ---: | ---: |
| 8K | 4.26 ms（64.5 TFLOPS） | 6.50 ms |
| 32K | 17.4 ms（63.2 TFLOPS） | 22.2 ms |

sparse attention（`sparse_attention_long_test --bench`，graph 中位数；与 admitted cubin 336 个用例 0 字节差异）：

| 形状 | admitted cubin | 动态路径 |
| --- | ---: | ---: |
| ratio4，topk 640（128K/1M） | 118.5 µs | 17.3 µs |
| ratio128，1M，topk 8320 | 1492 µs | 146.4 µs |
| ratio128，128K，topk 1152 | 211 µs | 25.4 µs |
| ratio128，32K，topk 384 | 74.1 µs | 13.4 µs |
| 短 twin，topk 192 | 38.5 µs | 7.95 µs |

估算：基线是 cand9 p256 的 29.9 tok/s（33.5 ms/token），只加随上下文增长、超出 p256 的部分。

| 部分 | 8K | 128K | 1M |
| --- | ---: | ---: | ---: |
| Indexer 打分 + 列表（21 层；128K 的打分按 DRAM 带宽算） | 0.6 ms | 1.3 ms | 6.7 ms |
| sparse ratio4（21 层，L = 640，减去 p256 的 L = 192） | 0.2 ms | 0.2 ms | 0.2 ms |
| sparse ratio128（20 层，L = 128 + p/128） | 0 | 0.35 ms | 2.8 ms |
| **估算** | **≈ 29.3 tok/s** | **≈ 28.3 tok/s** | **≈ 23 tok/s** |

1M 下主要成本是读 index key（6.2 ms），其次是 ratio128 的长列表（2.9 ms）。后续优化（数值不变）：

- index key 以 fp4 (e2m1) 加 e8m0 块 scale 存放。官方 index cache 本身就是 fp4 模拟值，所以无损；字节数约为原来的
  1/3.8，1M 下每 token 约省 4.5 ms。这会改变 `indexer_kv` 的 state 布局，prefill 的写入和 M8 的 session 都要跟着改，
  需要单独协调。
- FP4 块缩放 MMA（`kind::mxf4`，sm_121a）能让 prefill 打分快 2–4 倍。它只有在上面的精确条件成立时才与 R-idx
  逐位相同；要采用，需要按 tile 检查条件并回退到 k16 链，或者把合同改成"精确点积舍入一次"（R-idx v2，需重冻参考）。

## 7. 主会话需要做的

1. 两机构建（CMake 新增 `src/indexer_score.cu`、`mirage_deepseek_v4_indexer_score` 共享库），
   `ctest -R "long_context|sparse_attention|position_kernels|prefill"`，其余测试照旧。
2. 现有零容差门（改动后必须照旧通过）：
   - layer 0/2/3 sequence oracle（p16 Package，p ≤ 3）：窗口列表在 p < 127 与旧的一致；ratio4 在 p ≤ 3 时
     c ≤ 1，列表恒为 `[128]`，与分数无关；harness 不比较 Indexer 分数。所以这些门的位不会变。
   - full16 生成（p16，p 到 15，c ≤ 4）与 256 token 生成（p256，c ≤ 64，p ≥ 128 时窗口顺序改为官方）
     会改变 ratio4 列表里同分或近似同分的顺序，从而可能改变隐藏状态的位；门比较的是 token 序列。
     需要按原命令重跑。若 token 与官方参考不同，用 `MIRAGE_V4_LEGACY_INDEX_LISTS=1` 重跑确认归因，
     在重新冻结任何东西之前报告第一个不同的步。
3. R-idx 参考写到新目录（不覆盖旧 oracle）：`layer0_full_oracle.py <model> <new dir> --layer 2 --steps N
   --checkpoints ... --max-seq-len N --indexer-score-library <build>/libmirage_deepseek_v4_indexer_score.so`；
   M1 的 `reference.py --indexer-score-lib <同一个 .so>` 调用其中的 `mirage_v4_indexer_score`。
4. Package：按 build_pkgs 的开关加 `--positions 4096|131072|1048576`，目录名带 `-p<N>`。
5. 门：long-position layer 门（上面的 R-idx oracle + harness `--spmd-layer-oracle`）；long-context Package
   与 M1 的官方 TP2 参考（R-idx）做 4K token 生成对照；graph 对 serial。
   - 容差保持 HEAD 的 `compare_trace` 设置，不放宽（layer 输出、sparse KV、attention 输出、FFN residual 允许
     1 个 BF16 ulp；FFN post/comb 和 compressor/indexer 的 KV/score 尾允许 FP32 绝对误差 1.25e-7）。
   - M1 在真实输入的 M-v1 oracle 上发现 ratio128 层在 p0 的 compressor score 尾超差（2.38e-7），根因在
     gemvx twin 与 M1 torch 的 cuBLAS，和本模块无关。ratio128 的长位置门如果在这个角色上失败，单独报告。
   - 官方参考必须逐位置执行全部 N 步，所以建议单层 long-position oracle 取 4K–32K；128K 和 1M 由单元测试
     （列表到 1,048,575、打分到 262,144 行、sparse 到 8320 项）加结构论证覆盖。
