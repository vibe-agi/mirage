# GLM-5.3：非零 position 与 shared-indexer 的最小契约门

日期：2026-09-07。范围：当前 Norm/RoPE、Query/RoPE、SparseMLA Plugin、直接相关的 selector，以及固定上游源码和既有 Worker 参考说明。仅新增本记录；未修改实现、Plan、ABI、Package、旧 receipt 或 `layer0_runtime`，未执行 SSH/GPU、Build 或重新采集 65-token reference。下文“源码事实”“推导”“建议”不等于新的数值验收结果。

## 1. 结论

**非零位置不是统一删除 `position == 0` 限制。** Norm/RoPE 已允许 `<128`，但只接受 full-indexer 描述符；Query/RoPE 仍只允许 position 0；selector 和 SparseMLA 除了 position guard，还分别把上下文长度、有效 selected 长度写成常量 `1`。后两者必须先得到正确长度，才能处理真正历史缓存。当前 v1 已有 host position、设备 positions 输入、session-state 和 workspace，无须为 M1、128-capacity、线性两页路径新建 Runtime 或公共 ABI。[Norm admission](../../runtime/backends/glm_moe_dsa_resident/norm_rope/src/plugin.cpp#L164)、[Query admission](../../runtime/backends/glm_moe_dsa_resident/query_rope/src/plugin.cpp#L139)、[selector 长度](../../runtime/backends/glm_moe_dsa_resident/indexer_select/src/plugin.cpp#L224)、[Sparse 长度](../../runtime/backends/glm_moe_dsa_resident/sparse_mla/src/plugin.cpp#L199)

**shared 不是“复用上一 token 的 indexer”。** 官方 graph 的 layers 0/1/2 为 full，3/4/5 为 shared，6 再次 full；layer 3 消费的是**同一 token、layer 2** 的 selected positions，各层仍写自己的 MLA cache。Adapter 已表达这种依赖，但现有 Norm/Query Plugin 都拒绝 shared 的端口数量。这是独立于非零 position 的第二个门。[官方图 :69–139](../../reports/glm53-753b-fp8-native-graph.json#L69)、[Adapter 的 producer/reuse :734–765](../../src/mirage/adapters/glm_moe_dsa_plan.py#L734)

## 2. 本次固定的源码与证据身份

官方 Target 为 `zai-org/GLM-5.3` FP8、revision `187fb9fff6319062325ff825627ef6db084d9bc6`；config SHA `3ac72612095574542f7fff847ada8e59d9199dd8af44bdf625d7e02615572e69`，index SHA `e0fe7f28c1f853d4824e4d796374e3dacf1fe470988773952c79b063768134bf`。[原始身份](../../reports/glm53-753b-plan-review/sparse-mla-measurement.json#L1828)

本地源码根：vLLM `/tmp/mirage-aot-upstream.cjUmmh/vllm`；DeepGEMM `/tmp/mirage-aot-upstream.cjUmmh/deepgemm`；FlashInfer `/tmp/flashinfer-a0a6-src`。vLLM checkout HEAD 已核为 `487ecf187d3dfe74d2cf6119a92881dba403c219`；FlashInfer 本地副本不含 `.git`，以下按实际逐文件 SHA 与原 receipt 的 `a0a6b019b9b27d49d209f85d028a1ae5a9b347d7` 身份闭合，不声称从该目录独立读取了 git HEAD。DeepGEMM receipt revision 为 `8b1392b978f5a03c828dd1711090d7fb50958b8a`。[冻结 revisions](../../reports/glm53-753b-plan-review/sparse-mla-measurement.json#L1823)

| 本次实际读取文件 | SHA-256 |
|---|---|
| vLLM `vllm/models/deepseek_v32/common/kernels.py` | `9f600541c0895436526f02c0369dca6fc06b629cba75dfeb8e717760a11be7f0` |
| vLLM `vllm/models/deepseek_v32/attention.py` | `1f79c44a58e60bc15e00ba57790e1e4a1853df3cf03b39067e8b51e004bf9e52` |
| vLLM `vllm/v1/attention/backends/mla/sparse_utils.py` | `cd95caf494f1d2a946ac87abfb4951f738827fe7749aeefd6c0fd83d1cee072d` |
| DeepGEMM `csrc/apis/attention.hpp` | `027744386298b0a003544f46c6c6c7313ea4b58cec3cc27d0aa937d70a49b24c` |
| FlashInfer `flashinfer/mla/_sparse_mla_sm120.py` | `07c7c236349d7ef82c69fe098d61818abecdf19a4dccfa6757b0500bc6676624` |
| FlashInfer `csrc/sparse_mla_sm120_decode_dsv3_2.cu` | `a38740b891e23f3eb1c38d1fa9e3156d9a490a59adde7b57ebef726e5115d5ab` |
| FlashInfer `include/flashinfer/attention/sparse_mla_sm120/decode_dsv3_2_kernel.cuh` | `b7860563129fbbfcf1faaab0a12195e5be1d2ce6ba64054413d7a1b2bc999ad1` |
| Mirage `norm_rope/src/plugin.cpp` | `7ccbcd6e903c74182d1bca1df1b63834e4ec030b2b79a8f9d506f7a0895b738b` |
| Mirage `query_rope/src/plugin.cpp` | `365dc5e732020a2f9931a6f46a7589e6ded478c6a218f3956b6a853a45559eeb` |
| Mirage `sparse_mla/src/plugin.cpp` | `0fa0ed712db8373fec9a82086370c13cc12edd1f073bea237ef393ff13a583e9` |
| Mirage `indexer_select/src/plugin.cpp` | `b135a715e877e388b06c091aba1376f32e9084b6f9a50f38ef5755ddc25ceaaa` |
| Mirage `src/mirage/adapters/glm_moe_dsa_plan.py` | `5c034085196252f53ecb559c55ff1df61308de5dc88d38303b695484ec2be4f9` |
| `reports/glm53-753b-fp8-native-graph.json` | `9e44e039587301fcb4f07961b4eb39e586e09d486be4a066aa5b5c560c1c7404` |
| `reports/glm53-753b-plan-review/sparse-mla-measurement.json` | `68d82b4136345397d9ddb103cfcd076d9d8f4c6932e79a951067c2fd3b7ddb8f` |

这里 Mirage 四个 backend 的相对根均为 `runtime/backends/glm_moe_dsa_resident/`。源码后续改变时，本记录是上述字节的审查，不是新源码的资格证明。

现有两个 Triton AOT 入口是**嵌入已捕获 cubin**，不是在线重新编译：Norm/RoPE 的 position-0 capture 为 `5005d338a990b98e9777ea5e3c65b38cad52c9e5eb612b5b41a7ff2b38bd204f`、cubin `c0c8b7294ca5e4c2e1028f6a054cc0c1e434a607975e4ef1d1baf54105bef48a`；Query/RoPE 为 `87efa281d0673adae554b6c50851ea2cf5aaa70c682383278cb2abe7dda647a1`、cubin `674f22379bf1f4117331f5aa705faddcabe7f81c18db70f04d08e0f7dbc7ddb0`。这两个固定 full specialization 的来源应保留；shared 的新增证据不能替换它们的历史身份。[Norm CMake :25–54](../../runtime/backends/glm_moe_dsa_resident/norm_rope/CMakeLists.txt#L25)、[Query CMake :24–43](../../runtime/backends/glm_moe_dsa_resident/query_rope/CMakeLists.txt#L24)

不能把 pristine vLLM 当成实际安装的 attention backend：原 SM120 backend SHA 为 `dad776336da92d0a7f65cf1b6f1f53221a35e2c1236045057a8e963a36614808`，image installed 为 `d665ef2109b0183d48e3541ecd24e9fa8e1dc3e410983bc29b8d997af9d7cd01`；immutable binding `112390f952f2aad1832aa58ad633488812feeafa840cc745424b4ec398c68851` 记录 valid-topk-length/empty-row/no-dense-prefill 差异，但仍明确 `numerical_approval=false`。既有实际 Sparse capture 观察到 installed `forward_mqa` 和 `valid_lengths` 参数；本任务没有取回并重审该 image 的完整 diff，不能把本地 pristine 的 `seq_lens=None` 当成当前 reference 行为。[actual callable :10](../../reports/glm53-753b-plan-review/sparse-mla-measurement.json#L10)、[双身份 reconciliation :55](../../reports/glm53-753b-plan-review/sparse-mla-measurement.json#L55)、[actual valid_lengths :686](../../reports/glm53-753b-plan-review/sparse-mla-measurement.json#L686)

新捕获应继续同一 frozen Worker profile：`highest` FP32 matmul、TF32=false、BF16 reduced-precision=true、PDL-off、`index_kpool=None`、non-hybrid、block_size=64，并观察 actual native Norm dispatch。当前 profile 和 backend reconciliation 都保留完整 attention qualification pending，不因一次非零算子对照改为 full-layer-qualified。[已记录 profile :1837](../../reports/glm53-753b-plan-review/sparse-mla-measurement.json#L1837)、[Query 边界明确不批准整条 attention :115](../../runtime/experiments/glm_moe_dsa/query_rope_probe.py#L115)

## 3. Position、因果长度与两种 cache packing

以下是源码推导的 **M1、TP1、单 request、线性物理页 `[0,1]`、无 padding** 契约，不是实测数值结果。每次 query 数量仍为 `1`；当前 token 的因果上下文长度为 `p+1`。既有 reference metadata 正是逐步设置 `seq_lens=p+1`、`slot_mapping=[p]`，并重新生成 indexer schedule；不能让 length 跟 `num_tokens` 共用常量。[真实 metadata :288–376](../../runtime/experiments/glm_moe_dsa/layer_forward_probe.py#L288)

| position `p` | 因果长度 | page / page 内 slot | MLA 本行起点 bytes | index-K 起点 bytes | index-scale 起点 bytes |
|---:|---:|---|---:|---:|---:|
| 1 | 2 | 0 / 1 | 656 | 128 | 8196 |
| 63 | 64 | 0 / 63 | 41328 | 8064 | 8444 |
| 64 | 65 | 1 / 0 | 41984 | 8448 | 16640 |
| 127 | 128 | 1 / 63 | 83312 | 16512 | 16892 |

- MLA cache 为两页，每页 `64×656=41984` bytes，总 `83968`；每个 656-byte record 是 512-byte FP8 NoPE、16-byte FP32 scales、128-byte BF16 RoPE。线性场景地址为 `p×656`。[vLLM `common/kernels.py`:224–255](https://github.com/vllm-project/vllm/blob/487ecf187d3dfe74d2cf6119a92881dba403c219/vllm/models/deepseek_v32/common/kernels.py#L224)
- Index cache 的 U8 `[2,64,132]` 是**页的 opaque envelope**，不是 132-byte interleaved token rows：每页先放 `64×128=8192` key bytes，再放 `64×4=256` scale bytes。设 `b=p//64, s=p%64`，key 地址为 `b×8448+s×128`，scale 为 `b×8448+8192+s×4`。直接把它当 `p×132` 会在非零位置写错。[vLLM packing :63–86](https://github.com/vllm-project/vllm/blob/487ecf187d3dfe74d2cf6119a92881dba403c219/vllm/models/deepseek_v32/common/kernels.py#L63)、[当前 selector 对同一 packing 的 map :211–219](../../runtime/backends/glm_moe_dsa_resident/indexer_select/src/plugin.cpp#L211)
- Position 64 同时跨过两个 cache 的 page 边界；必须保持已完成 page 0 不变。Position 127 是最后一个合法 slot；position 128 必须在首次 device submission 前拒绝。RoPE 表是 BF16 `[128,64]`，上游按 `position×stride` 直接读取，没有另一个运行时 bounds mask。[RoPE load :34–45](https://github.com/vllm-project/vllm/blob/487ecf187d3dfe74d2cf6119a92881dba403c219/vllm/models/deepseek_v32/common/kernels.py#L34)、[当前 128 行 table admission](../../runtime/backends/glm_moe_dsa_resident/query_rope/src/plugin.cpp#L68)
- Host `launch.position` 与设备 INT64 positions 必须相同；Norm 又把同一个设备指针当 slot mapping，因此这里还要求 `physical slot == logical position`。现有 Plugin 只检查 host metadata/地址，不下载并检查 device scalar。仅改 host guard 不能证明 caller 写入了正确 scalar，也不能自动扩展到任意 page table。[已声明 caller precondition](../../runtime/backends/glm_moe_dsa_resident/norm_rope/include/mirage/backends/glm_moe_dsa_resident/norm_rope_plugin.hpp#L19)

## 4. 三个 Plugin 的实际差异，以及不可省略的 selector

### 4.1 Norm/RoPE：full 的非零数值门，与 shared 的缺失 specialization

源码事实：full Plugin 已 host-admit `p<128`，grid 为 `(3,1,1)`，只运行 index-K/MLA/Q 三组工作，故不运行原上游 pid=3 的 TopK clear。eps 固定 RMS `1e-5`、index LN `1e-6`，index LN→RoPE→FP8 cache 之间没有额外 BF16 临时量。现有 captured cubin 来自 `HAS_INDEXER=True`，不是所有分支的一份通用资格证明。[Plugin :211–230](../../runtime/backends/glm_moe_dsa_resident/norm_rope/src/plugin.cpp#L211)、[原 LN/RoPE 连续计算 :286–369](https://github.com/vllm-project/vllm/blob/487ecf187d3dfe74d2cf6119a92881dba403c219/vllm/models/deepseek_v32/common/kernels.py#L286)、[捕获 constants :43](../../runtime/experiments/glm_moe_dsa/norm_rope_probe.py#L43)

建议：full 非零先复用现有动态 position cubin，追加真实非零输入及“本次写入范围/旧状态不变”的门，不重写 math；需比对 normalized Q、完整 MLA row、index key 和 scale，不能只比最终 hidden。Guard/exact allocation、末行以及 reset 后 replay 都应覆盖。若实测 compiled identity 与 frozen cubin 不一致，应保存新 specialization 身份，不能改旧 receipt。

Shared 则不能照此放行：当前 validation 要求 `5 inputs / 1 output / 2 states / 5 Resident`，而 Adapter shared 是 `4 / 1 / 1 / 3`。原 `HAS_INDEXER=False` 时 pid=0、pid=3 不碰 indexer/TopK，但仍执行 Q/KV Norm、RoPE 和本层 MLA cache 写入；full cubin 的 pid=0 不会因为删了端口而消失。最小路线是捕获真实 shared 上游调用的 `HAS_INDEXER=False` specialization，扩现有私有 Plugin 的确切 shared admission，不添加 dummy indexer-cache state、假 Resident 或公共 ABI 字段。[两套端口](../../src/mirage/adapters/glm_moe_dsa_plan.py#L623)、[当前仅 full validation](../../runtime/backends/glm_moe_dsa_resident/norm_rope/src/plugin.cpp#L66)、[原 shared 分支 :160](https://github.com/vllm-project/vllm/blob/487ecf187d3dfe74d2cf6119a92881dba403c219/vllm/models/deepseek_v32/common/kernels.py#L160)、[pid=0 shared return :278](https://github.com/vllm-project/vllm/blob/487ecf187d3dfe74d2cf6119a92881dba403c219/vllm/models/deepseek_v32/common/kernels.py#L278)

### 4.2 Query/RoPE：动态 RoPE 之外仍需完整 BF16 concat 与真实 shared 分支

源码事实：当前 `5 inputs / 3 outputs`、position 0 的 Plugin，输入包含原 Q、latent Q、position、index Q 和 weights；输出为完整 BF16 query `[1,64,576]`、FP8 index Q 和 FP32 adjusted weights。它先复制 latent 512 维到 query prefix，再让原 fused cubin 写 64 维 suffix。原 `QUANTIZE_MQA=False` 的 `fused_q` 单独只输出 BF16 q_pe，完整 576 维由 backend cat 组成。因此非零验收仍须比对 **73728-byte 完整 query**，不能只比 8192-byte q_pe。[Plugin :167–210](../../runtime/backends/glm_moe_dsa_resident/query_rope/src/plugin.cpp#L167)、[原 tuple 入 backend :509–517](https://github.com/vllm-project/vllm/blob/487ecf187d3dfe74d2cf6119a92881dba403c219/vllm/models/deepseek_v32/attention.py#L509)、[已冻结实际 cat/geometry 边界](../../runtime/experiments/glm_moe_dsa/query_rope_probe.py#L75)

建议：在保持 table、strides、interleaving、FP32 adjusted-weight 规则及 BF16 query 模式不变的前提下，先测现有 cubin 的 p1/63/64，再放宽明确 `<128` 的 host admission；完整 index-Q FP8 4096 bytes 与 adjusted weights 128 bytes 也要比较。Position 0 的恒等角度不能替代对非零旋转、位置寻址和两张 table 一致性的检查。不得把 RoPE/量化拆开插入额外 BF16 rounding。[原非零 Q/Index-Q 路径 :635–762](https://github.com/vllm-project/vllm/blob/487ecf187d3dfe74d2cf6119a92881dba403c219/vllm/models/deepseek_v32/common/kernels.py#L635)

Shared 的 Plan 是 `3 inputs / 1 output`，不是当前 full admission。原 shared wrapper 的 dummy index outputs 不被写入，不是 Oracle。优先捕获 `HAS_INDEXER=False` 的真实 q_pe 与实际 backend cat；若想复用 full cubin，只调度 query pid=0（例如 grid.x=1）是待证明的窄候选，需要独立的实际 cubin 参数/不访问 indexer 指针证据及 shared 数值、memcheck 门，**不是当前 grid.x=3 配 NULL 即可**。无需因此更换 Kernel ID 或新建 Plugin 框架。[Adapter shared 端口](../../src/mirage/adapters/glm_moe_dsa_plan.py#L708)、[原 pid=2 BF16 return :604](https://github.com/vllm-project/vllm/blob/487ecf187d3dfe74d2cf6119a92881dba403c219/vllm/models/deepseek_v32/common/kernels.py#L604)、[原 shared pid=1 return :697](https://github.com/vllm-project/vllm/blob/487ecf187d3dfe74d2cf6119a92881dba403c219/vllm/models/deepseek_v32/common/kernels.py#L697)、[原 shared dummy :802](https://github.com/vllm-project/vllm/blob/487ecf187d3dfe74d2cf6119a92881dba403c219/vllm/models/deepseek_v32/common/kernels.py#L802)

### 4.3 Selector → SparseMLA：实际因果长度、逻辑/物理地址与归约

Selector 当前依然 `position==0` 且 `length=1`；非零必须写 `p+1`，再执行原 metadata→logits→TopK。`batch=next_n=atoms=1`、`block_stride=2`、identity page table `[0,1]`、capacity 128 和 logits stride 256 是本 bounded M1 几何，不应误改为 `p+1` 个 query；变化的是 context length 和由它生成的 schedule。DeepGEMM 的实际入口正是从 INT32 `[batch,next_n]` context lengths 调原 SM120 metadata kernel。[当前完整提交链 :224–246](../../runtime/backends/glm_moe_dsa_resident/indexer_select/src/plugin.cpp#L224)、[原 metadata :222–268](https://github.com/deepseek-ai/DeepGEMM/blob/8b1392b978f5a03c828dd1711090d7fb50958b8a/csrc/apis/attention.hpp#L222)

Sparse 当前把 `tokens=1` 的地址交给 length 写入 kernel，因此仅删 guard 仍只注意一个 selected entry。正确的窄契约是：本次 `num_tokens=1`，另一个标量是**有效 selected count**；对于当前 `p<128<2048`、全因果且无无效映射路径，该 count 为 `p+1`。保留完整 2048 个 ID/tail `-1` 的 producer 证据；不能让错误 selector 输出、旧 token buffer 或非法 future ID 被 host p 自动“修好”。[当前两种长度混用 :199–206](../../runtime/backends/glm_moe_dsa_resident/sparse_mla/src/plugin.cpp#L199)、[原 length store](../../runtime/backends/glm_moe_dsa_resident/sparse_mla/cuda/metadata_m1.cu#L3)

FlashInfer decode 读取 `topk_length` 决定 candidate window 数量，然后直接按 selected **物理** slot 计算 `page×41984 + local×656`；没有 host position 参数替它施加因果 mask。vLLM remap 则先把 logical token 经 page table 转成 physical slot，拒绝负数/越界 block，并可 compact+计数；它也不判断 `token > current_position`。所以当前省略 remap 只在单 request、identity table、有效 prefix 已连续的窄契约下成立，不能泛化到乱序 physical pages、padding、DCP 或 prefill。[decode length :155–175](https://github.com/flashinfer-ai/flashinfer/blob/a0a6b019b9b27d49d209f85d028a1ae5a9b347d7/include/flashinfer/attention/sparse_mla_sm120/decode_dsv3_2_kernel.cuh#L155)、[physical gather :237–247](https://github.com/flashinfer-ai/flashinfer/blob/a0a6b019b9b27d49d209f85d028a1ae5a9b347d7/include/flashinfer/attention/sparse_mla_sm120/decode_dsv3_2_kernel.cuh#L237)、[vLLM remap/compact :63–129](https://github.com/vllm-project/vllm/blob/487ecf187d3dfe74d2cf6119a92881dba403c219/vllm/v1/attention/backends/mla/sparse_utils.py#L63)

源码推导：本次 `TOPK=2048` 仍分配/launch 32 split planes；M1、64 heads、48 SM 下原 heuristic 仍取 `chunks_per_block=3`，它由 max TopK/heads/SM 决定，不由 p 决定。p63→64 从一个 64-candidate window 增至两个，仍在 split 0 内；不用把 scratch 或 split count 改成当前长度。Inactive split 只写 LSE sentinel，**不定义 mid_out**，不能对未写 plane 作全字节数值断言；应比较所有定义的结果/活动 spans，另外验证 guards、有效历史及真实 merge。[原 split 分配 :357–374](https://github.com/flashinfer-ai/flashinfer/blob/a0a6b019b9b27d49d209f85d028a1ae5a9b347d7/flashinfer/mla/_sparse_mla_sm120.py#L357)、[原 heuristic/full grid :73–122](https://github.com/flashinfer-ai/flashinfer/blob/a0a6b019b9b27d49d209f85d028a1ae5a9b347d7/csrc/sparse_mla_sm120_decode_dsv3_2.cu#L73)、[inactive early return :168](https://github.com/flashinfer-ai/flashinfer/blob/a0a6b019b9b27d49d209f85d028a1ae5a9b347d7/include/flashinfer/attention/sparse_mla_sm120/decode_dsv3_2_kernel.cuh#L168)

当前 Sparse generator 使用原 FlashInfer attention/merge template 和单独的 metadata length-store kernel，没有必要为非零位置重写 attention 数学。保持来源/hash/编译旗标和新 binary 身份闭合；若只改 host length，不能把新运行收录进旧 position-0 receipt。[模板入口](../../runtime/backends/glm_moe_dsa_resident/sparse_mla/cuda/attention_m1.cu#L6)、[原生构建与来源门](../../runtime/backends/glm_moe_dsa_resident/sparse_mla/CMakeLists.txt#L33)

## 5. 最小依赖顺序与验收边界

1. **先固定输入/状态协议。** 同一 Session 逐 token 递增，设备 positions 与 host position 同步；每 token layer-0 residual 从新的 embedding 初始化，KV 不重置。以已有 selected receipt `52c23f08dc5d8b8cd3abb5f62e305eb709a33297c6080b694ed65e4074c38b64` 和 raw `67188427dea5ab4839d0ebc05573b43b545eddec4b5959605e344ca9349ce856` 为身份锚，不重跑/重标旧参考。该参考提供 prefix 0..6、tokens 42..106、**positions 0..64** 的 input/output/residual/cache/TopK 与 reset；它不直接提供所有 fused 中间量。[现有原始证据说明](../../reports/glm53-753b-plan-review/README.md#L865)、[每 token residual 初值 :103–116](../../runtime/experiments/glm_moe_dsa/sequence_reference.py#L103)、[实际快照集 :410–447](../../runtime/experiments/glm_moe_dsa/sequence_reference.py#L410)
2. **Full Norm/Query 非零算子门先闭合。** 按 p1→63→64 检查旋转和 cache 页边界。若独立调用需要旧 reference 未捕获的 Q/KV/Index 中间输入，应明确取得实际 native 调用的 bounded 新 capture；不得从不存在的快照补写 artifact，也不把“注入认证历史 state 的算子 fixture”叫做真实连续 whole-layer 执行。p127 可先作为明确 isolated、认证输入的原上游算子寻址 fixture；真实 position-127 整层验收则仍需真实 0..126 连续历史，不能把 p64 状态改标签跳到 p127。
3. **Selector length → Sparse valid count 一起关闭。** 用真实 cached history 和当前 index query/weights，比较全部 selected IDs、tail 与有效 logits，再比较 Sparse defined outputs。p1 必须产生 2 个历史候选，p63/64 分别 64/65，不能仅测 reset-repeat 一致；负例至少覆盖错误 length、future/越界 selected slot、page 映射不在既定线性契约内。Host metadata 的非法值应在首提交前拒绝；device ID 内容的负例属于 producer/consumer 集成验收，不能声称当前 Plugin 会 CPU 下载筛查。
4. **再接 shared，与 full→shared→full 同 token 验收。** 先以真实 layer 2 producer 驱动 layer 3 的 shared Norm/Query/Sparse，保留 producer ID 顺序，确认不清空/改写 TopK，也不创建/写 shared indexer-cache；每层自己的 MLA cache 正常新增一行。然后覆盖 3→4→5 复用、6 重算。上游是否有 indexer决定 shared 分支；dummy indexer 输出不比较、不发布为数学证据。[真实上游 has_indexer :369–418](https://github.com/vllm-project/vllm/blob/487ecf187d3dfe74d2cf6119a92881dba403c219/vllm/models/deepseek_v32/attention.py#L369)、[原 shared 不调用 selector :469](https://github.com/vllm-project/vllm/blob/487ecf187d3dfe74d2cf6119a92881dba403c219/vllm/models/deepseek_v32/attention.py#L469)、[现有 shared 顺序检查](../../runtime/experiments/glm_moe_dsa/sequence_reference.py#L161)
5. **最后才提升连续与恢复声明。** 对既有 0..64 fixture 比较真实 Package→ModelRuntime 的每 token layer 输出、residual、TopK、cache；63→64 检查完整旧页不变。Reset 清零同一 KV allocation，再从位置 0 重放；中途失败须完成原有 quiescence 后再回收/重置，不能在部分提交后的 dirty cache 上继续发下一个 token。位置 127 和 cancellation/failure 状态门独立列出，不能由 4 次 position-0 整 Plan 或 host admission 测试替代。[既有 reset/旧页检查 :372–402](../../runtime/experiments/glm_moe_dsa/sequence_reference.py#L372)、[历史页不变 :482–497](../../runtime/experiments/glm_moe_dsa/sequence_reference.py#L482)、[Plugin 失败后须 drain 的原契约](../../runtime/backends/glm_moe_dsa_resident/norm_rope/include/mirage/backends/glm_moe_dsa_resident/norm_rope_plugin.hpp#L9)

这一路径中的 p≤127 全部满足 `N≤128<K=2048`。即使全通过，也不证明真正 N>2048 的丢弃/排序分支；2047/2048/2049 仍应是单独、bounded selector 状态门，不要求把近期整模型窗口扩大到 1M。[现有 reference 明确分界](../../runtime/experiments/glm_moe_dsa/sequence_reference.py#L141)

## 6. 是否需要另一个 bounded Package

- **单纯 layer 0 的 p0→p127：通常不需要再 build 25 个 Resident views。** 条件是使用的 Package 已绑定当前准确 Plan（包括已补齐的 workspace），capacity=128、两页 cache、现有 table/ports/offsets 都不变；本次长度仍能放在 selector 4608-byte 与 Sparse 2105856-byte 原 workspace 内，Norm/Query 仍是零 workspace。要更新的是 Plugin/binary/注册来源与新验收 receipt，不能把 binary 变更追写到旧证据。[当前 selector/Sparse Plan workspace](../../src/mirage/adapters/glm_moe_dsa_plan.py#L743)、[现有 Query 零 workspace](../../runtime/backends/glm_moe_dsa_resident/query_rope/src/plugin.cpp#L54)
- **上述条件不追认旧 `53ac… / Plan 427886…`。** 本轮新发布 root 已是 `7a46f36fa0e301e01cdd040be5172e744e469474040abc5c0e5f8422419fb2c5`，Plan 为 `16105dc933667b84cc36a1ff348f2f99f79f0a4e6187db4f9c1ddcc159aac6e6`，capacity=128；它补齐 Dense/selector/head workspace，25 views 与 pack 字节仍等于旧物料。本记录的“不必重建”仅指非零位置本身不再引入第二次物料变更，不授权修改旧 root、Resident index 的 Plan hash、Binding 或 receipt。[新 root/Plan](../../reports/glm53-753b-plan-review/prefix0-layer0-workspaces-package.json#L157)、[实际 capacity](../../reports/glm53-753b-plan-review/prefix0-layer0-workspaces-package.json#L78)、[三个 workspace-only 变更及旧 root](../../reports/glm53-753b-plan-review/prefix0-layer0-workspaces-package.json#L96)
- **真正执行 layer 3 / layer 6 需要对应连续 prefix Package。** 当前 prefix-0 root 只有 layer 0 的物料，不能通过给 Plugin 一个 `layer_id` 补出 layer 1/2/3。复用既有 prefix derivation/Resident Build 与真实 loader：先 prefix 0..3，再到 0..6；保留实际 full producer 与各层 cache/Resident/expert 绑定，另行满足 routed activation 的既定门。无需为 shared 修改原 config、伪造 inspection 或扩 generic ABI。[每层独立 cache/Resident](../../src/mirage/adapters/glm_moe_dsa_plan.py#L543)、[真实 shared producer 检查](../../src/mirage/adapters/glm_moe_dsa_plan.py#L752)
- 若实现最终需要新增状态/端口、增大 workspace、改 cache packing/capacity 或 Resident table，则必须重新编译真实 Plan、发布新 bounded root 及本地 Binding/Activation；不能只改旧 JSON 的数字。这里没有证明需要上述布局变化，也不提出全量 Build。

保留的架构是现有 v1 ModelRuntime/ResidentKernelPlugin、模型专属 Adapter、每 Session 明确 state/workspace 和既有失败退休契约。当前审查不证明 full attention patch 已批准、78 层/16-token 生成、任意分页/多 request/dense prefill/DCP、1M context、双机或 96 GiB UMA 预算；它只指出通向真实 layers 0/3/6 连续状态门的最短下一步。
