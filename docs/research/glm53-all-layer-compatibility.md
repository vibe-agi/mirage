# GLM-5.3 FP8：78 层静态兼容预检

日期：2026-09-06。只读本机 pinned 源码、现有 graph/inventory/receipts；未下载、SSH、运行 GPU、生成新 Plan 或执行全量 Build。本文仅新增研究记录，不修改任何实现或既有证据。

Main 接收审查补记：下面保留本次静态研究的证据边界。随后单独发布的
[全层结构 Plan](../../reports/glm53-753b-attention-workspaces-model-plan-contracts.json)
为 FP8 `88287612…`，仍有 1,150 nodes / 1,507 views、明确不可执行。
[新 bounded Package](../../reports/glm53-753b-plan-review/prefix0-attention-workspaces-admission.json)
`53ac677c…/42788688…` 已承载 Sparse/O workspace，并通过新的
[21-view Oracle](../../reports/glm53-753b-plan-review/prefix0-attention-workspaces-resident-oracle.json)
及 O-proj 集成库数值门；旧 Package/receipt 未修改。
[原生 Indexer schedule/logits](../../reports/glm53-753b-plan-review/indexer-logits-native-review.json)
也已通过两种物理布局的 6 组数值/内存检查，但尚不是 TopK/selector Plugin。
这些新增证据不消除下表的 D/T/H、shared-indexer 或非零 position 缺口。

## 结论与证据边界

后续进度补记：Dense FFN Plugin 已通过实际集成库的三种原生数值/内存门，
Adapter 新预算为 92,928 B；原生 head 也已两次捕获一致，selector/head Plugin
正在接入。下表 D/T/H 的“缺实现”状态是本次静态审查当时的记录，应以
[当前执行计划](../plans/glm53-753b-native-execution-workplan.md)为最新进度。
78 层拓扑、跨层所有权、shared-indexer 和非零 position 的缺口仍然有效；
组件通过不代表对应的全部层或完整 ModelRuntime 已通过。

**当前完整 78 层尚不能通过 Plugin 兼容预检。** 主要缺口是 3 个 dense FFN node、21 个 sparse-indexer Top-K node、最终 LM head 没有对应 native Plugin；57 个 shared-indexer 层的 Norm/RoPE 和 Query/RoPE 绑定被现有 full-indexer-only `validate` 明确拒绝；Query/RoPE 与 SparseMLA 的现有 launch 还限 position=0。已有相同 Kernel ID、代表层或原生库运行结果都不能覆盖这些缺口。[Adapter][plan]、[Norm/RoPE validate][nr]、[Query/RoPE validate][qr]、[SparseMLA launch][sp-launch]

结构完整而实现不完整不是矛盾：generic ModelRuntime 按每个 node 查找 opaque Kernel ID，并执行 Plugin `validate`；缺回调或不匹配直接报 `unsupported_plugin`。因此全图应在激活预检失败，不是先运行到 layer3 再临时补参数。[Runtime node admission][runtime-admit]

此次静态交叉核对将 native graph 的全部 78 行与旧完整原生 reference 的实际 `is_moe`/`execution.attention.has_indexer` 逐行比较，**拓扑一致**：

- layer **0/1/2：dense/full**，其中 layer0 另有 residual 初始化语义。
- layer **6,10,14,18,22,26,30,34,38,42,46,50,54,58,62,66,70,74：MoE/full**，18 层。
- 其余 **57 层：MoE/shared-indexer**。没有 dense/shared 第四族。
- layer78 是被排除的 MTP 辅助层，不属于 base 0..77 或最终 head 的替代输入。[native graph][graph]、[原生完整 reference][old-ref]、[native layer constructor][v-decoder]、[MTP 排除][v-load]

“拓扑一致”不包括数学轨迹一致。旧完整 reference 未绑定当前 frozen Worker profile；现行 profile 已改变实际 layer0 hidden/residual，以及 layer3 ordered route 中 140/160 的顺序。旧 FFN Bridge 仍只证明旧 frozen input，不能把它接到新的 Layer2 输出后当作完整 layer3 通过。[Worker qualification][worker]、[差异及旧 Bridge 范围][review-profile]

### 固定身份

| 项 | 本次读取身份 |
|---|---|
| Target | `zai-org/GLM-5.3@187fb9fff6319062325ff825627ef6db084d9bc6` |
| 原 config / safetensors index SHA | `3ac72612095574542f7fff847ada8e59d9199dd8af44bdf625d7e02615572e69` / `e0fe7f28c1f853d4824e4d796374e3dacf1fe470988773952c79b063768134bf` |
| vLLM | `487ecf187d3dfe74d2cf6119a92881dba403c219`；本地 `/tmp/mirage-aot-upstream.cjUmmh/vllm` |
| DeepGEMM | `8b1392b978f5a03c828dd1711090d7fb50958b8a`；同目录 `deepgemm` |
| Native graph SHA | `9e44e039587301fcb4f07961b4eb39e586e09d486be4a066aa5b5c560c1c7404` |
| 当前 Adapter Plan 源 SHA | `75be8bddc9285be191b904ffb4da77c00ec5c6f2bea4386a7821196335e47b4c` |
| Resident recipe / semantics 源 SHA | `48ea7ab83e088b2243b1480711493c3dad12ab9ab5337785f0d75485649cfbc1` / `9bc2d40e2c13d56ef98dcbf506d9473763e3e87ee1ddab20fffb5e96ab021235` |
| 选定 Worker reference | receipt `52c23f08dc5d8b8cd3abb5f62e305eb709a33297c6080b694ed65e4074c38b64`；profile helper `37bd4308080e3c6c270b6280f83ea4cf1bb8fbf7f328b1f25b09bb01afd7f245` |

Worker 固定 image `sha256:6d19a1f1449fbd5a7a4fa525136311b9b3f5ce4c1e4e717d6823e625e1dcbdfa`、Torch `2.13.0+cu130`、GB10 SM12.1/48 SM、CUDA/NVCC13.0.88、TP1/PP1/eager、BF16、`highest` FP32 matmul、TF32=false、BF16 reduced-precision reduction=true、batch-invariant=false、native norm provider `vllm_c`、DeepGEMM PDL=false。这不是“所有上游 CUDA launch 都 PDL=false”，也不允许切换 precision/provider 简化后续层。[Worker receipt][worker]、[profile 源][profile]

本文没有重新读取/下载 HF 原 config 的 29,464 B 内容：采用其既有固定 SHA、完整 inventory、native graph 与 78 个实际 native layer 构造结果交叉核对。特别不能猜 `index_topk_freq` 的默认值：Mirage recipe 读 `indexer_types/mlp_layer_types`，vLLM 则读 `index_topk_pattern` 或 freq/offset，并按 `first_k_dense_replace/moe_layer_freq` 选 MLP；本 Target 的两个拓扑表达已由上述实际 78 行收据对齐。[config admission][resident-config]、[native indexer selection][v-index-select]、[native MLP selection][v-decoder]

## 1. 静态闭包与量化来源

现有官方 inventory 闭包是 **1,096 recipes / 1,507 FP8 Resident views / 1,150 Plan nodes / 75 routed domains**，不是全量物料已构建。现存 `current-model-plan-contracts` 的状态也明确是 `contract-validated-not-executable`；其序列化 hash 是历史 Plan 收据，不能当作已经补 SparseMLA/O workspace 的新 Package hash。[现有完整 Plan contract][plan-receipt]、[实际 inventory/recipe 闭包记录][recipe-count]、[recipe source closure][recipes]

计数可由下面逐层 Resident 集合直接复核：

- views：`4 + 3×21 + 18×23 + 57×18 = 1507`。
- recipes：`4 + 3×15 + 18×17 + 57×13 = 1096`。411 个 FP8 projection recipe 各产 W/SF 两个 view；其余单 view。W_UK_T 与 W_UV 是各自 recipe，不错误合并成一个。
- nodes：`4 global + 3×14 dense/full + 18×17 MoE/full + 57×14 MoE/shared = 1150`。不同 workspace 数值不改变这些计数。[Adapter loop][plan-loop]、[recipe grouping][recipes]

全层公共尺寸是 H6144、64 attention heads、Q-LoRA2048、KV-LoRA512、Q no-PE192/PE64、V256、indexer32×128、Top-K2048；dense intermediate12288，MoE intermediate2048、256 Experts/Top8/1 shared Expert。native semantic admission 固定 RMS epsilon1e-5、indexer LayerNorm epsilon1e-6、FP32 indexer-norm 中间值、RoPE theta8,000,000/rotary64、两处 interleaved、BF16 RoPE table。[native graph][graph]、[semantic guard][semantics]

| 来源类别 | Offline/native 变换与最终 operand | 全层使用范围 |
|---|---|---|
| 普通 FP8 projections | checkpoint E4M3 W + FP32 block128×128 scales；native DeepGEMM finalizer requant 到 UE8M0-compatible W，SF 为 I32 packed、MN-major `[N,K/512]`、strides `[1,N]` | QKV-A、q_b、o 全78；indexer q_b 21；dense 两段×3；shared 两段×75 |
| Indexer KW | FP8 `wk[128,6144]` + FP32 block scales先 dequant 到 BF16，再与原 BF16 `weights_proj[32,6144]` 合并为 BF16 `[160,6144]`；native MergedColumn linear 明确 `quant_config=None` | 21 full 层，不存在于57 shared-indexer 层 |
| MLA factors | FP8 `kv_b_proj[28672,512]` + FP32 scales → native BF16 dequant/split/transpose；Package分别存连续 W_UK_T/W_UV | 每层不同内容，全部78层各一对；不是在线再次 requant |
| Indexer norm | 原 BF16 gamma/bias →精确 FP32扩展 `[128]` | 21 full 层，不能在 KW 后先窄化 BF16 norm结果 |
| Norm/Router/global | BF16 norm gamma、BF16 Router W、F32 correction bias、BF16 embedding和untied head；RoPE为独立认证的 source-free BF16 table recipe | 78个公共norm集合、75个Router集合、4个global view |

这些类别来自真实 inventory dtype 计数和 recipe 的逐来源 dtype/shape 检查；顶层 checkpoint 标记 FP8 **不表示所有 kernel operand 都 FP8**。旧图谱的 BF16 KV容量估计及 Transformer式 Router FP32概述不是此处 selected native layout/provider。[inventory][inspection]、[FP8 recipe/config checks][resident-config]、[KW/MLA/cast recipes][recipes]、[native KW constructor][v-indexer]、[现有 native 数学决策][decision]

Dense/shared 使用 `SiluAndMul` 的两处 BF16舍入（SiLU后、乘up后），再 native packed quant；routed Expert 的 fused activation/quant 数学不同。Router在本 pinned GB10路径先产生 BF16 GEMM结果再转FP32，不允许直接 BF16×BF16→FP32 代替；head在本 profile 则保持 BF16 logits。相同 H 或同一 FP8 label 不能把这几条链合成一个 provider。[MLP source][v-mlp]、[activation source][v-activation]、[Router dispatch][v-router]、[head dispatch][v-head]、[既有 final-projections 研究][final-projections]

## 2. 矩阵采用的精确集合

下述缩写仅为本文避免重复长字符串；**不是新 Kernel ID、Plan 类型或 Runtime 分支**。`L` 始终展开为该行十进制 layer ID。

### Kernel 集合及顺序

所有后缀均完整展开为 `glm_moe_dsa.<suffix>.v1`：

| 集合 | 有序 opaque Kernel ID 后缀 |
|---|---|
| 公共 C(L) | `I(L)` → `fp8_qkv_a` → `fused_norm_rope_cache` → `fp8_q_b` → `q_latent_bmm` → `fused_query_rope_quant` → `sparse_mla_attention` → `value_latent_bmm` → `fp8_attention_output` → `post_attention_residual_rmsnorm` |
| I(0) | `initialize_residual_rmsnorm` |
| I(1..77) | `input_residual_rmsnorm` |
| Full插入 F(L) | QKV-A之后插 `full_indexer_kw`；q-latent之后插 `fp8_indexer_q_b`；query-rope之后插 `sparse_indexer_topk` |
| Dense末尾 D(L) | `fp8_dense_swiglu` |
| MoE末尾 M(L) | `router_gate_fp32` → `router_sigmoid_noaux_topk` → `fp8_routed_expert` → `fp8_shared_expert` |

因此 `KDF0(0)/KDF(L)=C+F+D`（14 nodes），`KMF(L)=C+F+M`（17 nodes），`KMS(L)=C+M`（14 nodes）。Shared 层只删去 F 的三个节点，仍执行两个 **无 indexer** fused helper 与自己的 sparse attention。[Adapter 的实际顺序][plan-loop]、[native forward][v-attention]

### Resident 集合

`VC(L)` 为下表12个 local view。矩阵中 VDF=VC+VI+VD（21个），VMF=VC+VI+VM（23个），VMS=VC+VM（18个）；每行另引用唯一全局 `R=resident.rope.cos_sin_cache`，不是重复创建表。

| 集合 | 完整 view ID 模板（前缀均 `resident.layer.L.`） | 物理 dtype / shape |
|---|---|---|
| VC | `input_norm.gamma`、`post_attention_norm.gamma` | 各 BF16[6144] |
| VC | `qkv_a.weight` / `qkv_a.inverse_scale` | FP8[2624,6144] / I32[2624,12] |
| VC | `q_a_norm.gamma`、`kv_a_norm.gamma` | BF16[2048] / BF16[512] |
| VC | `q_b.weight` / `q_b.inverse_scale` | FP8[16384,2048] / I32[16384,4] |
| VC | `w_uk_t`、`w_uv` | 连续 BF16[64,192,512] / BF16[64,512,256] |
| VC | `attention_output.weight` / `attention_output.inverse_scale` | FP8[6144,16384] / I32[6144,32] |
| VI（仅full） | `indexer.wk_weights` | 连续 BF16[160,6144] |
| VI | `indexer.k_norm.weight`、`indexer.k_norm.bias` | 各 FP32[128] |
| VI | `indexer.q_b.weight` / `indexer.q_b.inverse_scale` | FP8[4096,2048] / I32[4096,4] |
| VD（仅dense） | `dense.gate_up.weight` / `.inverse_scale` | FP8[24576,6144] / I32[24576,12] |
| VD | `dense.down.weight` / `.inverse_scale` | FP8[6144,12288] / I32[6144,24] |
| VM（仅MoE） | `router.weight`、`router.correction_bias` | BF16[256,6144] / FP32[256] |
| VM | `shared.gate_up.weight` / `.inverse_scale` | FP8[4096,6144] / I32[4096,12] |
| VM | `shared.down.weight` / `.inverse_scale` | FP8[6144,2048] / I32[6144,4] |

FP8 W 为 K-contiguous row-major；表内所有 I32 SF 用上述 `[1,N]` strides，不能 `.contiguous()` 后仍称同一个 physical operand。Layer0的完整 native physical-byte comparison只证明该层；1096/1507的闭包不证明剩余所有 finalized bytes 已构建并比较。[Adapter views][plan]、[recipe transform][recipes]、[layer0 operand oracle][operand-oracle]

4个global view是 BF16 `resident.embedding.weight[154880,6144]`、`resident.rope.cos_sin_cache[128,64]`、`resident.final_norm.gamma[6144]`、`resident.lm_head.weight[154880,6144]`。相同 embedding/head shape 不表示权重相同或可以绑同一 view。[Adapter globals][plan-globals]

MoE另外需要 `layer.L.routed` domain 的0..255 Expert IDs、Top8，以及真正的 `(L,expert_id)` generation-bearing bindings；它们不计入上述 Resident views。最终 native Expert Block 是38,043,648 B、4096B alignment，不是原 source block 的37,757,952 B。当前 routed validator 不固定 layer3，但要求每个 binding 的 layer_id 与 domain一致。[routed physical contract][routed-header]、[routed binding validator][routed]

### Cache与 selected positions

- `CF(L)`：`state.layer.L.mla_cache` U8[2,64,656]、strides[41984,656,1]，83,968 B；另有 `state.layer.L.indexer_cache` U8[2,64,132]、strides[8448,132,1]，16,896 B。
- `CS(L)`：只有本层83,968 B MLA cache；没有本层 indexer cache。**不与 full层共享 MLA KV内容。**
- 矩阵 source列 (S) 指 `activation.layer.S.selected_positions` I32[1,2048]、8192 B，属于 activation scratch，不是 Resident或历史KV。它被该行 `sparse_attention` 消费。
- 上述固定shape对应max_positions=128。Adapter一般公式是 `B=ceil(max_positions/64)`，MLA[B,64,656] / full-indexer[B,64,132]；native indexer tile 内是 key plane + scale plane，不按每token AoS132解释。128容量下所有cache+residual为6,916,608 B，只是这些显式 Session-state的账本。[cache construction][plan-cache]、[native cache receipt][nr-receipt]、[Plan contract][plan-receipt]

## 3. Plugin 接受范围、数值证据与 workspace 必须分列

所有“接受”仅表示按当前 source 条件匹配 descriptor；仍需正确偏移/对齐/范围、owned CUDA context和 caller stream。opaque operation/view/buffer ID不固定为layer0，但 Kernel ID和物理条件严格；这不是内容/数值承诺。

| Kernel ID 后缀 | 当前 Plugin validate / launch | node workspace（B） | 已有原生证据及未覆盖范围 |
|---|---|---:|---|
| embedding / greedy_argmax | token_io接受I64[1]、BF16连续单row及weight/输出维度关系；无mutable | 0 | native token-I/O gate；不包括head GEMM。[validate][token]、[native review][token-evidence] |
| initialize/input/post/final RMSNorm | H6144/BF16/M1；前三者1 input+1 mutable residual；final 2 inputs、0mutable；1个BF16 gamma；无position限制 | 0 | isolated official-weight norm gate，不是78组gamma/整层轨迹通过。[validate][norm]、[norm gate][norm-evidence] |
| fp8_qkv_a | M1/K6144/N2624，3个独立BF16输出2048/512/64；W/SF2；无position限制 | 32768 | layer0真实F2/完整FP32 partials及新stage-release长门；不证明其他layer的输入/内容。[validate][qkv]、[native long gate][stage] |
| full_indexer_kw | BF16[1,6144]→BF16[1,128]、[1,32]；BF16[160,6144] W；无position限制 | 33554944 | layer0 public cuBLAS/native Plugin gate；只21层需要，不证明21组W。[kw][kw-evidence] |
| fused_norm_rope_cache（full） | **5 inputs、1 output、2 caches、5 Resident**；固定[128,64]RoPE和两页cache；launch M1、position<128 | 0 | layer0/position0 gate；range允许0..127不等于其它位置已测。[nr][nr-launch] |
| 同ID（shared） | Plan为 **4 inputs、1 output、1 cache、3 Resident**；当前validate拒绝 | 0为Plan占位，native未知 | 57层都缺无indexer变体，不得上传dummy来冒充已有full contract。[nr][plan-loop] |
| fp8_q_b / fp8_indexer_q_b | 同一Plugin按两个ID分N16384/4096、K2048；BF16输出[1,64,256]/[1,32,128]；无position限制 | 各2112 | layer0各自原生测量/Plugin；完整64B input SF，旧52B不够。[validate][qb]、[三算子 native gate][stage-native]、[indexer q_b receipt][iq-evidence] |
| q_latent_bmm / value_latent_bmm | BF16/M1/64heads；q输入width256但只取no-PE192，W[64,192,512]；value为512→256；无position限制 | 各33554432 | 两个真实layer0 BMM和native Plugin gate；其他layer只是相同metadata。[latent][latent-evidence] |
| fused_query_rope_quant（full） | **5 inputs、3 outputs、1 RoPE view**，固定128-position表；**position==0** | 0 | layer0 full-indexer/BF16-query分支；其它位置/无indexer分支未通过。[validate][qr]、[launch guard][qr-launch]、[native gate][qr-evidence] |
| 同ID（shared） | Plan为 **3 inputs、1 output、1 RoPE view**；当前validate拒绝 | 0为Plan占位，native未知 | 57层缺无indexer变体。[qr][plan-loop] |
| sparse_indexer_topk | 没有对应native Plugin；仅静态ID/IO声明 | Plan 0；native decode源有1,048,576B Top-K工作区，另有logits等；最终Plugin预算未知 | 不可从已有frozen selected positions推断此producer实现。SM12x decode源码排除cooperative分支、选persistent Top-K。[paged logits source][topk-source]、[Top-K workspace branch][topk-workspace] |
| sparse_mla_attention | query BF16[1,64,576]、U8两页cache、I32[1,2048]→BF16[1,64,512]；**position==0**、只slot0有效 | 2105856 | formal Plugin新gate：冻结真实query/cache/indices，完整defined bytes exact；full-layer/model-runtime false。[sparse][sparse-evidence] |
| fp8_attention_output | input BF16[1,64,256]→BF16[1,6144]，FP8[6144,16384]/I32[6144,32]；M1、无position限制 | 16896（含512B full scales） | 本次已看到新pinned native gate，Release/sanitized/memcheck的29,184B全部exact；仍仅layer0冻结输入，非ModelRuntime全层。[o-plugin][o-evidence] |
| fp8_dense_swiglu | 没有对应Plugin；不能被shared的intermediate2048 validator接受 | Plan 0，真实两段GEMM/activation预算未知 | 3个dense层只有vLLM原生轨迹；新standalone dense/Plugin gate缺失。[plan-ffn][shared-contract] |
| router_gate_fp32 / router_sigmoid_noaux_topk | M1/H6144、256 logits/Top8；BF16 W、F32 bias；0mutable；无position限制 | 0 | 旧layer3 FFN input上ordered IDs/weights exact；新Worker轨迹已有route顺序差异，不能复用整条批准。[router-contract][bridge][review-profile] |
| fp8_routed_expert | M1、3 inputs、1 output、0Resident；domain256/Top8；8个同layer bindings | 12582912（AOT使用115200B前缀） | rooted AOT/旧layer3 Bridge gate；不代表75层所有route内容、故障或新Worker输入通过。[routed][bridge] |
| fp8_shared_expert | BF16两inputs（ffn_input、routed_output）/一output；**intermediate2048**、4个W/SF；无position限制 | 16896 | shared-only与旧Bridge真实routed+shared相加通过；不是dense12288，也不是所有75层。[shared-contract][shared-evidence] |
| lm_head_logits | 无对应Plugin；Plan BF16[1,6144]→BF16[1,154880] | Plan 0，actual BLAS/API/workspace未知 | 旧全78层head有BF16结果；新Worker/实际head ABI仍缺。[v-head][old-ref] |

“最大 workspace=33,554,944 B”目前仅是**已声明节点的最大值**，不是整个模型最终native预算：Top-K、dense、head及无indexer变体尚未闭合；也不能把 BLAS 的32 MiB配置预算当算法最小值或抹去其activation时native资源。当前code已补 SparseMLA/O budget，旧 `dc82…` Package仍是旧Plan；O isolated gate复用其W/SF不证明该旧Package能通过新的整个Plan激活。[current Adapter][plan]、[O scope][o-evidence]、[SparseMLA scope][sparse-evidence]

## 4. 78 行逐层矩阵

标记含义：

- 静态“已声明”：native graph、现有inventory闭包及当前Adapter可以表达这一结构；不是新执行测试。
- **F-部分**：full参数集合中的已实现Plugin可匹配；此行仍缺D/T或仅允许position0，绝不是整层接受。
- **S-拒绝**：现Norm/RoPE和Query/RoPE明确拒绝该shared-indexer schema。
- **O**：旧78层、token42/position0两次vLLM完整参考，当前Worker数学身份未绑定。
- **W**：同一选定Worker profile的0..6层、positions0..64真实vLLM连续KV/reset参考；不是Mirage。
- **C0**：上表所列layer0组件的各自native gates；不包括完整dense/Top-K/head链。
- **B旧**：旧layer3输入的四节点FFN Bridge，不是W轨迹。
- 缺口 **D**=dense Plugin；**T**=full-indexer Top-K producer；**NQ**=shared-indexer Norm/Query两变体；**P**=Query/Sparse的非零position支持/证据。最终 **H**=head全图共有，单列于第5节。WS列只列未闭合项，已知字节见上表。

下表由已交叉核对的78行graph数据展开；每个 `V*(L)+R` 与 `C*(L)` 都按第2节给出完整ID/shape，没有省略某层或把last full owner猜成0/3/6。

| Layer | 结构/Kernel集合 | selected来源层 | Resident集合 | 本层cache | 静态metadata | Plugin接受 | 原生位置/数值证据 | 未知workspace | 缺失/限制 |
|---|---|---:|---|---|---|---|---|---|---|
| 0 | KDF0(0) | 0 | VDF(0)+R | CF(0) | 已声明 | F-部分 | O+W+C0 | D/T未知 | D,T,P |
| 1 | KDF(1) | 1 | VDF(1)+R | CF(1) | 已声明 | F-部分 | O+W | D/T未知 | D,T,P |
| 2 | KDF(2) | 2 | VDF(2)+R | CF(2) | 已声明 | F-部分 | O+W | D/T未知 | D,T,P |
| 3 | KMS(3) | 2 | VMS(3)+R | CS(3) | 已声明 | S-拒绝 | O+W+B旧 | NQ未知 | NQ,P；依赖T |
| 4 | KMS(4) | 2 | VMS(4)+R | CS(4) | 已声明 | S-拒绝 | O+W | NQ未知 | NQ,P；依赖T |
| 5 | KMS(5) | 2 | VMS(5)+R | CS(5) | 已声明 | S-拒绝 | O+W | NQ未知 | NQ,P；依赖T |
| 6 | KMF(6) | 6 | VMF(6)+R | CF(6) | 已声明 | F-部分 | O+W | T未知 | T,P |
| 7 | KMS(7) | 6 | VMS(7)+R | CS(7) | 已声明 | S-拒绝 | O | NQ未知 | NQ,P；依赖T |
| 8 | KMS(8) | 6 | VMS(8)+R | CS(8) | 已声明 | S-拒绝 | O | NQ未知 | NQ,P；依赖T |
| 9 | KMS(9) | 6 | VMS(9)+R | CS(9) | 已声明 | S-拒绝 | O | NQ未知 | NQ,P；依赖T |
| 10 | KMF(10) | 10 | VMF(10)+R | CF(10) | 已声明 | F-部分 | O | T未知 | T,P |
| 11 | KMS(11) | 10 | VMS(11)+R | CS(11) | 已声明 | S-拒绝 | O | NQ未知 | NQ,P；依赖T |
| 12 | KMS(12) | 10 | VMS(12)+R | CS(12) | 已声明 | S-拒绝 | O | NQ未知 | NQ,P；依赖T |
| 13 | KMS(13) | 10 | VMS(13)+R | CS(13) | 已声明 | S-拒绝 | O | NQ未知 | NQ,P；依赖T |
| 14 | KMF(14) | 14 | VMF(14)+R | CF(14) | 已声明 | F-部分 | O | T未知 | T,P |
| 15 | KMS(15) | 14 | VMS(15)+R | CS(15) | 已声明 | S-拒绝 | O | NQ未知 | NQ,P；依赖T |
| 16 | KMS(16) | 14 | VMS(16)+R | CS(16) | 已声明 | S-拒绝 | O | NQ未知 | NQ,P；依赖T |
| 17 | KMS(17) | 14 | VMS(17)+R | CS(17) | 已声明 | S-拒绝 | O | NQ未知 | NQ,P；依赖T |
| 18 | KMF(18) | 18 | VMF(18)+R | CF(18) | 已声明 | F-部分 | O | T未知 | T,P |
| 19 | KMS(19) | 18 | VMS(19)+R | CS(19) | 已声明 | S-拒绝 | O | NQ未知 | NQ,P；依赖T |
| 20 | KMS(20) | 18 | VMS(20)+R | CS(20) | 已声明 | S-拒绝 | O | NQ未知 | NQ,P；依赖T |
| 21 | KMS(21) | 18 | VMS(21)+R | CS(21) | 已声明 | S-拒绝 | O | NQ未知 | NQ,P；依赖T |
| 22 | KMF(22) | 22 | VMF(22)+R | CF(22) | 已声明 | F-部分 | O | T未知 | T,P |
| 23 | KMS(23) | 22 | VMS(23)+R | CS(23) | 已声明 | S-拒绝 | O | NQ未知 | NQ,P；依赖T |
| 24 | KMS(24) | 22 | VMS(24)+R | CS(24) | 已声明 | S-拒绝 | O | NQ未知 | NQ,P；依赖T |
| 25 | KMS(25) | 22 | VMS(25)+R | CS(25) | 已声明 | S-拒绝 | O | NQ未知 | NQ,P；依赖T |
| 26 | KMF(26) | 26 | VMF(26)+R | CF(26) | 已声明 | F-部分 | O | T未知 | T,P |
| 27 | KMS(27) | 26 | VMS(27)+R | CS(27) | 已声明 | S-拒绝 | O | NQ未知 | NQ,P；依赖T |
| 28 | KMS(28) | 26 | VMS(28)+R | CS(28) | 已声明 | S-拒绝 | O | NQ未知 | NQ,P；依赖T |
| 29 | KMS(29) | 26 | VMS(29)+R | CS(29) | 已声明 | S-拒绝 | O | NQ未知 | NQ,P；依赖T |
| 30 | KMF(30) | 30 | VMF(30)+R | CF(30) | 已声明 | F-部分 | O | T未知 | T,P |
| 31 | KMS(31) | 30 | VMS(31)+R | CS(31) | 已声明 | S-拒绝 | O | NQ未知 | NQ,P；依赖T |
| 32 | KMS(32) | 30 | VMS(32)+R | CS(32) | 已声明 | S-拒绝 | O | NQ未知 | NQ,P；依赖T |
| 33 | KMS(33) | 30 | VMS(33)+R | CS(33) | 已声明 | S-拒绝 | O | NQ未知 | NQ,P；依赖T |
| 34 | KMF(34) | 34 | VMF(34)+R | CF(34) | 已声明 | F-部分 | O | T未知 | T,P |
| 35 | KMS(35) | 34 | VMS(35)+R | CS(35) | 已声明 | S-拒绝 | O | NQ未知 | NQ,P；依赖T |
| 36 | KMS(36) | 34 | VMS(36)+R | CS(36) | 已声明 | S-拒绝 | O | NQ未知 | NQ,P；依赖T |
| 37 | KMS(37) | 34 | VMS(37)+R | CS(37) | 已声明 | S-拒绝 | O | NQ未知 | NQ,P；依赖T |
| 38 | KMF(38) | 38 | VMF(38)+R | CF(38) | 已声明 | F-部分 | O | T未知 | T,P |
| 39 | KMS(39) | 38 | VMS(39)+R | CS(39) | 已声明 | S-拒绝 | O | NQ未知 | NQ,P；依赖T |
| 40 | KMS(40) | 38 | VMS(40)+R | CS(40) | 已声明 | S-拒绝 | O | NQ未知 | NQ,P；依赖T |
| 41 | KMS(41) | 38 | VMS(41)+R | CS(41) | 已声明 | S-拒绝 | O | NQ未知 | NQ,P；依赖T |
| 42 | KMF(42) | 42 | VMF(42)+R | CF(42) | 已声明 | F-部分 | O | T未知 | T,P |
| 43 | KMS(43) | 42 | VMS(43)+R | CS(43) | 已声明 | S-拒绝 | O | NQ未知 | NQ,P；依赖T |
| 44 | KMS(44) | 42 | VMS(44)+R | CS(44) | 已声明 | S-拒绝 | O | NQ未知 | NQ,P；依赖T |
| 45 | KMS(45) | 42 | VMS(45)+R | CS(45) | 已声明 | S-拒绝 | O | NQ未知 | NQ,P；依赖T |
| 46 | KMF(46) | 46 | VMF(46)+R | CF(46) | 已声明 | F-部分 | O | T未知 | T,P |
| 47 | KMS(47) | 46 | VMS(47)+R | CS(47) | 已声明 | S-拒绝 | O | NQ未知 | NQ,P；依赖T |
| 48 | KMS(48) | 46 | VMS(48)+R | CS(48) | 已声明 | S-拒绝 | O | NQ未知 | NQ,P；依赖T |
| 49 | KMS(49) | 46 | VMS(49)+R | CS(49) | 已声明 | S-拒绝 | O | NQ未知 | NQ,P；依赖T |
| 50 | KMF(50) | 50 | VMF(50)+R | CF(50) | 已声明 | F-部分 | O | T未知 | T,P |
| 51 | KMS(51) | 50 | VMS(51)+R | CS(51) | 已声明 | S-拒绝 | O | NQ未知 | NQ,P；依赖T |
| 52 | KMS(52) | 50 | VMS(52)+R | CS(52) | 已声明 | S-拒绝 | O | NQ未知 | NQ,P；依赖T |
| 53 | KMS(53) | 50 | VMS(53)+R | CS(53) | 已声明 | S-拒绝 | O | NQ未知 | NQ,P；依赖T |
| 54 | KMF(54) | 54 | VMF(54)+R | CF(54) | 已声明 | F-部分 | O | T未知 | T,P |
| 55 | KMS(55) | 54 | VMS(55)+R | CS(55) | 已声明 | S-拒绝 | O | NQ未知 | NQ,P；依赖T |
| 56 | KMS(56) | 54 | VMS(56)+R | CS(56) | 已声明 | S-拒绝 | O | NQ未知 | NQ,P；依赖T |
| 57 | KMS(57) | 54 | VMS(57)+R | CS(57) | 已声明 | S-拒绝 | O | NQ未知 | NQ,P；依赖T |
| 58 | KMF(58) | 58 | VMF(58)+R | CF(58) | 已声明 | F-部分 | O | T未知 | T,P |
| 59 | KMS(59) | 58 | VMS(59)+R | CS(59) | 已声明 | S-拒绝 | O | NQ未知 | NQ,P；依赖T |
| 60 | KMS(60) | 58 | VMS(60)+R | CS(60) | 已声明 | S-拒绝 | O | NQ未知 | NQ,P；依赖T |
| 61 | KMS(61) | 58 | VMS(61)+R | CS(61) | 已声明 | S-拒绝 | O | NQ未知 | NQ,P；依赖T |
| 62 | KMF(62) | 62 | VMF(62)+R | CF(62) | 已声明 | F-部分 | O | T未知 | T,P |
| 63 | KMS(63) | 62 | VMS(63)+R | CS(63) | 已声明 | S-拒绝 | O | NQ未知 | NQ,P；依赖T |
| 64 | KMS(64) | 62 | VMS(64)+R | CS(64) | 已声明 | S-拒绝 | O | NQ未知 | NQ,P；依赖T |
| 65 | KMS(65) | 62 | VMS(65)+R | CS(65) | 已声明 | S-拒绝 | O | NQ未知 | NQ,P；依赖T |
| 66 | KMF(66) | 66 | VMF(66)+R | CF(66) | 已声明 | F-部分 | O | T未知 | T,P |
| 67 | KMS(67) | 66 | VMS(67)+R | CS(67) | 已声明 | S-拒绝 | O | NQ未知 | NQ,P；依赖T |
| 68 | KMS(68) | 66 | VMS(68)+R | CS(68) | 已声明 | S-拒绝 | O | NQ未知 | NQ,P；依赖T |
| 69 | KMS(69) | 66 | VMS(69)+R | CS(69) | 已声明 | S-拒绝 | O | NQ未知 | NQ,P；依赖T |
| 70 | KMF(70) | 70 | VMF(70)+R | CF(70) | 已声明 | F-部分 | O | T未知 | T,P |
| 71 | KMS(71) | 70 | VMS(71)+R | CS(71) | 已声明 | S-拒绝 | O | NQ未知 | NQ,P；依赖T |
| 72 | KMS(72) | 70 | VMS(72)+R | CS(72) | 已声明 | S-拒绝 | O | NQ未知 | NQ,P；依赖T |
| 73 | KMS(73) | 70 | VMS(73)+R | CS(73) | 已声明 | S-拒绝 | O | NQ未知 | NQ,P；依赖T |
| 74 | KMF(74) | 74 | VMF(74)+R | CF(74) | 已声明 | F-部分 | O | T未知 | T,P |
| 75 | KMS(75) | 74 | VMS(75)+R | CS(75) | 已声明 | S-拒绝 | O | NQ未知 | NQ,P；依赖T |
| 76 | KMS(76) | 74 | VMS(76)+R | CS(76) | 已声明 | S-拒绝 | O | NQ未知 | NQ,P；依赖T |
| 77 | KMS(77) | 74 | VMS(77)+R | CS(77) | 已声明 | S-拒绝 | O | NQ未知 | NQ,P；依赖T |

## 5. 不能被代表层覆盖的连接与差异

### Shared selected positions 的所有权和寿命

Native model把同一个 `topk_indices_buffer` 交给全部layers；full层更新，shared层不更新。尤其 `HAS_INDEXER=false` 时 norm-rope 的pid3 **直接return，不清空旧top-k**，query-rope的indexer子支路也跳过。它们的dummy属于已特化消除的上游内部参数，不等于现Mirage full-only descriptor可以合法增加fake inputs。[native shared buffer][v-model]、[native no-indexer clear guard][v-clear]、[native query no-indexer branch][v-shared-query]

Adapter以不同full-layer scratch ID表达等价的数据依赖：`current_index_positions` 只在full层重新绑定；所有后续shared层直接读取该ID；每node有前一node依赖，`finish`按实际消费者延长buffer寿命。因此layer2的selected buffer必须活到SparseMLA5，layer6的必须活到SparseMLA9，…，layer74的活到SparseMLA77。每一步仍读本层自己的MLA cache。[selection binding][plan-selection]、[node dependency/lifetime][plan-lifetime]

还有一个必须保留的清空前提：Mirage Norm/RoPE现只launch **3 CTAs**，把上游pid3 Top-K清空明确排除，Top-K指针为NULL。上游真实attention调用 `sparse_attn_indexer(...skip_topk_buffer_clear=True)` 则依赖此前pid3已经把全2048槽置为-1。未来Top-K Plugin须对其完整8192B输出承担正确的padding/清空责任；原样复制这个skip flag而不补该语义会读到undefined或旧选择。shared consumer更不能在读取前清空producer的结果。[Mirage排除pid3][nr-clear]、[native caller flag][v-topk-call]、[Top-K precondition][topk-clear]

### Layer2→3、5→6、6→7与最后一层

| 边界 | 必须成立的连接 | 当前未闭合点 |
|---|---|---|
| 0→1 / 1→2 | 仅layer0每token初始化residual；layer1/2执行input residual-add RMSNorm；都是dense/full，不可把layer0 initialize重复用于1/2 | dense本身缺实现；W证明native轨迹，不替代这些Plugin与各层gamma的整链比较 |
| **2→3** | layer2 dense的BF16返回hidden与residual分开流入layer3 input norm；从dense切到MoE、从full切到shared，selected owner仍2 | 首个NQ schema拒绝；router/Expert domain换为layer3；旧B旧输入/route不能接W轨迹 |
| **5→6** | 结束source2的shared消费组；layer6建立自己的indexer key cache与新的selected buffer，并使用其MoE domain6 | layer3(MoE/shared)从来不证明MoE/full；T重新出现；不能沿用layer2选择 |
| **6→7** | layer7保留source6选择，写自己的MLA7；norm/query必须HAS_INDEXER=false | layer6 full helper存在不证明layer7 no-indexer变体；W参考止于6，7没有同profile连续轨迹证据 |
| **74→75→76→77** | 末组3个shared层均消费source74；最后一个full不是77 | 0/3/6的例子不证明末组live-range、Expert Key层号及不同权重内容 |
| **77→final norm→head→argmax** | final norm接收hidden77和仍独立的residual，使用global gamma；BF16 normalized hidden→untied BF16 head→完整154880 logits→argmax | final norm metadata已支持，head Plugin/API/workspace仍缺；prefix-layer0 logits不是full78 logits |

原生Decoder把MLP/MoE输出留作下一次norm的hidden分量，residual独立返回；MoE的shared+routed和已经在MoE/共享Plugin中形成，不能在本层结束再额外residual-add。最终Model也用 `fused_allreduce_rms_norm(hidden,residual,norm)` 收口。TP1排除了collective，不排除BF16舍入边界。[native Decoder return][v-decoder]、[native Model final norm][v-model]、[Mirage final inputs][plan-final]、[shared add][shared-executor]

Routed层内容差异不能由shape消除：同一个expert_id在layer3和layer6是两个不同Expert Key，native binding必须匹配其domain.layer_id；全部19,200 blocks目前只是身份/布局可表达，不是全量Build或全route数值证据。[routed validator][routed]、[Plan domains][plan-lifetime]

### Position与容量限制不是一回事

- Adapter可表达至config的1,048,576 positions，cache按64-slot向上取整；现Norm/Query Plugin却精确要求RoPE[128,64]，Norm/RoPE和SparseMLA还精确要求两页cache。因此把Plan max_positions改成更小/更大并不自动得到同一Plugin接受，即使某些cache字节恰好相同。[cache source][plan-cache]、[nr][qr][sparse]
- Norm/RoPE launch声明允许position0..127，但当前组件native gate仅覆盖position0；W的63→64 rollover来自原vLLM整层，不是该MiragePlugin。CPU position还须与device I64 position/线性slot_mapping一致，这是caller前提，不能从typedshape检查推出来。[nr-launch][nr-clear]、[Worker receipt][worker]
- Query/RoPE与SparseMLA在position>0直接拒绝。SparseMLA还把metadata length写成1，并要求indices只能0或-1；**删掉position guard不会自动变成多KV正确实现**。Source支持更一般输入不代表当前被选wrapper已支持。[qr-launch][sp-launch]
- 128-capacity/65-token参考最多覆盖N≤65，不能替代N=2047/2048/2049的真实选择/多KV稀疏边界；不以扩大cache而不补Kernel契约的方式声称解决。[Worker scope limits][worker]

## 6. 本次预检的保留结论

1. 本Target在metadata层确实只有DF0/DF、MF、MS这些结构，不存在需要猜测的新hidden/head/Expert尺寸族；0/1/2 residual初始化差异、21/57 indexer schema、globalhead是实质边界。已知均匀shape仅允许复用source/ABI方法，不能逐层打数值通过勾。
2. 新O gate已读取并纳入：`attention-output-native-pinned-review.json` SHA `8ef3403015251230315e442045c0167c41fd6e235006d6c003aac888946955bc`，其 `full_layer_qualified/model_runtime_qualified` 均false。没有沿用README中“O尚未跑GPU”的历史文字，也没有把新gate外推到78层。
3. SparseMLA formal receipt SHA `129480c91508a646839b86c31cd239fe3b62638d73e25bac3447e017ca93c045`同样是position0组件；Worker qualification receipt文件SHA `10bb63fe5cf2d7babea0547161759f94f05a5d86d5c372692ce2d0b3d40f6b6e`限定0..6与0..64。旧full native两文件SHA `11690551324525f661d000a233789fab30411f021dee03788f24769455a858c4` / `e18f24330de984fb8726a2a4be2cbebb6f340061b4d100a603e80f620686f451`仅保留其原身份。
4. 当前Adapter源码中的新Sparse/O workspace必须进入新Bound Package/Binding；不得原地改旧dc82 Package/receipt，也不得只因静态计数未变而沿用原Plan SHA。本文没有运行新Package Build或更改任何批准状态。
5. 全图预检至少仍要拒绝D/T/H缺实现、NQ descriptor不匹配、P非零position限制；各层新profile数值链、真实selector padding/lifetime、domain层号、最终head与实际workspace尚需各自证据。此清单不授权新的架构、provider、precision、性能路径或全量Build。

## 来源

源码行号以本次读取版本为准；上游链接固定revision，内容来自本机同revision checkout。下列本地报告是已有证据，不是本次新实验。

[graph]: ../../reports/glm53-753b-fp8-native-graph.json
[inspection]: ../../reports/glm53-753b-fp8-inspection.json
[plan-receipt]: ../../reports/glm53-753b-current-model-plan-contracts.json
[old-ref]: ../../reports/glm53-753b-full-reference.json
[worker]: ../../reports/glm53-753b-plan-review/worker-bf16-qualification.json
[profile]: ../../runtime/experiments/glm_moe_dsa/reference_profile.py#L208
[recipe-count]: ../../reports/glm53-753b-plan-review/README.md#p6-isolated-native-norm-and-offline-rope
[plan]: ../../src/mirage/adapters/glm_moe_dsa_plan.py#L488
[plan-loop]: ../../src/mirage/adapters/glm_moe_dsa_plan.py#L525
[plan-cache]: ../../src/mirage/adapters/glm_moe_dsa_plan.py#L431
[plan-globals]: ../../src/mirage/adapters/glm_moe_dsa_plan.py#L470
[plan-selection]: ../../src/mirage/adapters/glm_moe_dsa_plan.py#L696
[plan-lifetime]: ../../src/mirage/adapters/glm_moe_dsa_plan.py#L248
[plan-ffn]: ../../src/mirage/adapters/glm_moe_dsa_plan.py#L779
[plan-final]: ../../src/mirage/adapters/glm_moe_dsa_plan.py#L887
[resident-config]: ../../src/mirage/adapters/glm_moe_dsa_resident.py#L124
[recipes]: ../../src/mirage/adapters/glm_moe_dsa_resident.py#L573
[semantics]: ../../src/mirage/adapters/glm_moe_dsa_semantics.py#L18
[runtime-admit]: ../../runtime/modules/model_runtime/model_runtime.cpp#L798
[operand-oracle]: ../../reports/glm53-753b-plan-review/prefix0-reader-closed-new-package-oracle.json
[decision]: native-kernel-decision-matrix.md
[final-projections]: layer0-final-projections.md
[norm]: ../../runtime/backends/glm_moe_dsa_resident/norm/src/plugin.cpp#L58
[norm-evidence]: ../../reports/glm53-753b-plan-review/p6-norm-rope-review.json
[token]: ../../runtime/backends/glm_moe_dsa_resident/token_io/src/plugin.cpp#L63
[token-evidence]: ../../reports/glm53-753b-plan-review/token-io-native-review.json
[qkv]: ../../runtime/backends/glm_moe_dsa_resident/qkv_a/src/plugin.cpp#L57
[qb]: ../../runtime/backends/glm_moe_dsa_resident/q_b/src/plugin.cpp#L51
[stage]: ../../reports/glm53-753b-plan-review/stage-release-formal-long-checks.json
[stage-native]: ../../reports/glm53-753b-plan-review/stage-release-formal-native-review.json
[iq-evidence]: ../../reports/glm53-753b-plan-review/indexer-q-b-measurement.json
[kw]: ../../runtime/backends/glm_moe_dsa_resident/kw/src/plugin.cpp#L34
[kw-evidence]: ../../reports/glm53-753b-plan-review/kw-package-measurement-qualified-elf.json
[latent]: ../../runtime/backends/glm_moe_dsa_resident/latent_bmm/src/plugin.cpp#L31
[latent-evidence]: ../../reports/glm53-753b-plan-review/latent-bmm-plugin-native-release.json
[nr]: ../../runtime/backends/glm_moe_dsa_resident/norm_rope/src/plugin.cpp#L59
[nr-launch]: ../../runtime/backends/glm_moe_dsa_resident/norm_rope/src/plugin.cpp#L164
[nr-clear]: ../../runtime/backends/glm_moe_dsa_resident/norm_rope/src/plugin.cpp#L210
[nr-receipt]: ../../reports/glm53-753b-plan-review/norm-rope-package-measurement.json
[qr]: ../../runtime/backends/glm_moe_dsa_resident/query_rope/src/plugin.cpp#L52
[qr-launch]: ../../runtime/backends/glm_moe_dsa_resident/query_rope/src/plugin.cpp#L139
[qr-evidence]: ../../reports/glm53-753b-plan-review/query-rope-plugin-native-release.json
[sparse]: ../../runtime/backends/glm_moe_dsa_resident/sparse_mla/src/plugin.cpp#L51
[sp-launch]: ../../runtime/backends/glm_moe_dsa_resident/sparse_mla/src/plugin.cpp#L157
[sparse-evidence]: ../../reports/glm53-753b-plan-review/sparse-mla-plugin-native-review.json
[o-plugin]: ../../runtime/backends/glm_moe_dsa_resident/attention_output/src/plugin.cpp#L52
[o-evidence]: ../../reports/glm53-753b-plan-review/attention-output-native-pinned-review.json
[router-contract]: ../../runtime/backends/glm_moe_dsa_resident/src/contract.cpp#L83
[shared-contract]: ../../runtime/backends/glm_moe_dsa_resident/src/contract.cpp#L119
[shared-executor]: ../../runtime/backends/glm_moe_dsa_resident/src/shared_executor.cpp#L88
[shared-evidence]: ../../reports/glm53-753b-plan-review/shared-comparison.json
[routed-header]: ../../runtime/plugins/glm_moe_dsa/include/mirage/plugins/glm_moe_dsa/routed_expert.hpp#L19
[routed]: ../../runtime/backends/deepgemm_aot/routed/src/routed_contract.cpp#L85
[bridge]: ../../reports/glm53-753b-plan-review/native-bridge-review.json
[review-profile]: ../../reports/glm53-753b-plan-review/README.md#a-coherent-offline-reference-without-relabelling-old-oracles
[v-decoder]: https://github.com/vllm-project/vllm/blob/487ecf187d3dfe74d2cf6119a92881dba403c219/vllm/models/deepseek_v32/nvidia/model.py#L51
[v-model]: https://github.com/vllm-project/vllm/blob/487ecf187d3dfe74d2cf6119a92881dba403c219/vllm/models/deepseek_v32/nvidia/model.py#L174
[v-load]: https://github.com/vllm-project/vllm/blob/487ecf187d3dfe74d2cf6119a92881dba403c219/vllm/models/deepseek_v32/nvidia/model.py#L288
[v-index-select]: https://github.com/vllm-project/vllm/blob/487ecf187d3dfe74d2cf6119a92881dba403c219/vllm/models/deepseek_v32/attention.py#L203
[v-indexer]: https://github.com/vllm-project/vllm/blob/487ecf187d3dfe74d2cf6119a92881dba403c219/vllm/models/deepseek_v32/attention.py#L60
[v-attention]: https://github.com/vllm-project/vllm/blob/487ecf187d3dfe74d2cf6119a92881dba403c219/vllm/models/deepseek_v32/attention.py#L331
[v-topk-call]: https://github.com/vllm-project/vllm/blob/487ecf187d3dfe74d2cf6119a92881dba403c219/vllm/models/deepseek_v32/attention.py#L469
[v-clear]: https://github.com/vllm-project/vllm/blob/487ecf187d3dfe74d2cf6119a92881dba403c219/vllm/models/deepseek_v32/common/kernels.py#L160
[v-shared-query]: https://github.com/vllm-project/vllm/blob/487ecf187d3dfe74d2cf6119a92881dba403c219/vllm/models/deepseek_v32/common/kernels.py#L802
[v-mlp]: https://github.com/vllm-project/vllm/blob/487ecf187d3dfe74d2cf6119a92881dba403c219/vllm/model_executor/models/deepseek_v2.py#L232
[v-activation]: https://github.com/vllm-project/vllm/blob/487ecf187d3dfe74d2cf6119a92881dba403c219/csrc/libtorch_stable/activation_kernels.cu#L20
[v-router]: https://github.com/vllm-project/vllm/blob/487ecf187d3dfe74d2cf6119a92881dba403c219/vllm/model_executor/layers/fused_moe/router/gate_linear.py#L59
[v-head]: https://github.com/vllm-project/vllm/blob/487ecf187d3dfe74d2cf6119a92881dba403c219/vllm/model_executor/layers/logits_processor.py#L98
[topk-source]: https://github.com/vllm-project/vllm/blob/487ecf187d3dfe74d2cf6119a92881dba403c219/vllm/model_executor/layers/sparse_attn_indexer.py#L603
[topk-workspace]: https://github.com/vllm-project/vllm/blob/487ecf187d3dfe74d2cf6119a92881dba403c219/vllm/model_executor/layers/sparse_attn_indexer.py#L617
[topk-clear]: https://github.com/vllm-project/vllm/blob/487ecf187d3dfe74d2cf6119a92881dba403c219/vllm/model_executor/layers/sparse_attn_indexer.py#L426
