# Qwen3-30B-A3B-FP8：Mirage 最小完整适配缺口

2026-09-11。只读代码分析；仅新增本笔记。未改实现/ABI/旧证据，未执行
SSH、GPU、权重下载或外部检索。对应当前
[完整常驻同模型对照计划](../plans/fully-resident-engine-comparison.md)。

## 结论

**当前只有 GLM MoE-DSA 的完整原生执行链；Qwen 不能只改模型名接入。**
可直接沿用的是通用 Package/Plan/Activation、CUDA 资源所有权、Expert
Page Table/Lease 和模型会话执行边界；Embedding/greedy 核心也已有维度参数化
实现。需要补的是 Qwen family Adapter/Resident recipes、Qwen 形状的线性层与
RMSNorm、真正的 QK norm/RoPE/GQA/KV、softmax Top-8 Router，以及 2048×768
FP8 Expert 的原生实例与数值资格。不是重写 Generic Runtime 的理由。

依据：[Compiler registry](../../src/mirage/compiler.py#L133) 仅注册两个 GLM
Adapter；[GLM5Next.compile_model_plan](../../src/mirage/adapters/glm5_next.py#L55)
明确拒绝完整 Plan；[GLM MoE-DSA.matches](../../src/mirage/adapters/glm_moe_dsa.py#L21)
要求自己的 architecture/model_type；其
[Plan compiler](../../src/mirage/adapters/glm_moe_dsa_plan.py#L412) 要求 GLM
Router、MLA/DSA dimensions 和 native cache contract。

## 本次已核实的 Target 输入

使用 Main 已下载的官方 metadata，revision
`d206ba732169f29bb77fbf80fc2c4b81d4d30782`，不是在线 `main`：

- [config.json](../../reports/qwen3-fully-resident-control/metadata/config.json)，
  SHA-256 `d33c579e6a0f520344712e22dfb9d6fa49ed23e43ce3f32f12daea43597eddae`。
- [model.safetensors.index.json](../../reports/qwen3-fully-resident-control/metadata/model.safetensors.index.json)，
  SHA-256 `a717fb908d242fd5cca4b1323ceb33e3f4cabf66bca8997df802bee728f22519`。
- 上游来源和模型预算沿用 [已有一手资料研究](fully-resident-vllm-control.md)；
  本次没有重新访问外部来源。

配置为 `Qwen3MoeForCausalLM` / `qwen3_moe`，H=2048、48 层、每层 128
Experts、Top-8、Expert intermediate I=768；`decoder_sparse_step=1`、
`mlp_only_layers=[]`。`intermediate_size=6144` **不是**本模型 routed Expert 的
I；不得拿它替换 `moe_intermediate_size=768`。32 Q heads、4 KV heads、
head_dim=128；所以 Q 宽度=4096、K/V 各=512，不能用 H/32 推导 head_dim。
V=151936，`tie_word_embeddings=false`，`attention_bias=false`，
RMS epsilon=1e-6、RoPE theta=1e6、scaling=null、sliding window 关闭，
`norm_topk_prob=true`。[配置数值](../../reports/qwen3-fully-resident-control/metadata/config.json#L2)

配置声明 BF16 compute、dynamic E4M3 FP8、128×128 weight blocks；145 条
`modules_to_not_convert` 是 lm_head 加每层 input norm、mlp.gate、post-attention
norm。索引确有 Q/K norm、Q/K/V/O projection 及相应 projection scale 条目；
每个 Expert 有 gate/up/down weight 与 scale，共 6144 个 Expert、37491 个
tensor key、7 个 shard；metadata.total_size=32,444,792,832 B。
**索引没有 tensor dtype/shape：scale 是否 F32、未量化 tensor 的实际 dtype、
loader casts 和物理布局仍必须用 safetensors header/选定上游 loader 确认。**
[配置量化字段](../../reports/qwen3-fully-resident-control/metadata/config.json#L38)，
[完整索引](../../reports/qwen3-fully-resident-control/metadata/model.safetensors.index.json)。

下表的 Qwen operand 形状是按上述 config 和本任务指定执行链推导的**逻辑
要求**，不是已读取权重 header 的观测值。尤其 QK norm gamma 布局、RoPE
旋转/舍入顺序、Router tie-break 和实际 FP8 路径仍需 reference 闭合。

## 算子逐项对照

| 项目 | Qwen 要求 | 已可复用 / 当前具体限制 | 最小缺口 |
| --- | --- | --- | --- |
| Embedding | token I64 → `[T,2048]`，完整 weight `[151936,2048]` | [`token_io_plugin()` / `validate`](../../runtime/backends/glm_moe_dsa_resident/token_io/src/plugin.cpp#L63) 对 H/V 非固定，支持 contiguous BF16 `[V,H]`、I64 `[1]` → BF16 `[1,H]`，`sm_121`、M=1；[`embedding_m1`](../../runtime/backends/glm_moe_dsa_resident/token_io/cuda/token_io_m1.cu#L17) 直接按传入 H/V 做 bit-preserving gather。 | 实际 dtype 闭合后可复用 M=1 算术与 ownership；Qwen Adapter 提供自己的 view。若需要多 token prefill，需扩展 token/buffer/launch 形状，现有 `[1]` 接口不是 batch embedding。 |
| 层输入 / post-attention residual RMSNorm | H=2048，epsilon=1e-6；保持 Qwen reference 的 residual 加法与 BF16 rounding 次序 | [`norm_plugin()` / `validate`](../../runtime/backends/glm_moe_dsa_resident/norm/src/plugin.cpp#L13) 只有 `[1,6144]` / gamma `[6144]`；[`norm_m1.cu`](../../runtime/backends/glm_moe_dsa_resident/norm/cuda/norm_m1.cu#L20) 固定 H=6144、epsilon=1e-5，已有 plain/fused residual 算术和无 launch 分配的生命周期。 | 复用 native reduction/residual 实现方式，新增 H=2048、1e-6 的正确 contract/实例；不能只改 Plan shape 或沿用旧 epsilon。epsilon 当前不由公共 descriptor 传入，必须由正确 immutable Kernel ID/Plugin contract 绑定。 |
| Q/K/V linear | 无 bias；Q `[4096,2048]`，K/V 各 `[512,2048]`；若采用离线 QKV concatenate，其 logical weight `[5120,2048]` | [`qkv_a_plugin()` / `validate`](../../runtime/backends/glm_moe_dsa_resident/qkv_a/src/plugin.cpp#L17) 是 GLM latent QKV-A：M=1、N=2624、K=6144，输出 `[2048]`/`[512]`/`[64]`，固定 AOT symbols、32768 B workspace、UE8M0 physical scales。 | 可沿用 AOT module preload、raw-pointer launch 和 FP8 GEMM provider 接法；需要 Qwen 新 shape 的 kernel/recipe/workspace、正确量化路径和 Q/K/V views。GLM 的 q_c/kv_c/k_pe、Q-B/latent factorization 不能代替普通 QKV。是否融合仅由所选 provider 和数值合同决定，不是此阶段微优化项目。 |
| QK RMSNorm | 投影后 Q `[T,32,128]`、K `[T,4,128]`，按 head 的 128 维归一化；分别绑定 q_norm/k_norm weights | [`fused_norm_rope_cache`](../../runtime/backends/glm_moe_dsa_resident/norm_rope/src/plugin.cpp#L25) 做 GLM latent q=2048、kv=512 的 norm，并结合 k_pe=64/MLA cache；它不是 per-head Q/K norm。普通 [`norm_plugin`](../../runtime/backends/glm_moe_dsa_resident/norm/src/plugin.cpp#L39) 也仅单行 H6144。 | 新增/实例化 head_dim128 的 native RMSNorm，正确遍历 32 Q / 4 K heads，确认 epsilon/casts/gamma broadcast；复用 norm 底层与 Plugin 边界，不复用 GLM fused semantic ID。 |
| RoPE | Q/K 的 head_dim128、theta1e6、无 scaling；prefill/decode 共享准确 position 和旋转约定 | [`query_rope_plugin`](../../runtime/backends/glm_moe_dsa_resident/query_rope/src/plugin.cpp#L26) 固定 GLM `[1,64,256]` / latent `[1,64,512]`，BF16 rope table `[128,64]`；[`norm_rope_plugin`](../../runtime/backends/glm_moe_dsa_resident/norm_rope/src/plugin.cpp#L31) 同时绑定 128-position MLA/indexer cache。两者均拒绝 position≥128。 | 需要 Qwen Q/K RoPE kernel/table recipe，至少覆盖本次≤8192的位置；复用 offline table provenance 和 create-only loading 模式。不能把旧 64 维 table 拉长后充作 Qwen128维 RoPE；config 也不足以证明 cos/sin dtype 和 rotate-half/interleaved 算术。 |
| GQA attention + KV | 32Q/4KV、group ratio8、head_dim128，完整 causal prefill 和 decode；每层独立 K/V，按约定 BF16 KV，无 window/offload | [`sparse_mla_plugin`](../../runtime/backends/glm_moe_dsa_resident/sparse_mla/src/plugin.cpp#L15) 唯一该完整链所选 attention：FlashInfer sparse MLA，query `[1,64,576]`、packed cache `[2,64,656]`、index Top2048、输出 `[1,64,512]`、M=1/position<128；[`compile_glm_moe_dsa_model_plan`](../../src/mirage/adapters/glm_moe_dsa_plan.py#L466) 强制 MLA/DSA dimensions。 | **实质新算子/包装缺口**：选择已准入 native provider 的普通 GQA prefill/decode 实例，增加 K/V append、causal/position/mask/GQA-head mapping、state reset/bounds 合同。当前仓库没有可直接注册的 GQA Plugin；不能以 latent_bmm+sparse_mla 代替。把 KV 放既有 Plan `session-state`，而不是另起 attention Runtime。 |
| Attention O linear | attention concat `[T,4096]` → `[T,2048]`，weight `[2048,4096]` | [`attention_output_plugin()` / `kInput/kOperands`](../../runtime/backends/glm_moe_dsa_resident/attention_output/src/plugin.cpp#L14) 固定输入 `[1,64,256]`、weight `[6144,16384]`、M1 AOT GEMM，workspace16896 B。 | 复用 GEMM provider/ownership 模式，补 Qwen O-projection shape、scale/layout/FP8 instance 与契约；旧 cubin/receipt 不适配。 |
| Router gate | 未转换的 gate weight `[128,2048]`；reference 决定 gate GEMM 的输出舍入，再进入 FP32 softmax | [`gate_node`](../../runtime/backends/glm_moe_dsa_resident/src/contract.cpp#L83) 固定 H6144/E256；[`router_gate_bf16_m1` / `expand_gate_bf16_to_fp32`](../../runtime/backends/glm_moe_dsa_resident/cuda/router_gate_m1.cu#L42) 明确先 round 到 BF16，再转 FP32，不是全程 FP32 GEMM。 | 可复用线性算术/注册模板但需 H2048/E128 实例，并与 Qwen-vLLM 实际 gate kernel/casts 对齐；不要被 `router_gate_fp32` 名称误导。 |
| Softmax Top-8 Router | 对128 Experts评分、Top8、`norm_topk_prob=true`，保留 reference 的排序/权重/tie-break；无 GLM correction bias/scaling 语义 | [`router_topk_m1`](../../runtime/backends/glm_moe_dsa_resident/cuda/router_topk_m1.cu#L46) 是 sigmoid + correction-bias selection，再对 unbiased selected scores normalize ×2.5；[`_NATIVE_ROUTER_SEMANTICS`](../../src/mirage/adapters/glm_moe_dsa_plan.py#L26) 也严格钉死该语义。 | 必须提供 Qwen softmax Top8 native operation，输出既有 I32 `[T,8]` IDs / F32 `[T,8]` weights；GLM Top8 即使选中部分相同 IDs，也不能证明权重正确。通用 Router buffer/domain 和 stable-unique Demand Set 不改。 |
| FP8 SwiGLU Experts | 6144 个完整 Expert；每个 gate/up `[768,2048]`、down `[2048,768]`；可表示成 w13 `[1536,2048]` + w2 `[2048,768]`，完整8路加权输出 | [`RoutedExpertPluginV1`](../../runtime/plugins/glm_moe_dsa/include/mirage/plugins/glm_moe_dsa/routed_expert.hpp#L11) 固定 H6144/I2048/E256/Top8、Block38043648 B、旧 kernel/quantization IDs；[`validate_launch_contract`](../../runtime/backends/deepgemm_aot/routed/src/routed_contract.cpp#L101) M=1；[`launch_routed_m1`](../../runtime/backends/deepgemm_aot/routed/src/routed_executor.cpp#L87) 已有 quantize → 逐 route w13/SwiGLU/w2 → weighted reduce 完整结构。 | 复用 Lease → route-ordered binding 与 native provider 生命周期，补 Qwen blocks/physical operands、正确量化、GEMM shape/receipt、I768 tail-safe activation/scale pack 和 reduction。不得把旧 38MB block/12MB scratch 常量带入；批量 prefill 还需对应多 token Expert 实例。详见下面两个具体风险。 |
| Final RMSNorm / LM head / greedy | final norm H2048/1e-6；独立 lm_head `[151936,2048]`；完整 vocabulary logits 与 greedy/EOS | final norm 限制同上；[`lm_head_plugin::validate/gemm`](../../runtime/backends/glm_moe_dsa_resident/lm_head/src/plugin.cpp#L34) 固定 BF16 weight `[154880,6144]`、cublasGemmEx N154880/M1/K6144、FP32 accumulation/BF16 output、32MiB workspace。[`greedy_argmax_m1`](../../runtime/backends/glm_moe_dsa_resident/token_io/cuda/token_io_m1.cu#L35) 已按 V 参数化，对有限 BF16 logits 取最小ID tie-break。 | LM head 可沿用 cuBLAS handle/workspace/activation-warmup 方式，但要新 H/V descriptors/call；dtype/casts 由 reference 确认。greedy M1 算术可复用；FP32 logits、非有限值处理或不同 tie-break 不在原资格内。tokenizer、EOS151645、固定 token history 另行绑定。 |

## 不可被“复用 FP8”掩盖的两个风险

1. **现有 offline FP8 转换不是纯布局变换。**
   [`requantize_fp8_block_weight`](../../src/mirage/adapters/glm_moe_dsa_fp8.py#L124)
   接受128×128 E4M3/F32块、shape 参数化，但179–190行先 dequant，再按 UE8M0
   power-of-two scale requant；[`_pack_scale_grid`](../../src/mirage/adapters/glm_moe_dsa_fp8.py#L93)
   才是物理 int32 scale packing。已有
   [`_GlmMoeDsaFp8BlockCompiler`](../../src/mirage/adapters/glm_moe_dsa_compiler.py#L169)
   的 w13/w2/source-hash 打包方式可复用，**是否用同一 requant 算术须由本次
   Qwen-vLLM loader/provider 证明**。不能凭 E4M3/128×128 相同就继承 GLM 的
   bit-exact 结论，也不能改成整模型 BF16/NVFP4 后仍称官方 FP8 对照。

2. **I=768 不是只替换 2048 常量。**
   [`mirage_deepgemm_aot_swiglu_quantize_m1`](../../runtime/backends/deepgemm_aot/routed/cuda/routed_m1_glue.cu#L132)
   每 CTA 处理8个128元素 group，无输入 tail guard；Qwen I768 只有6个group。
   原 launch/访问模式直接套用会越界。需要与所选 provider 一致的 tail-safe
   实例或显式、验收过的 physical padding，包含两组额外 scale lane 的定义；
   padding 是存储契约，不是增加 Target Expert width。
   原 [`load_routed_receipt`](../../runtime/backends/deepgemm_aot/routed/src/routed_receipt.cpp#L429)
   也固定 H6144/I2048、BF16-rounded SwiGLU、FP32 route-order reduction，不能
   通过修改 receipt 文本伪装旧 cubin 已支持 Qwen。

## 保持不变的通用边界

- **Offline Adapter 与通用 Build 分开。**
  [`ModelCompilerAdapter`](../../src/mirage/compiler.py#L53) 已有 matching、Experts、
  Router、Plan 接口；新增 Qwen family 的严格 metadata/tensor/graph recipes，
  复用 [`compile_execution_package`](../../src/mirage/execution_build.py#L532)、
  [`compile_resident_package`](../../src/mirage/resident_build.py#L807)、
  [`validate_model_plan`](../../src/mirage/model_package.py#L925)。现
  [`inspection.py`](../../src/mirage/inspection.py#L524) 的 Expert count alias
  只有 `n_routed_experts`/`num_local_experts`，遗漏 Qwen 的 `num_experts`；
  Expert name regex 已能识别 `layers.N.mlp.experts.E.*`。只需正确识别/闭合
  config 与完整6144 keys，不能把 `routed_experts=None` 当完整准入。
- **Plan 能表达所需状态和路由。**
  [`PlanSpec/BufferSpec/NodeSpec/RoutedDomainSpec`](../../runtime/modules/model_runtime/activated_model.hpp#L14)
  提供 rank≤4 buffers、resident/router/routed-expert nodes、mutable session-state、
  Expert count/TopK；[`ResidentLaunchV1`](../../runtime/include/mirage/kernel_plugin.hpp#L129)
  已提供 tokens、position、stream。Qwen per-layer BF16 K/V `[positions,4,128]`
  可由现有 session-state 表达，无需给 Runtime 增加 GQA/模型名分支。
- **Plugin factory 不是模型自动适配。** 本仓库实际入口是
  [`KernelRegistry::register_resident_plugin/register_routed_expert_plugin`](../../runtime/include/mirage/kernel_plugin.hpp#L244)
  与各 `*_plugin()`/`create()`；当前完整程序的
  [`register_all`](../../runtime/experiments/glm_moe_dsa/full_target_runtime/native_main.cpp#L360)
  只组合 GLM backends，`descriptor_plan_stdin` 还固定旧 Plan SHA。
  新建最小 Qwen driver/composition 注册所需 Plugins，继续调用
  [`activate_model_package`](../../runtime/modules/model_runtime/model_package_loader.hpp)，
  不要给旧 GLM driver 填虚构 shared-Expert/MLA 输入。无须新 plugin framework。
- **v1 ownership 保持。**
  [`ResidentKernelPluginV1`](../../runtime/include/mirage/kernel_plugin.hpp#L150)
  和 [`RoutedExpertKernelPluginV1`](../../runtime/include/mirage/kernel_plugin.hpp#L217)
  已要求 create 完成 native loading/setup，launch 仅用借入的 buffers/workspace/
  stream，不分配/JIT；[`PackageRuntimeExpertStore`](../../runtime/modules/model_runtime/package_runtime_adapter.cpp#L104)
  继续负责真实 acquire/Lease/launch/release。可扩展模型特定 Kernel IDs/形状合同，
  不改 public ABI 版本，不在在线路径引入 Python/Torch/vLLM。

## 全量常驻：已有机制，不另写旁路

索引闭合到48×128=6144个 Expert。若这些 blocks 属于一个 execution pool，
令实际 pool slots 和 `prewarm_blocks` 覆盖全部6144 keys；若实际有多种合同，
按每个 pool 的完整 catalog 逐一闭合，不硬塞一个错误 block size。现
[`Model Activation pool admission`](../../runtime/modules/model_runtime/model_package_loader.cpp#L369)
接受有界 slots/prewarm，
[`PackageRuntimeActivation::activate`](../../runtime/src/package_runtime.cpp#L697)
已经在 inference 前调用全量 `prefetch`，并拒绝不完整 prewarm；Resident pack
也在 [`activate`](../../runtime/modules/model_runtime/model_package_loader.cpp#L485)
中一次装入并验证。无需移除 Page Table/Lease 或绕过 Generic Runtime 来做到常驻。

计时前应见所有6144 pages ready，计时区间
[`RuntimeSnapshot`](../../runtime/include/mirage/package_runtime.hpp#L80) 的 faults、
filesystem_reads/bytes 增量为0，并核 no eviction/稳定 generation、无 KV
preemption/offload；不能用只命中 warmup 路由或 OS page cache 代替全部权重常驻。
现 snapshot **没有独立 eviction counter**，因此该项需以实际 page/Lease
观测和状态闭合报告，不能编造已有字段；现有
[私有 Store audit seam](../../runtime/modules/model_runtime/experimental/package_runtime_observation.hpp)
可提供资格构建观测，不要求新增公开 Runtime 框架。

按 config 推导，BF16 KV 本体为
`48 × 2(K,V) × 4 × 128 × 2 bytes = 98,304 bytes/token`，8K时0.75GiB；这是
未含对齐、metadata、workspace 的估算。总内存仍以实际新 Execution Package、
prewarm、native warmup/临时副本及 cgroup/UMA观测闭合96GiB，不能照抄 GLM
Block bytes 或仅按32.445GB源tensor估计。特别是现 LM-head create 的临时完整
weight warmup 分配也应计入 startup 峰值。
[LM-head warmup](../../runtime/backends/glm_moe_dsa_resident/lm_head/src/plugin.cpp#L155)

## 最小真实完整接入顺序

1. **先冻结目标算术，不写优化。** 用已固定 config/index，加实际 tensor
   headers 和本机选定 vLLM loader/kernel 路径，确认所有 dtype/casts、FP8 scales、
   QK norm/RoPE、softmax/Top8/renormalize、SwiGLU/reduction、KV dtype、logits
   和 greedy 规则。当前 config/index 不足以证明这些；缺项向 Main 提出，
   不自行下载另一个模型或升级/切换框架。
2. **增加一个窄 Qwen family Adapter 与完整48层 Plan/recipes。** 使用上面的
   logical shapes、全部6144 Experts、独立 embedding/lm_head，无 GLM dense前3层、
   shared-Expert、MLA或indexer占位节点。先用现有通用 Plan validation 和各
   Plugin descriptor admission 检查所有节点/slots/workspace/最大位置，不靠
   放宽 GLM shape gate 通过。模型 package/activation identity 和 ABI继续v1。
3. **补最少 native 缺口并逐算子验收。** 优先证明可复用 token I/O；建立新
   H2048/I768/V151936 的 norm、QKV/O、LM head 与 FP8 Expert实例；补 QK norm、
   RoPE、GQA/KV和softmax Router。复用现有 cuBLAS/AOT/raw-pointer lifecycle
   模式与已准入 provider，重新绑定实际 source/shape/cubin/recipe hashes。
   仓库已有 FlashInfer 的接法是 sparse MLA，不代表 GQA 已编译或可运行；
   provider 的 GB10 支持必须实证。不另造框架，也不先做融合/通信微优化。
4. **把完整执行先接到现有 ModelRuntime。** 创建最小 Qwen composition，
   registry → activate_model_package → ModelSession，预装全部权重。现
   [`generate`](../../runtime/experiments/glm_moe_dsa/full_target_runtime/generation.cpp#L41)
   的两输入/三输出、reset/EOS/预算/greedy反馈逻辑可用于 M1 bring-up。
   可以先逐 token 做完整 causal prompt+decode 正确性，**但必须明确这是串行
   prefill**，不是缺层替身，也不是已完成高吞吐 prefill；正常多token prefill
   需要对应 Plan capacity、token/norm/linear/Router/Expert/GQA Plugin支持，
   不能只调用 `session.run(T)`。Native 路径不得 CPU 推理、weight/KV offload、
   在线 repack/JIT/分配。
5. **完成同模型参考和无换入资格后再测。** 逐层关键状态、真实 Router IDs/
   weights、全部Expert调用、KV增长/reset、完整logits/greedy对齐；Qwen的新
   参考不能继承旧 GLM 19-position/38-frame 的 bit-exact资格。运行全量48层、
   固定token history和256生成token，记录完整成功/失败证据及零Fault/read/
   eviction边界，再与同台vLLM原生优化路径交错对照。
6. **先交付性能分解，再按最大差距修。** 正常 vLLM CUDA Graph/融合保持；
   eager只作另列诊断。分开startup、prefill、decode及GPU kernels、CPU调度、
   completion waits、copies、page-table/Lease。下面只是源码候选，不是当前
   性能结论，不现在修，也不回到旧NODELAY/20%微优化队列。

## 常驻后应首先测的源码候选（尚无 Qwen 性能实测）

- **每节点 completion boundary。**
  [`ModelSession::run`](../../runtime/modules/model_runtime/model_runtime.cpp#L1173)
  每个 resident/router node 后1226行调用 `state->complete`；routed node后1306行
  也 complete再release。[`complete`](../../runtime/modules/model_runtime/model_runtime.cpp#L287)
  record event并wait；[`CudaExecutionPlatform::wait`](../../runtime/modules/model_runtime/cuda/cuda_execution_platform.cpp#L225)
  反复event_query/yield。这是CPU/GPU调度同步大项候选，不是已证实瓶颈百分比。
- **现有 prefill 实际是 M1 循环。**
  [`generate`](../../runtime/experiments/glm_moe_dsa/full_target_runtime/generation.cpp#L71)
  每个prompt token执行输入同步、`session.run(1)`、greedy readback；98行遍历
  整个prompt。把这一成绩标为完整但串行prefill，不能与vLLM的批量prefill混称
  同等实现，也不能关闭vLLM优化来遮住差距。
- **现 Expert provider 逐Top8串行 primitive。**
  [`launch_routed_m1`](../../runtime/backends/deepgemm_aot/routed/src/routed_executor.cpp#L87)
  先quantize，再每route独立w13/SwiGLU/w2，最后weighted_reduce。应测实际
  kernel时间、launch间隙、量化/归约比例及全部权重访问；不能把无NVMe换入
  误当无DRAM带宽成本，也不能仅凭调用数宣布某个kernel为最大项。

本笔记给出接入边界与待测候选，不宣称Qwen已支持、GPU资格通过或已追平vLLM。
