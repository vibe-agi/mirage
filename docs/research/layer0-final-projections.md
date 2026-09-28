# Layer0 remaining projections: pinned source and measurement boundary

日期：2026-09-06。范围：只读本机源码与既有报告，未运行 SSH、GPU、编译或安装；只新增本文。本文不关闭算子或完整 layer 的验收门，也不把源码推导写成已观察的 NVCC 命令、kernel 参数或工作区。

## 结论

`fp8_attention_output`、`fp8_dense_swiglu` 的 finalized Resident W/SF 已有真实 vLLM 逐字节比较，不需要重新设计 weight layout。attention-output 的 token42/position0 BF16 输入也已在 value-latent BMM 原始 artifact 中保存。剩余工作是这些确切形状的 quant/GEMM/activation 输出、JIT 配方和 workspace 测量，随后用已有 AOT/Driver Plugin 边界构建。LM head 是独立的 **BF16** `ParallelLMHead → F.linear` 路径，不能用 FP8、直接 FP32 logits、DeepGEMM BF16 或猜定的 cuBLASLt 算法代替。其实际公共 BLAS/kernel 入口仍未测定。[当前 Adapter][adapter]、[既有决策矩阵][matrix]、[原生 Operand 比较][operands]、[LM-head 上游][logits]

当前 Adapter 的三个 node 都没有传入 `workspace_bytes`，因此继承 `add_node` 的默认 0；静态 operation inventory 的 `explicit_bytes=0` 也只表示 Python 算子处未声明 opaque workspace，**不是**量化缓存、Torch 临时分配、DeepGEMM split-K 或 BLAS workspace 为零的测量。最终尺寸应由具体 Plugin/Adapter 的新测量确定，不向 generic Runtime 放入 GLM 常量。[Adapter][adapter]、[静态 inventory][inventory]

## 固定身份与证据复用

- vLLM 本地 `git rev-parse HEAD`：`487ecf187d3dfe74d2cf6119a92881dba403c219`，树 `/tmp/mirage-aot-upstream.cjUmmh/vllm`。
- DeepGEMM 本地 `git rev-parse HEAD`：`8b1392b978f5a03c828dd1711090d7fb50958b8a`，树 `/tmp/mirage-aot-upstream.cjUmmh/deepgemm`。
- 官方 FP8 Target：`zai-org/GLM-5.3@187fb9fff6319062325ff825627ef6db084d9bc6`。本轮复用报告的 Package `model_index_sha256=dc82c2af0f675e64ea5f56628b16f1dee47de05ac863e93b217c0396d5c0c704`；未来补 workspace 后的新 Package 身份不能沿用旧值。[Operand receipt][operands]
- 同一 frozen Worker profile：image ID `sha256:6d19a1f1449fbd5a7a4fa525136311b9b3f5ce4c1e4e717d6823e625e1dcbdfa`，Torch `2.13.0+cu130`、GB10 SM12.1、TP1/PP1、BF16、eager、`batch_invariant=false`、FP32 matmul precision `highest`、TF32 false、BF16 reduced-precision reduction true、norm provider `vllm_c`、IR wrapping false、DeepGEMM PDL false。现有 profile helper SHA：`37bd4308080e3c6c270b6280f83ea4cf1bb8fbf7f328b1f25b09bb01afd7f245`。[Profile 实现][profile]、[Worker qualification][worker]
- 新参考应在 single-rank/current-config 上下文内、创建/加载 layer 之前进入 `worker_reference_profile`，每份 receipt 带 `profile.identity`。同时额外记录实际 `compilation_config.custom_ops`、activation/quant `_forward_method`、linear backend 类型与 `head_dtype`；现有 profile 身份没有把这几个字段全部作为输出记录。[Profile][profile]、[CustomOp dispatch][custom-op]

以下是可复用证据，不能彼此越权替代：

| 已有证据 | 可复用内容 | 不证明什么 |
|---|---|---|
| [reader-closed 新 Package native operand oracle][operands] | layer0 o/gate_up/down 的六个 finalized W/SF，native physical storage byte-exact；对应 source-set、Package range、shape/stride/SHA 已闭合 | receipt 明确只比较 layer operands，没有 decoder forward；排除了 `resident.lm_head.weight` 等 global views |
| [latent BMM measurement][bmm-measure] 与 [原生 Plugin gate][bmm-native] | `value_latent_bmm.output.logical.bin` 与 `.storage.bin` 均 32,768 B、SHA `736a70692272c5f7ea7d84977bfcc9fb07181242fdcb3ec9c7ee77e0fca41719`；同 Worker profile、token42/position0 | 是 o-proj 的可用输入，不是 o-proj 输出/GEMM recipe；本文只核报告引用，没有重新读取远端 raw 文件 |
| [Worker BF16 qualification][worker]、[sequence capture 源码][sequence]、[独立 raw auditor][sequence-audit] | 65 个 token、7 个真实 layer 的 first/reset-replay safetensors 各 68,231,832 B，SHA `67188427dea5ab4839d0ebc05573b43b545eddec4b5959605e344ca9349ce856`；`position.P.layer.0.hidden` 是 dense down 输出，另有 residual | 没有 o-proj、gate/up、activation 或 quant 缓存；不能从 residual 反推精确 o-proj BF16 值；不是 Mirage 完整 layer 验收 |
| [旧 shared oracle][shared-oracle]、[shared native comparison][shared-comparison] | `DeepseekV2MLP` 同一数值家族的逐阶段捕捉方式、native packed quant/双 BF16 舍入 glue | shared 是 layer3、intermediate=2048，不是 dense=12288；旧 oracle 未携带本轮 Worker profile 身份 |
| [旧完整 reference][full-reference] 与 [finalizer equality][finalizer-equality] | 真实官方 `LogitsProcessor` 得到 BF16 `[1,154880]`，logits SHA `82659705d51a8e1162f365d72212478d10231170aa1015a4718cceb84715e3ad`；可复用 `_finish_logits` 的正常构造/加载调用方法 | 旧结果没有当前 Worker profile，输入是全78层最终 hidden，不是 prefix-layer0 hidden；没有完整 logits raw 保存逻辑、BLAS API/算法/workspace 证据，不能只凭 SHA 建立新 head gate |

`sequence_reference.py` 捕捉的是原 FP8 checkpoint 加载的实际层；报告名称中的 “BF16 qualification” 指 Worker 的计算/舍入策略，不意味着改用 BF16 checkpoint。其 snapshots 保存 input hidden/residual、返回 hidden/residual、top-k、cache 与可选 route IDs，没有 MLP 内部 hook。[Sequence 源码][sequence]

## 1. Resident 物理 operands 与公共边界

当前 Adapter 是通过检索定位的 `src/mirage/adapters/glm_moe_dsa_plan.py`，本次读取 SHA `3039b51b9045af1c28f9249fd844906769b29bdabc1b89540dae0977193b8562`。以下六行来自实际 native comparison，不是只读 checkpoint shape 推测：[Operand receipt][operands]

| Native parameter | 最终 dtype / shape | 元素 strides | 字节 | 最终 SHA-256 |
|---|---|---|---:|---|
| `self_attn.o_proj.weight` | FP8 E4M3 `[6144,16384]` | `[16384,1]` | 100,663,296 | `b04bfbfda0fe93fa4896e757b966cd622f188dbfb38b47a1211e9b43a0757d42` |
| `self_attn.o_proj.weight_scale_inv` | I32 `[6144,32]` | `[1,6144]` | 786,432 | `46b9f88cfe6ca70032e909fcd48ec71ea6fbc784017bebc1dbe22ffc80050a2f` |
| `mlp.gate_up_proj.weight` | FP8 E4M3 `[24576,6144]` | `[6144,1]` | 150,994,944 | `963e9422d10edf0ff18c1cbd0d6dbfd7d96ea2a231db30e97decac3bf9540268` |
| `mlp.gate_up_proj.weight_scale_inv` | I32 `[24576,12]` | `[1,24576]` | 1,179,648 | `533c932f882d143405186b611343b27f3ff3260691982a72985909bc470236a6` |
| `mlp.down_proj.weight` | FP8 E4M3 `[6144,12288]` | `[12288,1]` | 75,497,472 | `f5ff5ccc9fe570d234860774ecd982d9b53664d25a49f96bf667a6ca732e1e16` |
| `mlp.down_proj.weight_scale_inv` | I32 `[6144,24]` | `[1,6144]` | 589,824 | `f00c4eb4debefb2062d4fec6557daf70892f14c2491827cdcf48e02317b7e426` |

I32 scale 是每 word 四个 UE8M0 指数字节的 packed 表示，不是 integer 数值 scale；它已经由 finalizer 做过 weight requantization、MN 广播和 packed layout。checkpoint 的原 FP32 block scales 不能直接交给这个 kernel；对 Package W 再 requantize 也会改变 operand。[DeepGEMM linear finalizer][dg-linear]、[weight post-process][fp8-utils]、[DG scale admission][dg-layout]

三项 v1 边界：[Adapter][adapter]

| Kernel ID 后缀 | 输入 | 输出 | Resident views |
|---|---|---|---|
| `fp8_attention_output.v1` | BF16 `[1,64,256]`，同物理 storage 可 view 为 `[1,16384]` | BF16 `[1,6144]` | o W/SF 两项 |
| `fp8_dense_swiglu.v1` | post-attention norm 后 BF16 `[1,6144]` | BF16 `[1,6144]` | gate/up W/SF、down W/SF 四项 |
| `lm_head_logits.v1` | final RMSNorm 后 BF16 `[1,6144]` | BF16 `[1,154880]`，309,760 B | BF16 head `[154880,6144]`，row-major，1,903,165,440 B |

LM-head 这一行是 Adapter/source 合约及旧 reference 的 dtype/shape 证据，不是上表那份 native global-operand comparison；新 head oracle 要明确补 Package range 与真实 head 参数 storage 的比较。

## 2. 三个 FP8 GEMM 共用的实际 source path

`RowParallelLinear`/`MergedColumnParallelLinear` → `Fp8LinearMethod.apply` → 所选 `DeepGemmFp8BlockScaledMMKernel` 的 `Fp8BlockScaledMMLinearKernel.apply_weights` → `QuantFP8` → `apply_block_scaled_mm` → `torch.ops.vllm.fp8_gemm_nt_op` → `vllm.utils.deep_gemm.fp8_gemm_nt` → native `fp8_fp4_gemm_nt`（`fp8_gemm_nt` 为 alias）。wrapper 分配 BF16 output；`apply_weights` 最后的 `.to(out_dtype)` 在此已是 BF16，不增加一次新的精度降低。三项均无 bias；TP1 且 `reduce_results=False`，没有附加 all-reduce。[FP8 method][fp8-method]、[block-scaled apply][block-mm]、[DG linear][dg-linear]、[DG wrapper][dg-wrapper]、[DG API][dg-api]

这条 kernel 家族与 finalized packed operands 相符，但新捕捉仍应读取 `quant_method.fp8_linear` 的实际类型、`use_deep_gemm_e8m0`、`use_triton` 和 QuantFP8 callable；不能仅看名称就绕开原 module，先用一个不同 provider 生成参考。

### Quant：必须保留 full TMA footprint

本 pin 的 UE8M0 group128 快路径为 `QuantFP8.forward_cuda` → `per_token_group_quant_fp8_packed_for_deepgemm` → `_C.per_token_group_fp8_quant_packed` → native `per_token_group_quant_8bit_packed_register_kernel<T,FP8,128,KX,RY>`。从 BF16 输入做 FP32 absmax（eps `1e-10`）、除448并下限截到 `1e-10`，用 FP32 exponent/mantissa **位运算向上取 power-of-two scale**，重建 reciprocal，乘、clamp到±448、转 E4M3。不是 routed Triton 的 `ceil(log2)`/`exp2` 实现。[QuantFP8][quant-class]、[packed Python allocator][fp8-utils]、[native packed quant][quant-cu]

M=1 的逻辑 scale shape `[1,P]`、strides `[1,4]`，`P=K/512`。源码 `torch.empty_strided` 的最小 storage span 为 `16P-12` B，而 Plugin 必须为 TMA 提供四完整行的 `16P` B：

| 消费 GEMM | K / groups / P | FP8 input B | 逻辑 scale B | 原视图最小 span B | 四行完整 TMA scale B |
|---|---|---:|---:|---:|---:|
| o-proj | 16384 / 128 / 32 | 16,384 | 128 | 500 | 512 |
| dense gate/up | 6144 / 48 / 12 | 6,144 | 48 | 180 | 192 |
| dense down | 12288 / 96 / 24 | 12,288 | 96 | 372 | 384 |

测量先保存原 module 真实 storage 元数据和范围内的原始字节，不能为了“full capture”越界读取。随后可按既有 QKV 的方式，单独分配完整零填充 scale backing、保留同一 logical view，调用原 native quantizer，对有效行/已定义 padding 做严格相等检查，并把这种 backing 扩大记为诊断布局差异，不冒充原 allocation。packed kernel 不写最后一个 pack 后的12 B；这些补齐字节由扩大的 backing 初始化。[native quant 的 `num_scale_elems`/bounds][quant-cu]、[QKV full-scale 测量先例][qkv-probe]

源码推导：这三种 K 的 KX=16、RY=1、block=128 threads，M=1 的 native grid 分别 `(4,8,1)`、`(4,3,1)`、`(4,6,1)`，动态 shared memory 0；这是待实测核对值。native quant 自己用 `cudaLaunchKernelEx` 的 ProgrammaticStreamSerialization attribute，不能把 Worker 的 **DeepGEMM** PDL=false 写成所有 kernel 的 PDL=false。[native launch][quant-cu]

### DeepGEMM：AB swap、scale admission、累加与舍入

SM12x API 对 `1<=m<=16`、contiguous-D、无 C accumulation 的纯 FP8 自动交换 AB。原物理 W 作为 kernel A，量化 activation 作为 kernel B；两者 K-major，W scale 成为 SFA，input scale 成为 SFB。I32 packed scales 的默认 recipe 是 `(1,1,128)`；正确 MN-major/TMA-aligned I32 走 layout check 后原样返回，不再分配 scale transform。有效 kernel 维度依次是 `(6144,1,16384)`、`(24576,1,6144)`、`(6144,1,12288)`，D 用 strided-store transpose 映射回原 `[1,N]`，`stride_cd_m=1`、`stride_cd_n=N`。[DG API][dg-api]、[recipe/stride checks][dg-layout-utils]、[DG implementation][dg-host]

kernel 入口家族是 `deep_gemm::sm120_fp8_fp4_gemm_1d1d_impl<...>`，纯 FP8 指令为 block-scaled `m16n8k32...f32.e4m3.e4m3.f32.ue8m0`，累加器 FP32。F1 的实际 strided epilogue 逐元素 `cd_dtype_t(accum)` 转 BF16；若 F>1，先写未窄化 FP32 `[split,m,n]`，reduce 按 split 0、1、…的 FP32 顺序相加，最后一次 BF16 store。不能把 BF16 partials 相加当成 split-K 等价实现。[device kernel][dg-device]、[MMA][dg-mma]、[split reduce][dg-reduce]

**有条件的源码结论，不是已测 recipe：**同 GB10 `num_sms=48`，候选 BM 为64/128，这三种 effective M 的 MN tile 数至少48，均满足 `num_mn_blocks >= num_sms/2`，所以 pinned heuristic 的 split-K 为1，没有 F2 scratch/reducer。必须捕捉 `get_num_sms()` 和实际 emitted source 来核对；尤其 BK 候选有64和128，stages/smem/entry 参数可能不同。不能照搬 QKV 的 BK128/F2，也不能把 q_b 的 BK64/10stages 直接扩宽。三种 effective M 都整除128，仍有 N=1 partial-N store；这不能替代完整 bounds/repeatability gate。[heuristic][dg-heuristic]

## 3. `fp8_attention_output`：最小补测与 wrapper

真实 native layer 来自 `vllm.models.deepseek_v32.nvidia.model.DeepseekV32DecoderLayer`，不是按旧 registry 类名猜；现有 `layer_load_probe` 明确创建它。`DeepseekV32Attention.forward` 分配 BF16 `[T,heads*v_head_dim]`，`_sparse_indexer_and_attn` 用 `torch.bmm(x,W_UV,out=out)` 写入该 storage，随后 `self.o_proj(output)[0]`。BF16 BMM 输出已经是一次明确舍入边界，不能把未舍入的 latent×W_UV FP32 accumulator 直接量化给 o-proj。[真实 loader][load-probe]、[attention forward/BMM/o-proj][attention]

已有 value BMM raw 的 shape `[64,1,256]`、strides `[256,16384,1]`、storage_offset=0、storage_bytes=32768。因为中间维度是1，其逻辑/物理 bytes 正好都与 `[1,16384]` 顺序一致；因此先以这条 SHA 绑定输入可离线准备 o-proj oracle，不必仅为了获得同一输入再执行 SparseMLA。Main 新 SparseMLA chain 结束时仍需证明其 value-BMM 输出与实际 o-proj 输入共享/等于同一正确 buffer，而非仅匹配维度。[BMM receipt][bmm-measure]、[attention source][attention]

准确缺失：原 o-proj pre/post-call BF16 bytes、input FP8、原与 full-footprint input scale、实际 backend/callables、DG emitted `kernel.cu`/cubin/编译命令与 options、grid/block/smem/entry/参数布局、五个 TMA descriptor 的已解析维度/stride/swizzle/OOB 类型、动态分配观测；若实际非F1则保留原 FP32 scratch，不能只看 final BF16。[现有 QKV capture 方法][qkv-probe]

最小 wrapper 路线：复用 `shared_m1_glue.cu` 的 **非 SwiGLU** `mirage_glm_shared_quantize_hidden_m1`（每 CTA 2048 输入，16384 对应 grid=8；已有源没有把非 SwiGLU 总 K 固定为2048），再 AOT 编译实测 o-proj 的 DG instantiation，输出直接写 caller BF16 output。分别验证 FP8 和完整512 B scales，不能把相同 glue 源当成此宽度已通过。F1 成立时，必需的独立量化区域合计16,896 B，仍需按所选 wrapper 的对齐/guard/生命周期布局冻结真正 node budget。[shared glue][shared-glue]、[qkv Plugin][qkv-plugin]

## 4. `fp8_dense_swiglu`：双舍入，不能替换为 routed glue

layer0 是 `DeepseekV2MLP(hidden=6144, intermediate=12288, hidden_act=silu, reduce_results=False)`；`MergedColumnParallelLinear` 的合并顺序为 gate(0)、up(1)。forward 是 gate/up projection → `SiluAndMul` → down projection。dense 输入来自 post-attention residual RMSNorm；返回值是 down 的 BF16 输出，residual 留给下一次/final norm，**不在 dense node 再做 residual add**。[decoder][decoder]、[MLP][mlp]、[load mapping][decoder]

应保持的数值边界：

```text
BF16 ffn_input
  -> native packed FP8 + UE8M0 quant
  -> gate/up FP32 MMA -> BF16 gate_up [1,24576]
  -> SiLU(gate) -> BF16 narrow
  -> multiply by BF16 up -> BF16 activation [1,12288]
  -> native packed FP8 + UE8M0 quant
  -> down FP32 MMA -> BF16 ffn_output [1,6144]
```

双 BF16 narrow 不只来自 Python eager 的 `F.silu(x[:d])*x[d:]`：pinned CUDA scalar `silu_kernel<T>` 返回 T，`compute` 再乘 up 后返回 T；packed `packed_silu_kernel` 先 `cast_to_packed<__nv_bfloat162>`，`packed_compute` 转 float2 乘 up 后再次 cast，底层使用 RN BF16 conversion。因此 fused CUDA activation 也不是“FP32 SiLU×up 后仅最后 narrow”。但相同舍入点不自动证明不同 provider/compiler 的 `expf` bytes 一致，仍观察实际 callable。[activation class][activation]、[CUDA activation][activation-cu]、[packed casts][vec-utils]

当前 eager/native-CUDA 路径源码预期 `silu_and_mul` → `act_and_mul_kernel<BF16,...act_first=true,use_vec=true,HAS_CLAMP=false,use_256b=false>`；T=1 不满足256-bit分支的 `num_tokens>128` 条件。该预测不能代替捕捉最终 mangled entry。CustomOp 若未启用会走 `forward_native`，所以应记录实际 custom-op dispatch，不能手动强切 reference provider。[CustomOp][custom-op]、[activation launch][activation-cu]

准确缺失的原始阶段：

- `ffn_input` BF16 12,288 B；gate/up quant FP8 6,144 B 与 full scales192 B。
- gate/up BF16 49,152 B，明确前12,288元素是 gate、后12,288元素是 up。
- `act_fn` 输出 BF16 24,576 B；down quant FP8 12,288 B 与 full scales384 B。
- down/MLP 输出 BF16 12,288 B；与同一 forward 的 layer0 returned `hidden` 比较，并确认 residual 未被 MLP 修改。
- 两个 GEMM 分别捕捉 DG recipe/cubin/launch/TMA/实际分配；activation 和两个 quant 分别捕捉 provider/entry/参数；如果没有原生 FP32 scratch，就如实记录“F1/未分配”，不为制造 partials 改原算术。

若 CUDA fused activation 不物化中间 BF16 SiLU，则不能把独立计算的 SiLU buffer 自称“原 forward 捕捉”；它只能是额外诊断，真实原 forward 可直接捕捉的是 gate_up 与最终 BF16 activation。[MLP][mlp]、[activation-cu][activation-cu]

最小 wrapper：复用 shared 的两段 Driver/AOT GEMM 与 packed-quant 语义，新增这两个真实 GEMM shape 的独立 instantiation；SwiGLU glue 需要 dense 宽度版本。现有 `quantize_shared_m1<true>` 把 **up 起点写死为2048**，仅把 grid 改成6会读错 gate/up。非 SwiGLU quant 的 grid3/6可复用；SwiGLU/quant 可沿用 shared 的双 BF16 narrow 算法并把 intermediate=12288 固定在模型后端，先用上述完整阶段逐字节证明，再决定是否融合/复用 scratch。不要复用 routed `_silu_mul_quant_fp8_packed_kernel`，不要在新 reference 里换 provider。[shared glue][shared-glue]、[shared oracle hooks][shared-tool]、[routed/native 差异既有记录][matrix]

独立、不 alias 的 baseline buffers 为 `6144 + 192 + 49152 + 24576 + 12288 + 384 = 92736` B，未计对齐或任何实测 DG scratch；这只是补测/容量分项，不是最终 v1 workspace 声明。复用或融合可以减少物化区域，但不能消除上述语义舍入点。已有 `SharedExpertWorkspaceLayout` / `_shared_fp8_workspace` 只为原 shared Plugin 定义，其 reserve/尾部不能直接照抄当 dense 已测预算。[shared workspace 实现][shared-executor]、[Adapter helper][adapter]

## 5. `lm_head_logits`：先捕捉真正的 head call

`DeepseekV32ForCausalLM` 继承 `DeepseekV2ForCausalLM`，后者构造 `ParallelLMHead(vocab_size,hidden_size,quant_config=...,prefix="lm_head")` 与默认 `LogitsProcessor(vocab_size)`；`compute_logits` 调用 processor。`Fp8Config.get_quant_method` 对 `LinearBase`/`RoutedExperts` 分支处理，而 `ParallelLMHead` 继承 `VocabParallelEmbedding`，此处回退 `UnquantizedEmbeddingMethod`。其 BF16 weight 不是 FP8 linear 的 finalized scale 路径。[causal LM][causal-lm]、[Fp8Config][fp8-method]、[embedding/head][head]

当实际 `head_dtype` 等于 BF16 hidden dtype，`LogitsProcessor._apply_head` → `UnquantizedEmbeddingMethod.apply` →（batch-invariant=false，CUDA 非ROCm/CPU）`dispatch_unquantized_gemm` → `default_unquantized_gemm` → `torch.nn.functional.linear(x,weight,None)`。默认 scale=1、soft_cap=None；TP1 不 gather；最终截取原 vocab。默认 vocab pad64，而154880已整除64，所以无 LoRA/附加 embedding、TP1时 source 预期 head `[154880,6144]` 不增 padding；仍应实测 `num_embeddings_padded`、参数 strides/storage 和 processor 字段。[head][head]、[unquantized dispatch][linear-utils]、[processor][logits]

`ModelConfig.head_dtype` 对正常生成默认返回 model dtype；显式 float32 override 是另一条 `torch.mm(...,out_dtype=float32)` 路径，不属于这里的参考。旧 full reference 已观察 BF16 logits，但当前 head oracle 仍必须记录有效 head_dtype。GLM52 low-latency patch仅 SM10.3、BF16才启用，在 GB10 SM12.1 无法作为此调用的 skinny-GEMM 依据。[head dtype][head-dtype]、[GLM52 guard][skinny]

从此 vLLM 源码只能追到 `F.linear`，**不能判定这个形状最终调用 cuBLAS GEMM、cuBLASLt、其他公共 BLAS entry 或特定 device kernel**。本机指定两棵源树不包含与 installed Torch git revision 已绑定的 ATen 实现；已有 KW/latent BMM 的 API/算法不提供这个形状的结论。BF16 D 是已确定的数值边界，内部 reduction/compute/math mode 仍应捕捉，不从 `highest` 推导成“强制 FP32 全精度归约”。[F.linear owner][linear-utils]、[旧 head 结果][full-reference]

最小 oracle 路线：复用 `_finish_logits` 的 `ParallelLMHead`/weight loader/process-after-load/`LogitsProcessor` 构造流程，只加载 global head 与所需 norm，不创建全78层 model；在同 frozen Worker profile 中喂给准确的 BF16 final-hidden。prefix-layer0 的最终 norm输入应来自 Main 的完整 layer0 chain，不用旧全模型 normalized hidden 冒充新 prefix 的结果。可先用绑定的 frozen BF16 input 独立测 head，再把真实 prefix input 接入同一 gate。[原 finalizer][finalizer]

必须保存：

- head Parameter 与 `resident.lm_head.weight` 的 source/Package FD/range/shape/stride/storage/SHA 比较；FP8 quant-method 不得插入此 head。
- 原 `_apply_head`/`F.linear` 输入 BF16 12,288 B、公共 head 原始结果、processor 截取后完整 BF16 logits 309,760 B，及真实 `torch.argmax` I64。全部 logits 相等是 gate，不能用 Top-10/相同 greedy ID 代替。
- 实际 quant_method、head_dtype、bias、scale/soft_cap、TP/vocab padding；`torch.version.git_version` 与 loaded CUDA/BLAS library 的版本/SHA。
- 在精确 `LogitsProcessor` 调用 envelope 中捕捉真实公共 API/原始日志：operation/transposes、m/n/k、dtype、lda/ldb/ldc、alpha/beta、computeType、mathMode、pointerMode、algorithm（若有）、stream、workspace pointer/bytes 和必要的 Lt descriptor/epilogue。没观察到的字段写未知；allocator peak/configured workspace 不能替代 algorithm requirement。

最小 native wrapper 是**测到什么公共 native entry 就 link 那个 entry**：可复用 KW/latent BMM 的 handle/context ownership、caller stream 上先 `cublasSetStream` 再 `cublasSetWorkspace`、activation 预加载/预分配和 borrowed workspace 生命周期边界，但不复制其操作 flags、32 MiB 数值或 batched 调用。若实际不是预期公共 BLAS path，应据真实捕捉重新界定 wrapper，不能强切参考到某个更方便的 BLAS provider。现有 token_io 仅暴露 embedding/greedy_argmax，不含 LM-head GEMM；argmax可在 logits 完整等价后复用。[KW probe][kw-probe]、[latent Plugin][bmm-plugin]、[token_io Plugin][token-io]

## 6. 给 Main 的最小新增采样清单

1. 不重复捕捉 W/SF finalization；从已验证 Package FD 原样绑定六个 view。o 输入先复用 `736a7069…` value-BMM raw，新的 chain 再闭合两节点之间的真实值/布局。
2. 同一原 native layer forward 中只加有界 o-proj、gate_up、activation、down 边界 hook，保存上述原始 BF16/FP8/scales；记录 hook/同步的 perturbation，不把 observer-run 称为 unhooked chain。随后用这些 frozen 原输入与同一 Package operand 单独取得三个 DG JIT 闭包，避免 SparseMLA/其他层的 JIT 混入归属。
3. 每个 DG capture 独立保存源/生成 `kernel.cu`、实际 loaded cubin、真实编译 command/compiler/includes、num_sms/tc_util/PDL、launch attrs、五个 TMA 参数和 split-K。复用 `qkv_a_probe.py` 的方法，不把其针对2624/F2的硬编码 allocator/call检验直接用于新 F1 形状。
4. 当前已接受的 QKV/q_b build-only header override 可复用其 provenance/attester 路线：base `21b18f54…`、effective `e54e8278…` 分开记录，不冒充原 header。已过长门只覆盖既有 QKV/q_b 形状；新三个 GEMM 仍需自己的 build/numerics/device gates。本任务不提出或实现新同步变体。[formal stage-release receipt][stage-release]
5. 独立 head call 的 BLAS source/log/capture gate 完成前不冻结其 workspace/entry。全程保持同一 image/driver/runtime/NVCC与数值 reference，不更换 precision/provider，不以 memory-tool leak 或零错误日志代替完整输出与重复性证明。

## 主要源码指纹与引用

上游 URL 都固定到上述 revision；本轮读取的是本地对应内容，未联网拉取新版本。下列 SHA 是本次 `shasum -a 256` 直接读取值，方便新离线 capture 对 installed source 做追加绑定，不构成 installed DSO/device-code 等价证明。

| 源（完整路径见链接） | SHA-256 |
|---|---|
| vLLM attention.py | `1f79c44a58e60bc15e00ba57790e1e4a1853df3cf03b39067e8b51e004bf9e52` |
| vLLM deepseek_v32/nvidia/model.py | `e3b329da4d411ae9ef54043a3a664dc5defef1271a9aae4ff77267165a9e8574` |
| vLLM deepseek_v2.py | `58d8916458de7c6f73b40bfef9d2f57bdd6fa0fb79be9e269331af6e66149fe2` |
| vLLM activation.py | `157cb7610fba4237350daf7ec3b58c34c7f3fb38de8ff7b9e55584a69ca475c3` |
| vLLM activation_kernels.cu | `4b9339f37553bc6f1f369a2c4b2a2222536f638e73b61c9d5bda87d3a4e478d7` |
| vLLM packed quant CUDA | `1ad4e18b627643a32108a40219e21e7fd517aee5ff82f04f3ff7e5e282f34105` |
| vLLM logits_processor.py | `46c9e079b5428e8d6a0140042c827206ce4b50050b515ebe8cf8f65c6e96da89` |
| vLLM vocab_parallel_embedding.py | `b3e8a07296607153424b4b7ca5f75f00dcec1bce0f49e54b5eff6262fdf80201` |
| vLLM layers/utils.py | `2ef004bf7b04faecd471b701fb9a9911e729f135f5a459269e752e306f53a8a1` |
| DeepGEMM csrc/apis/gemm.hpp | `37979be10a3ac6dc2caf81f6b0959a4d148a4d82de6f24a839690d0091eb6a3a` |
| DeepGEMM SM120 host implementation | `0ff0f7afd92db27634296337ab1191fab47acbbfbfa615bfbdcc6d043f5d389c` |
| DeepGEMM SM120 heuristic | `8b9254d2c6d500c9854a793868c886f77de5edfaa06fb19947c7b9ddee103af9` |
| DeepGEMM original SM120 device header | `21b18f54b16fdc4903638471ffc7c6185b52d94de3006e984d70749a979d4aef` |
| DeepGEMM SM120 MMA | `252a7b126f15f91274617179591266d5a39fc910d6dc127cc8be5e5d42084734` |

[adapter]: ../../src/mirage/adapters/glm_moe_dsa_plan.py
[matrix]: native-kernel-decision-matrix.md
[operands]: ../../reports/glm53-753b-plan-review/prefix0-reader-closed-new-package-oracle.json
[inventory]: ../../reports/glm53-753b-operation-inventory.json
[profile]: ../../runtime/experiments/glm_moe_dsa/reference_profile.py
[worker]: ../../reports/glm53-753b-plan-review/worker-bf16-qualification.json
[bmm-measure]: ../../reports/glm53-753b-plan-review/latent-bmm-measurement.json
[bmm-native]: ../../reports/glm53-753b-plan-review/latent-bmm-plugin-native-release.json
[sequence]: ../../runtime/experiments/glm_moe_dsa/sequence_reference.py
[sequence-audit]: ../../reports/glm53-753b-plan-review/sequence-raw-review.py
[shared-oracle]: ../../reports/glm53-753b-plan-review/shared-oracle.json
[shared-comparison]: ../../reports/glm53-753b-plan-review/shared-comparison.json
[full-reference]: ../../reports/glm53-753b-full-reference.json
[finalizer-equality]: ../../reports/glm53-753b-full-reference-finalizer-equivalence.json
[load-probe]: ../../runtime/experiments/glm_moe_dsa/layer_load_probe.py
[qkv-probe]: ../../runtime/experiments/glm_moe_dsa/qkv_a_probe.py
[qkv-plugin]: ../../runtime/backends/glm_moe_dsa_resident/qkv_a/src/plugin.cpp
[shared-glue]: ../../runtime/backends/glm_moe_dsa_resident/cuda/shared_m1_glue.cu
[shared-tool]: ../../runtime/backends/glm_moe_dsa_resident/tools/shared_m1_oracle.py
[shared-executor]: ../../runtime/backends/glm_moe_dsa_resident/src/shared_executor.cpp
[finalizer]: ../../runtime/experiments/glm_moe_dsa/full_model_reference.py
[kw-probe]: ../../runtime/experiments/glm_moe_dsa/kw_probe.py
[bmm-plugin]: ../../runtime/backends/glm_moe_dsa_resident/latent_bmm/src/plugin.cpp
[token-io]: ../../runtime/backends/glm_moe_dsa_resident/token_io/src/plugin.cpp
[stage-release]: ../../reports/glm53-753b-plan-review/stage-release-formal-native-review.json
[attention]: https://github.com/vllm-project/vllm/blob/487ecf187d3dfe74d2cf6119a92881dba403c219/vllm/models/deepseek_v32/attention.py#L308-L531
[decoder]: https://github.com/vllm-project/vllm/blob/487ecf187d3dfe74d2cf6119a92881dba403c219/vllm/models/deepseek_v32/nvidia/model.py
[mlp]: https://github.com/vllm-project/vllm/blob/487ecf187d3dfe74d2cf6119a92881dba403c219/vllm/model_executor/models/deepseek_v2.py#L232-L276
[causal-lm]: https://github.com/vllm-project/vllm/blob/487ecf187d3dfe74d2cf6119a92881dba403c219/vllm/model_executor/models/deepseek_v2.py#L1794-L1904
[fp8-method]: https://github.com/vllm-project/vllm/blob/487ecf187d3dfe74d2cf6119a92881dba403c219/vllm/model_executor/layers/quantization/fp8.py
[block-mm]: https://github.com/vllm-project/vllm/blob/487ecf187d3dfe74d2cf6119a92881dba403c219/vllm/model_executor/kernels/linear/scaled_mm/BlockScaledMMLinearKernel.py#L98-L147
[dg-linear]: https://github.com/vllm-project/vllm/blob/487ecf187d3dfe74d2cf6119a92881dba403c219/vllm/model_executor/kernels/linear/scaled_mm/deep_gemm.py
[dg-wrapper]: https://github.com/vllm-project/vllm/blob/487ecf187d3dfe74d2cf6119a92881dba403c219/vllm/utils/deep_gemm.py#L460-L469
[quant-class]: https://github.com/vllm-project/vllm/blob/487ecf187d3dfe74d2cf6119a92881dba403c219/vllm/model_executor/layers/quantization/input_quant_fp8.py#L84-L119
[fp8-utils]: https://github.com/vllm-project/vllm/blob/487ecf187d3dfe74d2cf6119a92881dba403c219/vllm/model_executor/layers/quantization/utils/fp8_utils.py
[quant-cu]: https://github.com/vllm-project/vllm/blob/487ecf187d3dfe74d2cf6119a92881dba403c219/csrc/libtorch_stable/quantization/w8a8/fp8/per_token_group_quant.cu#L292-L612
[custom-op]: https://github.com/vllm-project/vllm/blob/487ecf187d3dfe74d2cf6119a92881dba403c219/vllm/model_executor/custom_op.py#L174-L220
[activation]: https://github.com/vllm-project/vllm/blob/487ecf187d3dfe74d2cf6119a92881dba403c219/vllm/model_executor/layers/activation.py#L111-L144
[activation-cu]: https://github.com/vllm-project/vllm/blob/487ecf187d3dfe74d2cf6119a92881dba403c219/csrc/libtorch_stable/activation_kernels.cu#L20-L296
[vec-utils]: https://github.com/vllm-project/vllm/blob/487ecf187d3dfe74d2cf6119a92881dba403c219/csrc/libtorch_stable/cuda_vec_utils.cuh#L330-L350
[head]: https://github.com/vllm-project/vllm/blob/487ecf187d3dfe74d2cf6119a92881dba403c219/vllm/model_executor/layers/vocab_parallel_embedding.py
[linear-utils]: https://github.com/vllm-project/vllm/blob/487ecf187d3dfe74d2cf6119a92881dba403c219/vllm/model_executor/layers/utils.py
[logits]: https://github.com/vllm-project/vllm/blob/487ecf187d3dfe74d2cf6119a92881dba403c219/vllm/model_executor/layers/logits_processor.py#L34-L153
[head-dtype]: https://github.com/vllm-project/vllm/blob/487ecf187d3dfe74d2cf6119a92881dba403c219/vllm/config/model.py#L2311-L2332
[skinny]: https://github.com/vllm-project/vllm/blob/487ecf187d3dfe74d2cf6119a92881dba403c219/vllm/models/deepseek_v32/nvidia/glm52_low_latency_gemm.py#L175-L181
[dg-api]: https://github.com/deepseek-ai/DeepGEMM/blob/8b1392b978f5a03c828dd1711090d7fb50958b8a/csrc/apis/gemm.hpp
[dg-layout]: https://github.com/deepseek-ai/DeepGEMM/blob/8b1392b978f5a03c828dd1711090d7fb50958b8a/csrc/apis/layout.hpp#L14-L59
[dg-layout-utils]: https://github.com/deepseek-ai/DeepGEMM/blob/8b1392b978f5a03c828dd1711090d7fb50958b8a/csrc/utils/layout.hpp#L75-L126
[dg-host]: https://github.com/deepseek-ai/DeepGEMM/blob/8b1392b978f5a03c828dd1711090d7fb50958b8a/csrc/jit_kernels/impls/sm120_fp8_fp4_gemm_1d1d.hpp#L186-L291
[dg-device]: https://github.com/deepseek-ai/DeepGEMM/blob/8b1392b978f5a03c828dd1711090d7fb50958b8a/deep_gemm/include/deep_gemm/impls/sm120_fp8_fp4_gemm_1d1d.cuh
[dg-heuristic]: https://github.com/deepseek-ai/DeepGEMM/blob/8b1392b978f5a03c828dd1711090d7fb50958b8a/csrc/jit_kernels/heuristics/sm120.hpp
[dg-mma]: https://github.com/deepseek-ai/DeepGEMM/blob/8b1392b978f5a03c828dd1711090d7fb50958b8a/deep_gemm/include/deep_gemm/mma/sm120.cuh#L27-L58
[dg-reduce]: https://github.com/deepseek-ai/DeepGEMM/blob/8b1392b978f5a03c828dd1711090d7fb50958b8a/deep_gemm/include/deep_gemm/impls/sm120_split_k_reduce.cuh
