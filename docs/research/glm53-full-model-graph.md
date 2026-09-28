# GLM-5.3-Flash Full-model Exact Mode：上游源码图谱

> 核查日期：2026-09-03  
> Target：`zai-org/GLM-5.3-Flash`  
> Target revision：`03eb5366286afd40d2221b1d9c63a6dd1ba4832e`  
> 范围：text-only、batch 1、greedy base generation、speculative decoding off  
> 用途：Mirage Full-model Exact Mode R0 的 Adapter、Resident Package、Kernel
> inventory 与 reference capture 输入；不是性能结论。

## 结论先行

固定 Target 的 base-text graph 是一个 45 层、4 路 mHC residual-stream 的 hybrid
decoder：34 层 KDA linear attention、11 层 NoPE DSA/MLA；MLP 侧前 3 层是 dense，
后 42 层是 288 routed Experts、Top-8 加 1 个 always-on shared Expert。配置直接给出
这些维度与逐层类型（[固定 config：attention layout](https://huggingface.co/zai-org/GLM-5.3-Flash/blob/03eb5366286afd40d2221b1d9c63a6dd1ba4832e/config.json#L79-L180)、
[固定 config：MLP/MoE layout](https://huggingface.co/zai-org/GLM-5.3-Flash/blob/03eb5366286afd40d2221b1d9c63a6dd1ba4832e/config.json#L181-L259)）。

在本文冻结的 base-generation variant 中，完整路径是：

```text
token IDs
  -> BF16 embedding
  -> expand to four mHC residual streams
  -> decoder layers 0..44
       -> mHC-attention pre/collapse
       -> RMSNorm
       -> KDA, or NoPE DSA/MLA + indexer
       -> mHC attention post/combine
       -> mHC-FFN pre/collapse
       -> RMSNorm
       -> dense MLP, or exact Router -> routed Experts + shared Expert
       -> mHC FFN post/combine
  -> mean four streams
  -> final RMSNorm
  -> untied LM head
  -> logits
  -> deterministic argmax
```

Transformers 当前的官方实现确实只构造 `num_hidden_layers` 个 layer、把 embedding
扩成四路、循环 base layers，再 mean-contract 和 final norm（[Transformers
`Glm5NextTextModel`](https://github.com/huggingface/transformers/blob/a8d5f2c845471633cf744c86be66bf888b8d6a37/src/transformers/models/glm5_next/modeling_glm5_next.py#L1407-L1494)）；
vLLM 的 GLM5Next 实现也只用 `config.num_hidden_layers` 构造和执行 base model，最后
RMSNorm、LM head 和 logits processor（[vLLM model build/forward](https://github.com/vllm-project/vllm/blob/4500c80c080328dfe62435d083f4063e00d987df/vllm/models/glm5next/nvidia/model.py#L578-L704)、
[vLLM causal LM/logits](https://github.com/vllm-project/vllm/blob/4500c80c080328dfe62435d083f4063e00d987df/vllm/models/glm5next/nvidia/model.py#L867-L951)）。

对 62 个固定 safetensors shard 的 header 做完整枚举后，76,108 个 tensor、
`328,326,771,576` bytes 可以无重叠地精确分为：

| R0 分类 | tensor 数 | checkpoint payload bytes | base-text 是否执行 |
|---|---:|---:|---|
| `resident-required` | 1,425 | 15,225,993,464 | 是 |
| `routed-expert` | 72,576 | 304,480,124,928 | 是，按需 materialize |
| `optional-excluded:mtp` | 1,760 | 7,493,399,168 | 否，spec off |
| `optional-excluded:vision` | 347 | 1,127,254,016 | 否，text-only |
| **合计** | **76,108** | **328,326,771,576** | 精确覆盖 |

总字节数来自固定 checkpoint index（[index metadata](https://huggingface.co/zai-org/GLM-5.3-Flash/blob/03eb5366286afd40d2221b1d9c63a6dd1ba4832e/model.safetensors.index.json#L1-L5)）；
各分区数值由同一 immutable revision 的 62 个 shard header 逐 tensor 读取
`dtype × shape` 后求和，而不是从 Runtime 常量倒推。后文给出 MTP 与 Vision
不可达的两条独立源码证据链。

最重要的实现约束有三项：

1. 文本 attention **没有 RoPE 维度**：`qk_rope_head_dim=0` 且
   `mla_use_nope=true`；position 仍用于 causal/index/cache addressing，不能连同
   RoPE 一起删除（[固定 config](https://huggingface.co/zai-org/GLM-5.3-Flash/blob/03eb5366286afd40d2221b1d9c63a6dd1ba4832e/config.json#L181-L183)、
   [head dimensions](https://huggingface.co/zai-org/GLM-5.3-Flash/blob/03eb5366286afd40d2221b1d9c63a6dd1ba4832e/config.json#L245-L258)）。
2. Router 的权威路径是 FP32 logits/sigmoid/selection，不是 BF16 gate weight 的
   storage dtype；correction bias 只改 selection，最终权重从未加 bias 的 sigmoid
   score gather、归一化后乘 2.5（[Transformers router](https://github.com/huggingface/transformers/blob/a8d5f2c845471633cf744c86be66bf888b8d6a37/src/transformers/models/glm5_next/modeling_glm5_next.py#L144-L182)）。
3. checkpoint dtype 不能直接当作可运行 reference 的 resident dtype。当前 vLLM
   支持代码会把若干 DSA FP8 projection 解量化成 BF16，并把 mHC/KDA 的部分
   operand 提升成 FP32（[vLLM FP8 attention load transform](https://github.com/vllm-project/vllm/blob/4500c80c080328dfe62435d083f4063e00d987df/vllm/models/glm5next/nvidia/model.py#L1066-L1196)、
   [vLLM KDA resident dtype choices](https://github.com/vllm-project/vllm/blob/4500c80c080328dfe62435d083f4063e00d987df/vllm/models/glm5next/nvidia/kda.py#L155-L261)）。

## 证据版本与权威边界

| 证据 | 固定点 | 本文如何使用 |
|---|---|---|
| Target repository | [`03eb5366`](https://huggingface.co/zai-org/GLM-5.3-Flash/tree/03eb5366286afd40d2221b1d9c63a6dd1ba4832e) | 配置、tokenizer、chat template、checkpoint index 与 shard headers 的唯一权威来源 |
| Transformers config 声明 | Target 写的是 `transformers_version: 5.16.0`（[config L287-L290](https://huggingface.co/zai-org/GLM-5.3-Flash/blob/03eb5366286afd40d2221b1d9c63a6dd1ba4832e/config.json#L287-L290)） | 只记录发布声明 |
| Transformers v5.16.0 | [`93d1bcfb`](https://github.com/huggingface/transformers/tree/93d1bcfbd2af5798e2f66bf7955e31a537902b64/src/transformers/models) | 该 release tree 没有 `glm5_next`，因此**不能**作为此 Target 的可运行 reference |
| Transformers current implementation | [`a8d5f2c8`](https://github.com/huggingface/transformers/tree/a8d5f2c845471633cf744c86be66bf888b8d6a37/src/transformers/models/glm5_next) | 只用作官方数学语义交叉核对；它晚于 Target revision，不能替代运行镜像 pin |
| 实际实验 image | `ghcr.io/miaai-lab/glm-5.3-flash-2x-dgx-sparks:exl3`，local image ID `sha256:6d19...`，镜像内 `vllm.__version__ = 0.1.dev20051+g487ecf187`（[上游项目](https://github.com/MiaAI-Lab/GLM-5.3-Flash-2x-DGX-Sparks)） | image 没有 registry digest，build commit label 是 `unknown`。版本短 SHA 可解析为公开 commit [`487ecf187d3dfe74d2cf6119a92881dba403c219`](https://github.com/vllm-project/vllm/tree/487ecf187d3dfe74d2cf6119a92881dba403c219/vllm/models/glm5next)，但镜像源码不是该 commit 的干净 tree；R0 reference 必须绑定 local image ID、导出源码和 native artifacts |
| vLLM current `main` | [`ee17d0d8`](https://github.com/vllm-project/vllm/tree/ee17d0d869203ef9a35ad73358a4987bba14b1fc/vllm/models) | 核查时的官方 `main` 仍无 `vllm/models/glm5next`；因此实验镜像是 pre-merge/custom build，不能用当时 `main` 的 generic path 代替 |
| vLLM 官方公开支持代码 | PR [#53906](https://github.com/vllm-project/vllm/pull/53906)，本文行级引用 pin 到 head [`4500c80c`](https://github.com/vllm-project/vllm/tree/4500c80c080328dfe62435d083f4063e00d987df/vllm/models/glm5next) | 用于公开、line-stable 的实现语义与 kernel/layout inventory；它仍是未合并 PR，且不能假装与 `g487ecf187` 字节相同 |

固定 Target repo 不含 `modeling_glm5_next.py` 或其他 custom modeling Python 文件；
它只通过 `architectures = Glm5NextForConditionalGeneration` 指向外部实现（[固定
config L1-L8](https://huggingface.co/zai-org/GLM-5.3-Flash/blob/03eb5366286afd40d2221b1d9c63a6dd1ba4832e/config.json#L1-L8)）。
因此，R0 不能把“Target revision 已固定”误写成“执行代码也已固定”。当前已经从
实际镜像导出以下 9 个 Python 文件并把逐文件 SHA-256 写入 machine inventory：

```text
vllm/models/glm5next/__init__.py
vllm/models/glm5next/nvidia/model.py
vllm/models/glm5next/nvidia/attention.py
vllm/models/glm5next/nvidia/kda.py
vllm/models/glm5next/nvidia/mtp.py
vllm/models/glm5next/nvidia/multimodal.py
vllm/models/glm5next/nvidia/ops/fused_eh_norm.py
vllm/models/glm5next/nvidia/ops/kpool_compress.py
vllm/transformers_utils/configs/glm5_next.py
```

导出树的 canonical hash 是
`c21ebb2d45e4b57fc3c6fdbced9bae958dbfe0f9f0e629c2cb4996262deedb71`。
其中 7/9 个文件与公开 `487ecf187...` commit 逐字节一致，两个镜像局部改动是：

- `nvidia/model.py` 增加 Eagle3 interfaces/aux hidden-state capture，并把 base DSA
  top-k buffer 的逻辑宽度从 `topk + kpool - 1` 改为 `topk`；
- `nvidia/mtp.py` 同样把 MTP DSA top-k buffer 的逻辑宽度改为 `topk`。MTP 在本
  graph variant 中不可达，但差异仍必须记录。

所以 `487ecf187...` 只是可验证的 provenance base，不能替代镜像源码 hash。正式
生成 reference 前还必须归档 loaded CUDA/Triton/FlashInfer/DeepGEMM artifacts、
版本和 launch flags，并把它们写进 reference receipt。

这不是文档洁癖：公开 PR 在配置 alias、NoPE、kpool、MTP 和 load transform 上仍在
快速修改；其 config adapter 明确把 checkpoint 的 `num_experts_per_tok`、
`norm_topk_prob`、`hc_mult`、`hc_sinkhorn_iters`、`mla_use_nope` 与嵌套
`linear_attn_config` 映射到执行字段（[vLLM config mapping](https://github.com/vllm-project/vllm/blob/4500c80c080328dfe62435d083f4063e00d987df/vllm/transformers_utils/configs/glm5_next.py#L88-L111)）。

## Tokenizer 与输入边界

本 milestone 的 online `ModelRuntime` 接受 token IDs；tokenization 和 chat rendering
在边界外，但 reference 必须固定它们。Tokenizer 声明 left padding、
`model_max_length=1,048,576`，pad/eos 都是 `<|endoftext|>`（[固定
tokenizer config](https://huggingface.co/zai-org/GLM-5.3-Flash/blob/03eb5366286afd40d2221b1d9c63a6dd1ba4832e/tokenizer_config.json#L1-L32)）；
实际 vocabulary/merge/added-token ID 来自 immutable
[`tokenizer.json`](https://huggingface.co/zai-org/GLM-5.3-Flash/blob/03eb5366286afd40d2221b1d9c63a6dd1ba4832e/tokenizer.json)。

Chat template 不是普通的 role 拼接：它以 `[gMASK]<sop>` 开始，默认注入
`Reasoning Effort: Max`，把 tool schema/tool results 编码成指定 XML，并在 generation
prompt 末尾写 `<|assistant|><think>`（[template prefix/tools](https://huggingface.co/zai-org/GLM-5.3-Flash/blob/03eb5366286afd40d2221b1d9c63a6dd1ba4832e/chat_template.jinja#L1-L50)、
[message rendering](https://huggingface.co/zai-org/GLM-5.3-Flash/blob/03eb5366286afd40d2221b1d9c63a6dd1ba4832e/chat_template.jinja#L132-L167)、
[generation suffix](https://huggingface.co/zai-org/GLM-5.3-Flash/blob/03eb5366286afd40d2221b1d9c63a6dd1ba4832e/chat_template.jinja#L251-L256)）。
因此 reference artifact 的权威输入应是**最终 token ID 数组**；prompt text、template
kwargs 与 tokenizer hashes 只作为可复现元数据。

Greedy R0 不采用 checkpoint 的 `top_p=0.95` sampling default；停止 token 必须仍固定为
`154820/154827/154829`（[generation config](https://huggingface.co/zai-org/GLM-5.3-Flash/blob/03eb5366286afd40d2221b1d9c63a6dd1ba4832e/generation_config.json#L1-L11)）。

## 逐层 topology

### Base 45 层

| layer IDs | attention | FFN | 层数 |
|---|---|---|---:|
| `0,1,2` | KDA linear attention | dense MLP，`intermediate=12288` | 3 |
| `3,7,11,15,19,23,27,31,35,39,43` | DSA sparse MLA | MoE | 11 |
| `4,5,6,8,9,10,12,13,14,16,17,18,20,21,22,24,25,26,28,29,30,32,33,34,36,37,38,40,41,42,44` | KDA linear attention | MoE | 31 |

`layer_types` 和它旁边的 `kda_layers/full_attn_layers` 都给出同一个 34/11 分布
（[固定 config L79-L180](https://huggingface.co/zai-org/GLM-5.3-Flash/blob/03eb5366286afd40d2221b1d9c63a6dd1ba4832e/config.json#L79-L180)）；
`mlp_layer_types` 则明确列出 3 dense + 42 sparse（[固定 config L184-L230](https://huggingface.co/zai-org/GLM-5.3-Flash/blob/03eb5366286afd40d2221b1d9c63a6dd1ba4832e/config.json#L184-L230)）。
这不是依赖 `first_k_dense_replace` 推断的弱结论；两个 explicit per-layer arrays 是
Adapter 编译时应校验的权威输入。

每个 sparse layer 有 288 routed Experts，每 token 选 8 个，另有 1 shared Expert；
因此 base graph 有 `42 × 288 = 12,096` 个 routed Expert Blocks（[固定 config
L232-L242](https://huggingface.co/zai-org/GLM-5.3-Flash/blob/03eb5366286afd40d2221b1d9c63a6dd1ba4832e/config.json#L232-L242)）。

### Layer index 45 不是第 46 个 base layer

checkpoint 另含 `model.language_model.layers.45.*`，而 config 同时声明
`num_hidden_layers=45`、`num_nextn_predict_layers=1`（[固定 config L238-L243](https://huggingface.co/zai-org/GLM-5.3-Flash/blob/03eb5366286afd40d2221b1d9c63a6dd1ba4832e/config.json#L238-L243)、
[checkpoint index 的 layer 45 开头](https://huggingface.co/zai-org/GLM-5.3-Flash/blob/03eb5366286afd40d2221b1d9c63a6dd1ba4832e/model.safetensors.index.json#L6-L18)）。
它是独立 MTP/draft branch，不属于 base layer `0..44`；不可把它计成第 46 个
resident decoder layer。

## 完整 base-generation forward 图

### 1. Embedding、mHC 和 layer shell

输入 embedding 是 `[B,S,4096]` BF16；base model 把它扩成
`[B,S,4,4096]`。每个 decoder layer 在 attention 与 FFN site 各运行一次 mHC：

```text
X[4 streams]
  -> unweighted RMSNorm(flatten 4*4096, FP32 math)
  -> F.linear(fn)
  -> split pre[4], post[4], comb[4,4]
  -> sigmoid(pre/post), softmax + 20-step Sinkhorn(comb)
  -> collapse(pre, X) -> RMSNorm -> sublayer
  -> post * sublayer_output + comb^T @ X
```

mHC 的参数形状、pre/post/comb 公式、FP32 `fn` compute 与 20 次 Sinkhorn 都在官方
实现中直接可见（[mHC definition/forward](https://github.com/huggingface/transformers/blob/a8d5f2c845471633cf744c86be66bf888b8d6a37/src/transformers/models/glm5_next/modeling_glm5_next.py#L218-L294)）；
decoder layer 对 attention、FFN 各应用一次，并分别执行 post/combine（[decoder
forward](https://github.com/huggingface/transformers/blob/a8d5f2c845471633cf744c86be66bf888b8d6a37/src/transformers/models/glm5_next/modeling_glm5_next.py#L1259-L1329)）。
vLLM 对同一图使用 `hc_pre`、跨 site/layer 的 fused post-pre、最后一层 post+contract，
这是 launch fusion，不是数学图删减（[vLLM decoder forward](https://github.com/vllm-project/vllm/blob/4500c80c080328dfe62435d083f4063e00d987df/vllm/models/glm5next/nvidia/model.py#L406-L511)）。

最终四路并非 learned weighted head，而是简单 mean，再做 RMSNorm；Transformers 的
`Glm5NextTextHyperHead` 明确返回 `mean(dim=2)`（[source](https://github.com/huggingface/transformers/blob/a8d5f2c845471633cf744c86be66bf888b8d6a37/src/transformers/models/glm5_next/modeling_glm5_next.py#L297-L301)）。

### 2. KDA linear attention（34 层）

对 mHC collapse 后且 RMS-normalized 的 `x:[B,S,4096]`：

```text
q,k,v = three 4096 -> 8192 projections
concat(q,k,v) -> depthwise causal conv1d(kernel=4) -> SiLU
reshape each to [B,S,64,128]

g = -5 * sigmoid(exp(A_log) * (f_b(f_a(x)) + dt_bias))
beta = sigmoid(b_proj(x))
q,k = L2-normalize; q *= 1/sqrt(128)

for each token:
  state = state * exp(g)
  recalled_v = sum(state * k)
  delta = (v - recalled_v) * beta
  state += k outer delta
  y = q @ state

gate = g_b(g_a(x))
y = gated-RMSNorm(y, sigmoid(gate))
out = o_proj(flatten(y))
```

Projection、depthwise conv、single-token recurrent 与 multi-token chunk 分支，以及
final gated norm/o-proj 都由官方 modeling 直接定义（[KDA module](https://github.com/huggingface/transformers/blob/a8d5f2c845471633cf744c86be66bf888b8d6a37/src/transformers/models/glm5_next/modeling_glm5_next.py#L584-L733)）；
recurrent fallback 明确把 `q/k/v/g/beta` 与 recurrent state 转成 FP32 再更新
（[KDA recurrence](https://github.com/huggingface/transformers/blob/a8d5f2c845471633cf744c86be66bf888b8d6a37/src/transformers/models/glm5_next/modeling_glm5_next.py#L427-L478)），
forget gate 的 bounded-sigmoid 公式来自 [L304-L334](https://github.com/huggingface/transformers/blob/a8d5f2c845471633cf744c86be66bf888b8d6a37/src/transformers/models/glm5_next/modeling_glm5_next.py#L304-L334)。

KDA 不保留 token-by-token K/V。spec off 时，每层 session state 是：

- causal-conv history：`(3 × 64 × 128, kernel-1=3)`，cache dtype `auto` 时跟
  model dtype，即 BF16；
- recurrent matrix：`(64,128,128)`，固定 FP32。

vLLM 的 KDA state calculator 给出 `conv_dim = 3*num_heads*head_dim`、history width
`kernel-1+num_spec` 与 recurrent shape，dtype calculator 返回
`(cache/model dtype, FP32)`（[state shapes](https://github.com/vllm-project/vllm/blob/4500c80c080328dfe62435d083f4063e00d987df/vllm/model_executor/layers/mamba/mamba_utils.py#L288-L311)、
[state dtypes](https://github.com/vllm-project/vllm/blob/4500c80c080328dfe62435d083f4063e00d987df/vllm/model_executor/layers/mamba/mamba_utils.py#L132-L139)）。
TP=1、spec off 时即每 KDA layer `147,456` bytes conv state 加
`4,194,304` bytes recurrent state；34 层共 `147,619,840` bytes/session。

### 3. NoPE DSA/MLA（11 层）

主 MLA 路径为：

```text
q_resid = RMSNorm(q_a(x))                 # 4096 -> 1536
Q        = q_b(q_resid)                   # 1536 -> 64 * 256

kv_latent = RMSNorm(kv_a(x))              # 4096 -> 512
[K_nope,V] = kv_b(kv_latent)              # 512 -> 64 * (256 + 256)

indices = DSA_indexer(x, q_resid, positions/cache)
mask    = causal visible set intersect indices
Y       = softmax(Q K^T / sqrt(256), FP32) V
out     = o_proj(Y)                        # 64*256 -> 4096
```

`q_lora_rank=1536`、`kv_lora_rank=512`、64 heads、Q/K/V head dimension 256 都来自
固定 config（[L238-L258](https://huggingface.co/zai-org/GLM-5.3-Flash/blob/03eb5366286afd40d2221b1d9c63a6dd1ba4832e/config.json#L238-L258)）；
projection/expand/cache/indexer/attention 顺序由官方 attention forward 给出
（[MLA init/expand](https://github.com/huggingface/transformers/blob/a8d5f2c845471633cf744c86be66bf888b8d6a37/src/transformers/models/glm5_next/modeling_glm5_next.py#L1064-L1153)、
[MLA forward](https://github.com/huggingface/transformers/blob/a8d5f2c845471633cf744c86be66bf888b8d6a37/src/transformers/models/glm5_next/modeling_glm5_next.py#L1155-L1216)）。
attention softmax 显式在 FP32 中求值后 cast 回 Q dtype（[eager attention](https://github.com/huggingface/transformers/blob/a8d5f2c845471633cf744c86be66bf888b8d6a37/src/transformers/models/glm5_next/modeling_glm5_next.py#L1039-L1061)）。

这里没有 text RoPE：`qk_rope_head_dim=0` 令 `k_rot` 是 width 0，base text forward
还显式传 `position_embeddings=None`（[text loop](https://github.com/huggingface/transformers/blob/a8d5f2c845471633cf744c86be66bf888b8d6a37/src/transformers/models/glm5_next/modeling_glm5_next.py#L1477-L1491)）；
vLLM 也在 `skip_rope` 时不构造 rotary op（[vLLM MLA NoPE branch](https://github.com/vllm-project/vllm/blob/4500c80c080328dfe62435d083f4063e00d987df/vllm/models/glm5next/nvidia/attention.py#L495-L520)）。

DSA indexer 不是 MoE Router。它执行：

```text
index-Q = wq_b(q_resid)                    -> [32,128]
index-K = LayerNorm(wk(x))                 -> [128]
head weights = weights_proj(x) / sqrt(32)  -> [32]
pool gate = gate_proj(x)                   -> [128]

每 4 个 token：
  softmax(pool_gate + learned APE) 加权压成一个 pool-K
  score = ReLU(index-Q @ pool-K / sqrt(128))
  按 32 个 head weights 求和
  从完整且 causal-visible 的 pools 选最多 2048/4 = 512 pools
  展开回至多 2048 raw token indices
  总是再附上未满 pool 的至多 3 个 visible tail token
```

固定参数为 32 index heads、head dim 128、kpool 4、topk 2048、always-select-tail
（[config L20-L28](https://huggingface.co/zai-org/GLM-5.3-Flash/blob/03eb5366286afd40d2221b1d9c63a6dd1ba4832e/config.json#L20-L28)）；
官方实现给出 packed state、pool scoring、causal validity、Top-K 展开和 tail append
（[indexer forward](https://github.com/huggingface/transformers/blob/a8d5f2c845471633cf744c86be66bf888b8d6a37/src/transformers/models/glm5_next/modeling_glm5_next.py#L736-L877)、
[pool compression](https://github.com/huggingface/transformers/blob/a8d5f2c845471633cf744c86be66bf888b8d6a37/src/transformers/models/glm5_next/modeling_glm5_next.py#L899-L972)、
[tail](https://github.com/huggingface/transformers/blob/a8d5f2c845471633cf744c86be66bf888b8d6a37/src/transformers/models/glm5_next/modeling_glm5_next.py#L974-L1024)）。

#### KV/cache 的数学语义与 vLLM 物理布局

Transformers reference 先把 512 latent 展开为 K/V，再更新 cache；vLLM 利用 MLA
absorption 保存**一个** compressed latent state，`head_size=512+rope_dim=512`、
`num_kv_heads=1`，没有独立 V（[vLLM MLA cache fields](https://github.com/vllm-project/vllm/blob/4500c80c080328dfe62435d083f4063e00d987df/vllm/model_executor/layers/attention/mla_attention.py#L398-L454)、
[MLA cache spec](https://github.com/vllm-project/vllm/blob/4500c80c080328dfe62435d083f4063e00d987df/vllm/v1/kv_cache_interface.py#L552-L565)）。

实机 construction/forward probe 进一步固定了不能从 CLI 字面值推断的 physical
layout：在 GB10 上，`kv-cache-dtype=auto` 经
`FLASHINFER_MLA_SPARSE_SM120` canonicalize 为 `fp8_ds_mla`，而不是 BF16；NoPE
512 bytes、16 bytes scales 和 64 维零 RoPE pad 的 128 BF16 bytes 打包成每 token
656 bytes。SM12 FP8 indexer 的 DeepGEMM kernel 要求 64-token storage tile；因此
`index_kpool=4` 时 launch `block_size` 必须至少为 256。128-position acceptance
仍只使用前 128 positions，但按一个 256-token logical page 分配；main cache 将其
暴露为 4 个 64-token physical pages，每层占 `167,936` bytes。

vLLM 的 indexer cache 另把每 4 token 的 pooled K 量化为 FP8 bytes 加 FP32 scale，
并保留一个 BF16 circular tail cache 来跨 prefill/decode 正确完成边界 pool
（[kpool cache contract](https://github.com/vllm-project/vllm/blob/4500c80c080328dfe62435d083f4063e00d987df/vllm/models/glm5next/nvidia/attention.py#L78-L156)、
[tail cache](https://github.com/vllm-project/vllm/blob/4500c80c080328dfe62435d083f4063e00d987df/vllm/models/glm5next/nvidia/attention.py#L159-L200)、
[indexer cache construction](https://github.com/vllm-project/vllm/blob/4500c80c080328dfe62435d083f4063e00d987df/vllm/models/glm5next/nvidia/attention.py#L273-L314)）。
选定 flags 下，每个 DSA layer 的 indexer page 是 `8,448` bytes，per-session circular
tail page 是 `2,048` bytes；11 层 DSA cache 合计 `1,962,752` bytes。连同 34 层 KDA
state 的 `147,619,840` bytes，128-position session state 合计
`149,582,592` bytes（allocator metadata 另计）。因此 Mirage 要复现的是同一
visible-token/top-k/attention 语义；不能拿 Transformers expanded-K/V cache 做
bitwise cache 比较。

### 4. Dense MLP 与 exact MoE

Dense layer 0..2 使用：

```text
gate = clamp(gate_proj(x), max=10)
up   = clamp(up_proj(x), min=-10, max=10)
y    = down_proj(silu(gate) * up)
```

公式由官方 MLP [L85-L103](https://github.com/huggingface/transformers/blob/a8d5f2c845471633cf744c86be66bf888b8d6a37/src/transformers/models/glm5_next/modeling_glm5_next.py#L85-L103)
给出；dense intermediate 是 12,288（[固定 config L76-L78](https://huggingface.co/zai-org/GLM-5.3-Flash/blob/03eb5366286afd40d2221b1d9c63a6dd1ba4832e/config.json#L76-L78)），
MoE/shared intermediate 是 2,048（[固定 config L232-L236](https://huggingface.co/zai-org/GLM-5.3-Flash/blob/03eb5366286afd40d2221b1d9c63a6dd1ba4832e/config.json#L232-L236)）。

每个 sparse layer 的 exact Router 与 Expert 路径为：

```text
router_logits = linear(x.float32, gate_weight.float32)
scores = sigmoid(router_logits)
selection_scores = scores + correction_bias

# n_group=topk_group=1：group mask 保留全部 288 Experts
expert_ids = topk(selection_scores, k=8, sorted=false)
weights = gather(scores, expert_ids)       # 注意：不是 correction 后 score
weights = weights / (sum(weights)+1e-20)
weights *= 2.5

routed = sum_i weights_i * Expert_i(x)
shared = SharedExpert(x)                   # 每 token 总是执行
output = routed + shared
```

Router 的完整选择/权重公式见 [Transformers L144-L182](https://github.com/huggingface/transformers/blob/a8d5f2c845471633cf744c86be66bf888b8d6a37/src/transformers/models/glm5_next/modeling_glm5_next.py#L144-L182)；
逐 Expert clamped SwiGLU、加权 `index_add_` 与 shared add 见
[L106-L141](https://github.com/huggingface/transformers/blob/a8d5f2c845471633cf744c86be66bf888b8d6a37/src/transformers/models/glm5_next/modeling_glm5_next.py#L106-L141)
及 [L185-L206](https://github.com/huggingface/transformers/blob/a8d5f2c845471633cf744c86be66bf888b8d6a37/src/transformers/models/glm5_next/modeling_glm5_next.py#L185-L206)。
vLLM 同样先独立运行 `GateLinear`，再把 logits 交给 `FusedMoE`；shared Expert 是
FusedMoE factory 的 always-on operand（[vLLM MoE construction/forward](https://github.com/vllm-project/vllm/blob/4500c80c080328dfe62435d083f4063e00d987df/vllm/models/glm5next/nvidia/model.py#L151-L275)）。

这给 Mirage 一个严格边界：Router、correction bias、Top-K、shared Expert 都是
resident-required；只有 `experts.{0..287}.{gate,up,down}` 及其 scale 是
Expert-Fault 管理的 routed block。Prediction 永远不能改 `expert_ids`。

### 5. Final head

layer 44 完成 mHC FFN combine 后，把四路 mean-contract，做 `RMSNorm(4096)`，再用
**untied** `lm_head:[154880,4096]` 生成 logits；`tie_word_embeddings=false`，所以
embedding 与 LM head 必须保留为两个独立 resident tensors（[fixed config
L254-L259](https://huggingface.co/zai-org/GLM-5.3-Flash/blob/03eb5366286afd40d2221b1d9c63a6dd1ba4832e/config.json#L254-L259)、
[Transformers LM head](https://github.com/huggingface/transformers/blob/a8d5f2c845471633cf744c86be66bf888b8d6a37/src/transformers/models/glm5_next/modeling_glm5_next.py#L2053-L2070)、
[forward logits](https://github.com/huggingface/transformers/blob/a8d5f2c845471633cf744c86be66bf888b8d6a37/src/transformers/models/glm5_next/modeling_glm5_next.py#L2150-L2198)）。

## Resident tensor inventory

以下是固定 checkpoint payload 的完整 base-text resident partition。`count` 是实际
tensor 数，shape 是每层/每 site 的单 tensor 形状；所有行之和严格等于前述
1,425 tensors / `15,225,993,464` bytes。

| role / canonical names | count | checkpoint storage / shape | bytes | 在线职责 |
|---|---:|---|---:|---|
| `embed_tokens.weight`, `lm_head.weight`, final `norm.weight` | 3 | BF16 `[154880,4096]` ×2；BF16 `[4096]` | 2,537,562,112 | token gather、final normalize、vocab projection |
| 每层 `hc_{attn,ffn}_fn/base/scale` | 270 | 每 site：BF16 `fn[24,16384]`、F32 `base[24]`、F32 `scale[3]` | 70,788,600 | 两个 mHC mapping/site；不可折进普通 residual |
| 每层 `input_layernorm`, `post_attention_layernorm` | 90 | BF16 `[4096]` | 737,280 | mHC collapse 后的 attention/FFN norms |
| dense 0..2 `gate/up/down` weights + scales | 18 | FP8 E4M3：`[12288,4096]`, `[12288,4096]`, `[4096,12288]`；F32 128×128 block scales | 453,095,424 | 前三层 dense clamped SwiGLU |
| sparse 3..44 `mlp.gate.weight`, `e_score_correction_bias` | 84 | BF16 `[288,4096]`；F32 `[288]` | 99,138,816 | exact Router；永远 resident |
| sparse 3..44 shared `gate/up/down` + scales | 252 | FP8 E4M3：`[2048,4096]`, `[2048,4096]`, `[4096,2048]`；F32 block scales | 1,057,222,656 | every-token shared Expert；永远 resident |
| 34 KDA layers 的全部 attention operands | 510 | 见下一表；BF16 + F32 | 9,366,356,992 | KDA projection/conv/gates/state update/output |
| 11 DSA layers 的全部 MLA/indexer operands | 198 | 见下一表；BF16 + FP8 + F32 scales | 1,641,091,584 | latent attention、indexer、sparse selection/output |
| **合计** | **1,425** |  | **15,225,993,464** |  |

Checkpoint 的全局 default 是 BF16，量化配置是 dynamic-activation FP8 E4M3、
128×128 weight blocks；`modules_to_not_convert` 决定其余 resident tensors
（[fixed config dtype](https://huggingface.co/zai-org/GLM-5.3-Flash/blob/03eb5366286afd40d2221b1d9c63a6dd1ba4832e/config.json#L5-L8)、
[quantization config](https://huggingface.co/zai-org/GLM-5.3-Flash/blob/03eb5366286afd40d2221b1d9c63a6dd1ba4832e/config.json#L290-L320)、
[quant method/block size](https://huggingface.co/zai-org/GLM-5.3-Flash/blob/03eb5366286afd40d2221b1d9c63a6dd1ba4832e/config.json#L1804-L1808)）。

### 每个 KDA layer 的 15 个 tensors

| names | checkpoint storage / shape | role |
|---|---|---|
| `q_proj`, `k_proj`, `v_proj` | BF16 `[8192,4096]` each | Q/K/V projections |
| `q_conv1d`, `k_conv1d`, `v_conv1d` | BF16 `[8192,1,4]` each | depthwise causal convolution |
| `b_proj` | BF16 `[64,4096]` | beta input gate |
| `f_a_proj`, `g_a_proj` | BF16 `[128,4096]` each | low-rank forget/output gate A |
| `f_b_proj`, `g_b_proj` | BF16 `[8192,128]` each | forget/output gate B |
| `A_log`, `dt_bias` | F32 `[64]`, F32 `[8192]` | bounded decay parameters |
| `o_norm.weight` | BF16 `[128]` | gated RMSNorm |
| `o_proj.weight` | BF16 `[4096,8192]` | output projection |

这些 shape 由 fixed shard headers 得出，并与官方 module 的 q/k/v、conv、forget、
gate、norm、o-proj construction 一一对应（[Transformers KDA construction](https://github.com/huggingface/transformers/blob/a8d5f2c845471633cf744c86be66bf888b8d6a37/src/transformers/models/glm5_next/modeling_glm5_next.py#L584-L625)）。
每层 payload `275,481,088` bytes，34 层合计 `9,366,356,992` bytes。

### 每个 DSA layer 的 18 个 tensors

| names | checkpoint storage / shape | role |
|---|---|---|
| `q_a_proj.weight/scale` | FP8 `[1536,4096]` + F32 `[12,32]` | Q low-rank down projection |
| `q_a_layernorm.weight` | BF16 `[1536]` | Q latent norm |
| `q_b_proj.weight/scale` | FP8 `[16384,1536]` + F32 `[128,12]` | 64×256 Q expansion |
| `kv_a_proj_with_mqa.weight/scale` | FP8 `[512,4096]` + F32 `[4,32]` | compressed KV latent |
| `kv_a_layernorm.weight` | BF16 `[512]` | KV latent norm |
| `kv_b_proj.weight` | BF16 `[32768,512]` | 64×(256 K + 256 V) expansion |
| `o_proj.weight/scale` | FP8 `[4096,16384]` + F32 `[32,128]` | attention output projection |
| indexer `wq_b.weight` | BF16 `[4096,1536]` | 32×128 index query |
| indexer `wk.weight` | BF16 `[128,4096]` | shared index key |
| indexer `k_norm.weight/bias` | BF16 `[128]` each | index-key LayerNorm |
| indexer `weights_proj.weight` | BF16 `[32,4096]` | 32 head weights |
| `index_kpool_compress_gate` | BF16 `[128,4096]` | within-pool softmax gate |
| `index_kpool_compress_ape` | BF16 `[4,128]` | learned within-pool bias |

这些 tensor 对应官方 MLA 与 indexer construction（[MLA](https://github.com/huggingface/transformers/blob/a8d5f2c845471633cf744c86be66bf888b8d6a37/src/transformers/models/glm5_next/modeling_glm5_next.py#L1074-L1134)、
[indexer](https://github.com/huggingface/transformers/blob/a8d5f2c845471633cf744c86be66bf888b8d6a37/src/transformers/models/glm5_next/modeling_glm5_next.py#L736-L772)）。
每层 payload `149,190,144` bytes，11 层合计 `1,641,091,584` bytes。

### Routed Expert Block

每个 `(layer_id, expert_id)` block 恰有：

| tensor | storage / shape | bytes |
|---|---|---:|
| `gate_proj.weight` | FP8 E4M3 `[2048,4096]` | 8,388,608 |
| `up_proj.weight` | FP8 E4M3 `[2048,4096]` | 8,388,608 |
| `down_proj.weight` | FP8 E4M3 `[4096,2048]` | 8,388,608 |
| 三个 `weight_scale_inv` | F32 `[16,32]`, `[16,32]`, `[32,16]` | 6,144 |
| **per block** |  | **25,171,968** |

`25,171,968 × 42 × 288 = 304,480,124,928` bytes，且 Expert module 的 trained
dimensions 是 hidden 4096、intermediate 2048（[official Expert parameter
layout](https://github.com/huggingface/transformers/blob/a8d5f2c845471633cf744c86be66bf888b8d6a37/src/transformers/models/glm5_next/modeling_glm5_next.py#L106-L117)）。
这 12,096 个 block 是唯一 evictable model-weight set。

## Optional branches 为什么不可达

### Vision：text-only 时不可达

`Glm5NextForConditionalGeneration` 的 wrapper 虽然构造 visual tower 和 language
model，但 forward 只在 `pixel_values is not None` 时调用 image tower，只在
`pixel_values_videos is not None` 时调用 video tower；之后无条件进入 language model
（[wrapper construction](https://github.com/huggingface/transformers/blob/a8d5f2c845471633cf744c86be66bf888b8d6a37/src/transformers/models/glm5_next/modeling_glm5_next.py#L1817-L1830)、
[multimodal guards](https://github.com/huggingface/transformers/blob/a8d5f2c845471633cf744c86be66bf888b8d6a37/src/transformers/models/glm5_next/modeling_glm5_next.py#L1925-L1971)）。
R0 reference 固定 `pixel_values=None`、`pixel_values_videos=None`，所以 347 个 visual
tensors / `1,127,254,016` bytes 对 base-text logits 不可达；若未来接受 image/video，
必须建立另一个 graph variant，不能动态偷用这个 excluded set。

### MTP layer 45：speculative decoding off 时不可达

证据链是三重的：

1. base config 的 layer count 是 45，但 checkpoint 另有 layer index 45 且
   `num_nextn_predict_layers=1`，说明 base domain 是 `0..44`，45 是 next-token branch
   （[config](https://huggingface.co/zai-org/GLM-5.3-Flash/blob/03eb5366286afd40d2221b1d9c63a6dd1ba4832e/config.json#L238-L243)、
   [index](https://huggingface.co/zai-org/GLM-5.3-Flash/blob/03eb5366286afd40d2221b1d9c63a6dd1ba4832e/model.safetensors.index.json#L6-L18)）。
2. official base model 只构造 `range(num_hidden_layers)` 并只循环该 slice
   （[Transformers build/loop](https://github.com/huggingface/transformers/blob/a8d5f2c845471633cf744c86be66bf888b8d6a37/src/transformers/models/glm5_next/modeling_glm5_next.py#L1412-L1423)、
   [L1477-L1494](https://github.com/huggingface/transformers/blob/a8d5f2c845471633cf744c86be66bf888b8d6a37/src/transformers/models/glm5_next/modeling_glm5_next.py#L1477-L1494)）。
3. vLLM main-model loader 明确识别 index `>=num_hidden_layers` 的 spec weights 并
   `continue`；MTP 是单独注册的 model class，其 constructor 断言
   `speculative_config is not None`（[base loader skip](https://github.com/vllm-project/vllm/blob/4500c80c080328dfe62435d083f4063e00d987df/vllm/models/glm5next/nvidia/model.py#L740-L783)、
   [spec-layer detector](https://github.com/vllm-project/vllm/blob/4500c80c080328dfe62435d083f4063e00d987df/vllm/models/glm5next/nvidia/model.py#L1051-L1063)、
   [MTP constructor/forward](https://github.com/vllm-project/vllm/blob/4500c80c080328dfe62435d083f4063e00d987df/vllm/models/glm5next/nvidia/mtp.py#L39-L110)、
   [separate registry entry](https://github.com/vllm-project/vllm/blob/4500c80c080328dfe62435d083f4063e00d987df/vllm/model_executor/models/registry.py#L663-L676)）。

因此 MTP 的 1,760 tensors / `7,493,399,168` bytes 在 `speculative_config=None` 的
base generate graph 中不可达。它包含自己的 layer-45 MoE/DSA、`eh_proj`、
`enorm/hnorm` 与 shared LM head；不能把任何一个当作 base resident dependency。

### Router auxiliary loss：普通 generate 时不可达

固定 config 默认 `output_router_logits=false`（[config L242-L244](https://huggingface.co/zai-org/GLM-5.3-Flash/blob/03eb5366286afd40d2221b1d9c63a6dd1ba4832e/config.json#L242-L244)）。
Conditional-generation forward 只有显式启用该 flag 时才计算 load-balancing aux loss，
且它只有在 `labels` 存在时才加入 training loss（[Transformers forward
L2150-L2188](https://github.com/huggingface/transformers/blob/a8d5f2c845471633cf744c86be66bf888b8d6a37/src/transformers/models/glm5_next/modeling_glm5_next.py#L2150-L2188)）。
R0 generate 固定 `labels=None, output_router_logits=False`；Router 本身仍执行，但
aux-loss aggregation 不进入图，也没有额外 checkpoint tensor 需要 resident。

## Dtype 契约

必须分开记录 `checkpoint storage`、`reference resident representation`、
`compute`、`accumulation` 与 `output`。以下是源码能直接证明的最窄契约；没有证据的
backend 内部 MMA accumulator 不作猜测。

| operation / state | checkpoint storage | reference compute / accumulation | observable output |
|---|---|---|---|
| embedding、普通 projection、norm weight、LM head | BF16 | GEMM accumulator 由已冻结 backend/kernel 决定；不能从 Python API 推为 FP32 | BF16 activations；logits dtype由 reference kernel capture |
| RMSNorm | weight BF16 | variance/rsqrt in FP32，之后 cast input dtype，再乘 weight（[source](https://github.com/huggingface/transformers/blob/a8d5f2c845471633cf744c86be66bf888b8d6a37/src/transformers/models/glm5_next/modeling_glm5_next.py#L64-L79)） | input dtype |
| mHC `fn/base/scale` | `fn` BF16；base/scale F32 | Transformers 把 flattened input 和 `fn` 转 FP32；vLLM public PR 将三者作为 F32 params（[TF](https://github.com/huggingface/transformers/blob/a8d5f2c845471633cf744c86be66bf888b8d6a37/src/transformers/models/glm5_next/modeling_glm5_next.py#L251-L294)、[vLLM](https://github.com/vllm-project/vllm/blob/4500c80c080328dfe62435d083f4063e00d987df/vllm/models/glm5next/nvidia/model.py#L374-L404)） | combine cast back to hidden dtype |
| Router | gate BF16；correction F32 | hidden + gate cast FP32，linear/sigmoid/top-k/normalize/scale in FP32（[source](https://github.com/huggingface/transformers/blob/a8d5f2c845471633cf744c86be66bf888b8d6a37/src/transformers/models/glm5_next/modeling_glm5_next.py#L144-L182)） | FP32 logits/weights；int Expert IDs |
| dense/shared/routed MLP | E4M3 weights + F32 128×128 inverse scales；dynamic activation FP8 | W8A8 FP8 method selected by fixed quant config；exact tensor-core accumulator/rounding is backend-specific and must be archived, not assumed | hidden/output dtype; TF visible routed `index_add_` casts each contribution to `final.dtype`（[source](https://github.com/huggingface/transformers/blob/a8d5f2c845471633cf744c86be66bf888b8d6a37/src/transformers/models/glm5_next/modeling_glm5_next.py#L119-L141)） |
| KDA projection weights | BF16; `A_log/dt_bias` F32 | vLLM keeps KDA non-quantized; public implementation stores conv weights and A/dt in F32（[source](https://github.com/vllm-project/vllm/blob/4500c80c080328dfe62435d083f4063e00d987df/vllm/models/glm5next/nvidia/kda.py#L155-L246)） | BF16 hidden output |
| KDA recurrent core/cache | no checkpoint state | q/k/v/g/beta and recurrence FP32 in mathematical fallback; vLLM recurrent state fixed F32, conv state cache/model dtype（[TF recurrence](https://github.com/huggingface/transformers/blob/a8d5f2c845471633cf744c86be66bf888b8d6a37/src/transformers/models/glm5_next/modeling_glm5_next.py#L427-L478)、[vLLM state dtype](https://github.com/vllm-project/vllm/blob/4500c80c080328dfe62435d083f4063e00d987df/vllm/model_executor/layers/mamba/mamba_utils.py#L132-L139)） | core output cast to original query dtype |
| DSA q_a/q_b/kv_a/o | E4M3 + F32 block scales | public vLLM model instantiates MLA without quant config and loader dequantizes all four to BF16（[construction](https://github.com/vllm-project/vllm/blob/4500c80c080328dfe62435d083f4063e00d987df/vllm/models/glm5next/nvidia/model.py#L307-L334)、[load map](https://github.com/vllm-project/vllm/blob/4500c80c080328dfe62435d083f4063e00d987df/vllm/models/glm5next/nvidia/model.py#L1121-L1196)） | BF16 projection outputs |
| DSA softmax/index scores | mixed BF16 weights/activations | QK/index score/head weights/softmax explicitly FP32 where shown（[TF index score](https://github.com/huggingface/transformers/blob/a8d5f2c845471633cf744c86be66bf888b8d6a37/src/transformers/models/glm5_next/modeling_glm5_next.py#L823-L852)、[TF attention softmax](https://github.com/huggingface/transformers/blob/a8d5f2c845471633cf744c86be66bf888b8d6a37/src/transformers/models/glm5_next/modeling_glm5_next.py#L1052-L1058)） | scores FP32；attention output query dtype |
| main MLA KV cache | runtime state | pinned GB10 backend 把 `auto` canonicalize 为 packed `fp8_ds_mla` U8 layout：656 bytes/token；SM12 launch block 256 映射为 4×64-token physical pages；one 512-wide latent, no V | cached latent + scales + zero RoPE pad |
| DSA indexer cache | runtime state | pooled K stored FP8 bytes + F32 per-128 scale; incomplete tail BF16（[source](https://github.com/vllm-project/vllm/blob/4500c80c080328dfe62435d083f4063e00d987df/vllm/models/glm5next/nvidia/attention.py#L273-L314)） | int32 top-k indices |

因此 `15,225,993,464` 是 **checkpoint resident payload**，不是最终
`resident.pack` 大小。若 Mirage 选择模仿实际 vLLM reference，就必须在 Offline
Build 中固化 FP8→BF16、BF16→FP32、fusion、padding 与 alignment 后的 representation，
再重新计算 exact package bytes；绝不能在 online path 临时解量化或把 source bytes
当作 runtime allocation。

## Required kernel inventory

下表是完整 base graph 的 semantic kernel coverage。`kernel_id` 是 R1 应冻结的
descriptor role，不要求 generic Runtime 理解名称；fusion 可以让一个实现覆盖多个
连续 semantic nodes，但 capture 必须能定位 fusion 边界。

| provisional kernel role | required semantics / operands | R0 path |
|---|---|---|
| `token_embedding` | token IDs × BF16 `[V,H]` gather | prefill + decode |
| `mhc_expand` | `[N,H] -> [N,4,H]` | layer 0 |
| `mhc_pre` | unweighted FP32 RMSNorm、`fn/base/scale` mapping、sigmoid、softmax、20-step Sinkhorn、stream collapse、site RMSNorm | 2×45 sites |
| `mhc_post` / `mhc_fused_post_pre` | `post*y + comb^T@residual`，以及合法的跨 site/layer fusion | 2×45 sites/fused boundaries |
| `rms_norm` | FP32 reduction、BF16 output | layer/final/MLA latent |
| `kda_in_proj` | merged or separate q/k/v/b/f_a/g_a projections | 34 layers |
| `kda_causal_conv_update` | kernel-4 depthwise conv、history update、SiLU | sequential prefill + decode |
| `kda_forget_beta` | f_a/f_b、A_log/dt、bounded sigmoid g；beta sigmoid | 34 layers |
| `kda_recurrent` | Q/K L2 norm、FP32 delta-rule recurrent state update | sequential prefill + decode |
| `kda_gated_norm_o_proj` | g_a/g_b、sigmoid gated RMSNorm、output projection | 34 layers |
| `mla_qkv_a_norm_qb` | q_a + kv_a projections、两个 RMSNorm、q_b，NoPE | 11 layers |
| `dsa_indexer_project` | wq_b、wk+LayerNorm、head weights、pool gate | 11 layers |
| `dsa_kpool_update` | pool-of-4 softmax compression、FP8+scale cache、BF16 tail | 11 layers |
| `dsa_score_topk` | FP32/ReLU scores、head weighting、causal visibility、512-pool Top-K、expand + tail | 11 layers |
| `mla_cache_update` | one 512-wide latent/token, block/page update | 11 layers |
| `sparse_mla_attention` | selected causal QK softmax(FP32)、latent V application、o-proj | 11 layers |
| `dense_fp8_mlp` | dynamic activation quant、FP8 gate/up GEMM、clamp/SwiGLU、FP8 down GEMM | layers 0..2 |
| `moe_router_fp32` | FP32 logits/sigmoid/correction/group/top8/normalize×2.5 | layers 3..44 |
| `expert_acquire` | exact IDs → `PackageRuntime.acquire`; not a CUDA math kernel | 42 demand sets |
| `routed_expert_fp8` | selected block W8A8 gate/up/down、clamp/SwiGLU | 8/token/routed layer |
| `routed_weighted_reduce` | apply Router weights、duplicate-token/expert scatter/reduce with frozen order | 42 layers |
| `shared_expert_fp8` | same 2048-wide MLP, every token | 42 layers |
| `moe_join` | routed + shared result | 42 layers |
| `mhc_contract_final_norm` | final deferred post、four-stream mean、RMSNorm | after layer 44 |
| `lm_head` | BF16 `[154880,4096]` projection | each returned logits position |
| `greedy_argmax` | deterministic global top-1, stable tie rule | each next token |
| `session_state_ops` | KDA/MLA/indexer cache init, publish, copy/reset, position increment with rollback on failure | session lifecycle |

公开 vLLM GLM5Next 实现展示了对应 fused choices：dense MLP 的 merged gate/up 与
clamped SwiGLU（[source](https://github.com/vllm-project/vllm/blob/4500c80c080328dfe62435d083f4063e00d987df/vllm/models/glm5next/nvidia/model.py#L98-L148)）、
KDA 六 projection 合并与 recurrent/chunk paths（[source](https://github.com/vllm-project/vllm/blob/4500c80c080328dfe62435d083f4063e00d987df/vllm/models/glm5next/nvidia/kda.py#L178-L203)、
[forward](https://github.com/vllm-project/vllm/blob/4500c80c080328dfe62435d083f4063e00d987df/vllm/models/glm5next/nvidia/kda.py#L285-L331)），
以及 indexer 的 projection、FP8 query/cache 与 kpool op（[source](https://github.com/vllm-project/vllm/blob/4500c80c080328dfe62435d083f4063e00d987df/vllm/models/glm5next/nvidia/attention.py#L208-L401)）。
这些是实现参考，不授权 Mirage 悄悄调用 vLLM；online Full-model Exact Mode 仍必须
由 Mirage Plugin 覆盖每个 plan node。

R0/R5 的 sequential prefill 每次只喂一个 token，因此 minimum correctness path 可以
只实现 `kda_causal_conv_update + kda_recurrent`，不用先实现 chunk KDA；但 batched
prefill kernel 仍是已知未来 optimization，不能被误认为模型里不存在。官方 KDA
明确区分 single-token recurrence 与 multi-token chunk（[source](https://github.com/huggingface/transformers/blob/a8d5f2c845471633cf744c86be66bf888b8d6a37/src/transformers/models/glm5_next/modeling_glm5_next.py#L651-L727)）。

## Reference capture points

正式 fixture 应同时捕获 cold、warm/repeat 两次，并在下列节点记录
`shape/dtype/stride`、完整 content hash、固定小 slice；route IDs、token IDs 和 cache
position 必须保存完整值。捕获点来自前述 official decoder/model ordering
（[decoder](https://github.com/huggingface/transformers/blob/a8d5f2c845471633cf744c86be66bf888b8d6a37/src/transformers/models/glm5_next/modeling_glm5_next.py#L1280-L1329)、
[text model](https://github.com/huggingface/transformers/blob/a8d5f2c845471633cf744c86be66bf888b8d6a37/src/transformers/models/glm5_next/modeling_glm5_next.py#L1431-L1494)）。

| capture ID pattern | capture value | comparison contract |
|---|---|---|
| `input.token_ids`, `input.positions`, `input.mask` | final post-template IDs、position/cache address、visibility | exact |
| `embed.output`, `mhc.expanded` | embedding 与初始四路 state | numerical + hash |
| `Lxx.attn_hc.pre/post/comb/collapsed` | mHC controls 与 collapsed sublayer input | numerical；comb row/column sums also recorded |
| `Lxx.attn.normed` | attention RMSNorm output | numerical |
| `Lxx.kda.qkv_post_conv` | KDA q/k/v after causal conv | numerical |
| `Lxx.kda.g_beta`, `state.before`, `state.after` | FP32 decay/input gates、conv/recurrent state | numerical + exact position transition |
| `Lxx.dsa.q_resid`, `kv_latent` | MLA compressed operands before cache | numerical |
| `Lxx.dsa.pool_keys/scores/topk/tail` | pooled K、FP32 scores、expanded indices、tail | indices exact；scores numerical |
| `Lxx.dsa.mla_cache.after` | one-latent cache physical/logical state | exact metadata；content per reference dtype tolerance |
| `Lxx.attn.output`, `Lxx.after_attn_combine` | attention output 与四路 mHC state | numerical |
| `Lxx.ffn_hc.pre/post/comb/collapsed` | FFN mHC controls/input | numerical |
| `Lxx.router.logits/scores/ids/weights` | all 288 logits/scores，Top-8 IDs/weights | IDs exact；FP32 values tight tolerance |
| `Lxx.expert.Eyyy.output` | 每个 selected Expert 的 unweighted output | numerical；保留 execution order |
| `Lxx.routed.sum`, `Lxx.shared.output`, `Lxx.moe.output` | routed weighted reduce、shared、join | numerical；定位 first divergence |
| `Lxx.layer.output_streams` | layer 完整四路 output | numerical + content hash |
| `final.mean`, `final.norm` | stream contract 与 final hidden | numerical |
| `logits.full`, `logits.top10`, `token.argmax` | vocab logits/top candidates/next ID | top-1 exact；Top-10 overlap；logits metrics |
| `session.cache.receipt` | 每层 KDA/MLA/indexer offsets、valid length、generation before/after | exact；失败时不得 advance |

不要只 capture 最终文本：Router 是非连续 decision boundary，某层很小的数值偏差可在
Top-K near-tie 处先改变 route，之后才放大。首次不一致应按
`mHC -> attention/cache -> router -> individual expert -> reduce/shared -> layer output`
顺序定位。

Reference launch receipt 至少要固定：

```text
model ID/revision + all config/tokenizer/template/shard hashes
image manifest digest + in-image vLLM source hashes + native artifact hashes
CUDA/driver/PyTorch/vLLM/FlashInfer/DeepGEMM/Triton versions
TP/PP/EP sizes; dtype/quantization and KV dtype
block size; max_model_len; max_num_seqs; max_num_batched_tokens
prefix caching off; speculative_config absent; CUDA graph mode recorded
temperature=0; seed; stop token IDs; logits_to_keep
exact input token IDs and all capture artifact hashes
```

## R0 unresolved items / stop conditions

1. **运行 reference 的 Python 与实际 native artifact 身份已经固定，逐 operation
   descriptor 尚未闭合。**
   `g487ecf187` 可解析为公开 full SHA，但镜像的 `model.py`/`mtp.py` 含前述局部差异；
   machine inventory 已记录实际 9 个文件的 hashes 和差异。single-token golden
   receipt 进一步固定了进程实际 mapped native objects、运行生成的 JIT artifacts、
   quant backend、driver 和 launch receipt。R0 仍须把每个 operation 对应到明确的
   Kernel descriptor 与 workspace 公式，不能只靠进程级 artifact 集合。
   公开 PR `4500c80c` 只能用于 research，不得替代镜像实际文件。
2. **Transformers 不是可运行 reference。** Target 声明 5.16.0，但该 release 没有
   `glm5_next`; current-main modeling 只用于公式交叉核对。不能用 current Transformers
   跑一份输出后把它称为固定 Target golden。
3. **FP8 MMA accumulation/rounding 尚未由 Python source 决定。** 必须从实际 vLLM
   quant backend、kernel descriptor/cubin 和实机 probes 固定；在此之前 R1 不能把
   `accumulation_dtype=fp32` 写成无条件事实。
4. **Resident Package 已有保守上界，但尚无 R1/R2 编译后的精确值。** R0 inventory
   已分别记录 `15,225,993,464` source bytes、已知 dtype transformations 和含每个
   source tensor 最坏 4 KiB padding 的 `16,419,213,159` bytes 上界，因此 32 GiB gate
   已通过。fusion、最终 operand grouping 与实际 alignment 由 v1 descriptors 冻结后，
   R2 必须产生并复核 exact package bytes；不能把 source bytes 或当前上界冒充成它。
5. **选定 reference 的 cache formula、allocation 与状态收据已经闭合。**
   实机 module construction/forward 已把 `auto` 解析为 `fp8_ds_mla`，并证明 SM12
   indexer 要求 64-token storage tile，即 `index_kpool=4` 时 launch block size 256；
   KDA/main MLA/indexer/tail 的 page bytes 已逐项计算。两次 45-layer reference
   已归档实际 allocation、逐层 cache/state transition hashes 和卸载后基线。
6. **Vision/MTP exclusion 是 graph-variant contract。** 一旦 caller 传入 image/video，
   或启用 MTP/DFlash/speculation，就必须激活一个不同的 plan/package；不允许在
   base-text plan 内懒加载此前 excluded tensors。

完整 graph、optional-branch exclusion、single-token official-FP8 golden 与第 5 项
已经闭合。第 1 项剩余的逐-operation descriptor、第 3 项的 accumulation/rounding，
以及八个 frozen prompt 的 reference captures 闭合前，不能宣称 R0 的完整
operation/reference gate 已通过；第 4 项的 exact package byte count 属于 R1/R2
descriptor 与编译产物验收，不再冒充 R0 已生成的事实。
