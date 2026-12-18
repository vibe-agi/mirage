# RED-SNOW 5.3 FLASH BF16 部署前准入调查

2026-11-15。本记录固定模型身份、架构合同、容量、现网资源和上游引擎路径；
只读检查了四台服务节点，未下载完整权重，未更改节点、部署、重启或改线上配置。

## 结论

**该模型不是现有 GLM-5.3 753B `glm_moe_dsa` 图的换权重版，而是
`glm5_next` / `Glm5NextForConditionalGeneration`。** 文本主干有 45 层，其中
34 层 KDA 线性注意力、11 层 DSA；每层还有 4-stream mHC。前 3 层是
dense MLP，后 42 层是 288 Experts / Top-8 / 1 shared Expert 的 MoE。此外包含
24 层视觉塔。上述数值直接来自固定 revision 的
[config.json](https://huggingface.co/Blackfrost-AI/RED-SNOW-5.3-FLASH-BF16/blob/c0a7b6e3309db18e71f9c390e225594feebecafc/config.json)。

**RED-SNOW 与它的基模 `zai-org/GLM-5.3-Flash-BF16` 是同一计算图和 tensor
拓扑。** 两者的 JSON config 完全相同，均有 38,770 个 tensor key，key
集合的 SHA-256 均为
`6fc7631ae62c80e3c70d2d683122496aa35df4bc4a1a69b38fed028d689f9393`，
索引总字节均为 `642,646,653,816`。因此，**如果 Mirage 已经完整支持
GLM-5.3-Flash-BF16，RED-SNOW 不需要新算子；如果只支持 GLM-5.3 753B，则不能
换模型名直接上线。** 基模身份与 LoRA 合并说明见
[RED-SNOW 模型卡](https://huggingface.co/Blackfrost-AI/RED-SNOW-5.3-FLASH-BF16/blob/c0a7b6e3309db18e71f9c390e225594feebecafc/README.md)；
基模对照为 revision
[`f9fed3b…`](https://huggingface.co/zai-org/GLM-5.3-Flash-BF16/tree/f9fed3bbc82291073373d67452e9f25317ef7577)。

**本项目当前的实测结论是：能识别，不能编译和端到端运行。**
`Glm5NextCompilerAdapter.matches()` 对这份 config 返回 true，但 Expert 编译立即被
FP8-only `_load_spec()` 拒绝：`GLM FP8 compiler requires text and quantization configs`；
BF16 Target 本来就没有 `quantization_config`。完整 Plan 编译也明确抛出
`the historical GLM5Next fixture has no complete Model Plan compiler`。这是两个确定
阻塞，不是尚未重试的环境问题。来源：
[`Glm5NextCompilerAdapter`](../../src/mirage/adapters/glm5_next.py)、
[`glm5_next_compiler._load_spec`](../../src/mirage/adapters/glm5_next_compiler.py)。

| 执行面 | 当前项目状态 | 对本 Target 的结论 |
| --- | --- | --- |
| 架构检测 / HF header inspection | 已实现，本次实跑通过 | 可复用 |
| BF16 Router | 只有历史单机 GLM5Next pilot | 数学与权重可复用验证，尚未接入完整 Runtime |
| FP8 routed/shared Expert | 只有历史 FP8 pilot | BF16 tensor 合同不匹配 |
| BF16 routed/shared Expert | 无 compiler / Package / Plugin | 阻塞 |
| 45 层 Model Plan / Resident Package | Adapter 显式拒绝 | 阻塞 |
| mHC、KDA、DSA、dense MLP、head | 仅有 pinned vLLM 参考执行与算子清单 | 无 Mirage GLM5Next Plugin 闭包 |
| 四节点执行与 collectives | 现网实现是 DeepSeek V4.1 专用 TP4 | 不能换 manifest 直接复用 |
| GLM chat / reasoning / tool serving | 无 GLM5Next 生产服务入口 | 完整 API 合同尚未实现 |

**BF16 版无法在 4×128 GB Spark 上全量常驻。** 权重本体约 642.65 GB，
还未算 KV/递归状态、workspace、CUDA/NCCL 和 OS。仅 routed Expert 库就是
608.81 GB，均分 EP4 后每台 152.20 GB。NVIDIA 公开规格为每台
[128 GB coherent unified memory](https://www.nvidia.com/en-us/products/workstations/dgx-spark/)。
所以发布方附带的全量 SGLang BF16 TP4/EP4 启动方式不是这 4 台 Spark 的可用
容量方案；若用 Mirage，必须依靠已有的外存/Expert paging 路径，并对新图做适配。

## 固定的上游身份

| 项目 | 固定值 |
| --- | --- |
| Model ID | `Blackfrost-AI/RED-SNOW-5.3-FLASH-BF16` |
| Revision | `c0a7b6e3309db18e71f9c390e225594feebecafc` |
| Architecture / model type | `Glm5NextForConditionalGeneration` / `glm5_next` |
| 权重 | 120 个 safetensors shards，38,770 tensors |
| 索引 tensor bytes | 642,646,653,816 B |
| 参数 dtype 计数 | BF16 321,322,735,872；F32 295,518 |
| 官方声明基模 | `zai-org/GLM-5.3-Flash-BF16` |

HF 模型 API 给出 revision、shard 大小、总存储和 dtype 计数：
[pinned model API](https://huggingface.co/api/models/Blackfrost-AI/RED-SNOW-5.3-FLASH-BF16/revision/c0a7b6e3309db18e71f9c390e225594feebecafc)。
完整 tensor 映射见
[model.safetensors.index.json](https://huggingface.co/Blackfrost-AI/RED-SNOW-5.3-FLASH-BF16/blob/c0a7b6e3309db18e71f9c390e225594feebecafc/model.safetensors.index.json)。

仓库没有模型端的自定义 Python modeling 文件，config 也没有 `auto_map`；运行时
需要引擎原生实现 `glm5_next`，而不是 `trust_remote_code`。config 记录
`transformers_version: 5.16.0`；当前 Transformers 一手参考实现是
[`modeling_glm5_next.py`](https://github.com/huggingface/transformers/blob/6a9193deabe4ffcf495726897e3f2e651b8bbead/src/transformers/models/glm5_next/modeling_glm5_next.py)。

发布者提供的 metadata 校验文件与本次在线读取的小文件相符：

- `config.json`: `33e63ec7fe607658be712bd6dd3c16c6549960d8e7f0483d34b939881b55f943`
- `model.safetensors.index.json`: `a9a75d08397a8807f33353b9973099666d99888084d247568e454343da604bb3`
- `tokenizer.json`: `19e773648cb4e65de8660ea6365e10acca112d42a854923df93db4a6f333a82d`
- `tokenizer_config.json`: `6ca56c5e254c19e1d5da39eacc0fdca66e483b2b71b2217f5c97227f215b51f7`
- `chat_template.jinja`: `f987a11276dd245dcd4822da928ff2e820fa13593a1cc5ba1f4aec8f50550594`

来源：[pinned METADATA-SHA256SUMS.txt](https://huggingface.co/Blackfrost-AI/RED-SNOW-5.3-FLASH-BF16/blob/c0a7b6e3309db18e71f9c390e225594feebecafc/METADATA-SHA256SUMS.txt)。
这些摘要只能证明 metadata；未下载的 120 个权重 shard 应在实际获取后按 HF LFS
OID 单独校验。

## 本项目 inspector 的实际准入结果

2026-11-15 使用本项目 `inspect-hf-model` 经 `hf-mirror.com` 读取固定 revision，
未下载完整权重。结果无 warning，并得到以下可作后续 staging/转换输入的
身份：

| 证据 | 实际值 |
| --- | --- |
| Repository snapshot | 203 files，642,685,899,146 B |
| Snapshot manifest SHA-256 | `b7991bbb31d966196abe19cd72a4f6c958a95aabc50b3b9bac2e152ac7e0826a` |
| Weight shards | 120 files，642,652,074,504 B |
| Indexed tensors / bytes | 38,770 / 642,646,653,816 B |
| Routed Experts | 12,096 = 42×288，每个 50,331,648 B |
| Source layout SHA-256 | `719100c8eba43c144fc4798b92d8027145a8662583d6f2e76b26b2574b4cdc78` |
| Router content SHA-256 | `d0f03d7f710045b463ea6af675ab14d390d473022de8efba93813fab963edba7` |

`layout_sha256` 是本次 BF16 snapshot 的新源布局身份；仓库内历史 FP8 Target 的
shard/dtype 布局不同，不能复用其 layout hash。`router_content_sha256` 则与仓库内
历史 GLM5Next base 证据一致，这支持复用 Router 内容未变的识别证据，但不会越过
上述 BF16 Expert 编译和 Model Plan 缺口。上游 tensor 数、字节与拓扑仍可由 pinned
[index](https://huggingface.co/Blackfrost-AI/RED-SNOW-5.3-FLASH-BF16/blob/c0a7b6e3309db18e71f9c390e225594feebecafc/model.safetensors.index.json)
独立复核。

## 四台 Spark 的现网只读检查

四台节点都是单卡 GB10 / 128 GiB coherent memory、driver `580.178.04`、Ubuntu
24.04 arm64。检查时现网是 DeepSeek V4.1 1017 的四 rank TP4，主节点
`node-0` 同时运行前端；服务自 2026-11-11 起保持 active。四卡利用率约
94–95%，温度 71–72°C，每台可用内存仅约 16–17 GiB，因此现在不能并行做
GLM5Next 单层 GPU smoke 或额外模型加载。

磁盘容量不是首要阻塞：各机根盘仍有约 2.2–3.2 TiB 可用，足以放 staging 和
每节点 owner pack。但节点没有 `hf` / `huggingface-cli`，也没有 host 级
`huggingface_hub`；正式下载前需准备隔离下载工具。当前服务会使用本地 NVMe 和
四机网络读取/交换 Expert，直接开始 643 GB 下载可能造成 I/O/网络竞争，因此本轮
只冻结 metadata 与 LFS 身份，没有启动 payload 下载。

## 必须覆盖的算子和状态

### 1. KDA 线性注意力（34 层）

每层是 64 heads × 128 head dim，包含 Q/K/V 投影、kernel size 4 的 depthwise
causal Conv1D、forget/input gates、Kimi Delta Attention 的 chunk prefill 与 recurrent decode、
FP32 recurrent state、gated RMSNorm 和 output projection。Transformers 参考实现明确区分
`causal_conv1d_fn/update` 与 `chunk/recurrent_kimi_delta_attention`，并将递归状态写回
FP32 cache。来源：[Transformers GLM5Next KDA](https://github.com/huggingface/transformers/blob/6a9193deabe4ffcf495726897e3f2e651b8bbead/src/transformers/models/glm5_next/modeling_glm5_next.py#L409)。

### 2. DSA + MLA（11 层）

该 Target 使用 `q_lora_rank=1536`、`kv_lora_rank=512`、64 heads、
`qk_nope_head_dim=256`、`v_head_dim=256`，且 `qk_rope_head_dim=0` / `mla_use_nope=true`。
每个 DSA 层还有独立 indexer：32 heads、128 dim、k-pool=4、Top-2048，包含
pool compression gate/APE、Q/K projection + norm、可见 tail 和 sparse attention cache。来源：
[config](https://huggingface.co/Blackfrost-AI/RED-SNOW-5.3-FLASH-BF16/blob/c0a7b6e3309db18e71f9c390e225594feebecafc/config.json)、
[Transformers indexer/DSA](https://github.com/huggingface/transformers/blob/6a9193deabe4ffcf495726897e3f2e651b8bbead/src/transformers/models/glm5_next/modeling_glm5_next.py#L773)。

### 3. mHC（4 streams）

每层 attention 和 FFN 前后都有 manifold-constrained Hyper-Connection。它不是普通 residual：
需对 `[B,S,4,H]` 进行无权 RMSNorm，计算 pre/post/4×4 comb 权重，执行
sigmoid/softmax，再做 20 轮 Sinkhorn 行列归一和 stream collapse/expand/mix。来源：
[Transformers mHC](https://github.com/huggingface/transformers/blob/6a9193deabe4ffcf495726897e3f2e651b8bbead/src/transformers/models/glm5_next/modeling_glm5_next.py#L210)。

### 4. MoE（42 层）

- H=4096，Expert I=2048，288 routed Experts，Top-8，另有 1 shared Expert。
- Router 以 FP32 做 linear + sigmoid，selection 使用 correction bias，命中后取原 sigmoid
  score，归一再乘 2.5。
- Expert 为 BF16 gate/up/down + SwiGLU，up 分支先 clamp 到 ±10。

参考语义见 [Transformers Router/MoE](https://github.com/huggingface/transformers/blob/6a9193deabe4ffcf495726897e3f2e651b8bbead/src/transformers/models/glm5_next/modeling_glm5_next.py#L108)。
本次仅 Range-read safetensors header 验证了代表性形状：每个 Expert 的 gate/up
`[2048,4096]`，down `[4096,2048]`，即 50,331,648 B/Expert。因此可推导：

| 项目 | BF16 逻辑字节 |
| --- | ---: |
| 42×288 routed Expert 全库 | 608,811,614,208 B |
| EP4 均分的 routed Expert | 152,202,903,552 B / Spark |
| 单 token 的 42×Top-8 routed 选中权重 | 16,911,433,728 B |
| 单 token 的 42 个 shared Expert 权重 | 2,113,929,216 B |

后两项是未计 cache hit、分片、对齐和预取的逻辑工作集，不是已测 SSD 流量。

### 5. 视觉与通用头

模型包含 24 层视觉塔：3D patch Conv（`[1024,3,2,14,14]`）、QKV + Q/K norm
视觉 attention、SwiGLU MLP 和 merger；文本端还有 RMSNorm、`[154880,4096]`
embedding 与独立 lm_head。模型卡说明视觉/音频在安全适配期间冻结，且多模态
能力未评估；文本首发可以把视觉列为后续范围，但 loader/manifest 必须明确是
合法忽略，不能意外丢 tensor。来源：
[config](https://huggingface.co/Blackfrost-AI/RED-SNOW-5.3-FLASH-BF16/blob/c0a7b6e3309db18e71f9c390e225594feebecafc/config.json)、
[model card limitations](https://huggingface.co/Blackfrost-AI/RED-SNOW-5.3-FLASH-BF16/blob/c0a7b6e3309db18e71f9c390e225594feebecafc/README.md#limitations)。

## Tokenizer 和 serving 合同

`model_max_length` 与 config 声明的 `max_position_embeddings` 均为 1,048,576，但发布方
要求先以 32,768 context 做部署验证；大于此的长上下文不能由 config 数值自动
视为已通过。EOS IDs 为 `[154820,154827,154829]`，pad ID 为 154820。来源：
[tokenizer_config.json](https://huggingface.co/Blackfrost-AI/RED-SNOW-5.3-FLASH-BF16/blob/c0a7b6e3309db18e71f9c390e225594feebecafc/tokenizer_config.json)、
[generation_config.json](https://huggingface.co/Blackfrost-AI/RED-SNOW-5.3-FLASH-BF16/blob/c0a7b6e3309db18e71f9c390e225594feebecafc/generation_config.json)、
[deployment runbook](https://huggingface.co/Blackfrost-AI/RED-SNOW-5.3-FLASH-BF16/blob/c0a7b6e3309db18e71f9c390e225594feebecafc/Deployment-Kit/RUNBOOK.md)。

必须保留发布包的 chat template；它包含 thinking/visible-answer 分离、多轮 tool-call
replay 和自定义 system prompt。发布方 SGLang 路径使用 `glm45` reasoning parser、
`glm47` tool parser 和 `enable_thinking=true`。如果 Mirage 只提供纯文本 completion，
模型前向可以先验证，但不能将其标记为 RED-SNOW 完整 tool-serving 合同已通过。
来源：[launcher](https://huggingface.co/Blackfrost-AI/RED-SNOW-5.3-FLASH-BF16/blob/c0a7b6e3309db18e71f9c390e225594feebecafc/Deployment-Kit/serve/serve-red-snow-sglang.sh)、
[engine contract](https://huggingface.co/Blackfrost-AI/RED-SNOW-5.3-FLASH-BF16/blob/c0a7b6e3309db18e71f9c390e225594feebecafc/Deployment-Kit/ENGINE-COMPATIBILITY.md)。

## 上游 SGLang 路径能用来做参考，不是 Spark 已验证结论

SGLang `v0.5.20` 已有原生 `Glm5NextForConditionalGeneration`，实现了
KDA/RadixLinearAttention、mHC communicator、DSA/MLA、MoE 和视觉塔，因此它是有价值的
数值参考和小规模 smoke baseline。来源：
[SGLang v0.5.20 glm5_next.py](https://github.com/sgl-project/sglang/blob/v0.5.20/python/sglang/srt/models/glm5_next.py)。

仓库中存在两套时间/范围不同的 SGLang 记录：顶层 `DEPLOYMENT/` 给出后来在
**8×B200、TP8** 上跑过的 BF16 reference 配置；较早的 `Deployment-Kit/` 给出
**TP4/EP4** 通用脚本，但其 `VALIDATION.md` 仍将 live BF16/NVFP4 launch 标为
pending。两者都不是四台单卡 Spark 的实测结论。因此不应直接照抄任一启动命令：

1. 较早 Deployment-Kit 的验证记录把 **live BF16 launch**、tool protocol 和
   DFlash A/B 列为 pending；已通过的是包内单测与 launcher 语法。来源：
   [VALIDATION.md](https://huggingface.co/Blackfrost-AI/RED-SNOW-5.3-FLASH-BF16/blob/c0a7b6e3309db18e71f9c390e225594feebecafc/Deployment-Kit/VALIDATION.md)。
2. 顶层已跑配置要求 8 张 B200；较早 launcher 只传 `--tp-size 4` / `--ep-size 4`，
   没有 4 台单 GPU 主机必需的
   `--dist-init-addr --nnodes 4 --node-rank N`。SGLang 官方多机文档要求每台启动
   对应 rank：[顶层 TP8 配置](https://huggingface.co/Blackfrost-AI/RED-SNOW-5.3-FLASH-BF16/blob/c0a7b6e3309db18e71f9c390e225594feebecafc/DEPLOYMENT/SERVE-CONFIG.json)、
   [multi-node deployment](https://github.com/sgl-project/sglang/blob/v0.5.20/docs/docs/references/multi_node_deployment/multi_node.mdx)。
3. runbook 钉住的 image digest
   `sha256:b27fce60…` 是 `linux/amd64`；`v0.5.20-cu130` 同一 tag 的 arm64 digest 是
   `sha256:b0d8718a…`，index digest 是 `sha256:06e4f2ed…`。Spark 准备时必须改为
   arm64 pin 并重做本机 kernel smoke，不能继承 amd64 digest 的验证。来源：
   [Docker Hub tag API](https://hub.docker.com/v2/repositories/lmsysorg/sglang/tags/v0.5.20-cu130)。
4. 发布方 BF16 launcher 指定 Triton MoE、TileLang DSA prefill/decode、Triton linear
   attention、BF16 KV 和 FP32 recurrent state。这些 backend 在 GB10 / `sm_121` / arm64 /
   四机 NCCL 上的编译、数值和稳定性仍需实机证明。发布方没有给出 Spark
   实测证据。

## Mirage 本地准入清单

这是后续代码对照的最小清单，不是现在就实现的扩展项：

- Adapter 必须识别顶层 `glm5_next` 和嵌套 `text_config.model_type=glm5_next_text`，
  并接受 `model.language_model.*` 命名。现有 `matches()` 已完成识别，不需要另造
  family detector。
- 新增 BF16 Expert package/compiler 与对应 routed-expert kernel 路径，或者先获用户明确
  批准改用量化发布物。不能给 BF16 config 伪造 `quantization_config`来绕过现有
  FP8 compiler。
- 实现完整 `glm5_next` Model Plan compiler；现有 Adapter 的显式拒绝表明这不是
  补一个 model ID 或放宽 shape gate 就能通过的任务。
- Plan 必须表达 34 KDA + 11 DSA 的交错 layer map，不能把 45 层都编译成
  MLA/DSA。
- 必须有 mHC pre/post/Sinkhorn 与 4-stream residual state，不能降级成普通 residual。
- KDA 需要 Conv1D state 和 FP32 recurrent state 的 prefill/decode/reset/多 session 合同。
- DSA 需要 k-pool compression + visible tail + Top-2048 indexer，不能沿用无 k-pool 的
  753B indexer。
- Kernel shapes 必须重新绑定 H4096 / I2048 / E288 / Top8 / 42 MoE layers；路由语义
  虽与 sigmoid + correction-bias GLM 家族接近，也要用本 Target 做数值闭合。
- 首发若仅文本，要明确处理视觉 tensor 和 multimodal token；完整服务还要支持
  3 个 EOS、发布包 chat template、reasoning/tool-call protocol。
- 容量路径必须使用分布式 Expert paging/外存，不能将 SGLang TP4/EP4
  全量常驻当作四台 Spark 的可行基线。

## 下载前的最小准备

1. 全程钉住 revision `c0a7b6e3309db18e71f9c390e225594feebecafc`，不用漂移的
   `main`。若需镜像，只替换 endpoint 为 `https://hf-mirror.com`，model ID 与 revision
   保持不变。
2. 先获取并验证上述 metadata，然后在明确的 staging 目录做可续传下载。
   source weights 至少需约 643 GB；若还要保留转换后 Package，不能只按一份权重
   预留空间。
3. 120 shards 下载完成后按 HF LFS OID 验证新文件；未变的现有模型和运行时
   证据不重做全量 hash。
4. 先做 metadata/Plan 准入和单层 KDA、mHC、DSA indexer、MoE 数值 smoke；
   这些通过后再建全量包。服务切换、重启与线上实验仍需单独批准。
