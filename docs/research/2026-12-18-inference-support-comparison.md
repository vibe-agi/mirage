# Mirage 四款模型的推理支持与长程 Agent 正确性

**结论。** Mirage 的模型适配存在可复现的语义偏差。对当前 Ergo 的跨轮重复，证据最强的是历史中反复出现同一错误会改变下一步选择。网关能看到失败，当前的工作流却缺少通用的停滞处理。还没有同权重跨引擎的证据，不能把首次错误归因给 Mirage、量化或原始模型。

本轮以 `1b0d15ad` 为基准，只读核对运行中的配方注册和机器上实际挂载的文件，在本地 CPU 比较请求、模板和输入 token。当前运行的是定制版 Ergo。下文把本轮测量、以前的四机记录和上游公布的支持范围分开。没有切模或重跑 GPU 基准。

## Mirage 的请求到达模型时发生了什么

[网关](../../runtime/experiments/deepseek_v41/tp4/miraged/gateway.py#L1033)按配方分流。Ergo 两个版本和 DeepSeek 1214 由网关把 Messages 转为 Chat Completions。GLM 走 [glm_front.py](../../runtime/experiments/glm53_flash/engine/glm_front.py#L1559)，Kimi V2 走 [serve.py](../../runtime/experiments/kimi_k31/serve.py#L349) 自带的转译器。Kimi 部署包与仓库文件版本有差异，本轮用部署副本，实际请求转换函数的语法树与仓库一致。未把旧版 DeepSeek 1017 和 Kimi 旧配方计入本轮验证。

用相同的 `/v1/messages` 请求，设置 `thinking.type=adaptive`、自动选工具，让同一个函数读两个不同编号，再按相反次序交回结果。一次只改一个字段。Ergo 和 DeepSeek 经本地真实网关和模拟上游，GLM 和 Kimi 直接调用其前端函数。没有执行外部工具。

| 单独改变的条件 | Ergo 3.08 | DeepSeek 1214 | GLM FP8 / NVFP4 | Kimi V2 |
|---|---|---|---|---|
| 仅将 `tool_result.is_error` 设为真，保留相同正文 | 加入错误标记 | 加入错误标记 | **输入完全不变** | 加入错误标记 |
| `output_config.effort` 从 `low` 改成 `max` | 没有分档，符合[固定思考强度](https://huggingface.co/Amazon-FMR/Ergo-bf16#bias-risks-and-limitations)的模型特性 | 传给引擎，预算分别为 50 和 100 | **前端和挂载模板均无差别** | **两次均按 max 编码** |
| `disable_parallel_tool_use=true` | 送出 `parallel_tool_calls=false` | 同左 | **转译时丢失** | 转译保留，**生成路径未使用** |
| 有效 ID 的工具结果正序与逆序 | 还原原调用顺序 | 还原原调用顺序 | 还原原调用顺序 | 还原原调用顺序 |

对照 [vLLM 的 Messages 转换](https://github.com/vllm-project/vllm/blob/main/vllm/entrypoints/anthropic/serving.py#L733-L778)，它将思考强度和并行限制分别映射给 Chat 请求。字段送达和解码器实际约束是两件事。表中前两列的并行限制只验证到请求和代码路径，本轮没有实测 GPU 输出调用数。错误标记一行比较的是 Mirage 各路径的可区分性。

### Ergo 重复能定位到哪一层

- **真实故障。** [事故回放](../operations/inference-correctness.md#L129-L135)记录了连续 366 轮相同操作和错误，调用 ID 每次都变。缓存快照中能找到 208 个带错误标记的工具结果，其中 189 个相同。另一个 46 轮片段中工具返回成功，可能是有效轮询。不能仅凭界面进度文字相似就把两个片段算成同一个故障。
- **历史对照。** 复核了 12 月 18 日已有的定制版四机合成记录，二进制 `f7c36c2b`。任务要求站点 4 不存在时转查 9。关闭 KV 复用，以贪心解码比较生产配置和同时关闭 DSpark、查表的配置。中英文输入分别固定在 375 和 377 token。六次均失败在 4 时，两种配置都再次选 4。改成依次失败在 5、6、7、8、2、4，最后一次失败与总长度不变，两种配置都选 9。中文六次相同失败后追加一条明确指令也选 9。按 `temperature=1, top_p=0.99` 复测的四个种子里，两种配置各有两次又选 4。这是小样本的下一步决策，不能估计线上循环发生率。
- **能排除的范围。** 该样例中重复历史足以影响下一步，投机、KV 命中和外部客户端都不是复现这一步的必要条件。之前用[官方模板](https://huggingface.co/Amazon-FMR/Ergo-bf16/blob/173c7520f36aca27fd694aeb5835c42b1a182827/chat_template.jinja)核对过 25 组输入，每组分别以字符串和对象表达参数。两端使用相同表达时共 50/50 组 token 一致。这没有覆盖流式响应经过客户端再回填的全过程。
- **仍未隔离的差异。** [定制版](../../runtime/experiments/ergo/deploy/recipes_dgpp_exl3.json#L12-L30)包含 39 层 6 位权重拼接，社区 BF16、普通 EXL3 与它不能混作同一基线。[普通 EXL3 在启用草稿时出现过贪心分叉](../operations/inference-correctness.md#L56-L62)，定制版短题全一致无法证明更长历史也一致。先在相同权重、相同输入 ID 下找出首次分叉，再单独比较权重版本。

### DeepSeek 1214 的正文与模板标记混淆

[当前配方登记的 dgpp 基线](../../runtime/experiments/ergo/deploy/recipes_dgpp_exl3.json#L3-L10)为 `8bb8791`。本地构建树的 [dsv41_prompt.cpp](https://github.com/HawkBearPig/dgpp/blob/8bb8791/src/text/dsv41_prompt.cpp#L314) 和 [tokenizer.cpp](https://github.com/HawkBearPig/dgpp/blob/8bb8791/src/text/tokenizer.cpp#L980) 与该版逐字一致。它将模板与正文合成字符串后统一分词，丢失了哪些字符来自模板的信息。当前修改版权重目录里的 `encoding.py` 和 `tokenizer.json` 分别与[官方 1214 编码器](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/encoding/encoding.py#L156)及其词表相同。官方要求用 `tokenize_prompt` 保留生成结构的边界。

本轮在 CPU 上分别调用当前 C++ 文本库与上游 [dgpp `ebb753ab` 的 1214 编码路径](https://github.com/HawkBearPig/dgpp/blob/ebb753abb3e1a4d9385ee52967fb01d7e4d9aab6/src/serve/frontend.hpp#L158-L174)。后者单独编译上游的提示和分词源码，其余依赖沿用本地库。参考端用 `encode_messages` 接 `tokenize_prompt` 和 `tokenizers 0.22.2`，逐个比较输入 ID。

| 文本输入 | 当前路径 | 上游编码模块 | 官方参考 |
|---|---|---|---|
| 普通文本、工具正序、工具逆序，各测低、高、最高、关闭思考 | 12/12 一致 | 12/12 一致 | 12 组 |
| 用户正文引用文档中的 `<think>` | 39 个 token，首差下标 31 | 40 个，完全一致 | 40 个 |
| 工具结果引用同一个标签 | 395 个 token，首差下标 377 | 396 个，完全一致 | 396 个 |

[上游做法](https://github.com/HawkBearPig/dgpp/blob/ebb753abb3e1a4d9385ee52967fb01d7e4d9aab6/src/text/dsv41_prompt.cpp#L367-L381)区分旧版和 1214，并为不同格式设置独立的提示版本。回移时应保留这个区分，复核原始文本接口以及旧 KV 的隔离与回滚。这里只验证到分词。没有证据表明这两类引用导致了历史 `hmm` 循环。[此前 203,942 token 对照](../operations/inference-correctness.md#L78-L109)固定相同输入 ID，关闭草稿、查表和 KV 复用后，官方和修改版权重都出现重复。

### GLM 与 Kimi 的具体差异

**GLM。** 两个已登记配方挂载的是 RED-SNOW 模板，摘要前缀 `f987a112`。测试同时覆盖有工具和无工具的情况。即使传入自定义系统消息，模板也会保留调用者原文并额外写入固定角色和宽泛的授权假设。[官方模板](https://huggingface.co/zai-org/GLM-5.3-Flash/blob/main/chat_template.jinja#L1-L4)没有这段角色，并且会随强度改变。衍生版的默认温度为 0.7，[官方配置](https://huggingface.co/zai-org/GLM-5.3-Flash/blob/main/generation_config.json)为 1.0，两者 `top_p` 均为 0.95。应把权重、模板和默认值作为同一配方标明，单独验证中性配置，避免静默替换已发布的衍生版模板。

[工具结果转换](../../runtime/experiments/glm53_flash/engine/glm_front.py#L1346-L1368)假设错误已写在正文中。[请求转换](../../runtime/experiments/glm53_flash/engine/glm_front.py#L1536-L1618)未传递并行禁令和强度。保持正文为 `status_a`，单独切换上述三个字段中的任意一个，转换后的请求与选项均完全相同。即使手动传入强度，挂载模板也不会使用它。仅改网关无法修复这两层差异。

**Kimi。** [官方模型卡](https://huggingface.co/moonshotai/Kimi-K3.1-Pro#5-model-usage)和 [SGLang 示例](https://docs.sglang.io/cookbook/autoregressive/Moonshotai/Kimi-K3.1-Pro)允许顶层 `reasoning_effort`。[本地 Prompt](../../runtime/experiments/kimi_k31/chat.py#L58-L94)仅在显式打开 `enable_thinking` 后才读取强度。单独传顶层 `high` 时仍关闭思考。Messages 的 `adaptive` 能打开思考，但强度没有送达。相同双工具请求要求 `low` 时实际得到 323 个 token，与官方 `max` 完全相同，官方 `low` 是 324 个。

绕开转换层显式设置开关与强度后，普通文本、正序、逆序各测四种状态，对照 [Kimi 编码器](https://huggingface.co/moonshotai/Kimi-K3.1-Pro/blob/c51ef0766d2cef8b78c972f97710245f9866c939/encoding_k3.py#L584)全部 12 组 ID 一致。两端使用同一个本地 BPE 实现，词表及特殊标记配置与部署副本一致。它验证了模板拼装，未独立验证 BPE 实现、视觉输入、采样或 GPU 推理。

## 跨模型的三个缺口

1. **工具调用完成之后缺少持续的进度判断。** [OpenHands](https://github.com/OpenHands/software-agent-sdk/blob/main/openhands-sdk/openhands/sdk/conversation/stuck_detector.py)在 Agent 层同时检查动作、观察结果、交替循环和连续独白。[Claude Code 的工具钩子](https://code.claude.com/docs/en/hooks#pretooluse)也提供了执行前检查点。Mirage 的[已有保护](../../runtime/experiments/deepseek_v41/tp4/miraged/anthropic_compat.py#L488-L548)能识别完全相同的失败周期，但[只在转译路径拦截](../../runtime/experiments/deepseek_v41/tp4/miraged/gateway.py#L1361-L1366)。当参数发生变化、工具均成功或进入原生 Messages 路径时，不能依靠它判断任务是否推进。执行端更适合依据任务状态区分等待、重试、停滞和下一步操作。
2. **长上下文计数与生成输入分离。** [vLLM](https://github.com/vllm-project/vllm/blob/main/vllm/entrypoints/anthropic/serving.py#L1263-L1298)统计渲染后的输入 ID。[Kimi](../../runtime/experiments/kimi_k31/serve.py#L349-L360)也用生成时的 Prompt。[Mirage 转译路径](../../runtime/experiments/deepseek_v41/tp4/miraged/gateway.py#L1143-L1151)返回字符估算并通过响应头标注。本轮本地 Ergo 站点样例用结构化参数和官方模板分词，0、6、360 轮的估算值为 94、364、16,644，对应分词值为 147、375、13,827。偏差随输入变化，可能影响压缩时机。没有复现连接拒绝。
3. **推理回归覆盖了单次应答，缺少多轮反馈。** [验收脚本](../../scripts/verify_inference.py#L69-L92)的六题使用贪心、关闭思考，工具题止于首次调用。[比较函数](../../scripts/verify_inference.py#L150-L164)按模型族与模型名检查身份，而登记的 GLM FP8 和 NVFP4 同用一个服务名。两份结果仅凭名称无法确认权重与配方相同。保留原有短题，补记配方、权重版本、模板及推理开关，再加入工具结果回填后的下一步判断。

## 建议执行顺序

| 优先级 | 工作 | 用户可见的验收结果 |
|---|---|---|
| P0 | 用同一组多轮轨迹先复验 Ergo，覆盖首次失败、重复失败、成功轮询和换方案后成功。逐轮比较客户端返回的历史、模型输入、目标解码和投机结果 | 能指出最早在哪一轮丢失信息或改变选择。工具失败后可换方案或明确停下，有进度的轮询正常继续 |
| P0 | 回移 DeepSeek 1214 编码修正。GLM 显式标注衍生配方并保留工具失败信号 | 文档和工具日志中的普通文字按原义进入模型。用户能辨认所用配方，失败和成功不会渲染成同一输入 |
| P1 | Kimi、GLM 分别传递并落实支持的思考与并行选项。明确反馈无法兑现的选项。让计数与生成共用分词路径 | 请求的档位可核对，要求串行时每次至多产生一个调用，压缩依据可与生成输入对照 |
| P1 | 在能看到执行结果的 Agent 层处理停滞。分开记录任务完成率、无效重复次数、合法轮询误拦截和性能 | 既能确认任务是否完成，也能单独判断提速有无质量损失 |

## 上游支持范围

截至 2026-12-18，vLLM 和 SGLang 都提供这四款模型的部署配方。下表按**思考解析器 / 工具解析器**列出配置。只列一个名称时，两项使用同一解析器。合并状态指上游主分支，配方和权重发布不能证明特定量化在 Mirage 上的多轮行为一致。「未确认」表示未找到对应版本的一手证据。

| 模型 | vLLM | SGLang | Transformers | llama.cpp | dgpp |
| --- | --- | --- | --- | --- | --- |
| Amazon-FMR Ergo 1.1T | [nightly 配方](https://recipes.vllm.ai/Amazon-FMR/Ergo)用 Rust 前端和 `ergo` | [内置适配器](https://docs.sglang.io/cookbook/autoregressive/Amazon/Ergo)直接读 CONTROL token ID，两项留空 | [原生实现](https://github.com/huggingface/transformers/blob/main/docs/source/en/model_doc/ergo.md)，[官方建议 BF16](https://huggingface.co/Amazon-FMR/Ergo#get-started) | [模型已合并](https://github.com/ggml-org/llama.cpp/pull/33485) | [社区 EXL3 3.08 bpw v2](https://github.com/HawkBearPig/dgpp/blob/master/docs/model_cards/Ergo-EXL3-3.08bpw-v2.md) |
| DeepSeek-V4.1-Flash-1214 | [1214 配方](https://github.com/vllm-project/vllm/blob/main/recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml)中 tokenizer 和两项解析器均用 `deepseek_v41` | [`deepseek-v41` / `deepseekv41`](https://github.com/sgl-project/sglang/blob/main/docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx)，默认关闭思考 | [V4.1 Flash PR](https://github.com/huggingface/transformers/pull/50919) 尚未合并 | [V4.1 已合并](https://github.com/ggml-org/llama.cpp/pull/31086)，另有 [1214 转换版 GGUF](https://huggingface.co/ggml-org/DeepSeek-V4.1-Flash-1214-GGUF) | [官方 1214 权重](https://github.com/HawkBearPig/dgpp/blob/master/docs/model_cards/DeepSeek-V4.1-Flash-1214.md)，MXFP4 / FP8 |
| GLM-5.3-Flash | [`glm47`](https://recipes.vllm.ai/zai-org/GLM-5.3-Flash)，tokenizer 用 `glm5_next` | [`glm45` / `glm47`](https://docs.sglang.io/cookbook/autoregressive/GLM/GLM-5.3-Flash) | [原生图文模型](https://github.com/huggingface/transformers/blob/main/docs/source/en/model_doc/glm5_next.md)，未含 MTP 层 | [GLM5-Next 已合并](https://github.com/ggml-org/llama.cpp/pull/27773) | [社区 NVFP4 / FP8 混合包](https://github.com/HawkBearPig/dgpp/blob/master/docs/model_cards/GLM-5.3-Flash-NVFP4-FP8.md) |
| Kimi K3.1 Pro | [`kimi_k3`](https://recipes.vllm.ai/moonshotai/Kimi-K3.1-Pro) | [`kimi_k3`](https://docs.sglang.io/cookbook/autoregressive/Moonshotai/Kimi-K3.1-Pro) | 原生 K3.1 未确认，[在研 PR](https://github.com/huggingface/transformers/pull/48890) 针对 K3 | [文本](https://github.com/ggml-org/llama.cpp/pull/31779)和[视觉](https://github.com/ggml-org/llama.cpp/pull/31980)均已合并 | [上游模型清单](https://github.com/HawkBearPig/dgpp#readme)未确认 |

## 影响多轮工具调用的编码差异

**并行调用的关键是结果归属。** 假设最先发出的调用最后完成，客户端仍需保留每个调用的 ID 和对应结果，让各模型的编码器按自身格式恢复顺序。只检查首轮能否生成 `tool_calls` 会漏掉下一轮的错配。尤其当两次调用使用同一个函数、参数分别指向不同文件时，函数名本身不足以确定哪个结果属于哪个文件。

- **Ergo** 的[官方模板](https://huggingface.co/Amazon-FMR/Ergo/blob/main/chat_template.jinja#L60)在每条助手消息中写入 `<ctrl1>…<ctrl2>`，无思考时也保留空块。每次调用的名称与参数用 JSON 写在 `<ctrl3>…<ctrl4>` 内。模型看到的调用没有 ID，模板按 `tool_call_id` 对齐连续结果，未匹配项排在最后。[模型卡](https://huggingface.co/Amazon-FMR/Ergo#recommended-sampling-parameters)建议 `temperature=1.0`、`top_p=0.99`。
- **DeepSeek 1214** 以 [`encoding.py`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/main/encoding/encoding.py) 为准，[模型卡](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214#prompt-encoding)仅将 Jinja 作为参考。[DSML](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/main/encoding/README.md) 的 `<｜DSML｜ calls>`、`invoke` 和 `parameter` 标签名均带前导空格。思考模式下，有工具声明时保留全部思考，无声明时默认清除最近用户请求之前的思考，工具结果自身不算新请求。返回的工具结果按调用顺序排列，同一轮可包含多次调用。官方建议 `temperature=top_p=1.0`、输出预算至少 256K，[dgpp 模板](https://github.com/HawkBearPig/dgpp/blob/master/docs/model_cards/DeepSeek-V4.1-Flash-1214.md#chat-encoding)仍默认 32,768。
- **GLM-5.3-Flash** 的[模板](https://huggingface.co/zai-org/GLM-5.3-Flash/blob/main/chat_template.jinja#L143)用 `<tool_call>`、`<arg_key>`、`<arg_value>` 编码调用，非字符串值按 JSON 写入。结果 ID 缺失、重复或无法匹配时保留输入顺序。[`clear_thinking` 默认关闭](https://huggingface.co/zai-org/GLM-5.3-Flash)，即便开启，最后一条用户消息之后的思考仍会保留。
- **Kimi K3.1 Pro** 的[模型卡](https://huggingface.co/moonshotai/Kimi-K3.1-Pro#5-model-usage)要求逐轮原样回传完整助手消息，包括 `reasoning_content` 和 `tool_calls`。其 [XTML 编码器](https://huggingface.co/moonshotai/Kimi-K3.1-Pro/blob/main/encoding_k3.py#L383)用任意格式的调用 ID 匹配结果，再按调用顺序从 1 编号。匹配成功后以原调用的函数名为准。一组连续结果中只要有一条无法匹配，就保留整组原顺序。参数支持带类型的 `argument` 或对象级 `json` 块。结构标记与用户、工具文本分开编码，后者即使出现 `<|open|>` 也按普通文本处理。

**思考开关和思考预算应分别核对。** [SGLang 的 V4.1 配方](https://github.com/sgl-project/sglang/blob/main/docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx)中，指定非 `none` 的 `reasoning_effort` 会开启思考。[1214 编码器](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/main/encoding/encoding.py#L584)仅在思考模式下写入预算，接受 1–100 的整数，`low`、`high`、`max` 分别映射到 50、75、100，省略时用 `high`。[GLM](https://huggingface.co/zai-org/GLM-5.3-Flash) 和 [Kimi](https://huggingface.co/moonshotai/Kimi-K3.1-Pro#5-model-usage) 的三个档位名称相同，省略时均用 `max`。
