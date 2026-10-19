# 双 DGX Spark：1017 部署与性能优化交接

记录时间：2026-10-19。用户要求先合并、提交当前代码，再由另一个 agent 做一版优化。本次交接不重新部署，不宣称性能优化或完整质量验收已经完成。

## 目标与当前状态

目标是在两台 DGX Spark 上运行 **官方 DeepSeek-V4.1-Flash-1017 + 1017 专用消融补丁**，改善 prefill、decode、缓存与实际 Claude Code 体验。不得通过降低精度、删除官方计算步骤、缩短上下文或关闭思考来冒充无损提速。补丁本身的质量影响也尚未完成完整对照。

线上已可试用，运行代码为 `95ed68dcd9baca4bcb1530e03e98a8e5f87eeb30`。本交接文档的后续提交不改变线上二进制。此前主分支为 `52b56ca562948595bb370042001e96bbfd97071c`；其工作区 32 个修改文件及 8 个未跟踪文件，逐字节等于开发分支首个快照 `d48022a` 中的对应内容，均已被提交历史包含。

合并前另保留了原文件归档与 stash `f2a702fc499992de99585fda541411a00f3dcc30`。该 stash 是备份，**不要直接 pop**：其中内容已在 `d48022a` 及后续修复中，重新套用会把旧改动重复叠加。

| 项目 | 当前值 |
| --- | --- |
| 主节点 | `null@spark-2a59`，Tailscale `100.64.0.9`，互联 `10.10.12.11` |
| 从节点 | `null@spark-33bb`，Tailscale `100.64.0.10`，互联 `10.10.12.21` |
| OpenAI 兼容地址 | `http://100.64.0.9:18971/v1` |
| Claude `ANTHROPIC_BASE_URL` | `http://100.64.0.9:18971`，不带 `/v1` |
| 模型别名 | `deepseek-v4.1-flash` |
| 上下文 / 会话槽 | 1,048,576 / 4；完整 1M 输入尚未实测 |
| 请求上限 | 服务端 3,600 秒；客户端 7,200,000 ms 不会覆盖服务端上限 |
| 缓存 | 无按时间失效的 TTL；槽位替换或重启会失效 |
| 当前生成 ID | `b53732025030a433cabcc9a788bdc78827e4ac37ee1820eac55fac4aced20283` |
| 当前启动 attempt | `4c8a81fe3337dbac2af8202f85477b00`，成功并闭合 |
| 服务状态 | 最后验收时 supervisor 正常，真实 Claude AUTH_TOKEN 调用通过 |

沿用现有认证文件，不把 API、HF、peer 或 lease 密钥复制到代码、日志或提示词。从本机连接从节点时，若主机名路由不通，已有有效方式为：

```sh
ssh -o HostName=100.64.0.10 -o HostKeyAlias=spark-33bb -o BatchMode=yes -o ConnectTimeout=10 null@spark-33bb
```

## 固定的模型身份

- 官方源：`deepseek-ai/DeepSeek-V4.1-Flash-1017@1bae0e1088993b9b82de08f59de5be5a34e42170`。
- 补丁：`drowzeys/keys-DeepSeek-V4.1-Flash-1017-Abliterated@1aa2ab915d75d7686ce28274877e764769552662`，文件 `wo_b_l10_35_1017.safetensors`。
- 补丁 SHA-256：`88324ceaa2c0754a2bdb4ef6bb388a088438e352358343e6c2c882009cdde864`；52 个配对的权重/scale 张量覆盖 L10–35。
- composition：`27c55f50276aed0a9791d0a3e924c8254ec59ca9d730df425fea1da5c5a73bc5`。
- profile：`deepseek-v41-flash-1017-mxfp4-sm121a-v1`。保留官方 MXFP4 专家权重与动态 FP8 激活，没有另做 NVFP4 转换。
- pair release build：`a37cba627eee3f32f05583536ca999e55d2e296b29ceb0d5593c6932b4ddea58`。

配置入口：[base](../../configs/models/deepseek-v41-1017-native-base.json)、[patched](../../configs/models/deepseek-v41-1017-native-drowzeys.json)、[组合与部署契约](../operations/model-compositions.md)。

## 相比用户所称“0731”的实际差异

最后在线旧部署的真实身份是 `nvidia/DeepSeek-V4.1-Flash-NVFP4@3431dde3247c13b5957f682b1e3c6fcae2566079`，代码为 `428e3be3e9d66fc96aa90fccfe367338f4cd9703`，generation 为 `613e584d3274b7ce31d5c5e5e685d6aeec1b0f3662672527ae0e0e727968fd7f`。不能将它、真正的 0731、参考文章的 103 tok/s 和不同历史优化 generation 混成一个基线。

| 方面 | 最后在线旧 NVFP4 | 当前 1017 | 判断 |
| --- | --- | --- | --- |
| 专家算术 | NVFP4 W4A4、group16 | MXFP4 W4A8、group32 | 不同数值路径，不能直接切旧格式声称质量等价 |
| 分片 | TP2 colsplit2，每卡全部专家的半列 | TP2 + EP2，每卡一半完整专家 | 1017 profile 当前不支持 colsplit2；需量测负载、通信和 miss |
| 通信实际环境 | RDMA：`NCCL_NET=IB`、`IB_DISABLE=0`、`PROTO=^LL128`、2 channels | `IB_DISABLE=1`、`PROTO=Simple`、16 channels | 优先验证能否恢复兼容的 RDMA 路径 |
| resident image | 约 6.47 GB，device allocation，`RESIDENT_DEVICE_COPY=1` | 同样大小，mapped allocation | 可优先做单变量比较；Spark 是统一内存，不是离散 GPU PCIe 回退 |
| 专家缓存 | 15,360 pages，8,187 slots，单页 9,957,376 B | 7,680 pages，4,338 slots，单页 18,800,640 B | 不能把槽数近乎减半误报为缓存字节减半 |
| 调度 | fixed 16K，duty 75%，overlap 开 | 相同 | 10 月 17 日另一优化基线曾用 adaptive 32K / 100%，须区分 |
| 上下文 / 缓存槽 | 1M / 4 | 1M / 4 | 不是新增差异 |
| 投机解码 / lookahead / joint decode | 关 / 关 / 0 | 关 / 关 / 0 | 不能把回归归因于“这次关闭了投机” |
| 默认 thinking effort | 75 | 75 | 最后旧部署与当前相同 |

1017 新增官方要求的 attention 输出 group32 FP8 Q/DQ，位于逆 RoPE 后、WO-A 前，decode 和 prefill 均需要。不能删除以换速度。当前 MXFP4 已有自研融合 FP4→FP8 MMA GEMV，并非未优化的逐元素参考实现。[分片约束](../../src/mirage/adapters/deepseek_v41_plan.py)、[MXFP4 内核](../../runtime/backends/deepseek_v41_ffn/cuda/fp4_gemv_m1.cu)、[NVFP4 内核](../../runtime/backends/deepseek_v41_ffn/cuda/nvfp4_projection.cu)、[attention Q/DQ](../../runtime/backends/deepseek_v41_ffn/cuda/decode_twins_v41.cu)。

运行库哈希检查旧版已存在；`95ed68d` 的改动是 native 两台并行 8 秒状态检查及返回时刷新 telemetry。不能未经计时就说“新加哈希检查导致变慢”，也不能关闭完整性检查或放松 lease 来提速。[guard](../../runtime/experiments/deepseek_v41/nvfp4/guard.py)、[controller](../../runtime/experiments/deepseek_v41/nvfp4/deploy.py)。

## 已有测量及其边界

| 场景 | 已记录数据 |
| --- | --- |
| 旧优化版 10 月 17 日，短输入、128 输出、热态 | 21.77 / 21.87 tok/s；更早实验也存在约 11.5 tok/s 的记录 |
| 当前 1017，29-token 短输入、128 输出 | 首次 7.23 tok/s；重复 11.74 tok/s；TTFT 1.797 → 0.080 秒 |
| 旧优化版 16K prefill | 约 12.77–13.23 秒 |
| 当前 16K 输入 | TTFT 21.72 秒；随后缓存命中 16,399 tokens，检索答案正确 |
| 当前短缓存，间隔 30 秒 | TTFT 1.137 → 0.092 秒，命中 29 tokens |

**这些不是同 prompt、同 generation、同冷暖状态的受控 A/B，不能计算严格的回归比例。** 先冻结统一测试集，分开统计 prefill、TTFT、decode、思考 token 和可见正文等待，再比较改动。不要用首 token 或极短响应的速率代替持续解码吞吐。

工具调用、工具结果续接、SSE、超长输入拒绝、真实 Claude 接入已通过。关闭 thinking 的四题小面板为 **3/4**：依赖关键路径题期望 7，返回 9；保持同题同 oracle，恢复默认 thinking 后答对，耗时 28.405 秒、239 输出 tokens。保留原失败记录；这不证明完整质量等价。完整官方 reference/base-vs-patch 对照、完整 1M 输入和更广负载测试仍未完成。

## 机器上的接管位置

定义 `ROOT=/home/null/mirage-v41-1017-adoption-20261018`，`OLD=/home/null/mirage-nvfp4-20261008`。

- 当前源码：`ROOT/latest-95ed68dcd9ba-source`，为已封存的部署输入；不要原地编辑。
- 当前 operator：`ROOT/llc2-95ed68dcd9ba-operator.py` 及同名 `.json`。
- 当前 recipe：`ROOT/native-long-request-preparation-95ed68dcd9ba/draft.json`。
- 当前状态目录：`ROOT/native-service-generations-95ed68dcd9ba/4c8a81fe3337dbac2af8202f85477b00`。
- 当前 owner 目录：`ROOT/first-model-perf-owners-v3/<generation-id>`；`intent.json` 的 `native_env` 和 `frontend.log` 比单看 manifest 默认值更能反映实际启动参数。
- 两机已验收模型：`ROOT/native-destinations-3b6d85099f1fa452760318e41c237d441e9ddbe4/patched/rank0`、`rank1`。运行时代码是 95ed，但模型目录仍为 3b6d，这是正常的复用，勿改名或重新封存。
- release：`ROOT/native-finalization-inputs-95ed68dcd9baca4bcb1530e03e98a8e5f87eeb30/patched/release.json`。
- `mirage-supervisor.service` 与 `mirage-native-health-alias.service` 正常。当前 ROOT pause 已移除，OLD pause 保留用于防止旧服务争抢设备。
- 旧代码及回滚数据保留在 OLD；旧测速在 `/home/null/claude-perf-20261011/{drift-20261017,restore-adaptive-20261017}.jsonl` 和 `OLD/first-model-perf-*/perf-*.json`。

完整操作证据位于原开发 worktree 的 ignored 目录 `reports/v41-1017-adoption-20261018/`，用 `git worktree list` 找到；不需要重新下载权重。重点读：

- `controller-handoff-current.md`：线上配置、验收、路径和风险边界。
- `0731-1017-deployment-diff-evidence.json`：本次从实际 manifests、intents、启动日志与历史测速采集的只读证据。
- `0731-1017-source-performance-diff.md`：带源码位置的性能差异分析。
- `native-first-protocol-cache-smoke-95ed/result.json`、`native-first-api-smoke-95ed-original-failure.json`、`native-capability4-default-thinking-95ed.json`。
- `native-current-serving-final.json`、`native-long-request-cache-check-95ed.json`、`native-service-95ed-helper-handoff.md`。

## 合并前验证记录

本次没有改运行时代码，验证对象仍是已部署的 `95ed68d`。新增的只有本文。独立只读审查确认可以作为后续优化的代码检查点合并；报告是 `handoff-merge-review.md`。

- native source/stage/promotion/release、reference identity、overlay、composition 和 FP4 gate 相关 Python 检查：475 通过、1 跳过；8 个旧 composition fixture 因 macOS 缺少 Linux `renameat2` 报错。原日志 `handoff-native-scoped-tests.log`，不宣称整条命令通过。
- native deploy/lifecycle/operator 及受影响旧 controller 合约：201 通过，日志 `handoff-controller-tests.log`。
- Rust `cargo test --locked --manifest-path runtime/services/deepseek_v41_agent/Cargo.toml --lib`：199 通过、1 忽略。`--test dsv41_fixtures --test dsv41_1017_fixtures`：5 通过、1 忽略。
- C++ target manifest、session backend、cursor backend 三个目标重新构建后，CTest 3/3 通过；日志 `handoff-cpp-native-tests.log`。未重新占用线上 GPU 跑组件测试；部署前的 14 项实际 GPU 组件证明保留在原操作报告中。
- 全量检查没有全绿：最初使用的旧虚拟环境缺少 pytest；Python packing/pidfd 用例也有失败。全量 C++ 在本机缺少 Linux `io_uring.h`，TP2 目标缺少 `POLLRDHUP`。这些失败日志保留，相关旧文件与原 main 内容一致。
- 全量 Rust 在 `backend_death::requests_after_a_backend_error_event_are_still_served` 失败：旧 fixture 的 protocol-v2 `done` 带不支持的 `completion_tokens` / `forward_steps`。该 fixture、严格 parser、Cargo manifest/lock 与原 main 的 blob 相同，属于交接中保留的旧问题，没有为了通过测试放宽生产协议。

上述结果支持保存当前已部署代码和继续优化；不等于全项目 CI、完整模型质量或性能目标均已达成。

## 下一个 agent 的执行顺序

1. 从合并后的 main 建立自己的分支；检查工作区和 AGENTS.md。若存在 `.codegraph/`，先用 CodeGraph 定位代码，不自动重建索引。
2. 只读确认线上模型、generation、实际 env、服务健康与是否正在接收请求；保存当前基线，暂不重启。
3. 先准备不改变权重/计算语义的一版优化，优先检查 RDMA、NCCL 协议与 channels、resident device placement、prefill 调度；每次单变量测量。现有准入可能拒绝直接改环境变量，应沿正式配置/发布路径实现。
4. 再根据 profile 评估 EP2 路由不均衡、专家 miss、通信占比、MXFP4 融合和列切分移植。未证明质量等价前，不把旧模型激活校准或 NVFP4 重量化套给 1017。
5. 先提交可审查代码与 CPU/数值测试结果，再做受控部署。保留当前可用版本与回滚；新构建须有真实的新 source/build/release/evidence，不篡改旧验收记录。不要重新下载、转换或复制全部模型，除非改动确实需要。
6. 交付同条件前后数据：TTFT、prefill tok/s、持续 decode tok/s、缓存命中/延迟、实际 Claude 工具任务耗时，以及质量检查结果和已知失败。

本次是把现有部署代码作为后续优化基线交接，不是宣布“已无可优化”。
