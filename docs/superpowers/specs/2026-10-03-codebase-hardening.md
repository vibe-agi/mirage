# Mirage codebase review remediation specification

日期：2026-10-03。状态：待审阅的修复范围；尚未开始实现。

基线是 `135d287` 加当前工作区全部现有修改，而不是只取该 commit。
详细审查与复现保存在
`/home/developer/.cache/mirage-ops/codebase-review-20261003/REVIEW.md`。
本文件将实现所需的要求放进仓库，执行计划不依赖对话记忆。

## 目标和范围

修复以下 8 个已经复现或由构建证明的问题，保留公开接口已有的正常行为。
这些发现没有证明此前 DGX 重启或失联的根因；也没有给 int13 或 1M 上线背书。

| ID | 严重性 | 问题 | 必须达到的结果 |
|---|---|---|---|
| R1 | P1 | PromptLookup 回滚后保留旧索引，关闭 speculation 仍维护索引 | 固定长度 rollback/replay 不随轮数累计占用内存；关闭时不创建历史索引；draft 结果仍与直接扫描一致 |
| R2 | P1 | Worker 仅执行最低内存阈值退出，没有参与准入和取消 | 任一主机不足 8 GiB 都拒绝新请求，不足 6 GiB 都取消当前请求；两个 rank 在一致的模型执行边界停止 |
| F1 | P1 | 请求完整分词之后才检查队列及内存 | 在读取 body 和昂贵前处理之前限制准入；限制总输入字节及分词并发；客户端断开不能提前释放仍在运行的 blocking task 的额度 |
| R3 | P1 | 多个 Demand Set 部分持有 pin 后相互等待 | 未完成 acquisition 不持有无法满足整个必需集合的部分资源；可满足的请求继续取得进展，失败和退出均释放资源 |
| F2 | P2 | SIGTERM 等待 SSE 排空后才启动后端退出 | 收到信号立即开始后端关闭，与 HTTP 排空并行；退出流程有总截止时间 |
| P1 | P2 | 旧 pack_owner 恢复时接受被改坏的 durable prefix | receipt 保存并验证已持久化前缀的 SHA-256；损坏或不能验证的旧 receipt 不得发布结果 |
| H1 | P2 | host-only 默认 -Werror 构建失败 | 不放宽警告策略，无 CUDA 的默认 CPU 构建、测试可直接运行 |
| H2 | P2 | 默认测试依赖被忽略的 reports；CI 没有 Rust/C++ | 冻结 metadata 可从干净 checkout 验证读取；CI 执行 Python、Rust 和 CPU C++ 测试 |

## 全局约束

- 当前生产保持 int12；客户端保持 `CLAUDE_CODE_MAX_CONTEXT_TOKENS=131072`。
- 本轮代码修复不自动启用 speculation，不自动将客户端升到 1,048,576。
- 不改浮点运算顺序、量化或采样语义，不放宽 bit-exact 断言。
- H4 默认阈值保持 refuse/cancel/abort = 8/6/4 GiB，比较条件为严格小于。
- 每个 rank 保留独立最低阈值退出；不能以 Worker 单独退出正常 collective 来实现软取消。
- 当前生产 `demand_slots=1`；R3 修复要覆盖通用多 demand 配置，不能以禁用该配置代替修复。
- ExpertStore 激活之后不新增堆分配；新增元数据须计入 C++/Python 一致的容量账本。
- 保留现有用户修改、暂存状态和未跟踪源文件；新增修复的 diff、提交和回退必须能够单独识别。
- 先本机 CPU/协议验证。DGX 验收不得和生产服务同时争用剩余内存。
- 不把缺 fixture 改成 skip，不把新生成的预期值伪称原有冻结证据。

## 各修复的边界

### R1：有界的 prompt lookup

覆盖普通追加、截断、截断到零、checkpoint 重放、fork 和已接受的 speculative token。
索引中的有效位置及容器容量都必须有界；只删除逻辑记录却积累大量 vector 容量不合格。
关闭 speculation 时，模型输出和会话行为保持一致，长期运行不维护 lookup 历史。
典型复现：10,000 tokens → truncate(9,000) → append(1,000)，重复 1,000 轮。
现实现索引从 39,986 增至 4,035,986 条。

### R2：双机一致的内存保护

采用现有经过认证的控制连接增加同步健康查询/回复，先查询再准入。
在每次模型 run 返回的公共边界查询 Worker，设置 Leader 当前请求的取消标志；
不在已经发出的 GPU/NCCL 操作中途抛软取消。prefill 以现有 max_run_tokens 为边界。
查询不能改变位置、sampling、last-token 校验、checkpoint 或 pending verify。
健康回复必须验证身份、方向、序号、位置及载荷；断链按既有 fail-stop 处理。
无控制连接的单 rank 保持本机保护。启用保护的双机 V4.1 不允许缺少 Worker guard。
新增一次控制往返的实际成本必须在双机速度验收中测量，不预设为零。

### F1：前处理资源的生命周期

生成请求的准入额度覆盖 body、解析、渲染、分词、排队和执行，不重复计算同一请求。
生成请求最多一个 active 加 max_queue 个等待；队列满或后端死亡时不读取请求 body。
所有昂贵接口共享前处理上限：包括 Anthropic messages/count_tokens、Chat 和 Responses。
count_tokens 不依赖活后端，但同样受前处理资源限制；health/models 不被长请求占满。
保留每 body 64 MiB 上限；新增聚合输入/渲染字节预算默认 64 MiB、重型前处理并发默认 1。
这两个上限是可配置的服务资源限制，不宣称等于进程精确 RSS 上限。
保留实际提交前的 MemAvailable 复核；在前处理前增加同类检查。
错误保持各 API 的现有结构；认证检查先于资源昂贵的处理。

### F2：有截止时间的退出

信号到达即停止接受新连接，并启动后端 shutdown，不等待 SSE 先结束。
保留后端最多 120 秒正常退出期；kill/reap 再最多 5 秒；整个 HTTP/后端退出最多 130 秒。
超时和后端错误必须作为退出错误报告。期限测试使用注入的短 duration，不能每次等两分钟。
旧 `serve_router(router, address, on_shutdown)` 调用方可保持不变。

### P1：旧打包 receipt

只修改 `pack_owner` / `pack-owner-manifest` 使用的 receipt；已发布 index schema 保持 1。
新 receipt schema 为 2，增加 `durable_prefix_sha256`，包含 padding 的实际持久化字节。
先 fsync pack，再原子发布带 digest 的 receipt。恢复先验证承诺的前缀，再丢弃未承诺尾部。
schema 1 receipt 无法认证旧字节：明确拒绝并提示从新的输出目录重建，不自动删除旧数据。
保留正常断点续跑及不会重读已认证 range 的行为。

### H1 / H2：可复现构建和证据

增加 `runtime/host` 入口，C++20、CMake >= 3.24、OpenSSL 3.x；复用已有 targets 和警告策略。
nlohmann/json 保持 3.12.0 及现有归档 SHA-256；Rust 使用已提交的 Cargo.lock。
CPU CI 不包含真实 CUDA/NCCL/模型权重测试，但应明确列出仍需硬件执行的门。
大 metadata 可以确定性 gzip 保存，校验解压后的原始字节 SHA-256。
冻结 fixture 的读取不得依赖 SSH、开发机绝对路径或运行中的 DGX。

已经只读确认的恢复来源：

- Head `/home/null/Code/github/vibe-agi/mirage-claude/reports/`：3 份 GLM JSON，
  `deepseek-v41-flash-admission-20260919/{inspection.json,bounded-inputs/reference/config.json}`。
- Head `/home/null/.local/share/mirage/experiments/qwen3-resident.awf8sp/tensor-inventory-full.json`：
  原始 SHA-256 `89b7b8d035998feedee0aa8c4ebeb3c89b0c71402fb548cef5a1fa133bb50391`。
- Head `/home/null/.local/share/mirage/experiments/qwen3-native.eNaX8s/batch-check-3/`：
  测试列出的 8 份 proof 均存在，SHA-256 与现有测试一致。
- Head `/home/null/.cache/huggingface/hub/models--Qwen--Qwen3-30B-A3B-FP8/snapshots/d206ba732169f29bb77fbf80fc2c4b81d4d30782/config.json`：
  7,156 bytes，已核对既有 SHA-256
  `d33c579e6a0f520344712e22dfb9d6fa49ed23e43ce3f32f12daea43597eddae`。
  所有列出的原始文件均已定位；正式复制和入库时仍须再次核验摘要。

## 交付和上线界限

每项交付包含能在旧实现失败的回归、修复、相关既有测试结果和独立提交。
最后从隔离基线到最终分支做整体验证及独立 review，报告所有未执行/失败项。
CPU 测试通过只完成代码修复验收。

生产候选还必须经过：双机完整构建和产物身份检查、三个冻结 bit-exact 测试、
prefill/verify/16K 精确性、相同 harness 的速度比较、6 个真实 Claude Code 会话。
1M 另外要求真实长主会话、超限 subagent compact/继续及主会话 cache 保留验证。
任何一个必要门失败，保持或恢复 int12；版本编号变大本身不是晋级条件。
