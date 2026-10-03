# HTTP Resource and Shutdown Safety Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 在前处理之前控制请求资源，并保证 SSE 停滞时服务仍能按期关闭。

**Architecture:** 将 Engine admission 变为可传递的 RAII reservation，
HTTP 在读取 body 前获得它；前处理使用独立、有生命周期所有权的字节/并发预算。
退出信号同时启动 HTTP drain 和 backend shutdown，由总期限约束两者。

**Tech Stack:** Rust 2024，Axum 0.8.7，Tokio 1.48.0，现有 Cargo.lock。

**Spec:** [F1/F2 及全局约束](../specs/2026-10-03-codebase-hardening.md)

## Global Constraints

- 生产 int12；客户端 131072；不改变 prompt/tokenizer、协议成功响应或子代理隔离策略。
- 每 body 64 MiB；聚合前处理字节预算默认 64 MiB；重型前处理并发默认 1。
- generation admission = 1 active + max_queue 等待；一次请求不能双重占用或提前归还额度。
- backend graceful 120 秒、kill/reap 5 秒、整个退出流程 130 秒。
- 不增加第三方依赖来解决已有 Tokio/Axum 可以表达的生命周期问题。

## Review Focus

- 已满队列下 body 尚未被读取、认证失败的慢 body：Task 1。
- chunked body 无 Content-Length、超聚合预算、渲染文本超预算：Task 1。
- 客户端在 spawn_blocking 执行中断开，额度仍保留到任务结束：Task 1。
- count_tokens 受限但不依赖活后端；health/models 保持可用：Task 1。
- 永久停滞 SSE、backend 不退出、提前 bind/serve 错误、重复退出信号：Task 2。

---

### Task 1: 前处理之前的准入与全生命周期额度

**Files:**
- Create: `runtime/services/deepseek_v41_agent/src/admission.rs`
- Modify: `runtime/services/deepseek_v41_agent/src/{lib.rs,engine.rs,v4_service.rs}`
- Test: `runtime/services/deepseek_v41_agent/tests/http.rs`
- Create: `runtime/services/deepseek_v41_agent/tests/admission.rs`

**Interfaces:**
- `Engine::try_reserve(self: &Arc<Self>) -> Result<AdmissionPermit, SubmitError>`。
- `Engine::submit_reserved(self: &Arc<Self>, job: Job, permit: AdmissionPermit)
  -> Result<mpsc::UnboundedReceiver<JobEvent>, SubmitError>`；保留 submit(job) 并让它复用 reservation。
- 新 `admission` 模块拥有 `PreprocessBudget` 和 `PreprocessLease`，
  `PreprocessBudget::new(max_requests: usize, max_bytes: usize, max_heavy: usize) -> Arc<Self>`，
  `PreprocessBudget::try_enter(self: &Arc<Self>) -> Result<PreprocessLease, SubmitError>`，
  `PreprocessLease::try_charge(&mut self, bytes: usize) -> Result<(), SubmitError>`。
  `PreprocessLease::acquire_heavy(&self)` 是 async 方法，返回 `Result<OwnedSemaphorePermit, SubmitError>`；
  等待 heavy 额度时已经占有有界的 request reservation，尚未读取 body。
  lease 的资源所有权可通过 Arc 共享给实际 blocking task，最后一个 owner 释放。
- `ServiceConfig` 增加 `preprocess_max_bytes: usize` 默认 67,108,864，
  `preprocess_concurrency: usize` 默认 1；环境配置使用
  `MIRAGE_PREPROCESS_MAX_BYTES` / `MIRAGE_PREPROCESS_CONCURRENCY`，均验证大于零。

- [ ] **写失败测试。** max_queue=1，真实 Engine 上一个 active、一个 queued；
  再对三种 generation API 发送 Body stream，读取它会递增测试计数，
  `assert(overloaded && body_poll_count == 0)`。后端死亡也必须在读取 body 前返回既有 unavailable。
  通过真实 HTTP 路由覆盖无 Content-Length 和小测试字节预算，
  `assert(aggregate_bytes_never_exceed_limit && next_request_succeeds_after_release)`。
  在受控阻塞的外部 tokenizer 阶段断开客户端，完成前新的 heavy task 不得进入；
  完成后额度归还。健康检查仍返回；count_tokens 不依赖后端存活但使用相同 heavy budget。
- [ ] **验证失败。** `cargo test --locked --manifest-path runtime/services/deepseek_v41_agent/Cargo.toml --test http --test admission`。
  旧实现必须在 overload 请求读取 body/启动前处理，或在 detached tokenizer 存活时错误归还额度。
  新 API 尚未存在导致的编译失败不能替代 HTTP 行为 red。
- [ ] **实现早期准入。** generation routes 在 body extractor 之前执行认证、backend/memory/queue 检查及 reservation；
  reservation 传到 submit_reserved，Engine 保留执行前检查并持有额度直到请求真正结束。
  heavy lease 在解析/渲染前取得，body 用增量收费的有界 reader，chunked 请求亦受限。
  byte lease 记录总数，不能为每个单字节 chunk 分配一个独立永久记录。
  rendered segments 同样纳入预算；超过预算返回现有 overload 结构。
  解析/渲染及 tokenize 的所有临时数据归属受控阶段；blocking closure 持有必要 lease，
  不能只由等待 JoinHandle 的 async caller 持有；generation AdmissionPermit 的共享 owner
  也要随 blocking task 存活。计数接口不消耗 generation 后端队列。
  health/models 不经过 heavy 限流。维持各协议现有错误格式和 stream/non-stream 行为。
- [ ] **验证通过。** 重跑目标测试，再运行整个 Cargo test；
  max_queue=1 时验证两次请求可服务、第三次早拒绝；断开、错误、上下文超限后没有额度泄漏。
  复跑 review 的大 body 复现并记录拒绝延迟/RSS，性能数字仅作实测，断言依赖 body/额度行为。
- [ ] **提交。** `fix: bound admission before HTTP preprocessing`。

### Task 2: 信号到退出的总截止时间

**Files:**
- Modify: `runtime/services/deepseek_v41_agent/src/{server.rs,session_backend.rs}`
- Test: private unit tests in `src/server.rs`
- Create: `runtime/services/deepseek_v41_agent/tests/shutdown.rs`
- Reuse: `tests/backend_death.rs`, `src/bin/mirage-mock-backend.rs`

**Interfaces:** 保留 `serve_router<F>(Router, SocketAddr, F)`。
在 server.rs 内抽出私有 async `serve_until<F,S>(listener: TcpListener, router: Router,
on_shutdown: F, signal: S, deadline: Duration) -> Result<(), Box<dyn std::error::Error>>`，
供真实信号路径和模块内测试共同调用；
F 的输出仍为 `Result<(), String>`，S 的输出为 `()`。
后端 `shutdown()` 保留调用签名，把 kill 之后的 reap 等待限制到 5 秒。

- [ ] **写失败测试。** 真实 Axum listener 上保持一个永不完成的 SSE，发送注入信号；
  断言 `on_shutdown` 在 SSE 仍打开时已经开始。注入 200ms 总 deadline，
  `assert(result.is_err() && elapsed < 1s)`；backend 正常退出/退出失败均保留结果。
  独立进程测试对实际服务发 SIGTERM，保持客户端连接直到服务退出，并验证 backend 子进程被收割。
- [ ] **验证失败。** `cargo test --locked --manifest-path runtime/services/deepseek_v41_agent/Cargo.toml shutdown`。
  旧实现直到客户端关闭都不启动 on_shutdown；测试自身用外层 timeout 清理，不能挂 CI。
- [ ] **实现并行关闭和总期限。** 信号 future 驱动一次性通知，HTTP graceful drain 与 on_shutdown 同时开始；
  合并双方结果，由 130 秒总 timeout 包围信号之后的整个流程。
  后端在 120 秒后 kill，reap 最多 5 秒；不把 timeout 取消掉的 future 当成退出成功。
  bind/serve 失败路径仍执行需要的后端清理；socket 和任务没有悬挂的所有权。
- [ ] **验证通过。** 重跑 shutdown 及 backend_death、http、stdio 测试，再执行 Cargo 全套。
  对 mock 子进程确认 PID 已不存在；测试只操作自己启动的进程。
- [ ] **提交。** `fix: start backend shutdown before draining HTTP streams`。
