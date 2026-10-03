# Mirage Codebase Hardening Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 修复全库 review 的 8 项问题，让资源上界、双机故障处理、打包恢复和 CI 可以验证。

**Architecture:** 按四个子系统分别执行有独立测试和提交的计划。
先建立可用的 host-only 构建入口，再处理内存/进展问题，最后完成干净 checkout 验证。
生产晋级另走既有双机验收，不随代码修复自动发生。

**Tech Stack:** C++20/CMake/OpenSSL，Rust/Tokio/Axum，Python unittest，GitHub Actions。

**Spec:** [修复规格](../specs/2026-10-03-codebase-hardening.md)

## Global Constraints

- 生产 int12，`CLAUDE_CODE_MAX_CONTEXT_TOKENS=131072`；不自动打开 speculation/1M。
- H4 = 8/6/4 GiB；数值运算和 bit-exact 标准不变。
- 完整继承 spec 全局约束；不覆盖原有 dirty 工作区，不跳过缺失 fixture 的测试。
- 每个任务按失败复现 → 最小修复 → 相关回归 → 独立提交 → review 执行。

## Review Focus

- 长期 rollback/replay：Runtime Task 1 同时验证结果和分配上界。
- Worker 单独低内存且有 pending verify：Runtime Task 2 验证双 rank 历史及退出一致。
- 排满时的大 body、断开的 tokenizer：HTTP Task 1 验证 body 未读取和额度未提前归还。
- IO 完成/错误/退出的交错及挂住的 SSE：Runtime Task 3、HTTP Task 2 验证进展和截止时间。
- 同长度损坏、未提交尾部、缺原始 metadata：Packing Task 1、Build Task 2 保留独立身份校验。

---

## 子计划与建议顺序

| 顺序 | 任务 | 对应发现 | 交付 |
|---|---|---|---|
| 1 | [Build Task 1](2026-10-03-hardening-build.md#task-1-host-only-构建与正式测试入口) | H1 | 默认警告下可用的 CPU 构建入口 |
| 2 | [Runtime Task 1](2026-10-03-hardening-runtime.md#task-1-promptlookup-回滚内存上界) | R1 | lookup 回归和有界索引 |
| 3 | [HTTP Task 1](2026-10-03-hardening-http.md#task-1-前处理之前的准入与全生命周期额度) | F1 | 早期准入、字节预算、分词并发限制 |
| 4 | [Runtime Task 2](2026-10-03-hardening-runtime.md#task-2-worker-内存状态与双-rank-取消) | R2 | 认证的健康往返及 Worker 准入/取消 |
| 5 | [Runtime Task 3](2026-10-03-hardening-runtime.md#task-3-demand-set-完整预留与进展) | R3 | 无部分资源循环等待的缓存获取 |
| 6 | [HTTP Task 2](2026-10-03-hardening-http.md#task-2-信号到退出的总截止时间) | F2 | 不被 SSE 阻挡的后端退出 |
| 7 | [Packing Task 1](2026-10-03-hardening-packing.md#task-1-认证-legacy-pack-的-durable-prefix) | P1 | 带前缀 digest 的恢复 |
| 8 | [Build Task 2](2026-10-03-hardening-build.md#task-2-冻结-fixture-与三种语言的-ci) | H2 | 可重复的 fixture 和三种语言 CI |

任务可在一个隔离分支串行完成；四份子计划各有自己的执行记录。
避免多个实现者同时编辑 `session_replica.hpp`、HTTP admission 或 CMake 公共文件。

## 工作区与提交

建议在 `/home/developer/.cache/mirage-ops/worktrees/codebase-hardening-20261003`
建立隔离 worktree，分支 `codex/codebase-hardening-20261003`。
这是待审阅的执行选项，尚未创建。

- 在读入任务之前保存原工作区 tracked/untracked 文件清单、内容摘要、HEAD 和 index 状态。
- 用单独的临时 Git index 为完整现有源码建立 snapshot commit；不 stash、不 reset、
  不改原 index，不把被忽略的权重/密钥/构建产物纳入快照。
- snapshot 是本次修复 diff 的基点，单独记录其 SHA；保留原始 HEAD `135d287`。
- worktree 从 snapshot 创建。各任务仅提交自身文件，review 比较 snapshot..修复分支。
- 执行前确认新工作区与原工作区源码摘要相同。最终带回改动前重新检查原文件摘要，
  若用户已改动同一文件，以三方合并处理，不能直接覆盖。

## 完成标准

- [ ] 8 项各有相关验证；证据和精确命令记录在执行日志。
- [ ] Python 全套、Rust locked tests、host-only CTest 从准备好的干净源码快照运行。
- [ ] 对剩余 ignore/skip、外部依赖及硬件门逐项说明，不把它们算作通过。
- [ ] 从基线到最终分支做一次独立全局 review，特别检查组件间的取消和资源归还。
- [ ] 给出修复提交、验证结果和双机验收候选；生产状态另报，不能称 CPU 通过即已上线。

## 计划自检

已逐项将 R1/R2/F1/R3/F2/P1/H1/H2 映射到任务；接口由拥有它的任务定义。
五类跨边界风险已经写入对应测试。本文只做范围和执行次序索引；实现步骤在子计划中。
所需 fixture 原件均已定位，Qwen inventory/config 和 8 份 proofs 已匹配既有冻结 SHA；
正式复制后还要再次核验，不能以找到文件代替测试通过。
未运行本轮修复测试，未改生产源码，也未部署。
