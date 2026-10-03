# Legacy Pack Resume Integrity Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 阻止 pack_owner 为被损坏的已完成前缀签发新的合法 index。

**Architecture:** 给中间 receipt 增加已持久化前缀的 SHA-256，在恢复修改任何文件前校验。
使用现有流式 digest 和原子 receipt 写入，保持最终包格式不变。

**Tech Stack:** Python >= 3.9，hashlib，unittest，现有 packing CLI。

**Spec:** [P1 打包要求及全局约束](../specs/2026-10-03-codebase-hardening.md)

## Global Constraints

- 新 receipt schema=2；最终 index schema=1；digest 覆盖 padding 与真实 pack 字节。
- schema=1 的不可信旧 receipt 明确拒绝，不删除用户数据。
- 不改变新的 execution_build/resident_build，也不重打生产模型包。
- 只提交本任务新增 diff，保留基线其他改动。

## Review Focus

- durable prefix 同长度被改写，最终 index 不得发布。
- receipt digest 缺失、格式错误、schema 1 必须拒绝。
- checkpoint 之后未承诺的尾部可以丢弃，但只能在前缀认证成功后丢弃。
- 零 range/空前缀及 alignment padding 使用实际字节 digest。
- fsync/receipt 原子替换中断，不能凭内存中的计数跳过未持久化数据。

---

### Task 1: 认证 legacy pack 的 durable prefix

**Files:**
- Modify: `src/mirage/packing.py`
- Test: `tests/test_packing.py`
- Create: `docs/pack-resume.md`

**Interfaces:** 保留 `pack_owner(manifest: PhysicalManifest, source_root: Path,
owner: str, output_dir: Path, *, alignment: int = 4096, checkpoint_ranges: int = 8,
experts: Iterable[ExpertKey] | None = None) -> PackedOwnerManifest`。
`_PackReceipt` 增加 `durable_prefix_sha256: str`；`_load_receipt(path, expected)`
要求 schema 2、64 个十六进制 SHA 字符。复用 `_hash_prefix(path, length)`。

- [ ] **写失败测试。** 在既有中断恢复测试中，checkpoint_ranges=1，
  完成首 range 后让第二次外部 read 失败，再把已完成的 `ex` 改成同长度 `XX`；
  `assertRaises(MirageError)` 且 `assertFalse((output / "index.json").exists())`，
  partial/receipt 保留用于诊断。增加错误 digest/schema 1、正确前缀+垃圾尾部、
  含 padding、多次 resume 的用例；原始有效输入下最终字节与一次成功构建完全相同。
  注入 fsync/receipt replace 失败只替换外部 IO，保持 pack_owner 和哈希实现真实。
- [ ] **验证失败。** `PYTHONPATH=src:tests python3 -m unittest test_packing -v`。
  旧实现应发布包含 `XX` 的错误包，触发新断言；保留这条 red 证据。
- [ ] **最小修复。** 初始化空前缀 SHA-256；每次 pack fsync 后，
  以同一个流式 digest 的 hexdigest 和已持久化计数原子写 receipt v2。
  resume 读取并验证 identity/counters，再读取承诺的 prefix 核对 digest；
  匹配之后才截断未提交尾部并继续复制。schema 1 的错误提示明确要求新的输出目录，
  不自动重建或删除。文档解释旧 receipt 的处理和最终 index 不变。
- [ ] **验证通过。** 重跑 test_packing，再运行
  `PYTHONPATH=src:tests python3 -m unittest test_execution_package test_model_package -v`。
  新旧成功构建产物逐字节相同，损坏和中断路径没有发布新的 index。
- [ ] **提交。** `fix: verify durable prefix identity before resuming owner packs`。
