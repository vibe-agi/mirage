# Routed-expert Prefill Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development for task implementation and independent review. Root alone executes SSH/service/model effects. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 用有限的真实代码/长文对照，验证按需专家预读是否能提高消融版 prefill 速度，并仅保留有证据支持的设置。

**Architecture:** 复用已验收的 source `5a2f78c` 双机原生二进制，只比较现有预读阈值 3072 与 32769。独立 operations 目录保存冻结材料、运行配方和离线分析；沿用既有生命周期、测量与证据解析辅助程序，不另建部署框架。

**Tech Stack:** Existing C++ runtime configuration; Python operations/HTTP/native evidence; Markdown/JSON reports. No new dependencies or downloads.

**Spec:** `docs/superpowers/specs/2026-10-06-v41-routed-prefill.md`

## Global Constraints

- 同一 drowzeys 包/profile、源码及二进制；4 × 1,048,576 states、192 stream slots、q4096/duty50、native workspace32768；仅改阈值 3072/32769，两个 rank 必须一致。其他 side/speculation/overlap/lookahead 保持关闭。
- 四份不同本地代码/技术材料，实际长输入 15,500–17,000 tokens，输出上限128但以实际相同输出数/stop验收。不得重复填充或新下载。
- 参考每策略18请求（17正常+1取消）；性能每进程40请求（16测量+16reset+8prime）。固定 ABBA，再条件式一次 OFF A/B；不为好结果重跑。
- 按 spec 的10%读取量、5%首字/耗时及 `max(5%,0.2s)` 短请求规则决策。累计指标不做单文档归因；content-SSE gap不等于逐token时间。
- Root拥有远程效果；<85°C、>=8GiB、无新增thermal/boot/link/OOM。无新完整1M/soak、int12恢复、push、reboot或时钟/电源修改。真实客户端资格OPEN，公开默认模型仍为官方版。

## Review Focus

- 单侧遗漏/错误阈值或身份：Task1分析拒绝错误effective env/rank/source；Task2先绑定实际双机加载身份。
- 重复材料与缓存前提掩盖真实工作量：Task1冻结互不重复来源、hash、token数并拒绝变更和错误cache条件。
- 读取下降却伤害首字/公平性：Task1负例覆盖候选低bytes但文档TTFT或短请求gap超限。
- 缺失native terminal、收集不完整或metrics未关闭：Task1拒绝不完整输入，不把部分证据写成PASS。
- 预算输出与实际EOS不同导致错误吞吐：Task1允许两边相同EOS，拒绝不同token/stop/count，并以实际数计算。

---

### Task 1: Freeze corpus, recipes and offline acceptance

**Files:**
- Create under `/home/developer/.cache/mirage-ops/v41-routed-prefill-20261006`: `freeze-fixtures.py`, `performance-fixtures/`, `reference-fixtures/`, `deployment-recipe.json`, `analyze-routed-prefill.py`, `test-routed-prefill.py`, `task1-operations-manifest.json`, `commands.md`.
- Adapt only required helpers from `/home/developer/.cache/mirage-ops/v41-resident-performance-20261006`: `service-host.py`, `deploy-controller.py`, `observe-loaded-pair.py`, `measurement-window.py`, `collect-case.py`, `performance-host.py`, reference helpers and pure evidence/metrics parsers. Original files remain immutable. Do not duplicate an existing parser when its contract fits.
- Modify this plan only for actual progress. Runtime source unchanged.

**Interfaces:**
- Input: existing `build-pair-accepted.json`, deployment identities, current stopped-pair receipt, pinned native/front-end/model identities; committed corpus base `bca66b58106ea02325a99e5d3eb636f91e7c6cb1` and real tokenizer SHA `c90dfa01249db1be4245780a052ede752e1361c612ac6d08e2bdada7d599476b`.
- Output: immutable manifest binding helpers/fixtures/recipes; `commands.md` gives exact staging, reference, ABBA, conditional OFF, collection and analysis commands. Remote root is `/home/null/mirage-routed-prefill-20261006`.
- `analyze-routed-prefill.py` consumes collected actual artifacts and emits policy equivalence, ordered pair metrics, each gate and explicit decision. CPU test data stays synthetic and cannot become an actual-run PASS.
- Root provides a localhost-only actual-tokenizer count endpoint if needed; implementer prepares candidate bodies and counting client, never starts model services or uses SSH. Initial root-owned staging waits for independent review.

- [x] **Step 1:** Freeze four disjoint source bundles and exact excerpts; use actual tokenizer counting to select 15,500–17,000 input tokens. Freeze all bodies and sources, four performance cells, and the original14+four boundary reference inputs (4095/4096/4097/16057 input tokens, boundary max output16). Record exact schedules and18/40 accounting.
- [x] **Step 2:** Adapt required existing helpers for roots/cases/threshold/corpus only. Declare eight unique cases/ports/deployment and connection epochs for A-ref/B-ref/A1/B1/B2/A2/A-off/B-off. Reuse build proof explicitly; retain exact independent stop authority, collection coverage, paused guard and effective env validation.
- [x] **Step 3:** Write failing focused tests for wrong threshold/rank/source, fixture/cache change, missing terminal/metrics closure, mismatched outputs/EOS, and lower-byte candidates with latency/gap regression. Run `python3 -m unittest -v test-routed-prefill.py` in the operations directory; record RED.
- [x] **Step 4:** Implement offline acceptance using pinned pure parsers where compatible. Apply every preregistered criterion, actual counts and descriptive-pair labels. Run the same focused tests, record GREEN, compile changed Python helpers and inspect the operational diff. No unrelated suite reruns.
- [x] **Step 5:** Produce the complete file/hash manifest and concrete commands; self-review and report. Independent task reviewer verifies spec and quality before Root freezes approval and stages. Record plan progress in git; operations evidence stays outside the repository until sanitized reporting.

Preparation completed outside git: 17 focused CPU tests passed; 86 review-file hashes and 55 staging members verified. Frozen operations manifest SHA `86a5519e240aed2a6eab47a9c546fc51b36097fa21e72ddfd66ccfec8af206fb`. The first review found missing per-case acceptance before successors; this is fixed with offline receipts and 9 focused tests passing, scoped re-review passed C0/I0/M0. Actual ARM counting/inference remain pending; no actual-run PASS or approval was created. Matched EOS without content is valid completion but insufficient first-content-latency evidence, so it cannot qualify this speed hypothesis.

### Task 2: Execute finite comparison and publish the decision

**Files:**
- Root writes actual run receipts in the same operations directory.
- Create `docs/reports/2026-10-06-v41-routed-prefill.md` and `.metrics.json`.
- Modify `docs/operations/v41-cursor-serving.md` only if a narrow setting or interpretation is supported; update this plan.

**Interfaces:** Consume Task1 frozen command sequence, fixtures, identities and analyzer. Produce real-run exactness, mechanism/latency/fairness/operating decisions, finite-sample limitations and the next measured optimization direction. Reporting implementer receives actual artifacts after Root completes the hardware actions; it performs no remote effects.

- [x] **Step 1:** Root stages reviewed inputs, confirms prior pair stopped/guard paused, and runs A/B 18-request references. Check both actual loaded environments and complete policy equality before performance cases.
- [x] **Step 2:** Root runs instrumented A1/B1/B2/A2, each fixed40 requests, with collection/closure and per-case acceptance. Stop and diagnose correctness/operating failures before continuing. Evaluate the two preregistered pairs without selecting only winning scenes.
- [x] **Step 3:** Only if all instrumented gates pass, Root runs one OFF A/B confirmation with the same40-request corpus and public gates. Otherwise retain3072; record OFF as NOTRUN rather than a failure or success.
- [x] **Step 4:** Fresh reporting implementer derives and publishes actual per-document and aggregate results plus sanitized provenance, explicit adopted/rejected/inconclusive decision, all OPEN gates, and next optimization. Verify report numbers against bound artifacts; preserve unsuccessful outcomes.
- [x] **Step 5:** Independent task and whole-branch reviews; fix actionable findings. Authorized local merge, archive this plan's ledger/reviews, clean only owned branch/worktree. Total product goal stays active.

Task2 actual execution/reporting: A/B references and all four40-request cases passed exactness/accounting/closure/operating acceptance. Both prospective A1/B1 and A2/B2 speed/fairness decisions rejected32769; OFFNOTRUN, retained3072, runtimeOPEN. [Public report](../../reports/2026-10-06-v41-routed-prefill.md) and [sanitized metrics](../../reports/2026-10-06-v41-routed-prefill.metrics.json) verify bound actual evidence. Task and whole-branch reviews passed C0/I0/M0 after the scoped fixes. Reviewed tip `284f51f` was fast-forwarded into local main; all 105 SDD artifacts were archived and hash-verified before removing only this plan's branch/worktree. No runtime changes, push or new measurement accompanied integration. The next bounded experiment tests arrival-order prefill overlap; the total product goal and stated qualification gaps remain OPEN.

## Self-review

The spec's identity/corpus,18/40 accounting, exactness and operating requirements map to Tasks1–2; quantitative mechanism/latency/fairness/OFF rules map to Task1 analysis and Task2 execution. Task2 consumes precisely the manifest/commands/analyzer Task1 produces. All five Review Focus conditions have Task1 behavioral negative tests. No native implementation or new arithmetic is implied. Existing user authorization selects SDD and local integration without another approval round. The preparation drafts are superseded by these committed documents.
