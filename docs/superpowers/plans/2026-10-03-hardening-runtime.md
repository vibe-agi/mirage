# Runtime Resource Safety Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 让 prompt lookup 内存、双机内存保护和并发 ExpertStore 获取具备可验证的边界。

**Architecture:** 保持现有模型执行和数值路径。修正 lookup 的索引生命周期，
用控制连接的请求/回复传递 Worker 状态，用完整 Demand Set 资源预留避免部分占有的循环等待。

**Tech Stack:** C++20，CMake/CTest，现有认证 TCP/LoopbackLink，ExpertArena。

**Spec:** [R1/R2/R3 及全局约束](../specs/2026-10-03-codebase-hardening.md)

## Global Constraints

- 生产 int12，客户端 131072；H4 = 8/6/4 GiB，严格小于阈值才触发。
- 不改变数值运算、token、sampling、checkpoint/rollback 语义。
- 不在单 rank 已发出的 collective 中途软取消；保留每 rank 独立 abort。
- ExpertStore 激活后不新增分配，新增 metadata 纳入 Python/C++ 相同账本。
- 先完成 Build Task 1；以下命令在隔离源码工作区运行。

## Review Focus

- 同一长度但内容不断变动的 replay，避免只修复重复位置而保留旧键容量：Task 1。
- speculation 关闭、fork、truncate(0)、pending token 各路径：Task 1。
- Worker 单独不足阈值、恢复、精确等于阈值、pending verify：Task 2。
- 反向健康帧重放/错序/断开，以及拒绝后下一请求可继续：Task 2。
- 未完成 IO、共享页、resident-only、shutdown 和 IO 错误：Task 3。

---

## 文件职责

`speculation.hpp` 管索引；`session_replica.hpp` 管模型和两 rank 的执行边界；
`memory_guard.hpp` 管内存策略；`tp2_link.*` 管认证传输；
`expert_store.*` 管 Demand Set 事务；`arena.*` 只提供槽的预留/释放原语。
沿用既有边界，不把特定模型的保护逻辑塞进通用网络传输。

### Task 1: PromptLookup 回滚内存上界

**Files:**
- Modify: `runtime/modules/tp2_serving/speculation.hpp`
- Modify: `runtime/modules/tp2_serving/session_replica.hpp`
- Modify: `runtime/modules/tp2_serving/CMakeLists.txt`
- Test: `runtime/modules/tp2_serving/tests/speculation_test.cpp`
- Test: `runtime/modules/tp2_serving/tests/session_replica_test.cpp`
- Create: `runtime/modules/tp2_serving/tests/lookup_memory_test.cpp`

**Interfaces:** 保留 `PromptLookup::append(...)`、`truncate(std::size_t)`、
`reset()`、`draft(std::span<std::int64_t>)` 和 SlotModel 的公开接口；不新增只供测试读取私有容器的生产方法。

- [ ] **写失败测试。** 新独立测试进程沿用 store 测试的 allocation tracking 方法，
  只在计量区间创建真实 PromptLookup/ReplicaSlotModel；测试辅助分配在区间外。
  `rollback_replay_memory_plateaus` 固定 10,000 tokens，截到 9,000 后补 1,000，重复 1,000 次；
  预热后同长度活跃分配增长应 `<= 64 * 1024` bytes。
  `changing_suffix_memory_is_bounded` 用不同后缀，末轮活跃分配 `<= 2 * warm_bytes + 64 * 1024`。
  `disabled_speculation_does_not_retain_lookup_history` 比较 10K/100K 输入后的额外 lookup 分配，
  增量 `<= 64 * 1024`；模型输出与顺序执行相同。原有随机 direct-scan 比较增加 truncate(0)/fork/pending 路径。
- [ ] **验证失败。** `cmake --build build/host -j2 && ctest --test-dir build/host -R 'tp2_.*(speculation|lookup|serving)' --output-on-failure`。
  新内存用例应在旧实现超界；不能把构建失败当作内存回归的 red。
- [ ] **最小修复。** truncate 时从对应 n-gram 索引删掉被截断的尾部位置并清空无效键；
  容器过度稀疏时回收容量，使容量与有效索引规模成比例，truncate(0) 释放旧索引。
  不在每次追加时全量重建长历史。ReplicaSlotModel 只在 `speculate_` 为真时维护、复制 lookup，
  同时覆盖 fork 和 take_pending。保持 most-recent-match 的 draft 选择规则。
- [ ] **验证通过。** 重跑上述命令及现有 direct-scan 随机覆盖；记录分配峰值与末轮值。
  比较固定 100K 历史的 truncate/replay 耗时，排除每 token 全量重建造成的二次复杂度。
- [ ] **提交。** 仅提交上述修改与回归，消息 `fix: bound prompt lookup state across rollback`。

### Task 2: Worker 内存状态与双 rank 取消

**Files:**
- Modify: `runtime/modules/tp2_serving/{tp2_link.hpp,tp2_link.cpp,memory_guard.hpp,session_replica.hpp}`
- Modify: `runtime/modules/model_runtime/session_backend_service.cpp`
- Modify: `runtime/experiments/deepseek_v41/serve/v41_serve.cpp`
- Test: `runtime/modules/tp2_serving/tests/session_replica_test.cpp`
- Create: `runtime/modules/tp2_serving/tests/memory_protocol_test.cpp`
- Modify: `runtime/modules/tp2_serving/CMakeLists.txt`

**Interfaces:**
- `MemoryGuard::Snapshot { std::uint64_t available; bool refuse; bool cancel; }`，
  `Snapshot sample() const`、`void observe_peer(const Snapshot&)`；后者仅设置当前请求 cancel 标志。
- `ControlLink::reply(uint32_t opcode, uint32_t flags, uint64_t position, span<const int64_t> values)`
  是 rank 1 → 0；`Command receive_reply()` 是 rank 0 接收。TCP 和 loopback 都实现。
- 新 opcode `session_health = 2048`、`session_health_reply = 4096`；请求无载荷，
  回复恰好 3 个 word `[available_bytes, refuse_0_or_1, cancel_0_or_1]`。
- `SessionReplica::peer_memory() -> std::optional<MemoryGuard::Snapshot>`；
  `follow(ControlLink&, const MemoryGuard* = nullptr)` 处理健康请求。
  `ReplicaSlotModel` 使用可调用 `observe_peer` 的 `MemoryGuard*`。

- [ ] **写失败测试。** 迁入 review 的 CPU 双 rank 场景，使用真实 replica/link/service，
  仅替换模型算子和 `/proc/meminfo` 读数。Head=10 GiB、Worker=7/5 GiB 时，
  `assert(rejected && forward_steps == 0 && histories_unchanged)`；从 10 GiB 降到 5 GiB 后，
  `assert(stop == cancelled && completion_tokens < 200 && leader_digest == worker_digest)`。
  恢复到 10 GiB 后下一个请求成功；8 GiB 准入，6 GiB 不触发取消。
  加 pending verify、prefill 分块、单 rank 以及现有低于 4 GiB 子进程 exit=3 用例。
  新 TCP 测试让真实认证帧经历错方向/序号/位置/载荷和对端关闭，必须有限时失败。
- [ ] **验证失败。** `cmake --build build/host -j2 && ctest --test-dir build/host -R 'tp2_.*(serving|memory)' --output-on-failure`。
  旧实现必须在 Worker-only 场景继续执行而触发断言；新增协议编译完后还要保留这个行为 red。
- [ ] **实现双向健康往返。** 保留既有正向命令序号；反向使用独立单调序号，
  校验 authenticated frame 的方向/身份、opcode、flags=0、position 和固定载荷。
  LoopbackLink 增加反向队列；abort 唤醒两个方向。同步往返不新增并发 socket reader。
  `peer_memory()` 不改变 step 计数或 token/verify 状态。V4.1 rank 1 必须传入本机 guard。
  set_sampling 在接触新请求状态前完成本机及 Worker 准入；每次 model run 完成后观察 Worker。
  将远端 cancel 传到与本机相同的请求原子标志，SessionEngine 在完整执行边界处理它；
  最后一个 prefill chunk 之后也检查取消，避免已经取消却继续发第一个 token。
- [ ] **验证通过。** 运行上述测试和 `mirage_session_backend_service_test`；
  token、history digest、step/close proof 必须一致。用故障帧证明错误不会被当成健康状态。
  GPU/NCCL 和控制往返的速度成本留在双机门，不能用 loopback 性能替代。
- [ ] **提交。** `fix: coordinate memory admission and cancellation across tp2 ranks`。

### Task 3: Demand Set 完整预留与进展

**Files:**
- Modify: `runtime/src/expert_store.{hpp,cpp}`
- Modify if reservation primitives require it: `runtime/include/mirage/arena.hpp`, `runtime/src/arena.cpp`
- Modify if metadata footprint changes: `src/mirage/cache_sizing.py`
- Test: `runtime/tests/expert_store_test.cpp`, `runtime/tests/arena_test.cpp`, `tests/test_cache_sizing.py`

**Interfaces:** 保持 `ExpertStore::acquire(...) -> std::size_t`、`release(std::size_t)`
和 `acquire_resident(...) noexcept` 的调用契约。
内部将必需集合获取拆成 `bool reserve_required_locked(std::size_t context)`、
`void issue_reserved_locked(std::size_t context)`、`void release_reservations_locked(std::size_t context)`。
所有暂存 ticket/pin 使用激活时分配的 DemandContext 存储。

- [ ] **写失败测试。** 复用可控 MemoryEngine，把 A 驻留、B prewarm 读阻塞，
  2 cache slots/2 demand slots 下并发 `{A,C}` 与 `{B,D}`；放行 B 后，
  每个线程拿到真实正确字节即 release，`assert(completed == 2)`。
  测试用 2 秒 watchdog 执行 shutdown/汇合线程后报告失败，不能遗留挂起线程。
  加三请求共享页、必需+optional 重叠、stream region、一个读失败后的下一请求、
  shutdown 唤醒所有等待者。保留 `test_acquire_waits_only_for_its_own_keys` 和激活后 allocation=0 断言。
- [ ] **验证失败。** `cmake --build build/host -j2 && ctest --test-dir build/host -R 'mirage_(expert_store|arena)_test' --output-on-failure`。
  旧实现应在交错复现中没有任一请求取得进展，watchdog 令测试明确失败。
- [ ] **实现完整预留。** 在 store mutex 内先处理整个必需集合：
  pin 已有/加载中的共享页并为缺页暂留槽，但直到全部可满足才发布新的 IO。
  不可满足时撤销本次所有临时 pin/ticket 再等待，不能持有部分集合睡眠。
  optional 页只在必需资源已保证后取得，不得反过来阻止必需集合。
  无法满足的请求不能挡住另一可满足请求；不要用串行等待所有 acquire 的大锁代替调度。
  失败/取消只释放当前 context 拥有的资源，共享 IO 及已交付 lease 保持有效。
  缓存/stream、计数器和新增 metadata 预算一并保持一致。
- [ ] **验证通过。** 重跑 store/arena 全套，
  `PYTHONPATH=src:tests python3 -m unittest test_cache_sizing -v`；
  交错测试重复运行 100 次，所有成功 lease 的字节正确、pin 最终归零、激活后分配为零。
- [ ] **提交。** `fix: reserve complete expert demand sets before waiting`。
