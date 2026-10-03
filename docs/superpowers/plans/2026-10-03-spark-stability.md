# DGX Spark 双机故障检测与恢复 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 为现有 TP2 服务交付真实 readiness、有限故障等待、两端独立停止、受控恢复和可复核的稳定性验收。

**Architecture:** Rust 前端负责请求、模型进度和服务准入；Head 监督器负责成对部署与有限重试。每台主机的 rank runner 独立执行过期租约后的停止，遥测采集独立于推理及控制租约。HTTP/stdio 数学与会话协议保持 v2，GPU 后端先使用原 int12，后续新 main GPU 验收另行进行。

**Tech Stack:** Python 3.9+ 标准库；现有 Rust/Tokio 1.48/Axum 0.8.7；Linux systemd 255、OpenSSH、Docker。Rust 如需时钟/进程组系统调用，只新增 Cargo.lock 已固定的 `libc = "=0.2.189"` 直接依赖，不升级依赖。

**Spec:** [已获用户确认的 S0 设计](../specs/2026-10-03-spark-stability-design.md)，批准内容基于提交 `a5895d48642b5fce66b0d65c468d683ee2b22a35`；[总体目标](../specs/2026-10-03-long-context-concurrency-design.md)。用户已选择逐任务实现代理和独立审查代理；本计划完成后须按 writing-plans 的交接要求供用户审阅。

## Global Constraints

- 最终每会话目标 **1,048,576**、最低 **524,288**，当前四路是规划假设。S0 不改窗口、KV 布局、专家缓存、CUDA 算术或并发方式，不把当前 128K 使用方式当作最终交付。
- 每台系统余量至少 **8 GiB**；不关闭内存、温控或硬件 watchdog，不自动重启/断电主机，不升级驱动或固件。
- 启动/readiness 等待 **600 秒**；真实执行停滞 **60 秒告警、300 秒失败**；取消无 terminal **300 秒**；正常关闭 **120 秒 drain + 5 秒 kill/reap，整体 130 秒**。
- 心跳/续约每 **1 秒**；监控/监督器数据 **5 秒**失效；持续监控失效/运行租约 **30 秒**失效。明确进程退出、两条链路同时 down、CUDA/NCCL 致命错误无需等待 30 秒。
- 自动启动重试间隔 **5/15/30 秒**，滚动 **10 分钟最多 3 次**；记录跨监督器重启保留。重试额度耗尽、主机不可达、温度保护、停止无法确认都进入 `operator_required`。
- 首轮实验停止线：GPU **85°C**、新增硬件热限频、系统余量触及 **8 GiB**、关键遥测失效或模型/链路错误。85°C 是实验规则，不是厂商安全温度声明。
- 无 shell 字符串拼接请求参数，无全局 `pkill`，无自动重放部分输出的请求；先确认旧 pair 停止，再创建新 epoch。有限等待结束不等于清理成功。
- S0 首次部署使用新 Rust 前端与原 int12 GPU bundle；int12 的持续稳定性仍为 FAIL。S1 才验收新 main 的 GPU 二进制，不混淆两者。
- 每个实现任务独立测试、提交和审查；通过后合入本地 main，不 push，不清理其他人的分支。用户已授权停服，实施时不重复申请相同窗口。

## Review Focus

1. **PID/容器名复用，runner 被 SIGKILL**：只清理本 epoch 的确切容器 ID/启动身份；Docker CLI 退出不能冒充推理已停止。任务 4 的生命周期/真实容器测试覆盖。
2. **原子文件旧内容重放、时钟跳变/休眠、丢失 heartbeat**：旧序号不能续租，跨主机不用时间戳直接相减。任务 1、3、5 的边界测试覆盖。
3. **backend 首帧超长/无换行、父进程先死但后代持管道**：启动和内存占用都有界，退出 watcher 从 spawn 起存在。任务 2 的真实子进程测试覆盖。
4. **监督器死时仍有正常推进的请求、已进入 blocking 分词的请求**：停止新 dispatch、取消活跃项，epoch 失败后无排队泄漏；permit 不早释放。任务 3、7 覆盖。
5. **状态盘满/损坏、SSH/Docker 卡住，重试遇到重启/时钟回退**：无法持久化和无法证明清理时拒绝启动，保留原故障，不发生双实例或无限重试。任务 1、4、6、7 覆盖。

---

## 文件布局、契约和验证环境

下文 `OPS` 指 `runtime/experiments/deepseek_v41/dual_node/service_ops/`；`RS` 指 `runtime/services/deepseek_v41_agent/`。这些是文档简称，提交命令使用展开后的路径。新模块按职责划分，不扩成通用部署平台：

| 文件 | 职责 |
| --- | --- |
| `OPS/contract.py`, `OPS/storage.py`, `OPS/fixtures/*.json` | 有界版本化清单/状态/租约契约、原子持久化、共同测试向量 |
| `RS/src/ops_contract.rs` | Rust 对同一状态文件的严格解码、boot clock |
| `RS/src/session_backend.rs`, `RS/src/backend_lifecycle.rs` | 现有 stdio 协议适配；抽出子进程身份、退出与有限清理 |
| `RS/src/readiness.rs`, `RS/src/engine.rs`, `RS/src/v4_service.rs`, `RS/src/main.rs`, `RS/src/server.rs` | readiness 状态、准入/dispatch/取消、HTTP 与失败关闭 |
| `OPS/rank_runner.py`, `OPS/docker_adapter.py`, `OPS/backend_bridge.py` | 本地执行租约、确切容器生命周期、Head stdio 接入 |
| `OPS/observer.py`, `OPS/telemetry.py` | 独立主机心跳、有限采集、温度/内存中止判断 |
| `OPS/supervisor.py`, `OPS/host_adapter.py`, `OPS/cli.py`, `OPS/__main__.py` | 单控制者状态机、SSH/本地适配、显式运维命令 |
| `OPS/systemd/*.service`, `OPS/acceptance.py`, `OPS/README.md` | runner/controller 部署、无 GPU 集成故障注入、受监护实机步骤 |
| 各模块对应 `OPS/test_s0_*.py`、Rust 单元测试和 `RS/tests/{startup,readiness,backend_death,shutdown,http}.rs` | 所有权、故障和接口测试；无关既有测试不重写 |

所有 JSON 拒绝重复字段、未知版本、布尔冒充整数、非有限数、越界整数及尾随数据。Bundle manifest ≤1 MiB；监控/租约帧及 Head status file ≤16 KiB；序号为递增 u64，溢出终止本实例，不回绕。部署 epoch/controller nonce 是新生成的 128 bit 随机 ID，固定 32 位小写 hex。

时间约定：本机共享状态使用 Linux `CLOCK_BOOTTIME` 毫秒，并带 boot ID；读取时取当前 clock，拒绝未来时间。新鲜度阈值是 `age >= 5000`，失效是 `age >= 30000`。跨机只用 Head 收到有效新帧时的本地 clock；远端 uptime 仅作诊断。Python 用 `time.clock_gettime_ns(time.CLOCK_BOOTTIME)`，Rust 用已固定 libc；测试注入整数时钟。模型请求计时使用 Tokio Instant，避免暂停时间测试依赖真实 sleep。

命令从实现 worktree 根执行。当前本地 cargo 不在默认 PATH；使用已有工具链，不重新安装：

```sh
export PATH=/home/developer/.cache/mirage-m9/rustup/toolchains/stable-x86_64-unknown-linux-gnu/bin:$PATH
export CARGO_HOME=/home/developer/.cache/mirage-m9/cargo
export CARGO_TARGET_DIR=/home/developer/.cache/mirage-ops/spark-stability-20261003/rust-target
cargo test --offline --locked --manifest-path runtime/services/deepseek_v41_agent/Cargo.toml
python3 -m unittest discover -s runtime/experiments/deepseek_v41/dual_node -p 'test_s0_*.py' -v
```

新测试先 RED 后实现再 GREEN；文档、配置生成等附属步骤并入负责功能的任务。每任务提交前 `git diff --check`，执行其针对性测试；最终才跑一次完整 Rust/运维套件与现有 C++ 互操作，不反复重跑无关 960 秒 native 数值组。

## Task 1：确定部署身份、状态与持久化契约

**Files:** Create `OPS/__init__.py`, `OPS/contract.py`, `OPS/storage.py`, `OPS/test_s0_contract.py`, `OPS/fixtures/contract-v1.json`, `RS/src/ops_contract.rs`; Modify `RS/src/lib.rs`, `RS/Cargo.toml`, `RS/Cargo.lock`。

**Interfaces:** Python `load_bundle(path: Path) -> BundleManifest`, `decode_frame(raw: bytes, expected_kind: str) -> dict`, `async read_frame(reader: asyncio.StreamReader) -> bytes`, `atomic_write_json(path: Path, value: dict) -> None`；Rust `decode_supervisor_snapshot(raw: &[u8]) -> Result<SupervisorSnapshot, String>`, `boot_time_ms() -> Result<u64, String>`。两边遵守同一fixture。`BundleManifest`字段固定为`schema_version,kind,model_id,model_revision,source_commit,frontend,ranks,capabilities,settings`：frontend含path/sha256/argv/env_file；ranks正好两项，含rank、executable(path/sha256/elf_sections)、activation(path/sha256)、deployment(path/sha256)、image_id、argv、mounts、env、key_file和interfaces；capabilities与任务2的BackendIdentity同字段。env只允许已列出的非秘密设置，key_file/env_file保存受控路径引用，内容不进入清单。运行时`EpochRecord`单独绑定boot IDs、controller nonce、runner/container IDs与bundle原始字节SHA，不能每次启动改写静态bundle摘要。

`SupervisorSnapshot` 字段固定为 `schema_version=1, kind="mirage-service-status", epoch, bundle_sha256, controller_nonce, head_boot_id, sequence, written_boottime_ms, phase, reason, pair_verified, peer_age_ms, restart_attempts, ranks`；`ranks` 正好两项，包含 rank、boot ID、container ID、PID/start ticks、process_alive、两条链路状态。`LeaseFrame` 固定 kind/epoch/controller_nonce/sequence。`ObserverFrame` 再含 observer nonce、boot ID、process identity、链路状态。kind 不同不得混用。详细身份只供本地受控文件使用，HTTP 仅输出脱敏子集。

phase使用小写枚举`stopped/starting/ready/observation_lost/failed/stopping/backoff/draining/operator_required`。首次启动尚未出现的进程身份可为null/unknown；一旦观测到活跃身份后消失则是故障，不能继续当作startup unknown。控制帧均带schema_version=1，kind分别为`mirage-service-lease`与`mirage-service-observer`。

- [ ] **Step 1 — 写失败测试。** `test_s0_contract.py`与Rust fixture测试验证合法清单往返；旧版本、重复键、`true`作为sequence、`u64::MAX+1`、16KiB+1帧、重复rank全部拒绝。`assert decode_frame(valid, "mirage-service-status")["schema_version"] == 1`；坏向量用`with self.assertRaises(ValueError): decode_frame(bad, "mirage-service-status")`。有界reader对持续无换行输入在上限处退出。rename前失败保留旧文件；rename后目录fsync失败报告持久化不确定，允许完整新文件已可见，不承诺原子回滚；该错误后`assert controller_actions == []`，不得继续启动。
- [ ] **Step 2 — 运行 RED。** `python3 -m unittest discover -s runtime/experiments/deepseek_v41/dual_node -p test_s0_contract.py -v`；`cargo test --offline --locked --manifest-path runtime/services/deepseek_v41_agent/Cargo.toml ops_contract`。预期新模块/接口尚不存在或断言失败，不能以零测试通过计 RED。
- [ ] **Step 3 — 实现契约。** 按上面字段/限额校验，路径读取采用regular-file/no-follow；mutable目录只允许部署用户/root写。read_frame分段读取，在16KiB处拒绝，异步transport同样设缓冲上限。写临时文件、flush/fsync、rename、目录fsync；静态清单、epoch及重试ledger先持久化成功才允许启动/发布ready。持久化不确定时终止控制动作，按持有身份收尾。Rust只为根crate加入已锁定的libc直接依赖，不批量更新lockfile。
- [ ] **Step 4 — 运行 GREEN。** 同两条命令必须执行全部新增用例、零失败；复核 Python/Rust 对同一向量的接受/拒绝一致。将 `--locked` 因加入直接依赖产生的必要根依赖变化明确记录。
- [ ] **Step 5 — 提交和独立审查。** `git commit -m "feat: define versioned Spark deployment and health contracts"`；审查重点为身份边界、字节上限、原子失败语义；未通过不开始依赖它的任务。

## Task 2：有界 stdio 启动、真实进度与取消收尾

**Files:** Create `RS/src/backend_lifecycle.rs`, `RS/tests/startup.rs`; Modify `RS/src/{session_backend,lib}.rs`, `RS/tests/{backend_death,shutdown}.rs`。

**Interfaces:** 新 `BackendOptions { startup_timeout, warn_after, fail_after, cancel_timeout: Duration, expected: Option<BackendIdentity> }`；`BackendIdentity` 精确匹配 model、vocab、slots、rollback、prefill_chunk、sampling/rollback_points/fork。`StdioSessionBackend::spawn_with_options(program: &Path, args: &[String], options: BackendOptions) -> Result<Self,String>`；保留 `spawn` 兼容入口，使用明确有限默认值。新增 `invalidate(reason: String)`、`status() -> BackendStatus`、`failed() -> impl Future<Output=String>`；`BackendStatus` 返回 ready/healthy、phase、真实进度年龄、取消年龄、首因和后续 exit status。

- [ ] **Step 1 — 写失败测试。** `startup_never_ready_times_out`, `startup_parent_exit_with_open_descendant_stdout`, `startup_wrong_identity_is_reaped`, `startup_unterminated_oversize_line_is_bounded` 使用受控子进程，限制 readiness 首帧 64 KiB。虚拟时间测试在 599 秒未超时、600 秒失败；失败后 kill/reap 最多再等 5 秒。`cancel_deadline_is_not_refreshed_by_tokens` 验证取消后继续出 token 仍在 300 秒失败；`repeated_progress_position_does_not_extend_liveness` 验证相同 position 不刷新真实进度；空闲与已结束请求不触发执行超时。

  断言：599秒`assert!(!spawn_task.is_finished())`；600秒+最多5秒清理后`assert!(spawn_result.is_err())`；取消后300秒`assert!(!backend.status().healthy)`且`assert_eq!(terminal_count, 1)`，即使其间有tokens。
- [ ] **Step 2 — 运行 RED。** `cargo test --offline --locked --manifest-path runtime/services/deepseek_v41_agent/Cargo.toml --test startup`，以及 `--test backend_death`、`--test shutdown` 新失败用例。使用显式管道/Notify 门，不依赖 sleep 猜测进程已启动。
- [ ] **Step 3 — 实现生命周期。** spawn后立即建立退出watcher，与有界首帧读取/600秒deadline同时等待；身份错或超时先标记失败，再杀自己拥有的进程组并有界reap。使用Tokio已支持的`process_group(0)`；退出观测与最终reap分离（Linux pidfd/`waitid(WNOWAIT)`），进程组signal在leader未reap时完成，不能在PID可复用后用缓存PID杀进程。`backend_lifecycle`保存首因及后续exit结果；重复shutdown/invalidate幂等。ready后保留v2 wire；首次prefilled、递增progress、合法token才更新执行进度，取消时钟独立、不被后续事件延长。terminal清理请求deadline。真实Docker容器由任务4管，不能声称杀Docker CLI已清容器。
- [ ] **Step 4 — 运行 GREEN。** 上述三项集成测试和 `cargo test ... session_backend` 全通过；确认现有退出码/取消/120+5 秒关闭断言仍成立。启动 600 秒是 readiness 等待界限，额外 5 秒为清理界限，分别记录。
- [ ] **Step 5 — 提交和独立审查。** `git commit -m "fix: bound backend startup progress and cancellation lifetimes"`；审查真实清理所有权、锁顺序、计时独立性。

## Task 3：把 readiness 接入真实准入、队列和关闭

**Files:** Create `RS/src/readiness.rs`, `RS/tests/readiness.rs`; Modify `RS/src/{main,engine,v4_service,server,lib}.rs`, `RS/tests/{http,shutdown,stdio}.rs`。

**Interfaces:** `ServiceMode::{Mock,Standalone,Tp2}`；`ExpectedDeployment { epoch,bundle_sha256,controller_nonce,head_boot_id }`；`ReadinessGate::new(mode, expected: Option<ExpectedDeployment>) -> Result<Arc<Self>,String>`，`observe(snapshot: SupervisorSnapshot, now_ms: u64) -> Result<(),String>`，`tick(now_ms: u64) -> GateSnapshot`，`set_backend(status: BackendStatus)`，`subscribe() -> watch::Receiver<GateSnapshot>`。`GateSnapshot`包含phase、稳定reason code、`allow_admission/allow_dispatch/cancel_active/failed`和脱敏年龄。终态失败不可复活。`Engine::new_with_readiness(backend, config, Arc<ReadinessGate>) -> Arc<Engine>`；旧new为显式standalone/mock保留。`server::serve_router_until(router,address,on_shutdown,failure_signal)`参数/结果沿用原入口，新增signal为`Future<Output=()>`，统一合并SIGTERM/SIGINT与内部失败信号。

- [ ] **Step 1 — 写失败测试。** 用共同 fixture + fake clock 断言 4,999/5,000/29,999/30,000ms 边界，未来时间、旧序号、换 boot/epoch、状态文件缺失/损坏不能保持 ready；`/healthz` starting 为503，`/livez` 仍200，队列满不等于 backend dead。`supervisor_loss_cancels_running_and_holds_queued_work` 在模型持续生成时杀监控数据源：5秒拒绝新 body/dispatch并取消，30秒所有已接受任务失败、缓存全部失效，terminal 一次；分词线程未退出前仍占其资源。peer-SSH 单独短暂中断只暂停准入，身份一致且未到30秒可恢复；确定 rank 死亡立即终态。

  对时刻0已ready且此后未收到新snapshot的gate：`assert!(gate.tick(4_999).allow_admission)`；`assert!(!gate.tick(5_000).allow_dispatch)`；`assert!(gate.tick(30_000).failed)`；此后observe新帧仍`assert!(gate.tick(30_001).failed)`。
- [ ] **Step 2 — 运行 RED。** `cargo test --offline --locked --manifest-path runtime/services/deepseek_v41_agent/Cargo.toml --test readiness`，新 HTTP/engine/关闭定向用例应因缺少 gate 行为失败。
- [ ] **Step 3 — 实现状态和接入。** Head `/run/mirage-v41/active/status.json` watcher 每250ms做有界读取/验证；gate 变更在 reserve、预处理前、入队和实际 dispatch 前都检查。已排队项订阅 gate、客户端断开立即释放；epoch 失败唤醒全部等待者，活跃项发送一次 cancel，再按任务2处理确认/失败，绝不提前复用执行 permit。主程序从 gate/backend failure 进入现有130秒 HTTP+backend 并行关闭。记录原因为 code，详细stderr留本机日志，不在健康JSON暴露路径/秘密。
- [ ] **Step 4 — 配置与启动握手。** CLI mock由`MIRAGE_BACKEND=mock`显式声明；其他部署须`MIRAGE_SERVICE_MODE=standalone|tp2`。TP2必须提供`MIRAGE_DEPLOYMENT_EPOCH`、`MIRAGE_BUNDLE_SHA256`、`MIRAGE_CONTROLLER_NONCE`、`MIRAGE_SUPERVISOR_STATE`，缺项失败。`MIRAGE_BACKEND_STARTUP_S=600`、`MIRAGE_BACKEND_STALL_WARN_S=60`、`MIRAGE_BACKEND_STALL_S=300`、`MIRAGE_BACKEND_CANCEL_S=300`写入候选清单，TP2拒绝0/负数/超出u64的值。新增`MIRAGE_BACKEND_ARGS_JSON`解析argv数组，和旧whitespace参数互斥。HTTP仍在stdio ready后绑定；若pair尚未确认，health503并带`backend_ready=true`供监督器完成握手。收到pair_verified/READY后才开放请求。更新CLI测试为明确模式，不给生产隐式绕过gate的fallback。
- [ ] **Step 5 — 运行 GREEN 并提交审查。** readiness、HTTP、stdio、shutdown 和 engine 定向测试全通过；一次新失败同时触发取消/退出时无悬挂锁、重复 terminal 或异步任务遗留。`git commit -m "feat: gate TP2 requests on fresh verified deployment readiness"`。

## Task 4：每台 rank runner 的独立租约与容器清理

**Files:** Create `OPS/rank_runner.py`, `OPS/docker_adapter.py`, `OPS/backend_bridge.py`, `OPS/test_s0_runner.py`, `OPS/test_s0_docker.py`, `OPS/systemd/mirage-v41-rank@.service`。

**Interfaces:** `RankRunner(config: RunnerConfig, docker: DockerAdapter, clock: Callable[[],int])`；`accept_lease(frame: dict) -> None`, `tick() -> RunnerStatus`, `stop(reason: str, deadline_ms: int) -> StopResult`。`RunnerConfig` 绑定任务1的 bundle、epoch record、rank、状态目录和本地受权限保护的 control socket。`RunnerStatus` 含身份、phase、lease age、container/process 状态；`StopResult` 含 `confirmed_stopped: bool` 和原因。`DockerAdapter.create(rank_spec, epoch_record) -> str` 返回完整 container ID，`inspect(container_id) -> ContainerIdentity`，`stop_owned(identity, deadline_ms) -> StopResult`；`ContainerIdentity` 固定 ID/epoch/rank/bundle labels、init PID/start ticks。`backend_bridge.main(argv: list[str]) -> int` 只透传后端 v2 stdio，不在 stdout 打运维信息。

- [ ] **Step 1 — 写失败测试。** 有效续约到29,999ms仍存活、30,000ms必须停止；旧 nonce、重复/乱序 sequence、租约超时后到达的新帧不能复活。`runner_death_after_create_before_cid_persist_is_reconciled`, `reused_name_with_wrong_labels_is_not_killed`, `docker_cli_exit_is_not_container_exit`, `daemon_hang_returns_unconfirmed_stop` 验证创建中途死亡、复用名称、卡住的 Docker 和130秒总体上限。假 adapter 记录每次动作，测试不得触及真实容器。

  断言：daemon卡住时`assert stop_result.confirmed_stopped is False`；`assert killed_container_ids == [owned_container_id]`；旧容器未确认停止时`assert new_start_calls == []`。
- [ ] **Step 2 — 运行 RED。** `python3 -m unittest discover -s runtime/experiments/deepseek_v41/dual_node -p test_s0_runner.py -v` 和 `-p test_s0_docker.py`，新生命周期断言失败。
- [ ] **Step 3 — 实现 runner、Docker 和 stdio 桥。** 先取得有效 epoch 租约才加载；创建带唯一 epoch/rank 标签的容器，使用已存在的 image ID、不拉镜像、不自动 restart。Head runner 管前端进程组并预建 rank0 容器；前端 `MIRAGE_BACKEND_ARGS_JSON` 调用 bridge 以 `docker start --attach --interactive <ID>` 接入，保持 stdio 原字节；Worker runner 管 rank1 容器。容器身份在创建前的 intent 与创建后的 receipt 分别原子落盘；中途崩溃可按唯一名称+完整标签核对，禁止盲目 `docker rm -f <name>`。续约经受权限保护的 Unix socket，SSH 控制命令只把已验证帧转到该 socket，不负责杀进程。
- [ ] **Step 4 — 落实 systemd 最后清理者。** unit 使用 `Restart=no`、`KillMode=control-group`；`ExecStop` 和 `ExecStopPost` 共享第一次停止时持久化的绝对130秒 deadline，不能各自再等130秒。前端/stdio正常 drain 为120+5秒，剩余时间做容器检查/清理。Docker 当前在单独 cgroup，必须显式检查并停止 exact ID；runner 被 SIGKILL 时 `ExecStopPost` 仍执行。Docker不可达/进程无法杀死时记录 unconfirmed + operator_required，禁止宣称已清理；不按宽泛进程名兜底杀其他任务。
- [ ] **Step 5 — 运行 GREEN、提交审查。** 所有 fake Docker/runner 测试通过。真实 systemd/Docker 无GPU验证留到任务7统一执行，不能以 mock 代替。`git commit -m "feat: enforce per-rank leases and identity-bound container teardown"`。

## Task 5：独立双机观测与受监护停止判断

**Files:** Create `OPS/observer.py`, `OPS/telemetry.py`, `OPS/test_s0_observer.py`, `OPS/test_s0_telemetry.py`。

**Interfaces:** `Observer(config: ObserverConfig, clock)` 产生任务1的 `ObserverFrame`；config 绑定 epoch、runner status path、两条明确 interface 名及随机 observer nonce。`TelemetryCollector.sample() -> TelemetrySample`；样本字段为 boot ID、采样时刻、GPU温度/SM/util/热限频计数、CPU governor/频率、MemAvailable、RSS、NVMe/NIC温度、link、各字段错误/年龄。`QualificationGuard.observe(sample: TelemetrySample, now_ms: int) -> Optional[StopReason]`；`StopReason` 为稳定 code + 本地 detail。所有 stop reason 都有独立测试，未暴露的风扇是 unavailable。

- [ ] **Step 1 — 写失败测试。** 对过去故障的脱敏时间线：Worker88°C、两物理端口同时down、硬件热限频增量、8GiB边界，应中止；84°C、8GiB+1、软件热限频仅记录。第一份样本建立计数基线；boot改变独立失败，计数回退/缺失标记未知，不能算“无热限频”。`gpu_probe_timeout_does_not_stop_host_heartbeat` 验证 GPU 命令卡住时1秒心跳持续、关键遥测超过5秒仍使测试中止；非有限数/N/A不变成零。

  断言：`assert guard.observe(sample_at_85c, now_ms) is not None`；其他字段健康时`assert guard.observe(sample_at_84c_with_8gib_plus_one, now_ms) is None`；GPU采集卡住5秒、fake clock驱动时`assert heartbeat_count >= 5`。
- [ ] **Step 2 — 运行 RED。** 分别运行 `python3 -m unittest discover -s runtime/experiments/deepseek_v41/dual_node -p test_s0_observer.py -v` 和 `-p test_s0_telemetry.py`。
- [ ] **Step 3 — 实现独立采集。** 心跳不等待 GPU命令；GPU采集使用独立受限子进程、最多2秒超时，关键温度/内存有效样本年龄超过5秒中止资格测试。每帧先按任务1限额编码再写；stdout和落盘写入也有界，不能积累无限样本。保留 JSONL 原始证据和采集错误，落盘失败立即中止验收并通知控制者。只读 proc/sysfs/nvidia-smi，不改频率、风扇或功耗。
- [ ] **Step 4 — 运行 GREEN。** 新套件全部通过；验证心跳与进度/续约互不代替，两条 link 只有都明确down才触发双链路故障，unknown不伪装成up。CLI测例均用fixture/fake runner，不额外运行GPU负载。
- [ ] **Step 5 — 提交审查。** `git commit -m "feat: collect independent Spark health and qualification telemetry"`；重点审查指标单位、boot重置、采样缺口和日志背压。

## Task 6：单监督器、成对启动、有限重试与恢复

**Files:** Create `OPS/supervisor.py`, `OPS/host_adapter.py`, `OPS/cli.py`, `OPS/__main__.py`, `OPS/test_s0_supervisor.py`, `OPS/test_s0_host_adapter.py`, `OPS/systemd/mirage-v41-supervisor.service`。

**Interfaces:** `Supervisor(config: SupervisorConfig, hosts: tuple[HostAdapter,HostAdapter], clock)`；`start(bundle: BundleManifest) -> None`, `step(event: SupervisorEvent) -> list[Action]`, `stop(reason: str) -> None`, `snapshot() -> SupervisorSnapshot`。config 包含受控主机/SSH配置、本地 state root、candidate与last-accepted清单引用；不得接收 HTTP 输入。事件枚举覆盖 tick/observer frame/runner status/frontend backend-ready/child exit/transport error/stop request。`HostAdapter` 提供 `probe_identity`, `start_runner`, `renew_lease`, `stop_runner`, `confirm_stopped`；网络操作每次≤3秒，控制帧失败不能阻塞另一端续约或遥测。

- [ ] **Step 1 — 写失败测试。** 从 STOPPED 到 STARTING到 READY 必须同时有双机身份、真实frontend backend_ready、fresh peer和lease；前端初始503不能造成握手死锁。peer帧5秒停更关闭准入、30秒失败；process/link明确失败即时终止epoch；恢复帧不能使 FAILED重返READY。用fake clock证明重试5/15/30秒和600秒滚动窗口最多3次，重启监督器也不重置次数；磁盘写失败、损坏ledger、未知远端残留时不会start。正常drain时保持Worker租约直到Head结束；故障停止时两端有界收尾。

  断言：`assert len(automatic_attempts_within_600s) == 3`；第三次自动尝试也失败后`assert supervisor.snapshot().phase == "operator_required"`；只有首次人工/发布启动不计自动重试，不能多出第四次自动start。
- [ ] **Step 2 — 运行 RED。** 分别运行 `python3 -m unittest discover -s runtime/experiments/deepseek_v41/dual_node -p test_s0_supervisor.py -v` 和 `-p test_s0_host_adapter.py`。
- [ ] **Step 3 — 实现身份与启动状态机。** Head取得独占文件锁；核对旧intent/receipt和两端实际状态，确认旧pair停止后原子写新epoch，再启动两端runner。单次 pair 启动总预算600秒，从第一次加载开始；各子步骤使用剩余额度，不能串出两个600秒。持续续约和观测独立运行。监督器读取前端503健康体中的 backend_ready/epoch，再将pair_verified/READY原子发布；不能以HTTP200自己证明自己ready。stdio v2不加新运维事件。
- [ ] **Step 4 — 实现失败、重试与适配器。** 终态先关闭准入/续约授权，再清理；仅已确认的进程故障且两端可达/温度正常/停止已确认可自动重试。retry ledger在动作前持久化，失败即不执行。相同boot用BOOTTIME判断600秒窗口；boot改变或时间证据不足时，旧尝试保守计入随后600秒，不靠墙钟回退清空配额。监督器恢复先做旧epoch清理，不能接管旧nonce续租。SSH使用既有host key验证、BatchMode、固定命令与stdin帧，重连后新observer nonce明确登记；不把SSH重连算成模型已恢复。日志只保留配置摘要和故障，不打印环境秘密。
- [ ] **Step 5 — GREEN、提交审查。** fake adapter证明同时两端停止、非预期重试无GPU动作、只认同一bundle、3次上限、旧controller帧被runner拒绝。`git commit -m "feat: supervise paired Spark epochs with bounded recovery"`。

## Task 7：可审阅部署包与无模型故障注入

**Files:** Create `OPS/acceptance.py`, `OPS/test_s0_acceptance.py`, `OPS/README.md`; Modify `OPS/{cli,host_adapter}.py`, `OPS/systemd/*.service`, `.github/workflows/ci.yml`。

**Interfaces:** CLI子命令固定为 `validate`, `render`, `preflight`, `start`, `stop`, `status`, `rollback`, `qualify`。所有命令经 `python3 -m runtime.experiments.deepseek_v41.dual_node.service_ops` 调用；`validate/render` 无远端动作，`preflight` 只读；`start/stop/rollback/qualify` 默认只列动作，带 `--apply` 才执行。`render --bundle <path> --output <dir>` 输出 units、静态bundle、启动argv、回退动作和manifest摘要；`run_acceptance(config, driver, output: Path) -> AcceptanceResult` 区分 fake、cpu-container、model 模式，默认 fake。结果保留每一 case 的请求结果、检测/停止/恢复时间、确认身份与错误，不仅总PASS/FAIL。

- [ ] **Step 1 — 写失败测试。** `default_cli_is_non_mutating`, `rendered_stoppost_uses_the_shared_deadline`, `one_rank_stop_failure_prevents_restart`, `supervisor_and_frontend_death_still_stops_worker`, `partial_stream_is_not_replayed`, `retry_ledger_write_failure_refuses_start`。用两个真实 mock 后端子进程/临时状态目录连接 Rust frontend 与Python监督逻辑，按fixture注入缺帧/乱序/进程死亡；测试进度持续时监督器死亡仍会停，不只测试GPU沉默场景。

  断言：没有`--apply`时`assert host_mutations == []`；双进程死亡后`assert worker_stop.confirmed_stopped is True`；部分流失败后`assert replayed_request_ids == []`；同一次stop的所有cleanup动作`assert action.deadline_ms == first_stop_deadline_ms`。
- [ ] **Step 2 — 运行 RED。** `python3 -m unittest discover -s runtime/experiments/deepseek_v41/dual_node -p test_s0_acceptance.py -v`，并运行 Rust readiness/stdio/HTTP相关新测试。预期缺少CLI/跨进程行为导致失败。
- [ ] **Step 3 — 实现部署与可核验启动清单。** `preflight` 收集现有绑定地址、原unit/脚本/容器身份、启动env allowlist、两端固定image ID、完整GPU bundle与可加载段摘要、activation/deployment/密钥文件身份；输出 `preflight.json`、`rollback.json` 和有序动作，不执行 stop/drop-caches/模型 warm-up。复制版本化代码和前端到新目录，保留旧二进制；units 以既有部署用户运行，权限不足明确失败，不自动改变sudo/SSH策略。移交时先停止旧控制脚本/目标服务，再启用唯一监督器；其他工作负载完全不动。
- [ ] **Step 4 — GREEN及完整CPU验证。** 跑一次运维全套、`cargo test --offline --locked --manifest-path runtime/services/deepseek_v41_agent/Cargo.toml`、`cargo test --offline --locked --manifest-path runtime/services/deepseek_v41_agent/Cargo.toml --test cxx_interop -- --ignored --nocapture`。将运维CPU测试加入现有Python CI工作流，不引入GPU/SSH依赖。完整lint既有债务仍单独报告；本次变更自身不得新增未解释诊断。
- [ ] **Step 5 — 在两台实际systemd/Docker上做CPU隔离验证。** 使用已存在的 build image、`--runtime=runc --network none`、不传GPU、128MiB内存/有限PID及CPU配额；测试专用nonce、unit名称、state root和端口，不与18971生产端口/现有容器重名。先 `systemd-analyze verify`；随后杀runner、杀监督器+frontend、卡住fake Docker适配器，证明独立停止和最后清理者。所有真实测试容器/units按其记录身份清理。只有确认旧mock容器都停止且记录完整才写该项PASS；无法执行就记录未验收。
- [ ] **Step 6 — 提交、整分支审查、本地合并。** `git commit -m "test: qualify Spark supervisor deployment and failure recovery"`。完成各任务审查后再做整体分支审查；修复发现并只重跑受影响检查。将通过的代码合入本地main，归档证据后清理自己的实现分支/worktree；没有push。文档修改不要求重跑旧的全部native数值组。

## Task 8：受监护部署与实机稳定性报告

**Files/artifacts:** 源码仅在验收发现明确缺陷时另开修复任务；报告与原始记录写入 `/home/developer/.cache/mirage-ops/spark-stability-20261003/`，包括 `deployment.json`, `rollback.json`, `acceptance.jsonl`, `telemetry-<host>.jsonl`, `STABILITY_REPORT.md`。不覆盖此前失败的性能报告。

**Interfaces:** 使用任务7已测试的CLI、immutable bundle与AcceptanceResult；现场情况写入 `environment.json`：机箱内主机、两台进出风、室温、电源适配器、锁频/NVMe策略。未知项如实保留，不能伪造为已核查；确认现场条件前先完成CPU工作，不启动新的持续压力测试。

- [ ] **Step 1 — 生成最终reviewable包与备份。** 在冻结源码上构建新前端，记录编译器/Cargo.lock/二进制身份；两台GPU后端继续核对原int12的完整及加载段摘要，不宣称其全文件字节相同。读取当前实际设置：截至19:29生产`MIRAGE_BACKEND_STALL_S=600`、两个容器restart=no且独立cgroup；新候选明确使用600/60/300/300策略。保存精确还原动作和旧服务前端，不执行历史控制器的宽泛清理或drop-caches。`validate/render/preflight`通过后，已有停服授权涵盖移交操作。
- [ ] **Step 2 — 执行有界移交并验证空闲/短请求。** 用新控制者成对启动；验证backend_ready、身份、fresh peer/lease和双机内存后，运行一个短真实生成。单独测最多2K/8K负载及取消/监控断联，实时执行85°C/硬件热限频/8GiB/失联停止规则。监控缺失、恢复异常或boot变化立即FAIL，不跳到大上下文。
- [ ] **Step 3 — 三次进程故障恢复验收。** 只杀属于本epoch的目标进程，不拔电/破坏物理链路/制造过热。分别记录故障发现、readiness失效、旧pair停止、重新ready、首个成功生成时刻；中途SSE只终止一次、不重放。每次开始前检查温度/余量，遵守10分钟3次自动重试限制；不能为完成测试放宽额度。确认新监督器/lease有效后方可进入下一次。
- [ ] **Step 4 — 单变量锁频试验及递进持续测试。** 保留当前2418MHz锁频作为短测对照，比较驱动自动频率；修改前保存服务状态和恢复命令，其他模型/缓存/输入不变。达到任何停止线即中止并保留原始数据；不自动在仍热的机器上重试。短测和恢复通过后才做30分钟、2小时混合请求，记录软件/硬件限频及持续速度。最后运行6个真实Claude Code会话检验新前端协议、取消和工具调用；涉及更长输入前确认受监护阶梯已通过。195K/512K/1M及24小时最终验收不在S0偷偷提前执行。
- [ ] **Step 5 — 生成自洽报告和后续状态。** 分开给出源码测试、进程恢复、主机持续稳定结果，记录实际时长、全部成功/失败请求、检测延迟/RTO、温度/频率/内存曲线和人工操作。若发生主机失联，稳定性FAIL，停止加负载并报告需要的现场/硬件动作；不能以自动重启或成功请求比例改写结论。仅软件候选失败且两端环境/停止已确认时按清单成对回退；温度/主机故障进入operator_required，不在仍热或失联机器上自动重新加载int12。回退公开其较低已验证能力。S0通过后继续S1新mainGPU验收，不宣称1M或并发已完成。

## 计划自审与交接

| S0设计要求 | 负责任务 |
| --- | --- |
| bundle/boot/epoch身份、原子状态、秘密不出健康接口 | 1、3、6 |
| 有界启动、真实进度、取消确认、130秒停止 | 2、3、4 |
| 独立peer心跳、5/30秒策略、监控丢失时已接受任务也结束 | 3、4、5、7 |
| 双端独立停止、runner死亡、容器不在控制组、替换控制者先隔离旧实例 | 4、6、7 |
| 有限重试、持久化额度、operator_required、回退与不重放 | 1、6、7、8 |
| 家庭环境、锁频单变量、热/内存中止、原始证据 | 5、8 |
| 各任务测试/审查、整分支审查、本地main合并、实机报告 | 1–8 |

控制者已完成自审：spec逐节映射如上；接口名称和消费方一致，首次启动unknown与已运行进程死亡分开，readiness握手无相互等待；五项Review Focus均有指定测试。自审修正了两处错误承诺：rename后目录fsync失败无法保证旧文件仍在，以及温度故障不能立即自动回退重新加载。所有timeout为待实现策略，均未写成实测成绩。没有源码任务可把温控根因未知当作“监控通过即可上线”的理由，也没有测试将mock结果记作硬件通过。

本计划的用户审阅确认之后，沿用已选定的逐任务实现+独立审查方式执行；不再询问执行方式或重复申请停服窗口。此交接前不写产品代码、不装依赖、不修改生产配置。
