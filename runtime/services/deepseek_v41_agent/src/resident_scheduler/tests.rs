mod active_limit;
mod bank_choice;
mod adaptive_prefill;
mod joint_decode;
mod multi_token;

use super::*;
use crate::cursor_backend::CursorBackend;
use crate::cursor_protocol::{CursorCapabilities, CursorCompletion, parse_ready};
use crate::engine::{BackendInfo, BackendRun, Engine, JobEvents, RequestClass, digest};
use std::future::Future;
use std::pin::Pin;
use tokio::sync::oneshot;

struct Operation {
    command: CursorCommand,
    reply: oneshot::Sender<Result<CursorBatch, String>>,
}
struct JointOperation {
    command: JointCursorCommand,
    reply: oneshot::Sender<Result<JointCursorBatch, String>>,
}
struct Controlled {
    joint_operations: mpsc::Sender<JointOperation>,
    capabilities: CursorCapabilities,
    operations: mpsc::Sender<Operation>,
    failure: Mutex<Option<String>>,
    stop: tokio::sync::watch::Sender<bool>,
}
impl SessionBackend for Controlled {
    fn info(&self) -> &BackendInfo {
        &self.capabilities.info
    }
    fn cursor_backend(&self) -> Option<&dyn CursorBackend> {
        Some(self)
    }
    fn start(&self, _: BackendRequest) -> Result<BackendRun, String> {
        panic!("serial start")
    }
    fn is_healthy(&self) -> bool {
        self.failure.lock().unwrap().is_none()
    }
    fn failure(&self) -> Option<String> {
        self.failure.lock().unwrap().clone()
    }
}
impl CursorBackend for Controlled {
    fn exchange_joint(
        &self,
        command: JointCursorCommand,
    ) -> Pin<Box<dyn Future<Output = Result<JointCursorBatch, String>> + Send + '_>> {
        Box::pin(async move {
            let (reply, rx) = oneshot::channel();
            self.joint_operations
                .send(JointOperation { command, reply })
                .await
                .map_err(|_| "joint fixture closed")?;
            tokio::time::timeout(self.operation_timeout(), rx)
                .await
                .map_err(|_| "joint timeout")?
                .map_err(|_| "joint fixture closed")?
        })
    }

    fn capabilities(&self) -> &CursorCapabilities {
        &self.capabilities
    }
    fn operation_timeout(&self) -> Duration {
        Duration::from_secs(2)
    }
    fn failure_signal(&self) -> tokio::sync::watch::Receiver<bool> {
        self.stop.subscribe()
    }
    fn fail(&self, message: String) {
        self.failure.lock().unwrap().get_or_insert(message);
        self.stop.send_replace(true);
    }
    fn exchange(
        &self,
        command: CursorCommand,
    ) -> Pin<Box<dyn Future<Output = Result<CursorBatch, String>> + Send + '_>> {
        Box::pin(async move {
            let (reply, rx) = oneshot::channel();
            self.operations
                .send(Operation { command, reply })
                .await
                .unwrap();
            // The fixture represents the transport-owned timeout.
            tokio::time::timeout(self.operation_timeout(), rx)
                .await
                .map_err(|_| "operation timeout".to_string())?
                .map_err(|_| "fixture closed".to_string())?
        })
    }
}
struct Native {
    revision: u64,
    joint_enabled: bool,
    request: BackendRequest,
    prompt: Vec<u32>,
    generated: usize,
    prepared: bool,
}
struct Harness {
    joint_rx: mpsc::Receiver<JointOperation>,
    backend: Arc<Controlled>,
    rx: mpsc::Receiver<Operation>,
    histories: Vec<Vec<u32>>,
    live: HashMap<String, Native>,
    /// Behave as a serve without KV6: refuse a fork whose source is busy.
    refuse_live_forks: bool,
}
impl Harness {
    async fn next(&mut self) -> Operation {
        self.rx.recv().await.unwrap()
    }
    fn batch(&mut self, command: &CursorCommand) -> CursorBatch {
        let id = command.request_id().to_string();
        let (slot, observations, boundary) = match command {
            CursorCommand::Begin(r)
                if self.refuse_live_forks
                    && r.fork_from.is_some_and(|f| self.live.values().any(|n| n.request.slot == f)) =>
            {
                (
                    r.slot,
                    vec![],
                    CursorBoundary::Rejected {
                        terminal: false,
                        message: "fork source is busy".into(),
                        snapshot: None,
                    },
                )
            }
            CursorCommand::Begin(r) => {
                let source = r.fork_from.unwrap_or(r.slot);
                assert_eq!(digest(&self.histories[source][..r.keep]), r.keep_digest);
                let mut prompt = self.histories[source][..r.keep].to_vec();
                prompt.extend_from_slice(&r.append);
                self.live.insert(
                    id.clone(),
                    Native {
                        revision: 1,
                        joint_enabled: false,
                        request: r.clone(),
                        prompt,
                        generated: 0,
                        prepared: false,
                    },
                );
                (r.slot, vec![], CursorBoundary::Accepted)
            }
            CursorCommand::Advance {
                max_input_tokens, ..
            }
            | CursorCommand::Prepare {
                max_input_tokens, ..
            } => {
                let preparing = matches!(command, CursorCommand::Prepare { .. });
                let n = self.live.get_mut(&id).unwrap();
                n.joint_enabled |= preparing;
                let slot = n.request.slot;
                let mut observations = vec![];
                if !n.prepared {
                    self.histories[slot] = n.prompt[..n.request.keep].to_vec();
                    n.prepared = true;
                }
                if self.histories[slot].len() < n.prompt.len() {
                    let target = n.prompt.len() - usize::from(preparing);
                    let pos = (self.histories[slot].len() + max_input_tokens).min(target);
                    self.histories[slot] = n.prompt[..pos].to_vec();
                    observations.push(CursorObservation::Progress { position: pos });
                    if pos == n.prompt.len() {
                        observations.push(CursorObservation::Prefilled {
                            reused: n.request.keep,
                            position: pos,
                        });
                    }
                } else if n.generated > 0 && !preparing {
                    self.histories[slot].push(2);
                }
                if self.histories[slot].len() >= n.prompt.len() && !preparing {
                    observations.push(CursorObservation::Token(2));
                    n.generated += 1;
                }
                let position = self.histories[slot].len();
                let boundary = if n.generated == n.request.max_new_tokens as usize {
                    CursorBoundary::Done(CursorCompletion {
                        stop: StopReason::MaxNewTokens,
                        position,
                        reused: n.request.keep,
                        digest: digest(&self.histories[slot]),
                        sampling: n.request.sampling.unwrap_or(greedy()),
                        forward_steps: position,
                        completion_tokens: n.generated,
                    })
                } else {
                    n.revision += 1;
                    CursorBoundary::Yield {
                        joint_authority: n.joint_enabled.then_some(JointCursorAuthority {
                            revision: n.revision,
                            generation: 1,
                            position,
                            digest: digest(&self.histories[slot]),
                        }),
                        position,
                        digest: digest(&self.histories[slot]),
                    }
                };
                (slot, observations, boundary)
            }
            CursorCommand::Cancel { .. } => {
                let n = self.live.get(&id).unwrap();
                let slot = n.request.slot;
                (
                    slot,
                    vec![],
                    CursorBoundary::Done(CursorCompletion {
                        stop: StopReason::Cancelled,
                        position: self.histories[slot].len(),
                        reused: 0,
                        digest: digest(&self.histories[slot]),
                        sampling: n.request.sampling.unwrap_or(greedy()),
                        forward_steps: 0,
                        completion_tokens: n.generated,
                    }),
                )
            }
        };
        if matches!(
            boundary,
            CursorBoundary::Done(_) | CursorBoundary::Rejected { .. }
        ) {
            self.live.remove(&id);
        }
        CursorBatch {
            request_id: id,
            slot,
            observations,
            boundary,
        }
    }
    fn respond(&mut self, op: Operation) {
        let batch = self.batch(&op.command);
        op.reply.send(Ok(batch)).unwrap();
    }
    async fn step(&mut self) -> String {
        let op = self.next().await;
        let id = op.command.request_id().to_string();
        self.respond(op);
        id
    }
}
fn fixture(slots: usize, queue: usize, config: ResidentConfig) -> (Arc<Engine>, Harness) {
    fixture_capacity(slots, queue, 32768, config)
}
fn fixture_capacity(
    slots: usize,
    queue: usize,
    capacity: usize,
    config: ResidentConfig,
) -> (Arc<Engine>, Harness) {
    fixture_outputs(slots, queue, capacity, config, 1)
}
/// `outputs` > 1 negotiates D3 multi-token advances.
fn fixture_outputs(
    slots: usize,
    queue: usize,
    capacity: usize,
    config: ResidentConfig,
    outputs: usize,
) -> (Arc<Engine>, Harness) {
    let mut ready = serde_json::json!({
        "schema_version":3,"event":"backend_ready","capabilities":{
            "model":"controlled","vocab_size":10000,"slots":vec![serde_json::json!({"max_positions":capacity});slots],
            "rollback":"exact","prefill_chunk":1,"sampling":true,"rollback_points":true,"fork":true,
            "cursor_protocol":1,"max_active":slots,"max_advance_tokens":32768,
            "command_bytes":16777216,"event_bytes":65536,"event_count":8
        }
    });
    if outputs > 1 {
        ready["capabilities"]["max_output_tokens"] = outputs.into();
        ready["capabilities"]["event_count"] = (7 + outputs).into();
    }
    let capabilities = parse_ready(&serde_json::to_vec(&ready).unwrap()).unwrap();
    let (tx, rx) = mpsc::channel(1);
    let (joint_tx, joint_rx) = mpsc::channel(1);
    let backend = Arc::new(Controlled {
        joint_operations: joint_tx,
        capabilities,
        operations: tx,
        failure: Mutex::new(None),
        stop: tokio::sync::watch::channel(false).0,
    });
    let engine = Engine::new_resident(
        backend.clone(),
        EngineConfig {
            max_queue: queue,
            min_reuse_tokens: 1,
            min_fork_gain: 1,
        },
        config,
    )
    .unwrap();
    (
        engine,
        Harness {
            joint_rx,
            backend,
            rx,
            histories: vec![vec![]; slots],
            live: HashMap::new(),
            refuse_live_forks: false,
        },
    )
}
fn job(id: &str, group: Option<&str>, agent: Option<&str>, length: usize, output: u32) -> Job {
    Job {
        request_id: id.into(),
        prompt: vec![3; length],
        eos_ids: vec![1],
        max_new_tokens: output,
        affinity: group.map(str::to_string),
        agent: agent.map(str::to_string),
        class: RequestClass::Main,
        sampling: None,
        rollback_points: vec![],
    }
}
async fn drain(mut events: JobEvents) -> Vec<JobEvent> {
    let mut result = vec![];
    while let Some(event) = events.recv().await {
        result.push(event);
    }
    result
}

fn cache_job(id: &str, group: &str, agent: Option<&str>, token: u32, output: u32) -> Job {
    let mut request = job(id, Some(group), agent, 5, output);
    request.prompt.fill(token);
    request
}

async fn seed_cache(engine: &Arc<Engine>, h: &mut Harness, id: &str, token: u32) {
    let response = engine.submit(cache_job(id, id, None, token, 1)).unwrap();
    assert_eq!(h.step().await, id);
    assert_eq!(h.step().await, id);
    assert!(matches!(
        drain(response).await.last(),
        Some(JobEvent::Finished { .. })
    ));
}

async fn finish_cache_requests(h: &mut Harness, outputs: Vec<JobEvents>) {
    // Fixed bound: all these requests have five output tokens and no replay.
    for _ in 0..32 {
        if h.live.is_empty() {
            break;
        }
        h.step().await;
    }
    assert!(h.live.is_empty());
    for response in outputs {
        assert!(matches!(
            drain(response).await.last(),
            Some(JobEvent::Finished { .. })
        ));
    }
}

#[tokio::test]
async fn owner_admission_historical_owner_progresses_beside_replacement_writer() {
    let (engine, mut h) = fixture(2, 4, ResidentConfig::default());
    seed_cache(&engine, &mut h, "old", 3).await;
    seed_cache(&engine, &mut h, "other", 4).await;
    let replacement = engine
        .submit(cache_job("replacement", "new", None, 5, 5))
        .unwrap();
    let begin = h.next().await;
    assert!(matches!(&begin.command, CursorCommand::Begin(r) if r.slot == 0 && r.keep == 0));
    h.respond(begin);
    // The held native operation establishes arrival order without sleeps.
    let held = h.next().await;
    let historical = engine
        .submit(cache_job("historical", "old", None, 3, 5))
        .unwrap();
    h.respond(held);
    let begin = h.next().await;
    assert!(
        matches!(&begin.command, CursorCommand::Begin(r) if r.request_id == "historical" && r.slot == 1)
    );
    h.respond(begin);
    let mut advances = HashMap::<String, usize>::new();
    for _ in 0..4 {
        let op = h.next().await;
        assert!(matches!(op.command, CursorCommand::Advance { .. }));
        *advances.entry(op.command.request_id().into()).or_default() += 1;
        h.respond(op);
        assert_eq!(
            h.live.len(),
            2,
            "both owners progress before either finishes"
        );
    }
    assert_eq!(advances["historical"], 2);
    assert_eq!(advances["replacement"], 2);
    finish_cache_requests(&mut h, vec![replacement, historical]).await;
    assert!(engine.backend_healthy());
}

async fn cached_family_arrival(child_first: bool) {
    let (engine, mut h) = fixture(4, 4, ResidentConfig::default());
    for (id, token) in [("parent", 3), ("one", 4), ("two", 5), ("three", 6)] {
        seed_cache(&engine, &mut h, id, token).await;
    }
    let parent = cache_job("resume", "parent", None, 3, 5);
    let child = cache_job("child", "parent", Some("child"), 7, 5);
    let (first, second) = if child_first {
        (child, parent)
    } else {
        (parent, child)
    };
    let first_output = engine.submit(first).unwrap();
    let begin = h.next().await;
    assert!(
        matches!(&begin.command, CursorCommand::Begin(r) if r.slot == if child_first { 1 } else { 0 })
    );
    h.respond(begin);
    let held = h.next().await;
    let second_output = engine.submit(second).unwrap();
    h.respond(held);
    let begin = h.next().await;
    match &begin.command {
        CursorCommand::Begin(r) if child_first => {
            assert_eq!((r.slot, r.keep, r.fork_from), (0, 4, None));
            assert_eq!(r.keep_digest, digest(&[3; 4]));
        }
        CursorCommand::Begin(r) => assert_eq!((r.slot, r.keep, r.fork_from), (1, 0, None)),
        other => panic!("second family member did not begin: {other:?}"),
    }
    h.respond(begin);
    let mut advances = HashMap::<String, usize>::new();
    for _ in 0..4 {
        let op = h.next().await;
        assert!(matches!(op.command, CursorCommand::Advance { .. }));
        *advances.entry(op.command.request_id().into()).or_default() += 1;
        h.respond(op);
        assert_eq!(h.live.len(), 2);
    }
    assert_eq!(advances["resume"], 2);
    assert_eq!(advances["child"], 2);
    finish_cache_requests(&mut h, vec![first_output, second_output]).await;
    assert!(engine.backend_healthy());
}

#[tokio::test]
async fn owner_admission_child_first_preserves_idle_parent_cache() {
    cached_family_arrival(true).await;
}

#[tokio::test]
async fn owner_admission_parent_first_retains_cache_and_progress() {
    cached_family_arrival(false).await;
}

#[tokio::test]
async fn owner_admission_parent_preference_uses_only_idle_target() {
    let (engine, mut h) = fixture(2, 4, ResidentConfig::default());
    seed_cache(&engine, &mut h, "parent", 3).await;
    seed_cache(&engine, &mut h, "other", 4).await;
    let other = engine
        .submit(cache_job("busy", "other", None, 4, 5))
        .unwrap();
    let begin = h.next().await;
    assert!(matches!(&begin.command, CursorCommand::Begin(r) if r.slot == 1));
    h.respond(begin);
    let held = h.next().await;
    let child = engine
        .submit(cache_job("child", "parent", Some("child"), 7, 5))
        .unwrap();
    h.respond(held);
    let begin = h.next().await;
    assert!(
        matches!(&begin.command, CursorCommand::Begin(r) if r.slot == 0 && r.keep == 0 && r.fork_from.is_none())
    );
    h.respond(begin);
    finish_cache_requests(&mut h, vec![other, child]).await;
    assert!(engine.backend_healthy());
}

async fn restored_historical_target(cancel: bool) {
    let (engine, mut h) = fixture(2, 4, ResidentConfig::default());
    seed_cache(&engine, &mut h, "old", 3).await;
    seed_cache(&engine, &mut h, "other", 4).await;
    let replacement = engine
        .submit(cache_job("replacement", "new", None, 5, 5))
        .unwrap();
    let begin = h.next().await;
    assert!(matches!(&begin.command, CursorCommand::Begin(r) if r.slot == 0));
    // Both versions will have owner "old" if this accepted but unprepared
    // replacement restores its unchanged native target after refusal/cancel.
    let mut longer = cache_job("historical", "old", None, 3, 1);
    longer.prompt.extend_from_slice(&[3, 3, 4]);
    let historical = engine.submit(longer).unwrap();
    let mut outputs = vec![historical];
    if cancel {
        drop(replacement);
    } else {
        outputs.push(replacement);
    }
    h.respond(begin);
    let begin = h.next().await;
    assert!(
        matches!(&begin.command, CursorCommand::Begin(r) if r.request_id == "historical" && r.slot == 1)
    );
    h.respond(begin);
    let op = h.next().await;
    assert_eq!(op.command.request_id(), "replacement");
    if cancel {
        assert!(matches!(op.command, CursorCommand::Cancel { .. }));
        h.respond(op);
    } else {
        assert!(matches!(op.command, CursorCommand::Advance { .. }));
        h.live.remove("replacement");
        op.reply
            .send(Ok(CursorBatch {
                request_id: "replacement".into(),
                slot: 0,
                observations: vec![],
                boundary: CursorBoundary::Rejected {
                    terminal: true,
                    message: "setter refused".into(),
                    snapshot: Some((5, digest(&[3; 5]))),
                },
            }))
            .unwrap();
    }
    h.step().await;
    assert!(matches!(
        drain(outputs.remove(0)).await.last(),
        Some(JobEvent::Finished { .. })
    ));
    for response in outputs {
        assert_eq!(
            drain(response).await.last(),
            Some(&JobEvent::Failed("setter refused".into()))
        );
    }
    assert_eq!(h.histories[0], vec![3; 5]);
    assert_eq!(
        engine
            .slots()
            .iter()
            .filter(|s| s.affinity.as_deref() == Some("old"))
            .count(),
        2
    );
    let mut reuse = cache_job("reuse", "old", None, 3, 1);
    reuse.prompt.extend_from_slice(&[3, 3, 4, 8]);
    let response = engine.submit(reuse).unwrap();
    let begin = h.next().await;
    assert!(
        matches!(&begin.command, CursorCommand::Begin(r) if r.slot == 1 && r.keep == 8 && r.fork_from.is_none()),
        "reuse the matching committed version: {:?}",
        begin.command
    );
    h.respond(begin);
    h.step().await;
    assert!(matches!(
        drain(response).await.last(),
        Some(JobEvent::Finished { reused: 8, .. })
    ));
    assert!(engine.backend_healthy());
}

#[tokio::test]
async fn owner_admission_refusal_restores_old_target_and_reuses_newer_version() {
    restored_historical_target(false).await;
}

#[tokio::test]
async fn owner_admission_cancel_restores_old_target_and_reuses_newer_version() {
    restored_historical_target(true).await;
}

#[tokio::test]
async fn owner_admission_rejected_begin_keeps_historical_cache_owner() {
    let (engine, mut h) = fixture(2, 4, ResidentConfig::default());
    seed_cache(&engine, &mut h, "old", 3).await;
    seed_cache(&engine, &mut h, "other", 4).await;
    let replacement = engine
        .submit(cache_job("replacement", "new", None, 5, 1))
        .unwrap();
    let begin = h.next().await;
    assert!(matches!(&begin.command, CursorCommand::Begin(r) if r.slot == 0));
    assert_eq!(engine.slots()[0].affinity.as_deref(), Some("old"));
    begin
        .reply
        .send(Ok(CursorBatch {
            request_id: "replacement".into(),
            slot: 0,
            observations: vec![],
            boundary: CursorBoundary::Rejected {
                terminal: false,
                message: "begin refused".into(),
                snapshot: None,
            },
        }))
        .unwrap();
    assert_eq!(
        drain(replacement).await.last(),
        Some(&JobEvent::Failed("begin refused".into()))
    );
    assert_eq!(h.histories[0], vec![3; 5]);
    assert_eq!(engine.slots()[0].affinity.as_deref(), Some("old"));
    let response = engine
        .submit(cache_job("resume", "old", None, 3, 1))
        .unwrap();
    let begin = h.next().await;
    assert!(
        matches!(&begin.command, CursorCommand::Begin(r) if r.slot == 0 && r.keep == 4 && r.fork_from.is_none())
    );
    h.respond(begin);
    h.step().await;
    assert!(matches!(
        drain(response).await.last(),
        Some(JobEvent::Finished { reused: 4, .. })
    ));
    assert!(engine.backend_healthy());
}

#[tokio::test]
async fn round_robin_groups_and_children() {
    let (engine, mut h) = fixture(4, 8, ResidentConfig::default());
    let mut outputs = vec![];
    for (id, group, agent) in [
        ("a", "g", Some("a")),
        ("b", "g", Some("b")),
        ("c", "g", Some("c")),
        ("z", "z", None),
    ] {
        outputs.push(engine.submit(job(id, Some(group), agent, 1, 8)).unwrap());
    }
    for _ in 0..4 {
        let op = h.next().await;
        assert!(matches!(op.command, CursorCommand::Begin(_)));
        h.respond(op);
    }
    let mut turns = vec![];
    for _ in 0..12 {
        let op = h.next().await;
        assert!(matches!(op.command, CursorCommand::Advance { .. }));
        turns.push(op.command.request_id().to_string());
        h.respond(op);
    }
    for window in turns.windows(2) {
        assert!(window.iter().any(|id| id == "z"), "{turns:?}");
    }
    for window in turns.windows(6) {
        for child in ["a", "b", "c"] {
            assert!(window.iter().any(|id| id == child), "{turns:?}");
        }
    }
}
#[tokio::test]
async fn mixed_prefill_decode() {
    let (engine, mut h) = fixture(
        2,
        2,
        ResidentConfig {
            quantum: 2,
            ..ResidentConfig::default()
        },
    );
    let _long = engine.submit(job("long", None, None, 20, 2)).unwrap();
    let _short = engine.submit(job("short", None, None, 1, 4)).unwrap();
    h.step().await;
    h.step().await;
    let a = h.step().await;
    let b = h.step().await;
    assert_ne!(a, b);
    assert!(h.live.contains_key("long") && h.live.contains_key("short"));
}
#[tokio::test]
async fn same_owner_and_fork_leases() {
    let (engine, mut h) = fixture(4, 4, active_limit::limited(2));
    let first = engine.submit(job("first", Some("g"), None, 5, 1)).unwrap();
    h.step().await;
    h.step().await;
    drain(first).await;
    let _child = engine
        .submit(job("child", Some("g"), Some("child"), 6, 5))
        .unwrap();
    let op = h.next().await;
    assert!(matches!(&op.command,CursorCommand::Begin(r) if r.fork_from==Some(0)));
    h.respond(op);
    let _rewrite = engine
        .submit(job("rewrite", Some("g"), None, 7, 1))
        .unwrap();
    for _ in 0..3 {
        let op = h.next().await;
        assert_eq!(op.command.request_id(), "child");
        h.respond(op);
    }
    assert_eq!(engine.resident_status().unwrap().queued, 1);
}
#[tokio::test]
async fn slow_receiver_and_cancel() {
    let (engine, mut h) = fixture(2, 2, ResidentConfig::default());
    let mut slow = engine
        .submit(job("slow", None, None, 1, resident_mailbox::DATA_EVENTS as u32 + 1000))
        .unwrap();
    h.step().await;
    for _ in 0..resident_mailbox::DATA_EVENTS - 1 {
        h.step().await;
    }
    let cancel = h.next().await;
    assert!(matches!(cancel.command, CursorCommand::Cancel { .. }));
    assert_eq!(engine.resident_status().unwrap().cancelling, 1);
    let other = engine.submit(job("other", None, None, 1, 1)).unwrap();
    assert!(
        h.rx.try_recv().is_err(),
        "unfinished cancel must stay pinned"
    );
    h.respond(cancel);
    h.step().await;
    h.step().await;
    assert!(matches!(
        drain(other).await.last(),
        Some(JobEvent::Finished { .. })
    ));
    let mut last = None;
    while let Some(e) = slow.recv().await {
        last = Some(e);
    }
    assert!(matches!(last, Some(JobEvent::Failed(_))));
}
#[tokio::test]
async fn admission_lifetime_and_bytes() {
    let (engine, mut h) = fixture(
        4,
        0,
        ResidentConfig {
            max_prompt_bytes: 16,
            max_active: Some(1),
            ..ResidentConfig::default()
        },
    );
    assert!(matches!(
        engine.submit(job("large", None, None, 5, 1)),
        Err(SubmitError::QueueFull { .. })
    ));
    let mut done = engine.submit(job("done", None, None, 4, 1)).unwrap();
    h.step().await;
    h.step().await;
    // Drain only the three data events; the completed terminal stays unread.
    for _ in 0..3 {
        assert!(done.recv().await.is_some());
    }
    assert!(!engine.busy());
    assert_eq!(engine.resident_status().unwrap().retained_prompt_bytes, 0);
    assert!(matches!(
        engine.try_reserve(),
        Err(SubmitError::QueueFull { .. })
    ));
    drain(done).await;
    assert!(engine.try_reserve().is_ok());
}
#[tokio::test]
async fn authoritative_prefix_validation() {
    let (engine, mut h) = fixture(1, 1, ResidentConfig::default());
    let response = engine.submit(job("bad", None, None, 3, 1)).unwrap();
    h.step().await;
    let op = h.next().await;
    let mut batch = h.batch(&op.command);
    if let CursorBoundary::Done(done) = &mut batch.boundary {
        done.digest ^= 1;
    }
    op.reply.send(Ok(batch)).unwrap();
    let events = drain(response).await;
    // A wrong digest on this request's terminal batch fails the request and drops the
    // slot's cache; the backend keeps serving.
    assert!(matches!(events.last(), Some(JobEvent::Failed(m)) if m.contains("desynchronized")));
    assert!(engine.backend_healthy());
    assert!(!engine.slots()[0].valid);
    // The next request on the slot keeps nothing of it.
    let next = engine.submit(job("next", None, None, 3, 1)).unwrap();
    let op = h.next().await;
    assert!(matches!(&op.command, CursorCommand::Begin(r) if r.keep == 0));
    h.respond(op);
    h.step().await;
    assert!(matches!(drain(next).await.last(), Some(JobEvent::Finished { .. })));
}

#[tokio::test]
async fn resident_idle_admission_rotates_waiting_groups() {
    let (engine, mut h) = fixture(1, 8, ResidentConfig::default());
    let mut responses = vec![];
    for (id, group, agent) in [
        ("a", "g", Some("a")),
        ("b", "g", Some("b")),
        ("c", "g", Some("c")),
        ("z", "z", None),
    ] {
        responses.push(engine.submit(job(id, Some(group), agent, 1, 1)).unwrap());
    }
    let mut order = vec![];
    for _ in 0..4 {
        let op = h.next().await;
        assert!(matches!(op.command, CursorCommand::Begin(_)));
        order.push(op.command.request_id().to_string());
        h.respond(op);
        h.step().await;
    }
    assert_eq!(order, vec!["a", "z", "b", "c"]);
    for response in responses {
        drain(response).await;
    }
}

#[tokio::test]
async fn resident_missing_affinity_and_auxiliary_owner() {
    let (engine, mut h) = fixture(2, 4, ResidentConfig::default());
    let a = engine
        .submit(job("a", None, Some("same-agent"), 1, 4))
        .unwrap();
    let b = engine
        .submit(job("b", None, Some("same-agent"), 1, 4))
        .unwrap();
    for expected in ["a", "b"] {
        let op = h.next().await;
        assert_eq!(op.command.request_id(), expected);
        assert!(matches!(op.command, CursorCommand::Begin(_)));
        h.respond(op);
    }
    assert_eq!(engine.resident_status().unwrap().active, 2);
    drop((a, b));
    // Auxiliary requests still take the same owner's writer lease.
    let (engine, mut h) = fixture(2, 4, ResidentConfig::default());
    let _main = engine.submit(job("main", Some("g"), None, 1, 4)).unwrap();
    let mut aux = job("aux", Some("g"), None, 1, 1);
    aux.class = RequestClass::Auxiliary;
    let _aux = engine.submit(aux).unwrap();
    h.step().await;
    for _ in 0..2 {
        let op = h.next().await;
        assert_eq!(op.command.request_id(), "main");
        assert!(matches!(op.command, CursorCommand::Advance { .. }));
        h.respond(op);
    }
    assert_eq!(engine.resident_status().unwrap().queued, 1);
}

#[tokio::test]
async fn resident_cancel_keeps_source_and_writer_until_ack() {
    let (engine, mut h) = fixture(4, 4, active_limit::limited(2));
    let first = engine.submit(job("first", Some("g"), None, 5, 1)).unwrap();
    h.step().await;
    h.step().await;
    drain(first).await;
    let child = engine
        .submit(job("child", Some("g"), Some("c"), 6, 5))
        .unwrap();
    let begin = h.next().await;
    assert!(matches!(&begin.command,CursorCommand::Begin(r) if r.fork_from==Some(0)));
    h.respond(begin);
    let advance = h.next().await;
    drop(child);
    let _rewrite = engine
        .submit(job("rewrite", Some("g"), None, 7, 1))
        .unwrap();
    h.respond(advance);
    let cancel = h.next().await;
    assert!(matches!(cancel.command, CursorCommand::Cancel { .. }));
    assert_eq!(engine.resident_status().unwrap().cancelling, 1);
    assert!(h.rx.try_recv().is_err());
    h.respond(cancel);
    let rewrite = h.next().await;
    assert!(
        matches!(&rewrite.command,CursorCommand::Begin(r) if r.request_id=="rewrite" && r.slot==0)
    );
    h.respond(rewrite);
}

#[tokio::test]
async fn resident_admission_count_bytes_and_receiver_drop() {
    let (engine, mut h) = fixture(
        2,
        2,
        ResidentConfig {
            max_prompt_bytes: 32,
            ..ResidentConfig::default()
        },
    );
    let mut permits = vec![];
    for _ in 0..4 {
        permits.push(engine.try_reserve().unwrap());
    }
    assert!(matches!(
        engine.try_reserve(),
        Err(SubmitError::QueueFull { .. })
    ));
    drop(permits);
    let a = engine.submit(job("a", None, None, 4, 1)).unwrap();
    let b = engine.submit(job("b", None, None, 4, 1)).unwrap();
    assert_eq!(engine.resident_status().unwrap().retained_prompt_bytes, 32);
    assert!(matches!(
        engine.submit(job("c", None, None, 1, 1)),
        Err(SubmitError::QueueFull { .. })
    ));
    h.step().await;
    h.step().await;
    let held = h.next().await;
    drop(a);
    assert_eq!(engine.resident_status().unwrap().retained_prompt_bytes, 32);
    h.respond(held);
    // A terminal releases prompt retention but output still owns its permit.
    let next = h.next().await;
    h.respond(next);
    drain(b).await;
    assert_eq!(engine.resident_status().unwrap().retained_prompt_bytes, 0);
    assert!(engine.try_reserve().is_ok());
}

#[tokio::test]
async fn resident_preparation_cancel_refusal_and_pending_token() {
    let (engine, mut h) = fixture(1, 2, ResidentConfig::default());
    let first = engine.submit(job("first", Some("g"), None, 5, 1)).unwrap();
    h.step().await;
    h.step().await;
    assert_eq!(
        drain(first)
            .await
            .iter()
            .filter(|e| matches!(e, JobEvent::Token(_)))
            .count(),
        1
    );
    assert_eq!(
        engine.slots()[0].tokens,
        5,
        "last emitted token remains pending"
    );
    // Cancel accepted begin before any preparation: old destination survives.
    let cancel = engine.submit(job("cancel", Some("g"), None, 2, 1)).unwrap();
    let begin = h.next().await;
    drop(cancel);
    h.respond(begin);
    let op = h.next().await;
    assert!(matches!(op.command, CursorCommand::Cancel { .. }));
    h.respond(op);
    let refusal = engine
        .submit(job("refusal", Some("g"), None, 2, 1))
        .unwrap();
    h.step().await;
    assert_eq!(engine.slots()[0].tokens, 5);
    let op = h.next().await;
    op.reply
        .send(Ok(CursorBatch {
            request_id: "refusal".into(),
            slot: 0,
            observations: vec![],
            boundary: CursorBoundary::Rejected {
                terminal: true,
                message: "setter refused".into(),
                snapshot: Some((5, digest(&[3; 5]))),
            },
        }))
        .unwrap();
    assert!(matches!(
        drain(refusal).await.last(),
        Some(JobEvent::Failed(_))
    ));
    assert!(engine.backend_healthy());
    assert_eq!(engine.slots()[0].tokens, 5);
    // A next prompt commits the previously pending token exactly once.
    let mut next = job("next", Some("g"), None, 7, 1);
    next.prompt = vec![3, 3, 3, 3, 3, 2, 4];
    let response = engine.submit(next).unwrap();
    let begin = h.next().await;
    assert!(matches!(&begin.command,CursorCommand::Begin(r) if r.keep==5 && r.append==vec![2,4]));
    h.respond(begin);
    h.step().await;
    assert!(matches!(
        drain(response).await.last(),
        Some(JobEvent::Finished {
            completion_tokens: 1,
            ..
        })
    ));
    assert_eq!(h.histories[0], vec![3, 3, 3, 3, 3, 2, 4]);
}

#[tokio::test]
async fn resident_replay_shrink_and_refusal_after_yield() {
    let (engine, mut h) = fixture(4, 2, active_limit::limited(1));
    let first = engine.submit(job("first", Some("g"), None, 8, 1)).unwrap();
    h.step().await;
    h.step().await;
    drain(first).await;
    let response = engine.submit(job("replay", Some("g"), None, 6, 4)).unwrap();
    h.step().await;
    // An exact rollback may restore a checkpoint below keep, then replay.
    let op = h.next().await;
    h.histories[0] = vec![3; 2];
    op.reply
        .send(Ok(CursorBatch {
            request_id: "replay".into(),
            slot: 0,
            observations: vec![],
            boundary: CursorBoundary::Yield {
                joint_authority: None,
                position: 2,
                digest: digest(&[3; 2]),
            },
        }))
        .unwrap();
    let op = h.next().await;
    op.reply
        .send(Ok(CursorBatch {
            request_id: "replay".into(),
            slot: 0,
            observations: vec![],
            boundary: CursorBoundary::Rejected {
                terminal: true,
                message: "later setter refusal".into(),
                snapshot: Some((2, digest(&[3; 2]))),
            },
        }))
        .unwrap();
    let events = drain(response).await;
    assert!(matches!(events.last(), Some(JobEvent::Failed(_))));
    assert!(engine.backend_healthy());
    assert_eq!(engine.slots()[0].tokens, 2);
    // Shrinking while replaying after emitted output is also legal; it must
    // never cause that output to be delivered or fed twice.
    let response = engine.submit(job("loss", Some("g"), None, 3, 3)).unwrap();
    h.step().await;
    h.step().await;
    let op = h.next().await;
    h.histories[0] = vec![3];
    op.reply
        .send(Ok(CursorBatch {
            request_id: "loss".into(),
            slot: 0,
            observations: vec![],
            boundary: CursorBoundary::Yield {
                joint_authority: None,
                position: 1,
                digest: digest(&[3]),
            },
        }))
        .unwrap();
    let op = h.next().await;
    op.reply
        .send(Ok(CursorBatch {
            request_id: "loss".into(),
            slot: 0,
            observations: vec![],
            boundary: CursorBoundary::Yield {
                joint_authority: None,
                position: 3,
                digest: digest(&[3; 3]),
            },
        }))
        .unwrap();
    h.histories[0] = vec![3; 3];
    h.step().await;
    h.step().await;
    let events = drain(response).await;
    assert_eq!(
        events
            .iter()
            .filter(|e| matches!(e, JobEvent::Token(_)))
            .count(),
        3
    );
    assert!(matches!(
        events.last(),
        Some(JobEvent::Finished {
            completion_tokens: 3,
            ..
        })
    ));
    assert_eq!(h.histories[0], vec![3, 3, 3, 2, 2]);
}

#[tokio::test]
async fn resident_corrupt_completion_fails_all_before_observations() {
    for corruption in ["position", "sampling", "count", "committed_last"] {
        let (engine, mut h) = fixture(1, 2, ResidentConfig::default());
        let first = engine.submit(job("first", None, None, 3, 1)).unwrap();
        let queued = engine.submit(job("queued", None, None, 3, 1)).unwrap();
        h.step().await;
        let op = h.next().await;
        let mut batch = h.batch(&op.command);
        if let CursorBoundary::Done(done) = &mut batch.boundary {
            match corruption {
                "position" => done.position = 100,
                "sampling" => done.sampling.seed = 42,
                "count" => done.completion_tokens = 2,
                _ => {
                    done.position = 4;
                    done.digest = digest(&[3, 3, 3, 2]);
                }
            }
        }
        op.reply.send(Ok(batch)).unwrap();
        let events = drain(first).await;
        assert!(
            events
                .iter()
                .all(|e| !matches!(e, JobEvent::Finished { .. } | JobEvent::Token(_))),
            "{corruption}: {events:?}"
        );
        assert!(matches!(
            drain(queued).await.last(),
            Some(JobEvent::Failed(_))
        ));
        assert!(!engine.backend_healthy());
        assert!(!engine.slots()[0].valid);
    }
}

#[tokio::test(start_paused = true)]
async fn deadlines_are_separate() {
    let config = ResidentConfig {
        max_active: Some(1),
        queue_timeout: Duration::from_secs(1),
        request_timeout: Duration::from_secs(4),
        cancel_timeout: Duration::from_secs(3),
        ..ResidentConfig::default()
    };
    // Queue expiry leaves the independent active operation intact.
    let (engine, mut h) = fixture(4, 2, config.clone());
    let _active = engine.submit(job("active", None, None, 1, 100)).unwrap();
    h.step().await;
    let held = h.next().await;
    let queued = engine.submit(job("queued", None, None, 1, 1)).unwrap();
    tokio::task::yield_now().await;
    tokio::time::advance(Duration::from_millis(1100)).await;
    assert_eq!(
        drain(queued).await.last(),
        Some(&JobEvent::Failed("queue deadline exceeded".into()))
    );
    assert!(engine.backend_healthy());
    h.respond(held);
    // Advance under the operation limit until the total request deadline.
    for millis in [1000, 1000, 1000] {
        let held = h.next().await;
        tokio::time::advance(Duration::from_millis(millis)).await;
        h.respond(held);
    }
    let cancel = h.next().await;
    assert!(matches!(cancel.command, CursorCommand::Cancel { .. }));
    h.respond(cancel);
    assert!(engine.backend_healthy());
    // Operation failure belongs to transport and tears down queued work.
    let (engine, mut h) = fixture(4, 1, config.clone());
    let response = engine.submit(job("operation", None, None, 1, 100)).unwrap();
    h.step().await;
    let _held = h.next().await;
    tokio::time::advance(Duration::from_millis(2100)).await;
    assert_eq!(
        drain(response).await.last(),
        Some(&JobEvent::Failed("operation timeout".into()))
    );
    assert!(!engine.backend_healthy());
    // Cancellation's cumulative deadline includes the outstanding advance.
    let (engine, mut h) = fixture(4, 1, config);
    let response = engine.submit(job("cancel", None, None, 1, 100)).unwrap();
    h.step().await;
    let held = h.next().await;
    drop(response);
    tokio::task::yield_now().await;
    tokio::time::advance(Duration::from_millis(1500)).await;
    h.respond(held);
    let _cancel = h.next().await;
    tokio::time::advance(Duration::from_millis(1600)).await;
    tokio::task::yield_now().await;
    assert_eq!(
        engine.backend_failure().as_deref(),
        Some("cancellation deadline exceeded")
    );
    assert_eq!(engine.resident_status().unwrap().active, 0);
}

#[tokio::test]
async fn resident_terminal_batch_overflow_is_failure() {
    let (engine, mut h) = fixture(1, 0, ResidentConfig::default());
    let last = resident_mailbox::DATA_EVENTS - 1;
    let response = engine.submit(job("last", None, None, 1, last as u32)).unwrap();
    h.step().await;
    for _ in 0..last {
        h.step().await;
    }
    while engine.busy() {
        tokio::task::yield_now().await;
    }
    let events = drain(response).await;
    assert_eq!(events.len(), resident_mailbox::DATA_EVENTS + 1, "full data plus reserved terminal");
    assert!(matches!(events.last(), Some(JobEvent::Failed(_))));
    assert!(engine.backend_healthy());
    assert!(!engine.busy());
}

#[tokio::test]
async fn resident_duplicate_ids_do_not_cross_deliver() {
    let (engine, mut h) = fixture(2, 2, ResidentConfig::default());
    let first = engine.submit(job("same", None, None, 1, 2)).unwrap();
    let duplicate = engine.submit(job("same", None, None, 1, 1)).unwrap();
    h.step().await;
    assert_eq!(
        drain(duplicate).await,
        vec![JobEvent::Failed("duplicate live request id".into())]
    );
    h.step().await;
    h.step().await;
    assert!(matches!(
        drain(first).await.last(),
        Some(JobEvent::Finished {
            completion_tokens: 2,
            ..
        })
    ));
    let reused = engine.submit(job("same", None, None, 1, 1)).unwrap();
    h.step().await;
    h.step().await;
    assert!(matches!(
        drain(reused).await.last(),
        Some(JobEvent::Finished {
            completion_tokens: 1,
            ..
        })
    ));
}

#[tokio::test]
async fn resident_requires_cursor_and_valid_bounds() {
    use crate::mock::{MockBackend, MockConfig, fixed_script};
    let backend = Arc::new(MockBackend::new(
        MockConfig::default(),
        fixed_script(vec![2]),
    ));
    assert!(
        Engine::new_resident(backend, EngineConfig::default(), ResidentConfig::default()).is_err()
    );
    let (engine, h) = fixture(4, 16, ResidentConfig::default());
    for config in [
        ResidentConfig {
            namespace: String::new(),
            ..ResidentConfig::default()
        },
        ResidentConfig {
            namespace: "n".repeat(129),
            ..ResidentConfig::default()
        },
        ResidentConfig {
            quantum: 0,
            ..ResidentConfig::default()
        },
        ResidentConfig {
            quantum: 32769,
            ..ResidentConfig::default()
        },
        ResidentConfig {
            prefill_contended_quantum: Some(1),
            ..ResidentConfig::default()
        },
        ResidentConfig {
            prefill_scheduling: PrefillScheduling::Adaptive,
            prefill_contended_quantum: Some(0),
            ..ResidentConfig::default()
        },
        ResidentConfig {
            prefill_scheduling: PrefillScheduling::Adaptive,
            prefill_contended_quantum: Some(257),
            ..ResidentConfig::default()
        },
        ResidentConfig {
            prefill_scheduling: PrefillScheduling::Adaptive,
            quantum: 32769,
            prefill_contended_quantum: Some(32769),
            ..ResidentConfig::default()
        },
        ResidentConfig {
            prefill_duty_percent: 0,
            ..ResidentConfig::default()
        },
        ResidentConfig {
            prefill_duty_percent: 101,
            ..ResidentConfig::default()
        },
        ResidentConfig {
            max_prompt_bytes: 0,
            ..ResidentConfig::default()
        },
        ResidentConfig {
            queue_timeout: Duration::ZERO,
            ..ResidentConfig::default()
        },
        ResidentConfig {
            request_timeout: Duration::from_secs(1),
            ..ResidentConfig::default()
        },
        ResidentConfig {
            cancel_timeout: Duration::from_secs(2),
            ..ResidentConfig::default()
        },
    ] {
        assert!(config.validate(h.backend.as_ref()).is_err());
    }
    let adaptive = ResidentConfig {
        quantum: 32768,
        prefill_scheduling: PrefillScheduling::Adaptive,
        prefill_contended_quantum: Some(8192),
        ..ResidentConfig::default()
    };
    assert!(adaptive.validate(h.backend.as_ref()).is_ok());
    let status = engine.resident_status().unwrap();
    assert_eq!(status.admission_capacity, 20);
    assert_eq!(status.slot_count, 4);
    assert_eq!(status.max_prompt_bytes, 64 << 20);
    assert_eq!(status.quantum, 256);
    assert!(
        engine
            .slots()
            .iter()
            .all(|slot| slot.capacity == engine.capacity())
    );
    assert_eq!(engine.side_capacity(), Some(engine.capacity()));
}

/// A live source forks from its request's prepared history, never from the
/// bank's committed mirror (stale beyond the request's kept prefix): KV6.
#[tokio::test]
async fn resident_active_source_cannot_fork_stale_mirror() {
    let (engine, mut h) = fixture(2, 2, ResidentConfig::default());
    let seed = engine.submit(job("seed", Some("g"), None, 5, 1)).unwrap();
    h.step().await;
    h.step().await;
    drain(seed).await;
    let _rewrite = engine
        .submit(job("rewrite", Some("g"), None, 6, 4))
        .unwrap();
    h.step().await;
    let held = h.next().await;
    let child = engine
        .submit(job("child", Some("g"), Some("c"), 7, 1))
        .unwrap();
    h.respond(held);
    let begin = h.next().await;
    // The rewrite is prepared: its live history ([3; 6]) is the source, one
    // row longer than the stale mirror's shared prefix (the seed's [3; 5]).
    assert!(
        matches!(&begin.command,CursorCommand::Begin(r) if r.request_id=="child" && r.slot==1 && r.keep==6
            && r.fork_from==Some(0) && r.keep_digest==digest(&[3; 6]))
    );
    h.respond(begin);
    drop(child);
}

#[tokio::test]
async fn resident_dropped_receiver_keeps_admission_until_native_ack() {
    let (engine, mut h) = fixture(4, 0, active_limit::limited(1));
    let response = engine.submit(job("active", None, None, 1, 10)).unwrap();
    h.step().await;
    let held = h.next().await;
    drop(response);
    assert!(matches!(
        engine.try_reserve(),
        Err(SubmitError::QueueFull { .. })
    ));
    h.respond(held);
    let cancel = h.next().await;
    assert!(matches!(cancel.command, CursorCommand::Cancel { .. }));
    assert!(matches!(
        engine.try_reserve(),
        Err(SubmitError::QueueFull { .. })
    ));
    h.respond(cancel);
    while engine.busy() {
        tokio::task::yield_now().await;
    }
    assert!(engine.try_reserve().is_ok());
}

#[tokio::test]
async fn resident_correct_digest_cannot_jump_beyond_advance_budget() {
    let (engine, mut h) = fixture(
        1,
        1,
        ResidentConfig {
            quantum: 1,
            ..ResidentConfig::default()
        },
    );
    let response = engine.submit(job("jump", None, None, 10, 1)).unwrap();
    h.step().await;
    let op = h.next().await;
    op.reply
        .send(Ok(CursorBatch {
            request_id: "jump".into(),
            slot: 0,
            observations: vec![],
            boundary: CursorBoundary::Yield {
                joint_authority: None,
                position: 5,
                digest: digest(&[3; 5]),
            },
        }))
        .unwrap();
    assert!(matches!(
        drain(response).await.last(),
        Some(JobEvent::Failed(_))
    ));
    assert!(!engine.backend_healthy());
}

// With active limit S=2 and four allocated histories, at most S begins
// between active turns and at most S*S group/request turns gives
// (S+1)*S*S = 12 total operations. Replenish B before acknowledging every
// begin, so the competing stream never stops.
async fn replenishing_control_stream(refuse_begin: bool, cancel_a: bool) {
    const OPERATION_BOUND: usize = 12;
    let (engine, mut h) = fixture(4, 1, active_limit::limited(2));
    let a = engine.submit(job("a", Some("a"), None, 3, 1000)).unwrap();
    let mut competitor = Some(
        engine
            .submit(job("b1", Some("b"), Some("1"), 3, 1000))
            .unwrap(),
    );
    let first = h.next().await;
    assert!(matches!(&first.command, CursorCommand::Begin(r) if r.request_id == "a"));
    h.respond(first);
    let mut operation = Some(h.next().await);
    assert!(
        matches!(&operation.as_ref().unwrap().command, CursorCommand::Begin(r) if r.request_id == "b1")
    );
    let _a = if cancel_a {
        drop(a);
        None
    } else {
        Some(a)
    };
    let mut next_id = 2;
    let mut trace = vec![];
    let required_turns = if cancel_a { 1 } else { 4 };
    let mut progressed = 0;
    let mut operations_since_turn = 0;
    for _ in 0..OPERATION_BOUND * required_turns {
        assert!(
            operations_since_turn < OPERATION_BOUND,
            "A made no {} progress within {OPERATION_BOUND} operations while B continued: {trace:?}",
            if cancel_a { "cancel" } else { "advance" }
        );
        operations_since_turn += 1;
        let op = match operation.take() {
            Some(op) => op,
            None => h.next().await,
        };
        trace.push(format!("{:?}", op.command));
        if op.command.request_id() == "a" {
            let desired = if cancel_a {
                matches!(op.command, CursorCommand::Cancel { .. })
            } else {
                matches!(op.command, CursorCommand::Advance { .. })
            };
            h.respond(op);
            if desired {
                progressed += 1;
                operations_since_turn = 0;
                if progressed == required_turns {
                    break;
                }
            }
            continue;
        }
        if let CursorCommand::Begin(request) = &op.command {
            let id = request.request_id.clone();
            let slot = request.slot;
            let receiver = competitor.take().unwrap();
            let receiver = if refuse_begin {
                Some(receiver)
            } else {
                drop(receiver);
                None
            };
            competitor = Some(
                engine
                    .submit(job(
                        &format!("b{next_id}"),
                        Some("b"),
                        Some(&next_id.to_string()),
                        3,
                        1000,
                    ))
                    .unwrap(),
            );
            next_id += 1;
            if refuse_begin {
                op.reply
                    .send(Ok(CursorBatch {
                        request_id: id,
                        slot,
                        observations: vec![],
                        boundary: CursorBoundary::Rejected {
                            terminal: false,
                            message: "semantic begin refusal".into(),
                            snapshot: None,
                        },
                    }))
                    .unwrap();
                assert!(matches!(
                    drain(receiver.unwrap()).await.last(),
                    Some(JobEvent::Failed(_))
                ));
            } else {
                h.respond(op);
            }
        } else {
            assert!(
                matches!(op.command, CursorCommand::Cancel { .. }),
                "{trace:?}"
            );
            h.respond(op);
        }
    }
    assert!(
        progressed == required_turns,
        "A made no {} progress within {OPERATION_BOUND} operations while B continued: {trace:?}",
        if cancel_a { "cancel" } else { "advance" }
    );
    assert!(
        next_id >= 3 && competitor.is_some(),
        "B must remain replenished at A's turn"
    );
}

#[tokio::test]
async fn resident_review_replenishing_drop_cancel_allows_advance() {
    replenishing_control_stream(false, false).await;
}
#[tokio::test]
async fn resident_review_replenishing_drop_cancel_allows_cancellation() {
    replenishing_control_stream(false, true).await;
}
#[tokio::test]
async fn resident_review_replenishing_refusals_allow_advance() {
    replenishing_control_stream(true, false).await;
}
#[tokio::test]
async fn resident_review_replenishing_refusals_allow_cancellation() {
    replenishing_control_stream(true, true).await;
}

async fn token_with_short_committed_prefix(terminal: bool) {
    let (engine, mut h) = fixture(2, 2, ResidentConfig::default());
    let mut a = engine.submit(job("a", Some("a"), None, 3, 3)).unwrap();
    let other = engine
        .submit(job("other", Some("other"), None, 3, 100))
        .unwrap();
    let queued = engine.submit(job("queued", Some("a"), None, 3, 1)).unwrap();
    h.step().await;
    h.step().await;
    assert_eq!(h.step().await, "a");
    assert!(matches!(a.recv().await, Some(JobEvent::Scheduled { .. })));
    assert!(matches!(a.recv().await, Some(JobEvent::Prefilled { .. })));
    assert_eq!(a.recv().await, Some(JobEvent::Token(2)));
    assert_eq!(h.step().await, "other");
    let op = h.next().await;
    assert!(matches!(&op.command, CursorCommand::Advance { request_id,.. } if request_id == "a"));
    let boundary = if terminal {
        CursorBoundary::Done(CursorCompletion {
            stop: StopReason::Cancelled,
            position: 1,
            reused: 0,
            digest: digest(&[3]),
            sampling: greedy(),
            forward_steps: 2,
            completion_tokens: 2,
        })
    } else {
        CursorBoundary::Yield {
            joint_authority: None,
            position: 1,
            digest: digest(&[3]),
        }
    };
    op.reply
        .send(Ok(CursorBatch {
            request_id: "a".into(),
            slot: 0,
            observations: vec![CursorObservation::Token(4)],
            boundary,
        }))
        .unwrap();
    let next = a.recv().await;
    assert!(
        matches!(next, Some(JobEvent::Failed(_))),
        "corrupt token must be withheld: {next:?}"
    );
    assert_eq!(a.recv().await, None);
    for events in [drain(other).await, drain(queued).await] {
        assert!(matches!(events.last(), Some(JobEvent::Failed(_))));
        assert!(
            events
                .iter()
                .all(|event| !matches!(event, JobEvent::Finished { .. } | JobEvent::Token(4)))
        );
    }
    assert!(!engine.backend_healthy());
    assert!(engine.slots().iter().all(|slot| !slot.valid));
    let status = engine.resident_status().unwrap();
    assert_eq!((status.active, status.queued), (0, 0));
}
#[tokio::test]
async fn resident_review_token_yield_requires_complete_previous_prefix() {
    token_with_short_committed_prefix(false).await;
}
#[tokio::test]
async fn resident_review_token_done_requires_complete_previous_prefix() {
    token_with_short_committed_prefix(true).await;
}

// Yield without awaiting a timer: paused-clock auto advance must not hide a
// prematurely dispatched operation or make a pacing assertion vacuous.
async fn settle_duty_actor() {
    for _ in 0..12 {
        tokio::task::yield_now().await;
    }
}
fn duty_config(percent: usize) -> ResidentConfig {
    ResidentConfig {
        quantum: 2,
        prefill_duty_percent: percent,
        ..ResidentConfig::default()
    }
}
async fn finish_duty_fixture(engine: Arc<Engine>, outputs: Vec<JobEvents>, h: &mut Harness) {
    drop(outputs);
    settle_duty_actor().await;
    for _ in 0..20 {
        if !engine.busy() {
            return;
        }
        h.step().await;
        settle_duty_actor().await;
    }
    panic!("duty fixture did not finish cancellation");
}
async fn timed_duty_reply(h: &mut Harness, op: Operation, millis: u64) {
    tokio::time::advance(Duration::from_millis(millis)).await;
    h.respond(op);
    settle_duty_actor().await;
}
fn assert_duty_idle(h: &mut Harness) {
    assert!(matches!(
        h.rx.try_recv(),
        Err(mpsc::error::TryRecvError::Empty)
    ));
}

// Leave a two-token cached owner idle, then close the global gate until
// exactly 200ms with another slot's first 100ms prefill exchange.
async fn cached_duty_gap() -> (Arc<Engine>, Harness, JobEvents, Instant) {
    cached_duty_gap_config(duty_config(50)).await
}
async fn cached_duty_gap_config(
    config: ResidentConfig,
) -> (Arc<Engine>, Harness, JobEvents, Instant) {
    let (engine, mut h) = fixture(2, 4, config);
    let seed = engine
        .submit(job("seed", Some("cached"), None, 2, 1))
        .unwrap();
    h.step().await;
    h.step().await;
    assert!(matches!(
        drain(seed).await.last(),
        Some(JobEvent::Finished { .. })
    ));
    let mut long_request = job("long", Some("long"), None, 100, 2);
    long_request.prompt.fill(7); // a distinct history leaves a real fork gain
    let long = engine.submit(long_request).unwrap();
    h.step().await;
    let first = h.next().await;
    let deadline = Instant::now() + Duration::from_millis(200);
    timed_duty_reply(&mut h, first, 100).await;
    assert_duty_idle(&mut h);
    (engine, h, long, deadline)
}

#[tokio::test(start_paused = true)]
async fn duty_cached_first_step_runs_during_wait() {
    let (engine, mut h, long, deadline) = cached_duty_gap().await;
    let mut cached = engine
        .submit(job("cached", Some("cached"), None, 3, 1))
        .unwrap();
    let begin = h.next().await;
    assert!(matches!(&begin.command, CursorCommand::Begin(r)
        if r.keep == 2 && r.append == [3] && r.fork_from.is_none()));
    h.respond(begin);
    settle_duty_actor().await;
    let probe =
        h.rx.try_recv()
            .expect("cached first step must run during the closed gate");
    assert!(
        matches!(&probe.command, CursorCommand::Advance { request_id, max_input_tokens: 1 }
        if request_id == "cached")
    );
    timed_duty_reply(&mut h, probe, 25).await;
    assert_eq!(Instant::now(), deadline - Duration::from_millis(75));
    let mut first_token = None;
    while let Some(event) = cached.recv().await {
        if let JobEvent::Token(token) = event {
            first_token = Some(token);
        }
    }
    assert_eq!(first_token, Some(2));
    tokio::time::advance(Duration::from_millis(74)).await;
    settle_duty_actor().await;
    assert_duty_idle(&mut h);
    tokio::time::advance(Duration::from_millis(1)).await;
    settle_duty_actor().await;
    let next =
        h.rx.try_recv()
            .expect("long request retains its original wake time");
    assert_eq!(next.command.request_id(), "long");
    h.respond(next);
    finish_duty_fixture(engine, vec![long], &mut h).await;
}

async fn admit_cached_probe(
    engine: &Arc<Engine>,
    h: &mut Harness,
    id: &str,
) -> (JobEvents, Operation) {
    let output = engine.submit(job(id, Some("cached"), None, 3, 1)).unwrap();
    let begin = h.next().await;
    assert!(matches!(&begin.command, CursorCommand::Begin(r)
        if r.keep == 2 && r.append.len() == 1 && r.fork_from.is_none()));
    h.respond(begin);
    settle_duty_actor().await;
    let probe =
        h.rx.try_recv()
            .expect("cached scalar eligible without clock advance");
    assert!(matches!(
        probe.command,
        CursorCommand::Advance {
            max_input_tokens: 1,
            ..
        }
    ));
    (output, probe)
}

fn reply_cached_replay(h: &mut Harness, op: Operation, position: usize) {
    let id = op.command.request_id().to_string();
    let native = h.live.get_mut(&id).unwrap();
    native.prepared = true;
    h.histories[native.request.slot] = native.prompt[..position].to_vec();
    op.reply
        .send(Ok(CursorBatch {
            request_id: id,
            slot: native.request.slot,
            observations: vec![],
            boundary: CursorBoundary::Yield {
                joint_authority: None,
                position,
                digest: digest(&h.histories[native.request.slot]),
            },
        }))
        .unwrap();
}

#[tokio::test(start_paused = true)]
async fn duty_cached_probe_replay_returns_to_pacing() {
    let (engine, mut h, long, deadline) = cached_duty_gap().await;
    let (cached, probe) = admit_cached_probe(&engine, &mut h, "cached").await;
    tokio::time::advance(Duration::from_millis(25)).await;
    reply_cached_replay(&mut h, probe, 1); // preparation discovered lost device state
    settle_duty_actor().await;
    assert!(
        engine.backend_healthy(),
        "lower replay snapshots remain valid"
    );
    assert_duty_idle(&mut h);
    tokio::time::advance(Duration::from_millis(75)).await;
    settle_duty_actor().await;
    assert_eq!(Instant::now(), deadline);
    let turn = h.rx.try_recv().expect("original prefill turn retained");
    assert_eq!(turn.command.request_id(), "long");
    h.respond(turn);
    settle_duty_actor().await;
    let replay = h.rx.try_recv().unwrap();
    assert!(
        matches!(&replay.command, CursorCommand::Advance { request_id, max_input_tokens: 2 }
        if request_id == "cached")
    );
    tokio::time::advance(Duration::from_millis(20)).await;
    reply_cached_replay(&mut h, replay, 0); // even a decreasing position is never a second probe
    settle_duty_actor().await;
    assert_duty_idle(&mut h);
    tokio::time::advance(Duration::from_millis(19)).await;
    settle_duty_actor().await;
    assert_duty_idle(&mut h);
    tokio::time::advance(Duration::from_millis(1)).await;
    settle_duty_actor().await;
    let turn = h.rx.try_recv().unwrap();
    assert_eq!(turn.command.request_id(), "long");
    h.respond(turn);
    settle_duty_actor().await;
    let replay = h.rx.try_recv().unwrap();
    assert!(
        matches!(&replay.command, CursorCommand::Advance { request_id, max_input_tokens: 2 }
        if request_id == "cached")
    );
    h.respond(replay);
    finish_duty_fixture(engine, vec![long, cached], &mut h).await;
}

#[tokio::test(start_paused = true)]
async fn duty_cached_probe_does_not_starve_prefill() {
    let (engine, mut h, long, deadline) = cached_duty_gap().await;
    // Replenish the cached owner before each earlier continuation disappears
    // from admission. Their physical time must not recharge the global gate.
    let mut cached = engine
        .submit(job("cached-0", Some("cached"), None, 3, 1))
        .unwrap();
    h.step().await;
    settle_duty_actor().await;
    for index in 0..4 {
        let probe =
            h.rx.try_recv()
                .expect("replenished cached arrival proceeds");
        assert!(matches!(
            probe.command,
            CursorCommand::Advance {
                max_input_tokens: 1,
                ..
            }
        ));
        let next_id = format!("cached-{}", index + 1);
        let next = engine
            .submit(job(&next_id, Some("cached"), None, 3, 1))
            .unwrap();
        timed_duty_reply(&mut h, probe, 25).await;
        assert!(matches!(
            drain(cached).await.last(),
            Some(JobEvent::Finished { .. })
        ));
        cached = next;
        let begin = h.rx.try_recv().expect("next cached owner admitted");
        assert!(matches!(&begin.command, CursorCommand::Begin(r) if r.request_id == next_id));
        h.respond(begin);
        settle_duty_actor().await;
    }
    assert_eq!(Instant::now(), deadline);
    let turn =
        h.rx.try_recv()
            .expect("long work gets its finite normal round-robin turn");
    assert_eq!(turn.command.request_id(), "long");
    assert!(matches!(
        turn.command,
        CursorCommand::Advance {
            max_input_tokens: 2,
            ..
        }
    ));
    h.respond(turn);
    finish_duty_fixture(engine, vec![long, cached], &mut h).await;
}

#[tokio::test(start_paused = true)]
async fn duty_cached_probe_excludes_fork_cold_and_long_suffix() {
    for kind in ["fork", "cold", "long-suffix"] {
        let (engine, mut h, long, deadline) = cached_duty_gap().await;
        let mut long = Some(long);
        // Free a third target for the child's fork while retaining the main
        // cache. The other cases use the idle cached target directly.
        let mut request = job("excluded", Some("cached"), None, 4, 1);
        match kind {
            "fork" => {
                // The long request holds slot1, so cancel it to free a fork
                // target. Cancellation must preserve the outstanding gate.
                drop(long.take());
                settle_duty_actor().await;
                let cancel = h.rx.try_recv().unwrap();
                assert!(matches!(cancel.command, CursorCommand::Cancel { .. }));
                h.respond(cancel);
                settle_duty_actor().await;
                request.agent = Some("child".into());
                request.prompt.truncate(3);
            }
            "cold" => request.prompt.fill(7),
            _ => {}
        }
        let excluded = engine.submit(request).unwrap();
        let begin = h.next().await;
        assert!(
            matches!(&begin.command, CursorCommand::Begin(r) if match kind {
                "fork" => r.fork_from.is_some() && r.keep == 2 && r.append.len() == 1,
                "cold" => r.keep == 0,
                _ => r.keep == 2 && r.append.len() == 2,
            }),
            "{kind}: {:?}",
            begin.command
        );
        h.respond(begin);
        settle_duty_actor().await;
        assert_duty_idle(&mut h);
        tokio::time::advance(deadline - Instant::now()).await;
        settle_duty_actor().await;
        if kind != "fork" {
            let turn = h.rx.try_recv().unwrap();
            assert_eq!(turn.command.request_id(), "long");
            h.respond(turn);
            settle_duty_actor().await;
        }
        let turn =
            h.rx.try_recv()
                .expect("excluded request takes paced prefill turn");
        assert!(
            matches!(&turn.command, CursorCommand::Advance { request_id, max_input_tokens: 2 }
            if request_id == "excluded")
        );
        h.respond(turn);
        // Drop the remaining receivers; cancellation stays eligible at any gate.
        finish_duty_fixture(engine, long.into_iter().chain([excluded]).collect(), &mut h).await;
    }
}

#[tokio::test(start_paused = true)]
async fn duty_cached_probe_validates_actual_budget() {
    let (engine, mut h, long, _) = cached_duty_gap().await;
    let (cached, probe) = admit_cached_probe(&engine, &mut h, "cached").await;
    let slot = h.live["cached"].request.slot;
    probe
        .reply
        .send(Ok(CursorBatch {
            request_id: "cached".into(),
            slot,
            observations: vec![
                CursorObservation::Prefilled {
                    reused: 2,
                    position: 3,
                },
                CursorObservation::Token(2),
            ],
            boundary: CursorBoundary::Yield {
                joint_authority: None,
                position: 4,
                digest: digest(&[3, 3, 3, 2]),
            },
        }))
        .unwrap();
    settle_duty_actor().await;
    // The snapshot beyond the scalar input budget desynchronizes that request only:
    // it is cancelled and fails, its slot cache is dropped, the other request completes.
    assert!(engine.backend_healthy());
    // "long" still prefills its 100 tokens at quantum 2 under the duty gate.
    for _ in 0..300 {
        if !engine.busy() {
            break;
        }
        h.step().await;
        settle_duty_actor().await;
    }
    assert!(!engine.busy());
    assert!(matches!(
        drain(cached).await.last(),
        Some(JobEvent::Failed(m)) if m.contains("desynchronized")
    ));
    assert!(matches!(
        drain(long).await.last(),
        Some(JobEvent::Finished { .. })
    ));
    assert!(engine.backend_healthy());
    assert!(!engine.slots()[slot].valid);

    // For an unprepared keep+1 request, prompt length itself also caps the
    // first response. Exercise the explicit issued-budget input independently
    // on prepared replay, where validating against quantum2 would accept3.
    let (engine, mut h) = fixture(1, 1, duty_config(50));
    let notify = Arc::new(Notify::new());
    let (_tx, rx) = mpsc::channel(1);
    let mut actor = Actor {
        active_limit: 1,
        backend: h.backend.clone(),
        engine: EngineConfig::default(),
        config: duty_config(50),
        rx,
        notify: notify.clone(),
        snapshot: Arc::new(Mutex::new(Snapshot {
            status: engine.resident_status().unwrap(),
            slots: vec![],
            stats: EngineStats::default(),
            failure: None,
        })),
        slots: vec![Mirror::new(32768)],
        pending: VecDeque::new(),
        active: HashMap::new(),
        groups: VecDeque::new(),
        prefill_groups: VecDeque::new(),
        waiting_groups: VecDeque::new(),
        live_forks: true,
        begins_since_dispatch: 0,
        next_prefill_at: None,
        prefill_budgeter: None,
        joint_status: JointStatus::default(),
        stats: EngineStats::default(),
        tick: 0,
        unique: 0,
        closed: false,
    };
    let permit = Arc::new(
        Arc::new(tokio::sync::Semaphore::new(1))
            .acquire_owned()
            .await
            .unwrap(),
    );
    let (output, _receiver) = resident_mailbox::channel(permit.clone(), notify);
    actor.receive(Submission {
        job: job("bounded", None, None, 5, 1),
        submitted: Instant::now(),
        output,
        _permit: permit,
        _charge: PromptCharge {
            bytes: 0,
            total: Arc::new(AtomicUsize::new(0)),
        },
    });
    let begin = actor.next_command().unwrap();
    actor
        .apply("bounded", h.batch(&begin), false, None)
        .unwrap();
    let scalar = CursorCommand::Advance {
        request_id: "bounded".into(),
        max_input_tokens: 1,
    };
    actor
        .apply("bounded", h.batch(&scalar), false, Some(1))
        .unwrap();
    assert_eq!(actor.active["bounded"].authoritative.0, 1);
    assert_eq!(
        actor.apply(
            "bounded",
            CursorBatch {
                request_id: "bounded".into(),
                slot: 0,
                observations: vec![],
                boundary: CursorBoundary::Yield {
                    joint_authority: None,
                    position: 3,
                    digest: digest(&[3; 3])
                },
            },
            false,
            Some(1)
        ),
        Err("advance exceeds permitted input budget".into())
    );
}

#[tokio::test(start_paused = true)]
async fn duty_cached_probe_retains_pinned_cancel_semantics() {
    for reason in ["drop", "timeout"] {
        let mut config = duty_config(50);
        config.queue_timeout = Duration::from_millis(400);
        config.request_timeout = Duration::from_millis(400);
        let (engine, mut h, long, _) = cached_duty_gap_config(config).await;
        let (cached, probe) = admit_cached_probe(&engine, &mut h, "cached").await;
        let waiting = engine
            .submit(job("waiting", Some("cached"), None, 3, 1))
            .unwrap();
        let mut output = Some(cached);
        match reason {
            "drop" => {
                drop(output.take());
            }
            "timeout" => {
                tokio::time::advance(Duration::from_millis(400)).await;
            }
            _ => unreachable!(),
        }
        if reason != "timeout" {
            tokio::time::advance(Duration::from_millis(150)).await;
        }
        settle_duty_actor().await;
        assert_duty_idle(&mut h); // gate expired; exchange is still pinned
        assert!(engine.backend_healthy());
        // A yielded scalar snapshot is applied before any queued cancellation.
        reply_cached_replay(&mut h, probe, 1);
        settle_duty_actor().await;
        let first = h.rx.try_recv().unwrap();
        if first.command.request_id() == "long" {
            h.respond(first);
            settle_duty_actor().await;
        } else {
            assert_eq!(first.command.request_id(), "cached");
            assert!(matches!(first.command, CursorCommand::Cancel { .. }));
            h.respond(first);
            finish_duty_fixture(
                engine,
                output.into_iter().chain([long, waiting]).collect(),
                &mut h,
            )
            .await;
            continue;
        }
        let cancel = h.rx.try_recv().unwrap();
        assert_eq!(cancel.command.request_id(), "cached");
        assert!(matches!(cancel.command, CursorCommand::Cancel { .. }));
        h.respond(cancel);
        finish_duty_fixture(
            engine,
            output.into_iter().chain([long, waiting]).collect(),
            &mut h,
        )
        .await;
    }
    let (engine, mut h, long, _) = cached_duty_gap().await;
    let (cached, probe) = admit_cached_probe(&engine, &mut h, "cached").await;
    let waiting = engine
        .submit(job("waiting", Some("cached"), None, 3, 1))
        .unwrap();
    drop(engine); // closing admission while the physical probe is pinned
    tokio::time::advance(Duration::from_millis(150)).await;
    settle_duty_actor().await;
    assert_duty_idle(&mut h);
    assert!(h.backend.is_healthy());
    reply_cached_replay(&mut h, probe, 1);
    settle_duty_actor().await;
    for expected in ["long", "cached"] {
        let cancel =
            h.rx.try_recv()
                .expect("shutdown cancellation follows the pinned reply");
        assert!(
            matches!(&cancel.command, CursorCommand::Cancel { request_id }
            if request_id == expected)
        );
        h.respond(cancel);
        settle_duty_actor().await;
    }
    assert_eq!(
        drain(cached).await.last(),
        Some(&JobEvent::Failed("engine closed".into()))
    );
    drop((long, waiting));
    settle_duty_actor().await;
    assert!(h.live.is_empty());
}

#[tokio::test(start_paused = true)]
async fn duty_cached_first_step_then_decode_uses_quantum() {
    let (engine, mut h, long, _) = cached_duty_gap().await;
    let cached = engine
        .submit(job("cached", Some("cached"), None, 3, 2))
        .unwrap();
    h.step().await;
    settle_duty_actor().await;
    let probe = h.rx.try_recv().unwrap();
    assert!(matches!(
        probe.command,
        CursorCommand::Advance {
            max_input_tokens: 1,
            ..
        }
    ));
    timed_duty_reply(&mut h, probe, 25).await;
    let decode =
        h.rx.try_recv()
            .expect("successful warm probe enters normal scalar decode");
    assert!(
        matches!(&decode.command, CursorCommand::Advance { request_id, max_input_tokens: 2 }
        if request_id == "cached")
    );
    h.respond(decode);
    let tokens: Vec<_> = drain(cached)
        .await
        .into_iter()
        .filter_map(|event| {
            if let JobEvent::Token(token) = event {
                Some(token)
            } else {
                None
            }
        })
        .collect();
    assert_eq!(tokens, [2, 2]);
    assert_duty_idle(&mut h);
    finish_duty_fixture(engine, vec![long], &mut h).await;
}

#[tokio::test(start_paused = true)]
async fn duty_cached_first_step_at_duty100_keeps_original_budget() {
    let (engine, mut h) = fixture(1, 1, duty_config(100));
    let seed = engine
        .submit(job("seed", Some("cached"), None, 2, 1))
        .unwrap();
    h.step().await;
    h.step().await;
    drain(seed).await;
    let cached = engine
        .submit(job("cached", Some("cached"), None, 3, 1))
        .unwrap();
    h.step().await;
    let op = h.next().await;
    assert!(matches!(
        op.command,
        CursorCommand::Advance {
            max_input_tokens: 2,
            ..
        }
    ));
    timed_duty_reply(&mut h, op, 100).await;
    assert!(matches!(
        drain(cached).await.last(),
        Some(JobEvent::Finished { .. })
    ));
    assert!(!engine.busy());
}

#[tokio::test(start_paused = true)]
async fn duty_default_has_no_gap() {
    let (engine, mut h) = fixture(2, 2, ResidentConfig::default());
    assert_eq!(engine.resident_status().unwrap().prefill_duty_percent, 100);
    let _a = engine.submit(job("a", None, None, 1000, 2)).unwrap();
    let _b = engine.submit(job("b", None, None, 1000, 2)).unwrap();
    h.step().await;
    h.step().await;
    let op = h.next().await;
    timed_duty_reply(&mut h, op, 100).await;
    let next = h.rx.try_recv().unwrap();
    assert!(matches!(next.command, CursorCommand::Advance { .. }));
    h.respond(next);
    finish_duty_fixture(engine, vec![_a, _b], &mut h).await;
}

#[tokio::test(start_paused = true)]
async fn duty_two_long_requests_share_global_gap() {
    let (engine, mut h) = fixture(2, 2, duty_config(50));
    assert_eq!(engine.resident_status().unwrap().prefill_duty_percent, 50);
    assert_eq!(
        serde_json::to_value(engine.resident_status().unwrap()).unwrap()["prefill_duty_percent"],
        50
    );
    let _a = engine.submit(job("a", None, None, 10, 2)).unwrap();
    let _b = engine.submit(job("b", None, None, 10, 2)).unwrap();
    h.step().await;
    h.step().await;
    let op = h.next().await;
    assert_eq!(op.command.request_id(), "a");
    timed_duty_reply(&mut h, op, 100).await;
    assert_duty_idle(&mut h);
    tokio::time::advance(Duration::from_millis(99)).await;
    settle_duty_actor().await;
    assert_duty_idle(&mut h);
    tokio::time::advance(Duration::from_millis(1)).await;
    let op = h.next().await;
    assert_eq!(op.command.request_id(), "b");
    timed_duty_reply(&mut h, op, 100).await;
    assert_duty_idle(&mut h);
    tokio::time::advance(Duration::from_millis(100)).await;
    let op = h.next().await;
    assert_eq!(op.command.request_id(), "a");
    h.respond(op);
    finish_duty_fixture(engine, vec![_a, _b], &mut h).await;
}

#[tokio::test(start_paused = true)]
async fn duty_final_prefill_gates_new_arrival_and_expires_in_idle() {
    for idle_ms in [0, 100] {
        let (engine, mut h) = fixture(1, 2, duty_config(50));
        let a = engine.submit(job("a", None, None, 2, 1)).unwrap();
        h.step().await;
        let op = h.next().await;
        timed_duty_reply(&mut h, op, 100).await;
        assert!(matches!(
            drain(a).await.last(),
            Some(JobEvent::Finished { .. })
        ));
        tokio::time::advance(Duration::from_millis(idle_ms)).await;
        let _b = engine.submit(job("b", None, None, 10, 1)).unwrap();
        let begin = h.next().await;
        assert!(matches!(begin.command, CursorCommand::Begin(_)));
        h.respond(begin);
        settle_duty_actor().await;
        if idle_ms == 0 {
            assert_duty_idle(&mut h);
            tokio::time::advance(Duration::from_millis(100)).await;
        }
        let op = h.next().await;
        assert!(matches!(op.command, CursorCommand::Advance { .. }));
        h.respond(op);
        finish_duty_fixture(engine, vec![_b], &mut h).await;
    }
}

#[tokio::test(start_paused = true)]
async fn duty_decode_skips_prefill_in_same_and_other_groups_fairly() {
    let (engine, mut h) = fixture(4, 4, duty_config(50));
    let mut outputs = vec![];
    for (id, group, agent, length) in [
        ("long", "g", None, 100),
        ("child", "g", Some("child"), 1),
        ("other", "other", None, 1),
        ("peer", "other", Some("peer"), 1),
    ] {
        outputs.push(
            engine
                .submit(job(id, Some(group), agent, length, 100))
                .unwrap(),
        );
    }
    for _ in 0..4 {
        h.step().await;
    }
    // Reach a state with all short requests already prefilled and long still
    // active. Zero-duration physical exchanges impose zero pacing delay.
    for _ in 0..8 {
        h.step().await;
    }
    let mut op = h.next().await;
    while op.command.request_id() != "long" {
        h.respond(op);
        op = h.next().await;
    }
    timed_duty_reply(&mut h, op, 100).await;
    let mut turns = vec![];
    for _ in 0..12 {
        let op = h.next().await;
        assert!(matches!(op.command, CursorCommand::Advance { .. }));
        turns.push(op.command.request_id().to_string());
        h.respond(op);
    }
    assert!(turns.iter().all(|id| id != "long"), "{turns:?}");
    for window in turns.windows(4) {
        for id in ["child", "other", "peer"] {
            assert!(window.iter().any(|turn| turn == id), "{turns:?}");
        }
    }
    // A decode held across the prefill deadline remains the single pinned
    // exchange; the actor must yield even after that pacing timer expires.
    let held = h.next().await;
    tokio::time::advance(Duration::from_millis(100)).await;
    settle_duty_actor().await;
    assert_duty_idle(&mut h);
    assert!(engine.backend_healthy());
    h.respond(held);
    for _ in 0..4 {
        let op = h.next().await;
        if op.command.request_id() == "long" {
            h.respond(op);
            finish_duty_fixture(engine, outputs, &mut h).await;
            return;
        }
        h.respond(op);
    }
    panic!("eligible long request lost round-robin progress");
}

#[tokio::test(start_paused = true)]
async fn duty_wait_allows_drop_timeout_and_shutdown_cancel() {
    for reason in ["drop", "timeout", "shutdown"] {
        let mut config = duty_config(1);
        config.queue_timeout = Duration::from_secs(1);
        config.request_timeout = Duration::from_secs(1);
        let (engine, mut h) = fixture(1, 2, config);
        let response = engine.submit(job("a", None, None, 10, 2)).unwrap();
        h.step().await;
        let op = h.next().await;
        timed_duty_reply(&mut h, op, 100).await; // 9.9 second wait
        assert_duty_idle(&mut h);
        let mut response = Some(response);
        let mut engine = Some(engine);
        match reason {
            "drop" => drop(response.take()),
            "timeout" => tokio::time::advance(Duration::from_millis(900)).await,
            "shutdown" => drop(engine.take()),
            _ => unreachable!(),
        }
        let action_at = Instant::now();
        settle_duty_actor().await;
        let cancel =
            h.rx.try_recv()
                .expect("cancellation must run before pacing expires");
        assert!(
            matches!(cancel.command, CursorCommand::Cancel { .. }),
            "{reason}"
        );
        assert_eq!(Instant::now(), action_at);
        h.respond(cancel);
        if let Some(response) = response {
            let expected = if reason == "timeout" {
                "request deadline exceeded"
            } else {
                "engine closed"
            };
            assert_eq!(
                drain(response).await.last(),
                Some(&JobEvent::Failed(expected.into()))
            );
        }
        if let Some(engine) = engine {
            assert!(engine.backend_healthy());
        }
    }
}

#[test]
fn duty_replay_classification_and_checked_timing() {
    assert!(is_prefill_work(false, 10, 10, 0));
    assert!(!is_prefill_work(true, 10, 10, 1)); // pending scalar output
    assert!(!is_prefill_work(true, 12, 10, 3));
    assert!(is_prefill_work(true, 11, 10, 3)); // replay after state loss
    let now = Instant::now();
    assert_eq!(
        prefill_ready_at(now, Duration::from_millis(100), 50).unwrap(),
        Some(now + Duration::from_millis(100))
    );
    assert_eq!(prefill_ready_at(now, Duration::MAX, 100).unwrap(), None);
    assert!(prefill_ready_at(now, Duration::MAX, 1).is_err());
    assert!(prefill_ready_at(now, Duration::MAX, 50).is_err());
    for percent in [0, 101, usize::MAX] {
        assert!(prefill_ready_at(now, Duration::from_secs(1), percent).is_err());
    }
}

#[tokio::test(start_paused = true)]
async fn duty_wait_expires_queued_request_in_wall_time() {
    let mut config = duty_config(1);
    config.queue_timeout = Duration::from_secs(1);
    config.request_timeout = Duration::from_secs(3);
    let (engine, mut h) = fixture(1, 2, config);
    let active = engine.submit(job("active", None, None, 10, 2)).unwrap();
    h.step().await;
    let op = h.next().await;
    timed_duty_reply(&mut h, op, 100).await;
    let queued = engine.submit(job("queued", None, None, 10, 2)).unwrap();
    settle_duty_actor().await;
    assert_duty_idle(&mut h);
    tokio::time::advance(Duration::from_secs(1)).await;
    settle_duty_actor().await;
    assert_eq!(
        drain(queued).await.last(),
        Some(&JobEvent::Failed("queue deadline exceeded".into()))
    );
    assert_eq!(engine.resident_status().unwrap().queued, 0);
    assert_duty_idle(&mut h);
    finish_duty_fixture(engine, vec![active], &mut h).await;
}

#[tokio::test(start_paused = true)]
async fn duty_replay_advance_is_charged_but_pending_scalar_is_not() {
    let (engine, mut h) = fixture(1, 2, duty_config(50));
    let response = engine.submit(job("a", None, None, 3, 10)).unwrap();
    h.step().await;
    h.step().await; // first 2 prompt tokens, no elapsed exchange time
    let final_prefill = h.next().await;
    timed_duty_reply(&mut h, final_prefill, 100).await;
    // Already-prefilled scalar remains eligible during the 100ms wait.
    let scalar = h.rx.try_recv().expect("scalar decode eligible during gap");
    scalar
        .reply
        .send(Ok(CursorBatch {
            request_id: "a".into(),
            slot: 0,
            observations: vec![],
            boundary: CursorBoundary::Yield {
                joint_authority: None,
                position: 1,
                digest: digest(&[3]),
            },
        }))
        .unwrap(); // authoritative state loss: emitted prefix must replay
    settle_duty_actor().await;
    assert_duty_idle(&mut h);
    tokio::time::advance(Duration::from_millis(100)).await;
    let replay = h.next().await;
    assert!(matches!(replay.command, CursorCommand::Advance { .. }));
    tokio::time::advance(Duration::from_millis(50)).await;
    replay
        .reply
        .send(Ok(CursorBatch {
            request_id: "a".into(),
            slot: 0,
            observations: vec![],
            boundary: CursorBoundary::Yield {
                joint_authority: None,
                position: 3,
                digest: digest(&[3; 3]),
            },
        }))
        .unwrap();
    settle_duty_actor().await;
    // One pending output token is scalar work. Lose state again to expose the
    // replay exchange's new 50ms charge without emitting public tokens twice.
    let scalar =
        h.rx.try_recv()
            .expect("scalar work remains eligible after replay");
    scalar
        .reply
        .send(Ok(CursorBatch {
            request_id: "a".into(),
            slot: 0,
            observations: vec![],
            boundary: CursorBoundary::Yield {
                joint_authority: None,
                position: 1,
                digest: digest(&[3]),
            },
        }))
        .unwrap();
    settle_duty_actor().await;
    assert_duty_idle(&mut h);
    tokio::time::advance(Duration::from_millis(49)).await;
    settle_duty_actor().await;
    assert_duty_idle(&mut h);
    tokio::time::advance(Duration::from_millis(1)).await;
    let replay = h.next().await;
    replay
        .reply
        .send(Ok(CursorBatch {
            request_id: "a".into(),
            slot: 0,
            observations: vec![],
            boundary: CursorBoundary::Yield {
                joint_authority: None,
                position: 3,
                digest: digest(&[3; 3]),
            },
        }))
        .unwrap();
    assert!(engine.backend_healthy());
    finish_duty_fixture(engine, vec![response], &mut h).await;
}

async fn duty_prefill_openings_with_decoder(same_group: bool) {
    let (engine, mut h) = fixture(4, 3, duty_config(50));
    let p1 = engine
        .submit(job("p1", Some("g1"), Some("p1"), 100, 2))
        .unwrap();
    let second_group = if same_group { "g1" } else { "g2" };
    let p2 = engine
        .submit(job("p2", Some(second_group), Some("p2"), 100, 2))
        .unwrap();
    let decoder = engine
        .submit(job("decoder", Some(second_group), Some("decoder"), 1, 100))
        .unwrap();
    for _ in 0..3 {
        h.step().await;
    } // admission
    // Establish [P1,P2,D] in one group or G1(P1),G2(P2,D). Each prompt exchange
    // takes zero time here, so setup does not introduce a pacing interval.
    for _ in 0..if same_group { 3 } else { 4 } {
        h.step().await;
    }
    let first = h.next().await;
    assert_eq!(first.command.request_id(), "p1");
    timed_duty_reply(&mut h, first, 100).await;
    let mut prefill_turns = vec!["p1".to_string()];
    for expected in ["p2", "p1", "p2", "p1", "p2", "p1"] {
        let held_decoder = h.rx.try_recv().expect("decode proceeds during pacing gap");
        assert_eq!(held_decoder.command.request_id(), "decoder");
        // Hold native decode over the next opening. No submission, drop or
        // other lifecycle event changes either prefill's queue position.
        tokio::time::advance(Duration::from_millis(100)).await;
        assert_duty_idle(&mut h);
        h.respond(held_decoder);
        settle_duty_actor().await;
        let mut chosen = None;
        for _ in 0..4 {
            let op =
                h.rx.try_recv()
                    .expect("eligible work must progress without clock advance");
            if op.command.request_id() != "decoder" {
                chosen = Some(op);
                break;
            }
            h.respond(op);
            settle_duty_actor().await;
        }
        let prefill = chosen.expect("prefill turn must be bounded despite ongoing decode");
        prefill_turns.push(prefill.command.request_id().to_string());
        assert_eq!(prefill.command.request_id(), expected, "{prefill_turns:?}");
        timed_duty_reply(&mut h, prefill, 100).await;
    }
    finish_duty_fixture(engine, vec![p1, p2, decoder], &mut h).await;
}

#[tokio::test(start_paused = true)]
async fn duty_same_group_two_prefills_keep_turns_across_decode() {
    duty_prefill_openings_with_decoder(true).await;
}

#[tokio::test(start_paused = true)]
async fn duty_cross_group_two_prefills_keep_turns_across_decode() {
    duty_prefill_openings_with_decoder(false).await;
}

#[tokio::test(start_paused = true)]
async fn duty_expiry_between_dispatch_and_idle_wait_retries_without_notify() {
    let config = duty_config(50);
    let (engine, mut h) = fixture(1, 1, config.clone());
    // Step the actor's synchronous dispatch/idle decisions explicitly so time
    // can cross the boundary inside one logical turn, before timer registration.
    let notify = Arc::new(Notify::new());
    let (_tx, rx) = mpsc::channel(1);
    let mut actor = Actor {
        active_limit: 1,
        backend: h.backend.clone(),
        engine: EngineConfig::default(),
        config,
        rx,
        notify: notify.clone(),
        snapshot: Arc::new(Mutex::new(Snapshot {
            status: engine.resident_status().unwrap(),
            slots: vec![],
            stats: EngineStats::default(),
            failure: None,
        })),
        slots: vec![Mirror::new(32768)],
        pending: VecDeque::new(),
        active: HashMap::new(),
        groups: VecDeque::new(),
        prefill_groups: VecDeque::new(),
        waiting_groups: VecDeque::new(),
        live_forks: true,
        begins_since_dispatch: 0,
        next_prefill_at: None,
        prefill_budgeter: None,
        joint_status: JointStatus::default(),
        stats: EngineStats::default(),
        tick: 0,
        unique: 0,
        closed: false,
    };
    let permit = Arc::new(
        Arc::new(tokio::sync::Semaphore::new(1))
            .acquire_owned()
            .await
            .unwrap(),
    );
    let (output, _receiver) = resident_mailbox::channel(permit.clone(), notify);
    actor.receive(Submission {
        job: job("p", None, None, 100, 2),
        submitted: Instant::now(),
        output,
        _permit: permit,
        _charge: PromptCharge {
            bytes: 0,
            total: Arc::new(AtomicUsize::new(0)),
        },
    });
    let begin = actor.next_command().unwrap();
    actor.apply("p", h.batch(&begin), false, None).unwrap();
    let request_deadline = actor.deadline();
    actor.next_prefill_at = Some(Instant::now() + Duration::from_millis(1));
    assert!(actor.next_command().is_none()); // gate closed at dispatch
    tokio::time::advance(Duration::from_millis(1)).await; // expires before idle wait
    assert!(
        actor.idle_deadline().is_none(),
        "expired pacing must cause a dispatch retry"
    );
    assert_eq!(
        actor.next_prefill_at, None,
        "consume expiry to avoid persistent idle spin"
    );
    assert!(Instant::now() < request_deadline);
    let command = actor
        .next_command()
        .expect("prefill resumes without an external wakeup");
    assert!(matches!(command, CursorCommand::Advance { .. }));
    // Once consumed, a genuinely empty actor uses its ordinary deadline.
    actor.release("p");
    assert!(actor.prefill_groups.is_empty());
    assert!(actor.idle_deadline().is_some());
}

// Real transport failure must reach an idle actor without a submission,
// response drop, cancellation or the 198-second pacing deadline waking it.
async fn paced_stdio_failure(shutdown: bool) {
    use crate::cursor_backend::{CursorStdioBackend, CursorTransportConfig};
    let dir = std::env::temp_dir().join(format!(
        "mirage-paced-failure-{}-{shutdown}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let trace = dir.join("commands");
    let backend = Arc::new(
        CursorStdioBackend::spawn(
            std::path::Path::new("python3"),
            &[
                "-u".into(),
                format!(
                    "{}/tests/fixtures/paced_cursor_child.py",
                    env!("CARGO_MANIFEST_DIR")
                ),
                trace.display().to_string(),
            ],
            CursorTransportConfig {
                ready_timeout: Duration::from_secs(2),
                operation_timeout: Duration::from_secs(5),
                shutdown_timeout: Duration::from_secs(1),
            },
        )
        .await
        .unwrap(),
    );
    let engine = Engine::new_resident(
        backend.clone(),
        EngineConfig {
            max_queue: 1,
            min_reuse_tokens: 1,
            min_fork_gain: 1,
        },
        duty_config(1),
    )
    .unwrap();
    let active = engine
        .submit(job("active", Some("owner"), None, 10, 2))
        .unwrap();
    // Shares nothing with "active": no live fork (KV6) admits it beside its
    // owner's request, so it stays queued behind the one writer.
    let mut queued = job("queued", Some("owner"), None, 10, 2);
    queued.prompt.fill(4);
    let queued = engine.submit(queued).unwrap();
    tokio::time::timeout(Duration::from_secs(4), async {
        while std::fs::read_to_string(&trace).unwrap_or_default() != "begin\nadvance\nyield\n" {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("validated nonterminal fixture boundary");
    tokio::time::sleep(Duration::from_millis(50)).await;
    assert!(engine.backend_healthy());
    let status = engine.resident_status().unwrap();
    assert_eq!((status.active, status.queued), (1, 1));
    assert!(status.retained_prompt_bytes > 0);
    let failure_at = std::time::Instant::now();
    if shutdown {
        backend.shutdown().await.unwrap();
    } else {
        let pid = std::fs::read_to_string(trace.with_extension("pid")).unwrap();
        assert!(
            tokio::process::Command::new("kill")
                .args(["-KILL", pid.trim()])
                .status()
                .await
                .unwrap()
                .success()
        );
        tokio::time::timeout(Duration::from_secs(1), async {
            while backend.is_healthy() {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("transport observes child death");
    }
    tokio::time::timeout(Duration::from_millis(750), async {
        while engine.busy() {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("known transport failure must wake paced-idle actor");
    assert!(failure_at.elapsed() < Duration::from_secs(2));
    let status = engine.resident_status().unwrap();
    assert_eq!(
        (
            status.active,
            status.queued,
            status.cancelling,
            status.retained_prompt_bytes
        ),
        (0, 0, 0, 0)
    );
    assert!(
        engine
            .slots()
            .iter()
            .all(|s| !s.valid && s.tokens == 0 && s.affinity.is_none())
    );
    assert_eq!(engine.stats().failed, 2);
    // Responses stayed unread/alive through retirement. Drain each exactly once.
    for output in [active, queued] {
        let events = tokio::time::timeout(Duration::from_millis(100), drain(output))
            .await
            .unwrap();
        let terminals: Vec<_> = events
            .iter()
            .filter(|e| matches!(e, JobEvent::Failed(_) | JobEvent::Finished { .. }))
            .collect();
        assert_eq!(terminals.len(), 1);
        assert!(matches!(terminals[0], JobEvent::Failed(_)));
    }
    assert_eq!(
        std::fs::read_to_string(&trace).unwrap(),
        "begin\nadvance\nyield\n",
        "no discovery/cancel operation after failure"
    );
    backend.shutdown().await.unwrap();
    std::fs::remove_dir_all(dir).unwrap();
}

#[tokio::test]
async fn duty_child_death_wakes_paced_idle_actor() {
    paced_stdio_failure(false).await;
}

#[tokio::test]
async fn duty_backend_shutdown_wakes_paced_idle_actor() {
    paced_stdio_failure(true).await;
}

#[tokio::test(start_paused = true)]
async fn duty_sticky_failure_retires_actor_before_response_reservations() {
    let (_engine, mut h) = fixture(
        4,
        1,
        ResidentConfig {
            max_active: Some(1),
            ..duty_config(1)
        },
    );
    let handle = Handle::new(
        h.backend.clone(),
        EngineConfig::default(),
        ResidentConfig {
            max_active: Some(1),
            ..duty_config(1)
        },
    )
    .unwrap();
    let permits = Arc::new(tokio::sync::Semaphore::new(2));
    let mut outputs = vec![];
    for id in ["active", "queued"] {
        let permit = Arc::new(permits.clone().try_acquire_owned().unwrap());
        outputs.push(JobEvents::Resident(
            handle
                .submit(job(id, Some(id), None, 10, 2), permit)
                .unwrap(),
        ));
    }
    h.step().await;
    let op = h.next().await;
    timed_duty_reply(&mut h, op, 100).await;
    assert_duty_idle(&mut h);
    assert_eq!(
        (
            handle.snapshot().status.active,
            handle.snapshot().status.queued
        ),
        (1, 1)
    );
    let failure_at = Instant::now();
    h.backend.fail("observed child failure".into());
    settle_duty_actor().await;
    assert_eq!(Instant::now(), failure_at, "no advance to pacing/deadline");
    let snap = handle.snapshot();
    assert_eq!(
        (
            snap.status.active,
            snap.status.queued,
            snap.status.retained_prompt_bytes
        ),
        (0, 0, 0),
        "sticky failure must wake the actor"
    );
    assert!(
        snap.slots
            .iter()
            .all(|s| !s.valid && s.tokens == 0 && s.affinity.is_none())
    );
    assert_eq!(snap.failure.as_deref(), Some("observed child failure"));
    assert_duty_idle(&mut h);
    assert_eq!(
        permits.available_permits(),
        0,
        "unread responses retain reservations after actor retirement"
    );
    for (index, output) in outputs.into_iter().enumerate() {
        let events = drain(output).await;
        assert_eq!(
            events
                .iter()
                .filter(|e| matches!(e, JobEvent::Failed(_)))
                .count(),
            1
        );
        assert_eq!(
            events.last(),
            Some(&JobEvent::Failed("observed child failure".into()))
        );
        assert_eq!(permits.available_permits(), index + 1);
    }
}

#[tokio::test(start_paused = true)]
async fn duty_failure_before_actor_subscription_is_sticky() {
    let (_engine, mut h) = fixture(1, 1, duty_config(1));
    h.backend.fail("already failed".into());
    let handle = Handle::new(h.backend.clone(), EngineConfig::default(), duty_config(1)).unwrap();
    let permits = Arc::new(tokio::sync::Semaphore::new(1));
    let output = handle
        .submit(
            job("queued", None, None, 10, 2),
            Arc::new(permits.clone().try_acquire_owned().unwrap()),
        )
        .unwrap();
    let before = Instant::now();
    settle_duty_actor().await;
    assert_eq!(Instant::now(), before);
    assert_duty_idle(&mut h); // fail without a command to discover known failure
    assert_eq!(handle.snapshot().failure.as_deref(), Some("already failed"));
    assert_eq!(
        drain(JobEvents::Resident(output)).await,
        vec![JobEvent::Failed("already failed".into())]
    );
    assert_eq!(permits.available_permits(), 1);
}
