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
struct Controlled {
    capabilities: CursorCapabilities,
    operations: mpsc::Sender<Operation>,
    failure: Mutex<Option<String>>,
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
    fn capabilities(&self) -> &CursorCapabilities {
        &self.capabilities
    }
    fn operation_timeout(&self) -> Duration {
        Duration::from_secs(2)
    }
    fn fail(&self, message: String) {
        *self.failure.lock().unwrap() = Some(message);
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
    request: BackendRequest,
    prompt: Vec<u32>,
    generated: usize,
    prepared: bool,
}
struct Harness {
    backend: Arc<Controlled>,
    rx: mpsc::Receiver<Operation>,
    histories: Vec<Vec<u32>>,
    live: HashMap<String, Native>,
}
impl Harness {
    async fn next(&mut self) -> Operation {
        self.rx.recv().await.unwrap()
    }
    fn batch(&mut self, command: &CursorCommand) -> CursorBatch {
        let id = command.request_id().to_string();
        let (slot, observations, boundary) = match command {
            CursorCommand::Begin(r) => {
                let source = r.fork_from.unwrap_or(r.slot);
                assert_eq!(digest(&self.histories[source][..r.keep]), r.keep_digest);
                let mut prompt = self.histories[source][..r.keep].to_vec();
                prompt.extend_from_slice(&r.append);
                self.live.insert(
                    id.clone(),
                    Native {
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
            } => {
                let n = self.live.get_mut(&id).unwrap();
                let slot = n.request.slot;
                let mut observations = vec![];
                if !n.prepared {
                    self.histories[slot] = n.prompt[..n.request.keep].to_vec();
                    n.prepared = true;
                }
                if self.histories[slot].len() < n.prompt.len() {
                    let pos = (self.histories[slot].len() + max_input_tokens).min(n.prompt.len());
                    self.histories[slot] = n.prompt[..pos].to_vec();
                    observations.push(CursorObservation::Progress { position: pos });
                    if pos == n.prompt.len() {
                        observations.push(CursorObservation::Prefilled {
                            reused: n.request.keep,
                            position: pos,
                        });
                    }
                } else if n.generated > 0 {
                    self.histories[slot].push(2);
                }
                if self.histories[slot].len() >= n.prompt.len() {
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
                    CursorBoundary::Yield {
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
    let capabilities = parse_ready(&serde_json::to_vec(&serde_json::json!({
        "schema_version":3,"event":"backend_ready","capabilities":{
            "model":"controlled","vocab_size":10000,"slots":vec![serde_json::json!({"max_positions":32768});slots],
            "rollback":"exact","prefill_chunk":1,"sampling":true,"rollback_points":true,"fork":true,
            "cursor_protocol":1,"max_active":slots,"max_advance_tokens":32768,
            "command_bytes":16777216,"event_bytes":65536,"event_count":8
        }
    })).unwrap()).unwrap();
    let (tx, rx) = mpsc::channel(1);
    let backend = Arc::new(Controlled {
        capabilities,
        operations: tx,
        failure: Mutex::new(None),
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
            backend,
            rx,
            histories: vec![vec![]; slots],
            live: HashMap::new(),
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
    let (engine, mut h) = fixture(2, 4, ResidentConfig::default());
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
    let mut slow = engine.submit(job("slow", None, None, 1, 1000)).unwrap();
    h.step().await;
    for _ in 0..255 {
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
        1,
        0,
        ResidentConfig {
            max_prompt_bytes: 16,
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
    assert!(
        events
            .iter()
            .all(|e| !matches!(e, JobEvent::Finished { .. }))
    );
    assert!(!engine.backend_healthy());
    assert!(!engine.slots()[0].valid);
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
    let (engine, mut h) = fixture(2, 4, ResidentConfig::default());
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
    let (engine, mut h) = fixture(1, 2, ResidentConfig::default());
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
        queue_timeout: Duration::from_secs(1),
        request_timeout: Duration::from_secs(4),
        cancel_timeout: Duration::from_secs(3),
        ..ResidentConfig::default()
    };
    // Queue expiry leaves the independent active operation intact.
    let (engine, mut h) = fixture(1, 2, config.clone());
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
    let (engine, mut h) = fixture(1, 1, config.clone());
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
    let (engine, mut h) = fixture(1, 1, config);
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
    let response = engine.submit(job("last", None, None, 1, 255)).unwrap();
    h.step().await;
    for _ in 0..255 {
        h.step().await;
    }
    while engine.busy() {
        tokio::task::yield_now().await;
    }
    let events = drain(response).await;
    assert_eq!(events.len(), 257, "256 data plus reserved terminal");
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
    assert!(
        matches!(&begin.command,CursorCommand::Begin(r) if r.request_id=="child" && r.slot==1 && r.keep==0 && r.fork_from.is_none())
    );
    h.respond(begin);
    drop(child);
}

#[tokio::test]
async fn resident_dropped_receiver_keeps_admission_until_native_ack() {
    let (engine, mut h) = fixture(1, 0, ResidentConfig::default());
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

// With S=2 slots, at most S begins between active turns and at most S*S
// group/request turns gives (S+1)*S*S = 12 total operations. Replenish B
// before acknowledging every begin, so the competing stream never stops.
async fn replenishing_control_stream(refuse_begin: bool, cancel_a: bool) {
    const OPERATION_BOUND: usize = 12;
    let (engine, mut h) = fixture(2, 1, ResidentConfig::default());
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
