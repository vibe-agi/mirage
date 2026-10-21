//! CPU fixtures only: the C++ arithmetic child and a controlled text backend.
#![allow(dead_code)]
use mirage_model_server::{
    cursor_backend::{CursorBackend, CursorStdioBackend, CursorTransportConfig},
    cursor_protocol::{
        CursorBatch, CursorBoundary, CursorCapabilities, CursorCommand, CursorCompletion,
        CursorObservation, parse_ready,
    },
    engine::{
        BackendInfo, BackendRequest, BackendRun, Engine, EngineConfig, Job, JobEvent, JobEvents,
        RequestClass, Sampling, SessionBackend, StopReason, digest,
    },
    resident_scheduler::ResidentConfig,
};
use serde_json::json;
use std::{
    collections::HashMap,
    future::Future,
    path::Path,
    pin::Pin,
    sync::{Arc, Mutex},
    time::Duration,
};

pub async fn cpp() -> Arc<CursorStdioBackend> {
    cpp_with_args(&[]).await
}
pub async fn cpp_with_slots(count: usize) -> Arc<CursorStdioBackend> {
    assert!((1..=8).contains(&count));
    cpp_with_args(&["--slots".to_string(), count.to_string()]).await
}
pub async fn cpp_with_args(args: &[String]) -> Arc<CursorStdioBackend> {
    let path = std::env::var("MIRAGE_CURSOR_CPU_BACKEND").expect("set MIRAGE_CURSOR_CPU_BACKEND to the built actual C++ CPU harness; this gate must run explicitly");
    Arc::new(
        CursorStdioBackend::spawn(
            Path::new(&path),
            args,
            CursorTransportConfig {
                ready_timeout: Duration::from_secs(10),
                operation_timeout: Duration::from_secs(5),
                shutdown_timeout: Duration::from_secs(2),
            },
        )
        .await
        .expect("actual C++ child handshake"),
    )
}
pub async fn cpp_with_target_schema(schema: u32) -> Arc<CursorStdioBackend> {
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let mut p: serde_json::Value = serde_json::from_str(include_str!("../../../../experiments/deepseek_v41/serve/tests/fixtures/target-schema1.json")).unwrap();
    p["schema_version"] = schema.into();
    if schema == 2 { p["release_build_id"] = "f".repeat(64).into(); }
    let path = std::env::temp_dir().join(format!("mirage-cpu-target-{}-{}.json", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed)));
    std::fs::write(&path, p.to_string()).unwrap();
    let child = cpp_with_args(&["--target-fixture".into(), path.to_str().unwrap().into()]).await;
    std::fs::remove_file(path).unwrap(); child
}
pub fn resident(
    backend: Arc<dyn SessionBackend>,
    queue: usize,
    config: ResidentConfig,
) -> Arc<Engine> {
    Engine::new_resident(
        backend,
        EngineConfig {
            max_queue: queue,
            min_reuse_tokens: 1,
            min_fork_gain: usize::MAX,
        },
        config,
    )
    .unwrap()
}
pub fn job(id: &str, group: &str, length: usize, output: u32) -> Job {
    Job {
        request_id: id.into(),
        prompt: vec![20; length],
        eos_ids: vec![1],
        max_new_tokens: output,
        affinity: Some(group.into()),
        class: RequestClass::Main,
        agent: None,
        sampling: Some(Sampling {
            temperature: 0.7,
            top_p: 0.9,
            top_k: 20,
            seed: 123,
        }),
        rollback_points: vec![],
    }
}
pub async fn drain(mut rx: JobEvents) -> Vec<JobEvent> {
    tokio::time::timeout(Duration::from_secs(15), async move {
        let mut events = vec![];
        while let Some(event) = rx.recv().await {
            events.push(event);
        }
        events
    })
    .await
    .expect("bounded fixture completion")
}
pub fn tokens(events: &[JobEvent]) -> Vec<u32> {
    events
        .iter()
        .filter_map(|e| {
            if let JobEvent::Token(t) = e {
                Some(*t)
            } else {
                None
            }
        })
        .collect()
}

struct Live {
    request: BackendRequest,
    prompt: Vec<u32>,
    output: Vec<u32>,
    generated: usize,
    prepared: bool,
}
struct State {
    histories: Vec<Vec<u32>>,
    live: HashMap<String, Live>,
}
pub struct TextBackend {
    capabilities: CursorCapabilities,
    state: Mutex<State>,
    failure: Mutex<Option<String>>,
    stop: tokio::sync::watch::Sender<bool>,
    replies: Vec<Vec<u32>>,
    delay: Duration,
    pub commands: Mutex<Vec<String>>,
    pub requests: Mutex<Vec<BackendRequest>>,
}
impl TextBackend {
    pub fn new(capacity: usize, replies: Vec<Vec<u32>>, delay: Duration) -> Arc<Self> {
        let capabilities = parse_ready(&serde_json::to_vec(&json!({"schema_version":3,"event":"backend_ready","capabilities":{"model":"scripted-cpu-text-fixture","vocab_size":1024,"slots":[{"max_positions":capacity},{"max_positions":capacity}],"rollback":"exact","prefill_chunk":256,"sampling":true,"rollback_points":true,"fork":false,"cursor_protocol":1,"max_active":2,"max_advance_tokens":32768,"command_bytes":16777216,"event_bytes":65536,"event_count":8}})).unwrap()).unwrap();
        Arc::new(Self {
            capabilities,
            state: Mutex::new(State {
                histories: vec![vec![], vec![]],
                live: HashMap::new(),
            }),
            failure: Mutex::new(None),
            stop: tokio::sync::watch::channel(false).0,
            replies,
            delay,
            commands: Mutex::new(vec![]),
            requests: Mutex::new(vec![]),
        })
    }
    pub fn pipeline(replies: Vec<Vec<u32>>) -> Arc<Self> {
        let mut backend = Self::new(1_048_576, replies, Duration::ZERO);
        let b = Arc::get_mut(&mut backend).unwrap();
        b.capabilities.info.slots = vec![1_048_576; 4];
        b.capabilities.max_active = 4;
        b.capabilities.info.provenance = Some(serde_json::from_str(include_str!("../../../../../tests/fixtures/v41_pipeline_provenance.json")).unwrap());
        b.capabilities.info.model = "deepseek-ai/DeepSeek-V4.1-Flash-1017".into();
        b.capabilities.info.vocab_size = 129280;
        b.state.get_mut().unwrap().histories = vec![vec![]; 4];
        backend
    }
    fn batch(&self, command: CursorCommand) -> CursorBatch {
        let id = command.request_id().to_string();
        self.commands.lock().unwrap().push(format!(
            "{}:{id}",
            match &command {
                CursorCommand::Begin(_) => "begin",
                CursorCommand::Advance { .. } | CursorCommand::Prepare { .. } => "advance",
                CursorCommand::Cancel { .. } => "cancel",
            }
        ));
        let mut state = self.state.lock().unwrap();
        if let CursorCommand::Begin(r) = command {
            let mut prompt = state.histories[r.slot][..r.keep].to_vec();
            assert_eq!(digest(&prompt), r.keep_digest);
            prompt.extend_from_slice(&r.append);
            let mut requests = self.requests.lock().unwrap();
            let output = self.replies[requests.len().min(self.replies.len() - 1)].clone();
            requests.push(r.clone());
            let slot = r.slot;
            assert!(
                state
                    .live
                    .insert(
                        id.clone(),
                        Live {
                            request: r,
                            prompt,
                            output,
                            generated: 0,
                            prepared: false
                        }
                    )
                    .is_none()
            );
            return CursorBatch {
                request_id: id,
                slot,
                observations: vec![],
                boundary: CursorBoundary::Accepted,
            };
        }
        let mut live = state.live.remove(&id).unwrap();
        let slot = live.request.slot;
        let history = &mut state.histories[slot];
        let mut observations = vec![];
        let cancel = matches!(command, CursorCommand::Cancel { .. });
        let mut stop = None;
        if cancel {
            stop = Some(StopReason::Cancelled);
        } else {
            if !live.prepared {
                *history = live.prompt[..live.request.keep].to_vec();
                live.prepared = true;
            }
            if history.len() < live.prompt.len() {
                let CursorCommand::Advance {
                    max_input_tokens, ..
                } = command
                else {
                    unreachable!()
                };
                let pos = (history.len() + max_input_tokens).min(live.prompt.len());
                *history = live.prompt[..pos].to_vec();
                observations.push(CursorObservation::Progress { position: pos });
                if pos == live.prompt.len() {
                    observations.push(CursorObservation::Prefilled {
                        reused: live.request.keep,
                        position: pos,
                    });
                }
            } else if live.generated > 0 {
                history.push(live.output[(live.generated - 1).min(live.output.len() - 1)]);
            }
            if history.len() >= live.prompt.len() {
                let token = live.output[live.generated.min(live.output.len() - 1)];
                if live.request.eos_ids.contains(&token) {
                    stop = Some(StopReason::Eos);
                } else {
                    observations.push(CursorObservation::Token(token));
                    live.generated += 1;
                    if live.generated == live.request.max_new_tokens as usize {
                        stop = Some(StopReason::MaxNewTokens);
                    }
                }
            }
        }
        let position = history.len();
        let boundary = match stop {
            Some(stop) => CursorBoundary::Done(CursorCompletion {
                stop,
                position,
                reused: live.request.keep,
                digest: digest(history),
                sampling: live.request.sampling.unwrap_or(Sampling {
                    temperature: 0.0,
                    top_p: 1.0,
                    top_k: 0,
                    seed: 0,
                }),
                forward_steps: position,
                completion_tokens: live.generated,
            }),
            None => CursorBoundary::Yield {
                joint_authority: None,
                position,
                digest: digest(history),
            },
        };
        if stop.is_none() {
            state.live.insert(id.clone(), live);
        }
        CursorBatch {
            request_id: id,
            slot,
            observations,
            boundary,
        }
    }
}
impl SessionBackend for TextBackend {
    fn info(&self) -> &BackendInfo {
        &self.capabilities.info
    }
    fn cursor_backend(&self) -> Option<&dyn CursorBackend> {
        Some(self)
    }
    fn start(&self, _: BackendRequest) -> Result<BackendRun, String> {
        Err("scripted cursor fixture refuses serial start".into())
    }
    fn is_healthy(&self) -> bool {
        self.failure.lock().unwrap().is_none()
    }
    fn failure(&self) -> Option<String> {
        self.failure.lock().unwrap().clone()
    }
}
impl CursorBackend for TextBackend {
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
            tokio::time::sleep(self.delay).await;
            Ok(self.batch(command))
        })
    }
}

/// Fixed-size command metadata; never retains prompt or output vectors.
#[derive(Clone, Debug, serde::Serialize)]
#[serde(tag = "operation", rename_all = "snake_case")]
pub enum CppCommand {
    Begin {
        keep: usize,
        append_tokens: usize,
        max_new_tokens: u32,
    },
    Advance {
        max_input_tokens: usize,
    },
    Cancel,
}
#[derive(Clone, Debug, serde::Serialize)]
pub struct CppExchange {
    pub sequence: usize,
    pub request_id: String,
    pub slot: usize,
    pub command: CppCommand,
    pub boundary: &'static str,
    pub position: Option<usize>,
    pub digest: Option<u64>,
    pub token_count: usize,
    pub prefilled: bool,
    pub completion_tokens: Option<usize>,
}
#[derive(Clone, Copy, Debug)]
pub enum FirstRequestGate {
    Accepted,
    TokenFreeYield { position: usize },
}
struct CppGate {
    mode: FirstRequestGate,
    first_request: Mutex<Option<String>>,
    entered: tokio::sync::watch::Sender<Option<CppExchange>>,
    released: tokio::sync::watch::Sender<bool>,
}
/// Trace actual C++ exchanges, optionally holding one first-request response.
/// The ordinary constructor leaves every exchange ungated.
pub struct TracedCpp {
    pub child: Arc<CursorStdioBackend>,
    pub trace: Mutex<Vec<(String, bool, bool)>>,
    pub exchanges: Mutex<Vec<CppExchange>>,
    gate: Option<CppGate>,
}
impl TracedCpp {
    pub fn new(child: Arc<CursorStdioBackend>) -> Arc<Self> {
        Self::with_optional_gate(child, None)
    }
    pub fn with_first_request_gate(
        child: Arc<CursorStdioBackend>,
        mode: FirstRequestGate,
    ) -> Arc<Self> {
        Self::with_optional_gate(child, Some(mode))
    }
    fn with_optional_gate(
        child: Arc<CursorStdioBackend>,
        mode: Option<FirstRequestGate>,
    ) -> Arc<Self> {
        Arc::new(Self {
            child,
            trace: Mutex::new(Vec::with_capacity(1024)),
            exchanges: Mutex::new(Vec::with_capacity(1024)),
            gate: mode.map(|mode| CppGate {
                mode,
                first_request: Mutex::new(None),
                entered: tokio::sync::watch::channel(None).0,
                released: tokio::sync::watch::channel(false).0,
            }),
        })
    }
    pub async fn wait_for_gate(&self) -> Result<CppExchange, String> {
        let mut entered = self.gate.as_ref().expect("opt-in gate").entered.subscribe();
        tokio::time::timeout(Duration::from_secs(5), async {
            loop {
                if let Some(record) = entered.borrow().clone() {
                    return Ok(record);
                }
                entered
                    .changed()
                    .await
                    .map_err(|_| "gate closed".to_string())?;
            }
        })
        .await
        .map_err(|_| "first-request gate was not reached within five seconds".to_string())?
    }
    pub fn release_gate(&self) {
        if let Some(gate) = &self.gate {
            gate.released.send_replace(true);
        }
    }
}
impl SessionBackend for TracedCpp {
    fn info(&self) -> &BackendInfo {
        self.child.info()
    }
    fn cursor_backend(&self) -> Option<&dyn CursorBackend> {
        Some(self)
    }
    fn start(&self, request: BackendRequest) -> Result<BackendRun, String> {
        self.child.start(request)
    }
    fn is_healthy(&self) -> bool {
        self.child.is_healthy()
    }
    fn failure(&self) -> Option<String> {
        self.child.failure()
    }
}
impl CursorBackend for TracedCpp {
    fn capabilities(&self) -> &CursorCapabilities {
        self.child.capabilities()
    }
    fn operation_timeout(&self) -> Duration {
        self.child.operation_timeout()
    }
    fn failure_signal(&self) -> tokio::sync::watch::Receiver<bool> {
        self.child.failure_signal()
    }
    fn fail(&self, message: String) {
        self.release_gate();
        self.child.fail(message);
    }
    fn exchange(
        &self,
        command: CursorCommand,
    ) -> Pin<Box<dyn Future<Output = Result<CursorBatch, String>> + Send + '_>> {
        Box::pin(async move {
            let metadata = match &command {
                CursorCommand::Begin(request) => {
                    if let Some(gate) = &self.gate {
                        gate.first_request
                            .lock()
                            .unwrap()
                            .get_or_insert_with(|| request.request_id.clone());
                    }
                    CppCommand::Begin {
                        keep: request.keep,
                        append_tokens: request.append.len(),
                        max_new_tokens: request.max_new_tokens,
                    }
                }
                CursorCommand::Advance {
                    max_input_tokens, ..
                }
                | CursorCommand::Prepare {
                    max_input_tokens, ..
                } => CppCommand::Advance {
                    max_input_tokens: *max_input_tokens,
                },
                CursorCommand::Cancel { .. } => CppCommand::Cancel,
            };
            let batch = self.child.exchange(command).await?;
            let token_count = batch
                .observations
                .iter()
                .filter(|o| matches!(o, CursorObservation::Token(_)))
                .count();
            let (boundary, position, completion_tokens) = match &batch.boundary {
                CursorBoundary::Accepted => ("accepted", None, None),
                CursorBoundary::Yield { position, .. } => ("yield", Some(*position), None),
                CursorBoundary::Done(done) => {
                    ("done", Some(done.position), Some(done.completion_tokens))
                }
                CursorBoundary::Rejected { snapshot, .. } => {
                    ("rejected", snapshot.map(|(position, _)| position), None)
                }
            };
            let record = {
                let mut trace = self.trace.lock().unwrap();
                let mut exchanges = self.exchanges.lock().unwrap();
                assert!(trace.len() < 1024, "bounded test trace");
                assert_eq!(trace.len(), exchanges.len());
                let record = CppExchange {
                    sequence: trace.len() + 1,
                    request_id: batch.request_id.clone(),
                    slot: batch.slot,
                    command: metadata,
                    boundary,
                    position,
                    digest: match &batch.boundary {
                        CursorBoundary::Yield { digest, .. } => Some(*digest),
                        CursorBoundary::Done(done) => Some(done.digest),
                        _ => None,
                    },
                    token_count,
                    prefilled: batch
                        .observations
                        .iter()
                        .any(|o| matches!(o, CursorObservation::Prefilled { .. })),
                    completion_tokens,
                };
                trace.push((
                    batch.request_id.clone(),
                    token_count > 0,
                    boundary == "done",
                ));
                exchanges.push(record.clone());
                record
            };
            if let Some(gate) = &self.gate {
                let first = gate.first_request.lock().unwrap().as_ref() == Some(&batch.request_id);
                let matches = match gate.mode {
                    FirstRequestGate::Accepted => boundary == "accepted",
                    FirstRequestGate::TokenFreeYield { position: target } => {
                        boundary == "yield" && position == Some(target) && token_count == 0
                    }
                };
                if first && matches && gate.entered.borrow().is_none() {
                    let mut released = gate.released.subscribe();
                    let mut failure = self.child.failure_signal();
                    gate.entered.send_replace(Some(record));
                    tokio::time::timeout(Duration::from_secs(5), async {
                        loop {
                            if *failure.borrow() {
                                return Err(self.child.failure().unwrap_or_else(|| "child failed while gated".into()));
                            }
                            if *released.borrow() {
                                return Ok(());
                            }
                            tokio::select! {
                                changed = released.changed() => changed.map_err(|_| "gate release closed".to_string())?,
                                changed = failure.changed() => changed.map_err(|_| "child failure signal closed".to_string())?,
                            }
                        }
                    }).await.map_err(|_| "first-request gate was not released within five seconds".to_string())??;
                }
            }
            Ok(batch)
        })
    }
}
