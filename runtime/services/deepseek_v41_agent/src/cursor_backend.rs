//! Bounded schema3 stdio transport. One operation, one staged batch, no scheduler.
use crate::cursor_protocol::{
    self, BatchParser, CursorBatch, CursorBoundary, CursorCapabilities, CursorCommand, EVENT_BYTES,
};
use crate::engine::{BackendInfo, BackendRequest, BackendRun, SessionBackend};
use std::collections::HashMap;
use std::future::Future;
use std::path::Path;
use std::pin::Pin;
use std::process::Stdio;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWriteExt};
use tokio::process::{Child, ChildStdin, Command};
use tokio::sync::{mpsc, oneshot, watch};

use crate::joint_cursor_protocol::{JointCursorBatch, JointCursorCommand};

pub trait CursorBackend: Send + Sync {
    fn exchange_joint(
        &self,
        _command: JointCursorCommand,
    ) -> Pin<Box<dyn Future<Output = Result<JointCursorBatch, String>> + Send + '_>> {
        Box::pin(async { Err("joint cursor unsupported".into()) })
    }
    fn capabilities(&self) -> &CursorCapabilities;
    fn operation_timeout(&self) -> Duration;
    /// Sticky lane closure: true after failure/shutdown, including for late
    /// subscribers. SessionBackend::failure supplies the terminal reason.
    fn failure_signal(&self) -> watch::Receiver<bool>;
    fn exchange(
        &self,
        command: CursorCommand,
    ) -> Pin<Box<dyn Future<Output = Result<CursorBatch, String>> + Send + '_>>;
    fn fail(&self, message: String);
}
#[derive(Clone, Copy, Debug)]
pub struct CursorTransportConfig {
    pub ready_timeout: Duration,
    pub operation_timeout: Duration,
    pub shutdown_timeout: Duration,
}
impl Default for CursorTransportConfig {
    fn default() -> Self {
        Self {
            ready_timeout: Duration::from_secs(300),
            operation_timeout: Duration::from_secs(120),
            shutdown_timeout: Duration::from_secs(5),
        }
    }
}
impl CursorTransportConfig {
    pub fn validate(&self) -> Result<(), String> {
        if self.ready_timeout.is_zero()
            || self.operation_timeout.is_zero()
            || self.shutdown_timeout.is_zero()
        {
            Err("cursor timeouts must be positive".into())
        } else {
            Ok(())
        }
    }
}
/// Reads at most one fixed-size frame; never appends an oversized fragment.
pub(crate) struct FrameReader<R> {
    reader: R,
    bytes: Box<[u8]>,
    used: usize,
    read: usize,
    end: usize,
    chunk: [u8; 4096],
}
impl<R: AsyncRead + Unpin> FrameReader<R> {
    pub(crate) fn new(reader: R, limit: usize) -> Self {
        Self {
            reader,
            bytes: vec![0; limit].into_boxed_slice(),
            used: 0,
            read: 0,
            end: 0,
            chunk: [0; 4096],
        }
    }
    #[cfg(test)]
    fn buffer_len(&self) -> usize {
        self.used
    }
    async fn next(&mut self) -> Result<Option<&[u8]>, String> {
        loop {
            if self.read == self.end {
                self.end = self
                    .reader
                    .read(&mut self.chunk)
                    .await
                    .map_err(|e| format!("cursor stdout: {e}"))?;
                self.read = 0;
                if self.end == 0 {
                    return if self.used == 0 {
                        Ok(None)
                    } else {
                        Err("partial cursor frame at EOF".into())
                    };
                }
            }
            while self.read < self.end {
                let b = self.chunk[self.read];
                self.read += 1;
                if b == b'\n' {
                    let len = self.used;
                    self.used = 0;
                    return Ok(Some(&self.bytes[..len]));
                }
                if self.used == self.bytes.len() {
                    return Err("cursor event exceeds wire bound".into());
                }
                self.bytes[self.used] = b;
                self.used += 1;
            }
        }
    }
}
struct Shared {
    busy: AtomicBool,
    failure: Mutex<Option<String>>,
    stop: watch::Sender<bool>,
}
impl Shared {
    fn fail(&self, message: String) {
        let mut failure = self.failure.lock().expect("cursor failure");
        if failure.is_none() {
            *failure = Some(message);
        }
        self.stop.send_replace(true);
    }
    fn failure(&self) -> Option<String> {
        self.failure.lock().expect("cursor failure").clone()
    }
}
struct ExchangeGuard<'a> {
    shared: &'a Shared,
    finished: bool,
}
impl Drop for ExchangeGuard<'_> {
    fn drop(&mut self) {
        if !self.finished {
            self.shared
                .fail("unfinished cursor exchange dropped".into());
        }
        self.shared.busy.store(false, Ordering::SeqCst);
    }
}
enum ExchangeCommand {
    Scalar(CursorCommand),
    Joint(JointCursorCommand),
}
struct Exchange {
    command: ExchangeCommand,
    reply: oneshot::Sender<Result<JointCursorBatch, String>>,
}
struct Live {
    slot: usize,
    prefilled: bool,
    authority: Option<crate::joint_cursor_protocol::JointCursorAuthority>,
    revision: u64,
}
pub struct CursorStdioBackend {
    capabilities: CursorCapabilities,
    config: CursorTransportConfig,
    shared: Arc<Shared>,
    commands: mpsc::Sender<Exchange>,
    stopped: watch::Receiver<Option<Result<(), String>>>,
}
impl CursorStdioBackend {
    pub async fn spawn(
        program: &Path,
        args: &[String],
        config: CursorTransportConfig,
    ) -> Result<Self, String> {
        config.validate()?;
        let mut child = Command::new(program)
            .args(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .kill_on_drop(true)
            .spawn()
            .map_err(|e| format!("spawn cursor backend: {e}"))?;
        let mut input = child.stdin.take().ok_or("missing cursor stdin")?;
        let mut reader = FrameReader::new(
            child.stdout.take().ok_or("missing cursor stdout")?,
            EVENT_BYTES,
        );
        let handshake = async {
            let ready = tokio::select! {
                status = child.wait() => return Err(format!("cursor backend exited during readiness: {status:?}")),
                frame = reader.next() => frame?.ok_or("cursor backend EOF during readiness")?,
            };
            let caps = cursor_protocol::parse_ready(ready)?;
            let hello = cursor_protocol::serialize_hello(&caps)?;
            tokio::select! {
                status = child.wait() => return Err(format!("cursor backend exited during hello: {status:?}")),
                result = async {
                    input.write_all(&hello).await?;
                    input.write_all(b"\n").await?;
                    input.flush().await
                } => result.map_err(|e| format!("cursor hello write: {e}"))?,
            }
            let ack = tokio::select! {
                status = child.wait() => return Err(format!("cursor backend exited during hello: {status:?}")),
                frame = reader.next() => frame?.ok_or("cursor backend EOF during hello")?,
            };
            cursor_protocol::parse_ack(ack, caps.schema_version)?;
            Ok(caps)
        };
        let capabilities = match tokio::time::timeout(config.ready_timeout, handshake).await {
            Ok(Ok(c)) => c,
            result => {
                let message = match result {
                    Ok(Err(e)) => e,
                    Err(_) => "cursor readiness timeout".into(),
                    _ => unreachable!(),
                };
                drop(input);
                let _ = child.start_kill();
                let _ = tokio::time::timeout(config.shutdown_timeout, child.wait()).await;
                return Err(message);
            }
        };
        let (stop, stop_rx) = watch::channel(false);
        let shared = Arc::new(Shared {
            busy: AtomicBool::new(false),
            failure: Mutex::new(None),
            stop,
        });
        let (commands, rx) = mpsc::channel(1);
        let (stopped, stopped_rx) = watch::channel(None);
        tokio::spawn(run(
            child,
            input,
            reader,
            rx,
            stop_rx,
            Arc::clone(&shared),
            capabilities.clone(),
            config,
            stopped,
        ));
        Ok(Self {
            capabilities,
            config,
            shared,
            commands,
            stopped: stopped_rx,
        })
    }
    pub async fn shutdown(&self) -> Result<(), String> {
        self.shared.fail("cursor backend shutdown".into());
        let mut stopped = self.stopped.clone();
        let wait = async {
            loop {
                if let Some(result) = stopped.borrow().clone() {
                    return result;
                }
                stopped
                    .changed()
                    .await
                    .map_err(|_| "cursor shutdown task ended".to_string())?;
            }
        };
        // The child wait has its own bound; this also bounds task completion.
        tokio::time::timeout(
            self.config
                .shutdown_timeout
                .saturating_add(Duration::from_millis(100)),
            wait,
        )
        .await
        .map_err(|_| "cursor shutdown timeout".to_string())?
    }
}
impl SessionBackend for CursorStdioBackend {
    fn info(&self) -> &BackendInfo {
        &self.capabilities.info
    }
    fn start(&self, _request: BackendRequest) -> Result<BackendRun, String> {
        Err("cursor backend requires explicit cursor operations".into())
    }
    fn cursor_backend(&self) -> Option<&dyn CursorBackend> {
        Some(self)
    }
    fn is_healthy(&self) -> bool {
        self.shared.failure().is_none()
    }
    fn failure(&self) -> Option<String> {
        self.shared.failure()
    }
}
impl CursorBackend for CursorStdioBackend {
    fn capabilities(&self) -> &CursorCapabilities {
        &self.capabilities
    }
    fn operation_timeout(&self) -> Duration {
        self.config.operation_timeout
    }
    fn failure_signal(&self) -> watch::Receiver<bool> {
        self.shared.stop.subscribe()
    }
    fn fail(&self, message: String) {
        self.shared.fail(message);
    }
    fn exchange(
        &self,
        command: CursorCommand,
    ) -> Pin<Box<dyn Future<Output = Result<CursorBatch, String>> + Send + '_>> {
        Box::pin(async move {
            let mut batch = self
                .exchange_internal(ExchangeCommand::Scalar(command))
                .await?;
            if batch.rows.len() != 1 {
                return Err("scalar result extent differs".into());
            }
            Ok(batch.rows.remove(0))
        })
    }
    fn exchange_joint(
        &self,
        command: JointCursorCommand,
    ) -> Pin<Box<dyn Future<Output = Result<JointCursorBatch, String>> + Send + '_>> {
        self.exchange_internal(ExchangeCommand::Joint(command))
    }
}
impl CursorStdioBackend {
    fn exchange_internal(
        &self,
        command: ExchangeCommand,
    ) -> Pin<Box<dyn Future<Output = Result<JointCursorBatch, String>> + Send + '_>> {
        Box::pin(async move {
            if self
                .shared
                .busy
                .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
                .is_err()
            {
                return Err("concurrent cursor exchange refused".into());
            }
            let mut guard = ExchangeGuard {
                shared: &self.shared,
                finished: false,
            };
            if let Some(e) = self.shared.failure() {
                guard.finished = true;
                return Err(e);
            }
            let (reply, rx) = oneshot::channel();
            let result = match self.commands.try_send(Exchange { command, reply }) {
                Ok(()) => rx.await.unwrap_or_else(|_| {
                    Err(self
                        .shared
                        .failure()
                        .unwrap_or_else(|| "cursor transport ended".into()))
                }),
                Err(_) => Err("cursor transport unavailable".into()),
            };
            guard.finished = true;
            result
        })
    }
}

impl Drop for CursorStdioBackend {
    fn drop(&mut self) {
        self.shared.fail("cursor backend dropped".into());
    }
}
async fn scalar_operation<R: AsyncRead + Unpin>(
    input: &mut ChildStdin,
    reader: &mut FrameReader<R>,
    command: CursorCommand,
    sequence: u64,
    caps: &CursorCapabilities,
    live: &mut HashMap<String, Live>,
) -> Result<CursorBatch, String> {
    let preparing = matches!(command, CursorCommand::Prepare { .. });
    let id = command.request_id().to_owned();
    let (slot, prefilled) = match &command {
        CursorCommand::Begin(r) => {
            if live.contains_key(&id) || live.len() >= caps.max_active {
                return Err("duplicate cursor ID or active count exceeded".into());
            }
            (r.slot, false)
        }
        _ => {
            let state = live.get(&id).ok_or("unknown live cursor ID")?;
            (state.slot, state.prefilled)
        }
    };
    let wire = cursor_protocol::serialize_command(&command, sequence, caps)?;
    input
        .write_all(&wire)
        .await
        .map_err(|e| format!("cursor command write: {e}"))?;
    input
        .write_all(b"\n")
        .await
        .map_err(|e| format!("cursor command write: {e}"))?;
    input
        .flush()
        .await
        .map_err(|e| format!("cursor command flush: {e}"))?;
    let mut parser = BatchParser::new(&id, slot, sequence, command.operation(), prefilled, caps);
    loop {
        let frame = reader
            .next()
            .await?
            .ok_or("cursor backend EOF during operation")?;
        if parser.push(frame)? {
            break;
        }
    }
    let prefilled = parser.prefilled();
    let batch = parser.finish()?;
    if preparing {
        batch.validate_preparation()?;
    }
    match batch.boundary {
        CursorBoundary::Accepted => {
            live.insert(
                id,
                Live {
                    slot,
                    prefilled,
                    authority: None,
                    revision: 1,
                },
            );
        }
        CursorBoundary::Yield {
            joint_authority, ..
        } => {
            let state = live.get_mut(&id).ok_or("missing live cursor")?;
            let revision = state
                .revision
                .checked_add(1)
                .ok_or("cursor revision exhausted")?;
            if joint_authority.is_some_and(|a| a.revision != revision) {
                return Err("cursor authority revision differs".into());
            }
            state.prefilled = prefilled;
            state.authority = joint_authority;
            state.revision = revision;
        }
        CursorBoundary::Done(_) | CursorBoundary::Rejected { terminal: true, .. } => {
            live.remove(&id);
        }
        CursorBoundary::Rejected {
            terminal: false, ..
        } => {}
    }
    Ok(batch)
}
async fn operation<R: AsyncRead + Unpin>(
    input: &mut ChildStdin,
    reader: &mut FrameReader<R>,
    command: ExchangeCommand,
    sequence: u64,
    caps: &CursorCapabilities,
    live: &mut HashMap<String, Live>,
) -> Result<JointCursorBatch, String> {
    let ExchangeCommand::Joint(command) = command else {
        let ExchangeCommand::Scalar(command) = command else {
            unreachable!()
        };
        return Ok(JointCursorBatch {
            rows: vec![scalar_operation(input, reader, command, sequence, caps, live).await?],
        });
    };
    let wire = crate::joint_cursor_protocol::serialize_command(&command, sequence, caps)?;
    let mut slots = Vec::new();
    for row in &command.rows {
        let state = live.get(&row.request_id).ok_or("unknown joint cursor")?;
        if state.authority != Some(row.expected) || slots.contains(&state.slot) {
            return Err("joint live authority/slot differs".into());
        }
        slots.push(state.slot);
    }
    input
        .write_all(&wire)
        .await
        .map_err(|e| format!("joint command write: {e}"))?;
    input
        .write_all(b"\n")
        .await
        .map_err(|e| format!("joint command write: {e}"))?;
    input
        .flush()
        .await
        .map_err(|e| format!("joint command flush: {e}"))?;
    let mut batches = Vec::with_capacity(command.rows.len());
    let (mut frames, mut payload) = (0usize, 0usize);
    for row in &command.rows {
        let state = &live[&row.request_id];
        let mut parser = BatchParser::new(
            &row.request_id,
            state.slot,
            sequence,
            cursor_protocol::Operation::Advance,
            state.prefilled,
            caps,
        );
        loop {
            let frame = reader.next().await?.ok_or("EOF during joint row")?;
            frames += 1;
            payload += frame.len();
            if frames >= crate::joint_cursor_protocol::JOINT_EVENT_COUNT
                || payload > crate::joint_cursor_protocol::JOINT_EVENT_BYTES
            {
                return Err("joint aggregate exceeds bound".into());
            }
            if parser.push(frame)? {
                break;
            }
        }
        let batch = parser.finish()?;
        match &batch.boundary {
            CursorBoundary::Yield {
                position,
                joint_authority: Some(next),
                ..
            } if row.expected.position.checked_add(1) == Some(*position)
                && row.expected.revision.checked_add(1) == Some(next.revision)
                && row.expected.generation == next.generation => {}
            CursorBoundary::Done(done)
                if row.expected.position.checked_add(1) == Some(done.position)
                    || (done.stop == crate::engine::StopReason::Cancelled
                        && done.position == row.expected.position) => {}
            _ => return Err("joint boundary authority differs".into()),
        }
        batches.push(batch);
    }
    let complete = reader.next().await?.ok_or("missing joint_complete")?;
    payload += complete.len();
    if frames + 1 > crate::joint_cursor_protocol::JOINT_EVENT_COUNT
        || payload > crate::joint_cursor_protocol::JOINT_EVENT_BYTES
    {
        return Err("joint aggregate exceeds bound".into());
    }
    crate::joint_cursor_protocol::parse_complete(complete, sequence, &command)?;
    // No transport state update or row escape until the final frame passes.
    for batch in &batches {
        match &batch.boundary {
            CursorBoundary::Yield {
                joint_authority, ..
            } => {
                let state = live.get_mut(&batch.request_id).unwrap();
                state.authority = *joint_authority;
                state.revision = joint_authority.unwrap().revision;
                state.prefilled |= batch
                    .observations
                    .iter()
                    .any(|o| matches!(o, cursor_protocol::CursorObservation::Prefilled { .. }));
            }
            CursorBoundary::Done(_) => {
                live.remove(&batch.request_id);
            }
            _ => unreachable!(),
        }
    }
    Ok(JointCursorBatch { rows: batches })
}
#[allow(clippy::too_many_arguments)]
async fn run<R: AsyncRead + Unpin>(
    mut child: Child,
    mut input: ChildStdin,
    mut reader: FrameReader<R>,
    mut rx: mpsc::Receiver<Exchange>,
    mut stop: watch::Receiver<bool>,
    shared: Arc<Shared>,
    caps: CursorCapabilities,
    config: CursorTransportConfig,
    stopped: watch::Sender<Option<Result<(), String>>>,
) {
    let mut live = HashMap::with_capacity(caps.max_active);
    let mut sequence = 1u64;
    loop {
        if *stop.borrow() {
            break;
        }
        let exchange = tokio::select! {
            biased;
            status = child.wait() => {
                shared.fail(format!("cursor backend exited: {status:?}"));
                break;
            }
            _ = stop.changed() => break,
            frame = reader.next() => {
                shared.fail(match frame {
                    Ok(None) => "cursor backend EOF".into(),
                    Ok(Some(_)) => "unsolicited cursor event".into(),
                    Err(e) => e,
                });
                break;
            }
            next = rx.recv() => match next {
                Some(exchange) => exchange,
                None => break,
            },
        };
        let Some(next) = sequence.checked_add(1) else {
            shared.fail("cursor sequence exhausted".into());
            let _ = exchange.reply.send(Err("cursor sequence exhausted".into()));
            break;
        };
        sequence = next;
        let result = tokio::select! {
            biased;
            status = child.wait() => Err(format!("cursor backend exited during operation: {status:?}")),
            _ = stop.changed() => Err(shared.failure().unwrap_or_else(|| "cursor stopped".into())),
            result = tokio::time::timeout(
                config.operation_timeout,
                operation(&mut input, &mut reader, exchange.command, sequence, &caps, &mut live),
            ) => result.unwrap_or_else(|_| Err("cursor operation timeout".into())),
        };
        if let Err(e) = &result {
            shared.fail(e.clone());
        }
        let failed = result.is_err();
        let _ = exchange.reply.send(result);
        if failed {
            break;
        }
    }
    if shared.failure().is_none() {
        shared.fail("cursor transport closed".into());
    }
    drop(input);
    let _ = child.start_kill();
    let result = match tokio::time::timeout(config.shutdown_timeout, child.wait()).await {
        Ok(Ok(_)) => Ok(()),
        Ok(Err(e)) => Err(format!("cursor child reap: {e}")),
        Err(_) => Err("cursor child shutdown timeout".into()),
    };
    stopped.send_replace(Some(result));
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cursor_protocol::{CursorBoundary, CursorCommand};
    use crate::engine::{BackendRequest, DIGEST_SEED, SessionBackend};
    fn config() -> CursorTransportConfig {
        CursorTransportConfig {
            ready_timeout: Duration::from_secs(2),
            operation_timeout: Duration::from_millis(150),
            shutdown_timeout: Duration::from_millis(150),
        }
    }
    async fn spawn(mode: &str) -> Result<CursorStdioBackend, String> {
        spawn_with_config(mode, config()).await
    }
    async fn spawn_with_config(
        mode: &str,
        config: CursorTransportConfig,
    ) -> Result<CursorStdioBackend, String> {
        let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/cursor_child.py");
        CursorStdioBackend::spawn(
            Path::new("python3"),
            &["-u".into(), fixture.display().to_string(), mode.into()],
            config,
        )
        .await
    }
    fn begin(id: &str, slot: usize) -> CursorCommand {
        CursorCommand::Begin(BackendRequest {
            request_id: id.into(),
            slot,
            keep: 0,
            keep_digest: DIGEST_SEED,
            append: vec![1],
            eos_ids: vec![2],
            max_new_tokens: 2,
            sampling: None,
            rollback_points: vec![],
            fork_from: None,
        })
    }
    #[tokio::test]
    async fn capability_echo_and_two_cursors() {
        let backend = spawn("normal").await.unwrap();
        for (id, slot) in [("a", 0), ("b", 1)] {
            assert!(matches!(
                backend.exchange(begin(id, slot)).await.unwrap().boundary,
                CursorBoundary::Accepted
            ));
        }
        for id in ["a", "b"] {
            let batch = backend
                .exchange(CursorCommand::Advance {
                    request_id: id.into(),
                    max_input_tokens: 256,
                })
                .await
                .unwrap();
            assert_eq!(batch.observations.len(), 2);
        }
        for id in ["a", "b"] {
            assert!(matches!(
                backend
                    .exchange(CursorCommand::Cancel {
                        request_id: id.into()
                    })
                    .await
                    .unwrap()
                    .boundary,
                CursorBoundary::Done(_)
            ));
        }
        backend.shutdown().await.unwrap();
        backend.shutdown().await.unwrap();
    }
    #[tokio::test]
    async fn child_liveness_and_shutdown() {
        for mode in [
            "no_ready",
            "partial",
            "exit_held",
            "eof",
            "no_ack",
            "bad_ack",
        ] {
            assert!(spawn(mode).await.is_err(), "{mode}");
        }
        let backend = spawn("stall").await.unwrap();
        assert!(backend.exchange(begin("a", 0)).await.is_err());
        assert!(!backend.is_healthy());
        backend.shutdown().await.unwrap();
        backend.shutdown().await.unwrap();
        for mode in ["exit_operation_held", "partial_operation", "eof_operation"] {
            let exit_config = CursorTransportConfig {
                operation_timeout: Duration::from_secs(5),
                ..config()
            };
            let backend = spawn_with_config(mode, exit_config).await.unwrap();
            let error =
                tokio::time::timeout(Duration::from_secs(10), backend.exchange(begin("a", 0)))
                    .await
                    .expect("child exit/EOF exchange must finish within the outer bound")
                    .unwrap_err();
            if mode == "exit_operation_held" {
                assert!(
                    error.starts_with("cursor backend exited"),
                    "{mode}: {error}"
                );
            } else {
                assert!(
                    error.starts_with("cursor backend exited")
                        || error == "partial cursor frame at EOF"
                        || error == "cursor backend EOF during operation",
                    "{mode}: {error}"
                );
            }
            backend.shutdown().await.unwrap();
        }
    }
    #[tokio::test]
    async fn dropped_exchange_fails_closed() {
        let backend = spawn("stall").await.unwrap();
        assert!(
            tokio::time::timeout(Duration::from_millis(20), backend.exchange(begin("a", 0)))
                .await
                .is_err()
        );
        assert!(!backend.is_healthy());
        assert!(backend.exchange(begin("b", 1)).await.is_err());
        backend.shutdown().await.unwrap();
    }
    #[tokio::test]
    async fn explicit_fail_wakes_operation() {
        let backend = spawn("stall").await.unwrap();
        let (result, ()) = tokio::join!(backend.exchange(begin("a", 0)), async {
            tokio::time::sleep(Duration::from_millis(10)).await;
            backend.fail("controller failed lane".into());
        });
        assert_eq!(result.unwrap_err(), "controller failed lane");
        backend.shutdown().await.unwrap();
    }
    #[tokio::test]
    async fn staged_observations_do_not_escape() {
        let backend = spawn("invalid_boundary").await.unwrap();
        backend.exchange(begin("a", 0)).await.unwrap();
        assert!(
            backend
                .exchange(CursorCommand::Advance {
                    request_id: "a".into(),
                    max_input_tokens: 256
                })
                .await
                .is_err()
        );
        assert!(!backend.is_healthy());
        backend.shutdown().await.unwrap();
    }
    #[tokio::test]
    async fn invalid_batch_is_fatal() {
        for mode in [
            "wrong_id",
            "wrong_slot",
            "wrong_sequence",
            "duplicate",
            "unknown",
            "nine",
            "token_first",
            "duplicate_terminal",
            "oversize",
        ] {
            let backend = spawn(mode).await.unwrap();
            let result = backend.exchange(begin("a", 0)).await;
            if mode == "duplicate_terminal" {
                tokio::time::sleep(Duration::from_millis(30)).await;
                assert!(!backend.is_healthy());
            } else {
                assert!(result.is_err(), "{mode}");
            }
            backend.shutdown().await.unwrap();
        }
    }
    #[tokio::test]
    async fn concurrent_exchange_refused() {
        let backend = spawn("slow").await.unwrap();
        let (first, second) = tokio::join!(backend.exchange(begin("a", 0)), async {
            tokio::time::sleep(Duration::from_millis(10)).await;
            backend.exchange(begin("b", 1)).await
        });
        assert!(first.is_ok());
        assert!(second.unwrap_err().contains("concurrent"));
        assert!(backend.exchange(begin("b", 1)).await.is_ok());
        backend.shutdown().await.unwrap();
    }
    #[tokio::test]
    async fn fragmented_limits_before_growth() {
        let (mut tx, rx) = tokio::io::duplex(8);
        let writer = tokio::spawn(async move {
            use tokio::io::AsyncWriteExt;
            for _ in 0..20 {
                if tx.write_all(b"x").await.is_err() {
                    break;
                }
            }
        });
        let mut reader = FrameReader::new(rx, 16);
        assert!(reader.next().await.is_err());
        assert!(reader.buffer_len() <= 16);
        drop(reader);
        writer.await.unwrap();
    }
    #[tokio::test]
    #[ignore = "requires the controller-built C++ CPU cursor harness"]
    async fn reviewed_cpp_child_two_cursors() {
        let path = std::env::var("MIRAGE_CURSOR_CPU_BACKEND").expect("MIRAGE_CURSOR_CPU_BACKEND");
        let backend =
            CursorStdioBackend::spawn(Path::new(&path), &[], CursorTransportConfig::default())
                .await
                .unwrap();
        assert_eq!(backend.info().slots, vec![1048576, 1048576]);
        let mut refused = match begin("cpp-refused", 0) {
            CursorCommand::Begin(r) => r,
            _ => unreachable!(),
        };
        refused.eos_ids.clear();
        assert!(matches!(
            backend
                .exchange(CursorCommand::Begin(refused))
                .await
                .unwrap()
                .boundary,
            CursorBoundary::Rejected {
                terminal: false,
                snapshot: None,
                ..
            }
        ));
        backend.exchange(begin("cpp-a", 0)).await.unwrap();
        backend.exchange(begin("cpp-b", 1)).await.unwrap();
        for id in ["cpp-a", "cpp-b"] {
            let batch = backend
                .exchange(CursorCommand::Advance {
                    request_id: id.into(),
                    max_input_tokens: 256,
                })
                .await
                .unwrap();
            assert!(
                batch
                    .observations
                    .iter()
                    .any(|o| matches!(o, crate::cursor_protocol::CursorObservation::Token(_)))
            );
            assert!(matches!(batch.boundary, CursorBoundary::Yield { .. }));
        }
        assert!(matches!(
            backend
                .exchange(CursorCommand::Cancel {
                    request_id: "cpp-a".into()
                })
                .await
                .unwrap()
                .boundary,
            CursorBoundary::Done(_)
        ));
        let batch = backend
            .exchange(CursorCommand::Advance {
                request_id: "cpp-b".into(),
                max_input_tokens: 256,
            })
            .await
            .unwrap();
        match batch.boundary {
            CursorBoundary::Done(done) => assert_eq!(done.completion_tokens, 2),
            other => panic!("expected done: {other:?}"),
        }
        // Sequence distinguishes safe reuse of an ID after authoritative retirement.
        assert!(matches!(
            backend.exchange(begin("cpp-a", 0)).await.unwrap().boundary,
            CursorBoundary::Accepted
        ));
        backend
            .exchange(CursorCommand::Cancel {
                request_id: "cpp-a".into(),
            })
            .await
            .unwrap();
        backend.shutdown().await.unwrap();
    }

    #[tokio::test]
    async fn duplicate_live_id_fails_closed() {
        let backend = spawn("normal").await.unwrap();
        backend.exchange(begin("a", 0)).await.unwrap();
        assert!(
            backend
                .exchange(begin("a", 1))
                .await
                .unwrap_err()
                .contains("duplicate")
        );
        assert!(!backend.is_healthy());
        backend.shutdown().await.unwrap();
    }
    #[tokio::test]
    async fn unknown_live_id_fails_closed() {
        let backend = spawn("normal").await.unwrap();
        assert!(
            backend
                .exchange(CursorCommand::Cancel {
                    request_id: "unknown".into()
                })
                .await
                .unwrap_err()
                .contains("unknown")
        );
        assert!(!backend.is_healthy());
        backend.shutdown().await.unwrap();
    }
}
