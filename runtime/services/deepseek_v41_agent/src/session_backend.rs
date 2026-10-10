//! Token backend protocol v2 (sessionful) over a child process's stdio.
//!
//! One JSON object per line. The backend owns persistent model sessions
//! ("slots") and a committed token history per slot. Requests:
//!
//! ```text
//! {"schema_version":2,"op":"generate","request_id":"r1","slot":0,"keep":K,
//!  "keep_digest":"<16 hex>","append":[ids],"eos_ids":[1],"max_new_tokens":N
//!  [,"sampling":{"temperature":T,"top_p":P,"top_k":K,"seed":S}]
//!  [,"rollback_points":[p,...]][,"fork_from":A]}
//! {"schema_version":2,"op":"cancel","request_id":"r1"}
//! ```
//!
//! `keep` tokens of the slot history stay (rollback of the rest by truncation
//! or reset+replay), `append` is prefilled, then decoding runs until EOS,
//! `max_new_tokens` or cancel: greedy, or with the optional generic
//! `sampling` parameters (sent only to a backend whose `backend_ready` has
//! `"sampling": true`; temperature 0 is greedy; the draw for each token is
//! keyed by `seed` and the token's absolute position). With `fork_from`
//! (sent only to a backend whose `backend_ready` has `"fork": true`), `keep`
//! and `keep_digest` name a prefix of slot A's history instead, which replaces
//! the slot's own: the backend starts the slot from A's state at its best
//! checkpoint at or below `keep` and replays A's history above it; A keeps its
//! history. Events:
//!
//! ```text
//! {"schema_version":2,"event":"backend_ready","model":M,"vocab_size":V,
//!  "slots":[{"max_positions":P}],"rollback":"recompute|exact","prefill_chunk":C,
//!  "sampling":true|false,"rollback_points":true|false,"fork":true|false}
//! {"schema_version":2,"event":"prefilled","request_id":"r1","reused":R,"position":P}
//! {"schema_version":2,"event":"progress","request_id":"r1","position":P}
//! {"schema_version":2,"event":"token","request_id":"r1","token_id":T}
//! {"schema_version":2,"event":"done","request_id":"r1","stop_reason":"eos|max_new_tokens|cancelled",
//!  "position":P,"reused":R,"digest":"<16 hex>"[,"sampling":{...echo...}][,"stats":{...}]}
//! {"schema_version":2,"event":"error","request_id":"r1","message":"..."}
//! ```
//!
//! `done.stats` (optional) carries the backend's per-request statistics, e.g.
//! `{"expert_store":{"request":[R0,R1],"total":[T0,T1]}}` (see
//! [`crate::expert_stats`]); the service logs and reports them, nothing else.
//!
//! `done.position` is the committed history length: the prompt plus every
//! generated token that was fed back (all emitted tokens except the last one
//! on `max_new_tokens`/`cancelled` stops; all of them on an EOS stop, whose
//! EOS is sampled but never fed or emitted). `error` leaves the slot empty.
//! Digests are FNV-1a 64 over little-endian u32 token ids (see
//! [`crate::engine::digest`]). Requests are processed strictly in order; a
//! `cancel` line may arrive while a generate runs and takes effect at the next
//! forward-step boundary.
//!
//! If the backend dies (its stdout ends, its stdin breaks or the process
//! exits), the in-flight request fails at once, the backend reports unhealthy
//! with the reason (the exit status once reaped, which is also logged) and
//! every new request is refused with it; nothing waits for a dead backend.

use std::path::Path;
use std::process::Stdio;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, Weak};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader, BufWriter};
use tokio::process::Command;
use tokio::sync::{Notify, mpsc, watch};

use crate::engine::{
    BackendEvent, BackendInfo, BackendRequest, BackendRun, Rollback, Sampling, SessionBackend,
    TargetProvenance,
    StopReason,
};

pub const SCHEMA_VERSION: u32 = 2;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum WireRequest {
    Generate {
        schema_version: u32,
        request_id: String,
        slot: usize,
        keep: usize,
        keep_digest: String,
        append: Vec<u32>,
        eos_ids: Vec<u32>,
        max_new_tokens: u32,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        sampling: Option<Sampling>,
        /// Sent only to backends whose readiness has `"rollback_points": true`.
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        rollback_points: Vec<u64>,
        /// `keep`/`keep_digest` name a prefix of this slot's history, which
        /// replaces `slot`'s own. Sent only to backends whose readiness has
        /// `"fork": true`.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        fork_from: Option<usize>,
    },
    Cancel {
        schema_version: u32,
        request_id: String,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WireSlot {
    pub max_positions: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[serde(tag = "event", rename_all = "snake_case")]
pub enum WireEvent {
    BackendReady {
        schema_version: u32,
        model: String,
        vocab_size: u64,
        slots: Vec<WireSlot>,
        rollback: String,
        prefill_chunk: u64,
        /// Absent in readiness lines of backends without sampling.
        #[serde(default)]
        sampling: bool,
        /// The backend accepts `generate.rollback_points` (M8b; absent in
        /// older readiness lines).
        #[serde(default)]
        rollback_points: bool,
        /// The backend accepts `generate.fork_from` (V11f; absent in older
        /// readiness lines).
        #[serde(default)]
        fork: bool,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        provenance: Option<TargetProvenance>,
    },
    Prefilled {
        schema_version: u32,
        request_id: String,
        reused: u64,
        position: u64,
    },
    Progress {
        schema_version: u32,
        request_id: String,
        position: u64,
    },
    Token {
        schema_version: u32,
        request_id: String,
        token_id: u64,
    },
    Done {
        schema_version: u32,
        request_id: String,
        stop_reason: String,
        position: u64,
        reused: u64,
        digest: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        sampling: Option<Sampling>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        stats: Option<serde_json::Value>,
    },
    Error {
        schema_version: u32,
        request_id: String,
        message: String,
    },
}

pub fn digest_hex(digest: u64) -> String {
    format!("{digest:016x}")
}

pub fn parse_digest(text: &str) -> Option<u64> {
    (text.len() == 16)
        .then(|| u64::from_str_radix(text, 16).ok())
        .flatten()
}

impl WireRequest {
    pub fn generate(request: &BackendRequest) -> Self {
        Self::Generate {
            schema_version: SCHEMA_VERSION,
            request_id: request.request_id.clone(),
            slot: request.slot,
            keep: request.keep,
            keep_digest: digest_hex(request.keep_digest),
            append: request.append.clone(),
            eos_ids: request.eos_ids.clone(),
            max_new_tokens: request.max_new_tokens,
            sampling: request.sampling,
            rollback_points: request.rollback_points.iter().map(|&point| point as u64).collect(),
            fork_from: request.fork_from,
        }
    }

    pub fn into_backend_request(self) -> Option<BackendRequest> {
        match self {
            Self::Generate {
                request_id,
                slot,
                keep,
                keep_digest,
                append,
                eos_ids,
                max_new_tokens,
                sampling,
                rollback_points,
                fork_from,
                ..
            } => Some(BackendRequest {
                request_id,
                slot,
                keep,
                keep_digest: parse_digest(&keep_digest)?,
                append,
                eos_ids,
                max_new_tokens,
                sampling,
                rollback_points: rollback_points.iter().map(|&point| point as usize).collect(),
                fork_from,
            }),
            Self::Cancel { .. } => None,
        }
    }
}

impl WireEvent {
    pub fn ready(info: &BackendInfo) -> Self {
        Self::BackendReady {
            schema_version: SCHEMA_VERSION,
            model: info.model.clone(),
            vocab_size: u64::from(info.vocab_size),
            slots: info
                .slots
                .iter()
                .map(|&max_positions| WireSlot {
                    max_positions: max_positions as u64,
                })
                .collect(),
            rollback: match info.rollback {
                Rollback::Recompute => "recompute".into(),
                Rollback::Exact => "exact".into(),
            },
            prefill_chunk: info.prefill_chunk as u64,
            sampling: info.sampling,
            rollback_points: info.rollback_points,
            fork: info.fork,
            provenance: info.provenance.clone(),
        }
    }

    pub fn from_backend(request_id: &str, event: &BackendEvent) -> Self {
        let request_id = request_id.to_string();
        match event {
            BackendEvent::Prefilled { reused, position } => Self::Prefilled {
                schema_version: SCHEMA_VERSION,
                request_id,
                reused: *reused as u64,
                position: *position as u64,
            },
            BackendEvent::Progress { position } => Self::Progress {
                schema_version: SCHEMA_VERSION,
                request_id,
                position: *position as u64,
            },
            BackendEvent::Token(token) => Self::Token {
                schema_version: SCHEMA_VERSION,
                request_id,
                token_id: u64::from(*token),
            },
            BackendEvent::Done {
                stop,
                position,
                reused,
                digest,
                sampling,
                stats,
            } => Self::Done {
                schema_version: SCHEMA_VERSION,
                request_id,
                stop_reason: match stop {
                    StopReason::Eos => "eos",
                    StopReason::MaxNewTokens => "max_new_tokens",
                    StopReason::Cancelled => "cancelled",
                }
                .into(),
                position: *position as u64,
                reused: *reused as u64,
                digest: digest_hex(*digest),
                sampling: *sampling,
                stats: stats.clone(),
            },
            BackendEvent::Error { message } => Self::Error {
                schema_version: SCHEMA_VERSION,
                request_id,
                message: message.clone(),
            },
        }
    }
}

/// Parse and validate the readiness line.
pub fn parse_ready(line: &str) -> Result<BackendInfo, String> {
    let event: WireEvent = serde_json::from_str(line)
        .map_err(|error| format!("invalid backend readiness: {error}"))?;
    match event {
        WireEvent::BackendReady {
            schema_version: SCHEMA_VERSION,
            model,
            vocab_size,
            slots,
            rollback,
            prefill_chunk,
            sampling,
            rollback_points,
            fork,
            provenance,
        } if !model.is_empty()
            && model.len() <= 256
            && vocab_size > 0
            && vocab_size <= u64::from(u32::MAX)
            && !slots.is_empty()
            && slots.iter().all(|slot| slot.max_positions > 1)
            && prefill_chunk > 0 =>
        {
            Ok(BackendInfo {
                model,
                vocab_size: vocab_size as u32,
                slots: slots
                    .iter()
                    .map(|slot| usize::try_from(slot.max_positions).unwrap_or(usize::MAX))
                    .collect(),
                rollback: match rollback.as_str() {
                    "recompute" => Rollback::Recompute,
                    "exact" => Rollback::Exact,
                    other => return Err(format!("unknown backend rollback mode {other}")),
                },
                prefill_chunk: prefill_chunk as usize,
                sampling,
                rollback_points,
                fork,
                provenance,
            })
        }
        _ => Err("backend readiness differs from protocol v2".into()),
    }
}

/// Convert one event line for the active request; `Err` is a protocol
/// violation that makes the backend unusable.
pub fn parse_event(line: &str, request_id: &str, vocab_size: u32) -> Result<BackendEvent, String> {
    if line.is_empty() || line.len() > 1024 * 1024 {
        return Err("backend event extent differs".into());
    }
    let event: WireEvent =
        serde_json::from_str(line).map_err(|error| format!("invalid backend event: {error}"))?;
    let check = |id: &str, version: u32| {
        if version != SCHEMA_VERSION || id != request_id {
            Err(format!("backend event identity differs ({id} != {request_id})"))
        } else {
            Ok(())
        }
    };
    match event {
        WireEvent::Prefilled {
            schema_version,
            request_id: id,
            reused,
            position,
        } => {
            check(&id, schema_version)?;
            Ok(BackendEvent::Prefilled {
                reused: reused as usize,
                position: position as usize,
            })
        }
        WireEvent::Progress {
            schema_version,
            request_id: id,
            position,
        } => {
            check(&id, schema_version)?;
            Ok(BackendEvent::Progress {
                position: position as usize,
            })
        }
        WireEvent::Token {
            schema_version,
            request_id: id,
            token_id,
        } => {
            check(&id, schema_version)?;
            if token_id >= u64::from(vocab_size) {
                return Err("backend token is outside the vocabulary".into());
            }
            Ok(BackendEvent::Token(token_id as u32))
        }
        WireEvent::Done {
            schema_version,
            request_id: id,
            stop_reason,
            position,
            reused,
            digest,
            sampling,
            stats,
        } => {
            check(&id, schema_version)?;
            let stop = match stop_reason.as_str() {
                "eos" => StopReason::Eos,
                "max_new_tokens" => StopReason::MaxNewTokens,
                "cancelled" => StopReason::Cancelled,
                other => return Err(format!("unknown backend stop reason {other}")),
            };
            Ok(BackendEvent::Done {
                stop,
                position: position as usize,
                reused: reused as usize,
                digest: parse_digest(&digest).ok_or("backend digest differs")?,
                sampling,
                stats,
            })
        }
        WireEvent::Error {
            schema_version,
            request_id: id,
            message,
        } => {
            // A request-level error may precede identity (e.g. parse errors).
            if schema_version != SCHEMA_VERSION || (!id.is_empty() && id != request_id) {
                return Err("backend error identity differs".into());
            }
            Ok(BackendEvent::Error { message })
        }
        WireEvent::BackendReady { .. } => Err("unexpected second backend readiness".into()),
    }
}

struct Route {
    request_id: String,
    events: mpsc::UnboundedSender<BackendEvent>,
}

/// Whether the backend can take requests, and why not. Shared by the output
/// reader, the input writer, the exit watcher and `start`.
struct Liveness {
    healthy: AtomicBool,
    /// Set once the backend is gone; the exit watcher replaces any earlier
    /// reason with the exit status.
    failure: Mutex<Option<String>>,
    /// `shutdown` is closing the backend: its exit is expected.
    closing: AtomicBool,
    route: Mutex<Option<Route>>,
    activity: Mutex<Activity>,
}

/// What the active request has seen so far (stall watchdog).
#[derive(Default)]
struct Activity {
    request_id: Option<String>,
    dispatched: Option<Instant>,
    /// The generate line was written into the backend's stdin.
    written: Option<Instant>,
    last_event: Option<(Instant, &'static str)>,
    warned: Option<Instant>,
}

fn event_kind(event: &BackendEvent) -> &'static str {
    match event {
        BackendEvent::Prefilled { .. } => "prefilled",
        BackendEvent::Progress { .. } => "progress",
        BackendEvent::Token(_) => "token",
        BackendEvent::Done { .. } => "done",
        BackendEvent::Error { .. } => "error",
    }
}

impl Liveness {
    /// The backend is gone: refuse new requests and fail the in-flight one now
    /// (dropping its event sender ends its stream; the engine then reports the
    /// failure). `start` checks health under the route lock, so no request can
    /// slip in after this. An exit status (`exited`) replaces an earlier reason.
    /// Returns whether this call logged the reason.
    fn down(&self, reason: String, exited: bool) -> bool {
        let log = {
            let mut failure = self.failure.lock().expect("backend failure");
            let first = failure.is_none();
            if first || exited {
                *failure = Some(reason.clone());
            }
            self.healthy.store(false, Ordering::SeqCst);
            first && !self.closing.load(Ordering::SeqCst)
        };
        let in_flight = self.route.lock().expect("backend route").take();
        if log {
            match in_flight {
                Some(route) => eprintln!(
                    "[mirage] {reason}: request {} fails; new requests are refused until the service restarts",
                    route.request_id
                ),
                None => eprintln!("[mirage] {reason}: new requests are refused until the service restarts"),
            }
        }
        log
    }

    fn failure(&self) -> Option<String> {
        self.failure.lock().expect("backend failure").clone()
    }

    fn activity(&self) -> std::sync::MutexGuard<'_, Activity> {
        self.activity.lock().expect("backend activity")
    }

    /// One stall check: warn after `warn_after` of silence on the active
    /// request (again every `warn_after`), declare the backend dead after
    /// `fail_after`. Returns false once the backend is down.
    fn check_stall(&self, warn_after: Duration, fail_after: Option<Duration>) -> bool {
        if !self.healthy.load(Ordering::SeqCst) {
            return false;
        }
        let now = Instant::now();
        let (id, silent, state) = {
            let mut activity = self.activity();
            let Some(id) = activity.request_id.clone() else {
                return true;
            };
            let (since, state) = match (activity.last_event, activity.written, activity.dispatched) {
                (Some((at, kind)), _, _) => (at, format!("last event `{kind}`")),
                (None, Some(at), _) => (at, "its request was written, no event yet".to_string()),
                (None, None, Some(at)) => (at, "its request is not written to the backend's input yet".to_string()),
                (None, None, None) => return true,
            };
            let silent = now.saturating_duration_since(since);
            let due = silent >= warn_after
                && activity.warned.is_none_or(|at| now.saturating_duration_since(at) >= warn_after);
            if !due && fail_after.is_none_or(|limit| silent < limit) {
                return true;
            }
            if due {
                activity.warned = Some(now);
            }
            (id, silent, state)
        };
        if let Some(limit) = fail_after.filter(|limit| silent >= *limit) {
            self.down(
                format!(
                    "model backend silent for {:.1} s on request {id} ({state}); limit {} s",
                    silent.as_secs_f64(),
                    limit.as_secs_f64()
                ),
                false,
            );
            return false;
        }
        eprintln!("[mirage] model backend silent for {:.1} s on request {id} ({state})", silent.as_secs_f64());
        true
    }
}

/// A backend child process speaking protocol v2 on stdin/stdout.
///
/// Backend death is detected three ways, whichever comes first: its stdout
/// ends, writing its stdin fails, or the child process exits (a watcher reaps
/// it and logs the exit status; this also covers a surviving grandchild that
/// keeps stdout open). The in-flight request then fails at once, `/healthz`
/// reports the backend down and new requests are refused with the reason.
pub struct StdioSessionBackend {
    info: BackendInfo,
    /// Lines for the backend's stdin, with the request id of generate lines.
    commands: Mutex<Option<mpsc::UnboundedSender<(String, Option<String>)>>>,
    close_input: Arc<Notify>,
    liveness: Arc<Liveness>,
    /// The exit status once the watcher reaped the child (`Ok` = success).
    exit: watch::Receiver<Option<Result<(), String>>>,
    kill: Arc<Notify>,
}

impl StdioSessionBackend {
    pub async fn spawn(program: &Path, args: &[String]) -> Result<Self, String> {
        let mut child = Command::new(program)
            .args(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .kill_on_drop(true)
            .spawn()
            .map_err(|error| format!("cannot start model backend {}: {error}", program.display()))?;
        let stdin = child.stdin.take().ok_or("backend stdin is unavailable")?;
        let stdout = child.stdout.take().ok_or("backend stdout is unavailable")?;
        let mut lines = BufReader::new(stdout).lines();
        let ready = lines
            .next_line()
            .await
            .map_err(|error| format!("cannot read backend readiness: {error}"))?
            .ok_or("backend exited before readiness")?;
        let info = parse_ready(&ready)?;

        let liveness = Arc::new(Liveness {
            healthy: AtomicBool::new(true),
            failure: Mutex::new(None),
            closing: AtomicBool::new(false),
            route: Mutex::new(None),
            activity: Mutex::new(Activity::default()),
        });

        // Exit watcher: owns the child, logs its exit status, fails the backend.
        let (exit_tx, exit_rx) = watch::channel(None);
        let kill = Arc::new(Notify::new());
        {
            let liveness = liveness.clone();
            let kill = kill.clone();
            tokio::spawn(async move {
                let status = tokio::select! {
                    status = child.wait() => status,
                    _ = kill.notified() => {
                        let _ = child.start_kill();
                        child.wait().await
                    }
                };
                let (description, outcome) = match status {
                    Ok(status) if status.success() => (status.to_string(), Ok(())),
                    Ok(status) => (status.to_string(), Err(format!("model backend exited with {status}"))),
                    Err(error) => {
                        let text = format!("cannot reap it: {error}");
                        (text.clone(), Err(format!("model backend: {text}")))
                    }
                };
                // Logged once: by `down` when this is how the death was found,
                // else here (a later exit, or the exit at shutdown).
                if !liveness.down(format!("model backend exited ({description})"), true) {
                    eprintln!("[mirage] model backend exited ({description})");
                }
                let _ = exit_tx.send(Some(outcome));
            });
        }

        let (command_tx, mut command_rx) = mpsc::unbounded_channel::<(String, Option<String>)>();
        let close_input = Arc::new(Notify::new());
        {
            let liveness = liveness.clone();
            let close_input = close_input.clone();
            tokio::spawn(async move {
                let mut writer = BufWriter::new(stdin);
                loop {
                    let command = tokio::select! {
                        biased;
                        _ = close_input.notified() => {
                            // Active cancellation handles own sender clones.
                            // Close the receiver explicitly, then drain already
                            // accepted commands before closing backend stdin.
                            command_rx.close();
                            command_rx.recv().await
                        }
                        command = command_rx.recv() => command,
                    };
                    let Some((line, request)) = command else { break };
                    let written = async {
                        writer.write_all(line.as_bytes()).await?;
                        writer.write_all(b"\n").await?;
                        writer.flush().await
                    };
                    let written = written.await;
                    if let (Ok(()), Some(request)) = (&written, request) {
                        let mut activity = liveness.activity();
                        if activity.request_id.as_deref() == Some(request.as_str()) {
                            activity.written = Some(Instant::now());
                        }
                    }
                    if let Err(error) = written {
                        let _ = liveness.down(format!("cannot write to the model backend: {error}"), false);
                        break;
                    }
                }
                let _ = writer.shutdown().await;
            });
        }

        {
            let liveness = liveness.clone();
            let mut exit = exit_rx.clone();
            let vocab_size = info.vocab_size;
            tokio::spawn(async move {
                let reason = loop {
                    let line = match lines.next_line().await {
                        Ok(Some(line)) => line,
                        Ok(None) => break None,
                        Err(error) => break Some(format!("cannot read the model backend: {error}")),
                    };
                    let mut route = liveness.route.lock().expect("backend route");
                    let Some(active) = route.as_ref() else {
                        break Some(format!("model backend event without an active request: {line}"));
                    };
                    match parse_event(&line, &active.request_id, vocab_size) {
                        Ok(event) => {
                            let terminal =
                                matches!(event, BackendEvent::Done { .. } | BackendEvent::Error { .. });
                            {
                                let mut activity = liveness.activity();
                                if terminal {
                                    *activity = Activity::default();
                                } else {
                                    activity.last_event = Some((Instant::now(), event_kind(&event)));
                                }
                            }
                            let _ = active.events.send(event);
                            if terminal {
                                *route = None;
                            }
                        }
                        Err(error) => break Some(format!("model backend protocol violation: {error}")),
                    }
                };
                let reason = match reason {
                    Some(reason) => reason,
                    None => {
                        // End of output: normally the process is exiting; give the watcher a
                        // moment so the failure carries the exit status.
                        let reaped = tokio::time::timeout(
                            std::time::Duration::from_secs(1),
                            exit.wait_for(|status| status.is_some()),
                        )
                        .await
                        .is_ok_and(|seen| seen.is_ok());
                        if reaped {
                            return;
                        }
                        "model backend closed its output but is still running".to_string()
                    }
                };
                let _ = liveness.down(reason, false);
            });
        }

        Ok(Self {
            info,
            commands: Mutex::new(Some(command_tx)),
            close_input,
            liveness,
            exit: exit_rx,
            kill,
        })
    }

    /// Close stdin so the backend drains and exits, then reap it.
    pub async fn shutdown(&self) -> Result<(), String> {
        self.liveness.closing.store(true, Ordering::SeqCst);
        self.commands.lock().expect("backend commands").take();
        self.close_input.notify_one();
        let mut exit = self.exit.clone();
        // Owned copies only: a watch `Ref` must not live across an await.
        let waited = tokio::time::timeout(
            std::time::Duration::from_secs(120),
            exit.wait_for(|status| status.is_some()),
        )
        .await
        .map(|seen| seen.map(|status| status.clone()));
        match waited {
            Ok(Ok(status)) => status.unwrap_or(Ok(())),
            Ok(Err(_)) => Err("model backend watcher ended without an exit status".into()),
            Err(_) => {
                self.kill.notify_one();
                match tokio::time::timeout(
                    std::time::Duration::from_secs(5),
                    exit.wait_for(|status| status.is_some()),
                ).await {
                    Ok(Ok(status)) => {
                        let detail = match status.as_ref().expect("exit status") {
                            Ok(()) => "backend exited successfully".to_string(),
                            Err(error) => error.clone(),
                        };
                        Err(format!("model backend did not exit within 120 s; kill requested; {detail}"))
                    }
                    Ok(Err(_)) => Err("model backend did not exit within 120 s; kill requested but watcher ended without an exit status".into()),
                    Err(_) => Err("model backend did not exit within 120 s; kill requested but reap exceeded 5 s".into()),
                }
            }
        }
    }

    /// Watch the active request for a backend that stays alive but stops
    /// answering: log a warning after `warn_after` without an event (repeated
    /// every `warn_after`, saying whether the request was written and what came
    /// last), and with `fail_after` declare the backend dead (the in-flight
    /// request fails, new ones are refused) once the silence reaches it.
    pub fn watch_stalls(&self, warn_after: Duration, fail_after: Option<Duration>) {
        let liveness: Weak<Liveness> = Arc::downgrade(&self.liveness);
        let tick = (warn_after / 4).clamp(Duration::from_millis(20), Duration::from_secs(5));
        tokio::spawn(async move {
            loop {
                tokio::time::sleep(tick).await;
                let Some(liveness) = liveness.upgrade() else { break };
                if !liveness.check_stall(warn_after, fail_after) {
                    break;
                }
            }
        });
    }

    /// The exit status once the backend process has ended (`None` while it runs).
    pub fn exit_status(&self) -> Option<Result<(), String>> {
        self.exit.borrow().clone()
    }
}

impl SessionBackend for StdioSessionBackend {
    fn info(&self) -> &BackendInfo {
        &self.info
    }

    fn is_healthy(&self) -> bool {
        self.liveness.healthy.load(Ordering::SeqCst)
    }

    fn failure(&self) -> Option<String> {
        self.liveness.failure()
    }

    fn start(&self, request: BackendRequest) -> Result<BackendRun, String> {
        let unavailable = || {
            self.liveness
                .failure()
                .unwrap_or_else(|| "model backend is unavailable".into())
        };
        if !self.is_healthy() {
            return Err(unavailable());
        }
        let commands = self
            .commands
            .lock()
            .expect("backend commands")
            .clone()
            .ok_or("model backend is shutting down")?;
        let line = serde_json::to_string(&WireRequest::generate(&request))
            .map_err(|error| format!("cannot encode backend request: {error}"))?;
        let (tx, rx) = mpsc::unbounded_channel();
        {
            let mut route = self.liveness.route.lock().expect("backend route");
            // Checked under the route lock: `Liveness::down` clears health
            // before it takes the route, so a request either sees the backend
            // down here or has its route taken (and fails) by `down`.
            if !self.is_healthy() {
                return Err(unavailable());
            }
            if route.is_some() {
                return Err("model backend already has an active request".into());
            }
            *route = Some(Route {
                request_id: request.request_id.clone(),
                events: tx,
            });
            *self.liveness.activity() = Activity {
                request_id: Some(request.request_id.clone()),
                dispatched: Some(Instant::now()),
                ..Activity::default()
            };
        }
        if commands.send((line, Some(request.request_id.clone()))).is_err() {
            self.liveness.route.lock().expect("backend route").take();
            return Err("model backend input is closed".into());
        }
        let cancel_line = serde_json::to_string(&WireRequest::Cancel {
            schema_version: SCHEMA_VERSION,
            request_id: request.request_id,
        })
        .expect("cancel request");
        Ok(BackendRun {
            events: rx,
            cancel: Box::new(move || {
                let _ = commands.send((cancel_line, None));
            }),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::digest;

    #[tokio::test(start_paused = true)]
    async fn shutdown_bounds_reap_after_kill() {
        // A watcher that stays alive but never publishes an exit status.
        let (_exit_tx, exit) = watch::channel(None);
        let backend = StdioSessionBackend {
            info: parse_ready(r#"{"event":"backend_ready","schema_version":2,"model":"test","vocab_size":2,"slots":[{"max_positions":8}],"rollback":"exact","prefill_chunk":1}"#).unwrap(),
            commands: Mutex::new(None),
            close_input: Arc::new(Notify::new()),
            liveness: Arc::new(Liveness {
                healthy: AtomicBool::new(true),
                failure: Mutex::new(None),
                closing: AtomicBool::new(false),
                route: Mutex::new(None),
                activity: Mutex::new(Activity::default()),
            }),
            exit,
            kill: Arc::new(Notify::new()),
        };
        let start = tokio::time::Instant::now();
        let result = tokio::time::timeout(std::time::Duration::from_secs(126), backend.shutdown()).await;
        assert!(matches!(&result, Ok(Err(message)) if message.contains("reap")), "{result:?}");
        assert_eq!(start.elapsed(), std::time::Duration::from_secs(125));
        tokio::time::timeout(std::time::Duration::ZERO, backend.kill.notified()).await.unwrap();
    }

    #[tokio::test]
    async fn shutdown_kills_and_reaps_an_unresponsive_child() {
        let ready = r#"{"event":"backend_ready","schema_version":2,"model":"test","vocab_size":2,"slots":[{"max_positions":8}],"rollback":"exact","prefill_chunk":1}"#;
        let script = format!("printf '%s\\n' '{ready}'; exec sleep 30");
        let backend = StdioSessionBackend::spawn(Path::new("/bin/sh"), &["-c".into(), script]).await.unwrap();
        tokio::time::pause();
        let shutdown = backend.shutdown();
        tokio::pin!(shutdown);
        // Register the graceful wait without letting paused time auto-advance
        // while waiting for the real OS child. Only advance the 120 s grace.
        tokio::select! {
            biased;
            result = &mut shutdown => panic!("unexpected shutdown: {result:?}"),
            _ = std::future::ready(()) => {}
        }
        tokio::time::advance(std::time::Duration::from_secs(120)).await;
        tokio::time::resume();
        let result = tokio::time::timeout(std::time::Duration::from_secs(2), shutdown).await.unwrap();
        assert!(matches!(result, Err(message) if message.contains("120 s") && message.contains("signal: 9")));
        assert!(matches!(backend.exit_status(), Some(Err(message)) if message.contains("signal: 9")));
    }

    #[tokio::test]
    async fn shutdown_closes_input_while_cancel_handle_is_alive() {
        let ready = r#"{"event":"backend_ready","schema_version":2,"model":"test","vocab_size":2,"slots":[{"max_positions":8}],"rollback":"exact","prefill_chunk":1}"#;
        let script = format!("printf '%s\\n' '{ready}'; while read -r line; do :; done");
        let backend = StdioSessionBackend::spawn(Path::new("/bin/sh"), &["-c".into(), script]).await.unwrap();
        let run = backend.start(BackendRequest {
            request_id: "shutdown".into(),
            slot: 0,
            keep: 0,
            keep_digest: digest(&[]),
            append: vec![0],
            eos_ids: vec![1],
            max_new_tokens: 1,
            sampling: None,
            rollback_points: Vec::new(),
            fork_from: None,
        }).unwrap();
        let result = tokio::time::timeout(std::time::Duration::from_secs(2), backend.shutdown()).await;
        if result.is_err() {
            backend.kill.notify_one();
            let mut exit = backend.exit.clone();
            let _ = tokio::time::timeout(std::time::Duration::from_secs(2), exit.wait_for(|status| status.is_some())).await;
        }
        assert!(matches!(result, Ok(Ok(()))), "shutdown retained stdin through cancellation sender: {result:?}");
        assert_eq!(backend.exit_status(), Some(Ok(())));
        // This sender-owning closure remains alive throughout exit and reap.
        (run.cancel)();
    }

    #[test]
    fn wire_round_trip_and_strict_identity() {
        let info = BackendInfo {
            model: "deepseek-ai/DeepSeek-V4-Flash-0731".into(),
            vocab_size: 129_280,
            slots: vec![4096],
            rollback: Rollback::Recompute,
            prefill_chunk: 1,
            sampling: true,
            rollback_points: true,
            fork: true,
            provenance: None,
        };
        let ready = serde_json::to_string(&WireEvent::ready(&info)).unwrap();
        assert!(ready.starts_with(r#"{"event":"backend_ready","schema_version":2"#));
        let parsed = parse_ready(&ready).unwrap();
        assert_eq!(parsed.slots, vec![4096]);
        assert_eq!(parsed.rollback, Rollback::Recompute);
        assert!(parsed.sampling);
        assert!(parsed.rollback_points);
        assert!(parsed.fork);
        // Readiness without the fields (greedy-only backends, pre-M8b) parses as false.
        let old = r#"{"event":"backend_ready","schema_version":2,"model":"m","vocab_size":2,"slots":[{"max_positions":8}],"rollback":"exact","prefill_chunk":1}"#;
        assert!(!parse_ready(old).unwrap().sampling);
        assert!(!parse_ready(old).unwrap().rollback_points);
        assert!(!parse_ready(old).unwrap().fork);

        let request = BackendRequest {
            request_id: "r1".into(),
            slot: 0,
            keep: 2,
            keep_digest: digest(&[0, 5]),
            append: vec![7, 8],
            eos_ids: vec![1],
            max_new_tokens: 16,
            sampling: None,
            rollback_points: Vec::new(),
            fork_from: None,
        };
        let line = serde_json::to_string(&WireRequest::generate(&request)).unwrap();
        assert!(!line.contains("sampling"), "greedy requests keep the 9-field form");
        assert!(!line.contains("rollback_points"), "no points: the field is omitted");
        assert!(!line.contains("fork_from"), "no fork: the field is omitted");
        let forked = BackendRequest {
            slot: 2,
            fork_from: Some(1),
            ..request.clone()
        };
        let forked_line = serde_json::to_string(&WireRequest::generate(&forked)).unwrap();
        assert!(forked_line.ends_with(r#""fork_from":1}"#), "{forked_line}");
        let back: WireRequest = serde_json::from_str(&forked_line).unwrap();
        assert_eq!(back.into_backend_request(), Some(forked));
        let back: WireRequest = serde_json::from_str(&line).unwrap();
        assert_eq!(back.into_backend_request().unwrap(), request);
        let hinted = BackendRequest {
            rollback_points: vec![14_500, 14_812],
            ..request.clone()
        };
        let hinted_line = serde_json::to_string(&WireRequest::generate(&hinted)).unwrap();
        assert!(hinted_line.ends_with(r#""rollback_points":[14500,14812]}"#), "{hinted_line}");
        let back: WireRequest = serde_json::from_str(&hinted_line).unwrap();
        assert_eq!(back.into_backend_request().unwrap(), hinted);
        let sampling = Sampling {
            temperature: 1.0,
            top_p: 0.95,
            top_k: 40,
            seed: u64::MAX,
        };
        let sampled = BackendRequest {
            sampling: Some(sampling),
            ..request.clone()
        };
        let line = serde_json::to_string(&WireRequest::generate(&sampled)).unwrap();
        assert!(line.ends_with(
            r#""sampling":{"temperature":1.0,"top_p":0.95,"top_k":40,"seed":18446744073709551615}}"#
        ));
        let back: WireRequest = serde_json::from_str(&line).unwrap();
        assert_eq!(back.into_backend_request().unwrap(), sampled);
        // The C++ backend echoes f32 values printed as doubles.
        let echo = r#"{"event":"done","schema_version":2,"request_id":"r1","stop_reason":"eos","position":6,"reused":2,"digest":"000000000000002a","sampling":{"temperature":1.0,"top_p":0.949999988079071,"top_k":40,"seed":18446744073709551615}}"#;
        assert_eq!(
            parse_event(echo, "r1", 129_280).unwrap(),
            BackendEvent::Done {
                stop: StopReason::Eos,
                position: 6,
                reused: 2,
                digest: 42,
                sampling: Some(sampling),
                stats: None,
            }
        );

        let done = BackendEvent::Done {
            stop: StopReason::Eos,
            position: 6,
            reused: 2,
            digest: 42,
            sampling: None,
            stats: None,
        };
        let line = serde_json::to_string(&WireEvent::from_backend("r1", &done)).unwrap();
        assert!(!line.contains("stats"));
        assert_eq!(parse_event(&line, "r1", 129_280).unwrap(), done);
        // Optional per-request statistics ride on `done` unchanged.
        let with_stats = BackendEvent::Done {
            stop: StopReason::Eos,
            position: 6,
            reused: 2,
            digest: 42,
            sampling: None,
            stats: Some(serde_json::json!({"expert_store": {"request": [{"decode": {"misses": 3}}, null]}})),
        };
        let line = serde_json::to_string(&WireEvent::from_backend("r1", &with_stats)).unwrap();
        assert_eq!(parse_event(&line, "r1", 129_280).unwrap(), with_stats);
        assert!(parse_event(&line, "r2", 129_280).is_err());
        let token = r#"{"event":"token","schema_version":2,"request_id":"r1","token_id":129280}"#;
        assert!(parse_event(token, "r1", 129_280).is_err());
        assert!(parse_ready(r#"{"event":"backend_ready","schema_version":1,"model":"m","vocab_size":2,"slots":[{"max_positions":8}],"rollback":"exact","prefill_chunk":1}"#).is_err());
    }

    #[test]
    fn readiness_rejects_unknown_nested_provenance_and_slot_fields() {
        let provenance = r#""provenance":{"schema_version":1,"kind":"mirage.v41.target","model_id":"nvidia/DeepSeek-V4.1-Flash-NVFP4","source_revision":"3431dde3247c13b5957f682b1e3c6fcae2566079","kernel_id":"deepseek_v41.nvfp4_routed_expert.v1","target_sm":"sm_121","code_arch":"sm_121a","overlay_sha256":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","quantization_id":"nvfp4-e2m1-e4m3-group16-w4a4-v1","package_sha256":["aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"],"build_id":"cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc","activation_sha256":["dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd","eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee"],"block_bytes":19910656,"workspace_bytes_per_token":11149568,"layout_sha256":"297ec0ff95e41a73bf4a86c761747f52881e7165873a6c320753e353fffd2510","served_model":"deepseek-v4.1-flash"}"#;
        let base = format!(r#"{{"event":"backend_ready","schema_version":2,"model":"nvidia/DeepSeek-V4.1-Flash-NVFP4","vocab_size":129280,"slots":[{{"max_positions":8}}],"rollback":"exact","prefill_chunk":1,{provenance}}}"#);
        assert!(parse_ready(&base).unwrap().provenance.is_some());
        assert!(parse_ready(&base.replacen("\"max_positions\":8", "\"max_positions\":8,\"extra\":1", 1)).is_err());
        assert!(parse_ready(&base.replacen("\"served_model\":\"deepseek-v4.1-flash\"", "\"served_model\":\"deepseek-v4.1-flash\",\"extra\":1", 1)).is_err());
    }
    #[test]
    fn nvfp4_readiness_exact_provenance_schema() {
        use crate::engine::nvfp4_test_support::{schema1, schema2, schema3, invalid};
        let wrap = |p: &str| format!(r#"{{"event":"backend_ready","schema_version":2,"model":"cpu","vocab_size":1024,"slots":[{{"max_positions":8}}],"rollback":"exact","prefill_chunk":1,"provenance":{p}}}"#);
        for value in [schema1(), schema2(), schema3()] {
            let wire = wrap(&value.to_string());
            let parsed = parse_ready(&wire).unwrap();
            assert_eq!(serde_json::to_value(parsed.provenance.unwrap()).unwrap(), value);
        }
        for p in invalid() { let wire = wrap(&p); assert!(parse_ready(&wire).is_err(), "{wire}"); }
    }

}
