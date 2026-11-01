//! Sole resident scheduling/cache authority. One pinned transport exchange,
//! group round-robin dispatch, owner writers and idle-version source leases.
mod prefill_policy;
use prefill_policy::PrefillBudgeter;
pub use prefill_policy::{AdaptivePrefillStatus, PrefillScheduling};

use crate::cursor_protocol::{CursorBatch, CursorBoundary, CursorCommand, CursorObservation};
use crate::engine::{
    BackendRequest, DIGEST_SEED, EngineConfig, EngineStats, Job, JobEvent, Plan, Rollback,
    Sampling, SessionBackend, SlotSnapshot, StopReason, SubmitError, common_prefix, digest_push,
};
use crate::joint_cursor_protocol::{
    JointCursorAuthority, JointCursorBatch, JointCursorCommand, JointCursorRef,
};
use crate::resident_mailbox;
use serde::Serialize;
use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::sync::{Notify, OwnedSemaphorePermit, mpsc};
use tokio::time::Instant;

#[derive(Clone, Debug)]
pub struct ResidentConfig {
    pub namespace: String,
    pub max_active: Option<usize>,
    pub joint_rows: usize,
    pub quantum: usize,
    pub prefill_duty_percent: usize,
    pub prefill_scheduling: PrefillScheduling,
    pub prefill_contended_quantum: Option<usize>,
    pub max_prompt_bytes: usize,
    pub queue_timeout: Duration,
    pub request_timeout: Duration,
    pub cancel_timeout: Duration,
}
impl Default for ResidentConfig {
    fn default() -> Self {
        Self {
            namespace: "default".into(),
            max_active: None,
            joint_rows: 0,
            quantum: 256,
            prefill_duty_percent: 100,
            prefill_scheduling: PrefillScheduling::Fixed,
            prefill_contended_quantum: None,
            max_prompt_bytes: 64 << 20,
            queue_timeout: Duration::from_secs(900),
            request_timeout: Duration::from_secs(7200),
            cancel_timeout: Duration::from_secs(150),
        }
    }
}
impl ResidentConfig {
    pub(crate) fn validate_prefill_policy(&self) -> Result<(), String> {
        if self.prefill_contended_quantum.is_some_and(|tokens| {
            self.prefill_scheduling != PrefillScheduling::Adaptive
                || tokens == 0
                || tokens > self.quantum
        }) {
            return Err("MIRAGE_CURSOR_PREFILL_CONTENDED_QUANTUM requires adaptive mode and 1..=quantum".into());
        }
        Ok(())
    }
    pub(crate) fn resolve_active_limit(&self, native_max_active: usize) -> Result<usize, String> {
        let limit = self.max_active.unwrap_or(native_max_active);
        if limit == 0 || limit > native_max_active {
            return Err(format!(
                "resident max_active must be 1..={native_max_active}"
            ));
        }
        Ok(limit)
    }

    pub(crate) fn validate_joint_limit(
        &self,
        caps: &crate::cursor_protocol::CursorCapabilities,
    ) -> Result<(), String> {
        let active = self.resolve_active_limit(caps.max_active)?;
        if self.joint_rows != 0
            && (!(2..=8).contains(&self.joint_rows)
                || caps.schema_version != 4
                || self.joint_rows > caps.joint_max_rows.unwrap_or(0)
                || self.joint_rows > active)
        {
            return Err("MIRAGE_CURSOR_JOINT_ROWS exceeds negotiated or active admission".into());
        }
        Ok(())
    }
    fn validate(&self, backend: &dyn SessionBackend) -> Result<usize, String> {
        let cursor = backend
            .cursor_backend()
            .ok_or("resident mode requires negotiated cursor backend")?;
        let caps = cursor.capabilities();
        let active_limit = self.resolve_active_limit(caps.max_active)?;
        self.validate_joint_limit(caps)?;
        self.validate_prefill_policy()?;
        if Instant::now().checked_add(self.request_timeout).is_none()
            || Instant::now().checked_add(self.cancel_timeout).is_none()
            || self.namespace.is_empty()
            || self.namespace.len() > 128
            || !(1..=100).contains(&self.prefill_duty_percent)
            || self.quantum == 0
            || self.quantum > caps.max_advance_tokens
            || self.max_prompt_bytes == 0
            || self.queue_timeout.is_zero()
            || self.request_timeout < self.queue_timeout
            || self.cancel_timeout <= cursor.operation_timeout()
            || caps.info.slots.is_empty()
            || caps.info.slots.iter().any(|c| *c != caps.info.slots[0])
            || backend.info().slots != caps.info.slots
        {
            return Err("invalid resident bounds, capacities or deadlines".into());
        }
        Ok(active_limit)
    }
}
#[derive(Clone, Debug, Default, Serialize)]
pub struct JointStatus {
    pub effective_limit: usize,
    pub negotiated_max_rows: usize,
    pub calls: usize,
    pub rows: usize,
    pub widths: [usize; 9],
    pub singleton: usize,
    pub unprepared: usize,
    pub disabled: usize,
    pub oldest_ready_wait_ms: usize,
}
#[derive(Clone, Debug, Serialize)]
pub struct ResidentStatus {
    pub joint: JointStatus,
    pub namespace: String,
    pub capacity: usize,
    pub slot_count: usize,
    pub active_limit: usize,
    pub active: usize,
    pub queued: usize,
    pub cancelling: usize,
    pub admission_capacity: usize,
    pub retained_prompt_bytes: usize,
    pub max_prompt_bytes: usize,
    pub quantum: usize,
    pub prefill_duty_percent: usize,
    pub prefill_scheduling: PrefillScheduling,
    pub adaptive_prefill: Option<AdaptivePrefillStatus>,
    pub queue_timeout: Duration,
    pub request_timeout: Duration,
    pub cancel_timeout: Duration,
    pub data_events: usize,
    pub data_bytes: usize,
    pub terminal_bytes: usize,
}
#[derive(Clone)]
pub(crate) struct Snapshot {
    pub status: ResidentStatus,
    pub slots: Vec<SlotSnapshot>,
    pub stats: EngineStats,
    pub failure: Option<String>,
}
struct PromptCharge {
    bytes: usize,
    total: Arc<AtomicUsize>,
}
impl Drop for PromptCharge {
    fn drop(&mut self) {
        self.total.fetch_sub(self.bytes, Ordering::SeqCst);
    }
}
struct Submission {
    job: Job,
    submitted: Instant,
    output: resident_mailbox::Sender,
    _permit: Arc<OwnedSemaphorePermit>,
    _charge: PromptCharge,
}
pub(crate) struct Handle {
    submissions: mpsc::Sender<Submission>,
    snapshot: Arc<Mutex<Snapshot>>,
    retained: Arc<AtomicUsize>,
    notify: Arc<Notify>,
    config: ResidentConfig,
}
impl Handle {
    pub(crate) fn new(
        backend: Arc<dyn SessionBackend>,
        engine: EngineConfig,
        config: ResidentConfig,
    ) -> Result<Self, String> {
        let active_limit = config.validate(backend.as_ref())?;
        let runtime = tokio::runtime::Handle::try_current()
            .map_err(|_| "resident scheduler requires a Tokio runtime")?;
        let capacity = backend.info().slots[0];
        let count = backend.info().slots.len();
        let admission = active_limit
            .checked_add(engine.max_queue)
            .ok_or("admission capacity overflow")?;
        if admission > tokio::sync::Semaphore::MAX_PERMITS {
            return Err("admission capacity exceeds semaphore limit".into());
        }
        let slots: Vec<_> = (0..count).map(|_| Mirror::new(capacity)).collect();
        let prefill_budgeter = match config.prefill_scheduling {
            PrefillScheduling::Fixed => None,
            PrefillScheduling::Adaptive => Some(PrefillBudgeter::new(
                config.quantum,
                config.prefill_contended_quantum,
            )?),
        };
        let joint_status = JointStatus {
            effective_limit: config.joint_rows,
            negotiated_max_rows: backend
                .cursor_backend()
                .unwrap()
                .capabilities()
                .joint_max_rows
                .unwrap_or(0),
            ..JointStatus::default()
        };
        let status = ResidentStatus {
            joint: joint_status.clone(),
            namespace: config.namespace.clone(),
            capacity,
            slot_count: count,
            active_limit,
            active: 0,
            queued: 0,
            cancelling: 0,
            admission_capacity: admission,
            retained_prompt_bytes: 0,
            max_prompt_bytes: config.max_prompt_bytes,
            quantum: config.quantum,
            prefill_duty_percent: config.prefill_duty_percent,
            prefill_scheduling: config.prefill_scheduling,
            adaptive_prefill: prefill_budgeter.as_ref().map(PrefillBudgeter::status),
            queue_timeout: config.queue_timeout,
            request_timeout: config.request_timeout,
            cancel_timeout: config.cancel_timeout,
            data_events: resident_mailbox::DATA_EVENTS,
            data_bytes: resident_mailbox::DATA_BYTES,
            terminal_bytes: resident_mailbox::TERMINAL_BYTES,
        };
        let snapshot = Arc::new(Mutex::new(Snapshot {
            status,
            slots: slots.iter().map(Mirror::snapshot).collect(),
            stats: EngineStats::default(),
            failure: None,
        }));
        let (tx, rx) = mpsc::channel(admission);
        let notify = Arc::new(Notify::new());
        let retained = Arc::new(AtomicUsize::new(0));
        let actor = Actor {
            backend,
            engine,
            config: config.clone(),
            active_limit,
            rx,
            notify: notify.clone(),
            snapshot: snapshot.clone(),
            slots,
            pending: VecDeque::new(),
            active: HashMap::new(),
            groups: VecDeque::new(),
            prefill_groups: VecDeque::new(),
            waiting_groups: VecDeque::new(),
            live_forks: true,
            begins_since_dispatch: 0,
            next_prefill_at: None,
            prefill_budgeter,
            joint_status,
            stats: EngineStats::default(),
            tick: 0,
            unique: 0,
            closed: false,
        };
        runtime.spawn(actor.run());
        Ok(Self {
            submissions: tx,
            snapshot,
            retained,
            notify,
            config,
        })
    }
    pub(crate) fn snapshot(&self) -> Snapshot {
        let mut snapshot = self.snapshot.lock().expect("resident snapshot").clone();
        snapshot.status.retained_prompt_bytes = self.retained.load(Ordering::SeqCst);
        snapshot
    }
    pub(crate) fn submit(
        &self,
        job: Job,
        permit: Arc<OwnedSemaphorePermit>,
    ) -> Result<resident_mailbox::Receiver, SubmitError> {
        if let Some(failure) = self.snapshot().failure {
            return Err(SubmitError::Unavailable(failure));
        }
        if job.request_id.is_empty()
            || job.request_id.len() > 128
            || job.eos_ids.is_empty()
            || job.eos_ids.len() > 256
            || job.rollback_points.len() > 16
            || job.affinity.as_ref().is_some_and(|s| s.len() > 4096)
            || job.agent.as_ref().is_some_and(|s| s.len() > 4096)
        {
            return Err(SubmitError::Unavailable(
                "resident request metadata exceeds bounds".into(),
            ));
        }
        let bytes = job
            .prompt
            .capacity()
            .checked_mul(std::mem::size_of::<u32>())
            .ok_or(SubmitError::QueueFull {
                depth: self.submissions.max_capacity(),
            })?;
        self.retained
            .fetch_update(Ordering::SeqCst, Ordering::SeqCst, |n| {
                n.checked_add(bytes)
                    .filter(|n| *n <= self.config.max_prompt_bytes)
            })
            .map_err(|_| SubmitError::QueueFull {
                depth: self.submissions.max_capacity(),
            })?;
        let charge = PromptCharge {
            bytes,
            total: self.retained.clone(),
        };
        let (output, receiver) = resident_mailbox::channel(permit.clone(), self.notify.clone());
        let submission = Submission {
            job,
            submitted: Instant::now(),
            output,
            _permit: permit,
            _charge: charge,
        };
        self.submissions
            .try_send(submission)
            .map_err(|_| SubmitError::Unavailable("resident scheduler stopped".into()))?;
        Ok(receiver)
    }
    pub(crate) fn plan(&self, _job: &Job) -> Plan {
        // Diagnostic only: scheduling decisions and prefix ownership belong to
        // the actor. A conservative fresh plan cannot mutate its live leases.
        Plan {
            slot: 0,
            keep: 0,
            keep_digest: DIGEST_SEED,
            lcp: 0,
            reused: 0,
            fork_from: None,
        }
    }
}
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum Identity {
    Affinity(String),
    Unique(u64),
}
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct Group {
    namespace: String,
    identity: Identity,
}
#[derive(Clone, Debug, PartialEq, Eq)]
struct Owner {
    group: Group,
    agent: Option<String>,
}
struct Pending {
    submission: Submission,
    owner: Owner,
}
struct Mirror {
    capacity: usize,
    tokens: Vec<u32>,
    digests: Vec<u64>,
    owner: Option<Owner>,
    valid: bool,
    writer: bool,
    readers: usize,
    version: u64,
    last_used: u64,
    /// When the history was last committed (staleness for the bank choice).
    used_at: Instant,
}
impl Mirror {
    fn new(capacity: usize) -> Self {
        Self {
            capacity,
            tokens: vec![],
            digests: vec![DIGEST_SEED],
            owner: None,
            valid: true,
            writer: false,
            readers: 0,
            version: 0,
            last_used: 0,
            used_at: Instant::now(),
        }
    }
    fn idle(&self) -> bool {
        !self.writer && self.readers == 0
    }
    fn snapshot(&self) -> SlotSnapshot {
        SlotSnapshot {
            capacity: self.capacity,
            tokens: self.tokens.len(),
            valid: self.valid,
            affinity: self.owner.as_ref().and_then(|o| match &o.group.identity {
                Identity::Affinity(a) => Some(a.clone()),
                _ => None,
            }),
            main: self.owner.as_ref().is_some_and(|o| o.agent.is_none()),
            agent: self.owner.as_ref().and_then(|o| o.agent.clone()),
        }
    }
}
// A well-addressed batch that fails validation desynchronizes only its request (its slot
// cache is dropped); the backend fails closed at this many desynchronized requests.
const REQUEST_DESYNC_LIMIT: u64 = 3;

struct Active {
    submission: Submission,
    owner: Owner,
    slot: usize,
    source: Option<(usize, u64)>,
    /// The fork source was busy (KV6): its own request commits once while this
    /// lease lasts, so the source version may advance by one.
    source_live: bool,
    keep: usize,
    prompt_len: usize,
    started: Instant,
    prefilled_at: Option<Instant>,
    digests: Vec<u64>,
    emitted: usize,
    prepared: bool,
    accepted: bool,
    prefilled: bool,
    cancel: Option<(Instant, String)>,
    sampling: Sampling,
    authoritative: (usize, u64),
    joint_authority: Option<JointCursorAuthority>,
    revision: u64,
    ready_since: Option<Instant>,
    // A batch addressed to this request failed validation: its slot cache is dropped,
    // the request is cancelled and its terminal batch commits nothing.
    untrusted: bool,
}
impl Active {
    // Logical reuse permits only one bounded probe: native preparation can
    // still discover lost state and return a lower replay snapshot.
    fn cached_first_step(&self) -> bool {
        self.accepted
            && !self.prepared
            && self.emitted == 0
            && self.keep > 0
            && self.prompt_len.checked_sub(self.keep) == Some(1)
            && self.source.is_none()
            && self.cancel.is_none()
    }
    fn prefill_work(&self) -> bool {
        is_prefill_work(
            self.prefilled,
            self.authoritative.0,
            self.prompt_len,
            self.emitted,
        )
    }
    fn cancel(&mut self, reason: &str) {
        if self.cancel.is_none() {
            self.cancel = Some((Instant::now(), reason.into()));
        }
    }
    /// The history this request's bank holds for certain (KV6): its tokens up
    /// to the last authoritative position, once native preparation has
    /// truncated the bank to its kept prefix. From there the bank only grows
    /// while the request lives, so a fork may copy any prefix of it. None
    /// before preparation, when cancelling, or when its batches are untrusted.
    fn live_history(&self) -> Option<(&[u32], &[u64])> {
        let position = self.authoritative.0;
        (self.prepared
            && self.cancel.is_none()
            && !self.untrusted
            && position > 0
            && position <= self.submission.job.prompt.len())
        .then(|| (&self.submission.job.prompt[..position], &self.digests[..=position]))
    }
}
/// An idle bank whose history was last committed this long ago is "stale":
/// losing it is cheaper than losing any live conversation's bank.
const STALE_AFTER: Duration = Duration::from_secs(3600);
/// A serve without KV6 refuses a fork whose source has a writer with this.
const LIVE_FORK_REFUSED: &str = "fork source is busy";
/// A bank of the request's own owner is reused in place when the reuse is at
/// least this fraction of the history it discards (the discarded tail is that
/// conversation's own superseded branch, e.g. a turn re-rendered differently):
/// reuse >= 1/4 of the tail, i.e. at least 20 % of the bank.
const OWN_TAIL_PER_REUSE: usize = 4;

/// An idle bank as the bank choice sees it (lengths only).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct BankView {
    index: usize,
    /// Committed history (0 for an invalid mirror).
    len: usize,
    /// Prefix the request can keep (0 below `min_reuse_tokens`).
    reuse: usize,
    /// Last committed by the request's own owner (session and agent).
    own: bool,
    /// The requesting subagent's parent main history.
    parent: bool,
    last_used: u64,
    stale: bool,
}

impl BankView {
    /// History rows lost if the request runs here in place.
    fn tail(&self) -> usize {
        self.len - self.reuse.min(self.len)
    }

    /// The bank holds a real prefix of the request: it reuses at least as many
    /// rows as it discards (a quarter for the owner's own history), and it is
    /// not a waiting parent's history.
    fn reusable(&self) -> bool {
        self.reuse > 0
            && !self.parent
            && if self.own {
                self.tail() <= self.reuse.saturating_mul(OWN_TAIL_PER_REUSE)
            } else {
                self.tail() <= self.reuse
            }
    }

    /// Cost class of losing the history: 0 empty, else the bit length of its
    /// length (each class twice the previous).
    fn class(&self) -> u32 {
        usize::BITS - self.len.leading_zeros()
    }
}

/// The bank a request runs on, among idle banks (KV0 K1b):
/// 1. a bank holding a real prefix of the request ([`BankView::reusable`]),
///    the owner's own banks first (another bank of the group with a longer
///    prefix is forked into it instead of overwritten), then the longest
///    reuse, then the most recent;
/// 2. otherwise the bank whose history is cheapest to lose: not a waiting
///    parent's, empty, stale (idle >= [`STALE_AFTER`]), then the shortest by
///    power-of-two class, then the larger incidental reuse, then the least
///    recently used.
///
/// So a side request that shares little with a long conversation's bank (a
/// title, a summary, a small subagent call of the same session) takes an idle
/// cheaper bank instead of overwriting it; the next main turn then still finds
/// its history. Same-group prefix forks still apply to the chosen bank.
fn choose_bank(banks: &[BankView]) -> Option<usize> {
    if let Some(bank) = banks
        .iter()
        .filter(|b| b.reusable())
        .max_by_key(|b| (b.own, b.reuse, b.last_used, usize::MAX - b.index))
    {
        return Some(bank.index);
    }
    banks
        .iter()
        .max_by_key(|b| {
            (
                !b.parent,
                b.len == 0,
                b.stale,
                u32::MAX - b.class(),
                b.reuse,
                u64::MAX - b.last_used,
                usize::MAX - b.index,
            )
        })
        .map(|b| b.index)
}

// Captured before launch; reply handling never reclassifies launched work.
#[derive(Clone, Copy)]
struct DispatchContext {
    preparing: bool,
    cancelling: bool,
    input_budget: Option<usize>,
    prefill: bool,
    contended: bool,
    prepared: bool,
    position: usize,
    prefill_target: usize,
    cancelled: bool,
}
struct Actor {
    backend: Arc<dyn SessionBackend>,
    engine: EngineConfig,
    config: ResidentConfig,
    active_limit: usize,
    rx: mpsc::Receiver<Submission>,
    notify: Arc<Notify>,
    snapshot: Arc<Mutex<Snapshot>>,
    slots: Vec<Mirror>,
    pending: VecDeque<Pending>,
    active: HashMap<String, Active>,
    groups: VecDeque<(Group, VecDeque<String>)>,
    // Independent prefill turn order: scalar/cancel turns must not reset who
    // gets the next global pacing opening. One bounded entry per active cursor.
    prefill_groups: VecDeque<(Group, VecDeque<String>)>,
    waiting_groups: VecDeque<Group>,
    /// KV6 live forks (a busy, prepared source). Off for good once a backend
    /// refuses one (a serve without them): such requests then wait as before.
    live_forks: bool,
    begins_since_dispatch: usize,
    next_prefill_at: Option<Instant>,
    prefill_budgeter: Option<PrefillBudgeter>,
    joint_status: JointStatus,
    stats: EngineStats,
    tick: u64,
    unique: u64,
    closed: bool,
}
fn greedy() -> Sampling {
    Sampling {
        temperature: 0.0,
        top_p: 1.0,
        top_k: 0,
        seed: 0,
    }
}
// A scalar decode can have exactly one emitted token pending consumption.
// A larger authoritative deficit means native state must replay the prefix.
fn is_prefill_work(prefilled: bool, position: usize, prompt_len: usize, emitted: usize) -> bool {
    !prefilled || position < prompt_len.saturating_add(emitted).saturating_sub(1)
}

fn prefill_ready_at(
    completed: Instant,
    elapsed: Duration,
    duty: usize,
) -> Result<Option<Instant>, String> {
    if !(1..=100).contains(&duty) {
        return Err("prefill duty must be 1..100".into());
    }
    if duty == 100 {
        return Ok(None);
    }
    let nanos = elapsed
        .as_nanos()
        .checked_mul((100 - duty) as u128)
        .ok_or("prefill pacing duration overflow")?
        / duty as u128;
    let seconds = u64::try_from(nanos / 1_000_000_000)
        .map_err(|_| "prefill pacing duration exceeds range")?;
    let wait = Duration::new(seconds, (nanos % 1_000_000_000) as u32);
    completed
        .checked_add(wait)
        .map(Some)
        .ok_or_else(|| "prefill pacing timestamp exceeds range".into())
}

impl Actor {
    fn form_joint(
        &mut self,
        first: &CursorCommand,
    ) -> Option<(JointCursorCommand, Vec<DispatchContext>)> {
        if !matches!(first, CursorCommand::Advance { .. }) {
            return None;
        }
        if self.config.joint_rows == 0 {
            self.joint_status.disabled += 1;
            return None;
        }
        let id = first.request_id();
        let a = &self.active[id];
        if a.cancel.is_some() || a.joint_authority.is_none() {
            self.joint_status.unprepared += 1;
            return None;
        }
        let mut rows = vec![JointCursorRef {
            request_id: id.into(),
            expected: a.joint_authority.unwrap(),
        }];
        while rows.len() < self.config.joint_rows {
            let next = self.groups.iter().enumerate().find_map(|(g, (_, ids))| {
                ids.iter().enumerate().find_map(|(r, id)| {
                    let a = &self.active[id];
                    (a.accepted
                        && a.cancel.is_none()
                        && !a.submission.output.cancelled()
                        && a.joint_authority.is_some()
                        && !rows.iter().any(|row| row.request_id == *id))
                    .then_some((g, r))
                })
            });
            let Some((g, r)) = next else {
                break;
            };
            let (group, mut ids) = self.groups.remove(g).unwrap();
            let id = ids.remove(r).unwrap();
            rows.push(JointCursorRef {
                expected: self.active[&id].joint_authority.unwrap(),
                request_id: id.clone(),
            });
            ids.push_back(id);
            self.groups.push_back((group, ids));
        }
        if rows.len() == 1 {
            self.joint_status.singleton += 1;
            return None;
        }
        let contexts = rows
            .iter()
            .map(|row| {
                self.dispatch_context(&CursorCommand::Advance {
                    request_id: row.request_id.clone(),
                    max_input_tokens: 1,
                })
            })
            .collect();
        self.joint_status.calls += 1;
        self.joint_status.rows += rows.len();
        self.joint_status.widths[rows.len()] += 1;
        Some((JointCursorCommand { rows }, contexts))
    }
    fn apply_joint(
        &mut self,
        command: &JointCursorCommand,
        batch: JointCursorBatch,
        contexts: &[DispatchContext],
        _elapsed: Duration,
    ) -> Result<(), String> {
        if batch.rows.len() != command.rows.len() || contexts.len() != command.rows.len() {
            return Err("joint membership extent differs".into());
        }
        let mut validated = Vec::with_capacity(batch.rows.len());
        for ((row, result), context) in command.rows.iter().zip(&batch.rows).zip(contexts) {
            let a = self
                .active
                .get(&row.request_id)
                .ok_or("joint response owner missing")?;
            if a.joint_authority != Some(row.expected) {
                return Err("joint dispatch authority differs".into());
            }
            match &result.boundary {
                CursorBoundary::Yield {
                    position,
                    joint_authority: Some(next),
                    ..
                } if row.expected.position.checked_add(1) == Some(*position)
                    && next.generation == row.expected.generation
                    && row.expected.revision.checked_add(1) == Some(next.revision) => {}
                CursorBoundary::Done(done)
                    if row.expected.position.checked_add(1) == Some(done.position)
                        || (done.stop == StopReason::Cancelled
                            && done.position == row.expected.position) => {}
                _ => return Err("joint boundary differs".into()),
            }
            validated.push(self.validate_batch(
                &row.request_id,
                result,
                context.cancelling,
                context.input_budget,
            )?);
        }
        for ((row, result), prepared) in command.rows.iter().zip(batch.rows).zip(validated) {
            self.apply_validated(&row.request_id, result, prepared)?;
        }
        Ok(())
    }
    fn publish(&self) {
        let mut snap = self.snapshot.lock().expect("resident snapshot");
        snap.status.joint = self.joint_status.clone();
        snap.status.joint.oldest_ready_wait_ms = self
            .active
            .values()
            .filter_map(|a| a.ready_since)
            .map(|t| t.elapsed().as_millis().min(usize::MAX as u128) as usize)
            .max()
            .unwrap_or(0);
        snap.status.active = self.active.len();
        snap.status.queued = self.pending.len();
        snap.status.cancelling = self.active.values().filter(|a| a.cancel.is_some()).count();
        snap.slots = self.slots.iter().map(Mirror::snapshot).collect();
        snap.stats = self.stats.clone();
    }
    fn receive(&mut self, s: Submission) {
        if self.active.contains_key(&s.job.request_id)
            || self
                .pending
                .iter()
                .any(|p| p.submission.job.request_id == s.job.request_id)
        {
            s.output
                .finish(JobEvent::Failed("duplicate live request id".into()));
            return;
        }
        self.unique = self
            .unique
            .checked_add(1)
            .expect("resident identity exhausted");
        let group = Group {
            namespace: self.config.namespace.clone(),
            identity: s
                .job
                .affinity
                .clone()
                .map(Identity::Affinity)
                .unwrap_or(Identity::Unique(self.unique)),
        };
        let owner = Owner {
            group: group.clone(),
            agent: s.job.agent.clone(),
        };
        if !self.waiting_groups.contains(&group) {
            self.waiting_groups.push_back(group);
        }
        self.pending.push_back(Pending {
            submission: s,
            owner,
        });
    }
    fn expire(&mut self) -> Result<(), String> {
        let now = Instant::now();
        self.pending.retain(|p| {
            let reason = if p.submission.output.cancelled() {
                Some("receiver disconnected")
            } else if now.duration_since(p.submission.submitted) >= self.config.queue_timeout {
                Some("queue deadline exceeded")
            } else if now.duration_since(p.submission.submitted) >= self.config.request_timeout {
                Some("request deadline exceeded")
            } else {
                None
            };
            if let Some(reason) = reason {
                p.submission.output.finish(JobEvent::Failed(reason.into()));
                false
            } else {
                true
            }
        });
        self.waiting_groups
            .retain(|g| self.pending.iter().any(|p| &p.owner.group == g));
        for a in self.active.values_mut() {
            if a.submission.output.cancelled() {
                a.cancel("response receiver dropped or output bound exceeded");
            }
            if now.duration_since(a.submission.submitted) >= self.config.request_timeout {
                a.cancel("request deadline exceeded");
            }
            if a.cancel
                .as_ref()
                .is_some_and(|(at, _)| now.duration_since(*at) >= self.config.cancel_timeout)
            {
                return Err("cancellation deadline exceeded".into());
            }
        }
        Ok(())
    }
    fn deadline(&self) -> Instant {
        self.pending
            .iter()
            .map(|p| {
                p.submission.submitted + self.config.queue_timeout.min(self.config.request_timeout)
            })
            .chain(self.active.values().map(|a| match &a.cancel {
                Some((at, _)) => *at + self.config.cancel_timeout,
                None => a.submission.submitted + self.config.request_timeout,
            }))
            .min()
            .unwrap_or_else(|| Instant::now() + Duration::from_secs(86400))
    }
    fn idle_deadline(&mut self) -> Option<Instant> {
        match self.next_prefill_at {
            // Dispatch may have observed a closed gate just before expiry.
            // Consume it and retry rather than discard its only wakeup. A
            // subsequent genuinely idle turn has no expired timer to spin on.
            Some(at) if at <= Instant::now() => {
                self.next_prefill_at = None;
                None
            }
            Some(at) => Some(at.min(self.deadline())),
            None => Some(self.deadline()),
        }
    }
    fn choose_slot(&self, p: &Pending) -> Option<usize> {
        // Active owns the live writer. Mirror.owner describes the last
        // committed history, which can belong to a different owner's target
        // until preparation succeeds. Only source readers lock that historical
        // owner against rewriting elsewhere.
        if self
            .slots
            .iter()
            .any(|s| s.owner.as_ref() == Some(&p.owner) && s.readers > 0)
        {
            return None;
        }
        // One writer per owner, except (KV6) a request that runs beside its
        // owner's live request by forking that request's prepared history: a
        // side question of a decoding agent then starts at once instead of
        // waiting out the turn. Without such a fork it waits as before.
        let owner_busy = self.active.values().any(|a| a.owner == p.owner);
        let prompt = &p.submission.job.prompt;
        let min_reuse = self.engine.min_reuse_tokens.min(prompt.len());
        let now = Instant::now();
        let banks: Vec<BankView> = self
            .slots
            .iter()
            .enumerate()
            // Busy banks (a writer or fork readers) are never candidates.
            .filter(|(_, s)| s.idle())
            .map(|(index, s)| {
                // An invalid mirror holds nothing usable: it costs nothing.
                let len = if s.valid { s.tokens.len() } else { 0 };
                let lcp = if s.valid { common_prefix(&s.tokens, prompt) } else { 0 };
                BankView {
                    index,
                    len,
                    reuse: if lcp >= min_reuse { lcp.min(prompt.len().saturating_sub(1)) } else { 0 },
                    own: s.valid && s.owner.as_ref() == Some(&p.owner),
                    // A child's new target should preserve its idle parent's
                    // history when another target exists.
                    parent: p.owner.agent.is_some()
                        && len > 0
                        && s.owner
                            .as_ref()
                            .is_some_and(|o| o.group == p.owner.group && o.agent.is_none()),
                    last_used: s.last_used,
                    stale: len > 0 && now.saturating_duration_since(s.used_at) >= STALE_AFTER,
                }
            })
            .collect();
        let slot = choose_bank(&banks)?;
        if owner_busy {
            let keep = banks.iter().find(|b| b.index == slot).map_or(0, |b| b.reuse);
            self.live_fork_source(&p.owner.group, slot, prompt, keep)?;
        }
        Some(slot)
    }
    /// The best fork source among busy banks of `group` (KV6): a live request
    /// with a prepared history ([`Active::live_history`]) sharing a prefix
    /// with `prompt` that beats `keep` by at least `min_fork_gain`. Returns
    /// the bank, the prefix (capped at `prompt.len() - 1`) and its digest.
    fn live_fork_source(
        &self,
        group: &Group,
        target: usize,
        prompt: &[u32],
        keep: usize,
    ) -> Option<(usize, usize, u64)> {
        if !self.live_forks || !self.forks_enabled() {
            return None;
        }
        self.active
            .values()
            .filter(|a| a.slot != target && &a.owner.group == group && self.slots[a.slot].valid)
            .filter_map(|a| {
                let (tokens, digests) = a.live_history()?;
                let n = common_prefix(tokens, prompt).min(prompt.len() - 1);
                (n > keep && n - keep >= self.engine.min_fork_gain).then(|| (a.slot, n, digests[n]))
            })
            .max_by_key(|&(i, n, _)| (n, usize::MAX - i))
    }
    fn forks_enabled(&self) -> bool {
        self.backend.info().fork
            && self.backend.info().rollback == Rollback::Exact
            && self.engine.min_fork_gain != usize::MAX
    }
    fn admit(&mut self) -> Option<CursorCommand> {
        // A cancelling cursor remains live until authoritative retirement.
        // The cap bounds live requests, while every allocated history remains
        // available to choose_slot and the fork-source search.
        if self.active.len() >= self.active_limit {
            return None;
        }
        for _ in 0..self.waiting_groups.len() {
            let group = self.waiting_groups.pop_front()?;
            let candidate = self
                .pending
                .iter()
                .enumerate()
                .filter(|(_, p)| p.owner.group == group)
                .find_map(|(i, p)| self.choose_slot(p).map(|slot| (i, slot)));
            self.waiting_groups.push_back(group.clone());
            let Some((index, slot)) = candidate else {
                continue;
            };
            let mut p = self.pending.remove(index).expect("pending index");
            // Reserve candidate mirror space once at begin. Decoding must not
            // reallocate/copy a million-token prefix on an output push.
            let extent = p.submission.job.prompt.len() + p.submission.job.max_new_tokens as usize;
            if p.submission.job.prompt.capacity() > extent {
                p.submission.job.prompt = std::mem::take(&mut p.submission.job.prompt)
                    .into_boxed_slice()
                    .into_vec();
            }
            p.submission
                .job
                .prompt
                .reserve_exact(extent - p.submission.job.prompt.len());
            if !self.pending.iter().any(|p| p.owner.group == group) {
                self.waiting_groups.retain(|g| g != &group);
            }
            let job = &p.submission.job;
            let target = &self.slots[slot];
            let lcp = if target.valid {
                common_prefix(&target.tokens, &job.prompt)
            } else {
                0
            };
            let target_len = if target.valid { target.tokens.len() } else { 0 };
            let mut keep = if lcp >= self.engine.min_reuse_tokens.min(job.prompt.len()) {
                lcp.min(job.prompt.len() - 1)
            } else {
                0
            };
            // The live fork is judged against the target's own reuse, as in
            // choose_slot: a request admitted beside its busy owner always
            // gets the live fork that admitted it (never a second writer of
            // the owner without one).
            let own_keep = keep;
            let owner_busy = self.active.values().any(|a| a.owner == p.owner);
            let mut source = None;
            if self.forks_enabled() {
                if let Some((i, gain)) = self
                    .slots
                    .iter()
                    .enumerate()
                    .filter(|(i, s)| {
                        *i != slot
                            && s.idle()
                            && s.valid
                            && s.owner.as_ref().is_some_and(|o| o.group == group)
                    })
                    .map(|(i, s)| {
                        (
                            i,
                            common_prefix(&s.tokens, &job.prompt).min(job.prompt.len() - 1),
                        )
                    })
                    .filter(|(_, n)| {
                        *n > keep && n.saturating_sub(keep) >= self.engine.min_fork_gain
                    })
                    .max_by_key(|(i, n)| (*n, usize::MAX - *i))
                {
                    keep = gain;
                    source = Some((i, self.slots[i].version));
                }
            }
            let live = self
                .live_fork_source(&group, slot, &job.prompt, own_keep)
                .filter(|&(_, n, _)| owner_busy || n > keep);
            if owner_busy && live.is_none() {
                // choose_slot admitted it for a live fork that is gone: wait.
                self.pending.insert(index, p);
                self.waiting_groups.retain(|g| g != &group);
                self.waiting_groups.push_back(group);
                continue;
            }
            let keep_digest = match live {
                Some((i, n, digest)) => {
                    keep = n;
                    source = Some((i, self.slots[i].version));
                    digest
                }
                None => self.slots[source.map(|(i, _)| i).unwrap_or(slot)].digests[keep],
            };
            let from = source.map(|(i, _)| i).unwrap_or(slot);
            let sampling = job
                .sampling
                .filter(|s| !s.is_greedy() && self.backend.info().sampling)
                .unwrap_or(greedy());
            let request = BackendRequest {
                request_id: job.request_id.clone(),
                slot,
                keep,
                keep_digest,
                append: job.prompt[keep..].to_vec(),
                eos_ids: job.eos_ids.clone(),
                max_new_tokens: job.max_new_tokens,
                sampling: if sampling.is_greedy() {
                    None
                } else {
                    Some(sampling)
                },
                rollback_points: if self.backend.info().rollback_points {
                    job.rollback_points.clone()
                } else {
                    vec![]
                },
                fork_from: source.map(|(i, _)| i),
            };
            let mut digests = Vec::with_capacity(extent + 1);
            digests.push(DIGEST_SEED);
            for &token in &job.prompt {
                digests.push(digest_push(*digests.last().unwrap(), token));
            }
            let prompt_len = job.prompt.len();
            let id = job.request_id.clone();
            self.slots[slot].writer = true;
            if let Some((i, _)) = source {
                self.slots[i].readers += 1;
                self.stats.forks += 1;
            }
            self.stats.requests += 1;
            self.stats.prompt_tokens += prompt_len as u64;
            if !sampling.is_greedy() {
                self.stats.sampled += 1;
            } else if job.sampling.is_some_and(|s| !s.is_greedy()) {
                self.stats.greedy_fallbacks += 1;
            }
            let reused = if self.backend.info().rollback == Rollback::Exact
                || keep == self.slots[from].tokens.len()
            {
                keep
            } else {
                0
            };
            p.submission.output.send(JobEvent::Scheduled {
                slot,
                prompt_tokens: prompt_len,
                cached_tokens: reused,
                kept: keep,
                queued_ms: p.submission.submitted.elapsed().as_millis() as u64,
                // A fork resets the target; otherwise its tail beyond keep goes.
                evicted: Some(if source.is_some() { target_len } else { target_len - keep.min(target_len) }),
            });
            self.active.insert(
                id.clone(),
                Active {
                    submission: p.submission,
                    owner: p.owner,
                    slot,
                    source,
                    source_live: live.is_some(),
                    keep,
                    prompt_len,
                    started: Instant::now(),
                    prefilled_at: None,
                    digests,
                    emitted: 0,
                    prepared: false,
                    accepted: false,
                    prefilled: false,
                    cancel: None,
                    sampling,
                    joint_authority: None,
                    revision: 1,
                    ready_since: None,
                    untrusted: false,
                    authoritative: (
                        self.slots[slot].tokens.len(),
                        *self.slots[slot].digests.last().unwrap(),
                    ),
                },
            );
            if self.independent_prefill_turns() {
                if let Some((_, ids)) = self.prefill_groups.iter_mut().find(|(g, _)| g == &group) {
                    ids.push_back(id.clone());
                } else {
                    self.prefill_groups
                        .push_back((group.clone(), VecDeque::from([id.clone()])));
                }
            }
            if let Some((_, ids)) = self.groups.iter_mut().find(|(g, _)| g == &group) {
                ids.push_back(id);
            } else {
                self.groups.push_back((group, VecDeque::from([id])));
            }
            return Some(CursorCommand::Begin(request));
        }
        None
    }
    fn next_command(&mut self) -> Option<CursorCommand> {
        // Bound admission interference across *replenishing* arrivals, not
        // just the currently admitted population. A refused begin consumes
        // this budget too. Cancellation shares normal group/request turns.
        if self.begins_since_dispatch < self.active_limit {
            if let Some(command) = self.admit() {
                self.begins_since_dispatch += 1;
                return Some(command);
            }
        }
        if let Some(command) = self.dispatch() {
            self.begins_since_dispatch = 0;
            return Some(command);
        }
        // No active turn is eligible: admission may continue even if earlier
        // refusals exhausted the budget while the lane was otherwise idle.
        self.begins_since_dispatch = 0;
        let command = self.admit()?;
        self.begins_since_dispatch = 1;
        Some(command)
    }
    fn independent_prefill_turns(&self) -> bool {
        self.prefill_budgeter.is_some() || self.config.prefill_duty_percent < 100
    }
    fn scalar_runnable(&self) -> bool {
        self.active.values().any(|a| {
            a.accepted
                && a.cancel.is_none()
                && (a.joint_authority.is_some() || !a.prefill_work() || a.cached_first_step())
        })
    }
    fn contended(&self) -> bool {
        self.scalar_runnable() || !self.pending.is_empty()
    }
    fn dispatch(&mut self) -> Option<CursorCommand> {
        // Both searches are bounded by the admitted group/request population.
        // Decode and cancellation retain normal round-robin. At a pacing
        // opening only the next independent prefill turn is eligible; scalar
        // work can still precede it by the existing finite normal-turn bound.
        // In fixed mode at duty100 every request is eligible and the original first
        // group/request selection is unchanged.
        let adaptive = self.prefill_budgeter.is_some();
        let scalar_runnable = self.scalar_runnable();
        let prefill_ready = self.next_prefill_at.is_none_or(|at| at <= Instant::now())
            || (adaptive && !scalar_runnable);
        let paced = self.independent_prefill_turns();
        let prefill_turn = if paced && prefill_ready {
            self.prefill_groups.iter().find_map(|(_, ids)| {
                ids.iter()
                    .find(|id| {
                        let a = &self.active[*id];
                        a.cancel.is_none()
                            && a.joint_authority.is_none()
                            && a.prefill_work()
                            && !a.cached_first_step()
                    })
                    .cloned()
            })
        } else {
            None
        };
        for group_index in 0..self.groups.len() {
            let request_index = self.groups[group_index].1.iter().position(|id| {
                let a = &self.active[id];
                debug_assert!(a.accepted);
                a.cancel.is_some()
                    || a.joint_authority.is_some()
                    || (paced && a.cached_first_step())
                    || !a.prefill_work()
                    || (prefill_ready && (!paced || prefill_turn.as_ref() == Some(id)))
            });
            let Some(request_index) = request_index else {
                continue;
            };
            // Move only the selected request/group. Skipped request positions
            // remain intact; the separate prefill order also preserves a
            // group's deferred prefill priority when its decoder takes a turn.
            let (group, mut ids) = self.groups.remove(group_index).expect("live group");
            let id = ids.remove(request_index).expect("live request turn");
            ids.push_back(id.clone());
            self.groups.push_back((group, ids));
            let a = &self.active[&id];
            if a.cancel.is_some() {
                return Some(CursorCommand::Cancel { request_id: id });
            }
            let cached_first_step = paced && a.cached_first_step();
            let prefill_work =
                a.joint_authority.is_none() && a.prefill_work() && !cached_first_step;
            if paced && prefill_work {
                self.rotate_prefill_turn(&id);
            }
            // D3: a decode advance may consume one input per token it emits.
            let decode_budget = self
                .backend
                .cursor_backend()
                .map(|c| c.capabilities().max_output_tokens)
                .unwrap_or(1);
            let budget = if let Some(budgeter) = &self.prefill_budgeter {
                if prefill_work {
                    budgeter.budget(self.contended())
                } else {
                    decode_budget
                }
            } else if cached_first_step {
                1
            } else {
                self.config.quantum
            };
            return Some(
                if self.config.joint_rows > 0 && self.active[&id].joint_authority.is_none() {
                    self.joint_status.unprepared += 1;
                    CursorCommand::Prepare {
                        request_id: id,
                        max_input_tokens: budget,
                    }
                } else {
                    CursorCommand::Advance {
                        request_id: id,
                        max_input_tokens: budget,
                    }
                },
            );
        }
        None
    }
    fn rotate_prefill_turn(&mut self, id: &str) {
        let (group_index, request_index) = self
            .prefill_groups
            .iter()
            .enumerate()
            .find_map(|(g, (_, ids))| ids.iter().position(|other| other == id).map(|r| (g, r)))
            .expect("live prefill turn");
        let (group, mut ids) = self
            .prefill_groups
            .remove(group_index)
            .expect("prefill group");
        let id = ids.remove(request_index).expect("prefill request");
        ids.push_back(id);
        self.prefill_groups.push_back((group, ids));
    }
    fn release(&mut self, id: &str) -> Active {
        let a = self.active.remove(id).expect("live request");
        self.slots[a.slot].writer = false;
        if let Some((source, version)) = a.source {
            // A live source's own request may have committed meanwhile (once:
            // the lease keeps any further writer off the source bank).
            let current = self.slots[source].version;
            assert!(current == version || (a.source_live && current == version + 1));
            self.slots[source].readers -= 1;
        }
        for (_, ids) in &mut self.groups {
            ids.retain(|other| other != id);
        }
        self.groups.retain(|(_, ids)| !ids.is_empty());
        for (_, ids) in &mut self.prefill_groups {
            ids.retain(|other| other != id);
        }
        self.prefill_groups.retain(|(_, ids)| !ids.is_empty());
        a
    }
    // Pure validation is shared by scalar and joint dispatch. It projects the
    // single possible output without mutating histories, leases, or mailboxes.
    fn validate_batch(
        &self,
        id: &str,
        batch: &CursorBatch,
        cancelling: bool,
        budget: Option<usize>,
    ) -> Result<bool, String> {
        let a = self.active.get(id).ok_or("response has no live request")?;
        if a.untrusted {
            // A desynchronized request (desync_request) only ends: its cancel's terminal
            // batch, nothing committed into the slot (prepared = false).
            if batch.request_id != id
                || batch.slot != a.slot
                || !batch.observations.is_empty()
                || !matches!(
                    batch.boundary,
                    CursorBoundary::Done(_) | CursorBoundary::Rejected { .. }
                )
            {
                return Err("desynchronized request: response differs from its cancel".into());
            }
            return Ok(false);
        }
        // D3: a multi-token backend's batches carry up to max_output_tokens tokens.
        let event_count = self
            .backend
            .cursor_backend()
            .map(|c| c.capabilities().event_count)
            .unwrap_or(crate::cursor_protocol::EVENT_COUNT);
        if batch.request_id != id
            || batch.slot != a.slot
            || batch.observations.len() >= event_count
        {
            return Err("response owner/extent differs".into());
        }
        let permitted = (if a.prepared {
            a.authoritative.0
        } else {
            a.keep
        })
        .saturating_add(budget.unwrap_or(0))
        .min(a.prompt_len + a.emitted);
        let mut prefilled = a.prefilled;
        let mut prepared = a.prepared;
        let mut tokens: Vec<u32> = Vec::new();
        let mut progress = false;
        let mut prefilled_here = false;
        for o in &batch.observations {
            if budget.is_none() {
                return Err("observations outside advance".into());
            }
            match *o {
                CursorObservation::Progress { position } => {
                    if progress || prefilled_here || !tokens.is_empty() || position > permitted {
                        return Err("progress exceeds permitted prefix/order".into());
                    }
                    progress = true;
                    prepared = true;
                }
                CursorObservation::Prefilled { reused, position } => {
                    if prefilled
                        || !tokens.is_empty()
                        || position != a.prompt_len
                        || position > permitted
                        || reused > a.keep
                    {
                        return Err("prefill snapshot differs".into());
                    }
                    prefilled = true;
                    prepared = true;
                    prefilled_here = true;
                }
                CursorObservation::Token(t) => {
                    if !prefilled
                        || a.emitted + tokens.len() >= a.submission.job.max_new_tokens as usize
                        || t >= self.backend.info().vocab_size
                    {
                        return Err("output prefix differs".into());
                    }
                    tokens.push(t);
                }
            }
        }
        let emitted = a.emitted + tokens.len();
        // D3: the committed prefix an advance may reach counts every token it emitted
        // (each fed one input); the prompt-side bound is the same as before.
        let permitted_out = (if a.prepared {
            a.authoritative.0
        } else {
            a.keep
        })
        .saturating_add(budget.unwrap_or(0))
        .min(a.prompt_len + emitted);
        // The history digests the batch's tokens extend (prefix lengths
        // a.digests.len() .. a.digests.len() + tokens.len() - 1).
        let mut extended = Vec::with_capacity(tokens.len());
        for &t in &tokens {
            let last = extended.last().copied().unwrap_or(*a.digests.last().unwrap());
            extended.push(digest_push(last, t));
        }
        let snapshot = |position: usize, digest: u64, old_allowed: bool| -> Result<bool, String> {
            if position > self.slots[a.slot].capacity {
                return Err("authoritative position exceeds capacity".into());
            }
            if old_allowed
                && position == self.slots[a.slot].tokens.len()
                && digest == *self.slots[a.slot].digests.last().unwrap()
            {
                return Ok(false);
            }
            let expected = a.digests.get(position).copied().or_else(|| {
                position
                    .checked_sub(a.digests.len())
                    .and_then(|i| extended.get(i).copied())
            });
            if expected != Some(digest) {
                return Err("authoritative prefix position/digest differs".into());
            }
            Ok(true)
        };
        if !tokens.is_empty() {
            // The batch's last token is not fed (its successor is not drawn yet), except
            // when the engine fed it and then stopped: an EOS draw (the EOS is no token)
            // always follows a fed token, a cancel may come before or after the feed. A
            // single-token advance never pairs a token with those stops; a multi-token one
            // (D3) does. The digest snapshot below pins the exact prefix either way.
            let unfed = a.prompt_len + emitted - 1;
            let position_ok = match &batch.boundary {
                CursorBoundary::Yield { position, .. } => *position == unfed,
                CursorBoundary::Done(d) => match d.stop {
                    StopReason::MaxNewTokens => d.position == unfed,
                    StopReason::Eos => d.position == unfed + 1,
                    StopReason::Cancelled => d.position == unfed || d.position == unfed + 1,
                },
                _ => return Err("token has no authoritative boundary".into()),
            };
            if !position_ok {
                return Err("token boundary committed position differs".into());
            }
        }
        match &batch.boundary {
            CursorBoundary::Accepted => {
                if a.accepted || !batch.observations.is_empty() || budget.is_some() || cancelling {
                    return Err("duplicate acceptance".into());
                }
            }
            CursorBoundary::Yield {
                position,
                digest,
                joint_authority,
            } => {
                if budget.is_none() || *position > permitted_out {
                    return Err("advance exceeds permitted input budget".into());
                }
                snapshot(*position, *digest, false)?;
                if let Some(next) = joint_authority {
                    if a.revision.checked_add(1) != Some(next.revision)
                        || next.position != *position
                        || next.digest != *digest
                        || *position >= self.slots[a.slot].capacity
                        || a.joint_authority
                            .is_some_and(|old| old.revision.checked_add(1) != Some(next.revision))
                    {
                        return Err("joint authority snapshot/revision differs".into());
                    }
                }
                if a.revision == u64::MAX {
                    return Err("cursor revision exhausted".into());
                }
                prepared = true;
            }
            CursorBoundary::Done(done) => {
                if !a.accepted {
                    return Err("completion before acceptance".into());
                }
                if cancelling
                    && (done.stop != StopReason::Cancelled
                        || (done.position, done.digest) != a.authoritative
                        || !batch.observations.is_empty())
                {
                    return Err("cancel changed authoritative snapshot".into());
                }
                prepared = snapshot(
                    done.position,
                    done.digest,
                    !prepared
                        && done.stop == StopReason::Cancelled
                        && batch.observations.is_empty(),
                )?;
                if prepared && !cancelling && done.position > permitted_out {
                    return Err("advance exceeds permitted input budget".into());
                }
                if done.sampling != a.sampling
                    || done.completion_tokens != emitted
                    || done.reused > a.keep
                {
                    return Err("completion sampling/count/reuse differs".into());
                }
                if done.stop != StopReason::Cancelled
                    && (!prefilled || done.position < a.prompt_len)
                {
                    return Err("completion before prefill".into());
                }
                if (done.stop == StopReason::MaxNewTokens
                    && (emitted != a.submission.job.max_new_tokens as usize
                        || done.position != a.prompt_len + emitted.saturating_sub(1)))
                    || (done.stop == StopReason::Eos && done.position != a.prompt_len + emitted)
                {
                    return Err("terminal committed prefix differs".into());
                }
                if self.slots[a.slot].version == u64::MAX {
                    return Err("slot version exhausted".into());
                }
            }
            CursorBoundary::Rejected {
                terminal,
                snapshot: reported,
                ..
            } => {
                if !batch.observations.is_empty()
                    || (*terminal && !a.accepted)
                    || (!*terminal && a.accepted)
                    || (*terminal && *reported != Some(a.authoritative))
                {
                    return Err("rejection phase/snapshot differs".into());
                }
                if prepared && self.slots[a.slot].version == u64::MAX {
                    return Err("slot version exhausted".into());
                }
            }
        }
        Ok(prepared)
    }
    // Validate + apply without request-scoped containment (tests drive batches directly).
    #[cfg(test)]
    fn apply(
        &mut self,
        id: &str,
        batch: CursorBatch,
        cancelling_operation: bool,
        input_budget: Option<usize>,
    ) -> Result<(), String> {
        let prepared = self.validate_batch(id, &batch, cancelling_operation, input_budget)?;
        self.apply_validated(id, batch, prepared)
    }
    fn apply_validated(
        &mut self,
        id: &str,
        batch: CursorBatch,
        prepared: bool,
    ) -> Result<(), String> {
        let a = self.active.get_mut(id).unwrap();
        let mut events = vec![];
        for observation in batch.observations {
            match observation {
                CursorObservation::Progress { .. } => {
                    a.prepared = true;
                }
                CursorObservation::Prefilled { reused, .. } => {
                    a.prepared = true;
                    a.prefilled = true;
                    a.prefilled_at = Some(Instant::now());
                    events.push(JobEvent::Prefilled {
                        reused,
                        prefill_ms: a.started.elapsed().as_millis() as u64,
                    });
                }
                CursorObservation::Token(token) => {
                    a.submission.job.prompt.push(token);
                    a.digests
                        .push(digest_push(*a.digests.last().unwrap(), token));
                    a.emitted += 1;
                    events.push(JobEvent::Token(token));
                }
            }
        }
        match batch.boundary {
            CursorBoundary::Accepted => {
                a.accepted = true;
            }
            CursorBoundary::Yield {
                position,
                digest,
                joint_authority,
            } => {
                a.prepared = true;
                a.authoritative = (position, digest);
                a.joint_authority = joint_authority;
                a.revision += 1;
                a.ready_since = joint_authority.map(|_| Instant::now());
                if a.cancel.is_none() && !a.submission.output.cancelled() {
                    for event in events {
                        a.submission.output.send(event);
                    }
                }
            }
            CursorBoundary::Done(done) => {
                let mut a = self.release(id);
                if a.cancel.is_none() && !a.submission.output.cancelled() {
                    for event in events {
                        a.submission.output.send(event);
                    }
                }
                if prepared {
                    self.commit_prefix(&mut a, done.position)?;
                }
                if let Some(at) = a.prefilled_at {
                    let prefill_s = at.duration_since(a.started).as_secs_f64();
                    if prefill_s > 0.0 {
                        self.stats.last_prefill_tokens_per_s =
                            a.prompt_len.saturating_sub(done.reused) as f64 / prefill_s;
                    }
                    let decode_s = at.elapsed().as_secs_f64();
                    if decode_s > 0.0 && a.emitted > 1 {
                        self.stats.last_decode_tokens_per_s = (a.emitted - 1) as f64 / decode_s;
                    }
                }
                self.stats.completed += 1;
                self.stats.generated_tokens += a.emitted as u64;
                self.stats.cached_tokens += done.reused as u64;
                self.stats.prefilled_tokens += a.prompt_len.saturating_sub(done.reused) as u64;
                if done.stop == StopReason::Cancelled {
                    self.stats.cancelled += 1;
                }
                if let Some((_, reason)) = a.cancel {
                    a.submission.output.finish(JobEvent::Failed(reason));
                } else if a.submission.output.cancelled() {
                    a.submission.output.finish(JobEvent::Failed(
                        "response receiver dropped or output bound exceeded".into(),
                    ));
                } else {
                    a.submission.output.finish(JobEvent::Finished {
                        stop: done.stop,
                        completion_tokens: a.emitted,
                        reused: done.reused,
                        stats: None,
                    });
                }
            }

            CursorBoundary::Rejected { message, .. } => {
                let mut a = self.release(id);
                if a.source_live && !a.prepared && message == LIVE_FORK_REFUSED {
                    // A backend without live forks refuses the begin (KV6):
                    // the request waits for its owner as before, and live
                    // forks stay off. Its next Scheduled replaces this plan.
                    eprintln!("[mirage] backend refused a live fork ({message}): live forks are off until restart");
                    self.live_forks = false;
                    self.stats.requests -= 1;
                    self.stats.prompt_tokens -= a.prompt_len as u64;
                    self.stats.forks -= 1;
                    if !a.sampling.is_greedy() {
                        self.stats.sampled -= 1;
                    }
                    let group = a.owner.group.clone();
                    self.pending.push_front(Pending {
                        submission: a.submission,
                        owner: a.owner,
                    });
                    if !self.waiting_groups.contains(&group) {
                        self.waiting_groups.push_back(group);
                    }
                    return Ok(());
                }
                if a.prepared {
                    let position = a.authoritative.0;
                    self.commit_prefix(&mut a, position)?;
                }
                a.submission.output.finish(JobEvent::Failed(message));
                self.stats.failed += 1;
            }
        }
        Ok(())
    }
    // One request's batch failed validation: the backend's slot history is unknown to the
    // frontend. Drop that slot's cache (the next begin keeps 0 and resets it), fail the
    // request, and end its live cursor with a cancel whose result commits nothing. Other
    // requests and admission continue.
    fn desync_request(&mut self, id: &str, batch: &CursorBatch, error: String) -> Result<(), String> {
        let message = format!("request desynchronized from the backend: {error}");
        let slot = self.active[id].slot;
        let s = &mut self.slots[slot];
        s.tokens.clear();
        s.digests = vec![DIGEST_SEED];
        s.owner = None;
        s.valid = false;
        self.stats.desyncs += 1;
        if self.stats.desyncs >= REQUEST_DESYNC_LIMIT {
            // A backend that keeps disagreeing is not trusted with the other slots either.
            return Err(format!("{message} ({REQUEST_DESYNC_LIMIT} desynchronized requests)"));
        }
        match batch.boundary {
            CursorBoundary::Done(_) | CursorBoundary::Rejected { .. } => {
                let a = self.release(id);
                self.stats.failed += 1;
                a.submission.output.finish(JobEvent::Failed(message));
            }
            CursorBoundary::Accepted | CursorBoundary::Yield { .. } => {
                let a = self.active.get_mut(id).unwrap();
                a.untrusted = true;
                a.joint_authority = None;
                a.cancel(&message);
            }
        }
        self.publish();
        Ok(())
    }
    fn commit_prefix(&mut self, a: &mut Active, position: usize) -> Result<(), String> {
        a.submission.job.prompt.truncate(position);
        a.digests.truncate(position + 1);
        let slot = &mut self.slots[a.slot];
        slot.tokens = std::mem::take(&mut a.submission.job.prompt);
        slot.digests = std::mem::take(&mut a.digests);
        slot.valid = true;
        slot.owner = Some(a.owner.clone());
        slot.version = slot
            .version
            .checked_add(1)
            .ok_or("slot version exhausted")?;
        self.tick += 1;
        slot.last_used = self.tick;
        slot.used_at = Instant::now();
        Ok(())
    }
    fn fail(&mut self, message: String) {
        self.backend.cursor_backend().unwrap().fail(message.clone());
        self.rx.close();
        self.stats.failed += (self.pending.len() + self.active.len()) as u64;
        while let Ok(s) = self.rx.try_recv() {
            self.stats.failed += 1;
            s.output.finish(JobEvent::Failed(message.clone()));
        }
        for p in self.pending.drain(..) {
            p.submission
                .output
                .finish(JobEvent::Failed(message.clone()));
        }
        for (_, a) in self.active.drain() {
            a.submission
                .output
                .finish(JobEvent::Failed(message.clone()));
        }
        for slot in &mut self.slots {
            slot.tokens.clear();
            slot.digests = vec![DIGEST_SEED];
            slot.owner = None;
            slot.valid = false;
            slot.writer = false;
            slot.readers = 0;
        }
        self.stats.desyncs += 1;
        self.publish();
        self.snapshot.lock().unwrap().failure = Some(message);
    }
    fn dispatch_context(&self, command: &CursorCommand) -> DispatchContext {
        let a = &self.active[command.request_id()];
        let input_budget = match command {
            CursorCommand::Advance {
                max_input_tokens, ..
            }
            | CursorCommand::Prepare {
                max_input_tokens, ..
            } => Some(*max_input_tokens),
            _ => None,
        };
        DispatchContext {
            preparing: matches!(command, CursorCommand::Prepare { .. }),
            cancelling: matches!(command, CursorCommand::Cancel { .. }),
            input_budget,
            prefill: input_budget.is_some()
                && a.prefill_work()
                && !(self.independent_prefill_turns() && a.cached_first_step()),
            contended: self.contended(),
            prepared: a.prepared,
            position: a.authoritative.0,
            prefill_target: if a.prefilled {
                a.prompt_len.saturating_add(a.emitted).saturating_sub(1)
            } else {
                a.prompt_len
            },
            cancelled: a.cancel.is_some() || a.submission.output.cancelled(),
        }
    }
    fn apply_exchange(
        &mut self,
        id: &str,
        batch: CursorBatch,
        context: DispatchContext,
        elapsed: Duration,
    ) -> Result<(), String> {
        if context.preparing {
            batch.validate_preparation()?;
        }
        // Borrow facts before apply can release an Active. Only a validated
        // nonterminal, token-free committed delta can train the estimator.
        let contended_max = self
            .prefill_budgeter
            .as_ref()
            .map_or(0, |budgeter| budgeter.status().contended_max_tokens);
        let rows = if self.prefill_budgeter.is_some()
            && context.prefill
            && context.contended
            && context.prepared
            && !context.cancelled
            && self
                .active
                .get(id)
                .is_some_and(|a| a.cancel.is_none() && !a.submission.output.cancelled())
            && !batch.observations.iter().any(|o| {
                matches!(
                    o,
                    CursorObservation::Token(_) | CursorObservation::Prefilled { .. }
                )
            }) {
            match &batch.boundary {
                CursorBoundary::Yield { position, .. } if *position < context.prefill_target => {
                    position.checked_sub(context.position).filter(|rows| {
                        *rows > 0
                            && *rows <= context.input_budget.unwrap_or(0)
                            && *rows <= contended_max
                    })
                }
                _ => None,
            }
        } else {
            None
        };
        // A batch that is well addressed (this request, its slot) but whose content fails
        // validation desynchronizes that request only; anything else fails closed.
        let prepared =
            match self.validate_batch(id, &batch, context.cancelling, context.input_budget) {
                Ok(prepared) => prepared,
                Err(error)
                    if self
                        .active
                        .get(id)
                        .is_some_and(|a| batch.request_id == id && batch.slot == a.slot) =>
                {
                    return self.desync_request(id, &batch, error);
                }
                Err(error) => return Err(error),
            };
        self.apply_validated(id, batch, prepared)?;
        if let Some(rows) = rows {
            self.prefill_budgeter
                .as_mut()
                .unwrap()
                .observe(elapsed, rows)?;
        }
        Ok(())
    }
    async fn run(mut self) {
        let mut failure = self.backend.cursor_backend().unwrap().failure_signal();
        loop {
            // Subscribe before checking the sticky state, so failure before or
            // during idle-wait registration cannot lose its only wakeup.
            if *failure.borrow() {
                self.fail(
                    self.backend
                        .failure()
                        .unwrap_or_else(|| "cursor backend closed".into()),
                );
                return;
            }
            while let Ok(s) = self.rx.try_recv() {
                self.receive(s);
            }
            if let Err(error) = self.expire() {
                self.fail(error);
                return;
            }
            if self.closed {
                for a in self.active.values_mut() {
                    a.cancel("engine closed");
                }
            }
            self.publish();
            let command = self.next_command();
            self.publish();
            let Some(command) = command else {
                if self.closed {
                    return;
                }
                // Pacing wakes only idle dispatch. Never poll an expired pacing
                // timer in the select that owns a pinned physical exchange.
                let Some(deadline) = self.idle_deadline() else {
                    continue;
                };
                let notify = self.notify.clone();
                tokio::select! {
                    changed=failure.changed()=>{
                        if changed.is_err() {
                            self.fail(self.backend.failure().unwrap_or_else(|| "cursor failure signal closed".into()));
                            return;
                        }
                    },
                    s=self.rx.recv()=>match s { Some(s)=>self.receive(s),None=>self.closed=true },
                    _=notify.notified()=>{}, _=tokio::time::sleep_until(deadline)=>{},
                }
                continue;
            };
            let id = command.request_id().to_string();
            let context = self.dispatch_context(&command);
            let joint = self.form_joint(&command);
            let exchange_started = Instant::now();
            let backend = self.backend.clone();
            let exchange = async {
                let cursor = backend.cursor_backend().unwrap();
                if let Some((joint_command, _)) = &joint {
                    cursor.exchange_joint(joint_command.clone()).await
                } else {
                    cursor
                        .exchange(command)
                        .await
                        .map(|batch| JointCursorBatch { rows: vec![batch] })
                }
            };
            tokio::pin!(exchange);
            // No operation timeout here: the transport owns it. Notifications
            // and deadlines are processed while retaining this exact future.
            let result = loop {
                let deadline = self.deadline();
                let notify = self.notify.clone();
                tokio::select! {
                    result=&mut exchange=>break result,
                    s=self.rx.recv(),if !self.closed=>match s { Some(s)=>self.receive(s),None=>self.closed=true },
                    _=notify.notified()=>{}, _=tokio::time::sleep_until(deadline)=>{},
                }
                if let Err(error) = self.expire() {
                    self.fail(error);
                    return;
                }
                self.publish();
            };
            if let Err(error) = self.expire() {
                self.fail(error);
                return;
            }
            let completed = Instant::now();
            let elapsed = completed.duration_since(exchange_started);
            let result = result.and_then(|mut batch| {
                if let Some((command, contexts)) = &joint {
                    self.apply_joint(command, batch, contexts, elapsed)
                } else if batch.rows.len() == 1 {
                    self.apply_exchange(&id, batch.rows.remove(0), context, elapsed)
                } else {
                    Err("scalar batch extent differs".into())
                }
            });
            match result {
                Ok(()) => {
                    // Charge once per actual successful prefill exchange, even
                    // if it emitted cached tokens or finished/released its owner.
                    if joint.as_ref().map_or(context.prefill, |(_, contexts)| {
                        contexts.iter().any(|context| context.prefill)
                    }) {
                        // Replace the latest reservation even when scalar work
                        // is absent now: admission can make it runnable next.
                        // Cold-only turns bypass this timestamp at dispatch.
                        match prefill_ready_at(completed, elapsed, self.config.prefill_duty_percent)
                        {
                            Ok(at) => self.next_prefill_at = at,
                            Err(error) => {
                                self.fail(error);
                                return;
                            }
                        }
                    }
                }
                Err(error) => {
                    self.fail(error);
                    return;
                }
            }
        }
    }
}
#[cfg(test)]
mod tests;
