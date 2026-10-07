//! Deterministic mock of a sessionful token backend.
//!
//! [`MockCore`] implements the backend side of protocol v2 exactly as the C++
//! `SessionEngine` does: per-slot committed histories, digest-checked `keep`,
//! rollback by truncation or by reset+replay, state-only prefill of the
//! appended suffix, "decode" from a script, EOS/max/cancel stops, and the
//! committed-history accounting reported in `done`. Sampling parameters are
//! accepted (unless `MockConfig::sampling` is off), recorded and echoed in
//! `done`; the script still decides the tokens. With `checkpoints` it also
//! emulates the M8 checkpoint store of the real backends: exact rollback
//! restores the largest checkpoint at or below `keep` and replays the rest, so
//! `done.reused` is what a real backend reports. It backs the engine unit
//! tests, `MIRAGE_BACKEND=mock` and the `mirage-mock-backend` stdio binary.
//!
//! [`profile`] gives the readiness of a card's real backend:
//! `MIRAGE_MOCK_PROFILE=v41-serve` (default for DeepSeek-V4.1: the target
//! `v41_serve --serve-session` with its default main + 3 side slots, slots
//! [1048576, 131072, 131072, 131072], exact rollback with checkpoints, prefill chunk 32768,
//! sampling, rollback points),
//! `v41-serve-s1` (its first stage: one 512-position slot, recompute, scalar
//! prefill, greedy only), `v4-0731-serve` (default for V4-0731: the M8b
//! `--serve-session`, [131072, 32768], exact, chunk 16384, sampling, rollback
//! points) and `plain` (one 131072 slot, recompute). `MIRAGE_MOCK_*` variables
//! override single fields. `MIRAGE_MOCK_STATS=1` makes every `done` carry
//! per-request statistics shaped like the V4.1 backend's ([`expert_stats`]).

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use deepseek_recipe_core::messages::ToolCall;
use serde_json::{Value, json};
use tokio::sync::mpsc;

use crate::engine::{
    BackendEvent, BackendInfo, BackendRequest, BackendRun, Rollback, Sampling, SessionBackend,
    StopReason, digest,
};
use crate::model_card::{Encoder, ModelCard};

/// Completion tokens (without EOS) for a full prompt history.
pub type Script = Arc<dyn Fn(&[u32]) -> Vec<u32> + Send + Sync>;

pub fn fixed_script(tokens: Vec<u32>) -> Script {
    Arc::new(move |_| tokens.clone())
}

#[derive(Clone, Debug)]
pub struct MockConfig {
    pub model: String,
    pub vocab_size: u32,
    pub slots: Vec<usize>,
    pub rollback: Rollback,
    /// Reported in `backend_ready` (the mock prefills token by token).
    pub prefill_chunk: usize,
    pub prefill_delay: Duration,
    pub decode_delay: Duration,
    /// Advertise and accept sampling parameters.
    pub sampling: bool,
    /// Advertise `rollback_points` (taken as checkpoints when emulated).
    pub rollback_points: bool,
    /// Exact rollback restores the largest multiple of this below `keep` and
    /// replays the rest (0 = off).
    pub rollback_granularity: usize,
    /// M8 checkpoint emulation (exact rollback only; 0 = off): at most this
    /// many checkpoints for the main slot and `aux_checkpoints` for the
    /// others, taken at the turn point (the history before a request's final
    /// prompt token), at `rollback_points` and at multiples of
    /// `checkpoint_interval`.
    pub checkpoints: usize,
    pub aux_checkpoints: usize,
    pub checkpoint_interval: usize,
    /// Newest shared-prefix checkpoints kept out of eviction.
    pub shared_keep: usize,
    /// Advertise `fork` (`generate.fork_from` is accepted either way, as
    /// the C++ engine does): the target starts from the source's best
    /// checkpoint at or below `keep` (emulation), its exact prefix (exact
    /// rollback without emulation) or nothing (recompute).
    pub fork: bool,
    /// Every `done` carries [`expert_stats`] (`MIRAGE_MOCK_STATS=1`).
    pub expert_stats: bool,
}

impl Default for MockConfig {
    fn default() -> Self {
        Self {
            model: "mirage/mock".into(),
            vocab_size: 129_280,
            slots: vec![4096],
            rollback: Rollback::Recompute,
            prefill_chunk: 1,
            prefill_delay: Duration::ZERO,
            decode_delay: Duration::ZERO,
            sampling: true,
            rollback_points: false,
            rollback_granularity: 0,
            checkpoints: 0,
            aux_checkpoints: 0,
            checkpoint_interval: 0,
            shared_keep: 2,
            fork: false,
            expert_stats: false,
        }
    }
}

/// The `done.stats` object of a V4.1 TP2 backend (both ranks; `request` =
/// this request, `total` = since the backend started), for
/// `MIRAGE_MOCK_STATS=1`: per generated token 40 decode sets of 3 owned
/// routes on each rank, one miss of one 18,800,640-byte Block at 1.8 ms.
pub fn expert_stats(generated: u64, total_generated: u64) -> Value {
    let rank = |tokens: u64| {
        json!({
            "decode": {"sets": 40 * tokens, "lookups": 120 * tokens, "hits": 119 * tokens,
                       "ring_hits": 0, "inflight": 0, "misses": tokens,
                       "miss_bytes": tokens * 18_800_640, "waits": tokens,
                       "stall_ns": tokens * 1_800_000},
            "prefill": {"lookups": 0, "cache_hits": 0, "ready": 0, "inflight": 0, "on_demand": 0,
                        "waits": 0, "stall_ns": 0, "prefetched": 0, "reads": 0, "bytes": 0},
            "prewarm": {"reads": 0, "bytes": 0},
            "io": {"reads": tokens, "bytes": tokens * 18_800_640, "failures": 0,
                   "busy_ns": tokens * 1_800_000, "bulk_busy_ns": 0},
            "limiter": {"pauses": 0, "paused_ns": 0, "throttled_ns": 0},
            "churn": {"evictions": tokens, "promotions": 0, "ring_recycles": 0, "ring_steals": 0}
        })
    };
    json!({"expert_store": {
        "request": [rank(generated), rank(generated)],
        "total": [rank(total_generated), rank(total_generated)]
    }})
}

/// The readiness of a real backend, by profile name (see the module docs).
pub fn profile(name: &str, card: &ModelCard) -> Result<MockConfig, String> {
    let base = MockConfig {
        model: card.backend_model.to_string(),
        vocab_size: card.vocab_size,
        ..MockConfig::default()
    };
    let checkpointed = |slots: Vec<usize>, prefill_chunk: usize| MockConfig {
        slots,
        rollback: Rollback::Exact,
        prefill_chunk,
        sampling: true,
        rollback_points: true,
        checkpoints: 8,
        aux_checkpoints: 4,
        checkpoint_interval: 8192,
        fork: true,
        ..base.clone()
    };
    Ok(match name {
        // The main slot (the plan's max_positions, 1M) + MIRAGE_V41_SIDE_SLOTS
        // (default 3) side slots of MIRAGE_V41_AUX_POSITIONS (default 131072).
        "v41-serve" => checkpointed(vec![1_048_576, 131_072, 131_072, 131_072], 32_768),
        "v41-serve-s1" => MockConfig {
            slots: vec![512],
            sampling: false,
            ..base
        },
        "v4-0731-serve" => checkpointed(vec![131_072, 32_768], 16_384),
        "plain" => MockConfig {
            slots: vec![131_072],
            ..base
        },
        other => return Err(format!("unknown MIRAGE_MOCK_PROFILE {other}")),
    })
}

/// The default profile of a card's backend.
pub fn default_profile(card: &ModelCard) -> &'static str {
    match card.encoder {
        Encoder::Dsv41 => "v41-serve",
        Encoder::Dsv4 => "v4-0731-serve",
    }
}

/// Mock configuration: `MIRAGE_MOCK_PROFILE` (default: the card's backend)
/// with overrides from `MIRAGE_MOCK_SLOTS` (comma list), `MIRAGE_MOCK_ROLLBACK`
/// (`recompute|exact`), `MIRAGE_MOCK_PREFILL_CHUNK`, `MIRAGE_MOCK_PREFILL_US`,
/// `MIRAGE_MOCK_DECODE_MS`, `MIRAGE_MOCK_SAMPLING` (`0|1`),
/// `MIRAGE_MOCK_ROLLBACK_POINTS` (`0|1`), `MIRAGE_MOCK_FORK` (`0|1`), `MIRAGE_MOCK_CHECKPOINTS`,
/// `MIRAGE_MOCK_AUX_CHECKPOINTS`, `MIRAGE_MOCK_CHECKPOINT_INTERVAL`,
/// `MIRAGE_MOCK_ROLLBACK_GRANULARITY`, `MIRAGE_MOCK_MODEL` and
/// `MIRAGE_MOCK_STATS` (`0|1`).
pub fn config_from_env(card: &ModelCard) -> Result<MockConfig, String> {
    let name = std::env::var("MIRAGE_MOCK_PROFILE")
        .ok()
        .filter(|value| !value.trim().is_empty())
        .unwrap_or_else(|| default_profile(card).to_string());
    let mut config = profile(name.trim(), card)?;
    let number = |name: &str| -> Result<Option<u64>, String> {
        match std::env::var(name) {
            Ok(value) if !value.trim().is_empty() => value
                .trim()
                .parse()
                .map(Some)
                .map_err(|_| format!("{name} is invalid: {value}")),
            _ => Ok(None),
        }
    };
    let flag = |name: &str| std::env::var(name).ok().map(|value| value.trim() != "0");
    if let Ok(list) = std::env::var("MIRAGE_MOCK_SLOTS") {
        if !list.trim().is_empty() {
            config.slots = list
                .split(',')
                .map(|item| {
                    item.trim()
                        .parse::<usize>()
                        .ok()
                        .filter(|&capacity| capacity > 1)
                        .ok_or_else(|| format!("MIRAGE_MOCK_SLOTS is invalid: {list}"))
                })
                .collect::<Result<Vec<_>, _>>()?;
        }
    }
    match std::env::var("MIRAGE_MOCK_ROLLBACK").as_deref() {
        Ok("exact") => config.rollback = Rollback::Exact,
        Ok("recompute") => config.rollback = Rollback::Recompute,
        Ok("") | Err(_) => {}
        Ok(other) => return Err(format!("MIRAGE_MOCK_ROLLBACK must be recompute|exact, not {other}")),
    }
    if let Ok(model) = std::env::var("MIRAGE_MOCK_MODEL") {
        if !model.trim().is_empty() {
            config.model = model;
        }
    }
    if let Some(chunk) = number("MIRAGE_MOCK_PREFILL_CHUNK")? {
        config.prefill_chunk = (chunk as usize).max(1);
    }
    if let Some(us) = number("MIRAGE_MOCK_PREFILL_US")? {
        config.prefill_delay = Duration::from_micros(us);
    }
    if let Some(ms) = number("MIRAGE_MOCK_DECODE_MS")? {
        config.decode_delay = Duration::from_millis(ms);
    }
    if let Some(sampling) = flag("MIRAGE_MOCK_SAMPLING") {
        config.sampling = sampling;
    }
    if let Some(fork) = flag("MIRAGE_MOCK_FORK") {
        config.fork = fork;
    }
    if let Some(points) = flag("MIRAGE_MOCK_ROLLBACK_POINTS") {
        config.rollback_points = points;
    }
    if let Some(value) = number("MIRAGE_MOCK_CHECKPOINTS")? {
        config.checkpoints = value as usize;
    }
    if let Some(value) = number("MIRAGE_MOCK_AUX_CHECKPOINTS")? {
        config.aux_checkpoints = value as usize;
    }
    if let Some(value) = number("MIRAGE_MOCK_CHECKPOINT_INTERVAL")? {
        config.checkpoint_interval = value as usize;
    }
    if let Some(value) = number("MIRAGE_MOCK_ROLLBACK_GRANULARITY")? {
        config.rollback_granularity = value as usize;
    }
    if let Some(stats) = flag("MIRAGE_MOCK_STATS") {
        config.expert_stats = stats;
    }
    Ok(config)
}

#[derive(Clone, Debug, Default)]
pub struct MockStats {
    pub requests: usize,
    pub request_ids: Vec<String>,
    pub keeps: Vec<usize>,
    pub appended: Vec<usize>,
    pub resets: usize,
    pub truncations: usize,
    /// Kept tokens computed again (recompute resets and checkpoint replays).
    pub recomputed_tokens: usize,
    pub prefilled_tokens: usize,
    pub cancels: usize,
    pub digest_mismatches: usize,
    /// Full prompt history seen at the start of each decode.
    pub prompts: Vec<Vec<u32>>,
    /// Sampling parameters of each request (`None` = greedy).
    pub samplings: Vec<Option<Sampling>>,
    /// Rollback points of each request.
    pub rollback_points: Vec<Vec<usize>>,
    /// Checkpoint restores: (slot, keep, restored position).
    pub restores: Vec<(usize, usize, usize)>,
    /// Forks: (target, source, keep, restored position).
    pub forks: Vec<(usize, usize, usize, usize)>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Checkpoint {
    position: usize,
    shared: bool,
    /// Creation order (M8 protects the newest by creation, not position).
    sequence: u64,
}

pub struct MockCore {
    config: MockConfig,
    script: Script,
    slots: Vec<Vec<u32>>,
    checkpoints: Vec<Vec<Checkpoint>>,
    sequence: u64,
    stats: Arc<Mutex<MockStats>>,
    /// Tokens generated since start ([`expert_stats`] totals).
    generated_total: u64,
}

impl MockCore {
    pub fn new(config: MockConfig, script: Script) -> Self {
        Self {
            slots: vec![Vec::new(); config.slots.len()],
            checkpoints: vec![Vec::new(); config.slots.len()],
            sequence: 0,
            config,
            script,
            stats: Arc::new(Mutex::new(MockStats::default())),
            generated_total: 0,
        }
    }

    pub fn info(&self) -> BackendInfo {
        BackendInfo {
            model: self.config.model.clone(),
            vocab_size: self.config.vocab_size,
            slots: self.config.slots.clone(),
            rollback: self.config.rollback,
            prefill_chunk: self.config.prefill_chunk.max(1),
            sampling: self.config.sampling,
            rollback_points: self.config.rollback_points,
            fork: self.config.fork,
            provenance: None,
        }
    }

    pub fn stats(&self) -> Arc<Mutex<MockStats>> {
        self.stats.clone()
    }

    /// Test hook: change the committed history without telling the engine.
    pub fn corrupt_slot(&mut self, slot: usize) {
        if let Some(first) = self.slots[slot].first_mut() {
            *first ^= 1;
        }
    }

    pub fn history(&self, slot: usize) -> &[u32] {
        &self.slots[slot]
    }

    /// Checkpoint positions of a slot (emulation).
    pub fn checkpoint_positions(&self, slot: usize) -> Vec<usize> {
        self.checkpoints[slot].iter().map(|c| c.position).collect()
    }

    fn emulates_checkpoints(&self) -> bool {
        self.config.rollback == Rollback::Exact && self.config.checkpoints > 0
    }

    fn sleep(delay: Duration) {
        if !delay.is_zero() {
            std::thread::sleep(delay);
        }
    }

    fn fail(&mut self, slot: usize, message: &str, emit: &mut dyn FnMut(BackendEvent)) {
        self.slots[slot].clear();
        self.checkpoints[slot].clear();
        emit(BackendEvent::Error {
            message: message.into(),
        });
    }

    /// Take the checkpoints a run from `start` to the current history length
    /// passed, then evict down to the slot's budget (M8/M8b
    /// `SessionStates::evict`: the two newest and the `shared_keep` newest
    /// shared-prefix checkpoints, by creation, stay; among the rest the one
    /// closest to its predecessor goes; if all are protected, only the newest).
    fn take_checkpoints(&mut self, slot: usize, start: usize, turn: Option<usize>, hints: &[usize]) {
        let end = self.slots[slot].len();
        let interval = self.config.checkpoint_interval;
        let limit = if slot == 0 {
            self.config.checkpoints
        } else {
            self.config.aux_checkpoints
        };
        let list = &mut self.checkpoints[slot];
        let sequence = &mut self.sequence;
        // The run passes the wanted positions in order (the real store splits
        // prefill chunks there), so checkpoints are created in position order.
        let mut wanted: Vec<(usize, bool)> = hints.iter().filter(|&&p| p >= start).map(|&p| (p, true)).collect();
        if let Some(turn) = turn.filter(|&turn| turn >= start) {
            wanted.push((turn, false));
        }
        if interval > 0 {
            let mut multiple = (start / interval + 1) * interval;
            while multiple <= end {
                wanted.push((multiple, false));
                multiple += interval;
            }
        }
        wanted.sort_unstable();
        for (position, shared) in wanted {
            if position == 0 || position > end {
                continue;
            }
            match list.iter_mut().find(|c| c.position == position) {
                Some(existing) => existing.shared |= shared,
                None => {
                    *sequence += 1;
                    list.push(Checkpoint { position, shared, sequence: *sequence });
                }
            }
        }
        list.sort_by_key(|c| c.position);
        let newest = |list: &[Checkpoint], shared_only: bool, count: usize| {
            let mut sequences: Vec<u64> = list
                .iter()
                .filter(|c| !shared_only || c.shared)
                .map(|c| c.sequence)
                .collect();
            sequences.sort_unstable_by(|a, b| b.cmp(a));
            sequences.truncate(count);
            sequences
        };
        while list.len() > limit.max(1) {
            let count = list.len();
            let mut keep = newest(list, false, 2);
            keep.extend(newest(list, true, self.config.shared_keep));
            let mut protected: Vec<bool> = list.iter().map(|c| keep.contains(&c.sequence)).collect();
            if protected.iter().all(|&flag| flag) {
                let only = newest(list, false, 1);
                protected = list.iter().map(|c| only.contains(&c.sequence)).collect();
            }
            let drop = (0..count)
                .filter(|&index| !protected[index])
                .min_by_key(|&index| list[index].position - if index == 0 { 0 } else { list[index - 1].position })
                .expect("an unprotected checkpoint");
            list.remove(drop);
        }
    }

    /// Execute one generate request; `emit` receives every event in order and
    /// the last event is always `Done` or `Error`.
    pub fn generate(
        &mut self,
        request: &BackendRequest,
        cancel: &AtomicBool,
        emit: &mut dyn FnMut(BackendEvent),
    ) {
        let mut stats = self.stats.lock().expect("mock stats");
        stats.requests += 1;
        stats.request_ids.push(request.request_id.clone());
        stats.keeps.push(request.keep);
        stats.appended.push(request.append.len());
        stats.samplings.push(request.sampling);
        stats.rollback_points.push(request.rollback_points.clone());
        drop(stats);
        let sampling = request.sampling;
        let slot = request.slot;
        let Some(capacity) = self.config.slots.get(slot).copied() else {
            emit(BackendEvent::Error {
                message: "slot does not exist".into(),
            });
            return;
        };
        if sampling.is_some_and(|value| !value.is_greedy()) && !self.config.sampling {
            return self.fail(slot, "sampling is not supported by this model", emit);
        }
        // A fork: the kept prefix is the source slot's, which replaces this
        // slot's history (checked like `keep` below, against the source).
        let kept_from = request.fork_from.unwrap_or(slot);
        if kept_from >= self.slots.len() || (request.fork_from.is_some() && kept_from == slot) {
            return self.fail(slot, "fork_from slot differs", emit);
        }
        if request.keep > self.slots[kept_from].len()
            || digest(&self.slots[kept_from][..request.keep]) != request.keep_digest
        {
            self.stats.lock().expect("mock stats").digest_mismatches += 1;
            return self.fail(slot, "kept history digest differs", emit);
        }
        let mut forked_reuse = None;
        if let Some(source) = request.fork_from {
            if request.keep + request.append.len() + request.max_new_tokens as usize > capacity + 1 {
                return self.fail(slot, "request exceeds slot capacity or is empty", emit);
            }
            let checkpoint = self.checkpoints[source]
                .iter()
                .filter(|c| c.position <= request.keep)
                .max_by_key(|c| c.position)
                .copied();
            self.slots[slot] = self.slots[source][..request.keep].to_vec();
            self.checkpoints[slot].clear();
            let restored = match checkpoint {
                Some(checkpoint) if self.emulates_checkpoints() => {
                    self.sequence += 1;
                    self.checkpoints[slot].push(Checkpoint {
                        sequence: self.sequence,
                        ..checkpoint
                    });
                    checkpoint.position
                }
                _ if self.emulates_checkpoints() => 0,
                _ if self.config.rollback == Rollback::Exact => request.keep,
                _ => 0,
            };
            let mut stats = self.stats.lock().expect("mock stats");
            stats.forks.push((slot, source, request.keep, restored));
            stats.recomputed_tokens += request.keep - restored;
            drop(stats);
            for _ in restored..request.keep {
                Self::sleep(self.config.prefill_delay);
            }
            forked_reuse = Some(restored);
        }
        let history_len = self.slots[slot].len();
        let forwards = request.keep + request.append.len() + request.max_new_tokens as usize;
        if request.append.is_empty() || request.max_new_tokens == 0 || forwards > capacity + 1 {
            return self.fail(slot, "request exceeds slot capacity or is empty", emit);
        }
        let vocab = self.config.vocab_size;
        if request
            .append
            .iter()
            .chain(&request.eos_ids)
            .any(|&token| token >= vocab)
        {
            return self.fail(slot, "token is outside the vocabulary", emit);
        }
        let mut reused = forked_reuse.unwrap_or(request.keep);
        let cancel_stats = self
            .config
            .expert_stats
            .then(|| expert_stats(0, self.generated_total));
        let cancelled = |history: &Vec<u32>, reused: usize, emit: &mut dyn FnMut(BackendEvent)| {
            emit(BackendEvent::Done {
                stop: StopReason::Cancelled,
                position: history.len(),
                reused,
                digest: digest(history),
                sampling,
                stats: cancel_stats.clone(),
            });
        };
        if request.keep < history_len {
            match self.config.rollback {
                Rollback::Exact => {
                    self.slots[slot].truncate(request.keep);
                    let mut stats = self.stats.lock().expect("mock stats");
                    stats.truncations += 1;
                    if self.emulates_checkpoints() {
                        let restored = self.checkpoints[slot]
                            .iter()
                            .map(|c| c.position)
                            .filter(|&position| position <= request.keep)
                            .max()
                            .unwrap_or(0);
                        self.checkpoints[slot].retain(|c| c.position <= restored);
                        reused = restored;
                        stats.restores.push((slot, request.keep, restored));
                    } else if self.config.rollback_granularity > 0 {
                        // Restore the "checkpoint" below keep, replay the rest.
                        let granularity = self.config.rollback_granularity;
                        reused = request.keep / granularity * granularity;
                    }
                    stats.recomputed_tokens += request.keep - reused;
                    drop(stats);
                    for _ in reused..request.keep {
                        Self::sleep(self.config.prefill_delay);
                    }
                }
                Rollback::Recompute => {
                    let replay = self.slots[slot][..request.keep].to_vec();
                    self.slots[slot].clear();
                    self.checkpoints[slot].clear();
                    reused = 0;
                    self.stats.lock().expect("mock stats").resets += 1;
                    for token in replay {
                        if cancel.load(Ordering::SeqCst) {
                            self.stats.lock().expect("mock stats").cancels += 1;
                            cancelled(&self.slots[slot], reused, emit);
                            return;
                        }
                        Self::sleep(self.config.prefill_delay);
                        self.slots[slot].push(token);
                        self.stats.lock().expect("mock stats").recomputed_tokens += 1;
                    }
                }
            }
        }
        let start = reused;
        let prompt_end = request.keep + request.append.len();
        let finish_checkpoints = |core: &mut Self| {
            if core.emulates_checkpoints() {
                core.take_checkpoints(slot, start, prompt_end.checked_sub(1), &request.rollback_points);
            }
        };
        for &token in &request.append {
            if cancel.load(Ordering::SeqCst) {
                self.stats.lock().expect("mock stats").cancels += 1;
                finish_checkpoints(self);
                cancelled(&self.slots[slot], reused, emit);
                return;
            }
            Self::sleep(self.config.prefill_delay);
            self.slots[slot].push(token);
            self.stats.lock().expect("mock stats").prefilled_tokens += 1;
        }
        emit(BackendEvent::Prefilled {
            reused,
            position: self.slots[slot].len(),
        });
        let completion = (self.script)(&self.slots[slot]);
        self.stats
            .lock()
            .expect("mock stats")
            .prompts
            .push(self.slots[slot].clone());
        let eos = request.eos_ids.first().copied().unwrap_or(1);
        let mut produced = 0u32;
        let mut index = 0usize;
        let stop = loop {
            let next = completion.get(index).copied().unwrap_or(eos);
            index += 1;
            if request.eos_ids.contains(&next) {
                break StopReason::Eos;
            }
            emit(BackendEvent::Token(next));
            produced += 1;
            if produced == request.max_new_tokens {
                break StopReason::MaxNewTokens;
            }
            if cancel.load(Ordering::SeqCst) {
                self.stats.lock().expect("mock stats").cancels += 1;
                break StopReason::Cancelled;
            }
            Self::sleep(self.config.decode_delay);
            self.slots[slot].push(next);
        };
        finish_checkpoints(self);
        self.generated_total += u64::from(produced);
        let stats = self
            .config
            .expert_stats
            .then(|| expert_stats(u64::from(produced), self.generated_total));
        let history = &self.slots[slot];
        emit(BackendEvent::Done {
            stop,
            position: history.len(),
            reused,
            digest: digest(history),
            sampling,
            stats,
        });
    }
}

/// In-process [`SessionBackend`] running [`MockCore`] on a worker thread.
pub struct MockBackend {
    info: BackendInfo,
    core: Arc<Mutex<MockCore>>,
    stats: Arc<Mutex<MockStats>>,
    #[cfg(test)]
    pause: Option<Arc<MockPauseGate>>,
}

#[cfg(test)]
struct MockPauseGate {
    request_id: String,
    after_tokens: usize,
    entered: Mutex<Option<tokio::sync::oneshot::Sender<()>>>,
    cancelled: Mutex<Option<tokio::sync::oneshot::Sender<()>>>,
    release_tx: std::sync::mpsc::Sender<()>,
    release_rx: Mutex<std::sync::mpsc::Receiver<()>>,
}

#[cfg(test)]
impl MockPauseGate {
    fn wait(&self) {
        if let Some(entered) = self.entered.lock().unwrap().take() {
            let _ = entered.send(());
        }
        let _ = self.release_rx.lock().unwrap().recv();
    }

    fn cancel(&self) {
        if let Some(cancelled) = self.cancelled.lock().unwrap().take() {
            let _ = cancelled.send(());
        }
        let _ = self.release_tx.send(());
    }
}

/// Releases a paused worker on assertion failure as well as normal completion.
#[cfg(test)]
pub(crate) struct MockPause {
    pub entered: tokio::sync::oneshot::Receiver<()>,
    pub cancelled: tokio::sync::oneshot::Receiver<()>,
    release: std::sync::mpsc::Sender<()>,
}

#[cfg(test)]
impl Drop for MockPause {
    fn drop(&mut self) {
        let _ = self.release.send(());
    }
}

impl MockBackend {
    pub fn new(config: MockConfig, script: Script) -> Self {
        let core = MockCore::new(config, script);
        Self {
            info: core.info(),
            stats: core.stats(),
            core: Arc::new(Mutex::new(core)),
            #[cfg(test)]
            pause: None,
        }
    }

    pub fn stats(&self) -> Arc<Mutex<MockStats>> {
        self.stats.clone()
    }

    pub fn control(&self) -> Arc<Mutex<MockCore>> {
        self.core.clone()
    }

    /// Hold one request before generation (0) or after emitting N tokens.
    #[cfg(test)]
    pub(crate) fn pause_request(&mut self, request_id: &str, after_tokens: usize) -> MockPause {
        let (entered_tx, entered) = tokio::sync::oneshot::channel();
        let (cancelled_tx, cancelled) = tokio::sync::oneshot::channel();
        let (release, release_rx) = std::sync::mpsc::channel();
        self.pause = Some(Arc::new(MockPauseGate {
            request_id: request_id.into(),
            after_tokens,
            entered: Mutex::new(Some(entered_tx)),
            cancelled: Mutex::new(Some(cancelled_tx)),
            release_tx: release.clone(),
            release_rx: Mutex::new(release_rx),
        }));
        MockPause { entered, cancelled, release }
    }
}

impl SessionBackend for MockBackend {
    fn info(&self) -> &BackendInfo {
        &self.info
    }

    fn start(&self, request: BackendRequest) -> Result<BackendRun, String> {
        let (tx, rx) = mpsc::unbounded_channel();
        let cancel = Arc::new(AtomicBool::new(false));
        let worker_cancel = cancel.clone();
        let core = self.core.clone();
        #[cfg(test)]
        let gate = self.pause.as_ref().filter(|gate| gate.request_id == request.request_id).cloned();
        #[cfg(test)]
        let worker_gate = gate.clone();
        std::thread::Builder::new()
            .name("mirage-mock-backend".into())
            .spawn(move || {
                let mut core = core.lock().expect("mock core");
                #[cfg(test)]
                if let Some(gate) = worker_gate.as_ref().filter(|gate| gate.after_tokens == 0) {
                    gate.wait();
                }
                #[cfg(test)]
                let mut tokens = 0;
                core.generate(&request, &worker_cancel, &mut |event| {
                    #[cfg(test)]
                    let is_token = matches!(event, BackendEvent::Token(_));
                    let _ = tx.send(event);
                    #[cfg(test)]
                    if is_token {
                        tokens += 1;
                        if let Some(gate) = worker_gate.as_ref().filter(|gate| gate.after_tokens == tokens) {
                            gate.wait();
                        }
                    }
                });
            })
            .map_err(|error| format!("cannot start mock backend thread: {error}"))?;
        Ok(BackendRun {
            events: rx,
            cancel: Box::new(move || {
                cancel.store(true, Ordering::SeqCst);
                #[cfg(test)]
                if let Some(gate) = gate { gate.cancel(); }
            }),
        })
    }
}

fn encode(tokenizer: &tokenizers::Tokenizer, text: &str) -> Vec<u32> {
    tokenizer
        .encode(text, false)
        .map(|encoding| encoding.get_ids().to_vec())
        .unwrap_or_default()
}

/// Script used by `MIRAGE_BACKEND=mock` and `mirage-mock-backend`: renders a
/// reply text for the decoded prompt and tokenizes it; tool calls use the
/// card's DSML spelling.
///
/// Rules, in order: `MIRAGE_MOCK_REPLY` (verbatim, may contain DSML); a call
/// of `MIRAGE_MOCK_TOOL` (`name` or `name|{json args}`) while tools are
/// declared and the conversation holds fewer than `MIRAGE_MOCK_TOOL_TURNS`
/// (default 1) tool results; a short acknowledgement after a tool result;
/// otherwise a greeting. Thinking prompts get a one-line reasoning first.
pub fn text_script(card: &'static ModelCard, tokenizer: Arc<tokenizers::Tokenizer>) -> Script {
    let reply = std::env::var("MIRAGE_MOCK_REPLY").ok();
    let tool = std::env::var("MIRAGE_MOCK_TOOL").ok().filter(|t| !t.is_empty());
    let tool_turns = std::env::var("MIRAGE_MOCK_TOOL_TURNS")
        .ok()
        .and_then(|n| n.parse::<usize>().ok())
        .unwrap_or(1);
    Arc::new(move |prompt: &[u32]| {
        let text = tokenizer.decode(prompt, false).unwrap_or_default();
        let thinking = text.ends_with(crate::dsv41::THINK_START);
        let last_user = text
            .rsplit(crate::dsv41::USER)
            .next()
            .unwrap_or_default()
            .to_string();
        let results = text.matches("<tool_result>").count();
        let body = if let Some(reply) = &reply {
            reply.clone()
        } else if results >= tool_turns && last_user.contains("<tool_result>") {
            "The tool call completed. Mirage mock backend is done.".to_string()
        } else if let (Some(tool), true) = (&tool, text.contains("## Tools")) {
            let (name, args) = tool.split_once('|').unwrap_or((tool.as_str(), "{}"));
            let arguments = serde_json::from_str::<Value>(args)
                .ok()
                .and_then(|v| v.as_object().cloned())
                .unwrap_or_default();
            let calls = card.render_tool_calls(&[ToolCall {
                id: String::new(),
                name: name.to_string(),
                arguments: Value::Object(arguments).to_string(),
            }]);
            format!("\n\n{calls}")
        } else {
            "Hello from the Mirage mock backend.".to_string()
        };
        let full = if thinking {
            format!("Mock reasoning.{}{}", crate::dsv41::THINK_END, body)
        } else {
            body
        };
        encode(&tokenizer, &full)
    })
}

fn working_directory(text: &str) -> String {
    if let Some(start) = text.rfind("<cwd>") {
        let rest = &text[start + 5..];
        if let Some(end) = rest.find("</cwd>") {
            return rest[..end].trim().to_string();
        }
    }
    const MARK: &str = "Primary working directory: ";
    if let Some(start) = text.find(MARK) {
        let rest = &text[start + MARK.len()..];
        return rest.split_whitespace().next().unwrap_or_default().to_string();
    }
    ".".to_string()
}

fn substitute(value: &Value, cwd: &str) -> Value {
    match value {
        Value::String(text) => Value::String(text.replace("{cwd}", cwd)),
        Value::Array(items) => Value::Array(items.iter().map(|item| substitute(item, cwd)).collect()),
        Value::Object(map) => Value::Object(
            map.iter()
                .map(|(key, item)| (key.clone(), substitute(item, cwd)))
                .collect(),
        ),
        other => other.clone(),
    }
}

/// One scripted reply: `{"count": N}` = "1, 2, ..., N"; otherwise `text`
/// followed by the DSML block of `tools` (`[{"name", "args"}]`).
fn render_step(card: &ModelCard, step: &Value, cwd: &str) -> String {
    if let Some(count) = step.get("count").and_then(Value::as_u64) {
        return (1..=count).map(|i| i.to_string()).collect::<Vec<_>>().join(", ");
    }
    let mut body = step
        .get("text")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_string();
    let calls: Vec<ToolCall> = step
        .get("tools")
        .and_then(Value::as_array)
        .map(|tools| {
            tools
                .iter()
                .map(|tool| ToolCall {
                    id: String::new(),
                    name: tool
                        .get("name")
                        .and_then(Value::as_str)
                        .unwrap_or("unknown")
                        .to_string(),
                    arguments: substitute(tool.get("args").unwrap_or(&Value::Null), cwd)
                        .as_object()
                        .cloned()
                        .map(Value::Object)
                        .unwrap_or_else(|| Value::Object(Default::default()))
                        .to_string(),
                })
                .collect()
        })
        .unwrap_or_default();
    if !calls.is_empty() {
        body.push_str("\n\n");
        body.push_str(&card.render_tool_calls(&calls));
    }
    body
}

/// Scripted replies for agent end-to-end runs (`MIRAGE_MOCK_SCRIPT`, a JSON
/// file `{"tasks": {NAME: [step, ...]}, "default": step, "suggestion": step}`):
/// - the task is the last `[task:NAME]` tag in a user turn (tags in the
///   assistant's tool calls, e.g. the prompts of the subagents it spawns, do
///   not count) and the step the number of `<tool_result>` blocks after it
///   (steps past the end repeat the last one);
/// - a last user turn containing `[SUGGESTION MODE` (Claude Code's prompt
///   suggestions) gets `suggestion`;
/// - a last user turn with Claude Code's compaction instructions gets
///   `compact` (when the script has one), `{task}` in it replaced by the
///   compacted conversation's task;
/// - `{cwd}` in tool arguments becomes the working directory named in the
///   prompt (Claude Code's "Primary working directory: ...", Codex's `<cwd>`);
/// - thinking prompts get a one-line reasoning first.
pub fn task_script(card: &'static ModelCard, tokenizer: Arc<tokenizers::Tokenizer>, script: Value) -> Script {
    let fallback = serde_json::json!({"text": "Hello from the Mirage scripted mock backend."});
    Arc::new(move |prompt: &[u32]| {
        let text = tokenizer.decode(prompt, false).unwrap_or_default();
        let thinking = text.ends_with(crate::dsv41::THINK_START);
        let last_user = text.rsplit(crate::dsv41::USER).next().unwrap_or_default();
        let cwd = working_directory(&text);
        let (label, step) = if last_user.contains("[SUGGESTION MODE") {
            (
                "suggestion".to_string(),
                script.get("suggestion").cloned().unwrap_or_else(|| fallback.clone()),
            )
        } else if last_user.contains(COMPACT_MARKER) && script.get("compact").is_some() {
            // Claude Code's compaction request: the summary, with `{task}` the
            // compacted conversation's task (its last tag).
            let name: String = last_user_tag(&text)
                .map(|at| text[at + 6..].chars().take_while(|c| *c != ']').collect())
                .unwrap_or_default();
            let step = script["compact"].to_string().replace("{task}", &name);
            (format!("compact:{name}"), serde_json::from_str(&step).unwrap_or_else(|_| fallback.clone()))
        } else if let Some(at) = last_user_tag(&text) {
            let name: String = text[at + 6..].chars().take_while(|c| *c != ']').collect();
            let index = text[at..].matches("<tool_result>").count();
            let steps = script
                .get("tasks")
                .and_then(|tasks| tasks.get(&name))
                .and_then(Value::as_array)
                .cloned()
                .unwrap_or_default();
            match steps.len() {
                0 => (
                    format!("{name}?"),
                    script.get("default").cloned().unwrap_or_else(|| fallback.clone()),
                ),
                n => (format!("{name}#{}", index.min(n - 1)), steps[index.min(n - 1)].clone()),
            }
        } else {
            (
                "default".to_string(),
                script.get("default").cloned().unwrap_or_else(|| fallback.clone()),
            )
        };
        let body = render_step(card, &step, &cwd);
        let full = if thinking {
            format!("Scripted reasoning ({label}).{}{}", crate::dsv41::THINK_END, body)
        } else {
            body
        };
        eprintln!("[mock] step={label} thinking={thinking} prompt_tokens={}", prompt.len());
        encode(&tokenizer, &full)
    })
}

/// The opening of Claude Code's (2.1.x) compaction instructions.
const COMPACT_MARKER: &str = "Your task is to create a detailed summary of";

/// Byte offset of the last `[task:` inside a user turn (between a user marker
/// and the next assistant marker).
fn last_user_tag(text: &str) -> Option<usize> {
    let mut found = None;
    let mut from = 0;
    while let Some(start) = text[from..].find(crate::dsv41::USER) {
        let begin = from + start + crate::dsv41::USER.len();
        let end = text[begin..].find(crate::dsv41::ASSISTANT).map_or(text.len(), |at| begin + at);
        if let Some(at) = text[begin..end].rfind("[task:") {
            found = Some(begin + at);
        }
        from = end;
    }
    found
}

/// The mock's script from the environment: [`task_script`] when
/// `MIRAGE_MOCK_SCRIPT` names a file, else [`text_script`].
pub fn script_from_env(card: &'static ModelCard, tokenizer: Arc<tokenizers::Tokenizer>) -> Result<Script, String> {
    match std::env::var_os("MIRAGE_MOCK_SCRIPT") {
        Some(path) if !path.is_empty() => {
            let bytes = std::fs::read(&path).map_err(|error| format!("MIRAGE_MOCK_SCRIPT: {error}"))?;
            let script: Value =
                serde_json::from_slice(&bytes).map_err(|error| format!("MIRAGE_MOCK_SCRIPT: {error}"))?;
            Ok(task_script(card, tokenizer, script))
        }
        _ => Ok(text_script(card, tokenizer)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model_card::DEEPSEEK_V41_FLASH;

    fn request(keep: usize, keep_digest: u64, append: &[u32], max: u32) -> BackendRequest {
        BackendRequest {
            request_id: "r".into(),
            slot: 0,
            keep,
            keep_digest,
            append: append.to_vec(),
            eos_ids: vec![1],
            max_new_tokens: max,
            sampling: None,
            rollback_points: Vec::new(),
            fork_from: None,
        }
    }

    fn run(core: &mut MockCore, request: &BackendRequest) -> Vec<BackendEvent> {
        let mut events = Vec::new();
        core.generate(request, &AtomicBool::new(false), &mut |e| events.push(e));
        events
    }

    #[test]
    fn done_reports_committed_history_and_digest() {
        let mut core = MockCore::new(MockConfig::default(), fixed_script(vec![7, 8]));
        let events = run(&mut core, &request(0, digest(&[]), &[0, 5], 8));
        assert_eq!(
            events,
            vec![
                BackendEvent::Prefilled {
                    reused: 0,
                    position: 2
                },
                BackendEvent::Token(7),
                BackendEvent::Token(8),
                BackendEvent::Done {
                    stop: StopReason::Eos,
                    position: 4,
                    reused: 0,
                    digest: digest(&[0, 5, 7, 8]),
                    sampling: None,
                    stats: None,
                }
            ]
        );
        let events = run(&mut core, &request(4, digest(&[0, 5, 7, 8]), &[1, 9], 1));
        assert_eq!(
            events.last(),
            Some(&BackendEvent::Done {
                stop: StopReason::MaxNewTokens,
                position: 6,
                reused: 4,
                digest: digest(&[0, 5, 7, 8, 1, 9]),
                sampling: None,
                stats: None,
            })
        );
    }

    #[test]
    fn expert_stats_ride_on_done_when_enabled() {
        let config = MockConfig {
            expert_stats: true,
            ..MockConfig::default()
        };
        let mut core = MockCore::new(config, fixed_script(vec![7, 8]));
        let events = run(&mut core, &request(0, digest(&[]), &[0, 5], 8));
        let Some(BackendEvent::Done { stats: Some(stats), .. }) = events.last() else {
            panic!("done without stats: {events:?}");
        };
        assert_eq!(stats, &expert_stats(2, 2));
        let tokens = crate::expert_stats::log_tokens(stats).unwrap();
        assert_eq!(tokens, "xs0=d:240/238/2/37/3,p:0/0/0/0/0,io:0,lim:0/0 \
                           xs1=d:240/238/2/37/3,p:0/0/0/0/0,io:0,lim:0/0");
        let events = run(&mut core, &request(4, digest(&[0, 5, 7, 8]), &[1], 1));
        let Some(BackendEvent::Done { stats: Some(stats), .. }) = events.last() else {
            panic!("done without stats: {events:?}");
        };
        assert_eq!(stats["expert_store"]["total"][0]["decode"]["misses"], 3);
    }

    #[test]
    fn sampling_is_recorded_echoed_or_refused() {
        let sampling = Sampling {
            temperature: 0.7,
            top_p: 0.9,
            top_k: 0,
            seed: 3,
        };
        let mut core = MockCore::new(MockConfig::default(), fixed_script(vec![7]));
        let mut sampled = request(0, digest(&[]), &[0, 5], 8);
        sampled.sampling = Some(sampling);
        let events = run(&mut core, &sampled);
        assert!(matches!(
            events.last(),
            Some(BackendEvent::Done { sampling: Some(echo), .. }) if *echo == sampling
        ));
        assert_eq!(core.stats().lock().unwrap().samplings, vec![Some(sampling)]);

        let config = MockConfig {
            sampling: false,
            ..MockConfig::default()
        };
        let mut greedy_only = MockCore::new(config, fixed_script(vec![7]));
        assert!(!greedy_only.info().sampling);
        let events = run(&mut greedy_only, &sampled);
        assert_eq!(
            events,
            vec![BackendEvent::Error {
                message: "sampling is not supported by this model".into()
            }]
        );
    }

    #[test]
    fn scripted_tasks_come_from_user_turns_only() {
        use crate::dsv41::{ASSISTANT, USER};
        let tokenizer = Arc::new(crate::testing::byte_level_tokenizer());
        let script = serde_json::json!({"tasks": {
            "main": [{"text": "spawned"}, {"text": "summary"}],
            "sub-a": [{"text": "a working"}, {"text": "a done"}]}});
        let run = task_script(&DEEPSEEK_V41_FLASH, tokenizer.clone(), script);
        let reply = |text: &str| tokenizer.decode(&run(&encode(&tokenizer, text)), false).unwrap();
        // The main thread after spawning: the subagent's tag sits in the
        // assistant's tool call, so the task stays "main" at step 1.
        let main = format!(
            "{USER}Do it [task:main]{ASSISTANT}calling Agent(prompt=\"x [task:sub-a]\"){USER}<tool_result>a done</tool_result>{ASSISTANT}"
        );
        assert_eq!(reply(&main), "summary");
        // The subagent's own conversation: its first user turn carries its tag.
        let sub = format!("{USER}x [task:sub-a]{ASSISTANT}tool{USER}<tool_result>ok</tool_result>{ASSISTANT}");
        assert_eq!(reply(&sub), "a done");
        assert_eq!(last_user_tag(&format!("{ASSISTANT}[task:sub-a]")), None);
    }

    #[test]
    fn scripted_compaction_requests_get_the_summary_of_their_task() {
        use crate::dsv41::{ASSISTANT, USER};
        let tokenizer = Arc::new(crate::testing::byte_level_tokenizer());
        let script = serde_json::json!({
            "tasks": {"sub-a": [{"text": "reading"}], "sub-a+": [{"text": "a done"}]},
            "compact": {"text": "<summary>Task [task:{task}+].</summary>"}});
        let run = task_script(&DEEPSEEK_V41_FLASH, tokenizer.clone(), script);
        let reply = |text: &str| tokenizer.decode(&run(&encode(&tokenizer, text)), false).unwrap();
        let compact = format!(
            "{USER}x [task:sub-a]{ASSISTANT}tool{USER}<tool_result>ok</tool_result>{ASSISTANT}tool{USER}{COMPACT_MARKER} this conversation.{ASSISTANT}"
        );
        assert_eq!(reply(&compact), "<summary>Task [task:sub-a+].</summary>");
        // The compacted conversation continues from the summary's tag.
        let resumed = format!("{USER}Summary: Task [task:sub-a+].{ASSISTANT}tool{USER}<tool_result>ok</tool_result>{ASSISTANT}");
        assert_eq!(reply(&resumed), "a done");
    }

    #[test]
    fn v41_profile_reports_the_target_backend_readiness() {
        let config = profile("v41-serve", &DEEPSEEK_V41_FLASH).unwrap();
        let info = MockCore::new(config, fixed_script(vec![])).info();
        assert_eq!(info.model, "deepseek-ai/DeepSeek-V4.1-Flash");
        assert_eq!(info.vocab_size, 129_280);
        assert_eq!(info.slots, vec![1_048_576, 131_072, 131_072, 131_072], "main + 3 side slots (v41_serve defaults)");
        assert_eq!(info.rollback, Rollback::Exact);
        assert_eq!(info.prefill_chunk, 32_768);
        assert!(info.sampling && info.rollback_points);
        let s1 = MockCore::new(profile("v41-serve-s1", &DEEPSEEK_V41_FLASH).unwrap(), fixed_script(vec![])).info();
        assert_eq!((s1.slots.clone(), s1.rollback, s1.prefill_chunk, s1.sampling, s1.rollback_points),
                   (vec![512], Rollback::Recompute, 1, false, false));
        assert!(profile("v41-central", &DEEPSEEK_V41_FLASH).is_err());
    }

    #[test]
    fn checkpoint_emulation_restores_turn_points_and_shared_prefixes() {
        let config = MockConfig {
            slots: vec![100_000],
            rollback: Rollback::Exact,
            rollback_points: true,
            checkpoints: 4,
            checkpoint_interval: 64,
            ..MockConfig::default()
        };
        let mut core = MockCore::new(config, fixed_script(vec![3, 3]));
        // First request: 100 prompt tokens, shared prefix hinted at 40.
        let prompt: Vec<u32> = (10..110).collect();
        let mut first = request(0, digest(&[]), &prompt, 8);
        first.rollback_points = vec![40];
        run(&mut core, &first);
        assert_eq!(core.checkpoint_positions(0), vec![40, 64, 99]);
        // A retry of the same prompt restores the turn point: nothing replayed.
        let events = run(&mut core, &request(99, digest(&prompt[..99]), &prompt[99..], 8));
        assert!(matches!(events.last(), Some(BackendEvent::Done { reused: 99, .. })));
        // A new conversation sharing the first 50 tokens restores the shared
        // prefix and replays 10 tokens.
        let mut other: Vec<u32> = prompt[..50].to_vec();
        other.extend(500..520);
        let events = run(&mut core, &request(50, digest(&other[..50]), &other[50..], 8));
        assert!(matches!(events.last(), Some(BackendEvent::Done { reused: 40, .. })));
        assert_eq!(core.stats().lock().unwrap().restores.last(), Some(&(0, 50, 40)));
        assert_eq!(core.stats().lock().unwrap().recomputed_tokens, 10);
        // Later checkpoints belonged to the abandoned continuation.
        assert!(core.checkpoint_positions(0).iter().all(|&p| p == 40 || p >= 50));
    }

    #[test]
    fn fork_starts_a_slot_from_another_slots_checkpoint() {
        let config = MockConfig {
            slots: vec![100_000, 4096, 4096],
            rollback: Rollback::Exact,
            rollback_points: true,
            checkpoints: 4,
            aux_checkpoints: 2,
            fork: true,
            ..MockConfig::default()
        };
        let mut core = MockCore::new(config, fixed_script(vec![3, 3]));
        assert!(core.info().fork);
        // The source (slot 1): a shared prefix of 40 tokens (a rollback point).
        let prompt: Vec<u32> = (10..110).collect();
        let mut first = request(0, digest(&[]), &prompt, 8);
        first.slot = 1;
        first.rollback_points = vec![40];
        run(&mut core, &first);
        let source = core.history(1).to_vec();
        // Slot 2 forks from slot 1 keeping 50: the checkpoint at 40, 10 replayed.
        let mut other: Vec<u32> = prompt[..50].to_vec();
        other.extend(500..520);
        let mut fork = request(50, digest(&other[..50]), &other[50..], 8);
        fork.slot = 2;
        fork.fork_from = Some(1);
        let events = run(&mut core, &fork);
        assert!(matches!(events.last(), Some(BackendEvent::Done { reused: 40, .. })), "{events:?}");
        assert_eq!(core.stats().lock().unwrap().forks, vec![(2, 1, 50, 40)]);
        assert_eq!(&core.history(2)[..70], &other[..]);
        assert_eq!(core.checkpoint_positions(2)[0], 40, "the fork point is the target's checkpoint");
        assert_eq!(core.history(1), &source[..], "the source is unchanged");
        // Refused: the digest of a prefix the source does not hold, the same slot.
        let mut wrong = fork.clone();
        wrong.keep_digest = digest(&[1, 2, 3]);
        assert!(matches!(run(&mut core, &wrong).last(), Some(BackendEvent::Error { .. })));
        let mut itself = fork.clone();
        itself.fork_from = Some(2);
        assert!(matches!(run(&mut core, &itself).last(), Some(BackendEvent::Error { .. })));
    }

    #[test]
    fn checkpoint_eviction_keeps_the_newest_and_shared_points() {
        let config = MockConfig {
            slots: vec![1_000_000],
            rollback: Rollback::Exact,
            checkpoints: 3,
            checkpoint_interval: 100,
            ..MockConfig::default()
        };
        let mut core = MockCore::new(config, fixed_script(vec![]));
        let prompt: Vec<u32> = (0..1000).map(|i| 2 + i % 50).collect();
        let mut first = request(0, digest(&[]), &prompt, 1);
        first.rollback_points = vec![150];
        run(&mut core, &first);
        let kept = core.checkpoint_positions(0);
        assert_eq!(kept.len(), 3);
        assert!(kept.contains(&150), "shared prefix survives: {kept:?}");
        assert!(kept.contains(&999) && kept.contains(&1000), "two newest survive: {kept:?}");
    }
}
