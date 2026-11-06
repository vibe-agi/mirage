//! Agent-facing HTTP frontend for the DeepSeek-V4 family (DeepSeek-V4.1-Flash
//! and DeepSeek-V4-Flash-0731), parameterized by a [`ModelCard`].
//!
//! Routes (all JSON; streaming responses use SSE):
//! - `POST /v1/messages` (Anthropic Messages, Claude Code; `?beta=true` ok)
//! - `POST /v1/messages/count_tokens`
//! - `POST /v1/chat/completions` (OpenAI Chat Completions)
//! - `POST /v1/responses` (OpenAI Responses, Codex CLI `wire_api = "responses"`)
//! - `GET /v1/models`, `GET /v1/models/{id}` (OpenAI and Anthropic shapes)
//! - `GET|HEAD /api/hello` (Claude Code connection warm-up), `GET /healthz`
//!
//! Each request is converted by `deepseek-recipe`, rendered with the card's
//! port of the official encoding ([`crate::dsv41`] or [`crate::dsv4`]),
//! tokenized (splicing previously
//! generated assistant turns, [`crate::splice`]), and submitted to the
//! [`crate::engine::Engine`], which reuses the longest committed token prefix.
//! Output tokens are parsed back into text, reasoning and structured tool
//! calls by the `deepseek-recipe` stream processor and emitted as the
//! protocol's events.
//!
//! Sampling: `temperature`/`top_p` (all APIs), `top_k` (Anthropic; extension
//! elsewhere) and `seed` (Chat; extension elsewhere) are passed to the backend
//! as protocol-v2 `sampling`. Omitted values use `MIRAGE_DEFAULT_TEMPERATURE`
//! (default 1.0) and `MIRAGE_DEFAULT_TOP_P` (default 0.95), the model card's
//! agent settings, `MIRAGE_DEFAULT_TOP_K` (default 0 = off) and
//! `MIRAGE_DEFAULT_SEED` (default: a fresh seed per request). Temperature 0
//! decodes greedily; `MIRAGE_FORCE_GREEDY=1` decodes every request greedily.
//!
//! Reasoning effort: the request's effort (Claude Code sends `high`), else
//! `MIRAGE_DEFAULT_REASONING_EFFORT` (default: the card's, V4.1 `high` = 75),
//! capped by `MIRAGE_REASONING_EFFORT_CAP`; values on the card's scale (V4.1:
//! `low`/`high`/`max` = 50/75/100 or an integer 1..=100).
//!
//! Memory Rule H (service side of H4): while the host's `MemAvailable` is
//! below `MIRAGE_MEM_FLOOR_GIB` (default 8, the Rule H host floor; 0 disables) new requests are
//! refused as overloaded (Anthropic 529, OpenAI 503, `retry-after`). Cancelling
//! a running request or aborting both ranks at lower levels is the backend's.

use std::collections::HashSet;
use std::convert::Infallible;
use std::pin::pin;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use async_stream::stream;
use axum::body::Body;
use axum::extract::{Path, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use deepseek_recipe::anthropic::MessagesRequest;
use deepseek_recipe::openai::{ChatCompletionRequest, ResponsesRequest};
use deepseek_recipe::openai::chat_completion::response::ChatCompletionResponse;
use deepseek_recipe::openai::responses::response::ResponsesResponse;
use deepseek_recipe::anthropic::MessagesResponse;
use deepseek_recipe::request::{
    ConversationRequest, ConversionError, ConversionOptions, ProtocolRequest, WebSearchBehavior,
};
use deepseek_recipe::response::ProtocolResponse;
use deepseek_recipe::stream::state_machine::ReasoningStage;
use deepseek_recipe::stream::{
    ChunkGenerator, InferenceChunk, InferenceFinishReason, PromptUsage, StreamProcessor,
};
use serde::Serialize;
use serde_json::{Value, json};
use tokenizers::Tokenizer;
#[cfg(test)]
use tokio::sync::mpsc;
use tokio_stream::{Stream, StreamExt};

use crate::admission::{PreprocessBudget, PreprocessLease};
use crate::engine::{AdmissionPermit, Engine, Job, JobEvent, RequestClass, Sampling, StopReason, SubmitError};
use crate::expert_stats;
use crate::protocol::{
    self, ErrorKind, Hints, Protocol, anthropic_input_and_max_tokens, anthropic_prompt_too_long,
    error_body, error_response, openai_context_message,
};
use crate::model_card::{Effort, ModelCard, SPLICE_ANCHORS};
use crate::prompt::{self, ImagePolicy, Segment};
use crate::splice::{RecordingGenerator, SpliceMode, SpliceStore, TokenCache, TurnCapture};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ChatKeepalive {
    Comment,
    #[default]
    EmptyChunk,
}

#[derive(Clone, Debug)]
pub struct ServiceConfig {
    pub served_model: String,
    pub aliases: Vec<String>,
    pub accept_any_model: bool,
    pub default_thinking: bool,
    pub thinking_override: Option<bool>,
    pub default_effort: Effort,
    pub effort_cap: Option<Effort>,
    pub default_max_tokens: u32,
    pub max_tokens_cap: u32,
    /// Reject (instead of clamp) explicit max_tokens beyond the free window.
    pub strict_max_tokens: bool,
    /// Output room a subagent request must leave in its side window
    /// (min(max_tokens, this)); a longer prompt is refused as too long, so
    /// the client compacts the subagent (`MIRAGE_SIDE_OUTPUT_RESERVE`).
    pub side_output_reserve: u32,
    pub api_key: Option<String>,
    pub keepalive: Duration,
    pub chat_keepalive: ChatKeepalive,
    pub drop_thinking: bool,
    pub images: ImagePolicy,
    pub strip_attribution: bool,
    pub splice: SpliceMode,
    /// Byte budget of the generated-turn store (`MIRAGE_SPLICE_STORE_MIB`,
    /// default 32 MiB; see [`crate::splice::DEFAULT_BUDGET_BYTES`]).
    pub splice_budget: usize,
    /// Byte budget of the prompt-text token cache (`MIRAGE_TOKEN_CACHE_MIB`,
    /// default 64 MiB, 0 = off; see [`crate::splice::TokenCache`]).
    pub token_cache_budget: usize,
    /// Anthropic streams: the longest wait without a protocol event while the
    /// prompt is prefilled (`MIRAGE_STREAM_PROGRESS_S`, default 60; 0 = off).
    /// After it, `message_start` is sent with the planned cache hits, then an
    /// empty delta of the open thinking block (or a no-op `message_delta`)
    /// every period until the first token. Claude Code's stream watchdog
    /// ignores `ping` events: it aborts a stream that carried no other event
    /// for about 600 s (30 heartbeats of 10 s, then its 300 s idle timeout),
    /// which cut long cold prefills before this.
    pub stream_progress: Option<Duration>,
    /// Deterministic ids for tests (`None` = boot time).
    pub id_seed: Option<u64>,
    pub log_requests: bool,
    /// Debugging aid: write every request body (and headers) to this
    /// directory as `<n>-<path>.json`. Contains prompts; never enable in
    /// shared deployments.
    pub dump_requests: Option<std::path::PathBuf>,
    /// Sampling defaults for requests that omit a parameter (model card agent
    /// settings: temperature 1.0, top_p 0.95).
    pub default_temperature: f32,
    pub default_top_p: f32,
    pub default_top_k: u32,
    /// `None` draws a fresh seed per request.
    pub default_seed: Option<u64>,
    /// Decode every request greedily, whatever it asks for.
    pub force_greedy: bool,
    /// Rule H: refuse new requests while `MemAvailable` is below this many
    /// bytes (`None` = no check).
    pub mem_floor: Option<u64>,
    /// Aggregate body and rendered-segment bytes held during preprocessing.
    pub preprocess_max_bytes: usize,
    /// Maximum concurrent parse/render/tokenize stages.
    pub preprocess_concurrency: usize,
    /// A request body that delivers no bytes for this long (ms) fails with 408. The body is read
    /// while the request holds a heavy preprocessing permit (one by default), so an upload that
    /// stalls without closing its connection would otherwise block every later request.
    pub body_idle_timeout_ms: usize,
    /// Debugging aid: write every rendered prompt (with the V4.1 official
    /// message list) to this directory as `<n>-prompt.json`. Contains prompts.
    pub dump_prompts: Option<std::path::PathBuf>,
    /// Tests: also collect every per-request log line here.
    pub log_capture: Option<Arc<Mutex<Vec<String>>>>,
}

impl ServiceConfig {
    /// Defaults for `card`: its served name and aliases, effort and sampling
    /// settings.
    pub fn for_card(card: &ModelCard) -> Self {
        Self {
            served_model: card.served_model.into(),
            aliases: card.aliases.iter().map(|alias| alias.to_string()).collect(),
            accept_any_model: true,
            default_thinking: true,
            thinking_override: None,
            default_effort: card.default_effort,
            effort_cap: None,
            default_max_tokens: 8192,
            max_tokens_cap: 65_536,
            strict_max_tokens: false,
            side_output_reserve: 8192,
            api_key: None,
            keepalive: Duration::from_secs(5),
            chat_keepalive: ChatKeepalive::EmptyChunk,
            drop_thinking: true,
            images: ImagePolicy::Placeholder,
            strip_attribution: true,
            splice: SpliceMode::Structural,
            splice_budget: crate::splice::DEFAULT_BUDGET_BYTES,
            token_cache_budget: crate::splice::DEFAULT_TOKEN_CACHE_BYTES,
            stream_progress: Some(Duration::from_secs(60)),
            id_seed: None,
            log_requests: true,
            dump_requests: None,
            default_temperature: card.default_temperature,
            default_top_p: card.default_top_p,
            default_top_k: 0,
            default_seed: None,
            force_greedy: false,
            mem_floor: None,
            preprocess_max_bytes: 67_108_864,
            preprocess_concurrency: 1,
            body_idle_timeout_ms: 30_000,
            dump_prompts: None,
            log_capture: None,
        }
    }
}

fn env_flag(name: &str) -> Option<bool> {
    std::env::var(name)
        .ok()
        .map(|v| matches!(v.trim(), "1" | "true" | "yes" | "on"))
}

fn env_parse<T: std::str::FromStr>(name: &str) -> Result<Option<T>, String> {
    match std::env::var(name) {
        Ok(value) if !value.trim().is_empty() => value
            .trim()
            .parse()
            .map(Some)
            .map_err(|_| format!("{name} is invalid: {value}")),
        _ => Ok(None),
    }
}

impl ServiceConfig {
    /// Apply the admitted schema3 API identity while retaining the registered
    /// card's encoder, tokenizer and generation policy.
    pub fn select_nvfp4_target(&mut self, target: &crate::engine::TargetProvenance) -> Result<(), String> {
        target.validate_nvfp4()?;
        self.select_target(target)
    }

    pub fn select_target(&mut self, target: &crate::engine::TargetProvenance) -> Result<(), String> {
        target.validate_target()?;
        if target.is_selected() {
            self.served_model = target.served_model().to_string();
            self.aliases = vec![target.served_model().to_string()];
            self.accept_any_model = false;
        }
        Ok(())
    }

    pub fn from_env(card: &ModelCard) -> Result<Self, String> {
        let mut config = Self::for_card(card);
        for (name, target) in [
            ("MIRAGE_PREPROCESS_MAX_BYTES", &mut config.preprocess_max_bytes),
            ("MIRAGE_PREPROCESS_CONCURRENCY", &mut config.preprocess_concurrency),
            ("MIRAGE_BODY_IDLE_TIMEOUT_MS", &mut config.body_idle_timeout_ms),
        ] {
            if let Some(value) = env_parse::<usize>(name)? {
                if value == 0 { return Err(format!("{name} must be greater than zero")); }
                *target = value;
            }
        }
        if let Ok(model) = std::env::var("MIRAGE_SERVED_MODEL") {
            if !model.is_empty() {
                config.served_model = model;
            }
        }
        if let Ok(aliases) = std::env::var("MIRAGE_MODEL_ALIASES") {
            config
                .aliases
                .extend(aliases.split(',').map(str::trim).filter(|a| !a.is_empty()).map(String::from));
        }
        if let Some(any) = env_flag("MIRAGE_ACCEPT_ANY_MODEL") {
            config.accept_any_model = any;
        }
        if let Some(thinking) = env_flag("MIRAGE_DEFAULT_THINKING") {
            config.default_thinking = thinking;
        }
        config.thinking_override = match std::env::var("MIRAGE_THINKING").as_deref() {
            Ok("on") | Ok("1") => Some(true),
            Ok("off") | Ok("0") => Some(false),
            Ok("auto") | Ok("") | Err(_) => None,
            Ok(other) => return Err(format!("MIRAGE_THINKING must be auto|on|off, not {other}")),
        };
        if let Ok(effort) = std::env::var("MIRAGE_DEFAULT_REASONING_EFFORT") {
            if !effort.trim().is_empty() {
                config.default_effort = card
                    .parse_effort(&effort)
                    .ok_or_else(|| format!("MIRAGE_DEFAULT_REASONING_EFFORT is invalid: {effort}"))?;
            }
        }
        if let Ok(cap) = std::env::var("MIRAGE_REASONING_EFFORT_CAP") {
            if !cap.trim().is_empty() {
                config.effort_cap = Some(
                    card.parse_effort(&cap)
                        .ok_or_else(|| format!("MIRAGE_REASONING_EFFORT_CAP is invalid: {cap}"))?,
                );
            }
        }
        if let Some(value) = env_parse("MIRAGE_DEFAULT_MAX_TOKENS")? {
            config.default_max_tokens = value;
        }
        if let Some(value) = env_parse("MIRAGE_MAX_TOKENS_CAP")? {
            config.max_tokens_cap = value;
        }
        if let Some(strict) = env_flag("MIRAGE_STRICT_MAX_TOKENS") {
            config.strict_max_tokens = strict;
        }
        if let Some(value) = env_parse("MIRAGE_SIDE_OUTPUT_RESERVE")? {
            config.side_output_reserve = value;
        }
        config.api_key = std::env::var("MIRAGE_API_KEY").ok().filter(|k| !k.is_empty());
        if let Some(ms) = env_parse::<u64>("MIRAGE_SSE_KEEPALIVE_MS")? {
            config.keepalive = Duration::from_millis(ms.max(100));
        }
        if let Ok(mode) = std::env::var("MIRAGE_CHAT_KEEPALIVE") {
            config.chat_keepalive = match mode.as_str() {
                "comment" => ChatKeepalive::Comment,
                "chunk" => ChatKeepalive::EmptyChunk,
                other => return Err(format!("MIRAGE_CHAT_KEEPALIVE must be comment|chunk, not {other}")),
            };
        }
        if let Some(drop) = env_flag("MIRAGE_DROP_THINKING") {
            config.drop_thinking = drop;
        }
        if let Ok(policy) = std::env::var("MIRAGE_IMAGE_POLICY") {
            config.images = match policy.as_str() {
                "placeholder" => ImagePolicy::Placeholder,
                "reject" => ImagePolicy::Reject,
                other => return Err(format!("MIRAGE_IMAGE_POLICY must be placeholder|reject, not {other}")),
            };
        }
        if let Some(strip) = env_flag("MIRAGE_STRIP_ATTRIBUTION") {
            config.strip_attribution = strip;
        }
        if let Ok(mode) = std::env::var("MIRAGE_SPLICE") {
            config.splice = SpliceMode::parse(&mode)
                .ok_or_else(|| format!("MIRAGE_SPLICE must be off|exact|structural, not {mode}"))?;
        }
        if let Some(mib) = env_parse::<usize>("MIRAGE_SPLICE_STORE_MIB")? {
            if mib == 0 || mib > 1024 {
                return Err(format!("MIRAGE_SPLICE_STORE_MIB must be in 1..=1024, not {mib}"));
            }
            config.splice_budget = mib << 20;
        }
        if let Some(mib) = env_parse::<usize>("MIRAGE_TOKEN_CACHE_MIB")? {
            if mib > 1024 {
                return Err(format!("MIRAGE_TOKEN_CACHE_MIB must be in 0..=1024, not {mib}"));
            }
            config.token_cache_budget = mib << 20;
        }
        if let Some(seconds) = env_parse::<u64>("MIRAGE_STREAM_PROGRESS_S")? {
            config.stream_progress = (seconds > 0).then(|| Duration::from_secs(seconds));
        }
        config.dump_requests = std::env::var_os("MIRAGE_DUMP_REQUESTS")
            .filter(|dir| !dir.is_empty())
            .map(std::path::PathBuf::from);
        if let Some(log) = env_flag("MIRAGE_LOG_REQUESTS") {
            config.log_requests = log;
        }
        if let Some(value) = env_parse::<f32>("MIRAGE_DEFAULT_TEMPERATURE")? {
            if !(0.0..=2.0).contains(&value) {
                return Err(format!("MIRAGE_DEFAULT_TEMPERATURE must be in [0, 2], not {value}"));
            }
            config.default_temperature = value;
        }
        if let Some(value) = env_parse::<f32>("MIRAGE_DEFAULT_TOP_P")? {
            if !(value > 0.0 && value <= 1.0) {
                return Err(format!("MIRAGE_DEFAULT_TOP_P must be in (0, 1], not {value}"));
            }
            config.default_top_p = value;
        }
        if let Some(value) = env_parse("MIRAGE_DEFAULT_TOP_K")? {
            config.default_top_k = value;
        }
        config.default_seed = env_parse("MIRAGE_DEFAULT_SEED")?;
        if let Some(greedy) = env_flag("MIRAGE_FORCE_GREEDY") {
            config.force_greedy = greedy;
        }
        let floor_gib = env_parse::<f64>("MIRAGE_MEM_FLOOR_GIB")?.unwrap_or(8.0);
        if !(floor_gib >= 0.0) {
            return Err(format!("MIRAGE_MEM_FLOOR_GIB must be >= 0, not {floor_gib}"));
        }
        config.mem_floor = (floor_gib > 0.0).then(|| (floor_gib * (1u64 << 30) as f64) as u64);
        config.dump_prompts = std::env::var_os("MIRAGE_DUMP_PROMPTS")
            .filter(|dir| !dir.is_empty())
            .map(std::path::PathBuf::from);
        Ok(config)
    }
}

/// `MemAvailable` of this host in bytes (`None` when `/proc/meminfo` has no
/// such line, e.g. off Linux).
pub fn mem_available() -> Option<u64> {
    let text = std::fs::read_to_string("/proc/meminfo").ok()?;
    let line = text.lines().find(|line| line.starts_with("MemAvailable:"))?;
    let kib: u64 = line.split_whitespace().nth(1)?.parse().ok()?;
    Some(kib * 1024)
}

struct Inner {
    card: &'static ModelCard,
    engine: Arc<Engine>,
    tokenizer: Arc<Tokenizer>,
    preprocess: Arc<PreprocessBudget>,
    #[cfg(test)]
    encode_hook: Mutex<Option<Arc<dyn Fn() + Send + Sync>>>,
    eos_id: u32,
    think_end_id: Option<u32>,
    config: ServiceConfig,
    splice: SpliceStore,
    token_cache: TokenCache,
    boot: u64,
    seed_base: u64,
    seeds: AtomicU64,
    counter: AtomicU64,
    dumps: AtomicU64,
    prompt_dumps: AtomicU64,
}

#[derive(Clone)]
pub struct V4Service {
    inner: Arc<Inner>,
}

fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn header<'a>(headers: &'a HeaderMap, name: &str) -> Option<&'a str> {
    headers.get(name).and_then(|value| value.to_str().ok())
}

/// Per-request metadata shared by the response builders.
#[derive(Clone, Debug)]
struct Meta {
    protocol: Protocol,
    id: String,
    model: String,
    stream: bool,
    thinking: bool,
    /// The rendered effort (card scale label), thinking requests only.
    effort: Option<String>,
    started: Instant,
    sampling: Option<Sampling>,
    class: RequestClass,
    /// A subagent's request (Claude Code's agent id).
    agent: bool,
    /// Preprocessing before submission (the log line's parse_ms /
    /// tokenize_ms): body complete to `started` (JSON parse and conversion),
    /// then `started` to the prompt tokens (render, splice, tokenize).
    preprocess: Option<(u64, u64)>,
}

#[derive(Default)]
struct Tap {
    failure: Mutex<Option<String>>,
    tokens: Mutex<Vec<u32>>,
    stop: Mutex<Option<StopReason>>,
    scheduled: Mutex<Option<(usize, usize, u64)>>,
    /// The prefix the engine kept (`keep`); `scheduled.1` becomes the
    /// tokens the backend did not recompute (`reused`).
    kept: Mutex<Option<usize>>,
    /// The engine slot the request ran on.
    slot: Mutex<Option<usize>>,
    prefill_ms: Mutex<Option<u64>>,
    /// The backend's per-request statistics (`done.stats`).
    stats: Mutex<Option<Value>>,
    /// Service-clock TTFT anatomy (the log line's first_token_ms / decode1_ms
    /// / emit_ms): the backend's `prefilled`, the first generated token from
    /// the engine (before the stream parser), and the first SSE event written
    /// after it (model output the parser released; streaming only).
    t_prefilled: Mutex<Option<Instant>>,
    t_first_token: Mutex<Option<Instant>>,
    t_first_emit: Mutex<Option<Instant>>,
    /// Splicing of the prompt's assistant turns.
    splice: Mutex<Option<SpliceCount>>,
    /// History rows of the bank the request overwrote (resident scheduler).
    evicted: Mutex<Option<usize>>,
}

/// Logs a request whose client went away before it finished (the response
/// future or stream was dropped), so every request leaves a log line.
struct AbandonLog {
    armed: Option<(V4Service, Meta, Arc<Tap>)>,
}

impl AbandonLog {
    fn new(service: V4Service, meta: Meta, tap: Arc<Tap>) -> Self {
        Self { armed: Some((service, meta, tap)) }
    }

    fn disarm(&mut self) {
        self.armed = None;
    }
}

impl Drop for AbandonLog {
    fn drop(&mut self) {
        if let Some((service, meta, tap)) = self.armed.take() {
            service.log(&meta, &tap, "cancelled: client disconnected");
        }
    }
}

impl Tap {
    fn failure(&self) -> Option<String> {
        self.failure.lock().expect("tap").clone()
    }
}

/// What an Anthropic stream has written while it waits for the first token.
#[derive(Default)]
struct ProgressState {
    /// The protocol start (`message_start`) was written.
    started: bool,
    /// The index of the open thinking block, if one is open.
    thinking: Option<u64>,
}

impl ProgressState {
    fn observe<C: Serialize>(&mut self, chunk: &C) {
        self.started = true;
        let Ok(value) = serde_json::to_value(chunk) else {
            return;
        };
        match value["type"].as_str() {
            Some("content_block_start") if value["content_block"]["type"] == "thinking" => {
                self.thinking = value["index"].as_u64();
            }
            Some("content_block_stop") => self.thinking = None,
            _ => {}
        }
    }

    /// A progress event that adds nothing to the message: an empty
    /// `thinking_delta` of the open thinking block (thinking requests open it
    /// with `message_start`), else a `message_delta` without a stop reason
    /// (the protocol allows several; the last one carries the stop reason).
    fn event(&self) -> Event {
        match self.thinking {
            Some(index) => Event::default().event("content_block_delta").data(
                json!({"type": "content_block_delta", "index": index,
                       "delta": {"type": "thinking_delta", "thinking": ""}})
                .to_string(),
            ),
            None => Event::default().event("message_delta").data(
                json!({"type": "message_delta", "delta": {"stop_reason": null, "stop_sequence": null},
                       "usage": {"output_tokens": 0}})
                .to_string(),
            ),
        }
    }
}

/// The prompt usage a response reports. Cache hits are the kept tokens the
/// backend did not recompute (`prefilled.reused`); with checkpoint rollback
/// that can be less than the kept prefix, which is only known after the
/// prefill. So the protocol start (message_start, response.created, the first
/// chat chunk) waits for the prefill; SSE keepalives cover the wait.
fn ready_chunk(tap: &Tap, prompt_tokens: usize, reused: usize) -> InferenceChunk {
    if let Some(scheduled) = tap.scheduled.lock().expect("tap").as_mut() {
        scheduled.1 = reused;
    }
    InferenceChunk::Ready {
        system_fingerprint: None,
        prompt_usage: PromptUsage {
            prompt_tokens,
            prompt_cache_hit_tokens: reused.min(prompt_tokens),
        },
    }
}

/// The engine's events as inference chunks. `start_by`: a deadline for the
/// protocol start (`Ready`); a prefill still running then starts the response
/// with the planned cache hits (`kept`, 0 before scheduling) instead of the
/// achieved ones, so the stream can carry progress events (see
/// [`ServiceConfig::stream_progress`]). The log keeps the achieved reuse.
fn inference_stream(
    mut rx: crate::engine::JobEvents,
    tap: Arc<Tap>,
    prompt_len: usize,
    start_by: Option<tokio::time::Instant>,
) -> impl Stream<Item = InferenceChunk> + Send {
    stream! {
        let mut finished = false;
        let mut prompt = prompt_len;
        let mut planned = 0usize;
        let mut ready = false;
        loop {
            let event = match start_by {
                Some(deadline) if !ready => match tokio::time::timeout_at(deadline, rx.recv()).await {
                    Ok(event) => event,
                    Err(_) => {
                        ready = true;
                        yield ready_chunk(&tap, prompt, planned);
                        continue;
                    }
                },
                _ => rx.recv().await,
            };
            let Some(event) = event else { break };
            match event {
                JobEvent::Scheduled { slot, prompt_tokens, cached_tokens, kept, queued_ms, evicted } => {
                    *tap.slot.lock().expect("tap") = Some(slot);
                    *tap.scheduled.lock().expect("tap") = Some((prompt_tokens, cached_tokens, queued_ms));
                    *tap.kept.lock().expect("tap") = Some(kept);
                    *tap.evicted.lock().expect("tap") = evicted;
                    prompt = prompt_tokens;
                    planned = cached_tokens;
                }
                JobEvent::Prefilled { reused, prefill_ms } => {
                    *tap.prefill_ms.lock().expect("tap") = Some(prefill_ms);
                    tap.t_prefilled.lock().expect("tap").get_or_insert_with(Instant::now);
                    if !ready {
                        ready = true;
                        yield ready_chunk(&tap, prompt, reused);
                    } else if let Some(scheduled) = tap.scheduled.lock().expect("tap").as_mut() {
                        // Started early: the log still reports the achieved reuse.
                        scheduled.1 = reused;
                    }
                }
                JobEvent::Token(token_id) => {
                    if !ready {
                        ready = true;
                        yield ready_chunk(&tap, prompt, planned);
                    }
                    tap.t_first_token.lock().expect("tap").get_or_insert_with(Instant::now);
                    tap.tokens.lock().expect("tap").push(token_id);
                    yield InferenceChunk::Token { token_id };
                }
                JobEvent::Finished { stop, reused, stats, .. } => {
                    if !ready {
                        yield ready_chunk(&tap, prompt, reused);
                    } else if tap.t_prefilled.lock().expect("tap").is_none() {
                        if let Some(scheduled) = tap.scheduled.lock().expect("tap").as_mut() {
                            // Started early and never prefilled: log the achieved reuse.
                            scheduled.1 = reused;
                        }
                    }
                    *tap.stop.lock().expect("tap") = Some(stop);
                    *tap.stats.lock().expect("tap") = stats;
                    finished = true;
                    yield InferenceChunk::Finish {
                        finish_reason: match stop {
                            StopReason::MaxNewTokens => InferenceFinishReason::Length,
                            StopReason::Eos | StopReason::Cancelled => InferenceFinishReason::Stop,
                        },
                    };
                    break;
                }
                JobEvent::Failed(message) => {
                    *tap.failure.lock().expect("tap") = Some(message);
                    finished = true;
                    break;
                }
            }
        }
        if !finished {
            *tap.failure.lock().expect("tap") = Some("generation ended without a result".into());
        }
    }
}

fn encode_event<R>(chunk: &<R::ChunkGenerator as ChunkGenerator>::Chunk) -> Result<Event, String>
where
    R: ProtocolResponse,
    <R::ChunkGenerator as ChunkGenerator>::Chunk: Serialize,
{
    let data = serde_json::to_string(chunk).map_err(|error| error.to_string())?;
    let event = Event::default();
    let event = match R::chunk_event_type(chunk) {
        Some(kind) => event.event(kind),
        None => event,
    };
    Ok(event.data(data))
}

/// Output of request preparation, before the engine runs it.
struct Prepared {
    meta: Meta,
    request: ConversationRequest,
    hints: Hints,
    effort: Effort,
    class: RequestClass,
    include_usage: bool,
    custom_tools: HashSet<String>,
}

type Tokenized = (Vec<u32>, SpliceCount, Vec<usize>);

/// Splicing of one prompt's assistant turns (the request log's `spliced`,
/// `splice_missed`, `splice_first_miss`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct SpliceCount {
    /// Turns replaced by the tokens the model generated.
    spliced: usize,
    /// Turns tokenized from text while splicing is on: never generated here
    /// (another server, before a restart, not ended by EOS), aged out of the
    /// store, or not at a token boundary. A turn that was spliced before and
    /// misses now changes the prompt's tokens inside the backend's history.
    missed: usize,
    /// Index (among the prompt's assistant turns) of the first missed turn.
    first_miss: Option<usize>,
}

/// Keep parsed input charged and heavy work bounded until it is converted into
/// the small amount of state needed to generate the response.
struct Preprocessed {
    prepared: Prepared,
    tokenized: Tokenized,
    lease: PreprocessLease,
    heavy: tokio::sync::OwnedSemaphorePermit,
    reservation: Option<AdmissionPermit>,
}

enum Admission {
    Ready {
        prompt: Vec<u32>,
        max_new_tokens: u32,
        spliced: SpliceCount,
        /// Token positions of the shared-prefix boundaries (end of the
        /// system/tools block and of the first user message).
        rollback_points: Vec<usize>,
    },
    Reject(Response),
}

impl V4Service {
    pub fn new(
        card: &'static ModelCard,
        engine: Arc<Engine>,
        tokenizer: Arc<Tokenizer>,
        config: ServiceConfig,
    ) -> Result<Self, String> {
        if config.preprocess_max_bytes == 0 || config.preprocess_concurrency == 0 {
            return Err("preprocessing limits must be greater than zero".into());
        }
        let preprocess = PreprocessBudget::new(engine.admission_capacity(), config.preprocess_max_bytes, config.preprocess_concurrency);
        let eos_id = tokenizer
            .token_to_id(card.eos)
            .ok_or("tokenizer has no DeepSeek EOS token")?;
        let think_end_id = tokenizer.token_to_id(crate::dsv41::THINK_END);
        let boot = config.id_seed.unwrap_or_else(|| {
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_millis() as u64)
                .unwrap_or(0)
        });
        let seed_base = match config.id_seed {
            Some(seed) => seed,
            None => {
                use std::hash::{BuildHasher, Hasher};
                let mut hasher = std::collections::hash_map::RandomState::new().build_hasher();
                hasher.write_u64(boot);
                hasher.finish()
            }
        };
        Ok(Self {
            inner: Arc::new(Inner {
                card,
                splice: SpliceStore::new(config.splice, config.splice_budget),
                token_cache: TokenCache::new(config.token_cache_budget),
                engine,
                tokenizer,
                preprocess,
                #[cfg(test)]
                encode_hook: Mutex::new(None),
                eos_id,
                think_end_id,
                config,
                boot,
                seed_base,
                seeds: AtomicU64::new(1),
                counter: AtomicU64::new(1),
                dumps: AtomicU64::new(1),
                prompt_dumps: AtomicU64::new(1),
            }),
        })
    }

    /// Reserve before polling a body. All large temporaries and all permits
    /// move into the blocking closure, so dropping its JoinHandle cannot
    /// release capacity while the tokenizer is still running. A body that
    /// stalls (no bytes for body_idle_timeout_ms) fails with 408 and frees them.
    async fn preprocess(
        &self,
        protocol: Protocol,
        headers: HeaderMap,
        body: Body,
        count: bool,
        prepare: fn(&V4Service, &HeaderMap, &[u8]) -> Result<Prepared, Response>,
    ) -> Result<Preprocessed, Response> {
        self.authorize(protocol, &headers)?;
        let meta = Meta {
            protocol, id: "admission".into(), model: self.inner.config.served_model.clone(),
            stream: false, thinking: false, effort: None, started: Instant::now(),
            sampling: None, class: RequestClass::Main, agent: false, preprocess: None,
        };
        if let Some(response) = self.memory_guard(&meta) { return Err(response); }
        let reservation = if count { None } else {
            Some(self.inner.engine.try_reserve().map_err(|error| self.submit_error(&meta, error))?)
        };
        let mut lease = self.inner.preprocess.try_enter().map_err(|error| self.submit_error(&meta, error))?;
        let heavy = lease.acquire_heavy().await.map_err(|error| self.submit_error(&meta, error))?;
        let mut stream = body.into_data_stream();
        let mut bytes = Vec::new();
        let idle = Duration::from_millis(self.inner.config.body_idle_timeout_ms as u64);
        loop {
            let chunk = match tokio::time::timeout(idle, stream.next()).await {
                Ok(Some(chunk)) => chunk,
                Ok(None) => break,
                Err(_) => {
                    if self.inner.config.log_requests {
                        eprintln!("[mirage] request body stalled: no bytes for {} ms after {} bytes; request dropped", idle.as_millis(), bytes.len());
                    }
                    return Err((StatusCode::REQUEST_TIMEOUT, "request body stalled: no data within the idle timeout").into_response());
                }
            };
            let chunk = chunk.map_err(|error| error_response(protocol, ErrorKind::InvalidRequest, &error.to_string()))?;
            if chunk.len() > (64 * 1024 * 1024usize).saturating_sub(bytes.len()) {
                return Err((StatusCode::PAYLOAD_TOO_LARGE, "Failed to buffer the request body: length limit exceeded").into_response());
            }
            lease.try_charge(chunk.len()).map_err(|error| self.submit_error(&meta, error))?;
            bytes.extend_from_slice(&chunk);
        }
        let service = self.clone();
        tokio::task::spawn_blocking(move || {
            let _heavy = heavy;
            let received = Instant::now();
            let mut prepared = prepare(&service, &headers, &bytes)?;
            let tokenized = service.render_and_tokenize(&prepared, &mut lease)?;
            let started = prepared.meta.started;
            prepared.meta.preprocess = Some((
                started.saturating_duration_since(received).as_millis() as u64,
                started.elapsed().as_millis() as u64,
            ));
            Ok(Preprocessed { prepared, tokenized, lease, heavy: _heavy, reservation })
        }).await.map_err(|error| error_response(protocol, ErrorKind::Internal, &error.to_string()))?
    }

    pub fn card(&self) -> &'static ModelCard {
        self.inner.card
    }

    pub fn engine(&self) -> &Arc<Engine> {
        &self.inner.engine
    }

    pub fn splice_store(&self) -> &SpliceStore {
        &self.inner.splice
    }

    fn next_id(&self, prefix: &str) -> String {
        let n = self.inner.counter.fetch_add(1, Ordering::Relaxed);
        format!("{prefix}{:x}{n:06x}", self.inner.boot)
    }

    /// Sampling for one request: request values, else the configured
    /// defaults; `None` decodes greedily.
    fn sampling(&self, temperature: Option<f32>, top_p: Option<f32>, hints: &Hints) -> Option<Sampling> {
        let config = &self.inner.config;
        let sampling = Sampling {
            temperature: temperature.unwrap_or(config.default_temperature),
            top_p: top_p.unwrap_or(config.default_top_p),
            top_k: hints.top_k.unwrap_or(config.default_top_k),
            seed: hints.seed.or(config.default_seed).unwrap_or_else(|| self.fresh_seed()),
        };
        (!config.force_greedy && !sampling.is_greedy()).then_some(sampling)
    }

    /// A per-request seed: random per process (deterministic under `id_seed`).
    fn fresh_seed(&self) -> u64 {
        let n = self.inner.seeds.fetch_add(1, Ordering::Relaxed);
        let mut z = self
            .inner
            .seed_base
            .wrapping_add(n.wrapping_mul(0x9e37_79b9_7f4a_7c15));
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        (z ^ (z >> 31)) & ((1u64 << 63) - 1)
    }

    fn authorize(&self, protocol: Protocol, headers: &HeaderMap) -> Result<(), Response> {
        let Some(key) = &self.inner.config.api_key else {
            return Ok(());
        };
        let presented = header(headers, "x-api-key").map(str::to_string).or_else(|| {
            header(headers, "authorization")
                .and_then(|value| value.strip_prefix("Bearer "))
                .map(str::to_string)
        });
        if presented.as_deref() == Some(key.as_str()) {
            Ok(())
        } else {
            Err(error_response(protocol, ErrorKind::Authentication, "invalid API key"))
        }
    }

    /// Accept the served name, aliases, and (optionally) any name; strip a
    /// client-side context suffix such as `[1m]`.
    fn resolve_model(&self, protocol: Protocol, requested: &str) -> Result<String, Response> {
        let config = &self.inner.config;
        let base = requested
            .split_once('[')
            .map(|(name, _)| name)
            .unwrap_or(requested)
            .trim();
        let known = base == config.served_model || config.aliases.iter().any(|a| a == base);
        if known || config.accept_any_model {
            Ok(if base.is_empty() {
                config.served_model.clone()
            } else {
                base.to_string()
            })
        } else {
            Err(error_response(
                protocol,
                ErrorKind::NotFound,
                &format!("model {requested} is not served here; use {}", config.served_model),
            ))
        }
    }

    fn conversion_options(&self) -> ConversionOptions {
        ConversionOptions::new()
            .with_default_thinking_mode(self.inner.config.default_thinking)
            .with_messages_web_search(WebSearchBehavior::Ignore)
            .with_responses_web_search(WebSearchBehavior::Ignore)
    }

    fn conversion_error(protocol: Protocol, error: ConversionError) -> Response {
        let kind = match error {
            ConversionError::BadRequest { .. } => ErrorKind::InvalidRequest,
            ConversionError::Internal { .. } => ErrorKind::Internal,
        };
        error_response(protocol, kind, &error.to_string())
    }

    /// Apply server thinking/effort policy to a converted request.
    fn finish_prepare(
        &self,
        meta: Meta,
        mut request: ConversationRequest,
        hints: Hints,
        class: RequestClass,
        include_usage: bool,
    ) -> Prepared {
        let config = &self.inner.config;
        let mut thinking = config
            .thinking_override
            .unwrap_or(request.conversation.thinking_mode);
        if request.parsing_options.tool_call_initial_stage {
            thinking = false;
        }
        request.conversation.thinking_mode = thinking;
        request.parsing_options.reasoning_initial_stage =
            thinking.then_some(ReasoningStage::Start);
        let card = self.inner.card;
        let mut effort = hints
            .effort
            .as_deref()
            .and_then(|effort| card.parse_effort(effort))
            .unwrap_or(config.default_effort);
        if let Some(cap) = config.effort_cap {
            effort = effort.min(cap);
        }
        let custom_tools = hints.custom_tools.clone();
        Prepared {
            meta: Meta {
                thinking,
                effort: thinking.then(|| card.effort_label(effort)),
                ..meta
            },
            request,
            hints,
            effort,
            class,
            include_usage,
            custom_tools,
        }
    }

    /// The prompt tokens, the number of spliced assistant turns, and the token
    /// positions of the shared-prefix boundaries (the rollback points the
    /// backend may keep a checkpoint at).
    fn tokenize_segments(&self, segments: &[Segment]) -> Result<Tokenized, String> {
        let tokenizer = &self.inner.tokenizer;
        let cache = &self.inner.token_cache;
        let mut tokens = Vec::new();
        let mut text = String::new();
        let mut count = SpliceCount::default();
        let mut turns = 0usize;
        let mut boundaries = Vec::new();
        let flush = |text: &mut String, tokens: &mut Vec<u32>| -> Result<(), String> {
            if !text.is_empty() {
                if let Some(cached) = cache.lookup(text) {
                    tokens.extend_from_slice(&cached);
                } else {
                    #[cfg(test)]
                    if let Some(hook) = self.inner.encode_hook.lock().expect("encode hook").clone() { hook(); }
                    let encoding = tokenizer
                        .encode(text.as_str(), false)
                        .map_err(|error| format!("cannot tokenize prompt: {error}"))?;
                    tokens.extend_from_slice(encoding.get_ids());
                    cache.insert(text, encoding.get_ids().to_vec());
                }
                text.clear();
            }
            Ok(())
        };
        for segment in segments {
            match segment {
                Segment::Text(part) => text.push_str(part),
                Segment::AssistantBody { text: body, canonical, reasoning_dropped } => {
                    let boundary = text.is_empty()
                        || SPLICE_ANCHORS.iter().any(|token| text.ends_with(token));
                    match self.inner.splice.lookup(body, canonical) {
                        Some(recorded) if boundary => {
                            flush(&mut text, &mut tokens)?;
                            tokens.extend_from_slice(&recorded);
                            count.spliced += 1;
                        }
                        _ => {
                            if self.inner.splice.mode() != SpliceMode::Off && !reasoning_dropped {
                                count.missed += 1;
                                count.first_miss.get_or_insert(turns);
                            }
                            text.push_str(body)
                        }
                    }
                    turns += 1;
                }
                // The next text starts with a special token (the encoder
                // checks), so tokenizing up to here changes no token.
                Segment::Boundary => {
                    flush(&mut text, &mut tokens)?;
                    boundaries.push(tokens.len());
                }
            }
        }
        flush(&mut text, &mut tokens)?;
        Ok((tokens, count, boundaries))
    }

    fn render_and_tokenize(
        &self,
        prepared: &Prepared,
        lease: &mut PreprocessLease,
    ) -> Result<Tokenized, Response> {
        let config = &self.inner.config;
        let protocol = prepared.meta.protocol;
        let conversation = &prepared.request.conversation;
        let segments = self
            .inner
            .card
            .render_prompt_segments(conversation, config.drop_thinking, prepared.effort, config.images)
            .map_err(|error| error_response(protocol, ErrorKind::InvalidRequest, &error))?;
        for segment in &segments {
            let bytes = match segment {
                Segment::Text(text) => text.len(),
                Segment::AssistantBody { text, canonical, .. } => text.len().saturating_add(canonical.len()),
                Segment::Boundary => 0,
            };
            lease.try_charge(bytes).map_err(|error| self.submit_error(&prepared.meta, error))?;
        }
        self.dump_prompt(prepared, &segments);
        self.tokenize_segments(&segments)
            .map_err(|error| error_response(protocol, ErrorKind::Internal, &error))
    }

    fn context_error(&self, meta: &Meta, message: String) -> Response {
        if meta.protocol == Protocol::Responses && meta.stream {
            return responses_failed_stream(meta, "context_length_exceeded", &message);
        }
        error_response(meta.protocol, ErrorKind::ContextLimit, &message)
    }

    /// Capacity and max-token policy. Returns the prompt and output budget.
    fn admit(&self, prepared: &Prepared, tokenized: Tokenized) -> Admission {
        let (prompt, spliced, rollback_points) = tokenized;
        let config = &self.inner.config;
        let meta = &prepared.meta;
        let explicit = prepared
            .hints
            .max_tokens
            .or(prepared.request.inference_options.max_tokens);
        let requested = explicit
            .unwrap_or(config.default_max_tokens)
            .clamp(1, config.max_tokens_cap.max(1));
        // A subagent conversation lives in a side slot: its window is the
        // side slot's. It must leave room for some output; a longer prompt is
        // refused as too long (Claude Code then compacts the subagent).
        let resident = self.inner.engine.resident_status().is_some();
        let side = (!resident)
            .then(|| {
                prepared
                    .hints
                    .agent
                    .as_ref()
                    .and_then(|_| self.inner.engine.side_capacity())
            })
            .flatten();
        let window = side.unwrap_or_else(|| self.inner.engine.capacity());
        if let Some(side) = side {
            let reserve = (requested.min(config.side_output_reserve.max(1)) as usize)
                .min(side.saturating_sub(1));
            if prompt.len() + reserve > side {
                let maximum = side - reserve;
                let message = match meta.protocol {
                    Protocol::Anthropic => anthropic_prompt_too_long(prompt.len(), maximum),
                    _ => openai_context_message(prompt.len(), reserve, side),
                };
                // Every request leaves a log line: this one never reached the engine.
                let logged = Meta {
                    class: prepared.class,
                    agent: true,
                    ..meta.clone()
                };
                let tap = Tap::default();
                *tap.scheduled.lock().expect("tap") = Some((prompt.len(), 0, 0));
                *tap.splice.lock().expect("tap") = Some(spliced);
                self.log(
                    &logged,
                    &tap,
                    &format!("refused: side window {side} (output reserve {reserve}): {message}"),
                );
                return Admission::Reject(self.context_error(meta, message));
            }
        }
        if prompt.len() >= window {
            let message = match meta.protocol {
                Protocol::Anthropic => anthropic_prompt_too_long(prompt.len(), window - 1),
                _ => openai_context_message(prompt.len(), 1, window),
            };
            return Admission::Reject(self.context_error(meta, message));
        }
        let free = window - prompt.len();
        let max_new_tokens = if requested as usize <= free {
            requested
        } else if resident || (explicit.is_some() && config.strict_max_tokens) {
            let message = match meta.protocol {
                Protocol::Anthropic => {
                    anthropic_input_and_max_tokens(prompt.len(), requested as usize, window)
                }
                _ => openai_context_message(prompt.len(), requested as usize, window),
            };
            return Admission::Reject(self.context_error(meta, message));
        } else {
            free as u32
        };
        Admission::Ready {
            prompt,
            max_new_tokens,
            spliced,
            rollback_points,
        }
    }

    fn submit_error(&self, meta: &Meta, error: SubmitError) -> Response {
        match error {
            SubmitError::ContextLimit {
                prompt_tokens,
                max_new_tokens,
                capacity,
            } => {
                let message = match meta.protocol {
                    Protocol::Anthropic => {
                        anthropic_input_and_max_tokens(prompt_tokens, max_new_tokens, capacity)
                    }
                    _ => openai_context_message(prompt_tokens, max_new_tokens, capacity),
                };
                self.context_error(meta, message)
            }
            SubmitError::QueueFull { depth } => {
                let mut response = error_response(
                    meta.protocol,
                    ErrorKind::Overloaded,
                    &format!("Overloaded: {depth} requests are already waiting for the model"),
                );
                if self.inner.engine.resident_status().is_some() {
                    *response.status_mut() = StatusCode::TOO_MANY_REQUESTS;
                }
                response
            }
            SubmitError::Unavailable(message) => {
                eprintln!("[mirage] {} refused: {message}", meta.id);
                error_response(meta.protocol, ErrorKind::Unavailable, &message)
            }
            SubmitError::EmptyPrompt => {
                error_response(meta.protocol, ErrorKind::InvalidRequest, "empty prompt")
            }
        }
    }

    fn record_turn(
        &self,
        meta: &Meta,
        tap: &Tap,
        capture: &Mutex<TurnCapture>,
        defaults: &prompt::ToolDefaults,
    ) {
        if *tap.stop.lock().expect("tap") != Some(StopReason::Eos) {
            return;
        }
        let capture = capture.lock().expect("turn capture");
        if !capture.splice_eligible() {
            return;
        }
        let mut tokens = tap.tokens.lock().expect("tap").clone();
        if meta.thinking && self.inner.think_end_id.is_some_and(|id| !tokens.contains(&id)) {
            return;
        }
        tokens.push(self.inner.eos_id);
        let card = self.inner.card;
        let body = capture.rendered_body(card, meta.thinking);
        let canonical = capture.canonical_body(card, meta.thinking, defaults);
        let decoded = (self.inner.splice.mode() == SpliceMode::Exact)
            .then(|| self.inner.tokenizer.decode(&tokens, false).ok())
            .flatten();
        self.inner.splice.record(&body, &canonical, tokens, decoded.as_deref());
    }

    fn log(&self, meta: &Meta, tap: &Tap, outcome: &str) {
        let config = &self.inner.config;
        if !config.log_requests && config.log_capture.is_none() {
            return;
        }
        let (prompt, cached, queued) = tap.scheduled.lock().expect("tap").unwrap_or((0, 0, 0));
        let generated = tap.tokens.lock().expect("tap").len();
        let prefill = tap.prefill_ms.lock().expect("tap").unwrap_or(0);
        let total = meta.started.elapsed().as_millis() as u64;
        let decode_ms = total.saturating_sub(prefill + queued).max(1);
        let sampling = match meta.sampling {
            Some(s) => format!("t={}/p={}/k={}/seed={}", s.temperature, s.top_p, s.top_k, s.seed),
            None => "greedy".into(),
        };
        let effort = meta.effort.as_deref().unwrap_or("off");
        let kept = tap.kept.lock().expect("tap").unwrap_or(0);
        let splice = tap.splice.lock().expect("tap").unwrap_or_default();
        let splice_first_miss = splice.first_miss.map_or("-".to_string(), |turn| turn.to_string());
        let evicted = tap.evicted.lock().expect("tap").map_or("-".to_string(), |rows| rows.to_string());
        let slot = tap.slot.lock().expect("tap").map_or("-".to_string(), |slot| slot.to_string());
        let class = match (meta.class, meta.agent) {
            (RequestClass::Main, false) => "main",
            (RequestClass::Main, true) => "agent",
            (RequestClass::Auxiliary, _) => "aux",
        };
        // Service-clock TTFT anatomy (milliseconds; "-" when not reached).
        let since = |at: &Mutex<Option<Instant>>, from: Instant| {
            at.lock()
                .expect("tap")
                .map_or("-".to_string(), |at| at.saturating_duration_since(from).as_millis().to_string())
        };
        let first_token_ms = since(&tap.t_first_token, meta.started);
        let decode1_ms = match *tap.t_prefilled.lock().expect("tap") {
            Some(prefilled) => since(&tap.t_first_token, prefilled),
            None => "-".to_string(),
        };
        let emit_ms = since(&tap.t_first_emit, meta.started);
        let (parse_ms, tokenize_ms) = meta
            .preprocess
            .map_or(("-".to_string(), "-".to_string()), |(parse, tokenize)| (parse.to_string(), tokenize.to_string()));
        // The backend's Expert-paging summary per rank, before the outcome (a
        // request logged before its `done`, e.g. abandoned, has none).
        let paging = tap
            .stats
            .lock()
            .expect("tap")
            .as_ref()
            .and_then(expert_stats::log_tokens)
            .map_or(String::new(), |tokens| format!("{tokens} "));
        let line = format!(
            "[mirage] {} {} model={} prompt={prompt} cached={cached} queued_ms={queued} prefill_ms={prefill} generated={generated} decode_tok_s={:.2} total_ms={total} sampling={sampling} effort={effort} spliced={} splice_missed={} splice_first_miss={splice_first_miss} evicted={evicted} kept={kept} slot={slot} class={class} first_token_ms={first_token_ms} decode1_ms={decode1_ms} emit_ms={emit_ms} parse_ms={parse_ms} tokenize_ms={tokenize_ms} {paging}{outcome}",
            meta.id,
            meta.protocol.name(),
            meta.model,
            generated as f64 * 1000.0 / decode_ms as f64,
            splice.spliced,
            splice.missed,
        );
        if let Some(capture) = &config.log_capture {
            capture.lock().expect("log capture").push(line.clone());
        }
        if config.log_requests {
            eprintln!("{line}");
        }
    }

    /// Run an admitted request and build the protocol response.
    async fn respond<I, R>(
        &self,
        work: Preprocessed,
        generator: I,
        error_event: Arc<dyn Fn(ErrorKind, &str) -> Event + Send + Sync>,
        keepalive: Event,
        initial: Event,
    ) -> Response
    where
        I: ChunkGenerator + Send + 'static,
        I::Chunk: Serialize + Send + 'static,
        R: ProtocolResponse<ChunkGenerator = I> + Serialize,
    {
        let Preprocessed { prepared, tokenized, lease, heavy, reservation } = work;
        let (prompt, max_new_tokens, spliced, rollback_points) = match self.admit(&prepared, tokenized) {
            Admission::Ready {
                prompt,
                max_new_tokens,
                spliced,
                rollback_points,
            } => (prompt, max_new_tokens, spliced, rollback_points),
            Admission::Reject(response) => return response,
        };
        let Prepared {
            mut meta,
            request,
            hints,
            class,
            custom_tools,
            ..
        } = prepared;
        meta.sampling = self.sampling(
            request.inference_options.temperature,
            request.inference_options.top_p,
            &hints,
        );
        meta.class = class;
        meta.agent = hints.agent.is_some();
        // Tool-schema defaults of this request: the splice key of the turn it
        // generates drops arguments equal to them (see splice.rs).
        let defaults = prompt::tool_defaults_of(&request.conversation.tools);
        if let Some(response) = self.memory_guard(&meta) {
            return response;
        }
        let prompt_len = prompt.len();
        let job = Job {
            request_id: meta.id.clone(),
            prompt,
            eos_ids: vec![self.inner.eos_id],
            max_new_tokens,
            affinity: hints.affinity.clone(),
            class,
            agent: hints.agent.clone(),
            sampling: meta.sampling,
            rollback_points,
        };
        let rx = match self.inner.engine.submit_reserved(job, reservation.expect("generation reservation")) {
            Ok(rx) => rx,
            Err(error) => return self.submit_error(&meta, error),
        };
        if spliced.spliced > 0 && self.inner.config.log_requests {
            eprintln!("[mirage] {} spliced {} generated assistant turn(s)", meta.id, spliced.spliced);
        }
        let tap = Arc::new(Tap::default());
        *tap.splice.lock().expect("tap") = Some(spliced);
        let capture = Arc::new(Mutex::new(TurnCapture::default()));
        let processor = StreamProcessor::new(
            RecordingGenerator::new(generator, capture.clone()),
            request.parsing_options,
        )
        .with_tokenizer(self.inner.tokenizer.clone());
        drop(request.conversation);
        drop(hints);
        drop(custom_tools);
        drop(lease);
        drop(heavy);
        // Anthropic streams carry progress while a long prefill runs (Claude
        // Code ignores pings; see ServiceConfig::stream_progress).
        let progress = self
            .inner
            .config
            .stream_progress
            .filter(|_| meta.stream && meta.protocol == Protocol::Anthropic);
        let start_by = progress.map(|period| tokio::time::Instant::now() + period);
        let processed = processor.process(inference_stream(rx, tap.clone(), prompt_len, start_by));
        let service = self.clone();

        if meta.stream {
            let body = stream! {
                let mut abandon = AbandonLog::new(service.clone(), meta.clone(), tap.clone());
                yield Ok::<Event, Infallible>(initial);
                let mut processed = pin!(processed);
                let mut progress_state = ProgressState::default();
                loop {
                    let waiting = progress.filter(|_| {
                        progress_state.started && tap.t_first_token.lock().expect("tap").is_none()
                    });
                    let item = match waiting {
                        Some(period) => match tokio::time::timeout(period, processed.next()).await {
                            Ok(item) => item,
                            Err(_) => {
                                yield Ok(progress_state.event());
                                continue;
                            }
                        },
                        None => processed.next().await,
                    };
                    let Some(item) = item else { break };
                    if let Some(message) = tap.failure() {
                        abandon.disarm();
                        service.log(&meta, &tap, &format!("failed: {message}"));
                        yield Ok(error_event(service.failure_kind(), &message));
                        return;
                    }
                    if let (Some(_), Ok(chunk)) = (progress, &item) {
                        if tap.t_first_token.lock().expect("tap").is_none() {
                            progress_state.observe(chunk);
                        }
                    }
                    match item.map_err(|error| error.to_string()).and_then(|chunk| encode_event::<R>(&chunk)) {
                        Ok(event) => {
                            // The first event written after a generated token
                            // reached the parser: the first model output the
                            // client sees (emit_ms).
                            if tap.t_first_token.lock().expect("tap").is_some() {
                                tap.t_first_emit.lock().expect("tap").get_or_insert_with(Instant::now);
                            }
                            yield Ok(event)
                        }
                        Err(message) => {
                            abandon.disarm();
                            service.log(&meta, &tap, &format!("failed: {message}"));
                            yield Ok(error_event(ErrorKind::Internal, &message));
                            return;
                        }
                    }
                }
                abandon.disarm();
                if let Some(message) = tap.failure() {
                    service.log(&meta, &tap, &format!("failed: {message}"));
                    yield Ok(error_event(service.failure_kind(), &message));
                    return;
                }
                service.record_turn(&meta, &tap, &capture, &defaults);
                service.log(&meta, &tap, "ok");
                if let Some(done) = R::done_message() {
                    yield Ok(Event::default().data(done));
                }
            };
            return Sse::new(body)
                .keep_alive(KeepAlive::new().interval(self.inner.config.keepalive).event(keepalive))
                .into_response();
        }

        let mut response = R::new(meta.id.clone(), meta.model.clone(), unix_now(), 0, 0);
        let mut abandon = AbandonLog::new(self.clone(), meta.clone(), tap.clone());
        let mut processed = pin!(processed);
        while let Some(item) = processed.next().await {
            match item {
                Ok(chunk) => response.append(chunk),
                Err(error) => {
                    abandon.disarm();
                    self.log(&meta, &tap, "failed");
                    return error_response(meta.protocol, ErrorKind::Internal, &error.to_string());
                }
            }
        }
        abandon.disarm();
        if let Some(message) = tap.failure() {
            self.log(&meta, &tap, &format!("failed: {message}"));
            return error_response(meta.protocol, self.failure_kind(), &message);
        }
        self.record_turn(&meta, &tap, &capture, &defaults);
        self.log(&meta, &tap, "ok");
        Json(response).into_response()
    }

    fn meta(&self, protocol: Protocol, prefix: &str, model: String, stream: bool) -> Meta {
        Meta {
            protocol,
            id: self.next_id(prefix),
            model,
            stream,
            thinking: false,
            effort: None,
            started: Instant::now(),
            sampling: None,
            class: RequestClass::Main,
            agent: false,
            preprocess: None,
        }
    }
}

impl V4Service {
    /// A failed generation is the backend's death when the backend is down
    /// (retryable for clients: Anthropic 529 overloaded_error, OpenAI 503,
    /// `retry-after`), else an internal error.
    fn failure_kind(&self) -> ErrorKind {
        if self.inner.engine.backend_healthy() {
            ErrorKind::Internal
        } else {
            ErrorKind::Unavailable
        }
    }

    /// Rule H: refuse new work while the host is below the memory floor.
    fn memory_guard(&self, meta: &Meta) -> Option<Response> {
        let floor = self.inner.config.mem_floor?;
        let available = mem_available()?;
        if available >= floor {
            return None;
        }
        eprintln!(
            "[mirage] {} refused: MemAvailable {} MiB below the {} MiB floor (Rule H)",
            meta.id,
            available >> 20,
            floor >> 20
        );
        Some(error_response(
            meta.protocol,
            ErrorKind::Overloaded,
            &format!(
                "Overloaded: host memory is below the serving floor ({} MiB available, {} MiB required)",
                available >> 20,
                floor >> 20
            ),
        ))
    }

    fn dump_prompt(&self, prepared: &Prepared, segments: &[Segment]) {
        let Some(dir) = &self.inner.config.dump_prompts else {
            return;
        };
        let card = self.inner.card;
        let conversation = &prepared.request.conversation;
        let n = self.inner.prompt_dumps.fetch_add(1, Ordering::Relaxed);
        let record = json!({
            "id": prepared.meta.id,
            "frontend": card.frontend,
            "thinking_mode": if conversation.thinking_mode { "thinking" } else { "chat" },
            "reasoning_effort": prepared.effort.0,
            "drop_thinking": self.inner.config.drop_thinking,
            "tool_choice_required": conversation.tool_choice == deepseek_recipe_core::tools::ToolChoice::Required,
            "messages": card.official_messages(conversation, self.inner.config.images),
            "prompt": prompt::join_segments(segments),
        });
        let _ = std::fs::create_dir_all(dir);
        let _ = std::fs::write(
            dir.join(format!("{n:06}-prompt.json")),
            serde_json::to_vec_pretty(&record).unwrap_or_default(),
        );
    }

    fn dump(&self, path: &str, headers: &HeaderMap, body: &[u8]) {
        let Some(dir) = &self.inner.config.dump_requests else {
            return;
        };
        let n = self.inner.dumps.fetch_add(1, Ordering::Relaxed);
        let headers: serde_json::Map<String, Value> = headers
            .iter()
            .filter(|(name, _)| !matches!(name.as_str(), "authorization" | "x-api-key"))
            .map(|(name, value)| {
                (name.to_string(), json!(value.to_str().unwrap_or("<binary>")))
            })
            .collect();
        let body = serde_json::from_slice::<Value>(body)
            .unwrap_or_else(|_| json!(String::from_utf8_lossy(body)));
        let file = dir.join(format!("{n:06}-{}.json", path.trim_matches('/').replace('/', "_")));
        let _ = std::fs::create_dir_all(dir);
        let _ = std::fs::write(
            file,
            serde_json::to_vec_pretty(&json!({"path": path, "headers": headers, "body": body}))
                .unwrap_or_default(),
        );
    }
}

fn parse_body(protocol: Protocol, body: &[u8]) -> Result<Value, Response> {
    serde_json::from_slice(body).map_err(|error| {
        error_response(
            protocol,
            ErrorKind::InvalidRequest,
            &format!("request body is not valid JSON: {error}"),
        )
    })
}

fn deserialize<T: serde::de::DeserializeOwned>(protocol: Protocol, value: Value) -> Result<T, Response> {
    serde_json::from_value(value).map_err(|error| {
        error_response(
            protocol,
            ErrorKind::InvalidRequest,
            &format!("invalid request: {error}"),
        )
    })
}

fn anthropic_error_event(kind: ErrorKind, message: &str) -> Event {
    Event::default()
        .event("error")
        .data(error_body(Protocol::Anthropic, kind, message).to_string())
}

fn failed_response_object(meta: &Meta, code: &str, message: &str) -> Value {
    json!({
        "id": meta.id, "object": "response", "created_at": unix_now(), "model": meta.model,
        "status": "failed", "completed_at": null,
        "error": {"code": code, "message": message},
        "incomplete_details": null, "output": [], "usage": null
    })
}

/// A Responses stream that fails before generation (Codex reads
/// `response.failed`; `context_length_exceeded` is fatal, not retried).
fn responses_failed_stream(meta: &Meta, code: &str, message: &str) -> Response {
    let mut created = failed_response_object(meta, code, message);
    created["status"] = json!("in_progress");
    created["error"] = Value::Null;
    let failed = failed_response_object(meta, code, message);
    let events = vec![
        Ok::<Event, Infallible>(Event::default().event("response.created").data(
            json!({"type": "response.created", "sequence_number": 0, "response": created}).to_string(),
        )),
        Ok(Event::default().event("response.failed").data(
            json!({"type": "response.failed", "sequence_number": 1, "response": failed}).to_string(),
        )),
    ];
    Sse::new(tokio_stream::iter(events)).into_response()
}

async fn anthropic_messages(
    State(service): State<V4Service>,
    headers: HeaderMap,
    body: Body,
) -> Response {
    let work = match service.preprocess(Protocol::Anthropic, headers, body, false, prepare_anthropic_messages).await {
        Ok(result) => result,
        Err(response) => return response,
    };
    let prepared = &work.prepared;
    let generator = MessagesRequest::chunk_generator(
        &prepared.request,
        prepared.meta.id.clone(),
        prepared.meta.model.clone(),
    );
    let ping = || Event::default().event("ping").data(r#"{"type": "ping"}"#);
    service
        .respond::<_, MessagesResponse>(work, generator, Arc::new(anthropic_error_event), ping(), ping())
        .await
}

async fn anthropic_count_tokens(
    State(service): State<V4Service>,
    headers: HeaderMap,
    body: Body,
) -> Response {
    let work = match service.preprocess(Protocol::Anthropic, headers, body, true, prepare_anthropic_count_tokens).await {
        Ok(result) => result,
        Err(response) => return response,
    };
    Json(json!({"input_tokens": work.tokenized.0.len()})).into_response()
}

async fn chat_completions(
    State(service): State<V4Service>,
    headers: HeaderMap,
    body: Body,
) -> Response {
    let work = match service.preprocess(Protocol::Chat, headers, body, false, prepare_chat_completions).await {
        Ok(result) => result,
        Err(response) => return response,
    };
    let prepared = &work.prepared;
    let generator = ChatCompletionRequest::chunk_generator(
        &prepared.request,
        prepared.meta.id.clone(),
        prepared.meta.model.clone(),
    )
    .with_include_usage(prepared.include_usage);
    let keepalive = match service.inner.config.chat_keepalive {
        ChatKeepalive::Comment => Event::default().comment("keepalive"),
        ChatKeepalive::EmptyChunk => Event::default().data(
            json!({
                "id": prepared.meta.id, "object": "chat.completion.chunk", "created": unix_now(),
                "model": prepared.meta.model, "choices": []
            })
            .to_string(),
        ),
    };
    let error_event = Arc::new(|_kind: ErrorKind, message: &str| {
        Event::default().data(
            json!({"error": {"message": message, "type": "server_error", "param": null, "code": "server_error"}})
                .to_string(),
        )
    });
    service
        .respond::<_, ChatCompletionResponse>(
            work,
            generator,
            error_event,
            keepalive,
            Event::default().comment("mirage"),
        )
        .await
}

async fn responses(
    State(service): State<V4Service>,
    headers: HeaderMap,
    body: Body,
) -> Response {
    let work = match service.preprocess(Protocol::Responses, headers, body, false, prepare_responses).await {
        Ok(result) => result,
        Err(response) => return response,
    };
    let prepared = &work.prepared;
    let generator = ResponsesRequest::chunk_generator(
        &prepared.request,
        prepared.meta.id.clone(),
        prepared.meta.model.clone(),
    )
    .with_custom_tool_names(prepared.custom_tools.clone());
    let failure_meta = prepared.meta.clone();
    let error_event = Arc::new(move |_kind: ErrorKind, message: &str| {
        Event::default().event("response.failed").data(
            json!({
                "type": "response.failed", "sequence_number": 0,
                "response": failed_response_object(&failure_meta, "server_error", message)
            })
            .to_string(),
        )
    });
    let keepalive = || Event::default().event("keepalive").data(r#"{"type":"keepalive"}"#);
    service
        .respond::<_, ResponsesResponse>(work, generator, error_event, keepalive(), keepalive())
        .await
}

fn model_object(service: &V4Service, id: &str) -> Value {
    let card = service.card();
    let mut object = json!({
        "id": id,
        "object": "model",
        "type": "model",
        "created": card.created.0,
        "created_at": card.created.1,
        "owned_by": "mirage",
        "display_name": card.display_name,
        "context_window": service.inner.engine.capacity(),
        "backend_model": service.inner.engine.backend_info().model,
    });
    if let Some(provenance) = service.inner.engine.backend_info().provenance.as_ref().filter(|p|
        p.architecture_profile() == Some("deepseek-v41-flash-1017-mxfp4-sm121a-v1")) {
        object["provenance"] = json!(provenance);
    }
    object
}

async fn list_models(State(service): State<V4Service>, headers: HeaderMap) -> Response {
    if let Err(response) = service.authorize(Protocol::Chat, &headers) {
        return response;
    }
    let id = service.inner.config.served_model.clone();
    Json(json!({
        "object": "list",
        "data": [model_object(&service, &id)],
        "has_more": false,
        "first_id": id,
        "last_id": id,
    }))
    .into_response()
}

async fn get_model(
    State(service): State<V4Service>,
    headers: HeaderMap,
    Path(id): Path<String>,
) -> Response {
    if let Err(response) = service.authorize(Protocol::Chat, &headers) {
        return response;
    }
    match service.resolve_model(Protocol::Chat, &id) {
        Ok(model) => Json(model_object(&service, &model)).into_response(),
        Err(response) => response,
    }
}

async fn health(State(service): State<V4Service>) -> Response {
    let engine = service.engine();
    let info = engine.backend_info();
    // A dead backend makes the service unhealthy (503) with the reason.
    let healthy = engine.backend_healthy();
    let status = if !healthy {
        "backend_down"
    } else if info.model.is_empty() {
        "starting"
    } else {
        "ok"
    };
    let code = if healthy {
        StatusCode::OK
    } else {
        StatusCode::SERVICE_UNAVAILABLE
    };
    (code, Json(json!({
        "status": status,
        "backend_failure": engine.backend_failure(),
        "frontend": service.card().frontend,
        "model": service.inner.config.served_model,
        "backend_model": info.model,
        "provenance": info.provenance.clone(),
        "vocab_size": info.vocab_size,
        "max_positions": engine.capacity(),
        "slots": engine.slots(),
        "rollback": info.rollback,
        // New subagent conversations start from another slot's state (V11f):
        // the backend forks and the service's MIRAGE_MIN_FORK_GAIN allows it.
        "fork": engine.forks_enabled(),
        // Subagent windows (v11h): with side slots, a subagent prompt over
        // `side_window` (side slot - output reserve) is refused as too long,
        // so clients may be given max_positions as their window; "none": no
        // side slots, subagents share the main window.
        "resident": engine.resident_status(),
        "output_window_policy": if engine.resident_status().is_some() { "reserve_full_budget" } else { "legacy" },
        "side_window_policy": if engine.resident_status().is_none() && engine.side_capacity().is_some() { "refuse" } else { "none" },
        "side_window": engine.resident_status().is_none().then(|| engine.side_capacity()).flatten().map(|side| {
            side.saturating_sub((service.inner.config.side_output_reserve.max(1) as usize).min(side.saturating_sub(1)))
        }),
        "prefill_chunk": info.prefill_chunk,
        "sampling": info.sampling,
        "queue_depth": engine.queue_depth(),
        "busy": engine.busy(),
        "stats": engine.stats(),
        "expert_store": engine.backend_stats().as_ref().and_then(expert_stats::healthz),
        "spliced_turns_cached": service.splice_store().len(),
        "spliced_turn_bytes": service.splice_store().bytes(),
        "splice_store_budget_bytes": service.splice_store().budget(),
        "token_cache_chunks": service.inner.token_cache.len(),
        "token_cache_bytes": service.inner.token_cache.bytes(),
        "token_cache_budget_bytes": service.inner.token_cache.budget(),
        "mem_available_bytes": mem_available(),
    })))
    .into_response()
}

async fn hello() -> StatusCode {
    StatusCode::OK
}

async fn not_found() -> Response {
    (
        StatusCode::NOT_FOUND,
        Json(error_body(Protocol::Chat, ErrorKind::NotFound, "no such endpoint")),
    )
        .into_response()
}

pub fn router(service: V4Service) -> Router {
    Router::new()
        .route("/v1/messages", post(anthropic_messages))
        .route("/v1/messages/count_tokens", post(anthropic_count_tokens))
        .route("/v1/chat/completions", post(chat_completions))
        .route("/v1/responses", post(responses))
        .route("/v1/models", get(list_models))
        .route("/v1/models/{id}", get(get_model))
        .route("/api/hello", get(hello))
        .route("/healthz", get(health))
        .fallback(not_found)
        .with_state(service)
        .layer(axum::extract::DefaultBodyLimit::max(64 * 1024 * 1024))
}

fn prepare_anthropic_messages(service: &V4Service, headers: &HeaderMap, body: &[u8]) -> Result<Prepared, Response> {
    let protocol = Protocol::Anthropic;
    service.dump("/v1/messages", headers, body);
    let mut value = match parse_body(protocol, body) {
        Ok(value) => value,
        Err(response) => return Err(response),
    };
    let mut hints = match protocol::normalize_anthropic(
        &mut value,
        service.inner.config.strip_attribution,
        header(&headers, "x-claude-code-session-id"),
    ) {
        Ok(hints) => hints,
        Err(message) => return Err(error_response(protocol, ErrorKind::InvalidRequest, &message)),
    };
    // Each subagent conversation keeps its own side slot (engine `plan`).
    hints.agent = header(&headers, "x-claude-code-agent-id").map(str::to_string);
    let class = match header(&headers, "x-claude-code-request-class") {
        Some("auxiliary") => RequestClass::Auxiliary,
        _ => RequestClass::Main,
    };
    let input: MessagesRequest = match deserialize(protocol, value) {
        Ok(input) => input,
        Err(response) => return Err(response),
    };
    let model = match service.resolve_model(protocol, &input.model) {
        Ok(model) => model,
        Err(response) => return Err(response),
    };
    let request = match input.convert(service.conversion_options()) {
        Ok(request) => request,
        Err(error) => return Err(V4Service::conversion_error(protocol, error)),
    };
    let meta = service.meta(protocol, "msg_", model, hints.stream);
    let prepared = service.finish_prepare(meta, request, hints, class, false);
    Ok(prepared)
}

fn prepare_anthropic_count_tokens(service: &V4Service, headers: &HeaderMap, body: &[u8]) -> Result<Prepared, Response> {
    let protocol = Protocol::Anthropic;
    let mut value = match parse_body(protocol, body) {
        Ok(value) => value,
        Err(response) => return Err(response),
    };
    service.dump("/v1/messages/count_tokens", headers, body);
    let hints = match protocol::normalize_anthropic(&mut value, service.inner.config.strip_attribution, None) {
        Ok(hints) => hints,
        Err(message) => return Err(error_response(protocol, ErrorKind::InvalidRequest, &message)),
    };
    let input: MessagesRequest = match deserialize(protocol, value) {
        Ok(input) => input,
        Err(response) => return Err(response),
    };
    let model = match service.resolve_model(protocol, &input.model) {
        Ok(model) => model,
        Err(response) => return Err(response),
    };
    let request = match input.convert(service.conversion_options()) {
        Ok(request) => request,
        Err(error) => return Err(V4Service::conversion_error(protocol, error)),
    };
    let meta = service.meta(protocol, "count_", model, false);
    let prepared = service.finish_prepare(meta, request, hints, RequestClass::Main, false);
    Ok(prepared)
}

fn prepare_chat_completions(service: &V4Service, headers: &HeaderMap, body: &[u8]) -> Result<Prepared, Response> {
    let protocol = Protocol::Chat;
    let mut value = match parse_body(protocol, body) {
        Ok(value) => value,
        Err(response) => return Err(response),
    };
    service.dump("/v1/chat/completions", headers, body);
    let hints = match protocol::normalize_chat(&mut value) {
        Ok(hints) => hints,
        Err(message) => return Err(error_response(protocol, ErrorKind::InvalidRequest, &message)),
    };
    let input: ChatCompletionRequest = match deserialize(protocol, value) {
        Ok(input) => input,
        Err(response) => return Err(response),
    };
    let model = match service.resolve_model(protocol, &input.model) {
        Ok(model) => model,
        Err(response) => return Err(response),
    };
    let include_usage = input.include_usage();
    let request = match input.convert(service.conversion_options()) {
        Ok(request) => request,
        Err(error) => return Err(V4Service::conversion_error(protocol, error)),
    };
    let meta = service.meta(protocol, "chatcmpl-", model, hints.stream);
    let prepared = service.finish_prepare(meta, request, hints, RequestClass::Main, include_usage);
    Ok(prepared)
}

fn prepare_responses(service: &V4Service, headers: &HeaderMap, body: &[u8]) -> Result<Prepared, Response> {
    let protocol = Protocol::Responses;
    let mut value = match parse_body(protocol, body) {
        Ok(value) => value,
        Err(response) => return Err(response),
    };
    service.dump("/v1/responses", headers, body);
    let hints = match protocol::normalize_responses(&mut value) {
        Ok(hints) => hints,
        Err(message) => return Err(error_response(protocol, ErrorKind::InvalidRequest, &message)),
    };
    let input: ResponsesRequest = match deserialize(protocol, value) {
        Ok(input) => input,
        Err(response) => return Err(response),
    };
    let model = match service.resolve_model(protocol, &input.model) {
        Ok(model) => model,
        Err(response) => return Err(response),
    };
    let mut custom_tools = input.custom_tool_names();
    let request = match input.convert(service.conversion_options()) {
        Ok(request) => request,
        Err(error) => return Err(V4Service::conversion_error(protocol, error)),
    };
    let meta = service.meta(protocol, "resp_", model, hints.stream);
    let mut prepared = service.finish_prepare(meta, request, hints, RequestClass::Main, false);
    custom_tools.extend(prepared.custom_tools.drain());
    prepared.custom_tools = custom_tools;
    Ok(prepared)
}

#[cfg(test)]
mod token_cache_tests {
    use super::*;
    use crate::{engine::EngineConfig, mock::{MockBackend, MockConfig}, model_card::DEEPSEEK_V41_FLASH, testing::byte_level_tokenizer};
    use std::sync::atomic::AtomicUsize;

    fn service(token_cache_budget: usize) -> V4Service {
        let engine = Engine::new(Arc::new(MockBackend::new(MockConfig { slots: vec![65536], vocab_size: 512, ..MockConfig::default() }, Arc::new(|_| vec![32]))), EngineConfig::default());
        let config = ServiceConfig { token_cache_budget, log_requests: false, ..ServiceConfig::for_card(&DEEPSEEK_V41_FLASH) };
        V4Service::new(&DEEPSEEK_V41_FLASH, engine, Arc::new(byte_level_tokenizer()), config).unwrap()
    }

    /// A conversation of `rounds` rounds: user text, then an assistant body
    /// the splice store holds (so each round's text is its own chunk).
    fn conversation(service: &V4Service, rounds: usize) -> Vec<Segment> {
        let mut segments = vec![Segment::Text(format!("{}system prompt", crate::dsv41::BOS)), Segment::Boundary];
        for round in 0..rounds {
            segments.push(Segment::Text(format!("{}question {round} with a tool result{}", crate::dsv41::USER, crate::dsv41::ASSISTANT)));
            let body = format!("answer {round}{}", crate::dsv41::EOS);
            service.inner.splice.record(&body, &body, vec![40 + round as u32], None);
            segments.push(Segment::AssistantBody { text: body.clone(), canonical: body, reasoning_dropped: false });
        }
        segments.push(Segment::Text(format!("{}the next question{}", crate::dsv41::USER, crate::dsv41::ASSISTANT)));
        segments
    }

    #[test]
    fn cached_chunks_give_the_tokens_of_tokenizing_the_text() {
        let off = service(0);
        let on = service(crate::splice::DEFAULT_TOKEN_CACHE_BYTES);
        let encodes = Arc::new(AtomicUsize::new(0));
        let counter = encodes.clone();
        *on.inner.encode_hook.lock().unwrap() = Some(Arc::new(move || { counter.fetch_add(1, Ordering::SeqCst); }));
        let expected = off.tokenize_segments(&conversation(&off, 3)).unwrap();
        let first = on.tokenize_segments(&conversation(&on, 3)).unwrap();
        assert_eq!(first, expected);
        assert_eq!(first.1.spliced, 3);
        let cold = encodes.swap(0, Ordering::SeqCst);
        assert_eq!(cold, 5, "system, three rounds, the last question");
        // The next request resends every chunk and adds one round: only the
        // new chunk is tokenized, and the tokens equal a cold tokenization.
        let second = on.tokenize_segments(&conversation(&on, 4)).unwrap();
        assert_eq!(second, off.tokenize_segments(&conversation(&off, 4)).unwrap());
        assert_eq!(encodes.load(Ordering::SeqCst), 1, "only round 3's question is new");
        assert_eq!(on.inner.token_cache.len(), 6);
        assert!(off.inner.token_cache.is_empty());
    }
}

#[cfg(test)]
mod admission_tests {
    #[test]
    fn composition_target_selects_api_name_from_registered_card() {
        let mut config=ServiceConfig::for_card(&crate::model_card::DEEPSEEK_V41_NVFP4);
        let target: crate::engine::TargetProvenance=serde_json::from_value(crate::engine::nvfp4_test_support::schema3()).unwrap();
        config.select_nvfp4_target(&target).unwrap();
        assert_eq!(config.served_model,"custom/model");
        assert_eq!(config.aliases,vec!["custom/model"]);
        assert!(!config.accept_any_model);
    }

    use super::*;
    use std::sync::{Condvar, atomic::{AtomicBool, AtomicUsize}};
    use axum::http::Request;
    use tower::ServiceExt;
    use crate::{engine::EngineConfig, mock::{MockBackend, MockConfig}, model_card::DEEPSEEK_V41_FLASH, testing::byte_level_tokenizer};

    struct Release(Arc<(Mutex<bool>, Condvar)>);
    impl Drop for Release {
        fn drop(&mut self) {
            *self.0.0.lock().unwrap() = true;
            self.0.1.notify_all();
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn detached_tokenizer_keeps_bytes_heavy_and_generation_until_it_finishes() {
        for path in ["/v1/messages", "/v1/chat/completions", "/v1/responses", "/v1/messages/count_tokens"] {
            let engine = Engine::new(Arc::new(MockBackend::new(MockConfig { slots: vec![65536], vocab_size: 512, ..MockConfig::default() }, Arc::new(|_| vec![32]))), EngineConfig { max_queue: 1, ..EngineConfig::default() });
            let config = ServiceConfig { preprocess_max_bytes: 4096, log_requests: false, ..ServiceConfig::for_card(&DEEPSEEK_V41_FLASH) };
            let service = V4Service::new(&DEEPSEEK_V41_FLASH, engine.clone(), Arc::new(byte_level_tokenizer()), config).unwrap();
            let gate = Arc::new((Mutex::new(false), Condvar::new()));
            let release = Release(gate.clone()); // Even a failed assertion releases the blocking task.
            let first = AtomicBool::new(true);
            let (entered_tx, mut entered_rx) = mpsc::unbounded_channel();
            *service.inner.encode_hook.lock().unwrap() = Some(Arc::new(move || {
                if first.swap(false, Ordering::SeqCst) {
                    entered_tx.send(()).unwrap();
                    let mut ready = gate.0.lock().unwrap();
                    while !*ready { ready = gate.1.wait(ready).unwrap(); }
                }
            }));
            let app = router(service.clone());
            let value = if path == "/v1/responses" { json!({"model":"m", "input":"hello", "max_output_tokens":2}) } else { json!({"model":"m", "max_tokens":2, "messages":[{"role":"user", "content":"hello"}]}) };
            let first = tokio::spawn(app.clone().oneshot(Request::post(path).body(Body::from(value.to_string())).unwrap()));
            tokio::time::timeout(Duration::from_secs(2), entered_rx.recv()).await.unwrap().unwrap();
            first.abort();
            assert!(first.await.unwrap_err().is_cancelled());

            let reservation = engine.try_reserve().unwrap();
            if path.ends_with("count_tokens") { assert!(engine.try_reserve().is_ok()); }
            else { assert!(engine.try_reserve().is_err(), "detached generation still owns admission: {path}"); }
            drop(reservation);
            let mut probe = service.inner.preprocess.try_enter().unwrap();
            assert!(probe.try_charge(4096).is_err(), "detached task still holds body/render bytes: {path}");
            assert!(tokio::time::timeout(Duration::from_millis(25), probe.acquire_heavy()).await.is_err(), "detached tokenizer still owns heavy permit: {path}");
            drop(probe);

            let polls = Arc::new(AtomicUsize::new(0));
            let poll_counter = polls.clone();
            let second_body = Body::from_stream(stream! {
                poll_counter.fetch_add(1, Ordering::SeqCst);
                yield Ok::<_, Infallible>(axum::body::Bytes::from(json!({"model":"m", "messages":[{"role":"user", "content":"next"}]}).to_string()));
            });
            let mut second = tokio::spawn(app.clone().oneshot(Request::post("/v1/messages/count_tokens").body(second_body).unwrap()));
            assert!(tokio::time::timeout(Duration::from_millis(25), &mut second).await.is_err());
            assert_eq!(polls.load(Ordering::SeqCst), 0, "heavy waiter must not read its body: {path}");
            for cheap in ["/healthz", "/v1/models"] {
                let response = tokio::time::timeout(Duration::from_secs(1), app.clone().oneshot(Request::get(cheap).body(Body::empty()).unwrap())).await.unwrap().unwrap();
                assert_eq!(response.status(), StatusCode::OK);
            }
            drop(release);
            let response = tokio::time::timeout(Duration::from_secs(2), second).await.unwrap().unwrap().unwrap();
            assert_eq!(response.status(), StatusCode::OK);
            assert_eq!(polls.load(Ordering::SeqCst), 1);
            let a = engine.try_reserve().unwrap();
            let b = engine.try_reserve().unwrap();
            drop((a, b));
            service.inner.preprocess.try_enter().unwrap().try_charge(4096).unwrap();
        }
    }
    #[test]
    fn native_target_no_target_model_display_preserves_legacy_shape() {
        let engine=Engine::new(Arc::new(MockBackend::new(MockConfig { slots:vec![65536],vocab_size:512,
            ..MockConfig::default() },Arc::new(|_|vec![32]))),EngineConfig::default());
        let config=ServiceConfig::for_card(&DEEPSEEK_V41_FLASH);
        assert!(config.accept_any_model);
        assert_eq!(config.aliases,DEEPSEEK_V41_FLASH.aliases);
        let service=V4Service::new(&DEEPSEEK_V41_FLASH,engine,Arc::new(byte_level_tokenizer()),config).unwrap();
        let object=model_object(&service,DEEPSEEK_V41_FLASH.served_model);
        assert!(object.get("provenance").is_none(),"no-target model field set changed");
    }

    #[tokio::test]
    async fn native_target_legacy_provenance_preserves_model_display_bytes() {
        use crate::engine::{BackendInfo, BackendRequest, BackendRun, SessionBackend, nvfp4_test_support};
        use crate::model_card::DEEPSEEK_V41_NVFP4;
        struct ReadyOnly(BackendInfo);
        impl SessionBackend for ReadyOnly {
            fn info(&self) -> &BackendInfo { &self.0 }
            fn start(&self, _:BackendRequest) -> Result<BackendRun,String> { Err("CPU model-display fixture".into()) }
        }
        for card in [&DEEPSEEK_V41_NVFP4, &DEEPSEEK_V41_FLASH] {
            for value in [nvfp4_test_support::schema1(), nvfp4_test_support::schema2(), nvfp4_test_support::schema3()] {
                let target:crate::engine::TargetProvenance=serde_json::from_value(value).unwrap();
                let mut config=ServiceConfig::for_card(card);
                if card.requires_nvfp4 { config.select_nvfp4_target(&target).unwrap(); }
                else { assert!(config.accept_any_model, "old native card has no target selected"); }
                let id=config.served_model.clone();
                let model=if card.requires_nvfp4 && target.is_selected() { target.model_id().to_string() }
                    else { card.backend_model.into() };
                let engine=Engine::new(Arc::new(ReadyOnly(BackendInfo { model:model.clone(),vocab_size:512,
                    slots:vec![65536],rollback:crate::engine::Rollback::Exact,prefill_chunk:1,
                    sampling:false,rollback_points:false,fork:false,provenance:Some(target.clone()),
                })),EngineConfig::default());
                let service=V4Service::new(card,engine,Arc::new(byte_level_tokenizer()),config).unwrap();
                let expected=json!({"id":id,"object":"model","type":"model","created":card.created.0,
                    "created_at":card.created.1,"owned_by":"mirage","display_name":card.display_name,
                    "context_window":65536,"backend_model":model});
                let list=json!({"object":"list","data":[expected.clone()],"has_more":false,"first_id":id,"last_id":id});
                let app=router(service);
                for (path,body) in [("/v1/models".to_string(),list),
                    (format!("/v1/models/{}",id.replace('/',"%2F")),expected)] {
                    let response=app.clone().oneshot(Request::get(&path).body(Body::empty()).unwrap()).await.unwrap();
                    assert_eq!(response.status(),StatusCode::OK);
                    let bytes=axum::body::to_bytes(response.into_body(),1<<20).await.unwrap();
                    assert_eq!(std::str::from_utf8(&bytes).unwrap(),body.to_string(),
                        "legacy model bytes changed: {} schema{} {path}",card.frontend,serde_json::to_value(&target).unwrap()["schema_version"]);
                }
            }
        }
    }

    #[tokio::test]
    async fn native_target_health_and_model_display_keep_alias_and_actual_identity() {
        use crate::engine::{BackendInfo, BackendRequest, BackendRun, SessionBackend, native_target_tests::native};
        struct ReadyOnly(BackendInfo);
        impl SessionBackend for ReadyOnly {
            fn info(&self) -> &BackendInfo { &self.0 }
            fn start(&self, _:BackendRequest) -> Result<BackendRun,String> { Err("CPU metadata only".into()) }
        }
        let mut target=native(); if let crate::engine::TargetProvenance::Pair(p) = &mut target { p.overlay_sha256=Some("d".repeat(64)); }
        target.validate_target().unwrap();
        let info=BackendInfo { model:target.model_id().to_string(),vocab_size:512,slots:vec![65536],
            rollback:crate::engine::Rollback::Exact,prefill_chunk:1,sampling:false,rollback_points:false,fork:false,
            provenance:Some(target.clone()) };
        let engine=Engine::new(Arc::new(ReadyOnly(info)),EngineConfig::default());
        let mut config=ServiceConfig::for_card(&DEEPSEEK_V41_FLASH);
        assert!(config.select_nvfp4_target(&target).is_err());
        config.select_target(&target).unwrap();
        assert_eq!(config.aliases,vec!["deepseek-v4.1-flash"]); assert!(!config.accept_any_model);
        assert_eq!(config.default_temperature,DEEPSEEK_V41_FLASH.default_temperature);
        assert_eq!(config.default_effort,DEEPSEEK_V41_FLASH.default_effort);
        let service=V4Service::new(&DEEPSEEK_V41_FLASH,engine,Arc::new(byte_level_tokenizer()),config).unwrap();
        let app=router(service);
        for path in ["/healthz","/v1/models","/v1/models/deepseek-v4.1-flash"] {
            let response=app.clone().oneshot(Request::get(path).body(Body::empty()).unwrap()).await.unwrap();
            assert_eq!(response.status(),StatusCode::OK);
            let bytes=axum::body::to_bytes(response.into_body(),1<<20).await.unwrap();
            let body:serde_json::Value=serde_json::from_slice(&bytes).unwrap();
            let obj=if path=="/v1/models" { &body["data"][0] } else { &body };
            assert_eq!(obj["backend_model"],target.model_id());
            assert_eq!(obj["provenance"],serde_json::to_value(&target).unwrap());
            assert_eq!(obj[if path=="/healthz" {"model"} else {"id"}],"deepseek-v4.1-flash");
        }
        let request=Request::post("/v1/messages/count_tokens").header("content-type","application/json")
            .body(Body::from(json!({"model":"deepseek-v4.1-flash","messages":[{"role":"user","content":"hi"}]}).to_string())).unwrap();
        assert_eq!(app.oneshot(request).await.unwrap().status(),StatusCode::OK);
    }

    #[tokio::test]
    async fn nvfp4_health_preserves_exact_provenance_shape() {
        use crate::engine::{BackendInfo, BackendRequest, BackendRun, SessionBackend, nvfp4_test_support};
        struct ReadyOnly(BackendInfo);
        impl SessionBackend for ReadyOnly {
            fn info(&self) -> &BackendInfo { &self.0 }
            fn start(&self, _: BackendRequest) -> Result<BackendRun, String> { Err("health-only fixture".into()) }
        }
        for target in [nvfp4_test_support::schema1(), nvfp4_test_support::schema2()] {
            let backend = ReadyOnly(BackendInfo {
                model: "cpu-health-fixture".into(), vocab_size: 512, slots: vec![65536],
                rollback: crate::engine::Rollback::Exact, prefill_chunk: 1,
                sampling: false, rollback_points: false, fork: false,
                provenance: Some(serde_json::from_value(target.clone()).unwrap()),
            });
            let engine = Engine::new(Arc::new(backend), EngineConfig::default());
            let service = V4Service::new(&DEEPSEEK_V41_FLASH, engine, Arc::new(byte_level_tokenizer()), ServiceConfig::for_card(&DEEPSEEK_V41_FLASH)).unwrap();
            let response = router(service).oneshot(Request::get("/healthz").body(Body::empty()).unwrap()).await.unwrap();
            assert_eq!(response.status(), StatusCode::OK);
            let bytes = axum::body::to_bytes(response.into_body(), 1 << 20).await.unwrap();
            let health: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
            assert_eq!(health["provenance"], target);
        }
    }

}
