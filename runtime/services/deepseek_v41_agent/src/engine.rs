//! Single-stream scheduler with token-prefix session reuse.
//!
//! The model backend owns a small number of persistent sessions ("slots"),
//! each holding the KV/compressor state of one token history. Agent CLIs resend
//! the whole conversation on every turn, so a new prompt usually extends the
//! history of the previous request. For every request the engine picks a slot,
//! computes the longest common prefix (LCP) between the slot's committed
//! history and the prompt, and asks the backend to keep `keep = min(LCP,
//! prompt_len - 1)` tokens and prefill only the suffix. At least one prompt
//! token is always run so that the logits for the first output token exist.
//!
//! The backend is a single TP2 program driven in lockstep over two hosts, so
//! exactly one generation runs at a time. Requests wait in a FIFO queue
//! (tokio's semaphore is fair) of bounded depth. A client that disconnects
//! while queued is dropped from the queue; a client that disconnects while
//! running cancels the backend, which stops at the next step boundary. The
//! state computed so far stays in the slot and remains reusable, so a client
//! retry after a stall resumes instead of restarting the prefill.
//!
//! The engine mirrors each slot's committed history (tokens whose state is
//! resident) and sends a digest of the kept prefix; the backend verifies it and
//! reports the digest of its full history after every request, so a desync
//! degrades to a full recompute instead of silently wrong output.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use serde::{Deserialize, Serialize};
use tokio::sync::{OwnedSemaphorePermit, Semaphore, mpsc};

/// FNV-1a 64 offset basis; the digest of an empty history.
pub const DIGEST_SEED: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

/// Extend a history digest by one token (FNV-1a over little-endian u32).
pub fn digest_push(mut digest: u64, token: u32) -> u64 {
    for byte in token.to_le_bytes() {
        digest ^= u64::from(byte);
        digest = digest.wrapping_mul(FNV_PRIME);
    }
    digest
}

pub fn digest(tokens: &[u32]) -> u64 {
    tokens
        .iter()
        .fold(DIGEST_SEED, |digest, &token| digest_push(digest, token))
}

/// How the backend realizes `keep < history.len()`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Rollback {
    /// Reset the session and recompute the kept prefix (always correct).
    Recompute,
    /// Roll the session state back in place. The backend may restore a
    /// checkpoint below `keep` and replay the kept tokens above it (V4: the
    /// window ring and compressor tails are snapshotted at request prompt
    /// ends and periodic positions); `done.reused` reports how many kept
    /// tokens were not recomputed.
    Exact,
}

/// Generic sampling parameters of one request (protocol v2 `sampling`).
/// `temperature <= 0` is greedy decoding; the backend defines the exact draw,
/// keyed by `seed` and the absolute position of each drawn token.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Sampling {
    pub temperature: f32,
    pub top_p: f32,
    /// 0 = no top-k cut.
    pub top_k: u32,
    pub seed: u64,
}

// Parameters are validated finite before they are built, so `==` is reflexive.
impl Eq for Sampling {}

impl Sampling {
    pub fn is_greedy(&self) -> bool {
        !(self.temperature > 0.0)
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct BackendInfo {
    pub model: String,
    pub vocab_size: u32,
    /// Position capacity of each slot.
    pub slots: Vec<usize>,
    pub rollback: Rollback,
    /// Largest prompt chunk the backend runs in one forward (1 = scalar).
    pub prefill_chunk: usize,
    /// The backend draws non-greedy tokens (`backend_ready.sampling`).
    pub sampling: bool,
    /// The backend accepts `generate.rollback_points`
    /// (`backend_ready.rollback_points`).
    pub rollback_points: bool,
    /// The backend starts a slot from another slot's state
    /// (`generate.fork_from`, `backend_ready.fork`).
    pub fork: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub provenance: Option<TargetProvenance>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(try_from = "PairTargetProvenanceWire")]
pub struct PairTargetProvenance {
    pub schema_version: u32,
    pub kind: String,
    pub model_id: String,
    pub source_revision: String,
    pub kernel_id: String,
    pub target_sm: String,
    pub code_arch: String,
    pub overlay_sha256: Option<String>,
    pub quantization_id: String,
    pub package_sha256: [String; 2],
    pub build_id: String,
    pub activation_sha256: [String; 2],
    pub block_bytes: u64,
    pub workspace_bytes_per_token: u64,
    pub layout_sha256: String,
    pub served_model: String,
    /// Schema2 ordered-pair release label, distinct from the package producer build_id.
    /// Equality does not authenticate executable bytes.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub release_build_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub architecture_profile: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub composition_sha256: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub source_layout_sha256: Option<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PairTargetProvenanceWire {
    pub schema_version: u32,
    pub kind: String,
    pub model_id: String,
    pub source_revision: String,
    pub kernel_id: String,
    pub target_sm: String,
    pub code_arch: String,
    #[serde(deserialize_with = "deserialize_nullable_digest")]
    pub overlay_sha256: Option<String>,
    pub quantization_id: String,
    pub package_sha256: [String; 2],
    pub build_id: String,
    pub activation_sha256: [String; 2],
    pub block_bytes: u64,
    pub workspace_bytes_per_token: u64,
    pub layout_sha256: String,
    pub served_model: String,
    #[serde(default, deserialize_with = "deserialize_release_build_id")]
    release_build_id: Option<String>,
    #[serde(default, deserialize_with = "deserialize_release_build_id")]
    architecture_profile: Option<String>,
    #[serde(default, deserialize_with = "deserialize_release_build_id")]
    composition_sha256: Option<String>,
    #[serde(default, deserialize_with = "deserialize_release_build_id")]
    source_layout_sha256: Option<String>,
}

fn deserialize_nullable_digest<'de, D: serde::Deserializer<'de>>(d: D) -> Result<Option<String>, D::Error> {
    Option::<String>::deserialize(d)
}

fn deserialize_release_build_id<'de, D: serde::Deserializer<'de>>(d: D) -> Result<Option<String>, D::Error> {
    // A present null key is forbidden in both target schemas.
    String::deserialize(d).map(Some)
}

impl TryFrom<PairTargetProvenanceWire> for PairTargetProvenance {
    type Error = String;
    fn try_from(w: PairTargetProvenanceWire) -> Result<Self, Self::Error> {
        match (w.schema_version, w.release_build_id.as_deref()) {
            (1, None) => {},
            (2 | 3, Some(id)) if id.len() == 64 && id.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) => {},
            _ => return Err("target provenance schema/release identity differs".into()),
        }
        if w.schema_version < 3 && (w.overlay_sha256.is_none() || w.architecture_profile.is_some() ||
            w.composition_sha256.is_some() || w.source_layout_sha256.is_some()) {
            return Err("legacy provenance field set differs".into());
        }
        let value = Self {
            schema_version: w.schema_version,
            kind: w.kind,
            model_id: w.model_id,
            source_revision: w.source_revision,
            kernel_id: w.kernel_id,
            target_sm: w.target_sm,
            code_arch: w.code_arch,
            overlay_sha256: w.overlay_sha256,
            quantization_id: w.quantization_id,
            package_sha256: w.package_sha256,
            build_id: w.build_id,
            activation_sha256: w.activation_sha256,
            block_bytes: w.block_bytes,
            workspace_bytes_per_token: w.workspace_bytes_per_token,
            layout_sha256: w.layout_sha256,
            served_model: w.served_model,
            release_build_id: w.release_build_id,
            architecture_profile: w.architecture_profile,
            composition_sha256: w.composition_sha256,
            source_layout_sha256: w.source_layout_sha256,
        };
        if value.schema_version == 3 { value.validate_target()?; }
        Ok(value)
    }
}

impl PairTargetProvenance {
    /// Closed target compatibility shared with native readiness admission.
    pub fn validate_target(&self) -> Result<(), String> {
        if self.architecture_profile.as_deref() != Some("deepseek-v41-flash-1017-mxfp4-sm121a-v1") {
            return self.validate_nvfp4();
        }
        let hex = |s: &str, n| s.len() == n && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'));
        let name = |s: &str| !s.is_empty() && s.len() <= 256 && s.as_bytes()[0].is_ascii_alphanumeric() &&
            s.bytes().all(|b| b.is_ascii_alphanumeric() || b"._/-".contains(&b)) &&
            s.split('/').all(|p| !matches!(p, "" | "." | ".."));
        if self.schema_version != 3 || self.kind != "mirage.v41.target" ||
            self.model_id != "deepseek-ai/DeepSeek-V4.1-Flash-1017" ||
            self.source_revision != "1bae0e1088993b9b82de08f59de5be5a34e42170" ||
            self.kernel_id != "deepseek_v41.fp4_routed_expert.v1" ||
            self.layout_sha256 != "adf2142788fc99e43023cc1f76d5ef1f73bce8b39969d61352f59d29297026ad" ||
            self.build_id != "ce7c85f2696a95e8e4fbdc1361becc4e0d57797c176a4f6651ae58df799b546a" ||
            self.block_bytes != 18_800_640 || self.workspace_bytes_per_token != 52_480 ||
            self.quantization_id != "fp4-e2m1-ue8m0-group32-v1" ||
            self.target_sm != "sm_121" || self.code_arch != "sm_121a" || !name(&self.served_model) ||
            self.overlay_sha256.as_deref().is_some_and(|s| !hex(s, 64)) ||
            [self.release_build_id.as_deref(), self.composition_sha256.as_deref(), self.source_layout_sha256.as_deref()]
                .iter().any(|s| !s.is_some_and(|s| hex(s, 64))) ||
            self.package_sha256.iter().chain(self.activation_sha256.iter()).any(|s| !hex(s, 64)) {
            return Err("native target manifest compatibility differs".into());
        }
        Ok(())
    }

    pub fn validate_nvfp4(&self) -> Result<(), String> {
        let hex = |s: &str, n| s.len() == n && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'));
        let name = |s: &str| !s.is_empty() && s.len() <= 256 && s.as_bytes()[0].is_ascii_alphanumeric() &&
            s.bytes().all(|b| b.is_ascii_alphanumeric() || b"._/-".contains(&b)) &&
            s.split('/').all(|p| !matches!(p, "" | "." | ".."));
        let selected = self.schema_version == 3;
        let identity = if selected {
            self.architecture_profile.as_deref() == Some("deepseek-v41-flash-nvfp4-sm121a-v1") &&
            self.composition_sha256.as_deref().is_some_and(|s| hex(s, 64)) &&
            self.source_layout_sha256.as_deref().is_some_and(|s| hex(s, 64)) &&
            name(&self.model_id) && name(&self.served_model) && hex(&self.source_revision, 40) &&
            self.overlay_sha256.as_deref().is_none_or(|s| hex(s, 64))
        } else {
            self.model_id == "nvidia/DeepSeek-V4.1-Flash-NVFP4" &&
            self.source_revision == "3431dde3247c13b5957f682b1e3c6fcae2566079" &&
            self.served_model == "deepseek-v4.1-flash" &&
            self.overlay_sha256.as_deref() == Some("5a777976d86d03b681fde951c08908bc49e3b243007e8cfed3c1934bcb07a2c5")
        };
        // Routed-Expert identities: EP2 full blocks under the probed layout, or
        // the TP2 column split (nvfp4_colsplit.hpp), whose layout digest the
        // native activation binds to its package (as target_manifest.cpp).
        let ep2 = self.kernel_id == "deepseek_v41.nvfp4_routed_expert.v1" && self.block_bytes == 19_910_656 &&
            self.layout_sha256 == "297ec0ff95e41a73bf4a86c761747f52881e7165873a6c320753e353fffd2510";
        let column_split = self.kernel_id == "deepseek_v41.nvfp4_routed_expert.colsplit2.v1" &&
            self.block_bytes == 9_957_376 && hex(&self.layout_sha256, 64);
        if !identity || self.kind != "mirage.v41.target" || !(ep2 || column_split) || self.target_sm != "sm_121" ||
            self.code_arch != "sm_121a" || self.quantization_id != "nvfp4-e2m1-e4m3-group16-w4a4-v1" ||
            self.workspace_bytes_per_token != 11_149_568 ||
            !hex(&self.build_id, 64) || self.package_sha256.iter().chain(self.activation_sha256.iter()).any(|s| !hex(s, 64)) {
            return Err("NVFP4 target manifest compatibility differs".into());
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged, try_from = "TargetProvenanceWire")]
pub enum TargetProvenance {
    Pair(PairTargetProvenance),
    Pipeline(PipelineTargetProvenance),
}

#[derive(Deserialize)]
#[serde(untagged)]
enum TargetProvenanceWire {
    Pair(PairTargetProvenance),
    Pipeline(PipelineTargetProvenance),
}
impl TryFrom<TargetProvenanceWire> for TargetProvenance {
    type Error = String;
    fn try_from(value: TargetProvenanceWire) -> Result<Self, String> {
        match value {
            TargetProvenanceWire::Pair(p) => Ok(Self::Pair(p)),
            TargetProvenanceWire::Pipeline(p) => { p.validate()?; Ok(Self::Pipeline(p)) }
        }
    }
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PipelineRankProvenance {
    pub global_rank: u32,
    pub node: String,
    pub stage: u32,
    pub tp_rank: u32,
    pub layer_begin: u32,
    pub layer_end: u32,
    pub composition_sha256: String,
    pub package_sha256: String,
    pub activation_sha256: String,
    pub profile_sha256: String,
    pub subset_sha256: String,
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PipelinePerformancePolicy {
    pub joint_decode: u32,
    pub speculation: bool,
    pub lookahead: bool,
    pub prefill_overlap: bool,
    pub prefill_mode: String,
    pub quantum: usize,
    pub duty_percent: usize,
    pub paired_gathered_quant: bool,
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PipelineTargetProvenance {
    pub schema_version: u32,
    pub kind: String,
    pub architecture_profile: String,
    pub execution_profile: String,
    pub model_id: String,
    pub source_revision: String,
    pub served_model: String,
    pub composition_sha256: String,
    pub source_lock_sha256: String,
    pub source_layout_sha256: String,
    pub overlay_manifest_sha256: String,
    pub kernel_layout_sha256: String,
    pub target_sha256: String,
    pub release_build_id: String,
    pub topology_sha256: String,
    pub performance_sha256: String,
    pub transport_sha256: String,
    pub performance_policy: PipelinePerformancePolicy,
    pub ranks: [PipelineRankProvenance; 4],
}
impl PipelineTargetProvenance {
    pub fn validate(&self) -> Result<(), String> {
        let hex = |s: &str| s.len() == 64 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'));
        let policy = &self.performance_policy;
        if self.schema_version != 1 || self.kind != "mirage.v41.pipeline-target" ||
            self.architecture_profile != "deepseek-v41-flash-1017-mxfp4-sm121a-v1" ||
            self.execution_profile != "deepseek-v41-flash-1017-tp2pp2-v1" ||
            self.model_id != "deepseek-ai/DeepSeek-V4.1-Flash-1017" ||
            self.source_revision != "1bae0e1088993b9b82de08f59de5be5a34e42170" ||
            self.kernel_layout_sha256 != "adf2142788fc99e43023cc1f76d5ef1f73bce8b39969d61352f59d29297026ad" ||
            self.served_model.is_empty() || self.served_model.len() > 256 ||
            !self.served_model.bytes().all(|b| b.is_ascii_alphanumeric() || b"._/-".contains(&b)) ||
            self.served_model.split('/').any(|p| matches!(p, "" | "." | "..")) ||
            [&self.composition_sha256, &self.source_lock_sha256, &self.source_layout_sha256,
             &self.overlay_manifest_sha256, &self.target_sha256, &self.release_build_id,
             &self.topology_sha256, &self.performance_sha256, &self.transport_sha256].iter().any(|s| !hex(s)) ||
            policy.joint_decode != 0 || policy.speculation || policy.lookahead || policy.paired_gathered_quant ||
            policy.prefill_mode != "fixed" || !matches!((policy.quantum, policy.duty_percent), (16384,75) | (32768,100)) {
            return Err("pipeline provenance identity/performance policy differs".into());
        }
        for (index, rank) in self.ranks.iter().enumerate() {
            if rank.global_rank as usize != index || rank.node != ["A", "B", "D", "C"][index] ||
                rank.stage as usize != index / 2 || rank.tp_rank as usize != index % 2 ||
                rank.layer_begin as usize != index / 2 * 20 || rank.layer_end as usize != (index / 2 + 1) * 20 ||
                rank.composition_sha256 != self.composition_sha256 ||
                [&rank.package_sha256, &rank.activation_sha256, &rank.profile_sha256, &rank.subset_sha256]
                    .iter().any(|s| !hex(s)) || self.ranks[..index].iter().any(|prior|
                    prior.package_sha256 == rank.package_sha256 || prior.activation_sha256 == rank.activation_sha256 ||
                    prior.profile_sha256 == rank.profile_sha256 || prior.subset_sha256 == rank.subset_sha256) {
                return Err("pipeline provenance ordered rank/composition differs".into());
            }
        }
        Ok(())
    }
}
impl TargetProvenance {
    pub fn validate_target(&self) -> Result<(), String> { match self {
        Self::Pair(p) => p.validate_target(), Self::Pipeline(p) => p.validate(),
    }}
    pub fn validate_nvfp4(&self) -> Result<(), String> { match self {
        Self::Pair(p) => p.validate_nvfp4(), Self::Pipeline(_) => Err("pipeline target is native MXFP4".into()),
    }}
    pub fn is_selected(&self) -> bool { match self { Self::Pair(p) => p.schema_version == 3, Self::Pipeline(_) => true } }
    pub fn model_id(&self) -> &str { match self { Self::Pair(p) => &p.model_id, Self::Pipeline(p) => &p.model_id } }
    pub fn served_model(&self) -> &str { match self { Self::Pair(p) => &p.served_model, Self::Pipeline(p) => &p.served_model } }
    pub fn architecture_profile(&self) -> Option<&str> { match self { Self::Pair(p) => p.architecture_profile.as_deref(), Self::Pipeline(p) => Some(&p.architecture_profile) } }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BackendRequest {
    pub request_id: String,
    pub slot: usize,
    pub keep: usize,
    pub keep_digest: u64,
    pub append: Vec<u32>,
    pub eos_ids: Vec<u32>,
    pub max_new_tokens: u32,
    /// `None` = greedy.
    pub sampling: Option<Sampling>,
    /// Absolute prompt positions worth a backend checkpoint (message
    /// boundaries other conversations share); empty unless the backend
    /// advertises `rollback_points`.
    pub rollback_points: Vec<usize>,
    /// `keep` and `keep_digest` name a prefix of this slot's history, which
    /// replaces `slot`'s own (only when the backend advertises `fork`).
    pub fork_from: Option<usize>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum StopReason {
    Eos,
    MaxNewTokens,
    Cancelled,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BackendEvent {
    /// The prompt suffix has been prefilled; the first token follows.
    Prefilled { reused: usize, position: usize },
    Progress { position: usize },
    Token(u32),
    /// Terminal. `position` is the committed history length afterwards;
    /// `sampling` echoes the parameters the tokens were drawn with; `stats`
    /// are the backend's optional per-request statistics (`done.stats`).
    Done {
        stop: StopReason,
        position: usize,
        reused: usize,
        digest: u64,
        sampling: Option<Sampling>,
        stats: Option<serde_json::Value>,
    },
    /// Terminal. The backend has reset the slot to an empty history.
    Error { message: String },
}

pub type CancelFn = Box<dyn FnOnce() + Send>;

pub struct BackendRun {
    pub events: mpsc::UnboundedReceiver<BackendEvent>,
    pub cancel: CancelFn,
}

/// A model backend that keeps token histories across requests.
pub trait SessionBackend: Send + Sync + 'static {
    fn info(&self) -> &BackendInfo;
    fn cursor_backend(&self) -> Option<&dyn crate::cursor_backend::CursorBackend> {
        None
    }
    fn start(&self, request: BackendRequest) -> Result<BackendRun, String>;
    fn is_healthy(&self) -> bool {
        true
    }
    /// Why the backend is unhealthy (e.g. its exit status), once it is.
    fn failure(&self) -> Option<String> {
        None
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RequestClass {
    #[default]
    Main,
    /// Side requests (titles, classifiers, prompt suggestions, summaries).
    /// With more than one slot they go where they save the most prefill
    /// overall: the prefix they reuse in a slot minus the conversation history
    /// they would evict there (which that conversation must recompute on its
    /// next turn). So a side request that extends a conversation (a prompt
    /// suggestion: the whole conversation plus one message) shares its slot,
    /// and an unrelated or only partly shared one runs in another slot; on
    /// ties the smallest slot that fits. See [`Engine::plan`] for main-class
    /// requests of the main thread and of subagents.
    Auxiliary,
}

#[derive(Clone, Debug)]
pub struct Job {
    pub request_id: String,
    pub prompt: Vec<u32>,
    pub eos_ids: Vec<u32>,
    pub max_new_tokens: u32,
    /// Conversation identity hint (Claude Code session id, Codex
    /// prompt_cache_key); used to keep a conversation on its slot.
    pub affinity: Option<String>,
    pub class: RequestClass,
    /// The subagent the request belongs to (Claude Code's
    /// `x-claude-code-agent-id`); `None` for the client's main thread.
    pub agent: Option<String>,
    /// `None` (or a greedy value) decodes greedily.
    pub sampling: Option<Sampling>,
    /// Prompt positions of message boundaries other conversations are likely
    /// to share (end of the system/tools block, of the first user message);
    /// forwarded to backends that keep rollback checkpoints.
    pub rollback_points: Vec<usize>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum JobEvent {
    Scheduled {
        slot: usize,
        prompt_tokens: usize,
        /// Planned reuse: `kept`, or 0 when a recompute backend replays it.
        cached_tokens: usize,
        /// The prefix of the slot history the request keeps (`keep`).
        kept: usize,
        queued_ms: u64,
        /// History rows of the chosen bank the request discards (the bank's
        /// length beyond the kept prefix; all of it when the request forks
        /// another bank's prefix into it). Resident scheduler only.
        evicted: Option<usize>,
    },
    Prefilled {
        reused: usize,
        prefill_ms: u64,
    },
    Token(u32),
    Finished {
        stop: StopReason,
        completion_tokens: usize,
        /// Prompt tokens the backend did not recompute (`done.reused`).
        reused: usize,
        /// The backend's per-request statistics (`done.stats`), if any.
        stats: Option<serde_json::Value>,
    },
    Failed(String),
}

/// Public response receiver. Resident output never passes through an unbounded bridge.
pub enum JobEvents {
    Legacy(mpsc::UnboundedReceiver<JobEvent>),
    Resident(crate::resident_mailbox::Receiver),
}
impl std::fmt::Debug for JobEvents {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result { f.write_str("JobEvents") }
}
impl JobEvents {
    pub async fn recv(&mut self) -> Option<JobEvent> {
        match self { Self::Legacy(rx) => rx.recv().await, Self::Resident(rx) => rx.recv().await }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SubmitError {
    EmptyPrompt,
    ContextLimit {
        prompt_tokens: usize,
        max_new_tokens: usize,
        capacity: usize,
    },
    QueueFull {
        depth: usize,
    },
    Unavailable(String),
}

impl std::fmt::Display for SubmitError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::EmptyPrompt => f.write_str("the rendered prompt is empty"),
            Self::ContextLimit {
                prompt_tokens,
                max_new_tokens,
                capacity,
            } => write!(
                f,
                "prompt ({prompt_tokens}) plus max_new_tokens ({max_new_tokens}) exceeds the context capacity ({capacity})"
            ),
            Self::QueueFull { depth } => write!(f, "request queue is full ({depth} waiting)"),
            Self::Unavailable(message) => write!(f, "model backend unavailable: {message}"),
        }
    }
}

#[derive(Clone, Debug)]
pub struct EngineConfig {
    /// Maximum number of requests waiting for the backend.
    pub max_queue: usize,
    /// Shorter common prefixes do not count as a reuse match when choosing a
    /// slot (every prompt shares at least the BOS token).
    pub min_reuse_tokens: usize,
    /// A new conversation in a slot starts from another slot's state when
    /// that shares at least this many more prompt tokens (a fork costs a
    /// state copy, about as much as prefilling a few hundred tokens).
    pub min_fork_gain: usize,
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            max_queue: 16,
            min_reuse_tokens: 64,
            min_fork_gain: 1024,
        }
    }
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct EngineStats {
    pub requests: u64,
    pub completed: u64,
    pub failed: u64,
    pub cancelled: u64,
    pub abandoned_in_queue: u64,
    pub prompt_tokens: u64,
    pub cached_tokens: u64,
    pub prefilled_tokens: u64,
    pub generated_tokens: u64,
    pub desyncs: u64,
    /// Requests decoded with sampling.
    pub sampled: u64,
    /// Sampling requests decoded greedily because the backend cannot sample.
    pub greedy_fallbacks: u64,
    /// `done` events whose sampling echo differed from the request.
    pub sampling_mismatches: u64,
    /// Requests that started their slot from another slot's state.
    pub forks: u64,
    pub last_prefill_tokens_per_s: f64,
    pub last_decode_tokens_per_s: f64,
}

#[derive(Clone, Debug, Serialize)]
pub struct SlotSnapshot {
    pub capacity: usize,
    pub tokens: usize,
    pub valid: bool,
    pub affinity: Option<String>,
    /// The history is the main thread's conversation.
    pub main: bool,
    /// The subagent whose conversation the slot holds.
    pub agent: Option<String>,
}

/// Whose conversation a slot holds: set by the last main-class request that
/// ran on it (side requests leave it as it is).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
enum Owner {
    #[default]
    None,
    /// The client's main thread (requests without an agent id).
    Main,
    /// A subagent conversation (Claude Code's `x-claude-code-agent-id`).
    Agent(String),
}

struct Slot {
    capacity: usize,
    tokens: Vec<u32>,
    /// digests[i] is the digest of tokens[..i].
    digests: Vec<u64>,
    last_used: u64,
    affinity: Option<String>,
    /// False after a desync: the mirror is empty and the next request keeps 0.
    valid: bool,
    owner: Owner,
}

impl Slot {
    fn new(capacity: usize) -> Self {
        Self {
            capacity,
            tokens: Vec::new(),
            digests: vec![DIGEST_SEED],
            last_used: 0,
            affinity: None,
            valid: true,
            owner: Owner::None,
        }
    }

    fn truncate(&mut self, length: usize) {
        self.tokens.truncate(length);
        self.digests.truncate(length + 1);
    }

    fn extend(&mut self, tokens: &[u32]) {
        self.tokens.reserve(tokens.len());
        self.digests.reserve(tokens.len());
        for &token in tokens {
            let next = digest_push(*self.digests.last().expect("seed digest"), token);
            self.tokens.push(token);
            self.digests.push(next);
        }
    }

    fn invalidate(&mut self) {
        self.truncate(0);
        self.valid = false;
        self.owner = Owner::None;
    }
}

struct State {
    slots: Vec<Slot>,
    tick: u64,
    stats: EngineStats,
    /// The backend's latest per-request statistics (`done.stats`).
    backend_stats: Option<serde_json::Value>,
}

/// A single generation reservation. It can only be submitted once, and its
/// shared backing owner may outlive a cancelled HTTP caller in blocking work.
pub struct AdmissionPermit {
    owner: std::sync::Weak<Engine>,
    _permit: Arc<OwnedSemaphorePermit>,
}

pub struct Engine {
    resident: Option<crate::resident_scheduler::Handle>,
    backend: Arc<dyn SessionBackend>,
    config: EngineConfig,
    permits: Arc<Semaphore>,
    reservations: Arc<Semaphore>,
    waiting: AtomicUsize,
    running: AtomicBool,
    state: Mutex<State>,
}

pub fn common_prefix(left: &[u32], right: &[u32]) -> usize {
    left.iter()
        .zip(right)
        .take_while(|(left, right)| left == right)
        .count()
}

/// Slot choice and kept prefix for one job.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Plan {
    pub slot: usize,
    pub keep: usize,
    pub keep_digest: u64,
    pub lcp: usize,
    /// Tokens that will not be recomputed: `keep`, unless a recompute
    /// rollback replays the kept prefix after a reset.
    pub reused: usize,
    /// The slot whose history prefix of `keep` tokens replaces the chosen
    /// slot's (a new conversation starting from another slot's state).
    pub fork_from: Option<usize>,
}

impl Engine {
    pub fn new(backend: Arc<dyn SessionBackend>, config: EngineConfig) -> Arc<Self> {
        let slots = backend.info().slots.iter().map(|&c| Slot::new(c)).collect();
        Arc::new(Self {
            resident: None,
            backend,
            reservations: Arc::new(Semaphore::new(config.max_queue.saturating_add(1))),
            config,
            permits: Arc::new(Semaphore::new(1)),
            waiting: AtomicUsize::new(0),
            running: AtomicBool::new(false),
            state: Mutex::new(State {
                slots,
                tick: 0,
                stats: EngineStats::default(),
                backend_stats: None,
            }),
        })
    }

    /// Explicit schema3 mode; all slots retain their advertised capacity.
    pub fn new_resident(
        backend: Arc<dyn SessionBackend>, config: EngineConfig,
        resident_config: crate::resident_scheduler::ResidentConfig,
    ) -> Result<Arc<Self>, String> {
        let resident = crate::resident_scheduler::Handle::new(backend.clone(), config.clone(), resident_config)?;
        let capacity = resident.snapshot().status.admission_capacity;
        Ok(Arc::new(Self {
            resident: Some(resident), backend, config,
            reservations: Arc::new(Semaphore::new(capacity)),
            permits: Arc::new(Semaphore::new(1)), waiting: AtomicUsize::new(0), running: AtomicBool::new(false),
            state: Mutex::new(State { slots: Vec::new(), tick: 0, stats: EngineStats::default(), backend_stats: None }),
        }))
    }

    pub fn resident_status(&self) -> Option<crate::resident_scheduler::ResidentStatus> {
        self.resident.as_ref().map(|resident| resident.snapshot().status)
    }

    pub fn backend_info(&self) -> &BackendInfo {
        self.backend.info()
    }

    /// Largest position capacity of any slot.
    pub fn capacity(&self) -> usize {
        self.backend.info().slots.iter().copied().max().unwrap_or(0)
    }

    /// The window of a side slot (the largest; `None` without side slots): a
    /// subagent conversation's window (slot 0 is the main thread's).
    pub fn side_capacity(&self) -> Option<usize> {
        self.backend.info().slots.iter().skip(1).copied().max()
    }

    pub fn stats(&self) -> EngineStats {
        if let Some(resident) = &self.resident { return resident.snapshot().stats; }
        self.state.lock().expect("engine state").stats.clone()
    }

    /// New conversations may start from another slot's state: the backend
    /// forks, rolls back exactly, and `min_fork_gain` is not disabled
    /// (`usize::MAX`, `MIRAGE_MIN_FORK_GAIN=0`).
    pub fn forks_enabled(&self) -> bool {
        let info = self.backend.info();
        info.fork && info.rollback == Rollback::Exact && self.config.min_fork_gain != usize::MAX
    }

    /// The backend's statistics from its latest `done` that carried any.
    pub fn backend_stats(&self) -> Option<serde_json::Value> {
        self.state.lock().expect("engine state").backend_stats.clone()
    }

    pub fn slots(&self) -> Vec<SlotSnapshot> {
        if let Some(resident) = &self.resident { return resident.snapshot().slots; }
        let state = self.state.lock().expect("engine state");
        state
            .slots
            .iter()
            .map(|slot| SlotSnapshot {
                capacity: slot.capacity,
                tokens: slot.tokens.len(),
                valid: slot.valid,
                affinity: slot.affinity.clone(),
                main: slot.owner == Owner::Main,
                agent: match &slot.owner {
                    Owner::Agent(agent) => Some(agent.clone()),
                    _ => None,
                },
            })
            .collect()
    }

    pub fn queue_depth(&self) -> usize {
        if let Some(resident) = &self.resident { return resident.snapshot().status.queued; }
        self.waiting.load(Ordering::SeqCst)
    }

    pub fn busy(&self) -> bool {
        if let Some(resident) = &self.resident { return resident.snapshot().status.active != 0; }
        self.running.load(Ordering::SeqCst)
    }

    /// False once the backend died; `backend_failure` says why.
    pub fn backend_healthy(&self) -> bool {
        if self.resident.as_ref().is_some_and(|r| r.snapshot().failure.is_some()) { return false; }
        self.backend.is_healthy()
    }

    pub fn backend_failure(&self) -> Option<String> {
        if let Some(failure) = self.resident.as_ref().and_then(|r| r.snapshot().failure) { return Some(failure); }
        self.backend.failure()
    }

    /// One executing request plus the configured waiting capacity.
    pub fn admission_capacity(&self) -> usize { self.resident.as_ref().map_or_else(|| self.config.max_queue.saturating_add(1), |r| r.snapshot().status.admission_capacity) }

    pub fn try_reserve(self: &Arc<Self>) -> Result<AdmissionPermit, SubmitError> {
        if !self.backend_healthy() {
            return Err(SubmitError::Unavailable(
                self.backend.failure().unwrap_or_else(|| "model backend exited".into()),
            ));
        }
        let permit = self.reservations.clone().try_acquire_owned()
            .map_err(|_| SubmitError::QueueFull { depth: self.config.max_queue })?;
        Ok(AdmissionPermit { owner: Arc::downgrade(self), _permit: Arc::new(permit) })
    }

    /// Validate and enqueue a job. Events arrive on the returned receiver;
    /// dropping it cancels the job (dequeue or backend cancel).
    pub fn submit(
        self: &Arc<Self>,
        job: Job,
    ) -> Result<JobEvents, SubmitError> {
        let permit = self.try_reserve()?;
        self.submit_reserved(job, permit)
    }

    pub fn submit_reserved(
        self: &Arc<Self>,
        job: Job,
        permit: AdmissionPermit,
    ) -> Result<JobEvents, SubmitError> {
        assert!(std::sync::Weak::ptr_eq(&permit.owner, &Arc::downgrade(self)), "reservation belongs to another engine");
        if job.prompt.is_empty() {
            return Err(SubmitError::EmptyPrompt);
        }
        if !self.backend_healthy() {
            return Err(SubmitError::Unavailable(
                self.backend.failure().unwrap_or_else(|| "model backend exited".into()),
            ));
        }
        let capacity = self.capacity();
        let needed = job.prompt.len().saturating_add(job.max_new_tokens as usize);
        if needed > capacity {
            return Err(SubmitError::ContextLimit {
                prompt_tokens: job.prompt.len(),
                max_new_tokens: job.max_new_tokens as usize,
                capacity,
            });
        }
        if let Some(resident) = &self.resident {
            return resident.submit(job, permit._permit).map(JobEvents::Resident);
        }
        self.waiting.fetch_add(1, Ordering::SeqCst);
        let (tx, rx) = mpsc::unbounded_channel();
        let engine = self.clone();
        tokio::spawn(async move {
            let _reservation = permit;
            engine.run(job, tx).await;
        });
        Ok(JobEvents::Legacy(rx))
    }

    /// Choose a slot and the kept prefix. Public for tests and diagnostics.
    /// Resident mode returns a conservative zero-reuse estimate; the actor's
    /// actual leased plan is reported by `JobEvent::Scheduled`.
    ///
    /// Slot 0 is the main slot (the backend lists the main slot first), the
    /// others are side slots. With more than one slot:
    /// - a main-class request of the client's main thread prefers reuse, then
    ///   slot 0 (a new conversation replaces the main slot's, never a side
    ///   slot's), then the largest slot;
    /// - a subagent's main-class request (Claude Code's agent id) runs in the
    ///   side slot holding that subagent's conversation; a new subagent takes
    ///   a side slot no conversation holds, else the least recently used one
    ///   (its shared system/tools prefix is then restored from a checkpoint
    ///   there); subagents leave slot 0 alone unless no side slot fits;
    /// - a side request goes where it saves the most prefill overall
    ///   ([`RequestClass::Auxiliary`]).
    pub fn plan(&self, job: &Job) -> Plan {
        if let Some(resident) = &self.resident { return resident.plan(job); }
        let mut state = self.state.lock().expect("engine state");
        state.tick += 1;
        let tick = state.tick;
        let needed = job.prompt.len() + job.max_new_tokens as usize;
        let exact = self.backend.info().rollback == Rollback::Exact;
        let multi = state.slots.len() > 1;
        let side = job.class == RequestClass::Auxiliary && multi;
        let agent = match (&job.agent, job.class) {
            (Some(agent), RequestClass::Main) if multi => Some(Owner::Agent(agent.clone())),
            _ => None,
        };
        // A subagent's choice among the side slots: its own, then one no
        // conversation holds, then the least recently used, then reuse.
        if let Some(own) = &agent {
            // Admission keeps a subagent within the side window, so one side
            // slot always fits; the main slot is never taken from the main
            // thread for a subagent while side slots exist.
            let best = state
                .slots
                .iter()
                .enumerate()
                .skip(1)
                .filter(|(_, slot)| slot.capacity >= needed)
                .max_by_key(|(index, slot)| {
                    let lcp = if slot.valid { common_prefix(&slot.tokens, &job.prompt) } else { 0 };
                    (
                        slot.owner == *own,
                        slot.owner == Owner::None,
                        u64::MAX - slot.last_used,
                        lcp,
                        usize::MAX - index,
                    )
                })
                .map(|(index, _)| index);
            if let Some(index) = best {
                return self.commit_plan(&mut state, index, job, tick);
            }
        }
        let mut best: Option<(usize, (i64, bool, usize, bool, bool, u64))> = None;
        for (index, slot) in state.slots.iter().enumerate() {
            if slot.capacity < needed {
                continue;
            }
            let lcp = if slot.valid {
                common_prefix(&slot.tokens, &job.prompt)
            } else {
                0
            };
            let keep = lcp.min(job.prompt.len() - 1);
            let reuse = if lcp >= self.config.min_reuse_tokens.min(job.prompt.len()) {
                lcp
            } else {
                0
            };
            let affinity = job.affinity.is_some() && slot.affinity == job.affinity;
            let key = if side {
                // Prefill saved by running here: the kept prefix, unless a
                // recompute backend must reset and replay it.
                let truncates = keep < slot.tokens.len();
                let saved = if reuse == 0 || (truncates && !exact) { 0 } else { keep };
                // Conversation history (the main thread's or a subagent's)
                // that conversation recomputes on its next turn if this runs
                // here: the tail beyond the kept prefix on an exact backend
                // (it restores a checkpoint and drops this request's tokens);
                // all of it on a recompute backend, which must also drop this
                // request's tokens and replays after any truncation.
                let evicted = match (slot.owner != Owner::None, exact) {
                    (false, _) => 0,
                    (true, true) => slot.tokens.len() - keep,
                    (true, false) => slot.tokens.len(),
                };
                (
                    saved as i64 - evicted as i64,
                    false,
                    // Ties: the smallest slot that fits.
                    usize::MAX - slot.capacity,
                    affinity,
                    slot.tokens.is_empty(),
                    u64::MAX - slot.last_used,
                )
            } else {
                // Main conversations: reuse, then the main slot (a new
                // conversation replaces the main slot's, never a subagent's),
                // then the largest slot. Size ranks above affinity: Claude
                // Code sends one session id with both classes, so a side
                // request that ran first must not pull the main conversation
                // into a small slot.
                (
                    reuse as i64,
                    index == 0,
                    slot.capacity,
                    affinity,
                    slot.tokens.is_empty(),
                    u64::MAX - slot.last_used,
                )
            };
            if best.as_ref().is_none_or(|(_, best_key)| key > *best_key) {
                best = Some((index, key));
            }
        }
        let slot_index = best.map(|(index, _)| index).unwrap_or(0);
        self.commit_plan(&mut state, slot_index, job, tick)
    }

    /// Book `slot_index` for `job` and compute its kept prefix.
    ///
    /// A main-class request that starts a new conversation in the slot (its
    /// owner differs) forks from another slot whose history shares at least
    /// `min_fork_gain` more prompt tokens, on a backend that forks: the slot
    /// then starts from that slot's state at its best checkpoint at or below
    /// the shared prefix (Claude Code's subagents of one type share their
    /// system/tools block; a `fork` subagent shares the main conversation).
    fn commit_plan(&self, state: &mut State, slot_index: usize, job: &Job, tick: u64) -> Plan {
        let info = self.backend.info();
        let own = match &job.agent {
            Some(agent) => Owner::Agent(agent.clone()),
            None => Owner::Main,
        };
        let lcp_of = |slot: &Slot| if slot.valid { common_prefix(&slot.tokens, &job.prompt) } else { 0 };
        let target_lcp = lcp_of(&state.slots[slot_index]);
        let fork = if self.forks_enabled()
            && job.class == RequestClass::Main
            && state.slots[slot_index].owner != own
        {
            state
                .slots
                .iter()
                .enumerate()
                .filter(|(index, _)| *index != slot_index)
                .map(|(index, slot)| (index, lcp_of(slot).min(job.prompt.len() - 1)))
                .filter(|(_, lcp)| *lcp >= target_lcp.saturating_add(self.config.min_fork_gain))
                .max_by_key(|(index, lcp)| (*lcp, usize::MAX - index))
        } else {
            None
        };
        if let Some((source, keep)) = fork {
            let keep_digest = state.slots[source].digests[keep];
            state.slots[slot_index].last_used = tick;
            state.stats.forks += 1;
            return Plan {
                slot: slot_index,
                keep,
                keep_digest,
                lcp: keep,
                reused: keep,
                fork_from: Some(source),
            };
        }
        let slot = &mut state.slots[slot_index];
        slot.last_used = tick;
        let lcp = target_lcp;
        let keep = lcp.min(job.prompt.len() - 1);
        let reused = if keep < slot.tokens.len() && info.rollback == Rollback::Recompute {
            0
        } else {
            keep
        };
        Plan {
            slot: slot_index,
            keep,
            keep_digest: slot.digests[keep],
            lcp,
            reused,
            fork_from: None,
        }
    }

    async fn run(self: Arc<Self>, job: Job, tx: mpsc::UnboundedSender<JobEvent>) {
        let queued_at = Instant::now();
        let permit = tokio::select! {
            biased;
            _ = tx.closed() => {
                self.waiting.fetch_sub(1, Ordering::SeqCst);
                self.state.lock().expect("engine state").stats.abandoned_in_queue += 1;
                return;
            }
            permit = self.permits.clone().acquire_owned() => {
                self.waiting.fetch_sub(1, Ordering::SeqCst);
                match permit {
                    Ok(permit) => permit,
                    Err(_) => return,
                }
            }
        };
        if !self.backend_healthy() {
            let _ = tx.send(JobEvent::Failed(self.backend.failure().unwrap_or_else(|| "model backend exited".into())));
            return;
        }
        self.running.store(true, Ordering::SeqCst);
        let queued_ms = queued_at.elapsed().as_millis() as u64;
        let plan = self.plan(&job);
        {
            let mut state = self.state.lock().expect("engine state");
            state.stats.requests += 1;
            state.stats.prompt_tokens += job.prompt.len() as u64;
        }
        let _ = tx.send(JobEvent::Scheduled {
            slot: plan.slot,
            prompt_tokens: job.prompt.len(),
            cached_tokens: plan.reused,
            kept: plan.keep,
            queued_ms,
            evicted: None,
        });
        let wanted = job.sampling.filter(|sampling| !sampling.is_greedy());
        let sampling = wanted.filter(|_| self.backend.info().sampling);
        {
            let mut state = self.state.lock().expect("engine state");
            if wanted.is_some() && sampling.is_none() {
                state.stats.greedy_fallbacks += 1;
            }
            if sampling.is_some() {
                state.stats.sampled += 1;
            }
        }
        let request = BackendRequest {
            request_id: job.request_id.clone(),
            slot: plan.slot,
            keep: plan.keep,
            keep_digest: plan.keep_digest,
            append: job.prompt[plan.keep..].to_vec(),
            eos_ids: job.eos_ids.clone(),
            max_new_tokens: job.max_new_tokens,
            sampling,
            rollback_points: if self.backend.info().rollback_points {
                job.rollback_points.clone()
            } else {
                Vec::new()
            },
            fork_from: plan.fork_from,
        };
        let started = Instant::now();
        let mut run = match self.backend.start(request) {
            Ok(run) => run,
            Err(message) => {
                self.finish_failed(plan.slot, &job, &message, false);
                let _ = tx.send(JobEvent::Failed(message));
                self.running.store(false, Ordering::SeqCst);
                return;
            }
        };
        let mut cancel = Some(run.cancel);
        let mut emitted: Vec<u32> = Vec::new();
        let mut client_gone = false;
        let mut prefilled_at: Option<Instant> = None;
        let mut reused_reported = plan.keep;
        loop {
            tokio::select! {
                event = run.events.recv() => match event {
                    Some(BackendEvent::Prefilled { reused, position: _ }) => {
                        reused_reported = reused;
                        prefilled_at = Some(Instant::now());
                        let _ = tx.send(JobEvent::Prefilled {
                            reused,
                            prefill_ms: started.elapsed().as_millis() as u64,
                        });
                    }
                    Some(BackendEvent::Progress { .. }) => {}
                    Some(BackendEvent::Token(token)) => {
                        emitted.push(token);
                        if tx.send(JobEvent::Token(token)).is_err() && !client_gone {
                            client_gone = true;
                            if let Some(cancel) = cancel.take() { cancel(); }
                        }
                    }
                    Some(BackendEvent::Done { stop, position, reused, digest: reported, sampling: echoed, stats }) => {
                        {
                            let mut state = self.state.lock().expect("engine state");
                            if echoed != sampling {
                                state.stats.sampling_mismatches += 1;
                            }
                            if stats.is_some() {
                                state.backend_stats = stats.clone();
                            }
                        }
                        self.commit(&plan, &job, &emitted, position, reused, reported, stop,
                            started, prefilled_at);
                        let _ = tx.send(JobEvent::Finished { stop, completion_tokens: emitted.len(), reused, stats });
                        break;
                    }
                    Some(BackendEvent::Error { message }) => {
                        self.finish_failed(plan.slot, &job, &message, false);
                        let _ = tx.send(JobEvent::Failed(message));
                        break;
                    }
                    None => {
                        let message = self.backend.failure().unwrap_or_else(|| {
                            "model backend stopped during the request".to_string()
                        });
                        self.finish_failed(plan.slot, &job, &message, true);
                        let _ = tx.send(JobEvent::Failed(message));
                        break;
                    }
                },
                _ = tx.closed(), if !client_gone => {
                    client_gone = true;
                    if let Some(cancel) = cancel.take() { cancel(); }
                }
            }
        }
        let _ = reused_reported;
        self.running.store(false, Ordering::SeqCst);
        drop(permit);
    }

    #[allow(clippy::too_many_arguments)]
    fn commit(
        &self,
        plan: &Plan,
        job: &Job,
        emitted: &[u32],
        position: usize,
        reused: usize,
        reported: u64,
        stop: StopReason,
        started: Instant,
        prefilled_at: Option<Instant>,
    ) {
        let mut state = self.state.lock().expect("engine state");
        let prompt_len = job.prompt.len();
        let stats = &mut state.stats;
        stats.completed += 1;
        if stop == StopReason::Cancelled {
            stats.cancelled += 1;
        }
        stats.cached_tokens += reused as u64;
        stats.prefilled_tokens += (prompt_len.saturating_sub(reused)) as u64;
        stats.generated_tokens += emitted.len() as u64;
        if let Some(prefilled_at) = prefilled_at {
            let prefill_s = prefilled_at.duration_since(started).as_secs_f64();
            if prefill_s > 0.0 {
                stats.last_prefill_tokens_per_s =
                    (prompt_len.saturating_sub(reused)) as f64 / prefill_s;
            }
            let decode_s = prefilled_at.elapsed().as_secs_f64();
            if decode_s > 0.0 && emitted.len() > 1 {
                stats.last_decode_tokens_per_s = (emitted.len() - 1) as f64 / decode_s;
            }
        }
        let slot = &mut state.slots[plan.slot];
        if position > prompt_len + emitted.len() {
            slot.invalidate();
            state.stats.desyncs += 1;
            return;
        }
        if plan.fork_from.is_some() {
            // The slot now holds the source's prefix (the prompt's first `keep` tokens).
            slot.truncate(0);
            slot.extend(&job.prompt[..plan.keep]);
        }
        slot.truncate(plan.keep);
        let prompt_part = position.min(prompt_len);
        if prompt_part > plan.keep {
            slot.extend(&job.prompt[plan.keep..prompt_part]);
        } else {
            slot.truncate(prompt_part);
        }
        if position > prompt_len {
            slot.extend(&emitted[..position - prompt_len]);
        }
        slot.valid = true;
        if job.class == RequestClass::Main {
            slot.owner = match &job.agent {
                Some(agent) => Owner::Agent(agent.clone()),
                None => Owner::Main,
            };
        }
        slot.affinity = job.affinity.clone().or(slot.affinity.take());
        if slot.digests[slot.tokens.len()] != reported {
            slot.invalidate();
            state.stats.desyncs += 1;
        }
    }

    fn finish_failed(&self, slot: usize, _job: &Job, _message: &str, backend_gone: bool) {
        let mut state = self.state.lock().expect("engine state");
        state.stats.failed += 1;
        if backend_gone {
            for slot in &mut state.slots {
                slot.invalidate();
            }
        } else {
            // The backend resets a slot after an error; mirror that.
            state.slots[slot].truncate(0);
            state.slots[slot].valid = true;
            state.slots[slot].owner = Owner::None;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mock::{MockBackend, MockConfig, fixed_script};
    use std::time::Duration;

    fn job(id: &str, prompt: &[u32], max_new: u32) -> Job {
        Job {
            request_id: id.into(),
            prompt: prompt.to_vec(),
            eos_ids: vec![1],
            max_new_tokens: max_new,
            affinity: None,
            class: RequestClass::Main,
            agent: None,
            sampling: None,
            rollback_points: Vec::new(),
        }
    }

    async fn drain(mut rx: JobEvents) -> Vec<JobEvent> {
        let mut events = Vec::new();
        while let Some(event) = rx.recv().await {
            events.push(event);
        }
        events
    }

    fn tokens(events: &[JobEvent]) -> Vec<u32> {
        events
            .iter()
            .filter_map(|e| match e {
                JobEvent::Token(t) => Some(*t),
                _ => None,
            })
            .collect()
    }

    fn cached(events: &[JobEvent]) -> usize {
        events
            .iter()
            .find_map(|e| match e {
                JobEvent::Scheduled { cached_tokens, .. } => Some(*cached_tokens),
                _ => None,
            })
            .unwrap()
    }

    #[test]
    fn digest_is_fnv1a_over_little_endian_u32() {
        assert_eq!(digest(&[]), DIGEST_SEED);
        // Independently computed for [1, 256].
        let mut expected = DIGEST_SEED;
        for byte in [1u8, 0, 0, 0, 0, 1, 0, 0] {
            expected ^= u64::from(byte);
            expected = expected.wrapping_mul(FNV_PRIME);
        }
        assert_eq!(digest(&[1, 256]), expected);
    }

    #[tokio::test]
    async fn multi_turn_prompts_reuse_the_committed_prefix() {
        let backend = MockBackend::new(MockConfig::default(), fixed_script(vec![20, 21, 22]));
        let stats = backend.stats();
        let engine = Engine::new(Arc::new(backend), EngineConfig::default());

        let turn1 = [0u32, 5, 6, 7];
        let events = drain(engine.submit(job("a", &turn1, 16)).unwrap()).await;
        assert_eq!(tokens(&events), vec![20, 21, 22]);
        assert_eq!(cached(&events), 0);
        assert!(matches!(events.last(), Some(JobEvent::Finished { stop: StopReason::Eos, completion_tokens: 3, reused: 0, .. })));
        // EOS is sampled but never fed: history = prompt + all emitted tokens.
        assert_eq!(engine.slots()[0].tokens, 7);

        // Next turn = previous prompt + completion + EOS + new user tokens.
        let turn2 = [0u32, 5, 6, 7, 20, 21, 22, 1, 8, 9];
        let events = drain(engine.submit(job("b", &turn2, 16)).unwrap()).await;
        assert_eq!(cached(&events), 7);
        let snapshot = stats.lock().unwrap().clone();
        assert_eq!(snapshot.keeps, vec![0, 7]);
        assert_eq!(snapshot.recomputed_tokens, 0);

        // Identical retry: keep all but the last prompt token (rollback). A
        // recompute backend replays the kept prefix, so nothing is cached.
        let events = drain(engine.submit(job("c", &turn2, 16)).unwrap()).await;
        assert_eq!(cached(&events), 0);
        let snapshot = stats.lock().unwrap().clone();
        assert_eq!(snapshot.keeps.last(), Some(&(turn2.len() - 1)));
        // Recompute rollback: the kept prefix is replayed after a reset.
        assert_eq!(snapshot.resets, 1);
        assert_eq!(snapshot.recomputed_tokens, turn2.len() - 1);

        // Divergent prompt: keep only the common prefix.
        drain(engine.submit(job("d", &[0, 5, 99, 98], 4)).unwrap()).await;
        assert_eq!(stats.lock().unwrap().keeps.last(), Some(&2));
    }

    #[tokio::test]
    async fn sampling_reaches_the_backend_and_is_echoed() {
        let backend = MockBackend::new(MockConfig::default(), fixed_script(vec![20, 21]));
        let stats = backend.stats();
        let engine = Engine::new(Arc::new(backend), EngineConfig::default());
        let sampling = Sampling {
            temperature: 1.0,
            top_p: 0.95,
            top_k: 40,
            seed: 7,
        };
        let mut sampled = job("s", &[0, 5], 8);
        sampled.sampling = Some(sampling);
        drain(engine.submit(sampled).unwrap()).await;
        // A greedy value is sent as greedy (no sampling field).
        let mut greedy = job("g", &[0, 6], 8);
        greedy.sampling = Some(Sampling {
            temperature: 0.0,
            ..sampling
        });
        drain(engine.submit(greedy).unwrap()).await;
        assert_eq!(stats.lock().unwrap().samplings, vec![Some(sampling), None]);
        let engine_stats = engine.stats();
        assert_eq!((engine_stats.sampled, engine_stats.greedy_fallbacks), (1, 0));
        assert_eq!(engine_stats.sampling_mismatches, 0);

        // A backend that cannot sample decodes greedily and counts it.
        let config = MockConfig {
            sampling: false,
            ..MockConfig::default()
        };
        let backend = MockBackend::new(config, fixed_script(vec![20]));
        let stats = backend.stats();
        let engine = Engine::new(Arc::new(backend), EngineConfig::default());
        let mut sampled = job("s2", &[0, 5], 8);
        sampled.sampling = Some(sampling);
        let events = drain(engine.submit(sampled).unwrap()).await;
        assert!(matches!(events.last(), Some(JobEvent::Finished { .. })));
        assert_eq!(stats.lock().unwrap().samplings, vec![None]);
        assert_eq!(engine.stats().greedy_fallbacks, 1);
    }

    #[tokio::test]
    async fn exact_rollback_backends_are_asked_for_the_same_keep() {
        let config = MockConfig {
            rollback: Rollback::Exact,
            ..MockConfig::default()
        };
        let backend = MockBackend::new(config, fixed_script(vec![30]));
        let stats = backend.stats();
        let engine = Engine::new(Arc::new(backend), EngineConfig::default());
        drain(engine.submit(job("a", &[0, 1, 2, 3], 8)).unwrap()).await;
        drain(engine.submit(job("b", &[0, 1, 2, 4], 8)).unwrap()).await;
        let snapshot = stats.lock().unwrap().clone();
        assert_eq!(snapshot.keeps, vec![0, 3]);
        assert_eq!(snapshot.truncations, 1);
        assert_eq!(snapshot.resets, 0);
    }

    #[tokio::test]
    async fn backend_statistics_are_kept_even_when_the_client_went_away() {
        let config = MockConfig {
            decode_delay: Duration::from_millis(5),
            expert_stats: true,
            ..MockConfig::default()
        };
        let engine = Engine::new(
            Arc::new(MockBackend::new(config, fixed_script((40..60).collect()))),
            EngineConfig::default(),
        );
        assert_eq!(engine.backend_stats(), None);
        let events = drain(engine.submit(job("a", &[0, 2, 3], 4)).unwrap()).await;
        let Some(JobEvent::Finished { stats: Some(stats), .. }) = events.last() else {
            panic!("no statistics on finish: {events:?}");
        };
        assert_eq!(engine.backend_stats().as_ref(), Some(stats));
        // The client goes away after one token: the cancelled `done` still
        // updates the engine's statistics (the request's log has none).
        let mut rx = engine.submit(job("b", &[0, 2, 3, 40, 41, 42, 43, 7], 16)).unwrap();
        while let Some(event) = rx.recv().await {
            if matches!(event, JobEvent::Token(_)) {
                break;
            }
        }
        drop(rx);
        for _ in 0..400 {
            if !engine.busy() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        assert!(!engine.busy());
        let latest = engine.backend_stats().unwrap();
        let misses = |value: &serde_json::Value| value["expert_store"]["total"][0]["decode"]["misses"].as_u64().unwrap();
        assert!(misses(&latest) > misses(stats), "{latest}");
    }

    #[tokio::test]
    async fn max_new_tokens_and_cancel_commit_only_fed_tokens() {
        let mut backend = MockBackend::new(MockConfig::default(), fixed_script((40..60).collect()));
        let mut pause = backend.pause_request("b", 3);
        let mock_stats = backend.stats();
        let engine = Engine::new(Arc::new(backend), EngineConfig::default());

        let events = drain(engine.submit(job("a", &[0, 2, 3], 4)).unwrap()).await;
        assert_eq!(tokens(&events), vec![40, 41, 42, 43]);
        assert!(matches!(events.last(), Some(JobEvent::Finished { stop: StopReason::MaxNewTokens, .. })));
        // The last sampled token was not fed.
        assert_eq!(engine.slots()[0].tokens, 3 + 3);

        let mut rx = engine.submit(job("b", &[0, 2, 3, 40, 41, 42, 43, 7], 16)).unwrap();
        tokio::time::timeout(Duration::from_secs(2), &mut pause.entered).await.unwrap().unwrap();
        // Deliberately stall this runtime beyond the old decode window. The
        // worker stays at token three until the engine observes cancellation.
        std::thread::sleep(Duration::from_millis(150));
        let mut seen = 0;
        while let Some(event) = rx.recv().await {
            if matches!(event, JobEvent::Token(_)) {
                seen += 1;
                if seen == 3 {
                    break;
                }
            }
        }
        drop(rx);
        tokio::time::timeout(Duration::from_secs(2), &mut pause.cancelled).await.unwrap().unwrap();
        // The engine retains its backend run until Done. Wait for that exact
        // completion boundary before reading the committed history/statistics.
        tokio::time::timeout(Duration::from_secs(2), async {
            while engine.busy() {
                tokio::task::yield_now().await;
            }
        }).await.unwrap();
        let stats = engine.stats();
        assert_eq!(stats.cancelled, 1);
        // The gate stops before feeding the third sampled token, so exactly
        // the first two completion tokens were committed.
        let history = engine.slots()[0].tokens;
        assert!((8 + 2..8 + 16).contains(&history), "history {history}");
        assert_eq!(history, 8 + 2);
        // Only fed tokens were committed: continuing exactly the committed
        // history (the script's tokens 40, 41, ...) keeps all of it, and the
        // backend's digest of its own history matches the engine's.
        let mut continued = vec![0, 2, 3, 40, 41, 42, 43, 7];
        continued.extend(40..40 + (history - 8) as u32);
        continued.push(99);
        let events = drain(engine.submit(job("c", &continued, 2)).unwrap()).await;
        assert_eq!(cached(&events), history);
        assert!(matches!(events.last(), Some(JobEvent::Finished { .. })), "{events:?}");
        {
            let backend = mock_stats.lock().unwrap();
            assert_eq!((backend.keeps.last(), backend.digest_mismatches), (Some(&history), 0));
        }
        // The cancelled continuation is still a valid prefix for a retry: the
        // retry keeps all but the last prompt token.
        drain(engine.submit(job("d", &[0, 2, 3, 40, 41, 42, 43, 7], 16)).unwrap()).await;
        assert_eq!(mock_stats.lock().unwrap().keeps.last(), Some(&7));
    }

    #[tokio::test]
    async fn queue_is_fifo_bounded_and_abandoned_waiters_never_run() {
        let mut backend = MockBackend::new(MockConfig::default(), fixed_script(vec![9]));
        let mut pause = backend.pause_request("first", 0);
        let stats = backend.stats();
        let engine = Engine::new(
            Arc::new(backend),
            EngineConfig {
                max_queue: 2,
                ..EngineConfig::default()
            },
        );
        let first = engine.submit(job("first", &[0, 1, 2], 4)).unwrap();
        tokio::time::timeout(Duration::from_secs(2), &mut pause.entered).await.unwrap().unwrap();
        // Even a scheduling stall longer than the old prefill window cannot
        // complete the first request while its explicit gate remains held.
        std::thread::sleep(Duration::from_millis(150));
        assert!(engine.busy());
        let second = engine.submit(job("second", &[0, 3, 4], 4)).unwrap();
        let third = engine.submit(job("third", &[0, 5, 6], 4)).unwrap();
        assert!(matches!(
            engine.submit(job("fourth", &[0, 7], 4)),
            Err(SubmitError::QueueFull { .. })
        ));
        drop(second);
        drop(pause);
        let first = drain(first).await;
        let third = drain(third).await;
        assert!(matches!(first.last(), Some(JobEvent::Finished { .. })));
        assert!(matches!(third.last(), Some(JobEvent::Finished { .. })));
        let snapshot = stats.lock().unwrap().clone();
        assert_eq!(snapshot.request_ids, vec!["first".to_string(), "third".to_string()]);
        assert_eq!(engine.stats().abandoned_in_queue, 1);
    }

    #[tokio::test]
    async fn context_limit_and_empty_prompt_are_rejected_before_queueing() {
        let config = MockConfig {
            slots: vec![8],
            ..MockConfig::default()
        };
        let engine = Engine::new(
            Arc::new(MockBackend::new(config, fixed_script(vec![]))),
            EngineConfig::default(),
        );
        assert_eq!(
            engine.submit(job("a", &[0, 1, 2, 3, 4], 4)).unwrap_err(),
            SubmitError::ContextLimit {
                prompt_tokens: 5,
                max_new_tokens: 4,
                capacity: 8
            }
        );
        assert_eq!(
            engine.submit(job("b", &[], 4)).unwrap_err(),
            SubmitError::EmptyPrompt
        );
    }

    #[tokio::test]
    async fn backend_errors_reset_the_mirror_and_desyncs_force_recompute() {
        let backend = MockBackend::new(MockConfig::default(), fixed_script(vec![11]));
        let control = backend.control();
        let stats = backend.stats();
        let engine = Engine::new(Arc::new(backend), EngineConfig::default());
        drain(engine.submit(job("a", &[0, 1, 2], 4)).unwrap()).await;
        // EOS stop: every emitted token (11) was fed back.
        assert_eq!(engine.slots()[0].tokens, 4);
        // Corrupt the backend history behind the engine's back: the kept
        // prefix digest no longer matches, so the backend errors and resets.
        control.lock().unwrap().corrupt_slot(0);
        let events = drain(engine.submit(job("b", &[0, 1, 2, 11, 1, 5], 4)).unwrap()).await;
        assert!(matches!(events.last(), Some(JobEvent::Failed(_))));
        assert_eq!(engine.slots()[0].tokens, 0);
        let events = drain(engine.submit(job("c", &[0, 1, 2, 11, 1, 5], 4)).unwrap()).await;
        assert_eq!(cached(&events), 0);
        assert!(matches!(events.last(), Some(JobEvent::Finished { .. })));
        assert_eq!(stats.lock().unwrap().digest_mismatches, 1);
    }

    #[tokio::test]
    async fn auxiliary_requests_prefer_a_free_slot_over_the_main_history() {
        let config = MockConfig {
            slots: vec![4096, 512],
            ..MockConfig::default()
        };
        let engine = Engine::new(
            Arc::new(MockBackend::new(config, fixed_script(vec![3]))),
            EngineConfig {
                min_reuse_tokens: 4,
                ..EngineConfig::default()
            },
        );
        let main: Vec<u32> = (0..100).collect();
        drain(engine.submit(job("main", &main, 8)).unwrap()).await;
        let mut side = job("side", &[0, 200, 201], 8);
        side.class = RequestClass::Auxiliary;
        let events = drain(engine.submit(side).unwrap()).await;
        assert!(matches!(events.first(), Some(JobEvent::Scheduled { slot: 1, .. })));
        let mut next: Vec<u32> = main.clone();
        next.extend([3, 1, 7]);
        let events = drain(engine.submit(job("main2", &next, 8)).unwrap()).await;
        assert!(matches!(events.first(), Some(JobEvent::Scheduled { slot: 0, cached_tokens: 101, .. })));

        // An auxiliary request too large for the small slot still runs (on the
        // large one) instead of failing.
        let mut big_side = job("big-side", &(300..1000).collect::<Vec<u32>>(), 8);
        big_side.class = RequestClass::Auxiliary;
        let events = drain(engine.submit(big_side).unwrap()).await;
        assert!(matches!(events.first(), Some(JobEvent::Scheduled { slot: 0, .. })));
        assert!(matches!(events.last(), Some(JobEvent::Finished { .. })));
    }

    #[tokio::test]
    async fn rollback_points_reach_only_capable_backends_and_finished_reports_reuse() {
        for capable in [false, true] {
            let config = MockConfig {
                rollback: Rollback::Exact,
                rollback_points: capable,
                ..MockConfig::default()
            };
            let backend = MockBackend::new(config, fixed_script(vec![20]));
            let stats = backend.stats();
            let engine = Engine::new(Arc::new(backend), EngineConfig::default());
            let mut first = job("a", &[0, 5, 6, 7, 8], 4);
            first.rollback_points = vec![2, 4];
            let events = drain(engine.submit(first).unwrap()).await;
            assert!(matches!(events.last(), Some(JobEvent::Finished { reused: 0, .. })));
            let expected = if capable { vec![2, 4] } else { Vec::new() };
            assert_eq!(stats.lock().unwrap().rollback_points, vec![expected]);
            // A continuation reports the kept prefix as reused in Finished.
            let events = drain(engine.submit(job("b", &[0, 5, 6, 7, 8, 20, 1, 9], 4)).unwrap()).await;
            assert!(matches!(events.last(), Some(JobEvent::Finished { reused: 6, .. })));
        }
    }

    #[tokio::test]
    async fn side_requests_take_the_small_slot_and_main_the_large_one() {
        // Backend slots [main capacity, auxiliary capacity] (V4: one session,
        // the auxiliary history multiplexed on it). A side request that
        // arrives first must not take the large slot, and the main
        // conversation must not start in the small one.
        let config = MockConfig {
            slots: vec![4096, 512],
            rollback: Rollback::Exact,
            ..MockConfig::default()
        };
        let engine = Engine::new(
            Arc::new(MockBackend::new(config, fixed_script(vec![3]))),
            EngineConfig {
                min_reuse_tokens: 4,
                ..EngineConfig::default()
            },
        );
        let mut title = job("title", &[0, 200, 201, 202, 203], 8);
        title.class = RequestClass::Auxiliary;
        title.affinity = Some("session-1".into());
        let events = drain(engine.submit(title.clone()).unwrap()).await;
        assert!(matches!(events.first(), Some(JobEvent::Scheduled { slot: 1, .. })));
        // Same client session id as the side request: still the large slot.
        let main: Vec<u32> = (0..100).collect();
        let mut first = job("main", &main, 8);
        first.affinity = Some("session-1".into());
        let events = drain(engine.submit(first).unwrap()).await;
        assert!(matches!(events.first(), Some(JobEvent::Scheduled { slot: 0, .. })));
        // A second, unrelated main conversation replaces the first in the
        // large slot instead of occupying the small one.
        let other: Vec<u32> = (500..560).collect();
        let events = drain(engine.submit(job("other", &other, 8)).unwrap()).await;
        assert!(matches!(events.first(), Some(JobEvent::Scheduled { slot: 0, .. })));
        // The side slot kept its history: a repeated side request reuses it.
        let events = drain(engine.submit(title).unwrap()).await;
        assert!(matches!(
            events.first(),
            Some(JobEvent::Scheduled { slot: 1, cached_tokens: 4, .. })
        ));
    }

    /// The side-request policy as a cost model: a side request runs where the
    /// prefix it reuses exceeds the main history it evicts (V4.1 loopback:
    /// Claude Code's prompt-suggestion request, the conversation plus one
    /// message, shares the main slot; a partly shared or unrelated one runs in
    /// the side slot).
    #[tokio::test]
    async fn side_requests_go_where_they_save_the_most_prefill() {
        async fn scheduled(engine: &Arc<Engine>, job: Job) -> (usize, usize) {
            let events = drain(engine.submit(job).unwrap()).await;
            assert!(matches!(events.last(), Some(JobEvent::Finished { .. })), "{events:?}");
            match events.first() {
                Some(JobEvent::Scheduled { slot, cached_tokens, .. }) => (*slot, *cached_tokens),
                other => panic!("{other:?}"),
            }
        }
        fn next_main(history: &[u32], tail: &[u32]) -> Job {
            let mut prompt = history.to_vec();
            prompt.extend(tail);
            job("main-next", &prompt, 8)
        }
        fn side(id: &str, prompt: &[u32]) -> Job {
            let mut job = job(id, prompt, 8);
            job.class = RequestClass::Auxiliary;
            job
        }
        for rollback in [Rollback::Exact, Rollback::Recompute] {
            let config = MockConfig {
                slots: vec![4096, 512],
                rollback,
                ..MockConfig::default()
            };
            let engine = Engine::new(
                Arc::new(MockBackend::new(config, fixed_script(vec![3]))),
                EngineConfig {
                    min_reuse_tokens: 4,
                    ..EngineConfig::default()
                },
            );
            let main: Vec<u32> = (10..310).collect();
            scheduled(&engine, job("main", &main, 8)).await;
            // History: the prompt and the reply token fed back.
            let mut history = main.clone();
            history.push(3);

            // Partly shared (100 of 301 tokens): evicting 201 main tokens costs
            // more than the 100 it saves, so it runs in the side slot.
            let mut partial: Vec<u32> = main[..100].to_vec();
            partial.extend([900, 901, 902]);
            assert_eq!(scheduled(&engine, side("partial", &partial)).await.0, 1, "{rollback:?}");
            assert_eq!(scheduled(&engine, next_main(&history, &[1, 20])).await, (0, 301), "main kept: {rollback:?}");
            history.extend([1, 20, 3]);

            // Mostly shared (all but the last 4 history tokens): an exact
            // backend saves far more than it evicts; a recompute backend would
            // replay everything after the truncation, so the side slot wins.
            let mut mostly: Vec<u32> = history[..history.len() - 4].to_vec();
            mostly.extend([910, 911]);
            let expected = if rollback == Rollback::Exact { 0 } else { 1 };
            assert_eq!(scheduled(&engine, side("mostly", &mostly)).await.0, expected, "{rollback:?}");
            // The main conversation continues either way (on an exact backend
            // it keeps the shared prefix and recomputes its last 4 tokens).
            let (slot, cached) = scheduled(&engine, next_main(&history, &[1, 30])).await;
            assert_eq!(slot, 0);
            let shared = history.len() - 4;
            if rollback == Rollback::Exact {
                assert_eq!(cached, shared);
            } else {
                assert_eq!(cached, history.len());
            }
            history.extend([1, 30, 3]);

            // Extends the conversation (a prompt suggestion: the history plus
            // one message): on an exact backend nothing is evicted, so it
            // shares the main slot and the next main turn drops only its
            // tokens. A recompute backend would replay the whole conversation
            // to drop them, so there it runs in the side slot.
            let mut suggestion = history.clone();
            suggestion.extend([920, 921, 922]);
            let expected = if rollback == Rollback::Exact { (0, history.len()) } else { (1, 0) };
            assert_eq!(scheduled(&engine, side("suggestion", &suggestion)).await, expected, "{rollback:?}");
            assert_eq!(
                scheduled(&engine, next_main(&history, &[1, 40])).await,
                (0, history.len()),
                "{rollback:?}"
            );

            // Unrelated and short (a title request): the side slot.
            assert_eq!(scheduled(&engine, side("title", &[0, 200, 201, 202])).await.0, 1, "{rollback:?}");
        }
    }
    /// N side slots (V4.1 v41_serve: main + 3 side slots): each subagent
    /// conversation (Claude Code's agent id) keeps its own side slot, a new
    /// one takes an empty side slot and then the least recently used one
    /// (keeping the prefix it shares there: the system/tools block), the main
    /// thread stays in slot 0, and side requests evict no conversation while
    /// a slot without one exists.
    #[tokio::test]
    async fn subagents_keep_their_own_side_slots() {
        async fn scheduled(engine: &Arc<Engine>, job: Job) -> (usize, usize) {
            let events = drain(engine.submit(job).unwrap()).await;
            assert!(matches!(events.last(), Some(JobEvent::Finished { .. })), "{events:?}");
            match events.first() {
                Some(JobEvent::Scheduled { slot, cached_tokens, .. }) => (*slot, *cached_tokens),
                other => panic!("{other:?}"),
            }
        }
        fn agent(id: &str, prompt: &[u32]) -> Job {
            let mut job = job(&format!("{id}-{}", prompt.len()), prompt, 8);
            job.agent = Some(id.into());
            job
        }
        for rollback in [Rollback::Exact, Rollback::Recompute] {
            let config = MockConfig {
                slots: vec![4096, 2048, 2048, 2048],
                rollback,
                ..MockConfig::default()
            };
            let engine = Engine::new(
                Arc::new(MockBackend::new(config, fixed_script(vec![3]))),
                EngineConfig {
                    min_reuse_tokens: 4,
                    ..EngineConfig::default()
                },
            );
            // The main thread, then three subagents with one shared
            // system/tools block (200 tokens) and their own tasks.
            let mut main: Vec<u32> = (10..400).collect();
            assert_eq!(scheduled(&engine, job("main", &main, 8)).await, (0, 0));
            main.push(3);
            let shared: Vec<u32> = (1000..1200).collect();
            let mut histories: Vec<Vec<u32>> = Vec::new();
            for (index, id) in ["a", "b", "c"].into_iter().enumerate() {
                let mut prompt = shared.clone();
                prompt.extend((0..40).map(|t| 2000 + 100 * index as u32 + t));
                assert_eq!(scheduled(&engine, agent(id, &prompt)).await, (index + 1, 0), "{id} {rollback:?}");
                prompt.push(3);
                histories.push(prompt);
            }
            // Interleaved turns: each continues in its own slot with its
            // whole history; the main thread is not displaced.
            for (index, id) in [(0, "a"), (2, "c"), (1, "b")] {
                let mut prompt = histories[index].clone();
                prompt.extend([1, 50 + index as u32]);
                let kept = histories[index].len();
                assert_eq!(scheduled(&engine, agent(id, &prompt)).await, (index + 1, kept), "{id} {rollback:?}");
                prompt.push(3);
                histories[index] = prompt;
            }
            let mut next = main.clone();
            next.extend([1, 60]);
            assert_eq!(scheduled(&engine, job("main2", &next, 8)).await, (0, main.len()), "{rollback:?}");
            // A fourth subagent: no free side slot, so the least recently
            // used one (a's), keeping the shared block there (a recompute
            // backend replays it: it cannot drop a's tail).
            let kept_shared = if rollback == Rollback::Exact { shared.len() } else { 0 };
            let mut fourth = shared.clone();
            fourth.extend(3000..3030);
            assert_eq!(scheduled(&engine, agent("d", &fourth)).await, (1, kept_shared), "{rollback:?}");
            // a returns: its slot is gone, so it takes the least recently
            // used side slot (c's) and keeps only the shared block.
            let mut a_next = histories[0].clone();
            a_next.extend([1, 70]);
            assert_eq!(scheduled(&engine, agent("a", &a_next)).await, (3, kept_shared), "{rollback:?}");
            // Snapshots name the owners.
            let snapshot = engine.slots();
            let owners: Vec<(bool, Option<&str>)> =
                snapshot.iter().map(|slot| (slot.main, slot.agent.as_deref())).collect();
            assert_eq!(
                owners,
                vec![(true, None), (false, Some("d")), (false, Some("b")), (false, Some("a"))],
                "{rollback:?}"
            );
            // A short unrelated side request (a title) evicts the shortest
            // conversation when every slot holds one; never more than needed.
            let mut title = job("title", &[0, 200, 201, 202], 8);
            title.class = RequestClass::Auxiliary;
            let (slot, _) = scheduled(&engine, title).await;
            assert_eq!(slot, 1, "d's history (231 tokens) is the cheapest to recompute: {rollback:?}");
        }
    }

    /// Subagents leave slot 0 alone unless no side slot fits; a side slot
    /// that a side request used is free for a subagent before an LRU one.
    #[tokio::test]
    async fn subagents_use_the_main_slot_only_when_no_side_slot_fits() {
        let config = MockConfig {
            slots: vec![4096, 256, 256],
            rollback: Rollback::Exact,
            ..MockConfig::default()
        };
        let engine = Engine::new(
            Arc::new(MockBackend::new(config, fixed_script(vec![3]))),
            EngineConfig {
                min_reuse_tokens: 4,
                ..EngineConfig::default()
            },
        );
        let slot_of = |events: &[JobEvent]| match events.first() {
            Some(JobEvent::Scheduled { slot, .. }) => *slot,
            other => panic!("{other:?}"),
        };
        let main: Vec<u32> = (10..300).collect();
        assert_eq!(slot_of(&drain(engine.submit(job("main", &main, 8)).unwrap()).await), 0);
        let mut first = job("x", &(500..600).collect::<Vec<u32>>(), 8);
        first.agent = Some("x".into());
        assert_eq!(slot_of(&drain(engine.submit(first).unwrap()).await), 1);
        // A side request goes to the slot without a conversation (2).
        let mut title = job("title", &[0, 200, 201, 202], 8);
        title.class = RequestClass::Auxiliary;
        assert_eq!(slot_of(&drain(engine.submit(title).unwrap()).await), 2);
        // A second subagent takes slot 2 (no conversation there) over x's.
        let mut second = job("y", &(700..800).collect::<Vec<u32>>(), 8);
        second.agent = Some("y".into());
        assert_eq!(slot_of(&drain(engine.submit(second).unwrap()).await), 2);
        // Too long for any side slot: the main slot, as a main request would.
        let mut big = job("z", &(900..1300).collect::<Vec<u32>>(), 8);
        big.agent = Some("z".into());
        assert_eq!(slot_of(&drain(engine.submit(big).unwrap()).await), 0);
        // With one slot the agent id changes nothing.
        let single = Engine::new(
            Arc::new(MockBackend::new(MockConfig::default(), fixed_script(vec![3]))),
            EngineConfig::default(),
        );
        let mut only = job("w", &[0, 5, 6], 4);
        only.agent = Some("w".into());
        assert_eq!(slot_of(&drain(single.submit(only).unwrap()).await), 0);
    }
    /// V11f: a new conversation (a subagent's first request) starts its slot
    /// from another slot's state when that shares at least `min_fork_gain`
    /// more prompt tokens: the backend restores that slot's checkpoint at the
    /// shared prefix. Later turns run in the subagent's own slot; a fork-type
    /// subagent forks from the main conversation; small gains, backends
    /// without forks and recompute backends do not fork.
    #[tokio::test]
    async fn new_conversations_fork_from_a_slot_sharing_their_prefix() {
        async fn scheduled(engine: &Arc<Engine>, job: Job) -> (usize, usize, usize) {
            let events = drain(engine.submit(job).unwrap()).await;
            let reused = match events.last() {
                Some(JobEvent::Finished { reused, .. }) => *reused,
                other => panic!("{other:?}"),
            };
            match events.first() {
                Some(JobEvent::Scheduled { slot, cached_tokens, .. }) => (*slot, *cached_tokens, reused),
                other => panic!("{other:?}"),
            }
        }
        fn agent(id: &str, prompt: &[u32], points: Vec<usize>) -> Job {
            let mut job = job(&format!("{id}-{}", prompt.len()), prompt, 8);
            job.agent = Some(id.into());
            job.rollback_points = points;
            job
        }
        let make = |fork: bool, rollback: Rollback| {
            let config = MockConfig {
                slots: vec![8192, 4096, 4096, 4096],
                rollback,
                rollback_points: true,
                checkpoints: 8,
                aux_checkpoints: 4,
                fork,
                ..MockConfig::default()
            };
            let backend = MockBackend::new(config, fixed_script(vec![3]));
            let stats = backend.stats();
            let engine = Engine::new(
                Arc::new(backend),
                EngineConfig {
                    min_reuse_tokens: 4,
                    min_fork_gain: 100,
                    ..EngineConfig::default()
                },
            );
            (engine, stats)
        };
        let (engine, stats) = make(true, Rollback::Exact);
        let main: Vec<u32> = (10..1010).collect();
        let mut main_job = job("main", &main, 8);
        main_job.rollback_points = vec![500];
        assert_eq!(scheduled(&engine, main_job).await, (0, 0, 0));
        // Subagents of one type: a 300-token shared system/tools block.
        let shared: Vec<u32> = (2000..2300).collect();
        let prompt = |own: u32| {
            let mut prompt = shared.clone();
            prompt.extend(own..own + 40);
            prompt
        };
        assert_eq!(scheduled(&engine, agent("a", &prompt(5000), vec![300])).await, (1, 0, 0));
        // b and c fork from a's slot: its shared-prefix checkpoint, nothing replayed.
        assert_eq!(scheduled(&engine, agent("b", &prompt(6000), vec![300])).await, (2, 300, 300));
        assert_eq!(scheduled(&engine, agent("c", &prompt(7000), vec![300])).await, (3, 300, 300));
        assert_eq!(
            stats.lock().unwrap().forks,
            vec![(2, 1, 300, 300), (3, 1, 300, 300)],
            "forks from the lowest slot sharing the most"
        );
        // b's next turn continues its own slot (no fork) with all of its history.
        let mut b_next = prompt(6000);
        b_next.extend([3, 1, 77]);
        assert_eq!(scheduled(&engine, agent("b", &b_next, Vec::new())).await, (2, 341, 341));
        assert_eq!(engine.stats().forks, 2);
        assert_eq!(engine.stats().desyncs, 0, "the forked mirrors match the backend");
        // A fork-type subagent inherits the main conversation: recycled LRU slot
        // (a's), forked from slot 0 at main's shared-prefix checkpoint (500).
        let mut inherit = main[..900].to_vec();
        inherit.extend(9000..9010);
        assert_eq!(scheduled(&engine, agent("f", &inherit, Vec::new())).await, (1, 900, 500));
        // Small gains do not fork.
        let mut small: Vec<u32> = shared[..50].to_vec();
        small.extend(9100..9150);
        let (slot, cached, _) = scheduled(&engine, agent("s", &small, Vec::new())).await;
        assert!(cached < 100 && engine.stats().forks == 3, "slot {slot} cached {cached}");
        // Backends without forks, and recompute backends, never fork.
        for (fork, rollback) in [(false, Rollback::Exact), (true, Rollback::Recompute)] {
            let (engine, stats) = make(fork, rollback);
            assert!(!engine.forks_enabled());
            scheduled(&engine, agent("a", &prompt(5000), vec![300])).await;
            let (_, cached, _) = scheduled(&engine, agent("b", &prompt(6000), vec![300])).await;
            assert!(cached == 0 && stats.lock().unwrap().forks.is_empty(), "{fork} {rollback:?}");
        }
        // Forks disabled by configuration (MIRAGE_MIN_FORK_GAIN=0).
        let config = MockConfig {
            slots: vec![8192, 4096, 4096],
            rollback: Rollback::Exact,
            rollback_points: true,
            checkpoints: 8,
            aux_checkpoints: 4,
            fork: true,
            ..MockConfig::default()
        };
        let backend = MockBackend::new(config, fixed_script(vec![3]));
        let stats = backend.stats();
        let off = Engine::new(
            Arc::new(backend),
            EngineConfig {
                min_reuse_tokens: 4,
                min_fork_gain: usize::MAX,
                ..EngineConfig::default()
            },
        );
        assert!(!off.forks_enabled() && engine.forks_enabled());
        scheduled(&off, agent("a", &prompt(5000), vec![300])).await;
        let (_, cached, _) = scheduled(&off, agent("b", &prompt(6000), vec![300])).await;
        assert!(cached == 0 && stats.lock().unwrap().forks.is_empty(), "forks disabled by configuration");
    }
}

#[cfg(test)]
pub(crate) mod nvfp4_test_support {
    pub fn schema1() -> serde_json::Value {
        serde_json::from_str(include_str!("../../../experiments/deepseek_v41/serve/tests/fixtures/target-schema1.json")).unwrap()
    }
    pub fn schema2() -> serde_json::Value {
        let mut p = schema1(); p["schema_version"] = 2.into(); p["release_build_id"] = "f".repeat(64).into(); p
    }
    pub fn schema3() -> serde_json::Value {
        let mut p = schema2(); p["schema_version"] = 3.into();
        p["architecture_profile"] = "deepseek-v41-flash-nvfp4-sm121a-v1".into();
        p["composition_sha256"] = "a".repeat(64).into();
        p["source_layout_sha256"] = "b".repeat(64).into();
        p["model_id"] = "compatible/base".into(); p["source_revision"] = "1".repeat(40).into();
        p["served_model"] = "custom/model".into(); p["overlay_sha256"] = serde_json::Value::Null; p
    }
    pub fn colsplit3() -> serde_json::Value {
        let mut p = schema3();
        p["kernel_id"] = "deepseek_v41.nvfp4_routed_expert.colsplit2.v1".into();
        p["block_bytes"] = 9_957_376.into();
        p["layout_sha256"] = "c".repeat(64).into(); p
    }
    #[test]
    fn column_split_provenance_and_mixed_identities() {
        use serde_json::json;
        let p: super::TargetProvenance = serde_json::from_value(colsplit3()).unwrap();
        assert_eq!(serde_json::to_value(p).unwrap(), colsplit3());
        for (key, value) in [("block_bytes", json!(19_910_656)),
            ("kernel_id", json!("deepseek_v41.nvfp4_routed_expert.v1")), ("layout_sha256", json!("C".repeat(64)))] {
            let mut bad = colsplit3(); bad[key] = value;
            assert!(serde_json::from_value::<super::TargetProvenance>(bad).is_err(), "{key}");
        }
        let mut ep2 = schema3(); ep2["block_bytes"] = json!(9_957_376);
        assert!(serde_json::from_value::<super::TargetProvenance>(ep2).is_err());
    }
    #[test]
    fn composition_provenance_required_null_and_closed_fields() {
        for overlay in [serde_json::Value::Null, "d".repeat(64).into()] {
            let mut value = schema3(); value["overlay_sha256"] = overlay;
            let p: super::TargetProvenance = serde_json::from_str(&value.to_string()).unwrap();
            assert_eq!(serde_json::to_value(p).unwrap(), value);
            for key in value.as_object().unwrap().keys() {
                let mut bad = value.clone(); bad.as_object_mut().unwrap().remove(key);
                assert!(serde_json::from_str::<super::TargetProvenance>(&bad.to_string()).is_err(), "{key}");
            }
            let text = value.to_string();
            assert!(serde_json::from_str::<super::TargetProvenance>(&format!("{{\"overlay_sha256\":null,{}", &text[1..])).is_err());
        }
    }
    pub fn invalid() -> Vec<String> {
        use serde_json::json;
        let mut out = Vec::new();
        for release in [json!(null), json!(""), json!(4), json!("F".repeat(64)), json!("g".repeat(64)), json!("a".repeat(63)), json!("a".repeat(65))] {
            for mut p in [schema1(), schema2()] { p["release_build_id"] = release.clone(); out.push(p.to_string()); }
        }
        let mut p = schema1(); p["release_build_id"] = json!("f".repeat(64)); out.push(p.to_string());
        let mut p = schema2(); p.as_object_mut().unwrap().remove("release_build_id"); out.push(p.to_string());
        for base in [schema1(), schema2()] {
            for key in base.as_object().unwrap().keys() { let mut p = base.clone(); p.as_object_mut().unwrap().remove(key); out.push(p.to_string()); }
            let mut p = base.clone(); p["extra"] = json!(1); out.push(p.to_string());
            for schema in [0, 3] { let mut p = base.clone(); p["schema_version"] = json!(schema); out.push(p.to_string()); }
            let text = base.to_string(); out.push(format!("{{\"schema_version\":1,{}", &text[1..]));
            out.push(format!("{base} {{}}"));
        }
        for overlay in [serde_json::Value::Null, json!("d".repeat(64))] {
            let mut base = schema3(); base["overlay_sha256"] = overlay;
            for key in base.as_object().unwrap().keys() { let mut p=base.clone(); p.as_object_mut().unwrap().remove(key); out.push(p.to_string()); }
            for (key, value) in [("architecture_profile",json!("wrong")),("source_layout_sha256",json!("F".repeat(64))),
                ("composition_sha256",json!(null)),("block_bytes",json!(19910656.0)),("schema_version",json!(true)),
                ("served_model",json!("bad//name")),("model_id",json!("bad/../base")),("source_revision",json!("F".repeat(40)))] {
                let mut p=base.clone();p[key]=value;out.push(p.to_string());
            }
            let text=base.to_string();out.push(format!("{{\"overlay_sha256\":null,{}",&text[1..]));
        }
        out
    }
    #[test]
    fn nvfp4_typed_provenance_exact_schema() {
        for value in [schema1(), schema2()] {
            let p: super::TargetProvenance = serde_json::from_value(value.clone()).unwrap();
            assert_eq!(serde_json::to_value(p).unwrap(), value);
        }
        for text in invalid() { assert!(serde_json::from_str::<super::TargetProvenance>(&text).is_err(), "{text}"); }
    }
}

#[cfg(test)]
pub(crate) mod native_target_tests {
    pub const NATIVE_SCHEMA3: &str = include_str!("../../../../tests/fixtures/v41_native_target_schema3.json");
    pub fn native() -> super::TargetProvenance { serde_json::from_str(NATIVE_SCHEMA3).unwrap() }

    #[test]
    fn native_target_cursor_readiness_retains_exact_metadata() {
        use serde_json::json;
        let expected=native();
        let mut frame=json!({"schema_version":3,"event":"backend_ready","capabilities":{
            "model":expected.model_id(),"vocab_size":129280,"slots":[{"max_positions":64},{"max_positions":64}],
            "rollback":"exact","prefill_chunk":4,"sampling":true,"rollback_points":true,"fork":true,
            "cursor_protocol":1,"max_active":2,"max_advance_tokens":32768,"command_bytes":16777216,
            "event_bytes":65536,"event_count":8,"provenance":expected}});
        let ready=crate::cursor_protocol::parse_ready(&serde_json::to_vec(&frame).unwrap()).unwrap();
        assert_eq!(ready.info.provenance.as_ref(),Some(&expected));
        crate::model_card::DEEPSEEK_V41_FLASH.validate_backend(&ready.info,Some(&expected)).unwrap();
        frame["capabilities"]["provenance"]["source_revision"]=json!("1".repeat(40));
        assert!(crate::cursor_protocol::parse_ready(&serde_json::to_vec(&frame).unwrap()).is_err());
    }

    #[test]
    fn native_target_schema3_is_closed_and_cross_fields_agree() {
        use serde_json::{Value, json};
        let original: Value = serde_json::from_str(NATIVE_SCHEMA3).unwrap();
        let native = native();
        assert!(native.validate_nvfp4().is_err());
        assert_eq!(serde_json::to_value(native).unwrap(), original);
        for (key, value) in [
            ("architecture_profile", json!("deepseek-v41-flash-nvfp4-sm121a-v1")),
            ("model_id", json!("deepseek-ai/DeepSeek-V4.1-Flash")),
            ("source_revision", json!("1".repeat(40))),
            ("kernel_id", json!("deepseek_v41.nvfp4_routed_expert.v1")),
            ("quantization_id", json!("nvfp4-e2m1-e4m3-group16-w4a4-v1")),
            ("layout_sha256", json!("c".repeat(64))), ("build_id", json!("c".repeat(64))),
            ("block_bytes", json!(19_910_656)), ("workspace_bytes_per_token", json!(11_149_568)),
            ("target_sm", json!("sm_120")), ("code_arch", json!("sm_120a")),
            ("package_sha256", json!(["z".repeat(64), "b".repeat(64)])),
            ("activation_sha256", json!(["a".repeat(64)])),
            ("release_build_id", json!(null)), ("composition_sha256", json!(null)),
            ("source_layout_sha256", json!("B".repeat(64))), ("served_model", json!("bad//alias")),
            ("overlay_sha256", json!("wrong")), ("kind", json!("wrong")),
            ("schema_version", json!(2)), ("block_bytes", json!(18_800_640.0)),
        ] {
            let mut bad=original.clone(); bad[key]=value;
            assert!(serde_json::from_value::<super::TargetProvenance>(bad).is_err(), "{key}");
        }
        for key in original.as_object().unwrap().keys() {
            let mut bad=original.clone(); bad.as_object_mut().unwrap().remove(key);
            assert!(serde_json::from_value::<super::TargetProvenance>(bad).is_err(), "missing {key}");
        }
        let mut patched=original.clone(); patched["overlay_sha256"]=json!("d".repeat(64));
        assert!(serde_json::from_value::<super::TargetProvenance>(patched).is_ok());
        let mut extra=original; extra["extra"]=json!(true);
        assert!(serde_json::from_value::<super::TargetProvenance>(extra).is_err());
        assert!(serde_json::from_str::<super::TargetProvenance>(&format!("{{\"overlay_sha256\":null,{}", &NATIVE_SCHEMA3.trim()[1..])).is_err());
    }
}

#[cfg(test)]
pub(crate) mod pipeline_provenance_tests {
    pub fn fixture() -> serde_json::Value {
        serde_json::from_str(include_str!("../../../../tests/fixtures/v41_pipeline_provenance.json")).unwrap()
    }
    #[test]
    fn pipeline_provenance_fixed_prefill_candidates() {
        for (quantum,duty) in [(16384,75),(32768,100)] {
            let mut value=fixture();
            value["performance_policy"]["quantum"]=quantum.into();
            value["performance_policy"]["duty_percent"]=duty.into();
            let parsed: super::TargetProvenance=serde_json::from_value(value.clone()).unwrap();
            assert_eq!(serde_json::to_value(parsed).unwrap(),value);
        }
        for (quantum,duty) in [(32768,75),(16384,100),(256,75),(65536,100),(32768,0),(32768,101)] {
            let mut value=fixture();value["performance_policy"]["quantum"]=quantum.into();
            value["performance_policy"]["duty_percent"]=duty.into();
            assert!(serde_json::from_value::<super::TargetProvenance>(value).is_err());
        }
    }
    #[test]
    fn pipeline_provenance_round_trip_and_strict_four_rank_identity() {
        let value = fixture();
        let p: super::TargetProvenance = serde_json::from_value(value.clone()).unwrap();
        assert_eq!(serde_json::to_value(p).unwrap(), value);
        for count in [2, 3, 5] {
            let mut bad = fixture();
            let rows = bad["ranks"].as_array_mut().unwrap();
            rows.resize(count, rows[0].clone());
            assert!(serde_json::from_value::<super::TargetProvenance>(bad).is_err());
        }
        for field in ["order", "duplicate", "composition", "profile", "policy"] {
            let mut bad = fixture();
            match field {
                "order" => bad["ranks"].as_array_mut().unwrap().swap(2, 3),
                "duplicate" => bad["ranks"][3] = bad["ranks"][2].clone(),
                "composition" => bad["ranks"][3]["composition_sha256"] = "0".repeat(64).into(),
                "profile" => bad["execution_profile"] = "spmd-tp4".into(),
                _ => bad["performance_policy"]["quantum"] = 32768.into(),
            }
            assert!(serde_json::from_value::<super::TargetProvenance>(bad).is_err(), "{field}");
        }
    }
}
