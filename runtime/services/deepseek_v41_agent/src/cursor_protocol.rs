//! Closed schema3 wire types, bounded serialization, and operation validation.
use crate::engine::{BackendInfo, BackendRequest, Rollback, Sampling, StopReason, TargetProvenance};
use serde::{Deserialize, Serialize};
use std::io::Write;

pub const COMMAND_BYTES: usize = 16 << 20;
pub const EVENT_BYTES: usize = 64 << 10;
pub const EVENT_COUNT: usize = 8;
pub const MAX_ADVANCE_TOKENS: usize = 32768;
/// D3 multi-token advances: the largest `max_output_tokens` a backend may offer.
pub const MAX_OUTPUT_TOKENS: usize = 32;

#[derive(Debug)]
pub enum CursorCommand {
    Begin(BackendRequest),
    Advance {
        request_id: String,
        max_input_tokens: usize,
    },
    Prepare {
        request_id: String,
        max_input_tokens: usize,
    },
    Cancel {
        request_id: String,
    },
}
impl CursorCommand {
    pub fn request_id(&self) -> &str {
        match self {
            Self::Begin(r) => &r.request_id,
            Self::Advance { request_id, .. }
            | Self::Prepare { request_id, .. }
            | Self::Cancel { request_id } => request_id,
        }
    }
    pub(crate) fn operation(&self) -> Operation {
        match self {
            Self::Begin(_) => Operation::Begin,
            Self::Advance { .. } | Self::Prepare { .. } => Operation::Advance,
            Self::Cancel { .. } => Operation::Cancel,
        }
    }
}
#[derive(Clone, Debug)]
pub struct CursorCapabilities {
    pub schema_version: u32,
    pub joint_max_rows: Option<usize>,
    pub info: BackendInfo,
    pub cursor_protocol: u32,
    pub max_active: usize,
    pub max_advance_tokens: usize,
    pub command_bytes: usize,
    pub event_bytes: usize,
    pub event_count: usize,
    /// D3: tokens one advance may return (1 = the classic one token per advance).
    pub max_output_tokens: usize,
    wire: serde_json::Value,
}
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct WireSlot {
    max_positions: usize,
}
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct WireCapabilities {
    model: String,
    vocab_size: u32,
    slots: Vec<WireSlot>,
    rollback: String,
    prefill_chunk: usize,
    sampling: bool,
    rollback_points: bool,
    fork: bool,
    cursor_protocol: u32,
    max_active: usize,
    max_advance_tokens: usize,
    command_bytes: usize,
    event_bytes: usize,
    event_count: usize,
    #[serde(default)]
    provenance: Option<TargetProvenance>,
    /// D3 (schema 3 only): the backend serves up to this many tokens per advance;
    /// its event bound is then EVENT_COUNT + max_output_tokens - 1.
    #[serde(default)]
    max_output_tokens: Option<usize>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Ready {
    schema_version: u32,
    event: String,
    capabilities: WireCapabilities,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Ack {
    schema_version: u32,
    event: String,
    sequence: u64,
}

/// Parse a bounded schema3 readiness frame and validate every advertised capability.
pub fn parse_ready(bytes: &[u8]) -> Result<CursorCapabilities, String> {
    let mut wire: serde_json::Value = parse_closed(bytes)?;
    let original = wire["capabilities"].clone();
    let version = wire["schema_version"]
        .as_u64()
        .ok_or("cursor schema missing")?;
    let joint_max_rows = if version == 4 {
        let c = wire["capabilities"]
            .as_object_mut()
            .ok_or("cursor capabilities missing")?;
        let rows = c
            .remove("joint_max_rows")
            .and_then(|n| n.as_u64())
            .ok_or("joint_max_rows missing")?;
        if !(2..=8).contains(&rows)
            || c.remove("joint_inputs_per_row") != Some(serde_json::json!(1))
            || c.remove("joint_event_count") != Some(serde_json::json!(65))
            || c.get("cursor_protocol") != Some(&serde_json::json!(2))
        {
            return Err("joint capabilities differ".into());
        }
        c.insert("cursor_protocol".into(), 1.into());
        wire["schema_version"] = 3.into();
        Some(rows as usize)
    } else {
        None
    };
    let ready: Ready =
        serde_json::from_value(wire).map_err(|e| format!("invalid cursor ready: {e}"))?;
    let c = ready.capabilities;
    if ready.schema_version != 3
        || ready.event != "backend_ready"
        || c.model.is_empty()
        || c.model.len() > 256
        || c.vocab_size == 0
        || !(1..=8).contains(&c.slots.len())
        || c.slots
            .iter()
            .any(|s| s.max_positions < 2 || s.max_positions != c.slots[0].max_positions)
        || c.prefill_chunk == 0
        || c.cursor_protocol != 1
        || c.max_active != c.slots.len()
        || joint_max_rows.is_some_and(|n| n > c.max_active)
        || c.max_advance_tokens != MAX_ADVANCE_TOKENS
        || c.command_bytes != COMMAND_BYTES
        || c.event_bytes != EVENT_BYTES
        || match c.max_output_tokens {
            None => c.event_count != EVENT_COUNT,
            Some(n) => {
                !(2..=MAX_OUTPUT_TOKENS).contains(&n)
                    || joint_max_rows.is_some()
                    || c.event_count != EVENT_COUNT + n - 1
            }
        }
    {
        return Err("cursor capabilities differ".into());
    }
    let rollback = match c.rollback.as_str() {
        "exact" => Rollback::Exact,
        "recompute" => Rollback::Recompute,
        _ => return Err("cursor rollback differs".into()),
    };
    let info = BackendInfo {
        model: c.model.clone(),
        vocab_size: c.vocab_size,
        slots: c.slots.iter().map(|s| s.max_positions).collect(),
        rollback,
        prefill_chunk: c.prefill_chunk,
        sampling: c.sampling,
        rollback_points: c.rollback_points,
        fork: c.fork,
        provenance: c.provenance,
    };
    Ok(CursorCapabilities {
        schema_version: version as u32,
        joint_max_rows,
        info,
        cursor_protocol: if version == 4 { 2 } else { 1 },
        max_active: c.max_active,
        max_advance_tokens: c.max_advance_tokens,
        command_bytes: c.command_bytes,
        event_bytes: c.event_bytes,
        event_count: c.event_count,
        max_output_tokens: c.max_output_tokens.unwrap_or(1),
        wire: original,
    })
}
pub(crate) fn parse_ack(bytes: &[u8], schema_version: u32) -> Result<(), String> {
    let ack: Ack = parse_closed(bytes)?;
    if ack.schema_version == schema_version && ack.event == "hello_ack" && ack.sequence == 1 {
        Ok(())
    } else {
        Err("cursor acknowledgment differs".into())
    }
}

/// Fixed upper bound is checked before extending the serialization buffer.
pub(crate) struct BoundedWriter {
    pub(crate) bytes: Vec<u8>,
    limit: usize,
}
impl BoundedWriter {
    pub(crate) fn new(limit: usize) -> Self {
        Self {
            bytes: Vec::with_capacity(limit),
            limit,
        }
    }
}
impl Write for BoundedWriter {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        if bytes.len() > self.limit - self.bytes.len() {
            return Err(std::io::Error::other("cursor command exceeds wire bound"));
        }
        self.bytes.extend_from_slice(bytes);
        Ok(bytes.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}
pub(crate) fn serialize<T: Serialize>(value: &T, limit: usize) -> Result<Vec<u8>, String> {
    let mut writer = BoundedWriter::new(limit);
    serde_json::to_writer(&mut writer, value).map_err(|e| format!("cursor serialization: {e}"))?;
    Ok(writer.bytes)
}
pub(crate) fn serialize_hello(c: &CursorCapabilities) -> Result<Vec<u8>, String> {
    #[derive(Serialize)]
    struct Hello<'a> {
        schema_version: u32,
        op: &'static str,
        sequence: u64,
        capabilities: &'a serde_json::Value,
    }
    serialize(
        &Hello {
            schema_version: c.schema_version,
            op: "hello",
            sequence: 1,
            capabilities: &c.wire,
        },
        c.command_bytes,
    )
}
pub(crate) fn validate_sampling(s: Sampling) -> Result<(), String> {
    if !s.temperature.is_finite()
        || !(0.0..=1000.0).contains(&s.temperature)
        || !s.top_p.is_finite()
        || s.top_p <= 0.0
        || s.top_p > 1.0
    {
        Err("cursor sampling differs".into())
    } else {
        Ok(())
    }
}
pub(crate) fn serialize_command(
    command: &CursorCommand,
    sequence: u64,
    c: &CursorCapabilities,
) -> Result<Vec<u8>, String> {
    if sequence == 0 || command.request_id().is_empty() || command.request_id().len() > 128 {
        return Err("cursor command identity differs".into());
    }
    #[derive(Serialize)]
    #[serde(tag = "op", rename_all = "snake_case")]
    enum Wire<'a> {
        Begin {
            schema_version: u32,
            sequence: u64,
            request_id: &'a str,
            slot: usize,
            keep: usize,
            keep_digest: String,
            append: &'a [u32],
            eos_ids: &'a [u32],
            max_new_tokens: u32,
            #[serde(skip_serializing_if = "Option::is_none")]
            sampling: Option<Sampling>,
            #[serde(skip_serializing_if = "<[usize]>::is_empty")]
            rollback_points: &'a [usize],
            #[serde(skip_serializing_if = "Option::is_none")]
            fork_from: Option<usize>,
        },
        Advance {
            schema_version: u32,
            sequence: u64,
            request_id: &'a str,
            max_input_tokens: usize,
            #[serde(skip_serializing_if = "Option::is_none")]
            yield_before_draw: Option<bool>,
            #[serde(skip_serializing_if = "Option::is_none")]
            max_output_tokens: Option<usize>,
        },
        Cancel {
            schema_version: u32,
            sequence: u64,
            request_id: &'a str,
        },
    }
    let wire = match command {
        CursorCommand::Begin(r) => {
            if r.append.len() > (1 << 21) || r.eos_ids.len() > 256 || r.rollback_points.len() > 16 {
                return Err("cursor command array exceeds wire bound".into());
            }
            if let Some(s) = r.sampling {
                validate_sampling(s)?;
            }
            Wire::Begin {
                schema_version: c.schema_version,
                sequence,
                request_id: &r.request_id,
                slot: r.slot,
                keep: r.keep,
                keep_digest: crate::session_backend::digest_hex(r.keep_digest),
                append: &r.append,
                eos_ids: &r.eos_ids,
                max_new_tokens: r.max_new_tokens,
                sampling: r.sampling,
                rollback_points: &r.rollback_points,
                fork_from: r.fork_from,
            }
        }
        CursorCommand::Advance {
            request_id,
            max_input_tokens,
        }
        | CursorCommand::Prepare {
            request_id,
            max_input_tokens,
        } => {
            if *max_input_tokens == 0 || *max_input_tokens > c.max_advance_tokens {
                return Err("cursor advance budget differs".into());
            }
            if matches!(command, CursorCommand::Prepare { .. }) && c.schema_version != 4 {
                return Err("preparation requires schema4".into());
            }
            Wire::Advance {
                schema_version: c.schema_version,
                sequence,
                request_id,
                max_input_tokens: *max_input_tokens,
                yield_before_draw: (c.schema_version == 4)
                    .then_some(matches!(command, CursorCommand::Prepare { .. })),
                // D3: every advance asks for the negotiated maximum; the backend
                // emits more than one token only when it already holds them.
                max_output_tokens: (c.max_output_tokens > 1).then_some(c.max_output_tokens),
            }
        }
        CursorCommand::Cancel { request_id } => Wire::Cancel {
            schema_version: c.schema_version,
            sequence,
            request_id,
        },
    };
    serialize(&wire, c.command_bytes)
}

// Validate duplicate keys before serde's tagged-enum buffering can erase them.
struct Unique(serde_json::Value);
impl<'de> Deserialize<'de> for Unique {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct Visitor;
        impl<'de> serde::de::Visitor<'de> for Visitor {
            type Value = Unique;
            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("strict JSON")
            }
            fn visit_bool<E: serde::de::Error>(self, v: bool) -> Result<Unique, E> {
                Ok(Unique(v.into()))
            }
            fn visit_i64<E: serde::de::Error>(self, v: i64) -> Result<Unique, E> {
                Ok(Unique(v.into()))
            }
            fn visit_u64<E: serde::de::Error>(self, v: u64) -> Result<Unique, E> {
                Ok(Unique(v.into()))
            }
            fn visit_f64<E: serde::de::Error>(self, v: f64) -> Result<Unique, E> {
                serde_json::Number::from_f64(v)
                    .map(|n| Unique(n.into()))
                    .ok_or_else(|| E::custom("nonfinite JSON"))
            }
            fn visit_str<E: serde::de::Error>(self, v: &str) -> Result<Unique, E> {
                Ok(Unique(v.into()))
            }
            fn visit_string<E: serde::de::Error>(self, v: String) -> Result<Unique, E> {
                Ok(Unique(v.into()))
            }
            fn visit_unit<E: serde::de::Error>(self) -> Result<Unique, E> {
                Ok(Unique(serde_json::Value::Null))
            }
            fn visit_seq<A: serde::de::SeqAccess<'de>>(self, mut a: A) -> Result<Unique, A::Error> {
                let mut v = Vec::new();
                while let Some(Unique(x)) = a.next_element()? {
                    v.push(x);
                }
                Ok(Unique(v.into()))
            }
            fn visit_map<A: serde::de::MapAccess<'de>>(self, mut a: A) -> Result<Unique, A::Error> {
                let mut v = serde_json::Map::new();
                while let Some(key) = a.next_key::<String>()? {
                    if v.contains_key(&key) {
                        return Err(serde::de::Error::custom("duplicate JSON key"));
                    }
                    let Unique(value) = a.next_value()?;
                    v.insert(key, value);
                }
                Ok(Unique(v.into()))
            }
        }
        d.deserialize_any(Visitor)
    }
}
pub(crate) fn parse_closed<T: serde::de::DeserializeOwned>(bytes: &[u8]) -> Result<T, String> {
    if bytes.is_empty() || bytes.len() > EVENT_BYTES {
        return Err("cursor event extent differs".into());
    }
    let (mut depth, mut quoted, mut escaped) = (0usize, false, false);
    for &b in bytes {
        if quoted {
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                quoted = false;
            }
        } else {
            match b {
                b'"' => quoted = true,
                b'{' | b'[' => {
                    depth += 1;
                    if depth > 32 {
                        return Err("JSON nesting exceeds limit".into());
                    }
                }
                b'}' | b']' => depth = depth.saturating_sub(1),
                _ => {}
            }
        }
    }
    let Unique(value) =
        serde_json::from_slice(bytes).map_err(|e| format!("invalid cursor JSON: {e}"))?;
    serde_json::from_value(value).map_err(|e| format!("invalid cursor event: {e}"))
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CursorObservation {
    Prefilled { reused: usize, position: usize },
    Progress { position: usize },
    Token(u32),
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CursorCompletion {
    pub stop: StopReason,
    pub position: usize,
    pub reused: usize,
    pub digest: u64,
    pub sampling: Sampling,
    pub forward_steps: usize,
    pub completion_tokens: usize,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CursorBoundary {
    Accepted,
    Yield {
        position: usize,
        digest: u64,
        joint_authority: Option<crate::joint_cursor_protocol::JointCursorAuthority>,
    },
    Done(CursorCompletion),
    Rejected {
        terminal: bool,
        message: String,
        snapshot: Option<(usize, u64)>,
    },
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CursorBatch {
    pub request_id: String,
    pub slot: usize,
    pub observations: Vec<CursorObservation>,
    pub boundary: CursorBoundary,
}
impl CursorBatch {
    pub(crate) fn validate_preparation(&self) -> Result<(), String> {
        if self.observations.iter().any(|o| {
            matches!(
                o,
                CursorObservation::Token(_) | CursorObservation::Prefilled { .. }
            )
        }) {
            Err("preparation consumed a draw-producing input".into())
        } else {
            Ok(())
        }
    }
}
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Operation {
    Begin,
    Advance,
    Cancel,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct WireSampling {
    temperature: f64,
    top_p: f64,
    top_k: u32,
    seed: u64,
}
impl WireSampling {
    fn normalize(self) -> Result<Sampling, String> {
        if !self.temperature.is_finite()
            || !(0.0..=1000.0).contains(&self.temperature)
            || !self.top_p.is_finite()
            || self.top_p <= 0.0
            || self.top_p > 1.0
        {
            return Err("cursor sampling differs".into());
        }
        let sampling = Sampling {
            temperature: self.temperature as f32,
            top_p: self.top_p as f32,
            top_k: self.top_k,
            seed: self.seed,
        };
        validate_sampling(sampling)?;
        Ok(sampling)
    }
}
fn present<'de, D, T>(deserializer: D) -> Result<Option<T>, D::Error>
where
    D: serde::Deserializer<'de>,
    T: Deserialize<'de>,
{
    T::deserialize(deserializer).map(Some)
}
#[derive(Deserialize)]
#[serde(tag = "event", rename_all = "snake_case", deny_unknown_fields)]
enum Event {
    Accepted {
        schema_version: u32,
        sequence: u64,
        request_id: String,
        slot: usize,
    },
    Prefilled {
        schema_version: u32,
        sequence: u64,
        request_id: String,
        slot: usize,
        reused: usize,
        position: usize,
    },
    Progress {
        schema_version: u32,
        sequence: u64,
        request_id: String,
        slot: usize,
        position: usize,
    },
    Token {
        schema_version: u32,
        sequence: u64,
        request_id: String,
        slot: usize,
        token: u32,
    },
    Yield {
        schema_version: u32,
        sequence: u64,
        request_id: String,
        slot: usize,
        position: usize,
        digest: String,
    },
    Done {
        schema_version: u32,
        sequence: u64,
        request_id: String,
        slot: usize,
        stop: String,
        position: usize,
        reused: usize,
        digest: String,
        sampling: WireSampling,
        forward_steps: usize,
        completion_tokens: usize,
    },
    Rejected {
        schema_version: u32,
        sequence: u64,
        request_id: String,
        slot: usize,
        terminal: bool,
        message: String,
        #[serde(default, deserialize_with = "present")]
        position: Option<usize>,
        #[serde(default, deserialize_with = "present")]
        digest: Option<String>,
    },
}
pub(crate) fn digest(text: &str) -> Result<u64, String> {
    if text.len() != 16
        || !text
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    {
        return Err("cursor digest differs".into());
    }
    crate::session_backend::parse_digest(text).ok_or_else(|| "cursor digest differs".into())
}
pub(crate) struct BatchParser<'a> {
    id: String,
    slot: usize,
    sequence: u64,
    operation: Operation,
    caps: &'a CursorCapabilities,
    prefilled: bool,
    progress: bool,
    token: bool,
    tokens: usize,
    count: usize,
    observations: Vec<CursorObservation>,
    boundary: Option<CursorBoundary>,
}
impl<'a> BatchParser<'a> {
    pub(crate) fn new(
        id: &str,
        slot: usize,
        sequence: u64,
        operation: Operation,
        prefilled: bool,
        caps: &'a CursorCapabilities,
    ) -> Self {
        Self {
            id: id.into(),
            slot,
            sequence,
            operation,
            caps,
            prefilled,
            progress: false,
            token: false,
            tokens: 0,
            count: 0,
            observations: Vec::with_capacity(EVENT_COUNT - 1),
            boundary: None,
        }
    }
    pub(crate) fn prefilled(&self) -> bool {
        self.prefilled
    }
    pub(crate) fn push(&mut self, bytes: &[u8]) -> Result<bool, String> {
        if self.boundary.is_some() || self.count >= self.caps.event_count {
            return Err("cursor batch boundary/count differs".into());
        }
        self.count += 1;
        let mut value: serde_json::Value = parse_closed(bytes)?;
        let authority = if self.caps.schema_version == 4 && value["event"] == "yield" {
            let field = value
                .as_object_mut()
                .ok_or("event object required")?
                .remove("joint_authority")
                .ok_or("joint_authority missing")?;
            if field.is_null() {
                None
            } else {
                Some(crate::joint_cursor_protocol::parse_authority(field)?)
            }
        } else {
            None
        };
        let event: Event =
            serde_json::from_value(value).map_err(|e| format!("invalid cursor event: {e}"))?;
        let (v, s, id, slot) = match &event {
            Event::Accepted {
                schema_version,
                sequence,
                request_id,
                slot,
            }
            | Event::Prefilled {
                schema_version,
                sequence,
                request_id,
                slot,
                ..
            }
            | Event::Progress {
                schema_version,
                sequence,
                request_id,
                slot,
                ..
            }
            | Event::Token {
                schema_version,
                sequence,
                request_id,
                slot,
                ..
            }
            | Event::Yield {
                schema_version,
                sequence,
                request_id,
                slot,
                ..
            }
            | Event::Done {
                schema_version,
                sequence,
                request_id,
                slot,
                ..
            }
            | Event::Rejected {
                schema_version,
                sequence,
                request_id,
                slot,
                ..
            } => (*schema_version, *sequence, request_id, *slot),
        };
        if v != self.caps.schema_version
            || s != self.sequence
            || id != &self.id
            || slot != self.slot
        {
            return Err("cursor response identity differs".into());
        }
        match event {
            Event::Accepted { .. } => {
                if self.operation != Operation::Begin || !self.observations.is_empty() {
                    return Err("cursor accepted order differs".into());
                }
                self.boundary = Some(CursorBoundary::Accepted);
            }
            Event::Progress { position, .. } => {
                if self.operation != Operation::Advance
                    || self.progress
                    || self.token
                    || self
                        .observations
                        .iter()
                        .any(|o| matches!(o, CursorObservation::Prefilled { .. }))
                {
                    return Err("cursor progress order differs".into());
                }
                self.progress = true;
                self.observations
                    .push(CursorObservation::Progress { position });
            }
            Event::Prefilled {
                reused, position, ..
            } => {
                if self.operation != Operation::Advance || self.prefilled || self.token {
                    return Err("cursor prefilled order differs".into());
                }
                self.prefilled = true;
                self.observations
                    .push(CursorObservation::Prefilled { reused, position });
            }
            Event::Token { token, .. } => {
                if self.operation != Operation::Advance
                    || !self.prefilled
                    || self.tokens >= self.caps.max_output_tokens
                    || token >= self.caps.info.vocab_size
                {
                    return Err("cursor token order/value differs".into());
                }
                self.token = true;
                self.tokens += 1;
                self.observations.push(CursorObservation::Token(token));
            }
            Event::Yield {
                position,
                digest: d,
                ..
            } => {
                if self.operation != Operation::Advance {
                    return Err("cursor yield order differs".into());
                }
                let digest = digest(&d)?;
                if authority
                    .as_ref()
                    .is_some_and(|a| a.position != position || a.digest != digest)
                {
                    return Err("joint authority snapshot differs".into());
                }
                self.boundary = Some(CursorBoundary::Yield {
                    position,
                    digest,
                    joint_authority: authority,
                });
            }
            Event::Done {
                stop,
                position,
                reused,
                digest: d,
                sampling,
                forward_steps,
                completion_tokens,
                ..
            } => {
                if self.operation == Operation::Begin {
                    return Err("cursor done order differs".into());
                }
                let stop = match stop.as_str() {
                    "eos" => StopReason::Eos,
                    "max_new_tokens" => StopReason::MaxNewTokens,
                    "cancelled" => StopReason::Cancelled,
                    _ => return Err("cursor stop differs".into()),
                };
                if self.operation == Operation::Cancel && stop != StopReason::Cancelled {
                    return Err("cursor cancel completion differs".into());
                }
                let sampling = sampling.normalize()?;
                self.boundary = Some(CursorBoundary::Done(CursorCompletion {
                    stop,
                    position,
                    reused,
                    digest: digest(&d)?,
                    sampling,
                    forward_steps,
                    completion_tokens,
                }));
            }
            Event::Rejected {
                terminal,
                message,
                position,
                digest: d,
                ..
            } => {
                if self.operation == Operation::Cancel
                    || !self.observations.is_empty()
                    || message.len() > 4096
                    || terminal != (self.operation != Operation::Begin)
                {
                    return Err("cursor rejection order differs".into());
                }
                let snapshot = match (terminal, position, d) {
                    (true, Some(p), Some(d)) => Some((p, digest(&d)?)),
                    (false, None, None) => None,
                    _ => return Err("cursor rejection snapshot differs".into()),
                };
                self.boundary = Some(CursorBoundary::Rejected {
                    terminal,
                    message,
                    snapshot,
                });
            }
        }
        Ok(self.boundary.is_some())
    }
    pub(crate) fn finish(self) -> Result<CursorBatch, String> {
        Ok(CursorBatch {
            request_id: self.id,
            slot: self.slot,
            observations: self.observations,
            boundary: self.boundary.ok_or("missing cursor operation boundary")?,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const READY: &str = r#"{"schema_version":3,"event":"backend_ready","capabilities":{"model":"cpu","vocab_size":100,"slots":[{"max_positions":64},{"max_positions":64}],"rollback":"exact","prefill_chunk":4,"sampling":true,"rollback_points":true,"fork":true,"cursor_protocol":1,"max_active":2,"max_advance_tokens":32768,"command_bytes":16777216,"event_bytes":65536,"event_count":8}}"#;
    fn event(name: &str, extra: &str) -> String {
        format!(
            r#"{{"schema_version":3,"event":"{name}","sequence":2,"request_id":"r","slot":0{extra}}}"#
        )
    }
    #[test]
    fn schema4_strict_capabilities() {
        let mut ready: serde_json::Value = serde_json::from_str(READY).unwrap();
        ready["schema_version"] = 4.into();
        ready["capabilities"]["cursor_protocol"] = 2.into();
        ready["capabilities"]["joint_max_rows"] = 2.into();
        ready["capabilities"]["joint_inputs_per_row"] = 1.into();
        ready["capabilities"]["joint_event_count"] = 65.into();
        assert!(parse_ready(&serde_json::to_vec(&ready).unwrap()).is_ok());
        for key in [
            "joint_max_rows",
            "joint_inputs_per_row",
            "joint_event_count",
        ] {
            let mut bad = ready.clone();
            bad["capabilities"].as_object_mut().unwrap().remove(key);
            assert!(parse_ready(&serde_json::to_vec(&bad).unwrap()).is_err());
        }
        ready["capabilities"]["extra"] = true.into();
        assert!(parse_ready(&serde_json::to_vec(&ready).unwrap()).is_err());
    }
    #[test]
    fn capability_echo_and_two_cursors() {
        let caps = parse_ready(READY.as_bytes()).unwrap();
        let hello = serialize_hello(&caps).unwrap();
        let ready: serde_json::Value = serde_json::from_str(READY).unwrap();
        let hello: serde_json::Value = serde_json::from_slice(&hello).unwrap();
        assert_eq!(hello["capabilities"], ready["capabilities"]);
        assert_eq!(caps.info.slots, vec![64, 64]);
        assert!(parse_ready(READY.replace("16777216", "16777217").as_bytes()).is_err());
        assert!(
            parse_ready(
                READY
                    .replace("\"sampling\":true", "\"sampling\":1")
                    .as_bytes()
            )
            .is_err()
        );
    }
    #[test]
    fn ready_supports_all_resident_counts_and_rejects_mismatch() {
        let mut ready: serde_json::Value = serde_json::from_str(READY).unwrap();
        for count in 1..=8 {
            ready["capabilities"]["slots"] =
                serde_json::json!(vec![serde_json::json!({"max_positions": 64}); count]);
            ready["capabilities"]["max_active"] = count.into();
            let caps = parse_ready(&serde_json::to_vec(&ready).unwrap()).unwrap();
            assert_eq!(caps.info.slots, vec![64; count]);
            assert_eq!(caps.max_active, count);
            ready["capabilities"]["max_active"] = (count + 1).into();
            assert!(parse_ready(&serde_json::to_vec(&ready).unwrap()).is_err());
            ready["capabilities"]["max_active"] = count.into();
            ready["capabilities"]["slots"][count - 1]["max_positions"] = 63.into();
            if count > 1 {
                assert!(parse_ready(&serde_json::to_vec(&ready).unwrap()).is_err());
            }
        }
        for count in [0, 9] {
            ready["capabilities"]["slots"] =
                serde_json::json!(vec![serde_json::json!({"max_positions": 64}); count]);
            ready["capabilities"]["max_active"] = count.into();
            assert!(parse_ready(&serde_json::to_vec(&ready).unwrap()).is_err());
        }
    }
    #[test]
    fn invalid_batch_is_fatal() {
        let caps = parse_ready(READY.as_bytes()).unwrap();
        for line in [
            event("accepted", "").replace("\"r\"", "\"other\""),
            event("accepted", "").replace("\"slot\":0", "\"slot\":1"),
            event("accepted", "").replace("\"sequence\":2", "\"sequence\":3"),
            event("accepted", ",\"extra\":0"),
            event("accepted", ",\"slot\":0"),
            event("token", ",\"token\":7"),
        ] {
            let mut parser = BatchParser::new("r", 0, 2, Operation::Begin, false, &caps);
            assert!(parser.push(line.as_bytes()).is_err(), "{line}");
        }
        let mut parser = BatchParser::new("r", 0, 2, Operation::Begin, false, &caps);
        assert!(parser.push(event("accepted", "").as_bytes()).unwrap());
        assert!(parser.push(event("accepted", "").as_bytes()).is_err());
        let mut parser = BatchParser::new("r", 0, 2, Operation::Advance, false, &caps);
        assert!(
            parser
                .push(event("token", ",\"token\":7").as_bytes())
                .is_err()
        );
        let mut parser = BatchParser::new("r", 0, 2, Operation::Advance, false, &caps);
        assert!(
            parser
                .push(event("prefilled", ",\"reused\":0,\"position\":1").as_bytes())
                .is_ok()
        );
        assert!(
            parser
                .push(event("yield", ",\"position\":1,\"digest\":\"cbf29ce484222325\"").as_bytes())
                .unwrap()
        );
        assert_eq!(parser.finish().unwrap().observations.len(), 1);
    }
    #[test]
    fn fragmented_limits_before_growth() {
        let mut writer = BoundedWriter::new(10);
        use std::io::Write;
        assert!(writer.write_all(b"1234567890").is_ok());
        assert!(writer.write_all(b"x").is_err());
        assert_eq!(writer.bytes.len(), 10);
        let caps = parse_ready(READY.as_bytes()).unwrap();
        let command = CursorCommand::Advance {
            request_id: "r".into(),
            max_input_tokens: 32769,
        };
        assert!(serialize_command(&command, 2, &caps).is_err());
        let request = BackendRequest {
            request_id: "r".into(),
            slot: 0,
            keep: 0,
            keep_digest: 0,
            append: vec![u32::MAX; 1 << 21],
            eos_ids: vec![1],
            max_new_tokens: 1,
            sampling: None,
            rollback_points: vec![],
            fork_from: None,
        };
        assert!(
            serialize_command(&CursorCommand::Begin(request), 2, &caps)
                .unwrap_err()
                .contains("wire bound")
        );
    }
    #[test]
    fn strict_nested_and_batch_order() {
        let caps = parse_ready(READY.as_bytes()).unwrap();
        for (temperature, top_p) in [
            (1000.00001, 1.0),
            (0.0, 1.00000001),
            (-1e-50, 1.0),
            (0.0, 1e-50),
        ] {
            assert!(
                WireSampling {
                    temperature,
                    top_p,
                    top_k: 0,
                    seed: 0
                }
                .normalize()
                .is_err()
            );
        }
        for line in [
            event(
                "done",
                r#","stop":"cancelled","position":1,"reused":0,"digest":"CBF29CE484222325","sampling":{"temperature":0,"top_p":1,"top_k":0,"seed":0},"forward_steps":1,"completion_tokens":1"#,
            ),
            event(
                "done",
                r#","stop":"cancelled","position":1,"reused":0,"digest":"cbf29ce484222325","sampling":{"temperature":0,"temperature":1,"top_p":1,"top_k":0,"seed":0},"forward_steps":1,"completion_tokens":1"#,
            ),
            event(
                "done",
                r#","stop":"cancelled","position":1,"reused":0,"digest":"cbf29ce484222325","sampling":{"temperature":0,"top_p":0,"top_k":0,"seed":0},"forward_steps":1,"completion_tokens":1"#,
            ),
            event(
                "rejected",
                r#","terminal":true,"message":"no","position":null,"digest":null"#,
            ),
            event("progress", r#","position":1.0"#),
        ] {
            let mut parser = BatchParser::new("r", 0, 2, Operation::Advance, false, &caps);
            assert!(parser.push(line.as_bytes()).is_err(), "{line}");
        }
        let mut parser = BatchParser::new("r", 0, 2, Operation::Advance, false, &caps);
        parser
            .push(event("prefilled", ",\"reused\":0,\"position\":1").as_bytes())
            .unwrap();
        assert!(
            parser
                .push(event("progress", ",\"position\":1").as_bytes())
                .is_err()
        );
        let mut parser = BatchParser::new("r", 0, 2, Operation::Advance, true, &caps);
        parser
            .push(event("token", ",\"token\":7").as_bytes())
            .unwrap();
        assert!(
            parser
                .push(event("token", ",\"token\":7").as_bytes())
                .is_err()
        );
        let mut parser = BatchParser::new("r", 0, 2, Operation::Advance, true, &caps);
        parser.count = 8;
        assert!(
            parser
                .push(event("yield", ",\"position\":1,\"digest\":\"cbf29ce484222325\"").as_bytes())
                .is_err()
        );
        let nested = format!("{}0{}", "[".repeat(33), "]".repeat(33));
        assert!(parse_closed::<serde_json::Value>(nested.as_bytes()).is_err());
        assert!(parse_closed::<serde_json::Value>(&[b'{', 0xff, b'}']).is_err());
    }
    #[test]
    fn nvfp4_readiness_exact_provenance_schema() {
        use crate::engine::nvfp4_test_support::{schema1, schema2, schema3, invalid};
        let wrap = |p: &str| READY.replacen("\"capabilities\":{", &format!("\"capabilities\":{{\"provenance\":{p},"), 1);
        for value in [schema1(), schema2(), schema3()] {
            let wire = wrap(&value.to_string());
            let parsed = parse_ready(wire.as_bytes()).unwrap();
            assert_eq!(serde_json::to_value(parsed.info.provenance.unwrap()).unwrap(), value);
        }
        for p in invalid() { let wire = wrap(&p); assert!(parse_ready(wire.as_bytes()).is_err(), "{wire}"); }
    }
    #[test]
    fn multi_token_negotiation_and_batches() {
        // Off: no field, the classic event bound, advances carry no field.
        let caps = parse_ready(READY.as_bytes()).unwrap();
        assert_eq!(caps.max_output_tokens, 1);
        let advance = CursorCommand::Advance {
            request_id: "r".into(),
            max_input_tokens: 4,
        };
        let wire: serde_json::Value =
            serde_json::from_slice(&serialize_command(&advance, 2, &caps).unwrap()).unwrap();
        assert!(wire.get("max_output_tokens").is_none());
        let mut ready: serde_json::Value = serde_json::from_str(READY).unwrap();
        for n in [2usize, 4, 16, 32] {
            ready["capabilities"]["max_output_tokens"] = n.into();
            ready["capabilities"]["event_count"] = (EVENT_COUNT + n - 1).into();
            let caps = parse_ready(&serde_json::to_vec(&ready).unwrap()).unwrap();
            assert_eq!(caps.max_output_tokens, n);
            assert_eq!(caps.event_count, EVENT_COUNT + n - 1);
            // Exact capability echo includes the field.
            let hello: serde_json::Value =
                serde_json::from_slice(&serialize_hello(&caps).unwrap()).unwrap();
            assert_eq!(hello["capabilities"], ready["capabilities"]);
            let wire: serde_json::Value =
                serde_json::from_slice(&serialize_command(&advance, 2, &caps).unwrap()).unwrap();
            assert_eq!(wire["max_output_tokens"], serde_json::json!(n));
            // A batch of n tokens parses; an n+1-th token fails closed.
            let mut parser = BatchParser::new("r", 0, 2, Operation::Advance, true, &caps);
            for t in 0..n {
                assert!(!parser.push(event("token", &format!(",\"token\":{t}")).as_bytes()).unwrap());
            }
            assert!(parser.push(event("token", ",\"token\":7").as_bytes()).is_err());
            let mut parser = BatchParser::new("r", 0, 2, Operation::Advance, true, &caps);
            for t in 0..n {
                parser.push(event("token", &format!(",\"token\":{t}")).as_bytes()).unwrap();
            }
            assert!(
                parser
                    .push(event("yield", ",\"position\":9,\"digest\":\"cbf29ce484222325\"").as_bytes())
                    .unwrap()
            );
            let batch = parser.finish().unwrap();
            assert_eq!(
                batch.observations,
                (0..n as u32).map(CursorObservation::Token).collect::<Vec<_>>()
            );
            // Begin still carries no tokens.
            let mut parser = BatchParser::new("r", 0, 2, Operation::Begin, false, &caps);
            assert!(parser.push(event("token", ",\"token\":7").as_bytes()).is_err());
        }
        // Out-of-range offers and a mismatched event bound fail closed.
        for (n, count) in [(0usize, 8usize), (1, 8), (33, 40), (4, 8), (4, 12), (4, 10)] {
            ready["capabilities"]["max_output_tokens"] = n.into();
            ready["capabilities"]["event_count"] = count.into();
            assert!(parse_ready(&serde_json::to_vec(&ready).unwrap()).is_err(), "{n} {count}");
        }
        ready["capabilities"]["max_output_tokens"] = serde_json::Value::Null;
        ready["capabilities"]["event_count"] = 9.into();
        assert!(parse_ready(&serde_json::to_vec(&ready).unwrap()).is_err());
        // Not with the schema-4 joint cursor.
        let mut joint = ready.clone();
        joint["schema_version"] = 4.into();
        joint["capabilities"]["cursor_protocol"] = 2.into();
        joint["capabilities"]["joint_max_rows"] = 2.into();
        joint["capabilities"]["joint_inputs_per_row"] = 1.into();
        joint["capabilities"]["joint_event_count"] = 65.into();
        joint["capabilities"]["max_output_tokens"] = 4.into();
        joint["capabilities"]["event_count"] = 11.into();
        assert!(parse_ready(&serde_json::to_vec(&joint).unwrap()).is_err());
    }

}
