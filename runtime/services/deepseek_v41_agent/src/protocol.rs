//! Protocol plumbing shared by the V4-0731 frontend: JSON-level request
//! normalization for real agent CLIs, and error bodies in each API's format.
//!
//! Normalization runs before the strict `deepseek-recipe` deserializers. It
//! only removes or rewrites fields that a text-only single-model server cannot
//! honor, so that a current Claude Code or Codex release is not rejected for
//! sending a capability this server does not have:
//! - Anthropic: `custom` tool type accepted; server/built-in tool types dropped
//!   (with a `tool_choice` naming them); unknown content blocks become
//!   `[Unsupported <type>]` text in user turns and are dropped from assistant
//!   turns; unknown `thinking`/`effort` spellings are dropped; the Claude Code
//!   attribution system block can be stripped.
//! - Chat Completions: `developer` role becomes `system`;
//!   `max_completion_tokens` fills `max_tokens`; non-function tools dropped;
//!   `reasoning` fills `reasoning_content`; `stream_options` without
//!   `stream` dropped.
//! - Responses: non-`apply_patch` custom (freeform) tools become single
//!   `input` string functions and are reported back as custom tool calls;
//!   unknown content blocks become placeholders; unknown enum spellings are
//!   dropped; `previous_response_id` is rejected (no server-side storage).
//! - Sampling hints outside the recipe's `temperature`/`top_p`: `top_k`
//!   (Anthropic; accepted as an extension by Chat and Responses) and `seed`
//!   (Chat; accepted as an extension by Anthropic and Responses).
//! - Reasoning effort: the client's spelling is kept as a hint; the model card
//!   maps it to its own scale ([`crate::model_card::ModelCard::parse_effort`]).

use std::collections::HashSet;

use axum::Json;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use serde_json::{Value, json};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Protocol {
    Anthropic,
    Chat,
    Responses,
}

impl Protocol {
    pub fn name(self) -> &'static str {
        match self {
            Self::Anthropic => "anthropic",
            Self::Chat => "chat",
            Self::Responses => "responses",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ErrorKind {
    InvalidRequest,
    Authentication,
    NotFound,
    ContextLimit,
    Overloaded,
    Unavailable,
    Internal,
}

impl ErrorKind {
    fn status(self, protocol: Protocol) -> StatusCode {
        match self {
            Self::InvalidRequest | Self::ContextLimit => StatusCode::BAD_REQUEST,
            Self::Authentication => StatusCode::UNAUTHORIZED,
            Self::NotFound => StatusCode::NOT_FOUND,
            // Claude Code retries 529 overloaded_error with backoff (honoring
            // retry-after), so a dead model backend is reported as that too:
            // the client shows a retry instead of hanging.
            Self::Overloaded | Self::Unavailable => match protocol {
                Protocol::Anthropic => StatusCode::from_u16(529).expect("529"),
                _ => StatusCode::SERVICE_UNAVAILABLE,
            },
            Self::Internal => StatusCode::INTERNAL_SERVER_ERROR,
        }
    }
}

/// Error body in the protocol's own format.
pub fn error_body(protocol: Protocol, kind: ErrorKind, message: &str) -> Value {
    match protocol {
        Protocol::Anthropic => {
            let kind = match kind {
                ErrorKind::InvalidRequest | ErrorKind::ContextLimit => "invalid_request_error",
                ErrorKind::Authentication => "authentication_error",
                ErrorKind::NotFound => "not_found_error",
                ErrorKind::Overloaded | ErrorKind::Unavailable => "overloaded_error",
                ErrorKind::Internal => "api_error",
            };
            json!({"type": "error", "error": {"type": kind, "message": message}})
        }
        Protocol::Chat | Protocol::Responses => {
            let (kind, code) = match kind {
                ErrorKind::InvalidRequest => ("invalid_request_error", Value::Null),
                ErrorKind::ContextLimit => ("invalid_request_error", json!("context_length_exceeded")),
                ErrorKind::Authentication => ("invalid_request_error", json!("invalid_api_key")),
                ErrorKind::NotFound => ("invalid_request_error", json!("model_not_found")),
                ErrorKind::Overloaded => ("server_error", json!("server_is_overloaded")),
                ErrorKind::Unavailable | ErrorKind::Internal => ("server_error", json!("server_error")),
            };
            let param = if kind == "invalid_request_error" && code == json!("context_length_exceeded") {
                json!(if protocol == Protocol::Chat { "messages" } else { "input" })
            } else {
                Value::Null
            };
            json!({"error": {"message": message, "type": kind, "param": param, "code": code}})
        }
    }
}

pub fn error_response(protocol: Protocol, kind: ErrorKind, message: &str) -> Response {
    let mut response =
        (kind.status(protocol), Json(error_body(protocol, kind, message))).into_response();
    if matches!(kind, ErrorKind::Overloaded | ErrorKind::Unavailable) {
        response
            .headers_mut()
            .insert("retry-after", axum::http::HeaderValue::from_static("5"));
    }
    response
}

/// Anthropic wording that Claude Code recognizes ("prompt is too long").
pub fn anthropic_prompt_too_long(prompt_tokens: usize, maximum: usize) -> String {
    format!("prompt is too long: {prompt_tokens} tokens > {maximum} maximum")
}

/// Anthropic wording for input + max_tokens over the window; Claude Code
/// retries such a request with a smaller `max_tokens`.
pub fn anthropic_input_and_max_tokens(prompt: usize, max_tokens: usize, window: usize) -> String {
    format!(
        "input length and `max_tokens` exceed context limit: {prompt} + {max_tokens} > {window}, decrease input length or `max_tokens` and try again"
    )
}

pub fn openai_context_message(prompt: usize, max_tokens: usize, window: usize) -> String {
    format!(
        "This model's maximum context length is {window} tokens. However, you requested {} tokens ({prompt} in the messages, {max_tokens} in the completion). Please reduce the length of the messages or completion.",
        prompt + max_tokens
    )
}

/// Request-level hints extracted during normalization, before the strict
/// deserializer consumes the body.
#[derive(Clone, Debug, Default)]
pub struct Hints {
    pub stream: bool,
    pub thinking: Option<bool>,
    /// The client's reasoning-effort spelling (lowercase), for the model card.
    pub effort: Option<String>,
    pub max_tokens: Option<u32>,
    pub affinity: Option<String>,
    /// Claude Code's subagent id (`x-claude-code-agent-id`).
    pub agent: Option<String>,
    /// Sampling: `top_k` (0 = off) and `seed`, when the request sets them.
    pub top_k: Option<u32>,
    pub seed: Option<u64>,
    /// Responses: freeform tools converted to `{input}` functions.
    pub custom_tools: HashSet<String>,
    pub dropped_tools: Vec<String>,
}

fn obj(value: &mut Value) -> Option<&mut serde_json::Map<String, Value>> {
    value.as_object_mut()
}

/// JSON Schema uses ECMAScript regexes, where `\0` (without a following
/// decimal digit) denotes NUL. The pinned recipe's Rust regex validator
/// rejects that spelling; `\u0000` has the same meaning in both dialects.
/// Consume escapes in pairs so a literal `\\0` stays literal.
fn normalize_schema_pattern(pattern: &str) -> String {
    let mut out = String::with_capacity(pattern.len());
    let mut chars = pattern.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch == '\\' {
            match chars.next() {
                Some('0') if !chars.peek().is_some_and(char::is_ascii_digit) => {
                    out.push_str(r"\u0000");
                }
                Some(escaped) => {
                    out.push(ch);
                    out.push(escaped);
                }
                None => out.push(ch),
            }
        } else {
            out.push(ch);
        }
    }
    out
}

/// Visit schema positions only. Property names, descriptions, defaults,
/// examples and enum/const values are user data, even when named `pattern`.
fn normalize_tool_schema(schema: &mut Value) {
    let Some(map) = schema.as_object_mut() else { return };
    if let Some(Value::String(pattern)) = map.get_mut("pattern") {
        *pattern = normalize_schema_pattern(pattern);
    }
    if let Some(patterns) = map.get_mut("patternProperties").and_then(Value::as_object_mut) {
        let mut normalized = serde_json::Map::new();
        for (pattern, mut child) in std::mem::take(patterns) {
            normalize_tool_schema(&mut child);
            let pattern = normalize_schema_pattern(&pattern);
            if let Some(previous) = normalized.remove(&pattern) {
                // Equivalent spellings can coexist; both constraints apply.
                child = json!({"allOf": [previous, child]});
            }
            normalized.insert(pattern, child);
        }
        *patterns = normalized;
    }
    for key in ["properties", "$defs", "definitions", "dependentSchemas", "dependencies"] {
        if let Some(children) = map.get_mut(key).and_then(Value::as_object_mut) {
            for child in children.values_mut() {
                normalize_tool_schema(child);
            }
        }
    }
    for key in [
        "additionalProperties", "unevaluatedProperties", "propertyNames",
        "additionalItems", "unevaluatedItems", "contains", "not", "if", "then", "else",
    ] {
        if let Some(child) = map.get_mut(key) {
            normalize_tool_schema(child);
        }
    }
    for key in ["items", "prefixItems", "allOf", "anyOf", "oneOf"] {
        if let Some(child) = map.get_mut(key) {
            if let Some(children) = child.as_array_mut() {
                for child in children {
                    normalize_tool_schema(child);
                }
            } else if key == "items" {
                normalize_tool_schema(child);
            }
        }
    }
}

fn unsupported_text(kind: &str, text_type: &str) -> Value {
    json!({"type": text_type, "text": format!("[Unsupported {kind}]")})
}

fn thinking_hint(value: Option<&Value>) -> Result<Option<bool>, ()> {
    match value
        .and_then(|thinking| thinking.get("type"))
        .and_then(Value::as_str)
    {
        None => Ok(None),
        Some("enabled") | Some("adaptive") => Ok(Some(true)),
        Some("disabled") => Ok(Some(false)),
        Some(_) => Err(()),
    }
}

fn max_tokens(value: Option<&Value>) -> Option<u32> {
    value
        .and_then(Value::as_u64)
        .map(|v| u32::try_from(v).unwrap_or(u32::MAX))
}

/// `top_k` and `seed` of any of the three APIs (absent or null: unset).
fn sampling_hints(
    root: &serde_json::Map<String, Value>,
    hints: &mut Hints,
) -> Result<(), String> {
    match root.get("top_k") {
        None | Some(Value::Null) => {}
        Some(value) => {
            let top_k = value
                .as_u64()
                .ok_or("top_k must be a non-negative integer")?;
            hints.top_k = Some(u32::try_from(top_k).unwrap_or(u32::MAX));
        }
    }
    match root.get("seed") {
        None | Some(Value::Null) => {}
        Some(value) => {
            let seed = value
                .as_u64()
                .filter(|&seed| seed < 1u64 << 63)
                .ok_or("seed must be an integer in [0, 2^63)")?;
            hints.seed = Some(seed);
        }
    }
    Ok(())
}

/// Effort spellings kept as hints (every API's, mapped by the model card).
const EFFORTS: &[&str] = &["none", "minimal", "low", "medium", "high", "xhigh", "max", "ultra"];
const ANTHROPIC_EFFORTS: &[&str] = &["low", "medium", "high", "xhigh", "ultra", "max"];

const ANTHROPIC_USER_BLOCKS: &[&str] = &[
    "text",
    "tool_reference",
    "tool_result",
    "image",
    "document",
];
const ANTHROPIC_ASSISTANT_BLOCKS: &[&str] = &[
    "text",
    "tool_reference",
    "tool_use",
    "thinking",
    "server_tool_use",
    "web_search_tool_result",
    "document",
    "image",
];
const ANTHROPIC_TEXT_BLOCKS: &[&str] = &["text", "tool_reference", "image", "document"];

fn normalize_text_blocks(content: &mut Value) {
    if let Some(blocks) = content.as_array_mut() {
        for block in blocks.iter_mut() {
            let kind = block
                .get("type")
                .and_then(Value::as_str)
                .unwrap_or("unknown")
                .to_string();
            if !ANTHROPIC_TEXT_BLOCKS.contains(&kind.as_str()) {
                *block = unsupported_text(&kind, "text");
            }
        }
    }
}

/// Normalize an Anthropic Messages (or count_tokens) body in place.
pub fn normalize_anthropic(
    value: &mut Value,
    strip_attribution: bool,
    session_header: Option<&str>,
) -> Result<Hints, String> {
    let root = obj(value).ok_or("request body must be a JSON object")?;
    let mut hints = Hints {
        stream: root.get("stream").and_then(Value::as_bool).unwrap_or(false),
        max_tokens: max_tokens(root.get("max_tokens")),
        affinity: session_header.map(str::to_string),
        ..Hints::default()
    };
    sampling_hints(root, &mut hints)?;
    match thinking_hint(root.get("thinking")) {
        Ok(thinking) => hints.thinking = thinking,
        Err(()) => {
            root.remove("thinking");
        }
    }
    if let Some(config) = root.get_mut("output_config").and_then(Value::as_object_mut) {
        if let Some(raw) = config.get("effort").and_then(Value::as_str) {
            let raw = raw.trim().to_ascii_lowercase();
            if EFFORTS.contains(&raw.as_str()) {
                hints.effort = Some(raw.clone());
            }
            // The recipe deserializer knows the Anthropic spellings only.
            if !ANTHROPIC_EFFORTS.contains(&raw.as_str()) {
                config.remove("effort");
            }
        }
    }
    if hints.affinity.is_none() {
        // Claude Code sends `metadata.user_id` either as a JSON object string
        // with `session_id` (2.1.x) or as `user_..._session_<uuid>`.
        let user_id = root
            .get("metadata")
            .and_then(|m| m.get("user_id"))
            .and_then(Value::as_str)
            .unwrap_or_default();
        hints.affinity = serde_json::from_str::<Value>(user_id)
            .ok()
            .and_then(|v| v.get("session_id").and_then(Value::as_str).map(str::to_string))
            .or_else(|| {
                user_id
                    .split("session_")
                    .nth(1)
                    .map(|session| format!("session_{session}"))
            })
            .filter(|session| !session.is_empty());
    }
    if let Some(tools) = root.get_mut("tools").and_then(Value::as_array_mut) {
        let mut kept = Vec::with_capacity(tools.len());
        for mut tool in tools.drain(..) {
            if let Some(schema) = tool.get_mut("input_schema") {
                normalize_tool_schema(schema);
            }
            let kind = tool.get("type").and_then(Value::as_str).map(str::to_string);
            match kind.as_deref() {
                None => kept.push(tool),
                Some("custom") => {
                    if let Some(map) = tool.as_object_mut() {
                        map.remove("type");
                    }
                    kept.push(tool);
                }
                Some(_) => {
                    if let Some(name) = tool.get("name").and_then(Value::as_str) {
                        hints.dropped_tools.push(name.to_string());
                    }
                }
            }
        }
        *tools = kept;
    }
    if let Some(choice) = root.get("tool_choice") {
        let named = choice
            .get("name")
            .and_then(Value::as_str)
            .map(str::to_string);
        if named.is_some_and(|name| hints.dropped_tools.contains(&name)) {
            root.remove("tool_choice");
        }
    }
    if let Some(system) = root.get_mut("system") {
        if let Some(blocks) = system.as_array_mut() {
            if strip_attribution {
                blocks.retain(|block| {
                    !block
                        .get("text")
                        .and_then(Value::as_str)
                        .is_some_and(|text| text.starts_with("x-anthropic-billing-header"))
                });
            }
        }
        normalize_text_blocks(system);
    }
    if let Some(messages) = root.get_mut("messages").and_then(Value::as_array_mut) {
        for message in messages.iter_mut() {
            let role = message
                .get("role")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_string();
            let Some(content) = message.get_mut("content") else {
                continue;
            };
            let Some(blocks) = content.as_array_mut() else {
                continue;
            };
            match role.as_str() {
                "user" => {
                    for block in blocks.iter_mut() {
                        let kind = block
                            .get("type")
                            .and_then(Value::as_str)
                            .unwrap_or("unknown")
                            .to_string();
                        if !ANTHROPIC_USER_BLOCKS.contains(&kind.as_str()) {
                            *block = unsupported_text(&kind, "text");
                        } else if kind == "tool_result" {
                            if let Some(inner) = block.get_mut("content") {
                                normalize_text_blocks(inner);
                            }
                        }
                    }
                }
                "assistant" => {
                    blocks.retain(|block| {
                        block
                            .get("type")
                            .and_then(Value::as_str)
                            .is_some_and(|kind| ANTHROPIC_ASSISTANT_BLOCKS.contains(&kind))
                    });
                    if blocks.is_empty() {
                        *content = Value::String(String::new());
                    }
                }
                "system" => normalize_text_blocks(content),
                _ => {}
            }
        }
    }
    Ok(hints)
}

const CHAT_EFFORTS: &[&str] = &["none", "minimal", "low", "medium", "high", "xhigh", "max"];

/// Normalize an OpenAI Chat Completions body in place.
pub fn normalize_chat(value: &mut Value) -> Result<Hints, String> {
    let root = obj(value).ok_or("request body must be a JSON object")?;
    let stream = root.get("stream").and_then(Value::as_bool).unwrap_or(false);
    if root.get("max_tokens").is_none_or(Value::is_null) {
        if let Some(limit) = root.remove("max_completion_tokens") {
            root.insert("max_tokens".into(), limit);
        }
    }
    let mut hints = Hints {
        stream,
        max_tokens: max_tokens(root.get("max_tokens")),
        affinity: root
            .get("prompt_cache_key")
            .or_else(|| root.get("user"))
            .and_then(Value::as_str)
            .map(str::to_string),
        ..Hints::default()
    };
    sampling_hints(root, &mut hints)?;
    if !stream {
        root.remove("stream_options");
    }
    match thinking_hint(root.get("thinking")) {
        Ok(thinking) => hints.thinking = thinking,
        Err(()) => {
            root.remove("thinking");
        }
    }
    if let Some(effort) = root.get("reasoning_effort").and_then(Value::as_str) {
        if CHAT_EFFORTS.contains(&effort) {
            hints.effort = Some(effort.to_string());
            if effort == "none" {
                hints.thinking = hints.thinking.or(Some(false));
            }
        } else {
            root.remove("reasoning_effort");
        }
    }
    if let Some(tools) = root.get_mut("tools").and_then(Value::as_array_mut) {
        tools.retain(|tool| {
            tool.get("type").and_then(Value::as_str) == Some("function")
                && tool.get("function").is_some_and(Value::is_object)
        });
        for tool in tools {
            if let Some(schema) = tool.get_mut("function").and_then(|f| f.get_mut("parameters")) {
                normalize_tool_schema(schema);
            }
        }
    }
    if let Some(choice) = root.get("tool_choice") {
        if choice.is_object() && choice.get("type").and_then(Value::as_str) != Some("function") {
            root.remove("tool_choice");
        }
    }
    if let Some(messages) = root.get_mut("messages").and_then(Value::as_array_mut) {
        for message in messages.iter_mut() {
            let Some(map) = message.as_object_mut() else {
                continue;
            };
            if map.get("role").and_then(Value::as_str) == Some("developer") {
                map.insert("role".into(), json!("system"));
            }
            if map.get("role").and_then(Value::as_str) == Some("assistant")
                && map.get("reasoning_content").is_none_or(Value::is_null)
            {
                if let Some(reasoning) = map.remove("reasoning") {
                    if reasoning.is_string() {
                        map.insert("reasoning_content".into(), reasoning);
                    }
                }
            }
            if let Some(blocks) = map.get_mut("content").and_then(Value::as_array_mut) {
                for block in blocks.iter_mut() {
                    let kind = block
                        .get("type")
                        .and_then(Value::as_str)
                        .unwrap_or("unknown")
                        .to_string();
                    match kind.as_str() {
                        "text" | "image_url" | "file" => {}
                        "input_text" | "output_text" => {
                            if let Some(block) = block.as_object_mut() {
                                block.insert("type".into(), json!("text"));
                            }
                        }
                        _ => *block = unsupported_text(&kind, "text"),
                    }
                }
            }
        }
    }
    Ok(hints)
}

const RESPONSES_EFFORTS: &[&str] = &["none", "minimal", "low", "medium", "high", "xhigh", "max"];

fn freeform_function(tool: &Value, name: &str) -> Value {
    let description = tool
        .get("description")
        .and_then(Value::as_str)
        .unwrap_or_default();
    json!({
        "type": "function",
        "name": name,
        "description": description,
        "parameters": {
            "type": "object",
            "properties": {"input": {"type": "string", "description": "The raw tool input."}},
            "required": ["input"],
            "additionalProperties": false
        }
    })
}

fn normalize_response_blocks(blocks: &mut Value, allowed: &[&str]) {
    if let Some(blocks) = blocks.as_array_mut() {
        for block in blocks.iter_mut() {
            let kind = block
                .get("type")
                .and_then(Value::as_str)
                .unwrap_or("unknown")
                .to_string();
            if !allowed.contains(&kind.as_str()) {
                *block = unsupported_text(&kind, "input_text");
            }
        }
    }
}

/// Normalize an OpenAI Responses body in place.
pub fn normalize_responses(value: &mut Value) -> Result<Hints, String> {
    let root = obj(value).ok_or("request body must be a JSON object")?;
    if root
        .get("previous_response_id")
        .is_some_and(|id| !id.is_null())
    {
        return Err(
            "previous_response_id is not supported: this server does not store responses; send the full input with store=false"
                .into(),
        );
    }
    let mut hints = Hints {
        stream: root.get("stream").and_then(Value::as_bool).unwrap_or(false),
        max_tokens: max_tokens(root.get("max_output_tokens")),
        affinity: root
            .get("prompt_cache_key")
            .and_then(Value::as_str)
            .map(str::to_string),
        ..Hints::default()
    };
    sampling_hints(root, &mut hints)?;
    if let Some(reasoning) = root.get_mut("reasoning") {
        if reasoning.is_null() {
            hints.thinking = None;
        } else if let Some(map) = reasoning.as_object_mut() {
            match map.get("effort").and_then(Value::as_str) {
                Some(effort) if RESPONSES_EFFORTS.contains(&effort) => {
                    hints.effort = Some(effort.to_string());
                    if effort == "none" {
                        hints.thinking = Some(false);
                    }
                }
                Some(_) => {
                    map.remove("effort");
                }
                None => {}
            }
            for key in ["summary", "generate_summary"] {
                if let Some(summary) = map.get(key).and_then(Value::as_str) {
                    if !["auto", "concise", "detailed"].contains(&summary) {
                        map.remove(key);
                    }
                }
            }
        }
    }
    if let Some(text) = root.get_mut("text").and_then(Value::as_object_mut) {
        if let Some(format) = text.get("format") {
            let kind = format.get("type").and_then(Value::as_str);
            if !matches!(kind, Some("text" | "json_object" | "json_schema")) {
                text.remove("format");
            }
        }
        if let Some(verbosity) = text.get("verbosity").and_then(Value::as_str) {
            if !["low", "medium", "high"].contains(&verbosity) {
                text.remove("verbosity");
            }
        }
    }
    if let Some(tools) = root.get_mut("tools").and_then(Value::as_array_mut) {
        for tool in tools.iter_mut() {
            let kind = tool.get("type").and_then(Value::as_str).unwrap_or_default();
            let name = tool
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_string();
            if kind == "custom" && name != "apply_patch" && !name.is_empty() {
                hints.custom_tools.insert(name.clone());
                *tool = freeform_function(tool, &name);
            }
            if tool.get("type").and_then(Value::as_str) == Some("function") {
                if let Some(schema) = tool.get_mut("parameters") {
                    normalize_tool_schema(schema);
                }
            }
        }
    }
    if let Some(choice) = root.get("tool_choice") {
        if let Some(kind) = choice.get("type").and_then(Value::as_str) {
            let custom_name = choice.get("name").and_then(Value::as_str).unwrap_or_default();
            if kind == "custom" && hints.custom_tools.contains(custom_name) {
                let rewritten = json!({"type": "function", "name": custom_name});
                root.insert("tool_choice".into(), rewritten);
            } else if !matches!(kind, "function" | "custom")
                && !kind.starts_with("web_search")
            {
                root.remove("tool_choice");
            }
        }
    }
    if let Some(items) = root.get_mut("input").and_then(Value::as_array_mut) {
        for item in items.iter_mut() {
            let kind = item.get("type").and_then(Value::as_str).map(str::to_string);
            match kind.as_deref() {
                None | Some("message") => {
                    if let Some(content) = item.get_mut("content") {
                        normalize_response_blocks(
                            content,
                            &["input_text", "output_text", "input_image", "input_file"],
                        );
                    }
                }
                Some("function_call_output") | Some("custom_tool_call_output") => {
                    if let Some(output) = item.get_mut("output") {
                        normalize_response_blocks(
                            output,
                            &["input_text", "input_image", "input_file"],
                        );
                    }
                }
                _ => {}
            }
        }
    }
    Ok(hints)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn schema_null_escape_preserves_literals_and_non_null_escapes() {
        for (pattern, expected) in [
            (r"^[^=\0]+$", r"^[^=\u0000]+$"),
            (r"\0", r"\u0000"),
            (r"\0é", r"\u0000é"),
            (r"\0０", r"\u0000０"),
            (r"\\0", r"\\0"),
            (r"\\\0", r"\\\u0000"),
            (r"\01", r"\01"),
            (r"\08", r"\08"),
            (r"\d+\u0000\x00", r"\d+\u0000\x00"),
            (r"trailing\", r"trailing\"),
            ("literal\0", "literal\0"),
        ] {
            assert_eq!(normalize_schema_pattern(pattern), expected, "{pattern:?}");
        }
    }

    #[test]
    fn schema_null_escape_only_changes_schema_regex_positions() {
        let mut schema = json!({
            "type": "object",
            "description": r"Leave \0 alone",
            "default": {"pattern": r"\0"},
            "examples": [{"properties": {"pattern": r"\0"}}],
            "enum": [{"pattern": r"\0"}],
            "const": {"pattern": r"\0"},
            "properties": {
                "pattern": {"type": "string", "pattern": r"\0", "default": r"\0"},
                "env": {"type": "object", "propertyNames": {"pattern": r"^[^=\0]+$"}},
                "items": {"type": "array", "items": {"anyOf": [{"pattern": r"\0"}]}}
            },
            "$defs": {"value": {"pattern": r"\0"}},
            "allOf": [{"properties": {"ref": {"$ref": "#/$defs/value"}}}],
            "dependencies": {"pattern": ["pattern", r"\0"]},
            "patternProperties": {r"^\0$": {"type": "string"}, r"^\u0000$": {"maxLength": 4}}
        });
        let mut expected = schema.clone();
        expected["properties"]["pattern"]["pattern"] = json!(r"\u0000");
        expected["properties"]["env"]["propertyNames"]["pattern"] = json!(r"^[^=\u0000]+$");
        expected["properties"]["items"]["items"]["anyOf"][0]["pattern"] = json!(r"\u0000");
        expected["$defs"]["value"]["pattern"] = json!(r"\u0000");
        expected["patternProperties"] = json!({r"^\u0000$": {
            "allOf": [{"type": "string"}, {"maxLength": 4}]
        }});
        normalize_tool_schema(&mut schema);
        assert_eq!(schema, expected);
        normalize_tool_schema(&mut schema);
        assert_eq!(schema, expected, "normalization is idempotent");
    }

    #[test]
    fn anthropic_normalization_keeps_claude_code_requests_convertible() {
        let mut body = json!({
            "model": "deepseek-v4-flash",
            "max_tokens": 32000,
            "stream": true,
            "thinking": {"type": "adaptive"},
            "output_config": {"effort": "turbo"},
            "metadata": {"user_id": "user_abc_account__session_1234"},
            "system": [
                {"type": "text", "text": "x-anthropic-billing-header: cc_version=2.1; cch=abc;"},
                {"type": "text", "text": "You are Claude Code.", "cache_control": {"type": "ephemeral"}}
            ],
            "tools": [
                {"name": "Bash", "description": "run", "input_schema": {"type": "object"}},
                {"type": "custom", "name": "Edit", "input_schema": {"type": "object"}},
                {"type": "web_search_20250305", "name": "web_search"}
            ],
            "tool_choice": {"type": "tool", "name": "web_search"},
            "messages": [
                {"role": "user", "content": [{"type": "search_result", "source": "x"}, {"type": "text", "text": "hi"}]},
                {"role": "assistant", "content": [{"type": "redacted_thinking", "data": "x"}]}
            ]
        });
        let hints = normalize_anthropic(&mut body, true, None).unwrap();
        assert!(hints.stream);
        assert_eq!(hints.thinking, Some(true));
        assert_eq!(hints.effort, None);
        assert_eq!(hints.max_tokens, Some(32000));
        assert_eq!(hints.affinity.as_deref(), Some("session_1234"));
        assert_eq!(hints.dropped_tools, vec!["web_search".to_string()]);
        assert!(body.get("tool_choice").is_none());
        assert!(body["output_config"].get("effort").is_none());
        assert_eq!(body["system"].as_array().unwrap().len(), 1);
        assert_eq!(body["tools"].as_array().unwrap().len(), 2);
        assert!(body["tools"][1].get("type").is_none());
        assert_eq!(body["messages"][0]["content"][0]["text"], "[Unsupported search_result]");
        assert_eq!(body["messages"][1]["content"], "");
        let request: deepseek_recipe::anthropic::MessagesRequest =
            serde_json::from_value(body).unwrap();
        use deepseek_recipe::request::ProtocolRequest;
        request
            .convert(deepseek_recipe::request::ConversionOptions::default())
            .unwrap();
    }

    #[test]
    fn chat_and_responses_normalization() {
        let mut chat = json!({
            "model": "m", "max_completion_tokens": 77, "stream_options": {"include_usage": true},
            "reasoning_effort": "none",
            "tools": [{"type": "function", "function": {"name": "f"}}, {"type": "web_search"}],
            "messages": [
                {"role": "developer", "content": "dev"},
                {"role": "assistant", "content": "a", "reasoning": "why"},
                {"role": "user", "content": [{"type": "input_text", "text": "t"}, {"type": "audio"}]}
            ]
        });
        let hints = normalize_chat(&mut chat).unwrap();
        assert_eq!(hints.max_tokens, Some(77));
        assert_eq!(hints.thinking, Some(false));
        assert!(chat.get("stream_options").is_none());
        assert_eq!(chat["tools"].as_array().unwrap().len(), 1);
        assert_eq!(chat["messages"][0]["role"], "system");
        assert_eq!(chat["messages"][1]["reasoning_content"], "why");
        assert_eq!(chat["messages"][2]["content"][0]["type"], "text");
        assert_eq!(chat["messages"][2]["content"][1]["text"], "[Unsupported audio]");

        let mut responses = json!({
            "model": "m", "stream": true, "prompt_cache_key": "conv-1",
            "reasoning": {"effort": "medium", "summary": "none"},
            "tools": [{"type": "custom", "name": "grep_files", "description": "d"}],
            "tool_choice": {"type": "custom", "name": "grep_files"},
            "input": [{"role": "user", "content": [{"type": "input_text", "text": "x"}, {"type": "refusal"}]}]
        });
        let hints = normalize_responses(&mut responses).unwrap();
        assert_eq!(hints.affinity.as_deref(), Some("conv-1"));
        assert_eq!(hints.effort.as_deref(), Some("medium"));
        assert!(hints.custom_tools.contains("grep_files"));
        assert_eq!(responses["tools"][0]["type"], "function");
        assert_eq!(responses["tool_choice"]["type"], "function");
        assert!(responses["reasoning"].get("summary").is_none());
        assert_eq!(responses["input"][0]["content"][1]["type"], "input_text");
        assert!(normalize_responses(&mut json!({"previous_response_id": "resp_1"})).is_err());
    }

    #[test]
    fn sampling_hints_are_extracted_and_validated() {
        let mut anthropic = json!({"model": "m", "max_tokens": 4, "top_k": 40, "messages": []});
        let hints = normalize_anthropic(&mut anthropic, true, None).unwrap();
        assert_eq!((hints.top_k, hints.seed), (Some(40), None));
        let mut chat = json!({"model": "m", "seed": 1234, "top_k": null, "messages": []});
        let hints = normalize_chat(&mut chat).unwrap();
        assert_eq!((hints.top_k, hints.seed), (None, Some(1234)));
        let mut responses = json!({"model": "m", "input": "x", "seed": 5, "top_k": 3});
        let hints = normalize_responses(&mut responses).unwrap();
        assert_eq!((hints.top_k, hints.seed), (Some(3), Some(5)));
        assert!(normalize_anthropic(&mut json!({"top_k": -1}), true, None).is_err());
        assert!(normalize_anthropic(&mut json!({"top_k": 1.5}), true, None).is_err());
        assert!(normalize_chat(&mut json!({"seed": 9223372036854775808u64})).is_err());
    }

    #[test]
    fn error_bodies_follow_each_protocol() {
        assert_eq!(
            error_body(Protocol::Anthropic, ErrorKind::ContextLimit, "prompt is too long: 9 tokens > 8 maximum"),
            json!({"type": "error", "error": {"type": "invalid_request_error", "message": "prompt is too long: 9 tokens > 8 maximum"}})
        );
        assert_eq!(
            error_body(Protocol::Responses, ErrorKind::ContextLimit, "m")["error"]["code"],
            "context_length_exceeded"
        );
        assert_eq!(
            error_body(Protocol::Chat, ErrorKind::Overloaded, "busy")["error"]["code"],
            "server_is_overloaded"
        );
        assert_eq!(ErrorKind::Overloaded.status(Protocol::Anthropic).as_u16(), 529);
    }
}
