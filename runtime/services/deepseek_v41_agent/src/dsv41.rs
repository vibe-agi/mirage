//! DeepSeek-V4.1 prompt rendering: a port of the official
//! `encoding/encoding.py` of DeepSeek-V4.1-Flash (revision
//! `dba1be0a40aa45a94ad051997016db3960a90277`, file SHA-256
//! `502bdaec8a3fd88ebc24c4721a7038fbe42f2063c664638127056107920035c1`; see
//! `PROVENANCE.md`). The last-real-user guard additionally follows authenticated
//! 1017 revision `1bae0e1088993b9b82de08f59de5be5a34e42170`, encoding.py SHA-256
//! `13231c592e958fb39e2af6001dae69d90e7a36b265702b9b390236fb387599e2`.
//!
//! The port works on the official message model itself: OpenAI-format message
//! objects (`role`, `content`, `content_blocks`, `reasoning_content`,
//! `tool_calls`, `tools`, `response_format`, `task`, `wo_eos`), so the same
//! JSON can be rendered by `encoding.py` and by this module and compared byte
//! for byte (`tests/fixtures/dsv41`). Python dictionary semantics are kept
//! (missing keys, `x or ""`, truthiness, insertion order), and every JSON text
//! goes through [`crate::pyjson`] (`json.loads` / `json.dumps(ensure_ascii=
//! False)`). The service converts each request into that message list with
//! [`messages_from_conversation`] and renders it with [`render_segments`].
//!
//! V4.1 relative to V4: DSML tags with a leading space (`<｜DSML｜ calls>`,
//! `<｜DSML｜ invoke>`, `<｜DSML｜ parameter>`); a numeric reasoning effort
//! 1..=100 (`low`/`high`/`max` = 50/75/100, default `high`) rendered after
//! `<｜System｜>` at the start of thinking prompts; `<｜System｜>` messages in
//! the middle of the conversation, which count as user messages for the
//! generation header and for `drop_thinking`.
//!
//! Not ported: `context` (incremental encoding; the service always renders
//! the whole conversation), image records (Mirage runs no vision encoder, so an
//! image block is an error; the service replaces images before rendering) and
//! the output parser (`parse_message_from_completion_text`; streamed output is
//! parsed by `deepseek-recipe`, which accepts the V4.1 tag names, and the tests
//! check it against the official parser's results). Where `encoding.py`
//! raises, this module returns [`RenderError::Invalid`].

use std::collections::HashMap;

use deepseek_recipe_core::conversation::{Conversation, ReasoningEffort, ResponseFormat};
use deepseek_recipe_core::messages::{InputMessage, ToolCall};
use deepseek_recipe_core::tools::{ToolChoice, ToolDefinition};
use serde_json::{Map, Value, json};

use crate::prompt::{ImagePolicy, Segment, ToolDefaults, canonical_arguments, tool_defaults};
use crate::pyjson::{self, PyValue};

pub const BOS: &str = "<｜begin▁of▁sentence｜>";
pub const EOS: &str = "<｜end▁of▁sentence｜>";
pub const THINK_START: &str = "<think>";
pub const THINK_END: &str = "</think>";
pub const DSML: &str = "｜DSML｜";
pub const SYSTEM: &str = "<｜System｜>";
pub const USER: &str = "<｜User｜>";
pub const ASSISTANT: &str = "<｜Assistant｜>";
pub const LATEST_REMINDER: &str = "<｜latest_reminder｜>";
pub const IMAGE_PLACEHOLDER: &str = "<｜deepseek_image｜>";
pub const UNSUPPORTED_IMAGE: &str = "[Unsupported image]";
/// `tool_calls_block_name`, `tool_call_tag_name`, `tool_parameter_tag_name`.
pub const CALLS_TAG: &str = " calls";
pub const INVOKE_TAG: &str = " invoke";
pub const PARAMETER_TAG: &str = " parameter";

const TASK_TOKENS: [(&str, &str); 6] = [
    ("action", "<｜action｜>"),
    ("query", "<｜query｜>"),
    ("authority", "<｜authority｜>"),
    ("domain", "<｜domain｜>"),
    ("title", "<｜title｜>"),
    ("read_url", "<｜read_url｜>"),
];

/// Reasoning effort: the official integer budget 1..=100.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Effort(u8);

impl Effort {
    /// `REASONING_EFFORT_MAPPINGS`: low 50, high 75, max 100.
    pub const LOW: Self = Self(50);
    pub const HIGH: Self = Self(75);
    pub const MAX: Self = Self(100);
    /// `DEFAULT_REASONING_EFFORT = "high"`.
    pub const DEFAULT: Self = Self::HIGH;

    pub fn new(budget: u32) -> Option<Self> {
        (1..=100).contains(&budget).then_some(Self(budget as u8))
    }

    pub fn budget(self) -> u8 {
        self.0
    }

    /// The values `encoding.py` accepts: `low`, `high`, `max` or an integer
    /// in 1..=100.
    pub fn parse(value: &str) -> Option<Self> {
        match value.trim() {
            "low" => Some(Self::LOW),
            "high" => Some(Self::HIGH),
            "max" => Some(Self::MAX),
            number => number.parse::<u32>().ok().and_then(Self::new),
        }
    }

    /// A client's effort spelling (Anthropic `output_config.effort`, OpenAI
    /// `reasoning_effort` / `reasoning.effort`) mapped as `deepseek-recipe`
    /// maps it for V4.1: `minimal`/`low` 50, `medium`/`high`/`xhigh` 75,
    /// `max`/`ultra` 100 (`none` disables thinking before an effort matters).
    /// Official values and integers are accepted as well.
    pub fn parse_client(value: &str) -> Option<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "none" | "minimal" | "low" => Some(Self::LOW),
            "medium" | "high" | "xhigh" => Some(Self::HIGH),
            "max" | "ultra" => Some(Self::MAX),
            other => Self::parse(other),
        }
    }

    pub fn from_recipe(effort: ReasoningEffort) -> Self {
        match effort {
            ReasoningEffort::Low => Self::LOW,
            ReasoningEffort::High | ReasoningEffort::Xhigh => Self::HIGH,
            ReasoningEffort::Max => Self::MAX,
        }
    }

    /// `REASONING_EFFORT_TEMPLATE`.
    pub fn prefix(self) -> String {
        format!(
            "Reasoning Effort: {} (range 1-100, the higher the value, the more thorough the reasoning)\n\n",
            self.0
        )
    }
}

impl Default for Effort {
    fn default() -> Self {
        Self::DEFAULT
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RenderError {
    AssistantPrefill,
    ImagesUnsupported,
    EmptyConversation,
    /// A message list `encoding.py` rejects (it raises).
    Invalid(String),
}

impl std::fmt::Display for RenderError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::AssistantPrefill => f.write_str(
                "a trailing assistant message (assistant prefill) is not supported by this server",
            ),
            Self::ImagesUnsupported => {
                f.write_str("this DeepSeek-V4.1 server does not accept images")
            }
            Self::EmptyConversation => f.write_str("at least one message is required"),
            Self::Invalid(message) => write!(f, "invalid conversation: {message}"),
        }
    }
}

impl std::error::Error for RenderError {}

fn invalid(message: impl Into<String>) -> RenderError {
    RenderError::Invalid(message.into())
}

// ---------------------------------------------------------------------------
// Python dictionary helpers

fn role_of(message: &Value) -> Option<&str> {
    message.get("role").and_then(Value::as_str)
}

/// `dict.get(key)` that treats JSON `null` like a missing key (`None`).
fn get<'a>(message: &'a Value, key: &str) -> Option<&'a Value> {
    message.get(key).filter(|value| !value.is_null())
}

/// Python truthiness.
fn truthy(value: Option<&Value>) -> bool {
    match value {
        None | Some(Value::Null) => false,
        Some(Value::Bool(flag)) => *flag,
        Some(Value::Number(number)) => number.as_f64().is_some_and(|x| x != 0.0),
        Some(Value::String(text)) => !text.is_empty(),
        Some(Value::Array(items)) => !items.is_empty(),
        Some(Value::Object(map)) => !map.is_empty(),
    }
}

/// `value or ""` for a text field.
fn text_or_empty(value: Option<&Value>, what: &str) -> Result<String, RenderError> {
    if !truthy(value) {
        return Ok(String::new());
    }
    value
        .and_then(Value::as_str)
        .map(str::to_string)
        .ok_or_else(|| invalid(format!("{what} must be a string")))
}

/// `str.format` of a text field (`None` prints as `None`).
fn text_formatted(value: Option<&Value>, what: &str) -> Result<String, RenderError> {
    match value {
        None | Some(Value::Null) => Ok("None".into()),
        Some(Value::String(text)) => Ok(text.clone()),
        Some(_) => Err(invalid(format!("{what} must be a string"))),
    }
}

/// `f"{value}"` of a block type (missing prints as `None`).
fn type_name(value: Option<&Value>) -> String {
    match value {
        None | Some(Value::Null) => "None".into(),
        Some(Value::String(text)) => text.clone(),
        Some(other) => other.to_string(),
    }
}

/// A dictionary key as Python compares it (strings by value, other JSON by text).
fn hash_key(value: &Value) -> String {
    match value {
        Value::String(text) => format!("s:{text}"),
        other => format!("j:{other}"),
    }
}

// ---------------------------------------------------------------------------
// Tool names, schemas and arguments

enum Namespace<'a> {
    Name(&'a str),
    Dict(&'a Map<String, Value>),
}

fn namespace_of(value: Option<&Value>) -> Result<Option<Namespace<'_>>, RenderError> {
    match value {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(name)) => Ok(Some(Namespace::Name(name))),
        Some(Value::Object(map)) => Ok(Some(Namespace::Dict(map))),
        Some(_) => Err(invalid("tool namespace must be a string or an object")),
    }
}

/// `_split_tool_name`: returns (namespace, bare name).
fn split_tool_name<'a>(
    name: &'a str,
    namespace: Option<Namespace<'a>>,
) -> Result<(Option<Namespace<'a>>, &'a str), RenderError> {
    let (namespace, name) = match name.split_once("::") {
        Some((prefix, bare)) => {
            match &namespace {
                None => {}
                Some(Namespace::Name(given)) if *given == prefix => {}
                _ => return Err(invalid(format!("conflicting tool namespaces for {name}"))),
            }
            (Some(Namespace::Name(prefix)), bare)
        }
        None => (namespace, name),
    };
    if name.contains("::") {
        return Err(invalid(format!("tool name must not contain '::': {name}")));
    }
    if let Some(Namespace::Name(prefix)) = &namespace {
        if prefix.contains("::") {
            return Err(invalid(format!("tool namespace must not contain '::': {prefix}")));
        }
    }
    Ok((namespace, name))
}

/// `_tool_name_for_encoding` of a tool (or tool call) with `name` and an
/// optional `namespace` (a string, or an object with a `name`).
fn name_for_encoding(name: &str, namespace: Option<&Value>) -> Result<String, RenderError> {
    let namespace = match namespace_of(namespace)? {
        Some(Namespace::Dict(map)) => Some(Namespace::Name(
            map.get("name")
                .and_then(Value::as_str)
                .ok_or_else(|| invalid("tool namespace object must have a name"))?,
        )),
        other => other,
    };
    let (namespace, name) = split_tool_name(name, namespace)?;
    Ok(match namespace {
        Some(Namespace::Name(prefix)) => format!("{prefix}::{name}"),
        _ => name.to_string(),
    })
}

/// The rendered name of one OpenAI-format tool call
/// (`tool_calls_from_openai_format`, then `_tool_name_for_encoding`).
fn call_name(tool_call: &Value) -> Result<String, RenderError> {
    let function = tool_call
        .get("function")
        .ok_or_else(|| invalid("tool call has no function"))?;
    let name = function
        .get("name")
        .and_then(Value::as_str)
        .ok_or_else(|| invalid("tool call has no function name"))?;
    let given = if truthy(tool_call.get("namespace")) {
        tool_call.get("namespace")
    } else {
        get(function, "namespace")
    };
    let (namespace, bare) = split_tool_name(name, namespace_of(given)?)?;
    match namespace {
        None => Ok(bare.to_string()),
        Some(Namespace::Name(prefix)) => name_for_encoding(bare, Some(&Value::String(prefix.into()))),
        Some(Namespace::Dict(map)) => name_for_encoding(bare, Some(&Value::Object(map.clone()))),
    }
}

/// `tools_from_openai_format`: the function objects as `encoding.py` dumps them.
pub fn tools_from_openai_format(tools: &Value) -> Result<Vec<Value>, RenderError> {
    let items = tools
        .as_array()
        .ok_or_else(|| invalid("tools must be a list"))?;
    let mut functions = Vec::with_capacity(items.len());
    for tool in items {
        let mut function = tool
            .get("function")
            .and_then(Value::as_object)
            .cloned()
            .ok_or_else(|| invalid("tool has no function object"))?;
        if let Some(namespace) = get(tool, "namespace") {
            function.insert("namespace".into(), namespace.clone());
        }
        let name = function
            .get("name")
            .and_then(Value::as_str)
            .ok_or_else(|| invalid("tool function has no name"))?
            .to_string();
        let encoded = name_for_encoding(&name, function.get("namespace"))?;
        function.insert("name".into(), Value::String(encoded));
        let namespace = function.shift_remove("namespace");
        if let Some(Value::Object(namespace)) = namespace {
            if truthy(namespace.get("description")) {
                let prefix = namespace["description"]
                    .as_str()
                    .ok_or_else(|| invalid("namespace description must be a string"))?;
                let own = text_or_empty(function.get("description"), "tool description")?;
                function.insert("description".into(), Value::String(format!("{prefix}\n{own}")));
            }
        }
        functions.push(Value::Object(function));
    }
    Ok(functions)
}

/// `render_tools`.
pub fn render_tools(functions: &[Value]) -> String {
    let schemas = functions
        .iter()
        .map(pyjson::dumps_json)
        .collect::<Vec<_>>()
        .join("\n");
    format!(
        "## Tools\n\nYou have access to a set of tools to help answer the user's question. You can invoke tools by writing a \"<{DSML}{CALLS_TAG}>\" block like the following:\n\n\
<{DSML}{CALLS_TAG}>\n<{DSML}{INVOKE_TAG} name=\"$TOOL_NAME\">\n<{DSML}{PARAMETER_TAG} name=\"$PARAMETER_NAME\" string=\"true|false\">$PARAMETER_VALUE</{DSML}{PARAMETER_TAG}>\n...\n</{DSML}{INVOKE_TAG}>\n<{DSML}{INVOKE_TAG} name=\"$TOOL_NAME2\">\n...\n</{DSML}{INVOKE_TAG}>\n</{DSML}{CALLS_TAG}>\n\n\
String parameters should be specified as is and set `string=\"true\"`. For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string=\"false\"`.\n\n\
If thinking_mode is enabled (triggered by {THINK_START}), you MUST output your complete reasoning inside {THINK_START}...{THINK_END} BEFORE any tool calls or final response.\n\n\
Otherwise, output directly after {THINK_END} with tool calls or final response.\n\n\
### Available Tool Schemas\n\n{schemas}\n\n\
You MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.\n"
    )
}

/// `encode_arguments_to_dsml` of a tool call's `arguments` (a JSON string,
/// possibly double-encoded, or an object).
pub fn encode_arguments(arguments: &Value) -> String {
    let mut parsed = PyValue::from_json(arguments);
    if !matches!(parsed, PyValue::Dict(_)) {
        for _ in 0..2 {
            let PyValue::Str(text) = &parsed else { break };
            match pyjson::loads(text) {
                Ok(value) => parsed = value,
                Err(_) => break,
            }
        }
        if !matches!(parsed, PyValue::Dict(_)) {
            parsed = PyValue::Dict(vec![("arguments".into(), PyValue::from_json(arguments))]);
        }
    }
    let PyValue::Dict(entries) = parsed else {
        unreachable!("arguments are a dict here")
    };
    entries
        .iter()
        .map(|(key, value)| match value {
            PyValue::Str(text) => format!(
                "<{DSML}{PARAMETER_TAG} name=\"{key}\" string=\"true\">{text}</{DSML}{PARAMETER_TAG}>"
            ),
            other => format!(
                "<{DSML}{PARAMETER_TAG} name=\"{key}\" string=\"false\">{}</{DSML}{PARAMETER_TAG}>",
                pyjson::dumps(other)
            ),
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// The `\n\n<｜DSML｜ calls>...</｜DSML｜ calls>` part of an assistant message
/// for already rendered (name, arguments) pairs.
fn tool_calls_block(calls: &[(String, String)]) -> String {
    let invokes = calls
        .iter()
        .map(|(name, arguments)| {
            format!("<{DSML}{INVOKE_TAG} name=\"{name}\">\n{arguments}\n</{DSML}{INVOKE_TAG}>")
        })
        .collect::<Vec<_>>()
        .join("\n");
    format!("\n\n<{DSML}{CALLS_TAG}>\n{invokes}\n</{DSML}{CALLS_TAG}>")
}

/// The DSML block for typed tool calls (without the leading `"\n\n"`), as
/// the model writes it.
pub fn render_tool_calls(tool_calls: &[ToolCall]) -> String {
    let calls = tool_calls
        .iter()
        .map(|call| (call.name.clone(), encode_arguments(&Value::String(call.arguments.clone()))))
        .collect::<Vec<_>>();
    tool_calls_block(&calls)[2..].to_string()
}

/// The rendered body of an assistant message after the generation header:
/// `{reasoning}</think>` when thinking is rendered, the content, the DSML
/// block and EOS. This is the span the model generates.
pub fn assistant_body(
    content: &str,
    reasoning: Option<&str>,
    tool_calls: &[ToolCall],
    include_thinking: bool,
) -> String {
    let mut body = String::new();
    if include_thinking {
        body.push_str(reasoning.unwrap_or_default());
        body.push_str(THINK_END);
    }
    body.push_str(content);
    if !tool_calls.is_empty() {
        let calls = tool_calls
            .iter()
            .map(|call| (call.name.clone(), encode_arguments(&Value::String(call.arguments.clone()))))
            .collect::<Vec<_>>();
        body.push_str(&tool_calls_block(&calls));
    }
    body.push_str(EOS);
    body
}

/// [`assistant_body`] with canonical tool-call arguments (the structural
/// splice key; see [`crate::prompt::canonical_arguments`]).
pub fn canonical_assistant_body(
    content: &str,
    reasoning: Option<&str>,
    tool_calls: &[ToolCall],
    include_thinking: bool,
    defaults: &ToolDefaults,
) -> String {
    let calls = tool_calls
        .iter()
        .map(|call| ToolCall {
            id: call.id.clone(),
            name: call.name.clone(),
            arguments: canonical_arguments(&call.name, &call.arguments, defaults),
        })
        .collect::<Vec<_>>();
    assistant_body(content, reasoning, &calls, include_thinking)
}

// ---------------------------------------------------------------------------
// Preprocessing

fn validate_no_image_tokens(message: &Value) -> Result<(), RenderError> {
    for key in ["content", "reasoning_content"] {
        if message
            .get(key)
            .and_then(Value::as_str)
            .is_some_and(|text| text.contains(IMAGE_PLACEHOLDER))
        {
            return Err(invalid(format!(
                "{key} contains the image special token '{IMAGE_PLACEHOLDER}'"
            )));
        }
    }
    Ok(())
}

fn check_blocks(blocks: &[Value]) -> Result<(), RenderError> {
    for block in blocks {
        let Some(map) = block.as_object() else { continue };
        match map.get("type").and_then(Value::as_str) {
            Some("image" | "image_url") => return Err(RenderError::ImagesUnsupported),
            Some("tool_result") => {
                if let Some(inner) = map.get("content").and_then(Value::as_array) {
                    check_blocks(inner)?;
                }
            }
            Some("text") => {
                if map
                    .get("text")
                    .and_then(Value::as_str)
                    .is_some_and(|text| text.contains(IMAGE_PLACEHOLDER))
                {
                    return Err(invalid(format!(
                        "a text block contains the image placeholder '{IMAGE_PLACEHOLDER}'"
                    )));
                }
            }
            _ => {}
        }
    }
    Ok(())
}

/// `process_image_messages` without images: list `content` becomes
/// `content_blocks` (and `content` the joined text blocks).
fn process_messages(messages: &[Value]) -> Result<Vec<Value>, RenderError> {
    let mut processed = Vec::with_capacity(messages.len());
    for message in messages {
        let mut message = message.clone();
        validate_no_image_tokens(&message)?;
        let map = message
            .as_object_mut()
            .ok_or_else(|| invalid("every message must be an object"))?;
        if map.get("content").is_some_and(Value::is_array) && !map.contains_key("content_blocks") {
            let content = map.shift_remove("content").expect("content");
            map.insert("content_blocks".into(), content);
        }
        if truthy(map.get("content_blocks")) {
            let blocks = map["content_blocks"]
                .as_array()
                .ok_or_else(|| invalid("content_blocks must be a list"))?;
            check_blocks(blocks)?;
            if !map.get("content").is_some_and(Value::is_string) {
                let texts = blocks
                    .iter()
                    .filter(|block| block.get("type").and_then(Value::as_str) == Some("text"))
                    .map(|block| text_or_empty(block.get("text"), "text block"))
                    .collect::<Result<Vec<_>, _>>()?;
                map.insert("content".into(), Value::String(texts.join("\n\n")));
            }
        }
        processed.push(message);
    }
    Ok(processed)
}

/// `merge_tool_messages`.
pub fn merge_tool_messages(messages: &[Value]) -> Result<Vec<Value>, RenderError> {
    let mut merged: Vec<Value> = Vec::with_capacity(messages.len());
    let open_user = |merged: &Vec<Value>, check_task: bool| {
        merged.last().is_some_and(|last| {
            role_of(last) == Some("user")
                && last.get("content_blocks").is_some()
                && (!check_task || get(last, "task").is_none())
        })
    };
    for message in messages {
        let mut message = message.clone();
        match role_of(&message) {
            Some("tool") => {
                let block = json!({
                    "type": "tool_result",
                    "tool_use_id": message.get("tool_call_id").cloned().unwrap_or(json!("")),
                    "content": message.get("content").cloned().unwrap_or(json!("")),
                });
                if open_user(&merged, false) {
                    merged
                        .last_mut()
                        .and_then(|last| last["content_blocks"].as_array_mut())
                        .ok_or_else(|| invalid("content_blocks must be a list"))?
                        .push(block);
                } else {
                    merged.push(json!({"role": "user", "content_blocks": [block]}));
                }
            }
            Some("user") => {
                let blocks = match get(&message, "content_blocks") {
                    Some(blocks) => blocks.clone(),
                    None => json!([{
                        "type": "text",
                        "text": message.get("content").cloned().unwrap_or(json!("")),
                    }]),
                };
                if open_user(&merged, true) {
                    let items = blocks
                        .as_array()
                        .ok_or_else(|| invalid("content_blocks must be a list"))?
                        .clone();
                    merged
                        .last_mut()
                        .and_then(|last| last["content_blocks"].as_array_mut())
                        .ok_or_else(|| invalid("content_blocks must be a list"))?
                        .extend(items);
                } else {
                    message["content_blocks"] = blocks;
                    merged.push(message);
                }
            }
            _ => merged.push(message),
        }
    }
    Ok(merged)
}

/// `sort_tool_results_by_call_order`.
pub fn sort_tool_results_by_call_order(messages: &mut [Value]) {
    let mut order: HashMap<String, usize> = HashMap::new();
    for message in messages.iter_mut() {
        match role_of(message) {
            Some("assistant") if truthy(message.get("tool_calls")) => {
                order.clear();
                for (index, call) in message["tool_calls"].as_array().into_iter().flatten().enumerate() {
                    let id = if truthy(call.get("id")) {
                        call.get("id").cloned()
                    } else {
                        call.get("function").and_then(|function| function.get("id")).cloned()
                    };
                    if let Some(id) = id.filter(|id| truthy(Some(id))) {
                        order.insert(hash_key(&id), index);
                    }
                }
            }
            Some("user") if truthy(message.get("content_blocks")) => {
                let Some(blocks) = message["content_blocks"].as_array_mut() else {
                    continue;
                };
                let positions = blocks
                    .iter()
                    .enumerate()
                    .filter(|(_, block)| block.get("type").and_then(Value::as_str) == Some("tool_result"))
                    .map(|(index, _)| index)
                    .collect::<Vec<_>>();
                if positions.len() > 1 && !order.is_empty() {
                    let mut sorted = positions.iter().map(|&index| blocks[index].clone()).collect::<Vec<_>>();
                    sorted.sort_by_key(|block| {
                        let id = block.get("tool_use_id").cloned().unwrap_or(json!(""));
                        order.get(&hash_key(&id)).copied().unwrap_or(0)
                    });
                    for (index, block) in positions.into_iter().zip(sorted) {
                        blocks[index] = block;
                    }
                }
            }
            _ => {}
        }
    }
}

/// `find_last_user_index`: mid-conversation system messages count as user
/// messages. `None` is Python's `-1`.
pub fn find_last_user_index(messages: &[Value]) -> Option<usize> {
    messages.iter().enumerate().rev().find_map(|(index, message)| {
        let role = role_of(message);
        if role == Some("user") || (role == Some("system") && index > 0) {
            // Official 1017: nonempty tool-only blocks continue the same turn.
            if let Some(blocks) = message.get("content_blocks").and_then(Value::as_array) {
                if !blocks.is_empty() && !blocks.iter().any(|block|
                    matches!(block.get("type").and_then(Value::as_str), Some("text" | "image" | "image_url"))) {
                    return None;
                }
            }
            return Some(index);
        }
        None
    })
}

fn at_or_after(index: usize, last_user: Option<usize>) -> bool {
    last_user.is_none_or(|last| index >= last)
}

/// `_drop_thinking_messages`.
fn drop_thinking_messages(messages: &[Value]) -> Vec<Value> {
    const KEEP: [&str; 5] = ["user", "system", "tool", "latest_reminder", "direct_search_results"];
    let last_user = find_last_user_index(messages);
    let mut result = Vec::with_capacity(messages.len());
    for (index, message) in messages.iter().enumerate() {
        let role = role_of(message);
        if role.is_some_and(|role| KEEP.contains(&role)) || at_or_after(index, last_user) {
            result.push(message.clone());
        } else if role == Some("assistant") {
            let mut message = message.clone();
            if let Some(map) = message.as_object_mut() {
                map.shift_remove("reasoning_content");
            }
            result.push(message);
        }
    }
    result
}

// ---------------------------------------------------------------------------
// Rendering

/// One rendered message, split so the service can splice generated tokens
/// and mark rollback points: `head` (the `<｜System｜>` + effort prefix at
/// index 0), `body`, `tail` (the generation header or a task token).
struct Rendered {
    head: String,
    body: String,
    tail: String,
    /// Assistant messages: the body with canonical tool-call arguments.
    canonical: Option<String>,
    /// Assistant messages in thinking mode rendered without reasoning.
    reasoning_dropped: bool,
}

fn render_one(
    index: usize,
    messages: &[Value],
    thinking: bool,
    drop_thinking: bool,
    effort: Effort,
    defaults: &ToolDefaults,
) -> Result<Rendered, RenderError> {
    let message = &messages[index];
    let last_user = find_last_user_index(messages);
    let role = get(message, "role");
    let content = message.get("content");
    let tools = if truthy(message.get("tools")) {
        Some(tools_from_openai_format(&message["tools"])?)
    } else {
        None
    };
    let tool_calls = if truthy(message.get("tool_calls")) {
        let calls = message["tool_calls"]
            .as_array()
            .ok_or_else(|| invalid("tool_calls must be a list"))?;
        let mut rendered = Vec::with_capacity(calls.len());
        for call in calls {
            let name = call_name(call)?;
            let arguments = call
                .get("function")
                .and_then(|function| function.get("arguments"))
                .ok_or_else(|| invalid("tool call has no arguments"))?;
            rendered.push((name, arguments.clone()));
        }
        Some(rendered)
    } else {
        None
    };

    let effort_prompt = if index == 0 && thinking {
        effort.prefix()
    } else {
        String::new()
    };
    let mut head = String::new();
    if index == 0 && (!effort_prompt.is_empty() || role.and_then(Value::as_str) == Some("system")) {
        head.push_str(SYSTEM);
    }
    head.push_str(&effort_prompt);

    let mut body = String::new();
    let mut canonical = None;
    let mut reasoning_dropped = false;
    match role.and_then(Value::as_str) {
        Some("system") => {
            if index > 0 {
                body.push_str(SYSTEM);
            }
            body.push_str(&text_or_empty(content, "system content")?);
            if let Some(tools) = &tools {
                body.push_str("\n\n");
                body.push_str(&render_tools(tools));
            }
            if let Some(format) = message.get("response_format").filter(|value| truthy(Some(value))) {
                body.push_str("\n\n## Response Format:\n\nYou MUST strictly adhere to the following schema to reply:\n");
                body.push_str(&pyjson::dumps_json(format));
            }
        }
        Some("user") => {
            body.push_str(USER);
            if truthy(message.get("content_blocks")) {
                let blocks = message["content_blocks"]
                    .as_array()
                    .ok_or_else(|| invalid("content_blocks must be a list"))?;
                let mut parts = Vec::with_capacity(blocks.len());
                for block in blocks {
                    let kind = block.get("type");
                    match kind.and_then(Value::as_str) {
                        Some("text") => parts.push(match block.get("text") {
                            None => String::new(),
                            Some(Value::String(text)) => text.clone(),
                            Some(_) => return Err(invalid("text block text must be a string")),
                        }),
                        Some("tool_result") => {
                            let tool_content = match block.get("content") {
                                None => String::new(),
                                Some(Value::String(text)) => text.clone(),
                                Some(Value::Array(items)) => {
                                    let mut texts = Vec::with_capacity(items.len());
                                    for item in items {
                                        if item.get("type").and_then(Value::as_str) == Some("text") {
                                            texts.push(match item.get("text") {
                                                None => String::new(),
                                                Some(Value::String(text)) => text.clone(),
                                                Some(_) => {
                                                    return Err(invalid("tool result text must be a string"));
                                                }
                                            });
                                        } else {
                                            texts.push(format!("[Unsupported {}]", type_name(item.get("type"))));
                                        }
                                    }
                                    texts.join("\n\n")
                                }
                                Some(_) => return Err(invalid("tool result content must be a string or a list")),
                            };
                            parts.push(format!("<tool_result>{tool_content}</tool_result>"));
                        }
                        _ => parts.push(format!("[Unsupported {}]", type_name(kind))),
                    }
                }
                body.push_str(&parts.join("\n\n"));
            } else {
                body.push_str(&text_or_empty(content, "user content")?);
            }
        }
        Some("latest_reminder") => {
            body.push_str(LATEST_REMINDER);
            body.push_str(&text_formatted(content, "latest_reminder content")?);
        }
        Some("tool") => {
            return Err(invalid(
                "deepseek_v41 merges tool messages into user; please preprocess with merge_tool_messages()",
            ));
        }
        Some("assistant") => {
            let summary = text_or_empty(content, "assistant content")?;
            let reasoning = text_or_empty(message.get("reasoning_content"), "reasoning_content")?;
            let previous_task = index > 0 && get(&messages[index - 1], "task").is_some();
            let include_thinking = thinking
                && !previous_task
                && (!drop_thinking || last_user.is_none_or(|last| index > last));
            reasoning_dropped = thinking && !include_thinking;
            let mut calls = Vec::new();
            let mut canonical_calls = Vec::new();
            for (name, arguments) in tool_calls.iter().flatten() {
                calls.push((name.clone(), encode_arguments(arguments)));
                let text = match arguments {
                    Value::String(text) => text.clone(),
                    other => other.to_string(),
                };
                canonical_calls.push((
                    name.clone(),
                    encode_arguments(&Value::String(canonical_arguments(name, &text, defaults))),
                ));
            }
            let assemble = |calls: &[(String, String)]| {
                let mut text = String::new();
                if include_thinking {
                    text.push_str(&reasoning);
                    text.push_str(THINK_END);
                }
                text.push_str(&summary);
                if !calls.is_empty() {
                    text.push_str(&tool_calls_block(calls));
                }
                if !truthy(message.get("wo_eos")) {
                    text.push_str(EOS);
                }
                text
            };
            body = assemble(&calls);
            canonical = Some(assemble(&canonical_calls));
        }
        _ => {
            return Err(invalid(format!("unknown role: {}", type_name(role))));
        }
    }

    // Transition tokens, depending on what follows.
    let mut tail = String::new();
    let next_role = messages.get(index + 1).map(role_of);
    let continues = matches!(next_role, Some(Some("assistant" | "latest_reminder")));
    if next_role.is_none() || continues {
        if let Some(task) = get(message, "task") {
            let task = task
                .as_str()
                .and_then(|task| TASK_TOKENS.iter().find(|(name, _)| *name == task))
                .ok_or_else(|| invalid(format!("invalid task: {task}")))?;
            if task.0 != "action" {
                tail.push_str(task.1);
            } else {
                tail.push_str(ASSISTANT);
                tail.push_str(if thinking { THINK_START } else { THINK_END });
                tail.push_str(task.1);
            }
        } else if role.and_then(Value::as_str) == Some("user")
            || (role.and_then(Value::as_str) == Some("system") && index > 0)
        {
            tail.push_str(ASSISTANT);
            let open = if !drop_thinking && thinking {
                true
            } else {
                drop_thinking && thinking && at_or_after(index, last_user)
            };
            tail.push_str(if open { THINK_START } else { THINK_END });
        }
    }
    Ok(Rendered {
        head,
        body,
        tail,
        canonical,
        reasoning_dropped,
    })
}

/// `render_message`.
pub fn render_message(
    index: usize,
    messages: &[Value],
    thinking: bool,
    drop_thinking: bool,
    effort: Effort,
) -> Result<String, RenderError> {
    let rendered = render_one(index, messages, thinking, drop_thinking, effort, &ToolDefaults::new())?;
    Ok(format!("{}{}{}", rendered.head, rendered.body, rendered.tail))
}

/// The preprocessed message list `_encode_messages_text` renders, and the
/// effective `drop_thinking`.
fn prepare(messages: &[Value], thinking: bool, drop_thinking: bool) -> Result<(Vec<Value>, bool), RenderError> {
    let processed = process_messages(messages)?;
    let mut merged = merge_tool_messages(&processed)?;
    sort_tool_results_by_call_order(&mut merged);
    let effective = drop_thinking && !merged.iter().any(|message| truthy(message.get("tools")));
    let merged = if thinking && effective {
        drop_thinking_messages(&merged)
    } else {
        merged
    };
    Ok((merged, effective))
}

/// `encode_messages(messages, thinking_mode, drop_thinking=...,
/// reasoning_effort=...)` with the default BOS token and no context, as
/// segments: assistant bodies are separate ([`Segment::AssistantBody`]) and
/// [`Segment::Boundary`] marks the end of the leading system message and of
/// the first user message (before its generation header) when the text after
/// it starts with a special token.
pub fn render_segments(
    messages: &[Value],
    thinking: bool,
    drop_thinking: bool,
    effort: Effort,
) -> Result<Vec<Segment>, RenderError> {
    let (messages, effective_drop) = prepare(messages, thinking, drop_thinking)?;
    let defaults = tool_defaults(
        &messages
            .iter()
            .filter(|message| truthy(message.get("tools")))
            .map(|message| tools_from_openai_format(&message["tools"]))
            .collect::<Result<Vec<_>, _>>()?
            .concat(),
    );
    let first_user = messages.iter().position(|message| role_of(message) == Some("user"));
    let mut segments = vec![Segment::Text(BOS.to_string())];
    for index in 0..messages.len() {
        let rendered = render_one(index, &messages, thinking, effective_drop, effort, &defaults)?;
        if !rendered.head.is_empty() {
            segments.push(Segment::Text(rendered.head));
        }
        match rendered.canonical {
            Some(canonical) => segments.push(Segment::AssistantBody {
                text: rendered.body,
                canonical,
                reasoning_dropped: rendered.reasoning_dropped,
            }),
            None => segments.push(Segment::Text(rendered.body)),
        }
        if index == 0 && role_of(&messages[0]) == Some("system") {
            segments.push(Segment::Boundary);
        }
        if Some(index) == first_user {
            segments.push(Segment::Boundary);
        }
        if !rendered.tail.is_empty() {
            segments.push(Segment::Text(rendered.tail));
        }
    }
    // A boundary counts only where the text after it starts with a special
    // token (then the tokens before it do not depend on that text).
    let mut checked = Vec::with_capacity(segments.len());
    for index in 0..segments.len() {
        if segments[index] == Segment::Boundary {
            let next = segments[index + 1..]
                .iter()
                .map(Segment::text)
                .find(|text| !text.is_empty())
                .unwrap_or("");
            if ![USER, ASSISTANT, LATEST_REMINDER, SYSTEM]
                .iter()
                .any(|token| next.starts_with(token))
                || checked.last() == Some(&Segment::Boundary)
            {
                continue;
            }
        }
        checked.push(segments[index].clone());
    }
    Ok(checked)
}

/// `encode_messages(...)` as one string.
pub fn encode_messages(
    messages: &[Value],
    thinking: bool,
    drop_thinking: bool,
    effort: Effort,
) -> Result<String, RenderError> {
    Ok(crate::prompt::join_segments(&render_segments(
        messages,
        thinking,
        drop_thinking,
        effort,
    )?))
}

// ---------------------------------------------------------------------------
// Service conversion

#[derive(Clone, Copy, Debug)]
pub struct RenderOptions {
    /// Official `drop_thinking` (default true); `encoding.py` disables it
    /// when any message declares tools.
    pub drop_thinking: bool,
    pub effort: Effort,
    pub images: ImagePolicy,
}

impl Default for RenderOptions {
    fn default() -> Self {
        Self {
            drop_thinking: true,
            effort: Effort::DEFAULT,
            images: ImagePolicy::Placeholder,
        }
    }
}

/// The function object the service renders for a declared tool:
/// `{"name", "description" (when given), "parameters"}` in OpenAI format.
pub fn openai_tool(tool: &ToolDefinition) -> Value {
    let mut function = Map::new();
    function.insert("name".into(), Value::String(tool.name.clone()));
    if let Some(description) = &tool.description {
        function.insert("description".into(), Value::String(description.clone()));
    }
    function.insert("parameters".into(), tool.parameters.clone());
    json!({"type": "function", "function": Value::Object(function)})
}

fn apply_images(content: &str, image_count: usize, policy: ImagePolicy) -> Result<String, RenderError> {
    if image_count == 0 {
        return Ok(content.to_string());
    }
    match policy {
        ImagePolicy::Reject => Err(RenderError::ImagesUnsupported),
        ImagePolicy::Placeholder => Ok(content.replace(
            deepseek_recipe_core::multimodal::IMAGE_SPECIAL_TOKEN,
            UNSUPPORTED_IMAGE,
        )),
    }
}

/// The official message list for a protocol-independent conversation. Each
/// message keeps its role and position (system messages after the first
/// non-system message are V4.1 mid-conversation system messages); tools and
/// the response format go on the leading system message, which is inserted
/// empty when the conversation has none.
pub fn messages_from_conversation(
    conversation: &Conversation,
    images: ImagePolicy,
) -> Result<Vec<Value>, RenderError> {
    let mut messages = Vec::with_capacity(conversation.messages.len() + 1);
    for message in &conversation.messages {
        messages.push(match message {
            InputMessage::System { content } => json!({"role": "system", "content": content}),
            InputMessage::User {
                content,
                image_sources,
            } => json!({
                "role": "user",
                "content": apply_images(content, image_sources.len(), images)?,
            }),
            InputMessage::Tool {
                content,
                image_sources,
                tool_call_id,
            } => json!({
                "role": "tool",
                "tool_call_id": tool_call_id,
                "content": apply_images(content, image_sources.len(), images)?,
            }),
            InputMessage::Assistant {
                content,
                reasoning_content,
                tool_calls,
            } => {
                let mut message = json!({"role": "assistant", "content": content});
                if let Some(reasoning) = reasoning_content {
                    message["reasoning_content"] = json!(reasoning);
                }
                if let Some(calls) = tool_calls.as_ref().filter(|calls| !calls.is_empty()) {
                    message["tool_calls"] = calls
                        .iter()
                        .map(|call| {
                            json!({
                                "id": call.id,
                                "type": "function",
                                "function": {"name": call.name, "arguments": call.arguments},
                            })
                        })
                        .collect();
                }
                message
            }
            InputMessage::LatestReminder { content } => {
                json!({"role": "latest_reminder", "content": content})
            }
        });
    }
    let tools_active = conversation.tool_choice != ToolChoice::None && !conversation.tools.is_empty();
    let response_format = match conversation.response_format {
        ResponseFormat::Text => None,
        ResponseFormat::JsonObject => Some(json!({"type": "json_object"})),
    };
    if tools_active || response_format.is_some() {
        if messages.first().and_then(role_of) != Some("system") {
            messages.insert(0, json!({"role": "system", "content": ""}));
        }
        if tools_active {
            messages[0]["tools"] = conversation.tools.iter().map(openai_tool).collect();
        }
        if let Some(format) = response_format {
            messages[0]["response_format"] = format;
        }
    }
    Ok(messages)
}

/// Whether the official rendering already ends with an open generation
/// header: the last message other than `latest_reminder` messages is a user
/// message or a mid-conversation system message (and carries no task).
fn ends_with_generation_header(messages: &[Value]) -> bool {
    let merged = merge_tool_messages(messages).unwrap_or_default();
    merged
        .iter()
        .enumerate()
        .rev()
        .find(|(_, message)| role_of(message) != Some("latest_reminder"))
        .is_some_and(|(index, message)| {
            get(message, "task").is_none()
                && (role_of(message) == Some("user") || (role_of(message) == Some("system") && index > 0))
        })
}

/// The generation prompt for the next assistant turn, as segments: the
/// official rendering of the conversation, then (service policy) the
/// generation header when the rendering does not end with one (a conversation
/// of system messages only, or a trailing `latest_reminder` after a leading
/// system message), and `\n\n<｜DSML｜ calls>\n` for a required tool call.
pub fn render_prompt_segments(
    conversation: &Conversation,
    options: &RenderOptions,
) -> Result<Vec<Segment>, RenderError> {
    let messages = messages_from_conversation(conversation, options.images)?;
    match messages.last().and_then(role_of) {
        None => return Err(RenderError::EmptyConversation),
        Some("assistant") => return Err(RenderError::AssistantPrefill),
        _ => {}
    }
    let thinking = conversation.thinking_mode;
    let mut segments = render_segments(&messages, thinking, options.drop_thinking, options.effort)?;
    let mut tail = String::new();
    if !ends_with_generation_header(&messages) {
        tail.push_str(ASSISTANT);
        tail.push_str(if thinking { THINK_START } else { THINK_END });
    }
    if conversation.tool_choice == ToolChoice::Required && !conversation.tools.is_empty() {
        tail.push_str(&format!("\n\n<{DSML}{CALLS_TAG}>\n"));
    }
    if !tail.is_empty() {
        segments.push(Segment::Text(tail));
    }
    Ok(segments)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn user(text: &str) -> Value {
        json!({"role": "user", "content": text})
    }

    // Official 1017 test_encoding.py::test_v41_drop_thinking_without_tools.
    fn native_target_tool_continuation() -> Vec<Value> {
        vec![user("q1"), json!({"role":"assistant","content":"a1","reasoning_content":"r1"}),
            user("q2"), json!({"role":"assistant","reasoning_content":"r2","tool_calls":[
                {"id":"c1","type":"function","function":{"name":"lookup","arguments":"{}"}}]}),
            json!({"role":"tool","tool_call_id":"c1","content":"value"})]
    }

    #[test]
    fn native_target_tool_continuation_retains_current_reasoning() {
        let mut messages = native_target_tool_continuation();
        let prompt=encode_messages(&messages,true,true,Effort::DEFAULT).unwrap();
        let joined: String=render_segments(&messages,true,true,Effort::DEFAULT).unwrap().iter().map(Segment::text).collect();
        assert_eq!(joined,prompt);
        let expected = format!("{BOS}{SYSTEM}Reasoning Effort: 75 (range 1-100, the higher the value, the more thorough the reasoning)\n\n{USER}q1{ASSISTANT}{THINK_END}a1{EOS}{USER}q2{ASSISTANT}{THINK_START}r2{THINK_END}\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"lookup\">\n\n</｜DSML｜ invoke>\n</｜DSML｜ calls>{EOS}{USER}<tool_result>value</tool_result>{ASSISTANT}{THINK_START}");
        assert_eq!(prompt, expected);
        assert!(!prompt.contains("r1"));
        assert!(prompt.contains("<think>r2</think>"), "missing current-turn reasoning: {prompt}");
        assert!(prompt.ends_with("<tool_result>value</tool_result><｜Assistant｜><think>"));
        messages.push(user("q3"));
        let next=encode_messages(&messages,true,true,Effort::DEFAULT).unwrap();
        assert!(!next.contains("r2"));
        assert!(next.ends_with("q3<｜Assistant｜><think>"));
        messages.pop();
        messages.push(json!({"role":"user","content_blocks":[
            {"type":"tool_result","content":"another value"},{"type":"text","text":"q3"}]}));
        let mixed=encode_messages(&messages,true,true,Effort::DEFAULT).unwrap();
        assert!(!mixed.contains("r2"));
        assert!(mixed.ends_with("<tool_result>another value</tool_result>\n\nq3<｜Assistant｜><think>"));
    }

    #[test]
    fn native_target_last_real_user_guard_preserves_other_boundaries() {
        let mut messages=vec![user("q"),json!({"role":"user","content_blocks":[{"type":"tool_result","content":"v"}]})];
        assert_eq!(find_last_user_index(&messages),Some(0));
        for blocks in [json!([]), json!([{"type":"text","text":"next"},{"type":"tool_result","content":"v"}]),
            json!([{"type":"image"}]),json!([{"type":"image_url"}])] {
            messages[1]["content_blocks"]=blocks;
            assert_eq!(find_last_user_index(&messages),Some(1));
        }
        messages[1]=user(""); assert_eq!(find_last_user_index(&messages),Some(1));
        messages[1]=json!({"role":"system","content":"mid"}); assert_eq!(find_last_user_index(&messages),Some(1));
        assert_eq!(find_last_user_index(&[json!({"role":"system","content":"initial"})]),None);
    }

    #[test]
    fn native_target_declared_tools_retain_all_reasoning() {
        let mut messages=native_target_tool_continuation();
        messages[0]["tools"]=json!([{"type":"function","function":{"name":"lookup","parameters":{"type":"object"}}}]);
        let prompt=encode_messages(&messages,true,true,Effort::DEFAULT).unwrap();
        assert!(prompt.contains("r1") && prompt.contains("r2"));
    }

    #[test]
    fn effort_values_follow_the_official_mapping() {
        assert_eq!(Effort::parse("low"), Some(Effort::LOW));
        assert_eq!(Effort::parse("high").map(Effort::budget), Some(75));
        assert_eq!(Effort::parse("max").map(Effort::budget), Some(100));
        assert_eq!(Effort::parse("60").map(Effort::budget), Some(60));
        for bad in ["0", "101", "medium", "xhigh", "", "-5"] {
            assert_eq!(Effort::parse(bad), None, "{bad}");
        }
        assert_eq!(Effort::parse_client("medium"), Some(Effort::HIGH));
        assert_eq!(Effort::parse_client("xhigh"), Some(Effort::HIGH));
        assert_eq!(Effort::parse_client("minimal"), Some(Effort::LOW));
        assert_eq!(Effort::parse_client("ultra"), Some(Effort::MAX));
        assert_eq!(Effort::parse_client("42").map(Effort::budget), Some(42));
        assert_eq!(Effort::DEFAULT, Effort::HIGH);
    }

    #[test]
    fn thinking_prompt_starts_with_system_and_effort() {
        let prompt = encode_messages(&[user("hi")], true, true, Effort::new(60).unwrap()).unwrap();
        assert_eq!(
            prompt,
            format!("{BOS}{SYSTEM}Reasoning Effort: 60 (range 1-100, the higher the value, the more thorough the reasoning)\n\n{USER}hi{ASSISTANT}{THINK_START}")
        );
        let chat = encode_messages(&[user("hi")], false, true, Effort::DEFAULT).unwrap();
        assert_eq!(chat, format!("{BOS}{USER}hi{ASSISTANT}{THINK_END}"));
    }

    #[test]
    fn mid_conversation_system_messages_act_as_user_turns() {
        let messages = [
            json!({"role": "system", "content": "s"}),
            user("hi"),
            json!({"role": "assistant", "content": "a", "reasoning_content": "r1"}),
            json!({"role": "system", "content": "mid"}),
            json!({"role": "assistant", "content": "b", "reasoning_content": "r2"}),
            user("u2"),
        ];
        let prompt = encode_messages(&messages, true, true, Effort::DEFAULT).unwrap();
        assert!(prompt.ends_with(&format!(
            "{USER}hi{ASSISTANT}{THINK_END}a{EOS}{SYSTEM}mid{ASSISTANT}{THINK_END}b{EOS}{USER}u2{ASSISTANT}{THINK_START}"
        )), "{prompt}");
    }

    #[test]
    fn arguments_round_trip_like_python_json() {
        let arguments = json!("{\"city\": \"Paris\", \"days\": 3, \"x\": 1e16, \"y\": 1e-5, \"z\": -0, \"b\": 123456789012345678901234567890}");
        assert_eq!(
            encode_arguments(&arguments),
            [
                "<｜DSML｜ parameter name=\"city\" string=\"true\">Paris</｜DSML｜ parameter>",
                "<｜DSML｜ parameter name=\"days\" string=\"false\">3</｜DSML｜ parameter>",
                "<｜DSML｜ parameter name=\"x\" string=\"false\">1e+16</｜DSML｜ parameter>",
                "<｜DSML｜ parameter name=\"y\" string=\"false\">1e-05</｜DSML｜ parameter>",
                "<｜DSML｜ parameter name=\"z\" string=\"false\">0</｜DSML｜ parameter>",
                "<｜DSML｜ parameter name=\"b\" string=\"false\">123456789012345678901234567890</｜DSML｜ parameter>",
            ]
            .join("\n")
        );
        // Double-encoded JSON is decoded twice; anything else is wrapped.
        assert_eq!(
            encode_arguments(&json!("\"{\\\"a\\\": [1, 2.5]}\"")),
            "<｜DSML｜ parameter name=\"a\" string=\"false\">[1, 2.5]</｜DSML｜ parameter>"
        );
        assert_eq!(
            encode_arguments(&json!("not json")),
            "<｜DSML｜ parameter name=\"arguments\" string=\"true\">not json</｜DSML｜ parameter>"
        );
        assert_eq!(
            encode_arguments(&json!("[1, 2]")),
            "<｜DSML｜ parameter name=\"arguments\" string=\"true\">[1, 2]</｜DSML｜ parameter>"
        );
    }

    #[test]
    fn segments_splice_bodies_and_mark_shared_prefix_boundaries() {
        let messages = [
            json!({"role": "system", "content": "sys", "tools": [{"type": "function", "function": {
                "name": "Edit", "parameters": {"type": "object", "properties": {
                    "replace_all": {"type": "boolean", "default": false}}}}}]}),
            user("go"),
            json!({"role": "assistant", "content": "", "reasoning_content": "r", "tool_calls": [
                {"id": "t1", "type": "function", "function": {"name": "Edit", "arguments": "{\"replace_all\": false, \"b\": 1}"}}]}),
            json!({"role": "tool", "tool_call_id": "t1", "content": "ok"}),
        ];
        let segments = render_segments(&messages, true, true, Effort::LOW).unwrap();
        let boundaries = segments.iter().filter(|s| **s == Segment::Boundary).count();
        assert_eq!(boundaries, 2);
        let body = segments
            .iter()
            .find_map(|segment| match segment {
                Segment::AssistantBody { text, canonical, .. } => Some((text.clone(), canonical.clone())),
                _ => None,
            })
            .unwrap();
        assert!(body.0.starts_with("r</think>\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"Edit\">"));
        assert!(body.0.contains("name=\"replace_all\" string=\"false\">false<"));
        assert!(!body.1.contains("replace_all"), "the schema default is dropped from the key");
        let text = crate::prompt::join_segments(&segments);
        assert!(text.ends_with(&format!("{USER}<tool_result>ok</tool_result>{ASSISTANT}{THINK_START}")));
    }

    #[test]
    fn namespaces_and_tool_errors_follow_encoding_py() {
        let tools = json!([{"type": "function", "namespace": {"name": "ns", "description": "Group."},
            "function": {"name": "f", "description": "Does f.", "parameters": {}}}]);
        let functions = tools_from_openai_format(&tools).unwrap();
        assert_eq!(
            pyjson::dumps_json(&functions[0]),
            r#"{"name": "ns::f", "description": "Group.\nDoes f.", "parameters": {}}"#
        );
        let call = json!({"function": {"name": "ns::f", "arguments": "{}"}});
        assert_eq!(call_name(&call).unwrap(), "ns::f");
        let bad = json!({"function": {"name": "a::b::c", "arguments": "{}"}});
        assert!(call_name(&bad).is_err());
        assert!(encode_messages(&[json!({"role": "developer", "content": "x"})], false, true, Effort::DEFAULT).is_err());
        assert!(encode_messages(&[user("see <｜deepseek_image｜>")], false, true, Effort::DEFAULT).is_err());
    }
}
