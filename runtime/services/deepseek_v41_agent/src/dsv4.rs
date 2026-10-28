//! DeepSeek-V4 prompt rendering for DeepSeek-V4-Flash-0731.
//!
//! This is a line-by-line port of the official `encoding/encoding_dsv4.py`
//! shipped with the checkpoint (see `PROVENANCE.md`). The upstream
//! `deepseek-recipe-encoding` V4 renderer differs from that file in two ways
//! that matter for this checkpoint: it never drops earlier reasoning when no
//! tools are declared (`drop_thinking`), and it renders the `high` effort
//! prefix when a thinking request names no effort, while the official default
//! is `low` (no prefix). Protocol conversion, output parsing and tool-call
//! parsing still come from `deepseek-recipe`.
//!
//! Deviations from the Python file, all outside the official test cases:
//! - Tool schemas render as `{"name", "description", "parameters"}` in that
//!   order with a missing description rendered as `""` (the upstream Rust
//!   renderer does the same); Python renders the caller's function dict.
//! - Leading system messages are merged with `"\n\n"`; a system message after
//!   the first non-system message becomes user text (upstream Rust behavior).
//! - A trailing non-user message still receives the assistant generation
//!   prefix, and a trailing assistant message (prefill) is rejected.
//! - Images are replaced by `[Unsupported image]`, the Python spelling used for
//!   non-text tool-result blocks; this checkpoint has no vision input.

use deepseek_recipe_core::conversation::{Conversation, ReasoningEffort, ResponseFormat};
use deepseek_recipe_core::messages::{InputMessage, ToolCall};
use deepseek_recipe_core::multimodal::IMAGE_SPECIAL_TOKEN;
use deepseek_recipe_core::tools::{ToolChoice, ToolDefinition};
use deepseek_recipe_core::util::json_formatter::stringify_python_style;
use serde_json::Value;

pub use crate::prompt::{ImagePolicy, Segment, ToolDefaults, join_segments};
use crate::prompt::{canonical_arguments, tool_defaults};

pub const BOS: &str = "<｜begin▁of▁sentence｜>";
pub const EOS: &str = "<｜end▁of▁sentence｜>";
pub const THINK_START: &str = "<think>";
pub const THINK_END: &str = "</think>";
pub const DSML: &str = "｜DSML｜";
pub const USER: &str = "<｜User｜>";
pub const ASSISTANT: &str = "<｜Assistant｜>";
pub const LATEST_REMINDER: &str = "<｜latest_reminder｜>";
pub const UNSUPPORTED_IMAGE: &str = "[Unsupported image]";

const EFFORT_HIGH: &str = "Reasoning Effort: Absolute maximum with no shortcuts permitted.\n\
You MUST be very thorough in your thinking and comprehensively decompose the problem to resolve the root cause, rigorously stress-testing your logic against all potential paths, edge cases, and adversarial scenarios.\n\
Explicitly write out your entire deliberation process, documenting every intermediate step, considered alternative, and rejected hypothesis to ensure absolutely no assumption is left unchecked.\n\n";
const EFFORT_MAX: &str = "Reasoning Effort: Beyond maximum — exhaustive, relentless, and uncompromising.\n\
You MUST reason with the utmost depth and rigor, leaving absolutely nothing to chance: exhaustively decompose the problem into its most fundamental components, trace every causal chain to its root, and resolve the underlying cause rather than any surface symptom.\n\
Do not stop reasoning until you have independently verified the solution from multiple angles and are certain that no assumption remains unchecked and no error remains undiscovered.\n\n";

/// The three official reasoning-effort levels. `Low` adds no prompt prefix.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub enum Effort {
    #[default]
    Low,
    High,
    Max,
}

impl Effort {
    pub fn parse(value: &str) -> Option<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "none" | "minimal" | "low" | "medium" => Some(Self::Low),
            "high" | "xhigh" => Some(Self::High),
            "max" | "ultra" => Some(Self::Max),
            _ => None,
        }
    }

    pub fn from_recipe(effort: ReasoningEffort) -> Self {
        match effort {
            ReasoningEffort::Low => Self::Low,
            ReasoningEffort::High | ReasoningEffort::Xhigh => Self::High,
            ReasoningEffort::Max => Self::Max,
        }
    }

    fn prefix(self) -> &'static str {
        match self {
            Self::Low => "",
            Self::High => EFFORT_HIGH,
            Self::Max => EFFORT_MAX,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct RenderOptions {
    /// Official `drop_thinking` (default true). Automatically disabled when
    /// tools are declared, exactly as in `encode_messages`.
    pub drop_thinking: bool,
    pub effort: Effort,
    pub images: ImagePolicy,
}

impl Default for RenderOptions {
    fn default() -> Self {
        Self {
            drop_thinking: true,
            effort: Effort::Low,
            images: ImagePolicy::Placeholder,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RenderError {
    AssistantPrefill,
    ImagesUnsupported,
    EmptyConversation,
    EmptyDeveloper,
}

impl std::fmt::Display for RenderError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::AssistantPrefill => {
                "a trailing assistant message (assistant prefill) is not supported by this server"
            }
            Self::ImagesUnsupported => "this DeepSeek-V4-Flash-0731 server does not accept images",
            Self::EmptyConversation => "at least one message is required",
            Self::EmptyDeveloper => "developer messages must not be empty",
        })
    }
}

impl std::error::Error for RenderError {}

/// One block of a merged official `user` message (`content_blocks`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Block {
    Text(String),
    ToolResult { call_id: String, content: String },
}

/// Official message model after `merge_tool_messages`.
#[derive(Debug, Clone, PartialEq)]
pub enum Message {
    System {
        content: String,
        tools: Vec<Value>,
        response_format: Option<Value>,
    },
    Developer {
        content: String,
        tools: Vec<Value>,
        response_format: Option<Value>,
    },
    User {
        blocks: Vec<Block>,
    },
    Assistant {
        content: String,
        reasoning: Option<String>,
        tool_calls: Vec<ToolCall>,
    },
    LatestReminder {
        content: String,
    },
}

impl Message {
    fn is_user_like(&self) -> bool {
        matches!(self, Self::User { .. } | Self::Developer { .. })
    }

    fn tools(&self) -> &[Value] {
        match self {
            Self::System { tools, .. } | Self::Developer { tools, .. } => tools,
            _ => &[],
        }
    }
}

/// Official tool schema object for one tool definition.
pub fn tool_schema(tool: &ToolDefinition) -> Value {
    serde_json::json!({
        "name": tool.name,
        "description": tool.description.as_deref().unwrap_or_default(),
        "parameters": tool.parameters,
    })
}

fn render_tools(tools: &[Value]) -> String {
    let schemas = tools
        .iter()
        .map(stringify_python_style)
        .collect::<Vec<_>>()
        .join("\n");
    format!(
        "## Tools\n\nYou have access to a set of tools to help answer the user's question. You can invoke tools by writing a \"<{DSML}tool_calls>\" block like the following:\n\n\
<{DSML}tool_calls>\n<{DSML}invoke name=\"$TOOL_NAME\">\n<{DSML}parameter name=\"$PARAMETER_NAME\" string=\"true|false\">$PARAMETER_VALUE</{DSML}parameter>\n...\n</{DSML}invoke>\n<{DSML}invoke name=\"$TOOL_NAME2\">\n...\n</{DSML}invoke>\n</{DSML}tool_calls>\n\n\
String parameters should be specified as is and set `string=\"true\"`. For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string=\"false\"`.\n\n\
If thinking_mode is enabled (triggered by {THINK_START}), you MUST output your complete reasoning inside {THINK_START}...{THINK_END} BEFORE any tool calls or final response.\n\n\
Otherwise, output directly after {THINK_END} with tool calls or final response.\n\n\
### Available Tool Schemas\n\n{schemas}\n\n\
You MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.\n"
    )
}

fn render_response_format(format: &Value) -> String {
    format!(
        "## Response Format:\n\nYou MUST strictly adhere to the following schema to reply:\n{}",
        stringify_python_style(format)
    )
}

/// `encode_arguments_to_dsml`: JSON-object arguments become DSML parameters;
/// anything else is wrapped as `{"arguments": raw}`.
pub fn encode_arguments(arguments: &str) -> String {
    let map = match serde_json::from_str::<Value>(arguments) {
        Ok(Value::Object(map)) => map,
        _ => {
            let mut map = serde_json::Map::new();
            map.insert("arguments".into(), Value::String(arguments.to_string()));
            map
        }
    };
    map.iter()
        .map(|(key, value)| match value.as_str() {
            Some(text) => {
                format!("<{DSML}parameter name=\"{key}\" string=\"true\">{text}</{DSML}parameter>")
            }
            None => format!(
                "<{DSML}parameter name=\"{key}\" string=\"false\">{}</{DSML}parameter>",
                stringify_python_style(value)
            ),
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// The DSML block for an assistant turn's tool calls (without the leading
/// `"\n\n"` separator).
pub fn render_tool_calls(tool_calls: &[ToolCall]) -> String {
    let invokes = tool_calls
        .iter()
        .map(|call| {
            format!(
                "<{DSML}invoke name=\"{}\">\n{}\n</{DSML}invoke>",
                call.name,
                encode_arguments(&call.arguments)
            )
        })
        .collect::<Vec<_>>()
        .join("\n");
    format!("<{DSML}tool_calls>\n{invokes}\n</{DSML}tool_calls>")
}

/// The rendered body of an assistant message: `{reasoning}</think>` when the
/// thinking part is rendered, then content, the DSML tool-call block and EOS.
/// This is exactly the span the model generates after the generation prefix.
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
        body.push_str("\n\n");
        body.push_str(&render_tool_calls(tool_calls));
    }
    body.push_str(EOS);
    body
}

/// [`assistant_body`] of the canonical tool calls (see
/// [`crate::prompt::canonical_arguments`]).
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

fn last_user_index(messages: &[Message]) -> Option<usize> {
    messages.iter().rposition(Message::is_user_like)
}

/// `_drop_thinking_messages`.
fn drop_thinking_messages(messages: Vec<Message>) -> Vec<Message> {
    let last_user = last_user_index(&messages);
    let mut result = Vec::with_capacity(messages.len());
    for (index, message) in messages.into_iter().enumerate() {
        let at_or_after_last_user = last_user.is_some_and(|last| index >= last);
        match message {
            Message::Assistant {
                content,
                tool_calls,
                ..
            } if !at_or_after_last_user => result.push(Message::Assistant {
                content,
                reasoning: None,
                tool_calls,
            }),
            Message::Developer { .. } if !at_or_after_last_user => {}
            other => result.push(other),
        }
    }
    result
}

/// Whether the assistant message at `index` renders its reasoning.
fn includes_thinking(index: usize, last_user: Option<usize>, thinking: bool, drop_thinking: bool) -> bool {
    thinking && (!drop_thinking || last_user.is_none_or(|last| index > last))
}

/// `render_message` for one index of an already merged message list.
fn render_message(
    index: usize,
    messages: &[Message],
    thinking: bool,
    drop_thinking: bool,
    effort: Effort,
) -> Result<String, RenderError> {
    let mut prompt = String::new();
    let last_user = last_user_index(messages);
    if index == 0 && thinking {
        prompt.push_str(effort.prefix());
    }
    let with_extras = |prompt: &mut String, tools: &[Value], format: &Option<Value>| {
        if !tools.is_empty() {
            prompt.push_str("\n\n");
            prompt.push_str(&render_tools(tools));
        }
        if let Some(format) = format {
            prompt.push_str("\n\n");
            prompt.push_str(&render_response_format(format));
        }
    };
    match &messages[index] {
        Message::System {
            content,
            tools,
            response_format,
        } => {
            prompt.push_str(content);
            with_extras(&mut prompt, tools, response_format);
        }
        Message::Developer {
            content,
            tools,
            response_format,
        } => {
            if content.is_empty() {
                return Err(RenderError::EmptyDeveloper);
            }
            prompt.push_str(USER);
            prompt.push_str(content);
            with_extras(&mut prompt, tools, response_format);
        }
        Message::User { blocks } => {
            prompt.push_str(USER);
            let parts = blocks
                .iter()
                .map(|block| match block {
                    Block::Text(text) => text.clone(),
                    Block::ToolResult { content, .. } => {
                        format!("<tool_result>{content}</tool_result>")
                    }
                })
                .collect::<Vec<_>>();
            prompt.push_str(&parts.join("\n\n"));
        }
        Message::LatestReminder { content } => {
            prompt.push_str(LATEST_REMINDER);
            prompt.push_str(content);
        }
        Message::Assistant {
            content,
            reasoning,
            tool_calls,
        } => {
            let include_thinking = includes_thinking(index, last_user, thinking, drop_thinking);
            prompt.push_str(&assistant_body(
                content,
                reasoning.as_deref(),
                tool_calls,
                include_thinking,
            ));
        }
    }
    if index + 1 < messages.len()
        && !matches!(
            messages[index + 1],
            Message::Assistant { .. } | Message::LatestReminder { .. }
        )
    {
        return Ok(prompt);
    }
    if messages[index].is_user_like() {
        prompt.push_str(ASSISTANT);
        let open = if !drop_thinking && thinking {
            true
        } else {
            drop_thinking && thinking && last_user.is_some_and(|last| index >= last)
        };
        prompt.push_str(if open { THINK_START } else { THINK_END });
    }
    Ok(prompt)
}

/// `encode_messages(messages, thinking_mode, drop_thinking=...)` for an
/// already merged and sorted message list, with the default BOS token.
pub fn render_segments(
    messages: Vec<Message>,
    thinking: bool,
    drop_thinking: bool,
    effort: Effort,
) -> Result<Vec<Segment>, RenderError> {
    let effective_drop = drop_thinking && !messages.iter().any(|m| !m.tools().is_empty());
    let messages = if thinking && effective_drop {
        drop_thinking_messages(messages)
    } else {
        messages
    };
    let defaults = tool_defaults(
        &messages
            .iter()
            .flat_map(|message| message.tools().iter().cloned())
            .collect::<Vec<_>>(),
    );
    let last_user = last_user_index(&messages);
    let first_user = messages.iter().position(Message::is_user_like);
    let mut segments = vec![Segment::Text(BOS.to_string())];
    for index in 0..messages.len() {
        let rendered = render_message(index, &messages, thinking, effective_drop, effort)?;
        if let Message::Assistant {
            content,
            reasoning,
            tool_calls,
        } = &messages[index]
        {
            let prefix = if index == 0 && thinking {
                effort.prefix()
            } else {
                ""
            };
            if !prefix.is_empty() {
                segments.push(Segment::Text(prefix.to_string()));
            }
            let include_thinking = includes_thinking(index, last_user, thinking, effective_drop);
            segments.push(Segment::AssistantBody {
                text: rendered[prefix.len()..].to_string(),
                canonical: canonical_assistant_body(
                    content,
                    reasoning.as_deref(),
                    tool_calls,
                    include_thinking,
                    &defaults,
                ),
                reasoning_dropped: thinking && !include_thinking,
            });
        } else if Some(index) == first_user {
            // The first user message ends before a generation prefix it may carry.
            let split = [THINK_START, THINK_END]
                .iter()
                .map(|think| format!("{ASSISTANT}{think}"))
                .find(|suffix| rendered.ends_with(suffix.as_str()))
                .map_or(rendered.len(), |suffix| rendered.len() - suffix.len());
            segments.push(Segment::Text(rendered[..split].to_string()));
            segments.push(Segment::Boundary);
            if split < rendered.len() {
                segments.push(Segment::Text(rendered[split..].to_string()));
            }
        } else {
            segments.push(Segment::Text(rendered));
            if index == 0 && matches!(messages[0], Message::System { .. }) {
                segments.push(Segment::Boundary);
            }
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
            if ![USER, ASSISTANT, LATEST_REMINDER].iter().any(|token| next.starts_with(token)) {
                continue;
            }
        }
        checked.push(segments[index].clone());
    }
    Ok(checked)
}

pub fn render_messages(
    messages: Vec<Message>,
    thinking: bool,
    drop_thinking: bool,
    effort: Effort,
) -> Result<String, RenderError> {
    Ok(join_segments(&render_segments(
        messages,
        thinking,
        drop_thinking,
        effort,
    )?))
}

fn push_user_block(messages: &mut Vec<Message>, block: Block) {
    if let Some(Message::User { blocks }) = messages.last_mut() {
        blocks.push(block);
    } else {
        messages.push(Message::User {
            blocks: vec![block],
        });
    }
}

/// `sort_tool_results_by_call_order`.
pub fn sort_tool_results(messages: &mut [Message]) {
    let mut order: Vec<String> = Vec::new();
    for message in messages.iter_mut() {
        match message {
            Message::Assistant { tool_calls, .. } if !tool_calls.is_empty() => {
                order = tool_calls.iter().map(|call| call.id.clone()).collect();
            }
            Message::User { blocks } => {
                let positions = blocks
                    .iter()
                    .enumerate()
                    .filter(|(_, block)| matches!(block, Block::ToolResult { .. }))
                    .map(|(index, _)| index)
                    .collect::<Vec<_>>();
                if positions.len() > 1 && !order.is_empty() {
                    let rank = |block: &Block| match block {
                        Block::ToolResult { call_id, .. } => order
                            .iter()
                            .position(|id| !id.is_empty() && id == call_id)
                            .unwrap_or(0),
                        Block::Text(_) => 0,
                    };
                    let mut sorted = positions
                        .iter()
                        .map(|&index| blocks[index].clone())
                        .collect::<Vec<_>>();
                    sorted.sort_by_key(rank);
                    for (index, block) in positions.into_iter().zip(sorted) {
                        blocks[index] = block;
                    }
                }
            }
            _ => {}
        }
    }
}

fn apply_images(
    content: &str,
    image_count: usize,
    policy: ImagePolicy,
) -> Result<String, RenderError> {
    if image_count == 0 {
        return Ok(content.to_string());
    }
    match policy {
        ImagePolicy::Reject => Err(RenderError::ImagesUnsupported),
        ImagePolicy::Placeholder => Ok(content.replace(IMAGE_SPECIAL_TOKEN, UNSUPPORTED_IMAGE)),
    }
}

/// Convert a protocol-independent conversation into the official merged
/// message list (`merge_tool_messages` + `sort_tool_results_by_call_order`),
/// attaching tools and the response format to the leading system message.
pub fn messages_from_conversation(
    conversation: &Conversation,
    images: ImagePolicy,
) -> Result<Vec<Message>, RenderError> {
    let mut messages: Vec<Message> = Vec::new();
    let mut seen_non_system = false;
    for message in &conversation.messages {
        match message {
            InputMessage::System { content } => {
                if !seen_non_system {
                    if let Some(Message::System { content: head, .. }) = messages.last_mut() {
                        if !head.is_empty() && !content.is_empty() {
                            head.push_str("\n\n");
                        }
                        head.push_str(content);
                    } else {
                        messages.push(Message::System {
                            content: content.clone(),
                            tools: Vec::new(),
                            response_format: None,
                        });
                    }
                } else if !content.is_empty() {
                    push_user_block(&mut messages, Block::Text(content.clone()));
                }
            }
            InputMessage::User {
                content,
                image_sources,
            } => {
                seen_non_system = true;
                let text = apply_images(content, image_sources.len(), images)?;
                push_user_block(&mut messages, Block::Text(text));
            }
            InputMessage::Tool {
                content,
                image_sources,
                tool_call_id,
            } => {
                seen_non_system = true;
                let text = apply_images(content, image_sources.len(), images)?;
                push_user_block(
                    &mut messages,
                    Block::ToolResult {
                        call_id: tool_call_id.clone(),
                        content: text,
                    },
                );
            }
            InputMessage::Assistant {
                content,
                reasoning_content,
                tool_calls,
            } => {
                seen_non_system = true;
                messages.push(Message::Assistant {
                    content: content.clone(),
                    reasoning: reasoning_content.clone(),
                    tool_calls: tool_calls.clone().unwrap_or_default(),
                });
            }
            InputMessage::LatestReminder { content } => {
                seen_non_system = true;
                messages.push(Message::LatestReminder {
                    content: content.clone(),
                });
            }
        }
    }
    sort_tool_results(&mut messages);
    let tools_active =
        conversation.tool_choice != ToolChoice::None && !conversation.tools.is_empty();
    let response_format = match conversation.response_format {
        ResponseFormat::Text => None,
        ResponseFormat::JsonObject => Some(serde_json::json!({"type": "json_object"})),
    };
    if tools_active || response_format.is_some() {
        if !matches!(messages.first(), Some(Message::System { .. })) {
            messages.insert(
                0,
                Message::System {
                    content: String::new(),
                    tools: Vec::new(),
                    response_format: None,
                },
            );
        }
        if let Some(Message::System {
            tools,
            response_format: format,
            ..
        }) = messages.first_mut()
        {
            if tools_active {
                *tools = conversation.tools.iter().map(tool_schema).collect();
            }
            *format = response_format;
        }
    }
    Ok(messages)
}

/// Render the generation prompt for the next assistant turn as segments.
pub fn render_prompt_segments(
    conversation: &Conversation,
    options: &RenderOptions,
) -> Result<Vec<Segment>, RenderError> {
    let messages = messages_from_conversation(conversation, options.images)?;
    match messages.last() {
        None => return Err(RenderError::EmptyConversation),
        Some(Message::Assistant { .. }) => return Err(RenderError::AssistantPrefill),
        _ => {}
    }
    let last_is_user = messages.last().is_some_and(Message::is_user_like);
    let has_tools = messages.iter().any(|m| !m.tools().is_empty());
    let mut segments = render_segments(
        messages,
        conversation.thinking_mode,
        options.drop_thinking,
        options.effort,
    )?;
    let mut tail = String::new();
    if !last_is_user {
        tail.push_str(ASSISTANT);
        tail.push_str(if conversation.thinking_mode {
            THINK_START
        } else {
            THINK_END
        });
    }
    if conversation.tool_choice == ToolChoice::Required && has_tools {
        tail.push_str(&format!("\n\n<{DSML}tool_calls>\n"));
    }
    if !tail.is_empty() {
        segments.push(Segment::Text(tail));
    }
    Ok(segments)
}

/// Render the generation prompt for the next assistant turn.
pub fn render_prompt(
    conversation: &Conversation,
    options: &RenderOptions,
) -> Result<String, RenderError> {
    Ok(join_segments(&render_prompt_segments(conversation, options)?))
}

#[cfg(test)]
mod tests {
    use super::*;
    use deepseek_recipe_core::conversation::Conversation;
    use serde_json::json;

    const FIXTURES: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/dsv4");

    fn fixture(name: &str) -> String {
        std::fs::read_to_string(format!("{FIXTURES}/{name}")).unwrap()
    }

    /// Official OpenAI-format fixture messages -> protocol-independent input.
    fn input_messages(messages: &[Value]) -> Vec<InputMessage> {
        messages
            .iter()
            .map(|m| match m["role"].as_str().unwrap() {
                "system" => InputMessage::System {
                    content: m["content"].as_str().unwrap().into(),
                },
                "user" => InputMessage::User {
                    content: m["content"].as_str().unwrap().into(),
                    image_sources: Vec::new(),
                },
                "tool" => InputMessage::Tool {
                    content: m["content"].as_str().unwrap().into(),
                    image_sources: Vec::new(),
                    tool_call_id: m["tool_call_id"].as_str().unwrap_or_default().into(),
                },
                "assistant" => InputMessage::Assistant {
                    content: m["content"].as_str().unwrap_or_default().into(),
                    reasoning_content: m["reasoning_content"].as_str().map(Into::into),
                    tool_calls: m["tool_calls"].as_array().filter(|a| !a.is_empty()).map(|calls| {
                        calls
                            .iter()
                            .map(|c| ToolCall {
                                id: c["id"].as_str().unwrap_or_default().into(),
                                name: c["function"]["name"].as_str().unwrap().into(),
                                arguments: c["function"]["arguments"].as_str().unwrap().into(),
                            })
                            .collect()
                    }),
                },
                "latest_reminder" => InputMessage::LatestReminder {
                    content: m["content"].as_str().unwrap().into(),
                },
                role => panic!("unexpected role {role}"),
            })
            .collect()
    }

    fn tools_from(value: &Value) -> Vec<ToolDefinition> {
        value
            .as_array()
            .unwrap()
            .iter()
            .map(|t| ToolDefinition {
                name: t["function"]["name"].as_str().unwrap().into(),
                description: t["function"]["description"].as_str().map(Into::into),
                parameters: t["function"]["parameters"].clone(),
                strict: None,
            })
            .collect()
    }

    fn full_render(conversation: &Conversation) -> String {
        let messages = messages_from_conversation(conversation, ImagePolicy::Placeholder).unwrap();
        render_messages(messages, conversation.thinking_mode, true, Effort::Low).unwrap()
    }

    #[test]
    fn official_case_1_thinking_with_tools() {
        let input: Value = serde_json::from_str(&fixture("test_input_1.json")).unwrap();
        let conversation = Conversation {
            messages: input_messages(input["messages"].as_array().unwrap()),
            tools: tools_from(&input["tools"]),
            thinking_mode: true,
            ..Conversation::default()
        };
        assert_eq!(full_render(&conversation), fixture("test_output_1.txt"));
    }

    #[test]
    fn official_case_2_thinking_drops_earlier_reasoning_without_tools() {
        let input: Value = serde_json::from_str(&fixture("test_input_2.json")).unwrap();
        let conversation = Conversation {
            messages: input_messages(input.as_array().unwrap()),
            thinking_mode: true,
            ..Conversation::default()
        };
        let rendered = full_render(&conversation);
        assert_eq!(rendered, fixture("test_output_2.txt"));
        assert!(!rendered.contains("The user said hello"));
    }

    #[test]
    fn official_case_3_developer_tools_and_latest_reminder() {
        let input: Value = serde_json::from_str(&fixture("test_input_3.json")).unwrap();
        let items = input.as_array().unwrap();
        let tools = tools_from(&items[2]["tools"])
            .iter()
            .map(tool_schema)
            .collect::<Vec<_>>();
        // The official fixture passes the caller's function dicts verbatim;
        // they already use the name/description/parameters key order.
        let calls = input_messages(&items[3..4].to_vec());
        let InputMessage::Assistant {
            reasoning_content,
            tool_calls,
            ..
        } = &calls[0]
        else {
            panic!()
        };
        let messages = vec![
            Message::System {
                content: items[0]["content"].as_str().unwrap().into(),
                tools: Vec::new(),
                response_format: None,
            },
            Message::LatestReminder {
                content: items[1]["content"].as_str().unwrap().into(),
            },
            Message::Developer {
                content: items[2]["content"].as_str().unwrap().into(),
                tools,
                response_format: None,
            },
            Message::Assistant {
                content: String::new(),
                reasoning: reasoning_content.clone(),
                tool_calls: tool_calls.clone().unwrap(),
            },
            Message::User {
                blocks: vec![Block::ToolResult {
                    call_id: String::new(),
                    content: items[4]["content"].as_str().unwrap().into(),
                }],
            },
            Message::Assistant {
                content: items[5]["content"].as_str().unwrap().into(),
                reasoning: items[5]["reasoning_content"].as_str().map(Into::into),
                tool_calls: Vec::new(),
            },
        ];
        assert_eq!(
            render_messages(messages, true, true, Effort::Low).unwrap(),
            fixture("test_output_3.txt")
        );
    }

    #[test]
    fn generation_prompt_is_a_prefix_of_the_full_official_render() {
        let input: Value = serde_json::from_str(&fixture("test_input_1.json")).unwrap();
        let mut messages = input_messages(input["messages"].as_array().unwrap());
        messages.pop();
        let conversation = Conversation {
            messages,
            tools: tools_from(&input["tools"]),
            thinking_mode: true,
            ..Conversation::default()
        };
        let prompt = render_prompt(&conversation, &RenderOptions::default()).unwrap();
        let gold = fixture("test_output_1.txt");
        assert!(prompt.ends_with("</tool_result><｜Assistant｜><think>"));
        assert!(gold.starts_with(&prompt));
    }

    #[test]
    fn chat_mode_closes_thinking_and_rejects_prefill() {
        let conversation = Conversation {
            messages: vec![
                InputMessage::System {
                    content: "sys".into(),
                },
                InputMessage::User {
                    content: "hi".into(),
                    image_sources: Vec::new(),
                },
            ],
            thinking_mode: false,
            ..Conversation::default()
        };
        assert_eq!(
            render_prompt(&conversation, &RenderOptions::default()).unwrap(),
            format!("{BOS}sys{USER}hi{ASSISTANT}{THINK_END}")
        );
        let mut prefill = conversation.clone();
        prefill.messages.push(InputMessage::Assistant {
            content: "partial".into(),
            reasoning_content: None,
            tool_calls: None,
        });
        assert_eq!(
            render_prompt(&prefill, &RenderOptions::default()),
            Err(RenderError::AssistantPrefill)
        );
    }

    #[test]
    fn effort_prefix_precedes_system_only_in_thinking_mode() {
        let mut conversation = Conversation {
            messages: vec![InputMessage::User {
                content: "q".into(),
                image_sources: Vec::new(),
            }],
            thinking_mode: true,
            ..Conversation::default()
        };
        let options = RenderOptions {
            effort: Effort::Max,
            ..RenderOptions::default()
        };
        let prompt = render_prompt(&conversation, &options).unwrap();
        assert!(prompt.starts_with(&format!("{BOS}Reasoning Effort: Beyond maximum")));
        assert!(prompt.ends_with(&format!("{USER}q{ASSISTANT}{THINK_START}")));
        conversation.thinking_mode = false;
        assert_eq!(
            render_prompt(&conversation, &options).unwrap(),
            format!("{BOS}{USER}q{ASSISTANT}{THINK_END}")
        );
    }

    #[test]
    fn tools_create_system_message_and_parallel_results_follow_call_order() {
        let conversation = Conversation {
            messages: vec![
                InputMessage::User {
                    content: "go".into(),
                    image_sources: Vec::new(),
                },
                InputMessage::Assistant {
                    content: String::new(),
                    reasoning_content: Some("r".into()),
                    tool_calls: Some(vec![
                        ToolCall {
                            id: "a".into(),
                            name: "f".into(),
                            arguments: r#"{"x": 1, "s": "v"}"#.into(),
                        },
                        ToolCall {
                            id: "b".into(),
                            name: "g".into(),
                            arguments: "not json".into(),
                        },
                    ]),
                },
                InputMessage::Tool {
                    content: "B".into(),
                    image_sources: Vec::new(),
                    tool_call_id: "b".into(),
                },
                InputMessage::Tool {
                    content: "A".into(),
                    image_sources: Vec::new(),
                    tool_call_id: "a".into(),
                },
                InputMessage::User {
                    content: "note".into(),
                    image_sources: Vec::new(),
                },
            ],
            tools: vec![ToolDefinition {
                name: "f".into(),
                description: None,
                parameters: json!({"type": "object"}),
                strict: None,
            }],
            thinking_mode: true,
            ..Conversation::default()
        };
        let prompt = render_prompt(&conversation, &RenderOptions::default()).unwrap();
        assert!(prompt.starts_with(&format!("{BOS}\n\n## Tools\n\n")));
        assert!(prompt.contains(r#"{"name": "f", "description": "", "parameters": {"type": "object"}}"#));
        assert!(prompt.contains(&format!(
            "{ASSISTANT}{THINK_START}r{THINK_END}\n\n<{DSML}tool_calls>\n<{DSML}invoke name=\"f\">\n\
<{DSML}parameter name=\"x\" string=\"false\">1</{DSML}parameter>\n\
<{DSML}parameter name=\"s\" string=\"true\">v</{DSML}parameter>\n</{DSML}invoke>\n\
<{DSML}invoke name=\"g\">\n<{DSML}parameter name=\"arguments\" string=\"true\">not json</{DSML}parameter>\n</{DSML}invoke>\n</{DSML}tool_calls>{EOS}"
        )));
        assert!(prompt.ends_with(&format!(
            "{USER}<tool_result>A</tool_result>\n\n<tool_result>B</tool_result>\n\nnote{ASSISTANT}{THINK_START}"
        )));
    }

    #[test]
    fn images_become_placeholders_or_are_rejected() {
        let conversation = Conversation {
            messages: vec![InputMessage::User {
                content: format!("look {IMAGE_SPECIAL_TOKEN}"),
                image_sources: vec![deepseek_recipe_core::multimodal::ImageSource::Url {
                    url: "http://example.invalid/a.png".into(),
                    detail: Default::default(),
                }],
            }],
            thinking_mode: false,
            ..Conversation::default()
        };
        let prompt = render_prompt(&conversation, &RenderOptions::default()).unwrap();
        assert!(prompt.contains(&format!("look {UNSUPPORTED_IMAGE}")));
        let reject = RenderOptions {
            images: ImagePolicy::Reject,
            ..RenderOptions::default()
        };
        assert_eq!(
            render_prompt(&conversation, &reject),
            Err(RenderError::ImagesUnsupported)
        );
    }

    #[test]
    fn upstream_renderer_agrees_when_tools_are_declared_and_effort_is_explicit() {
        use deepseek_recipe_encoding::PromptEncoding;
        use deepseek_recipe_encoding::v4::dsv4::DeepseekV4Encoding;
        let input: Value = serde_json::from_str(&fixture("test_input_1.json")).unwrap();
        let mut messages = input_messages(input["messages"].as_array().unwrap());
        messages.pop();
        let conversation = Conversation {
            messages,
            tools: tools_from(&input["tools"]),
            thinking_mode: true,
            reasoning_effort: Some(ReasoningEffort::High),
            ..Conversation::default()
        };
        let options = RenderOptions {
            effort: Effort::High,
            ..RenderOptions::default()
        };
        assert_eq!(
            render_prompt(&conversation, &options).unwrap(),
            DeepseekV4Encoding::new()
                .render_conversation(&conversation)
                .prompt
        );
    }
}
