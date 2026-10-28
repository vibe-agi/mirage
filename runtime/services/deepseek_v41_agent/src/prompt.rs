//! Model-independent pieces of prompt rendering shared by the DeepSeek
//! encoders ([`crate::dsv4`], [`crate::dsv41`]): rendered segments, the image
//! policy, and the canonical tool-call form used as the structural splice key.

use std::collections::HashMap;

use deepseek_recipe_core::tools::ToolDefinition;
use serde_json::Value;

/// How image inputs reach a checkpoint served without its vision encoder.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ImagePolicy {
    /// Replace each image with `[Unsupported image]`, the official spelling
    /// for non-text tool-result blocks.
    #[default]
    Placeholder,
    Reject,
}

/// Rendered prompt pieces. Assistant bodies are kept separate so the service
/// can splice in the tokens the model generated for them.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Segment {
    Text(String),
    /// A rendered assistant body and its canonical form: the same body with
    /// every tool call's arguments canonicalized ([`canonical_arguments`]),
    /// the key under which generated turns are spliced in `structural` mode.
    AssistantBody {
        text: String,
        canonical: String,
        /// A thinking-mode body rendered without its reasoning (official
        /// `drop_thinking` of an earlier round): never the rendering of a
        /// recorded turn, so not counted as a splice miss.
        reasoning_dropped: bool,
    },
    /// A message boundary other conversations are likely to share (the end
    /// of the leading system/tools block and of the first user message). It
    /// renders as nothing; the text after it starts with a special token, so
    /// the tokens before it are independent of what follows.
    Boundary,
}

impl Segment {
    pub fn text(&self) -> &str {
        match self {
            Segment::Text(text) | Segment::AssistantBody { text, .. } => text,
            Segment::Boundary => "",
        }
    }
}

pub fn join_segments(segments: &[Segment]) -> String {
    segments.iter().map(Segment::text).collect()
}

/// Per tool: the JSON-schema `default` of each top-level parameter that has one.
pub type ToolDefaults = HashMap<String, serde_json::Map<String, Value>>;

/// Defaults from tool function objects (`{"name", "parameters", ...}`).
pub fn tool_defaults(schemas: &[Value]) -> ToolDefaults {
    let mut result = ToolDefaults::new();
    for schema in schemas {
        let (Some(name), Some(properties)) = (
            schema["name"].as_str(),
            schema["parameters"]["properties"].as_object(),
        ) else {
            continue;
        };
        let defaults: serde_json::Map<String, Value> = properties
            .iter()
            .filter_map(|(key, property)| property.get("default").map(|value| (key.clone(), value.clone())))
            .collect();
        if !defaults.is_empty() {
            result.insert(name.to_string(), defaults);
        }
    }
    result
}

pub fn tool_defaults_of(tools: &[ToolDefinition]) -> ToolDefaults {
    tool_defaults(
        &tools
            .iter()
            .map(|tool| serde_json::json!({"name": tool.name, "parameters": tool.parameters}))
            .collect::<Vec<_>>(),
    )
}

fn sorted_value(value: Value) -> Value {
    match value {
        Value::Object(map) => {
            let mut entries: Vec<(String, Value)> = map.into_iter().collect();
            entries.sort_by(|left, right| left.0.cmp(&right.0));
            Value::Object(
                entries
                    .into_iter()
                    .map(|(key, value)| (key, sorted_value(value)))
                    .collect(),
            )
        }
        Value::Array(items) => Value::Array(items.into_iter().map(sorted_value).collect()),
        other => other,
    }
}

/// The canonical form of one tool call's arguments: object keys sorted at
/// every level, compact JSON, and top-level arguments equal to the tool
/// schema's `default` dropped. Clients echo calls in forms the model never
/// wrote (Claude Code adds `"replace_all": false` to every Edit call); the
/// canonical form is the same for both. Non-object arguments stay as they are.
pub fn canonical_arguments(name: &str, arguments: &str, defaults: &ToolDefaults) -> String {
    let Ok(Value::Object(map)) = serde_json::from_str::<Value>(arguments) else {
        return arguments.to_string();
    };
    let dropped = defaults.get(name);
    let kept: serde_json::Map<String, Value> = map
        .into_iter()
        .filter(|(key, value)| dropped.and_then(|defaults| defaults.get(key)) != Some(value))
        .collect();
    sorted_value(Value::Object(kept)).to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canonical_arguments_sort_keys_and_drop_schema_defaults() {
        let defaults = tool_defaults(&[serde_json::json!({
            "name": "Edit",
            "parameters": {"properties": {"replace_all": {"type": "boolean", "default": false}}}
        })]);
        assert_eq!(
            canonical_arguments("Edit", r#"{"replace_all": false, "b": {"y": 1, "x": [ {"d":2,"c":1} ]}, "a": null}"#, &defaults),
            r#"{"a":null,"b":{"x":[{"c":1,"d":2}],"y":1}}"#
        );
        assert_eq!(
            canonical_arguments("Edit", r#"{"replace_all": true}"#, &defaults),
            r#"{"replace_all":true}"#
        );
        assert_eq!(canonical_arguments("f", "not json", &defaults), "not json");
    }
}
