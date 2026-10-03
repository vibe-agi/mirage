//! Shared checks of the DeepSeek-V4.1 encoding fixtures (tests/fixtures/dsv41).
#![allow(dead_code)]

use std::sync::{Arc, Mutex};

use deepseek_recipe::anthropic::MessagesRequest;
use deepseek_recipe::request::{ConversionOptions, ProtocolRequest};
use deepseek_recipe::stream::{InferenceChunk, InferenceFinishReason, PromptUsage, StreamProcessor};
use mirage_model_server::dsv41::{self, Effort};
use mirage_model_server::prompt::Segment;
use mirage_model_server::splice::{RecordingGenerator, TurnCapture};
use serde_json::{Value, json};
use tokio_stream::StreamExt;

pub const FIXTURE: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/dsv41/cases.json");
pub const PINNED: &str = "502bdaec8a3fd88ebc24c4721a7038fbe42f2063c664638127056107920035c1";

pub fn load(path: &str) -> Value {
    serde_json::from_str(&std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{path}: {e}")))
        .unwrap_or_else(|e| panic!("{path}: {e}"))
}

pub fn effort_of(case: &Value) -> Effort {
    match &case["reasoning_effort"] {
        Value::Null => Effort::DEFAULT,
        Value::String(name) => Effort::parse(name).unwrap_or_else(|| panic!("effort {name}")),
        Value::Number(budget) => Effort::new(budget.as_u64().unwrap() as u32).expect("budget"),
        other => panic!("effort {other}"),
    }
}

/// Render every case; returns (exact matches, failure descriptions).
pub fn check_cases(data: &Value) -> (usize, Vec<String>) {
    assert_eq!(data["encoding"]["sha256"], PINNED, "fixtures must come from the pinned encoding.py");
    let mut passed = 0;
    let mut failures = Vec::new();
    for case in data["cases"].as_array().expect("cases") {
        let name = case["name"].as_str().unwrap_or("?");
        let messages = case["messages"].as_array().expect("messages");
        let thinking = case["thinking_mode"] == "thinking";
        let drop_thinking = case.get("drop_thinking").and_then(Value::as_bool).unwrap_or(true);
        let rendered = dsv41::encode_messages(messages, thinking, drop_thinking, effort_of(case));
        match (&rendered, case.get("expected").and_then(Value::as_str)) {
            (Ok(prompt), Some(expected)) if prompt == expected => {
                // The segmented form joins to the same bytes and keeps its
                // boundaries in front of special tokens.
                let segments = dsv41::render_segments(messages, thinking, drop_thinking, effort_of(case)).unwrap();
                for (index, segment) in segments.iter().enumerate() {
                    if *segment == Segment::Boundary {
                        let next = segments[index + 1..].iter().map(Segment::text).find(|t| !t.is_empty());
                        assert!(
                            next.is_some_and(|text| [dsv41::USER, dsv41::ASSISTANT, dsv41::SYSTEM, dsv41::LATEST_REMINDER]
                                .iter()
                                .any(|token| text.starts_with(token))),
                            "{name}: boundary before {next:?}"
                        );
                    }
                }
                passed += 1;
            }
            (Err(_), None) if case.get("expected_error").is_some() => passed += 1,
            (Ok(prompt), Some(expected)) => {
                let at = prompt
                    .bytes()
                    .zip(expected.bytes())
                    .position(|(a, b)| a != b)
                    .unwrap_or(prompt.len().min(expected.len()));
                let from = at.saturating_sub(60);
                failures.push(format!(
                    "{name}: first difference at byte {at} (lengths {} / {}):\n  rust:   {:?}\n  python: {:?}",
                    prompt.len(),
                    expected.len(),
                    String::from_utf8_lossy(&prompt.as_bytes()[from..(at + 60).min(prompt.len())]),
                    String::from_utf8_lossy(&expected.as_bytes()[from..(at + 60).min(expected.len())]),
                ));
            }
            (Ok(_), None) => failures.push(format!("{name}: rendered, but encoding.py raised {}", case["expected_error"])),
            (Err(error), _) => failures.push(format!("{name}: {error} (encoding.py rendered it)")),
        }
    }
    (passed, failures)
}

/// Parse a completion the way the service does: token by token through the
/// `deepseek-recipe` stream processor, captured by the splice recorder.
pub async fn stream_parse(text: &str, thinking: bool, tokenizer: Arc<tokenizers::Tokenizer>) -> TurnCapture {
    let body = text.strip_suffix(dsv41::EOS).expect("completion ends with EOS");
    let input: MessagesRequest = serde_json::from_value(json!({
        "model": "deepseek-v4.1-flash", "max_tokens": 64,
        "thinking": {"type": if thinking { "enabled" } else { "disabled" }},
        "tools": [{"name": "any", "input_schema": {"type": "object"}}],
        "messages": [{"role": "user", "content": "go"}]
    }))
    .unwrap();
    let request = input.convert(ConversionOptions::default()).unwrap();
    let generator = MessagesRequest::chunk_generator(&request, "msg_t".into(), "m".into());
    let capture = Arc::new(Mutex::new(TurnCapture::default()));
    let ids = tokenizer.encode(body, false).unwrap().get_ids().to_vec();
    let chunks = std::iter::once(InferenceChunk::Ready {
        system_fingerprint: None,
        prompt_usage: PromptUsage::default(),
    })
    .chain(ids.iter().map(|&token_id| InferenceChunk::Token { token_id }))
    .chain(std::iter::once(InferenceChunk::Finish {
        finish_reason: InferenceFinishReason::Stop,
    }));
    let processed = StreamProcessor::new(RecordingGenerator::new(generator, capture.clone()), request.parsing_options)
        .with_tokenizer(tokenizer)
        .process(tokio_stream::iter(chunks));
    let events: Vec<_> = processed.collect().await;
    assert!(events.iter().all(Result::is_ok));
    let capture = capture.lock().unwrap().clone();
    capture
}

/// Compare the service's parse of each fixture completion with the official
/// parser's result: reasoning, content, tool names (`namespace::name`) and
/// arguments (as JSON values).
pub async fn check_completions(data: &Value, tokenizer: Arc<tokenizers::Tokenizer>) -> usize {
    let mut checked = 0;
    for completion in data["completions"].as_array().expect("completions") {
        let name = completion["name"].as_str().unwrap();
        let expected = &completion["expected"];
        assert!(expected.is_object(), "{name}: the official parser failed");
        let thinking = completion["thinking_mode"] == "thinking";
        let turn = stream_parse(completion["text"].as_str().unwrap(), thinking, tokenizer.clone()).await;
        assert_eq!(turn.content, expected["content"].as_str().unwrap(), "{name}: content");
        assert_eq!(turn.reasoning, expected["reasoning_content"].as_str().unwrap(), "{name}: reasoning");
        let official = expected["tool_calls"].as_array().unwrap();
        assert_eq!(turn.tool_calls.len(), official.len(), "{name}: tool calls");
        for ((tool, arguments), call) in turn.tool_calls.iter().zip(official) {
            let bare = call["function"]["name"].as_str().unwrap();
            let full = match call.get("namespace").and_then(Value::as_str) {
                Some(namespace) => format!("{namespace}::{bare}"),
                None => bare.to_string(),
            };
            assert_eq!(tool, &full, "{name}: tool name");
            let ours: Value = serde_json::from_str(if arguments.is_empty() { "{}" } else { arguments })
                .unwrap_or_else(|e| panic!("{name}: stream arguments {arguments:?}: {e}"));
            let theirs: Value = serde_json::from_str(call["function"]["arguments"].as_str().unwrap()).unwrap();
            assert_eq!(ours, theirs, "{name}: arguments");
        }
        checked += 1;
    }
    checked
}
