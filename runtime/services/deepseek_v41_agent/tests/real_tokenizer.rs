//! Checks against the real checkpoint tokenizers. Run with
//! `MIRAGE_TEST_TOKENIZER=/path/to/v4-0731/tokenizer.json
//! MIRAGE_TEST_TOKENIZER_V41=/path/to/v4.1/tokenizer.json cargo test --test
//! real_tokenizer -- --ignored` (each part is skipped when its variable is
//! unset).

mod common;

use std::sync::Arc;

use deepseek_recipe::anthropic::{MessagesRequest, MessagesStreamEvent};
use deepseek_recipe::request::{ConversionOptions, ProtocolRequest};
use deepseek_recipe::stream::{InferenceChunk, InferenceFinishReason, PromptUsage, StreamProcessor};
use deepseek_recipe_core::conversation::Conversation;
use deepseek_recipe_core::messages::{InputMessage, ToolCall};
use deepseek_recipe_core::tools::ToolDefinition;
use mirage_model_server::dsv4::{self, Effort, RenderOptions, Segment};
use mirage_model_server::dsv41;
use mirage_model_server::model_card::{self, DEEPSEEK_V4_FLASH_0731, DEEPSEEK_V41_FLASH, SPLICE_ANCHORS};
use serde_json::json;
use tokenizers::Tokenizer;
use tokio_stream::StreamExt;

fn tokenizer() -> Option<Tokenizer> {
    let path = std::env::var("MIRAGE_TEST_TOKENIZER").ok()?;
    Some(model_card::load_tokenizer(&DEEPSEEK_V4_FLASH_0731, std::path::Path::new(&path), true).expect("pinned V4-0731 tokenizer"))
}

fn encode(tokenizer: &Tokenizer, text: &str) -> Vec<u32> {
    tokenizer.encode(text, false).unwrap().get_ids().to_vec()
}

fn agent_conversation() -> Conversation {
    let tools = vec![
        ToolDefinition {
            name: "Bash".into(),
            description: Some("Executes a bash command.\n\nUsage notes:\n  - quote paths".into()),
            parameters: json!({"type": "object", "properties": {"command": {"type": "string"}, "timeout": {"type": "number"}}, "required": ["command"], "additionalProperties": false, "$schema": "http://json-schema.org/draft-07/schema#"}),
            strict: None,
        },
        ToolDefinition {
            name: "Edit".into(),
            description: Some("Performs exact string replacements in files. 中文说明".into()),
            parameters: json!({"type": "object", "properties": {"file_path": {"type": "string"}, "old_string": {"type": "string"}, "new_string": {"type": "string"}}}),
            strict: None,
        },
    ];
    Conversation {
        messages: vec![
            InputMessage::System { content: "You are Claude Code.\n\nx".into() },
            InputMessage::User { content: "Fix the bug in src/main.rs — it panics on ünïcode input.".into(), image_sources: vec![] },
            InputMessage::Assistant {
                content: "I'll look at the file first.".into(),
                reasoning_content: Some("The user wants a fix.\nLet me read the file.".into()),
                tool_calls: Some(vec![ToolCall { id: "t1".into(), name: "Bash".into(), arguments: r#"{"command": "sed -n '1,40p' src/main.rs", "timeout": 30.5}"#.into() }]),
            },
            InputMessage::Tool { content: "fn main() {\n    let s = std::env::args().nth(1).unwrap();\n    println!(\"{}\", &s[..3]);\n}\n".into(), image_sources: vec![], tool_call_id: "t1".into() },
            InputMessage::User { content: "<system-reminder>\nThe user opened src/main.rs\n</system-reminder>".into(), image_sources: vec![] },
        ],
        tools,
        thinking_mode: true,
        ..Conversation::default()
    }
}

#[test]
#[ignore]
fn special_token_ids_match_the_checkpoint() {
    let Some(tokenizer) = tokenizer() else { return };
    for (text, id) in [
        (dsv4::BOS, 0),
        (dsv4::EOS, 1),
        (dsv4::USER, 128_803),
        (dsv4::ASSISTANT, 128_804),
        (dsv4::THINK_START, 128_821),
        (dsv4::THINK_END, 128_822),
        (dsv4::DSML, 128_825),
        (dsv4::LATEST_REMINDER, 128_828),
    ] {
        assert_eq!(tokenizer.token_to_id(text), Some(id), "{text}");
        assert_eq!(encode(&tokenizer, text), vec![id], "{text} must be one token");
    }
    assert_eq!(tokenizer.get_vocab_size(true), 129_280);
}

#[test]
#[ignore]
fn segment_tokenization_equals_whole_prompt_tokenization() {
    let Some(tokenizer) = tokenizer() else { return };
    for thinking in [true, false] {
        let mut conversation = agent_conversation();
        conversation.thinking_mode = thinking;
        let options = RenderOptions { effort: Effort::High, ..RenderOptions::default() };
        let segments = dsv4::render_prompt_segments(&conversation, &options).unwrap();
        let whole = encode(&tokenizer, &dsv4::join_segments(&segments));
        let mut pieces = Vec::new();
        let mut boundaries = Vec::new();
        for segment in &segments {
            if *segment == Segment::Boundary {
                boundaries.push(pieces.len());
            }
            pieces.extend(encode(&tokenizer, segment.text()));
        }
        assert_eq!(pieces, whole, "thinking={thinking}");
        // Shared-prefix boundaries: the system/tools block ends with the tool
        // rules, the first user message ends before the assistant prefix.
        assert_eq!(boundaries.len(), 2, "thinking={thinking}");
        assert_eq!(whole[boundaries[0]], 128_803, "a User token follows the system block");
        assert_eq!(whole[boundaries[1]], 128_804, "an Assistant token follows the first user message");
        assert_eq!(whole[0], 0);
        assert_eq!(*whole.last().unwrap(), if thinking { 128_821 } else { 128_822 });
        assert_eq!(tokenizer.decode(&whole, false).unwrap(), dsv4::join_segments(&segments));
    }
    for name in ["test_output_1.txt", "test_output_2.txt", "test_output_3.txt"] {
        let text = std::fs::read_to_string(format!(
            "{}/tests/fixtures/dsv4/{name}",
            env!("CARGO_MANIFEST_DIR")
        ))
        .unwrap();
        let ids = encode(&tokenizer, &text);
        assert_eq!(tokenizer.decode(&ids, false).unwrap(), text, "{name}");
        // Every EOS/User/Assistant marker is a single special id.
        assert_eq!(ids.iter().filter(|&&id| id == 1).count(), text.matches(dsv4::EOS).count());
    }
}

#[tokio::test]
#[ignore]
async fn real_token_stream_parses_reasoning_text_and_tool_calls() {
    let Some(tokenizer) = tokenizer() else { return };
    let tokenizer = Arc::new(tokenizer);
    let output = "Need the weather.</think>Checking now.\n\n<｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"get_weather\">\n<｜DSML｜parameter name=\"city\" string=\"true\">São Paulo</｜DSML｜parameter>\n<｜DSML｜parameter name=\"days\" string=\"false\">[1, 2]</｜DSML｜parameter>\n</｜DSML｜invoke>\n</｜DSML｜tool_calls>";
    let ids = encode(&tokenizer, output);
    let input: MessagesRequest = serde_json::from_value(json!({
        "model": "deepseek-v4-flash", "max_tokens": 64, "thinking": {"type": "enabled"},
        "tools": [{"name": "get_weather", "input_schema": {"type": "object"}}],
        "messages": [{"role": "user", "content": "Weather?"}]
    }))
    .unwrap();
    let request = input.convert(ConversionOptions::default()).unwrap();
    let generator = MessagesRequest::chunk_generator(&request, "msg_t".into(), "m".into());
    let chunks = std::iter::once(InferenceChunk::Ready { system_fingerprint: None, prompt_usage: PromptUsage::default() })
        .chain(ids.iter().map(|&token_id| InferenceChunk::Token { token_id }))
        .chain(std::iter::once(InferenceChunk::Finish { finish_reason: InferenceFinishReason::Stop }));
    let processed = StreamProcessor::new(generator, request.parsing_options)
        .with_tokenizer(tokenizer)
        .process(tokio_stream::iter(chunks));
    let events: Vec<MessagesStreamEvent> = processed.map(|e| e.unwrap()).collect().await;
    let text = serde_json::to_string(&events).unwrap();
    assert!(text.contains(r#""name":"get_weather""#), "{text}");
    assert!(text.contains(r#""stop_reason":"tool_use""#));
    let mut json = String::new();
    let mut reasoning = String::new();
    let mut content = String::new();
    for event in &events {
        let value = serde_json::to_value(event).unwrap();
        match value["delta"]["type"].as_str() {
            Some("input_json_delta") => json.push_str(value["delta"]["partial_json"].as_str().unwrap()),
            Some("thinking_delta") => reasoning.push_str(value["delta"]["thinking"].as_str().unwrap()),
            Some("text_delta") => content.push_str(value["delta"]["text"].as_str().unwrap()),
            _ => {}
        }
    }
    assert_eq!(reasoning, "Need the weather.");
    assert_eq!(content, "Checking now.");
    assert_eq!(serde_json::from_str::<serde_json::Value>(&json).unwrap(), json!({"city": "São Paulo", "days": [1, 2]}));
}

// ---------------------------------------------------------------------------
// DeepSeek-V4.1-Flash (tokenizer c90dfa01...)

fn tokenizer_v41() -> Option<Tokenizer> {
    let path = std::env::var("MIRAGE_TEST_TOKENIZER_V41").ok()?;
    Some(model_card::load_tokenizer(&DEEPSEEK_V41_FLASH, std::path::Path::new(&path), true).expect("pinned V4.1 tokenizer"))
}

#[test]
#[ignore]
fn v41_special_token_ids_match_the_checkpoint() {
    let Some(tokenizer) = tokenizer_v41() else { return };
    for (text, id) in [
        (dsv41::BOS, 0),
        (dsv41::EOS, 1),
        (dsv41::SYSTEM, 128_799),
        (dsv41::USER, 128_803),
        (dsv41::ASSISTANT, 128_804),
        (dsv41::THINK_START, 128_821),
        (dsv41::THINK_END, 128_822),
        (dsv41::DSML, 128_825),
        (dsv41::LATEST_REMINDER, 128_828),
        (dsv41::IMAGE_PLACEHOLDER, 129_264),
    ] {
        assert_eq!(tokenizer.token_to_id(text), Some(id), "{text}");
        assert_eq!(encode(&tokenizer, text), vec![id], "{text} must be one token");
    }
    assert_eq!(tokenizer.get_vocab_size(true), 129_280);
    // The V4.1 DSML tags are the DSML token followed by ordinary text.
    let ids = encode(&tokenizer, "<｜DSML｜ calls>");
    assert_eq!(ids[1], 128_825);
    assert_eq!(tokenizer.decode(&ids, false).unwrap(), "<｜DSML｜ calls>");
}

/// Tokenize segments the way the service does (flush at boundaries; every
/// assistant body tokenized on its own, as if spliced) and compare with the
/// tokenization of the whole prompt.
fn segment_ids(tokenizer: &Tokenizer, segments: &[Segment]) -> (Vec<u32>, Vec<usize>) {
    let mut ids = Vec::new();
    let mut text = String::new();
    let mut boundaries = Vec::new();
    for segment in segments {
        match segment {
            Segment::Text(part) => text.push_str(part),
            // The service splices a recorded body only after a splice anchor
            // (otherwise the body is ordinary prompt text).
            Segment::AssistantBody { text: body, .. }
                if text.is_empty() || SPLICE_ANCHORS.iter().any(|anchor| text.ends_with(anchor)) =>
            {
                ids.extend(encode(tokenizer, &text));
                text.clear();
                ids.extend(encode(tokenizer, body));
            }
            Segment::AssistantBody { text: body, .. } => text.push_str(body),
            Segment::Boundary => {
                ids.extend(encode(tokenizer, &text));
                text.clear();
                boundaries.push(ids.len());
            }
        }
    }
    ids.extend(encode(tokenizer, &text));
    (ids, boundaries)
}

#[test]
#[ignore]
fn v41_segment_tokenization_equals_whole_prompt_tokenization() {
    let Some(tokenizer) = tokenizer_v41() else { return };
    // The committed fixtures plus any MIRAGE_TEST_DSV41_FIXTURES files (real
    // Claude Code / Codex prompts rendered by encoding.py).
    let mut files = vec![common::FIXTURE.to_string()];
    files.extend(
        std::env::var("MIRAGE_TEST_DSV41_FIXTURES")
            .unwrap_or_default()
            .split(',')
            .filter(|file| !file.is_empty())
            .map(str::to_string),
    );
    let cases: Vec<serde_json::Value> = files
        .iter()
        .flat_map(|file| common::load(file)["cases"].as_array().unwrap().clone())
        .collect();
    let mut checked = 0;
    for case in &cases {
        if case.get("expected").is_none() {
            continue;
        }
        let messages = case["messages"].as_array().unwrap();
        let thinking = case["thinking_mode"] == "thinking";
        let drop = case.get("drop_thinking").and_then(serde_json::Value::as_bool).unwrap_or(true);
        let segments = dsv41::render_segments(messages, thinking, drop, common::effort_of(case)).unwrap();
        let whole = encode(&tokenizer, case["expected"].as_str().unwrap());
        let (pieces, boundaries) = segment_ids(&tokenizer, &segments);
        assert_eq!(pieces, whole, "{}", case["name"]);
        for &at in &boundaries {
            assert!([128_799, 128_803, 128_804, 128_828].contains(&whole[at]), "{}: boundary token {}", case["name"], whole[at]);
        }
        assert_eq!(tokenizer.decode(&whole, false).unwrap(), case["expected"].as_str().unwrap(), "{}", case["name"]);
        checked += 1;
    }
    assert!(checked >= 30);
    // The service's own conversion of an agent conversation, both modes.
    for thinking in [true, false] {
        let mut conversation = agent_conversation();
        conversation.thinking_mode = thinking;
        let segments = dsv41::render_prompt_segments(&conversation, &dsv41::RenderOptions::default()).unwrap();
        let whole = encode(&tokenizer, &mirage_model_server::prompt::join_segments(&segments));
        let (pieces, boundaries) = segment_ids(&tokenizer, &segments);
        assert_eq!(pieces, whole, "thinking={thinking}");
        assert_eq!(boundaries.len(), 2, "thinking={thinking}");
        assert_eq!(whole[boundaries[0]], 128_803, "a User token follows the system block");
        assert_eq!(whole[boundaries[1]], 128_804, "an Assistant token follows the first user message");
        assert_eq!(*whole.last().unwrap(), if thinking { 128_821 } else { 128_822 });
    }
}

#[tokio::test]
#[ignore]
async fn v41_real_token_streams_parse_like_the_official_parser() {
    let Some(tokenizer) = tokenizer_v41() else { return };
    let data = common::load(common::FIXTURE);
    let checked = common::check_completions(&data, Arc::new(tokenizer)).await;
    assert!(checked >= 7);
}
