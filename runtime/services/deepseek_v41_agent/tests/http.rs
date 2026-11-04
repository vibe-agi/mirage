//! HTTP-level tests of the frontend against the mock sessionful backend, for
//! the DeepSeek-V4-Flash-0731 card (normalized golden SSE transcripts for all
//! three APIs, tool round trips with prefix reuse, splice behavior,
//! cancellation on client disconnect, context-limit errors, auth, models and
//! count_tokens) and the DeepSeek-V4.1-Flash card (V4.1 prompt rendering,
//! DSML round trips, effort cap, checkpoint rollback, the auxiliary slot and
//! the Rule H memory floor).

use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::Router;
use axum::body::Body;
use axum::http::{Request, StatusCode};
use mirage_model_server::{dsv4, dsv41, expert_stats};
use mirage_model_server::engine::{Engine, EngineConfig, Rollback, Sampling};
use mirage_model_server::mock::{self, MockBackend, MockConfig, MockStats, Script};
use mirage_model_server::model_card::{DEEPSEEK_V4_FLASH_0731, DEEPSEEK_V41_FLASH, Effort, ModelCard};
use mirage_model_server::splice::SpliceMode;
use mirage_model_server::testing::byte_level_tokenizer;
use mirage_model_server::v4_service::{ServiceConfig, V4Service, router};
use serde_json::{Value, json};
use tokio_stream::StreamExt;
use tower::ServiceExt;

struct Harness {
    app: Router,
    stats: Arc<Mutex<MockStats>>,
    service: V4Service,
}

fn tokens(text: &str) -> Vec<u32> {
    byte_level_tokenizer()
        .encode(text, false)
        .unwrap()
        .get_ids()
        .to_vec()
}

/// Replies in order, one per request (the last one repeats).
fn replies(texts: &[&str]) -> Script {
    let replies: Vec<Vec<u32>> = texts.iter().map(|t| tokens(t)).collect();
    let next = Arc::new(Mutex::new(0usize));
    Arc::new(move |_| {
        let mut index = next.lock().unwrap();
        let reply = replies[(*index).min(replies.len() - 1)].clone();
        *index += 1;
        reply
    })
}

/// A request log line without the service-clock timing tokens (first_token_ms,
/// decode1_ms, emit_ms, parse_ms, tokenize_ms), so routing assertions read
/// "slot=.. class=.. outcome".
fn routing(line: &str) -> String {
    line.split(' ')
        .filter(|token| !["first_token_ms=", "decode1_ms=", "emit_ms=", "parse_ms=", "tokenize_ms="].iter().any(|key| token.starts_with(key)))
        .collect::<Vec<_>>()
        .join(" ")
}

const V4: &ModelCard = &DEEPSEEK_V4_FLASH_0731;
const V41: &ModelCard = &DEEPSEEK_V41_FLASH;

fn harness_with(script: Script, mock: MockConfig, config: ServiceConfig) -> Harness {
    harness_card(V4, script, mock, config)
}

fn harness_card(card: &'static ModelCard, script: Script, mock: MockConfig, config: ServiceConfig) -> Harness {
    let tokenizer = Arc::new(byte_level_tokenizer());
    let backend = MockBackend::new(mock, script);
    let stats = backend.stats();
    let engine = Engine::new(Arc::new(backend), EngineConfig::default());
    let service = V4Service::new(card, engine, tokenizer, config).unwrap();
    Harness {
        app: router(service.clone()),
        stats,
        service,
    }
}

fn test_config() -> ServiceConfig {
    test_config_for(V4)
}

fn test_config_for(card: &ModelCard) -> ServiceConfig {
    ServiceConfig {
        id_seed: Some(0xabc),
        log_requests: false,
        keepalive: Duration::from_millis(100),
        ..ServiceConfig::for_card(card)
    }
}

fn mock_config() -> MockConfig {
    MockConfig {
        vocab_size: 512,
        slots: vec![65_536],
        ..MockConfig::default()
    }
}

fn harness(texts: &[&str]) -> Harness {
    harness_with(replies(texts), mock_config(), test_config())
}

async fn call(app: &Router, method: &str, path: &str, body: Option<Value>, headers: &[(&str, &str)]) -> (StatusCode, String) {
    let mut request = Request::builder().method(method).uri(path);
    for (name, value) in headers {
        request = request.header(*name, *value);
    }
    let body = match body {
        Some(body) => {
            request = request.header("content-type", "application/json");
            Body::from(body.to_string())
        }
        None => Body::empty(),
    };
    let response = app.clone().oneshot(request.body(body).unwrap()).await.unwrap();
    let status = response.status();
    let bytes = axum::body::to_bytes(response.into_body(), usize::MAX).await.unwrap();
    (status, String::from_utf8(bytes.to_vec()).unwrap())
}

async fn post(app: &Router, path: &str, body: Value) -> (StatusCode, String) {
    call(app, "POST", path, Some(body), &[]).await
}

/// SSE blocks as (event name, data) with comments removed.
fn sse(body: &str) -> Vec<(Option<String>, String)> {
    body.split("\n\n")
        .filter_map(|block| {
            let mut event = None;
            let mut data = Vec::new();
            for line in block.lines() {
                if let Some(value) = line.strip_prefix("event: ") {
                    event = Some(value.to_string());
                } else if let Some(value) = line.strip_prefix("data: ") {
                    data.push(value.to_string());
                }
            }
            (!data.is_empty()).then(|| (event, data.join("\n")))
        })
        .collect()
}

fn json_events(body: &str) -> Vec<Value> {
    sse(body)
        .into_iter()
        .filter(|(_, data)| data != "[DONE]")
        .map(|(_, data)| serde_json::from_str(&data).unwrap())
        .collect()
}

/// Normalized Anthropic transcript: consecutive deltas of one kind are
/// merged, pings removed, ids/usage kept.
fn anthropic_transcript(body: &str) -> Vec<Value> {
    let mut out: Vec<Value> = Vec::new();
    for event in json_events(body) {
        if event["type"] == "ping" {
            continue;
        }
        if event["type"] == "content_block_delta" {
            let kind = event["delta"]["type"].as_str().unwrap().to_string();
            let field = match kind.as_str() {
                "text_delta" => "text",
                "thinking_delta" => "thinking",
                "input_json_delta" => "partial_json",
                "signature_delta" => "signature",
                other => panic!("unexpected delta {other}"),
            };
            if let Some(last) = out.last_mut() {
                if last["type"] == "content_block_delta" && last["delta"]["type"] == kind.as_str() {
                    let merged = format!(
                        "{}{}",
                        last["delta"][field].as_str().unwrap(),
                        event["delta"][field].as_str().unwrap()
                    );
                    last["delta"][field] = json!(merged);
                    continue;
                }
            }
        }
        out.push(event);
    }
    out
}

const TOOL_CALL: &str = "\n\n<｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"get_weather\">\n<｜DSML｜parameter name=\"city\" string=\"true\">Paris</｜DSML｜parameter>\n<｜DSML｜parameter name=\"days\" string=\"false\">3</｜DSML｜parameter>\n</｜DSML｜invoke>\n</｜DSML｜tool_calls>";

fn weather_tool_anthropic() -> Value {
    json!([{
        "name": "get_weather", "description": "Weather for a city",
        "input_schema": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}, "required": ["city"]}
    }])
}

fn null_escape_tool_schema(pattern_properties: bool) -> Value {
    let env = if pattern_properties {
        json!({"type": "object", "patternProperties": {r"^[^=\0]+$": {"type": "string"}}})
    } else {
        json!({"type": "object", "propertyNames": {"pattern": r"^[^=\0]+$"},
               "additionalProperties": {"type": "string"}})
    };
    json!({"type": "object", "properties": {"env": env}, "required": ["env"]})
}

#[tokio::test]
async fn schema_null_escape_is_accepted_by_all_tool_apis() {
    for pattern_properties in [false, true] {
        for (path, mut request) in [
            ("/v1/messages", json!({"model": "m", "max_tokens": 16, "messages": [{"role": "user", "content": "hello"}]})),
            ("/v1/messages/count_tokens", json!({"model": "m", "max_tokens": 16, "messages": [{"role": "user", "content": "hello"}]})),
            ("/v1/chat/completions", json!({"model": "m", "max_tokens": 16, "messages": [{"role": "user", "content": "hello"}]})),
            ("/v1/responses", json!({"model": "m", "max_output_tokens": 16, "input": "hello"})),
        ] {
            let mut config = test_config_for(V41);
            config.thinking_override = Some(false);
            let h = harness_card(V41, replies(&["Hello!"]), mock_config(), config);
            let schema = null_escape_tool_schema(pattern_properties);
            request["tools"] = json!([match path {
                "/v1/chat/completions" => json!({"type": "function", "function": {"name": "env_probe", "parameters": schema}}),
                "/v1/responses" => json!({"type": "function", "name": "env_probe", "parameters": schema}),
                _ => json!({"type": "custom", "name": "env_probe", "input_schema": schema}),
            }]);
            let (status, body) = post(&h.app, path, request.clone()).await;
            assert_eq!(status, StatusCode::OK, "{path} pattern_properties={pattern_properties}: {body}");
            let response: Value = serde_json::from_str(&body).unwrap();
            if path.ends_with("count_tokens") {
                assert!(response["input_tokens"].as_u64().unwrap() > 0);
            } else {
                assert!(body.contains("Hello!"), "{path}: {body}");
            }
            // This compatibility rewrite must not disable schema validation.
            let invalid = json!({"type": "object", "properties": {"x": {"type": "string", "pattern": "["}}});
            match path {
                "/v1/chat/completions" => request["tools"][0]["function"]["parameters"] = invalid,
                "/v1/responses" => request["tools"][0]["parameters"] = invalid,
                _ => request["tools"][0]["input_schema"] = invalid,
            }
            let (status, body) = post(&h.app, path, request).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{path}: {body}");
            assert!(body.contains("regex"), "{path}: {body}");
        }
    }
}

#[tokio::test]
async fn schema_null_escape_claude_code_tool_round_trip() {
    let tool_call = "\n\n<｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"env_probe\">\n<｜DSML｜parameter name=\"env\" string=\"false\">{\"HELLO\":\"world\"}</｜DSML｜parameter>\n</｜DSML｜invoke>\n</｜DSML｜tool_calls>";
    let mut config = test_config_for(V41);
    config.thinking_override = Some(false);
    let h = harness_card(V41, replies(&[tool_call, "Done."]), mock_config(), config);
    let mut tools: Vec<Value> = (0..50).map(|i| json!({"name": format!("noop_{i}"), "input_schema": {"type": "object"}})).collect();
    tools.push(json!({"type": "custom", "name": "env_probe", "input_schema": null_escape_tool_schema(false)}));
    let first = json!({"model": "m", "max_tokens": 256, "tools": tools,
        "messages": [{"role": "user", "content": "Set HELLO to world."}]});
    let (status, body) = post(&h.app, "/v1/messages", first.clone()).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let response: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(response["stop_reason"], "tool_use");
    let call = response["content"].as_array().unwrap().iter().find(|c| c["type"] == "tool_use").unwrap();
    assert_eq!(call["name"], "env_probe");
    assert_eq!(call["input"], json!({"env": {"HELLO": "world"}}));
    let mut second = first;
    second["stream"] = json!(true);
    second["messages"] = json!([
        {"role": "user", "content": "Set HELLO to world."},
        {"role": "assistant", "content": response["content"]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": call["id"], "content": "ok"}]}
    ]);
    let (status, body) = post(&h.app, "/v1/messages", second).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let events = json_events(&body);
    let text: String = events.iter().filter_map(|v| v["delta"]["text"].as_str()).collect();
    assert_eq!(text, "Done.");
    assert_eq!(events.last().unwrap()["type"], "message_stop");
}

#[tokio::test]
async fn anthropic_streaming_golden_transcript() {
    let h = harness(&["Let me think.</think>Hello there!"]);
    let (status, body) = post(&h.app, "/v1/messages?beta=true", json!({
        "model": "deepseek-v4-flash[1m]", "max_tokens": 64, "stream": true,
        "thinking": {"type": "adaptive"},
        "system": [{"type": "text", "text": "You are helpful.", "cache_control": {"type": "ephemeral"}}],
        "messages": [{"role": "user", "content": "Hi"}]
    })).await;
    assert_eq!(status, StatusCode::OK);
    assert!(body.starts_with("event: ping\n"), "keepalive ping first: {body:.80}");
    let prompt = h.stats.lock().unwrap().prompts[0].clone();
    let rendered = byte_level_tokenizer().decode(&prompt, false).unwrap();
    assert_eq!(rendered, format!("{}You are helpful.{}Hi{}{}", dsv4::BOS, dsv4::USER, dsv4::ASSISTANT, dsv4::THINK_START));
    let generated = tokens("Let me think.</think>Hello there!").len();
    let id = "msg_abc000001";
    let usage = |output: usize| json!({"input_tokens": prompt.len(), "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0, "output_tokens": output, "service_tier": "standard"});
    assert_eq!(anthropic_transcript(&body), vec![
        json!({"type": "message_start", "message": {"id": id, "type": "message", "role": "assistant", "model": "deepseek-v4-flash", "content": [], "stop_reason": null, "stop_sequence": null, "usage": usage(0)}}),
        json!({"type": "content_block_start", "index": 0, "content_block": {"type": "thinking", "thinking": "", "signature": ""}}),
        json!({"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": "Let me think."}}),
        json!({"type": "content_block_delta", "index": 0, "delta": {"type": "signature_delta", "signature": id}}),
        json!({"type": "content_block_stop", "index": 0}),
        json!({"type": "content_block_start", "index": 1, "content_block": {"type": "text", "text": ""}}),
        json!({"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": "Hello there!"}}),
        json!({"type": "content_block_stop", "index": 1}),
        json!({"type": "message_delta", "delta": {"stop_reason": "end_turn", "stop_sequence": null}, "usage": usage(generated)}),
        json!({"type": "message_stop"}),
    ]);
    // Event names match the JSON types.
    for (event, data) in sse(&body) {
        let value: Value = serde_json::from_str(&data).unwrap();
        assert_eq!(event.as_deref(), value["type"].as_str());
    }
}

#[tokio::test]
async fn anthropic_tool_round_trip_reuses_the_whole_prefix() {
    let reply1 = format!("Need weather.</think>{TOOL_CALL}");
    let h = harness(&[&reply1, "Got it.</think>It is sunny."]);
    let first = json!({
        "model": "deepseek-v4-flash", "max_tokens": 256, "stream": true,
        "thinking": {"type": "enabled", "budget_tokens": 1024},
        "tools": weather_tool_anthropic(),
        "messages": [{"role": "user", "content": "Weather in Paris?"}]
    });
    let (status, body) = post(&h.app, "/v1/messages", first.clone()).await;
    assert_eq!(status, StatusCode::OK);
    let events = anthropic_transcript(&body);
    let tool_start = events.iter().find(|e| e["type"] == "content_block_start" && e["content_block"]["type"] == "tool_use").unwrap();
    let tool_id = tool_start["content_block"]["id"].as_str().unwrap().to_string();
    assert_eq!(tool_start["content_block"]["name"], "get_weather");
    let json_delta = events.iter().find(|e| e["delta"]["type"] == "input_json_delta").unwrap();
    let input: Value = serde_json::from_str(json_delta["delta"]["partial_json"].as_str().unwrap()).unwrap();
    assert_eq!(input, json!({"city": "Paris", "days": 3}));
    let delta = events.iter().find(|e| e["type"] == "message_delta").unwrap();
    assert_eq!(delta["delta"]["stop_reason"], "tool_use");

    let mut second = first.clone();
    second["messages"] = json!([
        {"role": "user", "content": "Weather in Paris?"},
        {"role": "assistant", "content": [
            {"type": "thinking", "thinking": "Need weather.", "signature": "msg_abc000001"},
            {"type": "tool_use", "id": tool_id, "name": "get_weather", "input": input}
        ]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": tool_id, "content": "sunny"}]}
    ]);
    second["stream"] = json!(false);
    let (status, body) = post(&h.app, "/v1/messages", second).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let message: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(message["stop_reason"], "end_turn");
    assert_eq!(message["content"][0], json!({"type": "thinking", "thinking": "Got it.", "signature": "msg_abc000002"}));
    assert_eq!(message["content"][1], json!({"type": "text", "text": "It is sunny."}));
    let stats = h.stats.lock().unwrap().clone();
    let first_history = stats.prompts[0].len() + tokens(&reply1).len();
    assert_eq!(stats.keeps, vec![0, first_history], "second turn keeps the whole first turn");
    assert_eq!(message["usage"]["cache_read_input_tokens"], first_history);
    let rendered = byte_level_tokenizer().decode(&stats.prompts[1], false).unwrap();
    assert!(rendered.ends_with("<｜end▁of▁sentence｜><｜User｜><tool_result>sunny</tool_result><｜Assistant｜><think>"));
}

fn sampling_of(h: &Harness) -> Vec<Option<(f32, f32, u32)>> {
    h.stats
        .lock()
        .unwrap()
        .samplings
        .iter()
        .map(|s| s.map(|s| (s.temperature, s.top_p, s.top_k)))
        .collect()
}

#[tokio::test]
async fn sampling_parameters_and_defaults_reach_the_backend() {
    let h = harness(&["Hi."]);
    let anthropic = |extra: Value| {
        let mut body = json!({"model": "deepseek-v4-flash", "max_tokens": 8,
            "thinking": {"type": "disabled"}, "messages": [{"role": "user", "content": "Hi"}]});
        for (key, value) in extra.as_object().unwrap() {
            body[key] = value.clone();
        }
        body
    };
    // Omitted: the model card's agent defaults (temperature 1.0, top_p 0.95).
    assert_eq!(post(&h.app, "/v1/messages", anthropic(json!({}))).await.0, StatusCode::OK);
    // Explicit Anthropic temperature / top_p / top_k.
    let (status, _) = post(&h.app, "/v1/messages",
        anthropic(json!({"temperature": 0.3, "top_p": 0.5, "top_k": 7}))).await;
    assert_eq!(status, StatusCode::OK);
    // Temperature 0 is greedy (no sampling field on the wire).
    post(&h.app, "/v1/messages", anthropic(json!({"temperature": 0}))).await;
    // OpenAI Chat temperature + seed; Responses temperature + top_p.
    let (status, _) = post(&h.app, "/v1/chat/completions", json!({"model": "m", "max_tokens": 8,
        "temperature": 0.6, "seed": 42, "reasoning_effort": "none",
        "messages": [{"role": "user", "content": "Hi"}]})).await;
    assert_eq!(status, StatusCode::OK);
    let (status, _) = post(&h.app, "/v1/responses", json!({"model": "m", "input": "Hi",
        "max_output_tokens": 8, "temperature": 0.8, "top_p": 0.9,
        "reasoning": {"effort": "none"}})).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(sampling_of(&h), vec![
        Some((1.0, 0.95, 0)),
        Some((0.3, 0.5, 7)),
        None,
        Some((0.6, 0.95, 0)),
        Some((0.8, 0.9, 0)),
    ]);
    let samplings = h.stats.lock().unwrap().samplings.clone();
    assert_eq!(samplings[3].unwrap().seed, 42, "Chat seed passes through");
    assert_ne!(samplings[0].unwrap().seed, samplings[1].unwrap().seed, "fresh seed per request");
    // Out-of-range values are rejected before reaching the backend.
    let (status, _) = post(&h.app, "/v1/messages", anthropic(json!({"top_k": -3}))).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    let (status, _) = post(&h.app, "/v1/messages", anthropic(json!({"top_p": 0}))).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(h.stats.lock().unwrap().samplings.len(), 5);
    let health: Value = serde_json::from_str(&call(&h.app, "GET", "/healthz", None, &[]).await.1).unwrap();
    assert_eq!(health["sampling"], true);
    assert_eq!(health["stats"]["sampled"], 4);

    // Configured defaults, a default seed, and forced greedy decoding.
    let config = ServiceConfig {
        default_temperature: 0.7,
        default_top_p: 1.0,
        default_top_k: 50,
        default_seed: Some(9),
        ..test_config()
    };
    let h = harness_with(replies(&["Hi."]), mock_config(), config);
    post(&h.app, "/v1/messages", anthropic(json!({}))).await;
    assert_eq!(h.stats.lock().unwrap().samplings, vec![Some(Sampling {
        temperature: 0.7, top_p: 1.0, top_k: 50, seed: 9 })]);
    let config = ServiceConfig { force_greedy: true, ..test_config() };
    let h = harness_with(replies(&["Hi."]), mock_config(), config);
    post(&h.app, "/v1/messages", anthropic(json!({"temperature": 1.0}))).await;
    assert_eq!(sampling_of(&h), vec![None]);
    // A backend without sampling decodes greedily.
    let mock = MockConfig { sampling: false, ..mock_config() };
    let h = harness_with(replies(&["Hi."]), mock, test_config());
    let (status, _) = post(&h.app, "/v1/messages", anthropic(json!({"temperature": 1.0}))).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(sampling_of(&h), vec![None]);
}

async fn two_turns_with_untrimmed_reasoning(mode: SpliceMode) -> (Vec<usize>, usize) {
    // The parser trims newlines around the reasoning, so the re-rendered turn
    // differs from what the model generated.
    let reply1 = format!("\nNeed weather.\n</think>{TOOL_CALL}");
    let config = ServiceConfig { splice: mode, ..test_config() };
    let h = harness_with(replies(&[&reply1, "Ok.</think>Sunny."]), mock_config(), config);
    let first = json!({
        "model": "deepseek-v4-flash", "max_tokens": 256,
        "thinking": {"type": "enabled"}, "tools": weather_tool_anthropic(),
        "messages": [{"role": "user", "content": "Weather in Paris?"}]
    });
    let (_, body) = post(&h.app, "/v1/messages", first.clone()).await;
    let message: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(message["content"][0]["thinking"], "Need weather.");
    let mut second = first;
    second["messages"] = json!([
        {"role": "user", "content": "Weather in Paris?"},
        {"role": "assistant", "content": message["content"]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": message["content"][1]["id"], "content": "sunny"}]}
    ]);
    let (status, _) = post(&h.app, "/v1/messages", second).await;
    assert_eq!(status, StatusCode::OK);
    let stats = h.stats.lock().unwrap().clone();
    (stats.keeps, stats.prompts[0].len() + tokens(&reply1).len())
}

#[tokio::test]
async fn structural_splice_keeps_generated_tokens_and_off_rolls_back() {
    let (keeps, history) = two_turns_with_untrimmed_reasoning(SpliceMode::Structural).await;
    assert_eq!(keeps, vec![0, history]);
    let (keeps, history) = two_turns_with_untrimmed_reasoning(SpliceMode::Off).await;
    assert!(keeps[1] < history, "without splicing the turn must roll back: {keeps:?}");
    let (keeps, history) = two_turns_with_untrimmed_reasoning(SpliceMode::Exact).await;
    assert!(keeps[1] < history, "exact mode refuses a whitespace-changing splice");
}

#[tokio::test]
async fn responses_codex_shaped_tool_round_trip() {
    let call = "Listing.</think>\n\n<｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"shell\">\n<｜DSML｜parameter name=\"command\" string=\"false\">[\"ls\", \"-la\"]</｜DSML｜parameter>\n</｜DSML｜invoke>\n</｜DSML｜tool_calls>";
    let h = harness(&[call, "Seen.</think>Found a.txt."]);
    let tools = json!([
        {"type": "function", "name": "shell", "description": "Run a command",
         "parameters": {"type": "object", "properties": {"command": {"type": "array", "items": {"type": "string"}}}, "required": ["command"], "additionalProperties": false}, "strict": false},
        {"type": "custom", "name": "apply_patch", "description": "patch", "format": {"type": "grammar"}},
        {"type": "local_shell"}
    ]);
    let user = json!({"type": "message", "role": "user", "content": [{"type": "input_text", "text": "list files"}]});
    let first = json!({
        "model": "deepseek-v4-flash", "instructions": "You are Codex.", "input": [user.clone()],
        "tools": tools, "tool_choice": "auto", "parallel_tool_calls": false,
        "reasoning": {"effort": "medium", "summary": "auto"}, "store": false, "stream": true,
        "include": ["reasoning.encrypted_content"], "prompt_cache_key": "conv-1",
        "text": {"verbosity": "medium"}
    });
    let (status, body) = post(&h.app, "/v1/responses", first.clone()).await;
    assert_eq!(status, StatusCode::OK);
    let events: Vec<Value> = json_events(&body).into_iter().filter(|e| e["type"] != "keepalive").collect();
    let kinds: Vec<&str> = events.iter().map(|e| e["type"].as_str().unwrap()).collect();
    assert_eq!(kinds.first(), Some(&"response.created"));
    assert_eq!(kinds.last(), Some(&"response.completed"), "{body}");
    let done_items: Vec<&Value> = events.iter().filter(|e| e["type"] == "response.output_item.done").map(|e| &e["item"]).collect();
    assert_eq!(done_items.len(), 2);
    assert_eq!(done_items[0]["type"], "reasoning");
    assert_eq!(done_items[0]["content"][0]["text"], "Listing.");
    assert_eq!(done_items[1]["type"], "function_call");
    assert_eq!(done_items[1]["name"], "shell");
    let arguments: Value = serde_json::from_str(done_items[1]["arguments"].as_str().unwrap()).unwrap();
    assert_eq!(arguments, json!({"command": ["ls", "-la"]}));
    let completed = events.last().unwrap();
    assert_eq!(completed["response"]["status"], "completed");
    assert!(completed["response"]["usage"]["input_tokens"].as_u64().unwrap() > 0);
    // Sequence numbers increase across all events.
    let seq: Vec<u64> = events.iter().map(|e| e["sequence_number"].as_u64().unwrap()).collect();
    assert!(seq.windows(2).all(|w| w[1] == w[0] + 1));

    let call_id = done_items[1]["call_id"].as_str().unwrap().to_string();
    let mut second = first.clone();
    second["input"] = json!([
        user, done_items[0].clone(), done_items[1].clone(),
        {"type": "function_call_output", "call_id": call_id, "output": "a.txt"}
    ]);
    let (status, body) = post(&h.app, "/v1/responses", second).await;
    assert_eq!(status, StatusCode::OK);
    let events = json_events(&body);
    let message = events.iter().find(|e| e["type"] == "response.output_item.done" && e["item"]["type"] == "message").unwrap();
    assert_eq!(message["item"]["content"][0]["text"], "Found a.txt.");
    let completed = events.iter().find(|e| e["type"] == "response.completed").unwrap();
    let stats = h.stats.lock().unwrap().clone();
    let first_history = stats.prompts[0].len() + tokens(call).len();
    assert_eq!(stats.keeps, vec![0, first_history]);
    assert_eq!(completed["response"]["usage"]["input_tokens_details"]["cached_tokens"], first_history);
    let rendered = byte_level_tokenizer().decode(&stats.prompts[1], false).unwrap();
    assert!(rendered.starts_with(&format!("{}You are Codex.\n\n## Tools", dsv4::BOS)));
    assert!(rendered.contains("\"name\": \"apply_patch\""));
    assert!(rendered.ends_with("<tool_result>a.txt</tool_result><｜Assistant｜><think>"));
}

#[tokio::test]
async fn chat_completions_stream_tool_calls_then_answer() {
    let call = format!("Checking.</think>{TOOL_CALL}");
    let h = harness(&[&call, "Done.</think>Sunny, 3 days."]);
    let tools = json!([{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}]);
    let first = json!({
        "model": "deepseek-v4-flash", "stream": true, "stream_options": {"include_usage": true},
        "tools": tools, "messages": [{"role": "system", "content": "sys"}, {"role": "user", "content": "Weather?"}]
    });
    let (status, body) = post(&h.app, "/v1/chat/completions", first.clone()).await;
    assert_eq!(status, StatusCode::OK);
    assert!(body.trim_end().ends_with("data: [DONE]"));
    let chunks: Vec<Value> = json_events(&body).into_iter().filter(|c| !c["choices"].as_array().unwrap().is_empty()).collect();
    let mut reasoning = String::new();
    let mut arguments = String::new();
    let mut call_id = None;
    let mut finish = None;
    for chunk in &chunks {
        let choice = &chunk["choices"][0];
        if let Some(text) = choice["delta"]["reasoning_content"].as_str() {
            reasoning.push_str(text);
        }
        if let Some(calls) = choice["delta"]["tool_calls"].as_array() {
            for call in calls {
                if let Some(id) = call["id"].as_str() {
                    call_id = Some(id.to_string());
                    assert_eq!(call["function"]["name"], "get_weather");
                }
                arguments.push_str(call["function"]["arguments"].as_str().unwrap_or_default());
            }
        }
        if let Some(reason) = choice["finish_reason"].as_str() {
            finish = Some(reason.to_string());
        }
    }
    assert_eq!(reasoning, "Checking.");
    assert_eq!(serde_json::from_str::<Value>(&arguments).unwrap(), json!({"city": "Paris", "days": 3}));
    assert_eq!(finish.as_deref(), Some("tool_calls"));
    let mut second = first.clone();
    second["stream"] = json!(false);
    second.as_object_mut().unwrap().remove("stream_options");
    second["messages"] = json!([
        {"role": "system", "content": "sys"}, {"role": "user", "content": "Weather?"},
        {"role": "assistant", "content": null, "reasoning_content": "Checking.",
         "tool_calls": [{"id": call_id.unwrap(), "type": "function", "function": {"name": "get_weather", "arguments": arguments}}]},
        {"role": "tool", "tool_call_id": "ignored-by-order", "content": "sunny"}
    ]);
    let (status, body) = post(&h.app, "/v1/chat/completions", second.clone()).await;
    // The tool message must answer the assistant's call id.
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    let id = second["messages"][2]["tool_calls"][0]["id"].clone();
    second["messages"][3]["tool_call_id"] = id;
    let (status, body) = post(&h.app, "/v1/chat/completions", second).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let completion: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(completion["choices"][0]["message"]["content"], "Sunny, 3 days.");
    assert_eq!(completion["choices"][0]["finish_reason"], "stop");
    let stats = h.stats.lock().unwrap().clone();
    assert_eq!(stats.keeps[1], stats.prompts[0].len() + tokens(&call).len());
}

#[tokio::test]
async fn client_disconnect_cancels_the_backend_and_keeps_the_prefix() {
    let long = format!("Thinking.</think>{}", "word ".repeat(400));
    let mock = MockConfig { decode_delay: Duration::from_millis(3), ..mock_config() };
    let h = harness_with(replies(&[&long]), mock, test_config());
    let request = Request::post("/v1/messages")
        .header("content-type", "application/json")
        .body(Body::from(json!({
            "model": "m", "max_tokens": 4000, "stream": true,
            "messages": [{"role": "user", "content": "Write a lot"}]
        }).to_string()))
        .unwrap();
    let response = h.app.clone().oneshot(request).await.unwrap();
    let mut body = response.into_body().into_data_stream();
    let mut seen = String::new();
    while let Some(chunk) = body.next().await {
        seen.push_str(std::str::from_utf8(&chunk.unwrap()).unwrap());
        if seen.matches("text_delta").count() >= 5 {
            break;
        }
    }
    drop(body);
    for _ in 0..400 {
        if !h.service.engine().busy() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    let stats = h.stats.lock().unwrap().clone();
    assert_eq!(stats.cancels, 1);
    let engine = h.service.engine().stats();
    assert_eq!(engine.cancelled, 1);
    assert!(engine.generated_tokens < tokens(&long).len() as u64);
    assert!(h.service.engine().slots()[0].tokens > stats.prompts[0].len());
}

#[tokio::test]
async fn context_limits_use_each_protocols_error_shape() {
    let mock = MockConfig { slots: vec![64], ..mock_config() };
    let h = harness_with(replies(&["x"]), mock, test_config());
    let long = "y".repeat(80);
    let (status, body) = post(&h.app, "/v1/messages", json!({
        "model": "m", "max_tokens": 8, "messages": [{"role": "user", "content": long}]
    })).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    let error: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(error["type"], "error");
    assert_eq!(error["error"]["type"], "invalid_request_error");
    assert!(error["error"]["message"].as_str().unwrap().starts_with("prompt is too long: "));
    assert!(error["error"]["message"].as_str().unwrap().ends_with(" tokens > 63 maximum"));

    let (status, body) = post(&h.app, "/v1/responses", json!({
        "model": "m", "stream": true, "input": long
    })).await;
    assert_eq!(status, StatusCode::OK);
    let events = json_events(&body);
    assert_eq!(events[0]["type"], "response.created");
    assert_eq!(events[1]["type"], "response.failed");
    assert_eq!(events[1]["response"]["error"]["code"], "context_length_exceeded");

    let (status, body) = post(&h.app, "/v1/chat/completions", json!({
        "model": "m", "messages": [{"role": "user", "content": long}]
    })).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    let error: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(error["error"]["code"], "context_length_exceeded");

    // An explicit max_tokens beyond the free window is clamped by default...
    let (status, body) = post(&h.app, "/v1/messages", json!({
        "model": "m", "max_tokens": 1000, "messages": [{"role": "user", "content": "short"}]
    })).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    // ...and rejected with the Anthropic wording when strict.
    let strict = ServiceConfig { strict_max_tokens: true, ..test_config() };
    let h = harness_with(replies(&["x"]), MockConfig { slots: vec![64], ..mock_config() }, strict);
    let (status, body) = post(&h.app, "/v1/messages", json!({
        "model": "m", "max_tokens": 1000, "messages": [{"role": "user", "content": "short"}]
    })).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert!(body.contains("input length and `max_tokens` exceed context limit"));
}

#[tokio::test]
async fn a_subagent_conversation_is_bounded_by_the_side_window() {
    // Main slot 4096, side slots 1024, subagent output reserve 128. A
    // subagent (Claude Code's agent id) whose prompt leaves less than the
    // reserve in a side slot is refused with Anthropic's prompt-too-long
    // error (Claude Code then compacts the subagent) instead of taking the
    // main slot from the main conversation; the main thread keeps the main
    // window, and a subagent's max_tokens is clamped to its side slot.
    let log = Arc::new(Mutex::new(Vec::new()));
    let config = ServiceConfig {
        thinking_override: Some(false),
        log_capture: Some(log.clone()),
        side_output_reserve: 128,
        ..test_config_for(V41)
    };
    let mock = MockConfig { slots: vec![4096, 1024, 1024, 1024], ..mock_config() };
    let h = harness_card(V41, replies(&["Main.", &"z".repeat(400)]), mock, config);
    let line = |body: &str| -> String {
        let id = serde_json::from_str::<Value>(body).unwrap()["id"].as_str().unwrap().to_string();
        log.lock().unwrap().iter().find(|line| line.contains(&id)).cloned().unwrap()
    };
    let health = || async { serde_json::from_str::<Value>(&call(&h.app, "GET", "/healthz", None, &[]).await.1).unwrap() };
    let body = |content: String| json!({"model": "m", "max_tokens": 32000, "messages": [{"role": "user", "content": content}]});
    let agent = [("x-claude-code-agent-id", "agent-a"), ("x-claude-code-request-class", "subagent")];

    // The capability clients gate the main window on (connect, the e2e harness).
    let snapshot = health().await;
    assert_eq!(snapshot["side_window_policy"], "refuse", "{snapshot}");
    assert_eq!(snapshot["side_window"], 896, "{snapshot}");
    let single = harness_with(replies(&["x"]), mock_config(), test_config());
    let solo: Value = serde_json::from_str(&call(&single.app, "GET", "/healthz", None, &[]).await.1).unwrap();
    assert_eq!((solo["side_window_policy"].clone(), solo["side_window"].clone()), (json!("none"), Value::Null));

    let (status, reply) = post(&h.app, "/v1/messages", body("Start.".into())).await;
    assert_eq!(status, StatusCode::OK, "{reply}");
    assert!(routing(&line(&reply)).contains(" slot=0 class=main ok"), "{}", line(&reply));
    let main_history = health().await["slots"][0]["tokens"].as_u64().unwrap();

    // Prompt + reserve beyond the side slot: refused, nothing runs.
    let long = format!("Read this: {}", "w".repeat(950));
    let (status, reply) = call(&h.app, "POST", "/v1/messages", Some(body(long.clone())), &agent).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{reply}");
    let error: Value = serde_json::from_str(&reply).unwrap();
    assert_eq!(error["error"]["type"], "invalid_request_error");
    let message = error["error"]["message"].as_str().unwrap();
    assert!(message.starts_with("prompt is too long: ") && message.ends_with(" tokens > 896 maximum"), "{message}");
    let snapshot = health().await;
    assert_eq!(snapshot["slots"][0]["tokens"].as_u64().unwrap(), main_history, "main slot untouched: {snapshot}");
    assert_eq!(snapshot["slots"][0]["main"], true, "{snapshot}");
    assert_eq!(h.stats.lock().unwrap().requests, 1, "the refused request never reached the backend");
    let refused = log.lock().unwrap().last().cloned().unwrap();
    assert!(routing(&refused).contains(" kept=0 slot=- class=agent refused: side window 1024 (output reserve 128): prompt is too long: "),
            "{refused}");

    // The same prompt on the main thread uses the main window.
    let (status, reply) = post(&h.app, "/v1/messages", body(long)).await;
    assert_eq!(status, StatusCode::OK, "{reply}");
    assert!(routing(&line(&reply)).contains(" slot=0 class=main ok"), "{}", line(&reply));

    // A subagent prompt that leaves at least the reserve runs in a side slot
    // with max_tokens clamped to that slot.
    let fits = format!("Read this: {}", "w".repeat(700));
    let (status, reply) = call(&h.app, "POST", "/v1/messages", Some(body(fits)), &agent).await;
    assert_eq!(status, StatusCode::OK, "{reply}");
    let entry = routing(&line(&reply));
    assert!(entry.contains(" slot=1 class=agent ok"), "{entry}");
    let field = |key: &str| -> usize { entry.split(key).nth(1).unwrap().split(' ').next().unwrap().parse().unwrap() };
    let (prompt, generated) = (field(" prompt="), field(" generated="));
    assert!(prompt + 128 <= 1024 && prompt + generated == 1024, "{entry}");
    assert_eq!(serde_json::from_str::<Value>(&reply).unwrap()["stop_reason"], "max_tokens");
}

#[tokio::test]
async fn auth_models_hello_count_tokens_and_unknown_models() {
    let config = ServiceConfig { api_key: Some("sekret".into()), accept_any_model: false, ..test_config() };
    let h = harness_with(replies(&["Hi.</think>Hello"]), mock_config(), config);
    let message = json!({"model": "deepseek-v4-flash", "max_tokens": 16, "messages": [{"role": "user", "content": "Hi"}]});
    let (status, body) = call(&h.app, "POST", "/v1/messages", Some(message.clone()), &[]).await;
    assert_eq!(status, StatusCode::UNAUTHORIZED);
    assert!(body.contains("authentication_error"));
    let auth = [("x-api-key", "sekret")];
    let (status, body) = call(&h.app, "POST", "/v1/messages/count_tokens", Some(message.clone()), &auth).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let counted = serde_json::from_str::<Value>(&body).unwrap()["input_tokens"].as_u64().unwrap();
    let (status, body) = call(&h.app, "POST", "/v1/messages", Some(message.clone()), &[("authorization", "Bearer sekret")]).await;
    assert_eq!(status, StatusCode::OK);
    let reply: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(reply["usage"]["input_tokens"].as_u64().unwrap(), counted);
    let mut unknown = message;
    unknown["model"] = json!("claude-3-5-haiku-20241022");
    let (status, body) = call(&h.app, "POST", "/v1/messages", Some(unknown), &auth).await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    assert!(body.contains("not_found_error"));
    let (status, body) = call(&h.app, "GET", "/v1/models?limit=1000", None, &auth).await;
    assert_eq!(status, StatusCode::OK);
    let models: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(models["data"][0]["id"], "deepseek-v4-flash");
    assert_eq!(models["object"], "list");
    let (status, _) = call(&h.app, "HEAD", "/api/hello", None, &[]).await;
    assert_eq!(status, StatusCode::OK);
    let (status, body) = call(&h.app, "GET", "/healthz", None, &[]).await;
    assert_eq!(status, StatusCode::OK);
    let health: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(health["stats"]["completed"], 1);
}

#[tokio::test]
async fn slow_prefill_is_kept_alive_before_message_start() {
    let mock = MockConfig { prefill_delay: Duration::from_millis(20), ..mock_config() };
    let h = harness_with(replies(&["Hi"]), mock, ServiceConfig { thinking_override: Some(false), ..test_config() });
    let (status, body) = post(&h.app, "/v1/messages", json!({
        "model": "m", "max_tokens": 8, "stream": true,
        "messages": [{"role": "user", "content": "please wait for the long prefill"}]
    })).await;
    assert_eq!(status, StatusCode::OK);
    let events = sse(&body);
    // message_start carries the exact cache hits, known after the prefill;
    // the prefill before it is covered by pings.
    let start = events.iter().position(|(e, _)| e.as_deref() == Some("message_start")).unwrap();
    assert!(events[..start].iter().all(|(e, _)| e.as_deref() == Some("ping")));
    let pings = events[..start].iter().filter(|(e, _)| e.as_deref() == Some("ping")).count();
    assert!(pings >= 3, "expected periodic pings during prefill: {pings}");
}

const EDIT_CALL: &str = "Fix it.</think>\n\n<｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"Edit\">\n<｜DSML｜parameter name=\"file_path\" string=\"true\">calc/stats.py</｜DSML｜parameter>\n<｜DSML｜parameter name=\"old_string\" string=\"true\">n - 1</｜DSML｜parameter>\n<｜DSML｜parameter name=\"new_string\" string=\"true\">n</｜DSML｜parameter>\n</｜DSML｜invoke>\n</｜DSML｜tool_calls>";

fn edit_tool_anthropic() -> Value {
    json!([{
        "name": "Edit", "description": "Performs exact string replacements in files.",
        "input_schema": {"type": "object", "properties": {
            "file_path": {"type": "string"}, "old_string": {"type": "string"},
            "new_string": {"type": "string"},
            "replace_all": {"type": "boolean", "default": false}},
            "required": ["file_path", "old_string", "new_string"]}
    }])
}

async fn echoed_edit_keeps(mode: SpliceMode) -> (Vec<usize>, usize) {
    let config = ServiceConfig { splice: mode, ..test_config() };
    let h = harness_with(replies(&[EDIT_CALL, "Done.</think>Fixed."]), mock_config(), config);
    let first = json!({
        "model": "deepseek-v4-flash", "max_tokens": 1024,
        "thinking": {"type": "enabled"}, "tools": edit_tool_anthropic(),
        "messages": [{"role": "user", "content": "Fix the off-by-one."}]
    });
    let (status, body) = post(&h.app, "/v1/messages", first.clone()).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let message: Value = serde_json::from_str(&body).unwrap();
    let call = message["content"][1].clone();
    assert_eq!(call["name"], "Edit");
    assert!(call["input"].get("replace_all").is_none());
    // Claude Code 2.1.283 echoes the call with the schema default first.
    let mut input = serde_json::Map::new();
    input.insert("replace_all".into(), json!(false));
    for (key, value) in call["input"].as_object().unwrap() {
        input.insert(key.clone(), value.clone());
    }
    let mut second = first;
    second["messages"] = json!([
        {"role": "user", "content": "Fix the off-by-one."},
        {"role": "assistant", "content": [
            message["content"][0].clone(),
            {"type": "tool_use", "id": call["id"], "name": "Edit", "input": Value::Object(input)}
        ]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": call["id"], "content": "ok"}]}
    ]);
    let (status, body) = post(&h.app, "/v1/messages", second).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let stats = h.stats.lock().unwrap().clone();
    (stats.keeps, stats.prompts[0].len() + tokens(EDIT_CALL).len())
}

#[tokio::test]
async fn echoed_edit_defaults_still_splice_the_generated_turn() {
    let (keeps, history) = echoed_edit_keeps(SpliceMode::Structural).await;
    assert_eq!(keeps, vec![0, history], "structural splice keeps the whole first turn");
    let (keeps, history) = echoed_edit_keeps(SpliceMode::Exact).await;
    assert!(keeps[1] < history, "exact mode splices identical renderings only: {keeps:?}");
}

#[tokio::test]
async fn usage_reports_the_reuse_the_backend_achieved() {
    // A checkpointing backend restores below keep and replays the rest: the
    // cached tokens reported are what it did not recompute, at the start of
    // the stream and in the final usage alike.
    let mock = MockConfig { rollback: Rollback::Exact, rollback_granularity: 8, ..mock_config() };
    let h = harness_with(replies(&["A", "B"]), mock, ServiceConfig { thinking_override: Some(false), ..test_config() });
    let body = json!({"model": "m", "max_tokens": 4, "stream": true, "messages": [{"role": "user", "content": "same prompt, retried"}]});
    let (_, first) = post(&h.app, "/v1/messages", body.clone()).await;
    let (_, second) = post(&h.app, "/v1/messages", body).await;
    let started = |body: &str| {
        json_events(body)
            .into_iter()
            .find(|event| event["type"] == "message_start")
            .unwrap()["message"]["usage"]
            .clone()
    };
    let prompt = started(&first)["input_tokens"].as_u64().unwrap();
    assert_eq!(started(&first)["cache_read_input_tokens"], 0);
    // The retry keeps prompt - 1 tokens; the mock restores a multiple of 8.
    let reused = (prompt - 1) / 8 * 8;
    assert!(reused < prompt - 1, "the test needs a replay");
    let usage = started(&second);
    assert_eq!(usage["cache_read_input_tokens"].as_u64().unwrap(), reused);
    assert_eq!(usage["input_tokens"].as_u64().unwrap(), prompt - reused);
    let delta = json_events(&second).into_iter().find(|event| event["type"] == "message_delta").unwrap();
    assert_eq!(delta["usage"]["cache_read_input_tokens"].as_u64().unwrap(), reused);
    let (_, health) = call(&h.app, "GET", "/healthz", None, &[]).await;
    let health: Value = serde_json::from_str(&health).unwrap();
    assert_eq!(health["stats"]["cached_tokens"].as_u64().unwrap(), reused);
}

#[tokio::test]
async fn rollback_points_mark_the_shared_prefix_boundaries() {
    let mock = MockConfig { rollback_points: true, ..mock_config() };
    let h = harness_with(replies(&["Ok."]), mock, ServiceConfig { thinking_override: Some(false), ..test_config() });
    let body = json!({
        "model": "m", "max_tokens": 4, "tools": weather_tool_anthropic(),
        "system": "You are a careful agent.",
        "messages": [{"role": "user", "content": "Weather in Paris?"}]
    });
    let (status, _) = post(&h.app, "/v1/messages", body).await;
    assert_eq!(status, StatusCode::OK);
    let stats = h.stats.lock().unwrap().clone();
    let points = stats.rollback_points[0].clone();
    let prompt = &stats.prompts[0];
    assert_eq!(points.len(), 2, "{points:?}");
    // The system/tools block ends where the first user message starts, and
    // the first user message ends before the generation prefix.
    let text = byte_level_tokenizer().decode(&prompt[..points[0]], false).unwrap();
    assert!(text.ends_with("You MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.\n"), "{text}");
    let user = byte_level_tokenizer().decode(&prompt[points[0]..points[1]], false).unwrap();
    assert_eq!(user, "<｜User｜>Weather in Paris?");
    let tail = byte_level_tokenizer().decode(&prompt[points[1]..], false).unwrap();
    assert_eq!(tail, "<｜Assistant｜></think>");
    // Backends without the capability never receive the field.
    let h = harness(&["Ok."]);
    let (status, _) = post(&h.app, "/v1/messages", json!({
        "model": "m", "max_tokens": 4, "system": "s",
        "messages": [{"role": "user", "content": "hi"}]
    }))
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(h.stats.lock().unwrap().rollback_points, vec![Vec::<usize>::new()]);
}

#[tokio::test]
async fn exact_rollback_and_retry_after_prefill() {
    let mock = MockConfig { rollback: Rollback::Exact, ..mock_config() };
    let h = harness_with(replies(&["A"]), mock, ServiceConfig { thinking_override: Some(false), ..test_config() });
    let body = json!({"model": "m", "max_tokens": 4, "messages": [{"role": "user", "content": "same"}]});
    let (_, first) = post(&h.app, "/v1/messages", body.clone()).await;
    let (_, second) = post(&h.app, "/v1/messages", body).await;
    let first: Value = serde_json::from_str(&first).unwrap();
    let second: Value = serde_json::from_str(&second).unwrap();
    assert_eq!(first["usage"]["cache_read_input_tokens"], 0);
    let prompt = first["usage"]["input_tokens"].as_u64().unwrap();
    // Identical retry: everything but the last prompt token is reused.
    assert_eq!(second["usage"]["cache_read_input_tokens"].as_u64().unwrap(), prompt - 1);
    assert_eq!(second["usage"]["input_tokens"].as_u64().unwrap(), 1);
    assert_eq!(h.stats.lock().unwrap().truncations, 1);
}

// ---------------------------------------------------------------------------
// DeepSeek-V4.1-Flash card

const V41_TOOL_CALL: &str = "\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"get_weather\">\n<｜DSML｜ parameter name=\"city\" string=\"true\">Paris</｜DSML｜ parameter>\n<｜DSML｜ parameter name=\"days\" string=\"false\">3</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>";

fn v41_harness(texts: &[&str]) -> Harness {
    harness_card(V41, replies(texts), mock_config(), test_config_for(V41))
}

fn effort_line(budget: u8) -> String {
    format!("Reasoning Effort: {budget} (range 1-100, the higher the value, the more thorough the reasoning)\n\n")
}

#[tokio::test]
async fn v41_prompt_renders_the_official_system_effort_and_dsml_turn() {
    let reply1 = format!("Need weather.</think>{V41_TOOL_CALL}");
    let h = v41_harness(&[&reply1, "Got it.</think>It is sunny."]);
    let first = json!({
        "model": "deepseek-v4.1-flash", "max_tokens": 256, "stream": true,
        "thinking": {"type": "enabled"}, "system": "You are helpful.",
        "tools": weather_tool_anthropic(),
        "messages": [{"role": "user", "content": "Weather in Paris?"}]
    });
    let (status, body) = post(&h.app, "/v1/messages", first.clone()).await;
    assert_eq!(status, StatusCode::OK);
    let prompt = byte_level_tokenizer().decode(&h.stats.lock().unwrap().prompts[0], false).unwrap();
    // encoding.py: BOS, <｜System｜>, the effort line (default high = 75), the
    // system text, the V4.1 tool block, the user turn and the thinking header.
    assert!(prompt.starts_with(&format!("{}{}{}You are helpful.\n\n## Tools\n\n", dsv41::BOS, dsv41::SYSTEM, effort_line(75))), "{prompt}");
    assert!(prompt.contains("\"<｜DSML｜ calls>\" block like the following"));
    assert!(prompt.contains(r#"{"name": "get_weather", "description": "Weather for a city", "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}, "required": ["city"]}}"#));
    assert!(prompt.ends_with("<｜User｜>Weather in Paris?<｜Assistant｜><think>"));
    let events = anthropic_transcript(&body);
    let tool_start = events.iter().find(|e| e["type"] == "content_block_start" && e["content_block"]["type"] == "tool_use").unwrap();
    let tool_id = tool_start["content_block"]["id"].as_str().unwrap().to_string();
    let json_delta = events.iter().find(|e| e["delta"]["type"] == "input_json_delta").unwrap();
    let input: Value = serde_json::from_str(json_delta["delta"]["partial_json"].as_str().unwrap()).unwrap();
    assert_eq!(input, json!({"city": "Paris", "days": 3}));
    assert_eq!(events.iter().find(|e| e["type"] == "message_delta").unwrap()["delta"]["stop_reason"], "tool_use");

    // The echoed turn renders (and splices) as the model wrote it, so the
    // second request keeps the whole first turn.
    let mut second = first;
    second["stream"] = json!(false);
    second["messages"] = json!([
        {"role": "user", "content": "Weather in Paris?"},
        {"role": "assistant", "content": [
            {"type": "thinking", "thinking": "Need weather.", "signature": "msg_abc000001"},
            {"type": "tool_use", "id": tool_id, "name": "get_weather", "input": input}
        ]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": tool_id, "content": "sunny"}]}
    ]);
    let (status, body) = post(&h.app, "/v1/messages", second).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let stats = h.stats.lock().unwrap().clone();
    let first_history = stats.prompts[0].len() + tokens(&reply1).len();
    assert_eq!(stats.keeps, vec![0, first_history]);
    let rendered = byte_level_tokenizer().decode(&stats.prompts[1], false).unwrap();
    assert!(rendered.ends_with(&format!("Need weather.</think>{V41_TOOL_CALL}<｜end▁of▁sentence｜><｜User｜><tool_result>sunny</tool_result><｜Assistant｜><think>")), "{rendered}");
    let message: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(message["content"][1], json!({"type": "text", "text": "It is sunny."}));
}

#[tokio::test]
async fn v41_effort_follows_the_request_the_default_and_the_cap() {
    let run = |config: ServiceConfig, effort: Option<&'static str>| async move {
        let h = harness_card(V41, replies(&["ok</think>Hi."]), mock_config(), config);
        let mut body = json!({"model": "m", "max_tokens": 8, "thinking": {"type": "enabled"},
            "messages": [{"role": "user", "content": "Hi"}]});
        if let Some(effort) = effort {
            body["output_config"] = json!({"effort": effort});
        }
        let (status, _) = post(&h.app, "/v1/messages", body).await;
        assert_eq!(status, StatusCode::OK);
        byte_level_tokenizer().decode(&h.stats.lock().unwrap().prompts[0], false).unwrap()
    };
    let starts = |prompt: &str, budget: u8| prompt.starts_with(&format!("{}{}{}", dsv41::BOS, dsv41::SYSTEM, effort_line(budget)));
    // No effort: the official default (high = 75); Claude Code's "high" = 75;
    // "medium" maps like deepseek-recipe (75); "max" = 100; "low" = 50.
    assert!(starts(&run(test_config_for(V41), None).await, 75));
    assert!(starts(&run(test_config_for(V41), Some("high")).await, 75));
    assert!(starts(&run(test_config_for(V41), Some("medium")).await, 75));
    assert!(starts(&run(test_config_for(V41), Some("max")).await, 100));
    assert!(starts(&run(test_config_for(V41), Some("low")).await, 50));
    // MIRAGE_REASONING_EFFORT_CAP=low caps every request at 50; a numeric
    // default below the cap stays.
    let capped = ServiceConfig { effort_cap: V41.parse_effort("low"), ..test_config_for(V41) };
    assert!(starts(&run(capped.clone(), Some("max")).await, 50));
    assert!(starts(&run(capped, None).await, 50));
    let low_default = ServiceConfig { default_effort: Effort(30), effort_cap: V41.parse_effort("low"), ..test_config_for(V41) };
    assert!(starts(&run(low_default, None).await, 30));
    // Chat mode renders no effort and no <｜System｜> without a system prompt.
    let h = v41_harness(&["Hi."]);
    post(&h.app, "/v1/messages", json!({"model": "m", "max_tokens": 8, "thinking": {"type": "disabled"},
        "messages": [{"role": "user", "content": "Hi"}]})).await;
    let prompt = byte_level_tokenizer().decode(&h.stats.lock().unwrap().prompts[0], false).unwrap();
    assert_eq!(prompt, format!("{}<｜User｜>Hi<｜Assistant｜></think>", dsv41::BOS));
}

#[tokio::test]
async fn v41_chat_mid_conversation_system_messages_render_with_the_system_token() {
    let h = v41_harness(&["Done."]);
    let (status, body) = post(&h.app, "/v1/chat/completions", json!({
        "model": "m", "max_tokens": 8, "reasoning_effort": "none",
        "messages": [
            {"role": "system", "content": "Base."},
            {"role": "user", "content": "Start."},
            {"role": "assistant", "content": "Started."},
            {"role": "system", "content": "Now review."},
            {"role": "user", "content": "Go."}
        ]
    })).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let prompt = byte_level_tokenizer().decode(&h.stats.lock().unwrap().prompts[0], false).unwrap();
    assert_eq!(prompt, format!(
        "{}<｜System｜>Base.<｜User｜>Start.<｜Assistant｜></think>Started.<｜end▁of▁sentence｜><｜System｜>Now review.<｜User｜>Go.<｜Assistant｜></think>",
        dsv41::BOS
    ));
}

#[tokio::test]
async fn v41_responses_codex_round_trip_and_echoed_edit_defaults_splice() {
    let call = "Listing.</think>\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"exec_command\">\n<｜DSML｜ parameter name=\"cmd\" string=\"true\">ls -la</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>";
    let h = v41_harness(&[call, "Seen.</think>Found a.txt."]);
    let tools = json!([{"type": "function", "name": "exec_command", "description": "Run a command",
        "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}, "required": ["cmd"]}, "strict": false}]);
    let user = json!({"type": "message", "role": "user", "content": [{"type": "input_text", "text": "list files"}]});
    let first = json!({"model": "deepseek-v4.1-flash", "instructions": "You are Codex.", "input": [user.clone()],
        "tools": tools, "reasoning": {"effort": "low"}, "store": false, "stream": true, "prompt_cache_key": "c1"});
    let (status, body) = post(&h.app, "/v1/responses", first.clone()).await;
    assert_eq!(status, StatusCode::OK);
    let events = json_events(&body);
    let item = events.iter().find(|e| e["type"] == "response.output_item.done" && e["item"]["type"] == "function_call").unwrap();
    assert_eq!(item["item"]["name"], "exec_command");
    assert_eq!(serde_json::from_str::<Value>(item["item"]["arguments"].as_str().unwrap()).unwrap(), json!({"cmd": "ls -la"}));
    let reasoning = events.iter().find(|e| e["type"] == "response.output_item.done" && e["item"]["type"] == "reasoning").unwrap();
    let mut second = first;
    second["input"] = json!([user, reasoning["item"], item["item"],
        {"type": "function_call_output", "call_id": item["item"]["call_id"], "output": "a.txt"}]);
    let (status, _) = post(&h.app, "/v1/responses", second).await;
    assert_eq!(status, StatusCode::OK);
    let stats = h.stats.lock().unwrap().clone();
    assert_eq!(stats.keeps[1], stats.prompts[0].len() + tokens(call).len(), "the whole first turn is kept");
    let first_prompt = byte_level_tokenizer().decode(&stats.prompts[0], false).unwrap();
    assert!(first_prompt.starts_with(&format!("{}{}{}You are Codex.\n\n## Tools", dsv41::BOS, dsv41::SYSTEM, effort_line(50))));
    // The tool schema is the caller's function object without "strict".
    assert!(first_prompt.contains(r#"{"name": "exec_command", "description": "Run a command", "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}, "required": ["cmd"]}}"#));

    // Claude Code echoes Edit calls with "replace_all": false first; the V4.1
    // canonical key still splices the generated turn.
    let edit = "Fix it.</think>\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"Edit\">\n<｜DSML｜ parameter name=\"file_path\" string=\"true\">calc/stats.py</｜DSML｜ parameter>\n<｜DSML｜ parameter name=\"old_string\" string=\"true\">n - 1</｜DSML｜ parameter>\n<｜DSML｜ parameter name=\"new_string\" string=\"true\">n</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>";
    let h = v41_harness(&[edit, "Done.</think>Fixed."]);
    let first = json!({"model": "m", "max_tokens": 1024, "thinking": {"type": "enabled"}, "tools": edit_tool_anthropic(),
        "messages": [{"role": "user", "content": "Fix the off-by-one."}]});
    let (_, body) = post(&h.app, "/v1/messages", first.clone()).await;
    let message: Value = serde_json::from_str(&body).unwrap();
    let call = message["content"][1].clone();
    let mut input = serde_json::Map::new();
    input.insert("replace_all".into(), json!(false));
    for (key, value) in call["input"].as_object().unwrap() {
        input.insert(key.clone(), value.clone());
    }
    let mut second = first;
    second["messages"] = json!([
        {"role": "user", "content": "Fix the off-by-one."},
        {"role": "assistant", "content": [message["content"][0].clone(),
            {"type": "tool_use", "id": call["id"], "name": "Edit", "input": Value::Object(input)}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": call["id"], "content": "ok"}]}
    ]);
    let (status, body) = post(&h.app, "/v1/messages", second).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let stats = h.stats.lock().unwrap().clone();
    assert_eq!(stats.keeps, vec![0, stats.prompts[0].len() + tokens(edit).len()]);
}

#[tokio::test]
async fn v41_backend_profile_rolls_back_to_checkpoints_and_serves_the_aux_slot() {
    // The mock with the target v41_serve readiness: main slot 1M + 3 side
    // slots of 131072, exact rollback with checkpoints, rollback points.
    let mut backend = mock::profile("v41-serve", V41).unwrap();
    backend.vocab_size = 512;
    let config = ServiceConfig { thinking_override: Some(false), ..test_config_for(V41) };
    let h = harness_card(V41, replies(&["A.", "B.", "C.", "D."]), backend, config);
    let health: Value = serde_json::from_str(&call(&h.app, "GET", "/healthz", None, &[]).await.1).unwrap();
    assert_eq!(health["frontend"], "deepseek-v4.1");
    assert_eq!(health["rollback"], "exact");
    assert_eq!(health["prefill_chunk"], 32_768);
    assert_eq!(health["max_positions"], 1_048_576);
    let body = json!({"model": "m", "max_tokens": 4, "system": "You are a careful agent.", "tools": weather_tool_anthropic(),
        "messages": [{"role": "user", "content": "Weather in Paris?"}]});
    post(&h.app, "/v1/messages", body.clone()).await;
    // The system/tools block and the first user message are rollback points.
    let stats = h.stats.lock().unwrap().clone();
    let points = stats.rollback_points[0].clone();
    assert_eq!(points.len(), 2, "{points:?}");
    let head = byte_level_tokenizer().decode(&stats.prompts[0][..points[0]], false).unwrap();
    assert!(head.ends_with("to invoke tool calls.\n"), "{head}");
    // A different first user message restores the shared system/tools
    // checkpoint and replays nothing.
    let mut other = body.clone();
    other["messages"] = json!([{"role": "user", "content": "Weather in Rome?"}]);
    let (_, reply) = post(&h.app, "/v1/messages", other).await;
    let reply: Value = serde_json::from_str(&reply).unwrap();
    assert_eq!(reply["usage"]["cache_read_input_tokens"].as_u64().unwrap() as usize, points[0]);
    assert_eq!(h.stats.lock().unwrap().restores.last().map(|r| r.2), Some(points[0]));
    // A side request (Claude Code's auxiliary class) takes the small slot.
    let side = json!({"model": "m", "max_tokens": 4, "messages": [{"role": "user", "content": "Title for this chat?"}]});
    let (status, _) = call(&h.app, "POST", "/v1/messages", Some(side), &[("x-claude-code-request-class", "auxiliary")]).await;
    assert_eq!(status, StatusCode::OK);
    let health: Value = serde_json::from_str(&call(&h.app, "GET", "/healthz", None, &[]).await.1).unwrap();
    assert!(health["slots"][1]["tokens"].as_u64().unwrap() > 0, "{health}");
    assert!(health["slots"][0]["tokens"].as_u64().unwrap() > points[0] as u64);
}

#[tokio::test]
async fn v41_memory_floor_refuses_new_work_as_overloaded() {
    let config = ServiceConfig { mem_floor: Some(u64::MAX), ..test_config_for(V41) };
    let h = harness_card(V41, replies(&["x"]), mock_config(), config);
    let (status, body) = post(&h.app, "/v1/messages", json!({"model": "m", "max_tokens": 4,
        "messages": [{"role": "user", "content": "hi"}]})).await;
    if mirage_model_server::v4_service::mem_available().is_none() {
        return; // no /proc/meminfo on this host
    }
    assert_eq!(status.as_u16(), 529, "{body}");
    assert!(body.contains("overloaded_error"));
    let (status, _) = post(&h.app, "/v1/responses", json!({"model": "m", "input": "hi"})).await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    assert!(h.stats.lock().unwrap().requests == 0, "nothing reached the backend");
}

#[tokio::test]
async fn request_log_carries_the_service_clock_ttft() {
    // Prefill 20 ms per token (8 prompt tokens or so), decode 30 ms per token: the first token arrives after the
    // prefill plus one decode step, the first streamed content event right after it.
    let log = Arc::new(Mutex::new(Vec::new()));
    let config = ServiceConfig { log_capture: Some(log.clone()), ..test_config() };
    let mock = MockConfig {
        prefill_delay: Duration::from_millis(20),
        decode_delay: Duration::from_millis(30),
        ..mock_config()
    };
    let h = harness_with(replies(&["Hi there, a short reply."]), mock, config);
    let field = |line: &str, key: &str| -> Option<u64> {
        line.split(' ').find_map(|token| token.strip_prefix(key)).and_then(|value| value.parse().ok())
    };
    for stream in [true, false] {
        let request = json!({"model": "m", "max_tokens": 16, "stream": stream,
            "messages": [{"role": "user", "content": "hi"}]});
        let (status, _) = post(&h.app, "/v1/messages", request).await;
        assert_eq!(status, StatusCode::OK);
        let line = log.lock().unwrap().last().cloned().unwrap();
        let prefill = field(&line, "prefill_ms=").unwrap();
        let first = field(&line, "first_token_ms=").unwrap_or_else(|| panic!("{line}"));
        let decode1 = field(&line, "decode1_ms=").unwrap_or_else(|| panic!("{line}"));
        let total = field(&line, "total_ms=").unwrap();
        let tokenize = field(&line, "tokenize_ms=").unwrap_or_else(|| panic!("{line}"));
        assert!(field(&line, "parse_ms=").is_some(), "{line}");
        assert!(first >= prefill && first <= total && tokenize <= first, "{line}");
        assert!(decode1 <= first, "{line}");
        if stream {
            let emit = field(&line, "emit_ms=").unwrap_or_else(|| panic!("{line}"));
            assert!(emit >= first && emit <= total, "{line}");
        } else {
            assert!(line.contains(" emit_ms=- "), "non-streaming responses emit at the end: {line}");
        }
        assert!(routing(&line).ends_with(" class=main ok"), "{line}");
    }
}

#[tokio::test]
async fn expert_store_statistics_reach_the_request_log_and_healthz() {
    let log = Arc::new(Mutex::new(Vec::new()));
    let config = ServiceConfig { log_capture: Some(log.clone()), ..test_config() };
    let h = harness_with(replies(&["Hi there."]), MockConfig { expert_stats: true, ..mock_config() }, config);
    let health: Value = serde_json::from_str(&call(&h.app, "GET", "/healthz", None, &[]).await.1).unwrap();
    assert!(health["expert_store"].is_null(), "no statistics before the first request: {health}");
    let request = json!({"model": "m", "max_tokens": 64, "messages": [{"role": "user", "content": "hi"}]});
    let (status, body) = post(&h.app, "/v1/messages", request).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let id = serde_json::from_str::<Value>(&body).unwrap()["id"].as_str().unwrap().to_string();
    let line = log.lock().unwrap().iter().find(|line| line.contains(&id)).cloned().unwrap();
    let generated: u64 = line.split(" generated=").nth(1).unwrap().split(' ').next().unwrap().parse().unwrap();
    // One summary token per rank, after `class=` and before the outcome.
    let tokens = expert_stats::log_tokens(&mock::expert_stats(generated, generated)).unwrap();
    assert!(routing(&line).ends_with(&format!(" class=main {tokens} ok")), "{line}");
    assert!(tokens.starts_with(&format!("xs0=d:{}/", 120 * generated)) && tokens.contains(" xs1=d:"), "{tokens}");
    // /healthz keeps the backend's latest totals and the last request.
    let health: Value = serde_json::from_str(&call(&h.app, "GET", "/healthz", None, &[]).await.1).unwrap();
    assert_eq!(health["expert_store"]["total"][1]["decode"]["misses"], generated, "{health}");
    assert_eq!(health["expert_store"]["last_request"][0]["decode"]["lookups"], 120 * generated, "{health}");
    // A second request: totals accumulate, the request part does not.
    let request = json!({"model": "m", "max_tokens": 64, "messages": [{"role": "user", "content": "hi again"}]});
    let (status, body) = post(&h.app, "/v1/messages", request).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let health: Value = serde_json::from_str(&call(&h.app, "GET", "/healthz", None, &[]).await.1).unwrap();
    let total = health["expert_store"]["total"][0]["decode"]["misses"].as_u64().unwrap();
    let last = health["expert_store"]["last_request"][0]["decode"]["misses"].as_u64().unwrap();
    assert_eq!(total, generated + last, "{health}");
}

#[tokio::test]
async fn v41_side_requests_share_the_main_slot_only_when_they_extend_it() {
    // The target v41_serve readiness: main slot 1M + 3 side slots, exact rollback with checkpoints.
    let mut backend = mock::profile("v41-serve", V41).unwrap();
    backend.vocab_size = 512;
    let log = Arc::new(Mutex::new(Vec::new()));
    let config = ServiceConfig {
        thinking_override: Some(false),
        log_capture: Some(log.clone()),
        ..test_config_for(V41)
    };
    let h = harness_card(V41, replies(&["A.", "Ask about Rome.", "Rome: sunny.", "Weather chat"]), backend, config);
    let aux = [("x-claude-code-request-class", "auxiliary")];
    let line = |id: &str| -> String {
        log.lock().unwrap().iter().find(|line| line.contains(id)).cloned().unwrap_or_else(|| panic!("no log line for {id}"))
    };
    let id_of = |body: &str| -> String { serde_json::from_str::<Value>(body).unwrap()["id"].as_str().unwrap().to_string() };
    let main_slot = |health: &Value| health["slots"][0]["tokens"].as_u64().unwrap();
    let base = json!({"model": "m", "max_tokens": 16, "system": "You are a careful agent.", "tools": weather_tool_anthropic()});
    let with = |messages: Value| {
        let mut body = base.clone();
        body["messages"] = messages;
        body
    };
    let first = json!([{"role": "user", "content": "Weather in Paris?"}]);
    let (status, body) = post(&h.app, "/v1/messages", with(first.clone())).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert!(routing(&line(&id_of(&body))).contains(" slot=0 class=main ok"), "{}", line(&id_of(&body)));
    let health: Value = serde_json::from_str(&call(&h.app, "GET", "/healthz", None, &[]).await.1).unwrap();
    let history = main_slot(&health);
    assert_eq!(health["slots"][0]["main"], true, "{health}");

    // A prompt suggestion (the conversation plus one message) extends the main
    // history: it shares the main slot, and nothing goes to the side slot.
    let suggestion = json!([{"role": "user", "content": "Weather in Paris?"}, {"role": "assistant", "content": "A."},
                            {"role": "user", "content": "Suggest my next prompt."}]);
    let (status, body) = call(&h.app, "POST", "/v1/messages", Some(with(suggestion)), &aux).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let reply: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(reply["usage"]["cache_read_input_tokens"].as_u64().unwrap(), history, "reuses all of it");
    assert!(routing(&line(&id_of(&body))).contains(" slot=0 class=aux ok"), "{}", line(&id_of(&body)));
    let health: Value = serde_json::from_str(&call(&h.app, "GET", "/healthz", None, &[]).await.1).unwrap();
    assert_eq!(health["slots"][1]["tokens"], 0, "{health}");

    // The conversation's next turn rolls the suggestion back and keeps its
    // history (restoring the checkpoint at its last prompt and replaying the
    // few tokens after it).
    let next = json!([{"role": "user", "content": "Weather in Paris?"}, {"role": "assistant", "content": "A."},
                      {"role": "user", "content": "And Rome?"}]);
    let (status, body) = post(&h.app, "/v1/messages", with(next)).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let entry = line(&id_of(&body));
    assert!(routing(&entry).contains(" slot=0 class=main ok"), "{entry}");
    let kept: u64 = entry.split(" kept=").nth(1).unwrap().split(' ').next().unwrap().parse().unwrap();
    assert!(kept >= history, "{entry} (history {history})");
    let reply: Value = serde_json::from_str(&body).unwrap();
    assert!(reply["usage"]["cache_read_input_tokens"].as_u64().unwrap() + 16 >= history, "{reply}");

    // An unrelated side request (a title) runs in the side slot.
    let title = json!({"model": "m", "max_tokens": 8, "messages": [{"role": "user", "content": "Title for this chat?"}]});
    let (status, body) = call(&h.app, "POST", "/v1/messages", Some(title), &aux).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert!(routing(&line(&id_of(&body))).contains(" slot=1 class=aux ok"), "{}", line(&id_of(&body)));
    let health: Value = serde_json::from_str(&call(&h.app, "GET", "/healthz", None, &[]).await.1).unwrap();
    assert!(health["slots"][1]["tokens"].as_u64().unwrap() > 0 && health["slots"][1]["main"] == false, "{health}");
    assert_eq!(health["slots"][0]["main"], true, "{health}");
}

#[tokio::test]
async fn v41_subagents_get_their_own_side_slots() {
    // The target v41_serve readiness: main + 3 side slots, exact rollback with
    // checkpoints. Claude Code's Task tool runs three subagents; each keeps
    // its own side slot across turns and the main conversation keeps slot 0.
    let mut backend = mock::profile("v41-serve", V41).unwrap();
    backend.vocab_size = 512;
    let log = Arc::new(Mutex::new(Vec::new()));
    let config = ServiceConfig {
        thinking_override: Some(false),
        log_capture: Some(log.clone()),
        ..test_config_for(V41)
    };
    let h = harness_card(V41, replies(&["Spawning.", "A1.", "B1.", "C1.", "B2.", "Done."]), backend, config);
    let line = |id: &str| -> String {
        log.lock().unwrap().iter().find(|line| line.contains(id)).cloned().unwrap_or_else(|| panic!("no log line for {id}"))
    };
    let id_of = |body: &str| -> String { serde_json::from_str::<Value>(body).unwrap()["id"].as_str().unwrap().to_string() };
    let health = || async { serde_json::from_str::<Value>(&call(&h.app, "GET", "/healthz", None, &[]).await.1).unwrap() };
    let main = |messages: Value| json!({"model": "m", "max_tokens": 16, "system": "You are a careful agent.",
        "tools": weather_tool_anthropic(), "messages": messages});
    let sub = |messages: Value| json!({"model": "m", "max_tokens": 16, "system": "You are a subagent. Do the task.",
        "tools": weather_tool_anthropic(), "messages": messages});
    let agent_headers = |id: &'static str| {
        [("x-claude-code-agent-id", id), ("x-claude-code-request-class", "subagent"),
         ("x-claude-code-agent-type", "general-purpose")]
    };

    let first = json!([{"role": "user", "content": "Check the weather in three cities."}]);
    let (status, body) = post(&h.app, "/v1/messages", main(first)).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert!(routing(&line(&id_of(&body))).contains(" slot=0 class=main ok"), "{}", line(&id_of(&body)));
    let main_history = health().await["slots"][0]["tokens"].as_u64().unwrap();

    for (slot, (id, city)) in [("agent-a", "Paris"), ("agent-b", "Rome"), ("agent-c", "Oslo")].into_iter().enumerate() {
        let task = json!([{"role": "user", "content": format!("Weather in {city}?")}]);
        let (status, body) = call(&h.app, "POST", "/v1/messages", Some(sub(task)), &agent_headers(id)).await;
        assert_eq!(status, StatusCode::OK, "{body}");
        let entry = line(&id_of(&body));
        assert!(routing(&entry).contains(&format!(" slot={} class=agent ok", slot + 1)), "{entry}");
    }
    let snapshot = health().await;
    for (slot, id) in [(1, "agent-a"), (2, "agent-b"), (3, "agent-c")] {
        assert_eq!(snapshot["slots"][slot]["agent"], id, "{snapshot}");
        assert_eq!(snapshot["slots"][slot]["main"], false, "{snapshot}");
    }
    assert_eq!(snapshot["slots"][0]["main"], true, "{snapshot}");
    assert_eq!(snapshot["slots"][0]["tokens"].as_u64().unwrap(), main_history, "main slot untouched: {snapshot}");

    // agent-b's second turn continues in its own slot with all of its history.
    let b_history = snapshot["slots"][2]["tokens"].as_u64().unwrap();
    let turn = json!([{"role": "user", "content": "Weather in Rome?"}, {"role": "assistant", "content": "B1."},
                      {"role": "user", "content": "And tomorrow?"}]);
    let (status, body) = call(&h.app, "POST", "/v1/messages", Some(sub(turn)), &agent_headers("agent-b")).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let entry = line(&id_of(&body));
    assert!(routing(&entry).contains(" slot=2 class=agent ok"), "{entry}");
    let kept: u64 = entry.split(" kept=").nth(1).unwrap().split(' ').next().unwrap().parse().unwrap();
    assert!(kept >= b_history, "{entry} (history {b_history})");

    // The main conversation resumes in slot 0 with all of its history.
    let resume = json!([{"role": "user", "content": "Check the weather in three cities."},
                        {"role": "assistant", "content": "Spawning."},
                        {"role": "user", "content": "Summarize the three reports."}]);
    let (status, body) = post(&h.app, "/v1/messages", main(resume)).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let entry = line(&id_of(&body));
    assert!(routing(&entry).contains(" slot=0 class=main ok"), "{entry}");
    let kept: u64 = entry.split(" kept=").nth(1).unwrap().split(' ').next().unwrap().parse().unwrap();
    assert!(kept >= main_history, "{entry} (history {main_history})");
}

#[tokio::test]
async fn v41_new_subagents_fork_from_a_sibling_sharing_their_system_prompt() {
    // The target v41_serve readiness (main + 3 side slots, checkpoints, fork):
    // subagents of one type share a long system/tools block; the first runs
    // cold, the next ones start their side slot from its shared-prefix
    // checkpoint (a fork), so their first turn reuses the whole block.
    let mut backend = mock::profile("v41-serve", V41).unwrap();
    backend.vocab_size = 512;
    let log = Arc::new(Mutex::new(Vec::new()));
    let config = ServiceConfig { thinking_override: Some(false), log_capture: Some(log.clone()), ..test_config_for(V41) };
    let h = harness_card(V41, replies(&["A1.", "B1.", "C1."]), backend, config);
    let health: Value = serde_json::from_str(&call(&h.app, "GET", "/healthz", None, &[]).await.1).unwrap();
    assert_eq!(health["fork"], true, "{health}");
    let system = format!("You are a careful subagent. {}", "Follow the instructions exactly. ".repeat(60));
    let sub = |task: &str| json!({"model": "m", "max_tokens": 16, "system": system.clone(), "tools": weather_tool_anthropic(),
        "messages": [{"role": "user", "content": task}]});
    let mut cached = Vec::new();
    for (id, task) in [("agent-a", "Weather in Paris?"), ("agent-b", "Weather in Rome?"), ("agent-c", "Weather in Oslo?")] {
        let headers = [("x-claude-code-agent-id", id), ("x-claude-code-request-class", "subagent")];
        let (status, body) = call(&h.app, "POST", "/v1/messages", Some(sub(task)), &headers).await;
        assert_eq!(status, StatusCode::OK, "{body}");
        let reply: Value = serde_json::from_str(&body).unwrap();
        cached.push(reply["usage"]["cache_read_input_tokens"].as_u64().unwrap());
    }
    let block = h.stats.lock().unwrap().rollback_points[0][0] as u64;
    assert!(block > 1024, "the shared block is long enough to fork: {block}");
    assert_eq!(cached, vec![0, block, block], "b and c reuse the shared block");
    let forks = h.stats.lock().unwrap().forks.clone();
    assert_eq!(forks.iter().map(|f| (f.0, f.1)).collect::<Vec<_>>(), vec![(2, 1), (3, 1)], "{forks:?}");
    let health: Value = serde_json::from_str(&call(&h.app, "GET", "/healthz", None, &[]).await.1).unwrap();
    assert_eq!(health["stats"]["forks"], 2, "{health}");
    assert_eq!(health["stats"]["desyncs"], 0, "{health}");
}

#[tokio::test]
async fn abandoned_requests_are_logged_with_their_slot() {
    let long = format!("Thinking.</think>{}", "word ".repeat(400));
    let mock = MockConfig { decode_delay: Duration::from_millis(3), ..mock_config() };
    let log = Arc::new(Mutex::new(Vec::new()));
    let h = harness_with(replies(&[&long]), mock, ServiceConfig { log_capture: Some(log.clone()), ..test_config() });
    let request = Request::post("/v1/messages")
        .header("content-type", "application/json")
        .body(Body::from(json!({
            "model": "m", "max_tokens": 4000, "stream": true,
            "messages": [{"role": "user", "content": "Write a lot"}]
        }).to_string()))
        .unwrap();
    let response = h.app.clone().oneshot(request).await.unwrap();
    let mut body = response.into_body().into_data_stream();
    let mut seen = String::new();
    while let Some(chunk) = body.next().await {
        seen.push_str(std::str::from_utf8(&chunk.unwrap()).unwrap());
        if seen.matches("text_delta").count() >= 5 {
            break;
        }
    }
    drop(body);
    let lines = log.lock().unwrap().clone();
    assert_eq!(lines.len(), 1, "{lines:?}");
    assert!(routing(&lines[0]).contains(" slot=0 class=main cancelled: client disconnected"), "{}", lines[0]);
}

#[tokio::test]
async fn v41_a_side_request_sharing_only_the_system_block_of_a_longer_conversation_uses_the_side_slot() {
    // Reuse (the shared system/tools block) is smaller than the main history it would evict (a long first user
    // message), so it runs in the side slot; the next such side request reuses that slot's copy of the block.
    let mut backend = mock::profile("v41-serve", V41).unwrap();
    backend.vocab_size = 512;
    let log = Arc::new(Mutex::new(Vec::new()));
    let config = ServiceConfig { thinking_override: Some(false), log_capture: Some(log.clone()), ..test_config_for(V41) };
    let h = harness_card(V41, replies(&["A.", "B.", "C.", "D."]), backend, config);
    let aux = [("x-claude-code-request-class", "auxiliary")];
    let line = |body: &str| -> String {
        let id = serde_json::from_str::<Value>(body).unwrap()["id"].as_str().unwrap().to_string();
        log.lock().unwrap().iter().find(|line| line.contains(&id)).cloned().unwrap()
    };
    let base = json!({"model": "m", "max_tokens": 16, "system": "You are a careful agent.", "tools": weather_tool_anthropic()});
    let with = |user: &str| {
        let mut body = base.clone();
        body["messages"] = json!([{"role": "user", "content": user}]);
        body
    };
    let long = "Please list the Paris weather for every day of the week. ".repeat(60);
    let (status, body) = post(&h.app, "/v1/messages", with(&long)).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let health: Value = serde_json::from_str(&call(&h.app, "GET", "/healthz", None, &[]).await.1).unwrap();
    let history = health["slots"][0]["tokens"].as_u64().unwrap();

    let (status, body) = call(&h.app, "POST", "/v1/messages", Some(with("Classify: is this about weather?")), &aux).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert!(routing(&line(&body)).contains(" slot=1 class=aux ok"), "{}", line(&body));
    let first: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(first["usage"]["cache_read_input_tokens"], 0, "the side slot was empty");
    let (status, body) = call(&h.app, "POST", "/v1/messages", Some(with("Classify: is this about travel?")), &aux).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert!(routing(&line(&body)).contains(" slot=1 class=aux ok"), "{}", line(&body));
    let second: Value = serde_json::from_str(&body).unwrap();
    assert!(second["usage"]["cache_read_input_tokens"].as_u64().unwrap() > 100, "reuses its system block: {second}");

    let health: Value = serde_json::from_str(&call(&h.app, "GET", "/healthz", None, &[]).await.1).unwrap();
    assert_eq!(health["slots"][0]["tokens"].as_u64().unwrap(), history, "{health}");
    assert_eq!(health["slots"][0]["main"], true, "{health}");
}

#[tokio::test]
async fn authentication_and_memory_guard_reject_before_body_polling() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    for config in [
        ServiceConfig { api_key: Some("secret".into()), ..test_config() },
        ServiceConfig { mem_floor: Some(u64::MAX), ..test_config() },
    ] {
        let auth = config.api_key.is_some();
        let h = harness_with(replies(&["ok"]), mock_config(), config);
        for path in ["/v1/messages", "/v1/chat/completions", "/v1/responses", "/v1/messages/count_tokens"] {
            let polls = Arc::new(AtomicUsize::new(0));
            let counter = polls.clone();
            let body = Body::from_stream(async_stream::stream! {
                counter.fetch_add(1, Ordering::SeqCst);
                yield Ok::<_, std::io::Error>(axum::body::Bytes::from_static(b"{}"));
            });
            let response = h.app.clone().oneshot(Request::post(path).body(body).unwrap()).await.unwrap();
            assert_eq!(polls.load(Ordering::SeqCst), 0, "{path}");
            if auth { assert_eq!(response.status(), StatusCode::UNAUTHORIZED); }
            else { assert!(matches!(response.status().as_u16(), 529 | 503)); }
        }
    }
}

#[tokio::test]
async fn preprocessing_errors_and_context_refusals_return_all_capacity() {
    let h = harness_with(replies(&["ok"]), MockConfig { slots: vec![128], ..mock_config() }, test_config());
    for path in ["/v1/messages", "/v1/chat/completions", "/v1/responses", "/v1/messages/count_tokens"] {
        let response = h.app.clone().oneshot(Request::post(path).body(Body::from("{")).unwrap()).await.unwrap();
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        if !path.ends_with("count_tokens") {
            let body = if path == "/v1/responses" { json!({"model":"m", "input":"x".repeat(256)}) } else { json!({"model":"m", "max_tokens":1, "messages":[{"role":"user", "content":"x".repeat(256)}]}) };
            let (status, _) = post(&h.app, path, body).await;
            assert_eq!(status, StatusCode::BAD_REQUEST);
        }
        let (status, _) = post(&h.app, "/v1/messages", json!({"model":"m", "max_tokens":1, "messages":[{"role":"user", "content":"hi"}]})).await;
        assert_eq!(status, StatusCode::OK, "capacity recovered after {path}");
        let reservations: Vec<_> = (0..h.service.engine().admission_capacity())
            .map(|_| h.service.engine().try_reserve().unwrap()).collect();
        drop(reservations);
    }
}

/// The value of `key` (e.g. "cached=") in a request log line.
fn log_field<'a>(line: &'a str, key: &str) -> &'a str {
    line.split(' ')
        .find_map(|token| token.strip_prefix(key))
        .unwrap_or_else(|| panic!("no {key} in {line}"))
}

fn splice_fields(line: &str) -> (&str, &str, &str) {
    (log_field(line, "spliced="), log_field(line, "splice_missed="), log_field(line, "splice_first_miss="))
}

/// Turn 1 (a tool call), unrelated traffic that also records a turn, then
/// turn 2 sending turn 1 back. Returns the log line of turn 2 and whether its
/// prompt continues turn 1's committed history (prompt + generated tokens).
async fn spliced_second_turn(budget: usize) -> (String, bool) {
    let reply1 = format!("\nNeed weather.\n</think>{TOOL_CALL}");
    let log = Arc::new(Mutex::new(Vec::new()));
    let config = ServiceConfig { splice_budget: budget, log_capture: Some(log.clone()), ..test_config() };
    let h = harness_with(replies(&[&reply1, "Other.</think>Unrelated.", "Ok.</think>Sunny."]), mock_config(), config);
    let first = json!({
        "model": "deepseek-v4-flash", "max_tokens": 256,
        "thinking": {"type": "enabled"}, "tools": weather_tool_anthropic(),
        "messages": [{"role": "user", "content": "Weather in Paris?"}]
    });
    let (_, body) = post(&h.app, "/v1/messages", first.clone()).await;
    let message: Value = serde_json::from_str(&body).unwrap();
    let line = log.lock().unwrap().last().cloned().unwrap();
    assert_eq!(splice_fields(&line), ("0", "0", "-"), "a first turn has no assistant turns: {line}");
    let other = json!({"model": "m", "max_tokens": 64, "thinking": {"type": "enabled"},
        "messages": [{"role": "user", "content": "Something else"}]});
    assert_eq!(post(&h.app, "/v1/messages", other).await.0, StatusCode::OK);
    let mut second = first;
    second["messages"] = json!([
        {"role": "user", "content": "Weather in Paris?"},
        {"role": "assistant", "content": message["content"]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": message["content"][1]["id"], "content": "sunny"}]}
    ]);
    assert_eq!(post(&h.app, "/v1/messages", second).await.0, StatusCode::OK);
    let line = log.lock().unwrap().last().cloned().unwrap();
    let stats = h.stats.lock().unwrap().clone();
    let mut history = stats.prompts[0].clone();
    history.extend(tokens(&reply1));
    history.push(1); // EOS
    (line, stats.prompts[2].starts_with(&history))
}

#[tokio::test]
async fn request_log_counts_spliced_and_missed_assistant_turns() {
    // The store holds the turn: it is spliced, so turn 2's prompt continues
    // the generated tokens, other traffic in between notwithstanding.
    let (line, continues) = spliced_second_turn(mirage_model_server::splice::DEFAULT_BUDGET_BYTES).await;
    assert_eq!(splice_fields(&line), ("1", "0", "-"), "{line}");
    assert!(continues);
    // A store too small for both turns ages turn 1 out: it is re-tokenized
    // from text (the parser trimmed its newlines), the request log says so,
    // and the prompt diverges inside the history (the deep-rollback
    // signature KV0 measured).
    let (line, continues) = spliced_second_turn(1).await;
    assert_eq!(splice_fields(&line), ("0", "1", "0"), "{line}");
    assert!(!continues);
    // The routing tokens still end the line.
    assert!(routing(&line).ends_with(" class=main ok"), "{line}");
}

/// An Anthropic stream of `request` against a mock that prefills 20 ms per
/// token, with progress every `progress`.
async fn slow_stream(request: Value, reply: &str, progress: Option<Duration>, thinking: Option<bool>) -> (String, String) {
    let log = Arc::new(Mutex::new(Vec::new()));
    let mock = MockConfig { prefill_delay: Duration::from_millis(20), ..mock_config() };
    let config = ServiceConfig {
        stream_progress: progress,
        thinking_override: thinking,
        log_capture: Some(log.clone()),
        ..test_config()
    };
    let h = harness_with(replies(&[reply]), mock, config);
    let (status, body) = post(&h.app, "/v1/messages", request).await;
    assert_eq!(status, StatusCode::OK);
    let line = log.lock().unwrap().last().cloned().unwrap();
    (body, line)
}

#[tokio::test]
async fn long_prefills_stream_progress_and_the_same_message() {
    // Claude Code ignores pings: a stream without another event for ~600 s
    // is aborted (17 requests >= 300K tokens were cut at 600 s mid-prefill).
    // A prefill longer than the progress period starts the message and sends
    // empty thinking deltas; the message is unchanged.
    let request = json!({"model": "m", "max_tokens": 64, "stream": true, "thinking": {"type": "adaptive"},
        "messages": [{"role": "user", "content": "please wait for the long prefill"}]});
    let reply = "Let me think.</think>Hello there!";
    let (with, line) = slow_stream(request.clone(), reply, Some(Duration::from_millis(60)), None).await;
    let (without, _) = slow_stream(request, reply, None, None).await;
    assert!(line.ends_with(" ok"), "{line}");
    let prefill = log_field(&line, "prefill_ms=").parse::<u64>().unwrap();
    assert!(prefill >= 3 * 60, "the test needs a prefill of several periods: {line}");
    let events: Vec<Value> = json_events(&with).into_iter().filter(|e| e["type"] != "ping").collect();
    assert_eq!(events[0]["type"], "message_start");
    assert_eq!(events[1]["content_block"]["type"], "thinking");
    let progress = events[2..]
        .iter()
        .take_while(|e| e["type"] == "content_block_delta" && e["delta"]["thinking"] == "")
        .count();
    assert!(progress >= 2, "expected progress during the prefill: {events:?}");
    assert!(events[2..2 + progress].iter().all(|e| e["index"] == 0 && e["delta"]["type"] == "thinking_delta"));
    // Merged, the transcripts are identical: same blocks, text and usage.
    assert_eq!(anthropic_transcript(&with), anthropic_transcript(&without));
    // Without progress the stream before message_start is pings only.
    let events = sse(&without);
    let start = events.iter().position(|(e, _)| e.as_deref() == Some("message_start")).unwrap();
    assert!(start >= 3 && events[..start].iter().all(|(e, _)| e.as_deref() == Some("ping")));
}

#[tokio::test]
async fn long_prefills_without_thinking_send_no_op_message_deltas() {
    let request = json!({"model": "m", "max_tokens": 8, "stream": true,
        "messages": [{"role": "user", "content": "please wait for the long prefill"}]});
    let (with, _) = slow_stream(request.clone(), "Hi", Some(Duration::from_millis(60)), Some(false)).await;
    let (without, _) = slow_stream(request, "Hi", None, Some(false)).await;
    let events: Vec<Value> = json_events(&with).into_iter().filter(|e| e["type"] != "ping").collect();
    assert_eq!(events[0]["type"], "message_start");
    let no_op = |e: &Value| e["type"] == "message_delta" && e["delta"]["stop_reason"].is_null();
    let progress: Vec<&Value> = events.iter().filter(|e| no_op(e)).collect();
    assert!(progress.len() >= 2, "{events:?}");
    assert!(progress.iter().all(|e| e["usage"] == json!({"output_tokens": 0})));
    // All of them precede the first content block; the final message_delta
    // carries the stop reason as before.
    let first_block = events.iter().position(|e| e["type"] == "content_block_start").unwrap();
    assert!(events[first_block..].iter().all(|e| !no_op(e)));
    let strip = |body: &str| -> Vec<Value> { anthropic_transcript(body).into_iter().filter(|e| !no_op(e)).collect() };
    assert_eq!(strip(&with), strip(&without));
}

#[tokio::test]
async fn an_early_start_reports_planned_cache_hits_and_logs_the_achieved_reuse() {
    // The retry keeps prompt - 1 tokens; the checkpointing mock restores a
    // multiple of 8 and replays the rest. Started before the prefill ends,
    // the message reports the planned hits; the log keeps the achieved ones.
    let log = Arc::new(Mutex::new(Vec::new()));
    let mock = MockConfig {
        rollback: Rollback::Exact,
        rollback_granularity: 8,
        prefill_delay: Duration::from_millis(20),
        ..mock_config()
    };
    let config = ServiceConfig {
        stream_progress: Some(Duration::from_millis(30)),
        thinking_override: Some(false),
        log_capture: Some(log.clone()),
        ..test_config()
    };
    let h = harness_with(replies(&["A", "B"]), mock, config);
    let body = json!({"model": "m", "max_tokens": 4, "stream": true, "messages": [{"role": "user", "content": "same prompt, retried"}]});
    post(&h.app, "/v1/messages", body.clone()).await;
    let (_, second) = post(&h.app, "/v1/messages", body).await;
    let start = json_events(&second).into_iter().find(|e| e["type"] == "message_start").unwrap();
    let usage = &start["message"]["usage"];
    let prompt = usage["input_tokens"].as_u64().unwrap() + usage["cache_read_input_tokens"].as_u64().unwrap();
    assert_eq!(usage["cache_read_input_tokens"].as_u64().unwrap(), prompt - 1, "planned: the kept prefix");
    let line = log.lock().unwrap().last().cloned().unwrap();
    let reused = (prompt - 1) / 8 * 8;
    assert!(reused < prompt - 1, "the test needs a replay");
    assert_eq!(log_field(&line, "cached="), reused.to_string(), "{line}");
    assert_eq!(log_field(&line, "kept="), (prompt - 1).to_string(), "{line}");
}

#[tokio::test]
async fn earlier_rounds_rendered_without_reasoning_are_not_splice_misses() {
    // Without tools the official drop_thinking renders assistant turns before
    // the last user message without their reasoning: no recorded turn can
    // match them, so they are neither spliced nor counted as misses.
    let log = Arc::new(Mutex::new(Vec::new()));
    let config = ServiceConfig { log_capture: Some(log.clone()), ..test_config() };
    let h = harness_with(replies(&["Hm.</think>First answer.", "Ok.</think>Second answer."]), mock_config(), config);
    let ask = |messages: Value| json!({"model": "m", "max_tokens": 64, "thinking": {"type": "enabled"}, "messages": messages});
    let (_, body) = post(&h.app, "/v1/messages", ask(json!([{"role": "user", "content": "one"}]))).await;
    let first: Value = serde_json::from_str(&body).unwrap();
    let (_, body) = post(&h.app, "/v1/messages", ask(json!([
        {"role": "user", "content": "one"},
        {"role": "assistant", "content": first["content"]},
        {"role": "user", "content": "two"}
    ]))).await;
    let second: Value = serde_json::from_str(&body).unwrap();
    let line = log.lock().unwrap().last().cloned().unwrap();
    assert_eq!(splice_fields(&line), ("0", "0", "-"), "{line}");
    post(&h.app, "/v1/messages", ask(json!([
        {"role": "user", "content": "one"},
        {"role": "assistant", "content": first["content"]},
        {"role": "user", "content": "two"},
        {"role": "assistant", "content": second["content"]},
        {"role": "user", "content": "three"}
    ]))).await;
    let line = log.lock().unwrap().last().cloned().unwrap();
    assert_eq!(splice_fields(&line), ("0", "0", "-"), "{line}");
}
