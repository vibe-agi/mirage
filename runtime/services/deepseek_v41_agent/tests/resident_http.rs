//! Resident HTTP/SSE integration. Actual arithmetic C++ and scripted CPU text
//! fixtures are distinguished explicitly; neither qualifies real model capacity.
mod cursor_common;
use axum::{
    Router,
    body::Body,
    http::{Request, StatusCode},
};
use cursor_common::*;
use mirage_model_server::{
    engine::Engine,
    model_card::DEEPSEEK_V41_FLASH,
    resident_mailbox,
    resident_scheduler::ResidentConfig,
    testing::byte_level_tokenizer,
    v4_service::{ServiceConfig, V4Service, router},
};
use serde_json::{Value, json};
use std::{
    sync::{Arc, Mutex},
    time::Duration,
};
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::{TcpListener, TcpStream},
};
use tokio_stream::StreamExt;
use tower::ServiceExt;

fn tokenizer() -> Arc<tokenizers::Tokenizer> {
    // Cover every C++ fixture output ID, retaining the card's required EOS1.
    let mut value = serde_json::to_value(byte_level_tokenizer()).unwrap();
    let vocab = value["model"]["vocab"].as_object_mut().unwrap();
    for id in (9..16).chain(272..1024) {
        vocab.insert(format!("[cpu{id}]"), json!(id));
    }
    Arc::new(tokenizers::Tokenizer::from_bytes(serde_json::to_vec(&value).unwrap()).unwrap())
}
fn ids(text: &str) -> Vec<u32> {
    tokenizer().encode(text, false).unwrap().get_ids().to_vec()
}
fn service(engine: Arc<Engine>, config: ServiceConfig) -> V4Service {
    V4Service::new(&DEEPSEEK_V41_FLASH, engine, tokenizer(), config).unwrap()
}
fn config() -> ServiceConfig {
    ServiceConfig {
        default_max_tokens: 16,
        side_output_reserve: 1,
        strict_max_tokens: false,
        accept_any_model: true,
        log_requests: false,
        id_seed: Some(123),
        keepalive: Duration::from_secs(30),
        ..ServiceConfig::for_card(&DEEPSEEK_V41_FLASH)
    }
}
fn message(text: &str, output: Option<u32>, stream: bool) -> Value {
    let mut value = json!({"model":"m","stream":stream,"thinking":{"type":"disabled"},"messages":[{"role":"user","content":text}]});
    if let Some(output) = output {
        value["max_tokens"] = json!(output);
    }
    value
}
async fn response(
    app: &Router,
    path: &str,
    value: Value,
    headers: &[(&str, &str)],
) -> axum::response::Response {
    let mut request = Request::builder()
        .method("POST")
        .uri(path)
        .header("content-type", "application/json");
    for (key, value) in headers {
        request = request.header(*key, *value);
    }
    app.clone()
        .oneshot(request.body(Body::from(value.to_string())).unwrap())
        .await
        .unwrap()
}
async fn body(response: axum::response::Response) -> String {
    String::from_utf8(
        axum::body::to_bytes(response.into_body(), 4 << 20)
            .await
            .unwrap()
            .to_vec(),
    )
    .unwrap()
}
fn events(body: &str) -> Vec<Value> {
    body.lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .filter(|v| *v != "[DONE]")
        .map(|v| serde_json::from_str(v).unwrap())
        .collect()
}

#[tokio::test]
async fn equal_role_capacity() {
    // Controlled CPU capacity128 tests exact HTTP prompt/output boundaries;
    // production requires >=524288, and the actual C++ advertises1048576.
    let backend = TextBackend::new(128, vec![vec![16 + u32::from(b'x')]], Duration::ZERO);
    let engine = resident(backend.clone(), 4, ResidentConfig::default());
    let app = router(service(engine.clone(), config()));
    let count = response(
        &app,
        "/v1/messages/count_tokens",
        message("", Some(16), false),
        &[],
    )
    .await;
    let overhead = serde_json::from_str::<Value>(&body(count).await).unwrap()["input_tokens"]
        .as_u64()
        .unwrap() as usize;
    for (role, headers) in [
        ("main", vec![("x-claude-code-session-id", "parent")]),
        (
            "child",
            vec![
                ("x-claude-code-session-id", "parent"),
                ("x-claude-code-agent-id", "child"),
                ("x-claude-code-request-class", "subagent"),
            ],
        ),
        (
            "independent",
            vec![("x-claude-code-session-id", "unrelated")],
        ),
    ] {
        for explicit in [Some(16), None] {
            let ok = response(
                &app,
                "/v1/messages",
                message(&"a".repeat(128 - 16 - overhead), explicit, false),
                &headers,
            )
            .await;
            assert_eq!(
                ok.status(),
                StatusCode::OK,
                "{role} {explicit:?}: {}",
                body(ok).await
            );
            let overflow = response(
                &app,
                "/v1/messages",
                message(&"a".repeat(128 - 16 - overhead + 1), explicit, false),
                &headers,
            )
            .await;
            assert_eq!(
                overflow.status(),
                StatusCode::BAD_REQUEST,
                "{role} {explicit:?} must reserve the entire16-token budget; got {}",
                body(overflow).await
            );
        }
    }
    for request in backend.requests.lock().unwrap().iter() {
        assert_eq!(request.keep + request.append.len(), 112);
        assert_eq!(request.max_new_tokens, 16);
    }
    let health = app
        .oneshot(
            Request::builder()
                .uri("/healthz")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    let health: Value = serde_json::from_str(&body(health).await).unwrap();
    assert_eq!(health["resident"]["joint"]["effective_limit"], 0);
    assert_eq!(health["resident"]["joint"]["negotiated_max_rows"], 0);
    assert_eq!(health["resident"]["joint"]["calls"], 0);
    assert_eq!(health["resident"]["capacity"], 128);
    assert_eq!(health["resident"]["slot_count"], 2);
    assert_eq!(health["resident"]["data_events"], 16384);
    assert_eq!(health["resident"]["prefill_scheduling"], "fixed");
    assert!(health["resident"]["adaptive_prefill"].is_null());
    assert_eq!(health["output_window_policy"], "reserve_full_budget");
    assert_eq!(health["side_window"], Value::Null);
}

async fn sse_client(
    address: std::net::SocketAddr,
    text: &'static str,
    barrier: Arc<tokio::sync::Barrier>,
) {
    let value = message(&text.repeat(4096), Some(64), true).to_string();
    let mut socket = TcpStream::connect(address).await.unwrap();
    socket.write_all(format!("POST /v1/messages HTTP/1.1\r\nHost: {address}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{value}",value.len()).as_bytes()).await.unwrap();
    let mut bytes = vec![];
    loop {
        let mut byte = [0];
        assert_eq!(
            socket.read(&mut byte).await.unwrap(),
            1,
            "SSE ends before progress"
        );
        bytes.push(byte[0]);
        let text = String::from_utf8_lossy(&bytes);
        assert!(!text.contains("event: message_stop"));
        if text.contains("event: content_block_delta") {
            break;
        }
    }
    barrier.wait().await; // Public progress is checked separately from native overlap.
    socket.read_to_end(&mut bytes).await.unwrap();
    let text = String::from_utf8(bytes).unwrap();
    assert!(text.starts_with("HTTP/1.1 200"), "{text}");
    assert_eq!(text.matches("event: message_start").count(), 1);
    assert_eq!(text.matches("event: message_stop").count(), 1);
    assert!(!text.contains("event: yield"));
}

async fn gated_http(mode: FirstRequestGate) -> (Vec<CppExchange>, CppExchange, usize) {
    // Actual C++ child, unchanged HTTP workload, default preprocessing1.
    let child = cpp().await;
    let traced = TracedCpp::with_first_request_gate(child.clone(), mode);
    let engine = resident(
        traced.clone(),
        4,
        ResidentConfig {
            quantum: 32,
            ..ResidentConfig::default()
        },
    );
    let app = router(service(engine.clone(), config()));
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let server = tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    let barrier = Arc::new(tokio::sync::Barrier::new(2));
    let mut first = tokio::spawn(sse_client(address, "a", barrier.clone()));
    let second_trace = traced.clone();
    let mut second = tokio::spawn(async move {
        second_trace.wait_for_gate().await.unwrap();
        sse_client(address, "b", barrier).await;
    });
    let run = tokio::time::timeout(Duration::from_secs(20), async {
        let gate = traced.wait_for_gate().await?;
        // The actor can receive application submissions while its single
        // transport exchange is pinned. Waiting for another native Begin
        // here would deadlock that lane.
        let submitted = tokio::time::timeout(Duration::from_secs(5), async {
            loop {
                let status = engine.resident_status().expect("resident engine");
                if status.active + status.queued == 2 {
                    return status.active + status.queued;
                }
                tokio::task::yield_now().await;
            }
        })
        .await
        .map_err(|_| "second HTTP application submission was not observed".to_string())?;
        let held_sequence = traced.exchanges.lock().unwrap().len();
        traced.release_gate();
        (&mut first).await.map_err(|e| e.to_string())?;
        (&mut second).await.map_err(|e| e.to_string())?;
        Ok::<_, String>((gate, submitted, held_sequence))
    })
    .await;
    // Release before shutdown even when the admission/controller wait fails.
    traced.release_gate();
    first.abort();
    second.abort();
    let healthy = engine.backend_healthy();
    let shutdown = child.shutdown().await;
    server.abort();
    let _ = server.await;
    let (gate, submitted, held_sequence) =
        run.expect("bounded HTTP admission/SSE completion").unwrap();
    assert!(healthy);
    shutdown.unwrap();
    assert_eq!(
        held_sequence, gate.sequence,
        "no next native exchange while the admission gate was held"
    );
    let exchanges = traced.exchanges.lock().unwrap().clone();
    let case = match mode {
        FirstRequestGate::Accepted => "accepted",
        FirstRequestGate::TokenFreeYield { .. } => "late",
    };
    eprintln!(
        "MIRAGE_CPU_HTTP_ADMISSION case={case} submitted={submitted} held_sequence={held_sequence} gate={}",
        serde_json::to_string(&gate).unwrap()
    );
    for exchange in &exchanges {
        eprintln!(
            "MIRAGE_CPU_HTTP_TRACE case={case} {}",
            serde_json::to_string(exchange).unwrap()
        );
    }
    (exchanges, gate, submitted)
}

fn native_producers_before_done(trace: &[CppExchange]) -> usize {
    let first_done = trace.iter().position(|e| e.boundary == "done").unwrap();
    trace[..first_done]
        .iter()
        .filter(|e| e.token_count > 0)
        .map(|e| &e.request_id)
        .collect::<std::collections::HashSet<_>>()
        .len()
}

#[tokio::test]
async fn http_sse_concurrent_progress() {
    let (trace, gate, submitted) = gated_http(FirstRequestGate::Accepted).await;
    assert_eq!(
        submitted, 2,
        "both HTTP requests submitted while Accepted was held"
    );
    assert_eq!(gate.sequence, 1);
    assert_eq!(gate.boundary, "accepted");
    let first_advance = trace
        .iter()
        .position(|e| matches!(e.command, CppCommand::Advance { .. }))
        .unwrap();
    let begins: Vec<_> = trace[..first_advance]
        .iter()
        .filter(|e| matches!(e.command, CppCommand::Begin { .. }) && e.boundary == "accepted")
        .collect();
    assert_eq!(
        begins.len(),
        2,
        "both actual native Begins precede every Advance"
    );
    assert_ne!(begins[0].request_id, begins[1].request_id);
    assert_ne!(begins[0].slot, begins[1].slot);
    assert_eq!(
        native_producers_before_done(&trace),
        2,
        "both HTTP requests emitted native tokens before the first actual completion"
    );
}

#[tokio::test]
async fn http_sse_late_admission_explains_missing_native_overlap() {
    let (trace, gate, submitted) =
        gated_http(FirstRequestGate::TokenFreeYield { position: 3072 }).await;
    assert_eq!(submitted, 2);
    assert_eq!(gate.boundary, "yield");
    assert_eq!(gate.position, Some(3072));
    assert_eq!(gate.token_count, 0);
    let first_done = trace.iter().position(|e| e.boundary == "done").unwrap();
    let begins: Vec<_> = trace[..first_done]
        .iter()
        .filter(|e| matches!(e.command, CppCommand::Begin { .. }) && e.boundary == "accepted")
        .collect();
    assert_eq!(
        begins.len(),
        2,
        "late admission must precede first native Done"
    );
    assert_ne!(begins[0].request_id, begins[1].request_id);
    assert_ne!(begins[0].slot, begins[1].slot);
    let second_begin = begins[1].sequence - 1;
    assert!(second_begin > gate.sequence - 1);
    let advances: Vec<_> = trace[second_begin + 1..=first_done]
        .iter()
        .filter(|e| matches!(e.command, CppCommand::Advance { .. }))
        .collect();
    assert!(advances.len() >= 2);
    for pair in advances.windows(2) {
        assert_ne!(
            pair[0].request_id, pair[1].request_id,
            "Advances alternate after both Begins until the first Done"
        );
    }
    // This bounded head start explains how fair native turns and successful
    // SSE streams can still lack overlap; it does not diagnose the untraced ARM run.
    assert_eq!(trace[first_done].request_id, gate.request_id);
    assert!(trace[..gate.sequence].iter().all(|e| e.token_count == 0));
    assert!(
        trace[second_begin + 1..first_done]
            .iter()
            .filter(|e| e.request_id == begins[1].request_id)
            .all(|e| e.token_count == 0 && !e.prefilled)
    );
    assert_eq!(
        native_producers_before_done(&trace),
        1,
        "late HTTP admission leaves only the first native producer before Done"
    );
}

#[tokio::test]
async fn public_events_once() { public_events_case(false).await; }

#[tokio::test]
async fn pipeline_provenance_four_slots_cache_and_tool_continuation() { public_events_case(true).await; }

async fn public_events_case(pipeline: bool) {
    // Controlled text lets the existing DSML parser exercise tool flow.
    let tool = "\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"get_weather\">\n<｜DSML｜ parameter name=\"city\" string=\"true\">Paris</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>";
    let replies = vec![ids(&format!("{tool}{}", mirage_model_server::dsv41::EOS)),
        ids(&format!("Sunny.{}", mirage_model_server::dsv41::EOS))];
    let backend = if pipeline { TextBackend::pipeline(replies) }
        else { TextBackend::new(65536, replies, Duration::ZERO) };
    let policy = if pipeline {
        use mirage_model_server::serving_config::CursorModeConfig;
        let mode = CursorModeConfig::parse(|key| match key {
            "MIRAGE_CURSOR_BACKEND" => Some("1".into()),
            "MIRAGE_CURSOR_QUANTUM" => Some("16384".into()),
            "MIRAGE_CURSOR_PREFILL_DUTY_PERCENT" => Some("75".into()),
            _ => None,
        }).unwrap();
        mode.validate_backend(backend.as_ref()).unwrap();
        let CursorModeConfig::Resident { resident, .. } = mode else {panic!("resident");};
        assert_eq!(mirage_model_server::engine::SessionBackend::info(backend.as_ref()).slots, vec![1_048_576;4]);
        assert_eq!(resident.max_active,None);
        resident
    } else { ResidentConfig {quantum:1,..ResidentConfig::default()} };
    let engine = resident(backend.clone(), 4, policy);
    let logs = Arc::new(Mutex::new(vec![]));
    let app = router(service(
        engine.clone(),
        ServiceConfig {
            log_capture: Some(logs.clone()),
            ..config()
        },
    ));
    let mut value = message("Weather?", Some(512), true);
    value["tools"] = json!([{"name":"get_weather","input_schema":{"type":"object","properties":{"city":{"type":"string"}}}}]);
    let reply = response(&app, "/v1/messages", value.clone(), &[("x-claude-code-session-id","pipeline-tool-continuation")]).await;
    assert_eq!(reply.status(), StatusCode::OK);
    let stream = body(reply).await;
    let first = events(&stream);
    assert_eq!(
        first
            .iter()
            .filter(|e| e["type"] == "message_start")
            .count(),
        1
    );
    assert_eq!(
        first.iter().filter(|e| e["type"] == "message_stop").count(),
        1
    );
    assert_eq!(
        first
            .iter()
            .filter(|e| e["type"] == "message_delta")
            .count(),
        1
    );
    assert!(!stream.contains("event: yield") && !stream.contains("event: prefilled"));
    let call = first
        .iter()
        .find(|e| e["content_block"]["type"] == "tool_use")
        .expect("DSML converted into public tool_use")["content_block"]
        .clone();
    assert_eq!(call["name"], "get_weather");
    let args: String = first
        .iter()
        .filter_map(|e| e["delta"]["partial_json"].as_str())
        .collect();
    assert_eq!(
        serde_json::from_str::<Value>(&args).unwrap(),
        json!({"city":"Paris"})
    );
    let usage = first.iter().find(|e| e["type"] == "message_delta").unwrap();
    assert_eq!(usage["delta"]["stop_reason"], "tool_use");
    assert_eq!(
        usage["usage"]["output_tokens"].as_u64().unwrap() as usize,
        ids(tool).len(),
        "yield boundaries do not duplicate usage"
    );
    value["messages"] = json!([{"role":"user","content":"Weather?"},{"role":"assistant","content":[{"type":"tool_use","id":call["id"],"name":"get_weather","input":{"city":"Paris"}}]},{"role":"user","content":[{"type":"tool_result","tool_use_id":call["id"],"content":"sun"}]}]);
    let second = body(response(&app, "/v1/messages", value, &[("x-claude-code-session-id","pipeline-tool-continuation")]).await).await;
    let answer: String = events(&second)
        .iter()
        .filter_map(|e| e["delta"]["text"].as_str())
        .collect();
    assert_eq!(answer, "Sunny.");
    if pipeline {
        let requests = backend.requests.lock().unwrap();
        assert_eq!(requests.len(),2);
        assert!(requests[1].keep>0,"tool continuation must reuse the cached prefix");
    }
    assert_eq!(second.matches("event: message_stop").count(), 1);
    assert_eq!(
        logs.lock().unwrap().len(),
        2,
        "one finished request log per public stream"
    );
    // Direct public Engine events distinguish Scheduled/Prefilled once from yields.
    let direct = drain(engine.submit(job("events", "events", 2048, 16)).unwrap()).await;
    assert_eq!(
        direct
            .iter()
            .filter(|e| matches!(e, mirage_model_server::engine::JobEvent::Scheduled { .. }))
            .count(),
        1
    );
    assert_eq!(
        direct
            .iter()
            .filter(|e| matches!(e, mirage_model_server::engine::JobEvent::Prefilled { .. }))
            .count(),
        1
    );
    assert_eq!(
        direct
            .iter()
            .filter(|e| matches!(e, mirage_model_server::engine::JobEvent::Finished { .. }))
            .count(),
        1
    );
}

#[tokio::test]
async fn slow_drop_and_overload() {
    // Stopped SSE body fills the resident mailbox without blocking unrelated work.
    let backend = TextBackend::new(65536, vec![ids("x")], Duration::from_millis(1));
    let engine = resident(backend.clone(), 1, ResidentConfig::default());
    let app = router(service(engine.clone(), config()));
    let mut slow = response(
        &app,
        "/v1/messages",
        message("slow", Some(resident_mailbox::DATA_EVENTS as u32 + 2048), true),
        &[("x-claude-code-session-id", "same")],
    )
    .await
    .into_body()
    .into_data_stream();
    assert!(slow.next().await.is_some()); // Poll initial public SSE event, then stop.
    let waiting = response(
        &app,
        "/v1/messages",
        message("same-owner", Some(16), true),
        &[("x-claude-code-session-id", "same")],
    )
    .await;
    let other = response(
        &app,
        "/v1/messages",
        message("other", Some(16), true),
        &[("x-claude-code-session-id", "other")],
    )
    .await;
    assert_eq!(waiting.status(), StatusCode::OK);
    assert_eq!(other.status(), StatusCode::OK);
    let overload = response(
        &app,
        "/v1/messages",
        message("too-many", Some(16), true),
        &[],
    )
    .await;
    assert_eq!(overload.status(), StatusCode::TOO_MANY_REQUESTS);
    assert!(overload.headers().contains_key("retry-after"));
    let chat = response(
        &app,
        "/v1/chat/completions",
        json!({"model":"m","max_tokens":16,"messages":[{"role":"user","content":"overload"}]}),
        &[],
    )
    .await;
    assert_eq!(chat.status(), StatusCode::TOO_MANY_REQUESTS);
    let other_body = body(other).await;
    assert!(other_body.contains("event: message_stop"));
    // The stopped body overflows after DATA_EVENTS tokens of 1 ms each.
    tokio::time::timeout(Duration::from_secs(60), async {
        loop {
            if backend
                .commands
                .lock()
                .unwrap()
                .iter()
                .any(|c| c.starts_with("cancel:"))
            {
                break;
            }
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
    assert!(engine.backend_healthy());
    let waiting_body = body(waiting).await;
    assert!(waiting_body.contains("event: message_stop"));
    {
        let waiting_events = events(&waiting_body);
        let waiting_id = waiting_events
            .iter()
            .find(|e| e["type"] == "message_start")
            .unwrap()["message"]["id"]
            .as_str()
            .unwrap();
        assert!(
            backend
                .requests
                .lock()
                .unwrap()
                .iter()
                .any(|r| r.request_id == waiting_id),
            "public ID is the native request ID"
        );
        let commands = backend.commands.lock().unwrap();
        let cancel_index = commands
            .iter()
            .position(|c| c.starts_with("cancel:"))
            .unwrap();
        let waiting_begin = commands
            .iter()
            .position(|c| c == &format!("begin:{waiting_id}"))
            .unwrap();
        assert!(
            waiting_begin > cancel_index,
            "same owner begins only after authoritative cancellation"
        );
        let slow_id = commands[cancel_index].strip_prefix("cancel:").unwrap();
        let advances = commands[..cancel_index]
            .iter()
            .filter(|c| *c == &format!("advance:{slow_id}"))
            .count();
        assert_eq!(
            advances,
            resident_mailbox::DATA_EVENTS - 1,
            "Scheduled + Prefilled + DATA_EVENTS - 2 tokens fill the mailbox; next token cancels"
        );
    }
    tokio::time::timeout(Duration::from_secs(5), async {
        while engine.busy() {
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
    let first = engine.try_reserve().unwrap();
    let second = engine.try_reserve().unwrap();
    assert!(
        engine.try_reserve().is_err(),
        "completed slow receiver retains its shared admission permit"
    );
    drop(slow); // Drain/drop finally releases completed admission.
    let third = engine.try_reserve().unwrap();
    drop((first, second, third));
    let begins = backend.requests.lock().unwrap().len();
    let dropped = response(
        &app,
        "/v1/messages",
        message("disconnect", Some(2048), true),
        &[],
    )
    .await;
    let mut dropped = dropped.into_body().into_data_stream();
    assert!(dropped.next().await.is_some());
    tokio::time::timeout(Duration::from_secs(5), async {
        while backend.requests.lock().unwrap().len() == begins {
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
    let cancellations = backend
        .commands
        .lock()
        .unwrap()
        .iter()
        .filter(|c| c.starts_with("cancel:"))
        .count();
    drop(dropped);
    tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            if backend
                .commands
                .lock()
                .unwrap()
                .iter()
                .filter(|c| c.starts_with("cancel:"))
                .count()
                > cancellations
            {
                break;
            }
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
    assert!(
        body(
            response(
                &app,
                "/v1/messages",
                message("still-progress", Some(16), true),
                &[]
            )
            .await
        )
        .await
        .contains("event: message_stop")
    );
    // Retained prompt bytes, separate from admission count, map to public429.
    let byte_engine = resident(
        TextBackend::new(65536, vec![ids("x")], Duration::ZERO),
        4,
        ResidentConfig {
            max_prompt_bytes: 4,
            ..ResidentConfig::default()
        },
    );
    let bytes = response(
        &router(service(byte_engine.clone(), config())),
        "/v1/messages",
        message("byte-overload", Some(16), false),
        &[],
    )
    .await;
    assert_eq!(bytes.status(), StatusCode::TOO_MANY_REQUESTS);
    let byte_chat = response(
        &router(service(byte_engine.clone(), config())),
        "/v1/chat/completions",
        json!({"model":"m","max_tokens":16,"messages":[{"role":"user","content":"byte-overload"}]}),
        &[],
    )
    .await;
    assert_eq!(byte_chat.status(), StatusCode::TOO_MANY_REQUESTS);
    assert_eq!(
        byte_engine.resident_status().unwrap().retained_prompt_bytes,
        0
    );
}

#[tokio::test]
async fn resident_overload_precedes_body_poll_and_serial_is_unchanged() {
    use mirage_model_server::{
        engine::EngineConfig,
        mock::{MockBackend, MockConfig},
    };
    use std::sync::atomic::{AtomicUsize, Ordering};
    for resident_mode in [false, true] {
        let engine = if resident_mode {
            resident(
                TextBackend::new(65536, vec![ids("x")], Duration::ZERO),
                1,
                ResidentConfig::default(),
            )
        } else {
            Engine::new(
                Arc::new(MockBackend::new(
                    MockConfig {
                        slots: vec![65536],
                        vocab_size: 1024,
                        ..MockConfig::default()
                    },
                    Arc::new(|_| vec![32]),
                )),
                EngineConfig {
                    max_queue: 1,
                    ..EngineConfig::default()
                },
            )
        };
        let app = router(service(engine.clone(), config()));
        let permits: Vec<_> = (0..engine.admission_capacity())
            .map(|_| engine.try_reserve().unwrap())
            .collect();
        for (path, serial_status) in [
            ("/v1/messages", 529),
            ("/v1/chat/completions", 503),
            ("/v1/responses", 503),
        ] {
            let polls = Arc::new(AtomicUsize::new(0));
            let tracked = polls.clone();
            let request = Request::post(path).body(Body::from_stream(async_stream::stream! { tracked.fetch_add(1,Ordering::SeqCst); yield Ok::<_,std::io::Error>(axum::body::Bytes::from_static(b"{}")); })).unwrap();
            let reply = app.clone().oneshot(request).await.unwrap();
            assert_eq!(
                reply.status().as_u16(),
                if resident_mode { 429 } else { serial_status }
            );
            assert_eq!(
                polls.load(Ordering::SeqCst),
                0,
                "reserve before polling {path}"
            );
            assert!(reply.headers().contains_key("retry-after"));
        }
        drop(permits);
    }
}

#[tokio::test]
async fn production_mode_bounds_and_startup_cleanup() {
    use mirage_model_server::serving_config::CursorModeConfig;
    let mode =
        CursorModeConfig::parse(|name| (name == "MIRAGE_CURSOR_BACKEND").then(|| "1".into()))
            .unwrap();
    for capacity in [128, 524287, 524288, 1048576] {
        let backend = TextBackend::new(capacity, vec![ids("x")], Duration::ZERO);
        assert_eq!(
            mode.validate_backend(backend.as_ref()).is_ok(),
            capacity >= 524288
        );
        assert!(
            CursorModeConfig::Serial
                .validate_backend(backend.as_ref())
                .is_err()
        );
    }
    // Controlled pipe fixture advertises64, so main must reject after handshake
    // and await child cleanup. This is deliberately not the arithmetic C++ gate.
    let dir = std::env::temp_dir().join(format!("mirage-cursor-startup-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let tokenizer_path = dir.join("tokenizer.json");
    tokenizer().save(&tokenizer_path, false).unwrap();
    let pid_path = dir.join("pid");
    let wrapper = dir.join("child.py");
    std::fs::write(&wrapper,"import os,runpy,sys\nopen(sys.argv[1],'w').write(str(os.getpid()))\nfixture=sys.argv[2]\nsys.argv=[fixture,'ok']\nrunpy.run_path(fixture,run_name='__main__')\n").unwrap();
    let fixture = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/cursor_child.py"
    );
    let output = tokio::time::timeout(
        Duration::from_secs(10),
        tokio::process::Command::new(env!("CARGO_BIN_EXE_mirage-model-server"))
            .env("MIRAGE_CURSOR_BACKEND", "1")
            .env("MIRAGE_BACKEND", "python3")
            .env(
                "MIRAGE_BACKEND_ARGS",
                format!("{} {} {fixture}", wrapper.display(), pid_path.display()),
            )
            .env("MIRAGE_TOKENIZER", &tokenizer_path)
            .env("MIRAGE_ALLOW_UNVERIFIED_TOKENIZER", "1")
            .env("MIRAGE_FRONTEND", "deepseek-v4.1")
            .env("MIRAGE_CURSOR_SHUTDOWN_S", "2")
            .output(),
    )
    .await
    .unwrap()
    .unwrap();
    assert!(!output.status.success());
    assert!(
        String::from_utf8_lossy(&output.stderr).contains("at least 524288 positions each"),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let pid = std::fs::read_to_string(&pid_path).unwrap();
    assert!(
        !std::path::Path::new(&format!("/proc/{pid}")).exists(),
        "startup validation failure reaped the child"
    );
    std::fs::remove_dir_all(dir).unwrap();
}

#[tokio::test]
async fn application_cursor_mode_actual_cpp() {
    // Exercise executable mode selection, actual handshake, health and SIGTERM
    // cleanup through main, beyond the direct Engine/router integration above.
    let path = std::env::var("MIRAGE_CURSOR_CPU_BACKEND").expect("explicit actual C++ gate");
    let dir = std::env::temp_dir().join(format!("mirage-cursor-main-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let tokenizer_path = dir.join("tokenizer.json");
    tokenizer().save(&tokenizer_path, false).unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    drop(listener);
    let mut app = tokio::process::Command::new(env!("CARGO_BIN_EXE_mirage-model-server"))
        .env("MIRAGE_CURSOR_BACKEND", "1")
        .env("MIRAGE_BACKEND", path)
        .env("MIRAGE_BACKEND_ARGS", "")
        .env("MIRAGE_TOKENIZER", &tokenizer_path)
        .env("MIRAGE_ALLOW_UNVERIFIED_TOKENIZER", "1")
        .env("MIRAGE_FRONTEND", "deepseek-v4.1")
        .env("SERVER_ADDR", address.to_string())
        .env("MIRAGE_CURSOR_SHUTDOWN_S", "2")
        .env("MIRAGE_CURSOR_PREFILL_SCHEDULING", "adaptive")
        .env("MIRAGE_CURSOR_QUANTUM", "4096")
        .env("MIRAGE_BACKEND_STALL_S", "invalid-serial-only")
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::piped())
        .kill_on_drop(true)
        .spawn()
        .unwrap();
    let mut socket = tokio::time::timeout(Duration::from_secs(10), async {
        loop {
            if let Ok(socket) = TcpStream::connect(address).await {
                break socket;
            }
            assert!(
                app.try_wait().unwrap().is_none(),
                "main exited before health"
            );
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .unwrap();
    let app_pid = app.id().unwrap();
    let child_pids =
        std::fs::read_to_string(format!("/proc/{app_pid}/task/{app_pid}/children")).unwrap();
    assert!(!child_pids.trim().is_empty());
    socket
        .write_all(b"GET /healthz HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
        .await
        .unwrap();
    let mut bytes = vec![];
    socket.read_to_end(&mut bytes).await.unwrap();
    let text = String::from_utf8(bytes).unwrap();
    assert!(text.starts_with("HTTP/1.1 200"), "{text}");
    let health: Value = serde_json::from_str(text.split_once("\r\n\r\n").unwrap().1).unwrap();
    assert_eq!(health["resident"]["capacity"], 1048576);
    assert_eq!(health["resident"]["slot_count"], 2);
    assert_eq!(health["resident"]["prefill_scheduling"], "adaptive");
    assert_eq!(
        health["resident"]["adaptive_prefill"],
        serde_json::json!({"min_tokens":256,"bulk_max_tokens":4096,"contended_max_tokens":1024,"target_ms":1500})
    );
    assert_eq!(health["output_window_policy"], "reserve_full_budget");
    assert!(
        tokio::process::Command::new("kill")
            .args(["-TERM", &app_pid.to_string()])
            .status()
            .await
            .unwrap()
            .success()
    );
    let output = tokio::time::timeout(Duration::from_secs(5), app.wait_with_output())
        .await
        .unwrap()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(String::from_utf8_lossy(&output.stderr).contains("mode=resident"));
    for pid in child_pids.split_whitespace() {
        assert!(
            !std::path::Path::new(&format!("/proc/{pid}")).exists(),
            "main shutdown reaped C++ child"
        );
    }
    std::fs::remove_dir_all(dir).unwrap();
}

#[tokio::test]
async fn application_shutdown_drains_live_paced_sse() {
    // Controlled CPU child runs a 2-second nonterminal prefill. SIGTERM must
    // drain the real executable while its SSE body still retains the Engine.
    let dir = std::env::temp_dir().join(format!("mirage-paced-main-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let tokenizer_path = dir.join("tokenizer.json");
    tokenizer().save(&tokenizer_path, false).unwrap();
    let trace = dir.join("commands");
    let fixture = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/paced_cursor_child.py"
    );
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    drop(listener);
    let mut app = tokio::process::Command::new(env!("CARGO_BIN_EXE_mirage-model-server"))
        .env("MIRAGE_CURSOR_BACKEND", "1")
        .env("MIRAGE_BACKEND", "python3")
        .env(
            "MIRAGE_BACKEND_ARGS",
            format!("-u {fixture} {}", trace.display()),
        )
        .env("MIRAGE_TOKENIZER", &tokenizer_path)
        .env("MIRAGE_ALLOW_UNVERIFIED_TOKENIZER", "1")
        .env("MIRAGE_FRONTEND", "deepseek-v4.1")
        .env("SERVER_ADDR", address.to_string())
        .env("MIRAGE_CURSOR_QUANTUM", "2")
        .env("MIRAGE_CURSOR_PREFILL_DUTY_PERCENT", "1")
        .env("MIRAGE_CURSOR_SHUTDOWN_S", "1")
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::piped())
        .kill_on_drop(true)
        .spawn()
        .unwrap();
    let mut socket = tokio::time::timeout(Duration::from_secs(10), async {
        loop {
            if let Ok(socket) = TcpStream::connect(address).await {
                break socket;
            }
            assert!(
                app.try_wait().unwrap().is_none(),
                "main exited before request"
            );
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .unwrap();
    let request = message(
        "live request remains incomplete throughout shutdown",
        Some(16),
        true,
    )
    .to_string();
    socket.write_all(format!("POST /v1/messages HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{request}", request.len()).as_bytes()).await.unwrap();
    let mut bytes = vec![];
    tokio::time::timeout(Duration::from_secs(4), async {
        while !String::from_utf8_lossy(&bytes).contains("text/event-stream") {
            let mut buffer = [0; 4096];
            let count = socket.read(&mut buffer).await.unwrap();
            assert_ne!(count, 0, "SSE closed before shutdown");
            bytes.extend_from_slice(&buffer[..count]);
        }
        while std::fs::read_to_string(&trace).unwrap_or_default() != "begin\nadvance\nyield\n" {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("live SSE and nonterminal prefill boundary");
    tokio::time::sleep(Duration::from_millis(50)).await;
    assert!(!String::from_utf8_lossy(&bytes).contains("event: error"));
    assert!(app.try_wait().unwrap().is_none());
    let app_pid = app.id().unwrap();
    let child_pid = std::fs::read_to_string(trace.with_extension("pid")).unwrap();
    assert!(
        tokio::process::Command::new("kill")
            .args(["-TERM", &app_pid.to_string()])
            .status()
            .await
            .unwrap()
            .success()
    );
    // Keep the socket alive and consume the application's error; no receiver
    // drop, new request or pacing-deadline wake can make this drain pass.
    let output = tokio::time::timeout(Duration::from_secs(2), async {
        socket.read_to_end(&mut bytes).await.unwrap();
        app.wait_with_output().await.unwrap()
    })
    .await
    .expect("application shutdown must promptly fail/drain live paced SSE");
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let text = String::from_utf8(bytes).unwrap();
    assert_eq!(text.matches("event: error").count(), 1, "{text}");
    assert!(text.contains("cursor backend shutdown"), "{text}");
    assert!(!text.contains("event: message_stop"));
    assert_eq!(
        std::fs::read_to_string(&trace).unwrap(),
        "begin\nadvance\nyield\n"
    );
    assert!(
        !std::path::Path::new(&format!("/proc/{}", child_pid.trim())).exists(),
        "shutdown reaped child"
    );
    std::fs::remove_dir_all(dir).unwrap();
}

#[tokio::test]
async fn actual_cpp_joint_http_health_and_concurrent_requests() {
    let child = cpp_with_args(&[
        "--slots".into(),
        "4".into(),
        "--joint-rows".into(),
        "4".into(),
    ])
    .await;
    let engine = resident(
        child.clone(),
        4,
        ResidentConfig {
            joint_rows: 4,
            ..ResidentConfig::default()
        },
    );
    let app = router(service(engine.clone(), config()));
    let (a, b) = tokio::join!(
        response(
            &app,
            "/v1/messages",
            message("alpha", Some(8), false),
            &[("x-mirage-affinity", "a")]
        ),
        response(
            &app,
            "/v1/messages",
            message("beta", Some(8), false),
            &[("x-mirage-affinity", "b")]
        ),
    );
    assert_eq!(a.status(), StatusCode::OK);
    assert_eq!(b.status(), StatusCode::OK);
    let health = app
        .oneshot(
            Request::builder()
                .uri("/healthz")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    let health: Value = serde_json::from_str(&body(health).await).unwrap();
    assert_eq!(health["resident"]["joint"]["effective_limit"], 4);
    assert_eq!(health["resident"]["joint"]["negotiated_max_rows"], 4);
    assert!(health["resident"]["joint"]["calls"].as_u64().unwrap() > 0);
    child.shutdown().await.unwrap();
}

// Actual C++ CPU arithmetic child -> Rust readiness -> router health serialization.
#[tokio::test]
async fn nvfp4_schema2_health_provenance() {
    for schema in [1, 2] {
        let child = cpp_with_target_schema(schema).await;
        let engine = resident(child.clone(), 4, ResidentConfig::default());
        let app = router(service(engine, config()));
        let reply = app.oneshot(Request::builder().uri("/healthz").body(Body::empty()).unwrap()).await.unwrap();
        assert_eq!(reply.status(), StatusCode::OK);
        let health: Value = serde_json::from_str(&body(reply).await).unwrap();
        let p = &health["provenance"];
        assert_eq!(p["schema_version"], schema);
        assert_eq!(p.as_object().unwrap().len(), if schema == 1 { 16 } else { 17 });
        assert_eq!(p["build_id"], "c".repeat(64));
        if schema == 2 { assert_eq!(p["release_build_id"], "f".repeat(64)); }
        else { assert!(!p.as_object().unwrap().contains_key("release_build_id")); }
        println!("CPU arithmetic health schema{schema} provenance {p}");
        child.shutdown().await.unwrap();
    }
}
