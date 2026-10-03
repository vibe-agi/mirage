//! Backend death: when the protocol-v2 backend process dies, the in-flight
//! request fails at once, the backend reports (and logs) its exit status,
//! `/healthz` turns 503 and new requests are refused with a retryable error
//! (Anthropic 529 `overloaded_error`, OpenAI 503, `retry-after`). Nothing waits
//! for a dead backend, not even while another process keeps its stdout open.
//! A backend `error` event is not death: later requests are still served. A
//! live backend that stops answering is reported by the stall watchdog and,
//! with a limit, declared dead. The backends here are small `sh` scripts
//! speaking protocol v2.

use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::Router;
use axum::body::Body;
use axum::http::{Request, StatusCode};
use mirage_model_server::engine::{
    Engine, EngineConfig, Job, JobEvent, RequestClass, SessionBackend, SubmitError,
};
use mirage_model_server::model_card::DEEPSEEK_V41_FLASH;
use mirage_model_server::session_backend::StdioSessionBackend;
use mirage_model_server::testing::byte_level_tokenizer;
use mirage_model_server::v4_service::{ServiceConfig, V4Service, router};
use serde_json::{Value, json};
use tokio::sync::mpsc;
use tower::ServiceExt;

const READY: &str = r#"{"schema_version":2,"event":"backend_ready","model":"test/dying","vocab_size":512,"slots":[{"max_positions":4096}],"rollback":"exact","prefill_chunk":64,"sampling":true}"#;

/// Ready; answers the first request with `prefilled`; then runs `tail`.
fn dying_backend(tail: &str) -> Vec<String> {
    let script = format!(
        r#"printf '%s\n' '{READY}'
read -r line
id=$(printf '%s\n' "$line" | sed -n 's/.*"request_id":"\([^"]*\)".*/\1/p')
printf '{{"schema_version":2,"event":"prefilled","request_id":"%s","reused":0,"position":3}}\n' "$id"
sleep 0.3
{tail}"#
    );
    vec!["-c".into(), script]
}

async fn spawn(tail: &str) -> Arc<StdioSessionBackend> {
    Arc::new(
        StdioSessionBackend::spawn(Path::new("/bin/sh"), &dying_backend(tail))
            .await
            .expect("sh backend"),
    )
}

fn job(id: &str) -> Job {
    Job {
        request_id: id.into(),
        prompt: vec![0, 20, 21],
        eos_ids: vec![1],
        max_new_tokens: 8,
        affinity: None,
        class: RequestClass::Main,
        agent: None,
        sampling: None,
        rollback_points: Vec::new(),
    }
}

async fn drain(mut rx: mpsc::UnboundedReceiver<JobEvent>) -> Vec<JobEvent> {
    let mut events = Vec::new();
    while let Some(event) = rx.recv().await {
        events.push(event);
    }
    events
}

async fn reaped(backend: &StdioSessionBackend) {
    for _ in 0..100 {
        if backend.exit_status().is_some() {
            return;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    panic!("the backend exit was not reaped");
}

/// Runs one request into the dying backend; returns its events and how long it took.
async fn in_flight(backend: &Arc<StdioSessionBackend>) -> (Arc<Engine>, Vec<JobEvent>, Duration) {
    let engine = Engine::new(backend.clone(), EngineConfig::default());
    let started = Instant::now();
    let rx = engine.submit(job("r1")).expect("admitted");
    let events = tokio::time::timeout(Duration::from_secs(20), drain(rx))
        .await
        .expect("the in-flight request must end");
    (engine, events, started.elapsed())
}

fn assert_refused(engine: &Arc<Engine>, reason: &str) {
    match engine.submit(job("r2")) {
        Err(SubmitError::Unavailable(message)) => assert!(message.contains(reason), "{message}"),
        other => panic!("new requests must be refused: {other:?}"),
    }
    assert!(!engine.backend_healthy());
}

#[tokio::test]
async fn in_flight_request_fails_at_once_when_the_backend_exits() {
    let backend = spawn("exit 3").await;
    let (engine, events, elapsed) = in_flight(&backend).await;
    assert!(elapsed < Duration::from_secs(5), "{elapsed:?}");
    assert!(events.iter().any(|event| matches!(event, JobEvent::Prefilled { .. })), "{events:?}");
    let Some(JobEvent::Failed(message)) = events.last() else {
        panic!("{events:?}")
    };
    assert!(message.contains("model backend"), "{message}");
    reaped(&backend).await;
    assert_eq!(
        backend.exit_status(),
        Some(Err("model backend exited with exit status: 3".into()))
    );
    assert!(!backend.is_healthy());
    assert!(backend.failure().unwrap().contains("exit status: 3"));
    assert_refused(&engine, "model backend exited (exit status: 3)");
}

#[tokio::test]
async fn exit_is_detected_while_another_process_keeps_the_output_open() {
    // The `sleep` inherits the backend's stdout, so the pipe stays open for 8 s
    // after the backend exits: only the exit watcher can see the death in time.
    let backend = spawn("sleep 8 2>/dev/null & exit 3").await;
    let (engine, events, elapsed) = in_flight(&backend).await;
    assert!(elapsed < Duration::from_secs(5), "waited for the pipe: {elapsed:?}");
    let Some(JobEvent::Failed(message)) = events.last() else {
        panic!("{events:?}")
    };
    assert!(message.contains("exit status: 3"), "{message}");
    assert_refused(&engine, "exit status: 3");
}

#[tokio::test]
async fn a_killed_backend_reports_the_signal() {
    let backend = spawn("kill -9 $$").await;
    let (engine, events, elapsed) = in_flight(&backend).await;
    assert!(elapsed < Duration::from_secs(5), "{elapsed:?}");
    assert!(matches!(events.last(), Some(JobEvent::Failed(_))), "{events:?}");
    reaped(&backend).await;
    assert_refused(&engine, "signal: 9");
}

async fn call(app: &Router, method: &str, path: &str, body: Option<Value>) -> (StatusCode, Option<String>, String) {
    let mut request = Request::builder().method(method).uri(path);
    let body = match body {
        Some(body) => {
            request = request.header("content-type", "application/json");
            Body::from(body.to_string())
        }
        None => Body::empty(),
    };
    let response = app.clone().oneshot(request.body(body).unwrap()).await.unwrap();
    let status = response.status();
    let retry_after = response
        .headers()
        .get("retry-after")
        .map(|value| value.to_str().unwrap().to_string());
    let bytes = axum::body::to_bytes(response.into_body(), usize::MAX).await.unwrap();
    (status, retry_after, String::from_utf8(bytes.to_vec()).unwrap())
}

fn messages(stream: bool) -> Value {
    json!({"model": "deepseek-v4.1-flash", "max_tokens": 8, "stream": stream,
           "messages": [{"role": "user", "content": "hi"}]})
}

#[tokio::test]
async fn http_clients_get_retryable_errors_and_healthz_turns_unhealthy() {
    let backend = spawn("exit 3").await;
    let engine = Engine::new(backend.clone(), EngineConfig::default());
    let config = ServiceConfig {
        log_requests: false,
        keepalive: Duration::from_millis(100),
        ..ServiceConfig::for_card(&DEEPSEEK_V41_FLASH)
    };
    let service = V4Service::new(&DEEPSEEK_V41_FLASH, engine, Arc::new(byte_level_tokenizer()), config).unwrap();
    let app = router(service);
    let (status, _, body) = call(&app, "GET", "/healthz", None).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert!(body.contains(r#""status":"ok""#), "{body}");

    // The in-flight streaming request ends at once with a retryable error event.
    let started = Instant::now();
    let (status, _, body) = call(&app, "POST", "/v1/messages", Some(messages(true))).await;
    assert!(started.elapsed() < Duration::from_secs(5), "{:?}", started.elapsed());
    assert_eq!(status, StatusCode::OK, "the stream had started: {body}");
    assert!(body.contains("event: error"), "{body}");
    assert!(body.contains(r#""type":"overloaded_error""#), "{body}");
    assert!(body.contains("model backend"), "{body}");
    reaped(&backend).await;

    let (status, _, body) = call(&app, "GET", "/healthz", None).await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{body}");
    let health: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(health["status"], "backend_down");
    assert_eq!(health["backend_failure"], "model backend exited (exit status: 3)");

    // New requests: 529 / 503 with retry-after and the reason, immediately.
    let (status, retry_after, body) = call(&app, "POST", "/v1/messages", Some(messages(false))).await;
    assert_eq!(status.as_u16(), 529, "{body}");
    assert_eq!(retry_after.as_deref(), Some("5"));
    assert!(body.contains(r#""type":"overloaded_error""#) && body.contains("exit status: 3"), "{body}");
    let (status, retry_after, body) = call(&app, "POST", "/v1/messages", Some(messages(true))).await;
    assert_eq!((status.as_u16(), retry_after.as_deref()), (529, Some("5")), "{body}");
    let chat = json!({"model": "deepseek-v4.1-flash", "max_tokens": 8, "messages": [{"role": "user", "content": "hi"}]});
    let (status, retry_after, body) = call(&app, "POST", "/v1/chat/completions", Some(chat)).await;
    assert_eq!((status, retry_after.as_deref()), (StatusCode::SERVICE_UNAVAILABLE, Some("5")), "{body}");
    assert!(body.contains("exit status: 3"), "{body}");
}

/// A backend that answers its first request with a protocol `error` event (as
/// the C++ backend does when a step fails; the slot is left empty) and every
/// later one normally: the service keeps forwarding requests to it.
fn erring_backend() -> Vec<String> {
    let script = format!(
        r#"printf '%s\n' '{READY}'
n=0
while read -r line; do
  case "$line" in *'"op":"cancel"'*) continue ;; esac
  id=$(printf '%s\n' "$line" | sed -n 's/.*"request_id":"\([^"]*\)".*/\1/p')
  n=$((n + 1))
  if [ $n = 1 ]; then
    printf '{{"schema_version":2,"event":"error","request_id":"%s","message":"V4.1 session step failed"}}\n' "$id"
  else
    printf '{{"schema_version":2,"event":"prefilled","request_id":"%s","reused":0,"position":3}}\n' "$id"
    printf '{{"schema_version":2,"event":"token","request_id":"%s","token_id":1}}\n' "$id"
    printf '{{"schema_version":2,"event":"done","request_id":"%s","stop_reason":"eos","position":3,"reused":0,"digest":"0000000000000000","completion_tokens":0,"forward_steps":1}}\n' "$id"
  fi
done"#
    );
    vec!["-c".into(), script]
}

#[tokio::test]
async fn requests_after_a_backend_error_event_are_still_served() {
    let backend = Arc::new(
        StdioSessionBackend::spawn(Path::new("/bin/sh"), &erring_backend()).await.expect("sh backend"),
    );
    let engine = Engine::new(backend.clone(), EngineConfig::default());
    for (index, id) in ["r1", "r2", "r3"].into_iter().enumerate() {
        let rx = engine.submit(job(id)).expect("admitted");
        let events = tokio::time::timeout(Duration::from_secs(10), drain(rx))
            .await
            .unwrap_or_else(|_| panic!("{id} got no answer after a backend error event"));
        if index == 0 {
            assert!(
                matches!(events.last(), Some(JobEvent::Failed(message)) if message == "V4.1 session step failed"),
                "{events:?}"
            );
        } else {
            assert!(matches!(events.last(), Some(JobEvent::Finished { .. })), "{id}: {events:?}");
        }
    }
    assert!(backend.is_healthy());

    // The same through HTTP, streaming, as Claude Code sends it.
    let backend = Arc::new(
        StdioSessionBackend::spawn(Path::new("/bin/sh"), &erring_backend()).await.expect("sh backend"),
    );
    let engine = Engine::new(backend, EngineConfig::default());
    let config = ServiceConfig {
        log_requests: false,
        keepalive: Duration::from_millis(100),
        ..ServiceConfig::for_card(&DEEPSEEK_V41_FLASH)
    };
    let service = V4Service::new(&DEEPSEEK_V41_FLASH, engine, Arc::new(byte_level_tokenizer()), config).unwrap();
    let app = router(service);
    for attempt in 0..3 {
        let (status, _, body) = tokio::time::timeout(
            Duration::from_secs(10),
            call(&app, "POST", "/v1/messages", Some(messages(true))),
        )
        .await
        .unwrap_or_else(|_| panic!("request {attempt} got no answer after a backend error event"));
        assert_eq!(status, StatusCode::OK, "{body}");
        if attempt == 0 {
            assert!(body.contains("event: error") && body.contains("V4.1 session step failed"), "{body}");
            assert!(body.contains(r#""type":"api_error""#), "a live backend's error is not overloaded: {body}");
        } else {
            assert!(body.contains("event: message_stop"), "{body}");
        }
    }
}

/// Ready; for the first request, runs `body` (with `$id` set) instead of answering.
fn scripted_backend(body: &str) -> Vec<String> {
    // Then it stays alive, like a real backend, until its input closes.
    let script = format!(
        r#"printf '%s\n' '{READY}'
read -r line
id=$(printf '%s\n' "$line" | sed -n 's/.*"request_id":"\([^"]*\)".*/\1/p')
{body}
cat > /dev/null"#
    );
    vec!["-c".into(), script]
}

const DONE: &str = r#"printf '{"schema_version":2,"event":"done","request_id":"%s","stop_reason":"eos","position":3,"reused":0,"digest":"0000000000000000"}\n' "$id""#;

async fn run_one(backend: &Arc<StdioSessionBackend>) -> (Arc<Engine>, Vec<JobEvent>, Duration) {
    in_flight(backend).await
}

#[tokio::test]
async fn a_backend_that_stops_answering_is_declared_dead_after_the_stall_limit() {
    // Alive, request read, never answers (the hang of V3's first loopback E2E).
    let backend = Arc::new(
        StdioSessionBackend::spawn(Path::new("/bin/sh"), &scripted_backend("sleep 30 2>/dev/null"))
            .await
            .expect("sh backend"),
    );
    backend.watch_stalls(Duration::from_millis(200), Some(Duration::from_secs(1)));
    let (engine, events, elapsed) = run_one(&backend).await;
    assert!(elapsed >= Duration::from_secs(1) && elapsed < Duration::from_secs(5), "{elapsed:?}");
    let Some(JobEvent::Failed(message)) = events.last() else {
        panic!("{events:?}")
    };
    assert!(message.starts_with("model backend silent for 1."), "{message}");
    assert!(message.contains("on request r1") && message.ends_with("; limit 1 s"), "{message}");
    assert!(message.contains("its request was written, no event yet"), "{message}");
    assert!(!backend.is_healthy());
    assert_refused(&engine, "model backend silent");
}

#[tokio::test]
async fn slow_but_live_backends_are_not_failed() {
    // Progress events every 0.3 s for 1.5 s, then done: never 1 s of silence.
    let body = format!(
        r#"for i in 1 2 3 4 5; do
  printf '{{"schema_version":2,"event":"progress","request_id":"%s","position":%d}}\n' "$id" "$i"
  sleep 0.3
done
{DONE}"#
    );
    let backend = Arc::new(
        StdioSessionBackend::spawn(Path::new("/bin/sh"), &scripted_backend(&body)).await.expect("sh backend"),
    );
    backend.watch_stalls(Duration::from_millis(200), Some(Duration::from_secs(1)));
    let (_, events, _) = run_one(&backend).await;
    assert!(matches!(events.last(), Some(JobEvent::Finished { .. })), "{events:?}");
    assert!(backend.is_healthy());

    // Without a limit a long silence is only logged: the request still completes.
    let backend = Arc::new(
        StdioSessionBackend::spawn(Path::new("/bin/sh"), &scripted_backend(&format!("sleep 1\n{DONE}")))
            .await
            .expect("sh backend"),
    );
    backend.watch_stalls(Duration::from_millis(100), None);
    let (_, events, _) = run_one(&backend).await;
    assert!(matches!(events.last(), Some(JobEvent::Finished { .. })), "{events:?}");
    assert!(backend.is_healthy());
}
