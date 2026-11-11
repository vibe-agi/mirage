//! Admission must precede even the first poll of an HTTP request body.
use std::sync::{Arc, atomic::{AtomicBool, AtomicUsize, Ordering}};
use std::time::Duration;
use axum::{Router, body::{Body, Bytes}, http::{Request, StatusCode}};
use mirage_model_server::{engine::{BackendInfo, BackendRequest, BackendRun, Engine, EngineConfig, Job, RequestClass, SessionBackend}, mock::{MockBackend, MockConfig}, model_card::DEEPSEEK_V41_FLASH, testing::byte_level_tokenizer, v4_service::{ServiceConfig, V4Service, router}};
use serde_json::json;
use tower::ServiceExt;

struct Backend { mock: MockBackend, healthy: AtomicBool }
impl SessionBackend for Backend {
    fn info(&self) -> &BackendInfo { self.mock.info() }
    fn start(&self, request: BackendRequest) -> Result<BackendRun, String> { self.mock.start(request) }
    fn is_healthy(&self) -> bool { self.healthy.load(Ordering::SeqCst) }
    fn failure(&self) -> Option<String> { (!self.is_healthy()).then(|| "test backend exited".into()) }
}
fn setup() -> (Router, Arc<Engine>, Arc<Backend>) {
    setup_config(ServiceConfig { log_requests: false, ..ServiceConfig::for_card(&DEEPSEEK_V41_FLASH) })
}
fn setup_config(config: ServiceConfig) -> (Router, Arc<Engine>, Arc<Backend>) {
    let backend = Arc::new(Backend { mock: MockBackend::new(MockConfig { slots: vec![65536], vocab_size: 512, decode_delay: Duration::from_secs(60), ..MockConfig::default() }, Arc::new(|_| vec![32, 33])), healthy: AtomicBool::new(true) });
    let engine = Engine::new(backend.clone(), EngineConfig { max_queue: 1, ..EngineConfig::default() });
    let service = V4Service::new(&DEEPSEEK_V41_FLASH, engine.clone(), Arc::new(byte_level_tokenizer()), config).unwrap();
    (router(service), engine, backend)
}
fn job() -> Job {
    Job { request_id: "held".into(), prompt: vec![0, 32], eos_ids: vec![1], max_new_tokens: 2, affinity: None, class: RequestClass::Main, agent: None, sampling: None, rollback_points: vec![] }
}
fn request(path: &str, polls: Arc<AtomicUsize>) -> Request<Body> {
    let value = if path == "/v1/responses" { json!({"model":"m", "input":"hello", "max_output_tokens":2}) } else { json!({"model":"m", "max_tokens":2, "messages":[{"role":"user", "content":"hello"}]}) };
    let body = async_stream::stream! {
        polls.fetch_add(1, Ordering::SeqCst);
        yield Ok::<_, std::io::Error>(Bytes::from(value.to_string()));
    };
    Request::post(path).header("content-type", "application/json").body(Body::from_stream(body)).unwrap()
}

#[tokio::test]
async fn full_queue_rejects_all_generation_routes_without_polling_body() {
    let (app, engine, _) = setup();
    let mut active = engine.submit(job()).unwrap();
    active.recv().await.unwrap(); // Scheduled: first job owns the actual backend.
    let _queued = engine.submit(job()).unwrap();
    let mut observed = Vec::new();
    for path in ["/v1/messages", "/v1/chat/completions", "/v1/responses"] {
        let polls = Arc::new(AtomicUsize::new(0));
        let response = app.clone().oneshot(request(path, polls.clone())).await.unwrap();
        observed.push((path, response.status().as_u16(), polls.load(Ordering::SeqCst)));
    }
    assert_eq!(observed, vec![("/v1/messages", 529, 0), ("/v1/chat/completions", 503, 0), ("/v1/responses", 503, 0)]);
}

#[tokio::test]
async fn dead_backend_rejects_all_generation_routes_without_polling_body() {
    let (app, _, backend) = setup();
    backend.healthy.store(false, Ordering::SeqCst);
    let mut observed = Vec::new();
    for path in ["/v1/messages", "/v1/chat/completions", "/v1/responses"] {
        let polls = Arc::new(AtomicUsize::new(0));
        let response = app.clone().oneshot(request(path, polls.clone())).await.unwrap();
        observed.push((path, response.status(), polls.load(Ordering::SeqCst)));
    }
    assert_eq!(observed, vec![("/v1/messages", StatusCode::from_u16(529).unwrap(), 0), ("/v1/chat/completions", StatusCode::SERVICE_UNAVAILABLE, 0), ("/v1/responses", StatusCode::SERVICE_UNAVAILABLE, 0)]);
}

#[tokio::test]
async fn chunked_body_charges_are_aggregate_and_released_on_disconnect() {
    // Two stages may read concurrently, but together can retain only 256 bytes.
    let (app, engine, _) = setup_config(ServiceConfig { preprocess_max_bytes: 256, preprocess_concurrency: 2, log_requests: false, ..ServiceConfig::for_card(&DEEPSEEK_V41_FLASH) });
    for path in ["/v1/messages", "/v1/chat/completions", "/v1/responses", "/v1/messages/count_tokens"] {
        let (ready_tx, ready_rx) = tokio::sync::oneshot::channel();
        let held = Body::from_stream(async_stream::stream! {
            // Single-byte chunks exercise cumulative constant-space charging.
            for _ in 0..200 { yield Ok::<_, std::io::Error>(Bytes::from_static(b" ")); }
            let _ = ready_tx.send(());
            std::future::pending::<()>().await;
        });
        let first = tokio::spawn(app.clone().oneshot(Request::post("/v1/messages/count_tokens").body(held).unwrap()));
        ready_rx.await.unwrap();
        let polls = Arc::new(AtomicUsize::new(0));
        let response = app.clone().oneshot(request(path, polls.clone())).await.unwrap();
        assert!(matches!(response.status().as_u16(), 529 | 503), "{path}: {}", response.status());
        assert_eq!(polls.load(Ordering::SeqCst), 1);
        // The rejected request has returned both its request and generation lease.
        let reservation = engine.try_reserve().unwrap();
        drop(reservation);
        first.abort();
        assert!(first.await.unwrap_err().is_cancelled());
        let response = app.clone().oneshot(request("/v1/messages/count_tokens", Arc::new(AtomicUsize::new(0)))).await.unwrap();
        assert_eq!(response.status(), StatusCode::OK, "budget returned after {path}");
    }
}

#[tokio::test]
async fn rendered_segments_are_charged_and_errors_do_not_leak_reservations() {
    let body = json!({"model":"m", "max_tokens":2, "messages":[{"role":"user", "content":"hi"}]}).to_string();
    let (app, engine, _) = setup_config(ServiceConfig { preprocess_max_bytes: body.len(), log_requests: false, ..ServiceConfig::for_card(&DEEPSEEK_V41_FLASH) });
    for _ in 0..3 {
        let response = app.clone().oneshot(Request::post("/v1/messages").body(Body::from(body.clone())).unwrap()).await.unwrap();
        assert_eq!(response.status().as_u16(), 529, "body fits; rendered prompt exceeds budget");
        let a = engine.try_reserve().unwrap();
        let b = engine.try_reserve().unwrap();
        assert!(engine.try_reserve().is_err());
        drop((a, b));
    }
}

#[tokio::test]
async fn count_tokens_ignores_backend_death_and_generation_queue() {
    let (app, engine, backend) = setup();
    let a = engine.try_reserve().unwrap();
    let b = engine.try_reserve().unwrap();
    backend.healthy.store(false, Ordering::SeqCst);
    let response = app.oneshot(request("/v1/messages/count_tokens", Arc::new(AtomicUsize::new(0)))).await.unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    drop((a, b));
}

#[tokio::test]
async fn reservation_transfers_once_and_returns_after_queue_cancellation_and_validation() {
    let (_, engine, backend) = setup();
    let a = engine.try_reserve().unwrap();
    let b = engine.try_reserve().unwrap();
    assert!(engine.try_reserve().is_err());
    let mut active = engine.submit_reserved(job(), a).unwrap();
    active.recv().await.unwrap();
    let queued = engine.submit_reserved(job(), b).unwrap();
    assert!(engine.try_reserve().is_err());
    drop(queued);
    tokio::time::timeout(Duration::from_secs(1), async { while engine.queue_depth() != 0 { tokio::task::yield_now().await; } }).await.unwrap();
    let permit = engine.try_reserve().unwrap();
    let mut invalid = job(); invalid.prompt = vec![];
    assert!(engine.submit_reserved(invalid, permit).is_err());
    let permit = engine.try_reserve().unwrap();
    let mut oversized = job(); oversized.max_new_tokens = 100_000;
    assert!(engine.submit_reserved(oversized, permit).is_err());
    let permit = engine.try_reserve().unwrap();
    backend.healthy.store(false, Ordering::SeqCst);
    assert!(engine.submit_reserved(job(), permit).is_err());
    backend.healthy.store(true, Ordering::SeqCst);
    assert!(engine.try_reserve().is_ok());
}

#[tokio::test]
async fn byte_lease_is_shared_until_its_last_owner_and_never_overcharges() {
    use mirage_model_server::admission::PreprocessBudget;
    let budget = PreprocessBudget::new(2, 10, 1);
    let mut first = budget.try_enter().unwrap();
    for _ in 0..7 { first.try_charge(1).unwrap(); }
    let first = Arc::new(first);
    let owner = first.clone();
    let mut second = budget.try_enter().unwrap();
    second.try_charge(3).unwrap();
    assert!(second.try_charge(1).is_err());
    assert!(second.try_charge(usize::MAX).is_err());
    drop(first);
    assert!(second.try_charge(1).is_err());
    assert!(budget.try_enter().is_err());
    drop(owner);
    second.try_charge(7).unwrap();
    assert!(second.try_charge(1).is_err());
    drop(second);
    budget.try_enter().unwrap().try_charge(10).unwrap();
}

#[tokio::test]
async fn per_body_limit_still_applies_with_a_larger_aggregate_budget() {
    let (app, _, _) = setup_config(ServiceConfig { preprocess_max_bytes: 128 * 1024 * 1024, log_requests: false, ..ServiceConfig::for_card(&DEEPSEEK_V41_FLASH) });
    let polls = Arc::new(AtomicUsize::new(0));
    let counter = polls.clone();
    let body = Body::from_stream(async_stream::stream! {
        let chunk = Bytes::from(vec![b' '; 1024 * 1024]);
        for _ in 0..66 {
            counter.fetch_add(1, Ordering::SeqCst);
            yield Ok::<_, std::io::Error>(chunk.clone());
        }
    });
    let response = app.clone().oneshot(Request::post("/v1/messages").body(body).unwrap()).await.unwrap();
    assert_eq!(response.status(), StatusCode::PAYLOAD_TOO_LARGE);
    assert_eq!(polls.load(Ordering::SeqCst), 65, "stop at the first excess chunk");
    let response = app.oneshot(request("/v1/messages/count_tokens", Arc::new(AtomicUsize::new(0)))).await.unwrap();
    assert_eq!(response.status(), StatusCode::OK);
}

#[tokio::test]
async fn zero_waiting_queue_still_admits_one_active_request() {
    let (_, _, backend) = setup();
    let engine = Engine::new(backend, EngineConfig { max_queue: 0, ..EngineConfig::default() });
    let permit = engine.try_reserve().unwrap();
    assert!(engine.try_reserve().is_err());
    let mut events = engine.submit_reserved(job(), permit).unwrap();
    events.recv().await.unwrap();
    assert!(engine.try_reserve().is_err());
}

#[tokio::test]
async fn stalled_body_times_out_and_frees_the_heavy_permit() {
    // 2026-11-06: a client's upload stopped mid-body without closing its connection; the request kept
    // the single heavy permit while waiting for bytes, and every later request waited before reading its
    // own body. A body that delivers nothing for body_idle_timeout_ms now fails with 408 and frees it.
    let (app, engine, _) = setup_config(ServiceConfig { body_idle_timeout_ms: 200, log_requests: false, ..ServiceConfig::for_card(&DEEPSEEK_V41_FLASH) });
    for path in ["/v1/messages", "/v1/chat/completions", "/v1/responses", "/v1/messages/count_tokens"] {
        let stalled = Body::from_stream(async_stream::stream! {
            yield Ok::<_, std::io::Error>(Bytes::from_static(b"{\"model\":\"m\",\"messages\":["));
            std::future::pending::<()>().await;
        });
        let first = tokio::spawn(app.clone().oneshot(Request::post(path).header("content-type", "application/json").body(stalled).unwrap()));
        // A second request waits for the heavy permit without reading its body, then runs once the stall times out.
        tokio::time::sleep(Duration::from_millis(20)).await;
        let polls = Arc::new(AtomicUsize::new(0));
        let second = tokio::spawn(app.clone().oneshot(request("/v1/messages/count_tokens", polls.clone())));
        tokio::time::sleep(Duration::from_millis(50)).await;
        assert_eq!(polls.load(Ordering::SeqCst), 0, "{path}: the waiter read its body before the permit was free");
        let response = tokio::time::timeout(Duration::from_secs(5), first).await.expect("stalled request did not time out").unwrap().unwrap();
        assert_eq!(response.status(), StatusCode::REQUEST_TIMEOUT, "{path}");
        let response = tokio::time::timeout(Duration::from_secs(5), second).await.expect("waiter did not proceed").unwrap().unwrap();
        assert_eq!(response.status(), StatusCode::OK, "{path}: waiter after the stall");
        assert_eq!(polls.load(Ordering::SeqCst), 1);
        // Both leases are back: two generation reservations and the full byte budget.
        let (a, b) = (engine.try_reserve().unwrap(), engine.try_reserve().unwrap());
        drop((a, b));
    }
}
