//! Rust frontend <-> C++ `serve_session_stdio` interop over protocol v2.
//! Run with `MIRAGE_TEST_CXX_BACKEND=/path/to/mirage_session_backend_service_test
//! cargo test --test cxx_interop -- --ignored` (the C++ test binary serves a
//! fake model with `--serve-fake`).

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use mirage_model_server::engine::{
    Engine, EngineConfig, Job, JobEvent, RequestClass, Sampling, StopReason,
};
use mirage_model_server::session_backend::StdioSessionBackend;
use tokio::sync::mpsc;

fn job(id: &str, prompt: &[u32], max_new: u32) -> Job {
    Job {
        request_id: id.into(),
        prompt: prompt.to_vec(),
        eos_ids: vec![1],
        max_new_tokens: max_new,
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

fn tokens(events: &[JobEvent]) -> Vec<u32> {
    events
        .iter()
        .filter_map(|e| match e {
            JobEvent::Token(t) => Some(*t),
            _ => None,
        })
        .collect()
}

#[tokio::test]
#[ignore]
async fn rust_engine_drives_the_cxx_session_backend() {
    let Some(path) = std::env::var_os("MIRAGE_TEST_CXX_BACKEND").map(PathBuf::from) else {
        return;
    };
    let backend = Arc::new(
        StdioSessionBackend::spawn(&path, &["--serve-fake".to_string()])
            .await
            .unwrap(),
    );
    let engine = Engine::new(backend.clone(), EngineConfig::default());
    assert_eq!(engine.capacity(), 4096);
    assert_eq!(engine.backend_info().model, "deepseek-ai/DeepSeek-V4-Flash-0731");

    // The fake model emits EOS once its state reaches 64 positions.
    let prompt = [0u32, 2, 20, 21, 3, 5];
    let events = drain(engine.submit(job("c1", &prompt, 200)).unwrap()).await;
    let first = tokens(&events);
    assert_eq!(first.len(), 64 - prompt.len());
    assert!(matches!(events.last(), Some(JobEvent::Finished { stop: StopReason::Eos, .. })));
    assert_eq!(engine.slots()[0].tokens, 64);
    assert_eq!(engine.stats().desyncs, 0, "C++ digest equals the Rust mirror digest");

    // Continuation: the whole committed history is kept (no reset/replay).
    let mut next = prompt.to_vec();
    next.extend(&first);
    next.extend([1, 2, 22]);
    let events = drain(engine.submit(job("c2", &next, 1)).unwrap()).await;
    assert!(matches!(events.first(), Some(JobEvent::Scheduled { cached_tokens: 64, .. })));
    // The fake model is past its EOS point (64 positions), so it stops at once.
    assert!(matches!(events.last(), Some(JobEvent::Finished { stop: StopReason::Eos, completion_tokens: 0, .. })));
    assert_eq!(engine.stats().desyncs, 0);

    // Divergent prompt: recompute rollback inside the C++ engine.
    let events = drain(engine.submit(job("c3", &[0, 2, 99, 98, 97], 2)).unwrap()).await;
    assert!(matches!(events.first(), Some(JobEvent::Scheduled { cached_tokens: 0, .. })));
    assert!(matches!(events.last(), Some(JobEvent::Finished { .. })));
    assert_eq!(engine.stats().desyncs, 0);

    // Cancel over the pipe mid-decode.
    let mut rx = engine.submit(job("c4", &[0, 2, 30, 31, 3, 5], 3000)).unwrap();
    let mut seen = 0;
    while let Some(event) = rx.recv().await {
        if matches!(event, JobEvent::Token(_)) {
            seen += 1;
            if seen == 3 {
                break;
            }
        }
    }
    drop(rx);
    for _ in 0..1000 {
        if !engine.busy() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(2)).await;
    }
    let stats = engine.stats();
    assert_eq!(stats.cancelled, 1);
    assert_eq!(stats.desyncs, 0);
    assert!(engine.slots()[0].tokens < 64);

    // Sampling crosses the pipe to C++ (backend_ready.sampling) and is echoed
    // back bit for bit in `done`.
    assert!(engine.backend_info().sampling);
    let mut sampled = job("c5", &[0, 2, 40, 41, 3, 5], 4);
    sampled.sampling = Some(Sampling {
        temperature: 0.7,
        top_p: 0.95,
        top_k: 40,
        seed: 99,
    });
    let events = drain(engine.submit(sampled).unwrap()).await;
    assert!(matches!(events.last(), Some(JobEvent::Finished { .. })));
    let stats = engine.stats();
    assert_eq!((stats.sampled, stats.sampling_mismatches, stats.desyncs), (1, 0, 0));
    backend.shutdown().await.unwrap();
}
