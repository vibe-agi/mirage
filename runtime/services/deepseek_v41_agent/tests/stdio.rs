//! Protocol-v2 subprocess path: the engine drives the `mirage-mock-backend`
//! binary through `StdioSessionBackend`, exactly as it drives the C++
//! `--serve-session` backend.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use mirage_model_server::engine::{
    Engine, EngineConfig, Job, JobEvent, RequestClass, Rollback, Sampling, SessionBackend, StopReason,
};
use mirage_model_server::session_backend::StdioSessionBackend;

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

async fn drain(mut rx: mirage_model_server::engine::JobEvents) -> Vec<JobEvent> {
    let mut events = Vec::new();
    while let Some(event) = rx.recv().await {
        events.push(event);
    }
    events
}

fn tokens_of(events: &[JobEvent]) -> Vec<u32> {
    events
        .iter()
        .filter_map(|e| match e {
            JobEvent::Token(t) => Some(*t),
            _ => None,
        })
        .collect()
}

const REPLY: &str = "hello from stdio, a reply long enough to be cancelled while it is still being decoded by the mock backend.";

// Capture only this fixture's stderr. The shell replaces itself with the real
// backend, preserving the child process watched/reaped by StdioSessionBackend.
struct FixtureStderr {
    directory: PathBuf,
}

impl FixtureStderr {
    fn new() -> Self {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let directory = std::env::temp_dir().join(format!(
            "mirage-stdio-fixture-{}-{nonce}",
            std::process::id()
        ));
        std::fs::create_dir(&directory).unwrap();
        Self { directory }
    }

    async fn spawn(&self, binary: &Path, label: &str) -> StdioSessionBackend {
        let stderr = self.directory.join("backend.stderr");
        let mut capture = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&stderr)
            .unwrap();
        writeln!(capture, "=== {label}: {} ===", binary.display()).unwrap();
        // Paths are positional arguments, never interpolated into shell code.
        let args = [
            "-c".into(),
            "exec \"$1\" 2>>\"$2\"".into(),
            "mirage-stdio-fixture".into(),
            binary.to_str().unwrap().into(),
            stderr.to_str().unwrap().into(),
        ];
        StdioSessionBackend::spawn(Path::new("/bin/sh"), &args)
            .await
            .unwrap()
    }
}

impl Drop for FixtureStderr {
    fn drop(&mut self) {
        if std::thread::panicking() {
            let stderr = self.directory.join("backend.stderr");
            let diagnostics = std::fs::read_to_string(&stderr)
                .unwrap_or_else(|error| format!("cannot read captured fixture stderr: {error}"));
            eprintln!(
                "fixture stderr retained at {}:\n{diagnostics}",
                stderr.display()
            );
        } else {
            std::fs::remove_dir_all(&self.directory).unwrap();
        }
    }
}

// The binary reads its configuration from the environment it inherits; tests
// in this file share one process environment, so they run in one test.
#[tokio::test]
async fn engine_over_stdio_mock_backend() {
    let binary = Path::new(env!("CARGO_BIN_EXE_mirage-mock-backend"));
    let fixture_stderr = FixtureStderr::new();
    // Default: the DeepSeek-V4.1 card and the readiness of the target
    // `v41_serve --serve-session` backend.
    // SAFETY: single-threaded test setup before each child is spawned.
    unsafe {
        for name in ["MIRAGE_FRONTEND", "MIRAGE_MOCK_PROFILE", "MIRAGE_MOCK_SLOTS", "MIRAGE_MOCK_ROLLBACK"] {
            std::env::remove_var(name);
        }
    }
    let target = fixture_stderr.spawn(binary, "default V4.1").await;
    let info = target.info().clone();
    assert_eq!(info.model, "deepseek-ai/DeepSeek-V4.1-Flash");
    assert_eq!(info.vocab_size, 129_280);
    assert_eq!(info.slots, vec![1_048_576, 131_072, 131_072, 131_072], "main + 3 side slots");
    assert_eq!(info.rollback, Rollback::Exact);
    assert_eq!(info.prefill_chunk, 32_768);
    assert!(info.sampling && info.rollback_points && info.fork);
    // A fork over the pipe: a subagent's slot starts from a sibling's
    // shared-prefix checkpoint (V11f), digest-checked by the child.
    let target = Arc::new(target);
    let engine = Engine::new(
        target.clone(),
        EngineConfig {
            min_fork_gain: 100,
            ..EngineConfig::default()
        },
    );
    let shared: Vec<u32> = (2000..2300).collect();
    let mut fork_jobs = Vec::new();
    for (id, own) in [("a", 5000u32), ("b", 6000)] {
        let mut prompt = shared.clone();
        prompt.extend(own..own + 40);
        let mut agent = job(id, &prompt, 4);
        agent.agent = Some(id.into());
        agent.rollback_points = vec![300];
        fork_jobs.push(drain(engine.submit(agent).unwrap()).await);
    }
    assert!(matches!(fork_jobs[1].first(), Some(JobEvent::Scheduled { slot: 2, cached_tokens: 300, .. })));
    assert!(matches!(fork_jobs[1].last(), Some(JobEvent::Finished { reused: 300, .. })), "{:?}", fork_jobs[1].last());
    assert_eq!((engine.stats().forks, engine.stats().desyncs), (1, 0));
    drop(engine);
    target.shutdown().await.unwrap();
    // The first stage of v41_serve (S1): one 512-position slot, recompute,
    // scalar prefill, greedy only; the service accepts it as it is.
    unsafe { std::env::set_var("MIRAGE_MOCK_PROFILE", "v41-serve-s1") };
    let s1 = fixture_stderr.spawn(binary, "v41-serve-s1").await;
    let info = s1.info().clone();
    assert_eq!((info.slots.clone(), info.rollback, info.prefill_chunk, info.sampling, info.rollback_points),
               (vec![512], Rollback::Recompute, 1, false, false));
    s1.shutdown().await.unwrap();
    // The V4-0731 card's backend.
    unsafe {
        std::env::remove_var("MIRAGE_MOCK_PROFILE");
        std::env::set_var("MIRAGE_FRONTEND", "deepseek-v4-0731");
    }
    let v4 = fixture_stderr.spawn(binary, "V4-0731").await;
    assert_eq!(v4.info().model, "deepseek-ai/DeepSeek-V4-Flash-0731");
    assert_eq!(v4.info().prefill_chunk, 16_384);
    v4.shutdown().await.unwrap();

    // SAFETY: as above.
    unsafe {
        std::env::remove_var("MIRAGE_FRONTEND");
        std::env::set_var("MIRAGE_MOCK_PROFILE", "plain");
        std::env::set_var("MIRAGE_MOCK_SLOTS", "4096");
        std::env::set_var("MIRAGE_MOCK_DECODE_MS", "2");
        std::env::set_var("MIRAGE_MOCK_REPLY", REPLY);
        std::env::remove_var("MIRAGE_TOKENIZER");
    }
    let backend = Arc::new(fixture_stderr.spawn(binary, "plain").await);
    let engine = Engine::new(backend.clone(), EngineConfig::default());
    assert_eq!(engine.capacity(), 4096);

    // Prompt ends with the chat-mode generation prefix; one token per byte.
    let prompt = [0u32, 2, 20, 21, 3, 5];
    let events = drain(engine.submit(job("s1", &prompt, 256)).unwrap()).await;
    let generated: Vec<u32> = events
        .iter()
        .filter_map(|e| match e {
            JobEvent::Token(t) => Some(*t),
            _ => None,
        })
        .collect();
    assert_eq!(generated.len(), REPLY.len());
    assert!(matches!(
        events.last(),
        Some(JobEvent::Finished { stop: StopReason::Eos, .. })
    ));
    assert_eq!(engine.slots()[0].tokens, prompt.len() + generated.len());

    // Next turn extends the history: full reuse, digest verified by the child.
    let mut next = prompt.to_vec();
    next.extend(&generated);
    next.extend([1, 2, 22, 3, 5]);
    let events = drain(engine.submit(job("s2", &next, 256)).unwrap()).await;
    assert!(matches!(
        events.first(),
        Some(JobEvent::Scheduled { cached_tokens, .. }) if *cached_tokens == prompt.len() + generated.len()
    ));
    assert_eq!(engine.stats().desyncs, 0);

    // Sampling parameters cross the pipe and come back in `done`.
    assert!(engine.backend_info().sampling);
    let mut history = next.clone();
    history.extend(tokens_of(&events));
    history.extend([1, 2, 23, 3, 5]);
    let mut sampled = job("s-sampled", &history, 8);
    sampled.sampling = Some(Sampling {
        temperature: 1.0,
        top_p: 0.95,
        top_k: 20,
        seed: 1 << 62,
    });
    let events = drain(engine.submit(sampled).unwrap()).await;
    assert!(matches!(events.last(), Some(JobEvent::Finished { .. })));
    let stats = engine.stats();
    assert_eq!((stats.sampled, stats.sampling_mismatches, stats.desyncs), (1, 0, 0));

    // Cancel mid-decode over stdio.
    let mut rx = engine.submit(job("s3", &next, 3000)).unwrap();
    let mut tokens = 0;
    while let Some(event) = rx.recv().await {
        if matches!(event, JobEvent::Token(_)) {
            tokens += 1;
            if tokens == 3 {
                break;
            }
        }
    }
    drop(rx);
    for _ in 0..500 {
        if !engine.busy() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    assert!(!engine.busy());
    let stats = engine.stats();
    assert_eq!(stats.cancelled, 1);
    assert_eq!(stats.desyncs, 0);
    let history = engine.slots()[0].tokens;
    assert!(history >= next.len() && history < next.len() + REPLY.len(), "{history}");
    backend.shutdown().await.unwrap();

    // Per-request statistics cross the pipe on `done` (MIRAGE_MOCK_STATS=1).
    // SAFETY: as above.
    unsafe { std::env::set_var("MIRAGE_MOCK_STATS", "1") };
    let reporting = Arc::new(fixture_stderr.spawn(binary, "plain with statistics").await);
    let engine = Engine::new(reporting.clone(), EngineConfig::default());
    let events = drain(engine.submit(job("x1", &prompt, 4)).unwrap()).await;
    let Some(JobEvent::Finished { stats: Some(stats), .. }) = events.last() else {
        panic!("done carried no statistics: {events:?}");
    };
    assert_eq!(stats, &mirage_model_server::mock::expert_stats(4, 4));
    reporting.shutdown().await.unwrap();
    unsafe { std::env::remove_var("MIRAGE_MOCK_STATS") };
}
