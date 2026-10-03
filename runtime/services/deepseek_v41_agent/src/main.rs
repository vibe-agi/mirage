//! `mirage-model-server`: the agent-facing HTTP service over a protocol-v2
//! session backend.
//!
//! Environment:
//! - `MIRAGE_FRONTEND`: the model card, `deepseek-v4.1` (default) or
//!   `deepseek-v4-0731` (see `model_card.rs`).
//! - `MIRAGE_BACKEND`: the backend executable (arguments in
//!   `MIRAGE_BACKEND_ARGS`, whitespace separated), or `mock` for the
//!   in-process mock (`MIRAGE_MOCK_*`, see `mock.rs`).
//! - `MIRAGE_TOKENIZER`: the checkpoint `tokenizer.json`, SHA-256 pinned by the
//!   card unless `MIRAGE_ALLOW_UNVERIFIED_TOKENIZER=1` (which also admits a
//!   backend reporting another model or vocabulary); the mock falls back to a
//!   synthetic byte-level tokenizer when it is unset.
//! - `MIRAGE_BACKEND_STALL_WARN_S` (default 60; 0 = off): log when a running
//!   request has had no backend event for that long; `MIRAGE_BACKEND_STALL_S`
//!   (default 0 = off): declare the backend dead after that much silence (the
//!   request fails as unavailable, new ones are refused). A dead backend (exit,
//!   end of output, broken input) is always detected at once.
//! - `SERVER_ADDR` (default `127.0.0.1:8888`) and the service settings of
//!   `v4_service.rs` (`MIRAGE_REASONING_EFFORT_CAP`, sampling defaults,
//!   `MIRAGE_MEM_FLOOR_GIB`, ...).

use std::net::SocketAddr;
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use mirage_model_server::engine::{Engine, EngineConfig, SessionBackend};
use mirage_model_server::mock::{self, MockBackend};
use mirage_model_server::model_card::{self, ModelCard};
use mirage_model_server::server;
use mirage_model_server::session_backend::StdioSessionBackend;
use mirage_model_server::testing;
use mirage_model_server::v4_service::{self, V4Service};

fn env_usize(name: &str, default: usize) -> Result<usize, String> {
    match std::env::var(name) {
        Ok(value) if !value.is_empty() => value
            .parse()
            .map_err(|_| format!("{name} is invalid: {value}")),
        _ => Ok(default),
    }
}

async fn serve(card: &'static ModelCard, address: SocketAddr) -> Result<(), Box<dyn std::error::Error>> {
    let backend_spec = std::env::var("MIRAGE_BACKEND")
        .ok()
        .filter(|value| !value.is_empty())
        .ok_or("MIRAGE_BACKEND is required (executable path or `mock`)")?;
    let is_mock = backend_spec == "mock";
    let unverified = std::env::var("MIRAGE_ALLOW_UNVERIFIED_TOKENIZER").as_deref() == Ok("1");
    let tokenizer = Arc::new(match std::env::var_os("MIRAGE_TOKENIZER") {
        Some(path) if !path.is_empty() => model_card::load_tokenizer(card, Path::new(&path), !unverified)?,
        _ if is_mock => testing::byte_level_tokenizer(),
        _ => return Err("MIRAGE_TOKENIZER is required".into()),
    });
    let stall_warn = env_usize("MIRAGE_BACKEND_STALL_WARN_S", 60)?;
    let stall_fail = env_usize("MIRAGE_BACKEND_STALL_S", 0)?;
    let (backend, stdio): (Arc<dyn SessionBackend>, Option<Arc<StdioSessionBackend>>) =
        if is_mock {
            let config = mock::config_from_env(card)?;
            let backend = MockBackend::new(config, mock::script_from_env(card, tokenizer.clone())?);
            (Arc::new(backend), None)
        } else {
            let args: Vec<String> = std::env::var("MIRAGE_BACKEND_ARGS")
                .unwrap_or_default()
                .split_whitespace()
                .map(str::to_string)
                .collect();
            let stdio =
                Arc::new(StdioSessionBackend::spawn(Path::new(&backend_spec), &args).await?);
            if stall_warn > 0 || stall_fail > 0 {
                let secs = |value: usize| Duration::from_secs(value as u64);
                let warn = if stall_warn > 0 { secs(stall_warn) } else { secs(stall_fail) };
                stdio.watch_stalls(warn, (stall_fail > 0).then(|| secs(stall_fail)));
            }
            (stdio.clone(), Some(stdio))
        };
    let info = backend.info().clone();
    if !is_mock
        && !unverified
        && (info.model != card.backend_model || info.vocab_size != card.vocab_size)
    {
        return Err(format!(
            "backend identity {} / vocab {} differs from {} / {}",
            info.model, info.vocab_size, card.backend_model, card.vocab_size
        )
        .into());
    }
    let engine = Engine::new(
        backend,
        EngineConfig {
            max_queue: env_usize("MIRAGE_QUEUE_DEPTH", 16)?,
            min_reuse_tokens: env_usize("MIRAGE_MIN_REUSE_TOKENS", 64)?,
            // V11f: a new conversation forks from a slot sharing this many more tokens (0 = never fork).
            min_fork_gain: match env_usize("MIRAGE_MIN_FORK_GAIN", 1024)? {
                0 => usize::MAX,
                gain => gain,
            },
        },
    );
    let config = v4_service::ServiceConfig::from_env(card)?;
    eprintln!(
        "[mirage] {} frontend on {address}: backend={} slots={:?} rollback={:?} prefill_chunk={} sampling={} rollback_points={} fork={} effort default={} cap={} mem_floor={} stall warn={} fail={}",
        card.frontend,
        info.model,
        info.slots,
        info.rollback,
        info.prefill_chunk,
        info.sampling,
        info.rollback_points,
        info.fork,
        card.effort_label(config.default_effort),
        config.effort_cap.map_or("none".into(), |cap| card.effort_label(cap)),
        config.mem_floor.map_or("off".into(), |floor| format!("{} MiB", floor >> 20)),
        if stall_warn > 0 { format!("{stall_warn} s") } else { "off".into() },
        if stall_fail > 0 { format!("{stall_fail} s") } else { "off".into() },
    );
    let service = V4Service::new(card, engine, tokenizer, config)?;
    server::serve_router(v4_service::router(service), address, async move {
        match stdio {
            Some(stdio) => stdio.shutdown().await,
            None => Ok(()),
        }
    })
    .await
}

async fn async_main() -> Result<(), Box<dyn std::error::Error>> {
    let address: SocketAddr = std::env::var("SERVER_ADDR")
        .unwrap_or_else(|_| "127.0.0.1:8888".to_string())
        .parse()?;
    let frontend = std::env::var("MIRAGE_FRONTEND").unwrap_or_else(|_| "deepseek-v4.1".to_string());
    let card = model_card::by_frontend(&frontend).ok_or_else(|| {
        format!(
            "unsupported MIRAGE_FRONTEND: {frontend} (supported: {})",
            model_card::CARDS.map(|card| card.frontend).join(", ")
        )
    })?;
    serve(card, address).await
}

fn run<F>(future: F) -> Result<(), Box<dyn std::error::Error>>
where
    F: std::future::Future<Output = Result<(), Box<dyn std::error::Error>>>,
{
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()?;
    let result = runtime.block_on(future);
    // HTTP/backend cleanup already consumed its shutdown budget. Do not let
    // Runtime::drop add an unbounded wait for detached spawn_blocking work.
    // Those threads may continue until the binary exits; they are not cancelled.
    runtime.shutdown_timeout(Duration::ZERO);
    result
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    run(async_main())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::process::{Command, Stdio};
    use std::time::Instant;

    #[test]
    fn shutdown_runtime_does_not_wait_for_blocking_work() {
        for outcome in ["ok", "error"] {
            let mut child = Command::new(std::env::current_exe().unwrap())
                .args(["--exact", "tests::shutdown_runtime_child", "--ignored"])
                .env("MIRAGE_TEST_SHUTDOWN_OUTCOME", outcome)
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .spawn()
                .unwrap();
            let start = Instant::now();
            let status = loop {
                if let Some(status) = child.try_wait().unwrap() {
                    break Some(status);
                }
                if start.elapsed() > Duration::from_secs(2) {
                    child.kill().unwrap();
                    child.wait().unwrap();
                    break None;
                }
                std::thread::sleep(Duration::from_millis(10));
            };
            let status = status.expect("runtime drop waited for live blocking work; child killed/reaped");
            assert_eq!(status.code(), Some(if outcome == "ok" { 0 } else { 17 }));
        }
    }

    #[test]
    #[ignore = "launched only by the watchdog parent test"]
    fn shutdown_runtime_child() {
        let outcome = std::env::var("MIRAGE_TEST_SHUTDOWN_OUTCOME").expect("watchdog parent only");
        let result = run(async {
            let (tx, rx) = tokio::sync::oneshot::channel();
            tokio::task::spawn_blocking(move || {
                tx.send(()).unwrap();
                loop {
                    std::thread::park();
                }
            });
            rx.await.unwrap();
            if outcome == "error" {
                Err("shutdown failure".into())
            } else {
                Ok(())
            }
        });
        std::process::exit(if result.is_err() { 17 } else { 0 });
    }
}
