//! Protocol-v2 mock token backend over stdio (no GPU).
//!
//! Speaks exactly the protocol of the C++ `--serve-session` backends so the
//! service, its subprocess plumbing, cancellation, prefix reuse, checkpoint
//! rollback and the auxiliary slot can be exercised end to end, including
//! from real Claude Code / Codex clients. Configuration: `MIRAGE_FRONTEND`
//! (model card, default `deepseek-v4.1`: identity and DSML spelling),
//! `MIRAGE_TOKENIZER` (optional; synthetic byte-level tokenizer otherwise),
//! `MIRAGE_MOCK_PROFILE` (readiness of a real backend, default the card's:
//! `v41-serve` = slots [1048576, 131072, 131072, 131072] (main + 3 side slots), exact rollback
//! with checkpoints, prefill chunk 32768, sampling, rollback points) and the
//! `MIRAGE_MOCK_*` overrides and scripts documented in `mock.rs`.

use std::collections::HashMap;
use std::io::{BufRead, Write};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, mpsc};

use mirage_model_server::engine::BackendRequest;
use mirage_model_server::mock::{self, MockCore};
use mirage_model_server::session_backend::{SCHEMA_VERSION, WireEvent, WireRequest};
use mirage_model_server::{model_card, testing};

enum Command {
    Generate(BackendRequest, Arc<AtomicBool>),
    Invalid(String, String),
}

fn write_line(out: &mut impl Write, event: &WireEvent) -> Result<(), String> {
    let line = serde_json::to_string(event).map_err(|error| error.to_string())?;
    writeln!(out, "{line}")
        .and_then(|_| out.flush())
        .map_err(|error| format!("stdout: {error}"))
}

fn main() -> Result<(), String> {
    let frontend = std::env::var("MIRAGE_FRONTEND").unwrap_or_else(|_| "deepseek-v4.1".into());
    let card = model_card::by_frontend(&frontend)
        .ok_or_else(|| format!("unsupported MIRAGE_FRONTEND: {frontend}"))?;
    let tokenizer = Arc::new(match std::env::var_os("MIRAGE_TOKENIZER") {
        Some(path) if !path.is_empty() => model_card::load_tokenizer(card, Path::new(&path), false)?,
        _ => testing::byte_level_tokenizer(),
    });
    let config = mock::config_from_env(card)?;
    eprintln!(
        "[mock] {} profile: slots {:?} rollback {:?} chunk {} sampling {} rollback_points {} checkpoints {}/{} interval {}",
        config.model,
        config.slots,
        config.rollback,
        config.prefill_chunk,
        config.sampling,
        config.rollback_points,
        config.checkpoints,
        config.aux_checkpoints,
        config.checkpoint_interval
    );
    let mut core = MockCore::new(config, mock::script_from_env(card, tokenizer)?);
    let stdout = std::io::stdout();
    let mut out = stdout.lock();
    write_line(&mut out, &WireEvent::ready(&core.info()))?;

    let flags: Arc<Mutex<HashMap<String, Arc<AtomicBool>>>> = Arc::default();
    let (tx, rx) = mpsc::channel::<Command>();
    let reader_flags = flags.clone();
    std::thread::spawn(move || {
        for line in std::io::stdin().lock().lines() {
            let Ok(line) = line else { break };
            if line.trim().is_empty() {
                continue;
            }
            let command = match serde_json::from_str::<WireRequest>(&line) {
                Ok(WireRequest::Cancel { request_id, .. }) => {
                    if let Some(flag) = reader_flags.lock().expect("flags").get(&request_id) {
                        flag.store(true, Ordering::SeqCst);
                    }
                    continue;
                }
                Ok(request @ WireRequest::Generate { .. }) => {
                    let id = match &request {
                        WireRequest::Generate { request_id, .. } => request_id.clone(),
                        WireRequest::Cancel { .. } => String::new(),
                    };
                    match request.into_backend_request() {
                        Some(request) => {
                            let flag = Arc::new(AtomicBool::new(false));
                            reader_flags
                                .lock()
                                .expect("flags")
                                .insert(id, flag.clone());
                            Command::Generate(request, flag)
                        }
                        None => Command::Invalid(id, "keep_digest differs".into()),
                    }
                }
                Err(error) => Command::Invalid(String::new(), format!("invalid request: {error}")),
            };
            if tx.send(command).is_err() {
                break;
            }
        }
    });
    for command in rx {
        match command {
            Command::Generate(request, flag) => {
                let mut failed: Option<String> = None;
                core.generate(&request, &flag, &mut |event| {
                    if failed.is_none() {
                        let line = WireEvent::from_backend(&request.request_id, &event);
                        if let Err(error) = write_line(&mut out, &line) {
                            failed = Some(error);
                        }
                    }
                });
                flags.lock().expect("flags").remove(&request.request_id);
                if let Some(error) = failed {
                    return Err(error);
                }
            }
            Command::Invalid(request_id, message) => write_line(
                &mut out,
                &WireEvent::Error {
                    schema_version: SCHEMA_VERSION,
                    request_id,
                    message,
                },
            )?,
        }
    }
    Ok(())
}
