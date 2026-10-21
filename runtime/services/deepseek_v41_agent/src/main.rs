//! `mirage-model-server`: the agent-facing HTTP service over a protocol-v2
//! session backend, or explicit schema3 resident cursor serving.
//!
//! Environment:
//! - `MIRAGE_FRONTEND`: the model card, `deepseek-v4.1` (default) or
//!   `deepseek-v4-0731` (see `model_card.rs`).
//! - `MIRAGE_BACKEND`: the backend executable (arguments in
//!   `MIRAGE_BACKEND_ARGS`, whitespace separated), or `mock` for the
//!   in-process mock (`MIRAGE_MOCK_*`, see `mock.rs`).
//! - `MIRAGE_CURSOR_BACKEND=1`: negotiated cursor serving; positive bounds in
//!   `serving_config.rs` and `docs/operations/v41-cursor-serving.md`. The native
//!   child must independently enable `MIRAGE_V41_CURSOR_STDIO=1`.
//! - `MIRAGE_TOKENIZER`: the checkpoint `tokenizer.json`, SHA-256 pinned by the
//!   card unless `MIRAGE_ALLOW_UNVERIFIED_TOKENIZER=1`; the native NVFP4 card
//!   always requires its pinned tokenizer and target manifest. The mock falls
//!   back to a synthetic byte-level tokenizer when it is unset.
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
use serde::Deserialize;
use serde_json::Value;

use mirage_model_server::cursor_backend::CursorStdioBackend;
use mirage_model_server::engine::{Engine, EngineConfig, SessionBackend, TargetProvenance};
use mirage_model_server::mock::{self, MockBackend};
use mirage_model_server::model_card::{self, ModelCard};
use mirage_model_server::server;
use mirage_model_server::serving_config::CursorModeConfig;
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

// serde_json normally keeps the last duplicate object key.  Target manifests
// are activation credentials, so duplicate keys must fail before typed decode.
fn parse_unique_json(bytes: &[u8]) -> Result<Value, String> {
    struct Unique(Value);
    impl<'de> Deserialize<'de> for Unique {
        fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
            struct Visitor;
            impl<'de> serde::de::Visitor<'de> for Visitor {
                type Value = Unique;
                fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result { f.write_str("strict JSON") }
                fn visit_bool<E: serde::de::Error>(self, v: bool) -> Result<Unique, E> { Ok(Unique(v.into())) }
                fn visit_i64<E: serde::de::Error>(self, v: i64) -> Result<Unique, E> { Ok(Unique(v.into())) }
                fn visit_u64<E: serde::de::Error>(self, v: u64) -> Result<Unique, E> { Ok(Unique(v.into())) }
                fn visit_f64<E: serde::de::Error>(self, v: f64) -> Result<Unique, E> {
                    serde_json::Number::from_f64(v).map(|n| Unique(n.into())).ok_or_else(|| E::custom("nonfinite JSON"))
                }
                fn visit_str<E: serde::de::Error>(self, v: &str) -> Result<Unique, E> { Ok(Unique(v.into())) }
                fn visit_string<E: serde::de::Error>(self, v: String) -> Result<Unique, E> { Ok(Unique(v.into())) }
                fn visit_unit<E: serde::de::Error>(self) -> Result<Unique, E> { Ok(Unique(Value::Null)) }
                fn visit_seq<A: serde::de::SeqAccess<'de>>(self, mut a: A) -> Result<Unique, A::Error> {
                    let mut v = Vec::new(); while let Some(Unique(x)) = a.next_element()? { v.push(x); } Ok(Unique(v.into()))
                }
                fn visit_map<A: serde::de::MapAccess<'de>>(self, mut a: A) -> Result<Unique, A::Error> {
                    let mut v = serde_json::Map::new();
                    while let Some(key) = a.next_key::<String>()? {
                        if v.contains_key(&key) { return Err(serde::de::Error::custom("duplicate JSON key")); }
                        let Unique(value) = a.next_value()?; v.insert(key, value);
                    }
                    Ok(Unique(v.into()))
                }
            }
            d.deserialize_any(Visitor)
        }
    }
    let mut de = serde_json::Deserializer::from_slice(bytes);
    let Unique(value) = Unique::deserialize(&mut de).map_err(|e| format!("invalid target manifest: {e}"))?;
    de.end().map_err(|e| format!("trailing target manifest data: {e}"))?;
    Ok(value)
}

fn read_target_manifest(path: &str) -> Result<TargetProvenance, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("cannot read target manifest: {e}"))?;
    let value = parse_unique_json(&bytes)?;
    let object = value.as_object().ok_or("target manifest must be an object")?;
    let exact = if object.get("kind").and_then(Value::as_str) == Some("mirage.v41.pipeline-target") {
        object.len() == 19
    } else { match object.get("schema_version").and_then(Value::as_u64) {
        Some(1) => object.len() == 16 && !object.contains_key("release_build_id"),
        Some(2) => object.len() == 17 && object.contains_key("release_build_id"),
        Some(3) => object.len() == 20,
        _ => false,
    }};
    if !exact { return Err("target manifest field set differs".into()); }
    let p: TargetProvenance = serde_json::from_value(value).map_err(|e| format!("invalid target manifest: {e}"))?;
    p.validate_target()?;
    Ok(p)
}

fn read_nvfp4_manifest(path: &str) -> Result<TargetProvenance, String> {
    let p = read_target_manifest(path)?;
    p.validate_nvfp4()?;
    Ok(p)
}

enum ChildBackend {
    Serial(Arc<StdioSessionBackend>),
    Cursor(Arc<CursorStdioBackend>),
}
impl ChildBackend {
    async fn shutdown(&self) -> Result<(), String> {
        match self {
            Self::Serial(child) => child.shutdown().await,
            Self::Cursor(child) => child.shutdown().await,
        }
    }
}

async fn serve(
    card: &'static ModelCard,
    address: SocketAddr,
) -> Result<(), Box<dyn std::error::Error>> {
    let mode = CursorModeConfig::from_env()?;
    let backend_spec = std::env::var("MIRAGE_BACKEND")
        .ok()
        .filter(|value| !value.is_empty())
        .ok_or("MIRAGE_BACKEND is required (executable path or `mock`)")?;
    let is_mock = backend_spec == "mock";
    let unverified = std::env::var("MIRAGE_ALLOW_UNVERIFIED_TOKENIZER").as_deref() == Ok("1");
    let expected = match std::env::var("MIRAGE_TARGET_MANIFEST") {
        Ok(path) => Some(if card.requires_nvfp4 { read_nvfp4_manifest(&path)? } else { read_target_manifest(&path)? }),
        Err(_) if card.requires_nvfp4 => return Err("NVFP4 requires MIRAGE_TARGET_MANIFEST".into()),
        Err(_) => None,
    };
    if let Some(target) = &expected { card.validate_target(target)?; }
    let tokenizer = Arc::new(match std::env::var_os("MIRAGE_TOKENIZER") {
        Some(path) if !path.is_empty() => {
            model_card::load_tokenizer(card, Path::new(&path), !unverified || card.requires_nvfp4 || expected.is_some())?
        }
        _ if is_mock && expected.is_none() => testing::byte_level_tokenizer(),
        _ => return Err("MIRAGE_TOKENIZER is required".into()),
    });
    // Configuration errors precede child creation. The serial watcher never
    // observes resident queue time; operation liveness belongs to transport.
    let (stall_warn, stall_fail) = if matches!(mode, CursorModeConfig::Serial) {
        (
            env_usize("MIRAGE_BACKEND_STALL_WARN_S", 60)?,
            env_usize("MIRAGE_BACKEND_STALL_S", 0)?,
        )
    } else {
        (0, 0)
    };
    let engine_config = EngineConfig {
        max_queue: env_usize("MIRAGE_QUEUE_DEPTH", 16)?,
        min_reuse_tokens: env_usize("MIRAGE_MIN_REUSE_TOKENS", 64)?,
        min_fork_gain: match env_usize("MIRAGE_MIN_FORK_GAIN", 1024)? {
            0 => usize::MAX,
            gain => gain,
        },
    };
    let mut config = v4_service::ServiceConfig::from_env(card)?;
    if let Some(target) = expected.as_ref().filter(|p| p.is_selected()) {
        if std::env::var("MIRAGE_SERVED_MODEL").is_ok_and(|s| !s.is_empty() && s != target.served_model()) {
            return Err("MIRAGE_SERVED_MODEL differs from admitted target".into());
        }
        config.select_target(target)?;
        if std::env::var("MIRAGE_MODEL_ALIASES").is_ok_and(|s| s.split(',').map(str::trim).any(|a| !a.is_empty() && a != target.served_model())) {
            return Err("MIRAGE_MODEL_ALIASES differs from admitted target".into());
        }
    }
    let args: Vec<String> = std::env::var("MIRAGE_BACKEND_ARGS")
        .unwrap_or_default()
        .split_whitespace()
        .map(str::to_string)
        .collect();
    let (backend, child): (Arc<dyn SessionBackend>, Option<ChildBackend>) = match &mode {
        CursorModeConfig::Resident { transport, .. } => {
            let child = Arc::new(
                CursorStdioBackend::spawn(Path::new(&backend_spec), &args, *transport).await?,
            );
            (child.clone(), Some(ChildBackend::Cursor(child)))
        }
        CursorModeConfig::Serial if is_mock => {
            let mock_config = mock::config_from_env(card)?;
            (
                Arc::new(MockBackend::new(
                    mock_config,
                    mock::script_from_env(card, tokenizer.clone())?,
                )),
                None,
            )
        }
        CursorModeConfig::Serial => {
            let child =
                Arc::new(StdioSessionBackend::spawn(Path::new(&backend_spec), &args).await?);
            if stall_warn > 0 || stall_fail > 0 {
                let secs = |value: usize| Duration::from_secs(value as u64);
                let warn = if stall_warn > 0 {
                    secs(stall_warn)
                } else {
                    secs(stall_fail)
                };
                child.watch_stalls(warn, (stall_fail > 0).then(|| secs(stall_fail)));
            }
            (child.clone(), Some(ChildBackend::Serial(child)))
        }
    };
    let setup = (|| -> Result<V4Service, String> {
        mode.validate_backend(backend.as_ref())?;
        let info = backend.info().clone();
        if expected.is_some() || card.requires_nvfp4 || (!is_mock && !unverified) {
            card.validate_backend(&info, expected.as_ref())?;
        }
        let engine = match &mode {
            CursorModeConfig::Serial => Engine::new(backend, engine_config),
            CursorModeConfig::Resident { resident, .. } => {
                Engine::new_resident(backend, engine_config, resident.clone())?
            }
        };
        if let Some(status) = engine.resident_status() {
            eprintln!(
                "[mirage] joint effective_limit={} negotiated_max_rows={}",
                status.joint.effective_limit, status.joint.negotiated_max_rows
            );
        }
        eprintln!(
            "[mirage] {} frontend on {address}: mode={} backend={} slots={:?} rollback={:?} prefill_chunk={} sampling={} rollback_points={} fork={} effort default={} cap={} mem_floor={} stall warn={} fail={}",
            card.frontend,
            if matches!(mode, CursorModeConfig::Resident { .. }) {
                "resident"
            } else {
                "serial"
            },
            info.model,
            info.slots,
            info.rollback,
            info.prefill_chunk,
            info.sampling,
            info.rollback_points,
            info.fork,
            card.effort_label(config.default_effort),
            config
                .effort_cap
                .map_or("none".into(), |cap| card.effort_label(cap)),
            config
                .mem_floor
                .map_or("off".into(), |floor| format!("{} MiB", floor >> 20)),
            if stall_warn > 0 {
                format!("{stall_warn} s")
            } else {
                "off".into()
            },
            if stall_fail > 0 {
                format!("{stall_fail} s")
            } else {
                "off".into()
            },
        );
        V4Service::new(card, engine, tokenizer, config)
    })();
    let service = match setup {
        Ok(service) => service,
        Err(error) => {
            // Identity, capacity, Engine and frontend validation may fail after
            // handshake. Await bounded reaping even when an actor owns an Arc.
            if let Some(child) = &child {
                if let Err(cleanup) = child.shutdown().await {
                    return Err(format!("{error}; backend cleanup: {cleanup}").into());
                }
            }
            return Err(error.into());
        }
    };
    server::serve_router(v4_service::router(service), address, async move {
        match child {
            Some(child) => child.shutdown().await,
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
    fn cursor_configuration_bounds_and_mode() {
        use mirage_model_server::serving_config::CursorModeConfig;
        let parse = |settings: &[(&str, &str)]| {
            CursorModeConfig::parse(|name| {
                settings
                    .iter()
                    .find(|(key, _)| *key == name)
                    .map(|(_, value)| value.to_string())
            })
        };
        assert!(matches!(parse(&[]).unwrap(), CursorModeConfig::Serial));
        let CursorModeConfig::Resident {
            transport,
            resident,
        } = parse(&[("MIRAGE_CURSOR_BACKEND", "1")]).unwrap()
        else {
            panic!("explicit resident mode")
        };
        assert_eq!(resident.namespace, "default");
        assert_eq!(resident.max_active, None);
        assert_eq!(resident.quantum, 256);
        assert_eq!(resident.prefill_duty_percent, 100);
        use mirage_model_server::resident_scheduler::PrefillScheduling;
        assert_eq!(resident.prefill_scheduling, PrefillScheduling::Fixed);
        for value in ["", " ", "Adaptive", "adaptive ", "unknown"] {
            assert!(
                parse(&[
                    ("MIRAGE_CURSOR_BACKEND", "1"),
                    ("MIRAGE_CURSOR_PREFILL_SCHEDULING", value)
                ])
                .is_err()
            );
            assert!(matches!(
                parse(&[("MIRAGE_CURSOR_PREFILL_SCHEDULING", value)]).unwrap(),
                CursorModeConfig::Serial
            ));
        }
        let CursorModeConfig::Resident {
            resident: adaptive, ..
        } = parse(&[
            ("MIRAGE_CURSOR_BACKEND", "1"),
            ("MIRAGE_CURSOR_PREFILL_SCHEDULING", "adaptive"),
        ])
        .unwrap()
        else {
            panic!("resident")
        };
        assert_eq!(adaptive.prefill_scheduling, PrefillScheduling::Adaptive);
        assert_eq!(resident.max_prompt_bytes, 64 << 20);
        assert_eq!(transport.ready_timeout, Duration::from_secs(300));
        assert_eq!(transport.operation_timeout, Duration::from_secs(120));
        assert_eq!(transport.shutdown_timeout, Duration::from_secs(5));
        assert_eq!(resident.queue_timeout, Duration::from_secs(900));
        assert_eq!(resident.request_timeout, Duration::from_secs(7200));
        assert_eq!(resident.cancel_timeout, Duration::from_secs(150));
        assert!(parse(&[("MIRAGE_CURSOR_BACKEND", "yes")]).is_err());
        for name in [
            "MIRAGE_CURSOR_QUANTUM",
            "MIRAGE_CURSOR_MAX_ACTIVE",
            "MIRAGE_CURSOR_PREFILL_DUTY_PERCENT",
            "MIRAGE_CURSOR_PROMPT_BYTES",
            "MIRAGE_CURSOR_READY_S",
            "MIRAGE_CURSOR_OPERATION_S",
            "MIRAGE_CURSOR_SHUTDOWN_S",
            "MIRAGE_CURSOR_QUEUE_S",
            "MIRAGE_CURSOR_REQUEST_S",
            "MIRAGE_CURSOR_CANCEL_S",
        ] {
            for value in ["", "0", "-1", "bad", "18446744073709551616"] {
                assert!(
                    parse(&[("MIRAGE_CURSOR_BACKEND", "1"), (name, value)]).is_err(),
                    "{name}={value}"
                );
            }
        }
        for (name, value) in [
            ("MIRAGE_CURSOR_NAMESPACE", ""),
            ("MIRAGE_CURSOR_QUANTUM", "32769"),
            ("MIRAGE_CURSOR_PREFILL_DUTY_PERCENT", "101"),
            ("MIRAGE_CURSOR_REQUEST_S", "899"),
            ("MIRAGE_CURSOR_CANCEL_S", "120"),
            ("MIRAGE_CURSOR_OPERATION_S", "150"),
        ] {
            assert!(
                parse(&[("MIRAGE_CURSOR_BACKEND", "1"), (name, value)]).is_err(),
                "{name}={value}"
            );
        }
        assert!(
            parse(&[
                ("MIRAGE_CURSOR_BACKEND", "1"),
                ("MIRAGE_CURSOR_NAMESPACE", &"é".repeat(65))
            ])
            .is_err()
        );
        assert!(parse(&[("MIRAGE_CURSOR_BACKEND", "1"), ("MIRAGE_BACKEND", "mock")]).is_err());
        for value in ["1", "50", "100"] {
            let CursorModeConfig::Resident { resident, .. } = parse(&[
                ("MIRAGE_CURSOR_BACKEND", "1"),
                ("MIRAGE_CURSOR_PREFILL_DUTY_PERCENT", value),
            ])
            .unwrap() else {
                panic!("resident mode")
            };
            assert_eq!(
                resident.prefill_duty_percent,
                value.parse::<usize>().unwrap()
            );
        }
        assert!(matches!(
            parse(&[("MIRAGE_CURSOR_PREFILL_DUTY_PERCENT", "bad")]).unwrap(),
            CursorModeConfig::Serial
        ));
        for value in ["1", "2", "3", "4"] {
            let CursorModeConfig::Resident { resident, .. } = parse(&[
                ("MIRAGE_CURSOR_BACKEND", "1"),
                ("MIRAGE_CURSOR_MAX_ACTIVE", value),
            ])
            .unwrap() else {
                panic!("resident mode")
            };
            assert_eq!(resident.max_active, Some(value.parse().unwrap()));
        }
        for value in ["", "0", "-1", "bad", "18446744073709551616"] {
            assert!(matches!(
                parse(&[("MIRAGE_CURSOR_MAX_ACTIVE", value)]).unwrap(),
                CursorModeConfig::Serial
            ));
        }
        let valid = parse(&[
            ("MIRAGE_CURSOR_BACKEND", "1"),
            ("MIRAGE_CURSOR_QUANTUM", "32768"),
            ("MIRAGE_CURSOR_OPERATION_S", "10"),
            ("MIRAGE_CURSOR_CANCEL_S", "11"),
            ("MIRAGE_CURSOR_REQUEST_S", "900"),
        ])
        .unwrap();
        let mock = MockBackend::new(mock::MockConfig::default(), Arc::new(|_| vec![32]));
        assert!(
            valid.validate_backend(&mock).is_err(),
            "cursor mode refuses serial backend"
        );
        assert!(CursorModeConfig::Serial.validate_backend(&mock).is_ok());
    }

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
            let status =
                status.expect("runtime drop waited for live blocking work; child killed/reaped");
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

#[cfg(test)]
mod target_manifest_tests {
    use super::*;
    fn fixture(schema: u32) -> Value {
        let mut p: Value = serde_json::from_str(include_str!("../../../experiments/deepseek_v41/serve/tests/fixtures/target-schema1.json")).unwrap();
        p["schema_version"] = schema.into();
        if schema >= 2 { p["release_build_id"] = "f".repeat(64).into(); }
        if schema == 3 {
            p["architecture_profile"]="deepseek-v41-flash-nvfp4-sm121a-v1".into();
            p["composition_sha256"]="a".repeat(64).into();p["source_layout_sha256"]="b".repeat(64).into();
            p["model_id"]="compatible/base".into();p["source_revision"]="1".repeat(40).into();
            p["served_model"]="custom/model".into();p["overlay_sha256"]=serde_json::Value::Null;
        }
        p
    }
    fn read(text: &str) -> Result<TargetProvenance, String> {
        use std::sync::atomic::{AtomicU64, Ordering};
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let path = std::env::temp_dir().join(format!("mirage-target-{}-{}.json", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed)));
        std::fs::write(&path, text).unwrap();
        let result = read_nvfp4_manifest(path.to_str().unwrap());
        std::fs::remove_file(path).unwrap(); result
    }
    #[test]
    fn pipeline_provenance_expected_projection_reader_is_strict() {
        let text=include_str!("../../../../tests/fixtures/v41_pipeline_provenance.json");
        let path=std::env::temp_dir().join(format!("mirage-pipeline-projection-{}.json",std::process::id()));
        for (index,value) in [text.to_string(),format!("{{\"kind\":\"mirage.v41.pipeline-target\",{}",&text.trim()[1..]),
            text.replace("\"quantum\": 16384","\"quantum\": 32768"),text.replace("\"release_build_id\"", "\"unknown_release\"")].iter().enumerate() {
            std::fs::write(&path,value).unwrap();
            assert_eq!(read_target_manifest(path.to_str().unwrap()).is_ok(),index==0);
        }
        let selected=text.replace("\"quantum\": 16384","\"quantum\": 32768")
            .replace("\"duty_percent\": 75","\"duty_percent\": 100");
        std::fs::write(&path,selected).unwrap();
        assert!(matches!(read_target_manifest(path.to_str().unwrap()).unwrap(),TargetProvenance::Pipeline(p)
            if p.performance_policy.quantum==32768 && p.performance_policy.duty_percent==100));
        std::fs::remove_file(path).unwrap();
    }
    #[test]
    fn target_manifest_schema_native_target_neutral_reader_is_strict() {
        let text=include_str!("../../../../tests/fixtures/v41_native_target_schema3.json");
        // The old reader remains format-specific.
        assert!(read(text).is_err());
        let path=std::env::temp_dir().join(format!("mirage-native-target-{}.json",std::process::id()));
        let cases=[text.to_string(),format!("{{\"overlay_sha256\":null,{}",&text.trim()[1..]),
            text.replace("\"overlay_sha256\": null,",""),
            text.replace("\"schema_version\": 3", "\"schema_version\": 3, \"extra\": true"),
            text.replace("\"block_bytes\": 18800640", "\"block_bytes\": 18800640.0"),
            text.replace("\"composition_sha256\": \"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\"", "\"composition_sha256\": null"),
            format!("{text} {{}}")];
        for (i,case) in cases.iter().enumerate() {
            std::fs::write(&path,case).unwrap();
            let result=read_target_manifest(path.to_str().unwrap());
            assert_eq!(result.is_ok(),i==0,"case {i}: {result:?}");
        }
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn target_manifest_schema_valid_compatibility() {
        for schema in [1, 2, 3] {
            let value = fixture(schema); let p = read(&value.to_string()).unwrap();
            let TargetProvenance::Pair(pair) = &p else { panic!("pair"); };
            assert_eq!(pair.schema_version, schema);
            assert_eq!(pair.build_id, "c".repeat(64));
            assert_eq!(serde_json::to_value(p).unwrap(), value);
        }
    }
    #[test]
    fn target_manifest_schema_release_presence_and_digest() {
        for release in [serde_json::json!(null), serde_json::json!(""), serde_json::json!(1), serde_json::json!("A".repeat(64)), serde_json::json!("z".repeat(64)), serde_json::json!("a".repeat(63)), serde_json::json!("a".repeat(65))] {
            for schema in [1, 2] { let mut p = fixture(schema); p["release_build_id"] = release.clone(); assert!(read(&p.to_string()).is_err()); }
        }
        let mut p = fixture(2); p.as_object_mut().unwrap().remove("release_build_id"); assert!(read(&p.to_string()).is_err());
        let mut p = fixture(1); p["release_build_id"] = "f".repeat(64).into(); assert!(read(&p.to_string()).is_err());
    }
    #[test]
    fn target_manifest_schema_closed_fields_and_pins() {
        for schema in [1, 2] {
            let base = fixture(schema);
            for key in base.as_object().unwrap().keys() { let mut p = base.clone(); p.as_object_mut().unwrap().remove(key); assert!(read(&p.to_string()).is_err()); }
            let mut p = base.clone(); p["extra"] = 1.into(); assert!(read(&p.to_string()).is_err());
            for schema in [0, 3] { let mut p = base.clone(); p["schema_version"] = schema.into(); assert!(read(&p.to_string()).is_err()); }
            let text = base.to_string(); assert!(read(&format!("{{\"schema_version\":1,{}", &text[1..])).is_err());
            assert!(read(&format!("{base} {{}}")).is_err());
            for key in ["source_revision", "overlay_sha256", "layout_sha256", "kernel_id", "quantization_id", "model_id", "target_sm", "code_arch", "served_model", "build_id"] {
                let mut p = base.clone(); p[key] = "wrong".into(); assert!(read(&p.to_string()).is_err());
            }
            for key in ["block_bytes", "workspace_bytes_per_token"] { let mut p = base.clone(); p[key] = 1.into(); assert!(read(&p.to_string()).is_err()); }
        }
    }
    #[test]
    fn target_manifest_schema_layout_matches_public_probe() {
        use sha2::{Digest, Sha256};
        let probe = include_str!("../../../experiments/deepseek_v41/nvfp4/probe.cu");
        let (_, tail) = probe.split_once("R\"JSON(").unwrap();
        let (raw, _) = tail.split_once(")JSON\"").unwrap();
        let mut layout: Value = serde_json::from_str(raw).unwrap();
        let supplied = layout.as_object_mut().unwrap().remove("layout_sha256").unwrap();
        // Dependencies enable preserve_order; canonical layout hashing sorts every object.
        layout.sort_all_objects();
        let digest = format!("{:x}", Sha256::digest(serde_json::to_vec(&layout).unwrap()));
        assert_eq!(supplied, digest);
        assert_eq!(fixture(1)["layout_sha256"], supplied);
        let mut stale = fixture(1);
        stale["layout_sha256"] = "297ec0ff95e41a73bf4a86c761747f52881e716587a6c320753e353fffd2510".into();
        assert!(read(&stale.to_string()).is_err());
    }

}
