//! Actual native CPU child, Rust readiness admission, and production HTTP router.
//! The child exercises metadata transport only; it does not load model weights.
mod cursor_common;

use axum::{body::Body, http::{Request, StatusCode}};
use cursor_common::cpp_with_args;
use mirage_model_server::{
    engine::{BackendInfo, SessionBackend, TargetProvenance},
    model_card::DEEPSEEK_V41_NVFP4,
    resident_scheduler::ResidentConfig,
    testing::byte_level_tokenizer,
    v4_service::{router, ServiceConfig, V4Service},
};
use serde_json::{json, Value};
use std::{sync::Arc, sync::atomic::{AtomicU64, Ordering}};
use tower::ServiceExt;

static NEXT: AtomicU64 = AtomicU64::new(0);

fn target(alias: &str, digest: char, patched: bool) -> Value {
    let mut value: Value = serde_json::from_str(include_str!(
        "../../../experiments/deepseek_v41/serve/tests/fixtures/target-schema1.json"
    )).unwrap();
    value["schema_version"] = json!(3);
    value["release_build_id"] = json!("f".repeat(64));
    value["architecture_profile"] = json!("deepseek-v41-flash-nvfp4-sm121a-v1");
    value["composition_sha256"] = json!(digest.to_string().repeat(64));
    value["source_layout_sha256"] = json!("b".repeat(64));
    value["model_id"] = json!("compatible/base");
    value["source_revision"] = json!("1".repeat(40));
    value["served_model"] = json!(alias);
    value["overlay_sha256"] = if patched { json!("d".repeat(64)) } else { Value::Null };
    value["package_sha256"] = json!([digest.to_string().repeat(64), "e".repeat(64)]);
    value
}

async fn get(app: &axum::Router, path: &str) -> (StatusCode, Value) {
    let response = app.clone().oneshot(Request::get(path).body(Body::empty()).unwrap()).await.unwrap();
    let status = response.status();
    let bytes = axum::body::to_bytes(response.into_body(), 1 << 20).await.unwrap();
    (status, serde_json::from_slice(&bytes).unwrap())
}

async fn count(app: &axum::Router, model: &str) -> StatusCode {
    let request = Request::post("/v1/messages/count_tokens")
        .header("content-type", "application/json")
        .body(Body::from(json!({"model":model,"messages":[{"role":"user","content":"hello"}]}).to_string()))
        .unwrap();
    app.clone().oneshot(request).await.unwrap().status()
}

#[tokio::test]
async fn same_native_binary_serves_distinct_schema3_compositions_and_refuses_cross_ready() {
    let card = &DEEPSEEK_V41_NVFP4;
    let mut first_ready: Option<BackendInfo> = None;
    for (alias, digest, patched) in [("custom/base-only", 'a', false), ("custom/replaced", 'c', true)] {
        let manifest = target(alias, digest, patched);
        let expected: TargetProvenance = serde_json::from_value(manifest.clone()).unwrap();
        expected.validate_nvfp4().unwrap();
        let path = std::env::temp_dir().join(format!("mirage-composition-http-{}-{}.json", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed)));
        std::fs::write(&path, serde_json::to_vec(&manifest).unwrap()).unwrap();
        let child = cpp_with_args(&["--target-fixture".into(), path.to_str().unwrap().into(), "--admitted-target-info".into()]).await;
        std::fs::remove_file(path).unwrap();
        let info = child.info().clone();
        assert_eq!(info.model, "compatible/base");
        assert_eq!(info.vocab_size, card.vocab_size);
        assert_eq!(serde_json::to_value(info.provenance.as_ref().unwrap()).unwrap(), manifest);
        card.validate_backend(&info, Some(&expected)).unwrap();
        if let Some(other) = &first_ready {
            assert!(card.validate_backend(&info, other.provenance.as_ref()).is_err());
            assert!(card.validate_backend(other, Some(&expected)).is_err());
        } else {
            first_ready = Some(info.clone());
        }
        let engine = cursor_common::resident(child.clone(), 4, ResidentConfig::default());
        let mut config = ServiceConfig::for_card(card);
        config.select_nvfp4_target(&expected).unwrap();
        let service = V4Service::new(card, engine, Arc::new(byte_level_tokenizer()), config).unwrap();
        let app = router(service);
        let (status, health) = get(&app, "/healthz").await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(health["provenance"], manifest);
        let (status, models) = get(&app, "/v1/models").await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(models["data"][0]["id"], alias);
        assert_eq!(models["data"][0]["backend_model"], "compatible/base");
        let model_path = format!("/v1/models/{}", alias.replace('/', "%2F"));
        assert_eq!(get(&app, &model_path).await.0, StatusCode::OK);
        assert_eq!(get(&app, "/v1/models/deepseek-v4.1-flash").await.0, StatusCode::NOT_FOUND);
        assert_eq!(count(&app, alias).await, StatusCode::OK);
        assert_eq!(count(&app, "deepseek-v4.1-flash").await, StatusCode::NOT_FOUND);
        child.shutdown().await.unwrap();
    }
}
