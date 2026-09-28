use std::net::SocketAddr;

use axum::extract::{DefaultBodyLimit, State};
use axum::routing::get;
use axum::{Json, Router};
use serde::Serialize;

use crate::backend::{BackendHandle, BackendMetadata};

pub trait FrontendAdapter: Send + Sync {
    fn name(&self) -> &'static str;
    fn served_model(&self) -> &'static str;
    fn admit(&self, backend: &BackendMetadata) -> Result<(), String>;
    fn routes(&self, backend: BackendHandle) -> Router;
}

#[derive(Clone, Serialize)]
struct Health {
    status: &'static str,
    frontend: &'static str,
    model: &'static str,
    backend_model: String,
    vocab_size: u32,
    max_positions: usize,
}

async fn health(State(state): State<Health>) -> Json<Health> {
    Json(state)
}

pub async fn serve(
    adapter: Box<dyn FrontendAdapter>,
    backend: BackendHandle,
    address: SocketAddr,
) -> Result<(), Box<dyn std::error::Error>> {
    adapter.admit(backend.metadata())?;
    let health_state = Health {
        status: "ok",
        frontend: adapter.name(),
        model: adapter.served_model(),
        backend_model: backend.metadata().model.clone(),
        vocab_size: backend.metadata().vocab_size,
        max_positions: backend.metadata().max_positions,
    };
    let shutdown_backend = backend.clone();
    let app = Router::new()
        .route("/healthz", get(health))
        .with_state(health_state)
        .merge(adapter.routes(backend))
        .layer(DefaultBodyLimit::max(32 * 1024 * 1024));
    let listener = tokio::net::TcpListener::bind(address).await?;
    let mut terminate = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())?;
    let server_result = axum::serve(listener, app)
        .with_graceful_shutdown(async move {
            tokio::select! {
                _ = terminate.recv() => {},
                _ = tokio::signal::ctrl_c() => {},
            }
        })
        .await;
    shutdown_backend.shutdown().await?;
    server_result?;
    Ok(())
}
