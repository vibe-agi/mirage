use std::net::SocketAddr;

use axum::Router;

async fn shutdown_signal() {
    let terminate = async {
        match tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
            Ok(mut signal) => {
                signal.recv().await;
            }
            Err(_) => std::future::pending::<()>().await,
        }
    };
    tokio::select! {
        _ = terminate => {},
        _ = tokio::signal::ctrl_c() => {},
    }
}

/// Serve a complete router until SIGTERM/SIGINT, then run `on_shutdown`
/// (closing the model backend's stdin and reaping it).
pub async fn serve_router<F>(
    router: Router,
    address: SocketAddr,
    on_shutdown: F,
) -> Result<(), Box<dyn std::error::Error>>
where
    F: std::future::Future<Output = Result<(), String>>,
{
    let listener = tokio::net::TcpListener::bind(address).await?;
    let server_result = axum::serve(listener, router)
        .with_graceful_shutdown(shutdown_signal())
        .await;
    on_shutdown.await?;
    server_result?;
    Ok(())
}
