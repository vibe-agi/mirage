use std::future::{Future, IntoFuture};
use std::io;
use std::net::SocketAddr;
use std::pin::Pin;
use std::task::{Context, Poll};
use std::time::Duration;

use axum::Router;
use tokio::io::{AsyncRead, AsyncWrite, ReadBuf};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::{oneshot, watch};

const SHUTDOWN_DEADLINE: Duration = Duration::from_secs(130);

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

/// Serve until SIGTERM/SIGINT, then drain HTTP and run `on_shutdown` together.
/// The entire shutdown has a 130-second deadline, including backend cleanup.
pub async fn serve_router<F>(
    router: Router,
    address: SocketAddr,
    on_shutdown: F,
) -> Result<(), Box<dyn std::error::Error>>
where
    F: Future<Output = Result<(), String>>,
{
    let listener = match TcpListener::bind(address).await {
        Ok(listener) => listener,
        Err(error) => {
            let cleanup = tokio::time::timeout(SHUTDOWN_DEADLINE, on_shutdown).await
                .unwrap_or_else(|_| Err("backend cleanup exceeded shutdown deadline".into()));
            return shutdown_result(Err(error), cleanup);
        }
    };
    serve_until(listener, router, on_shutdown, shutdown_signal(), SHUTDOWN_DEADLINE).await
}

fn shutdown_result(
    server: io::Result<()>,
    backend: Result<(), String>,
) -> Result<(), Box<dyn std::error::Error>> {
    match (server, backend) {
        (Ok(()), Ok(())) => Ok(()),
        (Err(error), Ok(())) => Err(error.into()),
        (Ok(()), Err(error)) => Err(error.into()),
        (Err(server), Err(backend)) => {
            Err(format!("HTTP server: {server}; backend cleanup: {backend}").into())
        }
    }
}

async fn serve_until<F, S>(
    listener: TcpListener,
    router: Router,
    on_shutdown: F,
    signal: S,
    deadline: Duration,
) -> Result<(), Box<dyn std::error::Error>>
where
    F: Future<Output = Result<(), String>>,
    S: Future<Output = ()>,
{
    // Axum owns connection tasks internally. Closing this channel on return
    // wakes their I/O so a timed-out stream cannot outlive this server in a
    // caller-owned runtime. Ordinary graceful drain leaves it open.
    let (_connections, closed) = watch::channel(());
    let listener = ShutdownListener { listener, closed };
    let (drain, draining) = oneshot::channel::<()>();
    let server = axum::serve(listener, router)
        .with_graceful_shutdown(async { let _ = draining.await; })
        .into_future();
    tokio::pin!(server);
    let mut server_result = tokio::select! {
        _ = signal => None,
        result = &mut server => Some(result),
    };
    // Also notify Axum if serving ends early. No spawned task owns `signal`
    // or `on_shutdown`, and neither future needs Send or 'static bounds.
    drop(drain);
    tokio::pin!(on_shutdown);
    let mut backend_result = None;
    let finished = tokio::time::timeout(deadline, async {
        while server_result.is_none() || backend_result.is_none() {
            tokio::select! {
                result = &mut server, if server_result.is_none() => server_result = Some(result),
                result = &mut on_shutdown, if backend_result.is_none() => backend_result = Some(result),
            }
        }
    }).await;
    if finished.is_err() {
        let mut message = format!("shutdown exceeded total deadline of {deadline:?}");
        if let Some(Err(error)) = server_result {
            message.push_str(&format!("; HTTP server: {error}"));
        }
        if let Some(Err(error)) = backend_result {
            message.push_str(&format!("; backend cleanup: {error}"));
        }
        return Err(message.into());
    }
    shutdown_result(server_result.unwrap(), backend_result.unwrap())
}

struct ShutdownListener {
    listener: TcpListener,
    closed: watch::Receiver<()>,
}

impl axum::serve::Listener for ShutdownListener {
    type Io = ShutdownIo;
    type Addr = SocketAddr;

    async fn accept(&mut self) -> (Self::Io, Self::Addr) {
        // Preserve Axum's accept-error retry policy.
        let (stream, address) = axum::serve::Listener::accept(&mut self.listener).await;
        let mut closed = self.closed.clone();
        (ShutdownIo {
            stream,
            closed: Box::pin(async move { let _ = closed.changed().await; }),
            aborted: false,
        }, address)
    }

    fn local_addr(&self) -> io::Result<Self::Addr> {
        self.listener.local_addr()
    }
}

struct ShutdownIo {
    stream: TcpStream,
    closed: Pin<Box<dyn Future<Output = ()> + Send>>,
    aborted: bool,
}

impl ShutdownIo {
    fn check_shutdown(&mut self, cx: &mut Context<'_>) -> io::Result<()> {
        if !self.aborted {
            self.aborted = self.closed.as_mut().poll(cx).is_ready();
        }
        if self.aborted {
            Err(io::Error::new(io::ErrorKind::ConnectionAborted, "HTTP shutdown deadline"))
        } else {
            Ok(())
        }
    }
}

impl AsyncRead for ShutdownIo {
    fn poll_read(mut self: Pin<&mut Self>, cx: &mut Context<'_>, buf: &mut ReadBuf<'_>) -> Poll<io::Result<()>> {
        self.check_shutdown(cx)?;
        Pin::new(&mut self.stream).poll_read(cx, buf)
    }
}

impl AsyncWrite for ShutdownIo {
    fn poll_write(mut self: Pin<&mut Self>, cx: &mut Context<'_>, buf: &[u8]) -> Poll<io::Result<usize>> {
        self.check_shutdown(cx)?;
        Pin::new(&mut self.stream).poll_write(cx, buf)
    }
    fn poll_write_vectored(mut self: Pin<&mut Self>, cx: &mut Context<'_>, bufs: &[io::IoSlice<'_>]) -> Poll<io::Result<usize>> {
        self.check_shutdown(cx)?;
        Pin::new(&mut self.stream).poll_write_vectored(cx, bufs)
    }
    fn is_write_vectored(&self) -> bool { self.stream.is_write_vectored() }
    fn poll_flush(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        self.check_shutdown(cx)?;
        Pin::new(&mut self.stream).poll_flush(cx)
    }
    fn poll_shutdown(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        self.check_shutdown(cx)?;
        Pin::new(&mut self.stream).poll_shutdown(cx)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::convert::Infallible;
    use std::sync::{Arc, atomic::{AtomicBool, Ordering}};
    use axum::{response::{Sse, sse::Event}, routing::get};
    use tokio::{io::{AsyncReadExt, AsyncWriteExt}, net::{TcpListener, TcpStream}, sync::oneshot};

    struct Dropped(Arc<AtomicBool>);
    impl Drop for Dropped {
        fn drop(&mut self) { self.0.store(true, Ordering::SeqCst); }
    }

    async fn open_sse(address: SocketAddr) -> TcpStream {
        let mut client = TcpStream::connect(address).await.unwrap();
        client.write_all(b"GET /sse HTTP/1.1\r\nHost: localhost\r\n\r\n").await.unwrap();
        let mut bytes = Vec::new();
        while !String::from_utf8_lossy(&bytes).contains("data: open") {
            let mut buffer = [0; 1024];
            let count = tokio::time::timeout(Duration::from_secs(1), client.read(&mut buffer))
                .await.expect("SSE headers").unwrap();
            assert_ne!(count, 0);
            bytes.extend_from_slice(&buffer[..count]);
        }
        client
    }

    #[tokio::test]
    async fn shutdown_starts_with_live_sse_and_bounds_drain() {
        for backend_outcome in [Ok(()), Err("backend exit failure".to_string())] {
            let expected_error = backend_outcome.clone().err();
            let dropped = Arc::new(AtomicBool::new(false));
            let router = Router::new().route("/sse", get({
                let dropped = dropped.clone();
                move || async move {
                    Sse::new(async_stream::stream! {
                        let _guard = Dropped(dropped);
                        yield Ok::<_, Infallible>(Event::default().data("open"));
                        std::future::pending::<()>().await;
                    })
                }
            }));
            let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
            let address = listener.local_addr().unwrap();
            let (signal_tx, signal_rx) = oneshot::channel();
            let started = Arc::new(AtomicBool::new(false));
            let cleanup_started = started.clone();
            let mut server = tokio::spawn(async move {
                serve_until(listener, router, async move {
                    cleanup_started.store(true, Ordering::SeqCst);
                    backend_outcome
                }, async { signal_rx.await.unwrap(); }, Duration::from_millis(200))
                    .await.map_err(|error| error.to_string())
            });
            let mut client = open_sse(address).await;
            tokio::time::sleep(Duration::from_millis(250)).await;
            assert!(!server.is_finished(), "shutdown deadline started before signal");
            let signal_time = std::time::Instant::now();
            signal_tx.send(()).unwrap();
            tokio::time::sleep(Duration::from_millis(50)).await;
            let started_while_open = started.load(Ordering::SeqCst) && !dropped.load(Ordering::SeqCst);
            let result = tokio::time::timeout(Duration::from_millis(800), &mut server).await;
            if result.is_err() { server.abort(); }
            assert!(started_while_open, "backend cleanup did not start while SSE remained open");
            let error = result.unwrap().unwrap().expect_err("unfinished drain is not successful shutdown");
            assert!(signal_time.elapsed() < Duration::from_secs(1));
            assert!(error.contains("total deadline"), "{error}");
            if let Some(expected) = expected_error { assert!(error.contains(&expected), "{error}"); }
            // Returning from the timeout must also release the connection/body in
            // this still-running runtime, without depending on client disconnect.
            let mut bytes = Vec::new();
            tokio::time::timeout(Duration::from_millis(200), client.read_to_end(&mut bytes))
                .await.expect("server must close timed-out SSE socket").unwrap();
            assert!(dropped.load(Ordering::SeqCst), "SSE task retained its body");
            assert!(TcpStream::connect(address).await.is_err(), "listener retained after shutdown");
        }
    }

    #[tokio::test]
    async fn shutdown_preserves_backend_outcome() {
        for outcome in [Ok(()), Err("backend exit failure".to_string())] {
            let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
            let expected = outcome.clone();
            let result = tokio::time::timeout(Duration::from_secs(1), serve_until(
                listener, Router::new(), async { outcome }, async {}, Duration::from_millis(200),
            )).await.unwrap().map_err(|error| error.to_string());
            assert_eq!(result, expected);
        }
    }

    #[tokio::test]
    async fn shutdown_bounds_backend_cleanup() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let result = tokio::time::timeout(Duration::from_secs(1), serve_until(
            listener, Router::new(), std::future::pending(), async {}, Duration::from_millis(200),
        )).await;
        assert!(matches!(result, Ok(Err(_))), "backend cleanup exceeded total deadline");
    }

    #[tokio::test]
    async fn shutdown_runs_after_bind_failure() {
        let occupied = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let cleaned = AtomicBool::new(false);
        let result = serve_router(Router::new(), occupied.local_addr().unwrap(), async {
            cleaned.store(true, Ordering::SeqCst);
            Err("backend cleanup failed".to_string())
        }).await;
        let error = result.unwrap_err().to_string();
        assert!(error.contains("HTTP server:") && error.contains("backend cleanup failed"), "{error}");
        assert!(cleaned.load(Ordering::SeqCst), "bind error bypassed backend cleanup");
    }
}
