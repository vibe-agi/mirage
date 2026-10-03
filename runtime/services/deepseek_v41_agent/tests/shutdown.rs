//! Real signal-to-process-exit coverage. Every PID belongs to a child started
//! here; watchdogs kill/reap test children before reporting a failure.
#![cfg(target_os = "linux")]

use std::fs;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, ExitStatus, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use mirage_model_server::testing::byte_level_tokenizer;

const READY: &str = r#"{"schema_version":2,"event":"backend_ready","model":"test/shutdown","vocab_size":512,"slots":[{"max_positions":4096}],"rollback":"exact","prefill_chunk":64,"sampling":true}"#;
static NEXT: AtomicUsize = AtomicUsize::new(0);

struct Service {
    child: Child,
    backend: Option<u32>,
    directory: PathBuf,
    address: SocketAddr,
}

fn signal(pid: u32, name: &str) -> bool {
    Command::new("kill").args([name, &pid.to_string()])
        .stdout(Stdio::null()).stderr(Stdio::null()).status().unwrap().success()
}

impl Service {
    fn start(exit_code: Option<u8>) -> Self {
        let directory = std::env::temp_dir().join(format!(
            "mirage-shutdown-{}-{}", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&directory).unwrap();
        let tokenizer = directory.join("tokenizer.json");
        byte_level_tokenizer().save(&tokenizer, false).unwrap();
        let backend = if let Some(code) = exit_code {
            let backend = directory.join("backend.sh");
            // Generation stays pending until the service closes backend stdin.
            // The SSE can therefore finish only after cleanup starts.
            fs::write(&backend, format!(
                "#!/bin/sh\nprintf '%s\\n' '{READY}'\nwhile read -r line; do :; done\nexit {code}\n"
            )).unwrap();
            fs::set_permissions(&backend, fs::Permissions::from_mode(0o700)).unwrap();
            backend
        } else {
            PathBuf::from(env!("CARGO_BIN_EXE_mirage-mock-backend"))
        };
        let port = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = port.local_addr().unwrap();
        drop(port);
        let log = fs::File::create(directory.join("service.log")).unwrap();
        let child = Command::new(env!("CARGO_BIN_EXE_mirage-model-server"))
            .env_clear().env("PATH", "/usr/bin:/bin")
            .env("TOKIO_WORKER_THREADS", "2")
            .env("SERVER_ADDR", address.to_string())
            .env("MIRAGE_BACKEND", backend)
            .env("MIRAGE_TOKENIZER", tokenizer)
            .env("MIRAGE_ALLOW_UNVERIFIED_TOKENIZER", "1")
            .env("MIRAGE_MEM_FLOOR_GIB", "0")
            .env("MIRAGE_SSE_KEEPALIVE_MS", "100")
            .env("MIRAGE_MOCK_REPLY", "hello from shutdown")
            .env("MIRAGE_MOCK_DECODE_MS", "30")
            .stdout(Stdio::null()).stderr(log).spawn().unwrap();
        let mut service = Self { child, backend: None, directory, address };
        let start = Instant::now();
        loop {
            // Child spawning can occur on any runtime thread. Record ownership
            // from this service's children before any signal is sent.
            for thread in fs::read_dir(format!("/proc/{}/task", service.child.id())).unwrap() {
                let children = fs::read_to_string(thread.unwrap().path().join("children")).unwrap_or_default();
                if let Some(pid) = children.split_whitespace().next() {
                    service.backend = Some(pid.parse().unwrap());
                }
            }
            if service.backend.is_some() && TcpStream::connect_timeout(&address, Duration::from_millis(50)).is_ok() {
                return service;
            }
            assert!(service.child.try_wait().unwrap().is_none(), "service exited: {}", service.log());
            assert!(start.elapsed() < Duration::from_secs(5), "service startup timeout: {}", service.log());
            std::thread::sleep(Duration::from_millis(10));
        }
    }

    fn log(&self) -> String { fs::read_to_string(self.directory.join("service.log")).unwrap() }

    fn open_sse(&self) -> TcpStream {
        let mut client = TcpStream::connect(self.address).unwrap();
        client.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
        client.set_write_timeout(Some(Duration::from_secs(2))).unwrap();
        let body = r#"{"model":"deepseek-v4.1-flash","max_tokens":64,"stream":true,"messages":[{"role":"user","content":"hi"}]}"#;
        write!(client, "POST /v1/messages HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}", body.len()).unwrap();
        let mut response = Vec::new();
        let start = Instant::now();
        // Wait for actual SSE data, so shutdown is not merely racing admission.
        while !String::from_utf8_lossy(&response).contains("data:") {
            assert!(start.elapsed() < Duration::from_secs(3), "SSE startup deadline: {}", self.log());
            let mut buffer = [0; 4096];
            let n = match client.read(&mut buffer) {
                Ok(n) => n,
                Err(error) if error.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(error) => panic!("SSE read: {error}; {}", self.log()),
            };
            assert_ne!(n, 0, "stream closed early: {}", self.log());
            response.extend_from_slice(&buffer[..n]);
            assert!(start.elapsed() < Duration::from_secs(3));
        }
        assert!(response.starts_with(b"HTTP/1.1 200"), "{}", String::from_utf8_lossy(&response));
        assert!(!String::from_utf8_lossy(&response).contains("message_stop"), "SSE already completed");
        client
    }

    fn terminate(&mut self) -> ExitStatus {
        assert!(signal(self.child.id(), "-TERM"));
        let start = Instant::now();
        let status = loop {
            if let Some(status) = self.child.try_wait().unwrap() { break status; }
            assert!(start.elapsed() < Duration::from_secs(3), "SIGTERM shutdown timed out: {}", self.log());
            std::thread::sleep(Duration::from_millis(10));
        };
        let backend = self.backend.unwrap();
        assert!(!Path::new(&format!("/proc/{backend}")).exists(), "backend {backend} was not reaped: {}", self.log());
        assert!(self.log().contains("model backend exited"), "missing watcher exit evidence: {}", self.log());
        self.backend = None;
        status
    }
}

impl Drop for Service {
    fn drop(&mut self) {
        // Kill a remaining backend first, while its service can still reap it.
        if let Some(pid) = self.backend {
            if self.child.try_wait().ok().flatten().is_none() && Path::new(&format!("/proc/{pid}")).exists() {
                signal(pid, "-KILL");
                let start = Instant::now();
                while Path::new(&format!("/proc/{pid}")).exists() && start.elapsed() < Duration::from_secs(1) {
                    std::thread::sleep(Duration::from_millis(10));
                }
            }
        }
        let _ = self.child.kill();
        let _ = self.child.wait();
        let _ = fs::remove_dir_all(&self.directory);
    }
}

#[test]
fn shutdown_sigterm_starts_cleanup_with_open_sse_and_preserves_exit_status() {
    for code in [0, 7] {
        let mut service = Service::start(Some(code));
        let client = service.open_sse();
        let status = service.terminate();
        assert_eq!(status.success(), code == 0, "{status}: {}", service.log());
        drop(client); // The client remains connected until after the service exits.
    }
}

#[test]
fn shutdown_sigterm_reaps_mock_backend_with_sse_client_open() {
    let mut service = Service::start(None);
    let client = service.open_sse();
    let status = service.terminate();
    assert!(status.success(), "{status}: {}", service.log());
    drop(client);
}
