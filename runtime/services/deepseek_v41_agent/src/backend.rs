use std::path::Path;
use std::process::Stdio;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader, BufWriter, Lines};
use tokio::process::{Child, ChildStdout, Command};
use tokio::sync::{Mutex, mpsc, oneshot};
use tokio_stream::wrappers::ReceiverStream;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BackendMetadata {
    pub model: String,
    pub vocab_size: u32,
    pub max_positions: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FinishReason {
    Eos,
    MaxNewTokens,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TokenEvent {
    Token(u32),
    Finish(FinishReason),
}

pub struct Inference {
    pub events: ReceiverStream<TokenEvent>,
    pub outcome: oneshot::Receiver<Option<String>>,
}

#[derive(Debug, Deserialize)]
#[serde(tag = "event", rename_all = "snake_case", deny_unknown_fields)]
enum BackendEvent {
    BackendReady {
        schema_version: u32,
        model: String,
        vocab_size: u64,
        max_positions: u64,
    },
    Token {
        schema_version: u32,
        request_id: String,
        token_id: u64,
    },
    Done {
        schema_version: u32,
        request_id: String,
        stop_reason: String,
        prompt_tokens: usize,
        completion_tokens: usize,
        forward_steps: usize,
    },
    Error {
        schema_version: u32,
        request_id: String,
        message: String,
    },
}

#[derive(Serialize)]
struct BackendRequest<'a> {
    schema_version: u32,
    request_id: &'a str,
    prompt_ids: &'a [u32],
    eos_ids: &'a [u32],
    max_new_tokens: u32,
}

struct Backend {
    child: Child,
    input: Option<BufWriter<tokio::process::ChildStdin>>,
    output: Lines<BufReader<ChildStdout>>,
    metadata: BackendMetadata,
    healthy: bool,
}

impl Drop for Backend {
    fn drop(&mut self) {
        let _ = self.child.start_kill();
    }
}

impl Backend {
    async fn shutdown(&mut self) -> Result<(), String> {
        let mut input = self
            .input
            .take()
            .ok_or("Mirage backend input is already closed")?;
        input
            .shutdown()
            .await
            .map_err(|error| format!("cannot close Mirage backend input: {error}"))?;
        drop(input);
        let status = self
            .child
            .wait()
            .await
            .map_err(|error| format!("cannot reap Mirage backend: {error}"))?;
        if !status.success() {
            return Err(format!("Mirage backend exited during shutdown: {status}"));
        }
        Ok(())
    }

    async fn spawn(executable: &Path, activation: &Path) -> Result<Self, String> {
        let mut child = Command::new(executable)
            .arg(activation)
            .arg("--serve-stdio")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .kill_on_drop(true)
            .spawn()
            .map_err(|error| format!("cannot start Mirage backend: {error}"))?;
        let input = BufWriter::new(
            child
                .stdin
                .take()
                .ok_or("Mirage backend stdin is unavailable")?,
        );
        let stdout = child
            .stdout
            .take()
            .ok_or("Mirage backend stdout is unavailable")?;
        let mut output = BufReader::new(stdout).lines();
        let line = output
            .next_line()
            .await
            .map_err(|error| format!("cannot read Mirage backend readiness: {error}"))?
            .ok_or("Mirage backend exited before readiness")?;
        let metadata = match parse_event(&line)? {
            BackendEvent::BackendReady {
                schema_version: 1,
                model,
                vocab_size,
                max_positions,
            } if !model.is_empty()
                && model.len() <= 256
                && vocab_size > 0
                && vocab_size <= u32::MAX.into()
                && max_positions > 0
                && max_positions <= usize::MAX as u64 =>
            {
                BackendMetadata {
                    model,
                    vocab_size: vocab_size as u32,
                    max_positions: max_positions as usize,
                }
            }
            _ => return Err("Mirage backend readiness differs".into()),
        };
        Ok(Self {
            child,
            input: Some(input),
            output,
            metadata,
            healthy: true,
        })
    }

    async fn infer_wire(
        &mut self,
        id: &str,
        prompt_ids: &[u32],
        eos_ids: &[u32],
        max_new_tokens: u32,
        events: &mpsc::Sender<TokenEvent>,
    ) -> Result<Result<(), String>, String> {
        if !self.healthy {
            return Err("Mirage backend is unavailable after a protocol failure".into());
        }
        let request = serde_json::to_vec(&BackendRequest {
            schema_version: 1,
            request_id: id,
            prompt_ids,
            eos_ids,
            max_new_tokens,
        })
        .map_err(|error| format!("cannot encode Mirage request: {error}"))?;
        let input = self
            .input
            .as_mut()
            .ok_or("Mirage backend input is closed")?;
        input
            .write_all(&request)
            .await
            .map_err(|error| format!("cannot write Mirage request: {error}"))?;
        input
            .write_all(b"\n")
            .await
            .map_err(|error| format!("cannot terminate Mirage request: {error}"))?;
        input
            .flush()
            .await
            .map_err(|error| format!("cannot flush Mirage request: {error}"))?;

        let mut emitted = 0usize;
        loop {
            let line = self
                .output
                .next_line()
                .await
                .map_err(|error| format!("cannot read Mirage response: {error}"))?
                .ok_or("Mirage backend exited during inference")?;
            match parse_event(&line)? {
                BackendEvent::Token {
                    schema_version: 1,
                    request_id,
                    token_id,
                } if request_id == id && token_id < self.metadata.vocab_size.into() => {
                    emitted += 1;
                    let _ = events.send(TokenEvent::Token(token_id as u32)).await;
                }
                BackendEvent::Done {
                    schema_version: 1,
                    request_id,
                    stop_reason,
                    prompt_tokens,
                    completion_tokens,
                    forward_steps,
                } if request_id == id => {
                    let finish_reason = match stop_reason.as_str() {
                        "eos" => FinishReason::Eos,
                        "max_new_tokens" => FinishReason::MaxNewTokens,
                        _ => return Err("Mirage backend stop reason differs".into()),
                    };
                    if prompt_tokens != prompt_ids.len()
                        || completion_tokens != emitted
                        || !completion_accounting_matches(
                            finish_reason,
                            prompt_tokens,
                            completion_tokens,
                            forward_steps,
                        )
                    {
                        return Err("Mirage backend completion accounting differs".into());
                    }
                    let _ = events.send(TokenEvent::Finish(finish_reason)).await;
                    return Ok(Ok(()));
                }
                BackendEvent::Error {
                    schema_version: 1,
                    request_id,
                    message,
                } if request_id == id => return Ok(Err(message)),
                _ => return Err("Mirage backend response identity differs".into()),
            }
        }
    }

    async fn infer(
        &mut self,
        id: &str,
        prompt_ids: &[u32],
        eos_ids: &[u32],
        max_new_tokens: u32,
        events: &mpsc::Sender<TokenEvent>,
    ) -> Result<(), String> {
        match self
            .infer_wire(id, prompt_ids, eos_ids, max_new_tokens, events)
            .await
        {
            Ok(request_result) => request_result,
            Err(protocol_error) => {
                self.healthy = false;
                let _ = self.child.start_kill();
                Err(protocol_error)
            }
        }
    }
}

fn completion_accounting_matches(
    reason: FinishReason,
    prompt_tokens: usize,
    completion_tokens: usize,
    forward_steps: usize,
) -> bool {
    let maximum = prompt_tokens
        .checked_add(completion_tokens)
        .and_then(|steps| match reason {
            FinishReason::Eos => Some(steps),
            FinishReason::MaxNewTokens => steps.checked_sub(1),
        });
    let minimum = completion_tokens
        .checked_add(1)
        .and_then(|steps| match reason {
            FinishReason::Eos => Some(steps),
            FinishReason::MaxNewTokens => steps.checked_sub(1),
        });
    matches!((minimum, maximum), (Some(minimum), Some(maximum))
        if forward_steps >= minimum && forward_steps <= maximum)
}

fn parse_event(line: &str) -> Result<BackendEvent, String> {
    if line.is_empty() || line.len() > 1024 * 1024 {
        return Err("Mirage backend response extent differs".into());
    }
    serde_json::from_str(line).map_err(|error| format!("invalid Mirage backend response: {error}"))
}

#[derive(Clone)]
pub struct BackendHandle {
    backend: Arc<Mutex<Backend>>,
    metadata: BackendMetadata,
}

impl BackendHandle {
    pub async fn shutdown(&self) -> Result<(), String> {
        self.backend.lock().await.shutdown().await
    }

    pub async fn spawn(executable: &Path, activation: &Path) -> Result<Self, String> {
        let backend = Backend::spawn(executable, activation).await?;
        let metadata = backend.metadata.clone();
        Ok(Self {
            backend: Arc::new(Mutex::new(backend)),
            metadata,
        })
    }

    pub fn metadata(&self) -> &BackendMetadata {
        &self.metadata
    }

    pub fn infer(
        &self,
        request_id: String,
        prompt_ids: Vec<u32>,
        eos_ids: Vec<u32>,
        max_new_tokens: u32,
    ) -> Result<Inference, String> {
        let requested_positions = prompt_ids
            .len()
            .checked_add(max_new_tokens as usize)
            .ok_or("Mirage request position count overflowed")?;
        if request_id.is_empty()
            || request_id.len() > 128
            || prompt_ids.is_empty()
            || eos_ids.is_empty()
            || max_new_tokens == 0
            || requested_positions > self.metadata.max_positions
            || prompt_ids
                .iter()
                .chain(&eos_ids)
                .any(|&token| token >= self.metadata.vocab_size)
        {
            return Err("Mirage token request differs from backend capabilities".into());
        }

        let (event_tx, event_rx) = mpsc::channel(8);
        let (outcome_tx, outcome_rx) = oneshot::channel();
        let backend = self.backend.clone();
        tokio::spawn(async move {
            // Keep draining the backend after a frontend disconnect. Otherwise
            // the next request would start in the middle of this token stream.
            let result = backend
                .lock()
                .await
                .infer(
                    &request_id,
                    &prompt_ids,
                    &eos_ids,
                    max_new_tokens,
                    &event_tx,
                )
                .await;
            let _ = outcome_tx.send(result.err());
        });
        Ok(Inference {
            events: ReceiverStream::new(event_rx),
            outcome: outcome_rx,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn shutdown_closes_input_and_reaps_child() {
        let mut child = Command::new("cat")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        let backend = Backend {
            input: Some(BufWriter::new(child.stdin.take().unwrap())),
            output: BufReader::new(child.stdout.take().unwrap()).lines(),
            child,
            metadata: BackendMetadata {
                model: "fixture".into(),
                vocab_size: 1,
                max_positions: 1,
            },
            healthy: true,
        };
        BackendHandle {
            backend: Arc::new(Mutex::new(backend)),
            metadata: BackendMetadata {
                model: "fixture".into(),
                vocab_size: 1,
                max_positions: 1,
            },
        }
        .shutdown()
        .await
        .unwrap();
    }

    #[test]
    fn backend_events_are_strict_and_metadata_is_dynamic() {
        assert!(matches!(
            parse_event(
                r#"{"event":"backend_ready","schema_version":1,"model":"fixture/model","vocab_size":32,"max_positions":4096}"#
            ),
            Ok(BackendEvent::BackendReady {
                vocab_size: 32,
                max_positions: 4096,
                ..
            })
        ));
        assert!(matches!(
            parse_event(r#"{"event":"token","schema_version":1,"request_id":"r","token_id":7}"#),
            Ok(BackendEvent::Token { token_id: 7, .. })
        ));
        assert!(
            parse_event(
                r#"{"event":"token","schema_version":1,"request_id":"r","token_id":7,"extra":0}"#
            )
            .is_err()
        );
        assert!(parse_event("").is_err());
        assert!(completion_accounting_matches(FinishReason::Eos, 2, 0, 1));
        assert!(completion_accounting_matches(FinishReason::Eos, 2, 0, 2));
        assert!(completion_accounting_matches(
            FinishReason::MaxNewTokens,
            2,
            2,
            2
        ));
        assert!(completion_accounting_matches(
            FinishReason::MaxNewTokens,
            2,
            2,
            3
        ));
        assert!(!completion_accounting_matches(FinishReason::Eos, 2, 0, 0));
        assert!(!completion_accounting_matches(
            FinishReason::MaxNewTokens,
            2,
            2,
            1
        ));
    }
}
