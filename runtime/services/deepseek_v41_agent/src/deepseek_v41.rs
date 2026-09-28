use std::io;
use std::path::Path;
use std::pin::pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use async_stream::stream;
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::post;
use axum::{Json, Router};
use deepseek_recipe::anthropic::{MessagesRequest, MessagesResponse, MessagesStreamEvent};
use deepseek_recipe::error_response::ErrorResponse;
use deepseek_recipe::request::{ConversionError, ConversionOptions, ProtocolRequest};
use deepseek_recipe::response::ProtocolResponse;
use deepseek_recipe::stream::{
    InferenceChunk, InferenceFinishReason, PromptUsage, StreamProcessor,
};
use deepseek_recipe::util::append_delta::AppendDelta;
use deepseek_recipe_encoding::PromptEncoding;
use deepseek_recipe_encoding::v4::EOS_TOKEN;
use deepseek_recipe_encoding::v4::dsv41::DeepseekV41Encoding;
use sha2::{Digest, Sha256};
use tokenizers::Tokenizer;
use tokio::sync::oneshot;
use tokio_stream::{Stream, StreamExt};

use crate::backend::{BackendHandle, BackendMetadata, FinishReason, Inference, TokenEvent};
use crate::server::FrontendAdapter;

const TOKENIZER_SHA256: &str = "c90dfa01249db1be4245780a052ede752e1361c612ac6d08e2bdada7d599476b";
const BACKEND_MODEL: &str = "deepseek-ai/DeepSeek-V4.1-Flash";
const SERVED_MODEL: &str = "deepseek-v4.1-flash";
const EXPECTED_VOCAB: u32 = 129_280;
const DEFAULT_MAX_NEW_TOKENS: u32 = 4096;
const MAX_NEW_TOKENS: u32 = 65_536;

type ApiError = (StatusCode, Json<ErrorResponse>);

#[derive(Clone)]
pub struct DeepseekV41Frontend {
    tokenizer: Arc<Tokenizer>,
    eos_id: u32,
}

#[derive(Clone)]
struct AppState {
    backend: BackendHandle,
    tokenizer: Arc<Tokenizer>,
    eos_id: u32,
    next_id: Arc<AtomicU64>,
}

impl DeepseekV41Frontend {
    pub fn load(tokenizer_path: &Path) -> Result<Self, String> {
        let bytes = std::fs::read(tokenizer_path)
            .map_err(|error| format!("cannot read tokenizer: {error}"))?;
        if format!("{:x}", Sha256::digest(&bytes)) != TOKENIZER_SHA256 {
            return Err("DeepSeek V4.1 tokenizer SHA-256 differs".into());
        }
        let tokenizer = Tokenizer::from_bytes(&bytes)
            .map_err(|error| format!("cannot parse tokenizer: {error}"))?;
        if tokenizer.get_vocab_size(true) != EXPECTED_VOCAB as usize {
            return Err("DeepSeek V4.1 tokenizer vocabulary differs".into());
        }
        let eos_id = tokenizer
            .token_to_id(EOS_TOKEN)
            .ok_or("DeepSeek V4.1 EOS token is missing")?;
        Ok(Self {
            tokenizer: Arc::new(tokenizer),
            eos_id,
        })
    }
}

impl FrontendAdapter for DeepseekV41Frontend {
    fn name(&self) -> &'static str {
        "deepseek-v41-anthropic"
    }

    fn served_model(&self) -> &'static str {
        SERVED_MODEL
    }

    fn admit(&self, backend: &BackendMetadata) -> Result<(), String> {
        if backend.model != BACKEND_MODEL || backend.vocab_size != EXPECTED_VOCAB {
            return Err("DeepSeek V4.1 frontend/backend identity differs".into());
        }
        Ok(())
    }

    fn routes(&self, backend: BackendHandle) -> Router {
        Router::new()
            .route("/v1/messages", post(messages))
            .with_state(AppState {
                backend,
                tokenizer: self.tokenizer.clone(),
                eos_id: self.eos_id,
                next_id: Arc::new(AtomicU64::new(1)),
            })
    }
}

fn api_error(error: ConversionError) -> ApiError {
    let status =
        StatusCode::from_u16(error.status_code()).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
    (status, Json(error.into_response()))
}

fn bad_request(message: impl Into<String>) -> ApiError {
    api_error(ConversionError::bad_request(message))
}

fn internal(error: impl std::fmt::Display) -> ApiError {
    api_error(ConversionError::internal(error.to_string()))
}

fn checked_max_tokens(
    request: &deepseek_recipe::request::ConversationRequest,
) -> Result<u32, ApiError> {
    let value = request
        .inference_options
        .max_tokens
        .unwrap_or(DEFAULT_MAX_NEW_TOKENS);
    if value == 0 || value > MAX_NEW_TOKENS {
        return Err(bad_request(format!(
            "max_tokens must be between 1 and {MAX_NEW_TOKENS}"
        )));
    }
    if request
        .inference_options
        .temperature
        .is_some_and(|value| value != 0.0)
        || request
            .inference_options
            .top_p
            .is_some_and(|value| value != 1.0)
    {
        return Err(bad_request(
            "this Mirage backend currently supports greedy decoding only",
        ));
    }
    Ok(value)
}

fn inference_chunks(
    mut events: impl Stream<Item = TokenEvent> + Send + Unpin + 'static,
    prompt_tokens: usize,
) -> impl Stream<Item = InferenceChunk> + Send {
    stream! {
        yield InferenceChunk::Ready {
            system_fingerprint: None,
            prompt_usage: PromptUsage {
                prompt_tokens,
                prompt_cache_hit_tokens: 0,
            },
        };
        while let Some(event) = events.next().await {
            match event {
                TokenEvent::Token(token_id) => yield InferenceChunk::Token { token_id },
                TokenEvent::Finish(reason) => {
                    yield InferenceChunk::Finish {
                        finish_reason: match reason {
                            FinishReason::Eos => InferenceFinishReason::Stop,
                            FinishReason::MaxNewTokens => InferenceFinishReason::Length,
                        },
                    };
                    break;
                }
            }
        }
    }
}

fn processor_stream<G>(
    processed: impl Stream<Item = Result<G, deepseek_recipe::stream::StreamError>> + Send + 'static,
    outcome: oneshot::Receiver<Option<String>>,
) -> impl Stream<Item = Result<G, io::Error>> + Send
where
    G: Send + 'static,
{
    stream! {
        let mut processed = pin!(processed);
        let mut outcome = pin!(outcome);
        let mut backend_done = false;
        loop {
            tokio::select! {
                biased;
                status = &mut outcome, if !backend_done => {
                    backend_done = true;
                    match status {
                        Ok(None) => {}
                        Ok(Some(message)) => {
                            yield Err(io::Error::other(message));
                            return;
                        }
                        Err(_) => {
                            yield Err(io::Error::other("Mirage backend outcome channel closed"));
                            return;
                        }
                    }
                }
                event = processed.next() => match event {
                    Some(Ok(event)) => yield Ok(event),
                    Some(Err(error)) => {
                        yield Err(io::Error::other(error));
                        return;
                    }
                    None => break,
                }
            }
        }
        if !backend_done {
            match outcome.await {
                Ok(None) => {}
                Ok(Some(message)) => yield Err(io::Error::other(message)),
                Err(_) => yield Err(io::Error::other("Mirage backend outcome channel closed")),
            }
        }
    }
}

fn sse_response(
    events: impl Stream<Item = Result<MessagesStreamEvent, io::Error>> + Send + 'static,
) -> Response {
    let sse = stream! {
        let mut events = pin!(events);
        let mut terminal = None;
        while let Some(event) = events.next().await {
            let event = match event {
                Ok(event) => event,
                Err(error) => {
                    yield Err(error);
                    return;
                }
            };
            if terminal.is_some() {
                yield Err(io::Error::other("Mirage emitted an event after message_stop"));
                return;
            }
            let kind = MessagesResponse::chunk_event_type(&event).unwrap_or("message");
            let data = match serde_json::to_string(&event) {
                Ok(data) => data,
                Err(error) => {
                    yield Err(io::Error::other(error));
                    return;
                }
            };
            let wire = Event::default().event(kind).data(data);
            if matches!(event, MessagesStreamEvent::MessageStop) {
                terminal = Some(wire);
            } else {
                yield Ok(wire);
            }
        }
        if let Some(terminal) = terminal {
            yield Ok(terminal);
        }
    };
    // Axum's 15-second idle timer does not touch token/usage accounting.
    Sse::new(sse)
        .keep_alive(
            KeepAlive::new().event(Event::default().event("ping").data(r#"{"type":"ping"}"#)),
        )
        .into_response()
}

async fn messages(
    State(state): State<AppState>,
    Json(input): Json<MessagesRequest>,
) -> Result<Response, ApiError> {
    if input.model != SERVED_MODEL && input.model != BACKEND_MODEL {
        return Err(bad_request(
            "requested model is not served by this frontend",
        ));
    }
    let request = input
        .convert(ConversionOptions::default())
        .map_err(api_error)?;
    let max_new_tokens = checked_max_tokens(&request)?;
    let stream_requested = request.stream;
    let id = format!(
        "msg_mirage_{:016x}",
        state.next_id.fetch_add(1, Ordering::Relaxed)
    );
    let encoding = DeepseekV41Encoding::new().with_tokenizer(state.tokenizer.clone());
    if !encoding
        .render_conversation(&request.conversation)
        .image_sources
        .is_empty()
    {
        return Err(bad_request(
            "this Mirage DeepSeek V4.1 backend does not expose vision inputs",
        ));
    }
    let prompt_ids = encoding.encode(&request.conversation).map_err(internal)?;
    let prompt_tokens = prompt_ids.len();
    let generator =
        MessagesRequest::chunk_generator(&request, id.clone(), SERVED_MODEL.to_string());
    let processor = StreamProcessor::new(generator, request.parsing_options)
        .with_tokenizer(state.tokenizer.clone());
    let Inference { events, outcome } = state
        .backend
        .infer(id.clone(), prompt_ids, vec![state.eos_id], max_new_tokens)
        .map_err(bad_request)?;
    let processed = processor.process(inference_chunks(events, prompt_tokens));
    let mut events = Box::pin(processor_stream(processed, outcome));

    if !stream_requested {
        let created = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|elapsed| elapsed.as_secs())
            .unwrap_or(0);
        let mut response = MessagesResponse::new(id, SERVED_MODEL.to_string(), created, 0, 0);
        while let Some(event) = events.next().await {
            response.append(event.map_err(internal)?);
        }
        return Ok(Json(response).into_response());
    }

    Ok(sse_response(events))
}

#[cfg(test)]
mod tests {
    use deepseek_recipe::stream::state_machine::{
        OutputAction, ParsingOptions, ReasoningStage, StateMachine,
    };
    use deepseek_recipe_encoding::v4::BOS_TOKEN;
    use serde_json::json;

    use super::*;

    #[tokio::test(start_paused = true)]
    async fn idle_sse_pings_preserve_events_and_stop_at_end_or_error() {
        use std::time::Duration;
        const PING: &str = "event: ping\ndata: {\"type\":\"ping\"}\n\n";
        const STOP: &str = "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n";

        let (outcome_tx, outcome_rx) = oneshot::channel();
        let processed = tokio_stream::iter([
            Ok::<_, deepseek_recipe::stream::StreamError>(MessagesStreamEvent::Ping),
            Ok(MessagesStreamEvent::MessageStop),
        ]);
        let response = sse_response(processor_stream(processed, outcome_rx));
        assert_eq!(response.headers()["content-type"], "text/event-stream");
        assert_eq!(response.headers()["cache-control"], "no-cache");
        let mut body = response.into_body().into_data_stream();
        assert_eq!(body.next().await.unwrap().unwrap(), PING);
        for _ in 0..2 {
            let started = tokio::time::Instant::now();
            let ping = tokio::time::timeout(Duration::from_secs(16), body.next())
                .await
                .expect("idle SSE must remain live without a model token")
                .unwrap()
                .unwrap();
            assert_eq!(ping, PING);
            assert_eq!(started.elapsed(), Duration::from_secs(15));
        }
        outcome_tx.send(None).unwrap();
        assert_eq!(body.next().await.unwrap().unwrap(), STOP);
        assert!(body.next().await.is_none());

        let (outcome_tx, outcome_rx) = oneshot::channel();
        let processed = tokio_stream::iter([Ok::<_, deepseek_recipe::stream::StreamError>(
            MessagesStreamEvent::MessageStop,
        )]);
        let mut body = sse_response(processor_stream(processed, outcome_rx))
            .into_body()
            .into_data_stream();
        assert_eq!(body.next().await.unwrap().unwrap(), PING);
        outcome_tx.send(Some("backend failed".into())).unwrap();
        assert!(body.next().await.unwrap().is_err());
        assert!(body.next().await.is_none());

        let events = tokio_stream::iter([
            Ok(MessagesStreamEvent::MessageStop),
            Ok(MessagesStreamEvent::Ping),
        ]);
        let mut body = sse_response(events).into_body().into_data_stream();
        assert!(body.next().await.unwrap().is_err());
        assert!(body.next().await.is_none());
    }

    #[test]
    fn tool_result_is_preserved_and_bos_is_not_duplicated() {
        let input: MessagesRequest = serde_json::from_value(json!({
            "model": SERVED_MODEL,
            "max_tokens": 16,
            "messages": [
                {"role": "user", "content": "Weather?"},
                {"role": "assistant", "content": [{
                    "type": "tool_use", "id": "call_1", "name": "weather",
                    "input": {"city": "Vancouver"}
                }]},
                {"role": "user", "content": [{
                    "type": "tool_result", "tool_use_id": "call_1",
                    "content": [
                        {"type": "text", "text": "15C, partly cloudy"},
                        {"type": "tool_reference", "tool_name": "weather"}
                    ]
                }]},
                {"role": "system", "content": "agent registry context"}
            ],
            "tools": [{
                "name": "weather", "description": "Get weather",
                "input_schema": {"type": "object"}
            }]
        }))
        .unwrap();
        let request = input.convert(ConversionOptions::default()).unwrap();
        let rendered = DeepseekV41Encoding::new().render_conversation(&request.conversation);
        assert_eq!(rendered.prompt.matches(BOS_TOKEN).count(), 1);
        assert!(
            rendered
                .prompt
                .contains("<tool_result>15C, partly cloudy\n\nweather</tool_result>")
        );
        assert!(
            rendered
                .prompt
                .contains("<system-reminder>\nagent registry context\n</system-reminder>")
        );
        assert!(!rendered.prompt.contains("<tool_result><tools>"));
    }

    #[test]
    fn parser_recovers_a_bare_v41_invoke_without_the_calls_wrapper() {
        let mut parser = StateMachine::new(ParsingOptions::default());
        let mut actions = parser.feed(
            "<｜DSML｜ invoke name=\"weather\">\n<｜DSML｜ parameter name=\"city\" string=\"true\">Vancouver</｜DSML｜ parameter>\n</｜DSML｜ invoke>",
        );
        actions.extend(parser.finish());
        assert!(
            actions
                .iter()
                .any(|segment| segment.action == OutputAction::ToolCallBegin)
        );
    }

    #[test]
    fn parser_recognizes_a_tool_call_across_every_text_chunk_boundary() {
        let output = "<｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"weather\">\n<｜DSML｜parameter name=\"city\" string=\"true\">Vancouver</｜DSML｜parameter>\n</｜DSML｜invoke>\n</｜DSML｜tool_calls>";
        for split in output.char_indices().map(|(index, _)| index).skip(1) {
            let mut parser = StateMachine::new(ParsingOptions::default());
            let mut actions = parser.feed(&output[..split]);
            actions.extend(parser.feed(&output[split..]));
            actions.extend(parser.finish());
            assert!(
                actions
                    .iter()
                    .any(|segment| segment.action == OutputAction::ToolCallBegin),
                "tool call was lost at byte split {split}"
            );
        }
    }

    #[test]
    fn stop_sequences_do_not_cut_open_reasoning() {
        let mut parser = StateMachine::new(ParsingOptions {
            reasoning_initial_stage: Some(ReasoningStage::Start),
            stop_sequences: vec!["Question:".into()],
            ..ParsingOptions::default()
        });
        let mut actions = parser.feed("Question: inside reasoning</thi");
        actions.extend(parser.feed("nk>answer Question: stop here"));
        actions.extend(parser.finish());
        assert!(
            actions
                .iter()
                .any(|segment| segment.action == OutputAction::Reasoning)
        );
        assert_eq!(
            actions
                .iter()
                .filter(|segment| segment.action == OutputAction::StopSequence)
                .count(),
            1
        );
    }
}
