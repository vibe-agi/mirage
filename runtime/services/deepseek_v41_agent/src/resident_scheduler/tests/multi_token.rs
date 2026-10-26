//! D3: multi-token advances. The frontend streams every token of a batch as
//! its own event, bounds a batch by the input budget and max_new_tokens, and
//! checks each boundary digest over the whole batch.
use super::*;
use crate::serving_config::CursorModeConfig;

const N: usize = 4;
const PROMPT: usize = 3;

fn adaptive() -> ResidentConfig {
    let CursorModeConfig::Resident { resident, .. } = CursorModeConfig::parse(|key| match key {
        "MIRAGE_CURSOR_BACKEND" => Some("1".into()),
        "MIRAGE_CURSOR_PREFILL_SCHEDULING" => Some("adaptive".into()),
        "MIRAGE_CURSOR_QUANTUM" => Some("4096".into()),
        "MIRAGE_CURSOR_MAX_ACTIVE" => Some("1".into()),
        _ => None,
    })
    .unwrap() else {
        panic!("resident mode")
    };
    resident
}

/// One decode reply carrying `tokens` after the outputs `out` (the prompt is
/// [3; PROMPT]); `done` ends the request at max_new_tokens.
fn reply(out: &[u32], tokens: &[u32], done: bool) -> CursorBatch {
    let mut history = vec![3u32; PROMPT];
    history.extend_from_slice(out);
    history.extend_from_slice(&tokens[..tokens.len() - 1]);
    let position = history.len();
    CursorBatch {
        request_id: "m".into(),
        slot: 0,
        observations: tokens.iter().copied().map(CursorObservation::Token).collect(),
        boundary: if done {
            CursorBoundary::Done(CursorCompletion {
                stop: StopReason::MaxNewTokens,
                position,
                reused: 0,
                digest: digest(&history),
                sampling: greedy(),
                forward_steps: position,
                completion_tokens: out.len() + tokens.len(),
            })
        } else {
            CursorBoundary::Yield {
                joint_authority: None,
                position,
                digest: digest(&history),
            }
        },
    }
}

/// Accept and prefill a request (its first output is token 2), leaving the
/// backend parked before the first decode advance.
async fn started(h: &mut Harness, engine: &Arc<Engine>, max_new: u32) -> JobEvents {
    let response = engine.submit(job("m", None, None, PROMPT, max_new)).unwrap();
    h.step().await; // begin
    h.step().await; // prefill and the first token
    response
}

async fn decode_op(h: &mut Harness) -> Operation {
    let op = h.next().await;
    match op.command {
        CursorCommand::Advance {
            max_input_tokens, ..
        } => assert_eq!(max_input_tokens, N, "decode budget is the negotiated maximum"),
        _ => panic!("expected a decode advance"),
    }
    op
}

#[tokio::test]
async fn multi_token_batches_stream_each_token() {
    let (engine, mut h) = fixture_outputs(1, 1, 64, adaptive(), N);
    let response = started(&mut h, &engine, 8).await;
    let mut out = vec![2u32];
    for (chunk, done) in [(&[5u32, 6, 7][..], false), (&[8, 9, 10, 11][..], true)] {
        let op = decode_op(&mut h).await;
        op.reply.send(Ok(reply(&out, chunk, done))).unwrap();
        out.extend_from_slice(chunk);
    }
    let events = drain(response).await;
    let tokens: Vec<u32> = events
        .iter()
        .filter_map(|e| match e {
            JobEvent::Token(t) => Some(*t),
            _ => None,
        })
        .collect();
    assert_eq!(tokens, out);
    assert!(matches!(
        events.last(),
        Some(JobEvent::Finished {
            stop: StopReason::MaxNewTokens,
            completion_tokens: 8,
            ..
        })
    ));
    assert!(engine.backend_healthy());
}

#[tokio::test]
async fn single_token_backend_keeps_unit_decode_budget() {
    let (engine, mut h) = fixture_outputs(1, 1, 64, adaptive(), 1);
    let _response = started(&mut h, &engine, 8).await;
    let op = h.next().await;
    assert!(matches!(
        op.command,
        CursorCommand::Advance {
            max_input_tokens: 1,
            ..
        }
    ));
    h.respond(op);
}

async fn rejected(batch: impl FnOnce(&[u32]) -> CursorBatch, max_new: u32) {
    let (engine, mut h) = fixture_outputs(1, 1, 64, adaptive(), N);
    let response = started(&mut h, &engine, max_new).await;
    let op = decode_op(&mut h).await;
    op.reply.send(Ok(batch(&[2]))).unwrap();
    assert!(matches!(
        drain(response).await.last(),
        Some(JobEvent::Failed(_))
    ));
    assert!(!engine.backend_healthy());
}

#[tokio::test]
async fn multi_token_batches_fail_closed() {
    // More tokens than the advance's input budget.
    rejected(|out| reply(out, &[5, 6, 7, 8, 9], false), 16).await;
    // Past max_new_tokens (1 + 3 > 3), even with a consistent digest.
    rejected(|out| reply(out, &[5, 6, 7], true), 3).await;
    // A yield whose digest covers a different batch.
    rejected(
        |out| {
            let mut batch = reply(out, &[5, 6, 7], false);
            batch.observations[1] = CursorObservation::Token(9);
            batch
        },
        16,
    )
    .await;
    // A boundary that covers one token fewer than the batch carries.
    rejected(
        |out| {
            let mut batch = reply(out, &[5, 6], false);
            batch.observations.push(CursorObservation::Token(7));
            batch
        },
        16,
    )
    .await;
}
