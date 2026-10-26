//! D3: multi-token advances end to end, the actual C++ SessionEngine CPU child (`--multi N`: its
//! slot model holds a verify's accepted rows) behind the resident frontend, against the same child
//! without multi-token advances. The live failure (2026-10-27): an EOS drawn after a batch's tokens
//! committed one more row than the frontend accepted, and the mismatch failed the whole backend.
mod cursor_common;
use cursor_common::*;
use mirage_model_server::{
    engine::{Engine, EngineConfig, Job, JobEvent, StopReason},
    resident_scheduler::{PrefillScheduling, ResidentConfig},
};
use std::{sync::Arc, time::Duration};

fn adaptive(child: Arc<dyn mirage_model_server::engine::SessionBackend>) -> Arc<Engine> {
    Engine::new_resident(
        child,
        EngineConfig {
            max_queue: 8,
            min_reuse_tokens: 1,
            min_fork_gain: usize::MAX,
        },
        ResidentConfig {
            prefill_scheduling: PrefillScheduling::Adaptive,
            quantum: 4096,
            prefill_duty_percent: 100,
            ..ResidentConfig::default()
        },
    )
    .unwrap()
}

async fn pair() -> (Arc<Engine>, Arc<Engine>) {
    (
        adaptive(cpp_with_slots(2).await),
        adaptive(cpp_with_args(&["--slots".into(), "2".into(), "--multi".into(), "16".into()]).await),
    )
}

fn greedy_job(id: &str, group: &str, prompt: Vec<u32>, output: u32, eos: u32) -> Job {
    let mut job = job(id, group, 1, output);
    job.prompt = prompt;
    job.eos_ids = vec![eos];
    job
}

fn finished(events: &[JobEvent]) -> (StopReason, usize) {
    match events.last() {
        Some(JobEvent::Finished {
            stop,
            completion_tokens,
            ..
        }) => (*stop, *completion_tokens),
        other => panic!("not finished: {other:?}"),
    }
}

async fn idle(engine: &Engine) {
    tokio::time::timeout(Duration::from_secs(10), async {
        while engine.busy() {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn multi_token_advances_carry_the_held_rows() {
    let job = || greedy_job("rows", "rows", (0..64).map(|i| 20 + i as u32).collect(), 120, 1);
    let mut streams = vec![];
    let mut traces = vec![];
    for args in [&["--slots", "2"][..], &["--slots", "2", "--multi", "16"][..]] {
        let argv: Vec<String> = args.iter().map(|a| a.to_string()).collect();
        let traced = TracedCpp::new(cpp_with_args(&argv).await);
        let engine = adaptive(traced.clone());
        streams.push(tokens(&drain(engine.submit(job()).unwrap()).await));
        let counts: Vec<usize> = traced
            .exchanges
            .lock()
            .unwrap()
            .iter()
            .filter(|e| e.token_count > 0)
            .map(|e| e.token_count)
            .collect();
        traces.push(counts);
    }
    assert_eq!(streams[0], streams[1]);
    assert_eq!(streams[0].len(), 120);
    // One token per advance without the capability; batches of up to 16 with it.
    assert!(traces[0].iter().all(|&n| n == 1) && traces[0].len() == 120);
    assert_eq!(traces[1].iter().sum::<usize>(), 120);
    assert!(traces[1].iter().any(|&n| n > 1) && traces[1].iter().all(|&n| n <= 16));
    assert!(traces[1].len() * 2 < traces[0].len(), "advances {} vs {}", traces[1].len(), traces[0].len());
}

#[tokio::test]
async fn multi_token_streams_equal_single_token_streams() {
    let (plain, multi) = pair().await;
    // A long prompt (adaptive prefill chunks, then multi-token decode), the needle shape.
    for (id, length, output) in [("short", 64, 60), ("long", 18_000, 88)] {
        let prompt: Vec<u32> = (0..length).map(|i| 20 + (i % 97) as u32).collect();
        let a = drain(plain.submit(greedy_job(id, id, prompt.clone(), output, 1)).unwrap()).await;
        let b = drain(multi.submit(greedy_job(id, id, prompt, output, 1)).unwrap()).await;
        assert_eq!(tokens(&a), tokens(&b), "{id}");
        assert_eq!(finished(&a), finished(&b), "{id}");
        assert_eq!(finished(&b), (StopReason::MaxNewTokens, output as usize));
    }
    assert!(plain.backend_healthy() && multi.backend_healthy());
}

#[tokio::test]
async fn eos_after_a_batch_s_tokens_finishes_and_keeps_the_slot() {
    let (plain, multi) = pair().await;
    let prompt: Vec<u32> = (0..300).map(|i| 30 + (i % 53) as u32).collect();
    let reference = tokens(&drain(plain.submit(greedy_job("ref", "ref", prompt.clone(), 80, 1)).unwrap()).await);
    // Every stop position: EOS = the token at index k (its first occurrence).
    let mut checked = 0;
    for k in 1..reference.len() {
        if reference[..k].contains(&reference[k]) {
            continue;
        }
        let eos = reference[k];
        let id = format!("eos-{k}");
        let a = drain(plain.submit(greedy_job(&id, &id, prompt.clone(), 80, eos)).unwrap()).await;
        let b = drain(multi.submit(greedy_job(&id, &id, prompt.clone(), 80, eos)).unwrap()).await;
        assert_eq!(tokens(&b), reference[..k].to_vec(), "eos at {k}");
        assert_eq!(tokens(&a), tokens(&b), "eos at {k}");
        assert_eq!(finished(&b), (StopReason::Eos, k), "eos at {k}");
        assert!(multi.backend_healthy(), "eos at {k}");
        checked += 1;
        if checked == 12 {
            break;
        }
    }
    assert!(checked >= 6);
    // The kept slot continues exactly (the next turn reuses prompt + output).
    let mut next = prompt.clone();
    next.extend_from_slice(&reference[..5]);
    next.extend_from_slice(&[40, 41, 42]);
    let a = drain(plain.submit(greedy_job("cont", "eos-5", next.clone(), 40, 1)).unwrap()).await;
    let b = drain(multi.submit(greedy_job("cont", "eos-5", next, 40, 1)).unwrap()).await;
    assert_eq!(tokens(&a), tokens(&b));
}

#[tokio::test]
async fn cancel_at_every_boundary_then_continue_equals_fresh() {
    let (plain, multi) = pair().await;
    let prompt: Vec<u32> = (0..200).map(|i| 25 + (i % 61) as u32).collect();
    for read in [1usize, 2, 3, 5, 8, 13, 21] {
        let group = format!("cc-{read}");
        // Read `read` tokens, then drop the stream (client disconnect).
        let mut rx = multi.submit(greedy_job(&group, &group, prompt.clone(), 100, 1)).unwrap();
        let mut seen = vec![];
        tokio::time::timeout(Duration::from_secs(10), async {
            while seen.len() < read {
                match rx.recv().await {
                    Some(JobEvent::Token(t)) => seen.push(t),
                    Some(JobEvent::Failed(m)) => panic!("failed before {read} tokens: {m}"),
                    None => panic!("closed before {read} tokens"),
                    Some(_) => {}
                }
            }
        })
        .await
        .unwrap();
        drop(rx);
        idle(&multi).await;
        assert!(multi.backend_healthy(), "cancel after {read}");
        // Continue the same conversation (keep/rollback on the cancelled slot) and compare with
        // the same history fresh on the single-token child.
        let mut next = prompt.clone();
        next.extend_from_slice(&seen);
        next.extend_from_slice(&[44, 45]);
        let continued = drain(multi.submit(greedy_job(&format!("{group}-c"), &group, next.clone(), 32, 1)).unwrap()).await;
        let fresh = drain(plain.submit(greedy_job(&format!("{group}-f"), &format!("{group}-f"), next, 32, 1)).unwrap()).await;
        assert_eq!(tokens(&continued), tokens(&fresh), "cancel after {read}");
        assert_eq!(finished(&continued), finished(&fresh), "cancel after {read}");
    }
}
