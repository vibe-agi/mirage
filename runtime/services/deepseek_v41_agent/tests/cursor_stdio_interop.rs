//! Actual C++ SessionEngine CPU stdio interop; no skipped fixture gate.
mod cursor_common;
use cursor_common::*;
use mirage_model_server::{engine::JobEvent, resident_scheduler::ResidentConfig};
use std::time::Duration;

#[tokio::test]
async fn cpp_child_interleave_and_cancel() {
    let child = cpp().await;
    let engine = resident(child.clone(), 4, ResidentConfig::default());
    assert_eq!(engine.resident_status().unwrap().capacity, 1_048_576);
    let solo_a = drain(engine.submit(job("solo-a", "solo-a", 4096, 24)).unwrap()).await;
    let solo_b = drain(engine.submit(job("solo-b", "solo-b", 4352, 24)).unwrap()).await;
    let mut a = engine.submit(job("a", "a", 4096, 24)).unwrap();
    let mut b = engine.submit(job("b", "b", 4352, 24)).unwrap();
    let (mut ea, mut eb) = (vec![], vec![]);
    let (mut pa, mut pb) = (false, false);
    tokio::time::timeout(Duration::from_secs(15), async {
        let (mut ca, mut cb) = (false, false);
        while !ca || !cb {
            tokio::select! {
                e = a.recv(), if !ca => match e { Some(e) => { pa |= matches!(e, JobEvent::Prefilled {..}); if matches!(e, JobEvent::Finished {..}) { assert!(pa && pb, "both actual cursors prefill before either completes"); } ea.push(e); }, None => ca = true },
                e = b.recv(), if !cb => match e { Some(e) => { pb |= matches!(e, JobEvent::Prefilled {..}); if matches!(e, JobEvent::Finished {..}) { assert!(pa && pb); } eb.push(e); }, None => cb = true },
            }
        }
    }).await.unwrap();
    assert_eq!(tokens(&ea), tokens(&solo_a));
    assert_eq!(tokens(&eb), tokens(&solo_b));
    for (events, prompt) in [(&ea, 4096), (&eb, 4352)] {
        let slot = events
            .iter()
            .find_map(|e| match e {
                JobEvent::Scheduled { slot, .. } => Some(*slot),
                _ => None,
            })
            .unwrap();
        assert_eq!(
            engine.slots()[slot].tokens,
            prompt + 23,
            "last emitted token remains pending"
        );
        assert!(engine.slots()[slot].valid);
    }
    let mut cancelled = engine.submit(job("cancel", "cancel", 8192, 100)).unwrap();
    let other = engine
        .submit(job("unrelated", "unrelated", 4096, 24))
        .unwrap();
    tokio::time::timeout(Duration::from_secs(15), async {
        loop {
            match cancelled.recv().await {
                Some(JobEvent::Token(_)) => break,
                Some(JobEvent::Failed(message)) => {
                    panic!(
                        "actual C++ cancellation request failed before its first token: {message}"
                    );
                }
                Some(event @ JobEvent::Finished { .. }) => {
                    panic!(
                        "actual C++ cancellation request finished before its first token: {event:?}"
                    );
                }
                None => panic!("actual C++ cancellation request closed before its first token"),
                Some(_) => {}
            }
        }
    })
    .await
    .expect("actual C++ cancellation request timed out waiting for its first token");
    drop(cancelled);
    let other = drain(other).await;
    assert_eq!(tokens(&other), tokens(&solo_a));
    tokio::time::timeout(Duration::from_secs(5), async {
        while engine.busy() {
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
    assert!(engine.backend_healthy());
    assert_eq!(engine.resident_status().unwrap().cancelling, 0);
    child.shutdown().await.unwrap();
    child.shutdown().await.unwrap();
}
