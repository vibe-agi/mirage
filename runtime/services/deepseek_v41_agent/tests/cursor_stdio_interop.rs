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

fn owner_job(id: &str, owner: usize, output: u32) -> mirage_model_server::engine::Job {
    let mut request = job(id, &format!("owner-{owner}"), 1024 + owner * 17, output);
    request.prompt = (0..request.prompt.len())
        .map(|position| 20 + ((owner * 101 + position * 7) % 900) as u32)
        .collect();
    request.sampling.as_mut().unwrap().seed += owner as u64;
    request
}
fn scheduled(events: &[JobEvent]) -> (usize, usize) {
    events
        .iter()
        .find_map(|event| match event {
            JobEvent::Scheduled { slot, kept, .. } => Some((*slot, *kept)),
            _ => None,
        })
        .unwrap()
}
fn terminal(backend: &TracedCpp, id: &str) -> (usize, u64) {
    let exchanges = backend.exchanges.lock().unwrap();
    let done = exchanges
        .iter()
        .find(|e| e.request_id == id && e.boundary == "done")
        .unwrap();
    (done.position.unwrap(), done.digest.unwrap())
}

#[tokio::test]
async fn cpp_eight_owners_match_isolated_and_retain_all_histories_with_cap_four() {
    let oracle_child = cpp_with_slots(1).await;
    let oracle = TracedCpp::new(oracle_child.clone());
    let oracle_engine = resident(oracle.clone(), 16, ResidentConfig::default());
    let mut expected = vec![];
    for owner in 0..8 {
        let id = format!("oracle-{owner}");
        let events = drain(oracle_engine.submit(owner_job(&id, owner, 12)).unwrap()).await;
        assert!(
            matches!(events.last(), Some(JobEvent::Finished { .. })),
            "{events:?}"
        );
        expected.push((tokens(&events), terminal(&oracle, &id)));
    }
    oracle_child.shutdown().await.unwrap();
    for active in [8, 4] {
        let child = cpp_with_slots(8).await;
        let backend = TracedCpp::new(child.clone());
        let engine = resident(
            backend.clone(),
            16,
            ResidentConfig {
                max_active: Some(active),
                ..ResidentConfig::default()
            },
        );
        assert_eq!(engine.resident_status().unwrap().slot_count, 8);
        assert_eq!(engine.resident_status().unwrap().active_limit, active);
        let mut pending = vec![];
        for owner in 0..8 {
            pending.push(
                engine
                    .submit(owner_job(&format!("concurrent-{owner}"), owner, 12))
                    .unwrap(),
            );
        }
        let mut slots = vec![];
        for (owner, events) in pending.into_iter().enumerate() {
            let events = drain(events).await;
            assert_eq!(tokens(&events), expected[owner].0);
            assert_eq!(
                terminal(&backend, &format!("concurrent-{owner}")),
                expected[owner].1
            );
            slots.push(scheduled(&events).0);
        }
        {
            let exchanges = backend.exchanges.lock().unwrap();
            let mut live = std::collections::HashSet::new();
            let mut peak = 0;
            for exchange in exchanges.iter() {
                if exchange.boundary == "accepted" {
                    assert!(live.insert(exchange.request_id.clone()));
                    peak = peak.max(live.len());
                } else if exchange.boundary == "done" {
                    assert!(live.remove(&exchange.request_id));
                }
            }
            assert!(live.is_empty());
            assert_eq!(
                peak, active,
                "actual native cursor occupancy reaches frontend cap"
            );
        }
        slots.sort_unstable();
        assert_eq!(
            slots,
            (0..8).collect::<Vec<_>>(),
            "all physical banks including slot7 used"
        );
        assert!(
            engine
                .slots()
                .iter()
                .all(|slot| slot.valid && slot.tokens > 0)
        );
        for owner in 0..8 {
            let id = format!("reuse-{owner}");
            let events = drain(engine.submit(owner_job(&id, owner, 12)).unwrap()).await;
            assert_eq!(tokens(&events), expected[owner].0);
            assert_eq!(terminal(&backend, &id), expected[owner].1);
            assert_eq!(
                scheduled(&events).1,
                owner_job("length", owner, 12).prompt.len() - 1
            );
        }
        child.shutdown().await.unwrap();
    }
}

#[tokio::test]
async fn cpp_eight_bank_cancel_preserves_another_owner_history() {
    let child = cpp_with_slots(8).await;
    let backend = TracedCpp::with_first_request_gate(
        child.clone(),
        FirstRequestGate::TokenFreeYield { position: 256 },
    );
    let engine = resident(backend.clone(), 16, ResidentConfig::default());
    let cancelled = engine.submit(owner_job("cancel-eight", 0, 100)).unwrap();
    let mut others = vec![];
    for owner in 1..8 {
        let id = if owner == 7 {
            "survivor-eight".to_string()
        } else {
            format!("other-{owner}")
        };
        others.push(engine.submit(owner_job(&id, owner, 12)).unwrap());
    }
    let reached = backend.wait_for_gate().await.unwrap();
    assert_eq!(reached.request_id, "cancel-eight");
    assert_eq!(reached.token_count, 0);
    drop(cancelled);
    backend.release_gate();
    let mut survivor = vec![];
    for (index, events) in others.into_iter().enumerate() {
        let events = drain(events).await;
        assert!(
            matches!(events.last(), Some(JobEvent::Finished { .. })),
            "{events:?}"
        );
        if index == 6 {
            survivor = events;
        }
    }
    assert_eq!(
        scheduled(&survivor).0,
        7,
        "surviving owner uses last physical bank"
    );
    let oracle_child = cpp_with_slots(1).await;
    let oracle = TracedCpp::new(oracle_child.clone());
    let isolated = resident(oracle.clone(), 4, ResidentConfig::default());
    let expected = drain(
        isolated
            .submit(owner_job("survivor-oracle", 7, 12))
            .unwrap(),
    )
    .await;
    assert_eq!(tokens(&survivor), tokens(&expected));
    assert_eq!(
        terminal(&backend, "survivor-eight"),
        terminal(&oracle, "survivor-oracle")
    );
    tokio::time::timeout(Duration::from_secs(5), async {
        while engine.busy() {
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
    assert!(
        backend
            .exchanges
            .lock()
            .unwrap()
            .iter()
            .any(|e| e.request_id == "cancel-eight"
                && matches!(e.command, CppCommand::Cancel)
                && e.boundary == "done")
    );
    assert!(engine.backend_healthy());
    assert_eq!(engine.resident_status().unwrap().cancelling, 0);
    let repeated = drain(engine.submit(owner_job("survivor-reuse", 7, 12)).unwrap()).await;
    assert_eq!(tokens(&repeated), tokens(&expected));
    assert_eq!(
        terminal(&backend, "survivor-reuse"),
        terminal(&oracle, "survivor-oracle")
    );
    assert!(scheduled(&repeated).1 > 0);
    child.shutdown().await.unwrap();
    oracle_child.shutdown().await.unwrap();
}

#[test]
fn cpp_harness_rejects_noncanonical_slot_arguments() {
    let path = std::env::var("MIRAGE_CURSOR_CPU_BACKEND").expect("actual C++ harness path");
    for args in [
        vec!["--slots", "0"],
        vec!["--slots", "9"],
        vec!["--slots", "-1"],
        vec!["--slots", "+1"],
        vec!["--slots", "01"],
        vec!["--slots", " 1"],
        vec!["--slots"],
        vec!["--unknown", "8"],
    ] {
        let output = std::process::Command::new(&path)
            .args(&args)
            .output()
            .unwrap();
        assert!(!output.status.success(), "accepted {args:?}");
        assert!(output.stdout.is_empty(), "published readiness for {args:?}");
    }
}

#[tokio::test]
async fn cpp_child_negotiates_every_resident_count() {
    for count in 1..=8 {
        let child = cpp_with_slots(count).await;
        use mirage_model_server::{cursor_backend::CursorBackend, engine::SessionBackend};
        assert_eq!(child.info().slots, vec![1_048_576; count]);
        assert_eq!(child.capabilities().max_active, count);
        child.shutdown().await.unwrap();
    }
}

#[tokio::test]
async fn cpp_adaptive_matches_isolated_retains_forks_and_cancels_below_bank_count() {
    use mirage_model_server::{engine::StopReason, resident_scheduler::PrefillScheduling};
    let oracle_child = cpp_with_slots(1).await;
    let oracle = TracedCpp::new(oracle_child.clone());
    let isolated = resident(oracle.clone(), 8, ResidentConfig::default());
    let mut expected = vec![];
    for owner in 0..4 {
        let id = format!("adaptive-oracle-{owner}");
        let events = drain(isolated.submit(owner_job(&id, owner, 12)).unwrap()).await;
        assert!(matches!(
            events.last(),
            Some(JobEvent::Finished {
                stop: StopReason::MaxNewTokens,
                completion_tokens: 12,
                ..
            })
        ));
        expected.push((tokens(&events), terminal(&oracle, &id)));
    }
    let child = cpp_with_slots(4).await;
    let backend = TracedCpp::with_first_request_gate(child.clone(), FirstRequestGate::Accepted);
    let engine = mirage_model_server::engine::Engine::new_resident(
        backend.clone(),
        mirage_model_server::engine::EngineConfig {
            max_queue: 8,
            min_reuse_tokens: 1,
            min_fork_gain: 1,
        },
        ResidentConfig {
            prefill_scheduling: PrefillScheduling::Adaptive,
            quantum: 4096,
            prefill_duty_percent: 50,
            max_active: Some(2),
            ..ResidentConfig::default()
        },
    )
    .unwrap();
    let mut pending = vec![];
    for owner in 0..4 {
        pending.push(
            engine
                .submit(owner_job(&format!("adaptive-{owner}"), owner, 12))
                .unwrap(),
        );
    }
    backend.wait_for_gate().await.unwrap();
    backend.release_gate();
    for (owner, output) in pending.into_iter().enumerate() {
        let events = drain(output).await;
        assert!(matches!(
            events.last(),
            Some(JobEvent::Finished {
                stop: StopReason::MaxNewTokens,
                completion_tokens: 12,
                ..
            })
        ));
        assert_eq!(tokens(&events), expected[owner].0);
        assert_eq!(
            terminal(&backend, &format!("adaptive-{owner}")),
            expected[owner].1
        );
    }
    {
        let mut live = std::collections::HashSet::new();
        let mut peak = 0;
        for exchange in backend.exchanges.lock().unwrap().iter() {
            if exchange.boundary == "accepted" {
                assert!(live.insert(exchange.request_id.clone()));
                peak = peak.max(live.len());
            }
            if exchange.boundary == "done" {
                assert!(live.remove(&exchange.request_id));
            }
        }
        assert_eq!(peak, 2);
        assert!(live.is_empty());
    }
    assert_eq!(
        (
            engine.resident_status().unwrap().slot_count,
            engine.resident_status().unwrap().active_limit
        ),
        (4, 2)
    );
    for owner in 0..4 {
        let id = format!("adaptive-reuse-{owner}");
        let events = drain(engine.submit(owner_job(&id, owner, 12)).unwrap()).await;
        assert_eq!(
            scheduled(&events).1,
            owner_job("length", owner, 12).prompt.len() - 1
        );
        assert_eq!(tokens(&events), expected[owner].0);
        assert_eq!(terminal(&backend, &id), expected[owner].1);
    }
    let mut fork = owner_job("adaptive-fork", 0, 12);
    fork.agent = Some("child".into());
    let events = drain(engine.submit(fork).unwrap()).await;
    assert_eq!(
        scheduled(&events).1,
        owner_job("length", 0, 12).prompt.len() - 1
    );
    assert_eq!(tokens(&events), expected[0].0);
    assert_eq!(terminal(&backend, "adaptive-fork"), expected[0].1);
    let mut cancelled = engine
        .submit(owner_job("adaptive-cancel", 3, 10000))
        .unwrap();
    tokio::time::timeout(Duration::from_secs(10), async {
        loop {
            match cancelled.recv().await {
                Some(JobEvent::Token(_)) => break,
                Some(JobEvent::Failed(message)) => panic!("{message}"),
                None | Some(JobEvent::Finished { .. }) => panic!("finished before cancel"),
                _ => {}
            }
        }
    })
    .await
    .unwrap();
    drop(cancelled);
    tokio::time::timeout(Duration::from_secs(5), async {
        while engine.busy() {
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
    assert!(
        backend
            .exchanges
            .lock()
            .unwrap()
            .iter()
            .any(|e| e.request_id == "adaptive-cancel"
                && matches!(e.command, CppCommand::Cancel)
                && e.boundary == "done")
    );
    assert!(engine.backend_healthy());
    child.shutdown().await.unwrap();
    oracle_child.shutdown().await.unwrap();
}
