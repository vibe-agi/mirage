//! Actual C++ SessionEngine CPU stdio interop; no skipped fixture gate.
mod cursor_common;
use cursor_common::*;
use mirage_model_server::{
    engine::{Engine, EngineConfig, Job, JobEvent},
    resident_scheduler::ResidentConfig,
};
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

#[tokio::test]
async fn cpp_schema4_joint_limits_match_scalar_and_retain_continuations() {
    for limit in [2, 4, 8] {
        let args = vec![
            "--slots".into(),
            "8".into(),
            "--joint-rows".into(),
            limit.to_string(),
        ];
        let oracle_child = cpp_with_args(&args).await;
        let oracle = resident(oracle_child.clone(), 16, ResidentConfig::default());
        let mut expected = vec![];
        for owner in 0..8 {
            let events = drain(
                oracle
                    .submit(owner_job(&format!("solo-{owner}"), owner, 8))
                    .unwrap(),
            )
            .await;
            assert!(
                matches!(events.last(), Some(JobEvent::Finished { .. })),
                "{events:?}"
            );
            expected.push(tokens(&events));
        }
        oracle_child.shutdown().await.unwrap();
        let child = cpp_with_args(&args).await;
        let engine = resident(
            child.clone(),
            16,
            ResidentConfig {
                joint_rows: limit,
                ..ResidentConfig::default()
            },
        );
        let pending = (0..8)
            .map(|owner| {
                engine
                    .submit(owner_job(&format!("joint-{owner}"), owner, 8))
                    .unwrap()
            })
            .collect::<Vec<_>>();
        for (owner, response) in pending.into_iter().enumerate() {
            let events = drain(response).await;
            assert!(
                matches!(events.last(), Some(JobEvent::Finished { .. })),
                "limit={limit}: {events:?}"
            );
            assert_eq!(tokens(&events), expected[owner]);
        }
        let status = engine.resident_status().unwrap();
        assert_eq!(status.joint.effective_limit, limit);
        assert_eq!(status.joint.negotiated_max_rows, limit);
        assert!(status.joint.calls > 0 && status.joint.rows >= status.joint.calls * 2);
        assert!(status.joint.widths[limit + 1..].iter().all(|n| *n == 0));
        for owner in 0..8 {
            let events = drain(
                engine
                    .submit(owner_job(&format!("reuse-joint-{owner}"), owner, 8))
                    .unwrap(),
            )
            .await;
            assert_eq!(tokens(&events), expected[owner]);
            assert_eq!(
                scheduled(&events).1,
                owner_job("len", owner, 8).prompt.len() - 1
            );
        }
        child.shutdown().await.unwrap();
    }
}

#[tokio::test]
async fn cpp_schema4_bad_last_draw_fails_complete_exchange() {
    use mirage_model_server::{
        cursor_backend::CursorBackend,
        cursor_protocol::{CursorBoundary, CursorCommand},
        engine::{BackendRequest, DIGEST_SEED, SessionBackend},
        joint_cursor_protocol::{JointCursorCommand, JointCursorRef},
    };
    let stderr_path = format!(
        "{}/task4-last-draw-stderr-{}.log",
        std::env::var("CARGO_TARGET_DIR").unwrap(),
        std::process::id()
    );
    // exec preserves the actual native child identity; only expected fault
    // diagnostics go to this retained file rather than the successful test log.
    let child = mirage_model_server::cursor_backend::CursorStdioBackend::spawn(
        std::path::Path::new("python3"), &[
            "-c".into(), "import os,sys; f=os.open(sys.argv[2],os.O_WRONLY|os.O_CREAT|os.O_TRUNC,0o600); os.dup2(f,2); os.close(f); os.execv(sys.argv[1],[sys.argv[1]]+sys.argv[3:])".into(),
            std::env::var("MIRAGE_CURSOR_CPU_BACKEND").unwrap(), stderr_path.clone(),
            "--slots".into(), "2".into(), "--joint-rows".into(), "2".into(), "--bad-last-row".into()
        ], mirage_model_server::cursor_backend::CursorTransportConfig { ready_timeout: Duration::from_secs(10), operation_timeout: Duration::from_secs(5), shutdown_timeout: Duration::from_secs(2) }
    ).await.unwrap();
    let mut rows = vec![];
    for slot in 0..2 {
        let id = format!("bad-{slot}");
        child
            .exchange(CursorCommand::Begin(BackendRequest {
                request_id: id.clone(),
                slot,
                keep: 0,
                keep_digest: DIGEST_SEED,
                append: vec![20, 21],
                eos_ids: vec![1],
                max_new_tokens: 3,
                sampling: None,
                rollback_points: vec![],
                fork_from: None,
            }))
            .await
            .unwrap();
        let batch = child
            .exchange(CursorCommand::Prepare {
                request_id: id.clone(),
                max_input_tokens: 256,
            })
            .await
            .unwrap();
        let CursorBoundary::Yield {
            joint_authority: Some(authority),
            ..
        } = batch.boundary
        else {
            panic!("prepared authority missing")
        };
        rows.push(JointCursorRef {
            request_id: id,
            expected: authority,
        });
    }
    assert!(
        child
            .exchange_joint(JointCursorCommand { rows })
            .await
            .is_err()
    );
    assert!(!child.is_healthy());
    child.shutdown().await.unwrap();
    assert!(
        std::fs::read_to_string(stderr_path)
            .unwrap()
            .contains("joint draw differs")
    );
}

struct RawJointChild {
    child: std::process::Child,
    input: Option<std::process::ChildStdin>,
    output: std::io::BufReader<std::process::ChildStdout>,
    rows: Vec<serde_json::Value>,
}
impl RawJointChild {
    fn start(extra: &[&str]) -> Self {
        use std::process::{Command, Stdio};
        let mut child = Command::new(std::env::var("MIRAGE_CURSOR_CPU_BACKEND").unwrap())
            .args(["--slots", "2", "--joint-rows", "2"])
            .args(extra)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        let input = child.stdin.take();
        let output = std::io::BufReader::new(child.stdout.take().unwrap());
        let mut raw = Self {
            child,
            input,
            output,
            rows: vec![],
        };
        let ready = raw.recv();
        assert_eq!(ready["schema_version"], 4);
        raw.send(serde_json::json!({"schema_version":4,"op":"hello","sequence":1,"capabilities":ready["capabilities"]}));
        assert_eq!(raw.recv()["event"], "hello_ack");
        for slot in 0..2 {
            raw.send(serde_json::json!({"schema_version":4,"op":"begin","sequence":2+slot*2,"request_id":format!("r{slot}"),"slot":slot,"keep":0,"keep_digest":"cbf29ce484222325","append":[20,21],"eos_ids":[1],"max_new_tokens":3}));
            assert_eq!(raw.recv()["event"], "accepted");
            raw.send(serde_json::json!({"schema_version":4,"op":"advance","sequence":3+slot*2,"request_id":format!("r{slot}"),"max_input_tokens":256,"yield_before_draw":true}));
            loop {
                let event = raw.recv();
                if event["event"] == "yield" {
                    assert!(!event["joint_authority"].is_null());
                    raw.rows.push(serde_json::json!({"request_id":event["request_id"],"authority":event["joint_authority"]}));
                    break;
                }
            }
        }
        raw
    }
    fn send(&mut self, value: serde_json::Value) {
        use std::io::Write;
        writeln!(self.input.as_mut().unwrap(), "{value}").unwrap();
        self.input.as_mut().unwrap().flush().unwrap();
    }
    fn recv(&mut self) -> serde_json::Value {
        use std::io::BufRead;
        let mut line = String::new();
        assert!(self.output.read_line(&mut line).unwrap() > 0, "child EOF");
        serde_json::from_str(&line).unwrap()
    }
    fn joint(&self) -> serde_json::Value {
        serde_json::json!({"schema_version":4,"op":"advance_joint","sequence":6,"rows":self.rows})
    }
    fn reject(mut self, command: serde_json::Value, expected: &str) {
        use std::io::Read;
        self.send(command);
        self.input.take();
        let mut tail = String::new();
        self.output.read_to_string(&mut tail).unwrap();
        assert!(tail.is_empty(), "earlier staged rows escaped: {tail}");
        assert!(!self.child.wait().unwrap().success());
        let mut stderr = String::new();
        self.child
            .stderr
            .take()
            .unwrap()
            .read_to_string(&mut stderr)
            .unwrap();
        assert!(
            stderr.contains(expected),
            "unexpected child diagnostic: {stderr}"
        );
    }
}
impl Drop for RawJointChild {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[test]
fn cpp_schema4_strict_keys_authorities_and_atomic_last_row() {
    for fault in [
        "alias",
        "unknown",
        "missing",
        "digest",
        "revision",
        "generation",
        "duplicate",
        "count",
        "top",
        "schema",
        "advance_missing_flag",
        "advance_wrong_flag",
        "last_draw",
    ] {
        let extra = if fault == "last_draw" {
            vec!["--bad-last-row"]
        } else {
            vec![]
        };
        let raw = RawJointChild::start(&extra);
        let mut command = raw.joint();
        match fault {
            "alias" => {
                let a = command["rows"][1]
                    .as_object_mut()
                    .unwrap()
                    .remove("authority")
                    .unwrap();
                command["rows"][1]["expected"] = a;
            }
            "unknown" => command["rows"][1]["authority"]["extra"] = 0.into(),
            "missing" => {
                command["rows"][1]["authority"]
                    .as_object_mut()
                    .unwrap()
                    .remove("digest");
            }
            "digest" => command["rows"][1]["authority"]["digest"] = "0000000000000000".into(),
            "revision" => command["rows"][1]["authority"]["revision"] = 99.into(),
            "generation" => command["rows"][1]["authority"]["generation"] = 99.into(),
            "duplicate" => command["rows"][1] = command["rows"][0].clone(),
            "count" => {
                command["rows"].as_array_mut().unwrap().pop();
            }
            "top" => command["request_id"] = "r0".into(),
            "schema" => command["schema_version"] = 3.into(),
            "advance_missing_flag" | "advance_wrong_flag" => {
                command = serde_json::json!({"schema_version":4,"op":"advance","sequence":6,"request_id":"r0","max_input_tokens":1});
                if fault == "advance_wrong_flag" {
                    command["yield_before_draw"] = 1.into();
                }
            }
            _ => {}
        }
        let expected = match fault {
            "alias" | "missing" | "advance_missing_flag" => "cursor field missing",
            "unknown" | "top" => "unknown cursor field",
            "digest" | "revision" | "generation" => "joint authority differs",
            "duplicate" => "joint ID differs",
            "count" => "joint row count differs",
            "schema" => "cursor envelope differs",
            "advance_wrong_flag" => "yield_before_draw must be boolean",
            "last_draw" => "joint draw differs",
            _ => unreachable!(),
        };
        raw.reject(command, expected);
    }
}

#[test]
fn cpp_joint_executor_counters_and_order_are_actual() {
    let directory = std::env::var("CARGO_TARGET_DIR").expect("owned Rust target directory");
    let path = format!(
        "{directory}/task4-cpu-joint-counters-{}.json",
        std::process::id()
    );
    let mut raw = RawJointChild::start(&["--stats-file", &path]);
    let mut command = raw.joint();
    command["rows"].as_array_mut().unwrap().reverse();
    raw.send(command);
    let mut ids = vec![];
    loop {
        let event = raw.recv();
        if event["event"] == "joint_complete" {
            assert_eq!(event["request_ids"], serde_json::json!(["r1", "r0"]));
            break;
        }
        if event["event"] == "yield" {
            ids.push(event["request_id"].as_str().unwrap().to_string());
        }
    }
    assert_eq!(ids, ["r1", "r0"]);
    raw.input.take();
    assert!(raw.child.wait().unwrap().success());
    use std::io::Read;
    let mut stderr = String::new();
    raw.child
        .stderr
        .take()
        .unwrap()
        .read_to_string(&mut stderr)
        .unwrap();
    assert!(stderr.is_empty(), "{stderr}");
    let counts: serde_json::Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    assert_eq!(counts["joint_calls"], 1);
    assert_eq!(counts["joint_rows"], 2);
    assert_eq!(
        counts["scalar_calls"], 2,
        "joint execution did not call scalar run"
    );
}

#[tokio::test]
async fn cpp_schema4_fork_cancel_and_sampling_preserve_source() {
    use mirage_model_server::{
        cursor_backend::CursorBackend,
        cursor_protocol::{CursorBoundary, CursorCommand},
        engine::{BackendRequest, DIGEST_SEED, Sampling},
        joint_cursor_protocol::{JointCursorCommand, JointCursorRef},
    };
    let child = cpp_with_args(&[
        "--slots".into(),
        "4".into(),
        "--joint-rows".into(),
        "4".into(),
    ])
    .await;
    let request = |id: &str, slot, append: Vec<u32>| BackendRequest {
        request_id: id.into(),
        slot,
        keep: 0,
        keep_digest: DIGEST_SEED,
        append,
        eos_ids: vec![1],
        max_new_tokens: 4,
        sampling: Some(Sampling {
            temperature: 0.7,
            top_p: 0.9,
            top_k: 20,
            seed: 123 + slot as u64,
        }),
        rollback_points: vec![],
        fork_from: None,
    };
    let mut seed = request("source", 0, vec![20; 16]);
    seed.max_new_tokens = 1;
    child.exchange(CursorCommand::Begin(seed)).await.unwrap();
    let seeded = child
        .exchange(CursorCommand::Advance {
            request_id: "source".into(),
            max_input_tokens: 256,
        })
        .await
        .unwrap();
    assert!(matches!(seeded.boundary, CursorBoundary::Done(_)));
    let mut fork = request("fork", 1, vec![21, 22]);
    fork.keep = 8;
    fork.keep_digest = mirage_model_server::engine::digest(&vec![20; 8]);
    fork.fork_from = Some(0);
    child.exchange(CursorCommand::Begin(fork)).await.unwrap();
    let denied = child
        .exchange(CursorCommand::Begin(request("writer", 0, vec![9])))
        .await
        .unwrap();
    assert!(matches!(
        denied.boundary,
        CursorBoundary::Rejected {
            terminal: false,
            ..
        }
    ));
    child
        .exchange(CursorCommand::Begin(request("peer", 2, vec![23, 24])))
        .await
        .unwrap();
    let mut rows = vec![];
    for id in ["fork", "peer"] {
        let batch = child
            .exchange(CursorCommand::Prepare {
                request_id: id.into(),
                max_input_tokens: 256,
            })
            .await
            .unwrap();
        let CursorBoundary::Yield {
            joint_authority: Some(expected),
            ..
        } = batch.boundary
        else {
            panic!("missing prepared authority")
        };
        rows.push(JointCursorRef {
            request_id: id.into(),
            expected,
        });
    }
    let batch = child
        .exchange_joint(JointCursorCommand { rows })
        .await
        .unwrap();
    assert_eq!(batch.rows.len(), 2);
    let cancelled = child
        .exchange(CursorCommand::Cancel {
            request_id: "fork".into(),
        })
        .await
        .unwrap();
    assert!(matches!(cancelled.boundary, CursorBoundary::Done(_)));
    loop {
        let batch = child
            .exchange(CursorCommand::Advance {
                request_id: "peer".into(),
                max_input_tokens: 1,
            })
            .await
            .unwrap();
        if matches!(batch.boundary, CursorBoundary::Done(_)) {
            break;
        }
    }
    let mut reuse = request("source-reuse", 0, vec![20]);
    reuse.keep = 15;
    reuse.keep_digest = mirage_model_server::engine::digest(&vec![20; 15]);
    reuse.max_new_tokens = 1;
    assert!(matches!(
        child
            .exchange(CursorCommand::Begin(reuse))
            .await
            .unwrap()
            .boundary,
        CursorBoundary::Accepted
    ));
    assert!(matches!(
        child
            .exchange(CursorCommand::Advance {
                request_id: "source-reuse".into(),
                max_input_tokens: 256
            })
            .await
            .unwrap()
            .boundary,
        CursorBoundary::Done(_)
    ));
    child.shutdown().await.unwrap();
}

// CPU arithmetic-child readiness coverage, not real-model or byte qualification.
#[tokio::test]
async fn nvfp4_schema2_child_provenance() {
    use mirage_model_server::engine::SessionBackend;
    for schema in [1, 2] {
        let child = cpp_with_target_schema(schema).await;
        let p = child.info().provenance.clone().unwrap();
        let value = serde_json::to_value(&p).unwrap();
        let mirage_model_server::engine::TargetProvenance::Pair(p) = p else { panic!("pair"); };
        assert_eq!(p.schema_version, schema);
        assert_eq!(p.build_id, "c".repeat(64));
        assert_eq!(value.as_object().unwrap().len(), if schema == 1 { 16 } else { 17 });
        assert_eq!(p.release_build_id, (schema == 2).then(|| "f".repeat(64)));
        println!("CPU arithmetic child schema{schema} provenance {value}");
        child.shutdown().await.unwrap();
    }
}

/// KV6: an agent's side question forks the agent's live (decoding) turn on the
/// actual C++ engine, runs beside it, and both streams equal isolated runs.
#[tokio::test]
async fn cpp_side_question_forks_a_decoding_turn() {
    fn agent(id: &str, group: &str, prompt: Vec<u32>, output: u32) -> Job {
        Job {
            prompt,
            agent: Some("a".into()),
            ..job(id, group, 1, output)
        }
    }
    let turn: Vec<u32> = (0..6000u32).map(|i| 2 + (i * 7919) % 1000).collect();
    let mut side = turn.clone();
    side.extend((0..24u32).map(|i| 500 + i));
    // Isolated references, each in its own session (nothing to fork from).
    let reference = Engine::new_resident(
        cpp().await,
        EngineConfig {
            max_queue: 4,
            min_reuse_tokens: 1,
            min_fork_gain: usize::MAX,
        },
        ResidentConfig::default(),
    )
    .unwrap();
    let solo_turn = reference.submit(agent("solo-turn", "r1", turn.clone(), 200));
    let solo_turn = drain(solo_turn.unwrap()).await;
    let solo_side = reference.submit(agent("solo-side", "r2", side.clone(), 8));
    let solo_side = drain(solo_side.unwrap()).await;
    let engine = Engine::new_resident(
        cpp().await,
        EngineConfig {
            max_queue: 4,
            min_reuse_tokens: 64,
            min_fork_gain: 1024,
        },
        ResidentConfig::default(),
    )
    .unwrap();
    let mut a = engine.submit(agent("turn", "s", turn.clone(), 200)).unwrap();
    let mut ea = vec![];
    tokio::time::timeout(Duration::from_secs(15), async {
        while let Some(e) = a.recv().await {
            let first = matches!(e, JobEvent::Token(_));
            ea.push(e);
            if first {
                break;
            }
        }
    })
    .await
    .expect("the turn decodes");
    let mut b = engine.submit(agent("side", "s", side.clone(), 8)).unwrap();
    let mut eb = vec![];
    let (mut done_a, mut done_b, mut a_done_first) = (false, false, false);
    tokio::time::timeout(Duration::from_secs(30), async {
        while !done_a || !done_b {
            tokio::select! {
                e = a.recv(), if !done_a => match e { Some(e) => ea.push(e), None => { done_a = true; a_done_first = !done_b; } },
                e = b.recv(), if !done_b => match e { Some(e) => eb.push(e), None => done_b = true },
            }
        }
    })
    .await
    .expect("both finish");
    let scheduled = eb.iter().find_map(|e| match e {
        JobEvent::Scheduled {
            kept, cached_tokens, ..
        } => Some((*kept, *cached_tokens)),
        _ => None,
    });
    let (kept, cached) = scheduled.expect("the side question was scheduled");
    assert!(
        kept >= turn.len() && cached == kept,
        "forked the live turn: kept {kept} cached {cached}"
    );
    assert!(!a_done_first, "the side question ran beside the turn, not after it");
    assert!(matches!(eb.last(), Some(JobEvent::Finished { reused, .. }) if *reused >= turn.len()), "{:?}", eb.last());
    assert_eq!(tokens(&eb), tokens(&solo_side), "the forked stream equals the isolated one");
    assert_eq!(tokens(&ea), tokens(&solo_turn), "the source's stream is unchanged");
    assert!(engine.backend_healthy());
}
