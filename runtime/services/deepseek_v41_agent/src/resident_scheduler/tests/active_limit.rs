use super::*;
use crate::serving_config::{CursorModeConfig, RESIDENT_TARGET_POSITIONS};

pub(super) fn limited(max_active: usize) -> ResidentConfig {
    ResidentConfig {
        max_active: Some(max_active),
        ..ResidentConfig::default()
    }
}

#[tokio::test]
async fn active_limit_bounds_live_begins_and_admission() {
    let (engine, mut h) = fixture(4, 2, limited(2));
    let status = engine.resident_status().unwrap();
    assert_eq!(
        (
            status.slot_count,
            status.active_limit,
            status.admission_capacity
        ),
        (4, 2, 4)
    );
    assert_eq!(serde_json::to_value(status).unwrap()["active_limit"], 2);
    let mut outputs = vec![];
    for id in ["a", "b", "c", "d"] {
        outputs.push(engine.submit(job(id, None, None, 1, 1)).unwrap());
    }
    assert!(matches!(
        engine.submit(job("fifth", None, None, 1, 1)),
        Err(SubmitError::QueueFull { .. })
    ));
    for id in ["a", "b"] {
        let begin = h.next().await;
        assert!(matches!(&begin.command, CursorCommand::Begin(r) if r.request_id == id));
        h.respond(begin);
    }
    let terminal = h.next().await;
    assert!(matches!(terminal.command, CursorCommand::Advance { .. }));
    assert_eq!(h.live.len(), 2);
    let status = engine.resident_status().unwrap();
    assert_eq!((status.active, status.queued), (2, 2));
    assert!(h.rx.try_recv().is_err());
    h.respond(terminal);
    let next = h.next().await;
    assert!(matches!(&next.command, CursorCommand::Begin(r) if r.request_id == "c"));
    h.respond(next);
    // Each remaining one-token job has exactly one advance after its Begin.
    for _ in 0..4 {
        h.step().await;
    }
    assert!(h.live.is_empty());
    for output in outputs {
        assert!(matches!(
            drain(output).await.last(),
            Some(JobEvent::Finished { .. })
        ));
    }
}

#[tokio::test]
async fn cancelling_cursor_holds_active_limit_until_ack() {
    let (engine, mut h) = fixture(4, 1, limited(1));
    let active = engine.submit(job("active", None, None, 1, 10)).unwrap();
    let waiting = engine.submit(job("waiting", None, None, 1, 1)).unwrap();
    h.step().await;
    let advance = h.next().await;
    assert!(matches!(advance.command, CursorCommand::Advance { .. }));
    drop(active);
    settle_duty_actor().await;
    assert_eq!(engine.resident_status().unwrap().active, 1);
    assert!(matches!(
        engine.try_reserve(),
        Err(SubmitError::QueueFull { .. })
    ));
    h.respond(advance);
    let cancel = h.next().await;
    assert!(matches!(cancel.command, CursorCommand::Cancel { .. }));
    let status = engine.resident_status().unwrap();
    assert_eq!((status.active, status.cancelling, status.queued), (1, 1, 1));
    assert_eq!(h.live.len(), 1);
    assert!(h.rx.try_recv().is_err());
    assert!(matches!(
        engine.try_reserve(),
        Err(SubmitError::QueueFull { .. })
    ));
    h.respond(cancel);
    let begin = h.next().await;
    assert!(matches!(&begin.command, CursorCommand::Begin(r) if r.request_id == "waiting"));
    h.respond(begin);
    h.step().await;
    assert!(matches!(
        drain(waiting).await.last(),
        Some(JobEvent::Finished { .. })
    ));
    assert!(engine.try_reserve().is_ok());
}

#[tokio::test]
async fn active_limit_retains_all_idle_histories() {
    let (engine, mut h) = fixture(4, 1, limited(1));
    for (slot, owner) in ["a", "b", "c", "d"].iter().enumerate() {
        let output = engine
            .submit(cache_job(owner, owner, None, slot as u32 + 3, 1))
            .unwrap();
        let begin = h.next().await;
        assert!(matches!(&begin.command, CursorCommand::Begin(r) if r.slot == slot && r.keep == 0));
        h.respond(begin);
        h.step().await;
        drain(output).await;
    }
    let histories = h.histories.clone();
    assert!(engine.slots().iter().all(|s| s.valid && s.tokens == 5));
    let output = engine
        .submit(cache_job("reuse-d", "d", None, 6, 1))
        .unwrap();
    let begin = h.next().await;
    assert!(
        matches!(&begin.command, CursorCommand::Begin(r) if r.slot == 3 && r.keep == 4 && r.fork_from.is_none())
    );
    h.respond(begin);
    h.step().await;
    let events = drain(output).await;
    assert!(matches!(events.last(), Some(JobEvent::Finished { .. })));
    assert_eq!(h.histories, histories);
    assert_eq!(engine.slots().len(), 4);
    assert_eq!(engine.stats().cached_tokens, 4);
}

#[tokio::test]
async fn active_limit_refused_begin_wakes_waiter() {
    let (engine, mut h) = fixture(4, 1, limited(1));
    let refused = engine.submit(job("refused", None, None, 1, 1)).unwrap();
    let waiting = engine.submit(job("waiting", None, None, 1, 1)).unwrap();
    let begin = h.next().await;
    assert!(matches!(begin.command, CursorCommand::Begin(_)));
    begin
        .reply
        .send(Ok(CursorBatch {
            request_id: "refused".into(),
            slot: 0,
            observations: vec![],
            boundary: CursorBoundary::Rejected {
                terminal: false,
                message: "refused".into(),
                snapshot: None,
            },
        }))
        .unwrap();
    assert!(matches!(
        drain(refused).await.last(),
        Some(JobEvent::Failed(_))
    ));
    let begin = h.next().await;
    assert!(matches!(&begin.command, CursorCommand::Begin(r) if r.request_id == "waiting"));
    h.respond(begin);
    h.step().await;
    assert!(matches!(
        drain(waiting).await.last(),
        Some(JobEvent::Finished { .. })
    ));
}

#[tokio::test(start_paused = true)]
async fn active_limit_queued_drop_and_transport_failure() {
    let (engine, mut h) = fixture(4, 2, limited(1));
    let active = engine.submit(job("active", None, None, 1, 10)).unwrap();
    let dropped = engine.submit(job("dropped", None, None, 1, 1)).unwrap();
    let waiting = engine.submit(job("waiting", None, None, 1, 1)).unwrap();
    h.step().await;
    let held = h.next().await;
    drop(dropped);
    settle_duty_actor().await;
    assert_eq!(engine.resident_status().unwrap().queued, 1);
    let replacement = engine.submit(job("replacement", None, None, 1, 1)).unwrap();
    held.reply.send(Err("transport lost".into())).unwrap();
    settle_duty_actor().await;
    let status = engine.resident_status().unwrap();
    assert_eq!(
        (status.active, status.queued, status.retained_prompt_bytes),
        (0, 0, 0)
    );
    assert!(engine.slots().iter().all(|s| !s.valid));
    assert!(!engine.backend_healthy());
    assert!(h.rx.try_recv().is_err());
    for output in [active, waiting, replacement] {
        let events = drain(output).await;
        assert_eq!(
            events.last(),
            Some(&JobEvent::Failed("transport lost".into()))
        );
        assert_eq!(
            events
                .iter()
                .filter(|e| matches!(e, JobEvent::Failed(_)))
                .count(),
            1
        );
    }
}

#[tokio::test]
async fn active_limit_configuration_and_status() {
    let (_, h) = fixture(4, 0, ResidentConfig::default());
    for configured in [None, Some(1), Some(2), Some(3), Some(4)] {
        let config = ResidentConfig {
            max_active: configured,
            ..ResidentConfig::default()
        };
        let expected = configured.unwrap_or(4);
        assert_eq!(config.resolve_active_limit(4).unwrap(), expected);
        let engine = Engine::new_resident(
            h.backend.clone(),
            EngineConfig {
                max_queue: 2,
                ..EngineConfig::default()
            },
            config,
        )
        .unwrap();
        let status = engine.resident_status().unwrap();
        assert_eq!(
            (
                status.active_limit,
                status.slot_count,
                status.admission_capacity
            ),
            (expected, 4, expected + 2)
        );
    }
    for configured in [0, 5, usize::MAX] {
        let config = limited(configured);
        assert!(config.resolve_active_limit(4).is_err());
        assert!(Engine::new_resident(h.backend.clone(), EngineConfig::default(), config).is_err());
    }
    for queue in [usize::MAX, tokio::sync::Semaphore::MAX_PERMITS] {
        assert!(
            Engine::new_resident(
                h.backend.clone(),
                EngineConfig {
                    max_queue: queue,
                    ..EngineConfig::default()
                },
                limited(1)
            )
            .is_err()
        );
    }
    assert!(ResidentConfig::default().resolve_active_limit(0).is_err());

    // Production validation uses the same contract, against actual capabilities.
    let mut backend = Controlled {
        joint_operations: h.backend.joint_operations.clone(),
        capabilities: h.backend.capabilities.clone(),
        operations: h.backend.operations.clone(),
        failure: Mutex::new(None),
        stop: tokio::sync::watch::channel(false).0,
    };
    backend
        .capabilities
        .info
        .slots
        .fill(RESIDENT_TARGET_POSITIONS);
    for configured in [
        None,
        Some(1),
        Some(2),
        Some(3),
        Some(4),
        Some(0),
        Some(5),
        Some(usize::MAX),
    ] {
        let mode = CursorModeConfig::Resident {
            transport: crate::cursor_backend::CursorTransportConfig::default(),
            resident: ResidentConfig {
                max_active: configured,
                ..ResidentConfig::default()
            },
        };
        assert_eq!(
            mode.validate_backend(&backend).is_ok(),
            configured.is_none_or(|n| (1..=4).contains(&n))
        );
    }
}

#[tokio::test]
async fn active_limit_refusals_bound_begin_fairness() {
    let (engine, mut h) = fixture(4, 2, limited(2));
    let active = engine.submit(job("active", None, None, 1, 10)).unwrap();
    let refused = engine.submit(job("refused", None, None, 1, 1)).unwrap();
    let waiting = engine.submit(job("waiting", None, None, 1, 1)).unwrap();
    h.step().await;
    let begin = h.next().await;
    assert!(matches!(&begin.command, CursorCommand::Begin(r) if r.request_id == "refused"));
    begin
        .reply
        .send(Ok(CursorBatch {
            request_id: "refused".into(),
            slot: 1,
            observations: vec![],
            boundary: CursorBoundary::Rejected {
                terminal: false,
                message: "refused".into(),
                snapshot: None,
            },
        }))
        .unwrap();
    drain(refused).await;
    let turn = h.next().await;
    assert!(
        matches!(&turn.command, CursorCommand::Advance { request_id, .. } if request_id == "active"),
        "{turn_command:?}",
        turn_command = turn.command
    );
    h.respond(turn);
    let begin = h.next().await;
    assert!(matches!(&begin.command, CursorCommand::Begin(r) if r.request_id == "waiting"));
    h.respond(begin);
    finish_duty_fixture(engine, vec![active, waiting], &mut h).await;
}
