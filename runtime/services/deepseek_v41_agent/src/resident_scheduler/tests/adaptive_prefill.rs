use super::*;
use crate::serving_config::CursorModeConfig;

fn parsed_adaptive(active: usize) -> ResidentConfig {
    let CursorModeConfig::Resident { resident, .. } = CursorModeConfig::parse(|key| match key {
        "MIRAGE_CURSOR_BACKEND" => Some("1".into()),
        "MIRAGE_CURSOR_PREFILL_SCHEDULING" => Some("adaptive".into()),
        "MIRAGE_CURSOR_PREFILL_DUTY_PERCENT" => Some("50".into()),
        "MIRAGE_CURSOR_QUANTUM" => Some("4096".into()),
        "MIRAGE_CURSOR_MAX_ACTIVE" => Some(active.to_string()),
        _ => None,
    })
    .unwrap() else {
        panic!("resident mode")
    };
    resident
}

#[tokio::test(start_paused = true)]
async fn adaptive_cold_only_dispatches_without_clock_advance() {
    for (active, contended) in [(1, None), (4, None), (8, None), (4, Some(8192))] {
        let mut config = parsed_adaptive(active);
        config.quantum = 32768;
        config.prefill_contended_quantum = contended;
        let (engine, mut h) = fixture_capacity(active, active, 65536, config);
        let outputs: Vec<_> = (0..active)
            .map(|index| {
                engine
                    .submit(job(&format!("cold-{index}"), None, None, 60000, 1))
                    .unwrap()
            })
            .collect();
        for _ in 0..active {
            h.step().await;
        } // all accepted, no pending arrivals
        let first = h.next().await;
        timed_duty_reply(&mut h, first, 100).await;
        let second = h.rx.try_recv().expect(
            "adaptive cold-only prefill must dispatch immediately without advancing the clock",
        );
        assert!(matches!(
            second.command,
            CursorCommand::Advance {
                max_input_tokens: 32768,
                ..
            }
        ));
        h.respond(second);
        finish_duty_fixture(engine, outputs, &mut h).await;
    }
}

#[test]
fn adaptive_policy_exact_budgets_and_checked_samples() {
    let mut policy = PrefillBudgeter::new(4096, None).unwrap();
    assert_eq!(
        policy.status(),
        AdaptivePrefillStatus {
            min_tokens: 256,
            bulk_max_tokens: 4096,
            contended_max_tokens: 1024,
            target_ms: 1500,
            fixed_contended_tokens: None
        }
    );
    assert_eq!(policy.budget(true), 256);
    assert_eq!(policy.budget(false), 4096);
    policy.observe(Duration::from_millis(256), 256).unwrap();
    assert_eq!(policy.budget(true), 512);
    policy.observe(Duration::from_secs(2), 256).unwrap();
    assert_eq!(policy.budget(true), 256);
    assert!(policy.observe(Duration::ZERO, 0).is_err());
    assert!(policy.observe(Duration::ZERO, 1025).is_err());
    assert!(PrefillBudgeter::new(0, None).is_err());
    policy.observe(Duration::MAX, 1).unwrap();
    assert_eq!(policy.budget(true), 256);
    let mut tiny = PrefillBudgeter::new(32, None).unwrap();
    for duration in [Duration::ZERO, Duration::MAX] {
        tiny.observe(duration, 32).unwrap();
        assert_eq!(tiny.budget(true), 32);
        assert_eq!(tiny.budget(false), 32);
    }
    assert!(tiny.observe(Duration::ZERO, 33).is_err());
    let narrow = PrefillBudgeter::new(300, None).unwrap();
    assert_eq!(narrow.budget(false), 300);
    assert_eq!(narrow.budget(true), 256);
    let mut large = PrefillBudgeter::new(32768, None).unwrap();
    assert_eq!(
        large.status(),
        AdaptivePrefillStatus {
            min_tokens: 256,
            bulk_max_tokens: 32768,
            contended_max_tokens: 1024,
            target_ms: 1500,
            fixed_contended_tokens: None
        }
    );
    assert_eq!(large.budget(false), 32768);
    assert_eq!(large.budget(true), 256);
    for _ in 0..100 {
        large.observe(Duration::from_millis(1), 256).unwrap();
        assert!(large.budget(true) <= 1024);
    }
    assert_eq!(large.budget(true), 1024);
    assert_eq!(large.budget(false), 32768);
    assert!(large.observe(Duration::ZERO, 1025).is_err());
}

#[test]
fn adaptive_explicit_contended_quantum_keeps_exact_budget_and_observation_guards() {
    for tokens in [1, 8192, 32768] {
        let mut policy = PrefillBudgeter::new(32768, Some(tokens)).unwrap();
        assert_eq!(policy.status().fixed_contended_tokens, Some(tokens));
        assert_eq!(policy.status().min_tokens, tokens);
        assert_eq!(policy.status().contended_max_tokens, tokens);
        for elapsed in [Duration::ZERO, Duration::from_secs(30), Duration::MAX] {
            policy.observe(elapsed, tokens).unwrap();
            assert_eq!(policy.budget(true), tokens);
            assert_eq!(policy.budget(false), 32768);
        }
        assert!(policy.observe(Duration::ZERO, 0).is_err());
        assert!(policy.observe(Duration::ZERO, tokens + 1).is_err());
    }
    assert!(PrefillBudgeter::new(32768, Some(0)).is_err());
    assert!(PrefillBudgeter::new(32768, Some(32769)).is_err());
    let default = serde_json::to_value(PrefillBudgeter::new(4096, None).unwrap().status()).unwrap();
    assert!(default.get("fixed_contended_tokens").is_none());
    let explicit =
        serde_json::to_value(PrefillBudgeter::new(32768, Some(8192)).unwrap().status()).unwrap();
    assert_eq!(explicit["fixed_contended_tokens"], 8192);
}

#[test]
fn adaptive_configuration_exact_values_and_serial_ignore() {
    for (value, expected) in [
        ("fixed", PrefillScheduling::Fixed),
        ("adaptive", PrefillScheduling::Adaptive),
    ] {
        let CursorModeConfig::Resident { resident, .. } =
            CursorModeConfig::parse(|key| match key {
                "MIRAGE_CURSOR_BACKEND" => Some("1".into()),
                "MIRAGE_CURSOR_PREFILL_SCHEDULING" => Some(value.into()),
                _ => None,
            })
            .unwrap()
        else {
            panic!("resident")
        };
        assert_eq!(resident.prefill_scheduling, expected);
        assert_eq!(serde_json::to_value(expected).unwrap(), value);
    }
    for value in [
        "",
        " ",
        " adaptive",
        "adaptive ",
        "Adaptive",
        "ADAPTIVE",
        "unknown",
    ] {
        assert!(
            CursorModeConfig::parse(|key| match key {
                "MIRAGE_CURSOR_BACKEND" => Some("1".into()),
                "MIRAGE_CURSOR_PREFILL_SCHEDULING" => Some(value.into()),
                _ => None,
            })
            .is_err(),
            "accepted {value:?}"
        );
        assert!(matches!(
            CursorModeConfig::parse(
                |key| (key == "MIRAGE_CURSOR_PREFILL_SCHEDULING").then(|| value.into())
            )
            .unwrap(),
            CursorModeConfig::Serial
        ));
    }
    assert_eq!(
        ResidentConfig::default().prefill_scheduling,
        PrefillScheduling::Fixed
    );
}

fn adaptive_config(duty: usize) -> ResidentConfig {
    ResidentConfig {
        prefill_scheduling: PrefillScheduling::Adaptive,
        quantum: 4096,
        prefill_duty_percent: duty,
        ..ResidentConfig::default()
    }
}
fn actor_fixture(config: ResidentConfig) -> (Actor, Harness) {
    let (engine, h) = fixture(4, 8, config.clone());
    let (_tx, rx) = mpsc::channel(1);
    let actor = Actor {
        backend: h.backend.clone(),
        engine: EngineConfig {
            max_queue: 8,
            min_reuse_tokens: 1,
            min_fork_gain: 1,
        },
        prefill_budgeter: (config.prefill_scheduling == PrefillScheduling::Adaptive)
            .then(|| PrefillBudgeter::new(config.quantum, config.prefill_contended_quantum).unwrap()),
        config,
        active_limit: 4,
        rx,
        notify: Arc::new(Notify::new()),
        snapshot: Arc::new(Mutex::new(Snapshot {
            status: engine.resident_status().unwrap(),
            slots: vec![],
            stats: EngineStats::default(),
            failure: None,
        })),
        slots: (0..4).map(|_| Mirror::new(32768)).collect(),
        pending: VecDeque::new(),
        active: HashMap::new(),
        groups: VecDeque::new(),
        prefill_groups: VecDeque::new(),
        waiting_groups: VecDeque::new(),
        live_forks: true,
        begins_since_dispatch: 0,
        next_prefill_at: None,
        joint_status: JointStatus::default(),
        stats: EngineStats::default(),
        tick: 0,
        unique: 0,
        closed: false,
    };
    (actor, h)
}
async fn receive(actor: &mut Actor, request: Job) -> resident_mailbox::Receiver {
    let permit = Arc::new(
        Arc::new(tokio::sync::Semaphore::new(1))
            .acquire_owned()
            .await
            .unwrap(),
    );
    let (output, receiver) = resident_mailbox::channel(permit.clone(), actor.notify.clone());
    actor.receive(Submission {
        job: request,
        submitted: Instant::now(),
        output,
        _permit: permit,
        _charge: PromptCharge {
            bytes: 0,
            total: Arc::new(AtomicUsize::new(0)),
        },
    });
    receiver
}
fn advance_budget(command: &CursorCommand) -> usize {
    match command {
        CursorCommand::Advance {
            max_input_tokens, ..
        } => *max_input_tokens,
        _ => panic!("expected advance: {command:?}"),
    }
}
fn apply_command(actor: &mut Actor, h: &mut Harness, command: &CursorCommand, elapsed: Duration) {
    let context = actor.dispatch_context(command);
    actor
        .apply_exchange(command.request_id(), h.batch(command), context, elapsed)
        .unwrap();
}
async fn prepared_prefill_actor() -> (Actor, Harness, Vec<resident_mailbox::Receiver>) {
    prepared_prefill_actor_with_contended(None).await
}
async fn prepared_prefill_actor_with_contended(
    contended: Option<usize>,
) -> (Actor, Harness, Vec<resident_mailbox::Receiver>) {
    let mut config = adaptive_config(100);
    config.quantum = 32768;
    config.prefill_contended_quantum = contended;
    let (mut actor, mut h) = actor_fixture(config);
    let decoder = receive(&mut actor, job("decoder", Some("g"), Some("d"), 1, 1000)).await;
    let length = if contended.is_some() { 30000 } else { 4000 };
    let prefill = receive(&mut actor, job("prefill", Some("g"), Some("p"), length, 1)).await;
    for _ in 0..2 {
        let begin = actor.next_command().unwrap();
        apply_command(&mut actor, &mut h, &begin, Duration::ZERO);
    }
    let decoder_turn = actor.dispatch().unwrap();
    assert_eq!(decoder_turn.request_id(), "decoder");
    apply_command(&mut actor, &mut h, &decoder_turn, Duration::ZERO);
    let first = actor.dispatch().unwrap();
    assert_eq!(
        (first.request_id(), advance_budget(&first)),
        ("prefill", contended.unwrap_or(256))
    );
    apply_command(&mut actor, &mut h, &first, Duration::from_millis(1));
    (actor, h, vec![decoder, prefill])
}

#[tokio::test]
async fn adaptive_large_bulk_yields_to_scalar_and_recovers_after_cancel() {
    for contended in [None, Some(8192)] {
        let (mut actor, mut h, _outputs) = prepared_prefill_actor_with_contended(contended).await;
        // The helper has completed the first contended prefill. Decode keeps its
        // next turn, then a validated nonterminal prefill trains the same estimator.
        let decode = actor.dispatch().unwrap();
        assert_eq!(
            (decode.request_id(), advance_budget(&decode)),
            ("decoder", 1)
        );
        apply_command(&mut actor, &mut h, &decode, Duration::ZERO);
        let prefill = actor.dispatch().unwrap();
        assert_eq!(
            (prefill.request_id(), advance_budget(&prefill)),
            ("prefill", contended.unwrap_or(256))
        );
        apply_command(&mut actor, &mut h, &prefill, Duration::from_millis(256));
        let trained = actor.prefill_budgeter.as_ref().unwrap().budget(true);
        assert_eq!(trained, contended.unwrap_or(512));
        actor.active.get_mut("decoder").unwrap().cancel("test");
        let cancel = actor.dispatch().unwrap();
        assert!(matches!(cancel, CursorCommand::Cancel { .. }));
        apply_command(&mut actor, &mut h, &cancel, Duration::ZERO);
        actor.next_prefill_at = Some(Instant::now() + Duration::from_secs(1));
        let bulk = actor.dispatch().expect("idle prefill bypasses cooldown");
        assert_eq!(
            (bulk.request_id(), advance_budget(&bulk)),
            ("prefill", 32768)
        );
        assert!(!actor.dispatch_context(&bulk).contended);
        apply_command(&mut actor, &mut h, &bulk, Duration::from_secs(10));
        assert_eq!(
            actor.prefill_budgeter.as_ref().unwrap().budget(true),
            trained
        );
    }
}

#[tokio::test]
async fn adaptive_samples_committed_rows_and_withholds_invalid_batch() {
    let (mut actor, mut h, mut outputs) = prepared_prefill_actor().await;
    let command = CursorCommand::Advance {
        request_id: "prefill".into(),
        max_input_tokens: 256,
    };
    let context = actor.dispatch_context(&command);
    let before = actor.active["prefill"].authoritative.0;
    let partial = CursorBatch {
        request_id: "prefill".into(),
        slot: actor.active["prefill"].slot,
        observations: vec![CursorObservation::Progress {
            position: before + 128,
        }],
        boundary: CursorBoundary::Yield {
            joint_authority: None,
            position: before + 128,
            digest: digest(&vec![3; before + 128]),
        },
    };
    actor
        .apply_exchange("prefill", partial, context, Duration::from_millis(512))
        .unwrap();
    assert_eq!(
        actor.prefill_budgeter.as_ref().unwrap().budget(true),
        256,
        "128 committed rows, not requested256"
    );
    let old_cost = actor.prefill_budgeter.as_ref().unwrap().budget(true);
    let slot = actor.active["prefill"].slot;
    let bad = CursorBatch {
        request_id: "prefill".into(),
        slot,
        observations: vec![
            CursorObservation::Prefilled {
                position: 4000,
                reused: 0,
            },
            CursorObservation::Token(2),
        ],
        boundary: CursorBoundary::Yield {
            joint_authority: None,
            position: 4000,
            digest: 0,
        },
    };
    let command = CursorCommand::Advance {
        request_id: "prefill".into(),
        max_input_tokens: 4096,
    };
    let context = actor.dispatch_context(&command);
    // The invalid batch desynchronizes this request only (contained, not an actor error).
    actor
        .apply_exchange("prefill", bad, context, Duration::ZERO)
        .unwrap();
    assert!(actor.active["prefill"].untrusted && !actor.slots[slot].valid);
    assert_eq!(
        actor.prefill_budgeter.as_ref().unwrap().budget(true),
        old_cost
    );
    let output = outputs.pop().unwrap();
    // No prefilled/token output from the invalid batch can escape validation.
    actor.fail("invalid test batch".into());
    let events = drain(JobEvents::Resident(output)).await;
    assert!(
        !events
            .iter()
            .any(|e| matches!(e, JobEvent::Token(_) | JobEvent::Prefilled { .. }))
    );
    // The direct partial reply deliberately differs from the harness snapshot.
    h.live.clear();
}

#[tokio::test]
async fn adaptive_estimator_excludes_bulk_probe_scalar_first_cancel_and_terminal() {
    for excluded in [
        "invalid-digest",
        "bulk",
        "scalar",
        "first",
        "prior-cancel",
        "during-cancel",
        "unchanged",
        "lower",
        "too-large",
        "terminal",
        "final",
        "token",
        "rejected",
        "invalid-budget",
    ] {
        let (mut actor, mut h, _outputs) = prepared_prefill_actor().await;
        let command = CursorCommand::Advance {
            request_id: "prefill".into(),
            max_input_tokens: if excluded == "invalid-budget" {
                1
            } else {
                4096
            },
        };
        let mut context = actor.dispatch_context(&command);
        let old_cost = actor.prefill_budgeter.as_ref().unwrap().budget(true);
        let before = context.position;
        let mut batch = h.batch(&CursorCommand::Advance {
            request_id: "prefill".into(),
            max_input_tokens: 256,
        });
        match excluded {
            "invalid-digest" => {
                if let CursorBoundary::Yield { digest, .. } = &mut batch.boundary {
                    *digest ^= 1;
                }
            }
            "bulk" => context.contended = false,
            "scalar" => context.prefill = false,
            "first" => context.prepared = false,
            "prior-cancel" => context.cancelled = true,
            "during-cancel" => actor.active.get_mut("prefill").unwrap().cancel("test"),
            "unchanged" | "lower" | "too-large" => {
                let position = match excluded {
                    "unchanged" => before,
                    "lower" => before - 1,
                    _ => before + 1025,
                };
                batch.observations.clear();
                batch.boundary = CursorBoundary::Yield {
                    joint_authority: None,
                    position,
                    digest: digest(&vec![3; position]),
                };
            }
            "terminal" => {
                batch = h.batch(&CursorCommand::Cancel {
                    request_id: "prefill".into(),
                })
            }
            "final" => {
                batch.observations = vec![CursorObservation::Prefilled {
                    reused: 0,
                    position: 4000,
                }];
                batch.boundary = CursorBoundary::Yield {
                    joint_authority: None,
                    position: 4000,
                    digest: digest(&vec![3; 4000]),
                };
            }
            "token" => {
                actor
                    .active
                    .get_mut("prefill")
                    .unwrap()
                    .submission
                    .job
                    .max_new_tokens = 2;
                h.live.get_mut("prefill").unwrap().request.max_new_tokens = 2;
                batch = h.batch(&command);
            }
            "rejected" => {
                batch.observations.clear();
                batch.boundary = CursorBoundary::Rejected {
                    terminal: true,
                    message: "test".into(),
                    snapshot: Some(actor.active["prefill"].authoritative),
                };
            }
            "invalid-budget" => {}
            _ => unreachable!(),
        }
        let result = actor.apply_exchange("prefill", batch, context, Duration::from_millis(1));
        result.unwrap();
        // Invalid batches desynchronize the request (contained); the rest are valid.
        let invalid = excluded == "invalid-budget" || excluded == "invalid-digest";
        assert_eq!(
            actor.active.get("prefill").is_some_and(|a| a.untrusted),
            invalid,
            "{excluded}"
        );
        assert_eq!(
            actor.prefill_budgeter.as_ref().unwrap().budget(true),
            old_cost,
            "trained on {excluded}"
        );
    }
}

#[tokio::test]
async fn adaptive_independent_turns_at_duty100_and_fixed_budgets() {
    for adaptive in [false, true] {
        for duty in [50, 100] {
            let mut config = adaptive_config(duty);
            if !adaptive {
                config.prefill_scheduling = PrefillScheduling::Fixed;
            }
            let (mut actor, mut h) = actor_fixture(config);
            let mut outputs = vec![];
            for (id, group, agent, length) in [
                ("p1", "g", Some("p1"), 20000),
                ("d", "g", Some("d"), 1),
                ("p2", "other", None, 20000),
            ] {
                outputs.push(receive(&mut actor, job(id, Some(group), agent, length, 100)).await);
            }
            for _ in 0..3 {
                let begin = actor.next_command().unwrap();
                apply_command(&mut actor, &mut h, &begin, Duration::ZERO);
            }
            let mut prefills = vec![];
            for _ in 0..15 {
                let command = actor.dispatch().unwrap();
                if actor.active["d"].prefilled
                    && command.request_id() != "d"
                    && actor.dispatch_context(&command).prefill
                {
                    prefills.push(command.request_id().to_string());
                }
                let expected = if adaptive {
                    if !actor.dispatch_context(&command).prefill {
                        1
                    } else if actor.scalar_runnable() {
                        actor.prefill_budgeter.as_ref().unwrap().budget(true)
                    } else {
                        4096
                    }
                } else {
                    4096
                };
                assert_eq!(advance_budget(&command), expected);
                apply_command(&mut actor, &mut h, &command, Duration::ZERO);
            }
            if adaptive || duty < 100 {
                assert!(prefills.windows(2).all(|w| w[0] != w[1]), "{prefills:?}");
            }
            assert!(outputs.len() == 3);
        }
    }
}

#[tokio::test(start_paused = true)]
async fn adaptive_bulk_is_pinned_across_arrival_cancel_and_deadline() {
    for (action, contended) in [
        ("arrival", None),
        ("cancel", None),
        ("deadline", None),
        ("arrival", Some(8192)),
    ] {
        let mut config = adaptive_config(50);
        config.quantum = 32768;
        config.prefill_contended_quantum = contended;
        if action == "deadline" {
            config.request_timeout = Duration::from_secs(1);
            config.queue_timeout = Duration::from_millis(500);
        }
        let (engine, mut h) = fixture_capacity(1, 4, 65536, config);
        let mut cold = Some(engine.submit(job("cold", None, None, 60000, 1)).unwrap());
        h.step().await;
        let held = h.next().await;
        assert_eq!(advance_budget(&held.command), 32768);
        let arrival = engine.submit(job("arrival", None, None, 100, 1)).unwrap();
        if action == "cancel" {
            drop(cold.take());
        }
        tokio::time::advance(Duration::from_millis(if action == "deadline" {
            1100
        } else {
            100
        }))
        .await;
        settle_duty_actor().await;
        assert_duty_idle(&mut h);
        assert_eq!(engine.resident_status().unwrap().active, 1);
        h.respond(held);
        settle_duty_actor().await;
        let next = h.rx.try_recv().expect("reply releases the pinned exchange");
        if action == "arrival" {
            assert_eq!(
                (next.command.request_id(), advance_budget(&next.command)),
                ("cold", contended.unwrap_or(256)),
                "pending arrival shrinks budget but does not close cold-only gate"
            );
        } else {
            assert!(matches!(next.command, CursorCommand::Cancel { .. }));
        }
        h.respond(next);
        finish_duty_fixture(engine, cold.into_iter().chain([arrival]).collect(), &mut h).await;
    }
}

#[tokio::test]
async fn adaptive_cached_probe_and_scalar_loss_return_to_prefill_without_training() {
    for kind in ["probe", "scalar"] {
        let (mut actor, mut h) = actor_fixture(adaptive_config(50));
        let first = receive(&mut actor, job("seed", Some("owner"), None, 1000, 1)).await;
        let begin = actor.next_command().unwrap();
        apply_command(&mut actor, &mut h, &begin, Duration::ZERO);
        let advance = actor.dispatch().unwrap();
        apply_command(&mut actor, &mut h, &advance, Duration::ZERO);
        drop(first);
        let output = receive(&mut actor, job("cached", Some("owner"), None, 1000, 10)).await;
        let begin = actor.next_command().unwrap();
        assert!(matches!(&begin, CursorCommand::Begin(r) if r.keep == 999));
        apply_command(&mut actor, &mut h, &begin, Duration::ZERO);
        let probe = actor.dispatch().unwrap();
        assert_eq!(advance_budget(&probe), 1);
        assert!(!actor.dispatch_context(&probe).prefill);
        if kind == "scalar" {
            apply_command(&mut actor, &mut h, &probe, Duration::ZERO);
        }
        let command = if kind == "scalar" {
            actor.dispatch().unwrap()
        } else {
            probe
        };
        assert_eq!(advance_budget(&command), 1);
        let context = actor.dispatch_context(&command);
        let slot = actor.active["cached"].slot;
        let lost = CursorBatch {
            request_id: "cached".into(),
            slot,
            observations: vec![],
            boundary: CursorBoundary::Yield {
                joint_authority: None,
                position: 0,
                digest: DIGEST_SEED,
            },
        };
        actor
            .apply_exchange("cached", lost, context, Duration::from_millis(1))
            .unwrap();
        assert_eq!(actor.prefill_budgeter.as_ref().unwrap().budget(true), 256);
        actor.next_prefill_at = Some(Instant::now() + Duration::from_secs(1));
        let replay = actor
            .dispatch()
            .expect("lost sole scalar permits prefill duty bypass");
        assert_eq!(advance_budget(&replay), 4096);
        assert!(actor.dispatch_context(&replay).prefill);
        assert!(!actor.active["cached"].cached_first_step());
        drop(output);
    }
}

#[tokio::test(start_paused = true)]
async fn adaptive_cancel_retains_fork_source_writer_and_active_cap_until_ack() {
    let mut config = adaptive_config(50);
    config.max_active = Some(2);
    let (engine, mut h) = fixture(4, 4, config);
    let seed = engine.submit(job("seed", Some("g"), None, 5, 1)).unwrap();
    h.step().await;
    h.step().await;
    drain(seed).await;
    let child = engine
        .submit(job("child", Some("g"), Some("c"), 6000, 5))
        .unwrap();
    let begin = h.next().await;
    assert!(matches!(&begin.command, CursorCommand::Begin(r) if r.fork_from == Some(0)));
    h.respond(begin);
    let held = h.next().await;
    drop(child);
    let rewrite = engine
        .submit(job("rewrite", Some("g"), None, 7, 1))
        .unwrap();
    settle_duty_actor().await;
    assert_duty_idle(&mut h);
    h.respond(held);
    let cancel = h.next().await;
    assert!(matches!(cancel.command, CursorCommand::Cancel { .. }));
    settle_duty_actor().await;
    assert_duty_idle(&mut h);
    assert_eq!(
        (
            engine.resident_status().unwrap().active,
            engine.resident_status().unwrap().cancelling
        ),
        (1, 1)
    );
    assert!(engine.resident_status().unwrap().retained_prompt_bytes >= 6000 * 4);
    h.respond(cancel);
    let begin = h.next().await;
    assert!(
        matches!(&begin.command, CursorCommand::Begin(r) if r.request_id == "rewrite" && r.slot == 0)
    );
    h.respond(begin);
    finish_duty_fixture(engine, vec![rewrite], &mut h).await;
}

#[tokio::test]
async fn adaptive_near_million_admission_and_active_limit_remain_exact() {
    let capacity = crate::serving_config::RESIDENT_TARGET_POSITIONS;
    let mut config = adaptive_config(100);
    config.max_active = Some(1);
    let (engine, mut h) = fixture_capacity(4, 1, capacity, config);
    let large = engine
        .submit(job("near-million", None, None, capacity - 1, 1))
        .unwrap();
    assert!(matches!(
        engine.submit(job("too-large", None, None, capacity, 1)),
        Err(SubmitError::ContextLimit { .. })
    ));
    let queued = engine.submit(job("queued", None, None, 1, 1)).unwrap();
    assert!(matches!(
        engine.submit(job("over-cap", None, None, 1, 1)),
        Err(SubmitError::QueueFull { .. })
    ));
    h.step().await;
    let held = h.next().await;
    assert_eq!(
        advance_budget(&held.command),
        256,
        "pending demand affects only budget"
    );
    assert_eq!(engine.resident_status().unwrap().capacity, capacity);
    assert_eq!(
        (
            engine.resident_status().unwrap().active,
            engine.resident_status().unwrap().active_limit
        ),
        (1, 1)
    );
    drop(large);
    drop(queued);
    h.respond(held);
    h.step().await;
    settle_duty_actor().await;
    assert!(!engine.busy());
}

#[tokio::test(start_paused = true)]
async fn adaptive_sustained_scalar_replenishing_begins_refusals_probes_and_cancels_progress() {
    for same_group in [false, true] {
        let (mut actor, mut h) = actor_fixture(adaptive_config(50));
        let mut outputs = vec![];
        for (id, group, agent, length, count) in [
            ("d", "g", Some("d"), 1, 1000),
            ("p1", "g", Some("p1"), 20000, 1),
            (
                "p2",
                if same_group { "g" } else { "other" },
                Some("p2"),
                20000,
                1,
            ),
            ("cache-seed", "cache", None, 3, 1),
        ] {
            outputs.push(receive(&mut actor, job(id, Some(group), agent, length, count)).await);
        }
        for _ in 0..4 {
            let begin = actor.next_command().unwrap();
            apply_command(&mut actor, &mut h, &begin, Duration::ZERO);
        }
        while actor.active.contains_key("cache-seed") || !actor.active["d"].prefilled {
            let command = actor.next_command().unwrap();
            apply_command(&mut actor, &mut h, &command, Duration::ZERO);
        }
        let mut serial = 0;
        let mut prefills = HashMap::<String, usize>::new();
        let mut scalar = 0;
        let mut scalar_turns = vec![];
        let mut probes = 0;
        let mut refusals = 0;
        let mut cancelled = false;
        for turn in 0..100 {
            if actor.pending.is_empty() && actor.active.len() < 4 {
                let id = format!("arrival-{serial}");
                serial += 1;
                outputs.push(receive(&mut actor, job(&id, Some("cache"), None, 3, 1)).await);
            }
            if turn == 60 {
                actor.active.get_mut("p2").unwrap().cancel("fair cancel");
            }
            let command = actor
                .next_command()
                .expect("scalar or admission always runnable");
            match &command {
                CursorCommand::Begin(_) if serial % 2 == 0 => {
                    let mut batch = h.batch(&command);
                    h.live.remove(command.request_id());
                    batch.boundary = CursorBoundary::Rejected {
                        terminal: false,
                        message: "fixture refusal".into(),
                        snapshot: None,
                    };
                    let context = actor.dispatch_context(&command);
                    actor
                        .apply_exchange(command.request_id(), batch, context, Duration::ZERO)
                        .unwrap();
                    refusals += 1;
                }
                _ => {
                    let context = actor.dispatch_context(&command);
                    if command.request_id() == "d" {
                        scalar += 1;
                        scalar_turns.push(turn);
                        assert_eq!(advance_budget(&command), 1);
                    }
                    if actor.active[command.request_id()].cached_first_step() {
                        probes += 1;
                        assert_eq!(advance_budget(&command), 1);
                    }
                    if context.prefill && command.request_id().starts_with('p') {
                        *prefills.entry(command.request_id().into()).or_default() += 1;
                    }
                    if matches!(command, CursorCommand::Cancel { .. }) {
                        assert_eq!(command.request_id(), "p2");
                        cancelled = true;
                    }
                    apply_command(&mut actor, &mut h, &command, Duration::ZERO);
                    if context.prefill {
                        actor.next_prefill_at = Some(Instant::now() + Duration::from_millis(10));
                    }
                }
            }
            // Periodic openings amid sustained scalar work and replenished Begin.
            if turn % 5 == 0 {
                tokio::time::advance(Duration::from_millis(10)).await;
            }
        }
        assert!(
            scalar > 1
                && scalar_turns.windows(2).all(|w| w[1] - w[0] <= 16)
                && probes > 1
                && refusals > 1
                && cancelled,
            "scalar={scalar} probes={probes} refusals={refusals} cancel={cancelled}"
        );
        assert!(
            prefills.get("p1").copied().unwrap_or(0) >= 3
                && prefills.get("p2").copied().unwrap_or(0) >= 3,
            "{prefills:?}"
        );
    }
}

#[tokio::test]
async fn adaptive_prompt_and_replay_exhausting_yields_do_not_train() {
    for replay in [false, true] {
        for exhausted in [false, true] {
            let (mut actor, mut h, _outputs) = prepared_prefill_actor().await;
            let mut prefix = vec![3; 4000];
            if replay {
                // Reach a real prefilled, two-token state before losing native
                // committed state. Replay must consume the first emitted token.
                actor
                    .active
                    .get_mut("prefill")
                    .unwrap()
                    .submission
                    .job
                    .max_new_tokens = 10;
                h.live.get_mut("prefill").unwrap().request.max_new_tokens = 10;
                let final_prefill = CursorCommand::Advance {
                    request_id: "prefill".into(),
                    max_input_tokens: 4096,
                };
                apply_command(&mut actor, &mut h, &final_prefill, Duration::ZERO);
                let scalar = CursorCommand::Advance {
                    request_id: "prefill".into(),
                    max_input_tokens: 1,
                };
                apply_command(&mut actor, &mut h, &scalar, Duration::ZERO);
                assert!(actor.active["prefill"].prefilled);
                assert_eq!(actor.active["prefill"].emitted, 2);
                prefix.push(2);
            }
            let target = if replay { 4001 } else { 4000 };
            let position = if exhausted { target } else { target - 1 };
            let prior = position - 100;
            let slot = actor.active["prefill"].slot;
            let preparation = CursorCommand::Advance {
                request_id: "prefill".into(),
                max_input_tokens: if replay { 1 } else { 4096 },
            };
            let mut context = actor.dispatch_context(&preparation);
            context.contended = false; // preparation is excluded; preserve seed
            let batch = CursorBatch {
                request_id: "prefill".into(),
                slot,
                observations: vec![],
                boundary: CursorBoundary::Yield {
                    joint_authority: None,
                    position: prior,
                    digest: digest(&prefix[..prior]),
                },
            };
            actor
                .apply_exchange("prefill", batch, context, Duration::ZERO)
                .unwrap();
            let command = CursorCommand::Advance {
                request_id: "prefill".into(),
                max_input_tokens: 256,
            };
            let context = actor.dispatch_context(&command);
            assert!(context.prefill && context.contended && context.prepared);
            assert_eq!(context.prefill_target, target);
            let old_budget = actor.prefill_budgeter.as_ref().unwrap().budget(true);
            let batch = CursorBatch {
                request_id: "prefill".into(),
                slot,
                observations: vec![],
                boundary: CursorBoundary::Yield {
                    joint_authority: None,
                    position,
                    digest: digest(&prefix[..position]),
                },
            };
            actor
                .apply_exchange("prefill", batch, context, Duration::from_millis(100))
                .unwrap();
            assert_eq!(
                actor.prefill_budgeter.as_ref().unwrap().budget(true),
                if exhausted { old_budget } else { 512 },
                "replay={replay} exhausted={exhausted}"
            );
            assert_eq!(
                actor.active["prefill"].authoritative.0, position,
                "valid snapshot still applies: replay={replay} exhausted={exhausted}"
            );
        }
    }
}

#[tokio::test(start_paused = true)]
async fn adaptive_cached_arrival_preserves_latest_duty_opening() {
    let (engine, mut h) = fixture(3, 4, adaptive_config(50));
    let seed = engine
        .submit(job("cache-seed", Some("cached"), None, 3, 1))
        .unwrap();
    h.step().await;
    h.step().await;
    drain(seed).await;

    let mut p = job("p", Some("p"), None, 20000, 1);
    p.prompt.fill(7);
    let p = engine.submit(p).unwrap();
    let mut q = job("q", Some("q"), None, 20000, 1);
    q.prompt.fill(8);
    let q = engine.submit(q).unwrap();
    h.step().await;
    h.step().await;
    let held = h.next().await;
    assert_eq!(held.command.request_id(), "p");
    assert_eq!(advance_budget(&held.command), 4096);

    let cached = engine
        .submit(job("cached-arrival", Some("cached"), None, 3, 1))
        .unwrap();
    tokio::time::advance(Duration::from_millis(100)).await;
    settle_duty_actor().await;
    assert_duty_idle(&mut h); // arrival never preempts the launched bulk work
    h.respond(held);
    let completed = Instant::now();
    let begin = h.next().await;
    assert!(matches!(&begin.command, CursorCommand::Begin(r)
        if r.request_id == "cached-arrival" && r.keep == 2 && r.fork_from.is_none()));
    h.respond(begin);
    settle_duty_actor().await;

    // Q precedes the new cached group in normal order. The latest duty
    // opening must still exclude Q once the accepted probe becomes runnable.
    let probe = h.rx.try_recv().expect("accepted cached probe is runnable");
    assert_eq!(
        probe.command.request_id(),
        "cached-arrival",
        "the retained duty opening must defer the earlier long-prefill turn"
    );
    assert_eq!(advance_budget(&probe.command), 1);
    assert_eq!(Instant::now(), completed);
    h.respond(probe);
    settle_duty_actor().await;

    // Completing C removes all scalar demand. Q can now bypass the same
    // still-closed opening, without any clock advancement or accumulated debt.
    let cold =
        h.rx.try_recv()
            .expect("cold-only work bypasses the opening");
    assert_eq!(cold.command.request_id(), "q");
    assert_eq!(advance_budget(&cold.command), 4096);
    assert_eq!(Instant::now(), completed);
    h.respond(cold);
    finish_duty_fixture(engine, vec![p, q, cached], &mut h).await;
}
