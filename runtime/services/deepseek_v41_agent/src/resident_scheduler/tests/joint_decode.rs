use super::*;
use crate::joint_cursor_protocol::*;
fn actor_fixture(count: usize, config: ResidentConfig) -> (Actor, Harness) {
    let (engine, h) = fixture(count, 8, ResidentConfig::default());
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
        active_limit: count,
        rx,
        notify: Arc::new(Notify::new()),
        snapshot: Arc::new(Mutex::new(Snapshot {
            status: engine.resident_status().unwrap(),
            slots: vec![],
            stats: EngineStats::default(),
            failure: None,
        })),
        slots: (0..count).map(|_| Mirror::new(32768)).collect(),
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

async fn ready_actor(count: usize) -> (Actor, Harness, Vec<resident_mailbox::Receiver>) {
    let (mut actor, mut h) = actor_fixture(
        count,
        ResidentConfig {
            joint_rows: count,
            ..ResidentConfig::default()
        },
    );
    let mut outputs = vec![];
    for i in 0..count {
        outputs.push(
            receive(
                &mut actor,
                job(&format!("r{i}"), Some(&format!("g{i}")), None, 2, 4),
            )
            .await,
        );
        let begin = actor.admit().unwrap();
        actor
            .apply(begin.request_id(), h.batch(&begin), false, None)
            .unwrap();
        let prepare = CursorCommand::Advance {
            request_id: format!("r{i}"),
            max_input_tokens: 2,
        };
        actor
            .apply(prepare.request_id(), h.batch(&prepare), false, Some(2))
            .unwrap();
        let a = actor.active.get_mut(prepare.request_id()).unwrap();
        a.joint_authority = Some(JointCursorAuthority {
            revision: 2,
            generation: 1,
            position: a.authoritative.0,
            digest: a.authoritative.1,
        });
        a.ready_since = Some(Instant::now());
        h.live.get_mut(prepare.request_id()).unwrap().joint_enabled = true;
    }
    (actor, h, outputs)
}
#[tokio::test]
async fn ready_rows_use_one_joint_exchange() {
    for count in [2, 3, 4, 5, 7, 8] {
        let (mut actor, mut h, _outputs) = ready_actor(count).await;
        let first = actor.dispatch().unwrap();
        let (command, contexts) = actor
            .form_joint(&first)
            .expect("ready rows require one joint exchange");
        assert_eq!(command.rows.len(), count);
        assert_eq!(contexts.len(), count);
        assert_eq!(
            command
                .rows
                .iter()
                .map(|r| r.request_id.clone())
                .collect::<Vec<_>>(),
            (0..count).map(|i| format!("r{i}")).collect::<Vec<_>>()
        );
        let backend = h.backend.clone();
        let exchange = backend.exchange_joint(command.clone());
        tokio::pin!(exchange);
        let held = tokio::select! { op = h.joint_rx.recv() => op.unwrap(), result = &mut exchange => panic!("early reply {result:?}") };
        assert_eq!(held.command.rows, command.rows);
        assert!(
            h.rx.try_recv().is_err(),
            "no scalar exchange alongside joint"
        );
        let batch = joint_reply(&mut h, &command);
        held.reply.send(Ok(batch)).unwrap();
        actor
            .apply_joint(&command, exchange.await.unwrap(), &contexts, Duration::ZERO)
            .unwrap();
    }
}
#[tokio::test]
async fn bad_last_row_has_no_delivery() {
    let (mut actor, mut h, mut outputs) = ready_actor(2).await;
    for output in &mut outputs {
        while tokio::time::timeout(Duration::ZERO, output.recv())
            .await
            .is_ok()
        {}
    }
    let mut refs = vec![];
    let mut batches = vec![];
    let mut contexts = vec![];
    for i in 0..2 {
        let id = format!("r{i}");
        refs.push(JointCursorRef {
            request_id: id.clone(),
            expected: actor.active[&id].joint_authority.unwrap(),
        });
        let command = CursorCommand::Advance {
            request_id: id,
            max_input_tokens: 1,
        };
        contexts.push(actor.dispatch_context(&command));
        let mut batch = h.batch(&command);
        if let CursorBoundary::Yield {
            position,
            digest,
            joint_authority,
        } = &mut batch.boundary
        {
            let old = actor.active[command.request_id()].joint_authority.unwrap();
            *joint_authority = Some(JointCursorAuthority {
                revision: old.revision + 1,
                generation: old.generation,
                position: *position,
                digest: *digest,
            });
        }
        batches.push(batch);
    }
    if let CursorBoundary::Yield { digest, .. } = &mut batches[1].boundary {
        *digest ^= 1;
    }
    assert!(
        actor
            .apply_joint(
                &JointCursorCommand { rows: refs },
                JointCursorBatch { rows: batches },
                &contexts,
                Duration::ZERO
            )
            .is_err()
    );
    assert!(
        tokio::time::timeout(Duration::ZERO, outputs[0].recv())
            .await
            .is_err(),
        "row0 escaped before last-row validation"
    );
}

fn joint_reply(h: &mut Harness, command: &JointCursorCommand) -> JointCursorBatch {
    JointCursorBatch {
        rows: command
            .rows
            .iter()
            .map(|r| {
                let mut batch = h.batch(&CursorCommand::Advance {
                    request_id: r.request_id.clone(),
                    max_input_tokens: 1,
                });
                if let CursorBoundary::Yield {
                    position,
                    digest,
                    joint_authority,
                } = &mut batch.boundary
                {
                    *joint_authority = Some(JointCursorAuthority {
                        revision: r.expected.revision + 1,
                        generation: r.expected.generation,
                        position: *position,
                        digest: *digest,
                    });
                }
                batch
            })
            .collect(),
    }
}

#[tokio::test]
async fn singleton_and_underfilled_do_not_wait() {
    let (mut actor, _h, _outputs) = ready_actor(2).await;
    actor.config.joint_rows = 8;
    let first = actor.dispatch().unwrap();
    assert_eq!(actor.form_joint(&first).unwrap().0.rows.len(), 2);
    actor.active.get_mut("r1").unwrap().joint_authority = None;
    let first = CursorCommand::Advance {
        request_id: "r0".into(),
        max_input_tokens: 1,
    };
    assert!(actor.form_joint(&first).is_none());
    assert_eq!(actor.joint_status.singleton, 1);
}

#[tokio::test]
async fn prepared_final_prompt_joins_pending_feed() {
    let (mut actor, mut h, _outputs) = ready_actor(2).await;
    // r0 is still awaiting its first draw: no Prefilled observation yet.
    let a = actor.active.get_mut("r0").unwrap();
    a.prefilled = false;
    a.emitted = 0;
    a.prefilled_at = None;
    a.submission.job.prompt.truncate(a.prompt_len);
    a.digests.truncate(a.prompt_len + 1);
    a.authoritative = (a.prompt_len - 1, a.digests[a.prompt_len - 1]);
    a.joint_authority = Some(JointCursorAuthority {
        revision: 2,
        generation: 1,
        position: a.authoritative.0,
        digest: a.authoritative.1,
    });
    h.histories[a.slot].truncate(a.prompt_len - 1);
    h.live.get_mut("r0").unwrap().generated = 0;
    actor.config.prefill_duty_percent = 50;
    actor.next_prefill_at = Some(Instant::now() + Duration::from_secs(100));
    assert!(
        actor.active["r0"].prefill_work(),
        "final input retains prefill accounting"
    );
    assert!(
        actor.scalar_runnable(),
        "prepared final token bypasses cold prefill pacing"
    );
    let first = actor.dispatch().unwrap();
    let (command, contexts) = actor.form_joint(&first).unwrap();
    assert_eq!(command.rows.len(), 2);
    assert!(
        contexts[0].prefill,
        "final prompt input charges a prefill exchange"
    );
    let reply = joint_reply(&mut h, &command);
    assert!(
        reply.rows[0]
            .observations
            .iter()
            .any(|o| matches!(o, CursorObservation::Prefilled { .. }))
    );
    actor
        .apply_joint(&command, reply, &contexts, Duration::ZERO)
        .unwrap();
    assert_eq!(actor.active["r0"].emitted, 1);
    assert_eq!(actor.active["r1"].emitted, 2);
}

async fn clear_outputs(outputs: &mut [resident_mailbox::Receiver]) {
    for output in outputs {
        while tokio::time::timeout(Duration::ZERO, output.recv())
            .await
            .is_ok()
        {}
    }
}

#[tokio::test(start_paused = true)]
async fn cancel_during_joint_keeps_membership_then_retires() {
    let (mut actor, mut h, mut outputs) = ready_actor(2).await;
    clear_outputs(&mut outputs).await;
    let (_tx, rx) = mpsc::channel(8);
    actor.rx = rx;
    let snapshot = actor.snapshot.clone();
    let running = tokio::spawn(actor.run());
    let held = h.joint_rx.recv().await.unwrap();
    assert_eq!(held.command.rows.len(), 2);
    drop(outputs.remove(0));
    tokio::task::yield_now().await;
    assert!(h.rx.try_recv().is_err() && h.joint_rx.try_recv().is_err());
    let reply = joint_reply(&mut h, &held.command);
    held.reply.send(Ok(reply)).unwrap();
    let cancel = h.next().await;
    assert!(matches!(&cancel.command, CursorCommand::Cancel { request_id } if request_id == "r0"));
    h.respond(cancel);
    for _ in 0..2 {
        let op = h.next().await;
        h.respond(op);
    }
    let mut delivered = vec![];
    while let Some(event) = outputs[0].recv().await {
        delivered.push(event);
    }
    assert_eq!(
        delivered
            .iter()
            .filter(|e| matches!(e, JobEvent::Token(_)))
            .count(),
        3
    );
    assert!(matches!(delivered.last(), Some(JobEvent::Finished { .. })));
    h.backend.fail("test complete".into());
    running.await.unwrap();
    assert_eq!(snapshot.lock().unwrap().status.active, 0);
}

#[tokio::test(start_paused = true)]
async fn joint_timeout_closes_lane() {
    let (mut actor, mut h, mut outputs) = ready_actor(2).await;
    clear_outputs(&mut outputs).await;
    let (_tx, rx) = mpsc::channel(8);
    actor.rx = rx;
    let snapshot = actor.snapshot.clone();
    let running = tokio::spawn(actor.run());
    let _held = h.joint_rx.recv().await.unwrap();
    tokio::time::advance(Duration::from_secs(3)).await;
    running.await.unwrap();
    assert!(h.backend.failure().unwrap().contains("timeout"));
    assert!(snapshot.lock().unwrap().slots.iter().all(|s| !s.valid));
    for output in &mut outputs {
        assert!(matches!(output.recv().await, Some(JobEvent::Failed(_))));
    }
    assert!(h.rx.try_recv().is_err() && h.joint_rx.try_recv().is_err());
}

#[tokio::test]
async fn full_delivery_channel_does_not_block_peer_retirement() {
    let (mut actor, mut h, mut outputs) = ready_actor(2).await;
    clear_outputs(&mut outputs).await;
    for id in ["r0", "r1"] {
        actor
            .active
            .get_mut(id)
            .unwrap()
            .submission
            .job
            .max_new_tokens = 2;
        h.live.get_mut(id).unwrap().request.max_new_tokens = 2;
    }
    let first = actor.dispatch().unwrap();
    let (command, contexts) = actor.form_joint(&first).unwrap();
    for _ in 0..=resident_mailbox::DATA_EVENTS {
        actor.active["r0"]
            .submission
            .output
            .send(JobEvent::Token(99));
    }
    actor.expire().unwrap();
    actor
        .apply_joint(
            &command,
            joint_reply(&mut h, &command),
            &contexts,
            Duration::ZERO,
        )
        .unwrap();
    assert!(actor.active.is_empty() && actor.slots.iter().all(|s| !s.writer));
    assert!(matches!(outputs[1].recv().await, Some(JobEvent::Token(2))));
    assert!(matches!(
        outputs[1].recv().await,
        Some(JobEvent::Finished { .. })
    ));
}

#[tokio::test]
async fn adaptive_large_bulk_is_bounded_while_joint_decode_is_ready() {
    for contended in [None, Some(8192)] {
        let (mut actor, mut h, _outputs) = ready_actor(4).await;
        actor.config.prefill_scheduling = PrefillScheduling::Adaptive;
        actor.config.quantum = 32768;
        actor.config.prefill_contended_quantum = contended;
        actor.prefill_budgeter = Some(PrefillBudgeter::new(32768, contended).unwrap());
        let cancel = CursorCommand::Cancel {
            request_id: "r3".into(),
        };
        actor.apply("r3", h.batch(&cancel), true, None).unwrap();
        let _cold = receive(&mut actor, job("cold", Some("cold"), None, 20000, 1)).await;
        let begin = actor.admit().unwrap();
        actor
            .apply(begin.request_id(), h.batch(&begin), false, None)
            .unwrap();
        assert!(actor.pending.is_empty());
        let mut saw_joint = false;
        let mut saw_prefill = false;
        for _ in 0..8 {
            let command = actor.dispatch().unwrap();
            if command.request_id() == "cold" {
                assert!(matches!(
                    command,
                    CursorCommand::Prepare {
                        max_input_tokens,
                        ..
                    } if max_input_tokens == contended.unwrap_or(256)
                ));
                assert!(actor.scalar_runnable());
                saw_prefill = true;
                break;
            }
            let (joint, contexts) = actor
                .form_joint(&command)
                .expect("ready decode forms a joint turn");
            actor
                .apply_joint(
                    &joint,
                    joint_reply(&mut h, &joint),
                    &contexts,
                    Duration::ZERO,
                )
                .unwrap();
            saw_joint = true;
        }
        assert!(
            saw_joint && saw_prefill,
            "joint decode and contended prefill both progress"
        );
    }
}

#[tokio::test]
async fn replenished_group_and_prefill_make_progress() {
    let (mut actor, mut h, _outputs) = ready_actor(4).await;
    actor.config.prefill_duty_percent = 50;
    // A cold request retains the first prefill reservation while ready peers
    // repeatedly take actual group turns. It must still get its preparation.
    actor.active.get_mut("r2").unwrap().joint_authority = None;
    actor.active.get_mut("r2").unwrap().prefilled = false;
    let group = actor.active["r2"].owner.group.clone();
    actor.prefill_groups = VecDeque::from([(group, VecDeque::from(["r2".into()]))]);
    actor.next_prefill_at = None;
    let mut saw_prefill = false;
    let mut arrivals = vec![];
    for turn in 0..8 {
        // Continuous distinct children replenish an existing group while every
        // physical slot is occupied; admission must not suppress its cold turn.
        arrivals.push(
            receive(
                &mut actor,
                job(
                    &format!("arrival-{turn}"),
                    Some("g0"),
                    Some(&format!("child-{turn}")),
                    16,
                    1,
                ),
            )
            .await,
        );
        let command = actor.next_command().unwrap();
        if command.request_id() == "r2" {
            assert!(matches!(command, CursorCommand::Prepare { .. }));
            saw_prefill = true;
            break;
        }
        if let Some((joint, contexts)) = actor.form_joint(&command) {
            actor
                .apply_joint(
                    &joint,
                    joint_reply(&mut h, &joint),
                    &contexts,
                    Duration::ZERO,
                )
                .unwrap();
        }
    }
    assert!(
        saw_prefill,
        "ready groups cannot consume a reserved prefill turn forever"
    );
}

#[tokio::test]
async fn cached_fork_source_lease_survives_joint_reply() {
    let (mut actor, mut h, _outputs) = ready_actor(3).await;
    // Retire an independently terminal source, then hold its version as a
    // cached fork source through a formed two-member operation.
    let source = actor.active["r2"].slot;
    actor.release("r2");
    h.live.remove("r2");
    actor.slots[source].readers = 1;
    actor.active.get_mut("r0").unwrap().source = Some((source, actor.slots[source].version));
    let first = actor.dispatch().unwrap();
    let (command, contexts) = actor.form_joint(&first).unwrap();
    let backend = h.backend.clone();
    let exchange = backend.exchange_joint(command.clone());
    tokio::pin!(exchange);
    let held = tokio::select! { op = h.joint_rx.recv() => op.unwrap(), _ = &mut exchange => panic!("early reply") };
    assert_eq!(actor.slots[source].readers, 1);
    assert!(!actor.slots[source].idle());
    actor
        .active
        .get_mut("r0")
        .unwrap()
        .cancel("cancel during held reply");
    held.reply.send(Ok(joint_reply(&mut h, &command))).unwrap();
    actor
        .apply_joint(&command, exchange.await.unwrap(), &contexts, Duration::ZERO)
        .unwrap();
    assert_eq!(
        actor.slots[source].readers, 1,
        "yield acknowledgment retains cursor lease"
    );
    let cancel = CursorCommand::Cancel {
        request_id: "r0".into(),
    };
    actor.apply("r0", h.batch(&cancel), true, None).unwrap();
    assert_eq!(actor.slots[source].readers, 0);
}

#[tokio::test(start_paused = true)]
async fn arrival_and_request_deadline_keep_one_pinned_joint_exchange() {
    let (mut actor, mut h, mut outputs) = ready_actor(2).await;
    clear_outputs(&mut outputs).await;
    actor.config.request_timeout = Duration::from_secs(1);
    let notify = actor.notify.clone();
    let (tx, rx) = mpsc::channel(8);
    actor.rx = rx;
    let running = tokio::spawn(actor.run());
    let held = h.joint_rx.recv().await.unwrap();
    tokio::time::advance(Duration::from_secs(1)).await;
    let permit = Arc::new(
        Arc::new(tokio::sync::Semaphore::new(1))
            .acquire_owned()
            .await
            .unwrap(),
    );
    let (output, mut late) = resident_mailbox::channel(permit.clone(), notify);
    tx.send(Submission {
        job: job("arrival", Some("arrival"), None, 1, 1),
        submitted: Instant::now(),
        output,
        _permit: permit,
        _charge: PromptCharge {
            bytes: 0,
            total: Arc::new(AtomicUsize::new(0)),
        },
    })
    .await
    .unwrap();
    tokio::task::yield_now().await;
    assert!(h.rx.try_recv().is_err() && h.joint_rx.try_recv().is_err());
    held.reply
        .send(Ok(joint_reply(&mut h, &held.command)))
        .unwrap();
    let mut cancels = 0;
    for _ in 0..5 {
        let op = h.next().await;
        cancels += usize::from(matches!(op.command, CursorCommand::Cancel { .. }));
        h.respond(op);
    }
    assert_eq!(cancels, 2);
    for output in &mut outputs {
        assert!(
            matches!(output.recv().await, Some(JobEvent::Failed(reason)) if reason.contains("request deadline"))
        );
        assert!(output.recv().await.is_none());
    }
    let mut finished = false;
    while let Some(event) = late.recv().await {
        finished |= matches!(event, JobEvent::Finished { .. });
    }
    assert!(finished);
    h.backend.fail("test complete".into());
    running.await.unwrap();
}

#[tokio::test]
async fn preparation_draw_is_rejected_before_delivery() {
    let (mut actor, mut h, mut outputs) = ready_actor(2).await;
    clear_outputs(&mut outputs).await;
    let scalar = CursorCommand::Advance {
        request_id: "r0".into(),
        max_input_tokens: 1,
    };
    let preparation = CursorCommand::Prepare {
        request_id: "r0".into(),
        max_input_tokens: 1,
    };
    let context = actor.dispatch_context(&preparation);
    let before = actor.active["r0"].emitted;
    assert!(
        actor
            .apply_exchange("r0", h.batch(&scalar), context, Duration::ZERO)
            .is_err()
    );
    assert_eq!(actor.active["r0"].emitted, before);
    assert!(
        tokio::time::timeout(Duration::ZERO, outputs[0].recv())
            .await
            .is_err()
    );
}
