//! KV0 K1b: which idle bank a request runs on.
use super::*;

fn bank(index: usize, len: usize, reuse: usize, own: bool) -> BankView {
    BankView {
        index,
        len,
        reuse,
        own,
        parent: false,
        last_used: index as u64,
        stale: false,
    }
}

#[test]
fn bank_choice_ranking() {
    let k = 1024;
    // A continuation reuses its own bank, not the empty one.
    assert_eq!(choose_bank(&[bank(0, 800 * k, 800 * k, true), bank(1, 0, 0, false)]), Some(0));
    // A same-session side request sharing only the system block with its
    // conversation's 800K bank takes the empty bank.
    assert_eq!(choose_bank(&[bank(0, 800 * k, 10 * k, true), bank(1, 0, 0, false)]), Some(1));
    // All banks hold history: the side request costs the cheapest one, not
    // the long conversation (the old ranking took the owner's bank first).
    let full = [bank(0, 800 * k, 10 * k, true), bank(1, 300 * k, 0, false), bank(2, 100 * k, 0, false)];
    assert_eq!(choose_bank(&full), Some(2));
    // A deep divergence inside the own conversation (a re-rendered turn)
    // reuses in place while the reuse is >= 1/4 of the discarded tail.
    assert_eq!(choose_bank(&[bank(0, 800 * k, 400 * k, true), bank(1, 0, 0, false)]), Some(0));
    assert_eq!(choose_bank(&[bank(0, 800 * k, 160 * k, true), bank(1, 0, 0, false)]), Some(0));
    assert_eq!(choose_bank(&[bank(0, 800 * k, 159 * k, true), bank(1, 0, 0, false)]), Some(1));
    // Another owner's bank is reused in place only when the reuse is at least
    // the history it discards ...
    assert_eq!(choose_bank(&[bank(0, 15_200, 15_000, false), bank(1, 0, 0, false)]), Some(0));
    assert_eq!(choose_bank(&[bank(0, 30_000, 15_000, false), bank(1, 0, 0, false)]), Some(0));
    // ... and never trades a longer history for its prefix.
    assert_eq!(choose_bank(&[bank(0, 60_000, 15_000, false), bank(1, 0, 0, false)]), Some(1));
    // Among reusable banks the owner's own comes first, then the longest
    // reuse, then the most recent.
    assert_eq!(choose_bank(&[bank(0, 900, 900, false), bank(1, 600, 600, true)]), Some(1));
    assert_eq!(choose_bank(&[bank(0, 600, 500, true), bank(1, 600, 600, true)]), Some(1));
    assert_eq!(choose_bank(&[bank(0, 600, 600, true), bank(1, 600, 600, true)]), Some(1));
    // No reuse: empty, then the cheapest class (powers of two), then the
    // least recently used within it.
    assert_eq!(choose_bank(&[bank(0, 100, 0, false), bank(1, 0, 0, false)]), Some(1));
    assert_eq!(choose_bank(&[bank(0, 40_000, 0, false), bank(1, 20_000, 0, false)]), Some(1));
    assert_eq!(choose_bank(&[bank(0, 40_000, 0, false), bank(1, 60_000, 0, false)]), Some(0), "one class: LRU");
    // A stale history (idle >= STALE_AFTER) goes before any live one.
    let stale = BankView { stale: true, ..bank(0, 800 * k, 0, false) };
    assert_eq!(choose_bank(&[stale, bank(1, 15_000, 0, false)]), Some(0));
    assert_eq!(choose_bank(&[stale, bank(1, 0, 0, false)]), Some(1), "empty first");
    // A subagent never runs in its waiting parent's bank while another exists,
    // even one with more history or a matching prefix (the parent's prefix is
    // forked instead); alone, the parent's bank is used.
    let parent = BankView { parent: true, ..bank(0, 2_000, 2_000, false) };
    assert_eq!(choose_bank(&[parent, bank(1, 300 * k, 0, false)]), Some(1));
    assert_eq!(choose_bank(&[parent]), Some(0));
    assert_eq!(choose_bank(&[]), None);
}

/// A prompt of `len` distinct tokens starting at `first`.
fn tokens(first: u32, len: usize) -> Vec<u32> {
    (first..first + len as u32).collect()
}

fn prompt_job(id: &str, group: &str, prompt: Vec<u32>, output: u32) -> Job {
    Job {
        prompt,
        ..job(id, Some(group), None, 1, output)
    }
}

/// Run one request to completion; returns its Begin and final event.
async fn run(engine: &Arc<Engine>, h: &mut Harness, job: Job) -> (BackendRequest, JobEvent) {
    let (request, mut events) = run_events(engine, h, job).await;
    (request, events.pop().unwrap())
}

/// Run one request to completion; returns its Begin and all its events.
async fn run_events(engine: &Arc<Engine>, h: &mut Harness, job: Job) -> (BackendRequest, Vec<JobEvent>) {
    let events = engine.submit(job).unwrap();
    let begin = h.next().await;
    let request = match &begin.command {
        CursorCommand::Begin(request) => request.clone(),
        other => panic!("expected a begin: {other:?}"),
    };
    h.respond(begin);
    for _ in 0..256 {
        if h.live.is_empty() {
            break;
        }
        h.step().await;
    }
    assert!(h.live.is_empty());
    (request, drain(events).await)
}

#[tokio::test]
async fn a_side_request_does_not_overwrite_the_main_conversation() {
    let (engine, mut h) = fixture(3, 4, ResidentConfig::default());
    // The main conversation of session "s": a system block, then its turns.
    let system = tokens(10, 64);
    let mut main = system.clone();
    main.extend(tokens(1000, 3000));
    let (begin, _) = run(&engine, &mut h, prompt_job("main-1", "s", main.clone(), 4)).await;
    assert_eq!((begin.slot, begin.keep), (0, 0));
    let history = h.histories[0].clone();
    assert!(history.len() >= main.len());
    // Claude Code's side request (a title, a summary) carries the same session
    // id and shares only the system block.
    let mut side = system.clone();
    side.extend(tokens(6000, 300));
    let (begin, last) = run(&engine, &mut h, prompt_job("side", "s", side, 4)).await;
    assert_ne!(begin.slot, 0, "the side request must not take the main conversation's bank");
    assert_eq!(begin.slot, 1, "it takes an idle (empty) bank");
    // The shared system block is forked from the main bank, not overwritten.
    assert_eq!((begin.fork_from, begin.keep), (Some(0), system.len()));
    assert!(matches!(last, JobEvent::Finished { .. }));
    assert_eq!(h.histories[0], history, "the main history is intact");
    // The next main turn reuses its whole history.
    let mut next = history.clone();
    next.extend(tokens(8000, 20));
    let (begin, last) = run(&engine, &mut h, prompt_job("main-2", "s", next.clone(), 4)).await;
    assert_eq!((begin.slot, begin.keep, begin.fork_from), (0, history.len(), None));
    assert!(begin.keep * 100 >= next.len() * 99, "{} of {}", begin.keep, next.len());
    assert!(matches!(last, JobEvent::Finished { reused, .. } if reused == history.len()));
    // With every bank holding history, a second side request costs the
    // cheapest one (the first side request's), never the main conversation.
    let other = tokens(9000, 1000);
    let (begin, _) = run(&engine, &mut h, prompt_job("other", "t", other, 4)).await;
    assert_eq!(begin.slot, 2, "a new session takes the last empty bank");
    let mut side = system.clone();
    side.extend(tokens(7000, 200));
    let (begin, _) = run(&engine, &mut h, prompt_job("side-2", "s", side, 4)).await;
    assert_eq!(begin.slot, 1, "the short side bank is the cheapest to lose");
    // The main conversation still continues in place.
    let history = h.histories[0].clone();
    let mut next = history.clone();
    next.extend(tokens(8100, 10));
    let (begin, _) = run(&engine, &mut h, prompt_job("main-3", "s", next, 4)).await;
    assert_eq!((begin.slot, begin.keep), (0, history.len()));
    assert!(engine.backend_healthy());
}

#[tokio::test]
async fn scheduled_reports_the_history_the_request_discards() {
    let (engine, mut h) = fixture(1, 4, ResidentConfig::default());
    let (_, events) = run_events(&engine, &mut h, prompt_job("first", "a", tokens(10, 100), 1)).await;
    assert!(matches!(events[0], JobEvent::Scheduled { evicted: Some(0), .. }), "{events:?}");
    let len = h.histories[0].len();
    // Another session sharing 40 tokens of a 100-token-plus history: the only
    // bank is overwritten beyond the kept prefix.
    let mut second = tokens(10, 40);
    second.extend(tokens(5000, 10));
    let (_, events) = run_events(&engine, &mut h, prompt_job("second", "b", second, 1)).await;
    let scheduled = events[0].clone();
    assert!(
        matches!(scheduled, JobEvent::Scheduled { kept: 40, evicted: Some(e), .. } if e == len - 40),
        "{scheduled:?}"
    );
}

fn agent_job(id: &str, group: &str, agent: &str, prompt: Vec<u32>, output: u32) -> Job {
    Job {
        prompt,
        ..job(id, Some(group), Some(agent), 1, output)
    }
}

/// Answer operations (any request) until `done` holds; returns the Begins seen.
async fn drive_until(
    h: &mut Harness,
    mut done: impl FnMut(&Harness) -> bool,
) -> Vec<BackendRequest> {
    let mut begins = vec![];
    for _ in 0..4096 {
        if done(h) {
            return begins;
        }
        let op = h.next().await;
        if let CursorCommand::Begin(r) = &op.command {
            begins.push(r.clone());
        }
        h.respond(op);
    }
    panic!("condition not reached");
}

/// Start an agent turn of session "s" and drive it until it is decoding (its
/// bank holds the whole prompt plus a token); returns its bank.
async fn busy_agent_turn(
    engine: &Arc<Engine>,
    h: &mut Harness,
    turn: &[u32],
    output: u32,
) -> (JobEvents, usize) {
    let events = engine
        .submit(agent_job("turn", "s", "a", turn.to_vec(), output))
        .unwrap();
    let begin = h.next().await;
    let slot = match &begin.command {
        CursorCommand::Begin(r) => r.slot,
        other => panic!("expected a begin: {other:?}"),
    };
    h.respond(begin);
    let len = turn.len();
    drive_until(h, |h| h.histories[slot].len() > len).await;
    (events, slot)
}

#[tokio::test]
async fn a_side_question_forks_its_busy_agent_turn() {
    // KV6: an agent's side question (same session and agent) used to wait for
    // the agent's decoding turn; it now forks that turn's prepared history
    // into an idle bank and runs beside it.
    let (engine, mut h) = fixture(3, 4, ResidentConfig::default());
    let (_, _) = run(&engine, &mut h, prompt_job("main", "s", tokens(10, 2000), 2)).await;
    let mut turn = tokens(10, 64);
    turn.extend(tokens(20000, 3000));
    let (turn_events, turn_slot) = busy_agent_turn(&engine, &mut h, &turn, 24).await;
    assert_ne!(turn_slot, 0, "the agent does not take the main conversation's bank");
    let mut side = turn.clone();
    side.extend(tokens(40000, 40));
    let side_events = engine
        .submit(agent_job("side", "s", "a", side.clone(), 60))
        .unwrap();
    let begins = drive_until(&mut h, |h| h.live.contains_key("side")).await;
    let begin = begins
        .iter()
        .find(|r| r.request_id == "side")
        .expect("the side question is admitted at once");
    assert_ne!(begin.slot, 0, "the main conversation's bank is not overwritten");
    assert_ne!(begin.slot, turn_slot);
    assert_eq!((begin.fork_from, begin.keep), (Some(turn_slot), turn.len()));
    assert!(h.live.contains_key("turn"), "both run at the same time");
    // The turn finishes first: the source commits while the fork still holds
    // its lease (the source version moves by one), then the side question ends.
    drive_until(&mut h, |h| h.live.is_empty()).await;
    for events in [turn_events, side_events] {
        assert!(matches!(drain(events).await.last(), Some(JobEvent::Finished { .. })));
    }
    // The agent's next turn continues on its own bank, whole.
    let history = h.histories[turn_slot].clone();
    let mut next = history.clone();
    next.extend(tokens(50000, 10));
    let (begin, _) = run(&engine, &mut h, agent_job("turn-2", "s", "a", next, 2)).await;
    assert_eq!((begin.slot, begin.keep, begin.fork_from), (turn_slot, history.len(), None));
    assert!(engine.backend_healthy());
}

#[tokio::test]
async fn an_unrelated_request_of_a_busy_owner_still_waits() {
    let (engine, mut h) = fixture(3, 4, ResidentConfig::default());
    let turn = tokens(20000, 3000);
    let (turn_events, _) = busy_agent_turn(&engine, &mut h, &turn, 8).await;
    // Same owner, nothing shared with the live turn (the fixture's
    // min_fork_gain is 1): no fork pays, so the one-writer-per-owner rule
    // holds and it waits for the turn.
    let other = tokens(70000, 500);
    let other_events = engine
        .submit(agent_job("other", "s", "a", other, 2))
        .unwrap();
    let begins = drive_until(&mut h, |h| !h.live.contains_key("turn")).await;
    assert!(
        begins.iter().all(|r| r.request_id != "other"),
        "admitted beside its busy owner"
    );
    drive_until(&mut h, |h| h.live.contains_key("other")).await;
    drive_until(&mut h, |h| h.live.is_empty()).await;
    assert!(matches!(drain(turn_events).await.last(), Some(JobEvent::Finished { .. })));
    assert!(matches!(drain(other_events).await.last(), Some(JobEvent::Finished { .. })));
}

#[tokio::test]
async fn a_backend_refusing_live_forks_makes_the_side_question_wait() {
    // A serve without KV6 refuses the live fork: the side question is not
    // failed; it waits for its owner's turn as before, and the frontend stops
    // asking for live forks.
    let (engine, mut h) = fixture(3, 4, ResidentConfig::default());
    h.refuse_live_forks = true;
    let turn = tokens(20000, 3000);
    let (turn_events, turn_slot) = busy_agent_turn(&engine, &mut h, &turn, 8).await;
    let mut side = turn.clone();
    side.extend(tokens(40000, 40));
    let side_events = engine
        .submit(agent_job("side", "s", "a", side.clone(), 2))
        .unwrap();
    let begins = drive_until(&mut h, |h| !h.live.contains_key("turn")).await;
    let attempts: Vec<_> = begins.iter().filter(|r| r.request_id == "side").collect();
    assert_eq!(attempts.len(), 1, "one live-fork attempt, refused");
    assert_eq!(attempts[0].fork_from, Some(turn_slot));
    let begins = {
        let mut seen = drive_until(&mut h, |h| h.live.contains_key("side")).await;
        seen.extend(drive_until(&mut h, |h| h.live.is_empty()).await);
        seen
    };
    let retry = begins
        .iter()
        .find(|r| r.request_id == "side")
        .expect("admitted after the turn");
    assert_eq!(
        (retry.slot, retry.fork_from),
        (turn_slot, None),
        "it continues the turn's own bank"
    );
    assert!(matches!(drain(turn_events).await.last(), Some(JobEvent::Finished { .. })));
    assert!(matches!(drain(side_events).await.last(), Some(JobEvent::Finished { .. })));
    assert!(engine.backend_healthy());
}

#[tokio::test]
async fn a_busy_owner_is_admitted_only_with_its_live_fork() {
    // An idle, unleased bank of the group (the main conversation, not reusable
    // in place: its tail is longer than the prefix) offers the same reuse as the
    // agent's live turn. The busy agent's side question must take the live fork
    // that admitted it, never the idle fork as a second writer of its owner.
    let (engine, mut h) = fixture(3, 4, ResidentConfig::default());
    let shared = tokens(20000, 3000);
    let mut main = shared.clone();
    main.extend(tokens(60000, 4000));
    let (begin, _) = run(&engine, &mut h, prompt_job("main", "s", main, 2)).await;
    let main_slot = begin.slot;
    // The agent's first turn forks the shared prefix from the main bank and ends
    // (its lease on the main bank ends with it); the next turn continues in place.
    let (first, _) = run(&engine, &mut h, agent_job("turn-1", "s", "a", shared.clone(), 2)).await;
    let mut next = h.histories[first.slot].clone();
    next.extend(tokens(30000, 100));
    let (turn_events, turn_slot) = busy_agent_turn(&engine, &mut h, &next, 8).await;
    assert_eq!(turn_slot, first.slot, "the turn continues its own bank");
    assert_ne!(turn_slot, main_slot);
    let mut side = shared.clone();
    side.extend(tokens(40000, 40));
    let side_events = engine
        .submit(agent_job("side", "s", "a", side, 2))
        .unwrap();
    let begins = drive_until(&mut h, |h| h.live.contains_key("side")).await;
    let begin = begins
        .iter()
        .find(|r| r.request_id == "side")
        .expect("admitted beside its owner");
    assert_eq!((begin.fork_from, begin.keep), (Some(turn_slot), shared.len()));
    assert!(h.live.contains_key("turn"));
    drive_until(&mut h, |h| h.live.is_empty()).await;
    assert!(matches!(drain(turn_events).await.last(), Some(JobEvent::Finished { .. })));
    assert!(matches!(drain(side_events).await.last(), Some(JobEvent::Finished { .. })));
}
