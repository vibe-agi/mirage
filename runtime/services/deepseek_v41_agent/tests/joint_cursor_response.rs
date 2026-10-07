//! Malformed schema4 responses through the owning stdio exchange_joint reader.
use mirage_model_server::{
    cursor_backend::{CursorBackend, CursorStdioBackend, CursorTransportConfig},
    cursor_protocol::{CursorBoundary, CursorCommand, CursorObservation},
    engine::{BackendRequest, DIGEST_SEED, SessionBackend},
    joint_cursor_protocol::{JointCursorCommand, JointCursorRef},
};
use std::{path::Path, time::Duration};

async fn prepared(mode: &str) -> (CursorStdioBackend, JointCursorCommand) {
    let fixture =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/joint_cursor_child.py");
    let backend = CursorStdioBackend::spawn(
        Path::new("python3"),
        &["-u".into(), fixture.display().to_string(), mode.into()],
        CursorTransportConfig {
            ready_timeout: Duration::from_secs(3),
            operation_timeout: Duration::from_millis(500),
            shutdown_timeout: Duration::from_secs(1),
        },
    )
    .await
    .unwrap();
    let mut rows = Vec::new();
    for (slot, id) in ["a", "b", "c"].into_iter().enumerate() {
        assert!(matches!(
            backend
                .exchange(CursorCommand::Begin(BackendRequest {
                    request_id: id.into(),
                    slot,
                    keep: 0,
                    keep_digest: DIGEST_SEED,
                    append: vec![1],
                    eos_ids: vec![2],
                    max_new_tokens: 4,
                    sampling: None,
                    rollback_points: vec![],
                    fork_from: None,
                }))
                .await
                .unwrap()
                .boundary,
            CursorBoundary::Accepted
        ));
        let batch = backend
            .exchange(CursorCommand::Prepare {
                request_id: id.into(),
                max_input_tokens: 4,
            })
            .await
            .unwrap();
        let CursorBoundary::Yield {
            joint_authority: Some(expected),
            ..
        } = batch.boundary
        else {
            panic!("fixture preparation must supply a live authority");
        };
        rows.push(JointCursorRef {
            request_id: id.into(),
            expected,
        });
    }
    (backend, JointCursorCommand { rows })
}

async fn rejected(mode: &str, expected_error: &str) {
    // This bound covers handshake, setup, the physical exchange and child reap.
    tokio::time::timeout(Duration::from_secs(6), async {
        let (backend, command) = prepared(mode).await;
        let subscribed_before = backend.failure_signal();
        let result = backend.exchange_joint(command.clone()).await;
        // There is no delivery API for partial rows: the only whole-batch reply
        // must fail even though the fixture already wrote a valid first row.
        let error = result.expect_err(&format!("{mode}: zero successful batch delivery"));
        assert!(error.contains(expected_error), "{mode}: {error}");
        assert!(!backend.is_healthy(), "{mode}");
        assert_eq!(backend.failure().as_deref(), Some(error.as_str()), "{mode}");
        assert!(*subscribed_before.borrow(), "{mode}: existing subscriber");
        assert!(
            *backend.failure_signal().borrow(),
            "{mode}: late subscriber"
        );
        assert_eq!(
            backend.exchange_joint(command).await.unwrap_err(),
            error,
            "{mode}: joint retry must retain the original failure"
        );
        assert_eq!(
            backend
                .exchange(CursorCommand::Advance {
                    request_id: "a".into(),
                    max_input_tokens: 4,
                })
                .await
                .unwrap_err(),
            error,
            "{mode}: scalar retry must retain the original failure"
        );
        backend.shutdown().await.unwrap();
        backend.shutdown().await.unwrap();
    })
    .await
    .expect("schema4 malformed-response test must remain bounded");
}

#[tokio::test]
async fn valid_joint_response_control_delivers_only_complete_ordered_batches() {
    tokio::time::timeout(Duration::from_secs(6), async {
        let (backend, mut command) = prepared("normal").await;
        for position in [1, 2] {
            let batch = backend.exchange_joint(command.clone()).await.unwrap();
            assert_eq!(batch.rows.len(), 3);
            for (slot, (row, reference)) in batch.rows.iter().zip(&mut command.rows).enumerate() {
                assert_eq!(row.request_id, reference.request_id);
                assert_eq!(row.slot, slot);
                assert!(
                    row.observations
                        .contains(&CursorObservation::Token(7 + slot as u32))
                );
                let CursorBoundary::Yield {
                    joint_authority: Some(next),
                    ..
                } = row.boundary
                else {
                    panic!("control must retain every row");
                };
                assert_eq!(next.position, position);
                assert_eq!(next.revision, reference.expected.revision + 1);
                reference.expected = next;
            }
            assert!(backend.is_healthy());
            assert!(!*backend.failure_signal().borrow());
        }
        backend.shutdown().await.unwrap();
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn joint_response_duplicate_and_reordered_rows_fail_after_valid_first_row() {
    for mode in ["duplicate_row", "reordered_row"] {
        rejected(mode, "cursor response identity differs").await;
    }
}

#[tokio::test]
async fn joint_response_missing_final_boundary_fails_on_eof_and_timeout() {
    rejected("missing_boundary_eof", "EOF during joint row").await;
    rejected("missing_boundary_timeout", "cursor operation timeout").await;
}

#[tokio::test]
async fn joint_response_missing_completion_fails_on_eof_and_timeout() {
    rejected("missing_complete_eof", "missing joint_complete").await;
    rejected("missing_complete_timeout", "cursor operation timeout").await;
}

#[tokio::test]
async fn joint_response_malformed_completion_withholds_all_valid_rows() {
    for mode in [
        "complete_reordered",
        "complete_duplicate",
        "complete_missing_member",
        "complete_sequence",
    ] {
        rejected(mode, "joint completion membership/order differs").await;
    }
    rejected("complete_unknown_field", "unknown field").await;
    rejected("complete_malformed_json", "invalid cursor JSON").await;
}

#[tokio::test]
async fn joint_response_excess_frame_event_and_payload_input_fails_closed() {
    rejected("oversized_frame", "cursor event exceeds wire bound").await;
    // Aggregate attacks are rejected by the stricter per-row progress guard;
    // do not bypass that guard to manufacture an unreachable aggregate branch.
    for mode in ["excess_events", "excess_payload"] {
        rejected(mode, "cursor progress order differs").await;
    }
}
