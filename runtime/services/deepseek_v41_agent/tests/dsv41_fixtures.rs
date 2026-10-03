//! Byte-exact checks of `src/dsv41.rs` against the official DeepSeek-V4.1
//! `encoding/encoding.py`.
//!
//! `tests/fixtures/dsv41/cases.json` was produced by `generate.py` with the
//! pinned `encoding.py` (SHA-256 `502bdaec...`): every case's `expected` is
//! the official `encode_messages` output (or the exception it raises) and
//! every completion's `expected` is the official
//! `parse_message_from_completion_text` result. More fixture files (for
//! example real Claude Code / Codex prompts captured with
//! `MIRAGE_DUMP_PROMPTS` and rendered the same way) are checked with
//! `MIRAGE_TEST_DSV41_FIXTURES=file1.json,file2.json cargo test --test
//! dsv41_fixtures -- --ignored`.

mod common;

use std::sync::Arc;

use common::{FIXTURE, check_cases, check_completions, load};
use mirage_model_server::testing::byte_level_tokenizer;

#[test]
fn official_encoding_fixtures_render_byte_exact() {
    let data = load(FIXTURE);
    let (passed, failures) = check_cases(&data);
    assert!(failures.is_empty(), "{} of {} cases differ:\n{}", failures.len(), passed + failures.len(), failures.join("\n"));
    assert!(passed >= 30, "fixture set shrank: {passed}");
}

#[test]
#[ignore]
fn extra_fixture_files_render_byte_exact() {
    let Ok(files) = std::env::var("MIRAGE_TEST_DSV41_FIXTURES") else { return };
    let mut total = 0;
    for file in files.split(',').filter(|f| !f.is_empty()) {
        let data = load(file);
        let (passed, failures) = check_cases(&data);
        assert!(failures.is_empty(), "{file}: {} differ:\n{}", failures.len(), failures.join("\n"));
        eprintln!("{file}: {passed} cases byte-exact");
        total += passed;
    }
    assert!(total > 0);
}

#[tokio::test]
async fn official_parser_fixtures_match_the_stream_processor() {
    let data = load(FIXTURE);
    let checked = check_completions(&data, Arc::new(byte_level_tokenizer())).await;
    assert!(checked >= 7);
}
