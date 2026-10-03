//! Synthetic tokenizer for tests and the tokenizer-less mock backend.
//!
//! Byte-level BPE without merges: every UTF-8 byte is one token (id 16 +
//! byte), plus the DeepSeek-V4/V4.1 added tokens at the checkpoints' ids for
//! BOS (0) and EOS (1) and small ids for the rest. It exercises the same added
//! token splitting, byte-level decoding and incomplete-UTF-8 buffering as the
//! real 129,280-entry tokenizers.

use tokenizers::Tokenizer;

use crate::dsv41;

pub const BYTE_BASE: u32 = 16;

/// Added tokens as (id, content, special).
pub const ADDED: &[(u32, &str, bool)] = &[
    (0, dsv41::BOS, true),
    (1, dsv41::EOS, true),
    (2, dsv41::USER, false),
    (3, dsv41::ASSISTANT, false),
    (4, dsv41::THINK_START, false),
    (5, dsv41::THINK_END, false),
    (6, dsv41::DSML, false),
    (7, dsv41::LATEST_REMINDER, false),
    (8, dsv41::SYSTEM, false),
];

/// GPT-2 `bytes_to_unicode`.
fn byte_char(byte: u8) -> char {
    let printable = |b: u8| (b'!'..=b'~').contains(&b) || (0xA1..=0xAC).contains(&b) || b >= 0xAE;
    if printable(byte) {
        return char::from(byte);
    }
    let offset = (0u8..=255)
        .filter(|&b| !printable(b))
        .position(|b| b == byte)
        .expect("non-printable byte");
    char::from_u32(256 + offset as u32).expect("byte-level char")
}

pub fn byte_level_tokenizer() -> Tokenizer {
    // Added tokens must also be model-vocabulary entries to keep their ids
    // (as in the checkpoint, where BOS/EOS are ids 0/1).
    let vocab: serde_json::Map<String, serde_json::Value> = ADDED
        .iter()
        .map(|(id, content, _)| (content.to_string(), serde_json::json!(id)))
        .chain((0u8..=255).map(|byte| {
            (
                byte_char(byte).to_string(),
                serde_json::json!(BYTE_BASE + u32::from(byte)),
            )
        }))
        .collect();
    let added: Vec<serde_json::Value> = ADDED
        .iter()
        .map(|(id, content, special)| {
            serde_json::json!({
                "id": id, "content": content, "single_word": false, "lstrip": false,
                "rstrip": false, "normalized": false, "special": special
            })
        })
        .collect();
    let json = serde_json::json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": added,
        "normalizer": null,
        "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false},
        "post_processor": null,
        "decoder": {"type": "ByteLevel", "add_prefix_space": true, "trim_offsets": true, "use_regex": true},
        "model": {
            "type": "BPE", "dropout": null, "unk_token": null, "continuing_subword_prefix": null,
            "end_of_word_suffix": null, "fuse_unk": false, "byte_fallback": false,
            "ignore_merges": false, "vocab": vocab, "merges": []
        }
    });
    Tokenizer::from_bytes(serde_json::to_vec(&json).expect("tokenizer json"))
        .expect("synthetic tokenizer")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn added_tokens_split_and_bytes_round_trip() {
        let tokenizer = byte_level_tokenizer();
        let text = format!("{}hé{}x", dsv41::BOS, dsv41::THINK_END);
        let ids = tokenizer.encode(text.as_str(), false).unwrap().get_ids().to_vec();
        assert_eq!(ids[0], 0);
        assert_eq!(ids[1], BYTE_BASE + u32::from(b'h'));
        assert_eq!(ids.len(), 1 + 1 + 2 + 1 + 1);
        assert_eq!(ids[4], 5);
        assert_eq!(tokenizer.decode(&ids, false).unwrap(), text);
        assert_eq!(tokenizer.token_to_id(dsv41::EOS), Some(1));
        assert_eq!(tokenizer.token_to_id(dsv41::SYSTEM), Some(8));
    }
}
