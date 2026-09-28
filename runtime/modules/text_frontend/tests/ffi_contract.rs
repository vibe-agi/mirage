use mirage_text_frontend::{
    mirage_text_create, mirage_text_decode, mirage_text_destroy, mirage_text_encode,
    mirage_text_is_eos, Status, TextFrontend,
};
use sha2::{Digest, Sha256};
use std::ptr;

// Literal tiny BPE: the only merge is a+b -> ab. No implementation-generated
// expected IDs. The real upstream native library must perform this merge.
const TOKENIZER: &[u8] = r#"{
  "version":"1.0","truncation":null,"padding":null,
  "added_tokens":[{"id":4,"content":"<eos>","single_word":false,
    "lstrip":false,"rstrip":false,"normalized":false,"special":true}],
  "normalizer":null,
  "pre_tokenizer":{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false},
  "post_processor":null,
  "decoder":{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false},
  "model":{"type":"BPE","dropout":null,"unk_token":null,
    "continuing_subword_prefix":null,"end_of_word_suffix":null,
    "fuse_unk":false,"byte_fallback":false,"ignore_merges":false,
    "vocab":{"a":0,"b":1,"ab":2,"Ġ":3,"<eos>":4},"merges":[["a","b"]]}
}"#.as_bytes();

fn metadata() -> Vec<u8> {
    serde_json::to_vec(&serde_json::json!({
        "schema_version": 1, "kind": "mirage-text-assets",
        "tokenizer": {"sha256": format!("{:x}", Sha256::digest(TOKENIZER)),
            "bytes": TOKENIZER.len(), "vocab_size": 5},
        "model_vocab_size": 6, "eos_token_ids": [4],
        "special_tokens": [{"id": 4, "content": "<eos>"}],
        "source": {"model_id":"synthetic", "revision":"fixture",
            "tokenizer_config_sha256":"0".repeat(64),
            "generation_config_sha256":"1".repeat(64)}
    }))
    .unwrap()
}

struct Fixture(*mut TextFrontend);

impl Fixture {
    fn new() -> Self {
        let metadata = metadata();
        let mut frontend = ptr::null_mut();
        unsafe {
            assert_eq!(
                mirage_text_create(
                    metadata.as_ptr(),
                    metadata.len(),
                    Sha256::digest(&metadata).as_ptr(),
                    TOKENIZER.as_ptr(),
                    TOKENIZER.len(),
                    &mut frontend
                ),
                Status::Ok
            );
        }
        Self(frontend)
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        unsafe {
            assert_eq!(mirage_text_destroy(self.0), Status::Ok);
        }
    }
}

#[test]
fn real_native_library_encodes_the_literal_bpe_merge_through_ffi() {
    let metadata = metadata();
    let sha = Sha256::digest(&metadata);
    let mut frontend = ptr::null_mut();
    let mut ids = [u32::MAX; 4];
    let mut needed = usize::MAX;
    unsafe {
        assert_eq!(
            mirage_text_create(
                metadata.as_ptr(),
                metadata.len(),
                sha.as_ptr(),
                TOKENIZER.as_ptr(),
                TOKENIZER.len(),
                &mut frontend
            ),
            Status::Ok
        );
        assert!(!frontend.is_null());
        assert_eq!(
            mirage_text_encode(
                frontend,
                b"ab".as_ptr(),
                2,
                0,
                ids.as_mut_ptr(),
                ids.len(),
                &mut needed
            ),
            Status::Ok
        );
        assert_eq!(needed, 1);
        assert_eq!(ids, [2, u32::MAX, u32::MAX, u32::MAX]);
        assert_eq!(mirage_text_destroy(frontend), Status::Ok);
    }
}

#[test]
fn decoding_uses_actual_vocabulary_not_the_padded_model_head_limit() {
    let fixture = Fixture::new();
    let mut text = [0xa5u8; 24];
    let mut needed = usize::MAX;
    unsafe {
        assert_eq!(
            mirage_text_decode(
                fixture.0,
                [2, 4].as_ptr(),
                2,
                0,
                text.as_mut_ptr(),
                text.len(),
                &mut needed
            ),
            Status::Ok
        );
        assert_eq!(&text[..needed], b"ab<eos>");
        assert!(text[needed..].iter().all(|v| *v == 0xa5));
        assert_eq!(
            mirage_text_decode(
                fixture.0,
                [2, 4].as_ptr(),
                2,
                1,
                text.as_mut_ptr(),
                text.len(),
                &mut needed
            ),
            Status::Ok
        );
        assert_eq!(&text[..needed], b"ab");
        text.fill(0xa5);
        // 5 is below model_vocab_size=6, but has no actual token. Upstream
        // decode silently filter_maps it out; our ABI must reject the ID.
        assert_eq!(
            mirage_text_decode(
                fixture.0,
                [2, 5].as_ptr(),
                2,
                1,
                text.as_mut_ptr(),
                text.len(),
                &mut needed
            ),
            Status::UnknownToken
        );
        assert_eq!(needed, 0);
        assert_eq!(text, [0xa5; 24]);
    }
}

#[test]
fn eos_is_taken_from_authenticated_metadata_and_must_be_an_actual_special_token() {
    let fixture = Fixture::new();
    let mut result = 9;
    unsafe {
        assert_eq!(mirage_text_is_eos(fixture.0, 4, &mut result), Status::Ok);
        assert_eq!(result, 1);
        assert_eq!(mirage_text_is_eos(fixture.0, 2, &mut result), Status::Ok);
        assert_eq!(result, 0);
        assert_eq!(
            mirage_text_is_eos(fixture.0, 5, &mut result),
            Status::UnknownToken
        );
        for bad_ids in [
            serde_json::json!([5]),
            serde_json::json!([2]),
            serde_json::json!([4, 4]),
            serde_json::json!([]),
        ] {
            let mut metadata: serde_json::Value = serde_json::from_slice(&metadata()).unwrap();
            metadata["eos_token_ids"] = bad_ids;
            let metadata = serde_json::to_vec(&metadata).unwrap();
            let mut rejected = ptr::null_mut();
            assert_eq!(
                mirage_text_create(
                    metadata.as_ptr(),
                    metadata.len(),
                    Sha256::digest(&metadata).as_ptr(),
                    TOKENIZER.as_ptr(),
                    TOKENIZER.len(),
                    &mut rejected
                ),
                Status::InvalidAsset
            );
            assert!(rejected.is_null());
        }
    }
}

#[test]
fn caller_buffer_capacity_is_reported_without_partial_writes() {
    let fixture = Fixture::new();
    let mut needed = usize::MAX;
    let mut ids = [123u32; 3];
    let mut text = [0xa5u8; 8];
    unsafe {
        assert_eq!(
            mirage_text_encode(
                fixture.0,
                b"ab ab".as_ptr(),
                5,
                0,
                ptr::null_mut(),
                0,
                &mut needed
            ),
            Status::BufferTooSmall
        );
        assert_eq!(needed, 3);
        assert_eq!(
            mirage_text_encode(
                fixture.0,
                b"ab ab".as_ptr(),
                5,
                0,
                ids.as_mut_ptr(),
                2,
                &mut needed
            ),
            Status::BufferTooSmall
        );
        assert_eq!(needed, 3);
        assert_eq!(ids, [123; 3]);
        assert_eq!(
            mirage_text_encode(
                fixture.0,
                b"ab ab".as_ptr(),
                5,
                0,
                ids.as_mut_ptr(),
                3,
                &mut needed
            ),
            Status::Ok
        );
        assert_eq!(ids, [2, 3, 2]);
        assert_eq!(
            mirage_text_decode(
                fixture.0,
                ids.as_ptr(),
                ids.len(),
                0,
                text.as_mut_ptr(),
                4,
                &mut needed
            ),
            Status::BufferTooSmall
        );
        assert_eq!(needed, 5);
        assert_eq!(text, [0xa5; 8]);
        assert_eq!(
            mirage_text_decode(
                fixture.0,
                ids.as_ptr(),
                ids.len(),
                0,
                text.as_mut_ptr(),
                5,
                &mut needed
            ),
            Status::Ok
        );
        assert_eq!(&text[..5], b"ab ab");
        assert_eq!(&text[5..], &[0xa5; 3]);
    }
}

#[test]
fn empty_text_invalid_utf8_and_invalid_ffi_arguments_fail_closed() {
    let fixture = Fixture::new();
    let mut needed = usize::MAX;
    let mut ids = [123u32; 4];
    unsafe {
        assert_eq!(
            mirage_text_encode(
                fixture.0,
                ptr::null(),
                0,
                0,
                ptr::null_mut(),
                0,
                &mut needed
            ),
            Status::Ok
        );
        assert_eq!(needed, 0);
        for text in [&b"\xff"[..], &b"\xc0\xaf"[..], &b"\xed\xa0\x80"[..]] {
            assert_eq!(
                mirage_text_encode(
                    fixture.0,
                    text.as_ptr(),
                    text.len(),
                    0,
                    ids.as_mut_ptr(),
                    ids.len(),
                    &mut needed
                ),
                Status::InvalidUtf8
            );
            assert_eq!(needed, 0);
            assert_eq!(ids, [123; 4]);
        }
        assert_eq!(
            mirage_text_encode(
                fixture.0,
                ptr::null(),
                1,
                0,
                ids.as_mut_ptr(),
                ids.len(),
                &mut needed
            ),
            Status::InvalidArgument
        );
        assert_eq!(
            mirage_text_encode(
                fixture.0,
                b"ab".as_ptr(),
                2,
                2,
                ids.as_mut_ptr(),
                ids.len(),
                &mut needed
            ),
            Status::InvalidArgument
        );
        assert_eq!(
            mirage_text_encode(
                ptr::null(),
                ptr::null(),
                0,
                0,
                ids.as_mut_ptr(),
                ids.len(),
                &mut needed
            ),
            Status::InvalidArgument
        );
        assert_eq!(
            mirage_text_encode(
                fixture.0,
                b"ab".as_ptr(),
                2,
                0,
                ptr::null_mut(),
                1,
                &mut needed
            ),
            Status::InvalidArgument
        );
        assert_eq!(
            mirage_text_encode(
                fixture.0,
                b"ab".as_ptr(),
                2,
                0,
                ids.as_mut_ptr(),
                ids.len(),
                ptr::null_mut()
            ),
            Status::InvalidArgument
        );
        assert_eq!(
            mirage_text_decode(
                fixture.0,
                ptr::null(),
                1,
                0,
                ptr::null_mut(),
                0,
                &mut needed
            ),
            Status::InvalidArgument
        );
        assert_eq!(
            mirage_text_decode(
                fixture.0,
                [2].as_ptr(),
                1,
                2,
                ptr::null_mut(),
                0,
                &mut needed
            ),
            Status::InvalidArgument
        );
        assert_eq!(mirage_text_destroy(ptr::null_mut()), Status::Ok);
    }
}

#[test]
fn asset_hashes_and_semantic_metadata_are_both_verified() {
    let original = metadata();
    let mut result = ptr::null_mut();
    unsafe {
        assert_eq!(
            mirage_text_create(
                original.as_ptr(),
                original.len(),
                [0u8; 32].as_ptr(),
                TOKENIZER.as_ptr(),
                TOKENIZER.len(),
                &mut result
            ),
            Status::InvalidAsset
        );
        let mut corrupt = TOKENIZER.to_vec();
        corrupt[0] ^= 1;
        assert_eq!(
            mirage_text_create(
                original.as_ptr(),
                original.len(),
                Sha256::digest(&original).as_ptr(),
                corrupt.as_ptr(),
                corrupt.len(),
                &mut result
            ),
            Status::InvalidAsset
        );
        for (key, value) in [
            ("schema_version", serde_json::json!(2)),
            ("kind", serde_json::json!("other")),
            ("model_vocab_size", serde_json::json!(4)),
            ("special_tokens", serde_json::json!([])),
            (
                "special_tokens",
                serde_json::json!([{"id":4,"content":"wrong"}]),
            ),
            ("unexpected", serde_json::json!(true)),
        ] {
            let mut metadata: serde_json::Value = serde_json::from_slice(&original).unwrap();
            metadata[key] = value;
            let metadata = serde_json::to_vec(&metadata).unwrap();
            assert_eq!(
                mirage_text_create(
                    metadata.as_ptr(),
                    metadata.len(),
                    Sha256::digest(&metadata).as_ptr(),
                    TOKENIZER.as_ptr(),
                    TOKENIZER.len(),
                    &mut result
                ),
                Status::InvalidAsset,
                "{key}"
            );
            assert!(result.is_null());
        }
    }
}

#[test]
fn create_does_not_overwrite_an_existing_live_handle() {
    let fixture = Fixture::new();
    let metadata = metadata();
    let mut occupied = fixture.0;
    let status = unsafe {
        mirage_text_create(
            metadata.as_ptr(),
            metadata.len(),
            Sha256::digest(&metadata).as_ptr(),
            TOKENIZER.as_ptr(),
            TOKENIZER.len(),
            &mut occupied,
        )
    };
    if status == Status::Ok {
        // Preserve cleanup while the original unguarded implementation is RED.
        unsafe {
            mirage_text_destroy(occupied);
        }
    }
    assert_eq!(status, Status::InvalidArgument);
    assert_eq!(occupied, fixture.0);
}
