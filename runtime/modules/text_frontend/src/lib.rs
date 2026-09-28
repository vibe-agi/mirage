//! Native text only: authenticated Build assets in, token IDs / UTF-8 out.
//! No file paths, HTTP, Python, model execution, or checkpoint APIs.

use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::{ptr, slice, str};
use tokenizers::Tokenizer;

#[repr(i32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Status {
    Ok = 0,
    InvalidArgument = 1,
    InvalidAsset = 2,
    InvalidUtf8 = 3,
    UnknownToken = 4,
    BufferTooSmall = 5,
    BackendError = 6,
    Panic = 7,
}

pub struct TextFrontend {
    tokenizer: Tokenizer,
    eos: BTreeSet<u32>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Metadata {
    schema_version: u32,
    kind: String,
    tokenizer: TokenizerIdentity,
    model_vocab_size: u32,
    eos_token_ids: Vec<u32>,
    special_tokens: Vec<SpecialToken>,
    source: SourceIdentity,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct TokenizerIdentity {
    sha256: String,
    bytes: usize,
    vocab_size: usize,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SpecialToken {
    id: u32,
    content: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SourceIdentity {
    model_id: String,
    revision: String,
    tokenizer_config_sha256: String,
    generation_config_sha256: String,
}

fn is_sha256(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

fn validate_metadata(metadata: &Metadata, tokenizer: &Tokenizer) -> Result<BTreeSet<u32>, Status> {
    let vocab = tokenizer.get_vocab(true);
    let actual_ids: BTreeSet<u32> = vocab.values().copied().collect();
    let actual_special: BTreeMap<u32, String> = tokenizer
        .get_added_tokens_decoder()
        .into_iter()
        .filter(|(_, token)| token.special)
        .map(|(id, token)| (id, token.content))
        .collect();
    let declared_special: BTreeMap<u32, String> = metadata
        .special_tokens
        .iter()
        .map(|token| (token.id, token.content.clone()))
        .collect();
    let eos: BTreeSet<u32> = metadata.eos_token_ids.iter().copied().collect();
    if vocab.len() != metadata.tokenizer.vocab_size
        || actual_ids.len() != vocab.len()
        || actual_ids.iter().any(|id| *id >= metadata.model_vocab_size)
        || actual_special != declared_special
        || declared_special.len() != metadata.special_tokens.len()
        || eos.is_empty()
        || eos.len() != metadata.eos_token_ids.len()
        || eos.iter().any(|id| !actual_special.contains_key(id))
        || metadata.source.model_id.is_empty()
        || metadata.source.revision.is_empty()
        || !is_sha256(&metadata.source.tokenizer_config_sha256)
        || !is_sha256(&metadata.source.generation_config_sha256)
    {
        return Err(Status::InvalidAsset);
    }
    Ok(eos)
}

fn guard(f: impl FnOnce() -> Result<(), Status>) -> Status {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(())) => Status::Ok,
        Ok(Err(status)) => status,
        Err(_) => Status::Panic,
    }
}

unsafe fn bytes<'a>(data: *const u8, len: usize) -> Result<&'a [u8], Status> {
    if len > isize::MAX as usize || (len != 0 && data.is_null()) {
        return Err(Status::InvalidArgument);
    }
    Ok(if len == 0 {
        &[]
    } else {
        slice::from_raw_parts(data, len)
    })
}

fn aligned<T>(pointer: *const T) -> bool {
    !pointer.is_null() && pointer.is_aligned()
}

/// Create from authenticated Build bytes; no source path is accepted.
///
/// # Safety
/// Nonempty ranges must be live, aligned, valid for their lengths and disjoint.
/// The digest points to 32 bytes. `out` points to a writable null handle slot.
#[no_mangle]
pub unsafe extern "C" fn mirage_text_create(
    metadata: *const u8,
    metadata_len: usize,
    metadata_sha256: *const u8,
    tokenizer: *const u8,
    tokenizer_len: usize,
    out: *mut *mut TextFrontend,
) -> Status {
    guard(|| {
        if !aligned(out) {
            return Err(Status::InvalidArgument);
        }
        if !(*out).is_null() {
            return Err(Status::InvalidArgument);
        }
        *out = ptr::null_mut();
        let metadata = bytes(metadata, metadata_len)?;
        if Sha256::digest(metadata).as_slice() != bytes(metadata_sha256, 32)? {
            return Err(Status::InvalidAsset);
        }
        let parsed: Metadata =
            serde_json::from_slice(metadata).map_err(|_| Status::InvalidAsset)?;
        let tokenizer = bytes(tokenizer, tokenizer_len)?;
        if parsed.schema_version != 1
            || parsed.kind != "mirage-text-assets"
            || parsed.tokenizer.bytes != tokenizer.len()
            || parsed.tokenizer.sha256 != format!("{:x}", Sha256::digest(tokenizer))
        {
            return Err(Status::InvalidAsset);
        }
        let tokenizer = Tokenizer::from_bytes(tokenizer).map_err(|_| Status::InvalidAsset)?;
        let eos = validate_metadata(&parsed, &tokenizer)?;
        *out = Box::into_raw(Box::new(TextFrontend { tokenizer, eos }));
        Ok(())
    })
}

/// Encode strict UTF-8, with caller-owned result storage.
///
/// # Safety
/// The handle must be live. All nonempty buffers are valid, aligned, and
/// disjoint; `needed` is writable. Destroy must not race this call.
#[no_mangle]
pub unsafe extern "C" fn mirage_text_encode(
    frontend: *const TextFrontend,
    text: *const u8,
    text_len: usize,
    add_special_tokens: u8,
    out: *mut u32,
    capacity: usize,
    needed: *mut usize,
) -> Status {
    guard(|| {
        if !aligned(frontend)
            || !aligned(needed)
            || add_special_tokens > 1
            || capacity > isize::MAX as usize / std::mem::size_of::<u32>()
            || (capacity != 0 && !aligned(out))
        {
            return Err(Status::InvalidArgument);
        }
        *needed = 0;
        let text = str::from_utf8(bytes(text, text_len)?).map_err(|_| Status::InvalidUtf8)?;
        let encoded = (*frontend)
            .tokenizer
            .encode(text, add_special_tokens != 0)
            .map_err(|_| Status::BackendError)?;
        let ids = encoded.get_ids();
        *needed = ids.len();
        if ids.len() > capacity {
            return Err(Status::BufferTooSmall);
        }
        if !ids.is_empty() {
            ptr::copy_nonoverlapping(ids.as_ptr(), out, ids.len());
        }
        Ok(())
    })
}

/// Decode a whole ID prefix, rejecting IDs absent from the actual vocabulary.
///
/// # Safety
/// The handle and nonempty buffers must be live, aligned, valid and disjoint;
/// `needed` is writable. Destroy must not race this call.
#[no_mangle]
pub unsafe extern "C" fn mirage_text_decode(
    frontend: *const TextFrontend,
    ids: *const u32,
    ids_len: usize,
    skip_special_tokens: u8,
    out: *mut u8,
    capacity: usize,
    needed: *mut usize,
) -> Status {
    guard(|| {
        if !aligned(frontend)
            || !aligned(needed)
            || skip_special_tokens > 1
            || ids_len > isize::MAX as usize / std::mem::size_of::<u32>()
            || (ids_len != 0 && !aligned(ids))
            || capacity > isize::MAX as usize
            || (capacity != 0 && out.is_null())
        {
            return Err(Status::InvalidArgument);
        }
        *needed = 0;
        let ids = if ids_len == 0 {
            &[]
        } else {
            slice::from_raw_parts(ids, ids_len)
        };
        if ids
            .iter()
            .any(|id| (*frontend).tokenizer.id_to_token(*id).is_none())
        {
            return Err(Status::UnknownToken);
        }
        let decoded = (*frontend)
            .tokenizer
            .decode(ids, skip_special_tokens != 0)
            .map_err(|_| Status::BackendError)?;
        *needed = decoded.len();
        if decoded.len() > capacity {
            return Err(Status::BufferTooSmall);
        }
        if !decoded.is_empty() {
            ptr::copy_nonoverlapping(decoded.as_ptr(), out, decoded.len());
        }
        Ok(())
    })
}

/// Test membership in the authenticated EOS set.
///
/// # Safety
/// The handle is live and `out` is a distinct writable byte. Destroy must not
/// race this call.
#[no_mangle]
pub unsafe extern "C" fn mirage_text_is_eos(
    frontend: *const TextFrontend,
    id: u32,
    out: *mut u8,
) -> Status {
    guard(|| {
        if !aligned(frontend) || out.is_null() {
            return Err(Status::InvalidArgument);
        }
        *out = 0;
        if (*frontend).tokenizer.id_to_token(id).is_none() {
            return Err(Status::UnknownToken);
        }
        *out = u8::from((*frontend).eos.contains(&id));
        Ok(())
    })
}

/// Release a handle; a null handle is a no-op.
///
/// # Safety
/// A nonnull handle must come from create, be live, uniquely owned, and not in
/// use by another thread. It must never be used or destroyed again afterward.
#[no_mangle]
pub unsafe extern "C" fn mirage_text_destroy(frontend: *mut TextFrontend) -> Status {
    guard(|| {
        if frontend.is_null() {
            return Ok(());
        }
        if !aligned(frontend) {
            return Err(Status::InvalidArgument);
        }
        drop(Box::from_raw(frontend));
        Ok(())
    })
}
