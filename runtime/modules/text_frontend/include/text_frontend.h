#ifndef MIRAGE_TEXT_FRONTEND_H
#define MIRAGE_TEXT_FRONTEND_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Private v1 text Interface; it does not change any Model/Kernel Plugin ABI. */
typedef struct MirageTextFrontend MirageTextFrontend;
typedef enum MirageTextStatus {
  MIRAGE_TEXT_OK = 0,
  MIRAGE_TEXT_INVALID_ARGUMENT = 1,
  MIRAGE_TEXT_INVALID_ASSET = 2,
  MIRAGE_TEXT_INVALID_UTF8 = 3,
  MIRAGE_TEXT_UNKNOWN_TOKEN = 4,
  MIRAGE_TEXT_BUFFER_TOO_SMALL = 5,
  MIRAGE_TEXT_BACKEND_ERROR = 6,
  MIRAGE_TEXT_PANIC = 7
} MirageTextStatus;

/* Assets are caller-read Build bytes. metadata_sha256 points to exactly 32
 * binary digest bytes pinned by the caller, not a digest calculated from an
 * untrusted root at the call site. The root pins the tokenizer bytes, source
 * identities, true special-token mapping and EOS set. create verifies both.
 * Input buffers may be released after create returns. No path/network input.
 * out must be a writable initialized slot. A nonnull occupied slot is rejected
 * unchanged; an empty slot stays NULL on failure. */
MirageTextStatus mirage_text_create(const uint8_t* metadata, size_t metadata_len,
                                  const uint8_t* metadata_sha256,
                                  const uint8_t* tokenizer, size_t tokenizer_len,
                                  MirageTextFrontend** out);

/* Byte lengths, not NUL-terminated strings. All flags are exactly 0 or 1.
 * needed is required. Query with out=NULL, capacity=0; a nonempty result returns
 * BUFFER_TOO_SMALL with its full length. Insufficient capacity never partially
 * writes out. Successful decode does not append a NUL. Empty input is valid.
 * Callers retain ownership of all output buffers. Valid UTF-8 is required for
 * encode; invalid sequences are rejected rather than replaced.
 * These host-side text calls may allocate, unlike the CUDA launch data plane. */
MirageTextStatus mirage_text_encode(const MirageTextFrontend* frontend,
                                  const uint8_t* text, size_t text_len,
                                  uint8_t add_special_tokens, uint32_t* out,
                                  size_t capacity, size_t* needed);
MirageTextStatus mirage_text_decode(const MirageTextFrontend* frontend,
                                  const uint32_t* ids, size_t ids_len,
                                  uint8_t skip_special_tokens, uint8_t* out,
                                  size_t capacity, size_t* needed);
MirageTextStatus mirage_text_is_eos(const MirageTextFrontend* frontend,
                                  uint32_t id, uint8_t* out);
MirageTextStatus mirage_text_destroy(MirageTextFrontend* frontend);

/* Every nonempty pointer range must be live, correctly aligned and disjoint
 * from other arguments. Handles must come from successful create, cannot be
 * copied as owners or used after destroy. Do not race destroy with any call.
 * Runtime panics are caught at the C seam; OOM/abort cannot be recovered.
 * Decode the entire generated prefix: independent token decoding is not a
 * streaming Unicode decoder and can split a UTF-8 character across tokens. */

#ifdef __cplusplus
}
#endif
#endif
