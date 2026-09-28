# Private native text frontend (v1)

This Module accepts authenticated **Build bytes**, exposes encode/decode/EOS
through [text_frontend.h](include/text_frontend.h), and links independent HF
tokenizers Rust code. It does not alter ModelRuntime or Plugin ABI. There is no
online Python, Torch, Transformers, vLLM, HTTP, chat template or source-model IO.

## Build and host checks

From the repository root, with Rust/Cargo and a C compiler installed:

```sh
CARGO_TARGET_DIR=/tmp/mirage-text-build cargo test --locked \
  --manifest-path runtime/modules/text_frontend/Cargo.toml
CARGO_TARGET_DIR=/tmp/mirage-text-build cargo build --locked --release \
  --manifest-path runtime/modules/text_frontend/Cargo.toml
```

The output is `/tmp/mirage-text-build/release/libmirage_text_frontend.a`. Tested
locally with Rust/Cargo 1.94.1; the locked dependencies declare up to Rust 1.85.
The resolved graph and license identities are in [PROVENANCE.md](PROVENANCE.md).
Cargo Build may fetch exact locked crates. After prefetch, `--offline --locked`
can enforce a network-free build. Online encode/decode never accesses Cargo.

The C++ host test uses this library, existing `runtime/src/sha256.cpp` and existing
`nlohmann_json`; Main owns shared CMake integration. Linux static-link system
libraries should be taken from the actual compiler's `--print native-static-libs`
output rather than guessed from the Mac build. The shared SHA source also needs
a matching OpenSSL 3.x Crypto header/library pair (`OPENSSL_ROOT_DIR` in the
bounded acceptance script). No CUDA library is required.

## Publish official text assets (offline)

The source directory contains the three exact files pinned in PROVENANCE.
Choose a **new** output directory. No weights are downloaded or parsed.

```sh
python3 runtime/modules/text_frontend/tools/build_assets.py \
  --source-dir /path/to/pinned-tokenizer-source \
  --output-dir /path/to/new-text-assets
```

The publisher hashes regular opened source FDs, copies tokenizer bytes and the
original model LICENSE, fsyncs data, then publishes `metadata.json` atomically
and without overwrite. The output SHA is the pin the caller must retain. For
this source it is `8c2904ee743d72d91d7fba833d18fc438e750df6e338c36f91d9299175ba3f64`.
A failed partial directory is preserved and cannot silently be reused. This
small publisher is not a new resumable model Build framework.

```sh
MIRAGE_TEXT_TEST_ASSETS=/path/to/pinned-tokenizer-source \
  python3 -m unittest discover -s runtime/modules/text_frontend/tests -p 'test_*.py' -v
```

Without that environment variable official-file tests explicitly skip; they do
not imply a pass. Tiny literal native tests do not need the official asset.

## Independent official Oracle (offline CPU image)

In the frozen original image identified in PROVENANCE, mount source assets and
this repository read-only, plus a new writable output directory. No GPU needed:

```sh
python3 /source/runtime/modules/text_frontend/tools/capture_official.py \
  --source-dir /tokenizer-source --output /work/official-text-reference.json
```

Main binds the actual image, command, process exit and resulting SHA. The output
contains 11 literal text cases × both `add_special_tokens` settings, both decode
settings, 18 actual specials and the three EOS IDs. It is expected-only evidence,
not an output from Mirage and not a model/numerical reference.

```sh
native_text_test /path/to/new-text-assets METADATA_SHA256 \
  /path/to/official-text-reference.json OFFICIAL_REFERENCE_SHA256
```

The full comparison must report 22 encodings compared; it also checks both
decode modes, all special IDs/EOS and rejects padded/unknown IDs. Omitting the
last two arguments runs only independent one-character literals and reports
zero official encodings. Never label that mode as the full Oracle acceptance.

## Caller contract

- The caller supplies already-read metadata/tokenizer bytes and a **trusted
  metadata SHA pin**; do not derive the trust pin from an untrusted root itself.
- Create owns its parsed native tokenizer. Source buffers may then be freed.
  Destroy once, and never race destruction with encode/decode.
- For output sizing, call with a null buffer and capacity 0. Nonempty output
  returns `BUFFER_TOO_SMALL` and `needed`; allocate and retry. Insufficient
  capacity does not partially write; all text lengths are bytes, not NUL-strings.
- Strict UTF-8 is required on input. Decode validates **actual token IDs** before
  the upstream call. The padded model head size is not a valid-ID predicate.
- Pass the full generated token prefix to decode. Concatenating independent
  token decodes can break a Unicode character spanning multiple tokens.
- `add_special_tokens` is upstream's tokenizer postprocessing flag, **not** a
  chat-template renderer. `skip_special_tokens` respects actual special flags;
  non-special added tokens such as `<think>` must not be removed.
- Text encoding/decoding are host-side operations and may allocate. This does
  not relax the separate no-allocation CUDA launch data-plane contract.

Integration with the native full-model CLI, Linux target acceptance and the
official-reference result are Main's independent final integration gates.
