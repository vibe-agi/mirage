# Native text frontend provenance

This is a private v1 host text Module, not a ModelRuntime/Kernel ABI revision.
Upstream BPE/regex/ByteLevel algorithms are compiled and linked unmodified; the
new Mirage code is the small authenticated-asset / caller-buffer C FFI.

## Native dependency

- Library: Hugging Face `tokenizers` **0.23.1**, compiled as a Rust `staticlib`.
- Upstream revision: `7f1623b90b5adfb9bc327d4c3468d2f70bbce262`. Both the published
  crate's `.cargo_vcs_info.json` and `git ls-remote refs/tags/v0.23.1` identify it.
- Published crate checksum in [Cargo.lock](Cargo.lock):
  `44e5bea67576e04b6ff8564c5d9e09c2ef0cf476502245f2f120e497769d3112`.
- `default-features=false`, only `onig` enabled. The actual resolved Linux graph
  has 84 third-party packages plus this Module; no `hf-hub`, `reqwest`, `ureq`,
  or `pyo3`. `onig` is 6.5.3 and `onig_sys` is 69.9.3 in the lockfile.
- No upstream implementation was copied, patched, or forked. Cargo resolves
  exact sources through the retained lockfile. Build can fetch packages; the
  linked runtime has no HTTP feature, Python bindings, or model-framework API.
- The upstream source uses `filter_map` in `decode` and can omit unknown IDs.
  Mirage checks actual `id_to_token` membership before invoking it. This is
  necessary because the official model head has padded IDs not in the tokenizer.
- Rust `Result` errors are converted to status values. `catch_unwind` is present
  at every exported C entry; invalid UTF-8 is not passed through lossy conversion.
  Aborts/OOM and invalid caller pointers are not recoverable exceptions.
- The crate compiles other upstream tokenizer implementations as library code;
  Mirage does not write a new tokenizer abstraction or BPE implementation.

Primary sources:
[release/tag](https://github.com/huggingface/tokenizers/releases/tag/v0.23.1),
[Cargo features](https://github.com/huggingface/tokenizers/blob/7f1623b90b5adfb9bc327d4c3468d2f70bbce262/tokenizers/Cargo.toml),
[actual tokenizer implementation](https://github.com/huggingface/tokenizers/blob/7f1623b90b5adfb9bc327d4c3468d2f70bbce262/tokenizers/src/tokenizer/mod.rs).
The MLC wrapper was considered but not adopted: its examined Rust C bridge uses
lossy UTF-8 and `unwrap`; Mirage needs explicit error statuses at this seam.
[Examined source](https://github.com/mlc-ai/tokenizers-cpp/blob/main/rust/src/lib.rs).
No claim about every version of that separate project is made.

## Official tokenizer assets

Target: `zai-org/GLM-5.3`, revision
`187fb9fff6319062325ff825627ef6db084d9bc6`. This is **not** a Flash/EXL3 or
third-party checkpoint. Exact small source texts are retained in `provenance/`;
the 20 MB tokenizer is deliberately not copied into the repository.

| Original file | Bytes | SHA-256 |
|---|---:|---|
| tokenizer.json | 20,217,442 | `19e773648cb4e65de8660ea6365e10acca112d42a854923df93db4a6f333a82d` |
| tokenizer_config.json | 761 | `98b1271574f41abf89427ae2dda030d94dc9478f0edc5a8bd240db213c6fd5fc` |
| generation_config.json | 194 | `ac76b43d8683d3b930126870fc8be73d8679308fe752fa1f381096d8354f6a55` |

Exact upstream URLs:

- [tokenizer.json](https://huggingface.co/zai-org/GLM-5.3/resolve/187fb9fff6319062325ff825627ef6db084d9bc6/tokenizer.json)
- [tokenizer_config.json](https://huggingface.co/zai-org/GLM-5.3/resolve/187fb9fff6319062325ff825627ef6db084d9bc6/tokenizer_config.json)
- [generation_config.json](https://huggingface.co/zai-org/GLM-5.3/resolve/187fb9fff6319062325ff825627ef6db084d9bc6/generation_config.json)
- [official license](https://huggingface.co/zai-org/GLM-5.3/resolve/187fb9fff6319062325ff825627ef6db084d9bc6/LICENSE)

Metadata was also read through the same revision at `https://hf-mirror.com/`.
The complete three-file local snapshot provided by Main was independently hashed
against the values above. No inference is based only on an unverified HTTP range.

The actual JSON declares BPE (`ignore_merges=true`, no dropout or byte fallback),
null normalizer, a Split regex followed by ByteLevel, and ByteLevel postprocessor
and decoder. There are 154,820 BPE entries plus 36 added entries = **154,856**
actual token IDs, while the frozen model head size is **154,880**. Eighteen added
tokens are true specials; e.g. `<think>` is added but **not** special. The runtime
must preserve that distinction when `skip_special_tokens=true`.

The pinned generation config, not just `tokenizer.eos_token`, supplies EOS IDs
**154820, 154827, 154829**. The Build script authenticates the original files,
derives this set and the actual special map, then publishes original tokenizer
bytes + original LICENSE before the final atomic `metadata.json` root. Native
create receives only these Build bytes and the caller's already-pinned metadata
digest. It does not parse the original generation/tokenizer config or any model
checkpoint/config at runtime. Model identity constants are only in the offline
target publisher/test harness, never in the native tokenizer implementation.

## License and notices

Original, unedited principal license texts are retained:

| Copy | SHA-256 |
|---|---|
| `licenses/tokenizers-LICENSE` (Apache-2.0) | `c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4` |
| `licenses/onig-LICENSE.md` | `e9c1238c5beb73c6cc130160418968058b21d486a7a445f0ceff27d51fbfdc44` |
| `licenses/onig_sys-LICENSE.md` | `71f321038b088358004bee991635ac09e4c703bec467d3c30c06992c0595f189` |
| `licenses/oniguruma-COPYING` | `70ba5469ea0bab6e18a32d7009068f996503168d27be57747e08da34337ff26f` |
| `licenses/GLM-5.3-LICENSE` | `96e1622099fc9d6b70c9760f007d99e66d7497eec636b63c60fe208401e9170c` |

The model asset's own license is retained as written; it is **not relabeled
Apache/MIT**. No separate NOTICE file was present in the `tokenizers` 0.23.1
published crate. [cargo-licenses.json](provenance/cargo-licenses.json) inventories
all 84 resolved Linux third-party packages, SPDX expressions, available upstream
revisions, and original license/NOTICE/COPYING paths + hashes. Cargo package
checksums remain in the lockfile. A distributable static binary must accompany
the applicable dependency notices from those exact packages and the Rust
toolchain, not only the top-level dependency's license. This experiment does not claim
to have produced a complete binary-distribution license bundle.
No new license is assigned to Mirage's own wrapper code by this unpublished
crate; the repository owner retains that project-level choice.

## Reference and evidence boundaries

`tools/capture_official.py` is strictly offline. It asks the original
`transformers.AutoTokenizer` / actual `TokenizersBackend` to produce fixed
Unicode/special/empty encode/decode expectations, records installed versions and
actual Python/native provider source hashes, and validates source bytes again
before root publication. The prescribed original CPU image is
`sha256:6d19a1f1449fbd5a7a4fa525136311b9b3f5ce4c1e4e717d6823e625e1dcbdfa`;
the script explicitly requires Main's external container-identity evidence.
It never asks Mirage/Rust to generate its own expected values.

Host evidence from this implementation initially covers literal tiny BPE through
the C seam, metadata/hash/UTF-8/unknown-ID/buffer/lifecycle contracts, and a real
C++ Release linkage using the official tokenizer asset. That literal C++ mode
prints `official_encodings_compared=0`, deliberately not a Unicode-Oracle pass.
Main must independently capture, pin and run the official Oracle JSON through
the full C++ comparison mode before accepting F3b. No GPU/model execution or
full 78-layer/16-token acceptance is implied by tokenizer tests.

On 2026-09-08, Main supplied the independent official reference SHA
`7332daf830a7e83f5df01b27a7fbb74a7733196c5f863736d45a83dfacbdf2ab` from that
actual CPU image: Transformers **5.15.1**, `TokenizersBackend`, tokenizers
**0.22.2**. Local C++ Release calling the new Rust 0.23.1 library matched all
22 encoding vectors, 44 decoded texts, 18 special mappings and three EOS IDs;
four padded/out-of-vocabulary IDs were rejected. The output was
`native_text_literals_passed=true official_encodings_compared=22 unknown_ids_rejected=4`.
No cleanup/normalization or expected data was changed to achieve this match.
The original captured tool SHAs are `398cdeba28c51c71ce988633284257fb6922db970cec372fe0a46ca213a3a567`
and `b2458f5bad28ae952a2787079c198ba3b993b8167454ad71d93baf2c558846e8`; Main retains
those snapshots. Later license publishing/formatting changes do not retroactively
change this reference identity. Linux target linkage and full native CLI
integration remain Main's gates; the local result is not a DGX execution receipt.
