# D5 native SHA-256: bounded dependency decision

Investigated: 2026-09-10. Status: **implementation candidate, not a performance or allocation acceptance receipt**. This task read local code and official upstream sources; it did not modify Runtime/CMake, install an SDK, use SSH, or execute the model.

## Decision

For this experiment, replace the private portable `mirage::detail::Sha256` implementation with **a real SDK-declared, caller-owned `SHA256_CTX` and OpenSSL `SHA256_Init/Update/Final`**, retaining the current `update()` / 32-byte `finish()` seam and all error guards. Link a pinned native `libcrypto`; do not copy its context layout, guess its ABI, `dlopen` symbols, port assembly, or implement another hash.

This is an explicit, narrowly scoped use of deprecated APIs, not a recommendation to use them in new general-purpose crypto software. It is the smallest candidate satisfying the present stack-state/no-per-Fault-heap requirement. OpenSSL recommends EVP for new applications, but **preallocating an EVP_MD_CTX alone does not remove per-digest allocation in the pinned 3.0.13 implementation**. See the exact source comparison below.

Keep full per-Block SHA-256 before page publication. Do not weaken `fault=sha256`, sample the payload, trust warm-cache simulation, change Package identities, or modify CUDA math to obtain a speedup.

## What is measured, and what is not

The existing 38-frame trace has mean forward `115.949785297 s`, distinct Lease I/O batch `2.830616023 s`, and I/O-end → page-publication-start `112.577336733 s`. There are 75 acquisitions and 600 full Blocks per forward, totaling `22,826,188,800 bytes`. The last interval includes SHA, completion bookkeeping, page-state validation, locks and host scheduling; **it is not an isolated SHA benchmark**. Existing capture/Nsight instrumentation also differs from a clean timing run. No SHA throughput or end-to-end improvement is established here. [Authenticated local analysis](../../reports/glm53-753b-dual-node/d5-candidate/postread-bottleneck/README.md)

The small archived `output.json` was rehashed here as `e136efb1853479980077eaf24789c3bbc1edbc633ffc5895c254867389215e02`; no SQLite or model payload was rescanned. Current `runtime/src/sha256.cpp` is still `7cb17d2488ea97f8e76c7f0c89772b726c7a17b4ec7a3c0225ea2af2ecab19b8`, and its header is `6ae156ed5e8e98855ac228599591d1ab727455c2688e6a7e26c432f87f05382a`.

Main reports that the Head image has an Ubuntu ARM64 OpenSSL 3.0.13 runtime, `armcap=0xfd`, but no `/usr/include/openssl/sha.h`. This research did not re-probe the machine. The version string alone does not identify Ubuntu backports, build flags, mapped library bytes or the matching development package.

## Upstream mechanism and API choice

All source conclusions below are for OpenSSL tag `openssl-3.0.13`, peeled commit **`85cf92f55d9e2ac5aacf92bedd33fb890b9f8b4c`**. The annotated tag object is `5e7a8c3ed0db97f11c80557f33ec797bceeb4b30`; both were independently obtained with `git ls-remote` against the official repository.

| Candidate | Actual 3.0.13 behavior | D5 decision |
|---|---|---|
| `SHA256_CTX` + three low-level functions | Init initializes caller memory; Update buffers only the tail in that context and sends full input blocks directly to the block function; Final pads in-context and writes the caller's output. No allocator/provider calls in these bodies. | Smallest stack-state candidate; measure actual linked build before qualification. |
| `SHA256(data, n, output)` | Despite its short API, it calls `EVP_Q_digest`, which fetches a digest and invokes `EVP_Digest`; the latter creates/frees an EVP_MD_CTX. | Not a no-heap shortcut. |
| Precreated `EVP_MD_CTX` + `EVP_DigestInit_ex/ex2` | `evp_md_init_internal` lines 172–179 frees an existing provider context on every Init; lines 277–278 recreate it. The default SHA provider's `newctx` uses `OPENSSL_zalloc`. | Merely retaining the outer EVP_MD_CTX is insufficient. Do not introduce a context pool or depend on newer-version behavior for this patch. |
| Linux `AF_ALG` | Requires socket/bind/accept and send/recv lifecycle; it is not an in-process stack hashing primitive. Current kernel documentation deprecates it. No Head kernel capability/performance was verified here. | Adds FD/kernel dependencies and a different data path; skip. |

Sources: [Init and block selection](https://github.com/openssl/openssl/blob/85cf92f55d9e2ac5aacf92bedd33fb890b9f8b4c/crypto/sha/sha256.c), [Update/Final bodies](https://github.com/openssl/openssl/blob/85cf92f55d9e2ac5aacf92bedd33fb890b9f8b4c/include/crypto/md32_common.h), [one-shot SHA256](https://github.com/openssl/openssl/blob/85cf92f55d9e2ac5aacf92bedd33fb890b9f8b4c/crypto/sha/sha1_one.c), [EVP lifecycle](https://github.com/openssl/openssl/blob/85cf92f55d9e2ac5aacf92bedd33fb890b9f8b4c/crypto/evp/digest.c), [SHA provider](https://github.com/openssl/openssl/blob/85cf92f55d9e2ac5aacf92bedd33fb890b9f8b4c/providers/implementations/digests/sha2_prov.c), [provider allocation macro](https://github.com/openssl/openssl/blob/85cf92f55d9e2ac5aacf92bedd33fb890b9f8b4c/providers/implementations/include/prov/digestcommon.h), [kernel API](https://docs.kernel.org/crypto/userspace-if.html).

### ARM Crypto Extensions

The ordinary AArch64 assembly-enabled build generates `sha256-armv8.S` from `sha512-armv8.pl`. Its SHA-256 entry reads `OPENSSL_armcap_P`, tests `ARMV8_SHA256` first, and branches to the implementation using `sha256h`, `sha256h2`, `sha256su0` and `sha256su1`. The fallback then checks NEON. This is **CPU ISA dispatch**, not CUDA or JIT. [Build selection](https://github.com/openssl/openssl/blob/85cf92f55d9e2ac5aacf92bedd33fb890b9f8b4c/crypto/sha/build.info), [assembly dispatch](https://github.com/openssl/openssl/blob/85cf92f55d9e2ac5aacf92bedd33fb890b9f8b4c/crypto/sha/asm/sha512-armv8.pl)

`ARMV8_SHA256` is bit 4, so `0xfd & 0x10 != 0`. On AArch64 Linux, capability initialization translates the `getauxval(AT_HWCAP)` SHA-256 bit into that OpenSSL bit. `OPENSSL_armcap` can override autodetection; do not force it. `0xfd` is consistent with selecting CE **if** the actual binary includes that assembly and the reported capability belongs to the library used by Mirage. Record the actual mapped `libcrypto`, its SHA/build provenance and effective environment; armcap alone is not execution evidence. [Capability bits](https://github.com/openssl/openssl/blob/85cf92f55d9e2ac5aacf92bedd33fb890b9f8b4c/crypto/arm_arch.h), [startup detection and override](https://github.com/openssl/openssl/blob/85cf92f55d9e2ac5aacf92bedd33fb890b9f8b4c/crypto/armcap.c)

The no-allocation conclusion concerns the successful hash bodies, not dynamic loading, lazy symbol resolution, process startup, error reporting or every vendor patch. Warm/initialize the actual dependency before the guarded hot-path test. No CUDA allocation is introduced by this CPU API.

### Deprecation and license boundary

The SDK declares `SHA256_CTX` and the three functions in `<openssl/sha.h>`; the functions are deprecated since 3.0 and may be hidden in a no-deprecated build. Fail configure/compile if they are unavailable. Keep `-Werror`; if the candidate is approved, use the documented `OPENSSL_SUPPRESS_DEPRECATED` narrowly in the implementation translation unit before including OpenSSL headers, not a repository-wide warning disable. Do not claim provider/FIPS-module compliance from this low-level route. [Pinned API documentation](https://github.com/openssl/openssl/blob/85cf92f55d9e2ac5aacf92bedd33fb890b9f8b4c/doc/man3/SHA256_Init.pod), [deprecation macro](https://github.com/openssl/openssl/blob/85cf92f55d9e2ac5aacf92bedd33fb890b9f8b4c/include/openssl/macros.h), [migration guidance](https://github.com/openssl/openssl/blob/85cf92f55d9e2ac5aacf92bedd33fb890b9f8b4c/doc/man7/migration_guide.pod)

OpenSSL 3.0.13 is Apache-2.0. Preserve its `LICENSE.txt`, applicable attribution/NOTICE material, exact provenance and any downstream changes with redistributed SDK/library artifacts. Linking the official library needs no copying of its crypto implementation into Mirage. A pinned old source is a reproducibility choice for this experiment, **not** a claim of current security or permission to downgrade the system's patched library. [Pinned license](https://github.com/openssl/openssl/blob/85cf92f55d9e2ac5aacf92bedd33fb890b9f8b4c/LICENSE.txt)

## Local seams and build impact

The complete `runtime` SHA include/call inventory and every CMake occurrence of `sha256.cpp` were inspected. The significant call groups are:

- [PackageRuntime](../../runtime/src/package_runtime.cpp): `digest_matches` uses stack `Sha256` and compares the 32-byte result directly against existing hexadecimal metadata. Both demand acquisition and prefetch perform the full SHA before page publication. Preserve this one shared seam.
- [Transport](../../runtime/modules/expert_transport/transport.cpp): HMAC has stack inner/outer SHA objects and chunked cancellation/deadline checks; do not change framing, HMAC math or its lifecycle. Existing allocation tests intercept **C++ new**, not OpenSSL's direct C allocation, so they alone cannot prove a native library is heap-free.
- [ClusterStore](../../runtime/experiments/glm_moe_dsa/dual_node/cluster_store.cpp): stack SHA for control/payload identities; receipt/catalog/Model loader/bridge/fixture code uses `sha256_hex` mainly during load or diagnostics. `sha256_hex` intentionally returns an allocating `std::string`; do not silently substitute it into Fault/HMAC.
- Capture writer/tests, native text tests, AOT export and numerical harnesses also use the same helper. Their expected digests and old receipts must not change. The existing SHA test has empty/`abc`/incremental cases, but not the complete boundary/allocation matrix needed for this replacement.

Nine CMake files directly compile the implementation; fixing only the root target misses standalone builds:

| CMake file, relative to `runtime/` | Direct target |
|---|---|
| `CMakeLists.txt` | `mirage_sha256` |
| `modules/model_runtime/CMakeLists.txt` | standalone `mirage_sha256` |
| `modules/expert_transport/CMakeLists.txt` | standalone `mirage_sha256` |
| `backends/deepgemm_aot/CMakeLists.txt` | `mirage_deepgemm_aot_sha256` fallback |
| `backends/deepgemm_aot/routed/CMakeLists.txt` | `mirage_deepgemm_aot_routed_sha256` |
| `experiments/glm_moe_dsa/CMakeLists.txt` | `mirage_glm_moe_dsa_fixed_contract` |
| `experiments/glm_moe_dsa/bridge_runtime/CMakeLists.txt` | `mirage_glm53_bridge_sha256` fallback |
| `backends/glm_moe_dsa_resident/CMakeLists.txt` | `mirage_glm_moe_dsa_shared_acceptance` |
| `backends/glm_moe_dsa_resident/norm/CMakeLists.txt` | `mirage_glm_moe_dsa_norm_sha256` fallback |

Use native `find_package(OpenSSL ... REQUIRED COMPONENTS Crypto)` and `OpenSSL::Crypto`, with the explicitly selected SDK root/library. If `sha256.hpp` contains the real SDK `SHA256_CTX`, consumers of that header need its include requirements too: propagate the Crypto usage requirements, not only the final link flag. A tiny shared CMake include for these nine owners is sufficient if Main chooses to deduplicate; no backend/plugin registry is needed. Configure must reject a missing/mismatched SDK instead of silently selecting a scalar fallback. [Official CMake module](https://cmake.org/cmake/help/latest/module/FindOpenSSL.html)

There is also a non-CMake compile in [run_text_acceptance.sh](../../runtime/experiments/glm_moe_dsa/full_target_runtime/run_text_acceptance.sh), compiling `sha256.cpp` directly into the text Oracle. Its future invocation needs the selected SDK includes/library too. Preserve historical source/ELFs/reports; rebuild and separately pin the new candidate rather than rewriting old commands as if already run.

## Reliable SDK acquisition, without ABI guesses

**Preferred minimal deployment:** obtain the exact Ubuntu `libssl-dev:arm64` package version corresponding to the installed `libcrypto.so.3` package. Main should first identify the actual file owner/version with `dpkg-query`, then download that explicit development-package version from authenticated Ubuntu package metadata and extract it into a new build-only SDK directory. Record package version, Debian archive SHA, headers/config headers and actual runtime library SHA. Do not assume the binary package is named `libssl3` rather than `libssl3t64`, do not run an unpinned `apt upgrade`, and do not mix another version's generated headers with an unexamined runtime. [Ubuntu source/package family](https://packages.ubuntu.com/source/noble/openssl)

**Deterministic fallback:** build a separate official SDK+library pair from the release archive, never replace `/usr/lib` or borrow a guessed `SHA256_CTX` declaration. The official download checksum was retrieved successfully from the release asset:

```text
URL: https://github.com/openssl/openssl/releases/download/openssl-3.0.13/openssl-3.0.13.tar.gz
SHA-256: 88525753f79d3bec27d2fa7c66aa0b92b3aa9498dafd93d7cfa4b3780cdae313
Checksum: https://github.com/openssl/openssl/releases/download/openssl-3.0.13/openssl-3.0.13.tar.gz.sha256
Git commit: 85cf92f55d9e2ac5aacf92bedd33fb890b9f8b4c
```

After downloading and verifying that archive in a new build directory, use the official `Configure`/`make` flow on ARM64 with `linux-aarch64`, assembly enabled (never `no-asm`), deprecated APIs available, and an explicit private prefix. A static `no-shared` SDK pair is an option when a self-contained candidate is preferable; otherwise pin the shared library actually mapped at execution. Record compiler, Configure options, headers/library hashes and license. This is an offline build dependency, not an online OpenSSL build/fetch. Do not just build against upstream headers and infer that Ubuntu's differently patched library is the same source. [Official installation instructions](https://github.com/openssl/openssl/blob/85cf92f55d9e2ac5aacf92bedd33fb890b9f8b4c/INSTALL.md)

Independently fetched source SHA-256 values for the core decision (not a substitute for the eventual SDK/binary provenance):

| Upstream file | SHA-256 |
|---|---|
| `include/openssl/sha.h` | `06500535b9b3d9742e745558dc02e52d0df6d75b038457d4f6c374ed68d39eaf` |
| `crypto/sha/sha256.c` | `c4fcbb5fcdba2ad651ebf5151bd0f67c1b2bf13e1ac828ed7f614da167d5af20` |
| `include/crypto/md32_common.h` | `f8fb6981bc87e511067e21cd55ae184d2f7a6b384315bb91a3415a01addaa0eb` |
| `crypto/sha/asm/sha512-armv8.pl` | `6fdcc2a630b92b63d3e11776ddbb9d1701365a33ea5ba2d0a7cb929cf0d380e2` |
| `crypto/armcap.c` | `043e2435f0294d820f66d28e82af03673d704acbf21bb957e9574e62dac892c6` |
| `crypto/evp/digest.c` | `9e5ee68678b384eaa1f3ec5dc3e72f458810ab093ee1d83e3ff34f62f8cb466d` |
| `providers/implementations/include/prov/digestcommon.h` | `ee23366845537a0bc497e33827d35499a6c3c1b1fa04f60bb44672b9ddd9d2ae` |
| `LICENSE.txt` | `7d5450cb2d142651b8afa315b5f238efc805dad827d91ba367d8516bc9d49e7a` |

## Smallest qualification sequence

1. Preserve existing digest semantics: empty input, null/nonzero rejection, total-length overflow guard, update-after-finish and double-finish rejection. Add independent known vectors and split/unaligned input tests around 55/56/63/64/65-byte boundaries; preserve existing HMAC RFC 4231 tests. Check all three native return values.
2. Before involving GPU, benchmark the **same resident host buffer** with old scalar and pinned native implementations. Include one exact `38,043,648-byte` Block and eight Blocks, full digest equality, repeated timings, bytes and selected CPU/library identity. Measure SHA separately from NVMe, JSON and capture. Do not multiply a CPU microbenchmark ratio into claimed model speed.
3. Test successful constructor/update/final cycles with a C-allocator-aware guard after startup: OpenSSL allocations can bypass C++ `operator new`. Interpose/wrap the allocator actually used by the selected link mode, or use an isolated OpenSSL memory-hook test process initialized before any OpenSSL use. Verify that the guard detects an intentional allocation. Keep existing C++-heap and CUDA-allocation checks; failure paths remain fail closed.
4. Rebuild affected standalone and integrated targets in Release and sanitizer modes. Then Main runs the smallest real Package fault/publication and transport checks, with unchanged Block hashes, Expert IDs and numerical gates. Only after those pass run matched full-model cache configurations and report actual wall-clock/phase improvements.

The proposed change is beneath Package integrity and leaves Adapter → CUDA-ready Package → ModelRuntime → Plugin → CUDA untouched. Performance experiments and integration remain Main-owned.
