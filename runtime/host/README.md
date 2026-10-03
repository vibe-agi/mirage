# Host-only runtime build

Run from the repository root:

```sh
cmake -S runtime/host -B build/host -DCMAKE_BUILD_TYPE=Debug
cmake --build build/host -j2
ctest --test-dir build/host --output-on-failure
```

CI runs this strict Debug build and every registered host CTest alongside the
locked Rust service suite and the Python 3.9/3.12 matrix. Lint runs in its own
job so its failures remain visible while functional tests execute. For the
portable Python and Rust checks from the repository root:

```sh
export NO_PROXY=127.0.0.1,localhost,::1
export no_proxy="$NO_PROXY"
PYTHONPATH=src:tests python3 -m unittest discover -s tests -v
cargo test --locked --manifest-path runtime/services/deepseek_v41_agent/Cargo.toml
```

The Python model contracts read verified original metadata from
`tests/fixtures/model_metadata`, without `reports`, model downloads or SSH.
Optional Python dependency/native binary/hardware tests retain their explicit
gates. The default Rust suite retains six real-tokenizer tests requiring pinned
checkpoint tokenizer files, one extra-encoding-fixture test, and one Rust/C++
interop test requiring an explicitly supplied host binary as ignored tests.
Its ignored shutdown child helper is exercised by its watchdog parent test.
These optional inputs and real GPU/model validation remain separate from the
default CPU checks; see each test's environment-variable instructions.

Requires CMake 3.24 or newer, a C++20 compiler, OpenSSL 3.x development files,
threads, and Python 3 for the portable model-package fixtures. An installed
nlohmann/json 3.12.0 CMake package is used when available; otherwise CMake
fetches the native runtime's 3.12.0 archive with its pinned SHA-256. The first
configure then needs network access. For an installed package outside the
standard search paths, pass its prefix through `CMAKE_PREFIX_PATH`.

The entry reuses the shared SHA-256, arena and ExpertStore targets and their
CPU tests, including Linux io_uring recovery, together with ModelRuntime,
the CUDA adapters' SDK stand-in tests, expert transport, TP2 serving, and the
DeepSeek-V4.1 host prefill/session-state tests. Production targets retain
`-Wall -Wextra -Wpedantic -Werror`; no unused-function warning override is
needed. Existing allocation-interposer tests keep their narrow GCC
mismatched-new-delete exception.

Use Debug so the existing assertions remain enabled. The prefill driver test
can take several minutes (about 428 seconds in the review baseline); its
existing CTest timeout is 600 seconds. io_uring acceptance cases report kernel
availability when the environment restricts io_uring; syscall recovery tests
use the existing failure-injection wrappers.

This entry does not build the CUDA package runtime or require CUDA, NCCL,
model weights, or SSH. The native runtime build and hardware gates remain
separate: full dual-node builds and artifact identity checks, frozen bit-exact
checks, prefill/verify/16K correctness, speed comparison, and real Claude Code
sessions still require the scheduled hardware validation window.
