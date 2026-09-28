#!/usr/bin/env bash
# Main-only offline native-library build. /source, /offline, /toolchain are
# frozen/read-only; /work is fresh. Run in a network-disabled aarch64 container.
set -eu
test "$(uname -m)" = aarch64
test ! -e /work/text-target
test ! -e /work/cargo-home
export PATH=/toolchain/bin:$PATH
export CARGO_HOME=/work/cargo-home CARGO_TARGET_DIR=/work/text-target
export CARGO_BUILD_JOBS=4 CC=gcc CXX=g++
export RUSTONIG_SYSTEM_LIBONIG=0 RUSTONIG_DYNAMIC_LIBONIG=0 RUSTONIG_STATIC_LIBONIG=1
unset RUSTC_WRAPPER RUSTC_WORKSPACE_WRAPPER RUSTFLAGS CARGO_ENCODED_RUSTFLAGS
rustc -Vv
cargo -V
gcc --version
g++ --version
vendor=(
  --config 'source.crates-io.replace-with="mirage-vendor"'
  --config 'source.mirage-vendor.directory="/offline/vendor"'
)
common=(
  --locked --offline --release --target aarch64-unknown-linux-gnu
  --manifest-path /source/runtime/modules/text_frontend/Cargo.toml
)
cargo "${vendor[@]}" build "${common[@]}"
cargo "${vendor[@]}" test "${common[@]}" --test ffi_contract
# Record the actual linker contract instead of guessing Linux system libs.
cargo "${vendor[@]}" rustc "${common[@]}" --lib -- --print native-static-libs
sha256sum /work/text-target/aarch64-unknown-linux-gnu/release/libmirage_text_frontend.a
