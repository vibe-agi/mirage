# Model adapter experiments

Everything below this directory is model-family-specific validation code (`deepseek_v4`, `deepseek_v41`,
`qwen3_moe`). It is not part of the Mirage Runtime core; each experiment is built only through its own
explicit option in `runtime/CMakeLists.txt` (for example `MIRAGE_BUILD_DEEPSEEK_V41_LAYER0_FFN`).

The generic Runtime owns Block Store activation, Expert Faults, Arena leases, the
device Page Table, package validation, and kernel lookup. A model Adapter owns:

- checkpoint tensor recognition;
- Router semantics;
- Expert operand layout;
- quantization and numerical contract;
- one or more kernel plugins addressed by immutable kernel IDs.

An experiment becomes a supported Adapter only after its package compiler and
kernel plugin validate the generic descriptors and pass resident-reference parity.
