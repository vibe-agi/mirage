# Model adapter experiments

The [Kimi K3.1 JANGT probe](kimi_k31/README.md) checks one MoE block against real
weights on CPU, one GB10 or four GB10s connected by a RoCE ring. It builds with a local Makefile.

This directory contains model-specific validation code. See each experiment for its build instructions.
Some use an explicit option in `runtime/CMakeLists.txt`, such as `MIRAGE_BUILD_DEEPSEEK_V41_LAYER0_FFN`.

The generic Runtime owns Block Store activation, Expert Faults, Arena leases, the
device Page Table, package validation, and kernel lookup. A model Adapter owns:

- checkpoint tensor recognition;
- Router semantics;
- Expert operand layout;
- quantization and numerical contract;
- one or more kernel plugins addressed by immutable kernel IDs.

An experiment becomes a supported Adapter only after its package compiler and
kernel plugin validate the generic descriptors and pass resident-reference parity.
