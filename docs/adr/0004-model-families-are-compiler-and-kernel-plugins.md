---
status: accepted
---

# Model families are compiler Adapters and kernel Plugins

The Mirage Runtime will never branch on GLM, DeepSeek, or another model family.
Model-specific tensor recognition and numerical semantics belong to an Offline
Compiler Model Adapter; model-specific CUDA belongs to a versioned Kernel Plugin.
Execution Packages connect them to the generic Runtime through immutable Package
Kernel Descriptors. GLM is the first acceptance family, not the engine's
architecture.

The original GLM-5.3-Flash fixture remains the historical bring-up and regression
fixture. The owner subsequently selected the official full-size 753B
`zai-org/GLM-5.3` FP8 checkpoint as the first complete-execution acceptance
Target and `zai-org/GLM-5.3-BF16` as the high-precision capacity Target. Neither
the Flash graph nor a third-party EXL3 checkpoint can close full-model
acceptance.

## Consequences

- Block Store, Expert Fault, Arena, Page Table, Local Binding, scheduling, and
  transport contain no model-family constants or names.
- Unknown Adapter, kernel ID, dtype combination, shape, quantization, or target SM
  fails closed during Build or package activation.
- Model experiments are disabled in the default Runtime build and graduate only
  after descriptor validation and resident-reference parity.
- Storage, compute, accumulation, and scoring dtypes are separate package facts;
  no one dtype is inferred from another.
