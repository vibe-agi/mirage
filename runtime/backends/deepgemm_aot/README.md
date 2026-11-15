# DeepGEMM AOT support

Shared build-time pieces for the offline CUDA AOT bundle publishers of the
DeepSeek-V4/V4.1 and Qwen3 experiments. Nothing here knows a model, projection
shape, Expert layout or Plugin ABI; each caller supplies those policies.

- `tools/aot_freeze_support.py`: fail-closed helpers. It pins git revisions,
  validates DeepGEMM's printed NVCC argv without running it through a shell,
  canonicalizes the NVCC 13 random local-object tags inside ELF `SHT_STRTAB`
  only, and requires a single `sm_120` ELF image without embedded PTX
  (`cuobjdump`). It also writes artifact receipts and publishes a staging
  directory atomically. `tools/test_aot_freeze_support.py` covers it.
- `tests/fakes/cuda.h`: host-only CUDA Driver declarations for host tests
  (`deepseek_v41/layer0_ffn`, `qwen3_moe/dual_node`); production targets use
  the CUDA SDK.
