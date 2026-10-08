# Pinned NVFP4 source authority

These are the exact historical Task 1 metadata authority bytes for the public
Hugging Face model `nvidia/DeepSeek-V4.1-Flash-NVFP4` at immutable revision
`3431dde3247c13b5957f682b1e3c6fcae2566079`. They were recovered from the Spark
Task 1 audit workspace and copied unchanged after verifying the SHA-256 pins
already compiled into `../acquire.py`.

`source-tree.json` records the public upstream tree, including all 48 weight
shards' LFS object identities and sizes. `source-metadata/receipt.json` records
the upstream metadata file identities and the 48 audited shard header hashes.
`task-1-controller-provenance.json` is the controller's audit summary. Both
receipts explicitly report that weight payloads have **not** been verified.

The acquisition and package-build paths load this tracked directory relative
to the acquisition module, independent of the working directory. They verify
these exact digests before trusting the metadata or validating a Task 2 gate:

| File | SHA-256 |
| --- | --- |
| `task-1-controller-provenance.json` | `f0ae0a4369fb0c34cc7b0d6b3611b93046b1ad7482683ad7c30f0c77a2548f52` |
| `source-tree.json` | `16d2224dbac7ac078d29d1afe501597e80aa5939437afb8a6cd9b48514b0892d` |
| `source-metadata/receipt.json` | `5917ac641a9a36e464b385e29ee862739468b30a189bb95781eddc2b9d87f0ab` |

This is metadata-only authority. It contains no model weight payloads and does
not qualify full model acquisition, a release build, GPU execution, or model
performance. Acquisition still requires the separately recorded, authority-bound
Task 2 gate and verifies downloaded source files against the existing pins.

The package contract tests use the separately tracked
`tests/fixtures/model_metadata/deepseek-v41-nvfp4-source/kernel-layout.synthetic.json`
fixture for offline CPU layout admission and packing. That synthetic fixture
is not a GPU attestation and is not part of this source authority.
