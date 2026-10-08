# Original Engram hash literal fixture

These ten binary files (522,275 bytes) and the original receipt are copied
verbatim from the controller-recovered `native-engram-hash/oracle` package.
Every artifact SHA/size matches `receipt.json`. Receipt SHA-256:
`2c882d2594248377a89643773a6b257d32bddf803b80ab2f5d017a1c96433536`.

The receipt attributes the original oracle to DeepSeek-V4.1-Flash commit
`dba1be0a40aa45a94ad051997016db3960a90277` and pins the source/tokenizer identities.
The upstream DeepSeek MIT text is preserved in
[DeepSeek-MIT.txt](../../../runtime/backends/deepseek_v41_ffn/aot/licenses/DeepSeek-MIT.txt).
No new expected hash vectors were generated for this fixture. There are two
original calls: start/count 0/8 then 8/3, pad 2, with a mask barrier during prefill
and an all-ones decode mask over the persistent cache. Both layers and all 24
hash columns are covered. These literal inputs/outputs are a bounded kernel
fixture, not model weights or a served-model qualification record.

`engram_hash_fixture.hpp` validates all file bytes before a driver operation.
The source-only `mirage_deepseek_v41_engram_hash_driver_test` then exercises the
exact embedded cubin and names. CPU integrity checks do not establish actual
GPU loading, ABI correctness or numerical execution; those runs belong to the
controller and must bind the exact build artifacts.
