# Mirage model-server protocol provenance

This service links the published MIT-licensed Rust crates
`deepseek-recipe = 0.1.0` and `deepseek-recipe-encoding = 0.1.0`. Their upstream
repository is `deepseek-ai/deepseek-recipe`; the implementation and server
example were reviewed at revision
`8cadfede7063c896b944e7bae05daa3549ae97ea`.

Mirage does not copy the upstream server or prompt templates. Cargo resolves the
exact published crates through `Cargo.lock`; the original license is retained
in `licenses/deepseek-recipe-MIT.txt`. The built-in DeepSeek V4.1 frontend uses
the upstream request conversion, token encoding, incremental decoding and
tool-call parser. The generic model server and token-in/token-out backend do not
contain DeepSeek prompt, tokenizer, vocabulary or parser behavior.
