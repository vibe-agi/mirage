"""Narrow compatibility patches for Mirage route capture on vLLM."""

from __future__ import annotations

from pathlib import Path

from .errors import MirageError

_MARKER = "MIRAGE-GLM5-ROUTE-GROUP"
_OLD_IMPORT = "from vllm.v1.kv_cache_interface import FullAttentionSpec, KVCacheConfig"
_NEW_IMPORT = """from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    UniformTypeKVCacheSpecs,
)"""
_OLD_FUNCTION = '''def get_routed_experts_attn_gid(kv_cache_config: KVCacheConfig) -> int:
    """Return the full-attention KV cache group used for routed experts."""
    for gid, group in enumerate(kv_cache_config.kv_cache_groups):
        if isinstance(group.kv_cache_spec, FullAttentionSpec):
            return gid
    raise ValueError("Routed-experts capture requires a full-attention KV cache group.")
'''
_NEW_FUNCTION = '''def _mirage_contains_full_attention(spec: object) -> bool:
    # MIRAGE-GLM5-ROUTE-GROUP: GLM5 wraps MLA specs in one uniform group.
    if isinstance(spec, FullAttentionSpec):
        return True
    if isinstance(spec, UniformTypeKVCacheSpecs):
        return any(
            isinstance(inner, FullAttentionSpec)
            for inner in spec.kv_cache_specs.values()
        )
    return False


def get_routed_experts_attn_gid(kv_cache_config: KVCacheConfig) -> int:
    """Return the full-attention-compatible KV group used for route slots."""
    for gid, group in enumerate(kv_cache_config.kv_cache_groups):
        if _mirage_contains_full_attention(group.kv_cache_spec):
            return gid
    kinds = [
        type(group.kv_cache_spec).__name__
        for group in kv_cache_config.kv_cache_groups
    ]
    raise ValueError(
        "Routed-experts capture requires a full-attention-compatible KV cache "
        f"group, got {kinds}."
    )
'''


def patch_routed_experts_capturer(path: Path) -> str:
    """Patch one known vLLM capturer source, failing closed on source drift."""
    source = path.read_text()
    if _MARKER in source:
        return "already_patched"
    if source.count(_OLD_IMPORT) != 1:
        raise MirageError("vLLM capturer import anchor is absent or ambiguous")
    if source.count(_OLD_FUNCTION) != 1:
        raise MirageError("vLLM capturer function anchor is absent or ambiguous")
    patched = source.replace(_OLD_IMPORT, _NEW_IMPORT).replace(
        _OLD_FUNCTION, _NEW_FUNCTION
    )
    compile(patched, str(path), "exec")
    path.write_text(patched)
    return "patched"
