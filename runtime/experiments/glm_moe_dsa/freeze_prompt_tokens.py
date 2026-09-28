"""Freeze public chat-prompt token IDs with the pinned official tokenizer.

This is an offline, model-Adapter acceptance fixture. It never participates in
Mirage's online Runtime and it never downloads a tokenizer implicitly.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from collections.abc import Mapping
from pathlib import Path

import layer_load_probe as support


class PromptFixtureError(support.ReferenceProbeError):
    """Raised when prompt or tokenizer evidence is not closed."""


def _canonical_sha256(value: object) -> str:
    payload = json.dumps(value, separators=(",", ":"), sort_keys=True).encode()
    return hashlib.sha256(payload).hexdigest()


def _load_prompts(path: Path, expected_count: int) -> list[dict[str, str]]:
    try:
        lines = path.read_text().splitlines()
    except OSError as exc:
        raise PromptFixtureError(f"cannot read public prompts: {exc}") from exc
    records: list[dict[str, str]] = []
    seen: set[str] = set()
    for line_number, line in enumerate(lines, 1):
        if not line.strip():
            raise PromptFixtureError(f"public prompt line {line_number} is empty")
        try:
            value = json.loads(line)
        except json.JSONDecodeError as exc:
            raise PromptFixtureError(
                f"public prompt line {line_number} is invalid JSON"
            ) from exc
        if not isinstance(value, dict) or set(value) != {"request_id", "prompt"}:
            raise PromptFixtureError(
                f"public prompt line {line_number} has an invalid schema"
            )
        request_id = value.get("request_id")
        prompt = value.get("prompt")
        if not isinstance(request_id, str) or not request_id:
            raise PromptFixtureError(f"public prompt line {line_number} has no ID")
        if not isinstance(prompt, str) or not prompt:
            raise PromptFixtureError(
                f"public prompt line {line_number} has no prompt text"
            )
        if request_id in seen:
            raise PromptFixtureError(f"duplicate public prompt ID: {request_id}")
        seen.add(request_id)
        records.append({"request_id": request_id, "prompt": prompt})
    if len(records) != expected_count:
        raise PromptFixtureError(
            f"expected {expected_count} public prompts, found {len(records)}"
        )
    return records


def _token_ids(value: object) -> tuple[list[int], list[int] | None]:
    attention_mask: object = None
    if isinstance(value, Mapping):
        if "input_ids" not in value:
            raise PromptFixtureError("tokenizer result has no input_ids")
        attention_mask = value.get("attention_mask")
        value = value["input_ids"]
    if not isinstance(value, list) or any(
        isinstance(item, bool) or not isinstance(item, int) for item in value
    ):
        raise PromptFixtureError("tokenizer input_ids are not an integer array")
    if not value:
        raise PromptFixtureError("tokenizer produced an empty prompt")
    mask: list[int] | None = None
    if attention_mask is not None:
        if not isinstance(attention_mask, list) or any(
            isinstance(item, bool) or item != 1 for item in attention_mask
        ):
            raise PromptFixtureError("tokenizer attention_mask is not all ones")
        if len(attention_mask) != len(value):
            raise PromptFixtureError("tokenizer attention_mask length differs")
        mask = attention_mask
    return value, mask


def _encode_prompt(
    tokenizer: object,
    prompt: str,
    *,
    reasoning_effort: str,
    model_vocab_size: int,
) -> dict[str, object]:
    messages = [{"role": "user", "content": prompt}]
    options = {
        "add_generation_prompt": True,
        "reasoning_effort": reasoning_effort,
    }
    rendered = tokenizer.apply_chat_template(  # type: ignore[attr-defined]
        messages, tokenize=False, **options
    )
    if not isinstance(rendered, str) or not rendered:
        raise PromptFixtureError("chat template did not render text")
    encoded = tokenizer.apply_chat_template(  # type: ignore[attr-defined]
        messages, tokenize=True, **options
    )
    ids, attention_mask = _token_ids(encoded)
    round_trip = tokenizer.encode(  # type: ignore[attr-defined]
        rendered, add_special_tokens=False
    )
    if round_trip != ids:
        raise PromptFixtureError("rendered chat template does not re-encode exactly")
    if min(ids) < 0 or max(ids) >= model_vocab_size:
        raise PromptFixtureError("prompt token ID is outside the model vocabulary")
    return {
        "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
        "rendered_chat_sha256": hashlib.sha256(rendered.encode()).hexdigest(),
        "token_count": len(ids),
        "token_ids": ids,
        "attention_mask_all_ones": attention_mask is None
        or attention_mask == [1] * len(ids),
    }


def _atomic_json(path: Path, value: dict[str, object]) -> None:
    payload = (json.dumps(value, indent=2, sort_keys=True) + "\n").encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
        temporary = Path(stream.name)
    temporary.replace(path)


def run(
    model_root: Path,
    prompts_path: Path,
    output: Path,
    expected_count: int,
    reasoning_effort: str,
    model_id: str,
    revision: str,
    expected_config_sha256: str,
    expected_tokenizer_sha256: str,
    expected_tokenizer_config_sha256: str,
    expected_chat_template_sha256: str,
) -> dict[str, object]:
    model_root = model_root.resolve(strict=True)
    support._validate_identity(model_id, revision)
    expected_files = {
        "config.json": expected_config_sha256,
        "tokenizer.json": expected_tokenizer_sha256,
        "tokenizer_config.json": expected_tokenizer_config_sha256,
        "chat_template.jinja": expected_chat_template_sha256,
    }
    for name, digest in expected_files.items():
        support._validate_sha256(digest, f"expected {name} hash")
        if support._file_sha256(model_root / name) != digest:
            raise PromptFixtureError(f"{name} differs from the snapshot receipt")

    config = support._load_object(model_root / "config.json", "Target config")
    text = support._validate_target(config, 0)
    model_vocab_size = support._positive_int(text.get("vocab_size"), "vocab_size")
    maximum_positions = support._positive_int(
        text.get("max_position_embeddings"), "max_position_embeddings"
    )
    prompts = _load_prompts(prompts_path, expected_count)

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        model_root, local_files_only=True, trust_remote_code=False
    )
    if tokenizer.model_max_length != maximum_positions:
        raise PromptFixtureError("tokenizer and model maximum positions differ")
    tokenizer_vocab_size = len(tokenizer)
    if tokenizer_vocab_size <= 0 or tokenizer_vocab_size > model_vocab_size:
        raise PromptFixtureError("tokenizer vocabulary is incompatible with the model")

    fixtures = []
    for prompt in prompts:
        fixtures.append(
            {
                "request_id": prompt["request_id"],
                **_encode_prompt(
                    tokenizer,
                    prompt["prompt"],
                    reasoning_effort=reasoning_effort,
                    model_vocab_size=model_vocab_size,
                ),
            }
        )
    receipt: dict[str, object] = {
        "schema_version": 1,
        "kind": "glm-moe-dsa-public-prompt-token-fixtures",
        "status": "pass",
        "target": {
            "model_id": model_id,
            "revision": revision,
            "source": f"hf://{model_id}@{revision}",
            "config_sha256": expected_config_sha256,
        },
        "tokenizer": {
            "implementation_class": type(tokenizer).__name__,
            "tokenizer_vocab_size": tokenizer_vocab_size,
            "model_vocab_size": model_vocab_size,
            "model_max_length": tokenizer.model_max_length,
            "files": {
                name: {"sha256": digest}
                for name, digest in sorted(expected_files.items())
                if name != "config.json"
            },
            "chat_template_options": {
                "add_generation_prompt": True,
                "reasoning_effort": reasoning_effort,
            },
        },
        "prompt_manifest_sha256": support._file_sha256(prompts_path),
        "fixtures": fixtures,
    }
    receipt["fixture_set_sha256"] = _canonical_sha256(
        {
            "target": receipt["target"],
            "tokenizer": receipt["tokenizer"],
            "prompt_manifest_sha256": receipt["prompt_manifest_sha256"],
            "fixtures": fixtures,
        }
    )
    _atomic_json(output, receipt)
    return receipt


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--prompts", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-count", type=int, default=8)
    parser.add_argument(
        "--reasoning-effort", choices=("low", "high", "max"), default="max"
    )
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--expected-config-sha256", required=True)
    parser.add_argument("--expected-tokenizer-sha256", required=True)
    parser.add_argument("--expected-tokenizer-config-sha256", required=True)
    parser.add_argument("--expected-chat-template-sha256", required=True)
    args = parser.parse_args()
    if args.expected_count <= 0:
        parser.error("--expected-count must be positive")
    try:
        receipt = run(
            args.model,
            args.prompts,
            args.output,
            args.expected_count,
            args.reasoning_effort,
            args.model_id,
            args.revision,
            args.expected_config_sha256,
            args.expected_tokenizer_sha256,
            args.expected_tokenizer_config_sha256,
            args.expected_chat_template_sha256,
        )
    except support.ReferenceProbeError as exc:
        parser.error(str(exc))
    print(
        f"fixtures={len(receipt['fixtures'])} "
        f"fixture_set_sha256={receipt['fixture_set_sha256']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
