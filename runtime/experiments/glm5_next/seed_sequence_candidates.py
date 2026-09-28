#!/usr/bin/env python3
"""Seed untrusted continuations through an OpenAI-compatible completion API.

This helper reduces the number of expensive official-FP8 sequence sweeps.  It
submits the already frozen prompt token IDs, requires the server to echo those
IDs exactly, and writes only candidate continuations.  The result has no
acceptance authority: ``sequence_reference.py`` must teacher-force and verify
every transition with the pinned Target implementation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
import urllib.error
import urllib.request
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Callable


class CandidateSeedError(ValueError):
    """Raised when a prompt fixture or completion response is not exact."""


@dataclass(frozen=True)
class PromptSpec:
    request_id: str
    token_ids: tuple[int, ...]
    max_new_tokens: int


@dataclass(frozen=True)
class SeedRequest:
    prompt: PromptSpec
    prefix: tuple[int, ...]

    @property
    def input_token_ids(self) -> tuple[int, ...]:
        return self.prompt.token_ids + self.prefix

    @property
    def remaining_tokens(self) -> int:
        return self.prompt.max_new_tokens - len(self.prefix)


PostJson = Callable[[str, dict[str, object], float], object]


def _token_ids(value: object, label: str, *, allow_empty: bool = False) -> tuple[int, ...]:
    if not isinstance(value, list) or (not value and not allow_empty):
        qualifier = "a token-ID array" if allow_empty else "a non-empty token-ID array"
        raise CandidateSeedError(f"{label} must be {qualifier}")
    if not all(
        isinstance(item, int) and not isinstance(item, bool) and item >= 0
        for item in value
    ):
        raise CandidateSeedError(f"{label} contains an invalid token ID")
    return tuple(value)


def _prompt_specs(fixture: object) -> tuple[PromptSpec, ...]:
    if not isinstance(fixture, dict) or fixture.get("schema_version") != 1:
        raise CandidateSeedError("prompt fixture must use schema_version 1")
    sequence_limit = fixture.get("sequence_limit")
    if (
        isinstance(sequence_limit, bool)
        or not isinstance(sequence_limit, int)
        or sequence_limit <= 0
    ):
        raise CandidateSeedError("prompt fixture has an invalid sequence_limit")
    rows = fixture.get("prompts")
    if not isinstance(rows, list) or not rows:
        raise CandidateSeedError("prompt fixture must contain prompts")

    specs: list[PromptSpec] = []
    seen: set[str] = set()
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            raise CandidateSeedError(f"prompts[{index}] must be an object")
        request_id = row.get("request_id")
        if not isinstance(request_id, str) or not request_id:
            raise CandidateSeedError(f"prompts[{index}] has no request_id")
        if request_id in seen:
            raise CandidateSeedError(f"duplicate request_id: {request_id}")
        seen.add(request_id)
        token_ids = _token_ids(row.get("input_token_ids"), f"{request_id}.input")
        if row.get("input_tokens") != len(token_ids):
            raise CandidateSeedError(f"{request_id}.input_tokens does not match IDs")
        max_new_tokens = row.get("max_new_tokens")
        if (
            isinstance(max_new_tokens, bool)
            or not isinstance(max_new_tokens, int)
            or max_new_tokens <= 0
            or len(token_ids) + max_new_tokens > sequence_limit
        ):
            raise CandidateSeedError(
                f"{request_id} generation does not fit sequence_limit"
            )
        specs.append(PromptSpec(request_id, token_ids, max_new_tokens))
    return tuple(specs)


def _prefix_map(
    value: object | None, specs: tuple[PromptSpec, ...]
) -> dict[str, tuple[int, ...]]:
    if value is None:
        return {spec.request_id: () for spec in specs}
    if not isinstance(value, dict) or value.get("schema_version") != 1:
        raise CandidateSeedError("prefix fixture must use schema_version 1")
    rows = value.get("sequences")
    if not isinstance(rows, list):
        raise CandidateSeedError("prefix fixture must contain sequences")
    prefixes: dict[str, tuple[int, ...]] = {}
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            raise CandidateSeedError(f"prefix sequences[{index}] must be an object")
        request_id = row.get("request_id")
        if not isinstance(request_id, str) or not request_id:
            raise CandidateSeedError(f"prefix sequences[{index}] has no request_id")
        if request_id in prefixes:
            raise CandidateSeedError(f"duplicate prefix request_id: {request_id}")
        prefixes[request_id] = _token_ids(
            row.get("continuation_token_ids"),
            f"prefix {request_id}.continuation",
            allow_empty=True,
        )
    expected = {spec.request_id for spec in specs}
    if set(prefixes) != expected:
        raise CandidateSeedError("prefix request IDs must exactly match prompt fixture")
    for spec in specs:
        if len(prefixes[spec.request_id]) > spec.max_new_tokens:
            raise CandidateSeedError(f"{spec.request_id} prefix exceeds max_new_tokens")
    return prefixes


def _post_json(url: str, payload: dict[str, object], timeout: float) -> object:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload, separators=(",", ":")).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    last_error: Exception | None = None
    for attempt in range(3):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return json.loads(response.read())
        except json.JSONDecodeError as exc:
            raise CandidateSeedError(f"completion API returned invalid JSON: {exc}") from exc
        except urllib.error.HTTPError as exc:
            detail = exc.read(2048).decode(errors="replace")
            raise CandidateSeedError(f"completion API HTTP {exc.code}: {detail}") from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_error = exc
            if attempt < 2:
                time.sleep(0.5 * (2**attempt))
    raise CandidateSeedError(f"completion API failed after retries: {last_error}")


def _response_tokens(
    response: object,
    requests: tuple[SeedRequest, ...],
) -> dict[str, list[int]]:
    if not isinstance(response, dict):
        raise CandidateSeedError("completion response must be an object")
    choices = response.get("choices")
    if not isinstance(choices, list) or len(choices) != len(requests):
        raise CandidateSeedError("completion response has the wrong choice count")
    by_index: dict[int, dict[str, object]] = {}
    for row in choices:
        if not isinstance(row, dict):
            raise CandidateSeedError("completion choice must be an object")
        index = row.get("index")
        if (
            isinstance(index, bool)
            or not isinstance(index, int)
            or not 0 <= index < len(requests)
            or index in by_index
        ):
            raise CandidateSeedError("completion response has an invalid choice index")
        by_index[index] = row

    result: dict[str, list[int]] = {}
    for index, request in enumerate(requests):
        spec = request.prompt
        row = by_index.get(index)
        if row is None:
            raise CandidateSeedError(f"missing completion choice {index}")
        echoed = _token_ids(row.get("prompt_token_ids"), f"{spec.request_id}.prompt")
        if echoed != request.input_token_ids:
            raise CandidateSeedError(
                f"{spec.request_id} prompt token IDs changed in transit"
            )
        generated = _token_ids(
            row.get("token_ids"), f"{spec.request_id}.completion", allow_empty=True
        )
        if len(generated) != request.remaining_tokens:
            raise CandidateSeedError(
                f"{spec.request_id} returned {len(generated)} of "
                f"{request.remaining_tokens} requested tokens"
            )
        result[spec.request_id] = list(generated)
    return result


def seed_candidates(
    fixture: object,
    *,
    endpoint: str,
    model: str,
    timeout: float,
    prefixes: object | None = None,
    post_json: PostJson = _post_json,
) -> dict[str, object]:
    if not endpoint.startswith(("http://", "https://")):
        raise CandidateSeedError("endpoint must use http:// or https://")
    if not model:
        raise CandidateSeedError("model must be non-empty")
    if timeout <= 0:
        raise CandidateSeedError("timeout must be positive")
    specs = _prompt_specs(fixture)
    prefix_by_id = _prefix_map(prefixes, specs)
    requests = tuple(
        SeedRequest(spec, prefix_by_id[spec.request_id]) for spec in specs
    )
    groups: dict[int, list[SeedRequest]] = defaultdict(list)
    generated: dict[str, list[int]] = {}
    for request in requests:
        if request.remaining_tokens == 0:
            generated[request.prompt.request_id] = []
            continue
        groups[request.remaining_tokens].append(request)
    url = endpoint.rstrip("/") + "/v1/completions"
    for remaining_tokens in sorted(groups):
        group = tuple(groups[remaining_tokens])
        response = post_json(
            url,
            {
                "model": model,
                "prompt": [list(request.input_token_ids) for request in group],
                "max_tokens": remaining_tokens,
                "temperature": 0,
                "seed": 0,
                "stream": False,
                "ignore_eos": True,
                "return_token_ids": True,
            },
            timeout,
        )
        generated.update(_response_tokens(response, group))

    return {
        "schema_version": 1,
        "name": "full-model-r0-untrusted-seeded-candidate-continuations",
        "acceptance_authority": False,
        "source": "openai-compatible-completion-seed",
        "model": model,
        "sampling": {
            "temperature": 0,
            "seed": 0,
            "ignore_eos": True,
        },
        "sequences": [
            {
                "request_id": spec.request_id,
                "continuation_token_ids": [
                    *prefix_by_id[spec.request_id],
                    *generated[spec.request_id],
                ],
            }
            for spec in specs
        ],
    }


def _write_atomic(path: Path, value: dict[str, object]) -> None:
    payload = json.dumps(value, indent=2, sort_keys=True) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("w") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)
    descriptor = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt-fixture", type=Path, required=True)
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--timeout", type=float, default=900.0)
    parser.add_argument("--prefix-candidates", type=Path)
    args = parser.parse_args()
    try:
        source = args.prompt_fixture.resolve(strict=True)
        fixture = json.loads(source.read_text())
        prefix_source = (
            args.prefix_candidates.resolve(strict=True)
            if args.prefix_candidates is not None
            else None
        )
        prefixes = json.loads(prefix_source.read_text()) if prefix_source else None
        result = seed_candidates(
            fixture,
            endpoint=args.endpoint,
            model=args.model,
            timeout=args.timeout,
            prefixes=prefixes,
        )
        result["prompt_fixture_sha256"] = hashlib.sha256(source.read_bytes()).hexdigest()
        if prefix_source is not None:
            result["prefix_candidates_sha256"] = hashlib.sha256(
                prefix_source.read_bytes()
            ).hexdigest()
        _write_atomic(args.output, result)
    except (CandidateSeedError, OSError, json.JSONDecodeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
