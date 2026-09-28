"""Advance candidate continuations from an official sequence receipt.

The sequence reference verifies a candidate continuation only up to its first
divergence.  This tool writes the next schema-v1 candidate fixture from each
receipt's conservative recommendation: retain the verified prefix, then append
exactly one authoritative Target token.  Repeated reference/advance rounds
therefore converge without treating logits conditioned on a bad suffix as a
valid autoregressive continuation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path


class CandidateAdvanceError(ValueError):
    pass


def _token_ids(value: object, label: str) -> list[int]:
    if not isinstance(value, list) or not all(
        isinstance(item, int) and not isinstance(item, bool) and item >= 0
        for item in value
    ):
        raise CandidateAdvanceError(
            f"{label} must be an array of non-negative integer token IDs"
        )
    return value


def advance(receipt: object) -> dict[str, object]:
    if not isinstance(receipt, dict) or receipt.get("schema_version") != 1:
        raise CandidateAdvanceError("reference receipt must use schema_version 1")
    if receipt.get("probe") != "glm5next-layer-streamed-sequence-reference":
        raise CandidateAdvanceError("unexpected reference probe")
    if receipt.get("status") != "pass":
        raise CandidateAdvanceError("reference receipt is not complete")
    final = receipt.get("final")
    if not isinstance(final, dict):
        raise CandidateAdvanceError("reference receipt has no final result")
    rows = final.get("sequences")
    if not isinstance(rows, list) or not rows:
        raise CandidateAdvanceError("reference receipt has no sequence results")

    sequences: list[dict[str, object]] = []
    seen: set[str] = set()
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            raise CandidateAdvanceError(f"final.sequences[{index}] is not an object")
        request_id = row.get("request_id")
        if not isinstance(request_id, str) or not request_id:
            raise CandidateAdvanceError(f"final.sequences[{index}] has no request_id")
        if request_id in seen:
            raise CandidateAdvanceError(f"duplicate request_id: {request_id}")
        seen.add(request_id)
        current = _token_ids(
            row.get("candidate_continuation_token_ids"),
            f"{request_id}.candidate_continuation_token_ids",
        )
        verdict = row.get("teacher_forced")
        if not isinstance(verdict, dict):
            raise CandidateAdvanceError(f"{request_id} has no teacher-forced verdict")
        recommended = _token_ids(
            verdict.get("recommended_continuation_token_ids"),
            f"{request_id}.recommended_continuation_token_ids",
        )
        max_new_tokens = verdict.get("max_new_tokens")
        if (
            isinstance(max_new_tokens, bool)
            or not isinstance(max_new_tokens, int)
            or max_new_tokens <= 0
            or len(recommended) > max_new_tokens
        ):
            raise CandidateAdvanceError(
                f"{request_id} recommendation exceeds max_new_tokens"
            )
        verified = verdict.get("verified_candidate_prefix_tokens")
        if (
            isinstance(verified, bool)
            or not isinstance(verified, int)
            or not 0 <= verified <= len(current)
        ):
            raise CandidateAdvanceError(
                f"{request_id} has invalid verified candidate prefix"
            )
        expected_prefix = current[:verified]
        if recommended[:verified] != expected_prefix:
            raise CandidateAdvanceError(
                f"{request_id} recommendation changed its verified prefix"
            )
        generation_complete = verdict.get("generation_complete")
        if not isinstance(generation_complete, bool):
            raise CandidateAdvanceError(
                f"{request_id}.generation_complete must be boolean"
            )
        expected_growth = 0 if generation_complete else 1
        if len(recommended) != verified + expected_growth:
            raise CandidateAdvanceError(
                f"{request_id} recommendation must advance exactly one token"
            )
        sequences.append(
            {
                "request_id": request_id,
                "continuation_token_ids": recommended,
            }
        )
    return {
        "schema_version": 1,
        "name": "full-model-r0-official-candidate-continuations",
        "all_generations_complete": bool(final.get("all_generations_complete")),
        "sequences": sequences,
    }


def _load(path: Path) -> object:
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise CandidateAdvanceError(f"cannot read reference receipt: {path}") from exc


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
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        source = args.reference.resolve(strict=True)
        result = advance(_load(source))
        result["source_reference_sha256"] = hashlib.sha256(
            source.read_bytes()
        ).hexdigest()
        _write_atomic(args.output, result)
    except CandidateAdvanceError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
