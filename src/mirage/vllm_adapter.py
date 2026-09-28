"""Adapter for vLLM's returned routed-experts numpy payload."""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path

from .errors import MirageError
from .model import Candidate, EventKey, RouteEvent


def decode_response(
    path: Path,
    *,
    request_id: str,
    layers: tuple[int, ...],
    choice_index: int = 0,
    token_start: int = 0,
    token_count: int | None = None,
) -> tuple[RouteEvent, ...]:
    """Decode one non-streaming vLLM response into route events."""
    try:
        response = json.loads(path.read_text())
    except json.JSONDecodeError as exc:
        raise MirageError(f"{path}: invalid response JSON: {exc.msg}") from exc
    return decode_response_object(
        response,
        source=str(path),
        request_id=request_id,
        layers=layers,
        choice_index=choice_index,
        token_start=token_start,
        token_count=token_count,
    )


def decode_response_object(
    response: object,
    *,
    source: str,
    request_id: str,
    layers: tuple[int, ...],
    choice_index: int = 0,
    token_start: int = 0,
    token_count: int | None = None,
) -> tuple[RouteEvent, ...]:
    """Decode one parsed non-streaming vLLM response into route events."""
    try:
        import numpy as np
    except ImportError as exc:
        raise MirageError(
            "vLLM response import requires numpy; install mirage-runtime[vllm]"
        ) from exc

    choices = response.get("choices") if isinstance(response, dict) else None
    if not isinstance(choices, list):
        raise MirageError(f"{source}: response has no choices array")
    choice = next(
        (
            item
            for item in choices
            if isinstance(item, dict) and item.get("index") == choice_index
        ),
        None,
    )
    if choice is None:
        raise MirageError(f"{source}: choice index {choice_index} is absent")
    encoded = choice.get("routed_experts")
    if not isinstance(encoded, str) or not encoded:
        raise MirageError(
            f"{source}: choice has no routed_experts; start vLLM with "
            "--enable-return-routed-experts"
        )
    try:
        payload = base64.b64decode(encoded, validate=True)
        routes = np.load(io.BytesIO(payload), allow_pickle=False)
    except Exception as exc:
        raise MirageError(f"{source}: invalid routed_experts payload: {exc}") from exc
    if routes.ndim != 3 or routes.dtype.kind not in ("i", "u"):
        raise MirageError(
            f"{source}: expected integer [tokens,layers,top_k], got "
            f"shape={routes.shape} dtype={routes.dtype}"
        )
    if not request_id:
        raise MirageError("request_id must be non-empty")
    if token_start < 0 or token_start > routes.shape[0]:
        raise MirageError(f"token_start is outside captured tokens: {token_start}")
    token_stop = routes.shape[0]
    if token_count is not None:
        if token_count <= 0:
            raise MirageError("token_count must be positive")
        token_stop = min(token_start + token_count, token_stop)
    if not layers or min(layers) < 0 or max(layers) >= routes.shape[1]:
        raise MirageError(
            f"layer selection {layers} is outside captured layer count "
            f"{routes.shape[1]}"
        )

    events: list[RouteEvent] = []
    for token_index in range(token_start, token_stop):
        for layer_id in layers:
            expert_ids = tuple(int(value) for value in routes[token_index, layer_id])
            if len(expert_ids) != len(set(expert_ids)):
                raise MirageError(
                    f"{source}: duplicate routed Expert at token={token_index} "
                    f"layer={layer_id}: {expert_ids}"
                )
            top_k = len(expert_ids)
            events.append(
                RouteEvent(
                    key=EventKey(request_id, token_index, layer_id),
                    candidates=tuple(
                        Candidate(expert_id=expert_id, score=float(top_k - rank))
                        for rank, expert_id in enumerate(expert_ids)
                    ),
                    selected_expert_ids=frozenset(expert_ids),
                )
            )
    if not events:
        raise MirageError(f"{source}: selected token range contains no route events")
    return tuple(events)
