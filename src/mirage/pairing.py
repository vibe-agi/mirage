"""Strict event pairing shared by mapping and simulation."""

from __future__ import annotations

import hashlib
from collections.abc import Iterable

from .errors import MirageError
from .model import RouteEvent


def request_fingerprint(request_id: str) -> str:
    payload = f"mirage-request-v1\0{request_id}".encode()
    return hashlib.sha256(payload).hexdigest()


def join_events(
    proxy_events: Iterable[RouteEvent], target_events: Iterable[RouteEvent]
) -> tuple[tuple[RouteEvent, RouteEvent], ...]:
    proxy_events = tuple(proxy_events)
    target_events = tuple(target_events)
    proxy = {event.key: event for event in proxy_events}
    target = {event.key: event for event in target_events}
    if len(proxy) != len(proxy_events):
        raise MirageError("proxy events contain duplicate keys")
    if len(target) != len(target_events):
        raise MirageError("target events contain duplicate keys")
    if proxy.keys() != target.keys():
        missing_target = sorted(proxy.keys() - target.keys())[:3]
        missing_proxy = sorted(target.keys() - proxy.keys())[:3]
        raise MirageError(
            "proxy/target event keys differ: "
            f"missing_target={missing_target}, missing_proxy={missing_proxy}"
        )
    return tuple((proxy[key], target[key]) for key in sorted(proxy))
