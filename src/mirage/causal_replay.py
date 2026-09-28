"""Offline retention accounting from actual demands, never native execution."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

from .errors import MirageError
from .model import EventKey, ExpertKey, ExpertLayout, RouteEvent


@dataclass
class _LayerHistory:
    events: int = 0
    opportunities: float = 0.0
    activations: dict[ExpertKey, float] = field(default_factory=dict)

    def observe(self, demand: list[ExpertKey], decay: float) -> dict:
        before = self.events
        prior_mass = self.opportunities
        for key in self.activations:
            self.activations[key] *= decay
        for key in demand:
            self.activations[key] = self.activations.get(key, 0.0) + 1.0
        self.opportunities = decay * self.opportunities + 1.0
        self.events += 1
        return {
            "layer_events_before": before,
            "layer_events_after": self.events,
            "decayed_opportunities_before": prior_mass,
            "decayed_opportunities_after": self.opportunities,
        }


def _keys(experts: Iterable[ExpertKey]) -> list[dict[str, int]]:
    return [{"layer_id": key.layer_id, "expert_id": key.expert_id} for key in experts]


def _integer(value: object, label: str, *, positive: bool = False) -> int:
    if type(value) is not int or value < (1 if positive else 0):
        raise MirageError(
            f"{label} must be a {'positive' if positive else 'non-negative'} integer"
        )
    return value


def _label(value: object, label: str, *, allow_empty: bool = False) -> str:
    if (
        type(value) is not str
        or "\0" in value
        or (not allow_empty and not value.strip())
    ):
        raise MirageError(
            f"{label} must be a {'possibly empty' if allow_empty else 'non-empty'} string without NUL"
        )
    return value


def _expert(value: object, label: str) -> ExpertKey:
    if not isinstance(value, ExpertKey):
        raise MirageError(f"{label} must be an ExpertKey")
    return ExpertKey(
        _integer(value.layer_id, label + " layer_id"),
        _integer(value.expert_id, label + " expert_id"),
    )


def _layout(layout: ExpertLayout) -> tuple[dict[ExpertKey, int], dict[str, str]]:
    if not isinstance(layout, ExpertLayout) or not isinstance(
        layout.resident_bytes, Mapping
    ):
        raise MirageError(
            "layout must be an ExpertLayout with a resident_bytes mapping"
        )
    sizes = {}
    for key, size in layout.resident_bytes.items():
        key = _expert(key, "layout key")
        if key in sizes:
            raise MirageError("layout contains a duplicate ExpertKey")
        sizes[key] = _integer(size, "layout resident_bytes", positive=True)
    identity = {
        name: _label(getattr(layout, name), "layout " + name, allow_empty=True)
        for name in ("target_id", "target_sha256", "proxy_id", "proxy_sha256")
    }
    return sizes, identity


def _initial(
    experts: Iterable[ExpertKey], sizes: dict[ExpertKey, int]
) -> tuple[ExpertKey, ...]:
    try:
        iterator = iter(experts)
    except TypeError as error:
        raise MirageError(
            "initial_resident must be an iterable of ExpertKey values"
        ) from error
    result = set()
    for value in iterator:
        key = _expert(value, "initial_resident key")
        if key in result:
            raise MirageError("initial_resident contains a duplicate ExpertKey")
        if key not in sizes:
            raise MirageError("initial_resident contains an undeclared ExpertKey")
        result.add(key)
    return tuple(sorted(result))


def _demand(event: RouteEvent, sizes: dict[ExpertKey, int]) -> list[ExpertKey]:
    if not isinstance(event, RouteEvent) or not isinstance(event.key, EventKey):
        raise MirageError("events must contain RouteEvent values with EventKey keys")
    _label(event.key.request_id, "request_id")
    _integer(event.key.token_index, "token_index")
    _integer(event.key.layer_id, "layer_id")
    if (
        not isinstance(event.selected_expert_ids, frozenset)
        or not event.selected_expert_ids
    ):
        raise MirageError(
            "selected_expert_ids must be a non-empty frozenset Demand Set"
        )
    demand = []
    for value in event.selected_expert_ids:
        key = ExpertKey(event.key.layer_id, _integer(value, "selected expert_id"))
        if key not in sizes:
            raise MirageError("Demand Set contains an undeclared ExpertKey")
        demand.append(key)
    # Candidate ranks/scores are not read or used, including for validation.
    return sorted(demand)


def replay_retention(
    events: Iterable[RouteEvent],
    layout: ExpertLayout,
    *,
    capacity_bytes: int,
    policy: str = "lru",
    decay: float = 0.99,
    initial_resident: Iterable[ExpertKey] = (),
    reset_cache_between_requests: bool = True,
    trace_scope: str,
) -> dict:
    """Replay actual Demand Sets in supplied order without reading any weights.

    Each missing Expert costs its declared ``layout.resident_bytes`` once; this
    is modeled direct-block read accounting, not measured storage traffic or
    time. The byte-capacity model does not simulate native fixed slots, Loading,
    asynchronous I/O, or prefetch. Candidate ranks and scores are never consumed.

    Requests must be contiguous and their (token_index, layer_id) positions must
    strictly increase. All current hits are protected before eviction. LRU
    touches sorted hits before sorted misses, matching the relative order of a
    synchronous native acquire. Initial residents have equal age and their
    unknown preparation cost is excluded, not reported as a free read.

    Decayed frequency divides past activation weight by past opportunity weight
    for the same request and layer, updating both only after the current cache
    decision. Request changes always clear that history; they clear residency
    only when requested and never reinstall initial residents. Ties use LRU,
    then ExpertKey. An empty event iterable returns zero-event accounting with
    the initial residency unchanged. Invalid consumed inputs raise MirageError.

    The JSON-compatible report is offline evidence under the caller-declared
    trace_scope, not native execution or a timing/prediction result.
    """
    capacity_bytes = _integer(capacity_bytes, "capacity_bytes", positive=True)
    _label(trace_scope, "trace_scope")
    if type(policy) is not str or policy not in ("lru", "decayed_frequency"):
        raise MirageError("unsupported retention policy")
    if (
        type(decay) not in (int, float)
        or not 0 < decay <= 1
        or not math.isfinite(decay)
    ):
        raise MirageError("decay must be finite and in (0, 1]")
    decay = float(decay)
    if type(reset_cache_between_requests) is not bool:
        raise MirageError("reset_cache_between_requests must be a boolean")
    sizes, identity = _layout(layout)
    initial = _initial(initial_resident, sizes)
    try:
        iterator = iter(events)
    except TypeError as error:
        raise MirageError("events must be an iterable of RouteEvent values") from error
    resident = dict.fromkeys(initial, 0)
    resident_bytes = sum(sizes[key] for key in resident)
    if resident_bytes > capacity_bytes:
        raise MirageError("initial_resident exceeds capacity")
    initial_bytes = resident_bytes
    clock = 0
    seen_requests: set[str] = set()
    previous_request: str | None = None
    previous_position: tuple[int, int] | None = None
    histories: dict[int, _LayerHistory] = {}

    def priority(key: ExpertKey) -> tuple[float, int, ExpertKey]:
        history = histories.get(key.layer_id)
        heat = (
            history.activations.get(key, 0.0) / history.opportunities
            if history is not None and history.opportunities
            else 0.0
        )
        return heat, resident[key], key

    rows = []
    totals = {
        "events": 0,
        "requests": 0,
        "demand_experts": 0,
        "hit_experts": 0,
        "miss_experts": 0,
        "evicted_experts": 0,
        "full_hit_events": 0,
        "demand_bytes": 0,
        "hit_bytes": 0,
        "modeled_read_bytes": 0,
        "evicted_bytes": 0,
        "cache_resets": 0,
        "reset_removed_experts": 0,
        "reset_removed_bytes": 0,
        "peak_resident_bytes": resident_bytes,
    }
    for event_index, event in enumerate(iterator):
        demand = _demand(event, sizes)
        changed_request = (
            previous_request is not None and event.key.request_id != previous_request
        )
        if changed_request:
            if event.key.request_id in seen_requests:
                raise MirageError("requests must be contiguous and cannot recur")
            previous_position = None
            histories.clear()
        position = (event.key.token_index, event.key.layer_id)
        if previous_position is not None and position <= previous_position:
            raise MirageError(
                "per-request token/layer event positions must be strictly increasing"
            )
        previous_position = position
        cache_reset = changed_request and reset_cache_between_requests
        reset_removed = sorted(resident) if cache_reset else []
        reset_bytes = resident_bytes if cache_reset else 0
        if cache_reset:
            resident.clear()
            resident_bytes = 0
        previous_request = event.key.request_id
        hits = [key for key in demand if key in resident]
        misses = [key for key in demand if key not in resident]
        demand_bytes = sum(sizes[key] for key in demand)
        hit_bytes = sum(sizes[key] for key in hits)
        miss_bytes = demand_bytes - hit_bytes
        before = resident_bytes
        if demand_bytes > capacity_bytes:
            raise MirageError("complete Demand Set exceeds capacity")
        # Mirror native relative LRU order: protect/touch every Ready hit before
        # materializing any miss. New misses become more recent than this event's hits.
        for key in hits:
            clock += 1
            resident[key] = clock
        protected = set(demand)
        evicted = []
        evicted_bytes = 0
        while resident_bytes + miss_bytes > capacity_bytes:
            victim = min(
                (key for key in resident if key not in protected), key=priority
            )
            size = sizes[victim]
            del resident[victim]
            resident_bytes -= size
            evicted.append(victim)
            evicted_bytes += size
        for key in misses:
            clock += 1
            resident[key] = clock
        resident_bytes += miss_bytes
        history_record = None
        if policy == "decayed_frequency":
            history = histories.setdefault(event.key.layer_id, _LayerHistory())
            history_record = history.observe(demand, decay)
        seen_requests.add(event.key.request_id)
        totals["events"] += 1
        totals["requests"] = len(seen_requests)
        totals["demand_experts"] += len(demand)
        totals["hit_experts"] += len(hits)
        totals["miss_experts"] += len(misses)
        totals["evicted_experts"] += len(evicted)
        totals["full_hit_events"] += not misses
        totals["demand_bytes"] += demand_bytes
        totals["hit_bytes"] += hit_bytes
        totals["modeled_read_bytes"] += miss_bytes
        totals["evicted_bytes"] += evicted_bytes
        totals["cache_resets"] += cache_reset
        totals["reset_removed_experts"] += len(reset_removed)
        totals["reset_removed_bytes"] += reset_bytes
        totals["peak_resident_bytes"] = max(
            totals["peak_resident_bytes"], resident_bytes
        )
        rows.append(
            {
                "event_index": event_index,
                "request_id": event.key.request_id,
                "token_index": event.key.token_index,
                "layer_id": event.key.layer_id,
                "cache_reset": cache_reset,
                "reset_removed": _keys(reset_removed),
                "reset_removed_bytes": reset_bytes,
                "demand": _keys(demand),
                "hits": _keys(hits),
                "misses": _keys(misses),
                "evicted": _keys(evicted),
                "demand_bytes": demand_bytes,
                "hit_bytes": hit_bytes,
                "miss_bytes": miss_bytes,
                "modeled_read_bytes": miss_bytes,
                "evicted_bytes": evicted_bytes,
                "resident_bytes_before": before,
                "resident_bytes": resident_bytes,
                "resident_count": len(resident),
                "history": history_record,
                "cumulative": dict(totals),
            }
        )
    return {
        "schema_version": 1,
        "kind": "mirage-causal-retention-replay",
        "trace_scope": trace_scope,
        "declared_model_metadata": identity,
        "policy": policy,
        "capacity_bytes": capacity_bytes,
        "decay": decay,
        "reset_cache_between_requests": reset_cache_between_requests,
        "initial_resident": _keys(initial),
        "initial_resident_bytes": initial_bytes,
        "initial_resident_read_bytes": None,
        "native_execution": False,
        "timing_model": None,
        "read_bytes_kind": "modeled direct-block read",
        "weights_read": False,
        "lru_touch_order": "sorted Ready hits, then sorted misses; one logical tick per touch",
        "initial_recency": "all initial residents have the same age; tie by ExpertKey",
        "heat_model": None
        if policy == "lru"
        else {
            "scope": "request-local, per-layer observed-event clock",
            "update": "after materialization",
            "numerator": "decay * prior activation weight + selected indicator",
            "denominator": "decay * prior opportunity weight + 1",
            "eviction_order": [
                "activation weight / opportunity weight",
                "last touch",
                "ExpertKey",
            ],
        },
        "events": rows,
        "totals": totals,
        "final_resident": _keys(sorted(resident)),
    }
