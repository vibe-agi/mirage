"""Offline closed-loop materialization accounting, never native execution."""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from .errors import MirageError
from .model import EventKey, ExpertKey, ExpertLayout, RouteEvent


@dataclass(frozen=True)
class Prefetch:
    """Try ordered unique Expert Keys now; skip rather than evict or defer."""

    keys: tuple[ExpertKey, ...]


@dataclass(frozen=True)
class Advance:
    """Advance by an explicit non-negative compute/idle interval in ns."""

    ns: int


@dataclass(frozen=True)
class Demand:
    """Reveal one actual Demand Set and block until its unique Lease is ready."""

    route: RouteEvent
    deadline_after_ns: int | None = None


@dataclass(frozen=True)
class Release:
    """Release the currently held Lease Set at the current logical time."""

    event_key: EventKey


def _integer(value, label, *, positive=False):
    if type(value) is not int or value < (1 if positive else 0):
        raise MirageError(
            f"{label} must be a {'positive' if positive else 'non-negative'} integer"
        )
    return value


def _label(value, label, *, allow_empty=False):
    if (
        type(value) is not str
        or "\0" in value
        or (not allow_empty and not value.strip())
    ):
        raise MirageError(
            f"{label} must be a {'possibly empty' if allow_empty else 'non-empty'} string without NUL"
        )
    return value


def _expert(value, label):
    if not isinstance(value, ExpertKey):
        raise MirageError(f"{label} must be an ExpertKey")
    return ExpertKey(
        _integer(value.layer_id, label + " layer_id"),
        _integer(value.expert_id, label + " expert_id"),
    )


def _event_key(value):
    if not isinstance(value, EventKey):
        raise MirageError("event_key must be an EventKey")
    return EventKey(
        _label(value.request_id, "request_id"),
        _integer(value.token_index, "token_index"),
        _integer(value.layer_id, "layer_id"),
    )


def _profile(layout, service):
    if not isinstance(layout, ExpertLayout) or not isinstance(
        layout.resident_bytes, Mapping
    ):
        raise MirageError(
            "layout must be an ExpertLayout with a resident_bytes mapping"
        )
    sizes = {}
    for value, size in layout.resident_bytes.items():
        key = _expert(value, "layout key")
        if key in sizes:
            raise MirageError("layout contains a duplicate ExpertKey")
        sizes[key] = _integer(size, "resident_bytes", positive=True)
    identity = {
        name: _label(getattr(layout, name), "layout " + name, allow_empty=True)
        for name in ("target_id", "target_sha256", "proxy_id", "proxy_sha256")
    }
    if not isinstance(service, Mapping):
        raise MirageError("service_ns must be an ExpertKey mapping")
    durations = {}
    for value, duration in service.items():
        key = _expert(value, "service key")
        if key in durations:
            raise MirageError("service_ns contains a duplicate ExpertKey")
        durations[key] = _integer(duration, "service_ns", positive=True)
    if set(durations) != set(sizes):
        raise MirageError("service_ns must cover exactly the declared layout")
    return sizes, durations, identity


def _initial(experts, sizes):
    try:
        iterator = iter(experts)
    except TypeError as error:
        raise MirageError("initial_resident must be an ExpertKey iterable") from error
    result = set()
    for value in iterator:
        key = _expert(value, "initial_resident key")
        if key not in sizes or key in result:
            raise MirageError(
                "initial_resident has an undeclared or duplicate ExpertKey"
            )
        result.add(key)
    return tuple(sorted(result))


@dataclass
class _Read:
    identity: int
    key: ExpertKey
    origin: str
    submitted_ns: int
    started_ns: int | None = None
    completed_ns: int | None = None
    demanded: bool = False


def _key(key: ExpertKey) -> dict:
    return {"layer_id": key.layer_id, "expert_id": key.expert_id}


def _event(key: EventKey) -> dict:
    return {
        "request_id": key.request_id,
        "token_index": key.token_index,
        "layer_id": key.layer_id,
    }


class _Replay:
    def __init__(
        self,
        sizes,
        service,
        capacity,
        initial,
        max_reads,
        prefetch_reads,
        prefetch_bytes,
    ):
        self.sizes, self.service, self.capacity = sizes, service, capacity
        self.max_reads, self.prefetch_reads, self.prefetch_bytes = (
            max_reads,
            prefetch_reads,
            prefetch_bytes,
        )
        self.blocks = dict.fromkeys(initial)
        self.last_touch = dict.fromkeys(self.blocks, 0)
        self.clock = 0
        self.protected = set()
        self.queue: deque[_Read] = deque()
        self.now = 0
        self.active = None
        self.previous_event = None
        self.command_index = 0
        self.actions = []
        self.demands = []
        self.transitions = []
        self.totals = {
            "submitted_reads": 0,
            "submitted_bytes": 0,
            "completed_reads": 0,
            "completed_bytes": 0,
            "demands": 0,
            "demand_wait_ns": 0,
            "deadline_evaluated": 0,
            "deadline_met": 0,
            "whole_ready_at_arrival_demands": 0,
            "peak_resident_bytes": sum(self.sizes[key] for key in self.blocks),
            "peak_inflight_reads": 0,
            "peak_prefetch_reads": 0,
            "peak_prefetch_bytes": 0,
        }
        for name in (
            "evicted_experts",
            "evicted_bytes",
            "unused_prefetch_evicted_bytes",
            "arena_wait_ns",
            "descriptor_wait_ns",
            "completion_wait_ns",
            "resource_wait_ns",
        ):
            self.totals[name] = 0
        for state in ("ready", "loading", "absent"):
            self.totals[state + "_at_arrival_experts"] = 0
            self.totals[state + "_at_arrival_bytes"] = 0
        for origin in ("demand", "prefetch"):
            for operation in ("submitted", "completed"):
                self.totals[f"{origin}_{operation}_reads"] = 0
                self.totals[f"{origin}_{operation}_bytes"] = 0

    def transition(self, kind, **detail):
        self.transitions.append(
            {
                "transition_index": len(self.transitions),
                "command_index": self.command_index,
                "at_ns": self.now,
                "kind": kind,
                **detail,
            }
        )

    def emit(self, kind, read):
        self.transition(
            kind,
            read_id=read.identity,
            key=_key(read.key),
            origin=read.origin,
            bytes=self.sizes[read.key],
        )

    def touch(self, key):
        self.clock += 1
        self.last_touch[key] = self.clock

    def ready(self, key):
        if key not in self.blocks:
            return False
        read = self.blocks[key]
        return read is None or read.completed_ns is not None

    def dispatch(self):
        if self.queue and self.queue[0].started_ns is None:
            self.queue[0].started_ns = self.now
            self.emit("read_started", self.queue[0])

    def resident_bytes(self):
        return sum(self.sizes[key] for key in self.blocks)

    def prefetch_usage(self):
        reads = [read for read in self.queue if read.origin == "prefetch"]
        return len(reads), sum(self.sizes[read.key] for read in reads)

    def submit(self, key, origin):
        if self.resident_bytes() + self.sizes[key] > self.capacity:
            raise MirageError("Arena has no free space")
        if len(self.queue) >= self.max_reads:
            raise MirageError("read descriptor budget exceeded")
        read = _Read(
            self.totals["submitted_reads"] + 1,
            key,
            origin,
            self.now,
            demanded=origin == "demand",
        )
        self.blocks[key] = read
        self.queue.append(read)
        for prefix in ("", origin + "_"):
            self.totals[prefix + "submitted_reads"] += 1
            self.totals[prefix + "submitted_bytes"] += self.sizes[key]
        self.emit("read_submitted", read)
        self.dispatch()
        count, size = self.prefetch_usage()
        for name, value in (
            ("peak_resident_bytes", self.resident_bytes()),
            ("peak_inflight_reads", len(self.queue)),
            ("peak_prefetch_reads", count),
            ("peak_prefetch_bytes", size),
        ):
            self.totals[name] = max(self.totals[name], value)

    def prefetch(self, keys):
        if not isinstance(keys, tuple):
            raise MirageError("Prefetch keys must be a tuple")
        normalized = tuple(_expert(key, "Prefetch key") for key in keys)
        if len(set(normalized)) != len(normalized) or any(
            key not in self.sizes for key in normalized
        ):
            raise MirageError("Prefetch keys contain duplicate or undeclared Experts")
        outcomes = []
        for key in normalized:
            reason = None
            if key in self.blocks:
                status = "ready" if self.ready(key) else "loading"
            else:
                count, size = self.prefetch_usage()
                if count >= self.prefetch_reads:
                    reason = "prefetch_read_limit"
                elif size + self.sizes[key] > self.prefetch_bytes:
                    reason = "prefetch_byte_limit"
                elif len(self.queue) >= self.max_reads:
                    reason = "descriptor_limit"
                elif self.resident_bytes() + self.sizes[key] > self.capacity:
                    reason = "arena_capacity"
                if reason is None:
                    self.submit(key, "prefetch")
                status = "submitted" if reason is None else "skipped"
            outcomes.append({"key": _key(key), "status": status, "reason": reason})
        return outcomes

    def next_completion(self):
        read = self.queue[0]
        return read.started_ns + self.service[read.key]

    def advance(self, until):
        while self.queue and self.next_completion() <= until:
            self.now = self.next_completion()
            read = self.queue.popleft()
            read.completed_ns = self.now
            self.touch(read.key)
            if read.key in self.protected:
                self.touch(read.key)
            for prefix in ("", read.origin + "_"):
                self.totals[prefix + "completed_reads"] += 1
                self.totals[prefix + "completed_bytes"] += self.sizes[read.key]
            self.emit("read_completed", read)
            self.dispatch()
        self.now = until

    def materialization(self, key):
        read = self.blocks[key]
        return {
            "key": _key(key),
            "read_id": None if read is None else read.identity,
            "origin": "initial" if read is None else read.origin,
            "submitted_ns": None if read is None else read.submitted_ns,
            "started_ns": None if read is None else read.started_ns,
            "completed_ns": None if read is None else read.completed_ns,
        }

    def snapshot(self):
        ready = sorted(key for key in self.blocks if self.ready(key))
        loading = sorted(key for key in self.blocks if not self.ready(key))
        prefetch_reads, prefetch_bytes = self.prefetch_usage()
        undemanded = {}
        for state, values in (("ready", ready), ("loading", loading)):
            undemanded["undemanded_" + state + "_prefetch_bytes"] = sum(
                self.sizes[key]
                for key in values
                if self.blocks[key] is not None
                and self.blocks[key].origin == "prefetch"
                and not self.blocks[key].demanded
            )
        return {
            "ready": [_key(key) for key in ready],
            "loading": [self.materialization(key) for key in loading],
            "ready_bytes": sum(self.sizes[key] for key in ready),
            "loading_bytes": sum(self.sizes[key] for key in loading),
            "resident_bytes": self.resident_bytes(),
            "inflight_reads": len(self.queue),
            "inflight_bytes": sum(self.sizes[read.key] for read in self.queue),
            "inflight_prefetch_reads": prefetch_reads,
            "inflight_prefetch_bytes": prefetch_bytes,
            **undemanded,
            "pinned_bytes": sum(
                self.sizes[key] for key in self.protected if self.ready(key)
            ),
            "active_lease": None
            if self.active is None
            else {
                "event_key": _event(self.active),
                "keys": [_key(key) for key in sorted(self.protected)],
            },
        }

    def make_space(self, key):
        while self.resident_bytes() + self.sizes[key] > self.capacity:
            candidates = [
                key
                for key in self.blocks
                if self.ready(key) and key not in self.protected
            ]
            if not candidates:
                return False
            victim = min(candidates, key=lambda key: (self.last_touch[key], key))
            read = self.blocks[victim]
            unused = (
                read is not None and read.origin == "prefetch" and not read.demanded
            )
            self.transition(
                "evicted",
                **self.materialization(victim),
                bytes=self.sizes[victim],
                unused_prefetch=unused,
            )
            self.totals["evicted_experts"] += 1
            self.totals["evicted_bytes"] += self.sizes[victim]
            if unused:
                self.totals["unused_prefetch_evicted_bytes"] += self.sizes[victim]
            del self.blocks[victim]
            del self.last_touch[victim]
        return True

    def demand(self, command):
        if self.active is not None:
            raise MirageError("Demand cannot overlap an active Lease Set")
        event = command.route
        if not isinstance(event, RouteEvent):
            raise MirageError("Demand requires a RouteEvent")
        event_key = _event_key(event.key)
        if self.previous_event is not None:
            previous = self.previous_event
            if event_key.request_id != previous.request_id:
                raise MirageError("timed replay supports exactly one request")
            if (event_key.token_index, event_key.layer_id) <= (
                previous.token_index,
                previous.layer_id,
            ):
                raise MirageError(
                    "Demand token/layer positions must be strictly increasing"
                )
        if (
            not isinstance(event.selected_expert_ids, frozenset)
            or not event.selected_expert_ids
        ):
            raise MirageError(
                "Demand must have a non-empty frozenset of selected expert IDs"
            )
        # The Target's actual selected IDs are the only consumed routing evidence.
        keys = sorted(
            ExpertKey(event_key.layer_id, _integer(expert, "selected expert_id"))
            for expert in event.selected_expert_ids
        )
        if any(key not in self.sizes for key in keys):
            raise MirageError("Demand contains an undeclared ExpertKey")
        if command.deadline_after_ns is not None:
            _integer(command.deadline_after_ns, "deadline_after_ns")
        if sum(self.sizes[key] for key in keys) > self.capacity:
            raise MirageError("complete Demand Set exceeds capacity")
        self.previous_event = event_key
        arrival = self.now
        ready = [key for key in keys if self.ready(key)]
        loading = [key for key in keys if key in self.blocks and not self.ready(key)]
        absent = [key for key in keys if key not in self.blocks]
        self.protected = set(keys)
        for key in ready:
            self.touch(key)
        for key in ready + loading:
            if self.blocks[key] is not None:
                self.blocks[key].demanded = True
        loading_reads = []
        for key in loading:
            read = self.blocks[key]
            served = 0 if read.started_ns is None else self.now - read.started_ns
            loading_reads.append(
                {
                    "key": _key(key),
                    "read_id": read.identity,
                    "origin": read.origin,
                    "state": "queued" if read.started_ns is None else "executing",
                    "submitted_ns": read.submitted_ns,
                    "started_ns": read.started_ns,
                    "service_before_arrival_ns": served,
                    "remaining_service_ns": self.service[key] - served,
                }
            )
        submitted_before = self.totals["demand_submitted_reads"]
        bytes_before = self.totals["demand_submitted_bytes"]
        pending = deque(absent)
        waits = {"arena_wait_ns": 0, "descriptor_wait_ns": 0, "completion_wait_ns": 0}
        while not all(self.ready(key) for key in keys):
            reason = "completion_wait_ns"
            while pending:
                if len(self.queue) >= self.max_reads:
                    reason = "descriptor_wait_ns"
                    break
                if not self.make_space(pending[0]):
                    reason = "arena_wait_ns"
                    break
                self.submit(pending.popleft(), "demand")
            if not self.queue:
                raise MirageError("bounded Demand cannot make materialization progress")
            completion = self.next_completion()
            waits[reason] += completion - self.now
            self.advance(completion)
        self.active = event_key
        deadline = (
            None
            if command.deadline_after_ns is None
            else arrival + command.deadline_after_ns
        )
        arrival_bytes = {
            state + "_at_arrival_bytes": sum(self.sizes[key] for key in values)
            for state, values in (
                ("ready", ready),
                ("loading", loading),
                ("absent", absent),
            )
        }
        for state, values in (
            ("ready", ready),
            ("loading", loading),
            ("absent", absent),
        ):
            self.totals[state + "_at_arrival_experts"] += len(values)
            self.totals[state + "_at_arrival_bytes"] += arrival_bytes[
                state + "_at_arrival_bytes"
            ]
        self.totals["demands"] += 1
        self.totals["demand_wait_ns"] += self.now - arrival
        self.totals["whole_ready_at_arrival_demands"] += len(ready) == len(keys)
        self.totals["deadline_evaluated"] += deadline is not None
        self.totals["deadline_met"] += deadline is not None and self.now <= deadline
        waits["resource_wait_ns"] = waits["arena_wait_ns"] + waits["descriptor_wait_ns"]
        for name, duration in waits.items():
            self.totals[name] += duration
        self.demands.append(
            {
                "event_key": _event(event_key),
                "arrival_ns": arrival,
                "ready_ns": self.now,
                "wait_ns": self.now - arrival,
                "ready_at_arrival": [_key(key) for key in ready],
                "loading_at_arrival": [_key(key) for key in loading],
                "absent_at_arrival": [_key(key) for key in absent],
                "loading_reads_at_arrival": loading_reads,
                "materializations": [self.materialization(key) for key in keys],
                "coalesced_reads": len(loading),
                "submitted_reads": self.totals["demand_submitted_reads"]
                - submitted_before,
                "submitted_bytes": self.totals["demand_submitted_bytes"] - bytes_before,
                "whole_ready_at_arrival": len(ready) == len(keys),
                "deadline_ns": deadline,
                "deadline_met": None if deadline is None else self.now <= deadline,
                **arrival_bytes,
                **waits,
            }
        )

    def run(self, commands):
        for index, command in enumerate(commands):
            self.command_index = index
            before = self.now
            detail = {}
            if isinstance(command, Prefetch):
                detail["outcomes"] = self.prefetch(command.keys)
                kind = "prefetch"
            elif isinstance(command, Advance):
                self.advance(self.now + _integer(command.ns, "Advance ns"))
                kind = "advance"
                detail["ns"] = command.ns
            elif isinstance(command, Demand):
                self.demand(command)
                kind = "demand"
                detail["demand_index"] = len(self.demands) - 1
            elif isinstance(command, Release):
                event_key = _event_key(command.event_key)
                if self.active is None or self.active != event_key:
                    raise MirageError("Release does not match the active Lease Set")
                self.active = None
                self.protected.clear()
                kind = "release"
                detail["event_key"] = _event(event_key)
            else:
                raise MirageError("unsupported timed replay command")
            self.actions.append(
                {
                    "command_index": index,
                    "kind": kind,
                    "at_ns": before,
                    "finished_ns": self.now,
                    "cumulative": dict(self.totals),
                    "state": self.snapshot(),
                    **detail,
                }
            )


def replay_timed_prefetch(
    commands: Iterable[Prefetch | Advance | Demand | Release],
    layout: ExpertLayout,
    *,
    capacity_bytes: int,
    service_ns: Mapping[ExpertKey, int],
    max_inflight_reads: int,
    max_prefetch_reads: int,
    max_prefetch_bytes: int,
    initial_resident=(),
    trace_scope: str,
) -> dict:
    """Replay one request with LRU and a bounded, serialized FIFO read lane.

    Commands are processed in supplied order starting at time zero. Demand
    blocks until every selected Expert is Ready, so its wait delays subsequent
    commands while Advance intervals remain unchanged (closed-loop arrivals).
    Demand cannot overlap an unreleased Lease. At equal times, completions and
    immediate dispatch of already queued reads precede the next command.

    service_ns must cover exactly layout.resident_bytes with positive integer
    durations. Each value is an assumption for lane-start to Ready, including
    complete materialization but excluding queueing. No phase measurements,
    bandwidth formula, weights, actual I/O, or native execution are supplied.
    Every accepted read reserves full Block bytes and a descriptor while either
    queued or executing. Prefetch does not evict; it leaves at least one read
    descriptor for demand, not necessarily any Arena space. A Demand can wait
    for unrelated Loading to finish before it can evict that Ready Block.

    Wait bins partition elapsed Demand time: a descriptor admission constraint
    is checked first, then Arena space; otherwise the interval is completion
    wait. These are modeled intervals, not independent measured cost factors.
    Per-block service before arrival is not summed into an end-to-end saving.
    Deadlines only score completion; they never change the true Demand Set.

    Initial residents have equal age (ties by ExpertKey) and unknown preparation
    cost. Only actual selected IDs are consumed, never candidate ranks/scores.
    Caller-supplied prefetch generation is not certified causal by this replay.
    EOF is an observation cut: no automatic drain, release, or waste assignment
    for still-resident unused prefetch. Reports are append-only snapshots; a
    legal future suffix cannot change previously emitted records. Empty command
    iterables and empty Prefetch suggestions are valid. Malformed consumed
    inputs raise MirageError; caller-owned inputs are never modified.
    """
    capacity_bytes = _integer(capacity_bytes, "capacity_bytes", positive=True)
    max_inflight_reads = _integer(
        max_inflight_reads, "max_inflight_reads", positive=True
    )
    max_prefetch_reads = _integer(max_prefetch_reads, "max_prefetch_reads")
    max_prefetch_bytes = _integer(max_prefetch_bytes, "max_prefetch_bytes")
    if max_prefetch_reads >= max_inflight_reads:
        raise MirageError("prefetch must leave at least one demand read descriptor")
    if max_prefetch_bytes > capacity_bytes:
        raise MirageError("max_prefetch_bytes exceeds Arena capacity")
    _label(trace_scope, "trace_scope")
    sizes, service, identity = _profile(layout, service_ns)
    initial = _initial(initial_resident, sizes)
    if sum(sizes[key] for key in initial) > capacity_bytes:
        raise MirageError("initial_resident exceeds capacity")
    try:
        iterator = iter(commands)
    except TypeError as error:
        raise MirageError("commands must be an iterable of replay commands") from error
    state = _Replay(
        sizes,
        service,
        capacity_bytes,
        initial,
        max_inflight_reads,
        max_prefetch_reads,
        max_prefetch_bytes,
    )
    state.run(iterator)
    return {
        "schema_version": 1,
        "kind": "mirage-timed-prefetch-replay",
        "native_execution": False,
        "trace_scope": trace_scope,
        "declared_model_metadata": identity,
        "capacity_bytes": capacity_bytes,
        "max_inflight_reads": max_inflight_reads,
        "max_prefetch_reads": max_prefetch_reads,
        "max_prefetch_bytes": max_prefetch_bytes,
        "initial_resident": [_key(key) for key in initial],
        "initial_resident_bytes": sum(sizes[key] for key in initial),
        "initial_resident_read_bytes": None,
        "retention_policy": "lru",
        "weights_read": False,
        "eof_drained": False,
        "read_bytes_kind": "modeled direct-block read",
        "prefetch_generation_causality_verified": False,
        "timing_model": {
            "assumption_only": True,
            "arrival_model": "closed_loop_compute_gaps",
            "lane_count": 1,
            "queue_policy": "FIFO_nonpreemptive",
            "service_scope": "complete materialization from lane start to Ready, excluding queueing",
            "phase_breakdown_ns": None,
            "service_ns": [
                {"key": _key(key), "ns": service[key]} for key in sorted(service)
            ],
        },
        "logical_time_ns": state.now,
        "demands": state.demands,
        "actions": state.actions,
        "read_transitions": state.transitions,
        "totals": state.totals,
        "state": state.snapshot(),
    }
