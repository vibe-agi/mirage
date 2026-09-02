"""Offline Proxy-to-Target Expert correspondence fitting."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable

from .model import (
    ExecutionMap,
    ExpertKey,
    ExpertLayout,
    MapFitConfig,
    MappedTarget,
    RouteEvent,
)
from .pairing import join_events, request_fingerprint


def fit_correspondence(
    proxy_events: Iterable[RouteEvent],
    target_events: Iterable[RouteEvent],
    config: MapFitConfig | None = None,
    *,
    model_metadata: ExpertLayout | None = None,
) -> ExecutionMap:
    """Fit P(Target Expert | observed Proxy Expert, layer) from paired traces."""
    config = config or MapFitConfig()
    joined = join_events(proxy_events, target_events)
    support: Counter[ExpertKey] = Counter()
    coactivations: dict[ExpertKey, Counter[ExpertKey]] = defaultdict(Counter)

    for proxy, target in joined:
        sources = {
            ExpertKey(proxy.key.layer_id, candidate.expert_id)
            for candidate in proxy.candidates
        }
        targets = {
            ExpertKey(target.key.layer_id, expert_id)
            for expert_id in target.selected_expert_ids
        }
        for source in sources:
            support[source] += 1
            coactivations[source].update(targets)

    entries: dict[ExpertKey, tuple[MappedTarget, ...]] = {}
    retained_support: dict[ExpertKey, int] = {}
    for source in sorted(support):
        observations = support[source]
        if observations < config.min_support:
            continue
        candidates = (
            MappedTarget(
                expert=target,
                probability=count / observations,
                coactivations=count,
            )
            for target, count in coactivations[source].items()
            if count / observations >= config.min_probability
        )
        ranked = tuple(
            sorted(
                candidates,
                key=lambda item: (
                    -item.probability,
                    -item.coactivations,
                    item.expert,
                ),
            )[: config.max_targets_per_source]
        )
        if ranked:
            entries[source] = ranked
            retained_support[source] = observations

    model_metadata = model_metadata or ExpertLayout(resident_bytes={})
    return ExecutionMap(
        entries=entries,
        source_support=retained_support,
        joined_events=len(joined),
        fit_config=config,
        calibration_request_hashes=tuple(
            sorted({request_fingerprint(proxy.key.request_id) for proxy, _ in joined})
        ),
        target_id=model_metadata.target_id,
        target_sha256=model_metadata.target_sha256,
        proxy_id=model_metadata.proxy_id,
        proxy_sha256=model_metadata.proxy_sha256,
    )
