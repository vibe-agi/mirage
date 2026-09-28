---
status: accepted
---

# Exact Expert Virtual Memory is the correctness baseline

Mirage will first execute the resident Target core and Target Router, resolving a missing Routed Expert as an Expert Fault through the Block Store and Expert Arena. Cross-precision prediction is not required for execution correctness; it remains an optional Predictive Prefetcher because this makes prediction quality a latency optimization instead of a project-wide feasibility dependency.

## Considered options

- Predictive-first execution was rejected because inadequate Proxy-to-Target route coverage could invalidate the entire Runtime.
- Exact Mode was selected even though a cold Expert Fault places I/O on the critical path.

## Consequences

- Prefill and decode need separate cache and scheduling policies.
- Target-route correctness can be tested without a Proxy.
- Existing correspondence and working-set experiments remain useful for speculative prefetching.
- The Offline Build must produce a Resident Core, independently materializable Expert Blocks, an Expert Page Table, and fixed CUDA execution metadata.
