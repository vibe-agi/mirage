# Exact Mode reference model

The Python Exact Expert Virtual Memory module is an executable specification,
not the performance Runtime. C++/CUDA implementations must preserve its
observable behavior across the same interface.

```python
from mirage import ExactExpertVirtualMemory, ExpertKey, PackedBlockStore

store = PackedBlockStore("/path/to/node-a-pack", expected_owner="node-a")
runtime = ExactExpertVirtualMemory(store, capacity_bytes=80 * 1024**3)

keys = (ExpertKey(layer_id=12, expert_id=17),)
with runtime.acquire(keys) as lease:
    block = lease.blocks[keys[0]]
    # The CUDA adapter will bind block tensors to leased Arena slots.
```

## Contract

- `acquire(keys)` is the correctness path. It resolves Expert Faults, returns
  only ready blocks, and pins them against eviction until the lease is released.
- `prefetch(keys)` is an optional hint. The reference implementation consumes
  only currently free capacity and never evicts exact resident state.
- `release(lease)` unpins all blocks atomically; double release and
  cross-Runtime release fail closed.
- A multi-Expert request larger than the Arena fails before materializing any
  block.
- Exact faults evict the least-recently-used unpinned block when space is
  required.

`snapshot()` exposes fault, hit, prefetch, materialization, eviction, resident,
and pin counters for invariant tests. It is diagnostic state, not the future
CUDA hot-path interface.

## Block Store adapters

`MemoryBlockStore` is the deterministic test adapter. `PackedBlockStore` reads
only one Expert's tensor slices from an owner pack, validates offsets and model
identity, and can optionally verify the complete pack SHA-256 at startup.

The next CUDA adapter will replace Python byte payloads with Arena slot handles.
The Page Table and lease semantics remain unchanged.
