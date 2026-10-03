# Runtime Activation Manifest v1

An Activation Manifest is machine-local input to `PackageRuntime::activate`. It
selects already built Execution Package identities, binds them to verified local
files, and declares finite Runtime resources. It is not part of Package Identity
and may be recreated after a package is copied to another machine.

This is the first unpublished-development contract, so it remains v1; temporary
experiment directory suffixes do not create public schema versions. Unknown or
missing v1 fields fail closed rather than being silently ignored.

```json
{
  "schema_version": 1,
  "runtime_abi": "mirage-package-runtime-v1",
  "target": {
    "model_id": "example/model",
    "revision": "pinned-revision",
    "source_layout_sha256": "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
    "target_sm": "sm_121"
  },
  "packages": [
    {
      "role": "routed-experts",
      "owner": "owner-west",
      "package_dir": "packages/west",
      "binding_receipt": "bindings/west.json",
      "package_sha256": "123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef0"
    },
    {
      "role": "routed-experts",
      "owner": "owner-east",
      "package_dir": "packages/east",
      "binding_receipt": "bindings/east.json",
      "package_sha256": "23456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef01"
    }
  ],
  "arena": {
    "slots": 8,
    "demand_slots": 2
  },
  "io": {
    "mode": "io-uring-direct",
    "queue_depth": 8,
    "prewarm_blocks": 8,
    "register_files": true,
    "register_buffers": "required"
  },
  "integrity": {
    "activation": "verified-local-binding",
    "fault": "retained-fd"
  }
}
```

Paths may be absolute or relative to the manifest. They are deliberately local.
`package_sha256` is the SHA-256 of the exact `index.json` bytes and must match the
Local Binding receipt. `package_dir` owns the package's relative `experts.pack`;
that relative path may not be absolute, contain `..`, or resolve outside the package.

All listed routed-Expert packages must agree on Target model/revision/layout,
target SM, alignment, Arena slot bytes, Kernel ID, quantization, and workspace
contract. Owner names are opaque strings. Packages may split Expert Keys in any
way; activation constructs ownership from their indexes and rejects duplicate keys.
`demand_slots` bounds outstanding acquisition contexts, including returned Lease
Sets that have not been released and prefetch operations while they execute; it is
not merely a limit on threads currently inside `acquire`. Activation preallocates
all per-demand deduplication, completion, Lease bookkeeping, and—when declared by
the Plugin—one non-aliasing Kernel workspace per possible Demand entry.

`register_buffers=preferred` explicitly authorizes an observable unregistered-
buffer fallback. `required` fails activation when registration is unavailable;
there is never a silent fallback. `fault=retained-fd` trusts content that was fully
verified when its Local Binding was published and relies on the retained descriptor
and unchanged filesystem identity. `fault=sha256` additionally checks a block before
publication and is intended for diagnosis because it adds work to the Fault path.
`prewarm_blocks` defaults to zero. A positive value reads that many Experts into
free cache slots after `PackageRuntime::start_prewarm()` (asynchronous, never at
Activation), in the order of the optional `io.prewarm_profile` (see the Model
Activation document), else in key order. It never evicts and never changes
Target routing.

## Expert store v2 fields (optional)

```json
"arena": {"slots": 4862, "demand_slots": 2, "stream_slots": 192,
          "expert_id_range": [0, 192]},
"io": {"mode": "io-uring-direct", "queue_depth": 5054, "prewarm_blocks": 4862,
       "prewarm_profile": "profile.json", "register_files": true,
       "register_buffers": "disabled"}
```

- `slots` is the LRU cache; `stream_slots` (default 0) is the scan-resistant
  streaming ring in the same Arena allocation. A ring must hold every admitted
  Expert of one layer, because a layer-major prefill pins a layer until
  `release_stream_layer`.
- `expert_id_range` (default: all) is the owner filter `[begin, end)`: every
  block is still validated, but only these Expert IDs of every layer get a page,
  so any other key fails with `unavailable_expert` before a read.
- `queue_depth` must be at least `min(slots + stream_slots, 65536)`: every slot
  may hold one outstanding read.

Offline validation command:

```bash
mirage validate-activation --manifest activation.json --output validation.json
```
