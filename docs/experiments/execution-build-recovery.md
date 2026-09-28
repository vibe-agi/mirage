# Execution Package interruption and recovery

Date: 2026-09-03  
Target: GLM-5.3-Flash layer 3 owner partition  
Scope: generic Build/Binding/Fault invariants validated through the GLM5Next Adapter

## Durable Build transaction

The Expert compiler checkpoints only after the pack is flushed and `fsync` returns.
Its atomic receipt binds compiler/model/revision/source-layout/source-manifest/config,
owner, target SM, kernel ABI, scope, alignment, ordered Expert set, completed block
count, and exact byte accounting.

On restart it:

1. rejects a stale identity or impossible receipt;
2. truncates a partial file to the last confirmed `pack_bytes`;
3. rehashes the durable prefix;
4. recompiles source metadata and verifies every confirmed block byte-for-byte;
5. continues at the next block;
6. publishes data before the index, with the index as the package visibility point;
7. can recover the narrow crash window where data was renamed but index publication
   had not completed;
8. can also recover after index publication but before receipt cleanup;
9. fsyncs files and their containing directory around receipt/data/index publication;
10. removes the receipt only after the final index is atomically published.

Unit fault injection covers an unconfirmed written tail, the post-data/pre-index
window, and the post-index/pre-receipt-cleanup window.

## Real process-kill result

A real 144-Expert build was killed with `SIGKILL` after two seconds. The filesystem
contained no visible `index.json`; its receipt confirmed 16 blocks and 402,784,256
bytes. Running the identical command resumed from that receipt and produced:

- 144 blocks / 3,625,058,304 bytes;
- the deterministic pack SHA-256
  `83b552162ad5453673f2cd76b033ece8c68ef57f76bfafecbf84da9ecdc082e0`, identical
  to the uninterrupted build;
- 144 verified block hashes and 576 verified operand-view hashes;
- 13.22 seconds resume wall time and 227,448 KiB peak RSS;
- no remaining receipt or partial file after publication.

## Relocation and Runtime failure

After full content verification, the 3.625 GB package directory was renamed while
the Runtime was stopped. The old Local Binding retained inode `2230217`; activation
at the new path resolved the same inode and completed a one-call 25,174,016-byte
direct Expert read without rebuilding the package.

`PackageRuntime` wraps the complete Demand batch in a scope-bound rollback: a short
read or any exception before publication aborts every owned Fault, cancels loading
reservations, and releases acquired pins. (`FaultTransaction` remains the smaller
Arena unit-test utility, not the Runtime batch mechanism.) Tests assert zero leaked
loading pages and pins. Successful publication advances the slot generation, and
stale tickets, wrong SM/quantization/kernel/operand descriptors, checksum mismatch,
wrong owner, unavailable Expert, and stale Local Binding all fail closed.

[Machine-readable real-run evidence](../../reports/execution-build-recovery.json)
