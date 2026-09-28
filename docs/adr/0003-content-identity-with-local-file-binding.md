---
status: accepted
---

# Package identity is portable; file binding is local

Mirage identifies an Execution Package by immutable content and binds that identity
to local files only when a Runtime activates it. The Local Binding verifies content,
records filesystem identity such as device/inode/size/timestamps, opens each file
once, and retains the descriptors for the Runtime lifetime. Raw inode numbers and
physical disk extents are not Package Identity because they can be reused, changed
by copying or filesystem maintenance, and cannot establish content integrity.

## Consequences

- A package may be relocated or copied, then explicitly rebound after verification.
- Renaming an active file does not break reads through its retained descriptor.
- Replacing or mutating content fails closed on activation; per-block integrity and
  fs-verity may strengthen detection during an active Runtime.
- Expert Faults use prevalidated file IDs and offsets and never reopen paths.
- Buffered, direct-I/O, and future GDS readers remain internal adapters behind the
  same Block Store interface.
