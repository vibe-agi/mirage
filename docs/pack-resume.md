# Resuming legacy owner packs

`pack_owner` (also used by `pack-owner-manifest`) checkpoints an interrupted
build in `experts.pack.partial` and `receipt.json` in the output directory.
Run the same command with the same manifest, owner, alignment, and Expert
selection to resume. Completed ranges are read from the partial pack for
verification; their source ranges are not copied again.

New receipts use schema version **2**. Each receipt records the completed
ranges, byte counts, and `durable_prefix_sha256`: the SHA-256 of exactly the
first `pack_bytes` bytes of the partial pack, including alignment padding.
The empty receipt records the SHA-256 of an empty byte string. Checkpoints
flush and fsync the pack before atomically replacing the receipt, so a failed
checkpoint leaves the previous receipt as the commitment to durable bytes.

Before resuming, the writer validates the receipt's identity and byte counts
and verifies that committed prefix against its digest. Only after a match
does it truncate any uncommitted tail and continue writing. Corrupted data or
padding, a short prefix, or an invalid receipt causes an error without
publishing an index. Receipt and partial-pack evidence are preserved when
validation fails.

Schema version **1** receipts have no digest and cannot authenticate their
existing bytes. They are explicitly rejected with an instruction to rebuild
in a **new output directory**. Keep the old directory for diagnosis; the
writer does not delete its contents or automatically rebuild over them.

Successful pack bytes and the final `index.json` format remain unchanged:
the published index still uses schema version **1**, and its `pack_sha256`
covers the entire pack. Already published packs are unaffected. This receipt
format applies to legacy owner packing; execution and resident builders use
their existing formats.
