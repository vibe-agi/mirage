# Repository working agreements

## CodeGraph

If a `.codegraph/` directory exists at the repository root, use CodeGraph before
text search or file reads when locating or understanding code. Prefer
`codegraph_explore` when available, or `codegraph explore "<question>"` in the
shell. If the directory is absent, skip CodeGraph; do not create an index unless
the user requests one.

## Incremental validation and deployment

The current serving pair is in use. Continue code work and offline validation,
but obtain the user's approval before deployment, service restarts, changes to
live configuration, or experiments that interrupt the serving pair. Present the
concrete candidate, completed checks, expected downtime, and rollback before
requesting deployment approval.

Default to incremental validation for routine optimization and maintenance.
Identify the changed artifacts and affected dependencies, verify those artifacts,
and run the relevant regression checks. After those checks pass, do not repeat
or broaden validation without a new failure, a new change, or an unresolved
concern.

Reuse an existing acceptance record for unchanged model weights, patches, and
derived rank packages when their identity and unchanged-file evidence remain
valid. A new runtime commit, executable build, deployment configuration, or
documentation edit alone does not justify reading and hashing all model
payloads again. Keep model acceptance separate from runtime release validation.

New downloads, patch application, conversion, repartitioning, or transfer require
validation of the resulting changed artifacts. Reuse evidence for unaffected
artifacts rather than restarting the entire validation chain.

Escalate to full validation when the change exceeds an explicitly stated scope
threshold, crosses enough component boundaries that incremental coverage is no
longer reliable, or lacks a trustworthy baseline. Assess both the proportion
changed and the affected behavior; file count alone is insufficient. Before
running an expensive full check, record the concrete reason and the threshold
crossed. Full runtime regression and full model-byte hashing are separate
decisions: broad runtime changes do not by themselves invalidate unchanged
model-byte acceptance.

Prioritize restoring a tested usable service. Do not expand a deployment
closeout into new optimization work or rebuild an unchanged runtime just to
incorporate documentation. Preserve real provenance and report what was
actually checked; never relabel old evidence as a new execution.
