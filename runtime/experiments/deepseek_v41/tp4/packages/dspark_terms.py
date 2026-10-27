"""The DSpark drafter's reserve terms -> <stage>/dspark/m9a-terms.json (stdout).

    python3 - STAGE RANK SOURCE RESIDENT_STATES HEAD_NUMERICS < dspark_terms.py

Run in the build image with PYTHONPATH=/src/src:/src after tp4-dspark-adopt compiled the rank's
drafter Plan (the logic of m9a_dspark_adopt_bc70.sh, which built the production drafters).
bank_bytes is MIRAGE_V41_DSPARK_BANK_BYTES; ceiling_bytes the --ceiling of tp4-dspark-bind:
for the BF16 head (M12) the Plan derives the pinned TP4_DSPARK_RESERVE_BYTES exactly; for the
FP8 head (H8) the drafter is larger by at most the FP8 copy of the head quarter and its ceiling
is its own derived reserve (the TP4 profile's pinned term understates it by that copy; the serve's
Rule H floor after activation is enforced -- OPERATIONS.md "Known gaps").
"""
import dataclasses
import hashlib
import json
import sys
from pathlib import Path

from mirage.adapters import deepseek_v41_dspark as d
from mirage.adapters.deepseek_v41_dspark_plan import deepseek_v41_dspark_reserve_bytes
from mirage.adapters.deepseek_v41_tp_profile import TP4_DSPARK_RESERVE_BYTES

stage, rank, source, states, head = Path(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
plan_path = stage / "dspark" / "model" / "plan.json"
plan = json.loads(plan_path.read_bytes())
inv = dataclasses.replace(d.load_inventory(source), head_numerics=head)
terms = deepseek_v41_dspark_reserve_bytes(plan, inv, rank, resident_states=states)
if head == "bf16":
    assert terms["total"] == TP4_DSPARK_RESERVE_BYTES, (head, terms["total"], TP4_DSPARK_RESERVE_BYTES)
else:
    copy = 32320 * 5120 + 1010 * 160
    assert 0 < terms["total"] - TP4_DSPARK_RESERVE_BYTES <= copy + 2 * 1024**2, (head, terms["total"])
ceiling = TP4_DSPARK_RESERVE_BYTES if head == "bf16" else terms["total"]
print(json.dumps({"tp_rank": rank, "resident_states": states, "head_numerics": head, "terms": terms,
                  "bank_bytes": terms["runtime_state_bank"], "ceiling_bytes": ceiling,
                  "plan_sha256": hashlib.sha256(plan_path.read_bytes()).hexdigest()},
                 indent=2, sort_keys=True))
