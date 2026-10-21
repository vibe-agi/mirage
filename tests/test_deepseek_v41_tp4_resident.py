"""World-4 Resident recipes and the rank-local compiler (byte level)."""

from __future__ import annotations

import hashlib
import math

import pytest

from test_deepseek_v41_tp4_plan import native, plans  # noqa: F401  (fixtures)

from mirage.adapters.deepseek_v41_resident import (
    DeepseekV41ResidentCompiler,
    compile_deepseek_v41_rank_resident_recipes,
)
from mirage.errors import MirageError
from mirage.package import SourceTensorIdentity
from mirage.resident_build import ResidentBuildRecipe
from mirage.source_reader import SourceTensorPayload


@pytest.mark.parametrize("rank", range(4))
def test_tp4_recipes_close_the_plan_with_quarter_transforms(native, plans, rank):  # noqa: F811
    _, contract = native
    plan = plans[rank]
    recipes = compile_deepseek_v41_rank_resident_recipes(contract, plan, rank)
    assert [v for r in recipes for v in r.view_ids] == [o["view_id"] for o in plan["resident_operands"]]
    transforms = {}
    for recipe in recipes:
        transforms.setdefault(recipe.transform_id, []).append(recipe.view_ids[0])
    assert set(transforms) == {"literal", "identity", "bf16-to-fp32",
                               f"tp4-rank{rank}-rows", f"tp4-rank{rank}-columns",
                               f"tp4-rank{rank}-rows-bf16-to-fp32"}
    assert transforms[f"tp4-rank{rank}-rows-bf16-to-fp32"] == [f"resident.head.weight.rank{rank}"]
    assert all(".wo_b." in v for v in transforms[f"tp4-rank{rank}-columns"])
    assert len(transforms[f"tp4-rank{rank}-columns"]) == 80
    rows = transforms[f"tp4-rank{rank}-rows"]
    # embed + per layer: wq_b (2), attn_sink, wo_a (2); the shared expert stays whole
    # (the head quarter is the widening rows transform)
    assert len(rows) == 1 + 40 * 5
    assert all(v.endswith(f".rank{rank}") for v in rows + transforms[f"tp4-rank{rank}-columns"])


def test_tp4_recipes_reject_another_ranks_plan(native, plans):  # noqa: F811
    _, contract = native
    with pytest.raises(MirageError):
        compile_deepseek_v41_rank_resident_recipes(contract, plans[1], 2)


def _payload(name, shape, width, seed):
    size = math.prod(shape) * width
    data = bytes((i * 131 + seed) % 251 for i in range(size))
    identity = SourceTensorIdentity(name, "shard", 0, size, hashlib.sha256(data).hexdigest())
    return data, identity


@pytest.mark.parametrize("axis", ("rows", "columns"))
def test_tp4_compiler_quarters_partition_the_tensor(axis):
    shape, width = (8, 12), 2
    data, identity = _payload("t", shape, width, 7)

    class Source:  # the recipe's source descriptor only needs .shape
        pass

    source = Source()
    source.shape = shape
    rows = []
    for rank in range(4):
        view_id = f"resident.t.rank{rank}"
        recipe = ResidentBuildRecipe(view_id, f"tp4-rank{rank}-{axis}", (view_id,), (source,))
        compiler = DeepseekV41ResidentCompiler({view_id: recipe})
        (view,) = compiler(recipe, (SourceTensorPayload(data, identity),))
        rows.append(view.payload)
    if axis == "rows":
        assert b"".join(rows) == data
    else:
        stride = shape[1] * width
        quarter = stride // 4
        rebuilt = b"".join(rows[rank][row * quarter:(row + 1) * quarter]
                           for row in range(shape[0]) for rank in range(4))
        assert rebuilt == data
    for bad in ("tp4-rank4-rows", "tp2-rank2-rows", "tp3-rank0-rows"):
        recipe = ResidentBuildRecipe("resident.t.rank2", bad, ("resident.t.rank2",), (source,))
        with pytest.raises(MirageError):
            DeepseekV41ResidentCompiler({"resident.t.rank2": recipe})(
                recipe, (SourceTensorPayload(data, identity),))
