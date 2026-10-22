import pytest

from mirage.adapters.deepseek_v41_tp4_overlay import PATCH, column_quarter, validate_overlay
from mirage.errors import MirageError


def test_quarters_reconstruct_rows_without_transpose_or_dtype_conversion():
    raw = bytes(range(64))
    quarters = [column_quarter(raw, (4, 16), rank) for rank in range(4)]
    rebuilt = b"".join(q[row*4:(row+1)*4] for row in range(4) for q in quarters)
    assert rebuilt == raw
    assert quarters[2][:4] == bytes([8, 9, 10, 11])
    for rank in (-1, 4):
        with pytest.raises(MirageError):
            column_quarter(raw, (4, 16), rank)
    with pytest.raises(MirageError):
        column_quarter(raw[:-1], (4, 16), 0)


def test_overlay_rejects_wrong_release_and_missing_rank():
    value = {**PATCH, "resident_pack_sha256": [str(i) * 64 for i in range(4)]}
    validate_overlay(value)
    with pytest.raises(MirageError):
        validate_overlay({**value, "sha256": "0" * 64})
    with pytest.raises(MirageError):
        validate_overlay({**value, "resident_pack_sha256": value["resident_pack_sha256"][:3]})
