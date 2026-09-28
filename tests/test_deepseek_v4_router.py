import struct
from array import array

import pytest

from runtime.experiments.deepseek_v4.build_router_probe import (
    fp32_router_weight,
    validate_hash_table,
)


def test_router_operand_conversion_and_table_boundary():
    source = struct.pack("<HH", 0x3F80, 0xC020)
    assert fp32_router_weight(source) == struct.pack("<ff", 1.0, -2.5)
    validate_hash_table(array("q", [0, 2, 1, 3]).tobytes(), 4, 2)
    for values in ([0, 0], [0, 4]):
        with pytest.raises(ValueError):
            validate_hash_table(array("q", values).tobytes(), 4, 2)
    with pytest.raises(ValueError):
        validate_hash_table(b"\x00" * 8, 4, 2)
