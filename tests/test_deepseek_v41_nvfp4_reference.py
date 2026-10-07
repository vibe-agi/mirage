"""Independent logical NVFP4 encoding and offline scale-layout contract."""
import math
import pytest
from runtime.experiments.deepseek_v41.nvfp4.reference import (
    reference_quantize, e2m1_code, e4m3_value, permute_scales, unpermute_scales,
    projection_error_bound,
)


def test_ties_sign_underflow_saturation():
    assert [e2m1_code(x) for x in [0.75, 1.75, 3.5]] == [2, 4, 6]
    assert [e2m1_code(x) for x in [0., -0., 1e-20, -1e-20, 1e20, -1e20]] == [0,8,0,8,7,15]


@pytest.mark.parametrize('value', [float('nan'), float('inf'), -float('inf')])
def test_nonfinite_rejected(value):
    with pytest.raises(ValueError): reference_quantize([value]*16, 1.)


@pytest.mark.parametrize('scale', [0., -1., float('nan'), float('inf')])
def test_bad_global_scale(scale):
    with pytest.raises(ValueError): reference_quantize([0.]*16, scale)


def test_logical_bytes_and_distinct_scales():
    values = [0., -0., .75, 1.75, 3.5, 6.] + [0.]*10
    codes, scales = reference_quantize(values, 1.)
    assert codes == bytes([0x80,0x42,0x76,0,0,0,0,0])
    assert scales == bytes([0x38])
    gate_input_scale, up_input_scale = 1., .3
    assert gate_input_scale != up_input_scale
    assert reference_quantize(values, gate_input_scale) != reference_quantize(values, up_input_scale)
    assert reference_quantize([0.]*16, 1.) == (bytes(8), bytes(1))
    assert reference_quantize([1e-20]*16, 1.) == (bytes(8), bytes(1))


@pytest.mark.parametrize('rows,k', [(1,128),(128,2304),(2304,5120),(5120,2304)])
def test_offline_scale_roundtrip(rows,k):
    logical=bytes(i%127 for i in range(rows*k//16))
    physical=permute_scales(logical,rows,k)
    assert len(physical)==((rows+127)//128*128)*(k//16)
    assert unpermute_scales(physical,rows,k)==logical


def test_derived_bound():
    assert projection_error_bound(5120, 10., 1.) > 1/256
    assert e4m3_value(0x7e)==448.
    with pytest.raises(ValueError): reference_quantize([1.]*15,1.)
