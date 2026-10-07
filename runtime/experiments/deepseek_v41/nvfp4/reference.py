"""Independent FP64 logical oracle; v1 quantization uses explicit FP32 RN steps.

Checkpoint scales are dequantization multipliers. Pinned SGLang  da64c5c uses
1/input_scale for activation quantization and input_scale*weight_scale_2 for
GEMM alpha. Its pinned FlashInfer 0.6.18 quantizer uses E4M3 RN and E2M1 RN
satfinite; v1 uses correctly rounded division instead of approximate reciprocal.
Zero-scale blocks encode zero; nonfinite inputs fail before publication.
"""
from __future__ import annotations
import math
import struct
from collections.abc import Sequence

E2M1=(0.,.5,1.,1.5,2.,3.,4.,6.)

def f32(x):
    try: return struct.unpack('<f',struct.pack('<f',x))[0]
    except OverflowError: return math.copysign(math.inf,x)

def e2m1_code(x: float) -> int:
    if not math.isfinite(x): raise ValueError('nonfinite activation')
    a=min(6.,abs(x))
    code=min(range(8),key=lambda i:(abs(a-E2M1[i]),i%2))
    return code | (8 if math.copysign(1.,x)<0 else 0)

def e4m3_value(code: int) -> float:
    if code & 128 or code==127: raise ValueError('invalid nonnegative E4M3 scale')
    e,m=code>>3,code&7
    return m*2.**-9 if e==0 else (1+m/8)*2.**(e-7)

E4M3=tuple(e4m3_value(i) for i in range(127))

def reference_quantize(values: Sequence[float], input_scale: float) -> tuple[bytes,bytes]:
    scale=f32(input_scale)
    if not math.isfinite(scale) or scale<=0 or not values or len(values)%16:
        raise ValueError('positive finite FP32 scale and nonempty group16 values required')
    values=[f32(v) for v in values]
    if not all(math.isfinite(v) for v in values): raise ValueError('nonfinite activation')
    packed=bytearray();scales=bytearray()
    for start in range(0,len(values),16):
        block=values[start:start+16]
        sf=min(448.,f32(f32(max(map(abs,block))/6.)/scale))
        code=min(range(127),key=lambda i:(abs(sf-E4M3[i]),i%2))
        scales.append(code)
        multiplier=f32(1./f32(E4M3[code]*scale)) if code else 0.
        q=[e2m1_code(f32(v*multiplier)) for v in block]
        packed.extend(q[i]|q[i+1]<<4 for i in range(0,16,2))
    return bytes(packed),bytes(scales)

def scale_offset(row: int, group: int, k: int) -> int:
    return (row//128)*(k//64)*512+(group//4)*512+(row%32)*16+((row%128)//32)*4+group%4

def permute_scales(logical: bytes, rows: int, k: int) -> bytes:
    if rows<=0 or k<=0 or k%64 or len(logical)!=rows*k//16: raise ValueError('scale shape')
    out=bytearray(((rows+127)//128*128)*(k//16))
    for row in range(rows):
        for group in range(k//16): out[scale_offset(row,group,k)]=logical[row*(k//16)+group]
    return bytes(out)

def unpermute_scales(physical: bytes, rows: int, k: int) -> bytes:
    if len(physical)!=((rows+127)//128*128)*(k//16): raise ValueError('scale extent')
    return bytes(physical[scale_offset(r,g,k)] for r in range(rows) for g in range(k//16))

def dequantize(codes: bytes, scales: bytes, global_scale: float) -> list[float]:
    if len(codes)!=len(scales)*8: raise ValueError('group16 extent')
    return [math.copysign(E2M1[c&7],-1 if c&8 else 1)*e4m3_value(scales[i//16])*global_scale
            for i,c in enumerate(c for byte in codes for c in (byte&15,byte>>4))]

def projection_error_bound(k: int, sum_abs_products: float, exact: float) -> float:
    # gamma_(k+3) covers sequential FP32 accumulation and global scaling;
    # BF16 RN adds u=2^-8 of the bounded result (plus subnormal half-ulp).
    gamma=((k+3)*2.**-24)/(1-(k+3)*2.**-24)
    reduction=gamma*sum_abs_products
    return reduction+2.**-8*(abs(exact)+reduction)+2.**-134
