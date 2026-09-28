"""Optional affine rank3 weight addressing; unchanged resident validation/math."""
from __future__ import annotations
import argparse
import difflib
import json
import os
from pathlib import Path
import table_overlay

base=table_overlay.base


def transform(raw):
    global_overlay,_,_=table_overlay.transform(raw)
    text=global_overlay.decode();changes=[]
    def replace(old,new,label):
        nonlocal text
        base.require(text.count(old)==1,"affine overlay anchor differs: "+label)
        text=text.replace(old,new,1);changes.append(label)
    replace("// Mirage immutable activation-time global table; retained by a real Lease.",
      "// Mirage immutable by-value rank3 maps; all128 affine Blocks retained by a real Lease.","affine parameter provenance")
    replace("struct alignas(128) MirageAllExpertTensorMaps {\n    cute::TmaDescriptor B[128];\n    cute::TmaDescriptor SFB[128];\n};\nstatic_assert(sizeof(cute::TmaDescriptor) == 128);\nstatic_assert(sizeof(MirageAllExpertTensorMaps) == 32768);\nstatic_assert(alignof(MirageAllExpertTensorMaps) == 128);",
      "struct alignas(128) MirageAffineTensorMaps {\n    cute::TmaDescriptor B;\n    cute::TmaDescriptor SFB;\n};\nstatic_assert(sizeof(cute::TmaDescriptor) == 128);\nstatic_assert(sizeof(MirageAffineTensorMaps) == 256);\nstatic_assert(alignof(MirageAffineTensorMaps) == 128);",
      "256-byte/alignment128 B and SFB parameter pair")
    replace("mirage_sm120_resident_fp8_gemm(cd_dtype_t* gmem_d","mirage_sm120_affine_fp8_gemm(cd_dtype_t* gmem_d",
      "distinct affine native entry")
    replace("const MirageAllExpertTensorMaps* block_maps,",
      "const __grid_constant__ MirageAffineTensorMaps block_maps,","by-value rank3 pair replaces device table pointer")
    replace("const auto& tensor_map_b_base = block_maps->B[0];","const auto& tensor_map_b_base = block_maps.B;",
      "unreachable K-grouped name-resolution reference")
    replace("        cute::prefetch_tma_descriptor(&tensor_map_a_base);\n",
      "        cute::prefetch_tma_descriptor(&tensor_map_a_base);\n        cute::prefetch_tma_descriptor(&block_maps.B);\n        cute::prefetch_tma_descriptor(&block_maps.SFB);\n",
      "parameter-space rank3 maps may use original descriptor prefetch")
    replace('''                const auto tma_b_desc = &block_maps->B[expert_id];
                const auto tma_sfb_desc = &block_maps->SFB[expert_id];
                // Host cudaMemcpy populated these immutable global maps.
                // Each actual TMA issuing thread acquires both128-byte maps.
                // CUDA13.0 requires .sys, not .gpu, for host publication.
                asm volatile("fence.proxy.tensormap::generic.acquire.sys [%0], 128;" ::
                    "l"(reinterpret_cast<uint64_t>(tma_b_desc)) : "memory");
                asm volatile("fence.proxy.tensormap::generic.acquire.sys [%0], 128;" ::
                    "l"(reinterpret_cast<uint64_t>(tma_sfb_desc)) : "memory");''',
'''                const auto tma_b_desc = &block_maps.B;
                const auto tma_sfb_desc = &block_maps.SFB;
                // Only the weight maps are rank3. The sanitized Expert ID is
                // their third coordinate; it is not a route ordinal/Page ID.''',
      "no global descriptor load/acquire; Expert selection moves to coordinate3")
    replace("tma::copy<BLOCK_N, BLOCK_K, 0>(tma_sfb_desc, full_barriers[s], smem_sfb[s], n_block_idx * BLOCK_N, sfb_k, 1);",
      "tma::copy<BLOCK_N, BLOCK_K, 0, char, true>(tma_sfb_desc, full_barriers[s], smem_sfb[s], n_block_idx * BLOCK_N, sfb_k, 1, expert_id);",
      "SFB rank3 load, same128x1x1 int32 transfer footprint")
    replace("tma::copy<BLOCK_K, BLOCK_N, kTMACopySwizzleB, char, kIsBatchedMM>(tma_b_desc, full_barriers[s], smem_b[s], k_idx, n_idx, 1, batch_idx);",
      "tma::copy<BLOCK_K, BLOCK_N, kTMACopySwizzleB, char, true>(tma_b_desc, full_barriers[s], smem_b[s], k_idx, n_idx, 1, expert_id);",
      "B rank3 load, same128x128x1 byte transfer footprint")
    replace("// Modifications: immutable global descriptors, private18-argument entry, sanitized GPU eid, acquire.sys and local B/SFB offsets.",
      "// Modifications: by-value affine rank3 B/SFB, private18-argument entry, sanitized GPU eid as third coordinate; A/SFA/CD remain2D.",
      "record affine-only source changes")
    result=text.encode()
    base.require(result.split(base.MARKER,1)[1]==raw.split(base.MARKER,1)[1],"affine overlay changed consumer/MMA/epilogue")
    record={"source_sha256":base.SOURCE_SHA,"overlay_sha256":base.digest(result),
      "consumer_suffix_sha256":base.digest(raw.split(base.MARKER,1)[1]),"consumer_unchanged":True,
      "scheduler_modified":False,"changes":changes,"weight_addressing":"affine-rank3-by-value",
      "weight_parameter_bytes":256,"weight_parameter_alignment":128,"rank3_maps_per_projection":2,
      "third_coordinate":"validated Expert ID0..127","expert_stride":"activation proves all128 actual Block addresses",
      "global_descriptor_acquire_scope":None,"parameter_descriptor_prefetch":True,
      "rank3_reference":"https://github.com/NVIDIA/cutlass/blob/f3fde58372d33e9a5650ba7b80fc48b3b49d40c8/include/cute/arch/copy_sm90_tma.hpp",
      "tensor_map_reference":"https://docs.nvidia.com/cuda/archive/13.0.0/cuda-driver-api/group__CUDA__TENSOR__MEMORY.html"}
    patch="".join(difflib.unified_diff(raw.decode().splitlines(True),text.splitlines(True),
      fromfile="installed/sm120_fp8_fp4_gemm_1d1d.cuh",tofile="resident/mirage_sm120_affine_fp8_gemm.cuh"))
    return result,record,patch.encode()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True);p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    try:
        raw=base.regular(a.source);out,record,_=transform(raw)
        base.require(not a.output.exists() and not any(x.is_symlink() for x in (a.output,*a.output.parents)),"output exists/traverses symlink")
        base.require(base.regular(a.source)==raw,"affine source changed during overlay generation")
        pending=a.output.with_suffix(".pending.cuh");base.write_new(pending,out);os.link(pending,a.output);pending.unlink()
        print(json.dumps(record,sort_keys=True))
    except (OSError,ValueError,base.MirageError) as error:p.exit(1,f"affine overlay rejected: {error}\n")


if __name__=="__main__":main()
