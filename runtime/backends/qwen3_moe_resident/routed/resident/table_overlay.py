"""Private global-tensormap variant of the already pinned indirect overlay."""
from __future__ import annotations
import difflib
import argparse
import json
import os
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"indirect"))
import overlay as base


def transform(raw):
    indirect,_,_=base.transform(raw)
    text=indirect.decode();changes=[]
    def replace(old,new,label):
        nonlocal text
        base.require(text.count(old)==1,"resident overlay anchor differs: "+label)
        text=text.replace(old,new,1);changes.append(label)
    replace("// Mirage private by-value CUDA parameter. No uploaded descriptor table.",
      "// Mirage immutable activation-time global table; retained by a real Lease.","correct global-table source provenance")
    replace("struct alignas(128) MirageRouteTensorMaps {\n    cute::TmaDescriptor B[8];\n    cute::TmaDescriptor SFB[8];\n};\nstatic_assert(sizeof(cute::TmaDescriptor) == 128);\nstatic_assert(sizeof(MirageRouteTensorMaps) == 2048);\nstatic_assert(alignof(MirageRouteTensorMaps) == 128);",
      "struct alignas(128) MirageAllExpertTensorMaps {\n    cute::TmaDescriptor B[128];\n    cute::TmaDescriptor SFB[128];\n};\nstatic_assert(sizeof(cute::TmaDescriptor) == 128);\nstatic_assert(sizeof(MirageAllExpertTensorMaps) == 32768);\nstatic_assert(alignof(MirageAllExpertTensorMaps) == 128);",
      "immutable128-Expert global descriptor table")
    replace("mirage_sm120_indirect_fp8_gemm(cd_dtype_t* gmem_d","mirage_sm120_resident_fp8_gemm(cd_dtype_t* gmem_d","distinct resident native entry")
    replace("const __grid_constant__ MirageRouteTensorMaps block_maps,","const MirageAllExpertTensorMaps* block_maps,","device table pointer instead of by-value8-route maps")
    replace("const __grid_constant__ cute::TmaDescriptor tensor_map_cd) {",
      "const __grid_constant__ cute::TmaDescriptor tensor_map_cd,\n                             const uint32_t* device_status) {","append caller status pointer (18 parameters)")
    replace("const auto& tensor_map_b_base = block_maps.B[0];","const auto& tensor_map_b_base = block_maps->B[0];","unreachable K-grouped name-resolution reference")
    replace('''        #pragma unroll
        for (uint32_t ordinal = 0; ordinal < 8; ++ordinal) {
            cute::prefetch_tma_descriptor(&block_maps.B[ordinal]);
            cute::prefetch_tma_descriptor(&block_maps.SFB[ordinal]);
        }
''',"","no prefetch.tensormap on global descriptors")
    replace("    cudaGridDependencySynchronize();\n","    cudaGridDependencySynchronize();\n    if (*device_status != 0) return;\n","uniform nonfatal exit before scheduler on failed validation")
    replace('''                const int route_ordinal = __ldg(grouped_layout + m_block_idx * BLOCK_M);
                if (route_ordinal < 0 or route_ordinal >= 8) { asm volatile("trap;"); return; }
''','''                // The preceding single-CTA validator publishes only -1 or a
                // verified eid0..127. This scratch is not a caller route table.
                const int expert_id = __ldg(grouped_layout + m_block_idx * BLOCK_M);
''',"read only sanitized device Expert IDs; no trap")
    replace('''                const auto tma_b_desc = &block_maps.B[route_ordinal];
                const auto tma_sfb_desc = &block_maps.SFB[route_ordinal];''',
'''                const auto tma_b_desc = &block_maps->B[expert_id];
                const auto tma_sfb_desc = &block_maps->SFB[expert_id];
                // Host cudaMemcpy populated these immutable global maps.
                // Each actual TMA issuing thread acquires both128-byte maps.
                // CUDA13.0 requires .sys, not .gpu, for host publication.
                asm volatile("fence.proxy.tensormap::generic.acquire.sys [%0], 128;" ::
                    "l"(reinterpret_cast<uint64_t>(tma_b_desc)) : "memory");
                asm volatile("fence.proxy.tensormap::generic.acquire.sys [%0], 128;" ::
                    "l"(reinterpret_cast<uint64_t>(tma_sfb_desc)) : "memory");''',"TMA leader uses global maps with required acquire.sys")
    replace("// Modifications: by-value route descriptors, private17-argument entry, bounded producer selection, local B/SFB offsets.",
      "// Modifications: immutable global descriptors, private18-argument entry, sanitized GPU eid, acquire.sys and local B/SFB offsets.",
      "record resident source changes")
    # Preserve all actual math and its lifetime/drain logic exactly.
    result=text.encode()
    base.require(result.split(base.MARKER,1)[1]==raw.split(base.MARKER,1)[1],"resident overlay changed consumer/MMA/epilogue")
    record={"source_sha256":base.SOURCE_SHA,"overlay_sha256":base.digest(result),
      "consumer_suffix_sha256":base.digest(raw.split(base.MARKER,1)[1]),"consumer_unchanged":True,
      "scheduler_modified":False,"changes":changes,"device_table_bytes_per_projection":32768,
      "table_alignment":128,"global_descriptor_acquire_scope":"sys","global_descriptor_prefetch":False,
      "publication_reference":"https://docs.nvidia.com/cuda/archive/13.0.0/cuda-c-programming-guide/index.html"}
    patch="".join(difflib.unified_diff(raw.decode().splitlines(True),text.splitlines(True),
      fromfile="installed/sm120_fp8_fp4_gemm_1d1d.cuh",tofile="resident/mirage_sm120_resident_fp8_gemm.cuh"))
    return result,record,patch.encode()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True);p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    try:
        raw=base.regular(a.source);out,record,_=transform(raw)
        base.require(not a.output.exists() and not any(x.is_symlink() for x in (a.output,*a.output.parents)),"output exists/traverses symlink")
        base.require(base.regular(a.source)==raw,"resident source changed during overlay generation")
        pending=a.output.with_suffix(".pending.cuh");base.write_new(pending,out);os.link(pending,a.output);pending.unlink()
        print(json.dumps(record,sort_keys=True))
    except (OSError,ValueError,base.MirageError) as error:p.exit(1,f"resident overlay rejected: {error}\n")


if __name__=="__main__":main()
