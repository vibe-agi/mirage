"""Hash-admit the installed reference and produce one private addressing overlay.

Build-only; does not modify the installation, scheduler, consumer or CUDA math.
"""
from __future__ import annotations
import argparse
import difflib
import hashlib
import json
import os
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[4]
sys.path.insert(0,str(REPO/"src"))
from mirage.io_reader import BufferedPreadReader
from mirage.errors import MirageError

SOURCE_SHA="21b18f54b16fdc4903638471ffc7c6185b52d94de3006e984d70749a979d4aef"
SCHEDULER_SHA="3976bb0b8ab4eb527c61d063248ed7818f34305d2b581991d2417c5eed0b7037"
TMA_COPY_SHA="a9e96e9aa57d2a18162f57b7ffd7646b3d29209a3a6c919fd81f7864561936cc"
DEEPGEMM_REVISION="8b1392b978f5a03c828dd1711090d7fb50958b8a"
VLLM_REVISION="487ecf187d3dfe74d2cf6119a92881dba403c219"
MARKER=b"    // CONSUMER WARP GROUPS (math warps, 232 regs)\n"
LICENSE_SHA="6c73a30c14a2938abaa6afe98ebb19e6d81dac5bd4ace0cb05c61c20afa37b85"


def require(yes,message):
    if not yes:raise ValueError(message)


def digest(raw):return hashlib.sha256(raw).hexdigest()


def regular(path,maximum=8*1024*1024):
    require(not any(p.is_symlink() for p in (path,*path.parents)),"control file traverses a symlink")
    reader=BufferedPreadReader(path)
    try:
        require(reader.identity.size<=maximum,"source/artifact exceeds its finite bound")
        raw=reader.read_exact(0,reader.identity.size,str(path)) if reader.identity.size else b""
        reader.verify_unchanged()
        return raw
    finally:
        reader.close()


def write_new(path,payload):
    require(not any(p.is_symlink() for p in (path,*path.parents)),"output traverses a symlink")
    with path.open("xb") as f:
        f.write(payload);f.flush();os.fsync(f.fileno())


def transform(raw):
    require(digest(raw)==SOURCE_SHA,"installed DeepGEMM source SHA differs")
    license=regular(REPO/"third_party/native-kernels/LICENSE.deepgemm.txt",65536)
    require(digest(license)==LICENSE_SHA,"DeepGEMM license differs")
    original=raw.decode();text=original
    changes=[]
    def replace(old,new,label):
        nonlocal text
        require(text.count(old)==1,"overlay anchor is not unique: "+label)
        text=text.replace(old,new,1);changes.append(label)
    replace("namespace deep_gemm {\n",'''namespace deep_gemm {

// Mirage private by-value CUDA parameter. No uploaded descriptor table.
struct alignas(128) MirageRouteTensorMaps {
    cute::TmaDescriptor B[8];
    cute::TmaDescriptor SFB[8];
};
static_assert(sizeof(cute::TmaDescriptor) == 128);
static_assert(sizeof(MirageRouteTensorMaps) == 2048);
static_assert(alignof(MirageRouteTensorMaps) == 128);
''',"add2048-byte/alignment128 B/SFB parameter type")
    replace("sm120_fp8_fp4_gemm_1d1d_impl(cd_dtype_t* gmem_d", "mirage_sm120_indirect_fp8_gemm(cd_dtype_t* gmem_d",
            "give private kernel a distinct native symbol")
    replace('''                             const __grid_constant__ cute::TmaDescriptor tensor_map_a_base,
                             const __grid_constant__ cute::TmaDescriptor tensor_map_b_base,
                             const __grid_constant__ cute::TmaDescriptor tensor_map_sfa,
                             const __grid_constant__ cute::TmaDescriptor tensor_map_sfb,
                             const __grid_constant__ cute::TmaDescriptor tensor_map_cd) {''',
'''                             const __grid_constant__ cute::TmaDescriptor tensor_map_a_base,
                             const __grid_constant__ MirageRouteTensorMaps block_maps,
                             const __grid_constant__ cute::TmaDescriptor tensor_map_sfa,
                             const __grid_constant__ cute::TmaDescriptor tensor_map_cd) {''',"freeze17-parameter A/Blocks/SFA/CD order")
    replace("    namespace sm120_mma = mma::sm120;\n",'''    namespace sm120_mma = mma::sm120;
    DG_STATIC_ASSERT(kGemmType == GemmType::MGroupedContiguous and SHAPE_M == 0 and kNumGroups == 128,
                     "Mirage indirect accepts only the frozen M-grouped family");
    DG_STATIC_ASSERT((SHAPE_N == 1536 and SHAPE_K == 2048) or (SHAPE_N == 2048 and SHAPE_K == 768),
                     "Mirage indirect accepts only the admitted Qwen projections");
    DG_STATIC_ASSERT(kGranKA == 128 and kGranKB == 128 and BLOCK_M == 64 and BLOCK_N == 128 and BLOCK_K == 128
                     and kSwizzleAMode == 128 and kSwizzleBMode == 128 and kSwizzleCDMode == 128
                     and kNumStages == 3 and kNumTMAThreads == 128 and kNumMathThreads == 256 and kNumSMs == 48
                     and not kWithAccumulation and not kIsFP4 and not kBIsFP4 and not kAIsFP4 and kBKMajor
                     and not kKGroupedConstantStride and kEpiSubM == 64 and kSplitKFactor == 1,
                     "Mirage indirect template geometry differs");
    DG_STATIC_ASSERT(cute::is_same_v<cd_dtype_t, cutlass::bfloat16_t> and
                     cute::is_same_v<epilogue_type_t, epilogue::transform::EpilogueIdentity>,
                     "Mirage indirect output arithmetic differs");
    // Name resolution for the unchanged, compile-time-disabled K-grouped arm.
    // This is a reference to parameter storage, never a local descriptor copy.
    const auto& tensor_map_b_base = block_maps.B[0];
''',"restrict unsupported template families without changing math")
    replace("        cute::prefetch_tma_descriptor(&tensor_map_b_base);\n",'''        #pragma unroll
        for (uint32_t ordinal = 0; ordinal < 8; ++ordinal) {
            cute::prefetch_tma_descriptor(&block_maps.B[ordinal]);
            cute::prefetch_tma_descriptor(&block_maps.SFB[ordinal]);
        }
''',"prefetch immutable route descriptors")
    replace("        cute::prefetch_tma_descriptor(&tensor_map_sfb);\n","","remove old single-SFB prefetch")
    replace('''                constexpr bool kBGroupOffset = not (kGemmType == GemmType::Normal or kGemmType == GemmType::KGroupedContiguous);
                const uint32_t n_idx = scheduler.template get_global_idx<kBGroupOffset>(shape_n, BLOCK_N, n_block_idx, m_block_idx);''',
'''                const int route_ordinal = __ldg(grouped_layout + m_block_idx * BLOCK_M);
                if (route_ordinal < 0 or route_ordinal >= 8) { asm volatile("trap;"); return; }
                const uint32_t n_idx = n_block_idx * BLOCK_N;''',"select bounded original route ordinal and remove B Expert offset")
    replace("                const auto tma_b_desc = (kGemmType == GemmType::KGroupedContiguous ? gmem_tm_b : &tensor_map_b_base);",
'''                const auto tma_b_desc = &block_maps.B[route_ordinal];
                const auto tma_sfb_desc = &block_maps.SFB[route_ordinal];''',"read B/SFB directly from by-value parameter storage")
    replace('''                        constexpr bool kSFBGroupOffset = not (kGemmType == GemmType::Normal);
                        sfb_k = scheduler.template get_global_idx<kSFBGroupOffset, sched::IndexType::SF_K>(
                            shape_sfb_k, 1, kb / kNumSFBStagesPerLoad, m_block_idx);''',
'''                        sfb_k = kb / kNumSFBStagesPerLoad;''',"remove independent-Block SFB Expert offset")
    replace("tma::copy<BLOCK_N, BLOCK_K, 0>(&tensor_map_sfb,", "tma::copy<BLOCK_N, BLOCK_K, 0>(tma_sfb_desc,",
            "use selected SFB descriptor for TMA load")
    provenance=("// SPDX-License-Identifier: MIT\n/*\n"+license.decode()+"*/\n"
      "// Mirage addressing-only overlay; original installation is never modified.\n"
      f"// Source SHA-256: {SOURCE_SHA}\n// Declared DeepGEMM revision: {DEEPGEMM_REVISION}\n"
      f"// Actual vLLM reference revision: {VLLM_REVISION}\n"
      "// Exact installed source bytes are pinned; wheel metadata is not a reconstructed source HEAD.\n"
      "// Modifications: by-value route descriptors, private17-argument entry, bounded producer selection, local B/SFB offsets.\n"
      "// Scheduler and complete consumer/MMA/epilogue bytes are unchanged.\n")
    result=provenance.encode()+text.encode()
    require(raw.count(MARKER)==1 and result.count(MARKER)==1,"consumer marker differs")
    consumer=raw.split(MARKER,1)[1]
    require(result.split(MARKER,1)[1]==consumer,"overlay modified consumer/MMA/epilogue")
    patch="".join(difflib.unified_diff(original.splitlines(True),text.splitlines(True),
          fromfile="installed/sm120_fp8_fp4_gemm_1d1d.cuh",tofile="overlay/mirage_sm120_indirect_fp8_gemm.cuh"))
    return result,{"source_sha256":SOURCE_SHA,"overlay_sha256":digest(result),"consumer_suffix_sha256":digest(consumer),
      "consumer_suffix_bytes":len(consumer),"scheduler_modified":False,"changes":changes},patch.encode()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True);p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    try:
        source=regular(a.source)
        out,record,_=transform(source)
        require(not a.output.exists(),"output already exists; previous evidence is immutable")
        require(regular(a.source)==source,"installed source changed during overlay generation")
        pending=a.output.with_suffix(".pending.cuh");write_new(pending,out)
        os.link(pending,a.output);pending.unlink()
        print(json.dumps(record,sort_keys=True))
    except (OSError,ValueError,MirageError) as error:p.exit(1,f"indirect overlay rejected: {error}\n")


if __name__=="__main__":main()
