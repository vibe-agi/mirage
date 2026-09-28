#pragma once
#include "artifact_contract.hpp"
namespace mirage::backends::qwen3_moe_resident::routed_embedded {
inline constexpr std::size_t local_rows=64;
inline constexpr unsigned char w13_cubin[]{1},w2_cubin[]{2},glue_cubin[]{3};
inline constexpr unsigned char batch_glue_cubin[]{4};
inline constexpr GemmArtifact w13{w13_cubin,"w13",1536,2048,92672,{{
  {{2048,64},{128,64},2048,1,128}, {{2048,1536},{128,128},2048,1,128},
  {{64,4},{64,1},256,4,0}, {{1536,4},{128,1},6144,4,0},
  {{1536,64},{64,64},3072,2,128}}}};
inline constexpr GemmArtifact w2{w2_cubin,"w2",2048,768,92672,{{
  {{768,64},{128,64},768,1,128}, {{768,2048},{128,128},768,1,128},
  {{64,2},{64,1},256,4,0}, {{2048,2},{128,1},8192,4,0},
  {{2048,64},{64,64},4096,2,128}}}};
}
