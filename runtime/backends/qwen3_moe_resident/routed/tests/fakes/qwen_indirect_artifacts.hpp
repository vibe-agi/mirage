#pragma once
#include "qwen_routed_artifacts.hpp"
namespace mirage::backends::qwen3_moe_resident::routed_embedded {
inline constexpr GemmArtifact indirect_w13{w13_cubin,"indirect_w13",1536,2048,92672,w13.tma};
inline constexpr GemmArtifact indirect_w2{w2_cubin,"indirect_w2",2048,768,92672,w2.tma};
inline constexpr unsigned char indirect_glue_cubin[]{5};
inline constexpr const char* indirect_quantize_entry="mirage_qwen_indirect_quantize";
inline constexpr const char* indirect_swiglu_entry="mirage_qwen_indirect_swiglu";
}
