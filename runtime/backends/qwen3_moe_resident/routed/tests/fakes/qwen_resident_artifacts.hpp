#pragma once
#include "qwen_routed_artifacts.hpp"
namespace mirage::backends::qwen3_moe_resident::routed_embedded {
#if MIRAGE_QWEN3_RESIDENT_AFFINE
inline constexpr bool resident_affine=true;
#else
inline constexpr bool resident_affine=false;
#endif
inline constexpr GemmArtifact resident_w13{w13_cubin,"resident_w13",1536,2048,92672,w13.tma};
inline constexpr GemmArtifact resident_w2{w2_cubin,"resident_w2",2048,768,92672,w2.tma};
inline constexpr unsigned char resident_glue_cubin[]{6};
}
