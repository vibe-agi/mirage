#pragma once
#include "artifact_contract.hpp"

// CPU-only CUDA-system-boundary fixture. NOT cubins or measured TMA evidence.
// Real CUDA builds can only include tools/embed.py's hash-admitted output.
namespace mirage::backends::qwen3_moe_resident::embedded {
inline constexpr unsigned char qkv_image[]{0x10}, output_image[]{0x11}, quant_cubin[]{0x12};
inline constexpr std::array<TmaRecipe, 5> synthetic_maps{{
    {{16, 16}, {16, 16}, 16, 1, 0}, {{16, 16}, {16, 16}, 16, 1, 0},
    {{4, 4}, {4, 4}, 16, 4, 0}, {{4, 4}, {4, 4}, 16, 4, 0},
    {{8, 8}, {8, 8}, 16, 2, 0}}};
inline constexpr GemmArtifact qkv{qkv_image, "qkv_fixture", 5120, 2048, 98816, synthetic_maps};
inline constexpr GemmArtifact attention_output{output_image, "output_fixture", 2048, 4096, 95872, synthetic_maps};
// Deliberately synthetic dynamic-row artifacts for host Plugin tests only.
inline constexpr GemmArtifact qkv_batch_fixture{qkv_image, "qkv_batch_fixture", 5120, 2048, 65536, synthetic_maps};
inline constexpr GemmArtifact output_batch_fixture{output_image, "output_batch_fixture", 2048, 4096, 65536, synthetic_maps};
inline constexpr const GemmArtifact* qkv_prefill = &qkv_batch_fixture;
inline constexpr const GemmArtifact* attention_output_prefill = &output_batch_fixture;
}
