#pragma once
namespace mirage::backends::qwen3_moe_resident::embedded {
// Host Driver fixture only, not an executable cubin.
inline constexpr unsigned char qwen3_qk_prepare_cubin[]{0x7f, 'E', 'L', 'F'};
inline constexpr char qwen3_qk_prepare_cubin_sha256[] = "host-fixture-only";
inline constexpr char qwen3_qk_prepare_source_sha256[] = "host-fixture-only";
}
