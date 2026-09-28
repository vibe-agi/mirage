#pragma once
namespace mirage::backends::qwen3_moe_resident::embedded {
// A host-only external Driver fixture image tag, never a GPU artifact.
inline constexpr unsigned char basic_cubin[]{0x7f, 'E', 'L', 'F'};
inline constexpr const char* basic_cubin_sha256 = "host-fixture-not-a-cubin";
inline constexpr const char* basic_source_sha256 = "host-fixture-not-a-source-pin";
}
