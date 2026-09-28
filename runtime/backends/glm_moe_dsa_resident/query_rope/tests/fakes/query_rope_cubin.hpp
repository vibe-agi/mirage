#pragma once

namespace mirage::backends::glm_moe_dsa_resident::embedded {
// External Driver sentinel only. Production embeds the original hash-bound ELF.
inline constexpr unsigned char query_rope_cubin[]{1};
}  // namespace mirage::backends::glm_moe_dsa_resident::embedded
