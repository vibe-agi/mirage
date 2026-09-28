#pragma once

namespace mirage::backends::glm_moe_dsa_resident::embedded {
// Host Driver sentinel only; production embeds the hash-bound captured ELF.
inline constexpr unsigned char norm_rope_cubin[]{1};
}  // namespace mirage::backends::glm_moe_dsa_resident::embedded
