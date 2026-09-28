#pragma once

namespace mirage::backends::glm_moe_dsa_resident::embedded {
// Host Driver sentinel only; production embeds the bound HAS_INDEXER=False ELF.
inline constexpr unsigned char norm_rope_shared_cubin[]{2};
}  // namespace mirage::backends::glm_moe_dsa_resident::embedded
