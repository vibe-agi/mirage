// Mirage L3 Shared Armv8-A Hardware SHA-256 Block Accelerator for Worker-Local NVMe Prefix Caches.
// Used by Kimi K3.1 (PP4 / TP4 / V2) and future native engines on GB10 (aarch64 +crypto).
#include <arm_neon.h>
#include <cstdint>

namespace glm53_media {
void arm_sha256_block(std::uint32_t* state, const std::uint8_t* p, const std::uint32_t* k) {
  uint32x4_t a = vld1q_u32(state), e = vld1q_u32(state + 4);
  const auto first = a, second = e;
  uint32x4_t words[4];
  for (int i = 0; i < 4; ++i)
    words[i] = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(p + 16 * i)));
  // The Arm instructions consume four SHA-256 rounds at a time. Rotate
  // the schedule in four registers without changing the stream format.
  for (int i = 0; i < 16; ++i) {
    auto& w = words[i % 4];
    const auto wk = vaddq_u32(w, vld1q_u32(k + 4 * i));
    const auto prev = a;
    a = vsha256hq_u32(a, e, wk);
    e = vsha256h2q_u32(e, prev, wk);
    if (i < 12)
      w = vsha256su1q_u32(vsha256su0q_u32(w, words[(i + 1) % 4]), words[(i + 2) % 4], words[(i + 3) % 4]);
  }
  vst1q_u32(state, vaddq_u32(a, first));
  vst1q_u32(state + 4, vaddq_u32(e, second));
}
}  // namespace glm53_media
