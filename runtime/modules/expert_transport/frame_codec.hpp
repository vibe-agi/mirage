#pragma once
// Internal framing seam shared by STREAM reads and bounded RDMA ingress.
// Neither header admission nor a successful NIC completion authenticates data.
#include "transport.hpp"

namespace mirage::expert_transport::detail {
using WireHeader = std::array<std::byte, wire_header_bytes>;
[[nodiscard]] IoStatus seal_header(const Digest&, const FrameHeader&,
    std::span<const std::byte>, FrameLimits, WireHeader&, Deadline,
    const std::atomic_bool&) noexcept;
// Output arguments change only on admission. Still UNAUTHENTICATED: do not
// dispatch or publish them until authenticate_body succeeds for this frame.
[[nodiscard]] bool admit_header(const WireHeader&, FrameLimits, std::size_t capacity,
    FrameHeader&, std::size_t& payload_bytes) noexcept;
[[nodiscard]] IoStatus authenticate_body(const Digest&, const WireHeader&,
    std::span<const std::byte>, Deadline, const std::atomic_bool&) noexcept;
}  // namespace mirage::expert_transport::detail
