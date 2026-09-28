#include "remote_shared_runtime.hpp"

#include <cstdlib>
#include <iostream>

namespace d = mirage::experiments::glm_moe_dsa::dual_node;

namespace {

void require(const bool value, const char* message) {
  if (!value) {
    std::cerr << message << '\n';
    std::exit(1);
  }
}

d::RemoteSharedTicket ticket(const std::uint64_t session = 1,
                             const std::uint64_t position = 2,
                             const std::uint32_t layer = 3) {
  return {session, position, layer,
          reinterpret_cast<const void*>(std::uintptr_t{0x1000}),
          reinterpret_cast<void*>(std::uintptr_t{0x2000})};
}

void remote_and_fallback_are_single_flight() {
  d::detail::RemoteSharedProtocol protocol;
  const auto first = ticket();
  require(protocol.stage(first, true) &&
              protocol.consume(first) == d::detail::RemoteSharedAction::remote &&
              protocol.complete() && protocol.usable(),
          "remote result did not complete one exact flight");
  const auto second = ticket(1, 2, 4);
  require(protocol.stage(second, false) &&
              protocol.consume(second) ==
                  d::detail::RemoteSharedAction::fallback &&
              protocol.complete() && protocol.usable(),
          "zero-route fallback did not complete one exact flight");
  protocol.finish();
  protocol.finish();
  require(!protocol.usable(), "finish was not terminal/idempotent");
}

void mismatches_fail_sticky() {
  for (unsigned field = 0; field != 5; ++field) {
    d::detail::RemoteSharedProtocol protocol;
    const auto expected = ticket();
    require(protocol.stage(expected, true), "failure fixture stage failed");
    auto actual = expected;
    if (field == 0) ++actual.session_id;
    if (field == 1) ++actual.position;
    if (field == 2) ++actual.layer;
    if (field == 3)
      actual.hidden = reinterpret_cast<const void*>(std::uintptr_t{0x3000});
    if (field == 4)
      actual.stream = reinterpret_cast<void*>(std::uintptr_t{0x4000});
    require(protocol.consume(actual) ==
                    d::detail::RemoteSharedAction::reject &&
                protocol.poisoned() && !protocol.usable() &&
                !protocol.stage(expected, true),
            "ticket mismatch did not fail sticky");
  }
  d::detail::RemoteSharedProtocol duplicate;
  require(duplicate.stage(ticket(), true) &&
              !duplicate.stage(ticket(), true) && duplicate.poisoned(),
          "duplicate stage was accepted");
  d::detail::RemoteSharedProtocol invalid;
  auto bad = ticket();
  bad.hidden = nullptr;
  require(!invalid.stage(bad, true) && invalid.poisoned(),
          "invalid ticket was accepted");
}

}  // namespace

int main() {
  remote_and_fallback_are_single_flight();
  mismatches_fail_sticky();
  std::cout << "remote shared single-flight protocol PASS\n";
}
