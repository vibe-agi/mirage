// A4 paged Expert pool: the serve-side policy (paged_experts.hpp) of a TP4
// rank admitted with full_expert_residency false.
#include "paged_experts.hpp"

#include <iostream>
#include <string>

namespace serve = mirage::experiments::deepseek_v41::serve;
namespace paged = serve::paged_experts;

namespace {
int failures = 0;
void check(bool ok, const std::string& what) {
  if (!ok) {
    std::cerr << "FAIL " << what << '\n';
    ++failures;
  }
}
}  // namespace

int main() {
  serve::TpGroupRankBudget full{}, bounded{};
  full.full_expert_residency = true;
  full.prewarm_blocks = 15360;
  bounded.full_expert_residency = false;
  bounded.expert_slots = 7680;
  bounded.prewarm_blocks = 1000;
  check(paged::expected_prewarm(full) == serve::tp4::expert_blocks, "full pool prewarms every block");
  check(paged::expected_prewarm(bounded) == 1000, "paged pool prewarms its admitted count");
  bounded.prewarm_blocks = 0;
  check(paged::expected_prewarm(bounded) == 0, "paged pool without prewarm");

  check(!paged::refusal(nullptr, false).empty(), "span Windows unset (default on) is refused");
  check(!paged::refusal("1", false).empty(), "span Windows on is refused");
  check(!paged::refusal("0", true).empty(), "DSpark is refused");
  check(paged::refusal("0", false).empty(), "span Windows off without DSpark admits");

  // Production: 40 Windows of 44 demand slots leave three span sets; a paged
  // rank (no Windows) reserves as many; TP2 stores (not paged) are unchanged.
  check(paged::reserved_demand_slots(false, 40) == 40, "full TP4 rank reserves its Windows' slots");
  check(paged::reserved_demand_slots(true, 0) == 40, "paged rank keeps three span sets");
  check(paged::reserved_demand_slots(false, 0) == 0, "a store without Windows reserves none");

  std::array<std::byte, 32> connection{};
  for (std::size_t i = 0; i < connection.size(); ++i) connection[i] = static_cast<std::byte>(i * 7 + 1);
  check(paged::span_mode_connection(connection, true) == connection, "production connection identity unchanged");
  const auto off = paged::span_mode_connection(connection, false);
  check(off != connection && off == paged::span_mode_connection(connection, false),
        "Lease-set span mode folds into the connection identity, deterministically");
  auto other = connection;
  other[0] = std::byte{0xff};
  check(paged::span_mode_connection(other, false) != off, "the folded identity still depends on the base");

  if (failures != 0) {
    std::cerr << failures << " paged Expert policy check(s) failed\n";
    return 1;
  }
  std::cout << "paged_experts PASS\n";
  return 0;
}
