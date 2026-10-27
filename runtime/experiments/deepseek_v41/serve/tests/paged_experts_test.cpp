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
  full.expert_blocks = serve::tp4::expert_blocks;  // admission sets the stage's block count
  full.prewarm_blocks = 15360;
  bounded.full_expert_residency = false;
  bounded.expert_slots = 7680;
  bounded.prewarm_blocks = 1000;
  check(paged::expected_prewarm(full) == serve::tp4::expert_blocks, "full pool prewarms every block");
  serve::TpGroupRankBudget stage = full;  // a (4,2) stage: its 20 layers' 7,680 blocks
  stage.expert_blocks = 7680;
  stage.prewarm_blocks = 7680;
  check(paged::expected_prewarm(stage) == 7680, "full stage pool prewarms every block of the stage");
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

  check(paged::report_steps(nullptr) == 256 && paged::report_steps("") == 256, "paging line default");
  check(paged::report_steps("0") == 0 && paged::report_steps("1000") == 1000 &&
            paged::report_steps("1000000000") == 1'000'000'000,
        "paging line steps parsed");
  for (const char* bad : {"-1", "12a", "1000000001", "99999999999999999999", " 5"}) {
    bool refused = false;
    try {
      static_cast<void>(paged::report_steps(bad));
    } catch (const std::invalid_argument&) {
      refused = true;
    }
    check(refused, std::string("paging line steps refused: ") + bad);
  }
  mirage::ExpertStoreCounters last{}, now{};
  last.decode_lookups = 100;
  last.decode_hits = 60;
  now.decode_lookups = 340;     // 240 lookups: one token of 40 layers x 6
  now.decode_hits = 60 + 150;
  now.decode_ring_hits = 30;    // 180 hits
  now.decode_misses = 60;
  now.decode_miss_bytes = 60ULL * 5'050'368;
  now.decode_stall_ns = 50'500'000;
  now.prefill_bytes = 1'939'341'312;
  const auto line = paged::paging_line(2, 1, now, last);
  check(line.find("rank=2 steps=1 decode lookups=240 hits=180 misses=60 hit_rate=0.750 miss_mb=303 "
                  "stall_ms_per_step=50.500 | prefill lookups=0 stream_mb=1939 stall_ms=0") != std::string::npos,
        "paging line: " + line);
  check(paged::paging_line(0, 0, last, last).find("hit_rate=1.000") != std::string::npos, "idle paging line");

  if (failures != 0) {
    std::cerr << failures << " paged Expert policy check(s) failed\n";
    return 1;
  }
  std::cout << "paged_experts PASS\n";
  return 0;
}
