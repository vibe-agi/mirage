// Host-only observation of caller-reported direct resource calls; no CUDA proof.
#include "prefix3_resource_ledger.hpp"

#include <array>
#include <cstdio>
#include <cstdlib>
#include <limits>

namespace r = mirage::experiments::prefix3_resources;
namespace {
void require(bool value, const char* message) {
  if (!value) {
    std::fprintf(stderr, "FAIL: %s\n", message);
    std::abort();
  }
}

void observes_successful_direct_calls_without_owning_the_resource() {
  std::array<r::ResourceRecord, 2> storage{};
  r::DirectResources ledger{storage};
  require(ledger.healthy() && ledger.retired() && ledger.records().empty(),
          "empty observer is not healthy/retired");
  require(ledger.observe_allocation(r::ResourceKind::device, 0x1000, 64, 0, 1),
          "successful allocation rejected");
  require(ledger.healthy() && !ledger.retired() && ledger.records().size() == 1,
          "live allocation not accounted");
  const auto& record = ledger.records()[0];
  require(&record == storage.data() && record.kind == r::ResourceKind::device &&
              record.pointer == 0x1000 && record.bytes == 64 &&
              record.allocation_order == 1 && record.allocation_status == 0 &&
              record.release_attempt_order == 0 && record.released_order == 0 && record.live,
          "actual allocation fields differ");
  require(ledger.observe_release(r::ResourceKind::device, 0x1000, 0, 2),
          "successful release rejected");
  require(ledger.healthy() && ledger.retired() && !record.live &&
              record.release_attempt_order == 2 && record.released_order == 2 &&
              record.release_status == 0,
          "actual release not retired");
}

void allocation_failure_records_the_request_but_never_its_output_pointer() {
  std::array<r::ResourceRecord, 3> storage{};
  r::DirectResources ledger{storage};
  require(ledger.observe_allocation(r::ResourceKind::device, 0x1000, 64, 0, 1), "setup");
  require(!ledger.observe_allocation(r::ResourceKind::managed,
              std::numeric_limits<std::uintptr_t>::max(), 4096, 2, 2),
          "failed allocation accepted");
  require(ledger.records().size() == 2, "failed allocation request disappeared");
  const auto& failure = ledger.records()[1];
  require(failure.kind == r::ResourceKind::managed && failure.pointer == 0 &&
              failure.bytes == 4096 && failure.allocation_order == 2 &&
              failure.allocation_status == 2 && !failure.live &&
              failure.release_attempt_order == 0 && failure.released_order == 0,
          "failed output pointer trusted or request/status lost");
  require(!ledger.healthy() && !ledger.retired(), "failure was not sticky");
  require(ledger.observe_release(r::ResourceKind::device, 0x1000, 0, 3) &&
              !ledger.records()[0].live && ledger.records()[0].released_order == 3,
          "prior failure prevented actual cleanup from being recorded");
  require(!ledger.healthy() && !ledger.retired(), "successful cleanup erased earlier failure");
}

void failed_release_stays_live_and_later_cleanup_preserves_sticky_failure() {
  std::array<r::ResourceRecord, 1> storage{};
  r::DirectResources ledger{storage};
  require(ledger.observe_allocation(r::ResourceKind::posix_host, 0x2000, 128, 0, 10), "setup");
  require(!ledger.observe_release(r::ResourceKind::posix_host, 0x2000, -7, 11),
          "failed release accepted");
  const auto& record = ledger.records()[0];
  require(record.live && record.release_attempt_order == 11 && record.release_status == -7 &&
              record.released_order == 0 && !ledger.healthy(),
          "failed release lost status or falsely retired the allocation");
  require(ledger.observe_release(r::ResourceKind::posix_host, 0x2000, 0, 12),
          "release after failure/full storage rejected");
  require(!record.live && record.release_attempt_order == 12 && record.release_status == 0 &&
              record.released_order == 12 && !ledger.healthy() && !ledger.retired(),
          "later cleanup was not recorded or erased sticky failure");
}

void registration_alias_is_distinct_and_duplicate_live_allocation_is_rejected() {
  std::array<r::ResourceRecord, 4> storage{};
  r::DirectResources ledger{storage};
  require(ledger.observe_allocation(r::ResourceKind::posix_host, 0x4000, 256, 0, 1), "setup");
  require(ledger.observe_allocation(r::ResourceKind::host_registration, 0x4000, 256, 0, 2),
          "same host pointer registration was conflated with its allocation");
  require(ledger.observe_release(r::ResourceKind::host_registration, 0x4000, 0, 3) &&
              ledger.records()[0].live && !ledger.records()[1].live && !ledger.retired(),
          "unregister retired the underlying host allocation");
  require(!ledger.observe_allocation(r::ResourceKind::posix_host, 0x4000, 512, 0, 4),
          "duplicate live allocation accepted");
  require(ledger.records().size() == 2 && ledger.records()[0].bytes == 256 &&
              ledger.records()[0].live && !ledger.healthy(),
          "duplicate replaced the original allocation witness");
  require(ledger.observe_release(r::ResourceKind::posix_host, 0x4000, 0, 5), "cleanup rejected");
  require(ledger.observe_allocation(r::ResourceKind::posix_host, 0x4000, 128, 0, 6) &&
              ledger.records().size() == 3 && ledger.records()[2].live,
          "actual address reuse did not get a fresh allocation record");
  require(ledger.observe_release(r::ResourceKind::posix_host, 0x4000, 0, 7) &&
              ledger.records()[0].released_order == 5 && ledger.records()[2].released_order == 7 &&
              !ledger.records()[2].live && !ledger.healthy(),
          "reuse released the wrong generation or erased earlier failure");
}

void null_and_unknown_releases_are_not_retirement_evidence_and_double_release_is_rejected() {
  std::array<r::ResourceRecord, 2> storage{};
  r::DirectResources ledger{storage};
  require(ledger.observe_release(r::ResourceKind::device, 0, 0, 1) &&
              ledger.observe_release(r::ResourceKind::device, 0x9000, 0, 2) &&
              ledger.records().empty() && ledger.healthy() && ledger.retired(),
          "ignored successful releases invented allocation/retirement records");
  require(ledger.observe_allocation(r::ResourceKind::managed, 0x5000, 64, 0, 3), "setup");
  require(ledger.observe_release(r::ResourceKind::device, 0x5000, 0, 4) &&
              ledger.records()[0].live && ledger.records()[0].released_order == 0,
          "unobserved kind retired a different resource");
  require(ledger.observe_release(r::ResourceKind::managed, 0x5000, 0, 5) && ledger.retired(),
          "tracked resource was not retired");
  require(!ledger.observe_release(r::ResourceKind::managed, 0x5000, 0, 6) &&
              !ledger.healthy() && !ledger.retired() &&
              ledger.records()[0].release_attempt_order == 5 &&
              ledger.records()[0].released_order == 5,
          "double release accepted or overwrote the first successful release");
  r::DirectResources empty{std::span<r::ResourceRecord>{}};
  require(!empty.observe_release(r::ResourceKind::device, 0x9000, 17, 7) &&
              !empty.healthy() && empty.records().empty(),
          "actual untracked release failure was swallowed");
}

void successful_allocation_requires_valid_nonwrapping_extent_and_order() {
  struct Attempt { std::uintptr_t pointer; std::size_t bytes; std::uint64_t order; };
  const std::array<Attempt, 5> attempts{{{0, 16, 1}, {0x1000, 0, 1}, {0x1000, 16, 0},
      {std::numeric_limits<std::uintptr_t>::max() - 3, 8, 1},
      {0x1000, std::numeric_limits<std::size_t>::max(), 1}}};
  for (const auto& attempt : attempts) {
    std::array<r::ResourceRecord, 1> storage{};
    r::DirectResources ledger{storage};
    require(!ledger.observe_allocation(r::ResourceKind::device, attempt.pointer,
                attempt.bytes, 0, attempt.order) && !ledger.healthy() &&
                !ledger.retired() && ledger.records().empty(),
            "invalid/wrapped successful allocation admitted");
  }
}

void full_or_empty_storage_never_overruns_and_still_accepts_actual_cleanup() {
  std::array<r::ResourceRecord, 4> guarded{};
  guarded.front().pointer = 0xdead;
  guarded.back().pointer = 0xbeef;
  r::DirectResources ledger{std::span<r::ResourceRecord>{guarded}.subspan(1, 2)};
  require(ledger.observe_allocation(r::ResourceKind::device, 0x1000, 64, 0, 1) &&
              ledger.observe_allocation(r::ResourceKind::managed, 0x2000, 128, 0, 2), "setup");
  require(!ledger.observe_allocation(r::ResourceKind::device, 0x3000, 32, 0, 3) &&
              !ledger.observe_allocation(r::ResourceKind::device, 0, 32, 7, 4),
          "full storage accepted an unrecordable call");
  require(guarded.front().pointer == 0xdead && guarded.back().pointer == 0xbeef &&
              ledger.records().size() == 2 && ledger.records()[0].pointer == 0x1000 &&
              ledger.records()[1].pointer == 0x2000,
          "full storage changed a redzone or durable prefix");
  require(ledger.observe_release(r::ResourceKind::device, 0x1000, 0, 5) &&
              ledger.observe_release(r::ResourceKind::managed, 0x2000, 0, 6) &&
              !ledger.records()[0].live && !ledger.records()[1].live &&
              !ledger.healthy() && !ledger.retired(),
          "full/failed ledger prevented cleanup or forgot incomplete evidence");
  r::DirectResources empty{std::span<r::ResourceRecord>{}};
  require(!empty.observe_allocation(r::ResourceKind::device, 0x1000, 32, 0, 1) &&
              empty.records().empty() && !empty.healthy() && !empty.retired() &&
              empty.observe_release(r::ResourceKind::device, 0x1000, 0, 2),
          "zero-capacity observer overran or blocked actual untracked cleanup");
}
}  // namespace

int main() {
  observes_successful_direct_calls_without_owning_the_resource();
  allocation_failure_records_the_request_but_never_its_output_pointer();
  failed_release_stays_live_and_later_cleanup_preserves_sticky_failure();
  registration_alias_is_distinct_and_duplicate_live_allocation_is_rejected();
  null_and_unknown_releases_are_not_retirement_evidence_and_double_release_is_rejected();
  successful_allocation_requires_valid_nonwrapping_extent_and_order();
  full_or_empty_storage_never_overruns_and_still_accepts_actual_cleanup();
  std::puts("PASS: 7 direct-resource ledger host groups (no GPU evidence)");
}
