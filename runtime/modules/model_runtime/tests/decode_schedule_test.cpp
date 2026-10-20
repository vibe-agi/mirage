#include "decode_schedule.hpp"

#include <cstdlib>
#include <iostream>
#include <string>

namespace {

int failures = 0;

void expect(bool condition, const char* what) {
  if (condition) return;
  std::cerr << "fail: " << what << '\n';
  ++failures;
}

}  // namespace

int main() {
  using mirage::model_runtime_candidate::ColumnHalves;
  using mirage::model_runtime_candidate::expert_slice;
  using mirage::model_runtime_candidate::flag_override;
  using mirage::model_runtime_candidate::paged_experts;
  using mirage::model_runtime_candidate::replicated_ownership;
  using mirage::model_runtime_candidate::resident_device_budget;
  using mirage::model_runtime_candidate::resident_fits_device;
  using mirage::model_runtime_candidate::shared_column_halves;

  const auto rank1 = expert_slice(384, 2, 1);
  expect(rank1.has_value() && rank1->start == 192 && rank1->count == 192,
         "384 experts, world 2, rank 1 owns [192, 384)");
  const auto dense = expert_slice(0, 2, 0);
  expect(!dense.has_value(), "a model with no experts has no slice");
  expect(!expert_slice(100, 3, 0).has_value(), "expert count must divide the world");
  expect(!expert_slice(256, 2, 2).has_value(), "rank must be inside the world");
  const auto other = expert_slice(256, 2, 0);
  expect(other.has_value() && other->start == 0 && other->count == 128,
         "256 experts, world 2, rank 0 owns 128");

  expect(replicated_ownership(384, 0, 384), "full ownership is replication");
  expect(!replicated_ownership(384, 192, 192), "a slice is not replication");
  expect(!replicated_ownership(0, 0, 0), "no experts is not replication");

  const auto halves = shared_column_halves(5120, 2304, 2);
  expect(halves.has_value() && halves->up == 1152 && halves->down == 2560,
         "shared expert halves follow hidden and intermediate");
  expect(!shared_column_halves(5120, 2304, 1).has_value(), "world 1 has nothing to split");
  expect(!shared_column_halves(5120, 2303, 2).has_value(), "intermediate must divide the world");
  expect(!shared_column_halves(0, 2304, 2).has_value(), "no shared expert when hidden is 0");

  constexpr std::uint64_t resident = 6'473'715'712ULL;
  constexpr std::uint64_t ceiling = 102'705'618'176ULL;
  const auto budget = resident_device_budget(resident);
  expect(budget > resident && budget <= resident + (3ULL << 20),
         "device budget is the image plus alignment slack");
  expect(resident_fits_device(resident, ceiling), "the resident image fits this ceiling");
  expect(!resident_fits_device(resident, budget - 1), "a short ceiling keeps the image on the host");
  expect(!resident_fits_device(0, ceiling), "nothing to copy");

  expect(paged_experts(7680, 4338), "a catalog larger than the arena is paged");
  expect(!paged_experts(100, 100), "a catalog that fits needs no lookahead");
  expect(!paged_experts(10, 0), "no arena means the package is not paged this way");

  expect(flag_override(nullptr, true) == true, "unset keeps the package decision");
  expect(flag_override("", false) == false, "empty keeps the package decision");
  expect(flag_override("0", true) == false, "0 forces off");
  expect(flag_override("1", false) == true, "1 forces on");
  expect(!flag_override("yes", true).has_value(), "other text is rejected");

  if (failures != 0) {
    std::cerr << failures << " failed\n";
    return EXIT_FAILURE;
  }
  std::cout << "decode_schedule ok\n";
  return EXIT_SUCCESS;
}
