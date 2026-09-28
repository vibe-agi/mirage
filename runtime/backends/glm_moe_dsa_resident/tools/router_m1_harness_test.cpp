#define MIRAGE_ROUTER_M1_COMPARE_ONLY
#include "router_m1_harness.cpp"

#include <array>
#include <cstdlib>
#include <iostream>
#include <limits>

namespace a = mirage::backends::glm_moe_dsa_resident::acceptance;

void require(bool condition, const char* message) {
  if (!condition) { std::cerr << "FAIL: " << message << '\n'; std::exit(1); }
}

int main() {
  std::array<float, 256> logits;
  logits.fill(1.0F);
  const std::array<std::int32_t, 8> ids{0, 1, 2, 3, 4, 5, 6, 7};
  const std::array<float, 8> weights{0.5F, 0.5F, 0.25F, 0.25F,
                                      0.25F, 0.25F, 0.25F, 0.25F};
  const auto result = a::compare_router_outputs(
      std::as_bytes(std::span(logits)), std::as_bytes(std::span(logits)),
      std::as_bytes(std::span(ids)), std::as_bytes(std::span(ids)),
      std::as_bytes(std::span(weights)), std::as_bytes(std::span(weights)));
  require(result.at("passed").get<bool>() &&
              result.at("router_logits").at("cosine") == 1.0 &&
              result.at("route_weights").at("max_abs") == 0.0 &&
              result.at("route_ids").at("ordered_exact") == true,
          "identical finite Router outputs must pass the frozen gates");
  require(result.at("gates").at("router_logits").at("minimum_cosine") == 0.9999 &&
              result.at("gates").at("router_logits").at("maximum_normalized_rmse") == 0.01 &&
              result.at("gates").at("route_weights").at("maximum_absolute_error") == 2e-6,
          "report must state the frozen gates");

  auto actual_logits = logits;
  auto actual_ids = ids;
  auto actual_weights = weights;
  const auto compare = [&] {
    return a::compare_router_outputs(
        std::as_bytes(std::span(actual_logits)), std::as_bytes(std::span(logits)),
        std::as_bytes(std::span(actual_ids)), std::as_bytes(std::span(ids)),
        std::as_bytes(std::span(actual_weights)), std::as_bytes(std::span(weights)));
  };
  std::swap(actual_ids[0], actual_ids[1]);
  require(!compare().at("passed").get<bool>() &&
              compare().at("route_ids").at("matching_positions") == 6,
          "matching Top-8 sets in a different order must fail");
  actual_ids = ids;
  actual_logits.fill(1.009F);
  require(compare().at("passed").get<bool>(), "within-gate logit error rejected");
  actual_logits.fill(1.02F);
  require(!compare().at("passed").get<bool>(), "cosine alone cannot excuse excessive NRMSE");
  actual_logits = logits;
  actual_weights[0] += 1e-6F;
  require(compare().at("passed").get<bool>(), "within-gate weight error rejected");
  actual_weights[0] = weights[0] + 1e-5F;
  require(!compare().at("passed").get<bool>(), "weight max-absolute gate was relaxed");
  actual_weights = weights;
  for (const float nonfinite : {std::numeric_limits<float>::infinity(),
                                std::numeric_limits<float>::quiet_NaN()}) {
    actual_logits.back() = nonfinite;
    const auto invalid = compare();
    require(!invalid.at("passed").get<bool>() &&
                invalid.at("router_logits").at("nonfinite_actual") == 1 &&
                invalid.at("router_logits").at("cosine").is_null(),
            "nonfinite logit must fail and have no fabricated metric");
    actual_logits = logits;
    actual_weights.back() = nonfinite;
    require(!compare().at("passed").get<bool>(), "nonfinite weight accepted");
    actual_weights = weights;
  }
  actual_logits.fill(0.0F);
  require(!compare().at("passed").get<bool>(), "zero actual logit norm accepted");
  logits.fill(0.0F);
  require(!compare().at("passed").get<bool>(), "both zero logit norms accepted");
  logits.fill(1.0F); actual_logits = logits;
  logits.back() = std::numeric_limits<float>::quiet_NaN();
  require(!compare().at("passed").get<bool>(), "nonfinite Oracle accepted");
  logits.fill(1.0F);
  const std::array<float, 8> zero_weights{};
  const auto zero_result = a::compare_router_outputs(
      std::as_bytes(std::span(logits)), std::as_bytes(std::span(logits)),
      std::as_bytes(std::span(ids)), std::as_bytes(std::span(ids)),
      std::as_bytes(std::span(zero_weights)), std::as_bytes(std::span(zero_weights)));
  require(!zero_result.at("passed").get<bool>() &&
              zero_result.at("route_weights").at("normalized_rmse").is_null(),
          "zero weight norms must fail even with exact bytes");
  auto boundary_reference = weights;
  boundary_reference[0] = 0;
  auto boundary_actual = boundary_reference;
  const auto boundary_result = [&] {
    return a::compare_router_outputs(
        std::as_bytes(std::span(logits)), std::as_bytes(std::span(logits)),
        std::as_bytes(std::span(ids)), std::as_bytes(std::span(ids)),
        std::as_bytes(std::span(boundary_actual)), std::as_bytes(std::span(boundary_reference)));
  };
  boundary_actual[0] = 2e-6F;
  require(boundary_result().at("passed").get<bool>(), "representable value below the weight boundary rejected");
  boundary_actual[0] = std::nextafter(2e-6F, std::numeric_limits<float>::infinity());
  require(!boundary_result().at("passed").get<bool>(), "representable value above the weight boundary accepted");
  bool rejected_extent = false;
  try {
    static_cast<void>(a::compare_router_outputs(
        std::as_bytes(std::span(logits)).first(1023), std::as_bytes(std::span(logits)),
        std::as_bytes(std::span(ids)), std::as_bytes(std::span(ids)),
        std::as_bytes(std::span(weights)), std::as_bytes(std::span(weights))));
  } catch (const std::runtime_error&) { rejected_extent = true; }
  require(rejected_extent, "truncated Router output accepted");
  std::cout << "Router harness comparison tests passed (host only)\n";
}
