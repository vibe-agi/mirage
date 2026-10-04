#pragma once

// Internal primitives shared by the serial and explicit cursor wires.
#include <cmath>
#include <limits>
#include <nlohmann/json.hpp>
#include <string_view>

#include "session_backend_service.hpp"

namespace mirage::model_service::wire {
using Json = nlohmann::json;
inline constexpr std::size_t max_request_tokens = 1U << 21;
inline void reject_unless(bool condition, std::string_view reason) {
  if (!condition) throw RequestRejected(std::string(reason));
}

inline std::string digest_hex(std::uint64_t digest) {
  static constexpr char digits[] = "0123456789abcdef";
  std::string text(16, '0');
  for (int index = 15; index >= 0; --index) {
    text[static_cast<std::size_t>(index)] = digits[digest & 0xfU];
    digest >>= 4;
  }
  return text;
}

inline std::uint64_t parse_digest(const Json& value) {
  reject_unless(value.is_string(), "keep_digest differs");
  const auto& text = value.get_ref<const std::string&>();
  reject_unless(text.size() == 16, "keep_digest differs");
  std::uint64_t digest{};
  for (const char c : text) {
    digest <<= 4;
    if (c >= '0' && c <= '9')
      digest |= static_cast<std::uint64_t>(c - '0');
    else if (c >= 'a' && c <= 'f')
      digest |= static_cast<std::uint64_t>(c - 'a' + 10);
    else
      throw RequestRejected("keep_digest differs");
  }
  return digest;
}

inline std::uint64_t unsigned_field(const Json& document, const char* name) {
  const auto& value = document.at(name);
  reject_unless(
      value.is_number_unsigned() || (value.is_number_integer() && value.get<std::int64_t>() >= 0),
      std::string(name) + " differs");
  return value.get<std::uint64_t>();
}

inline std::vector<std::int64_t> token_array(const Json& document, const char* name,
                                             std::size_t maximum = max_request_tokens) {
  const auto& value = document.at(name);
  reject_unless(value.is_array() && value.size() <= maximum, std::string(name) + " differs");
  std::vector<std::int64_t> tokens;
  tokens.reserve(value.size());
  for (const auto& item : value) {
    reject_unless(
        item.is_number_unsigned() || (item.is_number_integer() && item.get<std::int64_t>() >= 0),
        std::string(name) + " contains a non-token");
    const auto token = item.get<std::uint64_t>();
    reject_unless(token <= static_cast<std::uint64_t>(std::numeric_limits<std::uint32_t>::max()),
                  std::string(name) + " contains a non-token");
    tokens.push_back(static_cast<std::int64_t>(token));
  }
  return tokens;
}

inline double number_field(const Json& value, const char* name) {
  reject_unless(value.is_number(), std::string("sampling.") + name + " differs");
  return value.get<double>();
}

// Optional "sampling": {"temperature": T, "top_p": P, "top_k": K, "seed": S};
// temperature is required, the rest default to 1, 0 and 0.
inline SamplingParams sampling_field(const Json& value) {
  reject_unless(value.is_object() && value.contains("temperature"), "sampling differs");
  for (const auto& item : value.items())
    reject_unless(item.key() == "temperature" || item.key() == "top_p" || item.key() == "top_k" ||
                      item.key() == "seed",
                  "sampling field differs");
  SamplingParams sampling;
  const double temperature = number_field(value.at("temperature"), "temperature");
  reject_unless(std::isfinite(temperature) && temperature >= 0.0 && temperature <= 1000.0,
                "sampling.temperature must be in [0, 1000]");
  sampling.temperature = static_cast<float>(temperature);
  if (value.contains("top_p")) {
    const double top_p = number_field(value.at("top_p"), "top_p");
    reject_unless(std::isfinite(top_p) && top_p > 0.0 && top_p <= 1.0,
                  "sampling.top_p must be in (0, 1]");
    sampling.top_p = static_cast<float>(top_p);
  }
  if (value.contains("top_k")) {
    const auto top_k = unsigned_field(value, "top_k");
    reject_unless(top_k <= std::numeric_limits<std::uint32_t>::max(), "sampling.top_k differs");
    sampling.top_k = static_cast<std::uint32_t>(top_k);
  }
  if (value.contains("seed")) sampling.seed = unsigned_field(value, "seed");
  return sampling;
}

inline Json sampling_json(const SamplingParams& sampling) {
  return Json{{"temperature", static_cast<double>(sampling.temperature)},
              {"top_p", static_cast<double>(sampling.top_p)},
              {"top_k", sampling.top_k},
              {"seed", sampling.seed}};
}

inline const char* stop_name(SessionStopReason stop) {
  switch (stop) {
    case SessionStopReason::eos:
      return "eos";
    case SessionStopReason::max_new_tokens:
      return "max_new_tokens";
    case SessionStopReason::cancelled:
      return "cancelled";
  }
  return "cancelled";
}
}  // namespace mirage::model_service::wire
