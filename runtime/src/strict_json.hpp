#pragma once

#include <nlohmann/json.hpp>

#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace mirage::detail {

// Activation-only validation. A DOM parse callback makes nlohmann 3.12 scan
// the entire parent array at every object_end, even when it always returns
// true. Validate keys/depth with public SAX first, then build the ordinary DOM.
// No schema, hash, numeric representation or online execution rule changes.
inline nlohmann::json parse_strict_json(const std::string& payload) {
  using Json = nlohmann::json;
  struct Validator final : nlohmann::json_sax<Json> {
    std::size_t depth{};
    std::vector<std::set<std::string>> keys;
    bool scalar() const {
      if (depth > 32) throw std::invalid_argument("JSON nesting exceeds limit");
      return true;
    }
    bool null() override { return scalar(); }
    bool boolean(bool) override { return scalar(); }
    bool number_integer(number_integer_t) override { return scalar(); }
    bool number_unsigned(number_unsigned_t) override { return scalar(); }
    bool number_float(number_float_t, const string_t&) override { return scalar(); }
    bool string(string_t&) override { return scalar(); }
    bool binary(binary_t&) override { return scalar(); }
    bool start_object(std::size_t) override {
      scalar();
      ++depth;
      keys.emplace_back();
      return true;
    }
    bool key(string_t& value) override {
      scalar();
      if (keys.empty() || !keys.back().insert(value).second)
        throw std::invalid_argument("duplicate JSON key");
      return true;
    }
    bool end_object() override {
      if (!depth || keys.empty()) return false;
      --depth;
      keys.pop_back();
      return scalar();
    }
    bool start_array(std::size_t) override {
      scalar();
      ++depth;
      return true;
    }
    bool end_array() override {
      if (!depth) return false;
      --depth;
      return scalar();
    }
    bool parse_error(std::size_t, const string_t&,
                     const nlohmann::detail::exception&) override { return false; }
  } validator;
  if (!Json::sax_parse(payload, &validator)) {
    // Preserve the library's syntax/range exception type on invalid input.
    // Never return a DOM that failed the admission pass.
    [[maybe_unused]] const auto rejected = Json::parse(payload);
    throw std::invalid_argument("invalid JSON");
  }
  return Json::parse(payload);
}

}  // namespace mirage::detail
