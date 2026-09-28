#include "strict_json.hpp"

#include <cstdio>
#include <stdexcept>

namespace {
using Json = nlohmann::json;

Json previous(const std::string& payload) {
  std::vector<std::set<std::string>> keys;
  return Json::parse(payload, [&](int depth, Json::parse_event_t event, Json& value) {
    if (depth > 32) throw std::invalid_argument("depth");
    if (event == Json::parse_event_t::object_start) keys.emplace_back();
    if (event == Json::parse_event_t::key && !keys.back().insert(value.get<std::string>()).second)
      throw std::invalid_argument("duplicate");
    if (event == Json::parse_event_t::object_end) keys.pop_back();
    return true;
  });
}

void check(const std::string& payload) {
  bool was_valid = false, is_valid = false;
  Json before, after;
  try { before = previous(payload); was_valid = true; } catch (const std::exception&) {}
  try { after = mirage::detail::parse_strict_json(payload); is_valid = true; }
  catch (const std::exception&) {}
  if (was_valid != is_valid || (was_valid && before.dump() != after.dump()))
    throw std::runtime_error("strict JSON acceptance/value differs: " + payload);
}
}  // namespace

int main() {
  try {
    std::size_t cases{};
    for (auto seed : {"0", "-7", "18446744073709551615", "1.25e-3", "true", "null",
                      "\"x\"", "{}", "[]", "{\"x\":0}", "{\"x\":0,\"x\":1}",
                      "{\"x\":0,\"\\u0078\":1}"}) {
      for (std::size_t depth = 0; depth <= 36; ++depth) {
        std::string arrays(seed), objects(seed), mixed(seed);
        for (std::size_t i = 0; i < depth; ++i) {
          arrays = "[" + arrays + "]";
          objects = "{\"k\":" + objects + "}";
          mixed = i % 2 ? "[" + mixed + "]" : "{\"k\":" + mixed + "}";
        }
        check(arrays); check(objects); check(mixed);
        cases += 3;
      }
    }
    for (auto text : {"", "{", "[] trailing", "{}{}", "{\"k\":0,}", "[0,]", "1e9999",
                      "{\"x\":{\"x\":0}}", "[{\"x\":0},{\"x\":1}]",
                      "{\"x\":[{\"x\":0}],\"x\":1}", "\"\\ud800\"", "\"\xff\""}) {
      check(text);
      ++cases;
    }
    // Wide object arrays caused quadratic callback cleanup. This is a normal
    // metadata parse, not a model- or block-count-dependent Runtime branch.
    std::string wide = "{\"items\":[";
    for (std::size_t i = 0; i < 20000; ++i)
      wide += i ? ",{\"a\":{\"a\":1},\"b\":[0]}" : "{\"a\":{\"a\":1},\"b\":[0]}";
    wide += "]}";
    if (mirage::detail::parse_strict_json(wide).at("items").size() != 20000)
      throw std::runtime_error("wide metadata array changed");
    std::printf("strict_json: %zu legacy acceptance/value cases + wide object array PASS\n", cases);
    return 0;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
  }
}
