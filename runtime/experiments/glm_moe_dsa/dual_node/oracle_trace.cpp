#include "oracle_trace.hpp"

#include "peer_connection.hpp"
#include "strict_json.hpp"

#include <algorithm>
#include <stdexcept>

namespace mirage::experiments::glm_moe_dsa::dual_node {
namespace {
using Json = nlohmann::json;
constexpr std::size_t maximum_bytes = 16 * 1024 * 1024;
constexpr std::size_t maximum_steps = 16'384;
constexpr std::uint32_t maximum_owners = 16;

void require(bool ok, const char* reason) {
  if (!ok) throw std::runtime_error(reason);
}
void fields(const Json& value, std::initializer_list<const char*> names) {
  require(value.is_object() && value.size() == names.size(), "Oracle trace fields differ");
  for (const auto* name : names)
    require(value.contains(name), "Oracle trace field missing");
}
std::uint32_t integer(const Json& value, std::uint32_t low, std::uint32_t high) {
  require(value.is_number_unsigned() ||
              (value.is_number_integer() && value.get<std::int64_t>() >= 0),
          "Oracle trace requires a nonnegative integer");
  const auto number = value.get<std::uint64_t>();
  require(number >= low && number <= high, "Oracle trace integer outside bound");
  return static_cast<std::uint32_t>(number);
}
}  // namespace

OracleTrace::OracleTrace(const std::filesystem::path& path,
                         std::uint32_t owner_index, std::uint32_t owner_count) {
  require(owner_count > 0 && owner_count <= maximum_owners && owner_index < owner_count,
          "Oracle trace Owner is invalid");
  // Reuse the actual nonblocking/no-follow FD reader, including fstat regular-
  // file checks, size-before-allocation and path/FD closure after the read.
  const auto document = detail::parse_strict_json(read_regular_file(path, maximum_bytes));
  fields(document, {"schema_version", "owner_index", "owner_count", "steps"});
  integer(document.at("schema_version"), 1, 1);
  require(integer(document.at("owner_index"), 0, maximum_owners - 1) == owner_index &&
              integer(document.at("owner_count"), 1, maximum_owners) == owner_count,
          "Oracle trace Owner binding differs");
  const auto& steps = document.at("steps");
  require(steps.is_array() && !steps.empty() && steps.size() <= maximum_steps,
          "Oracle trace step count outside bound");
  steps_.reserve(steps.size());
  for (const auto& item : steps) {
    fields(item, {"layer", "routes", "request_end"});
    OracleStep step;
    step.layer = integer(item.at("layer"), 3, 77);
    require(item.at("request_end").is_boolean(), "Oracle trace request_end must be boolean");
    step.request_end = item.at("request_end").get<bool>();
    const auto& routes = item.at("routes");
    require(routes.is_array() && !routes.empty() && routes.size() <= step.routes.size(),
            "Oracle trace route count outside bound");
    for (const auto& route : routes) {
      fields(route, {"ordinal", "expert_id"});
      const Route value{integer(route.at("ordinal"), 0, 7),
                        integer(route.at("expert_id"), 0, 255)};
      require(value.expert_id % owner_count == owner_index,
              "Oracle trace Expert belongs to another Owner");
      for (std::size_t i = 0; i < step.count; ++i)
        require(step.routes[i].ordinal != value.ordinal && step.routes[i].expert_id != value.expert_id,
                "Oracle trace repeats an ordinal or Expert");
      step.routes[step.count++] = value;
    }
    steps_.push_back(step);
  }
}

const OracleStep& OracleTrace::expect(std::size_t cursor, std::uint32_t layer,
                                    std::span<const Route> routes) const {
  require(cursor < steps_.size(), "Oracle trace cursor exhausted");
  const auto& step = steps_[cursor];
  require(step.layer == layer && step.count == routes.size() &&
              std::equal(routes.begin(), routes.end(), step.routes.begin()),
          "Actual Router differs from Oracle trace");
  return step;
}

const OracleStep* OracleTrace::next(std::size_t cursor) const {
  require(cursor < steps_.size(), "Oracle trace cursor exhausted");
  return steps_[cursor].request_end || cursor + 1 == steps_.size()
      ? nullptr : &steps_[cursor + 1];
}

}  // namespace mirage::experiments::glm_moe_dsa::dual_node
