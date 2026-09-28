#include "token_backend_service.hpp"

#include "strict_json.hpp"

#include <limits>
#include <stdexcept>
#include <string_view>

namespace mirage::model_service {
namespace {
using Json = nlohmann::json;

void require(bool value, std::string_view reason) {
  if (!value) throw std::runtime_error(std::string(reason));
}

std::vector<std::int64_t> token_ids(const Json& value, std::string_view label,
                                    std::uint64_t vocab_size) {
  require(value.is_array() && !value.empty() && value.size() <= 1'048'576,
          std::string(label) + " differs");
  std::vector<std::int64_t> result;
  result.reserve(value.size());
  for (const auto& item : value) {
    require(item.is_number_integer(),
            std::string(label) + " contains a non-integer");
    const auto id = item.get<std::int64_t>();
    require(id >= 0 && static_cast<std::uint64_t>(id) < vocab_size,
            std::string(label) + " token is outside vocabulary");
    result.push_back(id);
  }
  return result;
}

struct JsonSink final {
  std::ostream& output;
  const std::string& request_id;
  std::uint64_t vocab_size{};
  std::size_t emitted{};

  static bool emit(void* context, std::int64_t token) noexcept {
    try {
      auto& self = *static_cast<JsonSink*>(context);
      if (token < 0 || static_cast<std::uint64_t>(token) >= self.vocab_size) {
        return false;
      }
      self.output << Json{{"schema_version", 1},
                          {"request_id", self.request_id},
                          {"event", "token"},
                          {"token_id", token}}
                             .dump()
                  << '\n'
                  << std::flush;
      if (!self.output.good()) return false;
      ++self.emitted;
      return true;
    } catch (...) {
      return false;
    }
  }
};

bool completion_steps_match(TokenStopReason reason, std::size_t prompt_tokens,
                            std::size_t completion_tokens,
                            std::size_t forward_steps) {
  const auto terminal_credit =
      reason == TokenStopReason::max_new_tokens ? 1U : 0U;
  if (prompt_tokens == 0 || completion_tokens < terminal_credit ||
      prompt_tokens > std::numeric_limits<std::size_t>::max() -
                          completion_tokens) {
    return false;
  }
  const auto maximum = prompt_tokens + completion_tokens - terminal_credit;
  const auto minimum = 1U + completion_tokens - terminal_credit;
  return forward_steps >= minimum && forward_steps <= maximum;
}
}  // namespace

void serve_stdio(TokenBackend& backend, std::istream& input,
                 std::ostream& output) {
  const auto info = backend.info();
  require(!info.model_id.empty() && info.model_id.size() <= 256 &&
              info.vocab_size != 0 && info.max_positions != 0 &&
              info.max_positions <=
                  static_cast<std::uint64_t>(
                      std::numeric_limits<std::size_t>::max()),
          "token backend capability differs");
  output << Json{{"schema_version", 1},
                 {"event", "backend_ready"},
                 {"model", info.model_id},
                 {"vocab_size", info.vocab_size},
                 {"max_positions", info.max_positions}}
                .dump()
         << '\n'
         << std::flush;
  require(output.good(), "token backend readiness write failed");

  std::string line;
  while (std::getline(input, line)) {
    std::string request_id;
    try {
      require(!line.empty() && line.size() <= 32 * 1024 * 1024,
              "stdio request extent differs");
      const auto document = detail::parse_strict_json(line);
      require(document.is_object() && document.size() == 5 &&
                  document.contains("schema_version") &&
                  document.contains("request_id") &&
                  document.contains("prompt_ids") &&
                  document.contains("eos_ids") &&
                  document.contains("max_new_tokens") &&
                  document.at("schema_version") == 1 &&
                  document.at("request_id").is_string(),
              "stdio request fields differ");
      request_id = document.at("request_id").get<std::string>();
      require(!request_id.empty() && request_id.size() <= 128,
              "stdio request ID differs");
      TokenRequest request{
          request_id,
          token_ids(document.at("prompt_ids"), "prompt_ids", info.vocab_size),
          token_ids(document.at("eos_ids"), "eos_ids", info.vocab_size),
          0};
      require(document.at("max_new_tokens").is_number_unsigned() ||
                  document.at("max_new_tokens").is_number_integer(),
              "max_new_tokens differs");
      const auto max_new_tokens =
          document.at("max_new_tokens").get<std::uint64_t>();
      require(max_new_tokens != 0 && max_new_tokens <= info.max_positions,
              "max_new_tokens differs");
      request.max_new_tokens = static_cast<std::size_t>(max_new_tokens);
      require(request.prompt_ids.size() <= info.max_positions &&
                  max_new_tokens <=
                      info.max_positions - request.prompt_ids.size(),
              "request exceeds backend position capacity");
      JsonSink sink{output, request.request_id, info.vocab_size};
      const auto result =
          backend.infer(request, {&sink, &JsonSink::emit});
      require(result.stop_reason == TokenStopReason::eos ||
                  result.completion_tokens != 0,
              "token backend completion accounting differs");
      require(result.prompt_tokens <=
                  std::numeric_limits<std::size_t>::max() -
                      result.completion_tokens,
              "token backend completion accounting differs");
      require(result.prompt_tokens == request.prompt_ids.size() &&
                  result.completion_tokens == sink.emitted &&
                  completion_steps_match(
                      result.stop_reason, result.prompt_tokens,
                      result.completion_tokens, result.forward_steps),
              "token backend completion accounting differs");
      output << Json{{"schema_version", 1},
                     {"request_id", request.request_id},
                     {"event", "done"},
                     {"stop_reason",
                      result.stop_reason == TokenStopReason::eos
                          ? "eos"
                          : "max_new_tokens"},
                     {"prompt_tokens", result.prompt_tokens},
                     {"completion_tokens", result.completion_tokens},
                     {"forward_steps", result.forward_steps}}
                    .dump()
             << '\n'
             << std::flush;
    } catch (const std::exception& error) {
      output << Json{{"schema_version", 1},
                     {"request_id", request_id},
                     {"event", "error"},
                     {"message", error.what()}}
                    .dump()
             << '\n'
             << std::flush;
    }
    require(output.good(), "stdio response failed");
  }
  require(input.eof(), "stdio request read failed");
}

}  // namespace mirage::model_service
