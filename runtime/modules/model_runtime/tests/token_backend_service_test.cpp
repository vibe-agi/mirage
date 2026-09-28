#include "token_backend_service.hpp"

#include "strict_json.hpp"

#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace service = mirage::model_service;

namespace {
void require(bool value, const char* reason) {
  if (!value) throw std::runtime_error(reason);
}

class FakeBackend final : public service::TokenBackend {
 public:
  std::size_t calls{};

  service::TokenBackendInfo info() const override {
    return {"fixture/model", 32, 16};
  }

  service::TokenCompletion infer(const service::TokenRequest& request,
                                 service::TokenSink sink) override {
    ++calls;
    if (request.request_id == "eos") {
      require(request.prompt_ids == std::vector<std::int64_t>({3, 4}) &&
                  request.eos_ids == std::vector<std::int64_t>({1}) &&
                  request.max_new_tokens == 2 && sink.emit,
              "generic EOS request did not reach adapter");
      return {service::TokenStopReason::eos, 2, 0, 1};
    }
    if (request.request_id == "bad-accounting") {
      require(sink.emit(sink.context, 7), "generic token sink failed");
      return {service::TokenStopReason::max_new_tokens, 2, 1, 0};
    }
    require(request.prompt_ids == std::vector<std::int64_t>({3, 4}) &&
                request.eos_ids == std::vector<std::int64_t>({1}) &&
                request.max_new_tokens == 2 && sink.emit,
            "generic request did not reach adapter");
    require(sink.emit(sink.context, 7) && sink.emit(sink.context, 8),
            "generic token sink failed");
    return {service::TokenStopReason::max_new_tokens, 2, 2, 2};
  }
};
}  // namespace

int main() {
  try {
    FakeBackend backend;
    std::istringstream input(
        "{\"schema_version\":1,\"request_id\":\"ok\",\"prompt_ids\":[3,4],"
        "\"eos_ids\":[1],\"max_new_tokens\":2}\n"
        "{\"schema_version\":1,\"request_id\":\"eos\",\"prompt_ids\":[3,4],"
        "\"eos_ids\":[1],\"max_new_tokens\":2}\n"
        "{\"schema_version\":1,\"request_id\":\"bad-accounting\",\"prompt_ids\":[3,4],"
        "\"eos_ids\":[1],\"max_new_tokens\":2}\n"
        "{\"schema_version\":1,\"request_id\":\"bad\",\"prompt_ids\":[32],"
        "\"eos_ids\":[1],\"max_new_tokens\":2}\n"
        "{\"schema_version\":1,\"request_id\":\"too-long\","
        "\"prompt_ids\":[3,4],\"eos_ids\":[1],\"max_new_tokens\":15}\n");
    std::ostringstream output;
    service::serve_stdio(backend, input, output);
    std::istringstream lines(output.str());
    std::vector<nlohmann::json> events;
    std::string line;
    while (std::getline(lines, line))
      events.push_back(mirage::detail::parse_strict_json(line));
    require(backend.calls == 3 && events.size() == 9 &&
                events[0].at("event") == "backend_ready" &&
                events[0].at("model") == "fixture/model" &&
                events[0].at("max_positions") == 16 &&
                events[1].at("event") == "token" &&
                events[1].at("token_id") == 7 &&
                events[2].at("event") == "token" &&
                events[2].at("token_id") == 8 &&
                events[3].at("event") == "done" &&
                events[4].at("event") == "done" &&
                events[4].at("stop_reason") == "eos" &&
                events[4].at("completion_tokens") == 0 &&
                events[5].at("event") == "token" &&
                events[6].at("event") == "error" &&
                events[6].at("request_id") == "bad-accounting" &&
                events[7].at("event") == "error" &&
                events[7].at("request_id") == "bad" &&
                events[8].at("event") == "error" &&
                events[8].at("request_id") == "too-long" &&
                events[8].at("message") ==
                    "request exceeds backend position capacity",
            "generic stdio transcript differs");
    return 0;
  } catch (const std::exception&) {
    return 1;
  }
}
