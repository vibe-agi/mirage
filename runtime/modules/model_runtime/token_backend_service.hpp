#pragma once

#include <cstddef>
#include <cstdint>
#include <iosfwd>
#include <string>
#include <vector>

namespace mirage::model_service {

struct TokenBackendInfo final {
  std::string model_id;
  std::uint64_t vocab_size{};
  std::uint64_t max_positions{};
};

struct TokenRequest final {
  std::string request_id;
  std::vector<std::int64_t> prompt_ids;
  std::vector<std::int64_t> eos_ids;
  std::size_t max_new_tokens{};
};

enum class TokenStopReason { eos, max_new_tokens };

struct TokenCompletion final {
  TokenStopReason stop_reason{};
  std::size_t prompt_tokens{};
  // Publicly emitted tokens. A terminal EOS is excluded.
  std::size_t completion_tokens{};
  std::size_t forward_steps{};
};

struct TokenSink final {
  void* context{};
  bool (*emit)(void*, std::int64_t) noexcept{};
};

// Target adapters own ModelSession semantics. This interface owns only the
// model-independent request, stream and lifecycle boundary.
class TokenBackend {
 public:
  virtual ~TokenBackend() = default;
  [[nodiscard]] virtual TokenBackendInfo info() const = 0;
  virtual TokenCompletion infer(const TokenRequest&, TokenSink) = 0;
};

void serve_stdio(TokenBackend&, std::istream&, std::ostream&);

}  // namespace mirage::model_service
