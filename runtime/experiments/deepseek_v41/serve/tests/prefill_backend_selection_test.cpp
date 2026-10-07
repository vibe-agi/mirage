#include "../prefill_backend_selection.hpp"

#include <cassert>
#include <stdexcept>

using mirage::backends::deepseek_v41_ffn::V41ExpertBackend;
using mirage::experiments::deepseek_v41::serve::expert_backend_from_environment;

int main() {
  assert(expert_backend_from_environment(nullptr) == V41ExpertBackend::mxfp4_v1);
  assert(expert_backend_from_environment("") == V41ExpertBackend::mxfp4_v1);
  assert(expert_backend_from_environment("mxfp4") == V41ExpertBackend::mxfp4_v1);
  bool rejected = false;
  try {
    static_cast<void>(expert_backend_from_environment("nvfp4"));
  } catch (const std::runtime_error&) {
    rejected = true;
  }
  if (!rejected) return 1;
  assert(rejected);
  return 0;
}
