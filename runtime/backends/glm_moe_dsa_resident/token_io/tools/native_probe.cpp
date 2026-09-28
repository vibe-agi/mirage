// Isolated acceptance process, not ModelRuntime. Default stdin remains little-endian
// (u64 operation, vocab, hidden, i64 token), followed by raw BF16 operands.
// Explicit --tokens 2 reads two i64 token IDs and admits embedding only.
// stdout contains only computed output, after successful drain/owner retirement.
// Each device-value failure must run in a fresh process; the OS retires its
// poisoned context. This binary never substitutes expected outputs or CPU math.
#include "mirage/backends/glm_moe_dsa_resident/token_io_plugin.hpp"
#include <cuda.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace backend = mirage::backends::glm_moe_dsa_resident;
using mirage::ScalarType;
namespace {
void require(bool value, const char* reason) {
  if (!value) throw std::runtime_error(reason);
}
void check(CUresult value, const char* operation) {
  if (value == CUDA_SUCCESS) return;
  const char* name = nullptr;
  cuGetErrorName(value, &name);
  std::cerr << operation << ": " << (name ? name : "CUDA error") << '\n';
  throw std::runtime_error(operation);
}
void read(void* pointer, std::size_t bytes) {
  std::cin.read(static_cast<char*>(pointer), static_cast<std::streamsize>(bytes));
  require(std::cin.good(), "short probe input");
}
mirage::RuntimeTensorDescriptorV1 token(const char* name, std::int64_t rows) {
  return {name, static_cast<std::size_t>(rows) * 8, ScalarType::int64, 1,
          {rows,0,0,0}, {1,0,0,0}};
}
mirage::RuntimeTensorDescriptorV1 row(const char* name, std::int64_t width,
                                      std::int64_t rows) {
  return {name, static_cast<std::size_t>(rows * width) * 2, ScalarType::bf16, 2,
          {rows,width,0,0}, {width,1,0,0}};
}
} // namespace

int main(int argc, char** argv) {
  try {
    int tokens = 1;
    if (argc == 3 && std::string_view(argv[1]) == "--tokens" &&
        (std::string_view(argv[2]) == "1" || std::string_view(argv[2]) == "2")) {
      tokens = argv[2][0] - '0';
    } else {
      require(argc == 1, "usage: native_probe [--tokens 1|2]");
    }
    require(std::endian::native == std::endian::little, "little-endian probe only");
    std::array<std::uint64_t,3> dimensions{};
    std::vector<std::int64_t> token_ids(static_cast<std::size_t>(tokens));
    read(dimensions.data(), sizeof(dimensions));
    read(token_ids.data(), token_ids.size() * sizeof(token_ids.front()));
    const auto [operation, vocab, hidden] = dimensions;
    // Bound this test process before any input-controlled allocation.
    constexpr std::uint64_t max_elements = 1024ULL * 1024 * 1024;
    require(operation <= 1 && (operation == 0 || tokens == 1) &&
                vocab > 0 && vocab <= max_elements &&
                hidden > 0 && hidden <= max_elements / vocab &&
                (operation == 0 || hidden == 1), "unsupported probe dimensions");
    const bool embedding = operation == 0;
    std::vector<std::byte> source(static_cast<std::size_t>(vocab * hidden * 2));
    read(source.data(), source.size());
    require(std::cin.peek() == std::char_traits<char>::eof(), "trailing probe bytes");
    auto input = embedding ? token("token", tokens) : row("logits", vocab, 1);
    auto output = embedding ? row("hidden", hidden, tokens) : token("greedy", 1);
    mirage::ResidentOperandDescriptorV1 weight{
        "weight", 0, source.size(), ScalarType::bf16, 2,
        {static_cast<std::int64_t>(vocab),static_cast<std::int64_t>(hidden),0,0},
        {static_cast<std::int64_t>(hidden),1,0,0}};
    mirage::ResidentNodeDescriptorV1 descriptor{
        embedding ? "model.embedding" : "model.greedy_argmax",
        embedding ? "glm_moe_dsa.embedding.v1" : "glm_moe_dsa.greedy_argmax.v1",
        "sm_121", 0, 256, &input, 1, &output, 1, nullptr, 0,
        embedding ? &weight : nullptr, embedding ? 1U : 0U};
    const auto& plugin = backend::token_io_plugin();
    const char* reason = nullptr;
    require(plugin.validate(&descriptor, &reason), reason ? reason : "invalid descriptor");
    check(cuInit(0), "cuInit");
    CUdevice device{}; CUcontext context{};
    check(cuDeviceGet(&device, 0), "cuDeviceGet");
    check(cuDevicePrimaryCtxRetain(&context, device), "retain primary context");
    bool context_released = false;
    std::shared_ptr<const void> owner(context, [&](const void*) {
      context_released = cuDevicePrimaryCtxRelease(device) == CUDA_SUCCESS;
    });
    check(cuCtxPushCurrent(context), "push context");
    CUstream stream{};
    check(cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING), "create stream");
    CUdeviceptr source_device{}, token_device{}, output_device{};
    constexpr std::size_t guard = 32;
    check(cuMemAlloc(&source_device, source.size()), "allocate operand");
    check(cuMemAlloc(&token_device, token_ids.size() * sizeof(token_ids.front())), "allocate token");
    check(cuMemAlloc(&output_device, output.bytes + 2 * guard), "allocate guarded output");
    check(cuMemcpyHtoD(source_device, source.data(), source.size()), "upload operand");
    check(cuMemcpyHtoD(token_device, token_ids.data(),
                       token_ids.size() * sizeof(token_ids.front())), "upload token");
    check(cuCtxSynchronize(), "complete readonly uploads before nonblocking launches");
    backend::TokenIoActivationInput activation{context, owner};
    const mirage::ResidentNodeDescriptorV1* selected[]{&descriptor};
    void* first = plugin.create(&activation, selected, 1, &reason);
    require(first != nullptr, reason ? reason : "create first instance");
    void* second = plugin.create(&activation, selected, 1, &reason);
    require(second != nullptr, reason ? reason : "create second instance");
    std::vector<std::byte> guarded(output.bytes + 2 * guard), result(output.bytes);
    const void* inputs[]{reinterpret_cast<const void*>(embedding ? token_device : source_device)};
    const void* weights[]{reinterpret_cast<const void*>(source_device)};
    void* outputs[]{reinterpret_cast<void*>(output_device + guard)};
    for (std::uint64_t iteration = 0; iteration < 100; ++iteration) {
      check(cuMemsetD8Async(output_device, 0xa5, guarded.size(), stream), "poison output and guards");
      const mirage::ResidentLaunchV1 request{&descriptor, inputs, outputs, nullptr,
          embedding ? weights : nullptr, nullptr, static_cast<std::uint32_t>(tokens),
          iteration % 2, iteration, stream};
      const auto status = plugin.launch(iteration % 2 ? second : first, &request);
      // Device traps may also surface at enqueue; neither path can emit output.
      require(status == 0, "native enqueue failed");
      check(cuStreamSynchronize(stream), "complete token I/O");
      check(cuMemcpyDtoH(guarded.data(), output_device, guarded.size()), "read guarded output");
      require(std::all_of(guarded.begin(), guarded.begin() + guard,
                         [](auto byte) { return byte == std::byte{0xa5}; }) &&
                  std::all_of(guarded.end() - guard, guarded.end(),
                         [](auto byte) { return byte == std::byte{0xa5}; }), "output guard changed");
      if (iteration == 0) std::copy_n(guarded.begin() + guard, result.size(), result.begin());
      else require(std::equal(result.begin(), result.end(), guarded.begin() + guard),
                   "repeated/interleaved token I/O changed");
    }
    // Compare the entire read-only operand, not just the selected embedding row.
    std::array<std::byte,65536> chunk{};
    for (std::size_t offset = 0; offset < source.size(); offset += chunk.size()) {
      const auto bytes = std::min(chunk.size(), source.size() - offset);
      check(cuMemcpyDtoH(chunk.data(), source_device + offset, bytes), "read operand guard");
      require(std::equal(chunk.begin(), chunk.begin() + bytes, source.begin() + offset),
              "read-only operand changed");
    }
    std::vector<std::int64_t> token_after(token_ids.size());
    check(cuMemcpyDtoH(token_after.data(), token_device,
                       token_after.size() * sizeof(token_after.front())), "read token guard");
    require(token_after == token_ids, "read-only token changed");
    plugin.destroy(first); plugin.destroy(second);
    activation.context_owner.reset();
    check(cuMemFree(output_device), "free output");
    check(cuMemFree(token_device), "free token");
    check(cuMemFree(source_device), "free operand");
    check(cuStreamDestroy(stream), "destroy stream");
    CUcontext popped{};
    check(cuCtxPopCurrent(&popped), "pop context");
    require(popped == context, "context stack changed");
    owner.reset(); require(context_released, "context was not released");
    std::cout.write(reinterpret_cast<const char*>(result.data()),
                    static_cast<std::streamsize>(result.size()));
    require(std::cout.good(), "cannot write result");
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n' << std::flush;
    // No destructors are allowed to reuse storage after uncertain completion.
    // Every probe is a separate acceptance subprocess, never a live Runtime.
    std::_Exit(1);
  }
}
