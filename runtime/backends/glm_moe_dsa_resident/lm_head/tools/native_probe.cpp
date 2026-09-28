// Bounded Plugin gate. stdin: normalized BF16 hidden then actual Package W.
// stdout: computed full BF16 logits only after drain/read-only/cleanup checks.
#include "mirage/backends/glm_moe_dsa_resident/lm_head_plugin.hpp"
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
#include <vector>

namespace backend = mirage::backends::glm_moe_dsa_resident;
namespace {
constexpr std::size_t workspace_bytes = 33554432, logits_bytes = 309760;
void require(bool ok, const char* message) { if (!ok) throw std::runtime_error(message); }
void check(CUresult status, const char* message) {
  if (status != CUDA_SUCCESS) throw std::runtime_error(message);
}
void guard(const std::vector<std::byte>& bytes, std::size_t padding, std::size_t body) {
  for (std::size_t i = 0; i < padding; ++i)
    require(bytes[i] == std::byte{0xa5} && bytes[padding + body + i] == std::byte{0xa5},
            "LM-head allocation guard changed");
}
mirage::RuntimeTensorDescriptorV1 row(const char* name, std::int64_t width) {
  return {name, static_cast<std::size_t>(width) * 2, mirage::ScalarType::bf16, 2,
          {1, width, 0, 0}, {width, 1, 0, 0}};
}
}

int main() {
  try {
    require(std::endian::native == std::endian::little, "little-endian gate required");
    std::array<std::vector<std::byte>, 2> inputs{
        std::vector<std::byte>(12288), std::vector<std::byte>(1903165440)};
    for (auto& bytes : inputs) {
      std::cin.read(reinterpret_cast<char*>(bytes.data()), bytes.size());
      require(std::cin.good(), "short LM-head input");
    }
    require(std::cin.peek() == std::char_traits<char>::eof(), "trailing LM-head input");
    const auto input = row("normalized_hidden", 6144), output = row("logits", 154880);
    const mirage::ResidentOperandDescriptorV1 weight{
        "head_weight", 0, 1903165440, mirage::ScalarType::bf16, 2,
        {154880, 6144, 0, 0}, {6144, 1, 0, 0}};
    const mirage::ResidentNodeDescriptorV1 descriptor{
        "model.lm_head", "glm_moe_dsa.lm_head_logits.v1", "sm_121",
        workspace_bytes, 256, &input, 1, &output, 1, nullptr, 0, &weight, 1};
    const auto& plugin = backend::lm_head_plugin();
    const char* reason{};
    require(plugin.validate(&descriptor, &reason), reason ? reason : "invalid head descriptor");
    check(cuInit(0), "init"); CUdevice device{}; CUcontext context{};
    check(cuDeviceGet(&device, 0), "device");
    check(cuDevicePrimaryCtxRetain(&context, device), "retain context");
    bool released = false;
    std::shared_ptr<const void> owner(context, [&](const void*) {
      released = cuDevicePrimaryCtxRelease(device) == CUDA_SUCCESS;
    });
    check(cuCtxPushCurrent(context), "push context");
    backend::LmHeadActivationInput activation{context, owner};
    const mirage::ResidentNodeDescriptorV1* nodes[]{&descriptor};
    std::array<void*, 2> instances{};
    for (auto& instance : instances) {
      instance = plugin.create(&activation, nodes, 1, &reason);
      require(instance != nullptr, reason ? reason : "prepare head instance");
    }
    std::array<CUdeviceptr, 2> readonly{};
    for (std::size_t i = 0; i < inputs.size(); ++i) {
      check(cuMemAlloc(&readonly[i], inputs[i].size()), "readonly allocation");
      check(cuMemcpyHtoD(readonly[i], inputs[i].data(), inputs[i].size()), "upload input");
    }
    check(cuCtxSynchronize(), "complete pageable uploads before nonblocking stream");
    CUstream stream{}; check(cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING), "stream");
    std::vector<std::byte> first(logits_bytes), current(logits_bytes);
    bool seen = false;
    const void* runtime_inputs[]{reinterpret_cast<const void*>(readonly[0])};
    const void* operands[]{reinterpret_cast<const void*>(readonly[1])};
    for (std::size_t padding : {std::size_t{256}, std::size_t{0}}) {
      CUdeviceptr workspace{}, logits{};
      check(cuMemAlloc(&workspace, workspace_bytes + 2 * padding), "workspace");
      check(cuMemAlloc(&logits, logits_bytes + 2 * padding), "logits");
      std::vector<std::byte> scratch(workspace_bytes + 2 * padding), result(logits_bytes + 2 * padding);
      void* runtime_outputs[]{reinterpret_cast<void*>(logits + padding)};
      for (unsigned iteration = 0; iteration < 50; ++iteration) {
        check(cuMemsetD8Async(workspace, 0xa5, scratch.size(), stream), "poison workspace");
        check(cuMemsetD8Async(logits, 0xa5, result.size(), stream), "poison output");
        const mirage::ResidentLaunchV1 request{
            &descriptor, runtime_inputs, runtime_outputs, nullptr, operands,
            reinterpret_cast<void*>(workspace + padding), 1, iteration % 2, 0, stream};
        require(plugin.launch(instances[iteration % 2], &request) == 0, "head launch");
        check(cuStreamSynchronize(stream), "head drain");
        check(cuMemcpyDtoH(scratch.data(), workspace, scratch.size()), "workspace guards");
        check(cuMemcpyDtoH(result.data(), logits, result.size()), "read complete logits");
        guard(scratch, padding, workspace_bytes); guard(result, padding, logits_bytes);
        std::copy_n(result.begin() + padding, logits_bytes, current.begin());
        if (!seen) { first = current; seen = true; }
        else require(first == current, "head repeat differs");
      }
      check(cuMemFree(logits), "free logits"); check(cuMemFree(workspace), "free workspace");
    }
    for (std::size_t i = 0; i < inputs.size(); ++i) {
      std::vector<std::byte> after(inputs[i].size());
      check(cuMemcpyDtoH(after.data(), readonly[i], after.size()), "read complete readonly input");
      require(after == inputs[i], "head input/weight mutated");
      check(cuMemFree(readonly[i]), "free readonly");
    }
    check(cuStreamDestroy(stream), "destroy stream");
    CUcontext popped{}; check(cuCtxPopCurrent(&popped), "pop for destruction");
    require(popped == context, "context changed");
    for (auto instance : instances) plugin.destroy(instance);
    CUcontext current_context{}; check(cuCtxGetCurrent(&current_context), "destructor context");
    require(current_context == nullptr, "destructor leaked current context");
    activation.context_owner.reset(); owner.reset(); require(released, "owner did not retire");
    std::cout.write(reinterpret_cast<const char*>(first.data()), first.size());
    std::cout.flush(); require(std::cout.good(), "cannot publish logits");
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n' << std::flush;
    std::_Exit(1);  // Never publish/reuse resources after an unverified drain.
  }
}
