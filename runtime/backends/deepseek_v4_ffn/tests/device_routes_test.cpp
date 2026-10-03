#include <cuda_runtime_api.h>

#include <array>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>

extern "C" cudaError_t mirage_deepseek_v4_launch_checked_routes(
    const void*, const void*, void*, void*, void*, cudaStream_t);

namespace {
void check(cudaError_t error) {
  if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
struct Payload {
  std::array<std::int32_t, 6> ids{0, 255, 17, 81, 103, 42};
  std::array<float, 6> weights{0.5F, 0.25F, 0.125F, 0.0625F, 0.03125F, 0.015625F};
  std::array<std::int32_t, 6> safe_ids{};
  std::array<float, 6> safe_weights{};
  std::uint32_t status{};
};
struct Device {
  Payload* pointer{};
  cudaStream_t stream{};
  Device() {
    void* allocation{};
    check(cudaMalloc(&allocation, sizeof(Payload)));
    pointer = static_cast<Payload*>(allocation);
    const auto error = cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
    if (error != cudaSuccess) {
      cudaFree(pointer);
      check(error);
    }
  }
  ~Device() {
    if (cudaStreamSynchronize(stream) != cudaSuccess ||
        cudaStreamDestroy(stream) != cudaSuccess ||
        cudaFree(pointer) != cudaSuccess) std::terminate();
  }
  Payload run(const Payload& input, bool valid) {
    // Stream-ordered upload: a pageable cudaMemcpy may return before its DMA
    // lands, and this non-blocking stream would not wait for the legacy stream.
    check(cudaMemcpyAsync(pointer, &input, sizeof(input), cudaMemcpyHostToDevice, stream));
    check(mirage_deepseek_v4_launch_checked_routes(
        &pointer->ids, &pointer->weights, &pointer->safe_ids,
        &pointer->safe_weights, &pointer->status, stream));
    check(cudaStreamSynchronize(stream));
    Payload output;
    check(cudaMemcpy(&output, pointer, sizeof(output), cudaMemcpyDeviceToHost));
    if (output.status != (valid ? 0U : 1U))
      throw std::runtime_error("device routing status differs");
    for (std::size_t i = 0; i < input.ids.size(); ++i) {
      if (output.safe_ids[i] != (valid ? input.ids[i] : static_cast<std::int32_t>(i)) ||
          output.safe_weights[i] != (valid ? input.weights[i] : 0.0F))
        throw std::runtime_error("device routing sanitization differs");
    }
    return output;
  }
};
}  // namespace

int main() {
  try {
    Device device;
    device.run({}, true);
    Payload input;
    input.ids[1] = -1;
    device.run(input, false);
    input.ids[1] = 256;
    device.run(input, false);
    input.ids[1] = input.ids[0];
    device.run(input, false);
    input = {};
    input.weights[2] = std::numeric_limits<float>::quiet_NaN();
    device.run(input, false);
    input.weights[2] = std::numeric_limits<float>::infinity();
    const auto failed = device.run(input, false);
    input = {};
    input.status = failed.status;
    device.run(input, false);  // A later valid layer must not clear the error.
    input.status = 0;
    device.run(input, true);   // Only a fresh step explicitly resets it.
    std::cout << "device routes: valid, range, duplicate, NaN/Inf, sticky/reset PASS\n";
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
