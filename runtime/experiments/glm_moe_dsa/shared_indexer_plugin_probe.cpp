// Bounded, isolated C2 operator qualification, NOT Package/ModelRuntime execution.
// stdin: position(I64), RoPE(16384), q_gamma(4096), kv_gamma(1024), q_c(4096),
// kv_c(1024), k_pe(128), Plan q(32768), q_latent(65536), inherited TopK(8192),
// prior MLA(83968). All activation/history bytes are OFFLINE fixture inputs.
// Query uses the original captured Q projection, not this probe's normalized Q:
// the intervening Q projection/latent BMM belong to the later complete Plan gate.
// stdout per mode: normalized Q(4096), MLA(83968), RoPE suffix(8192), complete
// Query(73728), inherited TopK(8192). Four modes: two owned activations, each
// guarded then exact; two repetitions each. No expected final output is uploaded.
#include "mirage/backends/glm_moe_dsa_resident/norm_rope_plugin.hpp"
#include "mirage/backends/glm_moe_dsa_resident/query_rope_plugin.hpp"
#include <cuda.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <iostream>
#include <memory>
#include <span>
#include <stdexcept>
#include <vector>

namespace backend = mirage::backends::glm_moe_dsa_resident;
using mirage::ScalarType;
namespace {
constexpr std::size_t guard = 256;
constexpr std::size_t result_bytes = 178176;
constexpr std::array<std::size_t, 11> input_bytes{
    8, 16384, 4096, 1024, 4096, 1024, 128, 32768, 65536, 8192, 83968};
constexpr std::array<std::size_t, 3> output_bytes{4096, 83968, 73728};

void require(bool ok, const char* message) {
  if (!ok) throw std::runtime_error(message);
}
void check(CUresult status, const char* operation) {
  if (status == CUDA_SUCCESS) return;
  const char* name{};
  cuGetErrorName(status, &name);
  std::cerr << operation << ": " << (name ? name : "CUDA error") << '\n';
  throw std::runtime_error(operation);
}
void unchanged(std::span<const std::byte> bytes, std::size_t begin, std::size_t end) {
  require(begin <= end && end <= bytes.size(), "invalid guard extent");
  require(std::all_of(bytes.begin() + begin, bytes.begin() + end,
                      [](auto byte) { return byte == std::byte{0xa5}; }),
          "shared Plugin guard changed");
}
}  // namespace

int main() {
  try {
    require(std::endian::native == std::endian::little, "little-endian probe only");
    std::array<std::vector<std::byte>, input_bytes.size()> raw;
    for (std::size_t i = 0; i < raw.size(); ++i) {
      raw[i].resize(input_bytes[i]);
      std::cin.read(reinterpret_cast<char*>(raw[i].data()),
                    static_cast<std::streamsize>(raw[i].size()));
      require(std::cin.good(), "short shared Plugin input");
    }
    require(std::cin.peek() == std::char_traits<char>::eof() && !std::cin.bad(),
            "trailing/unreadable shared Plugin input");
    std::int64_t position{};
    std::memcpy(&position, raw[0].data(), sizeof(position));
    require(position == 0 || position == 1 || position == 63 || position == 64,
            "only the four captured positions are qualified here");
    std::vector<std::byte> results(4 * result_bytes), current(result_bytes);
    std::array<std::vector<std::byte>, 3> snapshots;
    for (std::size_t i = 0; i < snapshots.size(); ++i)
      snapshots[i].resize(output_bytes[i] + 2 * guard);
    std::vector<std::byte> readback(83968);

    const std::array<mirage::RuntimeTensorDescriptorV1, 5> norm_inputs{{
        {"q_c", 4096, ScalarType::bf16, 2, {1, 2048}, {2048, 1}},
        {"kv_c", 1024, ScalarType::bf16, 2, {1, 512}, {512, 1}},
        {"k_pe", 128, ScalarType::bf16, 2, {1, 64}, {64, 1}},
        {"positions", 8, ScalarType::int64, 1, {1}, {1}},
        {"index_k", 256, ScalarType::bf16, 2, {1, 128}, {128, 1}}}};
    const mirage::RuntimeTensorDescriptorV1 norm_output{
        "normalized_q", 4096, ScalarType::bf16, 2, {1, 2048}, {2048, 1}};
    const std::array<mirage::RuntimeTensorDescriptorV1, 2> norm_states{{
        {"mla_cache", 83968, ScalarType::uint8, 3, {2, 64, 656}, {41984, 656, 1}},
        {"index_cache", 16896, ScalarType::uint8, 3, {2, 64, 132}, {8448, 132, 1}}}};
    const std::array<mirage::ResidentOperandDescriptorV1, 5> norm_operands{{
        {"rope", 256, 16384, ScalarType::bf16, 2, {128, 64}, {64, 1}},
        {"q_gamma", 16640, 4096, ScalarType::bf16, 1, {2048}, {1}},
        {"kv_gamma", 20736, 1024, ScalarType::bf16, 1, {512}, {1}},
        {"index_gamma", 21760, 512, ScalarType::fp32, 1, {128}, {1}},
        {"index_bias", 22272, 512, ScalarType::fp32, 1, {128}, {1}}}};
    const mirage::ResidentNodeDescriptorV1 norm_full{
        "full.norm", "glm_moe_dsa.fused_norm_rope_cache.v1", "sm_121", 0, 256,
        norm_inputs.data(), 5, &norm_output, 1, norm_states.data(), 2, norm_operands.data(), 5};
    const mirage::ResidentNodeDescriptorV1 norm_shared{
        "shared.norm", "glm_moe_dsa.fused_norm_rope_cache.v1", "sm_121", 0, 256,
        norm_inputs.data(), 4, &norm_output, 1, norm_states.data(), 1, norm_operands.data(), 3};

    const std::array<mirage::RuntimeTensorDescriptorV1, 5> query_inputs{{
        {"q", 32768, ScalarType::bf16, 3, {1, 64, 256}, {16384, 256, 1}},
        {"q_latent", 65536, ScalarType::bf16, 3, {1, 64, 512}, {32768, 512, 1}},
        {"positions", 8, ScalarType::int64, 1, {1}, {1}},
        {"index_query", 8192, ScalarType::bf16, 3, {1, 32, 128}, {4096, 128, 1}},
        {"index_weights", 64, ScalarType::bf16, 2, {1, 32}, {32, 1}}}};
    const std::array<mirage::RuntimeTensorDescriptorV1, 3> query_outputs{{
        {"query", 73728, ScalarType::bf16, 3, {1, 64, 576}, {36864, 576, 1}},
        {"index_fp8", 4096, ScalarType::fp8_e4m3, 3, {1, 32, 128}, {4096, 128, 1}},
        {"index_adjusted", 128, ScalarType::fp32, 2, {1, 32}, {32, 1}}}};
    const mirage::ResidentNodeDescriptorV1 query_full{
        "full.query", "glm_moe_dsa.fused_query_rope_quant.v1", "sm_121", 0, 256,
        query_inputs.data(), 5, query_outputs.data(), 3, nullptr, 0, norm_operands.data(), 1};
    const mirage::ResidentNodeDescriptorV1 query_shared{
        "shared.query", "glm_moe_dsa.fused_query_rope_quant.v1", "sm_121", 0, 256,
        query_inputs.data(), 3, query_outputs.data(), 1, nullptr, 0, norm_operands.data(), 1};
    const auto& norm = backend::norm_rope_plugin();
    const auto& query = backend::query_rope_plugin();
    const char* reason{};
    require(norm.validate(&norm_full, &reason), "full Norm descriptor rejected");
    require(norm.validate(&norm_shared, &reason), "shared Norm descriptor rejected");
    require(query.validate(&query_full, &reason), "full Query descriptor rejected");
    require(query.validate(&query_shared, &reason), "shared Query descriptor rejected");

    check(cuInit(0), "init");
    CUdevice device{};
    CUcontext context{};
    check(cuDeviceGet(&device, 0), "device");
    check(cuDevicePrimaryCtxRetain(&context, device), "retain primary context");
    bool released = false;
    std::shared_ptr<const void> owner(context, [&](const void*) noexcept {
      released = cuDevicePrimaryCtxRelease(device) == CUDA_SUCCESS;
      if (!released) std::terminate();
    });
    check(cuCtxPushCurrent(context), "push owned context");
    std::array<CUdeviceptr, input_bytes.size()> inputs{};
    for (std::size_t i = 0; i < inputs.size(); ++i) {
      check(cuMemAlloc(&inputs[i], input_bytes[i]), "allocate exact readonly input");
      check(cuMemcpyHtoD(inputs[i], raw[i].data(), raw[i].size()), "upload readonly input");
    }
    check(cuCtxSynchronize(), "finish uploads before nonblocking stream");
    CUstream stream{};
    check(cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING), "create nonblocking stream");
    std::array<std::array<CUdeviceptr, 3>, 4> allocations{};
    for (std::size_t mode = 0; mode < 4; ++mode)
      for (std::size_t i = 0; i < 3; ++i)
        check(cuMemAlloc(&allocations[mode][i], output_bytes[i] + (mode < 2 ? 2 * guard : 0)),
              "allocate guarded/exact output");
    backend::NormRopeActivationInput norm_activation{context, owner};
    backend::QueryRopeActivationInput query_activation{context, owner};
    const mirage::ResidentNodeDescriptorV1* norm_selected[]{&norm_full, &norm_shared};
    const mirage::ResidentNodeDescriptorV1* query_selected[]{&query_full, &query_shared};
    void* norm_instances[2]{};
    void* query_instances[2]{};
    for (std::size_t i = 0; i < 2; ++i) {
      // Activation0 only shared. Activation1 mixed, full node deliberately first.
      norm_instances[i] = norm.create(&norm_activation, norm_selected + (1 - i), 1 + i, &reason);
      require(norm_instances[i] != nullptr, reason ? reason : "create Norm Plugin");
      query_instances[i] = query.create(&query_activation, query_selected + (1 - i), 1 + i, &reason);
      require(query_instances[i] != nullptr, reason ? reason : "create Query Plugin");
    }
    const void* norm_input_pointers[]{reinterpret_cast<const void*>(inputs[4]),
        reinterpret_cast<const void*>(inputs[5]), reinterpret_cast<const void*>(inputs[6]),
        reinterpret_cast<const void*>(inputs[0])};
    const void* operand_pointers[]{reinterpret_cast<const void*>(inputs[1]),
        reinterpret_cast<const void*>(inputs[2]), reinterpret_cast<const void*>(inputs[3])};
    const void* query_input_pointers[]{reinterpret_cast<const void*>(inputs[7]),
        reinterpret_cast<const void*>(inputs[8]), reinterpret_cast<const void*>(inputs[0])};
    const void* query_operand_pointers[]{reinterpret_cast<const void*>(inputs[1])};

    for (std::size_t mode = 0; mode < 4; ++mode) {
      const auto offset = mode < 2 ? guard : 0;
      void* norm_outputs[]{reinterpret_cast<void*>(allocations[mode][0] + offset)};
      void* norm_state[]{reinterpret_cast<void*>(allocations[mode][1] + offset)};
      void* query_result[]{reinterpret_cast<void*>(allocations[mode][2] + offset)};
      const mirage::ResidentLaunchV1 norm_request{
          &norm_shared, norm_input_pointers, norm_outputs, norm_state, operand_pointers,
          nullptr, 1, mode % 2, static_cast<std::uint64_t>(position), stream};
      const mirage::ResidentLaunchV1 query_request{
          &query_shared, query_input_pointers, query_result, nullptr, query_operand_pointers,
          nullptr, 1, mode % 2, static_cast<std::uint64_t>(position), stream};
      for (int repetition = 0; repetition < 2; ++repetition) {
        for (std::size_t i = 0; i < 3; ++i)
          check(cuMemsetD8Async(allocations[mode][i], 0xa5, output_bytes[i] + 2 * offset, stream),
                "poison mutable/guard storage");
        check(cuMemcpyDtoDAsync(allocations[mode][1] + offset, inputs[10], input_bytes[10], stream),
              "restore original prior MLA on caller stream");
        // Neither Plugin may allocate, load modules or fetch a checkpoint here.
        require(norm.launch(norm_instances[mode % 2], &norm_request) == 0, "shared Norm launch failed");
        require(query.launch(query_instances[mode % 2], &query_request) == 0, "shared Query launch failed");
        check(cuStreamSynchronize(stream), "drain both shared Plugins");
        for (std::size_t i = 0; i < 3; ++i) {
          const auto length = output_bytes[i] + 2 * offset;
          check(cuMemcpyDtoH(snapshots[i].data(), allocations[mode][i], length), "read complete output");
          unchanged(snapshots[i], 0, offset);
          unchanged(snapshots[i], offset + output_bytes[i], length);
        }
        std::size_t destination = 0;
        for (std::size_t i = 0; i < 2; ++i) {
          std::copy_n(snapshots[i].begin() + offset, output_bytes[i], current.begin() + destination);
          destination += output_bytes[i];
        }
        // Extract only for reporting; Plugin wrote directly into the full Query.
        for (std::size_t head = 0; head < 64; ++head)
          std::copy_n(snapshots[2].begin() + offset + head * 1152 + 1024, 128,
                      current.begin() + destination + head * 128);
        destination += 8192;
        std::copy_n(snapshots[2].begin() + offset, 73728, current.begin() + destination);
        destination += 73728;
        for (std::size_t i = 0; i < inputs.size(); ++i) {
          check(cuMemcpyDtoH(readback.data(), inputs[i], input_bytes[i]), "read complete readonly storage");
          require(std::equal(raw[i].begin(), raw[i].end(), readback.begin()),
                  "shared Plugin readonly input/operand changed");
          if (i == 9) std::copy_n(readback.begin(), 8192, current.begin() + destination);
        }
        destination += 8192;
        require(destination == current.size(), "shared result extent differs");
        const auto first = results.begin() + mode * result_bytes;
        if (repetition == 0) std::copy(current.begin(), current.end(), first);
        else require(std::equal(current.begin(), current.end(), first), "shared repeated output differs");
        require(std::equal(current.begin(), current.end(), results.begin()),
                "shared activation/guarded/exact outputs differ");
      }
    }
    for (auto instance : query_instances) query.destroy(instance);
    for (auto instance : norm_instances) norm.destroy(instance);
    query_activation.context_owner.reset();
    norm_activation.context_owner.reset();
    for (const auto& mode : allocations)
      for (auto pointer : mode) check(cuMemFree(pointer), "free mutable output");
    for (auto pointer : inputs) check(cuMemFree(pointer), "free readonly input");
    check(cuStreamDestroy(stream), "destroy stream");
    CUcontext popped{};
    check(cuCtxPopCurrent(&popped), "pop owned context");
    require(popped == context, "shared Plugin context stack changed");
    owner.reset();
    require(released, "shared Plugin primary context not released");
    std::cerr << "shared-plugins: position=" << position
              << " modes=4 repetitions=2 norm_launches=8 query_launches=8 retired=true\n";
    std::cout.write(reinterpret_cast<const char*>(results.data()),
                    static_cast<std::streamsize>(results.size()));
    std::cout.flush();
    require(std::cout.good(), "cannot publish shared Plugin results");
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n' << std::flush;
    std::_Exit(1);  // Never publish successful output or recycle uncertain GPU storage.
  }
}
