// Decode lookahead Router (v7g; plugin.cpp launch_lookahead / lookahead_ids):
//  * the real Router is untouched: two resident instances over the same 40
//    synthetic Router layers, MIRAGE_V41_LOOKAHEAD unset and =1, give
//    byte-identical route ids and weights for every layer and step;
//  * the lookahead is exact: layer L's lookahead ids for L+1 / L+2 equal the
//    ids of an ordinary Router launch of layer L+1 / L+2 on L's input;
//  * availability: false before a target layer's first launch (step 0), for
//    another position or session, for a layer >= 40, and when the lookahead is
//    off; layers 38 / 39 report -1 for targets past the last layer;
//  * owned mode (MIRAGE_V41_LOOKAHEAD_OWNED=1, TP2 rank 1): the ids equal an
//    ordinary Router launch whose bias is -inf for the other rank's Experts
//    (this rank's owned top 6), and the real Router is still byte-identical.
#include "mirage/backends/deepseek_v41_ffn/plugin.hpp"

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace native = mirage::backends::deepseek_v41_ffn;

namespace {

constexpr int kLayers = 40, kHidden = 5120, kExperts = 384, kTopK = 6;
constexpr std::uint64_t kSession = 7;
constexpr std::size_t kWorkspace = 4U * 1024U * 1024U + 4'608U;  // router_workspace_for(1)

void check(cudaError_t status, const char* what) {
  if (status != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(status));
}
void check(CUresult status, const char* what) {
  if (status != CUDA_SUCCESS) throw std::runtime_error(std::string(what) + " failed");
}
void require(bool condition, const std::string& what) {
  if (!condition) throw std::runtime_error(what);
}

struct Buffer {
  void* data{};
  explicit Buffer(std::size_t bytes) { check(cudaMalloc(&data, bytes), "cudaMalloc"); }
  ~Buffer() { cudaFree(data); }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
};

// 40 Router nodes "layer.<L>.router", capacity 1.
struct Nodes {
  std::array<std::string, kLayers> ids;
  mirage::RuntimeTensorDescriptorV1 input{}, output_ids{}, output_weights{};
  std::array<mirage::RuntimeTensorDescriptorV1, 2> outputs{};
  std::array<mirage::ResidentOperandDescriptorV1, 2> operands{};
  std::array<mirage::ResidentNodeDescriptorV1, kLayers> nodes{};
  std::array<const mirage::ResidentNodeDescriptorV1*, kLayers> pointers{};
  Nodes() {
    using mirage::ScalarType;
    input = {"router.input", static_cast<std::size_t>(kHidden) * 2, ScalarType::bf16, 2, {1, kHidden, 0, 0},
             {kHidden, 1, 0, 0}};
    outputs[0] = {"router.ids", kTopK * 4, ScalarType::int32, 2, {1, kTopK, 0, 0}, {kTopK, 1, 0, 0}};
    outputs[1] = {"router.weights", kTopK * 4, ScalarType::fp32, 2, {1, kTopK, 0, 0}, {kTopK, 1, 0, 0}};
    operands[0] = {"router.weight", 0, static_cast<std::size_t>(kExperts) * kHidden * 2, ScalarType::bf16, 2,
                   {kExperts, kHidden, 0, 0}, {kHidden, 1, 0, 0}};
    operands[1] = {"router.bias", 0, static_cast<std::size_t>(kExperts) * 4, ScalarType::fp32, 1,
                   {kExperts, 0, 0, 0}, {1, 0, 0, 0}};
    for (int layer = 0; layer < kLayers; ++layer) {
      ids[layer] = "layer." + std::to_string(layer) + ".router";
      nodes[layer] = {ids[layer].c_str(), "deepseek_v41.router_sqrtsoftplus_top6.v1", "sm_121", kWorkspace, 256,
                      &input, 1, outputs.data(), 2, nullptr, 0, operands.data(), operands.size()};
      pointers[layer] = &nodes[layer];
    }
  }
};

// The Router op never calls the TP2 collectives; create only requires them.
bool no_collective(void*, const void*, void*, std::size_t, void*) noexcept { return false; }

struct Instance {
  native::ActivationInput activation{};
  void* handle{};
  Instance(const Nodes& nodes, bool lookahead, bool owned = false, const char* depths = nullptr) {
    CUcontext context{};
    check(cuCtxGetCurrent(&context), "current context");
    static const int anchor = 0;
    activation.expected_context = context;
    activation.context_owner = std::shared_ptr<const void>(&anchor, [](const void*) {});
    if (owned) {  // TP2 rank 1: owns Experts [192, 384)
      activation.tensor_parallel_world = 2;
      activation.tensor_parallel_rank = 1;
      activation.all_reduce_bf16 = &no_collective;
      activation.all_reduce_fp32 = &no_collective;
      activation.all_gather_fp32 = &no_collective;
    }
    if (lookahead) {
      setenv("MIRAGE_V41_LOOKAHEAD", "1", 1);
    } else {
      unsetenv("MIRAGE_V41_LOOKAHEAD");
    }
    if (owned) setenv("MIRAGE_V41_LOOKAHEAD_OWNED", "1", 1);
    if (depths != nullptr) setenv("MIRAGE_V41_LOOKAHEAD_DEPTHS", depths, 1);
    const char* reason = nullptr;
    handle = native::resident_plugin().create(&activation, nodes.pointers.data(), kLayers, &reason);
    unsetenv("MIRAGE_V41_LOOKAHEAD");
    unsetenv("MIRAGE_V41_LOOKAHEAD_OWNED");
    unsetenv("MIRAGE_V41_LOOKAHEAD_DEPTHS");
    require(handle != nullptr, std::string("router plugin: ") + (reason ? reason : "?"));
  }
  ~Instance() { native::resident_plugin().destroy(handle); }
  void route(const Nodes& nodes, int layer, const void* input, void* ids, void* weights,
             const std::array<const void*, 2>& operands, void* workspace, std::uint64_t position,
             cudaStream_t stream) {
    const void* inputs[] = {input};
    void* outputs[] = {ids, weights};
    const mirage::ResidentLaunchV1 request{&nodes.nodes[layer], inputs,  outputs, nullptr, operands.data(),
                                           workspace,           1,       kSession, position, stream};
    require(native::resident_plugin().launch(handle, &request) == 0, "router launch failed");
  }
};

}  // namespace

int main() {
  try {
    check(cudaSetDevice(0), "cudaSetDevice");
    check(cudaFree(nullptr), "context");
    cudaStream_t stream{};
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream");
    const Nodes nodes;
    // Synthetic Router weights / biases per layer and one input per (step, layer).
    std::mt19937 random(20261001);
    std::normal_distribution<float> normal(0.0F, 0.02F);
    std::vector<__nv_bfloat16> host_weight(static_cast<std::size_t>(kExperts) * kHidden);
    std::vector<float> host_bias(kExperts);
    std::vector<std::unique_ptr<Buffer>> weights, biases, masked_biases;
    for (int layer = 0; layer < kLayers; ++layer) {
      for (auto& value : host_weight) value = __float2bfloat16(normal(random));
      for (auto& value : host_bias) value = normal(random) * 10.0F;
      // Rank 1's view: Experts [0, 192) can never be selected.
      std::vector<float> masked(host_bias);
      for (int expert = 0; expert < kExperts / 2; ++expert) masked[expert] = -INFINITY;
      masked_biases.push_back(std::make_unique<Buffer>(masked.size() * 4));
      check(cudaMemcpy(masked_biases.back()->data, masked.data(), masked.size() * 4, cudaMemcpyHostToDevice),
            "masked bias");
      weights.push_back(std::make_unique<Buffer>(host_weight.size() * 2));
      biases.push_back(std::make_unique<Buffer>(host_bias.size() * 4));
      check(cudaMemcpy(weights.back()->data, host_weight.data(), host_weight.size() * 2, cudaMemcpyHostToDevice),
            "weights");
      check(cudaMemcpy(biases.back()->data, host_bias.data(), host_bias.size() * 4, cudaMemcpyHostToDevice), "bias");
    }
    constexpr int kSteps = 3;
    std::vector<__nv_bfloat16> host_input(kHidden);
    std::normal_distribution<float> activations(0.0F, 1.0F);
    std::vector<std::unique_ptr<Buffer>> inputs;
    for (int item = 0; item < kSteps * kLayers; ++item) {
      for (auto& value : host_input) value = __float2bfloat16(activations(random));
      inputs.push_back(std::make_unique<Buffer>(host_input.size() * 2));
      check(cudaMemcpy(inputs.back()->data, host_input.data(), host_input.size() * 2, cudaMemcpyHostToDevice),
            "input");
    }
    Buffer workspace(kWorkspace), ids_off(kTopK * 4), weights_off(kTopK * 4), ids_on(kTopK * 4),
        weights_on(kTopK * 4), ids_reference(kTopK * 4), weights_reference(kTopK * 4);
    Instance off(nodes, false), on(nodes, true);
    std::array<std::int32_t, 12> sentinel{};
    sentinel.fill(-12345);
    auto prelaunch = sentinel;
    require(!native::lookahead_ids(&on.activation, kSession, 100, 0, prelaunch.data(), 0),
            "a zero-wait lookahead was reported before any launch");
    require(prelaunch == sentinel, "a pre-launch zero-wait query changed the output");
    std::size_t compared = 0, lookahead_checked = 0, unavailable = 0;
    for (int step = 0; step < kSteps; ++step) {
      for (int layer = 0; layer < kLayers; ++layer) {
        const void* input = inputs[static_cast<std::size_t>(step * kLayers + layer)]->data;
        const std::array<const void*, 2> operands{weights[layer]->data, biases[layer]->data};
        const auto position = static_cast<std::uint64_t>(100 + step);
        off.route(nodes, layer, input, ids_off.data, weights_off.data, operands, workspace.data, position, stream);
        on.route(nodes, layer, input, ids_on.data, weights_on.data, operands, workspace.data, position, stream);
        check(cudaStreamSynchronize(stream), "sync");
        std::array<std::int32_t, kTopK> a{}, b{};
        std::array<float, kTopK> wa{}, wb{};
        check(cudaMemcpy(a.data(), ids_off.data, sizeof(a), cudaMemcpyDeviceToHost), "ids");
        check(cudaMemcpy(b.data(), ids_on.data, sizeof(b), cudaMemcpyDeviceToHost), "ids");
        check(cudaMemcpy(wa.data(), weights_off.data, sizeof(wa), cudaMemcpyDeviceToHost), "weights");
        check(cudaMemcpy(wb.data(), weights_on.data, sizeof(wb), cudaMemcpyDeviceToHost), "weights");
        require(std::memcmp(a.data(), b.data(), sizeof(a)) == 0 && std::memcmp(wa.data(), wb.data(), sizeof(wa)) == 0,
                "the lookahead changed the real Router at layer " + std::to_string(layer));
        ++compared;
        std::array<std::int32_t, 12> look{};
        require(!native::lookahead_ids(&off.activation, kSession, position, layer, look.data(), 1000),
                "a lookahead was reported with the switch off");
        require(!native::lookahead_ids(&on.activation, kSession, position + 1, layer, look.data(), 1000) &&
                    !native::lookahead_ids(&on.activation, kSession + 1, position, layer, look.data(), 1000),
                "a lookahead was reported for another launch");
        auto zero_look = sentinel;
        require(!native::lookahead_ids(&on.activation, kSession, position + 1, layer, zero_look.data(), 0),
                "a zero-wait lookahead was reported for another position");
        require(zero_look == sentinel, "a wrong-position zero-wait query changed the output");
        require(!native::lookahead_ids(&on.activation, kSession + 1, position, layer, zero_look.data(), 0),
                "a zero-wait lookahead was reported for another session");
        require(zero_look == sentinel, "a wrong-session zero-wait query changed the output");
        const bool ready = native::lookahead_ids(&on.activation, kSession, position, layer, look.data(), 100000);
        // The positive wait confirms completion on the separate lookahead stream.
        const bool zero_ready = native::lookahead_ids(&on.activation, kSession, position, layer, zero_look.data(), 0);
        require(zero_ready == ready, "zero-wait availability differs after waiting for lookahead completion");
        // Step 0: L+1 and L+2 have not launched yet, so no target weights are
        // known; the last layer never has a target.
        if (step == 0 || layer == kLayers - 1) {
          require(!ready, step == 0 ? "a lookahead was reported before its target layers' first launch"
                                    : "the last layer reported a lookahead");
          require(zero_look == sentinel, "an unavailable zero-wait query changed the output");
          ++unavailable;
          continue;
        }
        require(ready, "no lookahead at step " + std::to_string(step) + " layer " + std::to_string(layer));
        for (int depth = 0; depth < 2; ++depth) {
          const int target = layer + depth + 1;
          if (target >= kLayers) {
            for (int slot = 0; slot < kTopK; ++slot) {
              require(look[depth * kTopK + slot] == -1, "a target past the last layer has ids");
              require(zero_look[depth * kTopK + slot] == -1, "a zero-wait target past the last layer has ids");
            }
            continue;
          }
          const std::array<const void*, 2> target_operands{weights[target]->data, biases[target]->data};
          off.route(nodes, target, input, ids_reference.data, weights_reference.data, target_operands,
                    workspace.data, 0, stream);
          check(cudaStreamSynchronize(stream), "reference sync");
          std::array<std::int32_t, kTopK> expected{};
          check(cudaMemcpy(expected.data(), ids_reference.data, sizeof(expected), cudaMemcpyDeviceToHost), "ref");
          require(std::memcmp(expected.data(), look.data() + depth * kTopK, sizeof(expected)) == 0,
                  "lookahead ids differ at layer " + std::to_string(layer) + " depth " + std::to_string(depth + 1));
          require(std::memcmp(expected.data(), zero_look.data() + depth * kTopK, sizeof(expected)) == 0,
                  "zero-wait lookahead ids differ at layer " + std::to_string(layer) + " depth " +
                      std::to_string(depth + 1));
          ++lookahead_checked;
        }
      }
    }
    std::array<std::int32_t, 12> look{};
    require(!native::lookahead_ids(&on.activation, kSession, 102, kLayers, look.data(), 0), "layer 40 accepted");

    // Owned mode, TP2 rank 1: two steps (the second has every target's weights).
    std::size_t owned_checked = 0;
    {
      Instance owned(nodes, true, true);
      for (int step = 0; step < 2; ++step) {
        for (int layer = 0; layer < kLayers; ++layer) {
          const void* input = inputs[static_cast<std::size_t>(step * kLayers + layer)]->data;
          const std::array<const void*, 2> operands{weights[layer]->data, biases[layer]->data};
          const auto position = static_cast<std::uint64_t>(200 + step);
          off.route(nodes, layer, input, ids_off.data, weights_off.data, operands, workspace.data, position, stream);
          owned.route(nodes, layer, input, ids_on.data, weights_on.data, operands, workspace.data, position, stream);
          check(cudaStreamSynchronize(stream), "owned sync");
          std::array<std::int32_t, kTopK> a{}, b{};
          check(cudaMemcpy(a.data(), ids_off.data, sizeof(a), cudaMemcpyDeviceToHost), "ids");
          check(cudaMemcpy(b.data(), ids_on.data, sizeof(b), cudaMemcpyDeviceToHost), "ids");
          require(std::memcmp(a.data(), b.data(), sizeof(a)) == 0,
                  "owned lookahead changed the real Router at layer " + std::to_string(layer));
          const bool ready = native::lookahead_ids(&owned.activation, kSession, position, layer, look.data(), 100000);
          if (step == 0 || layer == kLayers - 1) {
            require(!ready, "owned lookahead reported without a target");
            continue;
          }
          require(ready, "no owned lookahead at layer " + std::to_string(layer));
          for (int depth = 0; depth < 2; ++depth) {
            const int target = layer + depth + 1;
            if (target >= kLayers) continue;
            const std::array<const void*, 2> masked_operands{weights[target]->data, masked_biases[target]->data};
            off.route(nodes, target, input, ids_reference.data, weights_reference.data, masked_operands,
                      workspace.data, 0, stream);
            check(cudaStreamSynchronize(stream), "owned reference sync");
            std::array<std::int32_t, kTopK> expected{};
            check(cudaMemcpy(expected.data(), ids_reference.data, sizeof(expected), cudaMemcpyDeviceToHost), "ref");
            for (int slot = 0; slot < kTopK; ++slot) {
              require(look[depth * kTopK + slot] >= kExperts / 2, "owned lookahead chose another rank's Expert");
            }
            require(std::memcmp(expected.data(), look.data() + depth * kTopK, sizeof(expected)) == 0,
                    "owned lookahead ids differ at layer " + std::to_string(layer) + " depth " +
                        std::to_string(depth + 1));
            ++owned_checked;
          }
        }
      }
    }
    // MIRAGE_V41_LOOKAHEAD_DEPTHS=2: only L+2 is scored (L+1 slots are -1).
    // Every layer launches each step, as in serving: a target's weights are
    // known from its first launch, so layers 36 / 37 need layers 38 / 39 to
    // have run once, and layers 38 / 39 have no depth-2 target at all.
    std::size_t depth2_checked = 0;
    {
      Instance only2(nodes, true, false, "2");
      for (int step = 0; step < 2; ++step) {
        for (int layer = 0; layer < kLayers; ++layer) {
          const void* input = inputs[static_cast<std::size_t>(step * kLayers + layer)]->data;
          const std::array<const void*, 2> operands{weights[layer]->data, biases[layer]->data};
          const auto position = static_cast<std::uint64_t>(300 + step);
          only2.route(nodes, layer, input, ids_on.data, weights_on.data, operands, workspace.data, position, stream);
          check(cudaStreamSynchronize(stream), "depth-2 sync");
          const bool ready = native::lookahead_ids(&only2.activation, kSession, position, layer, look.data(), 100000);
          if (step == 0) continue;
          if (layer + 2 >= kLayers) {
            require(!ready, "a depth-2 lookahead without a target at layer " + std::to_string(layer));
            continue;
          }
          require(ready, "no depth-2 lookahead at layer " + std::to_string(layer));
          for (int slot = 0; slot < kTopK; ++slot) require(look[slot] == -1, "depth 1 was scored");
          const std::array<const void*, 2> target_operands{weights[layer + 2]->data, biases[layer + 2]->data};
          off.route(nodes, layer + 2, input, ids_reference.data, weights_reference.data, target_operands,
                    workspace.data, 0, stream);
          check(cudaStreamSynchronize(stream), "depth-2 reference sync");
          std::array<std::int32_t, kTopK> expected{};
          check(cudaMemcpy(expected.data(), ids_reference.data, sizeof(expected), cudaMemcpyDeviceToHost), "ref");
          require(std::memcmp(expected.data(), look.data() + kTopK, sizeof(expected)) == 0,
                  "depth-2 lookahead ids differ at layer " + std::to_string(layer));
          ++depth2_checked;
        }
      }
    }
    require(depth2_checked == static_cast<std::size_t>(kLayers - 2),
            "depth-2-only mode checked " + std::to_string(depth2_checked) + " layers instead of " +
                std::to_string(kLayers - 2));
    std::printf("  depth-2-only mode: %zu layers exact\n", depth2_checked);
    check(cudaStreamDestroy(stream), "stream destroy");
    std::printf("mirage_deepseek_v41_lookahead_test: PASS (%zu real Router launches byte-identical, "
                "%zu lookahead depths exact, %zu unavailable as expected, %zu owned-mode depths exact)\n",
                compared, lookahead_checked, unavailable, owned_checked);
    return EXIT_SUCCESS;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "mirage_deepseek_v41_lookahead_test: FAIL: %s\n", error.what());
    return EXIT_FAILURE;
  }
}
