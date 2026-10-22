// Gate of deepseek_v41.dspark_window_append.v1 (module M3b) through the resident
// Plugin on one emulated TP4 rank (the node is replicated work):
//   1. the E rows of main_x at positions P-E+1 .. P land in ring slots q mod 128 of
//      the three stage rings, bit for bit the per-row C1 composition of the gated
//      primitives (act_quant twin, fp8 gemv M = 1 twin, glue rmsnorm, glue base_rope
//      at the row's position, act_quant in place) -- which also gates the row RoPE
//      kernel against the glue kernel;
//   2. the same rows against a double host model of the official append_main
//      (tolerance: BF16 / FP8 round trips);
//   3. the other slots and the slot map: exact (map[q mod 128] = q + 1);
//   4. launches the contract rejects (E = 0, E > 128, E > P + 1, a foreign node).
// --time prints the step time at E = 1 and E = 128.
#include "v41_dspark_reference.hpp"

#include "deepseek_v41_ffn_glue.hpp"
#include "mirage/backends/deepseek_v41_ffn/decode_twins_v41.h"
#include "mirage/backends/deepseek_v41_ffn/dspark_v41.h"

#include <cuda.h>
#include <cuda_runtime.h>

#include <array>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

extern "C" cudaError_t mirage_deepseek_v41_fp8_gemv_m1(const void*, const void*, void*, const void*, const void*, int,
                                                       int, cudaStream_t);

namespace {

using namespace dspark_test;
namespace e = mirage::backends::deepseek_v41_ffn::embedded;
namespace v41 = mirage::backends::deepseek_v41_ffn;

constexpr int kStages = 3;
constexpr std::size_t kWorkspace = 5'718'016;  // the Plan's explicit value
constexpr std::uint32_t kRank = 2;

bool no_collective(void*, const void*, void*, std::size_t, void*) noexcept { return false; }

struct StageWeights {
  Fp8Matrix wkv;
  std::vector<std::uint16_t> kv_norm;
  Device wkv_codes, wkv_scales, kv_norm_device;
};

struct Fixture {
  std::array<StageWeights, kStages> stages;
  std::array<Device, kStages> rings;
  Device slot_map, main_x, workspace, dummy_output;
  std::vector<std::uint16_t> main_x_host;
  Node node;
  void* instance{};
  v41::ActivationInput activation{};
  CUcontext context{};
  cudaStream_t stream{};
  // the composed C1 reference's modules
  CUmodule glue{};
  CUfunction rmsnorm{}, base_rope{};
  Device row_fp8, row_scale, row_kv, row_kv_scale;

  explicit Fixture(Rng& rng) {
    for (int s = 0; s < kStages; ++s) {
      auto& w = stages[static_cast<std::size_t>(s)];
      w.wkv = make_fp8_matrix(kHeadDim, kHidden, 1.0 / std::sqrt(kHidden), rng);
      w.kv_norm = uniform_bf16(kHeadDim, 0.5, 1.5, rng);
      w.wkv_codes = upload(w.wkv.codes);
      w.wkv_scales = upload(w.wkv.scales);
      w.kv_norm_device = upload(w.kv_norm);
      rings[static_cast<std::size_t>(s)] = Device(kWindow * kHeadDim * 2);
    }
    slot_map = Device(kWindow * 8);
    main_x_host = random_bf16(static_cast<std::size_t>(kWindow) * kHidden, 1.0, rng);
    main_x = upload(main_x_host);
    workspace = Device(kWorkspace);
    dummy_output = Device(256);
    row_fp8 = Device(kHidden);
    row_scale = Device(kHidden / 32);
    row_kv = Device(kHeadDim * 2);
    row_kv_scale = Device(kHeadDim / 32);
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream");
    check(cuCtxGetCurrent(&context), "cuCtxGetCurrent");
    check(cuModuleLoadData(&glue, e::glue_cubin), "glue cubin");
    check(cuModuleGetFunction(&rmsnorm, glue, "deepseek_v41_rmsnorm"), "rmsnorm");
    check(cuModuleGetFunction(&base_rope, glue, "deepseek_v41_base_rope"), "base_rope");

    node.op = "window.append";
    node.kernel = "deepseek_v41.dspark_window_append.v1";
    node.inputs = {tensor("activation.window.main_x", B16, 2, {kWindow, kHidden})};
    const char* ring_ids[] = {"state.dspark.kv.40", "state.dspark.kv.41", "state.dspark.kv.42"};
    for (int s = 0; s < kStages; ++s) {
      node.states.push_back(tensor(ring_ids[s], B16, 2, {kWindow, kHeadDim}));
      node.state_ptrs.push_back(rings[static_cast<std::size_t>(s)].p);
    }
    node.states.push_back(tensor("state.dspark.slot_position", I64, 8, {kWindow}));
    node.state_ptrs.push_back(slot_map.p);
    static const std::array<std::string, 9> ids = [] {
      std::array<std::string, 9> out;
      for (int s = 0; s < kStages; ++s) {
        out[static_cast<std::size_t>(3 * s)] = "resident.mtp." + std::to_string(s) + ".attn.wkv.weight";
        out[static_cast<std::size_t>(3 * s + 1)] = "resident.mtp." + std::to_string(s) + ".attn.wkv.scale";
        out[static_cast<std::size_t>(3 * s + 2)] = "resident.mtp." + std::to_string(s) + ".attn.kv_norm.weight";
      }
      return out;
    }();
    for (int s = 0; s < kStages; ++s) {
      const auto& w = stages[static_cast<std::size_t>(s)];
      node.operands.push_back(operand(ids[static_cast<std::size_t>(3 * s)].c_str(), F8, 1, {kHeadDim, kHidden}));
      node.operand_ptrs.push_back(w.wkv_codes.p);
      node.operands.push_back(operand(ids[static_cast<std::size_t>(3 * s + 1)].c_str(), U8, 1, {16, 160}));
      node.operand_ptrs.push_back(w.wkv_scales.p);
      node.operands.push_back(operand(ids[static_cast<std::size_t>(3 * s + 2)].c_str(), B16, 2, {kHeadDim}));
      node.operand_ptrs.push_back(w.kv_norm_device.p);
    }
    node.finish(kWorkspace);

    activation.expected_context = context;
    static int owner_token = 0;
    activation.context_owner = std::shared_ptr<const void>(&owner_token, [](const void*) {});
    activation.tensor_parallel_world = kWorld;
    activation.tensor_parallel_rank = kRank;
    activation.tensor_parallel_opaque = this;
    activation.all_reduce_bf16 = &no_collective;
    activation.all_reduce_fp32 = &no_collective;
    activation.all_gather_fp32 = &no_collective;
    activation.attention_profile = v41::V41AttentionProfile::flash_1017_v1;
    const auto& plugin = v41::resident_plugin();
    const ResidentNodeDescriptorV1* descs[] = {&node.desc};
    const char* reason = nullptr;
    instance = plugin.create(&activation, descs, 1, &reason);
    if (instance == nullptr) throw std::runtime_error(std::string("plugin create: ") + (reason ? reason : "?"));
  }
  ~Fixture() {
    if (instance != nullptr) v41::resident_plugin().destroy(instance);
    if (glue != nullptr) cuModuleUnload(glue);
    if (stream != nullptr) cudaStreamDestroy(stream);
  }

  std::int32_t launch(std::size_t rows, std::uint64_t anchor) {
    mirage::ResidentLaunchV1 request{};
    request.descriptor = &node.desc;
    const void* inputs[] = {main_x.p};
    void* outputs[] = {dummy_output.p};
    request.inputs = inputs;
    request.outputs = outputs;
    request.mutable_state = node.state_ptrs.data();
    request.resident_operands = node.operand_ptrs.data();
    request.workspace = workspace.p;
    request.tokens = rows;
    request.position = anchor;
    request.stream = stream;
    return v41::resident_plugin().launch(instance, &request);
  }

  // The per-row C1 composition for stage s at position q of main_x row i.
  std::vector<std::uint16_t> composed_row(int stage, int row, long long position) {
    const auto& w = stages[static_cast<std::size_t>(stage)];
    const auto* x = main_x.at(static_cast<std::size_t>(row) * kHidden * 2);
    check(mirage_v41_act_quant(x, row_fp8.p, row_scale.p, 1, kHidden, stream), "act_quant twin");
    check(mirage_deepseek_v41_fp8_gemv_m1(row_fp8.p, w.wkv_codes.p, row_kv.p, row_scale.p, w.wkv_scales.p, kHeadDim,
                                          kHidden, stream),
          "fp8 gemv m1");
    CUdeviceptr in = reinterpret_cast<CUdeviceptr>(row_kv.p), weight = reinterpret_cast<CUdeviceptr>(w.kv_norm_device.p);
    int elements = kHeadDim;
    void* norm_arguments[] = {&in, &weight, &in, &elements};
    check(cuLaunchKernel(rmsnorm, 1, 1, 1, 512, 1, 1, 0, reinterpret_cast<CUstream>(stream), norm_arguments, nullptr),
          "glue rmsnorm");
    int pos = static_cast<int>(position), heads = 1, direction = 0;
    void* rope_arguments[] = {&in, &pos, &heads, &direction};
    check(cuLaunchKernel(base_rope, 1, 1, 1, 256, 1, 1, 0, reinterpret_cast<CUstream>(stream), rope_arguments, nullptr),
          "glue base_rope");
    check(mirage_v41_act_quant_inplace(row_kv.p, row_kv_scale.p, 1, kHeadDim, stream), "act_quant inplace twin");
    check(cudaStreamSynchronize(stream), "composed sync");
    return row_kv.get<std::uint16_t>(kHeadDim);
  }
};

struct Scenario {
  long long anchor;
  int rows;
};

void run_scenario(Gates& g, Fixture& f, const Scenario& sc, Rng& rng) {
  const std::string tag = "append P=" + std::to_string(sc.anchor) + " E=" + std::to_string(sc.rows);
  // Initial state: an arbitrary ring pattern and an arbitrary slot map.
  std::array<std::vector<std::uint16_t>, kStages> ring0;
  for (int s = 0; s < kStages; ++s) {
    ring0[static_cast<std::size_t>(s)] = random_bf16(static_cast<std::size_t>(kWindow) * kHeadDim, 2.0, rng);
    f.rings[static_cast<std::size_t>(s)].put(ring0[static_cast<std::size_t>(s)]);
  }
  std::vector<long long> map0(kWindow);
  for (auto& v : map0) v = static_cast<long long>(rng.next() % 4000);
  f.slot_map.put(map0);
  check(cudaDeviceSynchronize(), "uploads");
  const std::int32_t status = f.launch(static_cast<std::size_t>(sc.rows), static_cast<std::uint64_t>(sc.anchor));
  check(cudaStreamSynchronize(f.stream), "launch sync");
  g.record(tag + " launch status", status == 0, "status " + std::to_string(status));
  if (status != 0) return;
  std::array<std::vector<std::uint16_t>, kStages> ring1;
  for (int s = 0; s < kStages; ++s)
    ring1[static_cast<std::size_t>(s)] = f.rings[static_cast<std::size_t>(s)].get<std::uint16_t>(
        static_cast<std::size_t>(kWindow) * kHeadDim);
  const auto map1 = f.slot_map.get<long long>(kWindow);
  const long long first = sc.anchor - sc.rows + 1;
  // Slot map and untouched slots: exact.
  std::vector<bool> written(kWindow, false);
  for (int i = 0; i < sc.rows; ++i) written[static_cast<std::size_t>((first + i) % kWindow)] = true;
  std::size_t map_bad = 0, untouched_bad = 0;
  for (int slot = 0; slot < kWindow; ++slot) {
    long long expected = map0[static_cast<std::size_t>(slot)];
    if (written[static_cast<std::size_t>(slot)]) {
      const long long q = sc.anchor - ((sc.anchor - slot) % kWindow + kWindow) % kWindow;
      expected = q + 1;
    }
    map_bad += map1[static_cast<std::size_t>(slot)] != expected;
    if (!written[static_cast<std::size_t>(slot)])
      for (int s = 0; s < kStages; ++s)
        untouched_bad += std::memcmp(&ring0[static_cast<std::size_t>(s)][static_cast<std::size_t>(slot) * kHeadDim],
                                     &ring1[static_cast<std::size_t>(s)][static_cast<std::size_t>(slot) * kHeadDim],
                                     kHeadDim * 2) != 0;
  }
  g.record(tag + " slot map", map_bad == 0, std::to_string(map_bad) + " entries differ");
  g.record(tag + " untouched slots", untouched_bad == 0, std::to_string(untouched_bad) + " rows differ");
  // Written rows: the composed C1 reference (exact) and the host model (tolerance).
  std::size_t composed_bad = 0;
  std::vector<float> actual, reference;
  const auto main_x = as_float(f.main_x_host);
  std::vector<float> x_deq(kHidden), kv(kHeadDim);
  std::vector<float> kv_norm_f[kStages];
  for (int s = 0; s < kStages; ++s) kv_norm_f[s] = as_float(f.stages[static_cast<std::size_t>(s)].kv_norm);
  for (int i = 0; i < sc.rows; ++i) {
    const long long q = first + i;
    const int slot = static_cast<int>(q % kWindow);
    act_quant_row(&main_x[static_cast<std::size_t>(i) * kHidden], kHidden, nullptr, nullptr, x_deq.data(), false);
    for (int s = 0; s < kStages; ++s) {
      const auto* got = &ring1[static_cast<std::size_t>(s)][static_cast<std::size_t>(slot) * kHeadDim];
      const auto composed = f.composed_row(s, i, q);
      composed_bad += std::memcmp(got, composed.data(), kHeadDim * 2) != 0;
      window_kv_row(x_deq.data(), f.stages[static_cast<std::size_t>(s)].wkv, kv_norm_f[s].data(), q, kv.data());
      for (int d = 0; d < kHeadDim; ++d) {
        actual.push_back(bf16_to_float(got[d]));
        reference.push_back(kv[d]);
      }
    }
  }
  g.record(tag + " rows == composed C1 (exact)", composed_bad == 0,
           std::to_string(composed_bad) + " of " + std::to_string(sc.rows * kStages) + " rows differ");
  const auto stats = compare(actual, reference);
  // The rows are FP8 round trips of O(1) values: one E4M3 step near a rounding
  // boundary is <= 1/8 of the value; the host model and the kernels agree far
  // closer than that on average.
  const bool ok = stats.relative_rms() <= 2e-2 && stats.max_abs <= 0.25 * stats.rms_reference + 1e-3;
  g.record(tag + " rows vs host model", ok, stats_text(stats));
}

void run_rejections(Gates& g, Fixture& f) {
  g.record("reject E = 0", f.launch(0, 10) == static_cast<std::int32_t>(mirage::KernelStatusV1::invalid_launch));
  g.record("reject E = 129", f.launch(129, 200) == static_cast<std::int32_t>(mirage::KernelStatusV1::invalid_launch));
  g.record("reject E > P + 1", f.launch(6, 4) == static_cast<std::int32_t>(mirage::KernelStatusV1::invalid_launch));
  g.record("admit E = P + 1", f.launch(5, 4) == 0);
  check(cudaStreamSynchronize(f.stream), "rejections sync");
  Node foreign = f.node;
  foreign.op = "window.append.other";
  foreign.finish(kWorkspace);
  const char* reason = nullptr;
  g.record("validate rejects a foreign operation id", !v41::resident_plugin().validate(&foreign.desc, &reason),
           reason ? reason : "");
  Node wrong = f.node;
  wrong.finish(kWorkspace + 256);
  g.record("validate rejects another workspace", !v41::resident_plugin().validate(&wrong.desc, &reason),
           reason ? reason : "");
  g.record("validate admits the contract", v41::resident_plugin().validate(&f.node.desc, &reason), reason ? reason : "");
}

void time_steps(Fixture& f) {
  cudaEvent_t begin{}, end{};
  check(cudaEventCreate(&begin), "event");
  check(cudaEventCreate(&end), "event");
  for (const int rows : {1, 3, 6, 128}) {
    constexpr int iterations = 20;
    for (int i = 0; i < 3; ++i) f.launch(static_cast<std::size_t>(rows), 1000);
    check(cudaStreamSynchronize(f.stream), "warm");
    check(cudaEventRecord(begin, f.stream), "record");
    for (int i = 0; i < iterations; ++i)
      if (f.launch(static_cast<std::size_t>(rows), 1000 + static_cast<std::uint64_t>(i)) != 0)
        throw std::runtime_error("timed launch failed");
    check(cudaEventRecord(end, f.stream), "record");
    check(cudaEventSynchronize(end), "timing sync");
    float ms = 0.0F;
    check(cudaEventElapsedTime(&ms, begin, end), "elapsed");
    std::printf("TIME window_append E=%d: %.1f us per step (3 stages, %d iterations)\n", rows,
                ms * 1000.0F / iterations, iterations);
  }
  cudaEventDestroy(begin);
  cudaEventDestroy(end);
}

}  // namespace

int main(int argc, char** argv) {
  bool timing = false;
  for (int i = 1; i < argc; ++i)
    if (std::strcmp(argv[i], "--time") == 0) timing = true;
  try {
    check(cudaSetDevice(0), "cudaSetDevice");
    check(cudaFree(nullptr), "runtime init");
    Rng rng(0x5eed0dd5ULL);
    Fixture f(rng);
    Gates g;
    // E = 2..8 run the few-row FP8 GEMM (M11), E = 1 the M = 1 twin, E > 8 the cubin;
    // every row is checked against the per-row M = 1 composition bit for bit.
    for (const Scenario sc : {Scenario{0, 1}, Scenario{5, 6}, Scenario{127, 128}, Scenario{131, 2}, Scenario{300, 6},
                              Scenario{1000, 128}, Scenario{700, 5}, Scenario{4095, 8}, Scenario{60, 9}})
      run_scenario(g, f, sc, rng);
    run_rejections(g, f);
    if (timing) time_steps(f);
    return g.summary("dspark window append");
  } catch (const std::exception& error) {
    std::fprintf(stderr, "error: %s\n", error.what());
    return 2;
  }
}
