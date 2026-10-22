// The DSpark drafter runtime on the CPU (module M3c): the committed tiny drafter
// Plan (tests/fixtures/deepseek_v41_dspark/tiny_rank3_plan.json, pinned to the
// M3a compiler by test_deepseek_v41_dspark_activation.py) is projected with its
// two target views bound as shared operands, activated through the generic
// ModelRuntime with a mock kernel provider (integer lane arithmetic standing in
// for every drafter kernel) and a mock Expert store, and driven by DsparkDrafter:
// draft steps (positions, window rows, ring wrap), per-slot state operations
// (truncate, clear, fork, checkpoint/restore) on a three-state bank, the failure
// path, the shared-operand binding from a target Runtime, and the env switch.
#include "dspark_drafter.hpp"
#include "dspark_window.hpp"
#include "model_package_plan.hpp"

#include <nlohmann/json.hpp>

#include <array>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace dspark = mirage::experiments::deepseek_v41::serve::dspark;
namespace model = mirage::model_runtime_candidate;
using Json = nlohmann::json;

namespace {

void check(const bool ok, const char* what) {
  if (!ok) throw std::runtime_error(what);
}
template <class F>
void rejects(F f, const char* what) {
  try {
    f();
  } catch (const std::exception&) {
    return;
  }
  throw std::runtime_error(what);
}

// ---- host platform -----------------------------------------------------------
struct HostPlatform final : model::ExecutionPlatform {
  model::MemoryRegion allocate(model::MemoryKind kind, std::size_t bytes, std::size_t alignment) override {
    if (bytes == 0) return {};
    void* p = nullptr;
    check(posix_memalign(&p, std::max(alignment, sizeof(void*)), bytes) == 0, "allocation failed");
    std::memset(p, 0, bytes);
    return {p, kind == model::MemoryKind::host_mapped ? p : nullptr, bytes, std::max(alignment, sizeof(void*)),
            reinterpret_cast<std::uintptr_t>(p)};
  }
  void release(model::MemoryRegion r) noexcept override { std::free(r.device); }
  model::StreamHandle create_stream() override { return ++handles; }
  void destroy_stream(model::StreamHandle) noexcept override {}
  model::EventHandle create_event() override { return ++handles; }
  void destroy_event(model::EventHandle) noexcept override {}
  void zero(void* device, std::size_t bytes, model::StreamHandle) override { std::memset(device, 0, bytes); }
  void record(model::EventHandle, model::StreamHandle) override {}
  model::WaitResult wait(model::EventHandle, const std::atomic_bool& cancelled) override {
    return cancelled.load() ? model::WaitResult::cancelled : model::WaitResult::complete;
  }
  void quiesce(model::StreamHandle) noexcept override {}
  std::uintptr_t handles{10};
};

// ---- mock kernels: integer lanes stand in for the drafter arithmetic -----------
// bf16 lanes are uint16 integers here; the chain makes drafts[i] =
// t + valid + i + 1 and confidence[i] = valid + 0.25 i with valid = the window
// slots valid for the anchor (dspark_window.hpp), so the test can predict the
// outputs from the Plan's state contract alone.
struct Trace {
  std::vector<std::string> operations;
  bool fail_embedding{false};
};

template <class T>
T* at(void* p) { return static_cast<T*>(p); }
template <class T>
const T* at(const void* p) { return static_cast<const T*>(p); }

std::int32_t launch_mock(void* instance, const mirage::ResidentLaunchV1* launch) {
  auto& trace = *static_cast<Trace*>(instance);
  const auto& d = *launch->descriptor;
  const std::string_view op(d.operation_id);
  trace.operations.emplace_back(op);
  const auto rows = [&](const mirage::RuntimeTensorDescriptorV1& t) { return static_cast<std::size_t>(t.shape[0]); };
  if (op == "window.main_proj") {
    // main_x[i][j] = main_hidden[i][j] for the first d lanes of the E = tokens rows.
    const auto width = static_cast<std::size_t>(d.inputs[0].shape[1]);
    const auto hidden = static_cast<std::size_t>(d.outputs[0].shape[1]);
    const auto e = launch->tokens;
    if (e == 0 || e > rows(d.inputs[0])) return 3;
    for (std::size_t i = 0; i < e; ++i)
      std::memcpy(at<std::uint16_t>(launch->outputs[0]) + i * hidden,
                  at<std::uint16_t>(launch->inputs[0]) + i * width, hidden * 2);
    return 0;
  }
  if (op == "window.append") {
    const auto e = launch->tokens;  // E, the window rows (M3a's contract)
    const auto hidden = static_cast<std::size_t>(d.inputs[0].shape[1]);
    const auto slots = d.mutable_state_count - 1;
    const auto window = rows(d.mutable_state[slots]);
    auto* map = at<std::int64_t>(launch->mutable_state[slots]);
    for (std::size_t i = 0; i < e; ++i) {
      const std::uint64_t position = launch->position + 1 + i - e;
      const auto slot = dspark::ring_slot(position, window);
      for (std::size_t ring = 0; ring < slots; ++ring) {
        const auto head = static_cast<std::size_t>(d.mutable_state[ring].shape[1]);
        std::memcpy(at<std::uint16_t>(launch->mutable_state[ring]) + slot * head,
                    at<std::uint16_t>(launch->inputs[0]) + i * hidden, head * 2);
      }
      map[slot] = dspark::slot_entry(position);
    }
    return 0;
  }
  if (op == "embedding") {
    if (trace.fail_embedding) return 3;
    const auto token = *at<std::int64_t>(launch->inputs[0]);
    const auto b = rows(d.outputs[0]), hc = static_cast<std::size_t>(d.outputs[0].shape[1]);
    const auto hidden = static_cast<std::size_t>(d.outputs[0].shape[2]);
    auto* out = at<std::uint16_t>(launch->outputs[0]);
    std::memset(out, 0, b * hc * hidden * 2);
    for (std::size_t r = 0; r < b; ++r)
      for (std::size_t c = 0; c < hc; ++c) out[(r * hc + c) * hidden] = static_cast<std::uint16_t>(token);
    auto* pre = at<float>(launch->outputs[1]);
    for (std::size_t r = 0; r < b; ++r)
      for (std::size_t c = 0; c < hc; ++c) pre[r * hc + c] = c == 0 ? 1.0F : 0.0F;
    return 0;
  }
  if (op.ends_with(".attention")) {
    const auto window = rows(d.mutable_state[1]);
    const std::span<const std::int64_t> map(at<std::int64_t>(launch->mutable_state[1]), window);
    const auto valid = static_cast<std::uint16_t>(dspark::valid_slot_count(map, launch->position));
    const auto lanes = static_cast<std::size_t>(d.inputs[0].bytes / 2);
    for (std::size_t i = 0; i < lanes; ++i)
      at<std::uint16_t>(launch->outputs[0])[i] = static_cast<std::uint16_t>(at<std::uint16_t>(launch->inputs[0])[i] + valid);
    std::memcpy(launch->outputs[1], launch->inputs[1], d.inputs[1].bytes);
    return 0;
  }
  if (op.ends_with(".ffn_prepare")) {
    const auto b = rows(d.inputs[0]), hc = static_cast<std::size_t>(d.inputs[0].shape[1]);
    const auto hidden = static_cast<std::size_t>(d.inputs[0].shape[2]);
    for (std::size_t r = 0; r < b; ++r)
      std::memcpy(at<std::uint16_t>(launch->outputs[0]) + r * hidden,
                  at<std::uint16_t>(launch->inputs[0]) + r * hc * hidden, hidden * 2);
    std::memcpy(launch->outputs[1], launch->inputs[1], d.inputs[1].bytes);
    std::memset(launch->outputs[2], 0, d.outputs[2].bytes);
    std::memset(launch->outputs[3], 0, d.outputs[3].bytes);
    return 0;
  }
  if (op.ends_with(".router")) {
    const auto b = rows(d.outputs[0]), k = static_cast<std::size_t>(d.outputs[0].shape[1]);
    for (std::size_t r = 0; r < b; ++r)
      for (std::size_t j = 0; j < k; ++j) {
        at<std::int32_t>(launch->outputs[0])[r * k + j] = static_cast<std::int32_t>((r + j) % 4);
        at<float>(launch->outputs[1])[r * k + j] = 1.0F / static_cast<float>(k);
      }
    return 0;
  }
  if (op.ends_with(".ffn_finish")) {
    // next = attention + routed (routed is 0 from the mock store).
    const auto b = rows(d.inputs[0]), hc = static_cast<std::size_t>(d.inputs[0].shape[1]);
    const auto hidden = static_cast<std::size_t>(d.inputs[0].shape[2]);
    for (std::size_t r = 0; r < b; ++r)
      for (std::size_t c = 0; c < hc; ++c)
        for (std::size_t j = 0; j < hidden; ++j)
          at<std::uint16_t>(launch->outputs[0])[(r * hc + c) * hidden + j] = static_cast<std::uint16_t>(
              at<std::uint16_t>(launch->inputs[0])[(r * hc + c) * hidden + j] +
              static_cast<std::uint16_t>(at<float>(launch->inputs[1])[r * hidden + j]));
    return 0;
  }
  if (op == "draft_norm") {
    const auto b = rows(d.inputs[0]), hc = static_cast<std::size_t>(d.inputs[0].shape[1]);
    const auto hidden = static_cast<std::size_t>(d.inputs[0].shape[2]);
    for (std::size_t r = 0; r < b; ++r)
      std::memcpy(at<std::uint16_t>(launch->outputs[0]) + r * hidden,
                  at<std::uint16_t>(launch->inputs[0]) + r * hc * hidden, hidden * 2);
    return 0;
  }
  if (op == "lm_head") {
    const auto b = rows(d.inputs[0]), hidden = static_cast<std::size_t>(d.inputs[0].shape[1]);
    const auto vocab = static_cast<std::size_t>(d.outputs[0].shape[1]);
    auto* logits = at<float>(launch->outputs[0]);
    std::memset(logits, 0, d.outputs[0].bytes);
    for (std::size_t r = 0; r < b; ++r)
      logits[r * vocab + (at<std::uint16_t>(launch->inputs[0])[r * hidden] + r + 1) % vocab] = 1.0F;
    return 0;
  }
  if (op.starts_with("markov.")) {
    const auto step = static_cast<std::size_t>(op.back() - '0');
    const auto vocab = static_cast<std::size_t>(d.inputs[0].shape[1]);
    const auto* logits = at<float>(launch->inputs[0]) + step * vocab;
    std::size_t best = 0;
    for (std::size_t v = 1; v < vocab; ++v) if (logits[v] > logits[best]) best = v;
    *at<std::int64_t>(launch->outputs[0]) = static_cast<std::int64_t>(best);
    std::memset(launch->outputs[1], 0, d.outputs[1].bytes);
    at<std::uint16_t>(launch->outputs[1])[0] = static_cast<std::uint16_t>(*at<std::int64_t>(launch->inputs[1]));
    return 0;
  }
  if (op == "finish") {
    const auto b = rows(d.outputs[0]), hc = static_cast<std::size_t>(d.inputs[0].shape[1]);
    const auto hidden = static_cast<std::size_t>(d.inputs[0].shape[2]);
    for (std::size_t i = 0; i < b; ++i) {
      at<std::int64_t>(launch->outputs[0])[i] = *at<std::int64_t>(launch->inputs[2 + b + i]);
      at<float>(launch->outputs[1])[i] =
          static_cast<float>(at<std::uint16_t>(launch->inputs[0])[i * hc * hidden + 1]) + 0.25F * static_cast<float>(i);
    }
    return 0;
  }
  if (op == "target.head") return 0;
  return 2;
}

bool validate_mock(const mirage::ResidentNodeDescriptorV1* node, const char**) noexcept {
  return node != nullptr && node->operation_id != nullptr;
}
void* create_mock(const void* input, const mirage::ResidentNodeDescriptorV1* const*, std::size_t, const char**) {
  return const_cast<void*>(input);
}
void destroy_mock(void*) {}

constexpr std::array<const char*, 12> kernel_ids{
    "deepseek_v41.dspark_main_proj.tp4_local.v1", "deepseek_v41.dspark_window_append.v1",
    "deepseek_v41.dspark_embedding.tp4_local.v1", "deepseek_v41.dspark_attention.tp4_local.v1",
    "deepseek_v41.ffn_prepare.v1", "deepseek_v41.router_sqrtsoftplus_top3.v1", "deepseek_v41.ffn_finish.v1",
    "deepseek_v41.final_norm.v1", "deepseek_v41.dspark_lm_head.tp4_local_bf16.v1",
    "deepseek_v41.dspark_markov_step.tp4_local.v1", "deepseek_v41.dspark_confidence.v1", "test.target.head"};
constexpr const char* expert_kernel = "deepseek_v41.fp4_routed_expert.colsplit4.v1";
constexpr const char* expert_quantization = "fp4-e2m1-ue8m0-group32-v1";

// ---- mock Expert store: routed = 0, shared = ffn_input --------------------------
// The contract is M2's drafter pool (experts/rank<r>/index.json): workspace
// max_tokens 1, as the TP4 target pools declare. The fixed-rows domains (5 x
// top-3) are bounded by their route buffers, not by that host-routed capacity
// (ModelRuntime, M9a); this test runs the real projection against it.
struct MockStore final : model::ExpertStorePort {
  model::ExpertStoreContract contract() const noexcept override {
    return {expert_kernel, "sm_121", expert_quantization, 4096, 5'050'368, 91'392, 1, 1, true};
  }
  void validate_routed_node(const mirage::ResidentNodeDescriptorV1& node,
                            const mirage::RoutedDomainDescriptorV1& domain) const override {
    check(node.output_count == 2 && domain.top_k == 3 && domain.expert_count == 4, "routed node differs");
  }
  void dispatch_routed(std::size_t, const model::RoutedDispatch& request, const std::atomic_bool&) override {
    const auto& d = *request.launch.descriptor;
    // The fixed-rows domain: the Expert node sees B rows whatever E the step ran.
    check(request.launch.tokens == 5 && request.route_ids.size() == 15, "routed launch is not 5 rows x top-3");
    ++dispatches;
    routes += request.route_ids.size();
    std::memset(request.launch.outputs[0], 0, d.outputs[0].bytes);
    std::memcpy(request.launch.outputs[1], request.launch.inputs[0], d.outputs[1].bytes);
  }
  void release(std::size_t) noexcept override {}
  void shutdown() noexcept override {}
  std::size_t dispatches{}, routes{};
};

// ---- the fixture: plan JSON + a synthetic Resident index ---------------------------
Json load_plan() {
  std::ifstream stream(MIRAGE_DSPARK_TINY_PLAN_PATH);
  check(static_cast<bool>(stream), "cannot read the tiny plan fixture");
  return Json::parse(stream);
}

Json synthetic_resident(const Json& plan, const std::set<std::string>& shared, std::size_t& pack_bytes) {
  Json views = Json::array();
  std::size_t offset = 0, data = 0;
  for (const auto& operand : plan.at("resident_operands")) {
    if (shared.contains(operand.at("view_id").get<std::string>())) continue;
    Json view = operand;
    view["length"] = operand.at("bytes");
    view.erase("bytes");
    view.update({{"offset", offset}, {"alignment", 4096}, {"sha256", std::string(64, 'd')},
                 {"sources", Json::array()}, {"source_set_sha256", std::string(64, 'e')}});
    views.push_back(view);
    const auto bytes = operand.at("bytes").get<std::size_t>();
    data += bytes;
    offset = (offset + bytes + 4095) / 4096 * 4096;
  }
  pack_bytes = offset;
  return {{"schema_version", 1}, {"package_kind", "mirage-resident-execution-package"},
          {"compiler_id", "fixture"}, {"identity", plan.at("identity")}, {"plan_sha256", std::string(64, 'f')},
          {"build_contract_sha256", std::string(64, 'a')}, {"pack_relative_path", "resident.pack"},
          {"pack_sha256", std::string(64, 'b')}, {"alignment", 4096}, {"data_bytes", data},
          {"padding_bytes", pack_bytes - data}, {"pack_bytes", pack_bytes}, {"views", views}};
}

mirage::ScalarType scalar(const std::string& name) {
  if (name == "bf16") return mirage::ScalarType::bf16;
  if (name == "fp32") return mirage::ScalarType::fp32;
  if (name == "int64") return mirage::ScalarType::int64;
  throw std::runtime_error("unexpected dtype " + name);
}

struct Harness {
  Harness() {
    plan = load_plan();
    const auto rank = plan.at("identity").at("graph_variant").get<std::string>().back() - '0';
    suffix = ".rank" + std::to_string(rank);
    registry.register_resident_plugin(
        mirage::ResidentKernelPluginV1{mirage::kernel_plugin_abi_v1, "test.dspark.mock", kernel_ids.data(),
                                       kernel_ids.size(), validate_mock, create_mock, destroy_mock, launch_mock, false},
        trace);
  }
  // A "target" Runtime holding the embedding vocab quarter, to export it (M12: the
  // drafter's head quarter is its own pack view).
  std::unique_ptr<model::ModelRuntime> target() {
    model::PlanSpec spec;
    spec.target_sm = "sm_121";
    spec.max_sessions = 1;
    spec.max_positions = 16;
    spec.buffers = {model::BufferSpec{"t.in", model::BufferStorage::input, mirage::ScalarType::int64, 1,
                                      {1, 0, 0, 0}, {1, 0, 0, 0}, 8, 8, 0, 0},
                    model::BufferSpec{"t.out", model::BufferStorage::output, mirage::ScalarType::int64, 1,
                                      {1, 0, 0, 0}, {1, 0, 0, 0}, 8, 8, 0, 1}};
    std::size_t offset = 0;
    for (const auto& operand : plan.at("resident_operands")) {
      const auto id = operand.at("view_id").get<std::string>();
      if (id != "resident.embed.weight" + suffix) continue;
      model::ResidentOperandSpec view{id, offset, operand.at("bytes").get<std::size_t>(),
                                      scalar(operand.at("dtype")), 2, {}, {}, false};
      for (std::size_t axis = 0; axis < 2; ++axis) {
        view.shape[axis] = operand.at("shape")[axis].get<std::int64_t>();
        view.element_strides[axis] = operand.at("element_strides")[axis].get<std::int64_t>();
      }
      spec.resident_operands.push_back(view);
      offset = (offset + view.bytes + 4095) / 4096 * 4096;
    }
    check(spec.resident_operands.size() == 1, "target fixture lacks the embedding quarter");
    spec.nodes = {model::NodeSpec{"target.head", model::NodeKind::resident, "target.head", "test.target.head",
                                  {}, {0}, {1}, {}, {0}, 0, 256}};
    spec.output_buffers = {1};
    target_image = std::make_shared<std::vector<std::byte>>(offset);
    model::ResidentImage image{target_image->data(), offset, target_image};
    return model::ModelRuntime::activate({std::move(spec), image}, registry, platform, {});
  }
  // The index leaves out the target view (as the adopted package does); `shared`
  // binds it (or not: the negative case).
  std::unique_ptr<model::ModelRuntime> drafter(std::span<const model::SharedOperandBinding> shared,
                                               const std::size_t states) {
    const std::set<std::string> ids{"resident.embed.weight" + suffix};
    std::size_t pack_bytes = 0;
    const auto resident = synthetic_resident(plan, ids, pack_bytes);
    const std::array pools{model::ExpertPoolKey{expert_kernel, expert_quantization}};
    auto spec = model::project_model_plan(plan, resident, pools, 1, plan.at("limits").at("max_positions"), shared);
    image = std::make_shared<std::vector<std::byte>>(pack_bytes);
    model::ActivatedModel activated{std::move(spec), model::ResidentImage{image->data(), pack_bytes, image},
                                    std::vector<model::SharedOperandBinding>(shared.begin(), shared.end())};
    model::ConversationStateConfig bank;
    if (states != 0) {
      bank.count = states;
      bank.max_reserved_bytes = std::size_t{1} << 30;
    }
    return model::ModelRuntime::activate(std::move(activated), registry, platform, {store}, bank);
  }

  Json plan;
  std::string suffix;
  std::shared_ptr<Trace> trace = std::make_shared<Trace>();
  std::shared_ptr<HostPlatform> platform = std::make_shared<HostPlatform>();
  std::shared_ptr<MockStore> store = std::make_shared<MockStore>();
  std::shared_ptr<std::vector<std::byte>> image, target_image;
  mirage::KernelRegistry registry;
};

const std::vector<std::string> node_sequence{
    "window.main_proj", "window.append", "embedding", "layer.2.attention", "layer.2.ffn_prepare",
    "layer.2.router", "layer.2.experts", "layer.2.ffn_finish", "draft_norm", "lm_head",
    "markov.0", "markov.1", "markov.2", "markov.3", "markov.4", "finish"};

std::vector<std::uint16_t> rows_of(const std::size_t rows, const std::size_t width, const std::uint16_t seed) {
  std::vector<std::uint16_t> values(rows * width);
  for (std::size_t i = 0; i < values.size(); ++i) values[i] = static_cast<std::uint16_t>(seed + i);
  return values;
}

dspark::DraftStepRequest request(const std::uint64_t anchor, const std::int64_t token,
                                 const std::vector<std::uint16_t>& rows, const std::size_t width) {
  return {anchor, token, rows.data(), rows.size() / width, width, true};
}

void expect_drafts(const dspark::DraftStepResult& result, const std::int64_t token, const std::size_t valid,
                   const char* what) {
  check(result.count == 5, what);
  for (std::size_t i = 0; i < 5; ++i) {
    check(result.drafts[i] == token + static_cast<std::int64_t>(valid + i + 1), what);
    check(result.confidence[i] == static_cast<float>(valid) + 0.25F * static_cast<float>(i), what);
  }
}

// ---- tests ----------------------------------------------------------------------
void test_projection_needs_the_shared_bindings() {
  Harness h;
  rejects([&] { static_cast<void>(h.drafter({}, 0)); }, "drafter Plan projected without its target views");
  auto target = h.target();
  const auto shared = dspark::shared_operands_from_target(*target, 3);
  check(shared.size() == 1 && shared[0].view_id == "resident.embed.weight.rank3" &&
            shared[0].dtype == mirage::ScalarType::bf16 && shared[0].shape[0] == 256 && shared[0].shape[1] == 5120,
        "shared operands exported from the target differ");
  rejects([&] { static_cast<void>(dspark::shared_operands_from_target(*target, 2)); },
          "another rank's views exported");
  // Wrong rank for the bindings is refused by activate_drafter's own check.
  rejects([&] {
    dspark::DrafterActivation activation{"/nonexistent/activation.json", 2, shared, 0, 0};
    static_cast<void>(dspark::activate_drafter(activation, h.registry, h.platform, nullptr, nullptr));
  }, "bindings of another rank accepted");
  rejects([&] {
    dspark::DrafterActivation activation{"/nonexistent/activation.json", 3, shared, 2, 0};
    static_cast<void>(dspark::activate_drafter(activation, h.registry, h.platform, nullptr, nullptr));
  }, "a bank without its budget accepted");
}

void test_draft_steps_follow_the_window_contract() {
  Harness h;
  auto target = h.target();
  const auto shared = dspark::shared_operands_from_target(*target, 3);
  dspark::DsparkDrafter drafter(h.drafter(shared, 3), dspark::host_memcpy_copy());
  const auto& g = drafter.geometry();
  // The tiny geometry has one main_hidden source (width = hidden); the 1017 drafter's is 3 x 5120.
  check(g.block_size == 5 && g.window == 8 && g.main_hidden_width == 5120 && g.layers == 1 &&
            g.ring_ids == std::vector<std::string>{"state.dspark.kv.2"} && g.state_bytes == 8 * 512 * 2 + 8 * 8 &&
            g.max_positions == 65536 && drafter.state_count() == 3 && drafter.bound() == 0,
        "drafter geometry differs from the tiny Plan");
  // The shared embedding is the target's bytes; the head quarter (M12) is the drafter image's own BF16 view.
  check(drafter.runtime().resident_view("resident.embed.weight.rank3").device == shared[0].device,
        "the drafter does not read the target's embedding quarter");
  {
    const auto head = drafter.runtime().resident_view("resident.head.weight.rank3");
    check(head.dtype == mirage::ScalarType::bf16 && head.shape[0] == 256 && head.shape[1] == 5120 &&
              head.bytes == 256U * 5120U * 2U && head.device != nullptr && head.device != shared[0].device,
          "the drafter's head quarter is not its own BF16 pack view");
  }

  // Step 1: positions 0..3 join the window (E = 4, P = 3); every row is valid.
  std::vector<std::int64_t> expected(8, 0);
  const auto rows4 = rows_of(4, g.main_hidden_width, 100);
  h.trace->operations.clear();
  auto result = drafter.draft_step(request(3, 11, rows4, g.main_hidden_width));
  // The Plugin sees the 15 Resident/Router nodes in Plan order; the routed node
  // (layer.2.experts) goes to the Expert store with 5 rows x top-3 routes.
  std::vector<std::string> resident_sequence;
  for (const auto& node : node_sequence) if (!node.ends_with(".experts")) resident_sequence.push_back(node);
  check(h.trace->operations == resident_sequence, "the draft step is not the 16-node forward_spec sequence");
  check(h.store->dispatches == 1 && h.store->routes == 15, "the routed node did not run 5 rows x top-3");
  dspark::append_slot_map(expected, 3, 4);
  check(drafter.slot_map(0) == expected, "slot map after the first append differs");
  expect_drafts(result, 11, 4, "drafts after the first step differ");
  // The appended rows reached the ring (row i -> slot i, the first 512 lanes).
  {
    const auto bytes = drafter.checkpoint(0);
    const auto* ring = reinterpret_cast<const std::uint16_t*>(bytes.data());
    check(ring[2 * 512] == static_cast<std::uint16_t>(100 + 2 * g.main_hidden_width) && ring[7 * 512] == 0,
          "ring rows differ from the appended main_x rows");
  }
  // Step 2: positions 4..9 (E = 6, P = 9) wrap the 8-slot ring; all 8 slots valid.
  const auto rows6 = rows_of(6, g.main_hidden_width, 300);
  result = drafter.draft_step(request(9, 20, rows6, g.main_hidden_width));
  dspark::append_slot_map(expected, 9, 6);
  check(drafter.slot_map(0) == expected && dspark::valid_slot_count(expected, 9) == 8, "ring wrap differs");
  expect_drafts(result, 20, 8, "drafts after the wrap differ");
  // The same inputs on another state start from an empty window: only the new rows are valid.
  drafter.bind(1);
  result = drafter.draft_step(request(9, 20, rows6, g.main_hidden_width));
  expect_drafts(result, 20, 6, "an empty drafter state is not all-invalid");
  check(drafter.slot_map(0) == expected, "state 1's step touched state 0");
  // Rows with a stride and from a device (= host here) pointer.
  drafter.bind(2);
  std::vector<std::uint16_t> strided(2 * (g.main_hidden_width + 64), 7);
  const dspark::DraftStepRequest device_rows{5, 3, strided.data(), 2, g.main_hidden_width + 64, false};
  result = drafter.draft_step(device_rows);
  expect_drafts(result, 3, 2, "strided device rows differ");
  // Bounds: E outside [1, W], rows before position 0, anchor past the Plan's positions.
  rejects([&] { static_cast<void>(drafter.draft_step(request(9, 1, rows_of(9, g.main_hidden_width, 0), g.main_hidden_width))); },
          "E > W accepted");
  rejects([&] { static_cast<void>(drafter.draft_step(request(2, 1, rows4, g.main_hidden_width))); },
          "rows before position 0 accepted");
  // P + E must stay within the Plan's positions (run(E) commits P + E).
  rejects([&] { static_cast<void>(drafter.draft_step(request(65533, 1, rows4, g.main_hidden_width))); },
          "anchor past the positions accepted");
  rejects([&] { drafter.bind(3); }, "a state outside the bank bound");
}

void test_state_operations() {
  Harness h;
  auto target = h.target();
  const auto shared = dspark::shared_operands_from_target(*target, 3);
  dspark::DsparkDrafter drafter(h.drafter(shared, 3), dspark::host_memcpy_copy());
  const auto width = drafter.geometry().main_hidden_width;
  std::vector<std::int64_t> expected(8, 0);
  static_cast<void>(drafter.draft_step(request(9, 20, rows_of(8, width, 1), width)));
  dspark::append_slot_map(expected, 9, 8);
  check(drafter.slot_map(0) == expected, "seed append differs");
  // truncate(6): positions 6..9 leave; 2..5 stay. The next step at P = 6 sees 5 valid rows.
  check(drafter.truncate(0, 6) == 4, "truncate removed the wrong count");
  dspark::truncate_slot_map(expected, 6);
  check(drafter.slot_map(0) == expected && dspark::valid_slot_count(expected, 6) == 4, "truncate differs");
  auto result = drafter.draft_step(request(6, 2, rows_of(1, width, 9), width));
  expect_drafts(result, 2, 5, "drafts after truncate differ");
  check(drafter.truncate(0, 100) == 0, "truncate above the window removed entries");
  // fork(0 -> 1): same state, independent afterwards.
  drafter.fork(0, 1);
  check(drafter.slot_map(1) == drafter.slot_map(0), "fork did not copy the slot map");
  check(drafter.checkpoint(1) == drafter.checkpoint(0), "fork did not copy the rings");
  drafter.bind(0);
  const auto on_0 = drafter.draft_step(request(7, 4, rows_of(1, width, 5), width));
  drafter.bind(1);
  const auto on_1 = drafter.draft_step(request(7, 4, rows_of(1, width, 5), width));
  check(on_0.drafts == on_1.drafts && on_0.confidence == on_1.confidence, "forked states draft differently");
  rejects([&] { drafter.fork(1, 1); }, "fork onto itself accepted");
  // checkpoint / restore round trip; clear = all-invalid.
  const auto saved = drafter.checkpoint(0);
  check(saved.size() == drafter.geometry().state_bytes, "checkpoint size differs");
  drafter.clear(0);
  check(drafter.slot_map(0) == std::vector<std::int64_t>(8, 0), "clear left entries");
  result = drafter.draft_step(request(8, 1, rows_of(1, width, 2), width));
  expect_drafts(result, 1, 1, "a cleared state is not all-invalid");
  drafter.restore(0, saved);
  check(drafter.checkpoint(0) == saved, "restore differs from the checkpoint");
  rejects([&] { drafter.restore(0, std::span<const std::byte>(saved.data(), saved.size() - 8)); },
          "a short checkpoint restored");
  rejects([&] { static_cast<void>(drafter.checkpoint(3)); }, "checkpoint of a state outside the bank");
}

// M14: save_rows / restore_rows undo a draft step over [first, first + rows)
// exactly (rings + slot map), including a ring wrap; the step over fewer rows
// afterwards leaves the state a run without the early step leaves.
void test_saved_rows_undo_a_step() {
  Harness h;
  auto target = h.target();
  const auto shared = dspark::shared_operands_from_target(*target, 3);
  dspark::DsparkDrafter drafter(h.drafter(shared, 3), dspark::host_memcpy_copy());
  const auto width = drafter.geometry().main_hidden_width;
  static_cast<void>(drafter.draft_step(request(9, 20, rows_of(8, width, 1), width)));  // positions 2..9
  for (const auto& [first, rows] : {std::pair<std::uint64_t, std::size_t>{10, 3}, {14, 4}}) {
    // Reference: state 1 = state 0, then only the one-row step (the kept row).
    drafter.fork(0, 1);
    drafter.bind(1);
    const auto kept = drafter.draft_step(request(first, 7, rows_of(1, width, 40), width));
    const auto before = drafter.checkpoint(0);
    const auto saved = drafter.save_rows(0, first, rows);
    check(saved.size() == drafter.saved_row_bytes(rows) && saved.size() == 8 * 8 + rows * 512 * 2,
          "saved rows are the slot map and the rows' ring entries");
    drafter.bind(0);
    static_cast<void>(drafter.draft_step(request(first + rows - 1, 9, rows_of(rows, width, 40), width)));
    check(drafter.checkpoint(0) != before, "the early step changed the state");
    drafter.restore_rows(0, first, rows, saved);
    check(drafter.checkpoint(0) == before, "restore_rows differs from the state before the step");
    drafter.bind(0);
    const auto redraft = drafter.draft_step(request(first, 7, rows_of(1, width, 40), width));
    check(drafter.checkpoint(0) == drafter.checkpoint(1) && redraft.drafts == kept.drafts &&
              redraft.confidence == kept.confidence,
          "the redraft after the restore differs from the run without the early step");
    rejects([&] { drafter.restore_rows(0, first, rows, std::span<const std::byte>(saved.data(), saved.size() - 2)); },
            "short saved rows restored");
  }
  rejects([&] { static_cast<void>(drafter.save_rows(0, 3, 0)); }, "zero saved rows accepted");
  rejects([&] { static_cast<void>(drafter.save_rows(0, 3, 9)); }, "saved rows beyond the window accepted");
  rejects([&] { static_cast<void>(drafter.save_rows(3, 3, 2)); }, "saved rows of a state outside the bank");
}

void test_failure_poisons_until_recover() {
  Harness h;
  auto target = h.target();
  const auto shared = dspark::shared_operands_from_target(*target, 3);
  dspark::DsparkDrafter drafter(h.drafter(shared, 2), dspark::host_memcpy_copy());
  const auto width = drafter.geometry().main_hidden_width;
  static_cast<void>(drafter.draft_step(request(3, 1, rows_of(4, width, 1), width)));
  h.trace->fail_embedding = true;
  rejects([&] { static_cast<void>(drafter.draft_step(request(4, 1, rows_of(1, width, 1), width))); },
          "a failed kernel launch did not fail the step");
  h.trace->fail_embedding = false;
  rejects([&] { static_cast<void>(drafter.draft_step(request(4, 1, rows_of(1, width, 1), width))); },
          "a poisoned session ran a step");
  drafter.recover();
  // The recovered (zeroed) state drafts from an empty window.
  const auto result = drafter.draft_step(request(4, 1, rows_of(1, width, 1), width));
  expect_drafts(result, 1, 1, "recovery did not reset the drafter state");
  check(drafter.bound() == 0, "recovery changed the bound state");
}

void test_unbanked_single_state() {
  Harness h;
  auto target = h.target();
  const auto shared = dspark::shared_operands_from_target(*target, 3);
  dspark::DsparkDrafter drafter(h.drafter(shared, 0), dspark::host_memcpy_copy());
  check(drafter.state_count() == 1, "an unbanked drafter has one state");
  const auto width = drafter.geometry().main_hidden_width;
  expect_drafts(drafter.draft_step(request(0, 5, rows_of(1, width, 1), width)), 5, 1, "unbanked step differs");
  rejects([&] { drafter.bind(1); }, "a second state bound without a bank");
  rejects([&] { drafter.fork(0, 1); }, "fork without a bank");
}

void test_environment_switch() {
  unsetenv("MIRAGE_V41_DSPARK");
  unsetenv("MIRAGE_V41_DSPARK_ACTIVATION");
  unsetenv("MIRAGE_V41_DSPARK_BANK_BYTES");
  check(!dspark::drafter_switch_from_environment().on, "the drafter is on by default");
  setenv("MIRAGE_V41_DSPARK", "0", 1);
  check(!dspark::drafter_switch_from_environment().on, "MIRAGE_V41_DSPARK=0 is on");
  setenv("MIRAGE_V41_DSPARK", "1", 1);
  rejects([] { static_cast<void>(dspark::drafter_switch_from_environment()); }, "on without an activation path");
  setenv("MIRAGE_V41_DSPARK_ACTIVATION", "/stage/dspark/activation.json", 1);
  auto value = dspark::drafter_switch_from_environment();
  check(value.on && value.activation == "/stage/dspark/activation.json" && value.bank_budget_bytes == 0,
        "switch values differ");
  setenv("MIRAGE_V41_DSPARK_BANK_BYTES", "123456", 1);
  check(dspark::drafter_switch_from_environment().bank_budget_bytes == 123456, "bank bytes differ");
  setenv("MIRAGE_V41_DSPARK_BANK_BYTES", "lots", 1);
  rejects([] { static_cast<void>(dspark::drafter_switch_from_environment()); }, "malformed bank bytes accepted");
  setenv("MIRAGE_V41_DSPARK", "2", 1);
  rejects([] { static_cast<void>(dspark::drafter_switch_from_environment()); }, "MIRAGE_V41_DSPARK=2 accepted");
  unsetenv("MIRAGE_V41_DSPARK");
  unsetenv("MIRAGE_V41_DSPARK_ACTIVATION");
  unsetenv("MIRAGE_V41_DSPARK_BANK_BYTES");
}

void test_window_arithmetic() {
  std::vector<std::int64_t> slots(8, 0);
  dspark::append_slot_map(slots, 3, 4);
  check(slots == std::vector<std::int64_t>{1, 2, 3, 4, 0, 0, 0, 0}, "append differs");
  // Valid positions at anchor P are (P - 8, P]: at P = 10 only position 3 of 0..3 remains.
  check(dspark::valid_slot_count(slots, 3) == 4 && dspark::valid_slot_count(slots, 10) == 1 &&
            dspark::valid_slot_count(slots, 11) == 0 && dspark::valid_slot_count(slots, 2) == 3,
        "validity window differs");
  dspark::append_slot_map(slots, 11, 8);
  check(slots == std::vector<std::int64_t>{9, 10, 11, 12, 5, 6, 7, 8} && dspark::valid_slot_count(slots, 11) == 8,
        "wrapped append differs");
  check(dspark::truncate_slot_map(slots, 9) == 3 && slots == std::vector<std::int64_t>{9, 0, 0, 0, 5, 6, 7, 8},
        "truncate differs");
  // A stale entry (position 8 in slot 0 while the anchor moved to 17) is invalid: slot 0 now belongs to 16.
  check(!dspark::slot_valid(slots, 0, 17) && dspark::slot_valid(slots, 0, 8), "stale slot counted valid");
}

}  // namespace

int main() {
  try {
    test_window_arithmetic();
    test_projection_needs_the_shared_bindings();
    test_draft_steps_follow_the_window_contract();
    test_state_operations();
    test_saved_rows_undo_a_step();
    test_failure_poisons_until_recover();
    test_unbanked_single_state();
    test_environment_switch();
    std::cout << "dspark drafter tests passed\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "dspark drafter test failed: " << error.what() << '\n';
    return 1;
  }
}
