#include "cuda_execution_platform.hpp"
#include "cuda_runtime_api.hpp"
#include "generation.hpp"
#include "model_package_loader.hpp"
#include "package_runtime_adapter.hpp"
#include "runtime_test_access.hpp"
#include "strict_json.hpp"
#include "mirage/backends/deepseek_v41_ffn/plugin.hpp"
#include "../dual_node/cluster_store.hpp"

#include <cuda.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <limits>
#include <set>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>
#include <unistd.h>

namespace model = mirage::model_runtime_candidate;
namespace gpu = mirage::model_runtime_candidate::cuda;
namespace native = mirage::backends::deepseek_v41_ffn;
namespace gen = mirage::experiments::full_target_runtime;
namespace dual = mirage::experiments::deepseek_v41::dual_node;

namespace {

// Diagnostic pass-through Expert store (MIRAGE_V41_EXPERT_TIMELINE=file): one
// row per routed dispatch with the local pool's demand deltas (faults, bytes,
// reads, last I/O batch time) and the wall time of the dispatch (host demand
// plus enqueue), for per-layer decode I/O budgets. With a dual-node store the
// row also carries both owners' per-dispatch metrics (owner 1 as reported by
// the Worker) and the Head's transport/serialization times. Records go to a
// buffer reserved up front and are written at shutdown, so dispatch never
// allocates (262,144 rows: 6,553 forty-layer steps).
class TimelineStore final : public model::ExpertStorePort {
 public:
  TimelineStore(std::shared_ptr<model::ExpertStorePort> inner,
                const mirage::PackageRuntime* pool, std::string path,
                const dual::ClusterStore* cluster = nullptr)
      : inner_(std::move(inner)), pool_(pool), cluster_(cluster),
        path_(std::move(path)) {
    records_.reserve(1U << 18);
  }
  [[nodiscard]] model::ExpertStoreContract contract() const noexcept override {
    return inner_->contract();
  }
  void validate_routed_node(const mirage::ResidentNodeDescriptorV1& node,
                            const mirage::RoutedDomainDescriptorV1& domain) const override {
    inner_->validate_routed_node(node, domain);
  }
  void begin_step(std::size_t slot, model::StreamHandle stream, bool graph_replay) override {
    inner_->begin_step(slot, stream, graph_replay);
  }
  [[nodiscard]] bool try_dispatch_resident(std::size_t slot,
                                           const mirage::ResidentLaunchV1& launch,
                                           const mirage::RoutedDomainDescriptorV1& domain,
                                           const std::atomic_bool& cancelled) override {
    return inner_->try_dispatch_resident(slot, launch, domain, cancelled);
  }
  void complete_step(std::size_t slot) override { inner_->complete_step(slot); }
  void dispatch_routed(std::size_t slot, const model::RoutedDispatch& request,
                       const std::atomic_bool& cancelled) override {
    Record record{};
    record.layer = request.domain ? request.domain->layer_id : 0xffffffffU;
    for (std::size_t i = 0; i < record.routes.size() && i < request.route_ids.size(); ++i)
      record.routes[i] = request.route_ids[i];
    const auto before = pool_ ? pool_->snapshot() : mirage::RuntimeSnapshot{};
    const auto start = std::chrono::steady_clock::now();
    inner_->dispatch_routed(slot, request, cancelled);
    record.wall_ns = static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - start).count());
    if (pool_) {
      const auto after = pool_->snapshot();
      record.faults = after.faults - before.faults;
      record.bytes = after.filesystem_bytes - before.filesystem_bytes;
      record.reads = after.filesystem_reads - before.filesystem_reads;
      record.io_ns = record.faults ? after.last_io_elapsed_ns : 0;
      record.ready = after.ready_pages;
    }
    if (cluster_) record.cluster = cluster_->last_dispatch();
    if (records_.size() < records_.capacity()) records_.push_back(record);
  }
  void release(std::size_t slot) noexcept override { inner_->release(slot); }
  void shutdown() noexcept override {
    if (!written_) {
      written_ = true;
      std::ofstream out(path_);
      out << "seq\tlayer\troutes\tfaults\tbytes\treads\tlast_io_ns\twall_ns\tready_pages";
      if (cluster_) {
        for (const char* owner : {"o0", "o1"}) {
          for (const char* field : {"routes", "faults", "hits", "acquire_ns", "compute_ns"})
            out << '\t' << owner << '_' << field;
        }
        out << "\treadback_ns\tsend_ns\trecv_wait_ns\tadd_ns\tdispatch_ns";
      }
      out << '\n';
      for (std::size_t i = 0; i < records_.size(); ++i) {
        const auto& r = records_[i];
        out << i << '\t' << r.layer << '\t';
        for (std::size_t j = 0; j < r.routes.size(); ++j) out << (j ? "," : "") << r.routes[j];
        out << '\t' << r.faults << '\t' << r.bytes << '\t' << r.reads << '\t' << r.io_ns
            << '\t' << r.wall_ns << '\t' << r.ready;
        if (cluster_) {
          const auto& c = r.cluster;
          for (const auto& owner : c.owners)
            out << '\t' << owner.routes << '\t' << owner.unique_faults << '\t' << owner.unique_hits
                << '\t' << owner.acquire_ns << '\t' << owner.compute_readback_ns;
          out << '\t' << c.input_readback_ns << '\t' << c.send_ns << '\t' << c.receive_wait_ns
              << '\t' << c.partial_upload_add_completion_ns << '\t' << c.dispatch_ns;
        }
        out << '\n';
      }
    }
    inner_->shutdown();
  }

 private:
  struct Record {
    std::uint32_t layer;
    std::array<std::uint32_t, 6> routes;
    std::uint64_t faults, bytes, reads, io_ns, wall_ns, ready;
    dual::ClusterDispatchRecord cluster;
  };
  std::shared_ptr<model::ExpertStorePort> inner_;
  const mirage::PackageRuntime* pool_;
  const dual::ClusterStore* cluster_;
  std::string path_;
  std::vector<Record> records_;
  bool written_{};
};

constexpr std::array<std::uint64_t, 2> table_rows{384'006'168, 384'016'682};
constexpr std::array<int, 2> table_layers{1, 14};
constexpr std::size_t layer_count = 40;
constexpr std::size_t layer_hidden_bytes = 4 * 5120 * sizeof(std::uint16_t);
constexpr std::size_t layer_pre_mix_bytes = 4 * sizeof(float);
constexpr std::size_t layer_ffn_input_bytes = 5120 * sizeof(std::uint16_t);
constexpr std::size_t layer_attention_output_bytes =
    5120 * sizeof(std::uint16_t);
constexpr std::size_t layer_attention_q_bytes =
    16'384 * sizeof(std::uint16_t);
constexpr std::size_t layer_attention_kv_bytes =
    641 * 512 * sizeof(std::uint16_t);
constexpr std::size_t layer_attention_topk_bytes =
    640 * sizeof(std::int32_t);
constexpr std::size_t layer_attention_o_lora_bytes =
    4096 * sizeof(std::uint16_t);
constexpr std::size_t layer_ffn_raw_mixes_bytes = 24 * sizeof(float);
constexpr std::size_t layer_ffn_mixes_bytes = 24 * sizeof(float);
constexpr std::size_t layer_ffn_post_bytes = 4 * sizeof(float);
constexpr std::size_t layer_ffn_comb_bytes = 16 * sizeof(float);
constexpr std::size_t layer_routed_bytes = 5120 * sizeof(float);
constexpr std::size_t layer_shared_bytes = 5120 * sizeof(std::uint16_t);
constexpr std::size_t layer_expert_bytes = 6 * 5120 * sizeof(std::uint16_t);
constexpr std::size_t layer_expert_intermediate_bytes =
    6 * 2304 * sizeof(std::uint16_t);
constexpr std::size_t layer_route_ids_bytes = 6 * sizeof(std::int32_t);
constexpr std::size_t layer_route_weights_bytes = 6 * sizeof(float);
constexpr std::size_t engram_gate_bytes = 4 * sizeof(float);
constexpr std::size_t engram_kv_bytes = 25'600 * sizeof(std::uint16_t);
constexpr std::size_t engram_gate0_trace_offset = 0;
constexpr std::size_t engram_gate1_trace_offset =
    engram_gate0_trace_offset + engram_gate_bytes;
constexpr std::size_t engram_kv0_trace_offset =
    engram_gate1_trace_offset + engram_gate_bytes;
constexpr std::size_t engram_kv1_trace_offset =
    engram_kv0_trace_offset + engram_kv_bytes;
constexpr std::size_t hidden_trace_offset =
    engram_kv1_trace_offset + engram_kv_bytes;
constexpr std::size_t pre_mix_trace_offset =
    hidden_trace_offset + layer_count * layer_hidden_bytes;
constexpr std::size_t input_trace_offset =
    pre_mix_trace_offset + layer_count * layer_pre_mix_bytes;
constexpr std::size_t attention_trace_offset =
    input_trace_offset + layer_count * layer_hidden_bytes;
constexpr std::size_t attention_pre_trace_offset =
    attention_trace_offset + layer_count * layer_hidden_bytes;
constexpr std::size_t attention_raw_mixes_trace_offset =
    attention_pre_trace_offset + layer_count * layer_pre_mix_bytes;
constexpr std::size_t attention_mixes_trace_offset =
    attention_raw_mixes_trace_offset + layer_count * layer_ffn_raw_mixes_bytes;
constexpr std::size_t attention_output_trace_offset =
    attention_mixes_trace_offset + layer_count * layer_ffn_mixes_bytes;
constexpr std::size_t attention_norm_trace_offset =
    attention_output_trace_offset + layer_count * layer_attention_output_bytes;
constexpr std::size_t attention_q0_trace_offset =
    attention_norm_trace_offset + layer_count * layer_ffn_input_bytes;
constexpr std::size_t attention_q1_trace_offset =
    attention_q0_trace_offset + layer_count * layer_attention_q_bytes;
constexpr std::size_t attention_sparse0_trace_offset =
    attention_q1_trace_offset + layer_count * layer_attention_q_bytes;
constexpr std::size_t attention_sparse1_trace_offset =
    attention_sparse0_trace_offset + layer_count * layer_attention_q_bytes;
constexpr std::size_t attention_kv_trace_offset =
    attention_sparse1_trace_offset + layer_count * layer_attention_q_bytes;
constexpr std::size_t attention_topk_trace_offset =
    attention_kv_trace_offset + layer_count * layer_attention_kv_bytes;
constexpr std::size_t attention_o_lora0_trace_offset =
    attention_topk_trace_offset + layer_count * layer_attention_topk_bytes;
constexpr std::size_t attention_o_lora1_trace_offset =
    attention_o_lora0_trace_offset + layer_count * layer_attention_o_lora_bytes;
constexpr std::size_t attention_partial0_trace_offset =
    attention_o_lora1_trace_offset + layer_count * layer_attention_o_lora_bytes;
constexpr std::size_t attention_partial1_trace_offset =
    attention_partial0_trace_offset + layer_count * layer_ffn_input_bytes;
constexpr std::size_t ffn_input_trace_offset =
    attention_partial1_trace_offset + layer_count * layer_ffn_input_bytes;
constexpr std::size_t ffn_pre_norm_trace_offset =
    ffn_input_trace_offset + layer_count * layer_ffn_input_bytes;
constexpr std::size_t ffn_raw_mixes_trace_offset =
    ffn_pre_norm_trace_offset + layer_count * layer_ffn_input_bytes;
constexpr std::size_t ffn_mixes_trace_offset =
    ffn_raw_mixes_trace_offset + layer_count * layer_ffn_raw_mixes_bytes;
constexpr std::size_t ffn_post_trace_offset =
    ffn_mixes_trace_offset + layer_count * layer_ffn_mixes_bytes;
constexpr std::size_t ffn_comb_trace_offset =
    ffn_post_trace_offset + layer_count * layer_ffn_post_bytes;
constexpr std::size_t routed_trace_offset =
    ffn_comb_trace_offset + layer_count * layer_ffn_comb_bytes;
constexpr std::size_t shared_trace_offset =
    routed_trace_offset + layer_count * layer_routed_bytes;
constexpr std::size_t expert_trace_offset =
    shared_trace_offset + layer_count * layer_shared_bytes;
constexpr std::size_t route_ids_trace_offset =
    expert_trace_offset + layer_count * layer_expert_bytes;
constexpr std::size_t expert_gate_trace_offset =
    route_ids_trace_offset + layer_count * layer_route_ids_bytes;
constexpr std::size_t expert_up_trace_offset =
    expert_gate_trace_offset + layer_count * layer_expert_intermediate_bytes;
constexpr std::size_t expert_activation_trace_offset =
    expert_up_trace_offset + layer_count * layer_expert_intermediate_bytes;
constexpr std::size_t route_weights_trace_offset =
    expert_activation_trace_offset + layer_count * layer_expert_intermediate_bytes;
constexpr std::size_t layer_trace_bytes =
    route_weights_trace_offset + layer_count * layer_route_weights_bytes;
constexpr std::size_t c2_hidden_trace_offset =
    2 * layer_count * layer_hidden_bytes;
constexpr std::size_t c2_attention_trace_offset =
    c2_hidden_trace_offset + 2 * layer_count * layer_hidden_bytes;
constexpr std::size_t c2_attention_output_trace_offset =
    c2_attention_trace_offset + 2 * layer_count * layer_hidden_bytes;
constexpr std::size_t c2_attention_raw_mixes_trace_offset =
    c2_attention_output_trace_offset +
    2 * layer_count * layer_attention_output_bytes;
constexpr std::size_t c2_attention_mixes_trace_offset =
    c2_attention_raw_mixes_trace_offset +
    2 * layer_count * layer_ffn_raw_mixes_bytes;
constexpr std::size_t c2_attention_pre_trace_offset =
    c2_attention_mixes_trace_offset +
    2 * layer_count * layer_ffn_mixes_bytes;
constexpr std::size_t c2_attention_norm_trace_offset =
    c2_attention_pre_trace_offset + 2 * layer_count * layer_pre_mix_bytes;
constexpr std::size_t c2_attention_q0_trace_offset =
    c2_attention_norm_trace_offset + 2 * layer_count * layer_ffn_input_bytes;
constexpr std::size_t c2_attention_sparse0_trace_offset =
    c2_attention_q0_trace_offset + 2 * layer_count * layer_attention_q_bytes;
constexpr std::size_t c2_attention_kv_trace_offset =
    c2_attention_sparse0_trace_offset +
    2 * layer_count * layer_attention_q_bytes;
constexpr std::size_t c2_attention_topk_trace_offset =
    c2_attention_kv_trace_offset + layer_count * layer_attention_kv_bytes;
constexpr std::size_t c2_attention_o_lora0_trace_offset =
    c2_attention_topk_trace_offset +
    2 * layer_count * layer_attention_topk_bytes;
constexpr std::size_t c2_attention_partial0_trace_offset =
    c2_attention_o_lora0_trace_offset +
    2 * layer_count * layer_attention_o_lora_bytes;
constexpr std::size_t c2_attention_compressor_pre_norm_trace_offset =
    c2_attention_partial0_trace_offset +
    2 * layer_count * layer_ffn_input_bytes;
constexpr std::size_t c2_attention_compressor_norm_trace_offset =
    c2_attention_compressor_pre_norm_trace_offset +
    2 * layer_count * 512 * sizeof(std::uint16_t);
static_assert(c2_attention_compressor_norm_trace_offset +
                  2 * layer_count * 512 * sizeof(std::uint16_t) <=
              layer_trace_bytes);
constexpr std::size_t c16_layer_trace_bytes = 16 * layer_hidden_bytes;
constexpr std::size_t c16_hidden_trace_offset =
    layer_count * c16_layer_trace_bytes;
constexpr std::size_t c16_attention_trace_offset =
    c16_hidden_trace_offset + layer_count * c16_layer_trace_bytes;
constexpr std::size_t c16_attention_output_layer_bytes =
    16 * layer_attention_output_bytes;
constexpr std::size_t c16_attention_output_trace_offset =
    c16_attention_trace_offset + layer_count * c16_layer_trace_bytes;
constexpr std::size_t c16_attention_raw_mixes_layer_bytes =
    16 * layer_ffn_raw_mixes_bytes;
constexpr std::size_t c16_attention_raw_mixes_trace_offset =
    c16_attention_output_trace_offset +
    layer_count * c16_attention_output_layer_bytes;
constexpr std::size_t c16_attention_mixes_trace_offset =
    c16_attention_raw_mixes_trace_offset +
    layer_count * c16_attention_raw_mixes_layer_bytes;
constexpr std::size_t c16_attention_pre_layer_bytes =
    16 * layer_pre_mix_bytes;
constexpr std::size_t c16_attention_pre_trace_offset =
    c16_attention_mixes_trace_offset +
    layer_count * c16_attention_raw_mixes_layer_bytes;
constexpr std::size_t c16_ffn_pre_norm_trace_offset =
    c16_attention_pre_trace_offset +
    layer_count * c16_attention_pre_layer_bytes;
constexpr std::size_t c16_ffn_input_trace_offset =
    c16_ffn_pre_norm_trace_offset +
    layer_count * c16_attention_output_layer_bytes;
constexpr std::size_t c16_ffn_raw_mixes_trace_offset =
    c16_ffn_input_trace_offset +
    layer_count * c16_attention_output_layer_bytes;
constexpr std::size_t c16_ffn_mixes_trace_offset =
    c16_ffn_raw_mixes_trace_offset +
    layer_count * c16_attention_raw_mixes_layer_bytes;
constexpr std::size_t c16_ffn_post_trace_offset =
    c16_ffn_mixes_trace_offset +
    layer_count * c16_attention_raw_mixes_layer_bytes;
constexpr std::size_t c16_ffn_post_layer_bytes = 16 * layer_ffn_post_bytes;
constexpr std::size_t c16_ffn_comb_trace_offset =
    c16_ffn_post_trace_offset + layer_count * c16_ffn_post_layer_bytes;
constexpr std::size_t c16_ffn_comb_layer_bytes = 16 * layer_ffn_comb_bytes;
constexpr std::size_t c16_routed_trace_offset =
    c16_ffn_comb_trace_offset + layer_count * c16_ffn_comb_layer_bytes;
constexpr std::size_t c16_routed_layer_bytes = 16 * layer_routed_bytes;
constexpr std::size_t c16_shared_trace_offset =
    c16_routed_trace_offset + layer_count * c16_routed_layer_bytes;
constexpr std::size_t c16_shared_layer_bytes = 16 * layer_shared_bytes;
constexpr std::size_t c16_engram_gate0_trace_offset =
    c16_shared_trace_offset + layer_count * c16_shared_layer_bytes;
constexpr std::size_t c16_engram_gate_trace_bytes = 16 * engram_gate_bytes;
constexpr std::size_t c16_engram_gate1_trace_offset =
    c16_engram_gate0_trace_offset + c16_engram_gate_trace_bytes;
constexpr std::size_t c16_engram_kv0_trace_offset =
    c16_engram_gate1_trace_offset + c16_engram_gate_trace_bytes;
constexpr std::size_t c16_engram_kv_trace_bytes = 16 * engram_kv_bytes;
constexpr std::size_t c16_engram_kv1_trace_offset =
    c16_engram_kv0_trace_offset + c16_engram_kv_trace_bytes;
constexpr std::size_t c16_trace_bytes =
    c16_engram_kv1_trace_offset + c16_engram_kv_trace_bytes;

void require(bool value, const std::string& reason) {
  if (!value) throw std::runtime_error(reason);
}

std::vector<std::byte> read_fd(int fd, std::uint64_t bytes,
                               const char* label) {
  require(bytes != 0 && bytes <= 64 * 1024, std::string(label) + " extent differs");
  std::vector<std::byte> result(static_cast<std::size_t>(bytes));
  std::size_t done{};
  while (done != result.size()) {
    const auto count = pread(fd, result.data() + done, result.size() - done,
                             static_cast<off_t>(done));
    if (count > 0) {
      done += static_cast<std::size_t>(count);
    } else if (count < 0 && errno == EINTR) {
      continue;
    } else {
      throw std::runtime_error(std::string("short read from ") + label);
    }
  }
  return result;
}

const model::BoundModelArtifact& find(
    std::span<const model::BoundModelArtifact> artifacts,
    const std::string& id, const char* role) {
  const auto found = std::find_if(
      artifacts.begin(), artifacts.end(),
      [&](const auto& item) { return item.artifact_id == id; });
  require(found != artifacts.end() && found->role == role && found->fd >= 0 &&
              found->bytes != 0 && found->owner,
          "bound DeepSeek artifact differs: " + id);
  return *found;
}

struct Context final {
  CUdevice device{};
  CUcontext context{};
  Context() {
    int major{}, minor{}, sms{};
    require(cuInit(0) == CUDA_SUCCESS &&
                cuDeviceGet(&device, 0) == CUDA_SUCCESS &&
                cuDeviceGetAttribute(&major,
                                     CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
                                     device) == CUDA_SUCCESS &&
                cuDeviceGetAttribute(&minor,
                                     CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
                                     device) == CUDA_SUCCESS &&
                cuDeviceGetAttribute(&sms, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,
                                     device) == CUDA_SUCCESS &&
                major == 12 && minor == 1 && sms == 48,
            "DeepSeek full Target requires NVIDIA GB10 sm_121");
    require(cuDevicePrimaryCtxRetain(&context, device) == CUDA_SUCCESS &&
                cuCtxPushCurrent(context) == CUDA_SUCCESS,
            "cannot retain the primary CUDA context");
  }
  ~Context() noexcept {
    CUcontext current{};
    if (cuCtxSynchronize() != CUDA_SUCCESS ||
        cuCtxPopCurrent(&current) != CUDA_SUCCESS || current != context ||
        cuDevicePrimaryCtxRelease(device) != CUDA_SUCCESS) {
      std::terminate();
    }
  }
};

// Activation-time device placement of the verified Resident image (opt-in).
// Bytes are copied unchanged and read back; with release_source_after_placement
// the loader then drops its mapped source, so steady state keeps one copy.
struct DeviceResidentImage final {
  std::shared_ptr<Context> context;
  CUdeviceptr base{};
  ~DeviceResidentImage() {
    if (!base) return;
    CUcontext current{};
    if (cuCtxGetCurrent(&current) != CUDA_SUCCESS) std::terminate();
    const bool push = current != context->context;
    if ((push && cuCtxPushCurrent(context->context) != CUDA_SUCCESS) ||
        cuMemFree(base) != CUDA_SUCCESS ||
        (push && (cuCtxPopCurrent(&current) != CUDA_SUCCESS ||
                  current != context->context)))
      std::terminate();
  }
};

struct LayerTrace final {
  void* storage{};
  explicit LayerTrace(const std::size_t bytes = layer_trace_bytes) {
    require(cuMemHostAlloc(&storage, bytes,
                           CU_MEMHOSTALLOC_PORTABLE) == CUDA_SUCCESS,
            "cannot allocate DeepSeek layer trace");
    std::memset(storage, 0, bytes);
  }
  ~LayerTrace() noexcept {
    if (storage != nullptr && cuMemFreeHost(storage) != CUDA_SUCCESS) {
      std::terminate();
    }
  }
  [[nodiscard]] void* at(const std::size_t offset) const noexcept {
    return static_cast<std::byte*>(storage) + offset;
  }
  LayerTrace(const LayerTrace&) = delete;
  LayerTrace& operator=(const LayerTrace&) = delete;
};

void bind_engram_tables(std::span<const model::BoundModelArtifact> artifacts,
                        native::ActivationInput& activation,
                        const std::shared_ptr<native::EngramIoStats>& stats) {
  require(artifacts.size() == 4, "full DeepSeek requires two Engram descriptors/shards");
  for (std::size_t index = 0; index < table_rows.size(); ++index) {
    const auto prefix = "engram.layer" + std::to_string(table_layers[index]) +
                        ".rows.";
    const auto descriptor_id = prefix + "descriptor";
    const auto shard_id = prefix + "shard";
    const auto& descriptor = find(artifacts, descriptor_id,
                                  "random-access-index");
    const auto& shard = find(artifacts, shard_id,
                             "random-access-store");
    require(descriptor.owner == shard.owner,
            "Engram descriptor/shard ownership differs");
    const auto raw = read_fd(descriptor.fd, descriptor.bytes,
                             "Engram table descriptor");
    const std::string payload(reinterpret_cast<const char*>(raw.data()), raw.size());
    const auto document = mirage::detail::parse_strict_json(payload);
    const auto& table = document.at("table");
    const auto& weight = table.at("weight");
    const auto& scale = table.at("scale");
    require(document.is_object() && document.size() == 6 &&
                document.at("schema_version") == 1 &&
                document.at("kind") == "deepseek-v41-engram-shard-store" &&
                document.at("model_id") == "deepseek-ai/DeepSeek-V4.1-Flash" &&
                document.at("revision") ==
                    "dba1be0a40aa45a94ad051997016db3960a90277" &&
                document.at("source_layout_sha256") ==
                    "e5ac58cfa405c414404f6109b2cee84fa1ce7a7d65b089d9e450854066128c6b" &&
                table.is_object() && table.size() == 6 &&
                table.at("table_index") == index &&
                table.at("layer_id") == table_layers[index] &&
                table.at("rows") == table_rows[index] &&
                table.at("artifact_id") == shard_id &&
                weight.is_object() && weight.size() == 4 &&
                weight.at("bytes") == table_rows[index] * 256 &&
                weight.at("row_bytes") == 256 &&
                weight.at("dtype") == "F8_E4M3" &&
                scale.is_object() && scale.size() == 4 &&
                scale.at("bytes") == table_rows[index] * 8 &&
                scale.at("row_bytes") == 8 &&
                scale.at("dtype") == "F8_E8M0",
            "Engram table descriptor differs");
    activation.engram_tables[index] = native::EngramTableInput{
        shard.fd, weight.at("offset").get<std::uint64_t>(), shard.fd,
        scale.at("offset").get<std::uint64_t>(), table_rows[index], shard.owner,
        stats};
  }
}

struct TokenResult final {
  std::vector<std::byte> hidden;
  std::vector<std::byte> logits;
  std::int64_t greedy{};
};

struct BatchResult final {
  std::vector<std::byte> hidden;
  std::vector<std::byte> logits;
  std::vector<std::byte> greedy;
};

std::vector<std::byte> copy_device(model::BufferView view,
                                   const char* label, std::size_t bytes = 0) {
  if (bytes == 0) bytes = view.bytes;
  require(view.device != nullptr && bytes != 0 && bytes <= view.bytes,
          std::string("DeepSeek ") + label + " output differs");
  std::vector<std::byte> result(bytes);
  require(cuMemcpyDtoH(result.data(), reinterpret_cast<CUdeviceptr>(view.device),
                       result.size()) == CUDA_SUCCESS,
          std::string("DeepSeek ") + label + " download failed");
  return result;
}

TokenResult run(model::ModelSession& session, std::int64_t token) {
  require(session.input_count() == 1 && session.output_count() == 3,
          "DeepSeek full Target token ports differ");
  const auto input = session.input(0);
  require(input.bytes >= sizeof(token) && session.output(2).bytes >= sizeof(token) &&
              cuMemcpyHtoD(reinterpret_cast<CUdeviceptr>(input.device), &token,
                           sizeof(token)) == CUDA_SUCCESS,
          "DeepSeek token upload differs");
  session.run(1);
  TokenResult result{copy_device(session.output(0), "final hidden", 5120 * sizeof(std::uint16_t)),
                     copy_device(session.output(1), "logits", 129280 * sizeof(float))};
  const auto greedy = copy_device(session.output(2), "greedy", sizeof(token));
  std::memcpy(&result.greedy, greedy.data(), sizeof(result.greedy));
  return result;
}

BatchResult run_prefill_batch(model::ModelSession& session,
                              std::span<const std::int64_t> tokens) {
  require(tokens.size() == 2 || tokens.size() == 16,
          "DeepSeek batched Prefill requires C2 or C16");
  require(session.input_count() == 1 && session.output_count() == 3,
          "DeepSeek full Target token ports differ");
  const bool c2 = tokens.size() == 2;
  const char* const capacity = c2 ? "C2" : "C16";
  const auto input = session.input(0);
  require(input.rank == 1 &&
              input.shape[0] >= static_cast<std::int64_t>(tokens.size()) &&
              input.bytes >= tokens.size_bytes() &&
              session.output(0).bytes >=
                  tokens.size() * 5120 * sizeof(std::uint16_t) &&
              session.output(1).bytes >=
                  tokens.size() * 129280 * sizeof(float) &&
              session.output(2).bytes >= tokens.size_bytes() &&
              cuMemcpyHtoD(reinterpret_cast<CUdeviceptr>(input.device),
                           tokens.data(), tokens.size_bytes()) == CUDA_SUCCESS,
          std::string("DeepSeek ") + capacity + " ports/upload differ");
  session.run(tokens.size());
  return {copy_device(session.output(0),
                      c2 ? "C2 final hidden" : "C16 final hidden",
                      tokens.size() * 5120 * sizeof(std::uint16_t)),
          copy_device(session.output(1), c2 ? "C2 logits" : "C16 logits",
                      tokens.size() * 129280 * sizeof(float)),
          copy_device(session.output(2), c2 ? "C2 greedy" : "C16 greedy",
                      tokens.size_bytes())};
}

bool write_i64(void*, void* target, std::int64_t value) noexcept {
  return cuMemcpyHtoD(reinterpret_cast<CUdeviceptr>(target), &value,
                      sizeof(value)) == CUDA_SUCCESS;
}

bool read_i64(void*, const void* source, std::int64_t* value) noexcept {
  return cuMemcpyDtoH(value, reinterpret_cast<CUdeviceptr>(source),
                      sizeof(*value)) == CUDA_SUCCESS;
}

bool synchronize_inputs(void*) noexcept {
  return cuCtxSynchronize() == CUDA_SUCCESS;
}

std::size_t positive_size(std::string_view text) {
  std::uint64_t value{};
  const auto [end, status] =
      std::from_chars(text.data(), text.data() + text.size(), value);
  require(!text.empty() && status == std::errc{} &&
              end == text.data() + text.size() && value != 0 &&
              value <= std::numeric_limits<std::size_t>::max(),
          "generation budget must be a positive size_t");
  return static_cast<std::size_t>(value);
}

std::vector<mirage::ExpertKey> ready_experts(mirage::PackageRuntime& runtime) {
  const auto state = mirage::detail::RuntimeTestAccess::state(runtime);
  std::vector<mirage::ExpertKey> result;
  result.reserve(state->catalog.experts.size());
  for (const auto& expert : state->catalog.experts) {
    if (state->store->page(expert.page_index).state == mirage::PageState::ready) {
      result.push_back(expert.key);
    }
  }
  std::ranges::sort(result);
  return result;
}

void write_file(const std::filesystem::path& path,
                std::span<const std::byte> payload) {
  std::ofstream stream(path, std::ios::binary | std::ios::out | std::ios::trunc);
  require(stream && stream.write(reinterpret_cast<const char*>(payload.data()),
                                 static_cast<std::streamsize>(payload.size())) &&
              stream.flush(),
          "cannot write DeepSeek smoke artifact: " + path.string());
}

void write_routes(const std::filesystem::path& path,
                  std::span<const mirage::ExpertKey> routes) {
  std::ofstream stream(path, std::ios::out | std::ios::trunc);
  for (const auto& route : routes) {
    stream << route.layer_id << '\t' << route.expert_id << '\n';
  }
  require(stream && stream.flush(),
          "cannot write DeepSeek Expert route trace: " + path.string());
}

// Bounded diagnostic for the serving schedule: C16 at zero, then scalar decode.
// Capacity-sized pinned buffers also cover scalar writes; only active rows are
// saved and storage is cleared before each step so padding cannot be stale.
struct ContinuationTrace final {
  struct Field {
    std::string name;
    std::unique_ptr<LayerTrace> storage;
    std::size_t row_bytes;
    bool fixed;
    bool boundary;
  };
  std::vector<Field> fields;

  explicit ContinuationTrace(native::ActivationInput& input) {
    const auto add = [&](const char* name, void*& target, std::size_t row_bytes,
                         bool fixed = false, bool boundary = false) {
      auto storage = std::make_unique<LayerTrace>(row_bytes * (fixed ? 1 : 16));
      target = storage->at(0);
      fields.push_back({name, std::move(storage), row_bytes, fixed, boundary});
    };
    add("layer_input_bf16.bin", input.layer_input_trace,
        layer_count * layer_hidden_bytes);
    add("layer_hidden_bf16.bin", input.layer_hidden_trace,
        layer_count * layer_hidden_bytes);
    add("layer_route_ids_i32.bin", input.layer_route_ids_trace,
        layer_count * layer_route_ids_bytes);
    add("layer_attention_kv_bf16.bin", input.layer_attention_kv_trace,
        layer_count * input.layer_attention_kv_trace_rows * 512 *
            sizeof(std::uint16_t), true);
    add("engram_hashes_i64.bin", input.engram_hash_trace,
        2 * 24 * sizeof(std::int64_t));
    add("engram_gate_layer1_fp32.bin", input.engram_gate_trace[0], engram_gate_bytes);
    add("engram_gate_layer14_fp32.bin", input.engram_gate_trace[1], engram_gate_bytes);
    add("engram_kv_layer1_bf16.bin", input.engram_kv_trace[0], engram_kv_bytes);
    add("engram_kv_layer14_bf16.bin", input.engram_kv_trace[1], engram_kv_bytes);
    if (std::getenv("MIRAGE_DEEPSEEK_TRACE") != nullptr) {
      // Reuse private Plugin diagnostics; do not change the 12-file state gate.
      const auto boundary = [&](const char* name, void*& target, std::size_t bytes) {
        add(name, target, layer_count * bytes, false, true);
      };
      boundary("layer_attention_output_bf16.bin", input.layer_attention_output_trace,
               layer_attention_output_bytes);
      boundary("layer_attention_bf16.bin", input.layer_attention_trace, layer_hidden_bytes);
      boundary("layer_attention_norm_bf16.bin", input.layer_attention_norm_trace,
               layer_ffn_input_bytes);
      boundary("layer_attention_pre_fp32.bin", input.layer_attention_pre_trace,
               layer_pre_mix_bytes);
      boundary("layer_ffn_input_bf16.bin", input.layer_ffn_input_trace, layer_ffn_input_bytes);
      boundary("layer_ffn_pre_norm_bf16.bin", input.layer_ffn_pre_norm_trace,
               layer_ffn_input_bytes);
      boundary("layer_ffn_post_fp32.bin", input.layer_ffn_post_trace, layer_ffn_post_bytes);
      boundary("layer_ffn_comb_fp32.bin", input.layer_ffn_comb_trace, layer_ffn_comb_bytes);
      boundary("layer_routed_fp32.bin", input.layer_routed_trace, layer_routed_bytes);
      boundary("layer_shared_bf16.bin", input.layer_shared_trace, layer_shared_bytes);
      boundary("layer_pre_mix_fp32.bin", input.layer_pre_mix_trace, layer_pre_mix_bytes);
      boundary("layer_attention_topk_i32.bin", input.layer_attention_topk_trace,
               layer_attention_topk_bytes);
      boundary("layer_attention_q_rank0_bf16.bin", input.layer_attention_q_trace[0],
               layer_attention_q_bytes);
      boundary("layer_attention_q_rank1_bf16.bin", input.layer_attention_q_trace[1],
               layer_attention_q_bytes);
      boundary("layer_attention_sparse_rank0_bf16.bin", input.layer_attention_sparse_trace[0],
               layer_attention_q_bytes);
      boundary("layer_attention_sparse_rank1_bf16.bin", input.layer_attention_sparse_trace[1],
               layer_attention_q_bytes);
      boundary("layer_attention_o_lora_rank0_bf16.bin", input.layer_attention_o_lora_trace[0],
               layer_attention_o_lora_bytes);
      boundary("layer_attention_o_lora_rank1_bf16.bin", input.layer_attention_o_lora_trace[1],
               layer_attention_o_lora_bytes);
    }
    input.layer_trace_count = layer_count;
  }

  void clear() {
    for (const auto& field : fields)
      std::memset(field.storage->at(0), 0,
                  field.row_bytes * (field.fixed ? 1 : 16));
  }

  void save(const std::filesystem::path& output, std::size_t tokens) const {
    require(tokens == 1 || tokens == 16, "continuation trace row count differs");
    require(std::filesystem::create_directory(output),
            "continuation trace output must be new");
    const auto boundaries = output.parent_path() /
        (output.filename().string() + "-boundaries");
    if (std::ranges::any_of(fields, [](const Field& field) { return field.boundary; }))
      require(std::filesystem::create_directory(boundaries),
              "continuation boundary output must be new");
    for (const auto& field : fields)
      write_file((field.boundary ? boundaries : output) / field.name,
                 {static_cast<const std::byte*>(field.storage->at(0)),
                  field.row_bytes * (field.fixed ? 1 : tokens)});
  }
};

void require_platform_retired(const gpu::CudaExecutionPlatform& platform) {
  const auto retired = platform.snapshot();
  require(retired.active_device_allocations == 0 &&
              retired.active_host_allocations == 0 &&
              retired.active_streams == 0 && retired.active_events == 0 &&
              retired.active_graphs == 0,
          "DeepSeek CUDA platform resources did not retire");
}

// Routing trace for the Expert-store profile (--route-trace WINDOWS OUTPUT_DIR).
// WINDOWS is text, one window per line: "<id> <capture 0|1> <token>...", 16..512
// tokens in whole C16 chunks. Each window runs from position 0 on a reset
// Session as state-only C16 chunks (no LM head). Routes are per-row functions
// of (context, token), so they equal what decode would route for the same
// sequence. Appends, per window: OUTPUT/routes.i32 as [tokens][40][6] Router
// IDs, and for capture windows OUTPUT/ffn_input.bf16 as [tokens][40][5120]
// Router inputs (post-norm FFN input). OUTPUT/index.jsonl is the commit
// record, one line per finished window (data end offsets, wall time, Expert
// faults/bytes per window and per chunk). A rerun skips indexed windows and
// truncates the data files to the last committed end, so slices resume.
// New windows stop once MIRAGE_V41_ROUTE_TRACE_BUDGET_S seconds have passed
// since the first traced window, or when OUTPUT/STOP exists.
constexpr std::size_t trace_chunk = 16;
constexpr std::size_t trace_top_k = 6;
constexpr std::size_t trace_hidden = 5120;
constexpr std::size_t trace_route_bytes =
    layer_count * trace_chunk * trace_top_k * sizeof(std::int32_t);
constexpr std::size_t trace_ffn_bytes =
    layer_count * trace_chunk * trace_hidden * sizeof(std::uint16_t);

struct TraceWindow final {
  std::string id;
  bool capture{};
  std::vector<std::int64_t> tokens;
};

std::vector<TraceWindow> read_trace_windows(const std::filesystem::path& path) {
  std::ifstream input(path);
  require(static_cast<bool>(input), "cannot read route-trace windows: " + path.string());
  std::vector<TraceWindow> windows;
  std::set<std::string> ids;
  std::string line;
  while (std::getline(input, line)) {
    if (line.empty() || line.front() == '#') continue;
    std::istringstream fields(line);
    TraceWindow window;
    int capture = -1;
    require(static_cast<bool>(fields >> window.id >> capture) &&
                (capture == 0 || capture == 1) && ids.insert(window.id).second,
            "route-trace window header differs or repeats: " + line.substr(0, 64));
    window.capture = capture == 1;
    std::int64_t token{};
    while (fields >> token) {
      require(token >= 0 && token < 129280, "route-trace token is outside the vocabulary");
      window.tokens.push_back(token);
    }
    require(fields.eof() && !window.tokens.empty() &&
                window.tokens.size() % trace_chunk == 0 &&
                window.tokens.size() <= native::full_target_position_limit,
            "route-trace window " + window.id + " needs 16..512 tokens in whole C16 chunks");
    windows.push_back(std::move(window));
  }
  require(!windows.empty(), "route-trace windows file is empty");
  return windows;
}

void run_route_trace(model::ModelRuntime& runtime, mirage::PackageRuntime& pool,
                     const std::filesystem::path& windows_path,
                     const std::filesystem::path& output, LayerTrace& route_ids,
                     const LayerTrace& ffn_input) {
  const auto windows = read_trace_windows(windows_path);
  std::filesystem::create_directories(output);
  const auto routes_path = output / "routes.i32";
  const auto ffn_path = output / "ffn_input.bf16";
  const auto index_path = output / "index.jsonl";
  std::set<std::string> done;
  std::uint64_t routes_end{}, ffn_end{}, index_end{};
  if (std::filesystem::exists(index_path)) {
    std::ifstream index(index_path, std::ios::binary);
    std::string line;
    std::uint64_t offset{};
    while (std::getline(index, line)) {
      const auto next = offset + line.size() + 1;
      nlohmann::json record;
      try {
        record = nlohmann::json::parse(line);
      } catch (const std::exception&) {
        require(index.peek() == std::char_traits<char>::eof(),
                "route-trace index is corrupt before its last line");
        break;  // torn final line from an interrupted slice
      }
      done.insert(record.at("window").get<std::string>());
      routes_end = record.at("routes_end").get<std::uint64_t>();
      ffn_end = record.at("ffn_end").get<std::uint64_t>();
      index_end = offset = next;
    }
  }
  const auto truncate = [](const std::filesystem::path& path, std::uint64_t end) {
    if (!std::filesystem::exists(path)) {
      require(end == 0, "route-trace data file is missing: " + path.string());
      return;
    }
    const auto size = std::filesystem::file_size(path);
    require(size >= end, "route-trace data file is shorter than its index: " + path.string());
    if (size > end) std::filesystem::resize_file(path, end);
  };
  truncate(routes_path, routes_end);
  truncate(ffn_path, ffn_end);
  truncate(index_path, index_end);
  std::ofstream routes_out(routes_path, std::ios::binary | std::ios::app);
  std::ofstream ffn_out(ffn_path, std::ios::binary | std::ios::app);
  std::ofstream index_out(index_path, std::ios::binary | std::ios::app);
  require(routes_out && ffn_out && index_out, "cannot open route-trace outputs");
  double budget_s = std::numeric_limits<double>::infinity();
  if (const char* budget = std::getenv("MIRAGE_V41_ROUTE_TRACE_BUDGET_S")) {
    budget_s = std::stod(budget);
    require(budget_s > 0, "MIRAGE_V41_ROUTE_TRACE_BUDGET_S must be positive");
  }
  auto session = runtime.open_session();
  const bool state_only = session.supports_state_only();
  const auto input = session.input(0);
  require(session.input_count() == 1 && input.rank == 1 &&
              input.shape[0] >= static_cast<std::int64_t>(trace_chunk) &&
              input.bytes >= trace_chunk * sizeof(std::int64_t),
          "route trace requires the C16 token port");
  auto* const route_host = static_cast<std::int32_t*>(route_ids.at(0));
  const auto* const ffn_host = static_cast<const std::uint16_t*>(ffn_input.at(0));
  const auto seconds_since = [](std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
  };
  const auto started = std::chrono::steady_clock::now();
  std::size_t traced{}, skipped{}, remaining{};
  for (const auto& window : windows) {
    if (done.count(window.id) != 0) {
      ++skipped;
      continue;
    }
    if (seconds_since(started) >= budget_s || std::filesystem::exists(output / "STOP")) {
      ++remaining;
      continue;
    }
    session.reset();
    const auto window_started = std::chrono::steady_clock::now();
    const auto before = pool.snapshot();
    const auto tokens = window.tokens.size();
    std::vector<std::int32_t> routes(tokens * layer_count * trace_top_k);
    std::vector<double> chunk_ms;
    std::vector<std::uint64_t> chunk_faults;
    for (std::size_t chunk = 0; chunk < tokens / trace_chunk; ++chunk) {
      std::memset(route_host, 0xff, trace_route_bytes);
      require(session.snapshot().position == chunk * trace_chunk &&
                  cuMemcpyHtoD(reinterpret_cast<CUdeviceptr>(input.device),
                                window.tokens.data() + chunk * trace_chunk,
                                trace_chunk * sizeof(std::int64_t)) == CUDA_SUCCESS,
              "route-trace token upload differs");
      const auto chunk_before = pool.snapshot();
      const auto chunk_started = std::chrono::steady_clock::now();
      if (state_only) {
        session.run_state_only(trace_chunk);
      } else {
        session.run(trace_chunk);
      }
      require(cuCtxSynchronize() == CUDA_SUCCESS &&
                  session.snapshot().position == (chunk + 1) * trace_chunk,
              "route-trace chunk did not complete");
      chunk_ms.push_back(seconds_since(chunk_started) * 1e3);
      chunk_faults.push_back(pool.snapshot().faults - chunk_before.faults);
      // Plugin layout is [layer][row][slot]; every layer must have routed.
      for (std::size_t layer = 0; layer < layer_count; ++layer) {
        for (std::size_t row = 0; row < trace_chunk; ++row) {
          const auto* ids = route_host + (layer * trace_chunk + row) * trace_top_k;
          auto* target = routes.data() +
                         ((chunk * trace_chunk + row) * layer_count + layer) * trace_top_k;
          for (std::size_t slot = 0; slot < trace_top_k; ++slot) {
            require(ids[slot] >= 0 && ids[slot] < 384,
                    "route trace missed layer " + std::to_string(layer));
            target[slot] = ids[slot];
          }
        }
      }
      if (window.capture) {
        for (std::size_t row = 0; row < trace_chunk; ++row) {
          for (std::size_t layer = 0; layer < layer_count; ++layer) {
            ffn_out.write(reinterpret_cast<const char*>(
                              ffn_host + (layer * trace_chunk + row) * trace_hidden),
                          static_cast<std::streamsize>(trace_hidden * sizeof(std::uint16_t)));
          }
        }
      }
    }
    routes_out.write(reinterpret_cast<const char*>(routes.data()),
                     static_cast<std::streamsize>(routes.size() * sizeof(std::int32_t)));
    routes_out.flush();
    ffn_out.flush();
    require(routes_out.good() && ffn_out.good(), "cannot write route-trace data");
    routes_end += routes.size() * sizeof(std::int32_t);
    if (window.capture) ffn_end += tokens * layer_count * trace_hidden * sizeof(std::uint16_t);
    const auto after = pool.snapshot();
    const nlohmann::json record{
        {"window", window.id}, {"tokens", tokens}, {"capture", window.capture},
        {"routes_end", routes_end}, {"ffn_end", ffn_end},
        {"state_only", state_only}, {"elapsed_ms", seconds_since(window_started) * 1e3},
        {"faults", after.faults - before.faults},
        {"bytes", after.filesystem_bytes - before.filesystem_bytes},
        {"ready_pages", after.ready_pages}, {"chunk_ms", chunk_ms},
        {"chunk_faults", chunk_faults}};
    index_out << record.dump() << '\n';
    index_out.flush();
    require(index_out.good(), "cannot write the route-trace index");
    ++traced;
    std::cerr << "route-trace window " << window.id << " tokens=" << tokens
              << " ms=" << record.at("elapsed_ms").get<double>()
              << " faults=" << record.at("faults").get<std::uint64_t>() << '\n';
  }
  std::cout << "DeepSeek-V4.1 route trace PASS traced=" << traced << " skipped=" << skipped
            << " remaining=" << remaining << " state_only=" << state_only
            << " seconds=" << seconds_since(started) << '\n';
}

}  // namespace

int main(int argc, char** argv) try {
  require(argc >= 3 && argc <= 518,
          "usage: mirage_deepseek_v41_full_target ACTIVATION "
          "(--prefill2 TOKEN_ID TOKEN_ID OUTPUT_DIR | "
          "--prefill16 TOKEN_ID_1 ... TOKEN_ID_16 OUTPUT_DIR | "
          "--prefill16-decode TOKEN_ID_1 ... TOKEN_ID_{18|34} OUTPUT_DIR | "
          "--chunked-prefill PREFIX_TOKENS TOKEN_ID... OUTPUT_DIR | "
          "--route-trace WINDOWS_FILE OUTPUT_DIR | "
          "[--generate MAX_NEW_TOKENS] TOKEN_ID... OUTPUT_DIR)");
  const bool route_trace_mode =
      argc == 5 && std::string_view(argv[2]) == "--route-trace";
  const char* const deployment = std::getenv("MIRAGE_DEEPSEEK_DEPLOYMENT");
  const char* const peer_key = std::getenv("MIRAGE_DEEPSEEK_PEER_KEY");
  const bool clustered = deployment != nullptr;
  require(clustered == (peer_key != nullptr) &&
              (!clustered || (*deployment != '\0' && *peer_key != '\0')),
          "dual-node execution requires both deployment and peer key paths");
  // OwnerExecutor has its own Plugin state; the central trace buffers are not
  // bound there. Reject instead of publishing empty Expert traces as evidence.
  require(!clustered || std::getenv("MIRAGE_DEEPSEEK_TRACE") == nullptr,
          "dual-node execution does not yet admit central per-layer traces");
  require(!route_trace_mode ||
              (!clustered && std::getenv("MIRAGE_DEEPSEEK_TRACE") == nullptr),
          "route traces require central execution without per-layer traces");
  const bool prefill2_mode =
      argc == 6 && std::string_view(argv[2]) == "--prefill2";
  const bool prefill16_mode =
      argc >= 3 && std::string_view(argv[2]) == "--prefill16";
  const bool legacy_continuation_mode =
      argc >= 3 && std::string_view(argv[2]) == "--prefill16-decode";
  const bool aligned_prefill_mode =
      argc >= 3 && std::string_view(argv[2]) == "--chunked-prefill";
  const bool continuation_mode = legacy_continuation_mode || aligned_prefill_mode;
  require(!legacy_continuation_mode || ((argc == 22 || argc == 38) && !clustered),
          "continuation diagnostics require 18 or 34 token IDs and central execution");
  require(!aligned_prefill_mode || (argc >= 6 && !clustered),
          "aligned Prefill diagnostics require a prefix length and central execution");
  require(!prefill16_mode || argc == 20,
          "C16 Prefill requires exactly 16 token IDs and one output directory");
  const bool batch_mode = prefill2_mode || prefill16_mode;
  const bool generation_mode =
      argc >= 3 && std::string_view(argv[2]) == "--generate";
  require(argc >= 4, "smoke mode requires tokens and output directory");
  require(!generation_mode || argc >= 6,
          "generation requires a budget, Prompt token and output directory");
  const auto max_new_tokens =
      generation_mode ? positive_size(argv[3]) : std::size_t{};
  const int token_begin =
      route_trace_mode ? argc
      : (generation_mode || aligned_prefill_mode) ? 4
      : (batch_mode || continuation_mode) ? 3 : 2;
  std::vector<std::int64_t> tokens;
  tokens.reserve(route_trace_mode ? 0U : static_cast<std::size_t>(argc - token_begin - 1));
  for (int index = token_begin; index < argc - 1; ++index) {
    const auto token = std::stoll(argv[index]);
    require(token >= 0 && token < 129280,
            "token ID is outside the admitted vocabulary");
    tokens.push_back(token);
  }
  require(!prefill2_mode || tokens.size() == 2,
          "C2 Prefill requires exactly two token IDs");
  const std::size_t prefill_tokens = aligned_prefill_mode ? positive_size(argv[3])
      : legacy_continuation_mode ? tokens.size() - 2 : 0;
  require(!aligned_prefill_mode ||
              (prefill_tokens % 16 == 0 && prefill_tokens <= tokens.size() &&
               tokens.size() <= native::full_target_position_limit + 1 &&
               tokens.size() - prefill_tokens <= 16),
          "aligned Prefill diagnostic needs complete C16 blocks and at most 513 inputs");
  const std::size_t decode_tokens = continuation_mode ? tokens.size() - prefill_tokens : 0;
  const bool sequence = tokens.size() > 1;
  const std::filesystem::path output(argv[argc - 1]);
  // A route trace resumes into its existing output directory.
  require(route_trace_mode
              ? std::filesystem::is_directory(output.parent_path()) &&
                    std::filesystem::is_regular_file(argv[3])
              : !std::filesystem::exists(output) && !std::filesystem::is_symlink(output) &&
                    std::filesystem::is_directory(output.parent_path()),
          "DeepSeek smoke output must be a new directory with an existing parent");
  const auto context = std::make_shared<Context>();
  const auto platform = std::make_shared<gpu::CudaExecutionPlatform>(
      gpu::make_cuda_runtime_api());
  auto activation_input = std::make_shared<native::ActivationInput>();
  activation_input->expected_context = context->context;
  activation_input->context_owner = context;
  std::unique_ptr<LayerTrace> layer_trace;
  std::unique_ptr<LayerTrace> c16_trace;
  std::unique_ptr<ContinuationTrace> continuation_trace;
  std::unique_ptr<LayerTrace> route_ids_trace, ffn_input_trace;
  if (route_trace_mode) {
    route_ids_trace = std::make_unique<LayerTrace>(trace_route_bytes);
    ffn_input_trace = std::make_unique<LayerTrace>(trace_ffn_bytes);
    activation_input->layer_route_ids_trace = route_ids_trace->at(0);
    activation_input->layer_ffn_input_trace = ffn_input_trace->at(0);
    activation_input->layer_trace_count = layer_count;
  } else if (continuation_mode) {
    if (aligned_prefill_mode)
      activation_input->layer_attention_kv_trace_rows = native::prefill16_max_kv_rows;
    continuation_trace = std::make_unique<ContinuationTrace>(*activation_input);
  } else if (std::getenv("MIRAGE_DEEPSEEK_TRACE") != nullptr && prefill16_mode) {
    c16_trace = std::make_unique<LayerTrace>(c16_trace_bytes);
    activation_input->layer_input_trace = c16_trace->at(0);
    activation_input->layer_hidden_trace =
        c16_trace->at(c16_hidden_trace_offset);
    activation_input->layer_attention_trace =
        c16_trace->at(c16_attention_trace_offset);
    activation_input->layer_attention_output_trace =
        c16_trace->at(c16_attention_output_trace_offset);
    activation_input->layer_attention_raw_mixes_trace =
        c16_trace->at(c16_attention_raw_mixes_trace_offset);
    activation_input->layer_attention_mixes_trace =
        c16_trace->at(c16_attention_mixes_trace_offset);
    activation_input->layer_attention_pre_trace =
        c16_trace->at(c16_attention_pre_trace_offset);
    activation_input->layer_ffn_pre_norm_trace =
        c16_trace->at(c16_ffn_pre_norm_trace_offset);
    activation_input->layer_ffn_input_trace =
        c16_trace->at(c16_ffn_input_trace_offset);
    activation_input->layer_ffn_raw_mixes_trace =
        c16_trace->at(c16_ffn_raw_mixes_trace_offset);
    activation_input->layer_ffn_mixes_trace =
        c16_trace->at(c16_ffn_mixes_trace_offset);
    activation_input->layer_ffn_post_trace =
        c16_trace->at(c16_ffn_post_trace_offset);
    activation_input->layer_ffn_comb_trace =
        c16_trace->at(c16_ffn_comb_trace_offset);
    activation_input->layer_routed_trace =
        c16_trace->at(c16_routed_trace_offset);
    activation_input->layer_shared_trace =
        c16_trace->at(c16_shared_trace_offset);
    activation_input->engram_gate_trace = {
        c16_trace->at(c16_engram_gate0_trace_offset),
        c16_trace->at(c16_engram_gate1_trace_offset)};
    activation_input->engram_kv_trace = {
        c16_trace->at(c16_engram_kv0_trace_offset),
        c16_trace->at(c16_engram_kv1_trace_offset)};
    activation_input->layer_trace_count = layer_count;
  } else if (std::getenv("MIRAGE_DEEPSEEK_TRACE") != nullptr) {
    layer_trace = std::make_unique<LayerTrace>();
    if (prefill2_mode) {
      activation_input->layer_input_trace = layer_trace->at(0);
      activation_input->layer_hidden_trace =
          layer_trace->at(c2_hidden_trace_offset);
      activation_input->layer_attention_trace =
          layer_trace->at(c2_attention_trace_offset);
      activation_input->layer_attention_output_trace =
          layer_trace->at(c2_attention_output_trace_offset);
      activation_input->layer_attention_raw_mixes_trace =
          layer_trace->at(c2_attention_raw_mixes_trace_offset);
      activation_input->layer_attention_mixes_trace =
          layer_trace->at(c2_attention_mixes_trace_offset);
      activation_input->layer_attention_pre_trace =
          layer_trace->at(c2_attention_pre_trace_offset);
      activation_input->layer_attention_norm_trace =
          layer_trace->at(c2_attention_norm_trace_offset);
      activation_input->layer_attention_q_trace[0] =
          layer_trace->at(c2_attention_q0_trace_offset);
      activation_input->layer_attention_sparse_trace[0] =
          layer_trace->at(c2_attention_sparse0_trace_offset);
      activation_input->layer_attention_kv_trace =
          layer_trace->at(c2_attention_kv_trace_offset);
      activation_input->layer_attention_topk_trace =
          layer_trace->at(c2_attention_topk_trace_offset);
      activation_input->layer_attention_o_lora_trace[0] =
          layer_trace->at(c2_attention_o_lora0_trace_offset);
      activation_input->layer_attention_partial_trace[0] =
          layer_trace->at(c2_attention_partial0_trace_offset);
      activation_input->layer_attention_compressor_pre_norm_trace =
          layer_trace->at(c2_attention_compressor_pre_norm_trace_offset);
      activation_input->layer_attention_compressor_norm_trace =
          layer_trace->at(c2_attention_compressor_norm_trace_offset);
    } else {
    activation_input->engram_gate_trace = {
        layer_trace->at(engram_gate0_trace_offset),
        layer_trace->at(engram_gate1_trace_offset)};
    activation_input->engram_kv_trace = {
        layer_trace->at(engram_kv0_trace_offset),
        layer_trace->at(engram_kv1_trace_offset)};
    activation_input->layer_input_trace = layer_trace->at(input_trace_offset);
    activation_input->layer_attention_trace = layer_trace->at(attention_trace_offset);
    activation_input->layer_attention_output_trace =
        layer_trace->at(attention_output_trace_offset);
    activation_input->layer_attention_norm_trace =
        layer_trace->at(attention_norm_trace_offset);
    activation_input->layer_attention_q_trace = {
        layer_trace->at(attention_q0_trace_offset),
        layer_trace->at(attention_q1_trace_offset)};
    activation_input->layer_attention_sparse_trace = {
        layer_trace->at(attention_sparse0_trace_offset),
        layer_trace->at(attention_sparse1_trace_offset)};
    activation_input->layer_attention_kv_trace =
        layer_trace->at(attention_kv_trace_offset);
    activation_input->layer_attention_topk_trace =
        layer_trace->at(attention_topk_trace_offset);
    activation_input->layer_attention_o_lora_trace = {
        layer_trace->at(attention_o_lora0_trace_offset),
        layer_trace->at(attention_o_lora1_trace_offset)};
    activation_input->layer_attention_partial_trace = {
        layer_trace->at(attention_partial0_trace_offset),
        layer_trace->at(attention_partial1_trace_offset)};
    activation_input->layer_attention_pre_trace =
        layer_trace->at(attention_pre_trace_offset);
    activation_input->layer_attention_raw_mixes_trace =
        layer_trace->at(attention_raw_mixes_trace_offset);
    activation_input->layer_attention_mixes_trace =
        layer_trace->at(attention_mixes_trace_offset);
    activation_input->layer_ffn_pre_norm_trace =
        layer_trace->at(ffn_pre_norm_trace_offset);
    activation_input->layer_ffn_input_trace = layer_trace->at(ffn_input_trace_offset);
    activation_input->layer_ffn_raw_mixes_trace =
        layer_trace->at(ffn_raw_mixes_trace_offset);
    activation_input->layer_ffn_mixes_trace =
        layer_trace->at(ffn_mixes_trace_offset);
    activation_input->layer_ffn_post_trace = layer_trace->at(ffn_post_trace_offset);
    activation_input->layer_ffn_comb_trace = layer_trace->at(ffn_comb_trace_offset);
    activation_input->layer_routed_trace = layer_trace->at(routed_trace_offset);
    activation_input->layer_shared_trace = layer_trace->at(shared_trace_offset);
    activation_input->layer_expert_trace = layer_trace->at(expert_trace_offset);
    activation_input->layer_expert_gate_trace =
        layer_trace->at(expert_gate_trace_offset);
    activation_input->layer_expert_up_trace =
        layer_trace->at(expert_up_trace_offset);
    activation_input->layer_expert_activation_trace =
        layer_trace->at(expert_activation_trace_offset);
    activation_input->layer_route_ids_trace =
        layer_trace->at(route_ids_trace_offset);
    activation_input->layer_route_weights_trace =
        layer_trace->at(route_weights_trace_offset);
    activation_input->layer_hidden_trace = layer_trace->at(hidden_trace_offset);
    activation_input->layer_pre_mix_trace = layer_trace->at(pre_mix_trace_offset);
    }
    activation_input->layer_trace_count = layer_count;
  }
  const auto engram_stats = std::make_shared<native::EngramIoStats>();
  mirage::PackageRuntime* pool{};
  mirage::RuntimeSnapshot cold{}, warm{};
  std::vector<TokenResult> results;
  BatchResult prefill_result;
  std::vector<mirage::ExpertKey> routes;
  gen::Progress generation;
  std::size_t executed_steps{};
  std::uint64_t cold_ns{}, warm_ns{};
  nlohmann::json cold_cluster, warm_cluster;
  const auto owner_total = [](const nlohmann::json& stats,
                              const char* metric) {
    return stats.at("owners").at(0).at(metric).get<std::uint64_t>() +
           stats.at("owners").at(1).at(metric).get<std::uint64_t>();
  };
  {
    mirage::KernelRegistry registry;
    registry.register_resident_plugin(native::resident_plugin(), activation_input);
    registry.register_routed_expert_plugin(native::routed_plugin(), activation_input);
    std::shared_ptr<dual::ClusterStore> cluster;
    const model::ExpertStoreFactory factory{
        clustered ? dual::ClusterStore::additional_allocation_reserve : 0,
        [&](std::unique_ptr<mirage::PackageRuntime> value,
            const model::PlanSpec& plan, std::size_t index)
            -> std::shared_ptr<model::ExpertStorePort> {
          require(index == 0 && pool == nullptr,
                  "DeepSeek full Target requires one admitted Expert pool");
          pool = value.get();
          std::shared_ptr<model::ExpertStorePort> store;
          if (clustered) {
            cluster = std::make_shared<dual::ClusterStore>(
                std::move(value), plan, argv[1], deployment, peer_key);
            store = cluster;
          } else {
            store = std::make_shared<model::PackageRuntimeExpertStore>(
                std::move(value), plan.max_sessions);
          }
          if (const char* timeline = std::getenv("MIRAGE_V41_EXPERT_TIMELINE"))
            store = std::make_shared<TimelineStore>(std::move(store), pool, timeline,
                                                    cluster.get());
          return store;
        }};
    const model::ModelArtifactFactory artifact_factory{
        0, [&](std::span<const model::BoundModelArtifact> artifacts) {
          bind_engram_tables(artifacts, *activation_input, engram_stats);
        }};
    // Opt-in: the Activation Manifest ceiling must also admit the transient
    // second image (the 12.8 GB official Resident plus alignment) during activation.
    constexpr std::size_t device_resident_budget = 14ULL << 30;
    const bool device_resident =
        std::getenv("MIRAGE_V41_RESIDENT_DEVICE_COPY") != nullptr;
    model::ResidentImageFactory resident_factory;
    if (device_resident) {
      resident_factory.additional_allocation_bytes = device_resident_budget;
      resident_factory.release_source_after_placement = true;
      resident_factory.activate = [context](std::span<const std::byte> bytes,
                                            std::size_t alignment) {
        CUcontext current{};
        require(cuCtxGetCurrent(&current) == CUDA_SUCCESS &&
                    current == context->context,
                "DeepSeek device Resident placement requires the owned context");
        require(alignment != 0 && (alignment & (alignment - 1)) == 0 &&
                    bytes.size() <= device_resident_budget - alignment,
                "DeepSeek device Resident image exceeds its budget");
        auto owner = std::make_shared<DeviceResidentImage>();
        owner->context = context;
        require(cuMemAlloc(&owner->base, bytes.size() + alignment - 1) == CUDA_SUCCESS,
                "DeepSeek device Resident allocation failed");
        const auto address = (owner->base + alignment - 1) &
                             ~static_cast<CUdeviceptr>(alignment - 1);
        require(cuMemcpyHtoD(address, bytes.data(), bytes.size()) == CUDA_SUCCESS,
                "DeepSeek device Resident upload failed");
        std::vector<std::byte> observed(64ULL << 20);
        for (std::size_t offset = 0; offset < bytes.size(); offset += observed.size()) {
          const auto count = std::min(observed.size(), bytes.size() - offset);
          require(cuMemcpyDtoH(observed.data(), address + offset, count) == CUDA_SUCCESS &&
                      std::memcmp(observed.data(), bytes.data() + offset, count) == 0,
                  "DeepSeek device Resident copy differs");
        }
        std::cerr << "DeepSeek Resident image placed in device memory: "
                  << bytes.size() << " bytes, read back byte-identical\n";
        return model::ResidentImage{reinterpret_cast<const void*>(address),
                                    bytes.size(), owner};
      };
    }
    auto runtime = model::activate_model_package(
        argv[1], registry, platform, &factory,
        device_resident ? &resident_factory : nullptr, &artifact_factory);
    require(pool != nullptr, "DeepSeek Expert pool was not activated");
    const auto before = pool->snapshot();
    require(before.expert_pages == 15'360 && before.ready_pages == 0 &&
                before.loading_pages == 0 && before.arena_slots >= 240,
            "DeepSeek cold Expert pool differs");
    if (route_trace_mode) {
      run_route_trace(*runtime, *pool, argv[3], output, *route_ids_trace, *ffn_input_trace);
      require(runtime->snapshot().active_sessions == 0 &&
                  runtime->snapshot().failed_steps == 0,
              "DeepSeek route-trace sessions did not retire successfully");
      runtime.reset();
      require_platform_retired(*platform);
      return 0;
    }
    if (continuation_mode) {
      require(std::filesystem::create_directory(output),
              "cannot create continuation diagnostic directory");
      nlohmann::json steps = nlohmann::json::array();
      mirage::RuntimeSnapshot first_pass{};
      {
        auto session = runtime->open_session();
        for (int pass = 0; pass < 2; ++pass) {
          if (pass != 0) session.reset();
          require(session.snapshot().position == 0,
                  "continuation reset did not clear the cursor");
          const auto pass_output = output / (pass == 0 ? "cold" : "reset");
          require(std::filesystem::create_directory(pass_output),
                  "continuation pass directory must be new");
          for (std::size_t position = 0; position < tokens.size();) {
            require(session.snapshot().position == position,
                    "continuation input cursor differs");
            continuation_trace->clear();
            const auto started = std::chrono::steady_clock::now();
            BatchResult result;
            const std::size_t count = position < prefill_tokens ? 16 : 1;
            if (count == 16) {
              result = run_prefill_batch(session, std::span(tokens).subspan(position, 16));
            } else {
              const auto scalar_result = run(session, tokens[position]);
              result = {scalar_result.hidden, scalar_result.logits,
                        std::vector<std::byte>(sizeof(std::int64_t))};
              std::memcpy(result.greedy.data(), &scalar_result.greedy,
                          sizeof(scalar_result.greedy));
            }
            require(session.snapshot().position == position + count,
                    "continuation output cursor differs");
            const auto elapsed = std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - started).count();
            const auto step_output = pass_output /
                ("position-" + std::to_string(position + count - 1));
            continuation_trace->save(step_output, count);
            write_file(step_output / "final_hidden_bf16.bin", result.hidden);
            write_file(step_output / "logits_all_fp32.bin", result.logits);
            write_file(step_output / "greedy_all_i64.bin", result.greedy);
            const auto state = pool->snapshot();
            steps.push_back({{"pass", pass}, {"position", position},
                             {"tokens", count}, {"elapsed_ns", elapsed},
                             {"faults", state.faults},
                             {"filesystem_bytes", state.filesystem_bytes}});
            position += count;
          }
          if (pass == 0) first_pass = pool->snapshot();
        }
      }
      const auto final_pool = pool->snapshot();
      const auto final_runtime = runtime->snapshot();
      require((aligned_prefill_mode ||
               (final_pool.faults == first_pass.faults &&
                  final_pool.filesystem_bytes == first_pass.filesystem_bytes &&
                  final_pool.filesystem_reads == first_pass.filesystem_reads)) &&
                  final_runtime.active_sessions == 0 &&
                  final_runtime.successful_steps == 2 * (prefill_tokens / 16 + decode_tokens) &&
                  final_runtime.failed_steps == 0,
              "continuation reset/residency/lifecycle differs");
      runtime.reset();
      require_platform_retired(*platform);
      nlohmann::json record{{"tokens", tokens}, {"steps", steps},
          {"numeric_qualified", false},
          {"reset_expert_io_bytes", final_pool.filesystem_bytes - first_pass.filesystem_bytes}};
      if (aligned_prefill_mode) {
        record["prefill_tokens"] = prefill_tokens;
        record["decode_tokens"] = decode_tokens;
        record["kv_trace_rows"] = activation_input->layer_attention_kv_trace_rows;
        record["reset_requires_zero_expert_io"] = false;
      }
      const auto payload = record.dump(2) + "\n";
      write_file(output / "execution.json",
                 std::as_bytes(std::span(payload.data(), payload.size())));
      std::cout << prefill_tokens / 16
                << " C16 chunks plus " << decode_tokens
                << " scalar steps captured twice; numerical comparison pending\n";
      return 0;
    }
    {
      auto session = runtime->open_session();
      if (batch_mode) {
        const auto started = std::chrono::steady_clock::now();
        prefill_result = run_prefill_batch(session, tokens);
        cold_ns = static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - started).count());
        cold = pool->snapshot();
        if (cluster) cold_cluster = nlohmann::json::parse(cluster->statistics());
        session.reset();
        const auto warm_started = std::chrono::steady_clock::now();
        const auto repeated = run_prefill_batch(session, tokens);
        warm_ns = static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - warm_started).count());
        warm = pool->snapshot();
        require(repeated.hidden == prefill_result.hidden &&
                    repeated.logits == prefill_result.logits &&
                    repeated.greedy == prefill_result.greedy &&
                    warm.faults == cold.faults &&
                    warm.filesystem_reads == cold.filesystem_reads &&
                    warm.filesystem_bytes == cold.filesystem_bytes,
                std::string("DeepSeek ") +
                    (prefill2_mode ? "C2" : "C16") +
                    " reset/warm-hit execution differs");
        executed_steps = 2;
      } else if (generation_mode) {
        gen::generate(session, {tokens, {}, max_new_tokens},
                      {nullptr, &write_i64, &read_i64, &synchronize_inputs,
                       nullptr},
                      generation);
        require(generation.complete && !generation.generated_ids.empty() &&
                    !generation.steps.empty(),
                "DeepSeek generation did not complete");
        cold_ns = generation.steps.front().elapsed_ns;
        warm_ns = generation.steps.back().elapsed_ns;
        // Every step's wall time (p = prompt, d = decode), for per-token budgets.
        std::cout << "generation_step_ms=";
        for (std::size_t index = 0; index < generation.steps.size(); ++index) {
          const auto& step = generation.steps[index];
          std::cout << (index ? "," : "")
                    << (step.phase == gen::Phase::prefill ? 'p' : 'd')
                    << step.elapsed_ns / 1'000'000.0;
        }
        std::cout << '\n';
        executed_steps = generation.steps.size();
        results.push_back({copy_device(session.output(0), "final hidden", 5120 * sizeof(std::uint16_t)),
                           copy_device(session.output(1), "logits", 129280 * sizeof(float)),
                           generation.generated_ids.back()});
      } else {
        const auto run_tokens = sequence
                                    ? tokens
                                    : std::vector<std::int64_t>{tokens[0], tokens[0]};
        results.reserve(run_tokens.size());
        for (std::size_t index = 0; index < run_tokens.size(); ++index) {
          const auto started = std::chrono::steady_clock::now();
          results.push_back(run(session, run_tokens[index]));
          const auto elapsed = static_cast<std::uint64_t>(
              std::chrono::duration_cast<std::chrono::nanoseconds>(
                  std::chrono::steady_clock::now() - started).count());
          if (index == 0) {
            cold_ns = elapsed;
            cold = pool->snapshot();
            if (cluster) cold_cluster = nlohmann::json::parse(cluster->statistics());
            if (!sequence) session.reset();
          }
          warm_ns = elapsed;
        }
        executed_steps = results.size();
      }
      warm = pool->snapshot();
      routes = ready_experts(*pool);
    }
    if (cluster) {
      warm_cluster = nlohmann::json::parse(cluster->statistics());
      std::size_t token_rows = batch_mode ? 2 * tokens.size() : executed_steps;
      if (generation_mode) {
        token_rows = 0;
        for (const auto& step : generation.steps) token_rows += step.tokens;
      }
      require(warm_cluster.at("completed_steps") == executed_steps &&
                  warm_cluster.at("completed_layers") == layer_count * executed_steps &&
                  warm_cluster.at("owners").at(0).at("requests") == layer_count * executed_steps &&
                  warm_cluster.at("owners").at(1).at("requests") == layer_count * executed_steps &&
                  owner_total(warm_cluster, "routes") == layer_count * 6 * token_rows &&
                  warm_cluster.at("owners").at(0).at("unique_faults") == warm.faults &&
                  std::ranges::all_of(routes, [](const auto& route) {
                    return route.expert_id < 192;
                  }),
              "DeepSeek dual-node owner accounting differs");
      if (batch_mode || (!generation_mode && !sequence)) {
        for (std::size_t rank = 0; rank < 2; ++rank) {
          for (const auto* metric : {"unique_faults", "fault_bytes"}) {
            require(warm_cluster.at("owners").at(rank).at(metric) ==
                        cold_cluster.at("owners").at(rank).at(metric),
                    "DeepSeek dual-node warm replay performed new Expert I/O");
          }
        }
      }
    }
    const auto cold_faults = clustered && !generation_mode
                                 ? owner_total(cold_cluster, "unique_faults")
                                 : cold.faults;
    const auto warm_faults = clustered
                                 ? owner_total(warm_cluster, "unique_faults")
                                 : warm.faults;
    if (batch_mode) {
      require(cold_faults >= 240 && cold.ready_pages == cold.faults &&
                  routes.size() == warm.ready_pages,
              std::string("DeepSeek ") +
                  (prefill2_mode ? "C2" : "C16") +
                  " Expert residency differs");
    } else if (generation_mode) {
      require(warm_faults >= 240 && routes.size() == warm.ready_pages,
              "DeepSeek generation Expert residency differs");
    } else {
      require(cold_faults == 240 && cold.ready_pages == cold.faults &&
                  routes.size() == warm.ready_pages &&
                  (sequence ||
                   (results[0].greedy == results[1].greedy &&
                    results[0].hidden == results[1].hidden &&
                    results[0].logits == results[1].logits &&
                    warm.faults == cold.faults &&
                    warm.filesystem_reads == cold.filesystem_reads &&
                    warm.filesystem_bytes == cold.filesystem_bytes)),
              sequence ? "DeepSeek sequential execution differs"
                       : "DeepSeek cold-fault/warm-hit execution differs");
    }
    const auto state = runtime->snapshot();
    require(state.active_sessions == 0 &&
                state.successful_steps == executed_steps &&
                state.failed_steps == 0,
            "DeepSeek ModelRuntime lifecycle differs");
    if (cluster) {
      cluster->finish();
      warm_cluster = nlohmann::json::parse(cluster->statistics());
    }
  }
  if (batch_mode) {
    require(engram_stats->read_calls.load() ==
                    tokens.size() * table_rows.size() * 24 * 2 &&
                engram_stats->read_bytes.load() ==
                    tokens.size() * table_rows.size() * 24 * (256 + 8) &&
                engram_stats->demand_hits.load() == 2,
            std::string("DeepSeek ") +
                (prefill2_mode ? "C2" : "C16") +
                " Engram row-cache evidence differs");
  } else {
    const auto engram_misses = engram_stats->read_calls.load() / 48;
    require(engram_stats->read_calls.load() % 48 == 0 &&
                engram_stats->read_bytes.load() ==
                    engram_misses * 24 * (256 + 8) &&
                engram_misses + engram_stats->demand_hits.load() ==
                    2 * executed_steps,
            "DeepSeek full Target Engram row-cache evidence differs");
  }
  require_platform_retired(*platform);
  require(std::filesystem::create_directory(output),
          "cannot create DeepSeek smoke output directory");
  if (layer_trace && !prefill2_mode) {
    write_file(output / "engram_gate_layer1_fp32.bin",
               {static_cast<const std::byte*>(
                    layer_trace->at(engram_gate0_trace_offset)),
                engram_gate_bytes});
    write_file(output / "engram_gate_layer14_fp32.bin",
               {static_cast<const std::byte*>(
                    layer_trace->at(engram_gate1_trace_offset)),
                engram_gate_bytes});
    write_file(output / "engram_kv_layer1_bf16.bin",
               {static_cast<const std::byte*>(
                    layer_trace->at(engram_kv0_trace_offset)),
                engram_kv_bytes});
    write_file(output / "engram_kv_layer14_bf16.bin",
               {static_cast<const std::byte*>(
                    layer_trace->at(engram_kv1_trace_offset)),
                engram_kv_bytes});
  }
  std::vector<std::byte> hidden;
  if (batch_mode) {
    hidden = prefill_result.hidden;
  } else if (generation_mode) {
    hidden = results.back().hidden;
    write_file(output / "generated_ids_i64.bin",
               std::as_bytes(std::span<const std::int64_t>(
                   generation.generated_ids)));
  } else {
    for (std::size_t index = 0; index < tokens.size(); ++index) {
      hidden.insert(hidden.end(), results[index].hidden.begin(),
                    results[index].hidden.end());
    }
  }
  write_file(output / "final_hidden_bf16.bin", hidden);
  if (batch_mode) {
    constexpr std::size_t logits_row_bytes = 129280 * sizeof(float);
    const auto last = tokens.size() - 1;
    write_file(output / "logits_fp32.bin",
               {prefill_result.logits.data() + last * logits_row_bytes,
                logits_row_bytes});
    write_file(output / "greedy_all_i64.bin", prefill_result.greedy);
    write_file(output / "greedy_i64.bin",
               {prefill_result.greedy.data() + last * sizeof(std::int64_t),
                sizeof(std::int64_t)});
  } else {
    write_file(output / "logits_fp32.bin", results.back().logits);
  }
  write_routes(output / (clustered ? "head_ready_experts.tsv" : "routes.tsv"), routes);
  if (clustered) {
    const auto payload = nlohmann::json{{"cold", cold_cluster},
                                       {"final", warm_cluster}}.dump(2) + "\n";
    write_file(output / "cluster_statistics.json",
               std::as_bytes(std::span(payload.data(), payload.size())));
  }
  if (c16_trace) {
    write_file(output / "layer_input_bf16.bin",
               {static_cast<const std::byte*>(c16_trace->at(0)),
                c16_hidden_trace_offset});
    write_file(output / "layer_hidden_bf16.bin",
               {static_cast<const std::byte*>(
                    c16_trace->at(c16_hidden_trace_offset)),
                layer_count * c16_layer_trace_bytes});
    write_file(output / "layer_attention_bf16.bin",
               {static_cast<const std::byte*>(
                    c16_trace->at(c16_attention_trace_offset)),
                layer_count * c16_layer_trace_bytes});
    write_file(output / "layer_attention_output_bf16.bin",
               {static_cast<const std::byte*>(
                    c16_trace->at(c16_attention_output_trace_offset)),
                layer_count * c16_attention_output_layer_bytes});
    write_file(output / "layer_attention_raw_mixes_fp32.bin",
               {static_cast<const std::byte*>(
                    c16_trace->at(c16_attention_raw_mixes_trace_offset)),
                layer_count * c16_attention_raw_mixes_layer_bytes});
    write_file(output / "layer_attention_mixes_fp32.bin",
               {static_cast<const std::byte*>(
                    c16_trace->at(c16_attention_mixes_trace_offset)),
                layer_count * c16_attention_raw_mixes_layer_bytes});
    write_file(output / "layer_attention_pre_fp32.bin",
               {static_cast<const std::byte*>(
                    c16_trace->at(c16_attention_pre_trace_offset)),
                layer_count * c16_attention_pre_layer_bytes});
    write_file(output / "layer_ffn_pre_norm_bf16.bin",
               {static_cast<const std::byte*>(
                    c16_trace->at(c16_ffn_pre_norm_trace_offset)),
                layer_count * c16_attention_output_layer_bytes});
    write_file(output / "layer_ffn_input_bf16.bin",
               {static_cast<const std::byte*>(
                    c16_trace->at(c16_ffn_input_trace_offset)),
                layer_count * c16_attention_output_layer_bytes});
    write_file(output / "layer_ffn_raw_mixes_fp32.bin",
               {static_cast<const std::byte*>(
                    c16_trace->at(c16_ffn_raw_mixes_trace_offset)),
                layer_count * c16_attention_raw_mixes_layer_bytes});
    write_file(output / "layer_ffn_mixes_fp32.bin",
               {static_cast<const std::byte*>(
                    c16_trace->at(c16_ffn_mixes_trace_offset)),
                layer_count * c16_attention_raw_mixes_layer_bytes});
    write_file(output / "layer_ffn_post_fp32.bin",
               {static_cast<const std::byte*>(
                    c16_trace->at(c16_ffn_post_trace_offset)),
                layer_count * c16_ffn_post_layer_bytes});
    write_file(output / "layer_ffn_comb_fp32.bin",
               {static_cast<const std::byte*>(
                    c16_trace->at(c16_ffn_comb_trace_offset)),
                layer_count * c16_ffn_comb_layer_bytes});
    write_file(output / "layer_routed_fp32.bin",
               {static_cast<const std::byte*>(
                    c16_trace->at(c16_routed_trace_offset)),
                layer_count * c16_routed_layer_bytes});
    write_file(output / "layer_shared_bf16.bin",
               {static_cast<const std::byte*>(
                    c16_trace->at(c16_shared_trace_offset)),
                layer_count * c16_shared_layer_bytes});
    write_file(output / "engram_gate_layer1_fp32.bin",
               {static_cast<const std::byte*>(
                    c16_trace->at(c16_engram_gate0_trace_offset)),
                c16_engram_gate_trace_bytes});
    write_file(output / "engram_gate_layer14_fp32.bin",
               {static_cast<const std::byte*>(
                    c16_trace->at(c16_engram_gate1_trace_offset)),
                c16_engram_gate_trace_bytes});
    write_file(output / "engram_kv_layer1_bf16.bin",
               {static_cast<const std::byte*>(
                    c16_trace->at(c16_engram_kv0_trace_offset)),
                c16_engram_kv_trace_bytes});
    write_file(output / "engram_kv_layer14_bf16.bin",
               {static_cast<const std::byte*>(
                    c16_trace->at(c16_engram_kv1_trace_offset)),
                c16_engram_kv_trace_bytes});
  }
  if (layer_trace && prefill2_mode) {
    write_file(output / "layer_input_bf16.bin",
               {static_cast<const std::byte*>(layer_trace->at(0)),
                2 * layer_count * layer_hidden_bytes});
    write_file(output / "layer_hidden_bf16.bin",
               {static_cast<const std::byte*>(
                    layer_trace->at(c2_hidden_trace_offset)),
                2 * layer_count * layer_hidden_bytes});
    write_file(output / "layer_attention_bf16.bin",
               {static_cast<const std::byte*>(
                    layer_trace->at(c2_attention_trace_offset)),
                2 * layer_count * layer_hidden_bytes});
    write_file(output / "layer_attention_output_bf16.bin",
               {static_cast<const std::byte*>(
                    layer_trace->at(c2_attention_output_trace_offset)),
                2 * layer_count * layer_attention_output_bytes});
    write_file(output / "layer_attention_raw_mixes_fp32.bin",
               {static_cast<const std::byte*>(
                    layer_trace->at(c2_attention_raw_mixes_trace_offset)),
                2 * layer_count * layer_ffn_raw_mixes_bytes});
    write_file(output / "layer_attention_mixes_fp32.bin",
               {static_cast<const std::byte*>(
                    layer_trace->at(c2_attention_mixes_trace_offset)),
                2 * layer_count * layer_ffn_mixes_bytes});
    write_file(output / "layer_attention_pre_fp32.bin",
               {static_cast<const std::byte*>(
                    layer_trace->at(c2_attention_pre_trace_offset)),
                2 * layer_count * layer_pre_mix_bytes});
    write_file(output / "layer_attention_norm_bf16.bin",
               {static_cast<const std::byte*>(
                    layer_trace->at(c2_attention_norm_trace_offset)),
                2 * layer_count * layer_ffn_input_bytes});
    write_file(output / "layer_attention_q_rank0_bf16.bin",
               {static_cast<const std::byte*>(
                    layer_trace->at(c2_attention_q0_trace_offset)),
                2 * layer_count * layer_attention_q_bytes});
    write_file(output / "layer_attention_sparse_rank0_bf16.bin",
               {static_cast<const std::byte*>(
                    layer_trace->at(c2_attention_sparse0_trace_offset)),
                2 * layer_count * layer_attention_q_bytes});
    write_file(output / "layer_attention_kv_bf16.bin",
               {static_cast<const std::byte*>(
                    layer_trace->at(c2_attention_kv_trace_offset)),
                layer_count * layer_attention_kv_bytes});
    write_file(output / "layer_attention_topk_i32.bin",
               {static_cast<const std::byte*>(
                    layer_trace->at(c2_attention_topk_trace_offset)),
                2 * layer_count * layer_attention_topk_bytes});
    write_file(output / "layer_attention_o_lora_rank0_bf16.bin",
               {static_cast<const std::byte*>(
                    layer_trace->at(c2_attention_o_lora0_trace_offset)),
                2 * layer_count * layer_attention_o_lora_bytes});
    write_file(output / "layer_attention_partial_rank0_bf16.bin",
               {static_cast<const std::byte*>(
                    layer_trace->at(c2_attention_partial0_trace_offset)),
                2 * layer_count * layer_ffn_input_bytes});
    write_file(output / "layer_attention_compressor_pre_norm_bf16.bin",
               {static_cast<const std::byte*>(layer_trace->at(
                    c2_attention_compressor_pre_norm_trace_offset)),
                2 * layer_count * 512 * sizeof(std::uint16_t)});
    write_file(output / "layer_attention_compressor_norm_bf16.bin",
               {static_cast<const std::byte*>(layer_trace->at(
                    c2_attention_compressor_norm_trace_offset)),
                2 * layer_count * 512 * sizeof(std::uint16_t)});
  } else if (layer_trace) {
    write_file(output / "layer_hidden_bf16.bin",
               {static_cast<const std::byte*>(
                    layer_trace->at(hidden_trace_offset)),
                layer_count * layer_hidden_bytes});
    write_file(output / "layer_pre_mix_fp32.bin",
               {static_cast<const std::byte*>(
                    layer_trace->at(pre_mix_trace_offset)),
                layer_count * layer_pre_mix_bytes});
    write_file(output / "layer_input_bf16.bin",
               {static_cast<const std::byte*>(
                    layer_trace->at(input_trace_offset)),
                layer_count * layer_hidden_bytes});
    write_file(output / "layer_attention_bf16.bin",
               {static_cast<const std::byte*>(
                    layer_trace->at(attention_trace_offset)),
                layer_count * layer_hidden_bytes});
    write_file(output / "layer_attention_pre_fp32.bin",
               {static_cast<const std::byte*>(
                    layer_trace->at(attention_pre_trace_offset)),
                layer_count * layer_pre_mix_bytes});
    write_file(output / "layer_attention_raw_mixes_fp32.bin",
               {static_cast<const std::byte*>(
                    layer_trace->at(attention_raw_mixes_trace_offset)),
                layer_count * layer_ffn_raw_mixes_bytes});
    write_file(output / "layer_attention_mixes_fp32.bin",
               {static_cast<const std::byte*>(
                    layer_trace->at(attention_mixes_trace_offset)),
                layer_count * layer_ffn_mixes_bytes});
    write_file(output / "layer_attention_output_bf16.bin",
               {static_cast<const std::byte*>(
                    layer_trace->at(attention_output_trace_offset)),
                layer_count * layer_attention_output_bytes});
    write_file(output / "layer_attention_norm_bf16.bin",
               {static_cast<const std::byte*>(
                    layer_trace->at(attention_norm_trace_offset)),
                layer_count * layer_ffn_input_bytes});
    write_file(output / "layer_attention_q_rank0_bf16.bin",
               {static_cast<const std::byte*>(
                    layer_trace->at(attention_q0_trace_offset)),
                layer_count * layer_attention_q_bytes});
    write_file(output / "layer_attention_q_rank1_bf16.bin",
               {static_cast<const std::byte*>(
                    layer_trace->at(attention_q1_trace_offset)),
                layer_count * layer_attention_q_bytes});
    write_file(output / "layer_attention_sparse_rank0_bf16.bin",
               {static_cast<const std::byte*>(
                    layer_trace->at(attention_sparse0_trace_offset)),
                layer_count * layer_attention_q_bytes});
    write_file(output / "layer_attention_sparse_rank1_bf16.bin",
               {static_cast<const std::byte*>(
                    layer_trace->at(attention_sparse1_trace_offset)),
                layer_count * layer_attention_q_bytes});
    write_file(output / "layer_attention_kv_bf16.bin",
               {static_cast<const std::byte*>(
                    layer_trace->at(attention_kv_trace_offset)),
                layer_count * layer_attention_kv_bytes});
    write_file(output / "layer_attention_topk_i32.bin",
               {static_cast<const std::byte*>(
                    layer_trace->at(attention_topk_trace_offset)),
                layer_count * layer_attention_topk_bytes});
    write_file(output / "layer_attention_o_lora_rank0_bf16.bin",
               {static_cast<const std::byte*>(
                    layer_trace->at(attention_o_lora0_trace_offset)),
                layer_count * layer_attention_o_lora_bytes});
    write_file(output / "layer_attention_o_lora_rank1_bf16.bin",
               {static_cast<const std::byte*>(
                    layer_trace->at(attention_o_lora1_trace_offset)),
                layer_count * layer_attention_o_lora_bytes});
    write_file(output / "layer_attention_partial_rank0_bf16.bin",
               {static_cast<const std::byte*>(
                    layer_trace->at(attention_partial0_trace_offset)),
                layer_count * layer_ffn_input_bytes});
    write_file(output / "layer_attention_partial_rank1_bf16.bin",
               {static_cast<const std::byte*>(
                    layer_trace->at(attention_partial1_trace_offset)),
                layer_count * layer_ffn_input_bytes});
    write_file(output / "layer_ffn_input_bf16.bin",
               {static_cast<const std::byte*>(
                    layer_trace->at(ffn_input_trace_offset)),
                layer_count * layer_ffn_input_bytes});
    write_file(output / "layer_ffn_pre_norm_bf16.bin",
               {static_cast<const std::byte*>(
                    layer_trace->at(ffn_pre_norm_trace_offset)),
                layer_count * layer_ffn_input_bytes});
    write_file(output / "layer_ffn_raw_mixes_fp32.bin",
               {static_cast<const std::byte*>(
                    layer_trace->at(ffn_raw_mixes_trace_offset)),
                layer_count * layer_ffn_raw_mixes_bytes});
    write_file(output / "layer_ffn_mixes_fp32.bin",
               {static_cast<const std::byte*>(
                    layer_trace->at(ffn_mixes_trace_offset)),
                layer_count * layer_ffn_mixes_bytes});
    write_file(output / "layer_ffn_post_fp32.bin",
               {static_cast<const std::byte*>(
                    layer_trace->at(ffn_post_trace_offset)),
                layer_count * layer_ffn_post_bytes});
    write_file(output / "layer_ffn_comb_fp32.bin",
               {static_cast<const std::byte*>(
                    layer_trace->at(ffn_comb_trace_offset)),
                layer_count * layer_ffn_comb_bytes});
    write_file(output / "layer_routed_fp32.bin",
               {static_cast<const std::byte*>(
                    layer_trace->at(routed_trace_offset)),
                layer_count * layer_routed_bytes});
    write_file(output / "layer_shared_bf16.bin",
               {static_cast<const std::byte*>(
                    layer_trace->at(shared_trace_offset)),
                layer_count * layer_shared_bytes});
    write_file(output / "layer_expert_bf16.bin",
               {static_cast<const std::byte*>(
                    layer_trace->at(expert_trace_offset)),
                layer_count * layer_expert_bytes});
    write_file(output / "layer_expert_gate_bf16.bin",
               {static_cast<const std::byte*>(
                    layer_trace->at(expert_gate_trace_offset)),
                layer_count * layer_expert_intermediate_bytes});
    write_file(output / "layer_expert_up_bf16.bin",
               {static_cast<const std::byte*>(
                    layer_trace->at(expert_up_trace_offset)),
                layer_count * layer_expert_intermediate_bytes});
    write_file(output / "layer_expert_activation_bf16.bin",
               {static_cast<const std::byte*>(
                    layer_trace->at(expert_activation_trace_offset)),
                layer_count * layer_expert_intermediate_bytes});
    write_file(output / "layer_route_ids_i32.bin",
               {static_cast<const std::byte*>(
                    layer_trace->at(route_ids_trace_offset)),
                layer_count * layer_route_ids_bytes});
    write_file(output / "layer_route_weights_fp32.bin",
               {static_cast<const std::byte*>(
                    layer_trace->at(route_weights_trace_offset)),
                layer_count * layer_route_weights_bytes});
  }
  const auto last_greedy = [&] {
    if (!batch_mode) return results.back().greedy;
    std::int64_t value{};
    std::memcpy(&value,
                prefill_result.greedy.data() +
                    (tokens.size() - 1) * sizeof(value),
                sizeof(value));
    return value;
  }();
  if (!batch_mode) {
    write_file(output / "greedy_i64.bin",
               std::as_bytes(std::span(&last_greedy, 1)));
  }
  std::cout << "DeepSeek-V4.1 full 40-layer "
            << (prefill2_mode ? "batched Prefill C2"
                : prefill16_mode ? "batched Prefill C16"
                : generation_mode ? "autoregressive generation"
                                : sequence ? "sequence"
                                           : "position-0 execution/cache")
            << " smoke PASS tokens=";
  for (std::size_t index = 0; index < tokens.size(); ++index) {
    if (index != 0) std::cout << ',';
    std::cout << tokens[index];
  }
  if (generation_mode) {
    std::cout << " generated=";
    for (std::size_t index = 0; index < generation.generated_ids.size();
         ++index) {
      if (index != 0) std::cout << ',';
      std::cout << generation.generated_ids[index];
    }
  }
  std::cout << " greedy=" << last_greedy
            << " cold_ms=" << cold_ns / 1'000'000.0
            << " warm_ms=" << warm_ns / 1'000'000.0
            << " faults=" << (clustered ? owner_total(warm_cluster, "unique_faults")
                                        : warm.faults)
            << " owners=" << (clustered ? 2 : 1)
            << " engram_reads=" << engram_stats->read_calls.load() << '\n';
  return 0;
} catch (const std::exception& error) {
  std::cerr << error.what() << '\n';
  return 1;
}
