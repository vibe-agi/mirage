// DeepSeek-V4.1 TP2/EP2 decode server (docs/plans/deepseek-v41-agent-design.md
// D1, 3.1, 3.5 P1). One process per rank activates that rank's Package (its
// column/row halves and the 192 routed Experts per layer it owns, or with a
// column-split package its column half of all 384, docs/superpowers/plans/
// 2026-10-12-v41-expert-column-split.md) through the generic ModelRuntime.
// The V4.1 Plugin issues the official collectives through ActivationInput
// hooks; the EP store below runs the owned routes and reduces (EP2) or
// gathers (column split) the routed FP32 partials. Both ranks compute
// identical routes, so no route exchange exists.
//
//   mirage_deepseek_v41_serve ACTIVATION --generate N OUTPUT_DIR TOKEN... TOPOLOGY
//   mirage_deepseek_v41_serve ACTIVATION --serve-session TOPOLOGY
//   mirage_deepseek_v41_serve ACTIVATION --prefill-gate TOPOLOGY
//       (V8's layer-major prefill gate, serve/prefill_bindings.hpp)
// TOPOLOGY:
//   --cluster LOCAL_IP[,..] PEER_IP[,..] PORT[,..] KEY DEPLOYMENT CONNECTION
//       one rank per host (MIRAGE_V41_TP_RANK in [0, world); world from
//       MIRAGE_V41_TP_WORLD: 2 (default) or 4). Rank 0 lists one LOCAL_IP /
//       PEER_IP / PORT per follower in rank order (world - 1 entries), a
//       follower one entry (its link to rank 0); at world 4 every link's
//       identity is derived from CONNECTION (tp2_serving::star_links). Rank 0
//       sends every session command to every follower (SessionStar).
//       NCCL collectives over the private link (unless set: NCCL_PROTO=Simple,
//       NCCL_RUNTIME_CONNECT=0, NCCL_MAX_NCHANNELS=16; see run_cluster), PORT =
//       the NCCL bootstrap, PORT + 1 = the session control link; rank 1 listens
//       and rank 0 retries its connects, so the ranks may start in either order.
//       MIRAGE_V41_COLLECTIVE=socket (every rank; world 4, a P = 1 TP group
//       target): no NCCL; the same collectives and bits over these links
//       (tp2_serving/socket_collective.hpp; PORT + 2 = its data link), so
//       several rank processes may share one GPU (module A3, virtual ranks;
//       same-host links use loopback pairs such as 127.0.0.1 / 127.0.0.2).
//       MIRAGE_V41_COLLECTIVE=shm (every rank; same admission): the same
//       collectives and bits, but the ranks of one host exchange through
//       POSIX shared memory (tp2_serving/shm_collective.hpp; containers need
//       a shared /dev/shm, e.g. --ipc=host) and only the hosts' leaders use
//       TCP (module S2). Rank 0 derives the host plan from its links (a
//       loopback follower shares its host; followers on one other address
//       share that host) and refuses a placement without co-located ranks.
//   --loopback RANK1_ACTIVATION
//       both ranks in this process on one GPU (rank 0: ACTIVATION); host-
//       emulated collectives with NCCL's two-rank arithmetic. Development only.
//
// --generate: greedy generation of N tokens after the prompt TOKEN... (the
// prompt runs one token per step), then MIRAGE_V41_GENERATE_REPEATS (default
// 1) warm replays from reset that must reproduce every token (the warm pass is
// the all-hit decode timing). Rank 0 writes OUTPUT_DIR (new directory):
// final_hidden_bf16.bin, logits_fp32.bin, greedy_i64.bin (last step) and
// generated_ids_i64.bin; rank 1 writes OUTPUT_DIR-rank1 in loopback mode.
// --serve-session: protocol v2 (session_backend_service.hpp) on stdin/stdout
// of rank 0; rank 1 replays rank 0's commands (tp2_serving/session_replica.hpp).
// Slots: main (the Plan's capacity) plus MIRAGE_SESSION_SIDE_SLOTS side slots
// (default 3, 0 = main only) of MIRAGE_SESSION_AUX_POSITIONS each (default
// 131,072; one subagent conversation or side request each; V11's engine places
// them), exact rollback from M8 checkpoints (V11's V4.1 layout;
// MIRAGE_SESSION_CHECKPOINTS 8 per main slot or 10 per resident bank,
// _AUX_CHECKPOINTS 4 per side slot, _CHECKPOINT_INTERVAL 8192),
// prompt bodies through V8's layer-major prefill (runs of up to the
// super-chunk, 32,768 tokens), sampling with the M7 sampler, and Memory Rule
// H4 (tp2_serving/memory_guard.hpp: refuse below 8 GiB MemAvailable, the Rule H
// host floor; cancel the running request below 6, abort below 4).
// Fail-stop (tp2_serving/fail_stop.hpp): the pair cannot continue once a rank
// failed, so the first failure (a rank's exception, including a failed forward
// or prefill that the session engine would report as a request error; the
// peer's closed link; an NCCL asynchronous error, seen by the collective's
// watchdog) aborts the collectives and the link, is reported on stderr, and
// the process exits non-zero within 3 s (status 4 unless it exits by itself).
// Env: MIRAGE_V41_RESIDENT_DEVICE_COPY=1 places the Resident image in device
// memory (the Activation ceiling must admit it); MIRAGE_TP2_ACTIVATION_DEADLINE_S;
// MIRAGE_V41_TEST_FAIL_RANK1_AT_STEP=N (tests only): rank 1's N-th forward
// fails, as a dying peer would. MIRAGE_V41_ROUTE_LOG=DIR (rank 0, opt-in,
// with MIRAGE_V41_ROUTER_INPUT_LOG=1 and MIRAGE_V41_ROUTE_LOG_MAX_MB): the
// Expert route log of the prefetch study (RouteLog below).
#include "cuda_execution_platform.hpp"
#include "cuda_runtime_api.hpp"
#include "generation.hpp"
#include "model_package_loader.hpp"
#include "package_runtime_adapter.hpp"
#include "strict_json.hpp"
#include "target_manifest.hpp"
#include "tp_group_target.hpp"
#include "tp4_expert_format.hpp"
#include "paged_experts.hpp"
#include "paged_prefetch.hpp"
#include "dspark_bridge.hpp"
#include "suffix_drafter.hpp"
#include "dspark_drafter.hpp"
#include "dspark_replay.hpp"
#include "fail_stop.hpp"
#include "loopback_collective.hpp"
#include "main_hidden_trace.hpp"
#include "memory_guard.hpp"
#include "prefill_bindings.hpp"
#include "pipeline_session.hpp"
#include "pipeline_states.hpp"
#ifdef MIRAGE_V41_PIPELINE_RDMA
#include "rdma_peer.hpp"
#endif
#include "prefill_backend_selection.hpp"
#include "speculation_policy.hpp"
#include "resident_session.hpp"
#include "resident_metrics.hpp"
#include "resident_gate.hpp"
#include "joint_decode_gate.hpp"
#include "session_replica.hpp"
#include "sha256.hpp"
#include "spmd_collective.hpp"
#include "socket_collective.hpp"
#include "tp2_link.hpp"
#include "tp_world.hpp"
#include "v41_session_state.hpp"
#include "v4_sampler.hpp"
#include "v4_session_state.hpp"
#include "mirage/backends/deepseek_v41_ffn/engram_rows.hpp"
#include "mirage/backends/deepseek_v41_ffn/plugin.hpp"
#include "mirage/backends/deepseek_v41_ffn/nvfp4_colsplit.hpp"
#include "mirage/backends/deepseek_v41_ffn/nvfp4_plugin.hpp"
#include "mirage/backends/deepseek_v41_ffn/mxfp4_colsplit.hpp"
#include "mirage/backends/deepseek_v41_ffn/mxfp4_colsplit4_plugin.hpp"
#include "../dual_node/expert_binding.hpp"

#include <cuda.h>
#include <fcntl.h>
#include <link.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <condition_variable>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <iterator>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <type_traits>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;
namespace model = mirage::model_runtime_candidate;
namespace gpu = mirage::model_runtime_candidate::cuda;
namespace native = mirage::backends::deepseek_v41_ffn;
namespace gen = mirage::experiments::full_target_runtime;
namespace service = mirage::model_service;
namespace tp2 = mirage::tp2_serving;
namespace v4st = mirage::experiments::deepseek_v4_state;
namespace v41st = mirage::experiments::deepseek_v41_state;
namespace v4s = mirage::experiments::deepseek_v4;
namespace prefill = mirage::experiments::deepseek_v41::serve;
namespace dspark = mirage::experiments::deepseek_v41::serve::dspark;
namespace wire = mirage::expert_transport;

namespace {
void noop_destroy(void*) noexcept {}

using Clock = std::chrono::steady_clock;
// A rank's fail-stop: report the reason, arm the exit, abort the collectives
// and the session link (callable from any thread, any number of times).
using Fail = std::function<void(const std::string&)>;

void require(bool value, const std::string& reason) {
  if (!value) throw std::runtime_error(reason);
}

std::string describe(const std::exception_ptr& error) {
  try {
    std::rethrow_exception(error);
  } catch (const std::exception& failure) {
    return failure.what();
  } catch (...) {
    return "unknown exception";
  }
}

void cuda(CUresult status, const char* what) {
  if (status == CUDA_SUCCESS) return;
  const char* name = nullptr;
  static_cast<void>(cuGetErrorName(status, &name));
  throw std::runtime_error(std::string("V4.1 ") + what + " (" + (name ? name : "CUDA error") + ")");
}

// MIRAGE_V41_TP4_WINDOWS (unset or 1: the decode dispatches every routed
// layer through its prepared device-routed Window; 0: the host route path).
bool tp4_windows_enabled() {
  const char* value = std::getenv("MIRAGE_V41_TP4_WINDOWS");
  return value == nullptr || std::string_view(value) != "0";
}
// MIRAGE_V41_SPAN_WINDOWS (M10; unset or 1: the store admits a span node per
// target layer and the span mode runs its FFN through the Windows; 0: no span
// node is derived or validated and the bindings keep the Lease-set path, i.e.
// the activation and the spans of the serve before M10). Anything else fails
// closed; the bindings read the same switch.
bool span_windows_enabled() {
  const char* text = std::getenv("MIRAGE_V41_SPAN_WINDOWS");
  const std::string_view value = text ? text : "";
  require(value.empty() || value == "0" || value == "1", "MIRAGE_V41_SPAN_WINDOWS must be 0 or 1");
  return value != "0";
}
// MIRAGE_V41_SPAN_HEAD_BF16 (V1; unset or 1: with the DSpark drafter active,
// the verify span's head reads the drafter's BF16 head quarter; 0: the FP32
// quarter as before). Anything else fails closed.
bool span_head_bf16_from_environment() {
  const char* text = std::getenv("MIRAGE_V41_SPAN_HEAD_BF16");
  const std::string_view value = text ? text : "";
  require(value.empty() || value == "0" || value == "1", "MIRAGE_V41_SPAN_HEAD_BF16 must be 0 or 1");
  return value != "0";
}

// D2 MIRAGE_V41_HEAD_SHARED (unset or 1: at world 4 with the DSpark drafter's BF16
// head quarter, the decode head and the verify span head both run the in-house
// BF16 gemvx head, so span logits == decode logits bit for bit; 0: the cuBLAS decode
// head on the FP32 widening, as before, with MIRAGE_V41_SPAN_HEAD_EXACT_SAMPLED for
// sampled verifies). Every rank must agree (rank 0's and the followers' heads).
bool head_shared_from_environment() {
  const char* text = std::getenv("MIRAGE_V41_HEAD_SHARED");
  const std::string_view value = text ? text : "";
  require(value.empty() || value == "0" || value == "1", "MIRAGE_V41_HEAD_SHARED must be 0 or 1");
  return value != "0";
}

constexpr std::size_t hidden = 5120;
constexpr std::size_t vocab = 129280;
constexpr std::size_t top_k = 6;
// Session output ordinals: 0 final hidden, 1 logits, 2 greedy token and, on
// the TP4 Plan only (M6), 3 main_hidden (the DSpark target row, bf16 [1, 15360]).
constexpr std::size_t main_hidden_output = 3;
constexpr char model_id[] = "deepseek-ai/DeepSeek-V4.1-Flash";
constexpr std::array<std::uint64_t, 2> table_rows{384'006'168, 384'016'682};
constexpr std::array<int, 2> table_layers{1, 14};
constexpr std::size_t engram_row_cache_bytes = 1'071'378'432;

// ---- process context (one primary context, shared by both loopback ranks) --
struct Context final {
  CUdevice device{};
  CUcontext context{};
  Context() {
    int major{}, minor{}, sms{};
    require(cuInit(0) == CUDA_SUCCESS && cuDeviceGet(&device, 0) == CUDA_SUCCESS &&
                cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
                                     device) == CUDA_SUCCESS &&
                cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
                                     device) == CUDA_SUCCESS &&
                cuDeviceGetAttribute(&sms, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,
                                     device) == CUDA_SUCCESS &&
                major == 12 && minor == 1 && sms == 48,
            "DeepSeek-V4.1 TP2 requires NVIDIA GB10 sm_121");
    require(cuDevicePrimaryCtxRetain(&context, device) == CUDA_SUCCESS &&
                cuCtxPushCurrent(context) == CUDA_SUCCESS,
            "cannot retain the primary CUDA context");
  }
  ~Context() noexcept {
    CUcontext current{};
    if (cuCtxSynchronize() != CUDA_SUCCESS || cuCtxPopCurrent(&current) != CUDA_SUCCESS ||
        current != context || cuDevicePrimaryCtxRelease(device) != CUDA_SUCCESS)
      std::terminate();
  }
  // A rank thread uses the process context.
  void bind() const { cuda(cuCtxSetCurrent(context), "rank thread context bind failed"); }
};

// Activation-time device placement of the verified Resident image (opt-in);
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
        (push && (cuCtxPopCurrent(&current) != CUDA_SUCCESS || current != context->context)))
      std::terminate();
  }
};

// Package facts the harness needs before activation (read-only).
struct PackageFacts final {
  bool artifacts{};
  std::uint64_t resident_bytes{};
  std::string package_sha256, activation_sha256;
  std::string model_id, source_revision, kernel_id, target_sm, quantization_id, layout_sha256, build_id;
};
using prefill::TargetManifestV1;
using prefill::read_target_manifest;
PackageFacts package_facts(const fs::path& activation) {
  std::ifstream stream(activation, std::ios::binary);
  require(static_cast<bool>(stream), "cannot read the V4.1 Activation manifest");
  const std::string activation_payload((std::istreambuf_iterator<char>(stream)), std::istreambuf_iterator<char>());
  const auto manifest = mirage::detail::parse_strict_json(activation_payload);
  const auto index_path =
      activation.parent_path() / manifest.at("model_package_dir").get<std::string>() /
      "model.index.json";
  std::ifstream index_stream(index_path, std::ios::binary);
  require(static_cast<bool>(index_stream), "cannot read the V4.1 model index");
  const std::string index_payload((std::istreambuf_iterator<char>(index_stream)), std::istreambuf_iterator<char>());
  const auto index = mirage::detail::parse_strict_json(index_payload);
  PackageFacts facts{};
  facts.artifacts = index.contains("artifacts") && !index.at("artifacts").empty();
  facts.resident_bytes = index.at("totals").at("resident_pack_bytes").get<std::uint64_t>();
  facts.package_sha256 = mirage::detail::sha256_hex(index_payload);
  facts.activation_sha256 = mirage::detail::sha256_hex(activation_payload);
  if (index.contains("model_id") && index.at("model_id").is_string()) facts.model_id = index.at("model_id");
  for (const auto* field : {"revision", "kernel_id", "target_sm", "quantization_id"})
    if (index.contains(field) && index.at(field).is_string()) {
      const auto value = index.at(field).get<std::string>();
      if (std::string_view(field) == "revision") facts.source_revision = value;
      else if (std::string_view(field) == "kernel_id") facts.kernel_id = value;
      else if (std::string_view(field) == "target_sm") facts.target_sm = value;
      else facts.quantization_id = value;
    }
  if (index.contains("layout_sha256") && index.at("layout_sha256").is_string()) facts.layout_sha256 = index.at("layout_sha256");
  if (index.contains("build_identity_sha256") && index.at("build_identity_sha256").is_string()) facts.build_id = index.at("build_identity_sha256");
  const auto identity_path = index_path.parent_path().parent_path() / "package-identity.json";
  if (fs::is_regular_file(identity_path)) {
    std::ifstream identity_stream(identity_path, std::ios::binary);
    const std::string identity_payload((std::istreambuf_iterator<char>(identity_stream)), std::istreambuf_iterator<char>());
    const auto identity = mirage::detail::parse_strict_json(identity_payload);
    if (facts.model_id.empty() && identity.contains("model_id") && identity.at("model_id").is_string()) facts.model_id = identity.at("model_id");
    if (facts.source_revision.empty() && identity.contains("revision") && identity.at("revision").is_string()) facts.source_revision = identity.at("revision");
    if (facts.kernel_id.empty() && identity.contains("kernel_id") && identity.at("kernel_id").is_string()) facts.kernel_id = identity.at("kernel_id");
    if (facts.target_sm.empty() && identity.contains("target_sm") && identity.at("target_sm").is_string()) facts.target_sm = identity.at("target_sm");
    if (facts.quantization_id.empty() && identity.contains("quantization_id") && identity.at("quantization_id").is_string()) facts.quantization_id = identity.at("quantization_id");
    if (facts.layout_sha256.empty() && identity.contains("kernel_layout_sha256") && identity.at("kernel_layout_sha256").is_string()) facts.layout_sha256 = identity.at("kernel_layout_sha256");
    if (facts.build_id.empty() && identity.contains("build_identity_sha256") && identity.at("build_identity_sha256").is_string()) facts.build_id = identity.at("build_identity_sha256");
  }
  return facts;
}

std::vector<std::byte> pread_all(int fd, std::uint64_t offset, std::uint64_t bytes,
                                 const std::string& label) {
  std::vector<std::byte> result(static_cast<std::size_t>(bytes));
  std::size_t done{};
  while (done != result.size()) {
    const auto count = pread(fd, result.data() + done, result.size() - done,
                             static_cast<off_t>(offset + done));
    if (count > 0) {
      done += static_cast<std::size_t>(count);
    } else if (count < 0 && errno == EINTR) {
      continue;
    } else {
      throw std::runtime_error("short read from " + label);
    }
  }
  return result;
}

std::vector<std::byte> read_fd(int fd, std::uint64_t bytes, const char* label) {
  require(bytes != 0 && bytes <= 64 * 1024, std::string(label) + " extent differs");
  return pread_all(fd, 0, bytes, label);
}

nlohmann::json read_json(const fs::path& path) {
  std::ifstream stream(path);
  require(static_cast<bool>(stream), "cannot read " + path.string());
  return nlohmann::json::parse(stream);
}

// Host copies of the Package's Engram hash views (the official NgramHashState
// buffers) for rank 0's row service, read from the Resident pack at the
// offsets its index names and checked against the index's SHA-256.
struct EngramHashHost final {
  std::vector<std::int32_t> token_map;
  std::vector<std::int64_t> primes, offsets, multipliers;
};

EngramHashHost engram_hash_host(const fs::path& activation) {
  const auto manifest = read_json(activation);
  const auto model = activation.parent_path() / manifest.at("model_package_dir").get<std::string>();
  const auto index_path =
      model / read_json(model / "model.index.json").at("resident").at("relative_path").get<std::string>();
  const auto index = read_json(index_path);
  const auto pack = index_path.parent_path() / index.at("pack_relative_path").get<std::string>();
  const int fd = ::open(pack.c_str(), O_RDONLY | O_CLOEXEC);
  require(fd >= 0, "cannot open the V4.1 Resident pack");
  const std::shared_ptr<void> closer(nullptr, [fd](void*) { ::close(fd); });
  const auto view = [&]<class T>(const char* id, const char* dtype, std::size_t count) {
    for (const auto& item : index.at("views")) {
      if (item.at("view_id") != id) continue;
      require(item.at("dtype") == dtype && item.at("length") == count * sizeof(T),
              std::string("V4.1 Engram hash view differs: ") + id);
      const auto bytes = pread_all(fd, item.at("offset").get<std::uint64_t>(), count * sizeof(T), id);
      require(mirage::detail::sha256_hex(bytes) == item.at("sha256").get<std::string>(),
              std::string("V4.1 Engram hash view digest differs: ") + id);
      std::vector<T> values(count);
      std::memcpy(values.data(), bytes.data(), bytes.size());
      return values;
    }
    throw std::runtime_error(std::string("V4.1 Engram hash view is missing: ") + id);
  };
  return {view.operator()<std::int32_t>("resident.engram.token_map", "int32", 129'280),
          view.operator()<std::int64_t>("resident.engram.primes", "int64", 2 * 3 * 8),
          view.operator()<std::int64_t>("resident.engram.offsets", "int64", 2 * 24),
          view.operator()<std::int64_t>("resident.engram.multipliers", "int64", 2 * 4)};
}

// Rank 0's Engram row service (V9) over the bound tables; its host memory is
// the Activation's declared engram_row_cache term.
std::shared_ptr<native::EngramRowService> open_engram_rows(
    const std::array<native::EngramTableInput, 2>& tables, const EngramHashHost& hash,
    std::atomic<mirage::PackageRuntime*>* pool) {
  native::EngramRowServiceConfig config;
  for (std::size_t index = 0; index < tables.size(); ++index)
    config.tables[index] = {tables[index].weight_fd, tables[index].weight_offset,
                            tables[index].scale_fd, tables[index].scale_offset,
                            tables[index].rows};
  config.hash = {hash.token_map, hash.primes, hash.offsets, hash.multipliers, 2};
  // NVMe arbitration (V9; lead decision, no layer pinning): this rank's bulk
  // Expert streaming pauses while Engram rows are urgent (the pool is set once
  // activated and cleared before it is destroyed).
  config.pressure_hook = [](void* context, native::EngramIoPressure pressure) noexcept {
    if (auto* runtime = static_cast<std::atomic<mirage::PackageRuntime*>*>(context)->load())
      runtime->set_stream_read_limit(pressure == native::EngramIoPressure::urgent ? 0 : SIZE_MAX);
  };
  config.pressure_context = pool;
  require(native::EngramRowService::memory_bytes(config) <= engram_row_cache_bytes,
          "V4.1 Engram row service exceeds its declared memory term");
  std::string reason;
  auto service = native::EngramRowService::open(config, &reason);
  require(service != nullptr, "V4.1 Engram row service: " + reason);
  return service;
}

const model::BoundModelArtifact& find_artifact(std::span<const model::BoundModelArtifact> artifacts,
                                               const std::string& id, const char* role) {
  const auto found = std::find_if(artifacts.begin(), artifacts.end(),
                                  [&](const auto& item) { return item.artifact_id == id; });
  require(found != artifacts.end() && found->role == role && found->fd >= 0 &&
              found->bytes != 0 && found->owner,
          "bound DeepSeek artifact differs: " + id);
  return *found;
}

// The two Engram row stores of rank 0 (P1: both tables on the Head).
void bind_engram_tables(std::span<const model::BoundModelArtifact> artifacts,
                        native::ActivationInput& activation, std::string_view expected_model,
                        std::string_view expected_revision,
                        std::string_view expected_source_layout_sha256) {
  require(artifacts.size() == 4, "V4.1 rank 0 requires two Engram descriptors/shards");
  for (std::size_t index = 0; index < table_rows.size(); ++index) {
    const auto prefix = "engram.layer" + std::to_string(table_layers[index]) + ".rows.";
    const auto descriptor_id = prefix + "descriptor";
    const auto shard_id = prefix + "shard";
    const auto& descriptor = find_artifact(artifacts, descriptor_id, "random-access-index");
    const auto& shard = find_artifact(artifacts, shard_id, "random-access-store");
    require(descriptor.owner == shard.owner, "Engram descriptor/shard ownership differs");
    const auto raw = read_fd(descriptor.fd, descriptor.bytes, "Engram table descriptor");
    const std::string payload(reinterpret_cast<const char*>(raw.data()), raw.size());
    const auto document = mirage::detail::parse_strict_json(payload);
    const auto& table = document.at("table");
    const auto& weight = table.at("weight");
    const auto& scale = table.at("scale");
    require(document.is_object() && document.size() == 6 &&
                document.at("schema_version") == 1 &&
                document.at("kind") == "deepseek-v41-engram-shard-store" &&
                document.at("model_id") == expected_model &&
                document.at("revision") == expected_revision &&
                document.at("source_layout_sha256") == expected_source_layout_sha256 &&
                table.is_object() && table.size() == 6 && table.at("table_index") == index &&
                table.at("layer_id") == table_layers[index] &&
                table.at("rows") == table_rows[index] &&
                table.at("artifact_id") == prefix + "shard" && weight.is_object() &&
                weight.size() == 4 && weight.at("bytes") == table_rows[index] * 256 &&
                weight.at("row_bytes") == 256 && weight.at("dtype") == "F8_E4M3" &&
                scale.is_object() && scale.size() == 4 &&
                scale.at("bytes") == table_rows[index] * 8 && scale.at("row_bytes") == 8 &&
                scale.at("dtype") == "F8_E8M0",
            "Engram table descriptor differs");
    activation.engram_tables[index] = native::EngramTableInput{
        shard.fd, weight.at("offset").get<std::uint64_t>(), shard.fd,
        scale.at("offset").get<std::uint64_t>(), table_rows[index], shard.owner, nullptr};
  }
}

// ---- opt-in Expert route log (V10 prefetch study; rank 0 only) --------------
// Off unless MIRAGE_V41_ROUTE_LOG=DIR (an existing directory); then DIR/
// routes.bin gets, little-endian and in execution order,
//   per routed dispatch: u8 kind=1, u8 layer, u16 rows, u32 step, rows x 6 u16 ids
//   per prefill run:     u8 kind=2, u8 0, u16 0, u32 step, u32 rows, u64 position
//   per prefill FFN layer (after the run's marker; one per super-chunk):
//                        u8 kind=3, u8 layer, u16 n, u32 step, u16 first owned
//                        id, u8 on_demand, u8 0, n x (u16 id, u16 rows)
// where step counts the ModelRuntime steps (V8's layer-major prefill runs its
// Experts outside the ModelRuntime: its marker step is the step before the
// run, and kind 3 lists this rank's touched owned Experts with the rows routed
// to each, clipped to 65535; the last prompt token is an ordinary one-row
// step). Rank 0 only, so kind 3 covers owner 0's Experts. MIRAGE_V41_ROUTER_INPUT_LOG=1 also
// appends each one-row step's 40 Router inputs (the routed node's input 0,
// the ffn_prepare output the Router read; BF16 [40][5120]) to
// router_inputs.bf16 and that step's u32 number to router_inputs.idx.
// MIRAGE_V41_ROUTE_LOG_MAX_MB (default 1024) caps
// routes.bin, 8x that caps the inputs; logging stops at a cap or on a write
// error, with one stderr line. Numerics are unchanged and no Plugin trace is
// bound (TP2 rejects traces): the IDs are the host copy the store already
// reads; the inputs are one 10 KB stream-ordered copy per layer, enqueued
// before the Expert kernels.
class RouteLog final {
 public:
  static std::unique_ptr<RouteLog> from_env() {
    const char* dir = std::getenv("MIRAGE_V41_ROUTE_LOG");
    if (dir == nullptr || *dir == '\0') return nullptr;
    require(fs::is_directory(dir), "MIRAGE_V41_ROUTE_LOG must name an existing directory");
    std::uint64_t cap_mb = 1024;
    if (const char* text = std::getenv("MIRAGE_V41_ROUTE_LOG_MAX_MB"); text && *text) {
      const std::string_view value(text);
      const auto [end, error] = std::from_chars(value.data(), value.data() + value.size(), cap_mb);
      require(error == std::errc{} && end == value.data() + value.size() && cap_mb > 0 &&
                  cap_mb <= (1ULL << 20),
              "MIRAGE_V41_ROUTE_LOG_MAX_MB must be a positive integer");
    }
    auto log = std::unique_ptr<RouteLog>(new RouteLog(fs::path(dir), cap_mb << 20));
    if (const char* inputs = std::getenv("MIRAGE_V41_ROUTER_INPUT_LOG");
        inputs && std::string_view(inputs) == "1") {
      void* pinned{};
      cuda(cuMemHostAlloc(&pinned, input_bytes, CU_MEMHOSTALLOC_PORTABLE),
           "route-log Router-input buffer allocation failed");
      log->inputs_.reset(pinned);
      log->inputs_out_.open(log->dir_ / "router_inputs.bf16", std::ios::binary | std::ios::app);
      log->index_out_.open(log->dir_ / "router_inputs.idx", std::ios::binary | std::ios::app);
      require(log->inputs_out_ && log->index_out_, "cannot open the V4.1 Router-input log");
    }
    std::cerr << "V4.1 route log: " << log->dir_ << " cap_mb=" << cap_mb
              << " router_inputs=" << (log->inputs_ ? "on" : "off") << std::endl;
    return log;
  }

  // The counts to check a run's Router-input log against its routes.bin.
  ~RouteLog() {
    std::cerr << "V4.1 route log: " << step_ << " steps, " << one_row_steps_
              << " one-row steps, " << input_blocks_ << " Router-input blocks, routes.bin "
              << routes_bytes_ << " bytes" << std::endl;
  }
  RouteLog(const RouteLog&) = delete;
  RouteLog& operator=(const RouteLog&) = delete;

  void begin_step() noexcept {
    ++step_;
    one_row_ = true;
    dispatches_ = 0;
  }

  void dispatch(std::uint32_t layer, std::size_t rows, std::span<const std::uint32_t> ids) noexcept {
    one_row_ = one_row_ && rows == 1;
    ++dispatches_;
    if (!routes_on_ || ids.size() > max_ids) return;
    std::array<char, 8 + max_ids * 2> record{};
    std::size_t size = 0;
    put(record, size, static_cast<std::uint8_t>(1));
    put(record, size, static_cast<std::uint8_t>(layer));
    put(record, size, static_cast<std::uint16_t>(rows));
    put(record, size, step_);
    for (const auto id : ids) put(record, size, static_cast<std::uint16_t>(id));
    write(routes_out_, record.data(), size, routes_bytes_, cap_bytes_, routes_on_, "routes.bin");
  }

  // One-row steps: copy this layer's Router input (the routed node's input
  // 0) on the launch stream, ahead of the Expert kernels.
  void capture_input(std::uint32_t layer, std::size_t rows, const void* input,
                     void* stream) noexcept {
    if (!inputs_ || !inputs_on_ || rows != 1 || layer >= layers || input == nullptr) return;
    if (cuMemcpyDtoHAsync(static_cast<std::byte*>(inputs_.get()) + layer * hidden * 2,
                          reinterpret_cast<CUdeviceptr>(input), hidden * 2,
                          static_cast<CUstream>(stream)) != CUDA_SUCCESS)
      stop(inputs_on_, "Router-input copy failed");
  }

  // After stream completion (ModelRuntime's complete_step contract), so this
  // step's Router-input copies have landed.
  void complete_step() noexcept {
    if (routes_on_) {
      routes_out_.flush();
      if (!routes_out_) stop(routes_on_, "routes.bin write failed");
    }
    if (!one_row_ || dispatches_ != layers) return;
    ++one_row_steps_;
    if (!inputs_ || !inputs_on_) return;
    write(inputs_out_, static_cast<const char*>(inputs_.get()), input_bytes, inputs_bytes_,
          8 * cap_bytes_, inputs_on_, "router_inputs.bf16");
    if (!inputs_on_) return;
    index_out_.write(reinterpret_cast<const char*>(&step_), sizeof(step_));
    ++input_blocks_;
    inputs_out_.flush();
    index_out_.flush();
    if (!inputs_out_ || !index_out_) stop(inputs_on_, "Router-input write failed");
  }

  // Prefill route observer (PrefillDriver::set_route_observer): the layer's
  // touched owned Experts and their routed rows, from the driver's host copy.
  void prefill_layer(std::uint32_t layer, std::uint32_t first_owned, std::span<const std::uint32_t> counts,
                     bool on_demand) noexcept {
    if (!routes_on_ || counts.size() > max_owned) return;
    std::array<char, 12 + max_owned * 4> record{};
    std::size_t size = 12;
    std::uint16_t touched = 0;
    for (std::size_t index = 0; index < counts.size(); ++index) {
      if (counts[index] == 0) continue;
      put(record, size, static_cast<std::uint16_t>(first_owned + index));
      put(record, size, static_cast<std::uint16_t>(std::min<std::uint32_t>(counts[index], 65535)));
      ++touched;
    }
    std::size_t head = 0;
    put(record, head, static_cast<std::uint8_t>(3));
    put(record, head, static_cast<std::uint8_t>(layer));
    put(record, head, touched);
    put(record, head, step_);
    put(record, head, static_cast<std::uint16_t>(first_owned));
    put(record, head, static_cast<std::uint8_t>(on_demand ? 1 : 0));
    put(record, head, static_cast<std::uint8_t>(0));
    write(routes_out_, record.data(), size, routes_bytes_, cap_bytes_, routes_on_, "routes.bin");
  }

  void prefill(std::size_t rows, std::uint64_t position) noexcept {
    if (!routes_on_) return;
    std::array<char, 20> record{};
    std::size_t size = 0;
    put(record, size, static_cast<std::uint8_t>(2));
    put(record, size, static_cast<std::uint8_t>(0));
    put(record, size, static_cast<std::uint16_t>(0));
    put(record, size, step_);
    put(record, size, static_cast<std::uint32_t>(rows));
    put(record, size, position);
    write(routes_out_, record.data(), size, routes_bytes_, cap_bytes_, routes_on_, "routes.bin");
    routes_out_.flush();
  }

 private:
  static constexpr std::size_t layers = 40;
  static constexpr std::size_t max_ids = 16 * top_k;
  static constexpr std::size_t max_owned = 384;
  static constexpr std::size_t input_bytes = layers * hidden * 2;
  struct FreeHost {
    void operator()(void* pointer) const noexcept { static_cast<void>(cuMemFreeHost(pointer)); }
  };

  RouteLog(fs::path dir, std::uint64_t cap_bytes) : dir_(std::move(dir)), cap_bytes_(cap_bytes) {
    routes_out_.open(dir_ / "routes.bin", std::ios::binary | std::ios::app);
    require(static_cast<bool>(routes_out_), "cannot open the V4.1 route log");
  }

  template <std::size_t N, class T>
  static void put(std::array<char, N>& record, std::size_t& size, T value) noexcept {
    std::memcpy(record.data() + size, &value, sizeof(T));
    size += sizeof(T);
  }

  static void stop(bool& on, const char* why) noexcept {
    on = false;
    std::cerr << "V4.1 route log: " << why << "; stopped" << std::endl;
  }

  static void write(std::ofstream& out, const char* data, std::size_t size, std::uint64_t& written,
                    std::uint64_t cap, bool& on, const char* what) noexcept {
    if (written + size > cap) {
      on = false;
      std::cerr << "V4.1 route log: " << what << " reached its cap (" << written
                << " bytes); stopped" << std::endl;
      return;
    }
    out.write(data, static_cast<std::streamsize>(size));
    written += size;
    if (!out) stop(on, "write failed");
  }

  fs::path dir_;
  std::uint64_t cap_bytes_{};
  std::ofstream routes_out_, inputs_out_, index_out_;
  std::unique_ptr<void, FreeHost> inputs_;
  std::uint64_t routes_bytes_{}, inputs_bytes_{};
  std::uint32_t step_{};
  std::size_t dispatches_{};
  std::uint64_t one_row_steps_{}, input_blocks_{};
  bool one_row_{true}, routes_on_{true}, inputs_on_{true};
};

// ---- EP2 routed Experts ----------------------------------------------------
constexpr mirage::TensorViewDescriptor expert_views[]{
    {"w1_weight_fp4", 0, 5'898'240, mirage::ScalarType::nvfp4_packed, 2, {2'304, 5'120, 0, 0},
     {5'120, 1, 0, 0}},
    {"w1_scale_e8m0", 5'898'240, 368'640, mirage::ScalarType::uint8, 2, {2'304, 160, 0, 0},
     {160, 1, 0, 0}},
    {"w2_weight_fp4", 6'266'880, 5'898'240, mirage::ScalarType::nvfp4_packed, 2,
     {5'120, 2'304, 0, 0}, {2'304, 1, 0, 0}},
    {"w2_scale_e8m0", 12'165'120, 368'640, mirage::ScalarType::uint8, 2, {5'120, 72, 0, 0},
     {72, 1, 0, 0}},
    {"w3_weight_fp4", 12'533'760, 5'898'240, mirage::ScalarType::nvfp4_packed, 2,
     {2'304, 5'120, 0, 0}, {5'120, 1, 0, 0}},
    {"w3_scale_e8m0", 18'432'000, 368'640, mirage::ScalarType::uint8, 2, {2'304, 160, 0, 0},
     {160, 1, 0, 0}},
};

// ---- TP4 routed Experts (colsplit4) -----------------------------------------
namespace tp4 = prefill::tp4;
// The world-4 routed-Expert kernels this build links (module M4), by kernel
// id. Admission accepts only tp4::expert_format (the MXFP4 colsplit4 cut of
// the official blocks); until M4 registers that kernel here, a TP4 start
// fails before NCCL with "not linked". Each launch computes this rank's rows
// of every route and all-gathers the 1,280-column parts itself, with the
// shared Expert's rows fused into the same two gathers.
struct Tp4ExpertKernel final {
  std::string_view kernel_id;
  const mirage::RoutedExpertKernelPluginV1& (*plugin)() noexcept;
  mirage::PackageKernelDescriptor (*package)(std::uint32_t rank, std::size_t workspace_max_tokens) noexcept;
  mirage::KernelStatusV1 (*launch)(void* instance, const native::RoutedColsplitLaunch&) noexcept;
  bool (*nonfinite)(void* instance) noexcept;
};
// The served row is the MXFP4 colsplit4 kernel (mxfp4_colsplit4_plugin.hpp:
// M2's TP4 node, routed FP32 + shared BF16 outputs, the shared Expert's six
// FP8 views as resident operands, 91,392 B of workspace per token; its sticky
// flag reports a nonfinite group sum of this rank's columns, which
// complete_step rejects). The NVFP4 colsplit4 row stays for its gates;
// admission accepts only tp4::expert_format.
constexpr std::array<Tp4ExpertKernel, 2> tp4_expert_kernels{{
    {native::mxfp4_colsplit4::kernel_id, &native::mxfp4_colsplit4_routed_plugin,
     &native::mxfp4_colsplit4_package_descriptor, &native::launch_mxfp4_colsplit4,
     &native::mxfp4_colsplit4_nonfinite},
    {native::colsplit4::kernel_id, &native::nvfp4_colsplit4_routed_plugin,
     &native::nvfp4_colsplit4_package_descriptor, &native::launch_nvfp4_colsplit,
     &native::nvfp4_owner_nonfinite},
}};
static_assert(native::mxfp4_colsplit4::kernel_id == tp4::expert_format.kernel_id &&
              native::mxfp4_colsplit4::layout_id == tp4::expert_format.layout_id &&
              native::mxfp4_colsplit4::quantization_id == tp4::expert_format.quantization_id &&
              native::mxfp4_colsplit4::slot_bytes == tp4::expert_format.slot_bytes &&
              native::mxfp4_colsplit4::payload_bytes(0) == tp4::expert_format.useful_bytes[0] &&
              native::mxfp4_colsplit4::payload_bytes(1) == tp4::expert_format.useful_bytes[1] &&
              native::mxfp4_colsplit4::payload_bytes(2) == tp4::expert_format.useful_bytes[2] &&
              native::mxfp4_colsplit4::payload_bytes(3) == tp4::expert_format.useful_bytes[3],
              "the served TP4 Expert format is M4's MXFP4 colsplit4 layout");
const Tp4ExpertKernel* tp4_expert_kernel(std::string_view kernel_id) noexcept {
  for (const auto& kernel : tp4_expert_kernels)
    if (kernel.kernel_id == kernel_id) return &kernel;
  return nullptr;
}
const Tp4ExpertKernel& require_tp4_expert_kernel(std::string_view kernel_id) {
  const auto* kernel = tp4_expert_kernel(kernel_id);
  require(kernel != nullptr, "V4.1 TP4 routed Expert kernel " + std::string(kernel_id) +
                                 " is not linked in this build (module M4)");
  return *kernel;
}

// This rank's routed Experts, in one of two modes chosen by the pool's kernel:
// - EP2 (deepseek_v41.nvfp4_routed_expert.v1 / fp4): of every Router top-6 it
//   acquires and runs only the ids it owns ([192 rank, 192 rank + 192),
//   filtered before any read), in ascending id into an FP32 partial that
//   starts at +0 (the official MoE order), then the FP32 all-reduce of both
//   owners (y0 + y1, commutative).
// - Column split (colsplit2, nvfp4_colsplit.hpp): the package holds this
//   rank's column half of all 384 Experts, so the rank acquires and runs every
//   route and the Plugin writes this rank's 2560 columns of
//   __fadd_rn(A, B) (A over ids < 192 and B over the rest, each in that same
//   order: exactly today's y0 + y1); an in-place FP32 all-gather of the two
//   halves replaces the all-reduce.
// - TP4 (world 4, colsplit4): this rank's rows of all 384 Experts; the
//   Tp4ExpertKernel launch completes every token's partial row (four group
//   sums folded in rank order, then the column all-gather), with the shared
//   Expert's rows fused in (its six operands are the routed node's).
// M10 (prefill::SpanWindowPort): the verify span's FFN runs through these same
// Windows at w <= max_span_rows rows. Per target domain the store derives from
// the Plan's capacity-1 Expert node a span node of max_span_rows rows (its own
// buffer ids, the same six shared operands, workspace x rows) and validates it
// with the Expert node at activation (before the first Lease seals validation);
// the bindings launch it through the layer's Window (ResidentExpertWindow::
// launch admits any validated node of the Window's domain).
// - TP4 DSpark drafter (M9a; MIRAGE_V41_DSPARK=1): a second OwnerStore over
//   the drafter's own pool (3 x 128 colsplit4 blocks at layers 40..42, top-3,
//   the Plan's fixed routed rows = the 5 block rows). Its three domains run
//   only through the prepared multi-row Windows (M3b-moe, tokens == 5); the
//   host route path refuses them (the colsplit4 host entry serves target
//   domains only), so a drafter store without Windows fails closed.
class OwnerStore final : public model::ExpertStorePort, public prefill::SpanWindowPort {
 public:
  // Host scratch of the store (the Rule-H budget's expert_store_scratch term).
  static constexpr std::size_t additional_allocation_reserve = 64ULL << 20;
  // The drafter store's host scratch: three Windows (256 KiB bound each), the
  // route arrays, the Plugin instance (within the M5 dspark_drafter_reserve).
  static constexpr std::size_t drafter_allocation_reserve = 8ULL << 20;
  // Routed layer ids this store maps: the target's 0..39 and the drafter's 40..42.
  static constexpr std::size_t routed_layers = 43;
  static constexpr std::uint32_t drafter_first_layer = 40;
  static constexpr std::uint32_t drafter_experts = 128, drafter_top_k = 3;

  // `paged` (S1): a paged TP4 rank's decode prefetch policy; empty for every
  // other store (full residency, TP2, the drafter), which run exactly as before.
  OwnerStore(std::unique_ptr<mirage::PackageRuntime> pool, const model::PlanSpec& plan,
             std::shared_ptr<const native::ActivationInput> activation,
             const std::optional<prefill::paged_prefetch::Config>& paged = std::nullopt)
      : pool_(pool.get()), local_(std::move(pool), plan.max_sessions),
        activation_(std::move(activation)), lookahead_(activation_->lookahead_enabled.has_value()?LookaheadConfig{}:lookahead_config()),
        rank_(activation_->tensor_parallel_rank),
        begin_(rank_ * native::ep2_experts_per_rank) {
    if(activation_->lookahead_enabled) lookahead_.on=*activation_->lookahead_enabled;
    if (paged) {
      // The activation ran the lookahead Routers exactly when this policy uses them.
      require(activation_->tensor_parallel_world == tp4::world &&
                  activation_->lookahead_enabled == std::optional<bool>(paged->lookahead_routers()),
              "V4.1 paged prefetch needs a world-4 activation with its lookahead Routers");
      lookahead_.on = paged->lookahead_routers();
      lookahead_.cap = paged->cap;
      lookahead_.k = paged->k;
      lookahead_.wait_us = paged->wait_us;
      lookahead_.async = true;
      if (paged->active()) planner_.emplace(*paged);
    }
    require(!plan.routed_domains.empty(), "V4.1 routed store needs routed domains");
    // One domain shape per store: the target's (layers < 40, 384 experts,
    // top-6, the step's tokens) or the drafter's (layers 40..42, 128 experts,
    // top-3, fixed rows); never mixed.
    drafter_ = plan.routed_domains.front().layer_id >= drafter_first_layer;
    for(const auto& domain:plan.routed_domains) {
      require(domain.layer_id<selected_domains_.size(),"routed global layer exceeds model");
      require((domain.layer_id >= drafter_first_layer) == drafter_, "V4.1 routed store mixes target and drafter domains");
      selected_domains_[domain.layer_id]=true;
    }
    if (drafter_) {
      top_k_ = drafter_top_k;
      rows_ = plan.routed_domains.front().fixed_rows;
      require(rows_ >= 1 && rows_ <= 8, "V4.1 DSpark drafter domains need fixed routed rows (1..8)");
      for (const auto& domain : plan.routed_domains)
        require(domain.fixed_rows == rows_, "V4.1 DSpark drafter domains differ in their fixed rows");
      require(!lookahead_.on, "V4.1 DSpark drafter store does not run lookahead reads");
    }
    const auto contract = local_.contract();
    if (activation_->tensor_parallel_world == tp4::world) {
      tp4_kernel_ = &require_tp4_expert_kernel(contract.kernel_id);
      require(plan.max_sessions == 1 && activation_->tensor_parallel_rank < tp4::world &&
                  activation_->all_gather_fp32 != nullptr &&
                  contract.kernel_id == tp4::expert_format.kernel_id &&
                  contract.quantization_id == tp4::expert_format.quantization_id &&
                  contract.block_bytes == tp4::expert_format.slot_bytes && contract.target_sm == "sm_121" &&
                  contract.block_alignment == 4096 && contract.supports_routed_launch &&
                  contract.workspace_bytes_per_token ==
                      tp4_kernel_->package(rank_, contract.workspace_max_tokens).workspace_bytes_per_token,
              "V4.1 TP4 store requires one session, a world-4 activation and the colsplit4 contract");
    }
    nvfp4_ = contract.kernel_id == "deepseek_v41.nvfp4_routed_expert.v1";
    colsplit_ = contract.kernel_id == native::colsplit::kernel_id;
    require(tp4_kernel_ != nullptr ||
                (plan.max_sessions == 1 &&
                 activation_->tensor_parallel_world == tp2::kPairTpWorld &&
                 activation_->tensor_parallel_rank < activation_->tensor_parallel_world &&
                 (colsplit_ ? activation_->all_gather_fp32 != nullptr
                            : activation_->all_reduce_fp32 != nullptr)),
            "V4.1 EP store requires one session and a TP2 activation");
    if (colsplit_ || tp4_kernel_) begin_ = 0;
    require(!drafter_ || tp4_kernel_ != nullptr, "V4.1 DSpark drafter domains need the TP4 colsplit4 store");
    for (const auto& domain : plan.routed_domains)
      require(domain.expert_id_start == 0 &&
                  (drafter_ ? domain.expert_count == drafter_experts && domain.top_k == drafter_top_k
                            : domain.expert_count == 384 && domain.top_k == top_k) &&
                  (colsplit_ || tp4_kernel_ ? domain.owned_expert_start == 0 &&
                                   domain.owned_expert_count == domain.expert_count
                             : (domain.owned_expert_count == domain.expert_count ||
                                (domain.owned_expert_start == begin_ &&
                                 domain.owned_expert_count == native::ep2_experts_per_rank))),
              "V4.1 routed domain ownership is not this rank's");
    require(tp4_kernel_ || ((nvfp4_ || colsplit_ || contract.kernel_id == "deepseek_v41.fp4_routed_expert.v1") &&
                contract.target_sm == "sm_121" &&
                (colsplit_ ? contract.quantization_id == "nvfp4-e2m1-e4m3-group16-w4a4-v1" &&
                                 contract.block_bytes == native::colsplit::slot_bytes &&
                                 contract.workspace_bytes_per_token == 11'149'568
                 : nvfp4_ ? contract.quantization_id == "nvfp4-e2m1-e4m3-group16-w4a4-v1" && contract.block_bytes == 19'910'656 && contract.workspace_bytes_per_token == 11'149'568
                          : contract.quantization_id == "fp4-e2m1-ue8m0-group32-v1" && contract.block_bytes == 18'800'640 && contract.workspace_bytes_per_token == 52'480) &&
                contract.block_alignment == 4096 && contract.supports_routed_launch),
            "V4.1 routed Expert contract differs");
    const std::string kernel(contract.kernel_id), sm(contract.target_sm),
        quantization(contract.quantization_id);
    const mirage::PackageKernelDescriptor legacy_package{
        kernel.c_str(), sm.c_str(), quantization.c_str(), contract.block_bytes,
        contract.workspace_bytes_per_token, expert_views, std::size(expert_views),
        contract.block_alignment, contract.workspace_max_tokens};
    auto package = legacy_package;
    if (nvfp4_) package = mirage::experiments::deepseek_v41::dual_node::nvfp4_package_descriptor({contract.block_bytes, contract.workspace_bytes_per_token, contract.block_alignment, contract.workspace_max_tokens, {0,6'635'528,13'271'056}, {5'898'240,5'898'240,5'898'240}, {737'280,737'280,737'280}});
    if (colsplit_) package = native::nvfp4_colsplit_package_descriptor(contract.workspace_max_tokens);
    if (tp4_kernel_) package = tp4_kernel_->package(rank_, contract.workspace_max_tokens);
    const char* reason{};
    instance_.reset(plugin().create(activation_.get(), &package, &reason));
    require(instance_ != nullptr,
            reason == nullptr ? "V4.1 EP Plugin activation failed" : reason);
    if (colsplit_) collective_timing_.label = "routed_fp32_allgather";
    if (tp4_kernel_) collective_timing_.label = "routed_colsplit4_launch_and_gathers";
    // The routed nodes as the Plugin sees them (owned copies: prepare_windows
    // hands them to PackageRuntime after the borrowed Plan is gone).
    for (const auto& domain : plan.routed_domains) {
      auto node = std::make_unique<OwnedNode>();
      const auto& source = plan.nodes[domain.expert_node];
      const auto tensors = [&](const std::vector<std::size_t>& indices,
                               std::vector<mirage::RuntimeTensorDescriptorV1>& destination) {
        for (const auto index : indices) {
          const auto& spec = plan.buffers[index];
          node->ids.push_back(spec.buffer_id);
          mirage::RuntimeTensorDescriptorV1 tensor{nullptr, spec.bytes, spec.dtype, spec.rank, {}, {}};
          std::copy(spec.shape.begin(), spec.shape.end(), tensor.shape);
          std::copy(spec.element_strides.begin(), spec.element_strides.end(), tensor.element_strides);
          destination.push_back(tensor);
        }
      };
      tensors(source.inputs, node->inputs);
      tensors(source.outputs, node->outputs);
      tensors(source.mutable_state, node->state);
      for (const auto index : source.resident_operands) {
        const auto& spec = plan.resident_operands[index];
        node->ids.push_back(spec.view_id);
        mirage::ResidentOperandDescriptorV1 operand{nullptr, spec.offset, spec.bytes, spec.dtype, spec.rank, {}, {}};
        std::copy(spec.shape.begin(), spec.shape.end(), operand.shape);
        std::copy(spec.element_strides.begin(), spec.element_strides.end(), operand.element_strides);
        node->operands.push_back(operand);
      }
      // The ids vector is complete: its strings no longer move.
      std::size_t id = 0;
      for (auto& tensor : node->inputs) tensor.buffer_id = node->ids[id++].c_str();
      for (auto& tensor : node->outputs) tensor.buffer_id = node->ids[id++].c_str();
      for (auto& tensor : node->state) tensor.buffer_id = node->ids[id++].c_str();
      for (auto& operand : node->operands) operand.view_id = node->ids[id++].c_str();
      node->operation_id = source.operation_id;
      node->kernel_id = source.kernel_id;
      node->target_sm = plan.target_sm;
      node->value = {node->operation_id.c_str(), node->kernel_id.c_str(), node->target_sm.c_str(),
                     source.workspace_bytes, source.workspace_alignment, node->inputs.data(), node->inputs.size(),
                     node->outputs.data(), node->outputs.size(), node->state.data(), node->state.size(),
                     node->operands.data(), node->operands.size()};
      node->domain = {domain.layer_id, domain.expert_id_start, domain.expert_count, domain.top_k};
      nodes_.push_back(std::move(node));
      // M10: the target domains' span nodes (the Windows are prepared later;
      // MIRAGE_V41_SPAN_WINDOWS=0: none, the activation of the serve before M10).
      std::unique_ptr<OwnedNode> span;
      if (tp4_kernel_ != nullptr && domain.layer_id < window_of_layer_.size() && span_windows_enabled())
        span = derive_span_node(*nodes_.back());
      span_nodes_.push_back(std::move(span));
    }
    keys_.reserve(bindings_.size());
    spec_keys_.reserve(12);
    if (planner_ && lookahead_.on) {
      // S1: the paged speculator owns the Planner (previous-only plans inline).
      speculator_ = std::thread([this] { paged_speculator_loop(); });
    } else if (!planner_ && lookahead_.on && lookahead_.cap != 0 && lookahead_.async) {
      speculator_ = std::thread([this] { speculator_loop(); });
    }
  }
  ~OwnerStore() override {
    stop_speculator();
    // Windows (their Leases and Plugin tables) go before the kernel instance
    // and the pool they belong to; the stream is drained by then (ModelRuntime).
    windows_.clear();
    if (status_ != 0) static_cast<void>(cuMemFree(status_));
    if (auto* value = instance_.release()) plugin().destroy(value);
  }

  // TP4 decode without host route reads: one prepared device-routed Window
  // per routed domain (PackageRuntime::prepare_resident_window: the domain's
  // 384 blocks pinned by a Lease for the store's lifetime, the Plugin's table
  // of their addresses). After the pool's prewarm, before Rule H is read:
  // the Leases and tables are the last allocations. A decode step then
  // enqueues every Expert node in stream order (try_dispatch_resident) and
  // complete_step reads the step's device status word once.
  void prepare_windows() {
    require(tp4_kernel_ != nullptr && windows_.empty(), "V4.1 Windows need the TP4 store, prepared once");
    require(pool_->snapshot().prewarm_done, "V4.1 Windows need the completed Expert prewarm");
    cuda(cuMemAlloc(&status_, sizeof(std::uint32_t)), "V4.1 Window status allocation failed");
    cuda(cuMemsetD8(status_, 0, sizeof(std::uint32_t)), "V4.1 Window status clear failed");
    windows_.reserve(nodes_.size());
    for (const auto& node : nodes_) {
      require(node->domain.layer_id < window_of_layer_.size() &&
                  window_of_layer_[node->domain.layer_id] == no_window,
              "V4.1 routed domains are not one per layer");
      windows_.push_back(pool_->prepare_resident_window(node->value, node->domain, window_budget));
      require(!windows_.back().empty(), "V4.1 Window preparation returned no Window");
      window_of_layer_[node->domain.layer_id] = windows_.size() - 1;
    }
  }
  [[nodiscard]] std::size_t window_count() const noexcept { return windows_.size(); }
  [[nodiscard]] std::uint64_t window_dispatches() const noexcept { return window_dispatches_; }
  [[nodiscard]] std::uint64_t span_window_dispatches() const noexcept { return span_window_dispatches_; }
  // Target layers whose span node the Windows serve (M10).
  [[nodiscard]] std::size_t span_node_count() const noexcept {
    std::size_t count = 0;
    for (std::uint32_t layer = 0; layer < window_of_layer_.size(); ++layer) count += span_node(layer) != nullptr ? 1 : 0;
    return count;
  }

  // ---- prefill::SpanWindowPort (M10) ----
  [[nodiscard]] const mirage::ResidentNodeDescriptorV1* span_node(std::uint32_t layer) const noexcept override {
    if (windows_.empty() || layer >= window_of_layer_.size() || window_of_layer_[layer] == no_window) return nullptr;
    const auto& span = span_nodes_[window_of_layer_[layer]];
    return span ? &span->value : nullptr;
  }
  void launch(std::uint32_t layer, const mirage::ResidentLaunchV1& request, void* device_status) override {
    const auto* node = span_node(layer);
    require(node != nullptr && request.descriptor == node && request.tokens >= 1 &&
                request.tokens <= prefill::max_span_rows && device_status != nullptr,
            "V4.1 span Window launch differs from the admitted span node");
    windows_[window_of_layer_[layer]].launch(request, device_status);
    ++span_window_dispatches_;
  }
  // The drafter store (layers 40..42) and its Windows' row count (the Plan's fixed rows).
  [[nodiscard]] bool drafter() const noexcept { return drafter_; }
  [[nodiscard]] std::size_t window_rows() const noexcept { return drafter_ ? rows_ : 1; }

  void begin_step(std::size_t, model::StreamHandle stream, bool) override {
    if (log_) log_->begin_step();
    step_stream_ = stream;
    status_armed_ = false;
    host_dispatched_ = false;
  }
  // Decode (one token) through the layer's Window; anything else (spans, the
  // route log, lookahead, a step before the Windows exist) takes the host
  // route path unchanged. The drafter store's rows are its domains' fixed rows
  // (the Runtime launches the Expert node with tokens = rows = 5): the Window's
  // multi-row path (M3b-moe); any other count falls to the host path, which
  // refuses drafter domains (fail closed).
  [[nodiscard]] bool try_dispatch_resident(std::size_t, const mirage::ResidentLaunchV1& launch,
                                           const mirage::RoutedDomainDescriptorV1& domain,
                                           const std::atomic_bool& cancelled) override {
    const std::size_t window_rows = drafter_ ? rows_ : 1;
    if (windows_.empty() || launch.tokens != window_rows || log_ != nullptr || (lookahead_.on && lookahead_.cap != 0) ||
        domain.layer_id >= window_of_layer_.size() || window_of_layer_[domain.layer_id] == no_window)
      return false;
    const auto index = window_of_layer_[domain.layer_id];
    const auto& expected = nodes_[index]->domain;
    if (expected.expert_id_start != domain.expert_id_start || expected.expert_count != domain.expert_count ||
        expected.top_k != domain.top_k)
      return false;
    require(reinterpret_cast<model::StreamHandle>(launch.stream) == step_stream_ && step_stream_ != 0,
            "V4.1 Window dispatch is not on the step's stream");
    require(!cancelled.load(std::memory_order_acquire), "V4.1 Window dispatch was cancelled");
    const auto stream = reinterpret_cast<CUstream>(launch.stream);
    if (!status_armed_) {
      // Latched before the first enqueue: a failed step keeps its status.
      status_armed_ = true;
      cuda(cuMemsetD8Async(status_, 0, sizeof(std::uint32_t), stream), "V4.1 Window status clear failed");
    }
    windows_[index].launch(launch, reinterpret_cast<void*>(status_));
    ++window_dispatches_;
    return true;
  }

  // MIRAGE_V41_LOOKAHEAD=0|1 (unset: 0; the resident Plugin reads the same
  // switch and computes the lookahead Routers), MIRAGE_V41_LOOKAHEAD_CAP:
  // speculative reads per rank and layer (0..12, default 1),
  // MIRAGE_V41_LOOKAHEAD_ASYNC (0|1, default 1): a speculator thread polls the
  // lookahead and issues the reads, so the decode thread never waits for it
  // (0: the decode thread polls, as in v7g). MIRAGE_V41_LOOKAHEAD_WAIT_US: the
  // longest poll for one layer's lookahead (0..10000; default 1000 async, where
  // a newer layer also ends it, and 100 sync).
  struct LookaheadConfig {
    bool on{};
    std::size_t cap{1};
    bool async{true};
    std::uint32_t wait_us{1000};
    std::size_t k{6};  // candidates per depth, in score order
  };
  static LookaheadConfig lookahead_config() {
    const auto number = [](const char* name, std::uint64_t fallback, std::uint64_t limit) {
      const char* text = std::getenv(name);
      if (text == nullptr || *text == '\0') return fallback;
      const std::string_view value(text);
      std::uint64_t parsed{};
      const auto [end, error] = std::from_chars(value.data(), value.data() + value.size(), parsed);
      require(error == std::errc{} && end == value.data() + value.size() && parsed <= limit,
              std::string(name) + " must be an integer in [0, " + std::to_string(limit) + "]");
      return parsed;
    };
    LookaheadConfig config;
    config.on = number("MIRAGE_V41_LOOKAHEAD", 0, 1) == 1;
    config.cap = static_cast<std::size_t>(number("MIRAGE_V41_LOOKAHEAD_CAP", 1, 12));
    config.async = number("MIRAGE_V41_LOOKAHEAD_ASYNC", 1, 1) == 1;
    // MIRAGE_V41_LOOKAHEAD_K (1..6, default 6): the first K ids of each depth.
    // With MIRAGE_V41_LOOKAHEAD_OWNED=1 use 3 (V10: owned k=3 matches global
    // top-6 within 0.4 ms/token; owned k=6 triples the speculative reads).
    config.k = static_cast<std::size_t>(number("MIRAGE_V41_LOOKAHEAD_K", 6, 6));
    require(config.k >= 1, "MIRAGE_V41_LOOKAHEAD_K must be an integer in [1, 6]");
    config.wait_us = static_cast<std::uint32_t>(
        number("MIRAGE_V41_LOOKAHEAD_WAIT_US", config.async ? 1000 : 100, 10000));
    return config;
  }
  [[nodiscard]] const LookaheadConfig& lookahead() const noexcept { return lookahead_; }
  [[nodiscard]] std::uint64_t lookahead_ready() const noexcept { return lookahead_ready_.load(); }
  [[nodiscard]] std::uint64_t lookahead_late() const noexcept { return lookahead_late_.load(); }
  [[nodiscard]] std::uint64_t lookahead_skipped() const noexcept { return lookahead_skipped_.load(); }

  model::ExpertStoreContract contract() const noexcept override { return local_.contract(); }

  void validate_routed_node(const mirage::ResidentNodeDescriptorV1& node,
                            const mirage::RoutedDomainDescriptorV1& domain) const override {
    local_.validate_routed_node(node, domain);
    const char* reason{};
    require(plugin().validate_node(instance_.get(), &node, &domain, &reason),
            reason == nullptr ? "V4.1 EP routed node rejected" : reason);
    // M10: the domain's span node (the same Window, max_span_rows rows) is
    // admitted together with the Plan's Expert node, while validation is open.
    for (std::size_t index = 0; index < nodes_.size(); ++index) {
      const auto& span = span_nodes_[index];
      if (span == nullptr || nodes_[index]->domain.layer_id != domain.layer_id || node.operation_id == nullptr ||
          std::string_view(nodes_[index]->operation_id) != std::string_view(node.operation_id))
        continue;
      local_.validate_routed_node(span->value, span->domain);
      require(plugin().validate_node(instance_.get(), &span->value, &span->domain, &reason),
              reason == nullptr ? "V4.1 span Window node rejected" : reason);
    }
  }

  // MIRAGE_V41_COLLECTIVE_TIMING=1: GPU time of each decode routed FP32
  // collective (the EP2 all-reduce or the column-split all-gather), including
  // any wait for the peer rank, read one layer later (the runtime drains the
  // stream before the next routed node), so no extra synchronization is
  // added. Prints the mean every 2560 samples.
  struct CollectiveTiming {
    bool on{[] {
      const char* value = std::getenv("MIRAGE_V41_COLLECTIVE_TIMING");
      return value != nullptr && std::string_view(value) == "1";
    }()};
    const char* label{"routed_fp32_allreduce"};
    CUevent begin{}, end{};
    bool pending{};
    double total_ms{}, host_ms{}, call_ms{};
    std::uint64_t samples{}, host_samples{};
    std::chrono::steady_clock::time_point dispatched{}, called{};
    // Host time from routed dispatch entry to the all-reduce call, and of the
    // call itself; together with the GPU interval they locate the wait.
    void entered() { if (on) dispatched = std::chrono::steady_clock::now(); }
    void before(void* stream) {
      if (!on) return;
      if (begin == nullptr && (cuEventCreate(&begin, CU_EVENT_DEFAULT) != CUDA_SUCCESS ||
                               cuEventCreate(&end, CU_EVENT_DEFAULT) != CUDA_SUCCESS)) {
        on = false;
        return;
      }
      if (pending && cuEventQuery(end) == CUDA_SUCCESS) {
        float ms{};
        if (cuEventElapsedTime(&ms, begin, end) == CUDA_SUCCESS) {
          total_ms += ms;
          if (++samples % 2560 == 0)
            std::cerr << "[v41-collective-timing] " << label << " samples=" << samples
                      << " mean_ms=" << total_ms / static_cast<double>(samples)
                      << " host_dispatch_to_call_ms=" << host_ms / static_cast<double>(host_samples)
                      << " host_call_ms=" << call_ms / static_cast<double>(host_samples) << '\n';
        }
      }
      pending = false;
      static_cast<void>(cuEventRecord(begin, static_cast<CUstream>(stream)));
      called = std::chrono::steady_clock::now();
    }
    void after(void* stream, std::size_t tokens) {
      if (!on) return;
      if (tokens == 1) {
        const auto now = std::chrono::steady_clock::now();
        host_ms += std::chrono::duration<double, std::milli>(called - dispatched).count();
        call_ms += std::chrono::duration<double, std::milli>(now - called).count();
        ++host_samples;
      }
      pending = tokens == 1 && cuEventRecord(end, static_cast<CUstream>(stream)) == CUDA_SUCCESS;
    }
  };
  CollectiveTiming collective_timing_;

  void dispatch_routed(std::size_t slot, const model::RoutedDispatch& request,
                       const std::atomic_bool& cancelled) override {
    const auto& launch = request.launch;
    host_dispatched_ = true;
    collective_timing_.entered();
    // The drafter's domains have no host route path (the colsplit4 host entry
    // serves target domains only): a step reaching here ran without its
    // Window (MIRAGE_V41_TP4_WINDOWS=0, a Window not prepared, or another row
    // count than the Plan's fixed rows). Reject before any Lease is acquired.
    require(!drafter_, "V4.1 DSpark drafter routed node has no host route path: its prepared Window is "
                       "required (MIRAGE_V41_TP4_WINDOWS=0 is not supported with MIRAGE_V41_DSPARK=1)");
    require(request.domain != nullptr && launch.descriptor != nullptr &&
                launch.inputs != nullptr && launch.outputs != nullptr && launch.tokens != 0 &&
                request.route_ids.size() == launch.tokens * top_k_ &&
                request.route_ids.size() <= bindings_.size(),
            "V4.1 EP dispatch differs");
    const auto layer = request.domain->layer_id;
    if (log_) {
      log_->dispatch(layer, launch.tokens, request.route_ids);
      log_->capture_input(layer, launch.tokens, launch.inputs[0], launch.stream);
    }
    keys_.clear();
    for (const auto key : request.demand)
      if (owns(key.expert_id)) keys_.push_back(key);
    std::size_t count = 0;
    if (!keys_.empty()) {
      local_.acquire(slot, keys_, cancelled);
      const auto leased = local_.experts(slot);
      require(leased.size() == keys_.size(), "V4.1 EP Lease Set differs from its demand");
      for (std::size_t route = 0; route < request.route_ids.size(); ++route) {
        const auto expert = request.route_ids[route];
        if (!owns(expert)) continue;
        const auto found = std::find_if(leased.begin(), leased.end(), [&](const auto& item) {
          return item.key.layer_id == layer && item.key.expert_id == expert;
        });
        require(found != leased.end(), "V4.1 EP route has no acquired Lease");
        bindings_[count] = {found->key.layer_id, found->key.expert_id, found->page_index,
                            found->generation, found->device_block, found->block_bytes};
        ordinals_[count] = static_cast<std::uint32_t>(route);
        ids_[count] = expert;
        ++count;
      }
    }
    if (tp4_kernel_) {
      // Every route is bound; the launch gathers its own outputs (stream order).
      require(count == request.route_ids.size() && launch.descriptor->resident_operand_count == 6 &&
                  launch.descriptor->output_count == 2 && launch.resident_operands != nullptr,
              "V4.1 TP4 routed node differs (6 shared operands, routed and shared outputs)");
      const native::RoutedColsplitShared shared{
          launch.resident_operands[0], launch.resident_operands[1], launch.resident_operands[2],
          launch.resident_operands[3], launch.resident_operands[4], launch.resident_operands[5],
          launch.outputs[1]};
      const native::RoutedColsplitLaunch split{
          launch.descriptor, request.domain,   bindings_.data(), ordinals_.data(),
          count,             launch.tokens,    launch.inputs[0], launch.inputs[2],
          launch.outputs[0], launch.workspace, request.workspace_bytes, launch.stream, &shared};
      collective_timing_.before(launch.stream);
      require(tp4_kernel_->launch(instance_.get(), split) == mirage::KernelStatusV1::success,
              "V4.1 TP4 colsplit4 launch failed");
      collective_timing_.after(launch.stream, launch.tokens);
    } else if (colsplit_) {
      // owns() admits every id: every route is bound, in route order.
      require(count == request.route_ids.size(), "V4.1 column-split route binding differs");
      const native::RoutedColsplitLaunch split{
          launch.descriptor, request.domain,   bindings_.data(), ordinals_.data(),
          count,             launch.tokens,    launch.inputs[0], launch.inputs[2],
          launch.outputs[0], launch.workspace, request.workspace_bytes, launch.stream};
      require(native::launch_nvfp4_colsplit(instance_.get(), split) ==
                  mirage::KernelStatusV1::success,
              "V4.1 column-split launch failed");
      collective_timing_.before(launch.stream);
      // This rank's 2560 columns of each token row sit at row + 2560 rank:
      // NCCL's in-place all-gather layout (send = recv + rank * count). When the
      // side communicator is wired (MIRAGE_V41_SHARED_SPLIT=1), group every
      // token's gather into one ncclGroup; otherwise one gather per row.
      constexpr std::size_t half = native::colsplit::down_rows;
      auto* partial = static_cast<float*>(launch.outputs[0]);
      if (activation_->side_gather_fp32 != nullptr && launch.tokens > 1) {
        std::array<void*, 16> rows{};
        std::array<std::size_t, 16> counts{};
        for (std::size_t token = 0; token < launch.tokens; ++token) {
          rows[token] = partial + token * hidden;
          counts[token] = half;
        }
        require(activation_->side_gather_fp32(activation_->tensor_parallel_opaque, rows.data(),
                                              counts.data(), launch.tokens, launch.stream),
                "V4.1 routed FP32 all-gather failed");
      } else {
        for (std::size_t token = 0; token < launch.tokens; ++token) {
          float* row = partial + token * hidden;
          require(activation_->all_gather_fp32(activation_->tensor_parallel_opaque,
                                               row + rank_ * half, row, half, launch.stream),
                  "V4.1 routed FP32 all-gather failed");
        }
      }
      collective_timing_.after(launch.stream, launch.tokens);
    } else {
      const native::RoutedOwnerSubsetLaunch owner{
          launch.descriptor, request.domain,     bindings_.data(), ordinals_.data(),
          ids_.data(),       count,              launch.tokens,    rank_,
          launch.inputs[0],  launch.inputs[2],   launch.outputs[0], launch.workspace,
          request.workspace_bytes, launch.stream};
      const auto status = nvfp4_ ? native::launch_nvfp4_owner_subset(instance_.get(), owner)
                                 : native::launch_routed_owner_subset(instance_.get(), owner);
      require(status == mirage::KernelStatusV1::success,
              "V4.1 EP owner-subset launch failed");
      collective_timing_.before(launch.stream);
      require(activation_->all_reduce_fp32(activation_->tensor_parallel_opaque, launch.outputs[0],
                                           launch.outputs[0], launch.tokens * hidden,
                                           launch.stream),
              "V4.1 routed FP32 all-reduce failed");
      collective_timing_.after(launch.stream, launch.tokens);
    }
    ++dispatches_;
    routes_ += count;
    // Decode only, with this layer's experts already enqueued (the GPU is busy):
    // the lookahead Routers' guesses for L+1 and L+2 that this rank owns, in
    // score order, as speculative reads behind every demand read.
    // S1 (paged rank): the Planner's hints, posted here too, i.e. after this
    // layer's demand reads completed: the I/O thread submits speculative reads
    // beside in-flight demand reads (expert_store.cpp io_loop), so posting
    // before acquire would make them share the drive with this layer's misses.
    if (planner_) {
      if (launch.tokens == 1) plan_paged(layer, launch.session_id, launch.position, request.route_ids);
    } else if (lookahead_.on && lookahead_.cap != 0 && launch.tokens == 1) {
      if (lookahead_.async) {
        post(layer, launch.session_id, launch.position);
      } else {
        speculate({launch.session_id, launch.position, layer, true}, [] { return false; });
      }
    }
  }

  void release(std::size_t slot) noexcept override { local_.release(slot); }
  void shutdown() noexcept override {
    stop_speculator();
    local_.shutdown();
  }
  void complete_step(std::size_t) override {
    if (paging_report_steps_ != 0 && ++paging_steps_ % paging_report_steps_ == 0) report_paging();
    if (log_) log_->complete_step();
    if (status_armed_) {
      // The Windows' step (stream already complete): invalid device routes
      // (bit 1) and nonfinite group sums (bit 2) reject it before it commits.
      std::uint32_t observed{};
      cuda(cuMemcpyDtoH(&observed, status_, sizeof(observed)), "V4.1 Window status read failed");
      status_armed_ = false;
      require((observed & 1U) == 0, "V4.1 device-routed Expert dispatch saw an invalid route");
      require(observed == 0, "V4.1 device-routed Expert dispatch produced a nonfinite routed partial");
    }
    if (!host_dispatched_) return;
    // The owner's sticky nonfinite flag replaces its per-layer synchronization:
    // reject the step before ModelRuntime commits it (runtime_ports contract).
    // Column split: the flag covers A and B of this rank's columns, so the two
    // ranks together check exactly what both EP2 owners checked.
    require(!(nvfp4_ || colsplit_) || !native::nvfp4_owner_nonfinite(instance_.get()),
            "V4.1 NVFP4 owner produced a nonfinite routed partial");
    require(!tp4_kernel_ || !tp4_kernel_->nonfinite(instance_.get()),
            "V4.1 TP4 colsplit4 launch produced a nonfinite routed partial");
  }
  // Rank 0's opt-in route log (outlives the runtime; null when off).
  void set_route_log(RouteLog* log) noexcept { log_ = log; }
  // A4: a paged pool's paging line every `steps` completed steps (0: off).
  void set_paging_report(std::uint64_t steps) noexcept { paging_report_steps_ = steps; }

  [[nodiscard]] std::uint64_t dispatches() const noexcept { return dispatches_; }
  [[nodiscard]] std::uint64_t routes() const noexcept { return routes_; }

 private:
  // EP2: this rank's 192 ids; column split: every id (the package holds this
  // rank's column half of all 384 Experts).
  [[nodiscard]] bool owns(std::uint32_t expert) const noexcept {
    return colsplit_ || tp4_kernel_ || (expert >= begin_ && expert - begin_ < native::ep2_experts_per_rank);
  }
  [[nodiscard]] const mirage::RoutedExpertKernelPluginV1& plugin() const noexcept {
    return tp4_kernel_ ? tp4_kernel_->plugin()
           : colsplit_ ? native::nvfp4_colsplit_routed_plugin()
           : nvfp4_  ? native::nvfp4_routed_plugin()
                     : native::routed_plugin();
  }

  struct SpecRequest {
    std::uint64_t session{};
    std::uint64_t position{};
    std::uint32_t layer{};
    bool valid{};
  };

  // The decode thread hands the layer over (the newest replaces an older one
  // the speculator has not taken yet) and goes on launching.
  void post(std::uint32_t layer, std::uint64_t session, std::uint64_t position) {
    {
      const std::lock_guard lock(spec_mutex_);
      if (pending_.valid) ++lookahead_skipped_;
      pending_ = {session, position, layer, true};
      newer_.store(true, std::memory_order_release);
    }
    spec_changed_.notify_one();
  }

  void speculator_loop() noexcept {
    // The lookahead accessor polls CUDA events: keep the rank's context current.
    if (cuCtxSetCurrent(static_cast<CUcontext>(activation_->expected_context)) != CUDA_SUCCESS) return;
    std::unique_lock lock(spec_mutex_);
    for (;;) {
      spec_changed_.wait(lock, [this] { return stop_ || pending_.valid; });
      if (stop_) return;
      const auto request = pending_;
      pending_.valid = false;
      newer_.store(false, std::memory_order_release);
      lock.unlock();
      try {
        speculate(request, [this] { return newer_.load(std::memory_order_acquire); });
      } catch (...) {
        // Speculation is optional: a failed read request never stops serving.
      }
      lock.lock();
    }
  }

  void stop_speculator() noexcept {
    {
      const std::lock_guard lock(spec_mutex_);
      stop_ = true;
    }
    spec_changed_.notify_one();
    if (speculator_.joinable()) speculator_.join();
  }

  // ---- S1: paged decode prefetch (planner_ engaged: a paged TP4 rank) ----
  struct PagedRequest {
    std::uint64_t session{}, position{};
    std::uint32_t layer{};
    std::array<std::uint32_t, prefill::paged_prefetch::top_k> routes{};
  };
  // Layers the speculator may lag behind (more than a token's 40): the oldest
  // is dropped (counted as skipped), never the newest.
  static constexpr std::size_t paged_queue_capacity = 64;

  // The decode thread, after layer `layer`'s launch (one row). With the
  // lookahead Routers the speculator plans (it polls their ids); otherwise
  // (previous-step hints only) the plan is made here: no wait, no poll.
  void plan_paged(std::uint32_t layer, std::uint64_t session, std::uint64_t position,
                  std::span<const std::uint32_t> routes) {
    if (routes.size() != prefill::paged_prefetch::top_k) return;
    if (!lookahead_.on) {
      const auto keys = planner_->plan(session, position, layer, routes, nullptr, true);
      if (!keys.empty()) static_cast<void>(pool_->speculate(keys, lookahead_.cap));
      return;
    }
    PagedRequest request{session, position, layer, {}};
    std::copy(routes.begin(), routes.end(), request.routes.begin());
    {
      const std::lock_guard lock(spec_mutex_);
      if (paged_count_ == paged_queue_capacity) {
        paged_head_ = (paged_head_ + 1) % paged_queue_capacity;
        --paged_count_;
        ++lookahead_skipped_;
      }
      paged_queue_[(paged_head_ + paged_count_) % paged_queue_capacity] = request;
      ++paged_count_;
      newer_.store(true, std::memory_order_release);
    }
    spec_changed_.notify_one();
  }

  // Takes every queued layer: the older ones are only recorded (their routes
  // feed the scores and the previous-step hints), the newest is planned with
  // its lookahead ids, polled for up to wait_us or until a newer layer arrives.
  void paged_speculator_loop() noexcept {
    if (cuCtxSetCurrent(static_cast<CUcontext>(activation_->expected_context)) != CUDA_SUCCESS) return;
    std::array<PagedRequest, paged_queue_capacity> batch{};
    std::unique_lock lock(spec_mutex_);
    for (;;) {
      spec_changed_.wait(lock, [this] { return stop_ || paged_count_ != 0; });
      if (stop_) return;
      const auto count = paged_count_;
      for (std::size_t index = 0; index < count; ++index)
        batch[index] = paged_queue_[(paged_head_ + index) % paged_queue_capacity];
      paged_head_ = (paged_head_ + count) % paged_queue_capacity;
      paged_count_ = 0;
      newer_.store(false, std::memory_order_release);
      lock.unlock();
      try {
        for (std::size_t index = 0; index < count; ++index) {
          const auto& request = batch[index];
          if (index + 1 != count) {
            ++lookahead_skipped_;
            static_cast<void>(planner_->plan(request.session, request.position, request.layer, request.routes,
                                             nullptr, false));
            continue;
          }
          std::array<std::int32_t, prefill::paged_prefetch::lookahead_ids> ids{};
          bool ready = false;
          const auto deadline = std::chrono::steady_clock::now() + std::chrono::microseconds(lookahead_.wait_us);
          for (;;) {
            ready = native::lookahead_ids(activation_.get(), request.session, request.position, request.layer,
                                          ids.data(), 0);
            if (ready || newer_.load(std::memory_order_acquire) || std::chrono::steady_clock::now() >= deadline)
              break;
            // ~10 us between queries: no sleep (wake-up latency), no lock hammering.
            const auto resume = std::chrono::steady_clock::now() + std::chrono::microseconds(10);
            while (std::chrono::steady_clock::now() < resume) {
            }
          }
          ++(ready ? lookahead_ready_ : lookahead_late_);
          const auto keys = planner_->plan(request.session, request.position, request.layer, request.routes,
                                           ready ? ids.data() : nullptr, true);
          if (!keys.empty()) static_cast<void>(pool_->speculate(keys, lookahead_.cap));
        }
      } catch (...) {
        // Speculation is optional: a failed read request never stops serving.
      }
      lock.lock();
    }
  }

  // This layer's lookahead (L+1 by score, then L+2), polled for up to wait_us
  // or until `abandon` (a newer layer arrived). Not ready: the previous
  // layer's L+2 guesses (finished by now), which target the same next layer,
  // only less accurately.
  template <typename Abandon>
  void speculate(const SpecRequest& request, Abandon abandon) {
    constexpr std::uint32_t layers = 40;
    const auto layer = request.layer;
    if (layer + 1 >= layers || !selected_domains_[layer] || !selected_domains_[layer+1]) return;  // the last layer has nothing ahead
    std::array<std::int32_t, 12> ids{};
    spec_keys_.clear();
    const auto add = [this](std::uint32_t target, std::span<const std::int32_t> experts) {
      if(target>=selected_domains_.size() || !selected_domains_[target]) return;
      for (const auto expert : experts.first(lookahead_.k)) {
        if (expert < 0 || !owns(static_cast<std::uint32_t>(expert))) continue;
        spec_keys_.push_back({target, static_cast<std::uint32_t>(expert)});
      }
    };
    bool ready = false;
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::microseconds(lookahead_.wait_us);
    for (;;) {
      ready = native::lookahead_ids(activation_.get(), request.session, request.position, layer,
                                    ids.data(), 0);
      if (ready || abandon() || std::chrono::steady_clock::now() >= deadline) break;
      // ~10 us between queries: no sleep (wake-up latency), no lock hammering.
      const auto resume = std::chrono::steady_clock::now() + std::chrono::microseconds(10);
      while (std::chrono::steady_clock::now() < resume) {
      }
    }
    if (ready) {
      ++lookahead_ready_;
      add(layer + 1, std::span<const std::int32_t>(ids.data(), 6));
      add(layer + 2, std::span<const std::int32_t>(ids.data() + 6, 6));
    } else {
      ++lookahead_late_;  // not ready in time (or the first token)
      if (layer == 0 || !selected_domains_[layer-1] || !native::lookahead_ids(activation_.get(), request.session,
                                               request.position, layer - 1, ids.data(), 0)) {
        return;
      }
      add(layer + 1, std::span<const std::int32_t>(ids.data() + 6, 6));
    }
    if (!spec_keys_.empty()) static_cast<void>(pool_->speculate(spec_keys_, lookahead_.cap));
  }

  // A4: one stderr line of the pool's paging counters since the previous one.
  void report_paging() noexcept {
    try {
      const auto now = pool_->snapshot().counters;
      std::cerr << prefill::paged_experts::paging_line(rank_, paging_report_steps_, now, paging_last_) << std::endl;
      if (planner_) {  // S1: recall of the hints and the speculative reads since the previous line
        const auto tally = prefill::paged_prefetch::snapshot(planner_->tally());
        std::cerr << prefill::paged_prefetch::prefetch_line(rank_, tally, prefetch_last_, now, paging_last_)
                  << std::endl;
        prefetch_last_ = tally;
      }
      paging_last_ = now;
    } catch (...) {
      // Reporting is optional: never fail a step over it.
    }
  }

  mirage::PackageRuntime* pool_{};  // owned by local_; declared first to capture it
  model::PackageRuntimeExpertStore local_;
  std::uint64_t paging_report_steps_{}, paging_steps_{};
  mirage::ExpertStoreCounters paging_last_{};
  // S1: a paged rank's decode prefetch (engaged only when its policy can read);
  // the speculator thread's alone when the lookahead Routers run, else the decode thread's.
  std::optional<prefill::paged_prefetch::Planner> planner_;
  prefill::paged_prefetch::TallySnapshot prefetch_last_{};
  std::array<PagedRequest, paged_queue_capacity> paged_queue_{};  // guarded by spec_mutex_
  std::size_t paged_head_{}, paged_count_{};
  std::shared_ptr<const native::ActivationInput> activation_;
  LookaheadConfig lookahead_;
  std::array<bool, routed_layers> selected_domains_{};
  // The domain shape of this store (set in the constructor, before any use):
  // drafter_ = layers 40..42 / 128 / top-3 with fixed rows rows_; else the
  // target's 384 / top-6 (rows_ = 0: the step's tokens).
  bool drafter_{};
  std::size_t top_k_{top_k};
  std::size_t rows_{0};
  std::vector<mirage::ExpertKey> spec_keys_;  // the speculating thread's only
  std::atomic<std::uint64_t> lookahead_ready_{}, lookahead_late_{}, lookahead_skipped_{};
  std::mutex spec_mutex_;
  std::condition_variable spec_changed_;
  SpecRequest pending_{};
  std::atomic<bool> newer_{false};
  bool stop_{false};
  std::thread speculator_;
  std::uint32_t rank_{}, begin_{};
  bool nvfp4_{}, colsplit_{};
  const Tp4ExpertKernel* tp4_kernel_{};  // world 4 only
  std::unique_ptr<void, mirage::DestroyRoutedKernelV1> instance_{nullptr,
    noop_destroy};
  std::array<mirage::RoutedExpertBindingV1, 16 * top_k> bindings_{};
  std::array<std::uint32_t, 16 * top_k> ordinals_{}, ids_{};
  std::vector<mirage::ExpertKey> keys_;
  std::uint64_t dispatches_{}, routes_{};
  RouteLog* log_{};
  // Prepared Windows (prepare_windows): the routed nodes' owned descriptors,
  // one Window per domain, the layer -> Window index map, the step's status.
  struct OwnedNode final {
    std::vector<std::string> ids;
    std::string operation_id, kernel_id, target_sm;
    std::vector<mirage::RuntimeTensorDescriptorV1> inputs, outputs, state;
    std::vector<mirage::ResidentOperandDescriptorV1> operands;
    mirage::ResidentNodeDescriptorV1 value{};
    mirage::RoutedDomainDescriptorV1 domain{};
  };
  static constexpr std::size_t no_window = std::numeric_limits<std::size_t>::max();
  // Per Window: PackageRuntime's owner + 384 keys/bindings (~22 KB) and the
  // Plugin's bound (its host owner; the 3 KB address table is device memory).
  static constexpr std::size_t window_budget = 256U * 1024U;
  // M10: the span node of a target domain from the Plan's Expert node: the
  // ports' row dimension scaled from the node's capacity to max_span_rows
  // (bytes with it), the workspace likewise, its own operation and buffer ids
  // (suffix ".m10span"), the operands (Resident view ids) and domain unchanged.
  static std::unique_ptr<OwnedNode> derive_span_node(const OwnedNode& source) {
    constexpr std::string_view suffix = ".m10span";
    auto span = std::make_unique<OwnedNode>();
    const auto capacity = source.inputs.empty() || source.inputs[0].rank < 1 ? 0 : source.inputs[0].shape[0];
    require(capacity >= 1 && static_cast<std::size_t>(capacity) <= prefill::max_span_rows &&
                source.value.workspace_bytes % static_cast<std::size_t>(capacity) == 0,
            "V4.1 span Window node needs a row-capacity Expert node");
    const auto rows = static_cast<std::int64_t>(prefill::max_span_rows);
    const auto scale = [&](const mirage::RuntimeTensorDescriptorV1& tensor) {
      require(tensor.rank >= 1 && tensor.shape[0] == capacity && tensor.bytes % static_cast<std::size_t>(capacity) == 0,
              "V4.1 span Window node port is not row-major by capacity");
      auto scaled = tensor;
      scaled.shape[0] = rows;
      scaled.bytes = tensor.bytes / static_cast<std::size_t>(capacity) * static_cast<std::size_t>(rows);
      return scaled;
    };
    const std::size_t ports = source.inputs.size() + source.outputs.size() + source.state.size();
    require(source.ids.size() == ports + source.operands.size(), "V4.1 span Window node ids differ");
    for (std::size_t id = 0; id < source.ids.size(); ++id)
      span->ids.push_back(id < ports ? source.ids[id] + std::string(suffix) : source.ids[id]);
    for (const auto& tensor : source.inputs) span->inputs.push_back(scale(tensor));
    for (const auto& tensor : source.outputs) span->outputs.push_back(scale(tensor));
    for (const auto& tensor : source.state) span->state.push_back(scale(tensor));
    span->operands = source.operands;
    std::size_t id = 0;
    for (auto& tensor : span->inputs) tensor.buffer_id = span->ids[id++].c_str();
    for (auto& tensor : span->outputs) tensor.buffer_id = span->ids[id++].c_str();
    for (auto& tensor : span->state) tensor.buffer_id = span->ids[id++].c_str();
    for (auto& operand : span->operands) operand.view_id = span->ids[id++].c_str();
    span->operation_id = source.operation_id + std::string(suffix);
    span->kernel_id = source.kernel_id;
    span->target_sm = source.target_sm;
    span->value = {span->operation_id.c_str(), span->kernel_id.c_str(), span->target_sm.c_str(),
                   source.value.workspace_bytes / static_cast<std::size_t>(capacity) * static_cast<std::size_t>(rows),
                   source.value.workspace_alignment, span->inputs.data(), span->inputs.size(),
                   span->outputs.data(), span->outputs.size(), span->state.data(), span->state.size(),
                   span->operands.data(), span->operands.size()};
    span->domain = source.domain;
    return span;
  }
  std::vector<std::unique_ptr<OwnedNode>> nodes_;
  std::vector<std::unique_ptr<OwnedNode>> span_nodes_;  // M10: one per nodes_ entry (null: none)
  std::uint64_t span_window_dispatches_{};
  std::vector<mirage::ResidentExpertWindow> windows_;
  std::array<std::size_t, routed_layers> window_of_layer_ = [] {
    std::array<std::size_t, routed_layers> table{};
    table.fill(no_window);
    return table;
  }();
  CUdeviceptr status_{};
  model::StreamHandle step_stream_{};
  bool status_armed_{}, host_dispatched_{true};
  std::uint64_t window_dispatches_{};
};

// ---- one rank ----------------------------------------------------------------
struct Collectives final {
  void* opaque{};
  bool (*all_reduce_bf16)(void*, const void*, void*, std::size_t, void*) noexcept{};
  bool (*all_reduce_fp32)(void*, const void*, void*, std::size_t, void*) noexcept{};
  bool (*all_gather_fp32)(void*, const void*, void*, std::size_t, void*) noexcept{};
  bool (*side_gather_fp32)(void*, void* const*, const std::size_t*, std::size_t,
                           void*) noexcept{};
  // Mirrors Spmd/LoopbackCollective::world() (2 or 4).
  std::uint32_t world{2};
  // Root-to-all bytes (SpmdCollective::broadcast; nullptr in loopback).
  bool (*broadcast)(void*, const void*, void*, std::size_t, std::uint32_t, void*) noexcept{};
};

struct Rank final {
  std::uint32_t rank{};
  std::shared_ptr<Context> context;
  std::shared_ptr<gpu::CudaExecutionPlatform> platform;
  std::shared_ptr<native::ActivationInput> activation;
  mirage::KernelRegistry registry;
  mirage::PackageRuntime* pool{};
  // The Engram row service's NVMe pressure target: the pool once activated,
  // null before and while the runtime (and its pool) is destroyed.
  std::atomic<mirage::PackageRuntime*> pressure_pool{nullptr};
  // Declared before the store and runtime, which write into it.
  std::unique_ptr<RouteLog> route_log;
  std::optional<prefill::AdmittedPipelineRank> pipeline_admission;
  std::shared_ptr<OwnerStore> store;
  std::unique_ptr<model::ModelRuntime> runtime;
  // MIRAGE_V41_DSPARK=1 (world 4): the DSpark drafter, a second ModelRuntime
  // borrowing the target's vocab quarters. Declared after the target runtime,
  // so it is destroyed first (its shared operands also retain the image owner).
  // Its own Expert pool and OwnerStore (layers 40..42, M9a) go with it: the
  // store (and its Windows) outlives the drafter runtime as the target's does.
  mirage::PackageRuntime* drafter_pool{};
  std::shared_ptr<OwnerStore> drafter_store;
  std::unique_ptr<dspark::DsparkDrafter> drafter;
  // M9a: the drafter's measured footprint (MemAvailable before activation minus
  // after its Windows are prepared; 0 when off) against the M5 reserve.
  std::uint64_t drafter_footprint_bytes{};
  std::optional<TargetManifestV1> target_manifest;
  // World 4: the admitted TP group target (target_manifest stays empty).
  std::optional<prefill::TpGroupTarget> group_target;
  // World 4: this rank's admitted Rule H (A4: full or paged Expert residency, prewarm).
  std::optional<prefill::TpGroupRankBudget> group_budget;
  // S1: a paged rank's decode prefetch policy (empty: full residency, or not world 4).
  std::optional<prefill::paged_prefetch::Config> paged_prefetch;

  // Releases the runtime (and its pool) after the Engram row service lost its
  // pressure target; the drafter (which borrows the target's bytes) first.
  void shutdown() {
    pressure_pool.store(nullptr);
    drafter.reset();
    runtime.reset();
  }
  ~Rank() { shutdown(); }
};

// Device placement of a verified Resident image (the target's and, with
// MIRAGE_V41_DSPARK=1, the drafter's): a byte-identical copy in device memory,
// the mapped source released afterwards; `device_budget` is the profile's
// resident_device_image term for that image.
model::ResidentImageFactory device_resident_image_factory(std::shared_ptr<Context> context,
                                                          const std::size_t device_budget,
                                                          const std::uint32_t rank, const char* label) {
  model::ResidentImageFactory factory;
  factory.additional_allocation_bytes = device_budget;
  factory.release_source_after_placement = true;
  factory.activate = [context, device_budget, rank, label](std::span<const std::byte> bytes,
                                                           std::size_t alignment) {
    CUcontext current{};
    require(cuCtxGetCurrent(&current) == CUDA_SUCCESS && current == context->context,
            "V4.1 device Resident placement requires the owned context");
    require(alignment != 0 && (alignment & (alignment - 1)) == 0 &&
                bytes.size() <= device_budget - alignment,
            "V4.1 device Resident image exceeds its budget");
    auto owner = std::make_shared<DeviceResidentImage>();
    owner->context = context;
    cuda(cuMemAlloc(&owner->base, bytes.size() + alignment - 1),
         "device Resident allocation failed");
    const auto address =
        (owner->base + alignment - 1) & ~static_cast<CUdeviceptr>(alignment - 1);
    cuda(cuMemcpyHtoD(address, bytes.data(), bytes.size()), "device Resident upload failed");
    std::vector<std::byte> observed(64ULL << 20);
    for (std::size_t offset = 0; offset < bytes.size(); offset += observed.size()) {
      const auto count = std::min(observed.size(), bytes.size() - offset);
      cuda(cuMemcpyDtoH(observed.data(), address + offset, count),
           "device Resident readback failed");
      require(std::memcmp(observed.data(), bytes.data() + offset, count) == 0,
              "V4.1 device Resident copy differs");
    }
    std::cerr << "V4.1 rank " << rank << ' ' << label << " Resident image placed in device memory: "
              << bytes.size() << " bytes, read back byte-identical\n";
    return model::ResidentImage{reinterpret_cast<const void*>(address), bytes.size(), owner};
  };
  return factory;
}

// The drafter's copies between the host and its session buffers (DsparkDrafter):
// synchronous driver copies, each fenced by cuCtxSynchronize so the next run()
// on the drafter's (non-blocking) session stream reads the bytes: a pageable
// host upload returns once staged, not landed (the serve's session_step fences
// its token upload the same way; knowledge: the pageable upload race).
dspark::DeviceCopy cuda_device_copy() noexcept {
  dspark::DeviceCopy copy;
  copy.to_device = [](void*, void* device, const void* host, std::size_t bytes) noexcept {
    return cuMemcpyHtoD(reinterpret_cast<CUdeviceptr>(device), host, bytes) == CUDA_SUCCESS &&
           cuCtxSynchronize() == CUDA_SUCCESS;
  };
  copy.to_host = [](void*, void* host, const void* device, std::size_t bytes) noexcept {
    return cuMemcpyDtoH(host, reinterpret_cast<CUdeviceptr>(device), bytes) == CUDA_SUCCESS;
  };
  copy.device_to_device = [](void*, void* destination, const void* source, std::size_t bytes) noexcept {
    return cuMemcpyDtoD(reinterpret_cast<CUdeviceptr>(destination), reinterpret_cast<CUdeviceptr>(source),
                        bytes) == CUDA_SUCCESS &&
           cuCtxSynchronize() == CUDA_SUCCESS;
  };
  return copy;
}

// The DSpark drafter's Expert pool: 3 layers x 128 colsplit4 blocks (M2).
constexpr std::uint64_t dspark_expert_blocks = 3 * 128;

// The Plan's public outputs: the three head ports, plus main_hidden at TP4.
std::size_t session_outputs(const Rank& rank) {
  return rank.activation != nullptr && rank.activation->tensor_parallel_world == tp4::world ? 4 : 3;
}

std::unique_ptr<Rank> activate_resources(std::uint32_t rank, const fs::path& manifest,
                                    std::shared_ptr<Context> context,
                                    const Collectives& collectives, bool serving,
                                    const std::optional<TargetManifestV1>* bootstrap_target,
                                    const prefill::AdmittedPipelineRank* pipeline,
                                    const prefill::TpGroupTarget* group = nullptr) {
  // World 4 serves only an admitted TP group target; world 2 never does.
  require((collectives.world == tp4::world) == (group != nullptr) && !(group && pipeline),
          "V4.1 world " + std::to_string(collectives.world) +
              (group ? " cannot serve a TP group target" : " requires a TP group target (MIRAGE_TARGET_MANIFEST)"));
  std::optional<TargetManifestV1> target_manifest;
  if (bootstrap_target != nullptr) target_manifest=*bootstrap_target;
  else if (const char* target = pipeline?nullptr:std::getenv("MIRAGE_TARGET_MANIFEST"); target != nullptr && *target != '\0')
    target_manifest = read_target_manifest(target);
  if (!pipeline && !target_manifest && prefill::expert_backend_from_environment(std::getenv("MIRAGE_V41_EXPERT_BACKEND")) ==
           mirage::backends::deepseek_v41_ffn::V41ExpertBackend::nvfp4_v1)
    throw std::runtime_error("NVFP4 requires a validated MIRAGE_TARGET_MANIFEST");
  // Module A2: a TP4 group pipeline stage holds the lane scratch of its layers only.
  const bool group_stage = group != nullptr && group->pipelined();
  const auto bank_config = pipeline ? prefill::pipeline_bank_config(*pipeline) :
      serving ? (group_stage ? prefill::resident_config(manifest, group->pipeline.layer_begin, group->pipeline.layer_end)
                             : prefill::resident_config(manifest))
              : model::ConversationStateConfig{};
  auto result = std::make_unique<Rank>();
  result->rank = rank;
  if(pipeline) result->pipeline_admission=*pipeline;
  result->target_manifest = target_manifest;
  if (group) result->group_target = *group;
  result->context = context;
  result->platform =
      std::make_shared<gpu::CudaExecutionPlatform>(gpu::make_cuda_runtime_api());
  result->activation = std::make_shared<native::ActivationInput>();
  auto& activation = *result->activation;
  activation.expected_context = context->context;
  activation.context_owner = context;
  activation.tensor_parallel_opaque = collectives.opaque;
  activation.all_reduce_bf16 = collectives.all_reduce_bf16;
  activation.all_reduce_fp32 = collectives.all_reduce_fp32;
  activation.all_gather_fp32 = collectives.all_gather_fp32;
  activation.side_gather_fp32 = collectives.side_gather_fp32;
  activation.tensor_parallel_rank = rank;
  activation.tensor_parallel_world = collectives.world;
  // V2 coupled drafts (MIRAGE_V41_DSPARK_COUPLED=1): the sampling channel the
  // drafter bridge writes around each draft step (the plugin's markov.i read it).
  if (prefill::dspark_coupled_from_environment())
    activation.dspark_sampling = std::make_shared<native::DsparkSampling>();
  // D2: the shared head's channel (filled by binding_inputs once the drafter's
  // BF16 quarter is bound; empty: the cuBLAS decode head).
  if (collectives.world == 4 && head_shared_from_environment())
    activation.shared_head = std::make_shared<native::SharedHead>();
  if (!pipeline && rank == 0) result->route_log = RouteLog::from_env();
  const auto facts = package_facts(manifest);
  if (target_manifest) {
    const auto& target = *target_manifest;
    // Composition admission separately authenticates the immutable source and
    // the current (possibly patched) logical model identity.
    require((target.architecture_profile == "deepseek-v41-flash-1017-mxfp4-sm121a-v1" ||
             (facts.model_id == target.model_id && facts.source_revision == target.source_revision)) && facts.kernel_id == target.kernel_id &&
                facts.target_sm == target.target_sm && facts.quantization_id == target.quantization_id &&
                facts.layout_sha256 == target.layout_sha256 && facts.build_id == target.build_id &&
                facts.package_sha256 == target.package_sha256.at(rank) &&
                facts.activation_sha256 == target.activation_sha256.at(rank),
            "package or activation provenance differs from TargetManifestV1");
  }
  const auto register_plugins=[&](prefill::V41AttentionProfile attention) {
    activation.attention_profile=attention;
    result->registry.register_resident_plugin(native::resident_plugin(), result->activation);
    if (group) {  // the colsplit4 kernel only: no EP2/colsplit2 fallback at world 4
      result->registry.register_routed_expert_plugin(require_tp4_expert_kernel(group->kernel_id).plugin(),
                                                     result->activation);
      return;
    }
    result->registry.register_routed_expert_plugin(native::routed_plugin(), result->activation);
    result->registry.register_routed_expert_plugin(native::nvfp4_routed_plugin(), result->activation);
    result->registry.register_routed_expert_plugin(native::nvfp4_colsplit_routed_plugin(), result->activation);
  };
  if(pipeline) {
    pipeline->verify_unchanged();
    activation.lookahead_enabled=pipeline->activation().profile.at("scheduling").at("lookahead").get<bool>();
    register_plugins(pipeline->attention_profile);
  } else if (group) {
    // Every rank holds rows of all 384 Experts: no lookahead reads.
    activation.lookahead_enabled = false;
    result->group_budget = prefill::admit_tp_group_rank(manifest, *group, rank, prefill::host_mem_total_bytes(),
                                                        register_plugins);
    // S1: a paged pool prefetches the next layers' Experts; the resident
    // Plugin's lookahead Routers (created at activation, below) supply the
    // hints. Hints only: the real Router's routes drive every launch.
    if (!result->group_budget->full_expert_residency) {
      result->paged_prefetch = prefill::paged_prefetch::config_from_environment();
      activation.lookahead_enabled = result->paged_prefetch->lookahead_routers();
    }
  } else prefill::admit_rank_execution(manifest,target_manifest,rank,
      std::getenv("MIRAGE_V41_EXPERT_BACKEND"),register_plugins);
  auto* raw = result.get();
  const model::ExpertStoreFactory factory{
      OwnerStore::additional_allocation_reserve,
      [raw](std::unique_ptr<mirage::PackageRuntime> value, const model::PlanSpec& plan,
            std::size_t index) -> std::shared_ptr<model::ExpertStorePort> {
        require(index == 0 && raw->pool == nullptr, "V4.1 requires one routed Expert pool");
        raw->pool = value.get();
        raw->store = std::make_shared<OwnerStore>(std::move(value), plan, raw->activation, raw->paged_prefetch);
        raw->store->set_route_log(raw->route_log.get());
        return raw->store;
      }};
  // Rank 0 reads every Engram row (P1) through the row service (V9), whose
  // host memory is the Rule-H engram_row_cache term reserved here against the
  // Activation ceiling; a Package that binds the row stores on rank 1 too (a
  // central Package run rank-locally) leaves them unused there.
  std::optional<EngramHashHost> hash;
  const bool engram_owner=rank==0 && (!pipeline || pipeline->spec.stage==0) && (!group_stage || group->pipeline.stage==0);
  if (engram_owner && facts.artifacts) hash = engram_hash_host(manifest);
  const model::ModelArtifactFactory artifact_factory{
      engram_owner ? engram_row_cache_bytes : 0,
      [raw, &hash](std::span<const model::BoundModelArtifact> artifacts) {
        if (raw->rank != 0 || (raw->pipeline_admission && raw->pipeline_admission->spec.stage!=0) ||
            (raw->group_target && raw->group_target->pipeline.stage != 0)) return;
        const auto& group_target = raw->group_target;
        const auto expected_model = group_target ? std::string_view(group_target->model_id) : raw->pipeline_admission ? std::string_view(raw->pipeline_admission->activation().source_model_id) : raw->target_manifest ? std::string_view(raw->target_manifest->model_id) : std::string_view(model_id);
        const auto expected_revision = group_target ? std::string_view(group_target->source_revision) : raw->pipeline_admission ? std::string_view(raw->pipeline_admission->activation().source_revision) : raw->target_manifest ? std::string_view(raw->target_manifest->source_revision) : std::string_view("dba1be0a40aa45a94ad051997016db3960a90277");
        // TargetManifestV1 validates the immutable NVFP4 source identity above.
        const std::string expected_source_layout = group_target ? group_target->source_layout_sha256 : raw->pipeline_admission ? raw->pipeline_admission->activation().source_layout_sha256 : raw->target_manifest && raw->target_manifest->schema_version == 3
            ? *raw->target_manifest->source_layout_sha256 : raw->target_manifest
            ? "9012923e7790b530f55b80917f76652aca9c43e5eb23fa9c5a593830cb4870c5"
            : "e5ac58cfa405c414404f6109b2cee84fa1ce7a7d65b089d9e450854066128c6b";
        bind_engram_tables(artifacts, *raw->activation, expected_model, expected_revision,
                           expected_source_layout);
        raw->activation->engram_rows =
            open_engram_rows(raw->activation->engram_tables, *hash, &raw->pressure_pool);
      }};
  // round_up(resident + 2 MiB alignment slack, 1 MiB): the budget's
  // resident_device_image term.
  const std::size_t device_budget =
      (facts.resident_bytes + (2ULL << 20) + (1ULL << 20) - 1) & ~((1ULL << 20) - 1);
  // The TP4 profile budgets the device image (resident_device_image).
  const bool device_resident = pipeline || group || std::getenv("MIRAGE_V41_RESIDENT_DEVICE_COPY") != nullptr;
  const model::ResidentImageFactory resident_factory =
      device_resident ? device_resident_image_factory(context, device_budget, rank, "target")
                      : model::ResidentImageFactory{};
  const auto started = Clock::now();
  result->runtime = model::activate_model_package(
      manifest, result->registry, result->platform, &factory,
      device_resident ? &resident_factory : nullptr,
      facts.artifacts ? &artifact_factory : nullptr, bank_config);
  if(pipeline) pipeline->verify_unchanged();
  require(result->pool != nullptr && result->store != nullptr,
          "V4.1 routed Expert pool was not activated");
  // Each layer's shared expert (replicated, no collectives, independent of the
  // routed Experts until ffn_finish) runs on a side stream alongside the
  // routed dispatch and its FP32 all-reduce. MIRAGE_V41_SIDE_FORKS=0 keeps the
  // Plan's serial order (same bits either way).
  if (const char* forks = std::getenv("MIRAGE_V41_SIDE_FORKS");
      pipeline || forks == nullptr || std::string_view(forks) != "0") {
    const std::array<std::string, 1> side_kernels{"deepseek_v41.fp8_shared_expert.v1"};
    const auto forked = result->runtime->enable_side_forks(side_kernels);
    std::cerr << "V4.1 rank " << rank << " side forks: " << forked
              << " shared-expert nodes alongside the routed dispatch" << std::endl;
  }
  result->pressure_pool.store(result->pool);
  // MIRAGE_V41_EVICT=lru|lfu (unset: lru) and MIRAGE_V41_LFU_HALF_LIFE (decode
  // tokens, default 128): the Expert cache's eviction (V10: decayed LFU -7%
  // misses at no read cost). S1: a paged TP4 pool defaults to lfu with
  // MIRAGE_V41_PREFILL_LFU=1 (paged_prefetch.hpp); a full pool never evicts and
  // reads the switches exactly as before.
  const bool paged_pool = group && !result->group_budget->full_expert_residency;
  const char* evict_text = prefill::paged_prefetch::eviction_switch(paged_pool, std::getenv("MIRAGE_V41_EVICT"));
  const std::string_view evict = evict_text != nullptr ? evict_text : "";
  require(evict.empty() || evict == "lru" || evict == "lfu", "MIRAGE_V41_EVICT must be lru or lfu");
  double half_life = 128.0;
  if (const char* text = std::getenv("MIRAGE_V41_LFU_HALF_LIFE"); text != nullptr && *text != '\0') {
    char* end = nullptr;
    half_life = std::strtod(text, &end);
    require(end != text && *end == '\0' && half_life >= 1.0 && half_life <= 1e6,
            "MIRAGE_V41_LFU_HALF_LIFE must be a number of decode tokens in [1, 1e6]");
  }
  const bool lfu = evict == "lfu";
  result->pool->set_eviction(lfu ? mirage::ExpertEviction::lfu : mirage::ExpertEviction::lru,
                             half_life);
  // MIRAGE_V41_PREFILL_LFU=s (unset: 0; recommended 1 with MIRAGE_V41_EVICT=lfu):
  // a prefill hit on a cache-resident Block adds s decode accesses to its LFU
  // score, once per key and layer pass (V7 M3 on the int11 trace: -17% prefill
  // misses on on-demand turns and -6% decode misses; no admission).
  double prefill_lfu = 0.0;
  if (const char* text = prefill::paged_prefetch::prefill_lfu_switch(paged_pool, std::getenv("MIRAGE_V41_PREFILL_LFU"));
      text != nullptr && *text != '\0') {
    char* end = nullptr;
    prefill_lfu = std::strtod(text, &end);
    require(end != text && *end == '\0' && prefill_lfu >= 0.0 && prefill_lfu <= 64.0,
            "MIRAGE_V41_PREFILL_LFU must be a number in [0, 64]");
  }
  result->pool->set_prefill_lfu(prefill_lfu);
  // MIRAGE_V41_SPEC_CHUNKS=1..16 (unset: 1): speculative reads in that many
  // sequential parts, each behind demand again (a miss shares the drive with
  // one part, not a whole Block).
  std::uint64_t spec_chunks = 1;
  if (const char* text = std::getenv("MIRAGE_V41_SPEC_CHUNKS"); text != nullptr && *text != '\0') {
    const std::string_view value(text);
    const auto [end, error] = std::from_chars(value.data(), value.data() + value.size(), spec_chunks);
    require(error == std::errc{} && end == value.data() + value.size() && spec_chunks >= 1 &&
                spec_chunks <= 16,
            "MIRAGE_V41_SPEC_CHUNKS must be an integer in [1, 16]");
  }
  result->pool->set_speculation_chunks(static_cast<std::size_t>(spec_chunks));
  // A planned prewarm (adaptive full residency) completes before readiness.
  // wait_prewarm() also returns when the cache fills early, so the snapshot
  // must show every planned Block read and ready, with no failed read. TP4
  // plans every colsplit4 block of its stage (15,360 for the whole model),
  // a paged pool (A4) its admitted prewarm.
  if (group) {
    const auto blocks = prefill::paged_experts::expected_prewarm(*result->group_budget);
    require(result->pool->snapshot().prewarm_planned == blocks,
            "V4.1 TP4 requires the admitted Expert prewarm (" + std::to_string(blocks) + " blocks), planned " +
                std::to_string(result->pool->snapshot().prewarm_planned));
  }
  if (const auto planned = result->pool->snapshot().prewarm_planned; planned != 0) {
    const auto prewarm_started = Clock::now();
    result->pool->wait_prewarm();
    const auto done = result->pool->snapshot();
    const double seconds = std::chrono::duration<double>(Clock::now() - prewarm_started).count();
    const double gib = static_cast<double>(done.counters.prewarm_bytes) / double(1ULL << 30);
    require(done.prewarm_done && done.activation_prewarm_reads == planned &&
                done.counters.prewarm_reads == planned && done.ready_pages >= planned &&
                done.loading_pages == 0 && done.read_failures == 0,
            "V4.1 Expert prewarm incomplete: read " + std::to_string(done.activation_prewarm_reads) +
                "/" + std::to_string(planned) + " ready=" + std::to_string(done.ready_pages) +
                " failures=" + std::to_string(done.read_failures));
    std::cerr << "V4.1 rank " << rank << " Expert prewarm complete: " << planned << "/" << planned
              << " Blocks ready, " << gib << " GiB in " << seconds << " s ("
              << (seconds > 0 ? gib / seconds : 0.0) << " GiB/s)" << std::endl;
  }
  // TP4 decode: the prepared device-routed Windows (one per layer, their
  // Leases and address tables are the last allocations before Rule H is
  // read). MIRAGE_V41_TP4_WINDOWS=0 keeps the host route path (A/B). A paged
  // pool (A4) prepares none: its decode takes the host route path, which
  // reads misses from the rank's Expert pack.
  const bool paged_experts = group && !result->group_budget->full_expert_residency;
  if (paged_experts) {
    std::cerr << "V4.1 rank " << rank << " paged Expert pool: " << result->group_budget->expert_slots << " of "
              << tp4::expert_blocks << " blocks cached, " << result->group_budget->prewarm_blocks
              << " prewarmed; host-routed decode, no device-routed Windows; prefetch (S1): lookahead="
              << result->paged_prefetch->lookahead << " previous=" << result->paged_prefetch->previous
              << " cap=" << result->paged_prefetch->cap << "/layer k=" << result->paged_prefetch->k
              << " wait_us=" << result->paged_prefetch->wait_us << " evict=" << (lfu ? "lfu" : "lru")
              << " prefill_lfu=" << prefill_lfu << " stream_slots=" << result->group_budget->stream_slots
              << std::endl;
    result->store->set_paging_report(
        prefill::paged_experts::report_steps(std::getenv("MIRAGE_V41_PAGED_REPORT_STEPS")));
  }
  if (group && tp4_windows_enabled() && !paged_experts) {
    const auto window_started = Clock::now();
    result->store->prepare_windows();
    std::cerr << "V4.1 rank " << rank << " prepared " << result->store->window_count()
              << " device-routed Expert Windows in "
              << std::chrono::duration<double>(Clock::now() - window_started).count() << " s; span nodes (M10) "
              << result->store->span_node_count() << std::endl;
  }
  // MIRAGE_V41_DSPARK=1: the DSpark drafter (plan docs/plans/deepseek-v41-dspark-
  // integration.md §1) as a second ModelRuntime per rank, before Rule H is read
  // so the floor covers it. Off (unset or 0): nothing below runs. World 4 only;
  // the drafter Plan borrows this rank's embedding quarter from the target
  // runtime (export_operand; M12: the head quarter is the drafter's own BF16 view) and keeps one drafter state per resident
  // bank state. Its Expert pool (384 colsplit4 blocks at layers 40..42, top-3)
  // gets its own OwnerStore (M9a): the pool is prewarmed whole, then its three
  // multi-row Windows are prepared (the drafter's routed nodes have no host
  // route path, so the Windows are required). MemAvailable before and after
  // is the drafter's real host+device footprint on this UMA host, reported
  // against the M5 reserve (tp4::dspark_reserve_bytes); Rule H below covers it.
  if (const auto drafter = dspark::drafter_switch_from_environment(rank); drafter.on) {
    require(!group_stage, "MIRAGE_V41_DSPARK=1 is refused on a pipeline stage (speculation across stages is module A6)");
    require(group != nullptr && !pipeline, "MIRAGE_V41_DSPARK=1 requires the TP4 group target (world 4)");
    require(!paged_experts, prefill::paged_experts::refusal("0", true));
    require(tp4_windows_enabled(), "MIRAGE_V41_DSPARK=1 requires the device-routed Windows (MIRAGE_V41_TP4_WINDOWS=1)");
    const model::ExpertStoreFactory drafter_experts{
        OwnerStore::drafter_allocation_reserve,
        [raw](std::unique_ptr<mirage::PackageRuntime> value, const model::PlanSpec& plan,
              std::size_t index) -> std::shared_ptr<model::ExpertStorePort> {
          require(index == 0 && raw->drafter_pool == nullptr, "V4.1 DSpark drafter requires one routed Expert pool");
          raw->drafter_pool = value.get();
          raw->drafter_store = std::make_shared<OwnerStore>(std::move(value), plan, raw->activation);
          require(raw->drafter_store->drafter(), "V4.1 DSpark drafter package declares target domains");
          return raw->drafter_store;
        }};
    const auto drafter_facts = package_facts(drafter.activation);
    const std::size_t drafter_device_budget =
        (drafter_facts.resident_bytes + (2ULL << 20) + (1ULL << 20) - 1) & ~((1ULL << 20) - 1);
    const auto drafter_resident = device_resident_image_factory(context, drafter_device_budget, rank, "drafter");
    const auto drafter_started = Clock::now();
    const auto available_before = tp2::mem_available_bytes();
    auto runtime = dspark::activate_drafter(
        {drafter.activation, rank, dspark::shared_operands_from_target(*result->runtime, rank),
         bank_config.count, drafter.bank_budget_bytes},
        result->registry, result->platform, &drafter_experts, &drafter_resident);
    require(result->drafter_pool != nullptr && result->drafter_store != nullptr,
            "V4.1 DSpark drafter Expert pool was not activated");
    // The whole drafter pool is prewarmed (activation.json prewarm_blocks =
    // every block); the Windows need it complete.
    {
      const auto planned = result->drafter_pool->snapshot().prewarm_planned;
      require(planned == dspark_expert_blocks,
              "V4.1 DSpark drafter requires a full Expert prewarm (" + std::to_string(dspark_expert_blocks) +
                  " blocks), planned " + std::to_string(planned));
      result->drafter_pool->wait_prewarm();
      const auto done = result->drafter_pool->snapshot();
      require(done.prewarm_done && done.activation_prewarm_reads == planned && done.counters.prewarm_reads == planned &&
                  done.ready_pages >= planned && done.loading_pages == 0 && done.read_failures == 0,
              "V4.1 DSpark drafter Expert prewarm incomplete: read " + std::to_string(done.activation_prewarm_reads) +
                  "/" + std::to_string(planned) + " ready=" + std::to_string(done.ready_pages) +
                  " failures=" + std::to_string(done.read_failures));
    }
    result->drafter_store->prepare_windows();
    require(result->drafter_store->window_count() == 3 && result->drafter_store->window_rows() == 5,
            "V4.1 DSpark drafter prepared " + std::to_string(result->drafter_store->window_count()) +
                " Windows of " + std::to_string(result->drafter_store->window_rows()) + " rows, expected 3 of 5");
    result->drafter = std::make_unique<dspark::DsparkDrafter>(std::move(runtime), cuda_device_copy());
    const auto available_after = tp2::mem_available_bytes();
    result->drafter_footprint_bytes = available_before > available_after ? available_before - available_after : 0;
    const auto& geometry = result->drafter->geometry();
    std::cerr << "V4.1 rank " << rank << " DSpark drafter activated in "
              << std::chrono::duration<double>(Clock::now() - drafter_started).count()
              << " s: states=" << result->drafter->state_count() << " block=" << geometry.block_size
              << " window=" << geometry.window << " state_bytes=" << geometry.state_bytes
              << " resident_bytes=" << drafter_facts.resident_bytes
              << " expert_blocks=" << result->drafter_pool->snapshot().ready_pages
              << " windows=" << result->drafter_store->window_count() << std::endl;
    std::cerr << "V4.1 rank " << rank << " DSpark drafter footprint: mem_available_before=" << available_before
              << " after=" << available_after << " footprint_bytes=" << result->drafter_footprint_bytes
              << " reserve_bytes=" << tp4::dspark_reserve_bytes
              << " within_reserve=" << (result->drafter_footprint_bytes <= tp4::dspark_reserve_bytes ? 1 : 0)
              << " (activation only; the first draft step adds its lazy allocations: see "
                 "[v41-dspark-replay] mem_available)" << std::endl;
  }
  const auto snapshot = result->pool->snapshot();
  if (group) {
    // Rule H at activation: nothing is allocated after this point.
    const auto available = tp2::mem_available_bytes();
    std::cerr << "V4.1 TP4 rank " << rank << " Rule H after activation: mem_available_gib="
              << available / double(tp4::gib) << " floor_gib=" << tp4::mem_available_floor_bytes / double(tp4::gib)
              << " ready_pages=" << snapshot.ready_pages << std::endl;
    require(available >= tp4::mem_available_floor_bytes,
            "Rule H: rank " + std::to_string(rank) + " MemAvailable " + std::to_string(available) +
                " B after activation is below the 16 GiB floor");
  }
  std::cerr << "V4.1 rank " << rank << " activated in "
            << std::chrono::duration<double>(Clock::now() - started).count()
            << " s: expert_pages=" << snapshot.expert_pages
            << " arena_slots=" << snapshot.arena_slots
            << (snapshot.arena_write_combined ? " (write-combined)" : " (cached)")
            << " evict=" << (lfu ? "lfu/" + std::to_string(static_cast<long long>(half_life)) : std::string("lru"))
            << " prefill_lfu=" << prefill_lfu
            << " lookahead="
            << (result->store->lookahead().on
                    ? "on cap=" + std::to_string(result->store->lookahead().cap) + "/layer" +
                          (result->store->lookahead().async ? " async" : " sync") +
                          " chunks=" + std::to_string(spec_chunks)
                    : std::string("off"))
            << " resident_bytes=" << facts.resident_bytes
            << (device_resident ? " (device)" : " (mapped)")
            << " mem_available_gib=" << tp2::mem_available_bytes() / double(1ULL << 30) << std::endl;
  return result;
}

std::unique_ptr<Rank> activate_rank(std::uint32_t rank,const fs::path& manifest,
    std::shared_ptr<Context> context,const Collectives& hooks,bool serving=false,
    const std::optional<TargetManifestV1>* target=nullptr,const prefill::TpGroupTarget* group=nullptr) {
  return activate_resources(rank,manifest,std::move(context),hooks,serving,target,nullptr,group);
}

// ---- one step / generation ----------------------------------------------------
bool write_i64(void*, void* target, std::int64_t value) noexcept {
  return cuMemcpyHtoD(reinterpret_cast<CUdeviceptr>(target), &value, sizeof(value)) ==
         CUDA_SUCCESS;
}
bool read_i64(void*, const void* source, std::int64_t* value) noexcept {
  return cuMemcpyDtoH(value, reinterpret_cast<CUdeviceptr>(source), sizeof(*value)) ==
         CUDA_SUCCESS;
}
// Drains the context: pageable uploads may otherwise land after the (non-
// blocking) session stream already read the token port.
bool synchronize_inputs(void*) noexcept { return cuCtxSynchronize() == CUDA_SUCCESS; }

// Opt-in wall split of the scalar step (profiling): while
// /dev/shm/mirage-step-trace exists (checked every 256 steps) the phases of
// session_step and the gap between consecutive steps (everything else: the
// cursor protocol, the replica's transmit, the engine) are accumulated and
// reported to stderr every 256 steps. Off: one access() per 256 steps.
struct StepTrace final {
  using Clock = std::chrono::steady_clock;
  bool on{};
  std::uint64_t checks{}, steps{}, decode_gaps{};
  double gap_ms{}, decode_gap_ms{}, sync_prev_ms{}, upload_ms{}, run_ms{}, sync_after_ms{}, read_ms{};
  Clock::time_point last_exit{};
  static double ms(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
  }
  bool enabled() {
    if (checks++ % 256 == 0) {
      const bool now = ::access("/dev/shm/mirage-step-trace", F_OK) == 0;
      if (now != on) *this = StepTrace{};  // restart the accumulation on toggle
      on = now;
    }
    return on;
  }
  void report() {
    const auto n = static_cast<double>(steps);
    std::fprintf(stderr,
                 "[v41-step-trace] steps=%llu gap_ms=%.3f decode_gap_ms=%.3f (n=%llu, gaps < 10 ms) "
                 "sync_prev_ms=%.3f upload_ms=%.3f run_ms=%.3f sync_after_ms=%.3f read_ms=%.3f "
                 "(per step, cumulative mean)\n",
                 static_cast<unsigned long long>(steps), gap_ms / n,
                 decode_gaps ? decode_gap_ms / static_cast<double>(decode_gaps) : 0.0,
                 static_cast<unsigned long long>(decode_gaps), sync_prev_ms / n, upload_ms / n, run_ms / n,
                 sync_after_ms / n, read_ms / n);
  }
};

// One scalar forward on either rank (the replica's step hook).
std::int64_t session_step(model::ModelSession& session, std::int64_t token, bool want_token) {
  static thread_local StepTrace trace;
  const bool traced = trace.enabled();
  const auto t0 = traced ? StepTrace::Clock::now() : StepTrace::Clock::time_point{};
  const auto port = session.input(0);
  require(port.device && port.bytes >= sizeof(token), "V4.1 session token port differs");
  cuda(cuCtxSynchronize(), "session previous step failed");
  const auto t1 = traced ? StepTrace::Clock::now() : t0;
  cuda(cuMemcpyHtoD(reinterpret_cast<CUdeviceptr>(port.device), &token, sizeof(token)),
       "session token upload failed");
  cuda(cuCtxSynchronize(), "session token upload failed");
  const auto t2 = traced ? StepTrace::Clock::now() : t0;
  session.run(1);
  const auto t3 = traced ? StepTrace::Clock::now() : t0;
  std::int64_t greedy{-1};
  auto t4 = t3;
  if (want_token) {
    cuda(cuCtxSynchronize(), "session step failed");
    t4 = traced ? StepTrace::Clock::now() : t0;
    const auto result = session.output(2);
    require(result.device && result.bytes >= sizeof(greedy) &&
                result.dtype == mirage::ScalarType::int64,
            "V4.1 session greedy port differs");
    cuda(cuMemcpyDtoH(&greedy, reinterpret_cast<CUdeviceptr>(result.device), sizeof(greedy)),
         "session greedy download failed");
  }
  if (traced) {
    const auto t5 = StepTrace::Clock::now();
    if (trace.steps != 0) {
      const auto gap = StepTrace::ms(trace.last_exit, t0);
      trace.gap_ms += gap;
      if (gap < 10.0) {  // consecutive decode steps (request boundaries excluded)
        trace.decode_gap_ms += gap;
        ++trace.decode_gaps;
      }
    }
    trace.sync_prev_ms += StepTrace::ms(t0, t1);
    trace.upload_ms += StepTrace::ms(t1, t2);
    trace.run_ms += StepTrace::ms(t2, t3);
    trace.sync_after_ms += StepTrace::ms(t3, t4);
    trace.read_ms += StepTrace::ms(t4, t5);
    trace.last_exit = t5;
    if (++trace.steps % 256 == 0) trace.report();
  }
  return greedy;
}

std::vector<std::byte> copy_device(model::BufferView view, std::size_t bytes, const char* label) {
  require(view.device != nullptr && bytes <= view.bytes, std::string("V4.1 ") + label + " differs");
  std::vector<std::byte> result(bytes);
  cuda(cuMemcpyDtoH(result.data(), reinterpret_cast<CUdeviceptr>(view.device), bytes),
       "output download failed");
  return result;
}

void write_file(const fs::path& path, std::span<const std::byte> payload) {
  std::ofstream stream(path, std::ios::binary | std::ios::out | std::ios::trunc);
  require(stream && stream.write(reinterpret_cast<const char*>(payload.data()),
                                 static_cast<std::streamsize>(payload.size())) &&
              stream.flush(),
          "cannot write " + path.string());
}

struct Pass final {
  std::vector<std::int64_t> generated;
  std::vector<gen::Step> steps;
};

struct GenerateResult final {
  std::vector<Pass> passes;
  std::vector<std::byte> hidden, logits;
  std::int64_t greedy{};
};

GenerateResult run_generation(Rank& rank, std::span<const std::int64_t> prompt,
                              std::size_t new_tokens, std::size_t passes) {
  rank.context->bind();
  auto session = rank.runtime->open_session();
  require(session.input_count() == 1 && session.output_count() == session_outputs(rank),
          "V4.1 session ports differ");
  GenerateResult result;
  for (std::size_t pass = 0; pass < passes; ++pass) {
    if (pass != 0) session.reset();
    gen::Progress progress;
    gen::generate(session, {prompt, {}, new_tokens},
                  {nullptr, &write_i64, &read_i64, &synchronize_inputs, nullptr}, progress);
    require(progress.complete && progress.generated_ids.size() == new_tokens,
            "V4.1 generation did not complete");
    result.passes.push_back({progress.generated_ids, progress.steps});
  }
  result.hidden = copy_device(session.output(0), hidden * 2, "final hidden");
  result.logits = copy_device(session.output(1), vocab * 4, "logits");
  result.greedy = result.passes.back().generated.back();
  return result;
}

std::string join(std::span<const std::int64_t> values) {
  std::ostringstream out;
  for (std::size_t index = 0; index < values.size(); ++index) out << (index ? "," : "") << values[index];
  return out.str();
}

double median_decode_ms(const Pass& pass) {
  std::vector<double> values;
  for (const auto& step : pass.steps)
    if (step.phase == gen::Phase::decode) values.push_back(step.elapsed_ns / 1.0e6);
  if (values.empty()) return 0.0;
  std::sort(values.begin(), values.end());
  return values[values.size() / 2];
}

// Rank 0 (and rank 1 into OUTPUT_DIR-rank1 when it runs in this process).
void report_generation(const Rank& rank, const GenerateResult& result, const fs::path& output,
                       std::span<const std::int64_t> prompt) {
  for (std::size_t pass = 1; pass < result.passes.size(); ++pass)
    require(result.passes[pass].generated == result.passes.front().generated,
            "V4.1 warm replay changed the generation");
  require(fs::create_directory(output), "V4.1 generation output must be a new directory");
  write_file(output / "final_hidden_bf16.bin", result.hidden);
  write_file(output / "logits_fp32.bin", result.logits);
  write_file(output / "greedy_i64.bin", std::as_bytes(std::span(&result.greedy, 1)));
  write_file(output / "generated_ids_i64.bin",
             std::as_bytes(std::span<const std::int64_t>(result.passes.back().generated)));
  const auto& cold = result.passes.front();
  const auto& warm = result.passes.back();
  const auto print_steps = [&](const char* name, const Pass& pass) {
    std::cout << "V4.1 TP2 rank " << rank.rank << ' ' << name << '=';
    for (std::size_t index = 0; index < pass.steps.size(); ++index)
      std::cout << (index ? "," : "") << (pass.steps[index].phase == gen::Phase::prefill ? 'p' : 'd')
                << pass.steps[index].elapsed_ns / 1.0e6;
    std::cout << '\n';
  };
  print_steps("generation_step_ms", cold);
  if (result.passes.size() > 1) print_steps("warm_step_ms", warm);
  const auto snapshot = rank.pool->snapshot();
  const auto engram = rank.activation->engram_rows ? rank.activation->engram_rows->stats()
                                                   : native::EngramRowStats{};
  std::cout << "V4.1 TP2 rank " << rank.rank << " PASS tokens=" << join(prompt)
            << " generated=" << join(warm.generated) << " greedy=" << result.greedy
            << " cold_first_ms=" << cold.steps.front().elapsed_ns / 1.0e6
            << " warm_first_ms=" << warm.steps.front().elapsed_ns / 1.0e6
            << " cold_decode_median_ms=" << median_decode_ms(cold)
            << " warm_decode_median_ms=" << median_decode_ms(warm)
            << " passes=" << result.passes.size() << " faults=" << snapshot.faults
            << " filesystem_bytes=" << snapshot.filesystem_bytes
            << " ready_pages=" << snapshot.ready_pages
            << " owned_routes=" << rank.store->routes()
            << " engram_fills=" << engram.fills << " engram_row_reads=" << engram.row_reads
            << " engram_cache_hits=" << engram.cache_hits
            << " engram_fill_wait_ms=" << engram.fill_wait_ns / 1.0e6 << std::endl;
}

// ---- protocol-v2 session ------------------------------------------------------
class SessionPort final : public v4st::SessionPort {
 public:
  explicit SessionPort(model::ModelSession& session) : session_(session) {}
  std::uint64_t position() const override { return session_.snapshot().position; }
  // The Plan's capacity (131,072 or 1,048,576 positions).
  std::uint64_t max_positions() const override { return session_.snapshot().max_positions; }
  bool poisoned() const override { return session_.snapshot().poisoned; }
  void set_position(std::uint64_t position) override { session_.set_position(position); }
  void reset() override { session_.reset(); }
  std::vector<v4st::StateView> states() const override {
    std::vector<v4st::StateView> views;
    for (std::size_t index = 0; index < session_.state_count(); ++index) {
      const auto view = session_.state(index);
      require(view.device && view.rank >= 1 && view.shape[0] > 0,
              "V4.1 session-state view differs");
      views.push_back({session_.state_id(index), view.device, view.bytes,
                       static_cast<std::size_t>(view.shape[0])});
    }
    return views;
  }

 private:
  model::ModelSession& session_;
};

// Context-wide fences: the prefill stream and the ModelRuntime's stream are
// both ordered around every checkpoint copy.
v4st::DeviceOps state_ops(std::uint64_t* copied_bytes = nullptr) {
  v4st::DeviceOps ops;
  ops.allocate = [](std::size_t bytes) {
    const auto size = std::max<std::size_t>(bytes, 256);
    CUdeviceptr pointer{};
    cuda(cuMemAlloc(&pointer, size), "session-state allocation failed");
    cuda(cuMemsetD8(pointer, 0, size), "session-state initialization failed");
    return reinterpret_cast<void*>(pointer);
  };
  ops.release = [](void* pointer) { static_cast<void>(cuMemFree(reinterpret_cast<CUdeviceptr>(pointer))); };
  ops.copy = [copied_bytes](void* to, const void* from, std::size_t bytes) {
    if (copied_bytes) *copied_bytes += bytes;
    cuda(cuMemcpyDtoDAsync(reinterpret_cast<CUdeviceptr>(to), reinterpret_cast<CUdeviceptr>(from),
                           bytes, nullptr),
         "session-state copy failed");
  };
  ops.zero = [](void* to, std::size_t bytes) {
    cuda(cuMemsetD8Async(reinterpret_cast<CUdeviceptr>(to), 0, bytes, nullptr),
         "session-state zeroing failed");
  };
  ops.fence = [] { cuda(cuCtxSynchronize(), "session-state synchronization failed"); };
  return ops;
}

// Main + MIRAGE_SESSION_SIDE_SLOTS side slots (subagent conversations and the
// frontend's side requests) with exact rollback: M8 checkpoints in V11's V4.1
// layout (the 40 window rings and the ratio-2 tails, 5,267,456 B each) at the
// frontend's turn and shared-prefix points and every `interval` positions.
// Rule H per side slot and rank: its parked prefix (aux_prefix_bytes, the
// whole session state at S = the main capacity) plus aux_checkpoints
// checkpoints, printed as per_slot_bytes on the `session slots=` line; once:
// the swap scratch (swap_scratch_bytes, the largest single prefix).
v4st::Config state_config(bool resident) {
  const auto number = [](const char* generic, const char* legacy, std::uint64_t fallback) {
    const char* text = v4st::session_environment(generic, legacy);
    if (!text || !*text) return fallback;
    const std::string_view value(text);
    std::uint64_t parsed{};
    const auto [end, error] = std::from_chars(value.data(), value.data() + value.size(), parsed);
    require(error == std::errc{} && end == value.data() + value.size() && parsed <= (1ULL << 30),
            std::string(generic) + " must be a non-negative integer");
    return parsed;
  };
  v4st::Config config;
  config.side_slots = static_cast<std::size_t>(number("MIRAGE_SESSION_SIDE_SLOTS", "MIRAGE_V41_SIDE_SLOTS", 3));
  config.aux_positions = number("MIRAGE_SESSION_AUX_POSITIONS", "MIRAGE_V41_AUX_POSITIONS", 131072);
  // Resident banks are equal histories: each holds `checkpoints` (KV2: 10 by
  // default, the Rule H term's count); aux_checkpoints counts side slots only.
  config.checkpoints = static_cast<std::size_t>(number("MIRAGE_SESSION_CHECKPOINTS", "MIRAGE_V41_CHECKPOINTS",
                                                       resident ? prefill::resident_checkpoints_default : 8));
  config.anchors = prefill::checkpoint_anchors();
  config.aux_checkpoints = static_cast<std::size_t>(number("MIRAGE_SESSION_AUX_CHECKPOINTS", "MIRAGE_V41_AUX_CHECKPOINTS", 4));
  config.interval = number("MIRAGE_SESSION_CHECKPOINT_INTERVAL", "MIRAGE_V41_CHECKPOINT_INTERVAL", 8192);
  config.layout = v41st::layout_v41;
  require(config.aux_positions != 1, "MIRAGE_SESSION_AUX_POSITIONS must be 0 or at least 2");
  require(config.side_slots <= 16, "MIRAGE_SESSION_SIDE_SLOTS must be at most 16");
  return config;
}

// MIRAGE_V41_TEST_FAIL_RANK1_AT_STEP=N (tests only; unset or 0: off).
std::uint64_t test_fail_step() {
  const char* text = std::getenv("MIRAGE_V41_TEST_FAIL_RANK1_AT_STEP");
  if (!text || !*text) return 0;
  const std::string_view value(text);
  std::uint64_t step{};
  const auto [end, error] = std::from_chars(value.data(), value.data() + value.size(), step);
  require(error == std::errc{} && end == value.data() + value.size(),
          "MIRAGE_V41_TEST_FAIL_RANK1_AT_STEP must be a non-negative integer");
  return step;
}

// ---- M1: the DSpark target trace sink (main_hidden_trace.hpp) ----------------
// MIRAGE_V41_MAIN_HIDDEN_TRACE=<dir> (off by default: every hook then tests
// one null pointer) on the ranks MIRAGE_V41_MAIN_HIDDEN_TRACE_RANKS names
// (default 0; the hc stream is rank-identical). After every committed
// position the M6 main_hidden row is copied device->host (synchronously:
// trace mode, perf irrelevant) and appended with the token fed there. Attach
// points, all in replica_hooks: `step` (session output 3 after session_step),
// `prefill` (PrefillResult::main_hidden: the run's last <= 128 rows, plus every
// fed token to the tokens sidecar), `verify` + `commit` (SpanResult::main_hidden
// rows 0 .. accepted-1, buffered on the host at verify time, written at
// commit: rows >= accepted are rolled back and fed again later). Nothing on
// the link changes (no frames, no cancel-path edits); the model's work is
// untouched, the copies only add host waits on the tracing rank. The joint
// multi-bank decode (MIRAGE_V41_JOINT_ROWS > 0) is not traced: run_session
// refuses the combination.
struct MainHiddenSink final {
  using Kind = prefill::MainHiddenTraceKind;
  static constexpr std::size_t payload = prefill::main_hidden_trace_payload_bytes;

  prefill::MainHiddenTraceWriter writer;
  std::function<std::size_t()> active_slot;
  std::vector<std::byte> staging;
  // The last verify span's drawn rows until its commit.
  struct PendingSpan final {
    std::int64_t slot{};
    std::uint64_t position{};
    std::vector<std::int64_t> inputs, drawn;
    std::vector<std::byte> rows;  // drawn.size() x payload
    std::vector<prefill::MainHiddenTraceTopk> topk;  // D4: sampled spans, one per drawn row
  };
  std::optional<PendingSpan> pending;
  std::vector<float> logits_host;  // D4: one downloaded logits row

  MainHiddenSink(const fs::path& dir, std::uint32_t rank, std::function<std::size_t()> slot, bool topk = false)
      : writer(dir, rank, topk), active_slot(std::move(slot)) {}

  // D4 (MIRAGE_V41_MAIN_HIDDEN_TRACE_TOPK=1): the exact top-k of one full-vocabulary FP32 logits
  // row on the device (the sampler's full layout) with the draw's sampling parameters.
  prefill::MainHiddenTraceTopk topk_of(std::uint64_t position, const void* device, std::size_t count,
                                       const v4s::SamplingSettings& settings) {
    require(device != nullptr && count == vocab, "main_hidden trace: the top-k logits row differs");
    cuda(cuCtxSynchronize(), "main_hidden trace synchronization failed");
    logits_host.resize(count);
    cuda(cuMemcpyDtoH(logits_host.data(), reinterpret_cast<CUdeviceptr>(device), count * sizeof(float)),
         "main_hidden trace logits download failed");
    prefill::MainHiddenTraceTopk record{};
    record.slot = slot();
    record.position = i64(position);
    record.temperature = settings.temperature;
    record.top_p = settings.top_p;
    record.top_k = settings.top_k;
    prefill::main_hidden_topk(logits_host, record);
    return record;
  }
  // A sampled decode draw: `position` is the drawn token's (the row's position + 1).
  void sampled_step(std::uint64_t position, model::BufferView logits, const v4s::SamplingSettings& settings) {
    if (!writer.topk()) return;
    require(position >= 1 && logits.dtype == mirage::ScalarType::fp32 && logits.rank == 2,
            "main_hidden trace: the sampled step's logits port differs");
    writer.append_topk(topk_of(position - 1, logits.device, static_cast<std::size_t>(logits.shape[1]), settings));
  }

  static std::int64_t i64(std::uint64_t value) {
    require(value <= static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max()),
            "main_hidden trace: position exceeds the record range");
    return static_cast<std::int64_t>(value);
  }
  [[nodiscard]] std::int64_t slot() const {
    const auto value = active_slot();
    require(value != SIZE_MAX, "main_hidden trace: active slot unknown");
    return i64(value);
  }
  static std::span<const std::byte> row(const std::vector<std::byte>& rows, std::size_t j) {
    return {rows.data() + j * payload, payload};
  }
  // Rows [0, rows) of a device export (row stride `stride` bytes) as contiguous
  // host rows; waits for every stream first (the export is stream-ordered).
  static void download(const void* device, std::size_t rows, std::size_t stride, std::vector<std::byte>& out) {
    require(device != nullptr && rows != 0 && stride >= payload, "main_hidden trace: export view differs");
    cuda(cuCtxSynchronize(), "main_hidden trace synchronization failed");
    out.resize(rows * payload);
    for (std::size_t j = 0; j < rows; ++j)
      cuda(cuMemcpyDtoH(out.data() + j * payload, reinterpret_cast<CUdeviceptr>(device) + j * stride, payload),
           "main_hidden trace download failed");
  }

  // One decode forward at `position` fed `token`; `produced` its greedy token (-1: not read).
  void step(std::uint64_t position, std::int64_t token, std::int64_t produced, model::BufferView view) {
    require(view.device != nullptr && view.bytes == payload && view.dtype == mirage::ScalarType::bf16,
            "main_hidden trace: session main_hidden port differs");
    download(view.device, 1, payload, staging);
    writer.append({slot(), i64(position), token, produced, i64(position), static_cast<std::uint32_t>(Kind::step), 0},
                  row(staging, 0));
  }
  // A layer-major run of `tokens` at `position` that exported `view` (its tail).
  void run(std::uint64_t position, std::span<const std::int64_t> tokens, const prefill::MainHiddenView& view) {
    require(view.data != nullptr && view.rows >= 1 && view.first_position >= position &&
                view.first_position + view.rows == position + tokens.size(),
            "main_hidden trace: the run exported no tail");
    const auto at_slot = slot();
    writer.append_tokens(at_slot, position, tokens);
    download(view.data, view.rows, view.row_stride_bytes, staging);
    for (std::size_t j = 0; j < view.rows; ++j) {
      const auto at = view.first_position + j;
      writer.append({at_slot, i64(at), tokens[static_cast<std::size_t>(at - position)], -1, i64(position),
                     static_cast<std::uint32_t>(Kind::prefill_tail), 0},
                    row(staging, j));
    }
  }
  // A verify span at `position`: row j fed inputs[j], drew drawn[j] (j < usable).
  // `topk` (D4, sampled spans): row j's top-k record, written with the row at commit.
  void verify(std::uint64_t position, std::span<const std::int64_t> inputs, std::span<const std::int64_t> drawn,
              const prefill::MainHiddenView& view, std::vector<prefill::MainHiddenTraceTopk> topk = {}) {
    require(!pending, "main_hidden trace: a verify span is still pending");
    require(view.data != nullptr && view.first_position == position && !drawn.empty() &&
                drawn.size() <= view.rows && drawn.size() <= inputs.size(),
            "main_hidden trace: the span exported no rows");
    require(topk.empty() || topk.size() == drawn.size(), "main_hidden trace: span top-k rows differ");
    PendingSpan span{slot(), position, {inputs.begin(), inputs.end()}, {drawn.begin(), drawn.end()}, {},
                     std::move(topk)};
    download(view.data, drawn.size(), view.row_stride_bytes, span.rows);
    pending = std::move(span);
  }
  void commit(std::size_t accepted) {
    require(pending && accepted >= 1 && accepted <= pending->drawn.size(),
            "main_hidden trace: commit without a matching verify");
    for (std::size_t j = 0; j < accepted; ++j) {
      writer.append({pending->slot, i64(pending->position + j), pending->inputs[j], pending->drawn[j],
                     i64(pending->position), static_cast<std::uint32_t>(Kind::span), 0},
                    row(pending->rows, j));
      if (!pending->topk.empty()) writer.append_topk(pending->topk[j]);
    }
    pending.reset();
  }
};

// The model behind the session replica: the decode step, V8's layer-major
// prefill of every prompt body (the last prompt token stays a decode step),
// and the M7 sampler on the all-gathered FP32 logits (both ranks draw the
// same token from identical logits with the request's parameters). A failed
// forward or prefill is fatal (`fail`): the peer may wait in a collective
// this rank never reaches, while the session engine would report a request
// error and go on serving. `sink` (M1, optional): the main_hidden trace.
// `bridge` (M9b, optional): the DSpark drafter; it is told about every
// main_hidden export (step, prefill tail, verify span) at the sink's attach
// points and installs the replica's draft hooks (dspark_bridge.hpp).
// D2: the verify span, the wire's VERIFY row bound, the drafter reply and the k
// rule must agree (one atomic change across the serve, tp2_serving and the FFN
// kernels; docs/plans/deepseek-v41-d2-span16.md).
static_assert(prefill::max_span_rows <= tp2::resident_protocol::max_verify_rows,
              "verify spans exceed the protocol's VERIFY row bound");
static_assert(tp2::max_draft_rows + 1 >= prefill::max_span_rows, "the drafter reply cannot fill a verify span");
static_assert(tp2::DsparkSchedule::max_k + 1 >= prefill::max_span_rows, "the k rule cannot fill a verify span");
tp2::ReplicaHooks replica_hooks(std::uint32_t rank, model::ModelSession& session,
                                prefill::PrefillSession& prefill, v4s::TokenSampler& sampler,
                                std::vector<prefill::CheckpointTarget>& targets, const Fail& fail,
                                RouteLog* route_log, prefill::ResidentMetrics* metrics,
                                MainHiddenSink* sink = nullptr, dspark::DrafterBridge* bridge = nullptr,
                                std::size_t joint_verify_banks = 0) {
  tp2::ReplicaHooks hooks;
  hooks.label = "V4.1";
  // exp8: the post-step health round trip of the session star every 16th
  // decode token instead of every token (~0.5 ms/token on rank 0's path).
  hooks.health_observe_every = 16;
  // exp15: the frontend's ~1.5 ms turnaround per token overlaps the next
  // step (SessionEngine::run_ahead). MIRAGE_V41_RUN_AHEAD=0 disables.
  hooks.run_ahead_decode = [] {
    const char* value = std::getenv("MIRAGE_V41_RUN_AHEAD");
    return value == nullptr || std::string_view(value) != "0";
  }();
  // D3: MIRAGE_V41_CURSOR_MULTI_TOKENS=N (2..32; unset or 0 = off): the cursor service
  // offers the frontend up to N tokens per advance (the accepted verify rows the
  // replica already holds), saving one frontend turnaround per extra served token.
  hooks.cursor_max_output_tokens = [] {
    const char* value = std::getenv("MIRAGE_V41_CURSOR_MULTI_TOKENS");
    const std::string_view text = value ? value : "";
    if (text.empty() || text == "0") return std::size_t{0};
    std::size_t n{};
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), n);
    require(error == std::errc{} && end == text.data() + text.size() && n >= 2 && n <= 32,
            "MIRAGE_V41_CURSOR_MULTI_TOKENS must be 0 or an integer in [2, 32]");
    return n;
  }();
  hooks.position = [&session] { return session.snapshot().position; };
  hooks.poisoned = [&session, &prefill] { return session.snapshot().poisoned || prefill.joint_failed(); };
  const std::uint64_t fail_at = rank != 0 ? test_fail_step() : 0;
  hooks.step = [&session, &fail, fail_at, metrics, sink, bridge, forwards = std::make_shared<std::uint64_t>(0)](
                   std::int64_t token, bool want) {
    try {
      if (fail_at != 0 && ++*forwards == fail_at)
        throw std::runtime_error("test failure at forward " + std::to_string(fail_at) +
                                 " (MIRAGE_V41_TEST_FAIL_RANK1_AT_STEP)");
      if (sink == nullptr && bridge == nullptr) {
        if (metrics)
          return metrics->one_row_forward([&] { return session_step(session, token, want); });
        return session_step(session, token, want);
      }
      // M1 / M9b: the position before the forward is the row session output 3
      // holds afterwards; `produced` is its greedy token when one was read.
      const auto at = session.snapshot().position;
      const auto produced = metrics ? metrics->one_row_forward([&] { return session_step(session, token, want); })
                                    : session_step(session, token, want);
      if (sink) sink->step(at, token, produced, session.output(main_hidden_output));
      if (bridge) bridge->note_step(at, session.output(main_hidden_output));
      return produced;
    } catch (const std::exception& error) {
      fail(std::string("forward failed: ") + error.what());
      throw;
    }
  };
  if (route_log)
    prefill.set_route_observer([route_log](std::uint32_t layer, std::uint32_t first_owned,
                                           std::span<const std::uint32_t> counts, bool on_demand) {
      route_log->prefill_layer(layer, first_owned, counts, on_demand);
    });
  hooks.prefill = [&prefill, &targets, &fail, &session, route_log, metrics, sink, bridge](
                      std::span<const std::int64_t> tokens,
                      std::span<const std::pair<std::uint64_t, std::int64_t>> checkpoints) {
    try {
      if (route_log) route_log->prefill(tokens.size(), session.snapshot().position);
      targets.clear();
      for (const auto& [position, kind] : checkpoints) {
        require(kind >= 0 && kind <= 2, "V4.1 checkpoint kind differs");
        targets.push_back({position, static_cast<std::uint8_t>(kind)});
      }
      if (sink == nullptr && bridge == nullptr) {
        if (metrics) metrics->prefill(tokens.size(), [&] { prefill.run(tokens, targets); });
        else prefill.run(tokens, targets);
        return;
      }
      // M1 / M9b: the run's exported tail rows (valid until the next run or
      // span) with the tokens fed at their positions P + j.
      const auto at = session.snapshot().position;
      prefill::PrefillResult result;
      const auto execute = [&] { result = prefill.run(tokens, targets); };
      if (metrics) metrics->prefill(tokens.size(), execute);
      else execute();
      if (sink) sink->run(at, tokens, result.main_hidden);
      if (bridge) bridge->note_rows(result.main_hidden);
    } catch (const std::exception& error) {
      fail(std::string("prefill failed: ") + error.what());
      throw;
    }
  };
  hooks.max_run_tokens = static_cast<std::size_t>(prefill.max_tokens());
  hooks.draw = [&session, &sampler, sink](const tp2::SamplingWords& words, std::uint64_t position) {
    const auto settings = v4s::decode_sampling(words.data());
    // D4: the sampled row's top-k before the draw reads the same logits (trace mode only).
    if (sink) sink->sampled_step(position, session.output(1), settings);
    return sampler.draw(session.output(1), settings, position);
  };
  hooks.encode = [](const service::SamplingParams& sampling) -> std::optional<tp2::SamplingWords> {
    const v4s::SamplingSettings settings{sampling.temperature, sampling.top_p, sampling.top_k,
                                         sampling.seed};
    if (settings.greedy()) return std::nullopt;
    tp2::SamplingWords words{};
    v4s::encode_sampling(settings, words.data());
    return words;
  };
  // Speculative verify (design docs/plans/deepseek-v41-speculative-decode.md
  // §8.1): one small span with rows >= 1 speculative (V8 run_span), every usable
  // row's token drawn by the M7 sampler from that row's logits at its absolute
  // position p0 + j + 1 (greedy: the sampler's greedy rule, the decode's greedy
  // node's order); commit = V8 rollback_span (journal restore of rows >= e).
  // D2: the verify span fits one VERIFY frame and the drafter's draft arrays
  // (one binary on every rank; docs/plans/deepseek-v41-d2-span16.md).
  static_assert(prefill::max_span_rows <= tp2::resident_protocol::max_verify_rows);
  static_assert(tp2::max_draft_rows + 1 >= prefill::max_span_rows);
  hooks.max_verify_rows = prefill::max_span_rows;
  hooks.verify = [&prefill, &sampler, &session, &fail, sink, bridge](std::span<const std::int64_t> inputs,
                                                                    const std::optional<tp2::SamplingWords>& words) {
    try {
      const auto p0 = session.snapshot().position;
      prefill.set_sampled_head(words.has_value());  // D2: exact head for sampled rows
      const auto result = prefill.span(inputs, true);
      prefill.set_sampled_head(false);
      const auto settings = words ? v4s::decode_sampling(words->data()) : v4s::SamplingSettings{};
      std::vector<std::int64_t> drawn;
      drawn.reserve(result.usable_rows);
      std::vector<prefill::MainHiddenTraceTopk> topk;  // D4: sampled spans in trace mode
      for (std::size_t row = 0; row < result.usable_rows; ++row) {
        const auto logits = result.row(row, inputs.size());
        if (sink && words && sink->writer.topk())
          topk.push_back(sink->topk_of(p0 + row, logits.data, logits.count, settings));
        model::BufferView view{};
        view.device = const_cast<void*>(logits.data);
        view.bytes = logits.count * sizeof(float);
        view.dtype = mirage::ScalarType::fp32;
        view.rank = 2;
        view.shape[0] = 1;
        view.shape[1] = static_cast<std::int64_t>(logits.count);
        view.element_strides[0] = static_cast<std::int64_t>(logits.count);
        view.element_strides[1] = 1;
        drawn.push_back(sampler.draw(view, settings, p0 + row + 1));
      }
      // M1: the span's rows stay on the host until commit() names the kept ones.
      if (sink) sink->verify(p0, inputs, drawn, result.main_hidden, std::move(topk));
      // M9b: the drafter reads rows 0 .. kept-1 of this export after the commit.
      if (bridge) bridge->note_rows(result.main_hidden);
      return drawn;
    } catch (const std::exception& error) {
      fail(std::string("verify failed: ") + error.what());
      throw;
    }
  };
  // V4b: rank 0 warms the Engram rows of the next verify once its drafts
  // exist (MIRAGE_V41_ENGRAM_WARM=0 disables; results never depend on it).
  if (rank == 0 && [] {
        const char* value = std::getenv("MIRAGE_V41_ENGRAM_WARM");
        require(value == nullptr || std::string_view(value) == "0" || std::string_view(value) == "1",
                "MIRAGE_V41_ENGRAM_WARM must be 0 or 1");
        return value == nullptr || std::string_view(value) != "0";
      }())
    hooks.warm = [&prefill, &fail](std::uint64_t position, std::span<const std::int64_t> tokens) {
      try {
        prefill.engram_warm(position, tokens);
      } catch (const std::exception& error) {
        fail(std::string("Engram warm-up failed: ") + error.what());
        throw;
      }
    };
  hooks.commit = [&prefill, &fail, sink](std::size_t accepted) {
    try {
      prefill.commit(accepted);
      if (sink) sink->commit(accepted);
    } catch (const std::exception& error) {
      fail(std::string("verify commit failed: ") + error.what());
      throw;
    }
  };
  // ---- J1 (MIRAGE_V41_JOINT_VERIFY=2|3): one verify span over several banks'
  // DSpark rows (PrefillSession::joint_span); every row's token drawn by the
  // M7 sampler with its bank's parameters at its absolute position; each
  // bank's main_hidden rows noted for the JOINT_COMMIT's draft steps. Every
  // rank installs them (feature bit joint_verify; rank 0 enables it).
  if (joint_verify_banks >= 2) {
    require(bridge != nullptr && sink == nullptr, "J1 joint verify needs the DSpark drafter and no main_hidden trace");
    hooks.joint_verify = [&prefill, &sampler, &session, &fail, bridge](
                             std::span<const tp2::ReplicaJointVerifyBank> banks) {
      try {
        require(banks.size() >= 2 && banks.size() <= prefill::max_span_rows, "J1 joint verify bank count differs");
        std::array<prefill::JointSpanBank, prefill::max_span_rows> spans{};
        std::array<std::int64_t, prefill::max_span_rows> tokens{};
        std::size_t total = 0;
        for (std::size_t b = 0; b < banks.size(); ++b) {
          const auto& bank = banks[b];
          require(!bank.inputs.empty() && total + bank.inputs.size() <= prefill::max_span_rows,
                  "J1 joint verify rows exceed the span");
          spans[b] = {bank.slot, session.conversation_state(bank.slot).handle.generation, bank.position,
                      bank.inputs.size(), total};
          std::copy(bank.inputs.begin(), bank.inputs.end(), tokens.begin() + static_cast<std::ptrdiff_t>(total));
          total += bank.inputs.size();
        }
        // D2: any sampled bank -> the decode-order head for the joint span's rows.
        bool sampled = false;
        for (const auto& bank : banks) sampled = sampled || bank.sampling.has_value();
        prefill.set_sampled_head(sampled);
        const auto result = prefill.joint_span({spans.data(), banks.size()}, {tokens.data(), total});
        prefill.set_sampled_head(false);
        const auto& head = result.head;
        require(head.usable_rows == total && head.logits.count == total * vocab &&
                    head.row_stride_bytes == vocab * sizeof(float),
                "J1 joint verify logits differ");
        std::vector<std::vector<std::int64_t>> drawn(banks.size());
        for (std::size_t b = 0; b < banks.size(); ++b) {
          const auto settings =
              banks[b].sampling ? v4s::decode_sampling(banks[b].sampling->data()) : v4s::SamplingSettings{};
          for (std::size_t j = 0; j < spans[b].rows; ++j) {
            model::BufferView view{};
            view.device = const_cast<std::byte*>(static_cast<const std::byte*>(head.logits.data) +
                                                 (spans[b].offset + j) * head.row_stride_bytes);
            view.bytes = vocab * sizeof(float);
            view.dtype = mirage::ScalarType::fp32;
            view.rank = 2;
            view.shape[0] = 1;
            view.shape[1] = static_cast<std::int64_t>(vocab);
            view.element_strides[0] = static_cast<std::int64_t>(vocab);
            view.element_strides[1] = 1;
            drawn[b].push_back(sampler.draw(view, settings, spans[b].position + j + 1));
          }
        }
        // M9b: the drafter reads each bank's rows 0 .. kept-1 after the JOINT_COMMIT.
        bridge->note_joint_begin();
        for (std::size_t b = 0; b < banks.size(); ++b) bridge->note_joint(banks[b].slot, result.exports[b]);
        return drawn;
      } catch (const std::exception& error) {
        fail(std::string("joint verify failed: ") + error.what());
        throw;
      }
    };
    hooks.joint_commit = [&prefill, &fail](std::span<const std::size_t> kept) {
      try {
        prefill.joint_span_commit(kept);
      } catch (const std::exception& error) {
        fail(std::string("joint verify commit failed: ") + error.what());
        throw;
      }
    };
  }
  // ---- M9b: the DSpark drafter's hooks (draft / draft_truncate / draft_fork /
  // draft_clear): every rank with the drafter advertises feature bit dspark;
  // rank 0 turns drafting on after the hello (run_session).
  if (bridge) bridge->install(hooks);
  // G1 diagnostics: MIRAGE_V41_G1_TRACE=<dir> -> <dir>/g1-rank<r>.log on every rank.
  if (const char* dir = std::getenv("MIRAGE_V41_G1_TRACE"); dir != nullptr && *dir != '\0')
    hooks.trace_path = std::string(dir) + "/g1-rank" + std::to_string(rank) + ".log";
  // G1: the go word over the TP collective (configure_speculation turns it on
  // with MIRAGE_V41_GO_WORD=1 and refuses the switch without these hooks).
  if (prefill.word_available()) {
    hooks.word_begin = [&prefill, &fail, rank](std::int64_t word) {
      try {
        prefill.word_begin(word, rank == 0);
      } catch (const std::exception& error) {
        fail(std::string("go word failed: ") + error.what());
        throw;
      }
    };
    hooks.word_ready = [&prefill, &fail] {
      try {
        return prefill.word_ready();
      } catch (const std::exception& error) {
        fail(std::string("go word failed: ") + error.what());
        throw;
      }
    };
  }
  return hooks;
}

// ---- per-request Expert-store statistics (V7) --------------------------------
// Both ranks' Expert-store counters for every served request. When a request
// starts, rank 0 snapshots its counters and asks rank 1 to do the same
// (tp2::session_stats_begin). When it ends with `done`, rank 0 sends
// tp2::session_stats_end and both ranks all-gather [request delta, total] as
// counter words through the FP32 all-gather: a bit copy, no arithmetic, so the
// words arrive exact. The MODEL commands keep rank 1 at the same point of the
// collective sequence. Cost per request: two control frames and one ~1 KiB
// all-gather; nothing per step. Never throws on rank 0: without a usable link
// or collective (fail-stop) rank 1 is reported as null. Rank 0 also reports
// its Engram row service ("engram") and writes a one-line summary per request
// to its log (stderr).
class RequestStats final {
 public:
  using Words = std::array<std::uint64_t, 2 * mirage::expert_store_counter_fields.size()>;
  using Gathered = std::array<std::uint64_t, 4 * mirage::expert_store_counter_fields.size()>;

  explicit RequestStats(Rank& rank) : rank_(rank) {
    cuda(cuStreamCreate(&stream_, CU_STREAM_NON_BLOCKING), "statistics stream creation failed");
    if (cuMemAlloc(&device_, sizeof(Words) + sizeof(Gathered)) != CUDA_SUCCESS) {
      static_cast<void>(cuStreamDestroy(stream_));
      throw std::runtime_error("V4.1 statistics buffer allocation failed");
    }
  }
  ~RequestStats() {
    static_cast<void>(cuMemFree(device_));
    static_cast<void>(cuStreamDestroy(stream_));
  }
  RequestStats(const RequestStats&) = delete;
  RequestStats& operator=(const RequestStats&) = delete;

  // Rank 0: a request starts.
  template <class Replica>
  void begin(Replica& replica) noexcept {
    begin_ = counters();
    engram_begin_ = engram();
    try {
      replica.send_model(tp2::session_stats_begin, {});
      linked_ = true;
    } catch (...) {
      linked_ = false;
    }
  }

  // Rank 0: the request ended with `done`.
  // {"expert_store":{"request":[R0,R1],"total":[T0,T1]}}; R1/T1 null when
  // rank 1 could not be reached.
  template <class Replica>
  std::string end(Replica& replica, std::string_view request_id) noexcept {
    try {
      const auto total = counters();
      const auto delta = mirage::counters_delta(total, begin_);
      std::optional<Gathered> all;
      if (linked_) {
        try {
          replica.send_model(tp2::session_stats_end, {});
          all = gather(delta, total);
        } catch (...) {
          all.reset();
        }
      }
      std::optional<mirage::ExpertStoreCounters> peer_delta, peer_total;
      if (all) {
        mirage::ExpertStoreCounterWords part{};
        std::copy_n(all->begin() + 2 * part.size(), part.size(), part.begin());
        peer_delta = mirage::counters_from_words(part);
        std::copy_n(all->begin() + 3 * part.size(), part.size(), part.begin());
        peer_total = mirage::counters_from_words(part);
      }
      const auto json = [](const std::optional<mirage::ExpertStoreCounters>& value) {
        return value ? mirage::counters_json(*value) : std::string("null");
      };
      // Rank 0's Engram row service (P1: rank 0 reads every row on its NVMe,
      // next to its Expert reads).
      const auto engram_total = engram();
      const auto engram_delta = engram_minus(engram_total, engram_begin_);
      std::cerr << "V4.1 expert store " << request_id << ": r0 " << summary(delta) << "; r1 "
                << (peer_delta ? summary(*peer_delta) : std::string("unavailable"))
                << "; engram r0 row_reads=" << engram_delta.row_reads
                << " read_mb=" << engram_delta.read_bytes / 1'000'000
                << " fill_wait_ms=" << engram_delta.fill_wait_ns / 1'000'000
                << " cache_hits=" << engram_delta.cache_hits << std::endl;
      return "{\"expert_store\":{\"request\":[" + mirage::counters_json(delta) + "," +
             json(peer_delta) + "],\"total\":[" + mirage::counters_json(total) + "," +
             json(peer_total) + "]},\"engram\":{\"request\":" + engram_json(engram_delta) +
             ",\"total\":" + engram_json(engram_total) + "}}";
    } catch (...) {
      return {};
    }
  }

  // Rank 1: rank 0's statistics commands (the replica's MODEL extension).
  void follow(const tp2::Command& command) {
    require(command.values.empty() && (command.flags == tp2::session_stats_begin ||
                                       command.flags == tp2::session_stats_end),
            "V4.1 model command differs");
    if (command.flags == tp2::session_stats_begin) {
      begin_ = counters();
      return;
    }
    const auto total = counters();
    static_cast<void>(gather(mirage::counters_delta(total, begin_), total));
  }

 private:
  // The request's paging cost in one line (MB = 10^6 bytes, ms rounded down).
  static std::string summary(const mirage::ExpertStoreCounters& c) {
    const auto mb = [](std::uint64_t bytes) { return std::to_string(bytes / 1'000'000); };
    const auto ms = [](std::uint64_t ns) { return std::to_string(ns / 1'000'000); };
    return "decode lookups=" + std::to_string(c.decode_lookups) +
           " hits=" + std::to_string(c.decode_hits + c.decode_ring_hits) +
           " misses=" + std::to_string(c.decode_misses) + " miss_mb=" + mb(c.decode_miss_bytes) +
           " stall_ms=" + ms(c.decode_stall_ns) + " | prefill lookups=" +
           std::to_string(c.prefill_lookups) + " cache_hits=" + std::to_string(c.prefill_cache_hits) +
           " ready=" + std::to_string(c.prefill_ready) + " late=" + std::to_string(c.prefill_inflight) +
           " on_demand=" + std::to_string(c.prefill_on_demand) +
           " prefetched=" + std::to_string(c.prefill_prefetched) +
           " used=" + std::to_string(c.prefill_used) + " stream_mb=" + mb(c.prefill_bytes) +
           " stall_ms=" + ms(c.prefill_stall_ns) + " | io_busy_ms=" + ms(c.io_busy_ns) +
           " bulk_busy_ms=" + ms(c.io_bulk_busy_ns) + " | limiter pauses=" +
           std::to_string(c.limiter_pauses) + " throttled_ms=" + ms(c.limiter_throttled_ns) +
           " | spec issued=" + std::to_string(c.spec_issued) + " used=" + std::to_string(c.spec_used) +
           " promoted=" + std::to_string(c.spec_promoted) +
           " cancelled=" + std::to_string(c.spec_cancelled) + " wasted=" + std::to_string(c.spec_wasted) +
           " | prefill_spec issued=" + std::to_string(c.prefill_spec_issued) +
           " used=" + std::to_string(c.prefill_spec_used) +
           " promoted=" + std::to_string(c.prefill_spec_promoted) +
           " cancelled=" + std::to_string(c.prefill_spec_cancelled) +
           " wasted=" + std::to_string(c.prefill_spec_wasted);
  }

  // Rank 0's Engram row counters (all zero on rank 1, which reads no rows).
  [[nodiscard]] native::EngramRowStats engram() const noexcept {
    try {
      const auto& service = rank_.activation->engram_rows;
      return service ? service->stats() : native::EngramRowStats{};
    } catch (...) {
      return {};
    }
  }
  static native::EngramRowStats engram_minus(const native::EngramRowStats& end,
                                             const native::EngramRowStats& begin) noexcept {
    native::EngramRowStats delta{};
    delta.row_refs = end.row_refs - begin.row_refs;
    delta.cache_hits = end.cache_hits - begin.cache_hits;
    delta.row_reads = end.row_reads - begin.row_reads;
    delta.read_bytes = end.read_bytes - begin.read_bytes;
    delta.fills = end.fills - begin.fills;
    delta.fill_wait_ns = end.fill_wait_ns - begin.fill_wait_ns;
    return delta;
  }
  static std::string engram_json(const native::EngramRowStats& c) {
    return "{\"row_refs\":" + std::to_string(c.row_refs) +
           ",\"cache_hits\":" + std::to_string(c.cache_hits) +
           ",\"row_reads\":" + std::to_string(c.row_reads) +
           ",\"read_bytes\":" + std::to_string(c.read_bytes) +
           ",\"fills\":" + std::to_string(c.fills) +
           ",\"fill_wait_ns\":" + std::to_string(c.fill_wait_ns) + "}";
  }

  [[nodiscard]] mirage::ExpertStoreCounters counters() const noexcept {
    try {
      return rank_.pool ? rank_.pool->snapshot().counters : mirage::ExpertStoreCounters{};
    } catch (...) {
      return {};
    }
  }

  // Both ranks: [delta, total] of every rank, rank 0 first. Once the peer may
  // be inside the all-gather this rank always joins it, even after a local
  // copy failure, so the collective sequences never diverge.
  std::optional<Gathered> gather(const mirage::ExpertStoreCounters& delta,
                                 const mirage::ExpertStoreCounters& total) noexcept {
    Words mine{};
    const auto head = mirage::counter_words(delta);
    const auto tail = mirage::counter_words(total);
    std::copy(head.begin(), head.end(), mine.begin());
    std::copy(tail.begin(), tail.end(), mine.begin() + head.size());
    const auto& activation = *rank_.activation;
    const CUdeviceptr input = device_, output = device_ + sizeof(Words);
    // Stream-ordered upload: a pageable synchronous HtoD may return before its
    // DMA lands, and the all-gather runs on this (non-blocking) stream.
    bool ok = cuMemcpyHtoDAsync(input, mine.data(), sizeof(Words), stream_) == CUDA_SUCCESS;
    ok = activation.all_gather_fp32 != nullptr &&
         activation.all_gather_fp32(activation.tensor_parallel_opaque,
                                    reinterpret_cast<const void*>(input),
                                    reinterpret_cast<void*>(output), sizeof(Words) / sizeof(float),
                                    stream_) &&
         ok;
    ok = ok && cuStreamSynchronize(stream_) == CUDA_SUCCESS;
    Gathered all{};
    ok = ok && cuMemcpyDtoH(all.data(), output, sizeof(Gathered)) == CUDA_SUCCESS;
    if (!ok) return std::nullopt;
    return all;
  }

  Rank& rank_;
  CUstream stream_{};
  CUdeviceptr device_{};
  mirage::ExpertStoreCounters begin_{};
  native::EngramRowStats engram_begin_{};
  bool linked_{};
};

// Rank 0, before the ready line: tp2::warm_up (3-token prompt: a layer-major
// prefill, greedy and sampled steps, a full reset), so the first request's
// lazy allocations (CUDA modules, kernel local memory, cuBLAS, the sampler)
// land before serving on both ranks. Logs the cost and this host's
// MemAvailable before and after.
void warm_up_session(tp2::SessionReplica<v4st::SessionStates>& replica) {
  static constexpr std::array<std::int64_t, 3> prompt{0, 671, 4787};
  const auto before = tp2::mem_available_bytes();
  const auto start = std::chrono::steady_clock::now();
  tp2::warm_up(replica, prompt);
  const std::chrono::duration<double> seconds = std::chrono::steady_clock::now() - start;
  const auto after = tp2::mem_available_bytes();
  std::cerr << "V4.1 session warm-up: prefill, greedy and sampled steps, full reset in "
            << seconds.count() << " s; mem_available_gib " << before / double(1ULL << 30) << " -> "
            << after / double(1ULL << 30) << std::endl;
}

// Both ranks: one persistent session. Rank 0 warms it up, then serves stdio
// (`link` to rank 1) under Memory Rule H4 (`guard`); rank 1 follows. Returns
// the step count (the close proof). A failure runs `fail` while the session
// still exists: its teardown could otherwise wait on the lost peer.
std::uint64_t run_session(Rank& rank, tp2::ControlLink* link, const prefill::PrefillGateInputs& inputs,
                          tp2::MemoryGuard* guard, const Fail& fail, bool resident_gate = false) {
  rank.context->bind();
  auto session = rank.runtime->open_session();
  const auto logits = session.output(1);
  require(session.input_count() == 1 && session.output_count() == session_outputs(rank) && logits.rank == 2 &&
              static_cast<std::size_t>(logits.shape[1]) == vocab,
          "V4.1 session service ports differ");
  if (session.output_count() == 4) {
    // M6: the TP4 Plan's DSpark target row of the step just run, bf16
    // [1, 15360] (cat of the three target layers' hc means); M9 reads it
    // after session.run(1) exactly as the greedy port, before the next step.
    const auto main_hidden = session.output(main_hidden_output);
    require(main_hidden.device != nullptr && main_hidden.dtype == mirage::ScalarType::bf16 &&
                main_hidden.bytes == prefill::main_hidden_width * 2,
            "V4.1 session main_hidden port differs");
  }
  const bool resident = session.conversation_state_count() != 0;
  std::unique_ptr<prefill::ResidentSessionPort> resident_port;
  std::unique_ptr<SessionPort> legacy_port;
  if (resident) resident_port = std::make_unique<prefill::ResidentSessionPort>(session);
  else legacy_port = std::make_unique<SessionPort>(session);
  auto config = state_config(resident);
  if (resident) {
    require(session.snapshot().max_positions==524288 || session.snapshot().max_positions==1048576,
            "resident serving requires a real 512K or 1M Plan");
    static_cast<void>(prefill::admit_resident_checkpoints(
        resident_port->states(0), session.snapshot().max_positions, resident_port->count(), config,
        prefill::resident_budget_term(inputs.activation_manifest, "checkpoints")));
  }
  std::uint64_t copied_bytes = 0, binds = 0, bind_copy_bytes = 0;
  v4st::SessionPort& port = resident ? static_cast<v4st::SessionPort&>(*resident_port) : *legacy_port;
  v4st::SessionStates states(port, state_ops(&copied_bytes), config, resident_port.get());
  prefill::PrefillSession prefill(inputs, session, states);
  if (resident) resident_port->set_binder([&](std::size_t slot, std::uint64_t generation) {
    const auto before = copied_bytes;
    try { prefill.bind_state(slot, generation); }
    catch (...) { fail("resident binding failed: " + describe(std::current_exception())); throw; }
    bind_copy_bytes += copied_bytes-before;
    ++binds;
    v4st::ensure(copied_bytes==before, "ordinary resident binding copied history");
  });
  v4s::TokenSampler sampler(nullptr, nullptr, v4s::full_logits_layout);
  std::vector<prefill::CheckpointTarget> targets;
  std::unique_ptr<RequestStats> stats;
  if (!resident) {
    // RequestStats gathers a pair's counters (its buffers hold two ranks).
    require(rank.activation->tensor_parallel_world == tp2::kPairTpWorld,
            "V4.1 legacy (non-resident) serving is pair-only; world > 2 serves resident banks");
    stats = std::make_unique<RequestStats>(rank);
  }
  // Session owns diagnostics; neither error unwinding nor Rank teardown calls
  // the provider. Clean close is explicit after the replica has finished.
  std::unique_ptr<prefill::ResidentMetrics> metrics;
  const auto metrics_config = prefill::ResidentMetricsConfig::from_environment(
      resident && !resident_gate, rank.rank, rank.activation->tensor_parallel_world);
  if (metrics_config.enabled()) {
    metrics = std::make_unique<prefill::ResidentMetrics>(metrics_config, [&rank, &prefill] {
      require(rank.pool != nullptr, "resident metrics Expert store unavailable");
      nlohmann::json snapshot;
      snapshot["expert_store"] = nlohmann::json::parse(mirage::counters_json(rank.pool->snapshot().counters));
      const auto& rows = rank.activation->engram_rows;
      if (rank.rank == 0) {
        require(rows != nullptr, "resident metrics Engram row service unavailable");
        const auto c = rows->stats();
        snapshot["engram"] = {{"available", true},
          {"counters", {{"submitted_positions", c.submitted_positions},
                        {"row_refs", c.row_refs}, {"cache_hits", c.cache_hits},
                        {"row_reads", c.row_reads}, {"read_ios", c.read_ios}, {"read_bytes", c.read_bytes},
                        {"evictions", c.evictions}, {"window_restarts", c.window_restarts},
                        {"fills", c.fills}, {"filled_rows", c.filled_rows}, {"fill_wait_ns", c.fill_wait_ns},
                        {"max_backlog_rows", c.max_backlog_rows},
                        {"planner_capacity_waits", c.planner_capacity_waits},
                        {"read_errors", c.read_errors}, {"read_latency", c.read_latency}}}};
      } else {
        snapshot["engram"] = {{"available", false}, {"reason", "rank_not_owner"}, {"counters", nullptr}};
      }
      const auto& j=prefill.joint_stats();
      snapshot["joint_decode"]={{"calls",j.calls},{"rows",j.rows},{"failures",j.failures},
          {"attention_calls",j.attention_calls},{"router_calls",j.router_calls},{"router_rows",j.router_rows},
          {"expert_calls",j.expert_calls},{"required_experts",j.required_experts},
          {"head_calls",j.head_calls},{"head_rows",j.head_rows},{"widths",j.widths}};
      return snapshot;
    });
  }
  const auto* joint_cursor=std::getenv("MIRAGE_V41_CURSOR_STDIO");
  const auto speculation = prefill::speculation_from_environment();
  const auto spec_fault = prefill::spec_fault_from_environment();
  const auto joint_limit=prefill::joint_rows_configuration(session.conversation_state_count(),
      joint_cursor && std::string_view(joint_cursor)=="1",speculation.enabled);
  // M1: the DSpark target trace (MainHiddenSink above). Off unless the
  // directory is set and this rank is selected; needs the M6 TP4 Plan (output
  // 3) and the scalar decode path (no joint rows).
  std::unique_ptr<MainHiddenSink> sink;
  if (const char* trace_dir = std::getenv("MIRAGE_V41_MAIN_HIDDEN_TRACE");
      trace_dir != nullptr && *trace_dir != '\0' &&
      prefill::main_hidden_trace_rank_selected(rank.rank, std::getenv("MIRAGE_V41_MAIN_HIDDEN_TRACE_RANKS"))) {
    require(session.output_count() == 4,
            "MIRAGE_V41_MAIN_HIDDEN_TRACE needs the TP4 Plan's main_hidden output (M6)");
    require(joint_limit == 0, "MIRAGE_V41_MAIN_HIDDEN_TRACE does not cover joint decode (set MIRAGE_V41_JOINT_ROWS=0)");
    // D4: MIRAGE_V41_MAIN_HIDDEN_TRACE_TOPK=1 adds the sampled rows' top-k sidecar (fine-tune data).
    const char* topk_env = std::getenv("MIRAGE_V41_MAIN_HIDDEN_TRACE_TOPK");
    const std::string_view topk_text = topk_env ? topk_env : "";
    require(topk_text.empty() || topk_text == "0" || topk_text == "1", "MIRAGE_V41_MAIN_HIDDEN_TRACE_TOPK must be 0 or 1");
    sink = std::make_unique<MainHiddenSink>(fs::path(trace_dir), rank.rank, [&states] { return states.active(); },
                                            topk_text == "1");
    std::cerr << "V4.1 main_hidden trace: rank " << rank.rank << " records -> " << sink->writer.records_path()
              << " tokens -> " << sink->writer.tokens_path()
              << (sink->writer.topk() ? " topk -> " + sink->writer.topk_path().string() : std::string()) << std::endl;
  }
  // ---- M9b: the DSpark drafter behind the replica's draft hooks (dspark_bridge.hpp).
  // Present whenever MIRAGE_V41_DSPARK=1 loaded it (M3c); drafting itself is
  // MIRAGE_V41_SPECULATE=1 with MIRAGE_V41_DRAFTER=dspark (the default then).
  // The fence completes the target's export before the drafter's stream reads it.
  std::unique_ptr<dspark::DrafterBridge> bridge;
  if (rank.drafter) {
    require(session.output_count() == 4, "MIRAGE_V41_DSPARK=1 needs the TP4 Plan's main_hidden output (M6)");
    require(joint_limit == 0, "MIRAGE_V41_DSPARK=1 does not cover joint decode (set MIRAGE_V41_JOINT_ROWS=0)");
    require(rank.drafter->state_count() == session.conversation_state_count(),
            "V4.1 DSpark drafter states differ from the resident banks");
    // V2 coupled drafts: the request's words -> the plugin's sampling channel
    // (v4_sampler's decoding, so the drafter draws with the target's parameters).
    dspark::DrafterBridge::SetSampling set_sampling;
    if (auto channel = rank.activation->dspark_sampling)
      set_sampling = [channel](const std::optional<tp2::SamplingWords>& words) {
        if (!words) {
          *channel = native::DsparkSampling{};
          return;
        }
        const auto settings = v4s::decode_sampling(words->data());
        *channel = native::DsparkSampling{settings.greedy() ? 0U : 1U, settings.temperature, settings.top_p,
                                          settings.top_k, settings.seed};
      };
    bridge = std::make_unique<dspark::DrafterBridge>(
        *rank.drafter, [] { cuda(cuCtxSynchronize(), "DSpark draft fence failed"); }, fail, std::move(set_sampling));
    std::cerr << "V4.1 rank " << rank.rank << " DSpark coupled drafts: " << (bridge->can_couple() ? 1 : 0)
              << std::endl;
  }
  require(!(speculation.enabled && speculation.dspark_coupled) || (bridge != nullptr && bridge->can_couple()),
          "MIRAGE_V41_DSPARK_COUPLED=1 needs the DSpark drafter's coupled sampling channel on this rank");
  require(!(speculation.enabled && speculation.drafter == tp2::DrafterKind::dspark) || bridge != nullptr,
          "MIRAGE_V41_DRAFTER=dspark needs the DSpark drafter (MIRAGE_V41_DSPARK=1) on this rank");
  // J1 (MIRAGE_V41_JOINT_VERIFY=2|3, default 0): joint verifies of the
  // concurrently decoding banks' DSpark rows; needs DSpark drafting, the span
  // Windows (the prefill session configured the journals), no joint decode,
  // no main_hidden trace. Every rank must agree (the hello's feature bit).
  const auto joint_verify_banks = prefill::joint_verify_configuration(session.conversation_state_count());
  if (joint_verify_banks != 0) {
    require(speculation.enabled && speculation.drafter == tp2::DrafterKind::dspark && bridge != nullptr,
            "MIRAGE_V41_JOINT_VERIFY needs MIRAGE_V41_SPECULATE=1 with the DSpark drafter (MIRAGE_V41_DSPARK=1)");
    require(joint_limit == 0 && sink == nullptr && resident,
            "MIRAGE_V41_JOINT_VERIFY excludes MIRAGE_V41_JOINT_ROWS and MIRAGE_V41_MAIN_HIDDEN_TRACE");
    require(prefill.joint_verify_banks() == joint_verify_banks,
            "MIRAGE_V41_JOINT_VERIFY: the prefill session has no joint verify driver (span Windows)");
    // J2: the span's collective sequence depends on it; every rank prints it.
    std::cerr << "V4.1 J2 joint attention: rank=" << rank.rank
              << " banks_call=" << (prefill.joint_attention_banks() ? 1 : 0) << std::endl;
  }
  auto hooks = replica_hooks(rank.rank, session, prefill, sampler, targets, fail,
                             rank.route_log.get(), metrics.get(), sink.get(), bridge.get(), joint_verify_banks);
  // D1: suffix drafts beside DSpark's (suffix_drafter.hpp; MIRAGE_V41_DSPARK_SUFFIX=0 disables).
  // Every rank wraps its hooks alike (rank-invariant drafts; the followers check them).
  std::unique_ptr<dspark::SuffixLayer> suffix;
  if (speculation.enabled && speculation.drafter == tp2::DrafterKind::dspark && bridge != nullptr) {
    auto suffix_config = dspark::SuffixLayer::config_from_environment();
    if (suffix_config.enabled) {
      suffix = std::make_unique<dspark::SuffixLayer>(suffix_config, session.conversation_state_count(),
                                                     [&states] { return states.active(); });
      suffix->install(hooks);
    }
    std::cerr << "V4.1 rank " << rank.rank << " DSpark suffix drafts: " << (suffix ? 1 : 0)
              << " mode=" << static_cast<int>(suffix_config.mode) << " k_max=" << suffix_config.k_max
              << " pad_rows=" << suffix_config.pad_rows << (suffix_config.pad_rows ? " (T(k) PROBE, not production)" : "")
              << std::endl;
  }
  prefill::configure_speculation(hooks, speculation, spec_fault,
                                 [&prefill](bool all) { prefill.set_spec_fault_all(all); });
  if (resident) {
    hooks.state_snapshot = [&](std::size_t slot) {
      const auto value = resident_port->snapshot(slot);
      return tp2::ReplicaStateSnapshot{value.generation, value.position, value.max_positions};
    };
    if(joint_limit) {
      hooks.max_joint_rows=joint_limit;
      hooks.joint_abort=[&prefill] {prefill.poison_joint();};
      hooks.joint_step=[&](std::span<const tp2::ReplicaJointRow> input) {
        require(input.size()>=2 && input.size()<=joint_limit,"joint native width differs");
        std::array<prefill::JointModelRow,prefill::max_span_rows> rows{};
        std::array<v4s::SamplingSettings,prefill::max_span_rows> sampling{};
        // Validate ALL sampling words before the first row can enter the GPU.
        for(std::size_t i=0;i<input.size();++i) {
          const auto& r=input[i]; rows[i]={r.slot,r.generation,r.position,r.token};
          if(r.sampling) {
            const auto value=prefill::validate_joint_sampling(*r.sampling);
            sampling[i]={value.temperature,value.top_p,value.top_k,value.seed};
          }
        }
        try {
          const auto execute=[&] {
            const auto incoming=states.active();
            const auto head=prefill.joint({rows.data(),input.size()});
            require(head.usable_rows==input.size() && head.logits.count==input.size()*vocab &&
                    head.row_stride_bytes==vocab*sizeof(float),"joint full logits differ");
            const auto drawn=prefill::sample_joint_head({rows.data(),input.size()},head,
              [&](std::size_t i,const prefill::LogitsView& logits,std::uint64_t position) {
                model::BufferView view{};view.device=const_cast<void*>(logits.data);
                view.bytes=logits.count*sizeof(float);view.dtype=mirage::ScalarType::fp32;view.rank=2;
                view.shape[0]=1;view.shape[1]=vocab;view.element_strides[0]=vocab;view.element_strides[1]=1;
                return sampler.draw(view,sampling[i],position);
              },[&]{prefill.poison_joint();});
            service::JointDecodeResult result; result.count=input.size();
            for(std::size_t i=0;i<input.size();++i) {
              const auto snapshot=resident_port->snapshot(input[i].slot);
              require(snapshot.generation==input[i].generation && snapshot.position==input[i].position+1,
                      "joint final snapshot differs");
              result.rows[i]={input[i].slot,snapshot.generation,snapshot.position,drawn[i]};
            }
            require(states.active()==incoming,"joint changed incoming active bank");
            return result;
          };
          return metrics?metrics->joint_decode(input.size(),execute):execute();
        } catch(...) {prefill.poison_joint();fail("joint decode failed: "+describe(std::current_exception()));throw;}
      };
      std::cerr << "v41_joint_metadata replica_row_bytes=" << sizeof(tp2::ReplicaJointRow)
                << " sampling_bytes=" << sizeof(v4s::SamplingSettings)*prefill::max_span_rows
                << " result_bytes=" << sizeof(service::JointDecodeResult)
                << " command_max_words=81 ready_words=4 completion_max_words=36 command_max_bytes=" << 81*sizeof(std::int64_t)
                << " ready_bytes=" << 4*sizeof(std::int64_t) << " completion_max_bytes=" << 36*sizeof(std::int64_t)
                << " max_rows=" << joint_limit << std::endl;
    }
  } else hooks.extension = [&stats](const tp2::Command& command) { stats->follow(command); };
  tp2::SessionReplica<v4st::SessionStates> replica(states, rank.rank == 0 ? link : nullptr,
                                                   std::move(hooks));
  replica.describe(std::cerr);
  const auto log_speculation = [&] {
    if (!replica.verifies()) return;
    std::cerr << "V4.1 speculation: rank=" << rank.rank << " verifies=" << replica.verifies()
              << " rows=" << replica.verify_rows() << " kept=" << replica.kept_rows()
              << " usable=" << replica.usable_rows() << " draft_hits=" << replica.draft_hits()
              << " span_window_layers=" << (rank.store ? rank.store->span_window_dispatches() : 0);
    if (speculation.controller)
      std::cerr << " adapt_k=" << speculation.controller->k()
                << " adapt_ema_accept=" << speculation.controller->ema_accept()
                << " adapt_probe=" << speculation.controller->probing();
    std::cerr << " spec_fault=" << prefill.spec_fault() << " spec_fault_locked=" << spec_fault.locked;
    if (replica.dspark_verifies() != 0) {
      std::cerr << ' ';
      replica.describe_dspark(std::cerr);
    }
    std::cerr << std::endl;
  };
  // This host's MemAvailable with every session buffer allocated, before the
  // warm-up (rank 1 replays it as its first commands).
  std::cerr << "V4.1 rank " << rank.rank << " session open: mem_available_gib="
            << tp2::mem_available_bytes() / double(1ULL << 30) << std::endl;
  try {
    const auto* cursor_env = std::getenv("MIRAGE_V41_CURSOR_STDIO");
    const bool cursor_stdio = cursor_env && std::string_view(cursor_env) == "1";
    require(!cursor_stdio || resident, "MIRAGE_V41_CURSOR_STDIO=1 requires resident serving");
    require(!speculation.enabled || replica.can_speculate(),
            "MIRAGE_V41_SPECULATE=1 needs the verify path (this build has none)");
    if (rank.rank != 0) {
      const auto proof = replica.follow(*link, guard);
      log_speculation();
      if (metrics) metrics->close();
      if (resident_gate) {
        const auto memory = rank.runtime->state_bank_memory();
        std::cerr << "v41_resident_gate_memory rank=" << rank.rank << " diagnostics=aggregate bank_bytes=" << memory.total_bytes
                  << " checkpoint_bytes=" << states.reserved_bytes() << " binds=" << binds
                  << " bind_history_copy_bytes=" << bind_copy_bytes << std::endl;
        for (std::size_t slot=0; slot<resident_port->count(); ++slot) {
          const auto snapshot = resident_port->snapshot(slot);
          std::cerr << "v41_resident_gate_snapshot rank=" << rank.rank << " slot=" << slot << " generation=" << snapshot.generation
                    << " position=" << snapshot.position << " capacity=" << snapshot.max_positions << std::endl;
        }
        std::cerr << "v41_resident_gate_close rank=" << rank.rank << " proof=" << proof << std::endl;
      }
      return proof;
    }
    replica.negotiate();
    // M9b: DSpark drafting on (every rank advertised the drafter, else this
    // fails closed); the warm-up then also runs the drafter's first steps.
    if (speculation.enabled && speculation.drafter == tp2::DrafterKind::dspark) {
      replica.enable_dspark(speculation.dspark);
      // M14: the negotiated bank (every rank agreed in the hello).
      std::cerr << "V4.1 DSpark: follower_ahead=" << (replica.draft_ahead() ? 1 : 0)
                << " coupled=" << (replica.draft_coupled() ? 1 : 0) << std::endl;
      // J1: fails closed unless every rank advertised the joint verify hooks.
      if (joint_verify_banks != 0) replica.enable_joint_verify(joint_verify_banks);
      std::cerr << "V4.1 J1 joint verify: banks=" << replica.joint_verify_banks() << std::endl;
    }
    warm_up_session(replica);
    if (rank.group_target) {
      // Rule H at readiness: every host of the group keeps 16 GiB available
      // after activation and the warm-up's lazy allocations.
      const auto local = tp2::mem_available_bytes();
      const auto followers = replica.peer_memory();
      require(followers.has_value(), "V4.1 TP4 combined follower health unavailable");
      std::cerr << "V4.1 TP4 Rule H after warm-up: rank0_mem_available_gib=" << local / double(tp4::gib)
                << " min_follower_mem_available_gib=" << followers->available / double(tp4::gib)
                << " follower_refuse=" << followers->refuse << std::endl;
      require(local >= tp4::mem_available_floor_bytes && followers->available >= tp4::mem_available_floor_bytes &&
                  !followers->refuse,
              "Rule H: a TP4 host is below 16 GiB MemAvailable after warm-up");
    }
    if(joint_limit) {
      for(const auto width:std::array<std::size_t,2>{2,joint_limit}) {
        std::array<service::JointDecodeRow,prefill::max_span_rows> rows{};
        for(std::size_t i=0;i<width;++i) {
          const auto state=replica.joint_state(i);
          require(state && state->healthy,"joint warmup state unavailable");
          rows[i]={i,state->generation,state->position,static_cast<std::int64_t>(671+i),{1.F,.95F,0,7+i}};
        }
        static_cast<void>(replica.run_joint({rows.data(),width}));
        if(joint_limit==2) break;
      }
      for(std::size_t slot=0;slot<joint_limit;++slot) replica.reset(slot,true);
      replica.select(0);
    }
    if (resident_gate) {
      require(resident && resident_port->count()>=2, "resident gate requires at least two states");
      // D2: with MIRAGE_V41_DSPARK_PAD_ROWS the gate generates through the speculation path.
      const bool span_gate = suffix && suffix->config().pad_rows != 0;
      prefill::run_resident_gate(replica, vocab, guard, std::cerr,
                                 span_gate ? speculation : tp2::SpeculationConfig{});
      // D2 span gate (MIRAGE_V41_DSPARK_PAD_ROWS=15 + MIRAGE_V41_DSPARK_FIXED_K=15 with
      // JOINT_VERIFY=2): the resident gate's isolated and alternating generations
      // then run every single verify at 16 rows and every joint verify at two
      // 8-row banks through the real bindings; the gate above proved identity
      // (alternating == isolated, cancel/fork/rollback), this proves the wide
      // paths actually ran (a gate that never reached them proves nothing).
      if (suffix && suffix->config().pad_rows != 0) {
        const auto pad = suffix->config().pad_rows;
        const auto hist = replica.dspark_k_histogram();
        const auto joint = replica.joint_verifies();
        std::cerr << "v41_span_gate pad_rows=" << pad << " single_verifies_at_pad=" << hist.at(pad)
                  << " joint_verifies=" << joint << " joint_banks_configured=" << joint_verify_banks << std::endl;
        require(hist.at(pad) > 0, "D2 span gate: no single verify ran at pad_rows + 1 rows");
        require(joint_verify_banks < 2 || joint > 0, "D2 span gate: no joint verify ran (two banks x 8 rows)");
        std::cerr << "v41_span_gate_result=PASS" << std::endl;
      }
      if (const auto followers = replica.peer_memory())
        std::cerr << "v41_resident_gate_health followers=" << (link ? link->followers() : 0)
                  << " min_follower_mem_available=" << followers->available << " refuse=" << followers->refuse
                  << " cancel=" << followers->cancel << std::endl;
      const auto memory = rank.runtime->state_bank_memory();
      std::cerr << "v41_resident_gate_memory rank=0 diagnostics=aggregate bank_bytes=" << memory.total_bytes
                << " checkpoint_bytes=" << states.reserved_bytes()
                << " binds=" << binds << " bind_history_copy_bytes=" << bind_copy_bytes << std::endl;
      for (std::size_t slot=0; slot<resident_port->count(); ++slot) {
        const auto snapshot = resident_port->snapshot(slot);
        std::cerr << "v41_resident_gate_snapshot rank=0 slot=" << slot << " generation=" << snapshot.generation
                  << " position=" << snapshot.position << " capacity=" << snapshot.max_positions << std::endl;
      }
      const auto proof = replica.steps();
      replica.close();
      std::cerr << "v41_resident_gate_close rank=0 proof=" << proof << std::endl;
      return proof;
    }
    std::function<void(std::string_view)> begin_stats;
    std::function<std::string(std::string_view)> end_stats;
    if (stats) {
      begin_stats = [&](std::string_view) { stats->begin(replica); };
      end_stats = [&](std::string_view id) { return stats->end(replica, id); };
    } else std::cerr << "V4.1 resident diagnostics=aggregate request_stats=off" << std::endl;
    if (rank.group_target)
      std::cerr << "V4.1 TP4 readiness: target " << rank.group_target->sha256
                << " overlay=" << (rank.group_target->overlay_sha256.empty() ? "none" : rank.group_target->overlay_sha256)
                << " admitted natively on every rank; no frontend provenance variant exists for a TP group yet"
                << std::endl;
    std::optional<service::SessionBackendInfo::Provenance> provenance;
    std::string ready_model = model_id;
    if (rank.target_manifest) {
      const auto& p = *rank.target_manifest;
      ready_model = p.model_id;
      provenance = service::SessionBackendInfo::PairProvenance{
          p.schema_version, "mirage.v41.target", p.model_id, p.source_revision, p.kernel_id, p.target_sm,
          p.code_arch, p.overlay_sha256, p.quantization_id, p.build_id, p.layout_sha256,
          p.served_model, p.package_sha256, p.activation_sha256, p.block_bytes,
          p.workspace_bytes_per_token, p.release_build_id, p.architecture_profile, p.composition_sha256, p.source_layout_sha256};
    }
    const auto steps = tp2::serve_leader(
        replica, ready_model, vocab,
        [&replica, &prefill, &speculation, &spec_fault](std::ostream& log, const std::vector<std::uint64_t>& positions) {
          log << "V4.1 session service ready: max_positions=" << positions.front()
              << " slots=" << positions.size() << " vocab=" << vocab << " ced=" << prefill.ced()
              << " rollback=" << (replica.states().exact_rollback() ? "exact" : "recompute")
              << " prefill_chunk=" << replica.max_run_tokens()
              << " sampling=" << replica.can_sample() << " speculate=" << speculation.enabled
              << " spec_adapt=" << speculation.adapt.enabled
              << " spec_fault=" << prefill.spec_fault() << " spec_fault_locked=" << spec_fault.locked;
          if (speculation.enabled) {
            log << " drafter=" << (speculation.drafter == tp2::DrafterKind::dspark ? "dspark" : "lookup")
                << " spec_k=" << speculation.draft.k << " spec_nmin=" << speculation.draft.nmin;
            if (speculation.controller) log << " spec_k_now=" << speculation.controller->k();
            if (speculation.drafter == tp2::DrafterKind::dspark)
              log << " dspark_k=" << speculation.dspark.k_max << " dspark_on=" << replica.dspark_enabled();
          }
          log << " dspark_drafter=" << replica.can_draft();
          log << std::endl;
        },
        std::cin, std::cout, std::cerr, guard, begin_stats, end_stats, speculation,
        cursor_stdio ? (joint_limit ? tp2::SessionStdioMode::cursor_v4 : tp2::SessionStdioMode::cursor_v3) : tp2::SessionStdioMode::serial_v2,
        std::move(provenance));
    replica.close();
    if (metrics) metrics->close();
    log_speculation();
    if (sampler.draws())
      std::cerr << "V4.1 session sampler: draws=" << sampler.draws()
                << " mean_us=" << sampler.mean_us() << std::endl;
    return steps;
  } catch (...) {
    fail("session failed: " + describe(std::current_exception()));
    throw;
  }
}

// ---- module A2: a stage of a pipeline of TP4 groups ---------------------------
// docs/plans/2026-10-27-tp-world-n.md. P stages, each a TP4 group with its own
// NCCL communicator and session star (the process's ordinary --cluster
// links), the stage's layers only (the group target's "pipeline" object).
//   * Stage 0 owns the frontend (rank 0: cursor stdio), the session replica
//     and the Engram rows; its four ranks replay every command as today. Each
//     rank's PipelineBridge forwards its lane's work to the same rank of the
//     next stage: DECODE carries the token and the layer-(b-1) hc rows and
//     pre-mix weights (replicated after every layer's R4 fold, so every lane
//     sends identical bytes), PREFILL the super-chunk's boundary rows, and
//     every bank mutation (select/reset/fork/restore/checkpoint) goes along.
//   * The last stage runs its layers, the LM head (the shared BF16 head as
//     today) and the sampler: greedy tokens return in the DECODE completion,
//     sampled tokens in the DRAW completion, to every stage-0 lane.
//   * Every completion carries the remote bank-inventory digest; stage 0
//     compares it with its own before publishing anything (fail-stop).
//   * The last stage's four ranks agree on every command over their star
//     (PipelineAgreement) before any lane runs; a disagreement fails closed.
//   * Lanes are TCP (the RDMA peer is not in the production build); the two
//     processes of one lane share a host in the (4,2)-on-4-Sparks layout and
//     use loopback. The downstream rank listens after its activation; the
//     upstream rank connects after its own, so the first mutation only
//     happens once both are ready.
// Speculation, joint decode and the DSpark drafter are refused across stages.

// The serve's synchronous device copies for the stage boundary (the same
// fences as session_step: a pageable upload lands before the next run).
prefill::PipelineCopies stage_copies() {
  return {[](void* device, std::span<const std::byte> host) {
            cuda(cuMemcpyHtoD(reinterpret_cast<CUdeviceptr>(device), host.data(), host.size()),
                 "stage boundary upload failed");
          },
          [](std::span<std::byte> host, const void* device) {
            cuda(cuMemcpyDtoH(host.data(), reinterpret_cast<CUdeviceptr>(device), host.size()),
                 "stage boundary download failed");
          },
          [] { cuda(cuCtxSynchronize(), "stage boundary synchronization failed"); }};
}

// D2 on the last stage: the decode head runs the shared in-house BF16 kernel as
// today's TP4 serve does with the drafter's BF16 quarter. A stage has no
// drafter; its BF16 quarter is the target's FP32 quarter narrowed back, which
// is exact because that quarter is the BF16 checkpoint's widening (every low
// half is zero, checked here element by element). MIRAGE_V41_HEAD_SHARED=0
// keeps the cuBLAS head (not today's bits).
void bind_stage_shared_head(Rank& rank, const prefill::PipelinePlacement& placement) {
  const auto& shared = rank.activation->shared_head;
  if (!placement.has_head()) return;
  if (shared == nullptr) {
    std::cerr << "V4.1 stage " << placement.stage << " rank " << rank.rank
              << " shared head: off (MIRAGE_V41_HEAD_SHARED=0): cuBLAS decode head, not today's TP4 bits" << std::endl;
    return;
  }
  constexpr std::size_t rows = vocab / tp4::world, elements = rows * hidden;
  const auto view_id = "resident.head.weight.rank" + std::to_string(rank.rank);
  const auto head = rank.runtime->export_operand(view_id);
  require(head.dtype == mirage::ScalarType::fp32 && head.rank == 2 && head.shape[0] == static_cast<std::int64_t>(rows) &&
              head.shape[1] == static_cast<std::int64_t>(hidden) && head.element_strides[1] == 1 &&
              head.element_strides[0] == static_cast<std::int64_t>(hidden) && head.bytes >= elements * 4 &&
              head.device != nullptr,
          "the last stage's head view is not this rank's FP32 quarter: " + head.view_id);
  auto owner = std::make_shared<DeviceResidentImage>();
  owner->context = rank.context;
  cuda(cuMemAlloc(&owner->base, elements * 2), "stage BF16 head allocation failed");
  constexpr std::size_t chunk = std::size_t{1} << 22;  // elements per copy
  std::vector<std::uint32_t> wide(chunk);
  std::vector<std::uint16_t> narrow(chunk);
  for (std::size_t at = 0; at < elements; at += chunk) {
    const auto count = std::min(chunk, elements - at);
    cuda(cuMemcpyDtoH(wide.data(), reinterpret_cast<CUdeviceptr>(head.device) + at * 4, count * 4),
         "stage FP32 head download failed");
    for (std::size_t i = 0; i < count; ++i) {
      require((wide[i] & 0xffffU) == 0, "the FP32 head quarter is not a BF16 widening (element " +
                                            std::to_string(at + i) + ")");
      narrow[i] = static_cast<std::uint16_t>(wide[i] >> 16);
    }
    cuda(cuMemcpyHtoD(owner->base + at * 2, narrow.data(), count * 2), "stage BF16 head upload failed");
  }
  shared->bf16_quarter = reinterpret_cast<const void*>(owner->base);
  shared->owner = std::move(owner);
  std::cerr << "V4.1 stage " << placement.stage << " rank " << rank.rank
            << " shared head: BF16 quarter narrowed from the FP32 quarter (exact, " << elements * 2 << " B)" << std::endl;
}

// One rank's stage: the session, its resident banks and V8's prefill over the
// stage's layers, behind the pipeline's execution seam.
class TpStageSession final : public prefill::PipelineStageExecution {
 public:
  TpStageSession(Rank& rank, const prefill::PrefillGateInputs& inputs, const prefill::PipelinePlacement& placement)
      : placement_(placement),
        session_(open(rank, placement)),
        port_(session_),
        config_(checked_config(port_, session_, inputs)),
        states_(port_, state_ops(), config_, &port_),
        prefill_(inputs, session_, states_),
        abort_(inputs.collectives.abort) {
    port_.set_binder([this](std::size_t slot, std::uint64_t generation) { prefill_.bind_state(slot, generation); });
    if (placement_.has_head())
      sampler_ = std::make_unique<v4s::TokenSampler>(nullptr, nullptr, v4s::full_logits_layout);
  }
  prefill::StageSpec spec() const noexcept override { return placement_.spec(); }
  prefill::PipelinePlacement placement() const noexcept override { return placement_; }
  std::size_t banks() const noexcept override { return session_.conversation_state_count(); }
  void producer_step(std::int64_t token, std::span<std::byte> hidden_rows, std::span<std::byte> pre_mix) override {
    ready(true);
    try { prefill::pipeline_producer_step(session_, token, stage_copies(), hidden_rows, pre_mix); }
    catch (...) { abort(); throw; }
  }
  std::int64_t consumer_step(std::span<const std::byte> hidden_rows, std::span<const std::byte> pre_mix) override {
    ready(false);
    try { return prefill::pipeline_consumer_step(session_, stage_copies(), hidden_rows, pre_mix); }
    catch (...) { abort(); throw; }
  }
  std::int64_t draw(const tp2::SamplingWords& words, std::uint64_t position) override {
    ready(false);
    require(position == session_.snapshot().position, "stage sampling position differs");
    try { return sampler_->draw(session_.output(1), v4s::decode_sampling(words.data()), position); }
    catch (...) { abort(); throw; }
  }
  prefill::PrefillResult run_prefill(std::span<const std::int64_t> tokens,
                                     std::span<const prefill::CheckpointTarget> checkpoints) override {
    ready(true);
    return prefill_.run(tokens, checkpoints);
  }
  prefill::PrefillResult run_consumer(std::uint64_t position, std::uint64_t rows,
                                      std::span<const prefill::CheckpointTarget> checkpoints) override {
    ready(false);
    return prefill_.run_consumer(position, rows, checkpoints);
  }
  void boundary_import(prefill::PrefillDriver::BoundaryTransfer transfer) override {
    prefill_.set_boundary_import(std::move(transfer));
  }
  void boundary_export(prefill::PrefillDriver::BoundaryTransfer transfer) override {
    prefill_.set_boundary_export(std::move(transfer));
  }
  tp2::ReplicaStateSnapshot snapshot(std::size_t slot) const override {
    require(!failed_, "stage session failed");
    const auto s = port_.snapshot(slot);
    return {s.generation, s.position, s.max_positions};
  }
  std::size_t active() const override { return port_.active(); }
  void abort() noexcept override {
    failed_ = true;
    try { if (abort_) abort_(); } catch (...) {}
  }
  v4st::SessionStates& states() noexcept { return states_; }

 private:
  static model::ModelSession open(Rank& rank, const prefill::PipelinePlacement& placement) {
    rank.context->bind();
    auto session = rank.runtime->open_session();
    prefill::validate_tp_stage_ports(placement, session);
    require(session.snapshot().max_positions == tp4::positions && session.conversation_state_count() >= 1 &&
                session.conversation_state_count() <= tp4::resident_states,
            "V4.1 stage session needs the 1,048,576-position Plan and one to three resident banks");
    return session;
  }
  static v4st::Config checked_config(prefill::ResidentSessionPort& port, model::ModelSession& session,
                                     const prefill::PrefillGateInputs& inputs) {
    auto config = state_config(true);  // the whole model's checkpoint policy, unchanged
    static_cast<void>(prefill::admit_resident_checkpoints(
        port.states(0), session.snapshot().max_positions, port.count(), config,
        prefill::resident_budget_term(inputs.activation_manifest, "checkpoints")));
    return config;
  }
  void ready(bool producer) const {
    require(!failed_ && (producer ? placement_.exports_boundary() && placement_.first()
                                  : placement_.imports_boundary() && placement_.last()),
            "stage role/health differs");
  }
  prefill::PipelinePlacement placement_;
  model::ModelSession session_;
  prefill::ResidentSessionPort port_;
  v4st::Config config_;
  v4st::SessionStates states_;
  prefill::PrefillSession prefill_;
  std::function<void()> abort_;
  std::unique_ptr<v4s::TokenSampler> sampler_;
  bool failed_{};
};

std::string hex_digest(std::span<const std::byte> bytes);

struct TpStageLane final {
  prefill::PipelinePlacement placement;
  prefill::TpStageLinkEndpoint endpoint;   // up (the last stage) or down (stage 0)
  wire::Digest key{}, operator_nonce{};
  std::string release_build_id;
};

// The pinned boundary body (link frames and boundary staging share it).
struct PinnedBody final {
  void* data{};
  PinnedBody() { cuda(cuMemHostAlloc(&data, prefill::pipeline_boundary_staging_bytes, 0), "stage boundary staging failed"); }
  ~PinnedBody() { if (data) static_cast<void>(cuMemFreeHost(data)); }
  PinnedBody(const PinnedBody&) = delete;
  PinnedBody& operator=(const PinnedBody&) = delete;
  std::span<std::byte> body() const { return {static_cast<std::byte*>(data), prefill::pipeline_boundary_staging_bytes}; }
};

// Every rank of a stage: stage 0 serves (rank 0) or follows (ranks 1..3) the
// session through its lane; the last stage executes its lane's commands.
// Returns the close proof (stage 0: the replica's steps; the last stage: 0).
std::uint64_t run_tp_stage(Rank& rank, tp2::ControlLink* link, prefill::PrefillGateInputs inputs,
                           tp2::MemoryGuard* guard, const Fail& fail, const TpStageLane& lane) {
  const auto& placement = lane.placement;
  require(link != nullptr && guard != nullptr && inputs.stage != nullptr && *inputs.stage == placement &&
              placement.tp_rank == rank.rank && placement.tp_world == tp4::world &&
              lane.endpoint.downstream == placement.first() && placement.pipelined(),
          "V4.1 stage serving inputs differ");
  rank.context->bind();
  bind_stage_shared_head(rank, placement);
  TpStageSession session(rank, inputs, placement);
  const auto banks = session.banks();
  const auto identity =
      prefill::tp_stage_link_identity(lane.operator_nonce, lane.release_build_id, placement, lane.endpoint.downstream, banks);
  const tp2::EndpointConfig endpoint{{lane.endpoint.local, lane.endpoint.peer, lane.endpoint.port}, lane.key,
                                     identity.target, identity.connection};
  PinnedBody body;
  // A stage prefill chunk or the first request's lazy allocations may take
  // longer than TP2 x PP2's 30 s per exchange; fail-stop still bounds it.
  prefill::PipelineConnection connection{endpoint.key, endpoint.deployment, endpoint.connection, identity.contract,
                                         rank.rank, std::chrono::milliseconds(300000), std::chrono::milliseconds(5000),
                                         tp4::world};
  std::atomic_bool cancelled{};
  std::cerr << "V4.1 stage " << placement.stage << "/" << placement.stages << " rank " << rank.rank << " layers ["
            << placement.layer_begin << "," << placement.layer_end << ") banks=" << banks << ": "
            << (placement.first() ? "connecting to " : "listening for ") << lane.endpoint.peer << ":"
            << lane.endpoint.port << " (TCP) wire_connection=" << hex_digest(identity.connection) << std::endl;
  // The downstream rank listens; the upstream rank retries until it does.
  auto socket = tp2::detail::connect_peer<wire::PeerConnection>(!placement.first(), endpoint, tp2::activation_deadline(),
                                                                cancelled, prefill::pipeline_frame_limits,
                                                                tp2::ConnectRetry::until_deadline);
  prefill::SocketPipelinePeer peer(*socket);
  std::cerr << "V4.1 stage " << placement.stage << " rank " << rank.rank << " lane connected" << std::endl;
  try {
    if (!placement.first()) {
      prefill::PipelineWorkerChannel channel(peer, body.body(), connection, cancelled);
      prefill::PipelineStates states(session.states(), [&](std::size_t slot) { return session.snapshot(slot); },
                                     [&] { session.abort(); }, rank.rank, nullptr, tp4::world);
      prefill::PipelineAgreement agreement(*link, rank.rank, tp4::world);
      prefill::PipelineWorker worker(
          session, channel,
          {[&](const prefill::Message& m) { agreement(m, channel.active_deadline()); },
           [&](prefill::PipelineKey key, std::int64_t token) { return states.completion(key, token); },
           [&](const prefill::PipelineMutation& m) { states.apply(m); }, [&] { return guard->sample(); }});
      std::cerr << "V4.1 stage " << placement.stage << " rank " << rank.rank << " serving its lane" << std::endl;
      while (worker.serve_one()) {
      }
      socket->close();
      return 0;
    }
    prefill::PipelineLink pipeline_link(peer, body.body(), connection, cancelled);
    prefill::PipelineStates states(session.states(), [&](std::size_t slot) { return session.snapshot(slot); },
                                   [&] { session.abort(); }, rank.rank, &pipeline_link, tp4::world);
    prefill::PipelineBridge bridge(session, pipeline_link, body.body(), states.producer_hooks());
    auto hooks = prefill::pipeline_hooks(bridge);
    hooks.label = "V4.1 stage 0";
    hooks.memory_snapshot = [&] { return prefill::merge_memory(guard->sample(), bridge.remote_health()); };
    const auto native_abort = hooks.command_abort;
    hooks.command_abort = [&, native_abort] {
      native_abort();
      fail("stage 0 replica failed");
    };
    tp2::SessionReplica<prefill::PipelineStates> replica(states, rank.rank == 0 ? link : nullptr, std::move(hooks));
    // Every stage-0 lane issues the same real inventory mutation before the
    // hello; the last stage's lanes agree first, then return their digests.
    states.select(states.active());
    std::uint64_t proof{};
    if (rank.rank != 0) {
      proof = replica.follow(*link, guard);
    } else {
      replica.negotiate();
      const auto local = replica.local_memory(), remote = replica.peer_memory();
      require(local && remote && !local->refuse && !remote->refuse, "V4.1 stage pipeline memory admission refused");
      tp2::warm_up(replica, std::array<std::int64_t, 3>{0, 671, 4787});
      // Rule H at readiness on every host of both stages (each lane's health
      // includes its last-stage partner's).
      const auto followers = replica.peer_memory();
      const auto own = replica.local_memory();
      require(followers && own && followers->available >= tp4::mem_available_floor_bytes &&
                  own->available >= tp4::mem_available_floor_bytes && !followers->refuse && !own->refuse,
              "Rule H: a pipeline host is below 16 GiB MemAvailable after warm-up");
      std::cerr << "V4.1 stage pipeline Rule H after warm-up: min_mem_available_gib="
                << std::min(followers->available, own->available) / double(tp4::gib) << std::endl;
      const auto* cursor_env = std::getenv("MIRAGE_V41_CURSOR_STDIO");
      const bool cursor_stdio = cursor_env && std::string_view(cursor_env) == "1";
      proof = tp2::serve_leader(
          replica, std::string(model_id), vocab,
          [&](std::ostream& log, const std::vector<std::uint64_t>& positions) {
            log << "V4.1 session service ready: max_positions=" << positions.front() << " slots=" << positions.size()
                << " vocab=" << vocab << " pipeline_stages=" << placement.stages
                << " prefill_chunk=" << replica.max_run_tokens() << " sampling=" << replica.can_sample()
                << " speculate=0" << std::endl;
          },
          std::cin, std::cout, std::cerr, guard, {}, {}, {},
          cursor_stdio ? tp2::SessionStdioMode::cursor_v3 : tp2::SessionStdioMode::serial_v2);
      replica.close();
    }
    pipeline_link.shutdown();
    return proof;
  } catch (...) {
    cancelled = true;
    fail("stage session failed: " + describe(std::current_exception()));
    throw;
  }
}

// V8's layer-major prefill gate (S3). Both ranks call it with their collective
// hooks; it opens its own session and returns 0 on PASS (the close proof, so
// ranks that disagree fail finish()).
std::uint64_t run_prefill_gate(Rank& rank, const prefill::PrefillGateInputs& inputs) {
  rank.context->bind();
  return static_cast<std::uint64_t>(prefill::run_prefill_gate_main(inputs, std::cout));
}

// One rank as V8's bindings see it.
prefill::PrefillGateInputs binding_inputs(Rank& rank, const Collectives& hooks,
                                          std::function<void()> abort, std::size_t max_words,
                                          const fs::path& activation) {
  prefill::PrefillGateInputs inputs{rank.rank,
                                    rank.runtime.get(),
                                    rank.pool,
                                    rank.activation.get(),
                                    {hooks.opaque, hooks.all_reduce_bf16, hooks.all_reduce_fp32, hooks.all_gather_fp32,
                                     hooks.side_gather_fp32, std::move(abort), max_words,
                                     hooks.world,  // from Spmd/Loopback::world()
                                     hooks.broadcast},
                                    activation};
  // The decode Windows hold their Demand slots for the store's lifetime; a
  // paged pool (A4) reserves as many, keeping three span sets.
  inputs.reserved_demand_slots =
      rank.store ? prefill::paged_experts::reserved_demand_slots(
                       rank.group_budget && !rank.group_budget->full_expert_residency, rank.store->window_count())
                 : 0;
  // M10: the span mode runs its FFN through those Windows when they exist and
  // the store admitted span nodes (MIRAGE_V41_SPAN_WINDOWS).
  inputs.span_windows =
      rank.store && rank.store->window_count() != 0 && rank.store->span_node_count() != 0 ? rank.store.get() : nullptr;
  // V1: with the DSpark drafter active, the verify span's head reads the
  // drafter's own BF16 head quarter (M12: the checkpoint's bytes; the target's
  // FP32 quarter is their widening, checked on the device by SpanHeadStage):
  // a shared operand from the drafter runtime, no new memory.
  // MIRAGE_V41_SPAN_HEAD_BF16=0 keeps the FP32 quarter.
  if (rank.drafter && span_head_bf16_from_environment()) {
    const auto view = "resident.head.weight.rank" + std::to_string(rank.rank);
    auto binding = rank.drafter->runtime().export_operand(view);
    require(binding.view_id == view && binding.dtype == mirage::ScalarType::bf16 && binding.rank == 2 &&
                binding.shape[0] == 129280 / 4 && binding.shape[1] == 5120 && binding.element_strides[1] == 1 &&
                binding.element_strides[0] == 5120 && binding.bytes >= std::size_t{129280 / 4} * 5120 * 2 &&
                binding.device != nullptr && binding.owner != nullptr,
            "the DSpark drafter's head view is not this rank's BF16 quarter: " + binding.view_id);
    inputs.span_head_bf16 = binding.device;
    if (auto shared = rank.activation->shared_head) {
      // D2: the decode head reads the same quarter as the span head.
      shared->bf16_quarter = binding.device;
      shared->owner = binding.owner;
      inputs.head_shared = true;
    }
    inputs.span_head_bf16_owner = std::move(binding.owner);
  }
  std::cerr << "V4.1 rank " << rank.rank << " shared head (decode == span): " << (inputs.head_shared ? 1 : 0)
            << (rank.activation->shared_head && !inputs.head_shared ? " (requested, no BF16 quarter: cuBLAS head)" : "")
            << std::endl;
  return inputs;
}

// ---- arguments ----------------------------------------------------------------
struct Arguments final {
  fs::path activation;
  std::optional<fs::path> pipeline_target;
  std::optional<std::uint32_t> global_rank;
  std::string pipeline_release, pipeline_nonce;
  fs::path pipeline_key;
  bool serve{};
  bool prefill_gate{};
  bool joint_gate{};
  bool resident_gate{};
  std::size_t new_tokens{};
  fs::path output;
  std::vector<std::int64_t> prompt;
  // The --cluster endpoints (base connection identities; run_cluster binds them).
  std::vector<tp2::EndpointConfig> cluster;
  std::optional<fs::path> loopback;
  // Module A2: --stage-link up|down LOCAL PEER PORT (a TP4 group pipeline stage).
  std::vector<prefill::TpStageLinkEndpoint> stage_links;
};

std::size_t positive(std::string_view text, const char* what) {
  std::uint64_t value{};
  const auto [end, status] = std::from_chars(text.data(), text.data() + text.size(), value);
  require(!text.empty() && status == std::errc{} && end == text.data() + text.size() &&
              value != 0,
          std::string(what) + " must be a positive integer");
  return static_cast<std::size_t>(value);
}

Arguments parse(int argc, char** argv) {
  // Every view spans a whole argv string, so data() is NUL-terminated.
  std::vector<std::string_view> args(argv + 1, argv + argc);
  Arguments result;
  if(const auto pipeline=prefill::pipeline_launch(args)) {
    result.activation=pipeline->activation;result.pipeline_target=pipeline->target;result.global_rank=pipeline->global_rank;
    result.pipeline_release=pipeline->release_build_id;result.pipeline_nonce=pipeline->operator_nonce;
    result.pipeline_key=pipeline->key_file;result.serve=true;return result;
  }
  // Absent (every P = 1 launch): no argument changes.
  result.stage_links = prefill::take_stage_links(args);
  for (std::size_t index = 0; index < args.size();) {
    if (args[index] == "--cluster") {
      require(index + 6 < args.size() && result.cluster.empty(), "--cluster needs 6 values");
      result.cluster = tp2::cluster_endpoints(args[index + 1].data(), args[index + 2].data(),
                                              args[index + 3].data(), args[index + 4].data(),
                                              args[index + 5].data(), args[index + 6].data());
      args.erase(args.begin() + static_cast<std::ptrdiff_t>(index),
                 args.begin() + static_cast<std::ptrdiff_t>(index + 7));
      continue;
    }
    if (args[index] == "--loopback") {
      require(index + 1 < args.size() && !result.loopback, "--loopback needs the rank-1 Activation");
      result.loopback = fs::path(std::string(args[index + 1]));
      args.erase(args.begin() + static_cast<std::ptrdiff_t>(index),
                 args.begin() + static_cast<std::ptrdiff_t>(index + 2));
      continue;
    }
    ++index;
  }
  require(!result.cluster.empty() != static_cast<bool>(result.loopback),
          "exactly one of --cluster and --loopback is required");
  require(result.stage_links.empty() || !result.cluster.empty(), "--stage-link needs --cluster (a TP4 group stage)");
  require(args.size() >= 2,
          "usage: ACTIVATION (--generate N OUTPUT_DIR TOKEN... | --serve-session | --prefill-gate)");
  result.activation = fs::path(std::string(args[0]));
  // Reject an explicit metrics opt-in for generate/legacy/gate modes before
  // activation. File creation and initial snapshots remain session-owned.
  static_cast<void>(prefill::ResidentMetricsConfig::from_environment(
      args[1] == "--serve-session" && prefill::resident_state_count() != 0, 0, tp2::kPairTpWorld));
  const auto* cursor_env = std::getenv("MIRAGE_V41_CURSOR_STDIO");
  if (cursor_env && std::string_view(cursor_env) == "1")
    require(args[1] == "--serve-session" && prefill::resident_state_count() != 0,
            "MIRAGE_V41_CURSOR_STDIO=1 requires resident serving");
  static_cast<void>(prefill::joint_rows_configuration(prefill::resident_state_count(),
      args[1]=="--serve-session" && cursor_env && std::string_view(cursor_env)=="1",
      prefill::speculation_from_environment().enabled));
  if (args[1] == "--serve-session" || args[1] == "--prefill-gate" || args[1] == "--resident-gate" || args[1]=="--joint-decode-gate") {
    require(args.size() == 2, std::string(args[1]) + " takes no further arguments");
    result.serve = args[1] == "--serve-session";
    result.prefill_gate = args[1] == "--prefill-gate";
    result.joint_gate = args[1] == "--joint-decode-gate";
    if(result.joint_gate) require(prefill::resident_state_count()==4,"joint assembly gate requires four admitted banks");
    result.resident_gate = args[1] == "--resident-gate";
    if (result.resident_gate) require(prefill::resident_state_count()>=2, "resident gate requires at least two states");
    if ((result.serve || result.resident_gate || result.joint_gate) && prefill::resident_state_count())
      require(setenv("MIRAGE_V4_SAMPLER_EAGER", "1", 1)==0, "cannot select eager resident sampler");
    return result;
  }
  require(args[1] == "--generate" && args.size() >= 5,
          "--generate needs N OUTPUT_DIR and at least one prompt token");
  result.new_tokens = positive(args[2], "--generate N");
  result.output = fs::path(std::string(args[3]));
  for (std::size_t index = 4; index < args.size(); ++index) {
    std::int64_t token{};
    const auto [end, status] =
        std::from_chars(args[index].data(), args[index].data() + args[index].size(), token);
    require(status == std::errc{} && end == args[index].data() + args[index].size() &&
                token >= 0 && token < static_cast<std::int64_t>(vocab),
            "prompt token id is outside the vocabulary");
    result.prompt.push_back(token);
  }
  return result;
}

std::size_t generate_passes() {
  const char* text = std::getenv("MIRAGE_V41_GENERATE_REPEATS");
  if (!text || !*text) return 2;
  return std::string_view(text) == "0" ? 1 : 1 + positive(text, "MIRAGE_V41_GENERATE_REPEATS");
}

std::uint32_t configured_world() {
  const auto world = tp2::configured_tp_world();
  tp2::require_admitted_tp_world(world);
  return world;
}

std::uint32_t configured_rank(std::uint32_t world) {
  return tp2::configured_tp_rank(world);
}

std::uint64_t fnv1a(std::span<const std::int64_t> values) {
  std::uint64_t hash = 1469598103934665603ULL;
  for (const auto value : values) {
    hash ^= static_cast<std::uint64_t>(value);
    hash *= 1099511628211ULL;
  }
  return hash;
}

// World 4 runs the patched NCCL 2.30.7 ring build (docs/plans/deepseek-v41-
// tp4-dspark.md §1), loaded exactly once, with the ring settings the Rule H
// collectives term was sized for (4 channels, 1 MiB buffers, every
// connection made at communicator init).
void require_tp4_nccl() {
  struct Setting final { const char* name; const char* value; };
  constexpr Setting settings[]{{"NCCL_SWITCHLESS_RING_ONLY", "1"}, {"NCCL_ALGO", "Ring"}, {"NCCL_PROTO", "^LL128"},
                               {"NCCL_MIN_NCHANNELS", "2"},        {"NCCL_MAX_NCHANNELS", "2"},
                               {"NCCL_BUFFSIZE", "1048576"},       {"NCCL_RUNTIME_CONNECT", "0"},
                               {"NCCL_NET_PLUGIN", "none"},        {"NCCL_IB_SUBNET_AWARE_ROUTING", "1"}};
  for (const auto& setting : settings) {
    const char* actual = std::getenv(setting.name);
    require(actual != nullptr && std::string_view(actual) == setting.value,
            std::string("V4.1 TP4 requires ") + setting.name + "=" + setting.value + " (tp4/tp4-ring.env)");
  }
  int version{};
  require(ncclGetVersion(&version) == ncclSuccess && version == 23007,
          "V4.1 TP4 requires NCCL 2.30.7 (the patched ring build), loaded " + std::to_string(version));
  std::vector<std::string> loaded;
  dl_iterate_phdr(
      [](dl_phdr_info* info, std::size_t, void* data) {
        const std::string_view name = info->dlpi_name != nullptr ? info->dlpi_name : "";
        if (name.find("libnccl") != std::string_view::npos)
          static_cast<std::vector<std::string>*>(data)->emplace_back(name);
        return 0;
      },
      &loaded);
  require(loaded.size() == 1, "V4.1 TP4 requires exactly one loaded NCCL library, found " +
                                  std::to_string(loaded.size()));
  std::error_code error;
  const auto resolved = fs::canonical(loaded.front(), error);
  require(!error && resolved.filename() == "libnccl.so.2.30.7",
          "V4.1 TP4 NCCL library is not libnccl.so.2.30.7: " + loaded.front());
  std::cerr << "V4.1 TP4 NCCL " << version << " " << resolved.string() << " NCCL_IB_HCA="
            << (std::getenv("NCCL_IB_HCA") ? std::getenv("NCCL_IB_HCA") : "(unset)") << " NCCL_SOCKET_IFNAME="
            << (std::getenv("NCCL_SOCKET_IFNAME") ? std::getenv("NCCL_SOCKET_IFNAME") : "(unset)") << std::endl;
}

std::string hex_digest(std::span<const std::byte> bytes) {
  std::string out;
  constexpr char digits[] = "0123456789abcdef";
  for (const auto byte : bytes) {
    const auto v = std::to_integer<unsigned>(byte);
    out += digits[v >> 4];
    out += digits[v & 15];
  }
  return out;
}

// SHA-256 of the running executable: a TP group target's release_build_id
// names the serve bytes every rank must execute.
std::string executable_sha256() {
  std::ifstream input("/proc/self/exe", std::ios::binary);
  require(static_cast<bool>(input), "cannot read /proc/self/exe");
  mirage::detail::Sha256 hash;
  std::vector<char> buffer(std::size_t{1} << 20);
  while (input) {
    input.read(buffer.data(), static_cast<std::streamsize>(buffer.size()));
    if (const auto count = input.gcount(); count > 0)
      hash.update(reinterpret_cast<const std::byte*>(buffer.data()), static_cast<std::size_t>(count));
  }
  const auto digest = hash.finish();
  return hex_digest(digest);
}

// Module A2: a stage of a pipeline of TP4 groups serves sessions only, with
// speculation, joint decode, the DSpark drafter and its traces off (refused,
// not ignored), and exactly the one lane its position needs.
TpStageLane tp_stage_lane(const Arguments& args, const prefill::TpGroupTarget& target, std::uint32_t rank) {
  require(args.serve && !args.prefill_gate && !args.joint_gate && !args.resident_gate,
          "a V4.1 pipeline stage serves sessions only (--serve-session)");
  require(!prefill::speculation_from_environment().enabled,
          "speculation across pipeline stages is not admitted (MIRAGE_V41_SPECULATE=0; module A6)");
  for (const char* name : {"MIRAGE_V41_DSPARK", "MIRAGE_V41_JOINT_VERIFY", "MIRAGE_V41_JOINT_ROWS",
                           "MIRAGE_CURSOR_JOINT_ROWS", "MIRAGE_V41_GO_WORD"}) {
    const char* value = std::getenv(name);
    require(value == nullptr || std::string_view(value).empty() || std::string_view(value) == "0",
            std::string(name) + " is refused on a pipeline stage (set it to 0)");
  }
  for (const char* name : {"MIRAGE_V41_MAIN_HIDDEN_TRACE", "MIRAGE_V41_DSPARK_REPLAY"}) {
    const char* value = std::getenv(name);
    require(value == nullptr || *value == '\0', std::string(name) + " is refused on a pipeline stage");
  }
  TpStageLane lane;
  lane.placement = prefill::tp_group_placement(target, rank);
  prefill::validate_pipeline_placement(lane.placement);
  require(args.stage_links.size() == 1 && args.stage_links.front().downstream == lane.placement.first(),
          std::string("V4.1 pipeline stage ") + std::to_string(lane.placement.stage) + " needs exactly --stage-link " +
              (lane.placement.first() ? "down" : "up") + " LOCAL PEER PORT");
  require(!args.cluster.empty(), "a V4.1 pipeline stage needs its group's --cluster links");
  lane.endpoint = args.stage_links.front();
  // The operator's nonce (before the group-target transform) and key: every
  // process of the deployment receives the same; each stage has its own target.
  lane.key = args.cluster.front().key;
  lane.operator_nonce = args.cluster.front().connection;
  lane.release_build_id = target.release_build_id;
  std::cerr << "V4.1 TP4 pipeline stage " << lane.placement.stage << "/" << lane.placement.stages << " rank " << rank
            << " global_rank=" << lane.placement.global_rank() << " layers [" << lane.placement.layer_begin << ","
            << lane.placement.layer_end << ")" << std::endl;
  return lane;
}

// Module A3: MIRAGE_V41_COLLECTIVE=socket runs the group's collectives over
// TCP without NCCL (tp2_serving/socket_collective.hpp, same hooks and bits),
// so several TP4 rank processes may share one GPU (1 or 2 Sparks). Module S2:
// MIRAGE_V41_COLLECTIVE=shm, the same with shared memory between the ranks of
// one host. Module S4: MIRAGE_V41_COLLECTIVE=stream, shm's plan and segments
// with every call stream-ordered (no host wait; tp2_serving/stream_protocol.hpp).
// All admitted for a P = 1 TP4 group target only; RDMA gather (an NCCL-path
// feature) and graph-captured Window gathers are refused. Unset or "nccl":
// today's path.
tp2::CollectiveTransport cluster_transport(std::uint32_t world, bool pipelined) {
  const auto transport = tp2::collective_transport_from_environment();
  if (transport == tp2::CollectiveTransport::nccl) return transport;
  const auto name = "MIRAGE_V41_COLLECTIVE=" + std::string(tp2::collective_transport_name(transport));
  require(world == tp4::world, name + " runs a TP4 group (MIRAGE_V41_TP_WORLD=4)");
  require(!pipelined, name + " is not admitted on a pipeline stage (modules A3/S2 run P = 1)");
  const char* rdma = std::getenv("MIRAGE_V41_RDMA_GATHER");
  require(rdma == nullptr || *rdma == '\0' || std::string_view(rdma) == "0",
          name + " refuses MIRAGE_V41_RDMA_GATHER (set it to 0)");
  const char* graphs = std::getenv("MIRAGE_V41_WINDOW_GRAPH");
  require(graphs == nullptr || (std::string_view(graphs) != "all" && std::string_view(graphs) != "1"),
          name + " refuses MIRAGE_V41_WINDOW_GRAPH=all (its gathers cannot be captured)");
  return transport;
}

int run_cluster(const Arguments& args) {
  const auto world = configured_world();
  const auto rank = configured_rank(world);
  auto endpoints=args.cluster;
  auto transport = tp2::CollectiveTransport::nccl;
  std::optional<TargetManifestV1> bootstrap_target;
  std::optional<prefill::TpGroupTarget> group_target;
  std::optional<prefill::TpGroupRankBudget> group_budget;
  std::optional<TpStageLane> stage_lane;  // module A2: a pipeline stage
  const char* target_path = std::getenv("MIRAGE_TARGET_MANIFEST");
  if (world == tp4::world) {
    // The whole rank stage is admitted before NCCL: a wrong package, profile,
    // budget or kernel fails here, not after the group has formed.
    require(target_path != nullptr && *target_path != '\0' && prefill::is_tp_group_target(target_path),
            "V4.1 world 4 requires MIRAGE_TARGET_MANIFEST naming a TP group target");
    group_target = prefill::read_tp_group_target(target_path);
    require(group_target->tp_world == world, "V4.1 TP group target world differs from MIRAGE_V41_TP_WORLD");
    require(executable_sha256() == group_target->release_build_id,
            "V4.1 TP4 serve executable differs from the target's release_build_id");
    static_cast<void>(require_tp4_expert_kernel(group_target->kernel_id));
    group_budget = prefill::admit_tp_group_rank(args.activation, *group_target, rank, prefill::host_mem_total_bytes());
    const auto& b = *group_budget;
    std::cerr << "V4.1 TP4 rank " << rank << " Rule H: mem_total=" << b.mem_total_bytes
              << " floor=" << b.os_floor_bytes << " external=" << b.external_baseline_bytes
              << " available=" << b.available_bytes << " fixed_steady=" << b.fixed_steady_state_bytes
              << " expert_slots=" << b.expert_slots << "+" << b.stream_slots << " arena=" << b.expert_arena_bytes
              << " headroom=" << b.headroom_bytes << " ceiling=" << b.cuda_uma_ceiling_bytes
              << " collectives=" << b.collectives_bytes << " (R4 staging " << tp4::r4_staging_bytes << ")"
              << std::endl;
    transport = cluster_transport(world, group_target->pipelined());
    if (transport == tp2::CollectiveTransport::nccl)
      require_tp4_nccl();
    else
      std::cerr << "V4.1 TP4 rank " << rank << " collective transport: " << tp2::collective_transport_name(transport)
                << " (MIRAGE_V41_COLLECTIVE=" << tp2::collective_transport_name(transport)
                << "; no NCCL communicator)" << std::endl;
    // A4: a paged Expert pool's fail-closed environment (before NCCL).
    if (!b.full_expert_residency) {
      const auto refused = prefill::paged_experts::refusal(std::getenv("MIRAGE_V41_SPAN_WINDOWS"),
                                                           dspark::drafter_switch_from_environment(rank).on);
      require(refused.empty(), "V4.1 TP4 rank " + std::to_string(rank) + ": " + refused);
      static_cast<void>(prefill::paged_prefetch::config_from_environment());  // S1: malformed switches fail here
    }
    require(!(args.serve || args.resident_gate) || prefill::resident_state_count() == b.resident_states,
            "V4.1 TP4 serves " + std::to_string(b.resident_states) +
                " resident banks (MIRAGE_SESSION_RESIDENT_STATES=" + std::to_string(b.resident_states) +
                ", side slots 0)");
    if (group_target->pipelined()) {
      stage_lane = tp_stage_lane(args, *group_target, rank);
    } else {
      require(args.stage_links.empty(), "--stage-link needs a pipeline stage target (the group target's \"pipeline\")");
    }
    for (auto& endpoint : endpoints) {
      const auto nonce = endpoint.connection;
      endpoint.connection = prefill::paged_experts::span_mode_connection(
          prefill::tp_group_connection(nonce, *group_target), span_windows_enabled() && tp4_windows_enabled());
      std::cerr << "V4.1 TP4 operator_connection=" << hex_digest(nonce)
                << " wire_connection=" << hex_digest(endpoint.connection) << std::endl;
    }
  } else if (target_path!=nullptr && *target_path!='\0') {
    const char* path = target_path;
    bootstrap_target=read_target_manifest(path);
    const auto& target=*bootstrap_target;
    if (prefill::attention_profile_for(target)==prefill::V41AttentionProfile::flash_1017_v1) {
      // The base identity every link derives from (star_links below).
      for (auto& endpoint:endpoints) {
        const auto nonce=endpoint.connection;
        endpoint.connection=prefill::native_target_connection(nonce,target);
        std::cerr << "V4.1 native operator_connection=";
        const auto hex=[](const auto& bytes) { std::string out; constexpr char digits[]="0123456789abcdef";
          for (const auto byte:bytes) { const auto v=std::to_integer<unsigned>(byte); out+=digits[v>>4]; out+=digits[v&15]; } return out; };
        std::cerr << hex(nonce) << " wire_connection=" << hex(endpoint.connection) << std::endl;
      }
    }
  }
  require(world == tp4::world || args.stage_links.empty(), "--stage-link needs a TP4 group pipeline stage");
  if (world != tp4::world) static_cast<void>(cluster_transport(world, false));
  if (transport != tp2::CollectiveTransport::nccl)
    for (auto& endpoint : endpoints) {
      endpoint.connection =
          tp2::collective_mode_connection(endpoint.connection, tp2::collective_transport_name(transport));
      std::cerr << "V4.1 TP4 " << tp2::collective_transport_name(transport)
                << "-collective wire_connection=" << hex_digest(endpoint.connection) << std::endl;
    }
  // S2: the group's identity (the same on every rank), naming the shared segments.
  const auto group_identity = endpoints.front().connection;
  // Rank 0: one link per follower; a follower: its link to rank 0.
  const auto links=tp2::star_links(std::move(endpoints),world,rank);
  // Official references and the service share one NCCL protocol. Every NCCL
  // connection (with its pinned proxy buffers) is made at communicator init,
  // not at a collective's first use, so it exists before activation measures
  // MemAvailable (Memory Rule H). Each channel costs about 19 MiB of pinned
  // host and 10 MiB of device memory per rank; NCCL picks 64 on this link
  // (~1.8 GiB), 16 decode and prefill equally fast (window3, 2026-10-01).
  // Two ranks reduce every element with one add, so the channel count does
  // not change any result.
  setenv("NCCL_PROTO", "Simple", 0);
  setenv("NCCL_RUNTIME_CONNECT", "0", 0);
  setenv("NCCL_MAX_NCHANNELS", "16", 0);
  std::cerr << "V4.1 TP world=" << world << " rank=" << rank
            << " NCCL_PROTO=" << std::getenv("NCCL_PROTO")
            << " NCCL_RUNTIME_CONNECT=" << std::getenv("NCCL_RUNTIME_CONNECT")
            << " NCCL_MAX_NCHANNELS=" << std::getenv("NCCL_MAX_NCHANNELS")
            << " activation_deadline_s=" << tp2::activation_timeout().count() << std::endl;
  const auto before_collectives = tp2::mem_available_bytes();
  auto context = std::make_shared<Context>();
  std::cerr << (rank != 0 ? "V4.1 TP rank " + std::to_string(rank) + " waiting for rank 0"
                          : "V4.1 TP rank 0 connecting to " + std::to_string(world - 1) + " follower(s)")
            << std::endl;
  tp2::FailStop fail_stop("V4.1 TP2 rank " + std::to_string(rank), std::cerr);
  const char* shared_split_text = std::getenv("MIRAGE_V41_SHARED_SPLIT");
  const bool shared_split = shared_split_text != nullptr && std::string_view(shared_split_text) == "1";
  // Everything after the collective exists, identical for both transports
  // (the body keeps its historical indentation).
  const auto serve = [&](auto& collective) -> int {
  using Collective = std::remove_reference_t<decltype(collective)>;
  // Until finish(): the peer's death (also during activation) or an NCCL
  // asynchronous error ends this rank too.
  collective.watch([&fail_stop](const std::string& why) { fail_stop.fail(why); });
  const Fail fail = [&fail_stop, &collective](const std::string& why) {
    fail_stop.fail(why);
    collective.abort();
  };
  const Collectives hooks{&collective, &Collective::reduce_bf16, &Collective::reduce_fp32,
                          &Collective::gather_fp32,
                          shared_split ? &Collective::side_gather_fp32 : nullptr,
                          collective.world(), &Collective::broadcast};
  auto runtime = activate_rank(rank, args.activation, context, hooks, args.serve || args.resident_gate || args.joint_gate,
                               &bootstrap_target, group_target ? &*group_target : nullptr);
  auto inputs = binding_inputs(*runtime, hooks, [&collective] { collective.abort(); }, 0, args.activation);
  if (stage_lane) inputs.stage = &stage_lane->placement;
  std::uint64_t proof{};
  try {
    // M9a: MIRAGE_V41_DSPARK_REPLAY (with the drafter on): every rank replays
    // the recorded traces through its drafter here, in the real four-rank
    // group (the draft step's collectives) and before any session exists, then
    // goes on to its ordinary role. The drafts files are the ≥ 99 % agreement
    // gate's input (official_reference/dspark_replay.py import, then
    // dspark_reference.py compare); the log line carries the step cost.
    if (const auto replay = dspark::replay_switch_from_environment(rank); replay.on) {
      require(runtime->drafter != nullptr, "MIRAGE_V41_DSPARK_REPLAY needs MIRAGE_V41_DSPARK=1");
      runtime->context->bind();
      // V2: MIRAGE_V41_DSPARK_REPLAY_SAMPLING replays with coupled drafts.
      dspark::ReplaySetSampling set_sampling;
      if (auto channel = runtime->activation->dspark_sampling)
        set_sampling = [channel](const std::optional<dspark::ReplaySampling>& sampling) {
          *channel = sampling ? native::DsparkSampling{1U, sampling->temperature, sampling->top_p, sampling->top_k,
                                                       sampling->seed}
                              : native::DsparkSampling{};
        };
      dspark::run_drafter_replay(*runtime->drafter, replay, rank, std::cerr, tp2::mem_available_bytes, set_sampling);
    }
    if (args.prefill_gate) {
      proof = run_prefill_gate(*runtime, inputs);
    } else if(args.joint_gate) {
      proof=static_cast<std::uint64_t>(prefill::run_joint_decode_gate_main(inputs,std::cout));
    } else if (args.serve || args.resident_gate) {
      // Memory Rule H4 on this host: either host can refuse or cancel; every rank independently aborts.
      tp2::MemoryGuard guard(tp2::MemoryGuard::limits_from_environment(),
                             "V4.1 TP2 rank " + std::to_string(rank), std::cerr);
      std::unique_ptr<tp2::ControlLink> link;
      if (rank == 0) link = std::make_unique<tp2::SessionStar>(links);
      else link = std::make_unique<tp2::SessionLink>(links[0], rank);
      if (stage_lane) proof = run_tp_stage(*runtime, link.get(), inputs, &guard, fail, *stage_lane);
      else proof = run_session(*runtime, link.get(), inputs, &guard, fail, args.resident_gate);
    } else {
      const auto result = run_generation(*runtime, args.prompt, args.new_tokens, generate_passes());
      report_generation(*runtime, result,
                        rank == 0 ? args.output : fs::path(args.output.string() + "-rank1"),
                        args.prompt);
      proof = fnv1a(result.passes.back().generated);
    }
  } catch (...) {
    fail(describe(std::current_exception()));
    throw;
  }
  collective.finish(proof);
  const auto snapshot = runtime->runtime->snapshot();
  std::cerr << "V4.1 TP2 rank " << rank << " closed: proof=" << proof
            << " successful_steps=" << snapshot.successful_steps
            << " failed_steps=" << snapshot.failed_steps;
  if (runtime->store && runtime->store->lookahead().on) {
    std::cerr << " lookahead_ready=" << runtime->store->lookahead_ready()
              << " lookahead_late=" << runtime->store->lookahead_late()
              << " lookahead_skipped=" << runtime->store->lookahead_skipped()
              << (runtime->store->lookahead().async ? " (async)" : " (sync)");
  }
  std::cerr << std::endl;
  runtime->shutdown();
  // The prefill gate's proof is its result (0 = PASS) on both ranks.
  return (args.prefill_gate || args.joint_gate) && proof != 0 ? 1 : 0;
  };
  if (transport != tp2::CollectiveTransport::nccl) {
    // A3: allocate (R4 staging as the NCCL path, pinned host staging; S2: this
    // rank's shared segment instead of the pinned staging) and measure the
    // Rule H collectives term BEFORE any connect, so a sibling rank process on
    // this host that starts after this line is outside the window (the launch
    // recipe starts the processes one after another on this log line); then
    // form the group.
    static_assert(tp2::socket_chunk_bytes == tp2::spmd_reduce_chunk_bytes);
    std::optional<tp2::ShmCollectiveOptions> shm;
    if (transport == tp2::CollectiveTransport::shm || transport == tp2::CollectiveTransport::stream) {
      const auto name = std::string(tp2::collective_transport_name(transport));
      shm = tp2::ShmCollectiveOptions{group_identity, std::nullopt, true};
      // S4: the stream seam (MIRAGE_V41_STREAM_WAIT=memop|kernel; a malformed
      // switch fails here, before any allocation).
      if (transport == tp2::CollectiveTransport::stream) shm->stream = &tp2::cuda_stream_device();
      if (rank == 0) {
        shm->plan = tp2::shm_plan_from_links(links);
        require(shm->plan->co_located(),
                "MIRAGE_V41_COLLECTIVE=" + name + " needs co-located ranks (host plan " + shm->plan->describe() +
                    " from the --cluster links); use socket or nccl");
        std::cerr << "V4.1 TP4 rank 0 " << name << " collective host plan " << shm->plan->describe() << std::endl;
      }
    }
    tp2::SocketCollective<wire::PeerConnection> collective(links, rank, world, &tp2::cuda_reduction_device(),
                                                           tp2::ConnectRetry::until_deadline, std::move(shm));
    if (group_budget) {
      const auto after = tp2::mem_available_bytes();
      const auto used = before_collectives > after ? before_collectives - after : 0;
      std::cerr << "V4.1 TP4 rank " << rank << " Rule H collectives: measured=" << used
                << " staging=" << collective.staging_bytes() << " socket_pinned=" << collective.pinned_bytes()
                << " " << collective.describe()
                << " declared=" << group_budget->collectives_bytes
                << " mem_available_gib=" << after / double(tp4::gib) << std::endl;
      require(collective.staging_bytes() == tp4::r4_staging_bytes && used <= group_budget->collectives_bytes,
              "Rule H: CUDA context + socket collective staging (" + std::to_string(used) +
                  " B) exceed the declared cuda_context_collectives term (" +
                  std::to_string(group_budget->collectives_bytes) + " B)");
    }
    collective.connect();
    std::cerr << "V4.1 TP2 rank " << rank << " socket collective ready shared_split=" << shared_split
              << " world=" << collective.world() << " " << collective.describe() << std::endl;
    return serve(collective);
  }
  // NCCL first: both ranks then activate concurrently (and any later prewarm
  // runs after the communicator exists, design 3.2). Rank 1 listens; rank 0
  // retries until it is there (within the activation deadline), so the ranks
  // may start in either order.
  // MIRAGE_V41_SHARED_SPLIT=1 (both ranks): a second communicator for the
  // shared Expert's side-stream column-half gathers (same bits, half the
  // shared weight reads per rank).
  // MIRAGE_V41_RDMA_GATHER=1 (every rank): the decode-size all-gathers of the
  // R4 reductions and all_gather_fp32 move over one-hop RoCE RDMA writes
  // (tp2_serving/rdma_gather.hpp) under the unchanged fold; larger payloads
  // and every other collective stay on NCCL. The rings (registered host
  // memory) are allocated here, before activation measures MemAvailable.
  std::unique_ptr<tp2::RdmaGather> rdma_gather;
  if (const auto rdma_config = tp2::rdma_gather_config_from_env(rank, world)) {
#ifdef MIRAGE_HAVE_RDMA_GATHER
    rdma_gather = tp2::create_rdma_gather(*rdma_config);
#else
    throw std::runtime_error("MIRAGE_V41_RDMA_GATHER=1 needs a serve built with MIRAGE_BUILD_RDMA_GATHER=ON");
#endif
  }
  // P1a: MIRAGE_V41_PREFILL_RDMA_GATHER=1 (every rank; default off): the
  // bulk ring carries every gather above the decode ring's slot (prefill's
  // multi-MB WO-B / S5 / FFN gathers, R4 chunks above MAX_KB) instead of NCCL.
  // Same bytes; its rings are registered here too (rdma_pinned= below).
  std::unique_ptr<tp2::RdmaGather> rdma_bulk;
  if (const auto bulk_config = tp2::rdma_bulk_config_from_env(rank, world)) {
#ifdef MIRAGE_HAVE_RDMA_GATHER
    rdma_bulk = tp2::create_rdma_gather(*bulk_config);
#else
    throw std::runtime_error("MIRAGE_V41_PREFILL_RDMA_GATHER=1 needs a serve built with MIRAGE_BUILD_RDMA_GATHER=ON");
#endif
  }
  // World 4: R4 staging (world x 8 MiB device memory) is allocated here,
  // before activation measures MemAvailable (Rule H).
  using Collective = tp2::SpmdCollective<wire::PeerConnection>;
  Collective collective(links, rank, world, shared_split, &tp2::cuda_reduction_device(),
                        tp2::spmd_bootstrap_limits, tp2::ConnectRetry::until_deadline, std::move(rdma_gather),
                        std::move(rdma_bulk));
  if (collective.rdma_gather() != nullptr)
    std::cerr << "V4.1 TP rank " << rank << " " << collective.rdma_gather()->describe() << std::endl;
  if (collective.rdma_bulk_gather() != nullptr)
    std::cerr << "V4.1 TP rank " << rank << " " << collective.rdma_bulk_gather()->describe() << std::endl;
  if (group_budget) {
    // Rule H: the CUDA context, every NCCL connection (NCCL_RUNTIME_CONNECT=0)
    // and the R4 staging are now allocated; together they must fit the
    // declared cuda_context_collectives term.
    static_assert(tp4::r4_chunk_bytes == tp2::spmd_reduce_chunk_bytes);
    const auto after = tp2::mem_available_bytes();
    const auto used = before_collectives > after ? before_collectives - after : 0;
    std::cerr << "V4.1 TP4 rank " << rank << " Rule H collectives: measured=" << used
              << " staging=" << collective.staging_bytes() << " rdma_pinned=" << collective.rdma_bytes()
              << " declared=" << group_budget->collectives_bytes
              << " mem_available_gib=" << after / double(tp4::gib) << std::endl;
    require(collective.staging_bytes() == tp4::r4_staging_bytes && used <= group_budget->collectives_bytes,
            "Rule H: CUDA context + NCCL + R4 staging (" + std::to_string(used) +
                " B) exceed the declared cuda_context_collectives term (" +
                std::to_string(group_budget->collectives_bytes) + " B)");
  }
  std::cerr << "V4.1 TP2 rank " << rank << " NCCL communicator ready shared_split="
            << shared_split << " world=" << collective.world() << std::endl;
  return serve(collective);
}

// Pipeline connections bind public operator freshness, retained target, actual
// release handoff, role and ordered physical endpoints. No secret enters logs.
wire::Digest pipeline_connection_id(const Arguments& args,const prefill::PipelineTarget& target,
    std::string_view role,std::uint32_t a,std::uint32_t b) {
  return prefill::pipeline_connection_identity(target.sha256,args.pipeline_release,args.pipeline_nonce,role,a,b);
}
service::SessionBackendInfo::PipelineProvenance pipeline_provenance(
    const prefill::PipelineTarget& target,const std::string& release) {
  const auto& t=target.document;
  nlohmann::json p;
  for(const auto* key:{"schema_version","kind","architecture_profile","execution_profile","model_id","source_revision",
      "served_model","composition_sha256","source_lock_sha256","source_layout_sha256","overlay_manifest_sha256",
      "kernel_layout_sha256","target_sha256","topology_sha256","performance_sha256","transport_sha256","performance_policy"}) p[key]=t.at(key);
  p["release_build_id"]=release;p["ranks"]=nlohmann::json::array();
  constexpr std::array<const char*,4> nodes{"A","B","D","C"};
  for(std::size_t i=0;i<4;++i) {
    const auto& rank=t.at("ranks").at(i);auto row=rank.at("stage_spec");
    row["global_rank"]=i;row["node"]=nodes[i];row["composition_sha256"]=t.at("composition_sha256");
    for(const auto* name:{"package","activation","profile","subset"}) row[std::string(name)+"_sha256"]=rank.at(name).at("sha256");
    p["ranks"].push_back(std::move(row));
  }
  return service::pipeline_provenance_from_json(p);
}
void pipeline_environment(const Arguments& args,const prefill::PipelineTarget& target) {
  require(configured_world()==2,"pipeline requires TP world2");
  const auto equal=[](const char* key,const std::string& value) {
    if(const auto* actual=std::getenv(key)) require(actual==value,std::string(key)+" contradicts pipeline target");
  };
  equal("MIRAGE_V41_TP_RANK",std::to_string(*args.global_rank%2));
  equal("MIRAGE_SESSION_RESIDENT_STATES","4");equal("MIRAGE_V41_RESIDENT_STATES","4");
  equal("MIRAGE_V41_CURSOR_STDIO","1");equal("MIRAGE_V4_SAMPLER_EAGER","1");
  equal("MIRAGE_V41_LOOKAHEAD","0");equal("MIRAGE_V41_CED","1");equal("MIRAGE_V41_PREFILL_LOOKAHEAD","0");
  equal("MIRAGE_V41_PREFILL_OVERLAP",target.document.at("performance_policy").at("prefill_overlap").get<bool>()?"1":"0");
  equal("MIRAGE_V41_JOINT_ROWS","0");equal("MIRAGE_CURSOR_JOINT_ROWS","0");
  require(!prefill::speculation_from_environment().enabled,"pipeline speculation is not admitted");
  if(const auto* expected_path=std::getenv("MIRAGE_TARGET_MANIFEST");expected_path && *expected_path) {
    std::ifstream input(expected_path,std::ios::binary);
    require(bool(input),"cannot read expected pipeline readiness projection");
    const std::string bytes((std::istreambuf_iterator<char>(input)),std::istreambuf_iterator<char>());
    const auto expected=service::pipeline_provenance_from_json(mirage::detail::parse_strict_json(bytes));
    require(service::provenance_json(service::SessionBackendInfo::Provenance{expected})==
      service::provenance_json(service::SessionBackendInfo::Provenance{pipeline_provenance(target,args.pipeline_release)}),
      "MIRAGE_TARGET_MANIFEST differs from admitted pipeline/release projection");
  }
  require(setenv("MIRAGE_V4_SAMPLER_EAGER","1",1)==0,"cannot select eager pipeline sampler");
  const auto& tp=target.document.at("transport_policy").at(*args.global_rank).at("transport_links").at("tp");
  const auto setting=[&](const char* key,const std::string& value){equal(key,value);require(setenv(key,value.c_str(),1)==0,"cannot set pipeline NCCL policy");};
  setting("NCCL_PROTO","^LL128");setting("NCCL_RUNTIME_CONNECT","0");setting("NCCL_MAX_NCHANNELS","2");
  if(tp.at("transport")=="rdma") {
    setting("NCCL_IB_DISABLE","0");setting("NCCL_IB_HCA","="+tp.at("hca").get<std::string>());
    setting("NCCL_IB_GID_INDEX",std::to_string(tp.at("gid_index").get<unsigned>()));
  } else setting("NCCL_IB_DISABLE","1");
}
template<class Peer>
int run_pipeline_transport(const Arguments& args,const prefill::PipelineTarget& target,
    const prefill::AdmittedPipelineRank& admitted,const service::SessionBackendInfo::PipelineProvenance& provenance) {
  const auto global=*args.global_rank,rank=global%2,stage_id=global/2;
  const auto& transport=target.document.at("transport_policy").at(global);
  const auto endpoint=[&](const char* role,std::uint32_t peer) {
    const auto& row=transport.at("transport_links").at(role);
    return tp2::EndpointConfig{{row.at("local_address").get<std::string>(),row.at("peer_address").get<std::string>(),row.at("port").get<std::uint16_t>()},
      wire::private_key(args.pipeline_key),wire::parse_digest(target.sha256),pipeline_connection_id(args,target,role,global,peer)};
  };
  auto tp_endpoint=endpoint("tp",global^1U);auto pipe_endpoint=endpoint("pipeline",global^2U);
  auto context=std::make_shared<Context>();
  tp2::FailStop fail_stop("V4.1 pipeline rank "+std::to_string(global),std::cerr);
  using Collective=tp2::SpmdCollective<Peer>;
  const char* shared_split_text=std::getenv("MIRAGE_V41_SHARED_SPLIT");
  const bool shared_split=shared_split_text!=nullptr && std::string_view(shared_split_text)=="1";
  Collective collective(tp_endpoint,rank,shared_split,tp2::spmd_bootstrap_limits,tp2::ConnectRetry::until_deadline,2);
  collective.watch([&](const std::string& why){fail_stop.fail(why);});
  auto control_endpoint=tp_endpoint;
  control_endpoint.connection=pipeline_connection_id(args,target,"tp-control",global,global^1U);
  tp2::SessionLink control(control_endpoint,rank);
  std::atomic_bool cancelled{};
  std::unique_ptr<wire::PeerConnection> socket;
#ifdef MIRAGE_V41_PIPELINE_RDMA
  std::unique_ptr<wire::RdmaPeer> rdma;
#endif
  std::unique_ptr<prefill::PipelinePeer> peer;
  std::jthread peer_watch;
  std::atomic_bool closing{};
  const auto stop_watch=[&]{if(peer_watch.joinable()){peer_watch.request_stop();peer_watch.join();}};
  const auto fail=[&](const std::string& why) {fail_stop.fail(why);cancelled=true;control.abort();stop_watch();collective.abort();};
  try {
    const auto& declared=transport.at("transport_links").at("pipeline");
    if(declared.at("transport")=="tcp") {
      socket=tp2::detail::connect_peer<wire::PeerConnection>(stage_id==1,pipe_endpoint,tp2::activation_deadline(),cancelled,
        prefill::pipeline_frame_limits,tp2::ConnectRetry::until_deadline);
      peer=std::make_unique<prefill::SocketPipelinePeer>(*socket);
    } else {
#ifdef MIRAGE_V41_PIPELINE_RDMA
      rdma=tp2::detail::connect_peer<wire::RdmaPeer>(stage_id==1,pipe_endpoint,tp2::activation_deadline(),cancelled,
        prefill::pipeline_frame_limits,tp2::ConnectRetry::until_deadline);
      require(declared.at("hca")==rdma->device_name() && declared.at("gid_index")==rdma->gid_index() && rdma->port_number()!=0,
        "pipeline RDMA actual QP device/GID/port differs");
      std::cerr << "pipeline RDMA device=" << rdma->device_name() << " port=" << unsigned(rdma->port_number()) << " gid_index=" << unsigned(rdma->gid_index()) << std::endl;
      peer=std::make_unique<prefill::RegisteredPipelinePeer<wire::RdmaPeer>>(*rdma);
#else
      throw std::runtime_error("pipeline RDMA transport requires MIRAGE_BUILD_RDMA_PEER");
#endif
    }
    require(collective.registered_bytes()+peer->registered_bytes()==transport.at("transport_allocations").at("registered_bytes").get<std::uint64_t>(),
      "pipeline actual transport registered allocation differs");
    if constexpr(requires { collective.device_name(); }) {
      if(transport.at("transport_links").at("tp").at("transport")=="rdma")
        require(transport.at("transport_links").at("tp").at("hca")==collective.device_name() &&
          transport.at("transport_links").at("tp").at("gid_index")==collective.gid_index() && collective.port_number()!=0,
          "pipeline TP actual RDMA QP device/GID/port differs");
    }
    peer_watch=std::jthread([&](std::stop_token stop){
      while(!stop.stop_requested()) {
        if(prefill::pipeline_peer_failed(stop,closing,[&]{return control.peer_closed() || (socket && tp2::peer_closed(socket->fd()));})) {
          fail_stop.fail("pipeline peer closed while native rank was idle/executing");
          cancelled=true;control.abort();return;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
      }
    });
    const prefill::CollectiveHooks hooks{&collective,&Collective::reduce_bf16,&Collective::reduce_fp32,&Collective::gather_fp32,
      shared_split ? &Collective::side_gather_fp32 : nullptr,[&]{fail("pipeline native execution failed");},0,2};
    auto resources=prefill::activate_pipeline_rank(admitted,hooks);
    prefill::PipelineStageSession session(resources);
    prefill::PipelineBoundaryBuffer body(resources);
    const prefill::PipelineConnection connection{pipe_endpoint.key,pipe_endpoint.deployment,pipe_endpoint.connection,
      wire::parse_digest(target.document.at("topology_sha256").get<std::string>()),rank};
    const auto limits=tp2::MemoryGuard::limits_from_environment();
    require(limits.refuse>=(8ULL<<30) && limits.cancel>=(6ULL<<30) && limits.abort>=(4ULL<<30),"pipeline memory floor reduced");
    tp2::MemoryGuard guard(limits,"V4.1 pipeline rank "+std::to_string(global),std::cerr);
    std::uint64_t proof{};
    if(stage_id==1) {
      prefill::PipelineWorkerChannel channel(*peer,body.body(),connection,cancelled);
      prefill::PipelineStates states(session.states(),[&](std::size_t slot){return session.snapshot(slot);},[&]{session.abort();},rank);
      prefill::PipelineAgreement agreement(control,rank);
      prefill::PipelineWorker worker(session,channel,{[&](const auto& m){agreement(m,channel.active_deadline());if(m.descriptor.operation==prefill::Operation::close)closing=true;},
        [&](auto key,auto token){return states.completion(key,token);},[&](const auto& m){states.apply(m);},[&]{return guard.sample();}});
      while(worker.serve_one()) {}
      stop_watch();
    } else {
      prefill::PipelineLink link(*peer,body.body(),connection,cancelled);
      prefill::PipelineStates states(session.states(),[&](std::size_t slot){return session.snapshot(slot);},[&]{session.abort();},rank,&link);
      prefill::PipelineBridge bridge(session,link,body.body(),states.producer_hooks());
      auto replica_hooks=prefill::pipeline_hooks(bridge);
      replica_hooks.memory_snapshot=[&]{return prefill::merge_memory(guard.sample(),bridge.remote_health());};
      const auto native_abort=replica_hooks.command_abort;
      replica_hooks.command_abort=[&]{native_abort();fail("pipeline replica failed");};
      tp2::SessionReplica<prefill::PipelineStates> replica(states,rank==0?&control:nullptr,std::move(replica_hooks));
      // Both producer lanes issue the same real inventory mutation before the
      // stage0 hello. Consumers agree first, then return actual bank digests.
      states.select(states.active());
      if(rank==1) proof=replica.follow(control,&guard);
      else {
        replica.negotiate();
        const auto local=replica.local_memory(),remote=replica.peer_memory();
        require(local && remote && !local->refuse && !remote->refuse,"pipeline four-rank memory admission refused");
        proof=tp2::serve_leader(replica,provenance.model_id,vocab,{},std::cin,std::cout,std::cerr,&guard,{},{},{},
          tp2::SessionStdioMode::cursor_v3,service::SessionBackendInfo::Provenance{provenance});
        replica.close();
      }
      closing=true;stop_watch();
      link.shutdown();
    }
    collective.finish(proof);
    return 0;
  } catch(...) {fail(describe(std::current_exception()));throw;}
}
int run_pipeline(const Arguments& args) {
  const auto target=prefill::read_pipeline_target(*args.pipeline_target);
  const auto provenance=pipeline_provenance(target,args.pipeline_release);
  pipeline_environment(args,target);
  const auto admitted=prefill::admit_pipeline_rank(target,*args.global_rank,args.activation);
  const auto& transport=target.document.at("transport_policy").at(*args.global_rank).at("transport_links");
  if(transport.at("tp").at("transport")=="tcp") return run_pipeline_transport<wire::PeerConnection>(args,target,admitted,provenance);
#ifdef MIRAGE_V41_PIPELINE_RDMA
  return run_pipeline_transport<wire::RdmaPeer>(args,target,admitted,provenance);
#else
  throw std::runtime_error("pipeline RDMA transport requires MIRAGE_BUILD_RDMA_PEER");
#endif
}

int run_loopback(const Arguments& args) {
  // Both ranks share one CUDA context here: a sampler graph capture on one rank
  // thread must not meet the other's context-wide synchronization, so the
  // loopback samples eagerly (the same kernels and tokens, no graphs).
  setenv("MIRAGE_V4_SAMPLER_EAGER", "1", 1);
  const auto world = configured_world();
  require(world == 2, "V4.1 --loopback runs world 2 (one follower Activation); set MIRAGE_V41_TP_WORLD=2");
  auto context = std::make_shared<Context>();
  tp2::LoopbackCollective collective(world);
  std::array<std::unique_ptr<Rank>, 2> ranks;
  std::array<Collectives, 2> hooks;
  for (std::uint32_t rank = 0; rank < collective.world(); ++rank) {
    hooks[rank] = {&collective.handle(rank), &tp2::LoopbackCollective::all_reduce_bf16,
                   &tp2::LoopbackCollective::all_reduce_fp32,
                   &tp2::LoopbackCollective::all_gather_fp32, nullptr, collective.world()};
    ranks[rank] = activate_rank(rank, rank == 0 ? args.activation : *args.loopback, context,
                                hooks[rank], args.serve || args.resident_gate || args.joint_gate);
  }
  tp2::LoopbackLink link;
  std::array<std::string, 2> errors;
  std::array<std::uint64_t, 2> proofs{};
  std::array<std::optional<GenerateResult>, 2> results;
  // Both ranks share this host: one Memory Rule H4 guard (rank 0 serves).
  std::optional<tp2::MemoryGuard> guard;
  if (args.serve || args.resident_gate || args.joint_gate)
    guard.emplace(tp2::MemoryGuard::limits_from_environment(), "V4.1 TP2 loopback", std::cerr);
  // A failed rank thread ends the process (the other rank may be idle or
  // waiting for it).
  tp2::FailStop fail_stop("V4.1 TP2 loopback", std::cerr);
  const auto body = [&](std::uint32_t rank) {
    const Fail fail = [&, rank](const std::string& why) {
      fail_stop.fail("rank " + std::to_string(rank) + " " + why);
      collective.abort();
      link.abort();
    };
    try {
      const auto inputs = binding_inputs(
          *ranks[rank], hooks[rank],
          [&] {
            collective.abort();
            link.abort();
          },
          tp2::LoopbackCollective::capacity_words, rank == 0 ? args.activation : *args.loopback);
      if (args.prefill_gate) {
        proofs[rank] = run_prefill_gate(*ranks[rank], inputs);
      } else if(args.joint_gate) {
        proofs[rank]=static_cast<std::uint64_t>(prefill::run_joint_decode_gate_main(inputs,std::cout));
      } else if (args.serve || args.resident_gate) {
        proofs[rank] = run_session(*ranks[rank], &link.end(rank), inputs,
                                   guard ? &*guard : nullptr, fail, args.resident_gate);
      } else {
        results[rank] = run_generation(*ranks[rank], args.prompt, args.new_tokens,
                                       generate_passes());
        proofs[rank] = fnv1a(results[rank]->passes.back().generated);
      }
    } catch (const std::exception& error) {
      errors[rank] = error.what();
      fail(error.what());
    }
  };
  std::thread follower(body, 1U);
  body(0);
  follower.join();
  for (std::uint32_t rank = 0; rank < world; ++rank)
    if (!errors[rank].empty()) std::cerr << "V4.1 loopback rank " << rank << " failed: " << errors[rank] << '\n';
  for (std::uint32_t rank = 0; rank < world; ++rank)
    require(errors[rank].empty(), "V4.1 loopback rank " + std::to_string(rank) + ": " + errors[rank]);
  require(proofs[0] == proofs[1], "V4.1 loopback ranks disagree on the close proof");
  require(!(args.prefill_gate || args.joint_gate) || proofs[0] == 0, "V4.1 prefill gate failed");
  if (!args.serve && !args.prefill_gate && !args.joint_gate && !args.resident_gate) {
    require(results[0]->passes.back().generated == results[1]->passes.back().generated &&
                results[0]->hidden == results[1]->hidden && results[0]->logits == results[1]->logits,
            "V4.1 loopback ranks produced different outputs");
    report_generation(*ranks[0], *results[0], args.output, args.prompt);
    report_generation(*ranks[1], *results[1], fs::path(args.output.string() + "-rank1"),
                      args.prompt);
  }
  std::cerr << "V4.1 TP2 loopback closed: proof=" << proofs[0]
            << " collectives=" << collective.calls() << std::endl;
  for (auto& rank : ranks) rank->shutdown();
  return 0;
}

}  // namespace

namespace mirage::experiments::deepseek_v41::serve {
PipelineRankResources activate_pipeline_rank(const AdmittedPipelineRank& admitted,const CollectiveHooks& hooks) {
  admitted.verify_unchanged();
  require(hooks.world==2 && hooks.all_reduce_bf16 && hooks.all_reduce_fp32 && hooks.all_gather_fp32 && hooks.abort,
          "pipeline activation requires live TP2 hooks");
  const auto& projection=admitted.activation();
  auto context=std::make_shared<Context>();
  const Collectives collective{hooks.opaque,hooks.all_reduce_bf16,hooks.all_reduce_fp32,hooks.all_gather_fp32,
                              hooks.side_gather_fp32,hooks.world,hooks.broadcast};
  std::shared_ptr<Rank> owner=activate_resources(admitted.spec.tp_rank,projection.activation_manifest,
      context,collective,true,nullptr,&admitted);
  admitted.verify_unchanged();
  return {{admitted.spec.stage,admitted.spec.tp_rank,admitted.spec.layer_begin,admitted.spec.layer_end},
      *owner->runtime,*owner->pool,*owner->activation,projection.activation_manifest,hooks,owner,admitted};
}
}

#ifndef MIRAGE_V41_PIPELINE_LIBRARY
int main(int argc, char** argv) try {
  const auto args = parse(argc, argv);
  return args.pipeline_target ? run_pipeline(args) : !args.cluster.empty() ? run_cluster(args) : run_loopback(args);
} catch (const std::exception& error) {
  std::cerr << "V4.1 TP2 serve failed: " << error.what() << '\n';
  return 1;
}

#endif
