#include "mirage/backends/deepseek_v4_ffn/plugin.hpp"
#include "peer_connection.hpp"

#include <cuda.h>
#include <nlohmann/json.hpp>
#include <openssl/sha.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
namespace native = mirage::backends::deepseek_v4_ffn;
namespace transport = mirage::expert_transport;
using Json = nlohmann::json;

namespace {
void require(bool value, const char* message) {
  if (!value) throw std::runtime_error(message);
}
void cuda(CUresult result, const char* message) {
  if (result != CUDA_SUCCESS) throw std::runtime_error(message);
}
std::vector<char> read(const fs::path& path, std::size_t bytes) {
  std::ifstream stream(path, std::ios::binary | std::ios::ate);
  if (!stream || stream.tellg() != static_cast<std::streamoff>(bytes))
    throw std::runtime_error("bounded artifact size differs: " + path.string() +
                             " expected=" + std::to_string(bytes));
  std::vector<char> value(bytes);
  stream.seekg(0);
  require(static_cast<bool>(stream.read(value.data(), value.size())),
          "bounded artifact read failed");
  return value;
}
std::vector<char> read_index(const fs::path& path) {
  const auto bytes = fs::file_size(path);
  require(bytes > 0 && bytes < 4 * 1024 * 1024,
          "bounded Package index size differs");
  return read(path, static_cast<std::size_t>(bytes));
}
std::string sha256(const std::vector<char>& bytes) {
  std::array<unsigned char, SHA256_DIGEST_LENGTH> digest{};
  require(SHA256(reinterpret_cast<const unsigned char*>(bytes.data()),
                 bytes.size(), digest.data()) != nullptr,
          "Package pack SHA-256 failed");
  constexpr char digits[] = "0123456789abcdef";
  std::string result;
  result.reserve(2 * digest.size());
  for (const auto byte : digest) {
    result.push_back(digits[byte >> 4]);
    result.push_back(digits[byte & 15]);
  }
  return result;
}
struct Context final {
  CUdevice device{};
  CUcontext value{};
  Context() {
    cuda(cuInit(0), "cuInit");
    cuda(cuDeviceGet(&device, 0), "cuDeviceGet");
    cuda(cuDevicePrimaryCtxRetain(&value, device), "retain context");
    if (cuCtxPushCurrent(value) != CUDA_SUCCESS) {
      static_cast<void>(cuDevicePrimaryCtxRelease(device));
      throw std::runtime_error("push context failed");
    }
  }
  ~Context() {
    CUcontext popped{};
    if (cuCtxSynchronize() != CUDA_SUCCESS ||
        cuCtxPopCurrent(&popped) != CUDA_SUCCESS || popped != value ||
        cuDevicePrimaryCtxRelease(device) != CUDA_SUCCESS) std::terminate();
  }
};
struct Buffer final {
  CUdeviceptr value{};
  explicit Buffer(std::size_t bytes) { cuda(cuMemAlloc(&value, bytes), "device allocation"); }
  ~Buffer() { if (cuMemFree(value) != CUDA_SUCCESS) std::terminate(); }
};
struct Stream final {
  CUstream value{};
  Stream() { cuda(cuStreamCreate(&value, CU_STREAM_NON_BLOCKING), "create stream"); }
  ~Stream() {
    if (cuStreamSynchronize(value) != CUDA_SUCCESS ||
        cuStreamDestroy(value) != CUDA_SUCCESS) std::terminate();
  }
};
void compare(CUdeviceptr source, const fs::path& expected,
             std::size_t bytes, CUstream stream) {
  cuda(cuStreamSynchronize(stream), "drain numerical output");
  std::vector<char> actual(bytes);
  cuda(cuMemcpyDtoH(actual.data(), source, bytes), "download numerical output");
  const auto reference = read(expected, bytes);
  const auto difference = std::mismatch(actual.begin(), actual.end(), reference.begin());
  if (difference.first != actual.end())
    throw std::runtime_error(expected.filename().string() + " differs at byte " +
                             std::to_string(difference.first - actual.begin()));
}
constexpr std::size_t block_bytes = 13'369'344;
constexpr std::size_t live_hidden_bytes = 4096 * 2;
constexpr std::size_t live_route_bytes = 6 * (sizeof(std::int32_t) + sizeof(float));
constexpr std::size_t live_request_bytes = live_hidden_bytes + live_route_bytes;
constexpr std::size_t live_partial_bytes = 4096 * sizeof(float);
constexpr transport::FrameLimits live_limits{live_partial_bytes, 6, 1};
constexpr std::size_t shared_pack_bytes = 25'167'360;

transport::FrameHeader frame(transport::MessageKind kind,
                             const transport::Digest& deployment,
                             const transport::Digest& connection,
                             std::uint64_t sequence, bool data) {
  return {kind, deployment, connection, sequence, 1, 0, 1, 0, 0,
          data ? 1U : 0U, data ? 6U : 0U,
          transport::RemoteStatus::success};
}
}  // namespace

int main(int argc, char** argv) try {
  require(argc == 4 || argc == 5 || argc == 12 || argc == 13,
          "usage: native_probe EXPERT_PACKAGE ORACLE OWNER [ROUTER_PACKAGE] [--live-head|--live-worker LOCAL_IP PEER_IP PORT KEY DEPLOYMENT CONNECTION [SHARED_PACKAGE]]");
  const fs::path package(argv[1]), oracle(argv[2]);
  const int owner = std::stoi(argv[3]);
  require(owner == 0 || owner == 1, "owner must be 0 or 1");
  const bool live_head = (argc == 12 || argc == 13) &&
                         std::strcmp(argv[5], "--live-head") == 0;
  const bool live_worker = argc == 12 && std::strcmp(argv[5], "--live-worker") == 0;
  const bool prepared_ffn = argc == 13;
  require((argc != 12 && argc != 13) ||
              ((live_head && owner == 0 && std::strcmp(argv[4], "-") != 0) ||
               (live_worker && owner == 1 && std::strcmp(argv[4], "-") == 0)),
          "live role/owner/Router binding differs");
  transport::PeerEndpoint endpoint;
  transport::Digest key{}, deployment{}, connection{};
  if (argc == 12 || argc == 13) {
    unsigned port{};
    const auto* end = argv[8] + std::strlen(argv[8]);
    const auto parsed = std::from_chars(argv[8], end, port);
    require(parsed.ec == std::errc{} && parsed.ptr == end &&
                port >= 1024 && port <= 65535,
            "live service port differs");
    endpoint = {argv[6], argv[7], static_cast<std::uint16_t>(port)};
    key = transport::private_key(argv[9]);
    deployment = transport::parse_digest(argv[10]);
    connection = transport::parse_digest(argv[11]);
  }
  std::array<std::int64_t, 6> ids{};
  const auto id_bytes = read(oracle / "route_ids_i64.bin", sizeof(ids));
  std::memcpy(ids.data(), id_bytes.data(), id_bytes.size());
  for (std::size_t i = 0; i < ids.size(); ++i) {
    require(ids[i] >= 0 && ids[i] < 256,
            "official hash route ID is outside the admitted Expert domain");
    for (std::size_t prior = 0; prior < i; ++prior)
      require(ids[i] != ids[prior], "official hash routes repeat an Expert");
  }
  const auto encoded_index = read_index(package / "index.json");
  const auto index = Json::parse(encoded_index.begin(), encoded_index.end());
  const auto& blocks = index.at("blocks");
  require(blocks.is_array() && !blocks.empty() && blocks.size() <= 6,
          "bounded owner Package cardinality differs");
  std::vector<int> local;
  local.reserve(blocks.size());
  for (const auto& block : blocks) {
    const int expert = block.at("expert_id").get<int>();
    require(expert >= 0 && expert < 256 && expert / 128 == owner &&
                (local.empty() || expert > local.back()),
            "owner Package Expert ordering/domain differs");
    local.push_back(expert);
  }
  require(index.at("owner") == "node" + std::to_string(owner) &&
              index.at("schema_version") == 1 &&
              index.at("pack_bytes") == local.size() * block_bytes,
          "actual bounded Package owner/block manifest differs");
  const auto pack = read(package / "experts.pack", local.size() * block_bytes);
  require(index.at("pack_sha256").get<std::string>() == sha256(pack),
          "actual bounded Package pack digest differs");
  const auto input = read(oracle / "input_bf16.bin", 4096 * 2);
  const auto weights = read(oracle / "route_weights_fp32.bin", 6 * sizeof(float));
  std::vector<char> router_pack;
  if (argc == 5 || live_head) {
    const fs::path router_package(argv[4]);
    const auto encoded = read_index(router_package / "receipt.json");
    const auto receipt = Json::parse(encoded.begin(), encoded.end());
    require(receipt.at("kind") == "deepseek-v4-layer0-hash-router-direct-probe" &&
                receipt.at("pack_bytes") == 10'399'744 &&
                receipt.at("views").size() == 2 &&
                receipt.at("views").at(0).at("role") == "router.weight_fp32" &&
                receipt.at("views").at(0).at("offset") == 0 &&
                receipt.at("views").at(1).at("role") == "router.tid2eid" &&
                receipt.at("views").at(1).at("offset") == 4'194'304,
            "actual Router direct Package layout differs");
    router_pack = read(router_package / "router.pack", 10'399'744);
    require(sha256(router_pack) == receipt.at("pack_sha256").get<std::string>(),
            "actual Router pack SHA-256 differs");
  }
  std::vector<char> shared_pack;
  if (prepared_ffn) {
    const fs::path shared_package(argv[12]);
    const auto encoded = read_index(shared_package / "receipt.json");
    const auto receipt = Json::parse(encoded.begin(), encoded.end());
    require(receipt.at("kind") == "deepseek-v4-layer0-shared-direct-probe" &&
                receipt.at("pack_bytes") == shared_pack_bytes,
            "actual shared Expert Package differs");
    shared_pack = read(shared_package / "shared.pack", shared_pack_bytes);
    require(sha256(shared_pack) == receipt.at("pack_sha256").get<std::string>(),
            "actual shared Expert pack SHA-256 differs");
  }

  std::array<mirage::TensorViewDescriptor, 6> views{};
  std::array<std::string, 6> role_storage{};
  const auto& tensors = blocks.at(0).at("tensors");
  require(tensors.is_array() && tensors.size() == views.size(),
          "actual bounded Package view count differs");
  for (std::size_t i = 0; i < views.size(); ++i)
  {
    const auto& tensor = tensors.at(i);
    role_storage[i] = tensor.at("role").get<std::string>();
    const auto shape = tensor.at("shape").get<std::vector<std::int64_t>>();
    const auto strides = tensor.at("element_strides").get<std::vector<std::int64_t>>();
    require(shape.size() == 2 && strides.size() == 2,
            "actual bounded Package view rank differs");
    const auto dtype = tensor.at("dtype").get<std::string>();
    require(dtype == "NVFP4_PACKED" || dtype == "U8",
            "actual bounded Package view dtype differs");
    views[i] = {role_storage[i].c_str(),
                tensor.at("block_offset").get<std::size_t>(),
                tensor.at("length").get<std::size_t>(),
                dtype == "U8" ? mirage::ScalarType::uint8
                              : mirage::ScalarType::nvfp4_packed,
                2, {shape[0], shape[1], 0, 0},
                {strides[0], strides[1], 0, 0}};
  }
  for (std::size_t block = 0; block < blocks.size(); ++block) {
    const auto& actual = blocks.at(block);
    require(actual.at("layer_id") == 0 && actual.at("expert_id") == local[block] &&
                actual.at("owner") == "node" + std::to_string(owner) &&
                actual.at("pack_offset") == block * block_bytes &&
                actual.at("stored_bytes") == block_bytes &&
                actual.at("useful_bytes") == block_bytes &&
                actual.at("tensors").size() == views.size(),
            "actual bounded Expert entry differs");
    for (std::size_t i = 0; i < views.size(); ++i) {
      const auto& tensor = actual.at("tensors").at(i);
      require(tensor.at("role") == role_storage[i] &&
                  tensor.at("block_offset") == views[i].offset &&
                  tensor.at("length") == views[i].bytes &&
                  tensor.at("shape").at(0) == views[i].shape[0] &&
                  tensor.at("shape").at(1) == views[i].shape[1],
              "actual bounded Expert view differs from its table");
    }
  }
  const auto kernel_id = index.at("kernel_id").get<std::string>();
  const auto target = index.at("target_sm").get<std::string>();
  const auto quantization = index.at("quantization_id").get<std::string>();
  const auto& workspace_contract = index.at("workspace");
  const mirage::PackageKernelDescriptor package_descriptor{
      kernel_id.c_str(), target.c_str(), quantization.c_str(),
      index.at("arena_slot_bytes").get<std::size_t>(),
      workspace_contract.at("bytes_per_token").get<std::size_t>(),
      views.data(), views.size(), index.at("alignment").get<std::size_t>(),
      workspace_contract.at("max_tokens").get<std::size_t>()};
  const auto& plugin = native::routed_plugin();
  const char* reason{};
  require(plugin.validate_package(&package_descriptor, &reason),
          "V4 Package descriptor rejected");
  auto wrong_package = package_descriptor;
  wrong_package.quantization_id = "fp4-wrong";
  require(!plugin.validate_package(&wrong_package, &reason),
          "wrong V4 quantization was admitted");
  std::array<mirage::RuntimeTensorDescriptorV1, 3> inputs{{
      {"hidden", 8192, mirage::ScalarType::bf16, 2,
       {1, 4096, 0, 0}, {4096, 1, 0, 0}},
      {"route_ids", 24, mirage::ScalarType::int32, 2,
       {1, 6, 0, 0}, {6, 1, 0, 0}},
      {"route_weights", 24, mirage::ScalarType::fp32, 2,
       {1, 6, 0, 0}, {6, 1, 0, 0}}}};
  const mirage::RuntimeTensorDescriptorV1 output{
      "routed", 16384, mirage::ScalarType::fp32, 2,
      {1, 4096, 0, 0}, {4096, 1, 0, 0}};
  const mirage::ResidentNodeDescriptorV1 node{
      "layer.0.experts", "deepseek_v4.fp4_routed_expert.v1", "sm_121",
      65'536, 256, inputs.data(), inputs.size(), &output, 1,
      nullptr, 0, nullptr, 0};
  const mirage::RoutedDomainDescriptorV1 domain{0, 0, 256, 6};
  require(plugin.validate_node(nullptr, &node, &domain, &reason),
          "V4 routed node rejected");
  auto bad_node = node;
  bad_node.workspace_bytes = 0;
  require(!plugin.validate_node(nullptr, &bad_node, &domain, &reason),
          "wrong V4 workspace was admitted");

  auto context = std::make_shared<Context>();
  const native::ActivationInput activation{context->value, context};
  void* instance = plugin.create(&activation, &package_descriptor, &reason);
  require(instance != nullptr, "V4 Plugin activation failed");
  try {
    Buffer block_storage(pack.size() + 4095), hidden(8192), route_weights(24),
        partial(16384), workspace(65'536), other(16384);
    Stream stream;
    const mirage::RuntimeTensorDescriptorV1 shared_input{
        "hidden", 8192, mirage::ScalarType::bf16, 2,
        {1, 4096, 0, 0}, {4096, 1, 0, 0}};
    const mirage::RuntimeTensorDescriptorV1 shared_output{
        "shared", 8192, mirage::ScalarType::bf16, 2,
        {1, 4096, 0, 0}, {4096, 1, 0, 0}};
    const mirage::RuntimeTensorDescriptorV1 finish_inputs[]{
        {"routed", 16384, mirage::ScalarType::fp32, 2,
         {1, 4096, 0, 0}, {4096, 1, 0, 0}},
        {"shared", 8192, mirage::ScalarType::bf16, 2,
         {1, 4096, 0, 0}, {4096, 1, 0, 0}}};
    const mirage::RuntimeTensorDescriptorV1 final_output{
        "ffn", 8192, mirage::ScalarType::bf16, 2,
        {1, 4096, 0, 0}, {4096, 1, 0, 0}};
    constexpr std::size_t shared_weight_bytes = 2048U * 4096U;
    constexpr std::size_t shared_scale_bytes = 512;
    const mirage::ResidentOperandDescriptorV1 shared_views[]{
        {"shared.w1.weight", 0, shared_weight_bytes, mirage::ScalarType::fp8_e4m3, 2,
         {2048, 4096, 0, 0}, {4096, 1, 0, 0}},
        {"shared.w1.scale", shared_weight_bytes, shared_scale_bytes,
         mirage::ScalarType::uint8, 2, {16, 32, 0, 0}, {32, 1, 0, 0}},
        {"shared.w2.weight", shared_weight_bytes + shared_scale_bytes,
         shared_weight_bytes, mirage::ScalarType::fp8_e4m3, 2,
         {4096, 2048, 0, 0}, {2048, 1, 0, 0}},
        {"shared.w2.scale", 2 * shared_weight_bytes + shared_scale_bytes,
         shared_scale_bytes, mirage::ScalarType::uint8, 2,
         {32, 16, 0, 0}, {16, 1, 0, 0}},
        {"shared.w3.weight", 2 * (shared_weight_bytes + shared_scale_bytes),
         shared_weight_bytes, mirage::ScalarType::fp8_e4m3, 2,
         {2048, 4096, 0, 0}, {4096, 1, 0, 0}},
        {"shared.w3.scale", 3 * shared_weight_bytes + 2 * shared_scale_bytes,
         shared_scale_bytes, mirage::ScalarType::uint8, 2,
         {16, 32, 0, 0}, {32, 1, 0, 0}}};
    const mirage::ResidentNodeDescriptorV1 shared_node{
        "layer.0.shared", "deepseek_v4.fp8_shared_expert.v1", "sm_121",
        18'944, 256, &shared_input, 1, &shared_output, 1,
        nullptr, 0, shared_views, 6};
    const mirage::ResidentNodeDescriptorV1 finish_node{
        "layer.0.ffn_combine", "deepseek_v4.ffn_combine.v1", "sm_121",
        0, 256, finish_inputs, 2, &final_output, 1,
        nullptr, 0, nullptr, 0};
    const auto& shared_plugin = native::shared_ffn_plugin();
    std::unique_ptr<void, mirage::DestroyResidentKernelV1> shared_instance(
        nullptr, shared_plugin.destroy);
    std::unique_ptr<Buffer> shared_storage, shared_workspace,
                            shared_result, final_result;
    if (prepared_ffn) {
      require(shared_plugin.validate(&shared_node, &reason) &&
                  shared_plugin.validate(&finish_node, &reason),
              "preloaded shared/finish nodes differ");
      shared_storage = std::make_unique<Buffer>(shared_pack_bytes);
      shared_workspace = std::make_unique<Buffer>(18'944);
      shared_result = std::make_unique<Buffer>(8192);
      final_result = std::make_unique<Buffer>(8192);
      cuda(cuMemcpyHtoD(shared_storage->value, shared_pack.data(),
                         shared_pack.size()), "activate shared Expert Block");
      const mirage::ResidentNodeDescriptorV1* selected[]{&shared_node, &finish_node};
      shared_instance.reset(shared_plugin.create(&activation, selected, 2, &reason));
      require(shared_instance != nullptr, "preload shared/finish AOT failed");
    }
    std::vector<char> execution_hidden = input, execution_weights = weights;
    auto active_ids = ids;
    std::array<std::byte, live_request_bytes> request_payload{};
    std::array<std::byte, live_partial_bytes> remote_partial{};
    std::atomic_bool cancelled{false};
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(120);
    std::unique_ptr<transport::PeerConnection> peer;
    if (live_head || live_worker)
      peer = std::make_unique<transport::PeerConnection>(live_worker, endpoint,
                                                         deadline, cancelled);
    const auto send = [&](transport::FrameHeader header,
                          std::span<const std::byte> body) {
      require(peer && transport::send_frame(peer->fd(), key, header, body,
                                            live_limits, deadline, cancelled) ==
                          transport::IoStatus::success,
              "authenticated V4 send failed");
    };
    const auto receive = [&](transport::FrameHeader expected,
                             std::span<std::byte> body,
                             std::size_t expected_bytes) {
      require(peer != nullptr, "V4 receive has no Peer connection");
      const auto result = transport::receive_frame(peer->fd(), key, body,
                                                    live_limits, deadline,
                                                    cancelled);
      require(result.status == transport::IoStatus::success &&
                  result.header == expected &&
                  result.payload_bytes == expected_bytes,
              "authenticated V4 frame identity differs");
    };
    if (live_head) {
      send(frame(transport::MessageKind::hello, deployment, connection, 1, false), {});
      receive(frame(transport::MessageKind::ready, deployment, connection, 1, false), {}, 0);
    } else if (live_worker) {
      receive(frame(transport::MessageKind::hello, deployment, connection, 1, false), {}, 0);
      send(frame(transport::MessageKind::ready, deployment, connection, 1, false), {});
      receive(frame(transport::MessageKind::execute, deployment, connection, 2, true),
              request_payload, request_payload.size());
      for (std::size_t slot = 0; slot < ids.size(); ++slot) {
        std::int32_t transmitted{};
        std::memcpy(&transmitted, request_payload.data() + slot * sizeof(transmitted),
                    sizeof(transmitted));
        require(transmitted == ids[slot], "live V4 route ID differs");
        active_ids[slot] = transmitted;
      }
      require(std::memcmp(request_payload.data() + 6 * sizeof(std::int32_t),
                          weights.data(), weights.size()) == 0 &&
                  std::memcmp(request_payload.data() + live_route_bytes,
                              input.data(), input.size()) == 0,
              "live V4 hidden/weight payload differs from frozen reference");
      execution_hidden.assign(
          reinterpret_cast<const char*>(request_payload.data() + live_route_bytes),
          reinterpret_cast<const char*>(request_payload.data() + request_payload.size()));
      execution_weights.assign(
          reinterpret_cast<const char*>(request_payload.data() + 6 * sizeof(std::int32_t)),
          reinterpret_cast<const char*>(request_payload.data() + live_route_bytes));
    }
    const CUdeviceptr blocks = (block_storage.value + 4095) & ~CUdeviceptr{4095};
    cuda(cuMemcpyHtoD(blocks, pack.data(), pack.size()), "upload owner Blocks");
    cuda(cuMemcpyHtoD(hidden.value, execution_hidden.data(), execution_hidden.size()),
         "upload hidden");
    std::array<std::int32_t, 6> produced_ids{};
    std::array<float, 6> produced_weights{};
    if (router_pack.empty()) {
      cuda(cuMemcpyHtoD(route_weights.value, execution_weights.data(),
                         execution_weights.size()),
           "upload route weights");
    } else {
      constexpr std::size_t weight_bytes = 256U * 4096U * 4U;
      constexpr std::size_t router_workspace_bytes =
          4U * 1024U * 1024U + 4096U * 4U + 2U * 256U * 4U;
      Buffer router_storage(router_pack.size()), token(sizeof(std::int64_t)),
          route_ids(6 * 4), router_workspace(router_workspace_bytes);
      const auto token_bytes = read(oracle / "token_i64.bin", sizeof(std::int64_t));
      cuda(cuMemcpyHtoD(router_storage.value, router_pack.data(), router_pack.size()),
           "upload actual Router Block");
      cuda(cuMemcpyHtoD(token.value, token_bytes.data(), token_bytes.size()),
           "upload actual token ID");
      // Pageable uploads may still be in flight; drain before the non-blocking stream runs.
      cuda(cuCtxSynchronize(), "drain Router uploads");
      const mirage::RuntimeTensorDescriptorV1 router_inputs[]{
          {"hidden", 8192, mirage::ScalarType::bf16, 2,
           {1, 4096, 0, 0}, {4096, 1, 0, 0}},
          {"token", 8, mirage::ScalarType::int64, 1,
           {1, 0, 0, 0}, {1, 0, 0, 0}}};
      const mirage::RuntimeTensorDescriptorV1 router_outputs[]{
          {"ids", 24, mirage::ScalarType::int32, 2,
           {1, 6, 0, 0}, {6, 1, 0, 0}},
          {"weights", 24, mirage::ScalarType::fp32, 2,
           {1, 6, 0, 0}, {6, 1, 0, 0}}};
      const mirage::ResidentOperandDescriptorV1 router_operands[]{
          {"router.weight_fp32", 0, weight_bytes, mirage::ScalarType::fp32, 2,
           {256, 4096, 0, 0}, {4096, 1, 0, 0}},
          {"router.tid2eid", weight_bytes, 129280U * 6U * 8U,
           mirage::ScalarType::int64, 2,
           {129280, 6, 0, 0}, {6, 1, 0, 0}}};
      const mirage::ResidentNodeDescriptorV1 router_node{
          "layer.0.router", "deepseek_v4.hash_router.v1", "sm_121",
          router_workspace_bytes, 256, router_inputs, 2, router_outputs, 2,
          nullptr, 0, router_operands, 2};
      const auto& router = native::router_plugin();
      require(router.validate(&router_node, &reason), "actual Router node rejected");
      const mirage::ResidentNodeDescriptorV1* selected_nodes[]{&router_node};
      std::unique_ptr<void, mirage::DestroyResidentKernelV1> router_instance(
          router.create(&activation, selected_nodes, 1, &reason), router.destroy);
      require(router_instance != nullptr, "actual Router activation failed");
      const void* router_input_ptrs[]{reinterpret_cast<const void*>(hidden.value),
                                      reinterpret_cast<const void*>(token.value)};
      void* router_output_ptrs[]{reinterpret_cast<void*>(route_ids.value),
                                 reinterpret_cast<void*>(route_weights.value)};
      const void* router_operand_ptrs[]{
          reinterpret_cast<const void*>(router_storage.value),
          reinterpret_cast<const void*>(router_storage.value + weight_bytes)};
      const mirage::ResidentLaunchV1 router_launch{
          &router_node, router_input_ptrs, router_output_ptrs, nullptr,
          router_operand_ptrs, reinterpret_cast<void*>(router_workspace.value),
          1, 1, 0, stream.value};
      require(router.launch(router_instance.get(), &router_launch) ==
                  static_cast<std::int32_t>(mirage::KernelStatusV1::success),
              "actual Router Plugin launch failed");
      compare(route_ids.value, oracle / "route_ids_i32.bin", 24, stream.value);
      compare(route_weights.value, oracle / "route_weights_fp32.bin", 24,
              stream.value);
      cuda(cuMemcpyDtoH(produced_ids.data(), route_ids.value, 24),
           "read live Router IDs");
      cuda(cuMemcpyDtoH(produced_weights.data(), route_weights.value, 24),
           "read live Router weights");
      for (std::size_t slot = 0; slot < active_ids.size(); ++slot)
        active_ids[slot] = produced_ids[slot];
    }
    if (live_head) {
      std::memcpy(request_payload.data(), produced_ids.data(), 24);
      std::memcpy(request_payload.data() + 24, produced_weights.data(), 24);
      std::memcpy(request_payload.data() + live_route_bytes,
                  execution_hidden.data(), execution_hidden.size());
      send(frame(transport::MessageKind::execute, deployment, connection, 2, true),
           request_payload);
    }
    std::array<mirage::RoutedExpertBindingV1, 6> bindings{};
    std::array<std::uint32_t, 6> ordinals{}, expected_ids{};
    std::size_t count{};
    for (std::size_t slot = 0; slot < active_ids.size(); ++slot) {
      const auto it = std::find(local.begin(), local.end(), active_ids[slot]);
      if (it == local.end()) continue;
      const auto index = static_cast<std::size_t>(it - local.begin());
      bindings[count] = {0, static_cast<std::uint32_t>(active_ids[slot]), index,
                         1, reinterpret_cast<const void*>(blocks + index * block_bytes),
                         block_bytes};
      ordinals[count] = static_cast<std::uint32_t>(slot);
      expected_ids[count] = static_cast<std::uint32_t>(active_ids[slot]);
      ++count;
    }
    require(count == local.size(), "owner route split differs");
    const native::OwnerSubsetLaunch request{
        &node, &domain, bindings.data(), ordinals.data(), expected_ids.data(),
        count, static_cast<std::uint32_t>(owner),
        reinterpret_cast<const void*>(hidden.value),
        nullptr,
        reinterpret_cast<const void*>(route_weights.value),
        reinterpret_cast<void*>(partial.value),
        reinterpret_cast<void*>(workspace.value), 65'536, stream.value};
    auto bad_request = request;
    bad_request.owner = static_cast<std::uint32_t>(1 - owner);
    require(native::launch_owner_subset(instance, bad_request) ==
                mirage::KernelStatusV1::invalid_launch,
            "wrong owner route was submitted");
    auto stale = bindings;
    stale[0].expected_generation = 0;
    bad_request = request;
    bad_request.routes = stale.data();
    require(native::launch_owner_subset(instance, bad_request) ==
                mirage::KernelStatusV1::invalid_launch,
            "stale Expert generation was submitted");
    if (count >= 2) {
      auto duplicate = bindings;
      duplicate[1].page_index = duplicate[0].page_index;
      bad_request.routes = duplicate.data();
      require(native::launch_owner_subset(instance, bad_request) ==
                  mirage::KernelStatusV1::invalid_launch,
              "duplicate physical page was submitted");
    }
    bad_request = request;
    bad_request.workspace = reinterpret_cast<void*>(partial.value);
    require(native::launch_owner_subset(instance, bad_request) ==
                mirage::KernelStatusV1::invalid_launch,
            "overlapping owner workspace was submitted");
    bad_request = request;
    bad_request.route_count = 0;
    bad_request.routes = nullptr;
    bad_request.ordinals = nullptr;
    bad_request.expected_expert_ids = nullptr;
    require(native::launch_owner_subset(instance, bad_request) ==
                mirage::KernelStatusV1::success,
            "empty owner subset failed");
    cuda(cuStreamSynchronize(stream.value), "drain empty owner subset");
    std::array<unsigned char, 16384> zero{};
    cuda(cuMemcpyDtoH(zero.data(), partial.value, zero.size()),
         "download empty owner partial");
    require(std::all_of(zero.begin(), zero.end(), [](unsigned char x) { return x == 0; }),
            "empty owner partial is not zero");
    for (int replay = 0; replay < 2; ++replay) {
      require(native::launch_owner_subset(instance, request) ==
                  mirage::KernelStatusV1::success,
              "owner subset launch failed");
      compare(partial.value,
              oracle / ("owner" + std::to_string(owner) + "_fp32.bin"),
              16384, stream.value);
    }
    if (live_worker) {
      cuda(cuStreamSynchronize(stream.value), "drain live Worker partial");
      cuda(cuMemcpyDtoH(remote_partial.data(), partial.value, remote_partial.size()),
           "download live Worker partial");
      send(frame(transport::MessageKind::result, deployment, connection, 2, true),
           remote_partial);
      receive(frame(transport::MessageKind::close, deployment, connection, 3, false),
              {}, 0);
      send(frame(transport::MessageKind::close, deployment, connection, 3, false),
           {});
      peer->close();
    } else {
      const auto other_owner = 1 - owner;
      if (live_head) {
        receive(frame(transport::MessageKind::result, deployment, connection, 2, true),
                remote_partial, remote_partial.size());
        const auto expected = read(oracle / "owner1_fp32.bin", remote_partial.size());
        require(std::memcmp(remote_partial.data(), expected.data(), expected.size()) == 0,
                "live Worker FP32 partial differs");
        cuda(cuMemcpyHtoD(other.value, remote_partial.data(), remote_partial.size()),
             "upload live remote owner partial");
      } else {
        const auto other_bytes = read(
            oracle / ("owner" + std::to_string(other_owner) + "_fp32.bin"), 16384);
        cuda(cuMemcpyHtoD(other.value, other_bytes.data(), other_bytes.size()),
             "upload opposite owner partial");
      }
      cuda(cuCtxSynchronize(), "drain remote partial upload");
      CUdeviceptr rank0 = owner == 0 ? partial.value : other.value;
      CUdeviceptr rank1 = owner == 0 ? other.value : partial.value;
      require(native::add_owner_partial(instance,
                reinterpret_cast<const void*>(rank1),
                reinterpret_cast<void*>(rank0), stream.value) ==
                  mirage::KernelStatusV1::success,
              "two-owner partial add failed");
      require(native::add_owner_partial(instance,
                reinterpret_cast<const void*>(rank0),
                reinterpret_cast<void*>(rank0), stream.value) ==
                  mirage::KernelStatusV1::invalid_launch,
              "overlapping rank partials were admitted");
      compare(rank0, oracle / "routed_fp32.bin", 16384, stream.value);
      if (live_head) {
        if (prepared_ffn) {
          const void* shared_inputs[]{reinterpret_cast<const void*>(hidden.value)};
          void* shared_outputs[]{reinterpret_cast<void*>(shared_result->value)};
          const void* operands[]{
              reinterpret_cast<const void*>(shared_storage->value),
              reinterpret_cast<const void*>(shared_storage->value + shared_weight_bytes),
              reinterpret_cast<const void*>(shared_storage->value + shared_weight_bytes +
                                            shared_scale_bytes),
              reinterpret_cast<const void*>(shared_storage->value + 2 * shared_weight_bytes +
                                            shared_scale_bytes),
              reinterpret_cast<const void*>(shared_storage->value +
                                            2 * (shared_weight_bytes + shared_scale_bytes)),
              reinterpret_cast<const void*>(shared_storage->value +
                                            3 * shared_weight_bytes + 2 * shared_scale_bytes)};
          const mirage::ResidentLaunchV1 shared_launch{
              &shared_node, shared_inputs, shared_outputs, nullptr, operands,
              reinterpret_cast<void*>(shared_workspace->value),
              1, 1, 0, stream.value};
          require(shared_plugin.launch(shared_instance.get(), &shared_launch) ==
                      static_cast<std::int32_t>(mirage::KernelStatusV1::success),
                  "preloaded shared Expert launch failed");
          compare(shared_result->value, oracle / "shared_bf16.bin", 8192,
                  stream.value);
          const void* final_inputs[]{reinterpret_cast<const void*>(rank0),
                                     reinterpret_cast<const void*>(shared_result->value)};
          void* final_outputs[]{reinterpret_cast<void*>(final_result->value)};
          const mirage::ResidentLaunchV1 final_launch{
              &finish_node, final_inputs, final_outputs, nullptr, nullptr,
              nullptr, 1, 1, 0, stream.value};
          require(shared_plugin.launch(shared_instance.get(), &final_launch) ==
                      static_cast<std::int32_t>(mirage::KernelStatusV1::success),
                  "preloaded FFN combine launch failed");
          compare(final_result->value, oracle / "ffn_bf16.bin", 8192,
                  stream.value);
        }
        send(frame(transport::MessageKind::close, deployment, connection, 3, false),
             {});
        receive(frame(transport::MessageKind::close, deployment, connection, 3, false),
                {}, 0);
        peer->close();
      }
    }
    cuda(cuStreamSynchronize(stream.value), "drain owner Plugin");
  } catch (...) {
    plugin.destroy(instance);
    throw;
  }
  plugin.destroy(instance);
  if (live_head)
    std::cout << (prepared_ffn
        ? "V4 live Head: preloaded v1 shared/combine Plugin and final FFN BF16 bit-exact\n"
        : "V4 live Head: authenticated Worker FP32 partial, device Router and routed sum bit-exact\n");
  else if (live_worker)
    std::cout << "V4 live Worker: authenticated request and owner1 "
                 "FP32 partial bit-exact\n";
  else
    std::cout << "V4 v1 Plugin owner" << owner
              << " numeric/negative/lifecycle gate passed\n";
  return 0;
} catch (const std::exception& error) {
  std::cerr << "V4 v1 Plugin owner gate: " << error.what() << '\n';
  return 1;
}
