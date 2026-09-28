#include "shared_worker_executor.hpp"

#include "mirage/backends/glm_moe_dsa_resident/contract.hpp"
#include "mirage/backends/glm_moe_dsa_resident/driver_shared_bundle.hpp"
#include "peer_connection.hpp"
#include "sha256.hpp"
#include "strict_json.hpp"

#include <cuda.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

namespace mirage::experiments::glm_moe_dsa::dual_node {
namespace {
namespace native = backends::glm_moe_dsa_resident;
namespace t = expert_transport;
using Json = nlohmann::json;

constexpr std::size_t kHiddenBytes = native::hidden_size * 2;
constexpr std::size_t kGateUpBytes =
    2 * native::expert_intermediate_size * 2;
constexpr std::size_t kW13Bytes =
    2 * native::expert_intermediate_size * native::hidden_size;
constexpr std::size_t kW13ScaleBytes =
    2 * native::expert_intermediate_size * 12 * sizeof(std::int32_t);
constexpr std::size_t kW2Bytes =
    native::hidden_size * native::expert_intermediate_size;
constexpr std::size_t kW2ScaleBytes =
    native::hidden_size * 4 * sizeof(std::int32_t);
constexpr std::size_t kUploadChunkBytes = 64 * 1024 * 1024;
constexpr std::size_t kMaximumReceiptBytes = 16 * 1024 * 1024;
constexpr std::uint64_t kMaximumPackBytes = std::uint64_t{4} * 1024 * 1024 * 1024;
constexpr char kPackName[] = "shared_experts.pack";
constexpr char kReceiptName[] = "receipt.json";
constexpr char kKind[] = "mirage.shared_expert_worker_export";
constexpr std::array<std::string_view, 4> kRoles{
    "gate_up.weight", "gate_up.inverse_scale", "down.weight",
    "down.inverse_scale"};
constexpr auto kLayout = native::SharedExpertWorkspaceLayout::frozen();
static_assert(kLayout.valid());

void require(const bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

void cuda(const CUresult result, const char* message) {
  require(result == CUDA_SUCCESS, message);
}

void fields(const Json& value,
            const std::initializer_list<const char*> names) {
  require(value.is_object() && value.size() == names.size(),
          "shared Worker receipt fields differ");
  for (const auto* name : names)
    require(value.contains(name), "shared Worker receipt field missing");
}

std::uint64_t integer(const Json& value, const std::uint64_t low,
                      const std::uint64_t high) {
  require(value.is_number_unsigned() ||
              (value.is_number_integer() && value.get<std::int64_t>() >= 0),
          "shared Worker receipt integer type differs");
  const auto result = value.get<std::uint64_t>();
  require(result >= low && result <= high,
          "shared Worker receipt integer outside bound");
  return result;
}

bool power_of_two(const std::uint64_t value) noexcept {
  return value != 0 && (value & (value - 1)) == 0;
}

t::Digest digest(const std::string& payload) {
  detail::Sha256 value;
  value.update(reinterpret_cast<const std::byte*>(payload.data()),
               payload.size());
  return value.finish();
}

void cancelled(const std::atomic_bool& value) {
  if (value.load(std::memory_order_acquire))
    throw std::system_error(
        std::make_error_code(std::errc::operation_canceled),
        "shared Worker execution cancelled");
}

struct Context final {
  CUdevice device{};
  CUcontext value{};
  Context() {
    cuda(cuInit(0), "shared Worker cuInit failed");
    cuda(cuDeviceGet(&device, 0), "shared Worker device lookup failed");
    int major{}, minor{}, sms{};
    cuda(cuDeviceGetAttribute(&major,
                              CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
                              device),
         "shared Worker major lookup failed");
    cuda(cuDeviceGetAttribute(&minor,
                              CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
                              device),
         "shared Worker minor lookup failed");
    cuda(cuDeviceGetAttribute(&sms, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,
                              device),
         "shared Worker SM lookup failed");
    require(major == 12 && minor == 1 && sms == 48,
            "shared Worker requires GB10 sm_121/48-SM");
    cuda(cuDevicePrimaryCtxRetain(&value, device),
         "shared Worker primary context retain failed");
  }
  ~Context() {
    if (value != nullptr && cuDevicePrimaryCtxRelease(device) != CUDA_SUCCESS)
      std::terminate();
  }
};

struct Current final {
  CUcontext expected{};
  explicit Current(const CUcontext context) : expected(context) {
    cuda(cuCtxPushCurrent(expected), "shared Worker context push failed");
  }
  ~Current() {
    CUcontext actual{};
    if (cuCtxPopCurrent(&actual) != CUDA_SUCCESS || actual != expected)
      std::terminate();
  }
};

bool same_file(const struct stat& left, const struct stat& right) noexcept {
#if defined(__APPLE__)
  const auto lm = left.st_mtimespec, rm = right.st_mtimespec;
  const auto lc = left.st_ctimespec, rc = right.st_ctimespec;
#else
  const auto lm = left.st_mtim, rm = right.st_mtim;
  const auto lc = left.st_ctim, rc = right.st_ctim;
#endif
  return left.st_dev == right.st_dev && left.st_ino == right.st_ino &&
         left.st_mode == right.st_mode && left.st_nlink == right.st_nlink &&
         left.st_uid == right.st_uid && left.st_gid == right.st_gid &&
         left.st_size == right.st_size && lm.tv_sec == rm.tv_sec &&
         lm.tv_nsec == rm.tv_nsec && lc.tv_sec == rc.tv_sec &&
         lc.tv_nsec == rc.tv_nsec;
}

std::filesystem::path checked_path(const std::filesystem::path& input) {
  require(!input.empty() && input.native().find('\0') == std::string::npos,
          "shared Worker pack path is not immutable");
  for (const auto& component : input)
    require(component != "..", "shared Worker pack path is not immutable");
  const auto absolute = std::filesystem::absolute(input);
  std::filesystem::path prefix;
  for (const auto& component : absolute) {
    prefix /= component;
    struct stat item {};
    require(::lstat(prefix.c_str(), &item) == 0 && !S_ISLNK(item.st_mode),
            "shared Worker pack path is not immutable");
  }
  return absolute;
}

struct InputFile final {
  std::filesystem::path path;
  int fd{-1};
  struct stat before {};
  explicit InputFile(const std::filesystem::path& input)
      : path(checked_path(input)),
        fd(::open(path.c_str(),
                  O_RDONLY | O_CLOEXEC | O_NONBLOCK | O_NOFOLLOW)) {}
  ~InputFile() {
    if (fd >= 0) ::close(fd);
  }
};

struct Pinned final {
  void* data{};
  explicit Pinned(const std::size_t bytes) {
    cuda(cuMemHostAlloc(&data, bytes, 0),
         "shared Worker pinned allocation failed");
  }
  ~Pinned() {
    if (data != nullptr && cuMemFreeHost(data) != CUDA_SUCCESS)
      std::terminate();
  }
};

struct Block final {
  std::uint32_t layer{};
  std::array<std::size_t, 4> offsets{};
};

struct Package final {
  std::filesystem::path pack_path;
  t::Digest pack_sha{};
  std::size_t pack_bytes{};
  std::vector<Block> blocks;
};

void string_is(const Json& value, const std::string_view expected,
               const char* message) {
  require(value.is_string() && value.get_ref<const std::string&>() == expected,
          message);
}

void array_is(const Json& value, const std::initializer_list<std::uint64_t> expected,
              const char* message) {
  require(value.is_array() && value.size() == expected.size(), message);
  std::size_t index{};
  for (const auto wanted : expected)
    require(integer(value[index++], 0, kMaximumPackBytes) == wanted, message);
}

Package parse_package(const std::filesystem::path& root,
                      const t::Digest& expected_receipt,
                      std::span<const std::uint32_t> allowed_layers) {
  require(!allowed_layers.empty(), "shared Worker layer set is empty");
  auto layers = std::vector<std::uint32_t>(allowed_layers.begin(),
                                           allowed_layers.end());
  std::sort(layers.begin(), layers.end());
  require(std::adjacent_find(layers.begin(), layers.end()) == layers.end(),
          "shared Worker layer set has duplicates");
  const auto receipt_path = root / kReceiptName;
  const auto payload = read_regular_file(receipt_path, kMaximumReceiptBytes);
  require(digest(payload) == expected_receipt,
          "shared Worker receipt SHA-256 differs");
  const auto receipt = detail::parse_strict_json(payload);
  fields(receipt,
         {"schema_version", "kind", "identity", "source", "blocks", "pack"});
  require(integer(receipt.at("schema_version"), 1, 1) == 1,
          "shared Worker receipt v1 required");
  string_is(receipt.at("kind"), kKind, "shared Worker receipt kind differs");
  require(receipt.at("identity").is_object() &&
              receipt.at("source").is_object(),
          "shared Worker provenance is missing");

  const auto& pack = receipt.at("pack");
  fields(pack,
         {"file", "data_bytes", "padding_bytes", "pack_bytes", "sha256"});
  string_is(pack.at("file"), kPackName, "shared Worker pack name differs");
  Package result;
  result.pack_bytes = static_cast<std::size_t>(
      integer(pack.at("pack_bytes"), 1, kMaximumPackBytes));
  const auto data_bytes = integer(pack.at("data_bytes"), 1, result.pack_bytes);
  const auto padding_bytes =
      integer(pack.at("padding_bytes"), 0, result.pack_bytes);
  require(data_bytes + padding_bytes == result.pack_bytes,
          "shared Worker pack byte ledger differs");
  require(pack.at("sha256").is_string(),
          "shared Worker pack SHA-256 type differs");
  result.pack_sha = parse_digest(pack.at("sha256").get_ref<const std::string&>());
  result.pack_path = root / kPackName;

  const auto& blocks = receipt.at("blocks");
  require(blocks.is_array() && blocks.size() == layers.size(),
          "shared Worker block/layer count differs");
  std::uint64_t previous_end{}, actual_data{}, actual_padding{};
  const std::array<std::size_t, 4> lengths{
      kW13Bytes, kW13ScaleBytes, kW2Bytes, kW2ScaleBytes};
  for (std::size_t block_index = 0; block_index < blocks.size();
       ++block_index) {
    const auto& item = blocks[block_index];
    fields(item, {"layer_id", "node_id", "operation_id", "kernel_id",
                  "operands"});
    const auto layer = static_cast<std::uint32_t>(
        integer(item.at("layer_id"), 0, std::numeric_limits<std::uint32_t>::max()));
    require(layer == layers[block_index],
            "shared Worker block layer differs from deployment");
    const auto operation = "layer." + std::to_string(layer) + ".shared_expert";
    string_is(item.at("node_id"), operation,
              "shared Worker node ID differs");
    string_is(item.at("operation_id"), operation,
              "shared Worker operation ID differs");
    string_is(item.at("kernel_id"), native::shared_expert_kernel_id,
              "shared Worker kernel ID differs");
    const auto& operands = item.at("operands");
    require(operands.is_array() && operands.size() == kRoles.size(),
            "shared Worker operand count differs");
    Block block{layer};
    for (std::size_t ordinal = 0; ordinal < operands.size(); ++ordinal) {
      const auto& operand = operands[ordinal];
      fields(operand, {"ordinal", "role", "source", "destination"});
      require(integer(operand.at("ordinal"), ordinal, ordinal) == ordinal,
              "shared Worker operand ordinal differs");
      string_is(operand.at("role"), kRoles[ordinal],
                "shared Worker operand role differs");
      require(operand.at("source").is_object(),
              "shared Worker operand provenance is missing");
      const auto& destination = operand.at("destination");
      fields(destination,
             {"view_id", "file", "offset", "length", "sha256", "dtype",
              "element_bytes", "shape", "element_strides", "alignment"});
      const auto view_id = "resident.layer." + std::to_string(layer) +
                           ".shared." + std::string(kRoles[ordinal]);
      string_is(destination.at("view_id"), view_id,
                "shared Worker view ID differs");
      string_is(destination.at("file"), kPackName,
                "shared Worker operand pack differs");
      const auto alignment = integer(destination.at("alignment"), 16, 1 << 20);
      require(power_of_two(alignment),
              "shared Worker operand alignment differs");
      const auto offset = integer(destination.at("offset"), 0, result.pack_bytes);
      const auto length = integer(destination.at("length"), 1, result.pack_bytes);
      require(length == lengths[ordinal] && offset % alignment == 0 &&
                  offset >= previous_end && length <= result.pack_bytes - offset,
              "shared Worker operand extent differs");
      require(destination.at("sha256").is_string(),
              "shared Worker operand SHA-256 type differs");
      static_cast<void>(parse_digest(
          destination.at("sha256").get_ref<const std::string&>()));
      if (ordinal == 0 || ordinal == 2) {
        string_is(destination.at("dtype"), "fp8_e4m3",
                  "shared Worker FP8 dtype differs");
        require(integer(destination.at("element_bytes"), 1, 1) == 1,
                "shared Worker FP8 element size differs");
      } else {
        string_is(destination.at("dtype"), "int32",
                  "shared Worker scale dtype differs");
        require(integer(destination.at("element_bytes"), 4, 4) == 4,
                "shared Worker scale element size differs");
      }
      if (ordinal == 0) {
        array_is(destination.at("shape"),
                 {2 * native::expert_intermediate_size, native::hidden_size},
                 "shared Worker w13 shape differs");
        array_is(destination.at("element_strides"), {native::hidden_size, 1},
                 "shared Worker w13 stride differs");
      } else if (ordinal == 1) {
        array_is(destination.at("shape"),
                 {2 * native::expert_intermediate_size, 12},
                 "shared Worker w13 scale shape differs");
        array_is(destination.at("element_strides"),
                 {1, 2 * native::expert_intermediate_size},
                 "shared Worker w13 scale stride differs");
      } else if (ordinal == 2) {
        array_is(destination.at("shape"),
                 {native::hidden_size, native::expert_intermediate_size},
                 "shared Worker w2 shape differs");
        array_is(destination.at("element_strides"),
                 {native::expert_intermediate_size, 1},
                 "shared Worker w2 stride differs");
      } else {
        array_is(destination.at("shape"), {native::hidden_size, 4},
                 "shared Worker w2 scale shape differs");
        array_is(destination.at("element_strides"), {1, native::hidden_size},
                 "shared Worker w2 scale stride differs");
      }
      actual_padding += offset - previous_end;
      actual_data += length;
      previous_end = offset + length;
      block.offsets[ordinal] = static_cast<std::size_t>(offset);
    }
    result.blocks.push_back(block);
  }
  require(previous_end == result.pack_bytes && actual_data == data_bytes &&
              actual_padding == padding_bytes,
          "shared Worker destination/pack closure differs");
  return result;
}

t::Digest upload_pack(const std::filesystem::path& path,
                      const std::size_t bytes, const CUdeviceptr destination,
                      const CUstream stream) {
  InputFile file(path);
  require(file.fd >= 0 && ::fstat(file.fd, &file.before) == 0 &&
              S_ISREG(file.before.st_mode) && file.before.st_size >= 0 &&
              static_cast<std::uint64_t>(file.before.st_size) == bytes,
          "shared Worker pack requires its exact regular file");
  Pinned staging(kUploadChunkBytes);
  detail::Sha256 sha;
  std::size_t offset{};
  while (offset < bytes) {
    const auto wanted = std::min(bytes - offset, kUploadChunkBytes);
    std::size_t received{};
    while (received < wanted) {
      const auto count = ::pread(
          file.fd, static_cast<std::byte*>(staging.data) + received,
          wanted - received, static_cast<off_t>(offset + received));
      if (count < 0 && errno == EINTR) continue;
      require(count > 0, "shared Worker pack changed during read");
      received += static_cast<std::size_t>(count);
    }
    sha.update(static_cast<const std::byte*>(staging.data), wanted);
    cuda(cuMemcpyHtoDAsync(destination + offset, staging.data, wanted, stream),
         "shared Worker pack upload failed");
    cuda(cuStreamSynchronize(stream),
         "shared Worker pack upload synchronization failed");
#if defined(POSIX_FADV_DONTNEED)
    static_cast<void>(::posix_fadvise(file.fd, static_cast<off_t>(offset),
                                     static_cast<off_t>(wanted),
                                     POSIX_FADV_DONTNEED));
#endif
    offset += wanted;
  }
  struct stat after {}, named {};
  require(::fstat(file.fd, &after) == 0 && same_file(file.before, after) &&
              ::lstat(file.path.c_str(), &named) == 0 &&
              same_file(file.before, named),
          "shared Worker pack identity changed during upload");
  return sha.finish();
}

std::uintptr_t at(const CUdeviceptr base,
                  const native::WorkspaceRegion region) noexcept {
  return static_cast<std::uintptr_t>(base) + region.offset;
}

KernelStatusV1 compute(native::DriverSharedExpertM1Bundle& driver,
                       const std::array<const void*, 4>& weights,
                       const CUdeviceptr hidden, const CUdeviceptr workspace,
                       const CUdeviceptr output, const CUstream stream) noexcept {
  auto status = driver.quantize_hidden(
      {static_cast<std::uintptr_t>(hidden), kHiddenBytes,
       at(workspace, kLayout.input_fp8), kLayout.input_fp8.bytes,
       at(workspace, kLayout.input_scale_i32),
       kLayout.input_scale_i32.bytes, stream});
  if (status != KernelStatusV1::success) return status;
  status = driver.project(
      {native::SharedProjection::w13, at(workspace, kLayout.input_fp8),
       kLayout.input_fp8.bytes, at(workspace, kLayout.input_scale_i32),
       kLayout.input_scale_i32.bytes,
       reinterpret_cast<std::uintptr_t>(weights[0]), kW13Bytes,
       reinterpret_cast<std::uintptr_t>(weights[1]), kW13ScaleBytes,
       at(workspace, kLayout.gate_up_bf16), kGateUpBytes, stream});
  if (status != KernelStatusV1::success) return status;
  status = driver.swiglu_quantize(
      {at(workspace, kLayout.gate_up_bf16), kGateUpBytes,
       at(workspace, kLayout.activation_fp8), kLayout.activation_fp8.bytes,
       at(workspace, kLayout.activation_scale_i32),
       kLayout.activation_scale_i32.bytes, stream});
  if (status != KernelStatusV1::success) return status;
  return driver.project(
      {native::SharedProjection::w2, at(workspace, kLayout.activation_fp8),
       kLayout.activation_fp8.bytes,
       at(workspace, kLayout.activation_scale_i32),
       kLayout.activation_scale_i32.bytes,
       reinterpret_cast<std::uintptr_t>(weights[2]), kW2Bytes,
       reinterpret_cast<std::uintptr_t>(weights[3]), kW2ScaleBytes,
       static_cast<std::uintptr_t>(output), kHiddenBytes, stream});
}

}  // namespace

struct SharedWorkerExecutor::Impl final {
  Package package;
  std::shared_ptr<Context> context;
  std::unique_ptr<native::DriverSharedExpertM1Bundle> driver;
  CUdeviceptr weight_pack{}, hidden{}, workspace{}, output{};
  CUstream stream{};
  void* staging{};
  std::atomic_flag busy = ATOMIC_FLAG_INIT;
  bool pending{};

  ~Impl() {
    if (!context) return;
    if (busy.test_and_set(std::memory_order_acquire)) std::terminate();
    Current current(context->value);
    if (stream != nullptr && cuStreamSynchronize(stream) != CUDA_SUCCESS)
      std::terminate();
    driver.reset();
    if (output != 0 && cuMemFree(output) != CUDA_SUCCESS) std::terminate();
    if (workspace != 0 && cuMemFree(workspace) != CUDA_SUCCESS)
      std::terminate();
    if (hidden != 0 && cuMemFree(hidden) != CUDA_SUCCESS) std::terminate();
    if (weight_pack != 0 && cuMemFree(weight_pack) != CUDA_SUCCESS)
      std::terminate();
    if (stream != nullptr && cuStreamDestroy(stream) != CUDA_SUCCESS)
      std::terminate();
    if (staging != nullptr && cuMemFreeHost(staging) != CUDA_SUCCESS)
      std::terminate();
  }

  const Block& block(const std::uint32_t layer) const {
    const auto found = std::lower_bound(
        package.blocks.begin(), package.blocks.end(), layer,
        [](const Block& value, const std::uint32_t wanted) {
          return value.layer < wanted;
        });
    require(found != package.blocks.end() && found->layer == layer,
            "shared Worker layer is not admitted");
    return *found;
  }

  std::array<const void*, 4> weights(const Block& value) const noexcept {
    std::array<const void*, 4> result{};
    for (std::size_t i = 0; i < result.size(); ++i)
      result[i] = reinterpret_cast<const void*>(weight_pack + value.offsets[i]);
    return result;
  }

  void cancel() noexcept {
    if (!busy.test(std::memory_order_acquire)) return;
    CUcontext actual{};
    const bool pushed = cuCtxGetCurrent(&actual) != CUDA_SUCCESS ||
                        actual != context->value;
    bool ok = !pushed || cuCtxPushCurrent(context->value) == CUDA_SUCCESS;
    if (ok && stream != nullptr && cuStreamSynchronize(stream) != CUDA_SUCCESS)
      ok = false;
    if (pushed && ok) {
      actual = nullptr;
      if (cuCtxPopCurrent(&actual) != CUDA_SUCCESS || actual != context->value)
        ok = false;
    }
    pending = false;
    busy.clear(std::memory_order_release);
    if (!ok) std::terminate();
  }

  void begin(const std::uint32_t layer,
             const std::span<const std::byte> input,
             const std::atomic_bool& stop) {
    require(!busy.test_and_set(std::memory_order_acquire),
            "concurrent shared Worker execution rejected");
    try {
      require(input.size() == kHiddenBytes && input.data() != nullptr,
              "shared Worker hidden extent differs");
      cancelled(stop);
      const auto& selected = block(layer);
      Current current(context->value);
      auto* host = static_cast<std::byte*>(staging);
      std::memcpy(host, input.data(), kHiddenBytes);
      cuda(cuMemcpyHtoDAsync(hidden, host, kHiddenBytes, stream),
           "shared Worker hidden upload failed");
      require(compute(*driver, weights(selected), hidden, workspace, output,
                      stream) == KernelStatusV1::success,
              "shared Worker native execution failed");
      cuda(cuMemcpyDtoHAsync(host + kHiddenBytes, output, kHiddenBytes, stream),
           "shared Worker output readback failed");
      pending = true;
    } catch (...) {
      cancel();
      throw;
    }
  }

  void complete(const std::span<std::byte> result,
                const std::atomic_bool& stop) {
    try {
      require(pending && result.size() == kHiddenBytes &&
                  result.data() != nullptr,
              "shared Worker completion extent/state differs");
      Current current(context->value);
      cuda(cuStreamSynchronize(stream),
           "shared Worker completion synchronization failed");
      cancelled(stop);
      std::memcpy(result.data(), static_cast<std::byte*>(staging) + kHiddenBytes,
                  kHiddenBytes);
      pending = false;
      busy.clear(std::memory_order_release);
      cancelled(stop);
    } catch (...) {
      cancel();
      throw;
    }
  }
};

SharedWorkerExecutor::SharedWorkerExecutor(
    const std::filesystem::path& package_root,
    const t::Digest& receipt_sha256,
    const std::filesystem::path& w13_bundle_root,
    const std::filesystem::path& w2_bundle_root,
    const std::span<const std::uint32_t> allowed_layers)
    : impl_(std::make_unique<Impl>()) {
  impl_->package =
      parse_package(package_root, receipt_sha256, allowed_layers);
  impl_->context = std::make_shared<Context>();
  Current current(impl_->context->value);
  cuda(cuStreamCreate(&impl_->stream, CU_STREAM_NON_BLOCKING),
       "shared Worker stream allocation failed");
  cuda(cuMemAlloc(&impl_->weight_pack, impl_->package.pack_bytes),
       "shared Worker weight allocation failed");
  require(upload_pack(impl_->package.pack_path, impl_->package.pack_bytes,
                      impl_->weight_pack, impl_->stream) ==
              impl_->package.pack_sha,
          "shared Worker pack SHA-256 differs");
  cuda(cuMemAlloc(&impl_->hidden, kHiddenBytes),
       "shared Worker hidden allocation failed");
  cuda(cuMemAlloc(&impl_->workspace, kLayout.bytes),
       "shared Worker workspace allocation failed");
  cuda(cuMemAlloc(&impl_->output, kHiddenBytes),
       "shared Worker output allocation failed");
  cuda(cuMemHostAlloc(&impl_->staging, 2 * kHiddenBytes, 0),
       "shared Worker staging allocation failed");
  impl_->driver = native::DriverSharedExpertM1Bundle::activate(
      {w13_bundle_root, w2_bundle_root});
  cuda(cuMemsetD8Async(impl_->hidden, 0, kHiddenBytes, impl_->stream),
       "shared Worker warmup input initialization failed");
  require(compute(*impl_->driver, impl_->weights(impl_->package.blocks.front()),
                  impl_->hidden, impl_->workspace, impl_->output,
                  impl_->stream) == KernelStatusV1::success,
          "shared Worker warmup launch failed");
  cuda(cuStreamSynchronize(impl_->stream),
       "shared Worker warmup synchronization failed");
}

SharedWorkerExecutor::~SharedWorkerExecutor() = default;

void SharedWorkerExecutor::begin(
    const std::uint32_t layer, const std::span<const std::byte> hidden,
    const std::atomic_bool& cancelled) {
  impl_->begin(layer, hidden, cancelled);
}

void SharedWorkerExecutor::complete(
    const std::span<std::byte> output,
    const std::atomic_bool& cancelled) {
  impl_->complete(output, cancelled);
}

void SharedWorkerExecutor::cancel() noexcept { impl_->cancel(); }

void SharedWorkerExecutor::execute(
    const std::uint32_t layer, const std::span<const std::byte> hidden,
    const std::span<std::byte> output, const std::atomic_bool& cancelled) {
  begin(layer, hidden, cancelled);
  complete(output, cancelled);
}

}  // namespace mirage::experiments::glm_moe_dsa::dual_node
