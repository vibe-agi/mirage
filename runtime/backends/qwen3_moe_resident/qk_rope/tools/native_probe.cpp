// Scoped native entry, adapting the existing basic probe's Driver ownership
// and raw-file checks. No expected output/reference code is loaded here.
#include "mirage/backends/qwen3_moe_resident/qk_rope_plugin.hpp"
#include "qk_rope_cubin.hpp"
#include "qk_rope_prepare_cubin.hpp"
#include "fixture.hpp"
#include <cuda.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fcntl.h>
#include <iostream>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/stat.h>
#include <unistd.h>
#include <utility>
#include <vector>

namespace {
namespace backend = mirage::backends::qwen3_moe_resident;
namespace aot = mirage::backends::glm_moe_dsa_resident::embedded;
constexpr std::size_t guard_bytes = 256;
void require(bool value, const char* why) { if (!value) throw std::runtime_error(why); }
void cuda(CUresult value, const char* why) { require(value == CUDA_SUCCESS, why); }
struct Fd {
  int value;
  explicit Fd(int descriptor) : value(descriptor) {}
  ~Fd() { if (value >= 0) ::close(value); }
  Fd(const Fd&) = delete;
  Fd& operator=(const Fd&) = delete;
};
bool same_file(const struct stat& before, const struct stat& after) {
#if defined(__APPLE__)
  const auto bm = before.st_mtimespec, am = after.st_mtimespec;
  const auto bc = before.st_ctimespec, ac = after.st_ctimespec;
#else
  const auto bm = before.st_mtim, am = after.st_mtim;
  const auto bc = before.st_ctim, ac = after.st_ctim;
#endif
  return before.st_dev == after.st_dev && before.st_ino == after.st_ino && before.st_size == after.st_size &&
      bm.tv_sec == am.tv_sec && bm.tv_nsec == am.tv_nsec && bc.tv_sec == ac.tv_sec && bc.tv_nsec == ac.tv_nsec;
}
std::vector<std::byte> read(const std::filesystem::path& path, std::size_t bytes) {
  Fd file(::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK));
  require(file.value >= 0, "cannot open raw operand");
  struct stat before{}, after{};
  require(::fstat(file.value, &before) == 0 && S_ISREG(before.st_mode) && before.st_size == static_cast<off_t>(bytes),
          "raw operand type/extent differs");
  std::vector<std::byte> result(bytes);
  std::size_t offset = 0;
  while (offset < bytes) {
    const auto got = ::pread(file.value, result.data() + offset, bytes - offset, static_cast<off_t>(offset));
    if (got < 0 && errno == EINTR) continue;
    require(got > 0, "short raw operand read"); offset += static_cast<std::size_t>(got);
  }
  require(::fstat(file.value, &after) == 0 && same_file(before, after), "raw operand changed during read");
  return result;
}
void write(const std::filesystem::path& path, std::span<const std::byte> value) {
  Fd file(::open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC | O_NOFOLLOW, 0600));
  require(file.value >= 0, "computed output exists or cannot be created");
  std::size_t offset = 0;
  while (offset < value.size()) {
    const auto wrote = ::write(file.value, value.data() + offset, value.size() - offset);
    if (wrote < 0 && errno == EINTR) continue;
    require(wrote > 0, "short computed output write"); offset += static_cast<std::size_t>(wrote);
  }
  require(::fsync(file.value) == 0, "computed output fsync failed");
  require(::close(std::exchange(file.value, -1)) == 0, "computed output close failed");
}
struct Context {
  CUdevice device{};
  CUcontext value{};
  Context() {
    cuda(cuInit(0), "cuInit failed"); cuda(cuDeviceGet(&device, 0), "device query failed");
    cuda(cuDevicePrimaryCtxRetain(&value, device), "context retain failed");
    if (cuCtxPushCurrent(value) != CUDA_SUCCESS) {
      if (cuDevicePrimaryCtxRelease(device) != CUDA_SUCCESS) std::terminate();
      throw std::runtime_error("context push failed");
    }
  }
  ~Context() {
    CUcontext popped{};
    if (cuCtxSynchronize() != CUDA_SUCCESS || cuCtxPopCurrent(&popped) != CUDA_SUCCESS ||
        popped != value || cuDevicePrimaryCtxRelease(device) != CUDA_SUCCESS) std::terminate();
  }
};
struct Stream {
  CUstream value{};
  Stream() { cuda(cuStreamCreate(&value, CU_STREAM_NON_BLOCKING), "stream create failed"); }
  ~Stream() {
    if (cuStreamSynchronize(value) != CUDA_SUCCESS || cuStreamDestroy(value) != CUDA_SUCCESS) std::terminate();
  }
};
struct Buffer {
  CUdeviceptr allocation{};
  CUstream stream;
  std::vector<std::byte> original, observed, first;
  bool readonly;
  Buffer(std::vector<std::byte> bytes, CUstream owner_stream, bool immutable)
      : stream(owner_stream), original(std::move(bytes)), observed(original.size() + 2 * guard_bytes),
        first(original.size()), readonly(immutable) {
    cuda(cuMemAlloc(&allocation, observed.size()), "operand allocation failed");
    try { restore(); }
    catch (...) {
      if (cuStreamSynchronize(stream) != CUDA_SUCCESS || cuMemFree(allocation) != CUDA_SUCCESS) std::terminate();
      allocation = 0; throw;
    }
  }
  ~Buffer() {
    if (allocation && (cuStreamSynchronize(stream) != CUDA_SUCCESS || cuMemFree(allocation) != CUDA_SUCCESS))
      std::terminate();
  }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  void* pointer() const { return reinterpret_cast<void*>(allocation + guard_bytes); }
  std::span<const std::byte> body() const { return std::span(observed).subspan(guard_bytes, original.size()); }
  void restore() {
    cuda(cuMemsetD8Async(allocation, 0xa5, observed.size(), stream), "guard poison failed");
    cuda(cuStreamSynchronize(stream), "guard poison completion failed");
    cuda(cuMemcpyHtoD(allocation + guard_bytes, original.data(), original.size()), "operand upload failed");
  }
  void inspect(std::size_t iteration, bool compare_replay) {
    cuda(cuMemcpyDtoH(observed.data(), allocation, observed.size()), "operand readback failed");
    const auto guard = [](std::byte value) { return value == std::byte{0xa5}; };
    require(std::all_of(observed.begin(), observed.begin() + guard_bytes, guard) &&
            std::all_of(observed.end() - guard_bytes, observed.end(), guard), "native launch crossed an allocation guard");
    if (readonly) require(std::equal(body().begin(), body().end(), original.begin()), "read-only operand changed");
    if (compare_replay) {
      if (!iteration) std::copy(body().begin(), body().end(), first.begin());
      else require(std::equal(body().begin(), body().end(), first.begin()), "identical native replay differs");
    }
  }
};
struct Instance {
  const mirage::ResidentKernelPluginV1& plugin;
  CUstream stream;
  void* value;
  ~Instance() {
    if (value) {
      if (cuStreamSynchronize(stream) != CUDA_SUCCESS) std::terminate();
      plugin.destroy(value);
    }
  }
};
void run(const std::filesystem::path& input_dir, const std::filesystem::path& output_dir,
         std::uint64_t capacity, std::uint64_t position, std::size_t repetitions,
         std::uint64_t tokens, std::uint64_t buffer_capacity, bool use_device_position) {
  require(capacity >= 1 && capacity <= 8192 && position < capacity && repetitions >= 1 && repetitions <= 16 &&
          tokens >= 1 && tokens <= buffer_capacity && tokens <= capacity - position &&
          (!use_device_position || tokens == 1),
          "invalid capacity/position/repetitions");
  qwen_qk_test::Node node(static_cast<std::int64_t>(capacity), static_cast<std::int64_t>(buffer_capacity));
  const auto& plugin = backend::qk_rope_plugin();
  require(!use_device_position || plugin.supports_device_position, "Plugin has no device-position capability");
  const char* why{};
  require(plugin.validate(&node.value, &why), why ? why : "descriptor rejected");
  require(std::filesystem::create_directory(output_dir), "output directory must be new");
  std::array<std::vector<std::byte>, 3> computed;
  for (std::size_t i = 0; i < 3; ++i) computed[i].resize(node.outputs[i].bytes / buffer_capacity * tokens);
  {
    auto context = std::make_shared<Context>();
    Stream stream;
    Buffer input(read(input_dir / "input0.bin", node.inputs[0].bytes), stream.value, true);
    std::array<std::unique_ptr<Buffer>, 3> weights, outputs;
    for (std::size_t i = 0; i < 3; ++i) {
      weights[i] = std::make_unique<Buffer>(read(input_dir / ("weight" + std::to_string(i) + ".bin"),
                                               node.weights[i].bytes), stream.value, true);
      outputs[i] = std::make_unique<Buffer>(std::vector<std::byte>(node.outputs[i].bytes, std::byte{0xcc}), stream.value, false);
    }
    Buffer scratch(std::vector<std::byte>(node.value.workspace_bytes, std::byte{0xcc}), stream.value, false);
    // Independent, guarded, caller-owned storage. Never borrow shared scratch
    // for this cursor: the preparation kernel writes its positions there.
    std::unique_ptr<Buffer> cursor;
    if (use_device_position) {
      std::vector<std::byte> bytes(sizeof(position));
      std::memcpy(bytes.data(), &position, sizeof(position));
      cursor = std::make_unique<Buffer>(std::move(bytes), stream.value, true);
    }
    const mirage::ResidentNodeDescriptorV1* selected[]{&node.value};
    backend::QkRopeActivationInput activation{context->value, context};
    Instance instance{plugin, stream.value, plugin.create(&activation, selected, 1, &why)};
    require(instance.value, why ? why : "Plugin activation failed");
    qwen_qk_test::Request request(node);
    request.inputs[0] = input.pointer();
    for (std::size_t i = 0; i < 3; ++i) {
      request.weights[i] = weights[i]->pointer(); request.outputs[i] = outputs[i]->pointer();
    }
    request.value.workspace = scratch.pointer(); request.value.stream = stream.value;
    // Deliberately stale host scalar proves nonzero cases consume the cursor.
    request.value.position = use_device_position ? 0 : position;
    request.value.device_position = cursor ? cursor->pointer() : nullptr;
    request.value.tokens = tokens;
    for (std::size_t iteration = 0; iteration < repetitions; ++iteration) {
      for (auto& output : outputs) output->restore();
      scratch.restore();
      require(plugin.launch(instance.value, &request.value) == 0, "native Plugin launch failed");
      cuda(cuStreamSynchronize(stream.value), "native completion failed");
      input.inspect(iteration, false);
      if (cursor) cursor->inspect(iteration, false);
      for (auto& weight : weights) weight->inspect(iteration, false);
      for (auto& output : outputs) output->inspect(iteration, true);
      scratch.inspect(iteration, false);
      for (std::size_t row = 0; row < tokens; ++row) {
        std::uint64_t observed_position{};
        std::memcpy(&observed_position, scratch.body().data() + row * 8, sizeof(observed_position));
        require(observed_position == position + row, "batched position differs");
        require(std::equal(outputs[2]->body().begin() + row * 1024,
                           outputs[2]->body().begin() + (row + 1) * 1024,
                           input.original.begin() + row * 10240 + 9216), "V row bit-copy differs");
      }
      require(std::all_of(scratch.body().begin() + tokens * 8, scratch.body().end(),
              [](std::byte value) { return value == std::byte{0xcc}; }), "position scratch tail changed");
      for (std::size_t i = 0; i < 3; ++i)
        require(std::all_of(outputs[i]->body().begin() + computed[i].size(), outputs[i]->body().end(),
                [](std::byte value) { return value == std::byte{0xcc}; }), "inactive output rows changed");
    }
    for (std::size_t i = 0; i < 3; ++i)
      std::copy_n(outputs[i]->body().begin(), computed[i].size(), computed[i].begin());
  }
  for (std::size_t i = 0; i < 3; ++i) write(output_dir / ("output" + std::to_string(i) + ".bin"), computed[i]);
  std::cout << "{\"kind\":\"qwen3-qk-rope-native-entry\",\"kernel_id\":\"qwen3_moe.qk_norm_rope.v1\","
      << "\"position\":" << position << ",\"table_capacity\":" << capacity << ",\"repetitions\":" << repetitions
      << ",\"tokens\":" << tokens << ",\"buffer_capacity\":" << buffer_capacity
      << ",\"device_position\":" << (use_device_position ? "true" : "false")
      << ",\"host_position\":" << (use_device_position ? 0 : position)
      << ",\"workspace_bytes\":" << node.value.workspace_bytes << ",\"original_cubin_sha256\":\"" << aot::qwen3_qk_original_cubin_sha256
      << "\",\"original_source_sha256\":\"" << aot::qwen3_qk_original_source_sha256
      << "\",\"helper_cubin_sha256\":\"" << aot::qwen3_qk_prepare_cubin_sha256
      << "\",\"helper_source_sha256\":\"" << aot::qwen3_qk_prepare_source_sha256
      << "\",\"guards_checked\":true,\"readonly_bytes_checked\":true,\"position_scratch_checked\":true,"
         "\"same_input_replay_equal\":true,\"native_scope_destroyed\":true,\"graph_replay_checked\":false,"
         "\"numerical_reference_checked\":false,\"full_model\":false}\n";
  require(std::cout.good(), "receipt write failed");
}
std::uint64_t number(const char* text) {
  std::uint64_t result{};
  const std::string_view value(text);
  const auto parsed = std::from_chars(value.data(), value.data() + value.size(), result);
  require(parsed.ec == std::errc{} && parsed.ptr == value.data() + value.size(), "invalid unsigned integer");
  return result;
}
} // namespace
int main(int argc, char** argv) {
  try {
    const bool use_device_position = argc > 1 && std::string_view(argv[argc - 1]) == "--device-position";
    if (use_device_position) --argc;
    require(argc >= 5 && argc <= 7, "usage: native_probe INPUT_DIR NEW_OUTPUT_DIR TABLE_CAPACITY POSITION [REPETITIONS [TOKENS]] [--device-position]; TOKENS selects C1024 buffers; cursor requires T1");
    run(argv[1], argv[2], number(argv[3]), number(argv[4]), argc >= 6 ? static_cast<std::size_t>(number(argv[5])) : 2,
        argc == 7 ? number(argv[6]) : 1, argc == 7 ? 1024 : 1, use_device_position);
    return 0;
  } catch (const std::exception& error) { std::cerr << error.what() << '\n'; return 1; }
}
