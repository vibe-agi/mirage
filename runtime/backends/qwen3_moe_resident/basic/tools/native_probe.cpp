// Native operator fixture entry only. It reads already-captured operand bytes,
// executes the real Plugin, checks guards/read-only preservation/repetition,
// and writes computed bytes. It never constructs a numerical reference.
#include "mirage/backends/qwen3_moe_resident/basic_plugin.hpp"
#include "basic_cubin.hpp"
#include "fixture.hpp"
#include <cuda.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fcntl.h>
#include <iostream>
#include <memory>
#include <span>
#include <stdexcept>
#include <string_view>
#include <sys/stat.h>
#include <unistd.h>
#include <utility>
#include <vector>

namespace {
namespace b = mirage::backends::qwen3_moe_resident;
namespace f = qwen_basic_test;
constexpr std::size_t guard_bytes = 256;
void require(bool ok, const char* why) { if (!ok) throw std::runtime_error(why); }
void cuda(CUresult status, const char* why) { require(status == CUDA_SUCCESS, why); }
struct Fd {
  int value{-1};
  explicit Fd(int fd) : value(fd) {}
  ~Fd() { if (value >= 0) ::close(value); }
  Fd(const Fd&) = delete;
  Fd& operator=(const Fd&) = delete;
};
bool unchanged(const struct stat& a, const struct stat& z) {
#if defined(__APPLE__)
  const auto am = a.st_mtimespec, zm = z.st_mtimespec;
  const auto ac = a.st_ctimespec, zc = z.st_ctimespec;
#else
  const auto am = a.st_mtim, zm = z.st_mtim;
  const auto ac = a.st_ctim, zc = z.st_ctim;
#endif
  return a.st_dev == z.st_dev && a.st_ino == z.st_ino && a.st_size == z.st_size &&
      am.tv_sec == zm.tv_sec && am.tv_nsec == zm.tv_nsec && ac.tv_sec == zc.tv_sec && ac.tv_nsec == zc.tv_nsec;
}
std::vector<std::byte> read(const std::filesystem::path& path, std::size_t bytes) {
  Fd file(::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK));
  require(file.value >= 0, "cannot open raw fixture operand");
  struct stat before{}, after{};
  require(::fstat(file.value, &before) == 0 && S_ISREG(before.st_mode) &&
              before.st_size == static_cast<off_t>(bytes), "raw fixture file size/type differs");
  std::vector<std::byte> result(bytes);
  std::size_t offset{};
  while (offset < bytes) {
    const auto got = ::pread(file.value, result.data() + offset, bytes - offset, static_cast<off_t>(offset));
    if (got < 0 && errno == EINTR) continue;
    require(got > 0, "short raw fixture read"); offset += static_cast<std::size_t>(got);
  }
  require(::fstat(file.value, &after) == 0 && unchanged(before, after), "raw fixture changed while reading");
  return result;
}
void write(const std::filesystem::path& path, std::span<const std::byte> bytes) {
  Fd file(::open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC | O_NOFOLLOW, 0600));
  require(file.value >= 0, "computed output already exists or cannot be created");
  std::size_t offset{};
  while (offset < bytes.size()) {
    const auto count = ::write(file.value, bytes.data() + offset, bytes.size() - offset);
    if (count < 0 && errno == EINTR) continue;
    require(count > 0, "short computed-output write"); offset += static_cast<std::size_t>(count);
  }
  require(::fsync(file.value) == 0, "computed output fsync failed");
  require(::close(std::exchange(file.value, -1)) == 0, "computed output close failed");
}
struct Context {
  CUdevice device{};
  CUcontext value{};
  Context() {
    cuda(cuInit(0), "cuInit failed"); cuda(cuDeviceGet(&device, 0), "device query failed");
    cuda(cuDevicePrimaryCtxRetain(&value, device), "primary context retain failed");
    if (cuCtxPushCurrent(value) != CUDA_SUCCESS) {
      if (cuDevicePrimaryCtxRelease(device) != CUDA_SUCCESS) std::terminate();
      throw std::runtime_error("primary context push failed");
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
  Stream() { cuda(cuStreamCreate(&value, CU_STREAM_NON_BLOCKING), "caller stream create failed"); }
  ~Stream() {
    if (cuStreamSynchronize(value) != CUDA_SUCCESS || cuStreamDestroy(value) != CUDA_SUCCESS) std::terminate();
  }
};
struct Buffer {
  CUdeviceptr allocation{};
  CUstream stream;
  std::vector<std::byte> original, observed, first;
  bool readonly;
  Buffer(std::vector<std::byte> bytes, CUstream s, bool immutable)
      : stream(s), original(std::move(bytes)), observed(original.size() + 2 * guard_bytes),
        first(original.size()), readonly(immutable) {
    cuda(cuMemAlloc(&allocation, observed.size()), "fixture device allocation failed");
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
  void restore() {
    cuda(cuMemsetD8Async(allocation, 0xa5, observed.size(), stream), "fixture poison failed");
    cuda(cuStreamSynchronize(stream), "fixture poison completion failed");
    cuda(cuMemcpyHtoD(allocation + guard_bytes, original.data(), original.size()), "fixture upload failed");
  }
  std::span<const std::byte> body() const { return std::span(observed).subspan(guard_bytes, original.size()); }
  void inspect(std::size_t iteration, bool compare_replay,
               std::size_t writable_bytes = static_cast<std::size_t>(-1)) {
    cuda(cuMemcpyDtoH(observed.data(), allocation, observed.size()), "fixture readback failed");
    const auto is_guard = [](std::byte value) { return value == std::byte{0xa5}; };
    require(std::all_of(observed.begin(), observed.begin() + guard_bytes, is_guard) &&
                std::all_of(observed.end() - guard_bytes, observed.end(), is_guard), "native output crossed a guard");
    if (readonly) require(std::equal(body().begin(), body().end(), original.begin()), "native operation mutated a read-only operand");
    if (writable_bytes < original.size())
      require(std::equal(body().begin() + writable_bytes, body().end(), original.begin() + writable_bytes),
              "native operation wrote an inactive capacity row");
    if (compare_replay) {
      if (!iteration) std::copy(body().begin(), body().end(), first.begin());
      else require(std::equal(body().begin(), body().end(), first.begin()), "same-input native replay changed output");
    }
  }
};
struct Instance {
  const mirage::ResidentKernelPluginV1& plugin;
  CUstream stream;
  void* value{};
  ~Instance() {
    if (value) {
      // Includes a launch exception after partial enqueue: unload never races
      // native work. Device traps are terminal, not recoverable fixture cases.
      if (cuStreamSynchronize(stream) != CUDA_SUCCESS) std::terminate();
      plugin.destroy(value);
    }
  }
};
void run(f::Kind kind, const std::filesystem::path& input_dir,
         const std::filesystem::path& output_dir, std::size_t repetitions,
         std::size_t capacity, std::size_t tokens) {
  f::Node node(kind, static_cast<std::int64_t>(capacity));
  // ModelRuntime creates one Basic instance for all its selected nodes. The
  // standalone readout probe selects a (never launched) row descriptor too,
  // so head/greedy see that same forward-T contract without batch readout data.
  f::Node rows(f::Kind::initialize, static_cast<std::int64_t>(capacity));
  const bool singleton_readout = kind == f::Kind::lm_head || kind == f::Kind::greedy;
  const auto& plugin = b::basic_plugin();
  const char* reason{};
  require(plugin.validate(&node.value, &reason), reason ? reason : "probe descriptor rejected");
  require(std::filesystem::create_directory(output_dir), "output directory must be new");
  std::array<std::vector<std::byte>, 2> computed;
  for (std::size_t i = 0; i < node.value.output_count; ++i) computed[i].resize(node.outputs[i].bytes);
  std::vector<std::byte> computed_state(node.value.mutable_state_count ? node.state.bytes : 0);
  {
    auto context = std::make_shared<Context>();
    Stream stream;
    std::array<std::unique_ptr<Buffer>, 2> inputs, outputs;
    std::unique_ptr<Buffer> state, weight, workspace;
    for (std::size_t i = 0; i < node.value.input_count; ++i)
      inputs[i] = std::make_unique<Buffer>(read(input_dir / ("input" + std::to_string(i) + ".bin"),
          node.inputs[i].bytes), stream.value, true);
    for (std::size_t i = 0; i < node.value.output_count; ++i)
      outputs[i] = std::make_unique<Buffer>(std::vector<std::byte>(node.outputs[i].bytes, std::byte{0xcc}), stream.value, false);
    if (node.value.mutable_state_count)
      state = std::make_unique<Buffer>(read(input_dir / "state0.bin", node.state.bytes), stream.value, false);
    if (node.value.resident_operand_count)
      weight = std::make_unique<Buffer>(read(input_dir / "weight0.bin", node.weight.bytes), stream.value, true);
    if (node.value.workspace_bytes)
      workspace = std::make_unique<Buffer>(std::vector<std::byte>(node.value.workspace_bytes), stream.value, false);
    const mirage::ResidentNodeDescriptorV1* nodes[]{&node.value, &rows.value};
    b::BasicActivationInput activation{context->value, context};
    Instance instance{plugin, stream.value, plugin.create(&activation, nodes,
        singleton_readout && capacity > 1 ? 2 : 1, &reason)};
    require(instance.value, reason ? reason : "probe Plugin activation failed");
    f::Request request(node);
    for (std::size_t i = 0; i < node.value.input_count; ++i) request.inputs[i] = inputs[i]->pointer();
    for (std::size_t i = 0; i < node.value.output_count; ++i) request.outputs[i] = outputs[i]->pointer();
    if (state) request.state[0] = state->pointer();
    if (weight) request.weights[0] = weight->pointer();
    request.value.workspace = workspace ? workspace->pointer() : nullptr;
    request.value.stream = stream.value;
    request.value.tokens = tokens;
    for (std::size_t iteration = 0; iteration < repetitions; ++iteration) {
      if (state) state->restore(); // Repeat identical single-operation operands, not a model sequence.
      for (std::size_t i = 0; i < node.value.output_count; ++i) outputs[i]->restore();
      request.value.position = iteration;
      require(plugin.launch(instance.value, &request.value) == 0, "native Plugin launch rejected or failed");
      cuda(cuStreamSynchronize(stream.value), "native CUDA completion failed");
      for (std::size_t i = 0; i < node.value.input_count; ++i) inputs[i]->inspect(iteration, false);
      if (weight) weight->inspect(iteration, false);
      for (std::size_t i = 0; i < node.value.output_count; ++i) {
        const auto writable = node.outputs[i].shape[0] == 1 ? node.outputs[i].bytes :
            node.outputs[i].bytes / capacity * tokens;
        outputs[i]->inspect(iteration, true, writable);
      }
      if (state) state->inspect(iteration, true, node.state.bytes / capacity * tokens);
      if (workspace) workspace->inspect(iteration, false);
    }
    for (std::size_t i = 0; i < node.value.output_count; ++i)
      std::copy(outputs[i]->body().begin(), outputs[i]->body().end(), computed[i].begin());
    if (state) std::copy(state->body().begin(), state->body().end(), computed_state.begin());
  }
  // Emit computed tensors only after actual Plugin/buffer/stream/context
  // retirement. Presence of an output directory alone never means success.
  for (std::size_t i = 0; i < node.value.output_count; ++i)
    write(output_dir / ("output" + std::to_string(i) + ".bin"), computed[i]);
  if (!computed_state.empty()) write(output_dir / "state0.bin", computed_state);
  std::cout << "{\"schema_version\":1,\"kind\":\"qwen3-basic-native-operator-fixture\",\"kernel_id\":\""
      << node.value.kernel_id << "\",\"repetitions\":" << repetitions
      << ",\"capacity\":" << capacity << ",\"tokens\":" << tokens
      << ",\"source_sha256\":\"" << b::embedded::basic_source_sha256
      << "\",\"cubin_sha256\":\"" << b::embedded::basic_cubin_sha256
      << "\",\"guards_checked\":true,\"readonly_bytes_checked\":true,\"inactive_rows_checked\":true,\"same_input_replay_equal\":true,"
         "\"native_scope_destroyed\":true,\"numerical_reference_checked\":false,\"full_model\":false}\n";
  require(std::cout.good(), "probe receipt output failed");
}
} // namespace

int main(int argc, char** argv) {
  try {
    require(argc == 4 || argc == 5 || argc == 7,
            "usage: native_probe FULL_KERNEL_ID RAW_FIXTURE_DIRECTORY NEW_OUTPUT_DIRECTORY [REPETITIONS [CAPACITY TOKENS]]");
    const auto found = std::find_if(f::ids.begin(), f::ids.end(), [&](const char* id) { return std::strcmp(id, argv[1]) == 0; });
    require(found != f::ids.end(), "unknown Qwen basic kernel ID");
    std::size_t repetitions = 2, capacity = 1, tokens = 1;
    if (argc >= 5) {
      const std::string_view text(argv[4]);
      const auto parsed = std::from_chars(text.data(), text.data() + text.size(), repetitions);
      require(parsed.ec == std::errc{} && parsed.ptr == text.data() + text.size() && repetitions && repetitions <= 1000,
              "repetitions must be in [1,1000]");
    }
    if (argc == 7) {
      const auto parse = [](const char* text, std::size_t& value) {
        const auto length = std::strlen(text);
        const auto parsed = std::from_chars(text, text + length, value);
        return parsed.ec == std::errc{} && parsed.ptr == text + length;
      };
      require(parse(argv[5], capacity) && (capacity == 1 || capacity == b::basic_batch_capacity),
              "capacity must be 1 or 1024");
      require(parse(argv[6], tokens) && tokens && tokens <= capacity, "tokens must be in [1,capacity]");
    }
    run(static_cast<f::Kind>(found - f::ids.begin()), argv[2], argv[3], repetitions, capacity, tokens);
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "Qwen basic native probe: " << error.what() << '\n'; return 1;
  }
}
