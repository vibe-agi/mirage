// Isolated native execution evidence, not a model forward pass or numeric Oracle.
// Default behavior keeps the original M=1 family; --initial-m2 runs only the
// two-row initialize_residual_rmsnorm acceptance path.
#include "mirage/backends/glm_moe_dsa_resident/norm_plugin.hpp"
#include "sha256.hpp"

#include <cuda.h>
#include <nlohmann/json.hpp>

#include <array>
#include <bit>
#include <cerrno>
#include <cstddef>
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

namespace backend = mirage::backends::glm_moe_dsa_resident;
using Json = nlohmann::json;
using Path = std::filesystem::path;

namespace {

constexpr std::size_t kBytes = 6144 * 2;
using Payload = std::array<std::byte, kBytes>;
using M2Payload = std::array<std::byte, 2 * kBytes>;
constexpr std::array kInputs{
    "embedding_token42.bf16.bin", "embedding_token43.bf16.bin",
    "input_gamma.bf16.bin", "post_gamma.bf16.bin", "final_gamma.bf16.bin"};
constexpr std::array kOperations{"first_init", "input_residual", "post_attention", "final_norm"};
constexpr std::array kKernels{
    "glm_moe_dsa.initialize_residual_rmsnorm.v1",
    "glm_moe_dsa.input_residual_rmsnorm.v1",
    "glm_moe_dsa.post_attention_residual_rmsnorm.v1",
    "glm_moe_dsa.final_rmsnorm.v1"};

void require(const bool value, const char* reason) {
  if (!value) throw std::runtime_error(reason);
}

void check(const CUresult status, const char* operation) {
  if (status == CUDA_SUCCESS) return;
  const char* name = nullptr;
  cuGetErrorName(status, &name);
  throw std::runtime_error(std::string(operation) + ": " + (name == nullptr ? "CUDA error" : name));
}

template <std::size_t Bytes>
std::array<std::byte, Bytes> read_input(const Path& path) {
  const int fd = ::open(path.c_str(), O_RDONLY | O_NOFOLLOW);
  require(fd >= 0, "cannot open input-only BF16 artifact");
  std::array<std::byte, Bytes> result{};
  try {
    struct stat info {};
    require(::fstat(fd, &info) == 0 && S_ISREG(info.st_mode) &&
                info.st_size == static_cast<off_t>(result.size()),
            "input artifact must be a regular BF16 file with the exact expected extent");
    std::size_t offset = 0;
    while (offset < result.size()) {
      const auto count = ::read(fd, result.data() + offset, result.size() - offset);
      if (count < 0 && errno == EINTR) continue;
      require(count > 0, "cannot finish reading input artifact");
      offset += static_cast<std::size_t>(count);
    }
    std::byte extra{};
    require(::read(fd, &extra, 1) == 0, "input artifact changed size during read");
  } catch (...) {
    ::close(fd);
    throw;
  }
  require(::close(fd) == 0, "cannot close input artifact");
  return result;
}

void write_new(const Path& path, const std::span<const std::byte> payload) {
  const int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW, 0600);
  require(fd >= 0, "cannot create fresh norm evidence artifact");
  try {
    std::size_t offset = 0;
    while (offset < payload.size()) {
      const auto count = ::write(fd, payload.data() + offset, payload.size() - offset);
      if (count < 0 && errno == EINTR) continue;
      require(count > 0, "cannot finish norm evidence artifact");
      offset += static_cast<std::size_t>(count);
    }
    require(::fsync(fd) == 0, "cannot sync norm evidence artifact");
  } catch (...) {
    ::close(fd);
    throw;
  }
  require(::close(fd) == 0, "cannot close norm evidence artifact");
}

template <std::size_t Bytes>
void save(const Path& root, const std::string& name,
          const std::array<std::byte, Bytes>& payload, Json& report) {
  write_new(root / name, payload);
  report["artifacts"][name] = {{"bytes", payload.size()},
                                {"sha256", mirage::detail::sha256_hex(payload)}};
}

void sync_directory(const Path& directory) {
  const int fd = ::open(directory.c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW);
  require(fd >= 0, "cannot open norm evidence directory");
  const int synced = ::fsync(fd);
  const int closed = ::close(fd);
  require(synced == 0 && closed == 0, "cannot sync/close norm evidence directory");
}

// A success marker is published only after all execution and owner retirement.
// Retract it if either child/parent durability step fails; keep completed raw.
void publish_receipt(const Path& output, const Json& report) {
  const auto text = report.dump(2, ' ', false, Json::error_handler_t::replace) + "\n";
  const auto parent = std::filesystem::canonical(output).parent_path();
  write_new(output / "receipt.json.partial", std::as_bytes(std::span(text)));
  bool published = false;
  try {
    std::filesystem::rename(output / "receipt.json.partial", output / "receipt.json");
    published = true;
    sync_directory(output);
    sync_directory(parent);
  } catch (...) {
    if (published) {
      require(::unlink((output / "receipt.json").c_str()) == 0,
              "cannot retract norm receipt; output is untrusted");
      sync_directory(output);
    }
    throw;
  }
}

mirage::RuntimeTensorDescriptorV1 tensor(const char* id, const std::int64_t rows = 1) {
  return {id, static_cast<std::size_t>(rows) * kBytes, mirage::ScalarType::bf16, 2,
          {rows, 6144, 0, 0}, {6144, 1, 0, 0}};
}

struct Node final {
  std::array<mirage::RuntimeTensorDescriptorV1, 2> inputs{tensor("hidden"), tensor("residual")};
  mirage::RuntimeTensorDescriptorV1 output = tensor("normalized");
  mirage::RuntimeTensorDescriptorV1 residual = tensor("residual");
  mirage::ResidentOperandDescriptorV1 gamma{
      "gamma", 0, kBytes, mirage::ScalarType::bf16, 1, {6144, 0, 0, 0}, {1, 0, 0, 0}};
  mirage::ResidentNodeDescriptorV1 descriptor;
  explicit Node(const std::size_t operation, const std::int64_t rows = 1)
      : inputs{tensor("hidden", rows), tensor("residual", rows)},
        output(tensor("normalized", rows)), residual(tensor("residual", rows)),
        descriptor{kOperations[operation], kKernels[operation], "sm_121", 0, 256,
                   inputs.data(), operation == 3 ? 2U : 1U, &output, 1,
                   operation == 3 ? nullptr : &residual, operation == 3 ? 0U : 1U,
                   &gamma, 1} {}
};

struct Cleanup final {
  CUresult drain = CUDA_SUCCESS;
  CUresult release = CUDA_SUCCESS;
  bool retained_until_exit = false;
};

struct PrimaryContext final {
  CUdevice device{};
  CUcontext context{};
  explicit PrimaryContext(const CUdevice selected) : device(selected) {
    check(cuDevicePrimaryCtxRetain(&context, device), "retain primary context");
  }
  CUresult release() noexcept {
    if (context == nullptr) return CUDA_SUCCESS;
    const auto status = cuDevicePrimaryCtxRelease(device);
    if (status == CUDA_SUCCESS) context = nullptr;
    return status;
  }
  ~PrimaryContext() { (void)release(); }
};

// The fixture runner owns one context, stream and four buffers, never a platform.
struct Device final {
  std::shared_ptr<PrimaryContext> owner;
  CUstream stream{};
  std::array<CUdeviceptr, 4> buffers{};  // hidden, residual, gamma, output
  std::array<std::size_t, 4> buffer_bytes{};
  void* instance{};
  Cleanup& status;
  bool pushed = false;

  explicit Device(Cleanup& cleanup, const std::size_t rows = 1)
      : buffer_bytes{rows * kBytes, rows * kBytes, kBytes, rows * kBytes},
        status(cleanup) {
    check(cuInit(0), "cuInit");
    CUdevice device{};
    check(cuDeviceGet(&device, 0), "cuDeviceGet");
    owner = std::make_shared<PrimaryContext>(device);
    try {
      check(cuCtxPushCurrent(owner->context), "push owned primary context");
      pushed = true;
      check(cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING), "create norm stream");
      for (std::size_t index = 0; index < buffers.size(); ++index) {
        check(cuMemAlloc(&buffers[index], buffer_bytes[index]), "preallocate norm buffer");
      }
    } catch (...) { cleanup_native(); throw; }
  }
  ~Device() { cleanup_native(); }
  Device(const Device&) = delete;
  Device& operator=(const Device&) = delete;

  void cleanup_native() noexcept {
    const auto released = [&](const CUresult value) {
      if (status.release == CUDA_SUCCESS) status.release = value;
    };
    if (pushed) {
      CUcontext current{};
      const auto queried = cuCtxGetCurrent(&current);
      if (queried != CUDA_SUCCESS || current != owner->context) {
        released(queried == CUDA_SUCCESS ? CUDA_ERROR_INVALID_CONTEXT : queried);
        status.retained_until_exit = true;
        owner->context = nullptr;
        return;
      }
    }
    if (stream != nullptr) {
      status.drain = cuStreamSynchronize(stream);
      if (status.drain != CUDA_SUCCESS) {
        // Failure evidence must not free storage whose completion is unknown.
        status.retained_until_exit = true;
        owner->context = nullptr;
        return;
      }
    }
    if (instance != nullptr) backend::norm_plugin().destroy(instance);
    for (const auto buffer : buffers) if (buffer != 0) released(cuMemFree(buffer));
    if (stream != nullptr) released(cuStreamDestroy(stream));
    if (pushed) {
      CUcontext popped{};
      released(cuCtxPopCurrent(&popped));
      if (popped != owner->context) released(CUDA_ERROR_INVALID_CONTEXT);
    }
    if (owner != nullptr) released(owner->release());
  }

  void* address(const std::size_t index) const {
    return reinterpret_cast<void*>(buffers[index]);
  }
  template <std::size_t Bytes>
  void upload(const std::size_t index, const std::array<std::byte, Bytes>& payload) const {
    require(payload.size() == buffer_bytes[index], "norm upload extent differs from allocation");
    check(cuMemcpyHtoD(buffers[index], payload.data(), payload.size()), "upload norm input/gamma");
    check(cuCtxSynchronize(), "complete norm upload before nonblocking launches");
  }
  template <std::size_t Bytes>
  void download(const std::size_t index, std::array<std::byte, Bytes>& payload) const {
    require(payload.size() == buffer_bytes[index], "norm download extent differs from allocation");
    check(cuMemcpyDtoH(payload.data(), buffers[index], payload.size()), "download actual norm artifact");
  }
};

void execute(const std::array<Payload, 5>& input, const Path& output,
             Cleanup& cleanup, Json& report) {
  std::array nodes{Node(0), Node(1), Node(2), Node(3)};
  std::array<const mirage::ResidentNodeDescriptorV1*, 4> selected{};
  const auto& plugin = backend::norm_plugin();
  for (std::size_t index = 0; index < nodes.size(); ++index) {
    selected[index] = &nodes[index].descriptor;
    const char* reason = nullptr;
    if (!plugin.validate(selected[index], &reason)) {
      throw std::runtime_error(reason == nullptr ? "norm validation failed" : reason);
    }
  }
  {
    Device device(cleanup);
    const char* reason = nullptr;
    {
      const backend::NormActivationInput activation{device.owner->context, device.owner};
      device.instance = plugin.create(&activation, selected.data(), selected.size(), &reason);
    }
    require(device.instance != nullptr, reason == nullptr ? "norm activation failed" : reason);
    report["activation_count"] = 1;
    report["preallocated_device_buffers"] = 4;
    report["preallocated_device_bytes"] = 4 * kBytes;
    Payload normalized{}, residual{}, hidden_after{};
    for (std::size_t operation = 0; operation < nodes.size(); ++operation) {
      for (std::size_t token = 0; token < 2; ++token) {
        const auto name = std::string(kOperations[operation]) + "_token" + std::to_string(42 + token);
        report["active_case"] = name;
        device.upload(0, input[token]);
        device.upload(2, input[operation < 2 ? 2 : operation + 1]);
        // First-init token43 sees token42's previous residual, not a fresh upload.
        const bool upload_residual = operation != 0 || token == 0;
        if (upload_residual) device.upload(1, input[1 - token]);
        const void* inputs[]{device.address(0), device.address(1)};
        void* outputs[]{device.address(3)};
        void* state[]{device.address(1)};
        const void* operands[]{device.address(2)};
        const mirage::ResidentLaunchV1 request{
            selected[operation], inputs, outputs, operation == 3 ? nullptr : state,
            operands, nullptr, 1, 1, token, device.stream};
        require(plugin.launch(device.instance, &request) == 0, "native norm launch failed");
        check(cuStreamSynchronize(device.stream), "complete native norm case");
        device.download(3, normalized);
        device.download(1, residual);
        save(output, name + ".output.bf16.bin", normalized, report);
        save(output, name + ".residual.bf16.bin", residual, report);
        Json row{{"name", name}, {"residual_uploaded", upload_residual}};
        if (operation == 0) {
          row["residual_overwritten_exactly"] = residual == input[token];
          report["cases"].push_back(row);
          require(residual == input[token], "first-init did not overwrite residual with current input");
        } else if (operation == 3) {
          device.download(0, hidden_after);
          save(output, name + ".input_after.bf16.bin", hidden_after, report);
          row["input_unchanged"] = hidden_after == input[token];
          row["residual_input_unchanged"] = residual == input[1 - token];
          report["cases"].push_back(row);
          require(hidden_after == input[token] && residual == input[1 - token],
                  "final norm modified a readonly input");
        } else {
          report["cases"].push_back(row);
        }
        report["completed_cases"] = operation * 2 + token + 1;
      }
    }
  }
  check(cleanup.drain, "drain norm activation before destruction");
  check(cleanup.release, "release norm native owners");
  require(!cleanup.retained_until_exit, "norm native resources retained after failure");
  report["native_owners_released"] = true;
}

void execute_initial_m2(const M2Payload& input, const Payload& gamma,
                        const Path& output, Cleanup& cleanup, Json& report) {
  Node node(0, 2);
  const auto& plugin = backend::norm_plugin();
  const char* reason = nullptr;
  if (!plugin.validate(&node.descriptor, &reason)) {
    throw std::runtime_error(reason == nullptr ? "M2 initial norm validation failed" : reason);
  }
  {
    Device device(cleanup, 2);
    const mirage::ResidentNodeDescriptorV1* selected[]{&node.descriptor};
    {
      const backend::NormActivationInput activation{device.owner->context, device.owner};
      device.instance = plugin.create(&activation, selected, 1, &reason);
    }
    require(device.instance != nullptr,
            reason == nullptr ? "M2 initial norm activation failed" : reason);
    report["activation_count"] = 1;
    report["preallocated_device_buffers"] = 4;
    report["preallocated_device_bytes"] = 7 * kBytes;
    M2Payload normalized{}, residual{}, input_after{}, poison{};
    poison.fill(std::byte{0xa5});
    device.upload(0, input);
    device.upload(1, poison);
    device.upload(2, gamma);
    device.upload(3, poison);
    const void* inputs[]{device.address(0)};
    void* outputs[]{device.address(3)};
    void* state[]{device.address(1)};
    const void* operands[]{device.address(2)};
    const mirage::ResidentLaunchV1 request{
        &node.descriptor, inputs, outputs, state, operands, nullptr, 2, 1, 0, device.stream};
    require(plugin.launch(device.instance, &request) == 0, "native M2 initial norm launch failed");
    check(cuStreamSynchronize(device.stream), "complete native M2 initial norm case");
    device.download(3, normalized);
    device.download(1, residual);
    device.download(0, input_after);
    require(input_after == input, "M2 initial norm modified its readonly input");
    require(residual == input, "M2 initial norm did not overwrite the complete residual");
    save(output, "initial_m2.input_after.bf16.bin", input_after, report);
    save(output, "initial_m2.output.bf16.bin", normalized, report);
    save(output, "initial_m2.residual.bf16.bin", residual, report);
    report["cases"].push_back({{"name", "initial_m2"},
                                {"tokens", 2},
                                {"input_unchanged", true},
                                {"residual_overwritten_exactly", true},
                                {"input_bytes", input.size()},
                                {"output_bytes", normalized.size()},
                                {"residual_bytes", residual.size()}});
    report["completed_cases"] = 1;
  }
  check(cleanup.drain, "drain M2 norm activation before destruction");
  check(cleanup.release, "release M2 norm native owners");
  require(!cleanup.retained_until_exit, "M2 norm native resources retained after failure");
  report["native_owners_released"] = true;
}

}  // namespace

int main(const int argc, char** argv) {
  const bool initial_m2 = argc == 4 && std::string_view(argv[1]) == "--initial-m2";
  if (!initial_m2 && argc != 3) {
    std::cerr << "usage: " << argv[0] << " [--initial-m2] INPUT_DIR NEW_OUTPUT_DIR\n";
    return 2;
  }
  const int input_argument = initial_m2 ? 2 : 1;
  const int output_argument = initial_m2 ? 3 : 2;
  Json report{{"schema_version", 1}, {"kind", "glm-moe-dsa-isolated-native-norm-result"},
              {"execution_passed", false}, {"numerical_parity_proven", false},
              {"scope", initial_m2
                  ? "BF16 M=2 H=6144 isolated initial norm; external pinned Oracle comparison required"
                  : "BF16 M=1 H=6144 isolated norm; external pinned Oracle comparison required"},
              {"tokens", initial_m2 ? 2 : 1},
              {"completed_cases", 0}, {"oracle_output_reads", 0}, {"oracle_output_uploads", 0},
              {"launch_allocation_tracing", false}, {"filesystem_syscall_tracing", false},
              {"cases", Json::array()}};
  const Path input_root = argv[input_argument];
  const Path output = argv[output_argument];
  Cleanup cleanup;
  bool output_owned = false;
  try {
    require(std::endian::native == std::endian::little, "norm artifacts require little-endian host");
    require(std::filesystem::create_directory(output), "norm output directory must be fresh");
    output_owned = true;
    std::filesystem::permissions(output, std::filesystem::perms::owner_all);
    if (initial_m2) {
      const auto input = read_input<2 * kBytes>(input_root / "embedding.bin");
      const auto gamma = read_input<kBytes>(input_root / "gamma.bin");
      report["inputs"]["embedding.bin"] = {{"bytes", input.size()},
          {"sha256", mirage::detail::sha256_hex(input)}};
      report["inputs"]["gamma.bin"] = {{"bytes", gamma.size()},
          {"sha256", mirage::detail::sha256_hex(gamma)}};
      execute_initial_m2(input, gamma, output, cleanup, report);
    } else {
      std::array<Payload, 5> input{};
      for (std::size_t index = 0; index < input.size(); ++index) {
        input[index] = read_input<kBytes>(input_root / kInputs[index]);
        report["inputs"][kInputs[index]] = {{"bytes", input[index].size()},
            {"sha256", mirage::detail::sha256_hex(input[index])}};
      }
      execute(input, output, cleanup, report);
    }
    report["execution_passed"] = true;
    report["drain_status"] = cleanup.drain;
    report["release_status"] = cleanup.release;
    publish_receipt(output, report);
  } catch (const std::exception& error) {
    report["execution_passed"] = false;
    report["error"] = error.what();
    report["drain_status"] = cleanup.drain;
    report["release_status"] = cleanup.release;
    report["retained_until_process_exit"] = cleanup.retained_until_exit;
    if (output_owned) {
      try {
        const auto text = report.dump(2, ' ', false, Json::error_handler_t::replace) + "\n";
        write_new(output / "failure.json", std::as_bytes(std::span(text)));
      } catch (const std::exception& secondary) {
        report["failure_report_error"] = secondary.what();
      }
    }
  }
  std::cout << report.dump(2, ' ', false, Json::error_handler_t::replace) << '\n';
  return report.at("execution_passed").get<bool>() ? 0 : 1;
}
