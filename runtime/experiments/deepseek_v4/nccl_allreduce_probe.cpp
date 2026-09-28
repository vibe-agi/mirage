// Two-rank native gate for the device collective needed by V4 tensor parallelism.
#include <cuda_runtime_api.h>
#include <nccl.h>

#include <charconv>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {
void check(cudaError_t status, const char* operation) {
  if (status != cudaSuccess)
    throw std::runtime_error(std::string(operation) + ": " +
                             cudaGetErrorString(status));
}
void check(ncclResult_t status, const char* operation) {
  if (status != ncclSuccess)
    throw std::runtime_error(std::string(operation) + ": " +
                             ncclGetErrorString(status));
}
std::size_t number(const char* text, std::size_t maximum, const char* name) {
  std::size_t value{};
  const auto* end = text + std::char_traits<char>::length(text);
  const auto parsed = std::from_chars(text, end, value);
  if (parsed.ec != std::errc{} || parsed.ptr != end || value == 0 ||
      value > maximum)
    throw std::runtime_error(std::string("invalid ") + name);
  return value;
}
char hex(unsigned value) { return static_cast<char>(value < 10 ? '0' + value : 'a' + value - 10); }
unsigned unhex(char value) {
  if (value >= '0' && value <= '9') return value - '0';
  if (value >= 'a' && value <= 'f') return value - 'a' + 10;
  if (value >= 'A' && value <= 'F') return value - 'A' + 10;
  throw std::runtime_error("invalid NCCL ID hex");
}
std::string encode(const ncclUniqueId& id) {
  std::string result(sizeof(id.internal) * 2, '0');
  for (std::size_t i = 0; i < sizeof(id.internal); ++i) {
    const auto value = static_cast<unsigned char>(id.internal[i]);
    result[2 * i] = hex(value >> 4);
    result[2 * i + 1] = hex(value & 15);
  }
  return result;
}
ncclUniqueId decode(std::string_view text) {
  ncclUniqueId result{};
  if (text.size() != sizeof(result.internal) * 2)
    throw std::runtime_error("NCCL ID extent differs");
  for (std::size_t i = 0; i < sizeof(result.internal); ++i)
    result.internal[i] = static_cast<char>((unhex(text[2 * i]) << 4) |
                                           unhex(text[2 * i + 1]));
  return result;
}

class Device final {
 public:
  Device() {
    check(cudaSetDevice(0), "select CUDA device");
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
          "create CUDA stream");
    check(cudaEventCreate(&begin), "create begin event");
    check(cudaEventCreate(&end), "create end event");
  }
  ~Device() {
    if (end) static_cast<void>(cudaEventDestroy(end));
    if (begin) static_cast<void>(cudaEventDestroy(begin));
    if (stream) static_cast<void>(cudaStreamDestroy(stream));
  }
  cudaStream_t stream{};
  cudaEvent_t begin{}, end{};
};

class Buffer final {
 public:
  explicit Buffer(std::size_t bytes) { check(cudaMalloc(&value, bytes), "allocate CUDA buffer"); }
  ~Buffer() { if (value) static_cast<void>(cudaFree(value)); }
  void* value{};
};

class Communicator final {
 public:
  Communicator(int rank, const ncclUniqueId& id) {
    check(ncclCommInitRank(&value, 2, id, rank), "initialize NCCL rank");
  }
  ~Communicator() { if (value) static_cast<void>(ncclCommDestroy(value)); }
  ncclComm_t value{};
};

void run(int rank, const ncclUniqueId& id, std::size_t bytes,
         std::size_t warmups, std::size_t rounds) {
  if (bytes % sizeof(float)) throw std::runtime_error("bytes must contain whole FP32 values");
  const auto count = bytes / sizeof(float);
  Device device;
  Buffer input(bytes), output(bytes);
  std::vector<float> host(count, static_cast<float>(rank + 1));
  check(cudaMemcpyAsync(input.value, host.data(), bytes, cudaMemcpyHostToDevice,
                        device.stream), "upload collective input");
  Communicator communicator(rank, id);
  for (std::size_t i = 0; i < warmups; ++i)
    check(ncclAllReduce(input.value, output.value, count, ncclFloat, ncclSum,
                        communicator.value, device.stream), "warm NCCL all-reduce");
  check(cudaStreamSynchronize(device.stream), "finish warmups");
  check(cudaEventRecord(device.begin, device.stream), "record measurement start");
  const auto wall_begin = std::chrono::steady_clock::now();
  for (std::size_t i = 0; i < rounds; ++i)
    check(ncclAllReduce(input.value, output.value, count, ncclFloat, ncclSum,
                        communicator.value, device.stream), "measure NCCL all-reduce");
  check(cudaEventRecord(device.end, device.stream), "record measurement end");
  check(cudaEventSynchronize(device.end), "finish measured collectives");
  const auto wall_end = std::chrono::steady_clock::now();
  float milliseconds{};
  check(cudaEventElapsedTime(&milliseconds, device.begin, device.end),
        "read GPU elapsed time");
  check(cudaMemcpy(host.data(), output.value, bytes, cudaMemcpyDeviceToHost),
        "download collective result");
  for (float value : host)
    if (value != 3.0F) throw std::runtime_error("NCCL sum result differs");
  const auto wall_us = std::chrono::duration<double, std::micro>(wall_end - wall_begin).count();
  std::cout << std::fixed << std::setprecision(3)
            << "{\"rank\":" << rank << ",\"bytes\":" << bytes
            << ",\"warmups\":" << warmups << ",\"rounds\":" << rounds
            << ",\"gpu_us_per_call\":" << milliseconds * 1000.0 / rounds
            << ",\"wall_us_per_call\":" << wall_us / rounds << "}\n";
}
}  // namespace

int main(int argc, char** argv) try {
  if (argc == 6 && std::string_view(argv[1]) == "--rank0-file") {
    ncclUniqueId id{};
    check(ncclGetUniqueId(&id), "create NCCL ID");
    const std::filesystem::path path(argv[2]);
    if (path.empty() || std::filesystem::exists(path) ||
        std::filesystem::is_symlink(path) ||
        !std::filesystem::is_directory(path.parent_path()))
      throw std::runtime_error("rank-zero ID file must be a new child");
    std::ofstream stream(path, std::ios::out | std::ios::trunc);
    stream << encode(id) << '\n';
    stream.close();
    if (!stream) throw std::runtime_error("publish NCCL ID failed");
    run(0, id, number(argv[3], 1024 * 1024, "bytes"),
        number(argv[4], 10'000, "warmups"),
        number(argv[5], 1'000'000, "rounds"));
    return 0;
  }
  if (argc != 6)
    throw std::runtime_error("usage: nccl_allreduce_probe --rank0-file NEW_ID_FILE BYTES WARMUPS ROUNDS | 1 ID BYTES WARMUPS ROUNDS");
  if (std::string_view(argv[1]) != "1")
    throw std::runtime_error("peer rank must be one");
  run(1, decode(argv[2]),
      number(argv[3], 1024 * 1024, "bytes"),
      number(argv[4], 10'000, "warmups"), number(argv[5], 1'000'000, "rounds"));
  return 0;
} catch (const std::exception& error) {
  std::cerr << "NCCL probe: " << error.what() << '\n';
  return 1;
}
