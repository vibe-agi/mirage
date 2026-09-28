// Host-only check: reuse the TopK fake CUDA headers, never a GPU Oracle.
// Build with -Ddlsym=attention_test_dlsym and attention-launch-trace.cpp.
#include <cuda.h>
#include <cuda_runtime_api.h>
#include <dlfcn.h>
#include <unistd.h>

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

extern "C" int mirage_attention_chunks_per_block();

namespace {
constexpr const char* decode =
    "_ZN10flashinfer16sparse_mla_sm12031sparse_mla_decode_dsv3_2_kernelIL9ModelType2ELi64ELi2048ELi64EEEvPK13__nv_bfloat16PKhPKiPS3_PfS9_iiifm";
constexpr const char* merge =
    "_ZN10flashinfer16sparse_mla_sm12035sparse_mla_decode_dsv4_merge_kernelILi64ELi512ELi64ELi8EEEvPK13__nv_bfloat16PKfPS2_PfS6_ii";
constexpr std::size_t decode_offsets[]{0, 8, 16, 24, 32, 40, 48, 52, 56, 60, 64};
constexpr std::size_t decode_sizes[]{8, 8, 8, 8, 8, 8, 4, 4, 4, 4, 8};
constexpr std::size_t merge_offsets[]{0, 8, 16, 24, 32, 40, 44};
constexpr std::size_t merge_sizes[]{8, 8, 8, 8, 8, 4, 4};
enum Fault { none, bad_offset, bad_size, bad_info, bad_function, bad_name };
Fault fault{};
const char* name{};
const std::size_t *offsets{}, *sizes{};
std::size_t arity{}, bad_index{}, queries{}, function_queries{}, forwards{}, resolutions{};
int kernel_tag{}, function_tag{}, stream_tag{};
std::array<std::uint64_t, 11> values{};
std::array<void*, 11> arguments{};
void** expected_args{};
cudaError_t expected_status{};

void check(bool condition, const char* message) {
  if (!condition) { std::fprintf(stderr, "host check failed: %s\n", message); std::exit(1); }
}

void select_kernel(bool is_decode) {
  name = is_decode ? decode : merge;
  offsets = is_decode ? decode_offsets : merge_offsets;
  sizes = is_decode ? decode_sizes : merge_sizes;
  arity = is_decode ? 11 : 7;
}

cudaError_t next_launch(cudaKernel_t kernel, dim3 grid, dim3 block, void** args,
                        std::size_t shared, cudaStream_t stream) {
  check(kernel == &kernel_tag && args == expected_args && shared == 777 && stream == &stream_tag &&
        grid.x == 3 && grid.y == 2 && grid.z == 5 &&
        block.x == 32 && block.y == 4 && block.z == 2, "original launch arguments changed");
  if (name == decode && fault != bad_name)
    check(mirage_attention_chunks_per_block() == 0, "decode must not publish before original return");
  ++forwards;
  return expected_status;
}

std::string run(cudaError_t status, void** args) {
  queries = function_queries = forwards = 0;
  expected_args = args;
  expected_status = status;
  const auto original_values = values;
  const auto original_arguments = arguments;
  auto* output = std::tmpfile();
  check(output != nullptr, "tmpfile");
  std::fflush(stderr);
  const int saved = ::dup(STDERR_FILENO);
  check(saved >= 0 && ::dup2(::fileno(output), STDERR_FILENO) >= 0, "capture stderr");
  const auto actual = __cudaLaunchKernel(&kernel_tag, dim3(3, 2, 5), dim3(32, 4, 2),
                                        args, 777, &stream_tag);
  std::fflush(stderr);
  check(::dup2(saved, STDERR_FILENO) >= 0 && ::close(saved) == 0, "restore stderr");
  std::rewind(output);
  char bytes[8192];
  const auto length = std::fread(bytes, 1, sizeof(bytes), output);
  check(!std::ferror(output) && std::feof(output), "bounded complete diagnostic");
  check(std::fclose(output) == 0, "close stderr capture");
  check(actual == status && forwards == 1, "original call/return changed");
  check(values == original_values && arguments == original_arguments, "argument storage changed");
  return {bytes, length};
}

void diagnostic(const std::string& text, bool valid, std::size_t parameters) {
  check(text.find("MIRAGE_MLA_LAUNCH name=" + std::string(name) +
                  " grid=3,2,5 block=32,4,2 shared=777 stream=") == 0, "launch diagnostic");
  check(text.find("MIRAGE_MLA_ABI valid=" + std::to_string(valid) + " parameters=" +
                  std::to_string(arity) + "\n") != std::string::npos, "ABI diagnostic");
  const auto returned = "MIRAGE_MLA_RETURN status=" + std::to_string(expected_status) + "\n";
  check(text.size() >= returned.size() &&
        text.compare(text.size() - returned.size(), returned.size(), returned) == 0, "return diagnostic");
  std::size_t found = 0, at = 0;
  while ((at = text.find("MIRAGE_MLA_PARAM ", at)) != std::string::npos) { ++found; ++at; }
  check(found == parameters, "parameter diagnostic count");
  for (std::size_t i = 0; i < parameters; ++i) {
    std::string line = "MIRAGE_MLA_PARAM index=" + std::to_string(i) + " offset=" +
        std::to_string(offsets[i]) + " size=" + std::to_string(sizes[i]) + " hex=";
    const auto* raw = reinterpret_cast<const unsigned char*>(&values[i]);
    for (std::size_t j = 0; j < sizes[i]; ++j) {
      char hex[3];
      std::snprintf(hex, sizeof(hex), "%02x", raw[j]);
      line += hex;
    }
    check(text.find(line + "\n") != std::string::npos, "parameter bytes/layout diagnostic");
  }
}
}  // namespace

extern "C" void* attention_test_dlsym(void* handle, const char* symbol) {
  check(handle == RTLD_NEXT && std::strcmp(symbol, "__cudaLaunchKernel") == 0, "RTLD_NEXT resolution");
  ++resolutions;
  return reinterpret_cast<void*>(&next_launch);
}
extern "C" CUresult cuKernelGetName(const char** result, CUkernel kernel) {
  check(kernel == &kernel_tag, "name kernel handle");
  *result = name;
  return fault == bad_name ? CUDA_ERROR_INVALID_VALUE : CUDA_SUCCESS;
}
extern "C" CUresult cuKernelGetFunction(CUfunction* result, CUkernel kernel) {
  check(kernel == &kernel_tag, "function kernel handle");
  if (name == decode)
    check(mirage_attention_chunks_per_block() == 0, "decode must clear stale chunks before ABI observation");
  ++function_queries;
  *result = &function_tag;
  return fault == bad_function ? CUDA_ERROR_INVALID_VALUE : CUDA_SUCCESS;
}
extern "C" CUresult cuFuncGetParamInfo(CUfunction function, std::size_t index,
                                       std::size_t* offset, std::size_t* size) {
  check(function == &function_tag && index == queries && index < arity,
        "parameter query out of bounds or out of order");
  ++queries;
  *offset = offsets[index] + (fault == bad_offset && index == bad_index);
  *size = sizes[index] + (fault == bad_size && index == bad_index);
  return fault == bad_info && index == bad_index ? CUDA_ERROR_INVALID_VALUE : CUDA_SUCCESS;
}

int main() {
  check(mirage_attention_chunks_per_block() == 0, "getter must start empty");
  for (std::size_t i = 0; i < values.size(); ++i) {
    values[i] = UINT64_C(0x8877665544332200) + i;
    arguments[i] = &values[i];
  }
  for (bool is_decode : {true, false}) {
    select_kernel(is_decode);
    for (cudaError_t status : {cudaSuccess, 37}) {
      diagnostic(run(status, arguments.data()), true, arity);
      check(queries == arity && function_queries == 1, "exact 11/7 queries");
    }
    diagnostic(run(37, nullptr), false, 0);
    check(queries == 0 && function_queries == 0, "null arguments must not be read");
    fault = bad_function;
    diagnostic(run(37, arguments.data()), false, 0);
    check(queries == 0 && function_queries == 1, "failed function lookup must not query parameters");
    for (bad_index = 0; bad_index < arity; ++bad_index) {
      for (Fault error : {bad_offset, bad_size, bad_info, none}) {
        fault = error;
        if (error == none) arguments[bad_index] = nullptr;
        diagnostic(run(37, arguments.data()), false, bad_index);
        check(queries == bad_index + 1 && function_queries == 1, "invalid ABI must stop observation");
        arguments[bad_index] = &values[bad_index];
      }
    }
    fault = bad_name;
    check(run(37, arguments.data()).empty() && !queries && !function_queries, "name lookup failure passthrough");
    fault = none;
  }
  const auto seed_chunks = [](int chunks) {
    select_kernel(true);
    fault = none;
    values[8] = static_cast<std::uint64_t>(chunks);
    diagnostic(run(cudaSuccess, arguments.data()), true, arity);
    check(mirage_attention_chunks_per_block() == chunks, "getter must read the successful decode args[8]");
  };
  seed_chunks(3);
  select_kernel(false);
  values[8] = 99;  // Not a merge argument: preserve the preceding decode's value.
  void* merge_args[]{arguments[0], arguments[1], arguments[2], arguments[3],
                     arguments[4], arguments[5], arguments[6]};
  diagnostic(run(cudaSuccess, merge_args), true, arity);
  check(mirage_attention_chunks_per_block() == 3, "successful merge must retain decode chunks");
  for (bool is_decode : {true, false}) {
    for (bool abi_error : {true, false}) {
      seed_chunks(5);
      select_kernel(is_decode);
      fault = abi_error ? bad_size : none;
      bad_index = 0;
      diagnostic(run(abi_error ? cudaSuccess : 37, arguments.data()), !abi_error, abi_error ? 0 : arity);
      check(mirage_attention_chunks_per_block() == 0, "ABI/return failure must clear previously valid chunks");
    }
  }
  seed_chunks(7);
  const std::string near_match = std::string(decode) + "_not_the_kernel";
  for (const char* other : {"unrelated_kernel", near_match.c_str(), static_cast<const char*>(nullptr)}) {
    name = other;
    check(run(37, nullptr).empty() && !queries && !function_queries, "unmatched kernel read parameters");
    check(mirage_attention_chunks_per_block() == 7, "unmatched kernel must not change chunks");
  }
  check(resolutions == 1, "original launch target must be cached");
  std::puts("PASS: decode 11 / merge 7 queries, unchanged forwarding, bounded ABI diagnostics, chunks getter lifecycle");
}
