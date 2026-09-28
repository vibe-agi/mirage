// Bounded WO-A / WO-B probes. Native Driver + offline-admitted cubins.
// No Torch/vLLM runtime, JIT, repack, or allocation in the launch path.
// Host ABI follows the actual pinned provider measurement in freeze_woa.py.
#include <cuda.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "sha256.hpp"
#ifdef MIRAGE_V4_WOB_PROBE
#include "wob_aot.hpp"
namespace frozen = wob_frozen;
constexpr bool is_wob = true;
#else
#include "woa_aot.hpp"
namespace frozen = woa_frozen;
constexpr bool is_wob = false;
#endif
#ifdef MIRAGE_V4_WOA_QUANT_PROBE
#include "woa_quant_aot.hpp"
#endif

namespace fs = std::filesystem;
namespace {
void check(CUresult result, const char* operation) {
  if (result == CUDA_SUCCESS) return;
  const char* detail{};
  static_cast<void>(cuGetErrorString(result, &detail));
  throw std::runtime_error(std::string(operation) + ": " + (detail ? detail : "CUDA error"));
}
std::vector<std::byte> read(const fs::path& path, std::size_t bytes, const char* sha) {
  for (auto p = path; !p.empty() && p != p.parent_path(); p = p.parent_path())
    if (fs::is_symlink(fs::symlink_status(p))) throw std::runtime_error("symlink artifact");
  struct Fd {
    int value;
    ~Fd() { if (value >= 0) ::close(value); }
  } fd{::open(path.c_str(), O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC)};
  struct stat info{};
  if (fd.value < 0 || ::fstat(fd.value, &info) || !S_ISREG(info.st_mode) ||
      info.st_size < 0 || static_cast<std::size_t>(info.st_size) != bytes)
    throw std::runtime_error("nonregular or wrong-size artifact: " + path.string());
  std::vector<std::byte> data(bytes);
  for (std::size_t done = 0; done < bytes;) {
    const auto n = ::read(fd.value, data.data() + done, bytes - done);
    if (n < 0 && errno == EINTR) continue;
    if (n <= 0) throw std::runtime_error("short artifact read");
    done += static_cast<std::size_t>(n);
  }
  if (mirage::detail::sha256_hex(data) != sha) throw std::runtime_error("artifact SHA differs");
  return data;
}
struct Context {
  CUdevice device{};
  CUcontext value{};
  Context() {
    check(cuInit(0), "initialize Driver");
    check(cuDeviceGet(&device, 0), "get device");
    int major{}, minor{}, sms{};
    check(cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, device), "major");
    check(cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, device), "minor");
    check(cuDeviceGetAttribute(&sms, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, device), "SM count");
    if (major != 12 || minor != 1 || sms != 48) throw std::runtime_error("WO-A target differs");
    check(cuDevicePrimaryCtxRetain(&value, device), "retain context");
    if (cuCtxPushCurrent(value) != CUDA_SUCCESS) {
      static_cast<void>(cuDevicePrimaryCtxRelease(device));
      throw std::runtime_error("push context");
    }
  }
  ~Context() {
    CUcontext popped{};
    if (cuCtxSynchronize() != CUDA_SUCCESS || cuCtxPopCurrent(&popped) != CUDA_SUCCESS ||
        popped != value || cuDevicePrimaryCtxRelease(device) != CUDA_SUCCESS) std::terminate();
  }
};
struct Buffer {
  CUdeviceptr value{};
  std::size_t bytes{};
  explicit Buffer(std::size_t n) : bytes(n) { check(cuMemAlloc(&value, n), "allocate before launch"); }
  ~Buffer() { if (cuMemFree(value) != CUDA_SUCCESS) std::terminate(); }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
};
struct Stream {
  CUstream value{};
  Stream() { check(cuStreamCreate(&value, CU_STREAM_NON_BLOCKING), "create stream"); }
  ~Stream() { if (cuStreamDestroy(value) != CUDA_SUCCESS) std::terminate(); }
};
struct Event {
  CUevent value{};
  Event() { check(cuEventCreate(&value, CU_EVENT_DEFAULT), "create event"); }
  ~Event() { if (cuEventDestroy(value) != CUDA_SUCCESS) std::terminate(); }
};
struct Module {
  CUmodule value{};
  CUfunction function{};
  Module(const void* cubin=frozen::cubin, const char* entry=frozen::entry,
         int smem=is_wob ? 98816 : 95616) {
    check(cuModuleLoadData(&value, cubin), "load admitted cubin");
    try {
      check(cuModuleGetFunction(&function, value, entry), "find WO-A entry");
      check(cuFuncSetAttribute(function, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem), "SMEM bound");
      check(cuFuncLoad(function), "preload WO-A before launch");
    } catch (...) { static_cast<void>(cuModuleUnload(value)); value = nullptr; throw; }
  }
  ~Module() { if (value && cuModuleUnload(value) != CUDA_SUCCESS) std::terminate(); }
};

struct Operand { CUdeviceptr pointer; std::size_t bytes; };
using Operands = std::array<Operand, 5>;  // input, scale, weight, weight-scale, output
constexpr std::array<std::size_t, 5> capacities{
    is_wob ? 4096U : 16384U, is_wob ? 128U : 512U, 16777216, 131072, 8192};
void validate(const Operands& operands) {
  for (std::size_t i = 0; i < operands.size(); ++i) {
    const auto& a = operands[i];
    if (!a.pointer || a.pointer % 16 || a.bytes < capacities[i] ||
        a.pointer > std::numeric_limits<CUdeviceptr>::max() - capacities[i])
      throw std::runtime_error("WO-A operand capacity/alignment differs");
    for (std::size_t j = 0; j < i; ++j)
      if (a.pointer < operands[j].pointer + capacities[j] &&
          operands[j].pointer < a.pointer + capacities[i])
        throw std::runtime_error("WO-A operand ranges overlap");
  }
}
template<std::size_t Rank>
CUtensorMap tma(CUdeviceptr pointer, CUtensorMapDataType dtype,
                std::array<cuuint64_t, Rank> dims,
                std::array<cuuint64_t, Rank - 1> strides,
                std::array<cuuint32_t, Rank> tile, CUtensorMapSwizzle swizzle) {
  std::array<cuuint32_t, Rank> elements{};
  elements.fill(1);
  CUtensorMap map{};
  check(cuTensorMapEncodeTiled(&map, dtype, Rank, reinterpret_cast<void*>(pointer),
      dims.data(), strides.data(), tile.data(), elements.data(), CU_TENSOR_MAP_INTERLEAVE_NONE,
      swizzle, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE), "encode WO-A TMA");
  return map;
}
class Launch {
 public:
  Launch(CUfunction function, CUstream stream, const Operands& operands)
      : function_(function), stream_(stream) {
    validate(operands);
    check(cuCtxGetCurrent(&context_), "bind WO-A context");
    if (!context_ || !stream_) throw std::runtime_error("explicit WO-A context/stream required");
    output_ = operands[4].pointer;
    if constexpr (is_wob) {
      maps_[0] = tma<2>(operands[2].pointer, CU_TENSOR_MAP_DATA_TYPE_UINT8,
          {4096,4096}, {4096}, {64,128}, CU_TENSOR_MAP_SWIZZLE_64B);
      maps_[1] = tma<2>(operands[0].pointer, CU_TENSOR_MAP_DATA_TYPE_UINT8,
          {4096,1}, {4096}, {64,16}, CU_TENSOR_MAP_SWIZZLE_64B);
      maps_[2] = tma<2>(operands[3].pointer, CU_TENSOR_MAP_DATA_TYPE_INT32,
          {4096,8}, {16384}, {128,1}, CU_TENSOR_MAP_SWIZZLE_NONE);
      maps_[3] = tma<2>(operands[1].pointer, CU_TENSOR_MAP_DATA_TYPE_INT32,
          {4,8}, {16}, {16,1}, CU_TENSOR_MAP_SWIZZLE_NONE);
      // Measured upstream map, unused by this gmem-store epilogue.
      maps_[4] = tma<2>(output_, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
          {4096,4096}, {8192}, {16,128}, CU_TENSOR_MAP_SWIZZLE_NONE);
      return;
    }
    maps_[0] = tma<3>(operands[2].pointer, CU_TENSOR_MAP_DATA_TYPE_UINT8,
        {4096,1024,4}, {4096,4194304}, {128,128,1}, CU_TENSOR_MAP_SWIZZLE_128B);
    maps_[1] = tma<3>(operands[0].pointer, CU_TENSOR_MAP_DATA_TYPE_UINT8,
        {4096,1,4}, {4096,4096}, {128,16,1}, CU_TENSOR_MAP_SWIZZLE_128B);
    maps_[2] = tma<2>(operands[3].pointer, CU_TENSOR_MAP_DATA_TYPE_INT32,
        {1024,32}, {4096}, {128,1}, CU_TENSOR_MAP_SWIZZLE_NONE);
    maps_[3] = tma<2>(operands[1].pointer, CU_TENSOR_MAP_DATA_TYPE_INT32,
        {4,32}, {16}, {16,1}, CU_TENSOR_MAP_SWIZZLE_NONE);
    // Exact upstream descriptor, unused by this transposed gmem-store epilogue.
    // The physical output is contiguous [1,4,1024]; runtime strides below govern stores.
    maps_[4] = tma<3>(output_, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
        {1,1024,4}, {8192,2048}, {16,128,1}, CU_TENSOR_MAP_SWIZZLE_NONE);
  }
  void operator()() {
    CUcontext current{};
    check(cuCtxGetCurrent(&current), "check WO-A context");
    if (current != context_) throw std::runtime_error("stale WO-A context");
    CUdeviceptr null{};
    std::uint32_t m=is_wob ? 4096 : 1024, n=1, k=4096, stride_m=1,
        stride_n=4096, stride_batch=is_wob ? 0 : 1024;
    std::array<void*,18> args{&output_, &null, &null, &null, &null, &null, &null,
        &m, &n, &k, &stride_m, &stride_n, &stride_batch,
        &maps_[0], &maps_[1], &maps_[2], &maps_[3], &maps_[4]};
    CUlaunchAttribute pdl{};
    pdl.id = CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION;
    pdl.value.programmaticStreamSerializationAllowed = 1;
    CUlaunchConfig config{};
    config.gridDimX=48; config.gridDimY=1; config.gridDimZ=1;
    config.blockDimX=384; config.blockDimY=1; config.blockDimZ=1;
    config.sharedMemBytes=is_wob ? 98816 : 95616;
    config.hStream=stream_; config.attrs=&pdl; config.numAttrs=1;
    check(cuLaunchKernelEx(&config, function_, args.data(), nullptr), "launch WO-A");
  }
 private:
  CUfunction function_{};
  CUstream stream_{};
  CUcontext context_{};
  CUdeviceptr output_{};
  std::array<CUtensorMap,5> maps_{};
};
void negative_checks(const Operands& valid) {
  const auto rejects = [](const Operands& bad) {
    try { validate(bad); } catch (const std::runtime_error&) { return; }
    throw std::runtime_error("invalid WO-A descriptor was accepted");
  };
  for (std::size_t i=0; i<valid.size(); ++i) {
    auto bad=valid; bad[i].bytes=capacities[i]-1; rejects(bad);
    bad=valid; ++bad[i].pointer; rejects(bad);
    bad=valid; bad[i].pointer=0; rejects(bad);
  }
  auto bad=valid; bad[4].pointer=bad[0].pointer; rejects(bad);
  bad=valid; bad[1].bytes=is_wob ? 116 : 500; rejects(bad); // Span is NOT TMA capacity.
}
void run(const fs::path& reference) {
  // Authentication and all device allocation happen before any kernel launch.
  std::array<std::array<std::vector<std::byte>,5>,2> raw;
  for (int rank=0; rank<2; ++rank)
    for (std::size_t i=0; i<5; ++i) {
      const auto& a=frozen::operands[rank][i];
      raw[rank][i]=read(reference/a.file, a.bytes, a.sha);
    }
  Context context;
  Stream stream;
  Module module;
  Buffer x(capacities[0]), xs(capacities[1]), w(capacities[2]), ws(capacities[3]);
  Buffer y(capacities[4]+256);
  Operands operands{{{x.value,x.bytes},{xs.value,xs.bytes},{w.value,w.bytes},
                     {ws.value,ws.bytes},{y.value,capacities[4]}}};
  negative_checks(operands);
  Launch launch(module.function,stream.value,operands);
  Event start, stop;
  std::vector<std::byte> output(y.bytes);
  for (int rank=0; rank<2; ++rank) {
    for (std::size_t i=0;i<4;++i)
      check(cuMemcpyHtoD(operands[i].pointer,raw[rank][i].data(),raw[rank][i].size()), "upload WO-A operand");
    for (int repeat=0;repeat<2;++repeat) {
      check(cuMemsetD8(y.value,0xa5,y.bytes), "poison output and guard");
      launch();
      check(cuStreamSynchronize(stream.value), "complete WO-A");
      check(cuMemcpyDtoH(output.data(),y.value,y.bytes), "read WO-A output");
      if (!std::equal(raw[rank][4].begin(),raw[rank][4].end(),output.begin()) ||
          !std::all_of(output.begin()+capacities[4],output.end(),[](auto b){return b==std::byte{0xa5};}))
        throw std::runtime_error("WO-A serving output or guard differs");
    }
    check(cuEventRecord(start.value,stream.value), "start timer");
    for (int i=0;i<200;++i) launch();
    check(cuEventRecord(stop.value,stream.value), "stop timer");
    check(cuEventSynchronize(stop.value), "drain timer");
    float ms{};
    check(cuEventElapsedTime(&ms,start.value,stop.value), "elapsed WO-A time");
    std::cout << "{\"rank\":" << rank << ",\"bf16_bit_exact\":4096,\"guard_intact\":true,"
              << "\"repeats\":2,\"launches\":200,\"mean_ms\":" << ms/200
              << ",\"workspace_bytes\":0,\"input_scale_bytes\":" << capacities[1]
              << ",\"descriptor_rejections\":17}\n";
  }
}
#ifdef MIRAGE_V4_WOA_QUANT_PROBE
void quantized_run(const fs::path& reference, const fs::path& quant_reference) {
  Context context;
  Stream stream;
  Module gemm, quant(woa_quant_frozen::cubin,woa_quant_frozen::entry,16);
  const auto read_quant = [&](const woa_quant_frozen::Artifact& a) {
    return read(quant_reference/a.file,a.bytes,a.sha);
  };
  const auto table=read_quant(woa_quant_frozen::rotary);
  Buffer sparse(32768), position(8), rotary(table.size()), x(16384+256), xs(512+256),
      w(16777216), ws(131072), y(8192+256);
  check(cuMemcpyHtoD(rotary.value,table.data(),table.size()),"upload frozen rotary table");
  Launch woa(gemm.function,stream.value,{{{x.value,16384},{xs.value,512},
      {w.value,w.bytes},{ws.value,ws.bytes},{y.value,8192}}});
  // Exact Triton-generated native signature: five operands, eight int32 scalars,
  // then two null scratch pointers. Both scratch sizes were measured as zero.
  const auto quantize = [&] {
    std::uint32_t tokens=1, o_token=16384, o_head=512, cache_pos=64,
        x_group=4096, x_token=4096, s_group=32, s_k=4;
    CUdeviceptr null{};
    std::array<void*,15> args{&sparse.value,&position.value,&rotary.value,&x.value,&xs.value,
        &tokens,&o_token,&o_head,&cache_pos,&x_group,&x_token,&s_group,&s_k,&null,&null};
    CUlaunchAttribute pdl{};
    pdl.id=CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION;
    pdl.value.programmaticStreamSerializationAllowed=1;
    CUlaunchConfig config{};
    config.gridDimX=4;config.gridDimY=32;config.gridDimZ=1;
    config.blockDimX=128;config.blockDimY=1;config.blockDimZ=1;
    config.sharedMemBytes=16;config.hStream=stream.value;config.attrs=&pdl;config.numAttrs=1;
    check(cuLaunchKernelEx(&config,quant.function,args.data(),nullptr),"launch frozen inverse-RoPE/FP8 quant");
  };
  Event start,stop;
  for (const auto& c:woa_quant_frozen::cases) {
    if (c.rank<0 || c.rank>1 || c.position<0 || c.position>=128)
      throw std::runtime_error("invalid quant fixture position/rank");
    const auto input=read_quant(woa_quant_frozen::sparse[c.rank]);
    check(cuMemcpyHtoD(sparse.value,input.data(),input.size()),"upload real sparse input");
    check(cuMemcpyHtoD(position.value,&c.position,8),"set rotary position");
    for (const auto i:{2,3}) {
      const auto& a=woa_frozen::operands[c.rank][i];
      const auto data=read(reference/a.file,a.bytes,a.sha);
      check(cuMemcpyHtoD(i==2?w.value:ws.value,data.data(),data.size()),"upload WO-A weight");
    }
    const std::array<CUdeviceptr,3> pointers{x.value,xs.value,y.value};
    for (int repeat=0;repeat<2;++repeat) {
      for (std::size_t i=0;i<3;++i)
        check(cuMemsetD8(pointers[i],0xa5,c.expected[i].bytes+256),"poison quant output and guards");
      quantize();woa();
      check(cuStreamSynchronize(stream.value),"drain fused WO-A chain");
      for (std::size_t i=0;i<3;++i) {
        const auto expected=read_quant(c.expected[i]);
        std::vector<std::byte> result(expected.size()+256);
        check(cuMemcpyDtoH(result.data(),pointers[i],result.size()),"read quant witness");
        if (!std::equal(expected.begin(),expected.end(),result.begin()) ||
            !std::all_of(result.begin()+expected.size(),result.end(),[](auto b){return b==std::byte{0xa5};}))
          throw std::runtime_error("quant/WO-A witness or guard differs: "+std::string(c.expected[i].file));
      }
    }
    check(cuEventRecord(start.value,stream.value),"start chain timer");
    for (int i=0;i<200;++i) {quantize();woa();}
    check(cuEventRecord(stop.value,stream.value),"stop chain timer");
    check(cuEventSynchronize(stop.value),"drain chain timer");
    float ms{};
    check(cuEventElapsedTime(&ms,start.value,stop.value),"chain time");
    std::cout<<"{\"rank\":"<<c.rank<<",\"position\":"<<c.position
             <<",\"fp8_and_full_scale_bit_exact\":true,\"bf16_bit_exact\":4096,"
             <<"\"guards_intact\":true,\"repeats\":2,\"mean_chain_ms\":"<<ms/200<<"}\n";
  }
}
#endif
#ifdef MIRAGE_V4_WOB_PROBE
void wob_quantized_run(const fs::path& reference) {
  Context context;
  Stream stream;
  Module gemm, quant(frozen::quant_cubin, frozen::quant_entry, 0);
  Buffer bf16(8192), x(4096+256), xs(128+256), w(16777216), ws(131072), y(8192+256);
  Launch launch(gemm.function,stream.value,{{{x.value,4096},{xs.value,128},
      {w.value,w.bytes},{ws.value,ws.bytes},{y.value,8192}}});
  const std::array<CUdeviceptr,3> outputs{x.value,xs.value,y.value};
  for (int rank=0;rank<2;++rank) {
    std::array<std::vector<std::byte>,6> raw;
    for (std::size_t i=0;i<raw.size();++i) {
      const auto& a=frozen::operands[rank][i];
      raw[i]=read(reference/a.file,a.bytes,a.sha);
    }
    check(cuMemcpyHtoD(bf16.value,raw[5].data(),raw[5].size()),"upload WO-B BF16 input");
    check(cuMemcpyHtoD(w.value,raw[2].data(),raw[2].size()),"upload WO-B weight");
    check(cuMemcpyHtoD(ws.value,raw[3].data(),raw[3].size()),"upload WO-B weight scale");
    for (int repeat=0;repeat<2;++repeat) {
      const std::array<std::size_t,3> indices{0,1,4};
      for (std::size_t i=0;i<3;++i)
        check(cuMemsetD8(outputs[i],0xa5,raw[indices[i]].size()+256),"poison WO-B outputs/guards");
      std::array<void*,3> args{&bf16.value,&x.value,&xs.value};
      check(cuLaunchKernel(quant.function,8,1,1,128,1,1,0,stream.value,args.data(),nullptr),
            "launch existing packed quantizer");
      launch();
      check(cuStreamSynchronize(stream.value),"complete WO-B chain");
      for (std::size_t i=0;i<3;++i) {
        const auto& expected=raw[indices[i]];
        std::vector<std::byte> actual(expected.size()+256);
        check(cuMemcpyDtoH(actual.data(),outputs[i],actual.size()),"read WO-B witness");
        if (!std::equal(expected.begin(),expected.end(),actual.begin()) ||
            !std::all_of(actual.begin()+expected.size(),actual.end(),[](auto b){return b==std::byte{0xa5};}))
          throw std::runtime_error("WO-B quant/GEMM witness or guard differs: "+std::to_string(i));
      }
    }
    std::cout<<"{\"rank\":"<<rank<<",\"quant_chain\":true,\"bf16_bit_exact\":4096,"
             <<"\"fp8_and_full_scale_bit_exact\":true,\"guards_intact\":true,\"repeats\":2}\n";
  }
}
#endif
}  // namespace
int main(int argc,char** argv) try {
#ifdef MIRAGE_V4_WOA_QUANT_PROBE
  if (argc==3) {quantized_run(argv[1],argv[2]);return 0;}
#endif
  if (argc!=2) throw std::runtime_error("usage: woa_driver SERVING_REFERENCE_DIRECTORY");
  run(argv[1]);
#ifdef MIRAGE_V4_WOB_PROBE
  wob_quantized_run(argv[1]);
#endif
} catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
