// Isolated frozen CUDA Driver/layout acceptance, NOT a Plugin/ModelRuntime run.
// Reference: query-rope-measurement.json SHA256
// 87efa281d0673adae554b6c50851ea2cf5aaa70c682383278cb2abe7dda647a1.
// stdin: exactly 123208 little-endian bytes, in this order:
//   Package rope BF16[128,64] 16384; full q BF16[1,64,256] 32768;
//   ql_nope BF16[1,64,512] 65536; index_q BF16[1,32,128] 8192;
//   merged index_weights storage BF16[1,160] 320; positions INT64[1] 8.
// Position must be zero. The last 64 bytes of merged weights are copied into
// an independent exact-size Plan input during CPU fixture preparation only.
// No expected numerical output is read or uploaded.
// stdout: exactly 311808 bytes, four 77952-byte results in this order:
//   upstream strided inputs/separate q_pe output, guarded mutable allocations;
//   Plan independent weights/direct query suffix, guarded mutable allocations;
//   the same upstream layout, exact-size mutable allocations;
//   the same Plan layout, exact-size mutable allocations.
// Each result: query BF16 73728 + index_q FP8 4096 + adjusted weights FP32 128.
// Every case runs twice and checks full readonly bytes, guards, concat and
// repeated/cross-case equality. Output occurs only after successful retirement.
// The external verifier/build binds the exact cubin SHA256
// 674f22379bf1f4117331f5aa705faddcabe7f81c18db70f04d08e0f7dbc7ddb0
// and performs numerical comparison/publication; this executable writes no receipt.
#include "query_rope_cubin.hpp"

#include <cuda.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <span>
#include <stdexcept>
#include <vector>

namespace embedded = mirage::backends::glm_moe_dsa_resident::embedded;
namespace {
constexpr std::size_t guard = 256, result_bytes = 77952;
constexpr std::array<std::size_t,6> input_bytes{16384,32768,65536,8192,320,8};
// The last allocation is the separate upstream q_pe result, absent in Plan cases.
constexpr std::array<std::size_t,4> output_bytes{73728,4096,128,8192};
static_assert(16384+32768+65536+8192+320+8 == 123208);
static_assert(73728+4096+128 == result_bytes && 4*result_bytes == 311808);
static_assert(sizeof(CUdeviceptr) == 8 && sizeof(std::int32_t) == 4 && sizeof(float) == 4);

void require(bool ok, const char* message) {
  if (!ok) throw std::runtime_error(message);
}
void check(CUresult status, const char* operation) {
  if (status == CUDA_SUCCESS) return;
  const char* name{};
  cuGetErrorName(status,&name);
  std::cerr << operation << ": " << (name ? name : "CUDA error") << '\n';
  throw std::runtime_error(operation);
}
void unchanged(std::span<const std::byte> bytes, std::size_t begin, std::size_t end) {
  require(begin <= end && end <= bytes.size(), "invalid native check range");
  require(std::all_of(bytes.begin()+begin,bytes.begin()+end,
                      [](auto value) { return value == std::byte{0xa5}; }),
          "Query/RoPE mutable guard changed");
}
struct ReadOnly {
  std::span<const std::byte> expected;
  CUdeviceptr device{};
};
}  // namespace

int main() {
  try {
    require(std::endian::native == std::endian::little, "little-endian probe only");
    std::array<std::vector<std::byte>,6> raw;
    for (std::size_t i=0; i<raw.size(); ++i) {
      raw[i].resize(input_bytes[i]);
      std::cin.read(reinterpret_cast<char*>(raw[i].data()),static_cast<std::streamsize>(raw[i].size()));
      require(std::cin.good(), "short Query/RoPE input");
    }
    require(std::cin.peek() == std::char_traits<char>::eof() && !std::cin.bad(),
            "trailing or unreadable Query/RoPE input");
    std::int64_t position{};
    std::memcpy(&position,raw[5].data(),sizeof(position));
    require(position == 0, "only position0 has been captured");
    const float one = 1;
    std::array<ReadOnly,8> readonly{{
        {raw[0]}, {raw[1]}, {raw[2]}, {raw[3]}, {raw[4]}, {raw[5]},
        {std::span(raw[4]).subspan(256,64)},
        {std::as_bytes(std::span(&one,1))}}};
    std::array<std::vector<std::byte>,4> snapshot;
    for (std::size_t i=0; i<snapshot.size(); ++i) snapshot[i].resize(output_bytes[i]+2*guard);
    std::vector<std::byte> current(result_bytes), all_results(4*result_bytes);
    std::array<std::byte,65536> readback{};

    check(cuInit(0),"init");
    CUdevice device{};
    check(cuDeviceGet(&device,0),"device");
    int major{},minor{},sms{};
    check(cuDeviceGetAttribute(&major,CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,device),"SM major");
    check(cuDeviceGetAttribute(&minor,CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,device),"SM minor");
    check(cuDeviceGetAttribute(&sms,CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,device),"SM count");
    require(major == 12 && minor == 1 && sms == 48, "captured SM121/48-SM device required");
    CUcontext context{};
    check(cuDevicePrimaryCtxRetain(&context,device),"retain context");
    check(cuCtxPushCurrent(context),"push context");
    CUmodule module{};
    CUfunction function{};
    check(cuModuleLoadData(&module,embedded::query_rope_cubin),"load frozen cubin");
    check(cuModuleGetFunction(&function,module,"_fused_q_kernel"),"get frozen entry");
    check(cuFuncLoad(function),"preload frozen function");
    for (auto& input : readonly) {
      check(cuMemAlloc(&input.device,input.expected.size()),"allocate exact readonly input");
      require(input.device != 0 && input.device % 16 == 0, "captured pointer alignment differs");
      check(cuMemcpyHtoD(input.device,input.expected.data(),input.expected.size()),"upload readonly input");
    }
    // Pageable uploads may still be in flight when their calls return. The
    // subsequent nonblocking stream must not rely on legacy-default ordering.
    check(cuCtxSynchronize(),"complete readonly uploads before nonblocking launches");
    CUstream stream{};
    check(cuStreamCreate(&stream,CU_STREAM_NON_BLOCKING),"create nonblocking stream");
    std::array<std::array<CUdeviceptr,4>,4> allocations{};
    for (std::size_t mode=0; mode<allocations.size(); ++mode) {
      const auto padding = mode < 2 ? 2*guard : 0;
      for (std::size_t i=0; i<allocations[mode].size(); ++i) {
        if (mode%2 == 1 && i == 3) continue;
        check(cuMemAlloc(&allocations[mode][i],output_bytes[i]+padding),"allocate guarded/exact mutable");
      }
    }

    // No host/device allocation, module load or function load occurs in these loops.
    for (std::size_t mode=0; mode<allocations.size(); ++mode) {
      const bool plan = mode%2 == 1;
      const auto offset = mode < 2 ? guard : 0;
      CUdeviceptr query=allocations[mode][0]+offset;
      CUdeviceptr index_fp8=allocations[mode][1]+offset;
      CUdeviceptr adjusted=allocations[mode][2]+offset;
      CUdeviceptr qpe=readonly[1].device+384;
      CUdeviceptr qpe_out=plan ? query+1024 : allocations[mode][3]+offset;
      CUdeviceptr weights=plan ? readonly[6].device : readonly[4].device+256;
      std::int32_t qpe_stride0=16384,qpe_stride1=256,rope_stride=64;
      std::int32_t index_stride0=4096,index_stride1=128;
      std::int32_t qpe_out_stride0=plan ? 36864 : 4096;
      std::int32_t qpe_out_stride1=plan ? 576 : 64;
      std::int32_t weights_stride=plan ? 32 : 160;
      // Preserve the observed FP32 argument bits, not a fresh host sqrt/pow.
      float softmax_scale=std::bit_cast<float>(std::uint32_t{0x3db504f3});
      float head_scale=std::bit_cast<float>(std::uint32_t{0x3e3504f3});
      // PTX DCE removed loads of parameters 14..20 and 30..31. Upstream aliases
      // its unused mqa output to q_pe_out and has q_scale=1. Plan binds neither.
      CUdeviceptr unused_ql=plan ? 0 : readonly[2].device;
      CUdeviceptr unused_mqa=plan ? 0 : qpe_out;
      CUdeviceptr unused_scale=plan ? 0 : readonly[7].device;
      std::int32_t unused_ql_stride=512,unused_mqa_stride0=4096,unused_mqa_stride1=64;
      CUdeviceptr global_scratch{},profile_scratch{};
      void* arguments[]{
          &readonly[5].device, &qpe, &qpe_stride0, &qpe_stride1,       // 0..3
          &readonly[0].device, &rope_stride, &readonly[3].device,    // 4..6
          &index_stride0, &index_stride1, &readonly[0].device,       // 7..9
          &rope_stride, &index_fp8, &index_stride0, &index_stride1,  // 10..13
          &unused_ql, &unused_ql_stride, &unused_ql_stride,          // 14..16
          &unused_mqa, &unused_mqa_stride0, &unused_mqa_stride1, &unused_scale,  // 17..20
          &qpe_out, &qpe_out_stride0, &qpe_out_stride1, &weights,    // 21..24
          &weights_stride, &softmax_scale, &head_scale, &adjusted,  // 25..28
          &weights_stride, &global_scratch, &profile_scratch};      // 29..31
      static_assert(std::size(arguments) == 32);
      CUDA_MEMCPY2D prefix{};
      prefix.srcMemoryType=CU_MEMORYTYPE_DEVICE;
      prefix.srcDevice=readonly[2].device;
      prefix.srcPitch=1024;
      prefix.dstMemoryType=CU_MEMORYTYPE_DEVICE;
      prefix.dstDevice=query;
      prefix.dstPitch=1152;
      prefix.WidthInBytes=1024;
      prefix.Height=64;
      CUDA_MEMCPY2D suffix=prefix;
      suffix.srcDevice=qpe_out;
      suffix.srcPitch=128;
      suffix.dstXInBytes=1024;
      suffix.WidthInBytes=128;

      for (int repetition=0; repetition<2; ++repetition) {
        for (std::size_t i=0; i<allocations[mode].size(); ++i)
          if (allocations[mode][i] != 0)
            check(cuMemsetD8Async(allocations[mode][i],0xa5,output_bytes[i]+2*offset,stream),"poison mutable");
        // Copy the prefix BEFORE the kernel so a bad direct-suffix store cannot
        // be hidden by a later concat overwriting the damaged prefix.
        check(cuMemcpy2DAsync(&prefix,stream),"copy ql_nope query prefix");
        check(cuLaunchKernel(function,3,1,32,32,1,1,0,stream,arguments,nullptr),"launch frozen Query/RoPE");
        if (!plan) check(cuMemcpy2DAsync(&suffix,stream),"copy separate RoPE query suffix");
        check(cuStreamSynchronize(stream),"drain Query/RoPE and concat");
        std::size_t destination=0;
        for (std::size_t i=0; i<allocations[mode].size(); ++i) {
          if (allocations[mode][i] == 0) continue;
          const auto bytes = output_bytes[i]+2*offset;
          check(cuMemcpyDtoH(snapshot[i].data(),allocations[mode][i],bytes),"read complete mutable allocation");
          unchanged(snapshot[i],0,offset);
          unchanged(snapshot[i],offset+output_bytes[i],bytes);
          if (i < 3) {
            std::copy_n(snapshot[i].begin()+offset,output_bytes[i],current.begin()+destination);
            destination += output_bytes[i];
          }
        }
        for (std::size_t head=0; head<64; ++head) {
          require(std::equal(raw[2].begin()+head*1024,raw[2].begin()+(head+1)*1024,
                             current.begin()+head*1152), "query prefix changed");
          if (!plan)
            require(std::equal(snapshot[3].begin()+offset+head*128,
                               snapshot[3].begin()+offset+(head+1)*128,
                               current.begin()+head*1152+1024), "query suffix concat differs");
        }
        for (const auto& input : readonly) {
          check(cuMemcpyDtoH(readback.data(),input.device,input.expected.size()),"read complete readonly input");
          require(std::equal(input.expected.begin(),input.expected.end(),readback.begin()),
                  "Query/RoPE readonly input changed");
        }
        auto result = all_results.begin()+mode*result_bytes;
        if (repetition == 0) std::copy(current.begin(),current.end(),result);
        else require(std::equal(current.begin(),current.end(),result), "first/repeated invocation differs");
        require(std::equal(current.begin(),current.end(),all_results.begin()),
                "Plan/guarded/exact layouts changed Query/RoPE output");
      }
    }

    check(cuModuleUnload(module),"unload frozen module");
    for (const auto& mode : allocations)
      for (auto pointer : mode)
        if (pointer != 0) check(cuMemFree(pointer),"free mutable allocation");
    for (const auto& input : readonly) check(cuMemFree(input.device),"free readonly allocation");
    check(cuStreamDestroy(stream),"destroy stream");
    CUcontext popped{};
    check(cuCtxPopCurrent(&popped),"pop context");
    require(popped == context, "Query/RoPE context stack changed");
    check(cuDevicePrimaryCtxRelease(device),"release primary context");
    std::cout.write(reinterpret_cast<const char*>(all_results.data()),
                    static_cast<std::streamsize>(all_results.size()));
    std::cout.flush();
    require(std::cout.good(), "cannot write Query/RoPE results");
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n' << std::flush;
    // Isolated process: uncertain completion/retirement never recycles a buffer
    // or publishes success. Process teardown owns failure-only CUDA cleanup.
    std::_Exit(1);
  }
}
