// Isolated Plugin probe, not ModelRuntime. Optional argv[1] is capacity 1 or 2
// (default 1). stdin: BF16 hidden rows then weight. stdout: combined rows,
// then all key rows, then all weight rows; only after retirement.
#include "mirage/backends/glm_moe_dsa_resident/kw_plugin.hpp"
#include <cuda.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <vector>

#if defined(MIRAGE_KW_TRACE)
#include <nvtx3/nvToolsExt.h>
#endif

namespace backend = mirage::backends::glm_moe_dsa_resident;
using mirage::ScalarType;
namespace {
constexpr std::size_t guard = 256, blas_bytes = 33554432, combined_row_bytes = 320;
constexpr std::size_t workspace_bytes(std::size_t capacity) {
  return blas_bytes + ((capacity * combined_row_bytes + 255) & ~std::size_t{255});
}
void require(bool ok, const char* reason) {
  if (!ok) throw std::runtime_error(reason);
}
void check(CUresult result, const char* operation) {
  if (result == CUDA_SUCCESS) return;
  const char* name{};
  cuGetErrorName(result, &name);
  std::cerr << operation << ": " << (name ? name : "CUDA error") << '\n';
  throw std::runtime_error(operation);
}
void read(std::vector<std::byte>& bytes) {
  std::cin.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
  require(std::cin.good(), "short KW probe input");
}
void unchanged(const std::vector<std::byte>& bytes, std::size_t begin, std::size_t end) {
  require(std::all_of(bytes.begin()+begin, bytes.begin()+end,
                      [](auto value) { return value == std::byte{0xa5}; }),
          "KW allocation guard or output padding was overwritten");
}
mirage::RuntimeTensorDescriptorV1 row(const char* name, std::int64_t width,
                                      std::int64_t capacity) {
  return {name, static_cast<std::size_t>(capacity * width)*2, ScalarType::bf16, 2,
          {capacity,width,0,0}, {width,1,0,0}};
}
struct Slot {
  CUstream stream{};
  CUdeviceptr workspace{};
  std::array<CUdeviceptr,2> outputs{};
};
}  // namespace

int main(int argc, char** argv) {
  try {
    require(std::endian::native == std::endian::little, "little-endian probe only");
    require(argc == 1 || argc == 2, "usage: native_probe [1|2]");
    const std::size_t capacity = argc == 1 || std::string_view(argv[1]) == "1" ? 1 :
                                 std::string_view(argv[1]) == "2" ? 2 : 0;
    require(capacity != 0, "KW probe capacity must be 1 or 2");
    const auto workspace_size = workspace_bytes(capacity);
    const auto combined_bytes = capacity * combined_row_bytes;
    std::array<std::vector<std::byte>,2> readonly{
        std::vector<std::byte>(capacity * 12288), std::vector<std::byte>(1966080)};
    for (auto& bytes : readonly) read(bytes);
    require(std::cin.peek() == std::char_traits<char>::eof(), "trailing KW input");
    const auto input = row("hidden",6144,static_cast<std::int64_t>(capacity));
    const std::array output_descriptors{
        row("key",128,static_cast<std::int64_t>(capacity)),
        row("weights",32,static_cast<std::int64_t>(capacity))};
    const mirage::ResidentOperandDescriptorV1 weight{
        "weight",0,1966080,ScalarType::bf16,2,{160,6144,0,0},{6144,1,0,0}};
    const mirage::ResidentNodeDescriptorV1 descriptor{
        "layer.0.full_indexer_kw","glm_moe_dsa.full_indexer_kw.v1","sm_121",
        workspace_size,256,&input,1,output_descriptors.data(),2,nullptr,0,&weight,1};
    const auto& plugin = backend::kw_plugin();
    const char* reason{};
    require(plugin.validate(&descriptor,&reason), reason ? reason : "invalid KW descriptor");
    check(cuInit(0),"init");
    CUdevice device{}; CUcontext context{};
    check(cuDeviceGet(&device,0),"device");
    check(cuDevicePrimaryCtxRetain(&context,device),"retain context");
    bool context_released = false;
    std::shared_ptr<const void> owner(context,[&](const void*) {
      context_released = cuDevicePrimaryCtxRelease(device) == CUDA_SUCCESS;
    });
    check(cuCtxPushCurrent(context),"push context");
    backend::KwActivationInput activation{context,owner};
    const mirage::ResidentNodeDescriptorV1* selected[]{&descriptor};
#if defined(MIRAGE_KW_TRACE)
    nvtxRangePushA("kw.activation");
#endif
    void* first = plugin.create(&activation,selected,1,&reason);
    require(first != nullptr,reason ? reason : "create first KW instance");
    void* second = plugin.create(&activation,selected,1,&reason);
    require(second != nullptr,reason ? reason : "create second KW instance");
#if defined(MIRAGE_KW_TRACE)
    nvtxRangePop();
#endif
    std::array<CUdeviceptr,2> readonly_device{};
    for (std::size_t i=0; i<readonly.size(); ++i) {
      check(cuMemAlloc(&readonly_device[i],readonly[i].size()),"allocate readonly");
      check(cuMemcpyHtoD(readonly_device[i],readonly[i].data(),readonly[i].size()),"upload readonly");
    }
    check(cuCtxSynchronize(),"complete readonly uploads before nonblocking launches");
    std::array<Slot,2> slots{};
    for (auto& slot : slots) {
      check(cuStreamCreate(&slot.stream,CU_STREAM_NON_BLOCKING),"create stream");
      check(cuMemAlloc(&slot.workspace,workspace_size+2*guard),"allocate workspace");
      for (std::size_t i=0; i<slot.outputs.size(); ++i)
        check(cuMemAlloc(&slot.outputs[i],output_descriptors[i].bytes+2*guard),"allocate output");
    }
    const void* inputs[]{reinterpret_cast<const void*>(readonly_device[0])};
    const void* operands[]{reinterpret_cast<const void*>(readonly_device[1])};
    std::vector<std::byte> first_result, workspace(workspace_size+2*guard);
    std::array<std::vector<std::byte>,2> outputs{
        std::vector<std::byte>(capacity*256+2*guard),
        std::vector<std::byte>(capacity*64+2*guard)};
    for (std::uint64_t round=0; round<50; ++round) {
      for (const auto& slot : slots) {
        check(cuMemsetD8Async(slot.workspace,0xa5,workspace.size(),slot.stream),"poison workspace");
        for (std::size_t i=0; i<outputs.size(); ++i)
          check(cuMemsetD8Async(slot.outputs[i],0xa5,outputs[i].size(),slot.stream),"poison output");
      }
      std::atomic<bool> failed{false};
      const auto enqueue = [&](std::size_t index) {
        auto& slot=slots[index];
        if (cuCtxPushCurrent(context) != CUDA_SUCCESS) { failed=true; return; }
        void* pointers[]{reinterpret_cast<void*>(slot.outputs[0]+guard),
                         reinterpret_cast<void*>(slot.outputs[1]+guard)};
        const mirage::ResidentLaunchV1 launch{
            &descriptor,inputs,pointers,nullptr,operands,
            reinterpret_cast<void*>(slot.workspace+guard),capacity,index,round,slot.stream};
#if defined(MIRAGE_KW_TRACE)
        nvtxRangePushA("kw.online");
#endif
        const auto status=plugin.launch(round%2 ? second : first,&launch);
#if defined(MIRAGE_KW_TRACE)
        nvtxRangePop();
#endif
        CUcontext popped{};
        const auto pop_status=cuCtxPopCurrent(&popped);
        if (status != 0 || pop_status != CUDA_SUCCESS || popped != context)
          failed=true;
      };
      std::thread left(enqueue,0),right(enqueue,1);
      left.join(); right.join();
      require(!failed.load(),"concurrent KW enqueue or context restoration failed");
      for (const auto& slot : slots) {
        check(cuStreamSynchronize(slot.stream),"drain borrowed stream");
        check(cuMemcpyDtoH(workspace.data(),slot.workspace,workspace.size()),"read workspace");
        unchanged(workspace,0,guard);
        unchanged(workspace,guard+workspace_size,workspace.size());
        unchanged(workspace,guard+blas_bytes+combined_bytes,guard+workspace_size);
        std::vector<std::byte> current(workspace.begin()+guard+blas_bytes,
                                       workspace.begin()+guard+blas_bytes+combined_bytes);
        constexpr std::size_t offsets[]{0,256};
        constexpr std::size_t row_bytes[]{256,64};
        for (std::size_t i=0; i<outputs.size(); ++i) {
          check(cuMemcpyDtoH(outputs[i].data(),slot.outputs[i],outputs[i].size()),"read output");
          unchanged(outputs[i],0,guard);
          unchanged(outputs[i],outputs[i].size()-guard,outputs[i].size());
          for (std::size_t token=0; token<capacity; ++token) {
            require(std::equal(outputs[i].begin()+guard+token*row_bytes[i],
                               outputs[i].begin()+guard+(token+1)*row_bytes[i],
                               current.begin()+token*combined_row_bytes+offsets[i]),
                    "KW pitched split differs from combined token-major output");
          }
          current.insert(current.end(),outputs[i].begin()+guard,outputs[i].end()-guard);
        }
        if (first_result.empty()) first_result=current;
        else require(current==first_result,"concurrent KW output changed");
      }
    }
    for (std::size_t i=0; i<readonly.size(); ++i) {
      std::vector<std::byte> after(readonly[i].size());
      check(cuMemcpyDtoH(after.data(),readonly_device[i],after.size()),"check readonly");
      require(after==readonly[i],"KW readonly input/weight changed");
    }
    CUcontext popped{};
    check(cuCtxPopCurrent(&popped),"pop before cross-context destruction");
    require(popped==context,"context stack changed");
    plugin.destroy(first); plugin.destroy(second);
    CUcontext current{};
    check(cuCtxGetCurrent(&current),"check destructor context restoration");
    require(current==nullptr,"KW destructor left its context current");
    check(cuCtxPushCurrent(context),"push to retire probe allocations");
    for (const auto& slot : slots) {
      check(cuMemFree(slot.workspace),"free workspace");
      for (auto pointer : slot.outputs) check(cuMemFree(pointer),"free output");
      check(cuStreamDestroy(slot.stream),"destroy stream");
    }
    for (auto pointer : readonly_device) check(cuMemFree(pointer),"free readonly");
    check(cuCtxPopCurrent(&popped),"final pop");
    require(popped==context,"final context stack changed");
    activation.context_owner.reset();
    owner.reset(); require(context_released,"context owner not retired");
    std::cout.write(reinterpret_cast<const char*>(first_result.data()),
                    static_cast<std::streamsize>(first_result.size()));
    require(std::cout.good(),"cannot write KW results");
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n' << std::flush;
    // Isolated process: do not publish or reuse storage after uncertain drain.
    std::_Exit(1);
  }
}
