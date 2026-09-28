#include "mirage/backends/glm_moe_dsa_resident/indexer_select_plugin.hpp"

#include "selector_schedule_cubin.hpp"
#include "selector_logits_cubin.hpp"
#include "selector_topk_cubin.hpp"
#include "selector_logits_m2_cubin.hpp"
#include "selector_metadata_cubin.hpp"

#include <cuda.h>

#include <array>
#include <cstddef>
#include <cstring>
#include <exception>
#include <iterator>
#include <limits>
#include <new>

namespace mirage::backends::glm_moe_dsa_resident {
namespace {
constexpr const char* kKernelIds[]{"glm_moe_dsa.sparse_indexer_topk.v1"};
constexpr const char* kSymbols[]{
    "_ZN9deep_gemm5sched31sm120_paged_mqa_logits_metadataILj32ELj128ELj48ELb0EEEvjjbjPKjS3_Pj",
    "_ZN9deep_gemm26sm120_fp8_paged_mqa_logitsILj1ELj32ELj128ELj64ELb1ELb0ELj2ELj3ELj128ELj128ELj256EfEEvjjjPKjPT10_S2_S2_S2_14CUtensorMap_stS5_S5_S5_",
    "_ZN4vllm10persistent22persistent_topk_kernelILi2048ELj4EEEvNS0_20PersistentTopKParamsE",
    "_ZN9deep_gemm26sm120_fp8_paged_mqa_logitsILj2ELj32ELj128ELj64ELb1ELb0ELj2ELj3ELj128ELj128ELj256EfEEvjjjPKjPT10_S2_S2_S2_14CUtensorMap_stS5_S5_S5_",
    "mirage_indexer_metadata",
    "mirage_indexer_canonicalize"};
constexpr std::size_t kScheduleAbi[][2]{{0,4},{4,4},{8,1},{12,4},{16,8},{24,8},{32,8}};
constexpr std::size_t kLogitsAbi[][2]{{0,4},{4,4},{8,4},{16,8},{24,8},{32,8},{40,8},{48,8},
                                    {128,128},{256,128},{384,128},{512,128}};
constexpr std::size_t kTopkAbi[][2]{{0,56}};
constexpr std::size_t kMetadataAbi[][2]{{0,4},{4,4},{8,4},{16,8},{24,8}};
constexpr std::size_t kCanonicalizeAbi[][2]{{0,8}};
struct Layout {
  std::size_t bytes;
  ScalarType dtype;
  std::uint32_t rank;
  std::int64_t shape[4], strides[4];
};
constexpr Layout kInputsC1[]{
    {4096,ScalarType::fp8_e4m3,3,{1,32,128},{4096,128,1}},
    {128,ScalarType::fp32,2,{1,32},{32,1}},
    {16896,ScalarType::uint8,3,{2,64,132},{8448,132,1}}};
constexpr Layout kOutputC1{8192,ScalarType::int32,2,{1,2048},{2048,1}};
constexpr Layout kInputsC2[]{
    {8192,ScalarType::fp8_e4m3,3,{2,32,128},{4096,128,1}},
    {256,ScalarType::fp32,2,{2,32},{32,1}},
    {278784,ScalarType::uint8,3,{33,64,132},{8448,132,1}}};
constexpr Layout kOutputC2{16384,ScalarType::int32,2,{2,2048},{2048,1}};
struct Profile {
  std::size_t token_capacity,position_capacity,workspace_bytes;
  const Layout* inputs;
  const Layout* output;
};
constexpr Profile kProfiles[]{
    {1,128,4608,kInputsC1,&kOutputC1},
    {2,2112,25344,kInputsC2,&kOutputC2}};

bool reject(const char** reason, const char* message) noexcept {
  if (reason) *reason=message;
  return false;
}
bool named(const char* value) noexcept { return value && value[0]!='\0'; }
bool same(const char* value, const char* expected) noexcept {
  return value && std::strcmp(value,expected)==0;
}
bool matches(const RuntimeTensorDescriptorV1& value, const Layout& expected) noexcept {
  if (!named(value.buffer_id) || value.bytes!=expected.bytes || value.dtype!=expected.dtype ||
      value.rank!=expected.rank) return false;
  for (std::size_t axis=0;axis<4;++axis)
    if (value.shape[axis]!=expected.shape[axis] || value.element_strides[axis]!=expected.strides[axis]) return false;
  return true;
}
const Profile* profile(const ResidentNodeDescriptorV1& node) noexcept {
  for (const auto& candidate:kProfiles) {
    bool exact=node.workspace_bytes==candidate.workspace_bytes;
    for (std::size_t index=0;exact && index<3;++index)
      exact=matches(node.inputs[index],candidate.inputs[index]);
    if (exact && matches(node.outputs[0],*candidate.output)) return &candidate;
  }
  return nullptr;
}
std::size_t profile_index(const Profile& value) noexcept { return &value==&kProfiles[0] ? 0 : 1; }
bool validate(const ResidentNodeDescriptorV1* node, const char** reason) noexcept {
  if (reason) *reason=nullptr;
  if (!node || !named(node->operation_id) || !same(node->kernel_id,kKernelIds[0]) ||
      !same(node->target_sm,"sm_121") || node->workspace_alignment!=256)
    return reject(reason,"Indexer selector kernel/target/workspace differs");
  if (!node->inputs || node->input_count!=3 || !node->outputs || node->output_count!=1 ||
      node->resident_operand_count!=0 || node->mutable_state_count!=0)
    return reject(reason,"Indexer selector requires three inputs, one output, no Resident/mutable bindings");
  if (!profile(*node)) return reject(reason,"Indexer selector requires one exact C1/128 or C2/2112 profile");
  return true;
}

struct Instance final {
  const IndexerSelectActivationInput activation;
  CUmodule modules[5]{};
  CUfunction functions[6]{};
  std::uint32_t admitted_profiles{};
  explicit Instance(const IndexerSelectActivationInput& input) : activation(input) {}
  ~Instance() noexcept {
    if (!modules[0] && !modules[1] && !modules[2] && !modules[3] && !modules[4]) return;
    CUcontext current{};
    const auto expected=static_cast<CUcontext>(activation.expected_context);
    const bool push=cuCtxGetCurrent(&current)!=CUDA_SUCCESS || current!=expected;
    // Runtime has drained all submitted streams. Never return after losing a
    // module handle, failing restoration, or releasing the owner too early.
    if (push && cuCtxPushCurrent(expected)!=CUDA_SUCCESS) std::terminate();
    for (int index=4;index>=0;--index)
      if (modules[index] && cuModuleUnload(modules[index])!=CUDA_SUCCESS) std::terminate();
    if (push && (cuCtxPopCurrent(&current)!=CUDA_SUCCESS || current!=expected)) std::terminate();
  }
};

template<std::size_t Count>
bool matches_abi(CUfunction function, const std::size_t (&expected)[Count][2]) noexcept {
  for (std::size_t index=0;index<Count;++index) {
    std::size_t offset{},size{};
    if (cuFuncGetParamInfo(function,index,&offset,&size)!=CUDA_SUCCESS ||
        offset!=expected[index][0] || size!=expected[index][1]) return false;
  }
  // The exact parameter counts are known from the original compiled ABI.
  // Do not issue a deliberate out-of-range query in an accepted native run.
  return true;
}

void* create(const void* opaque, const ResidentNodeDescriptorV1* const* nodes,
             std::size_t count, const char** reason) noexcept {
  if (reason) *reason=nullptr;
  const auto* input=static_cast<const IndexerSelectActivationInput*>(opaque);
  if (!input || !input->expected_context || input->context_owner.use_count()==0 || !nodes || count==0) {
    reject(reason,"Indexer selector requires an owned context and selected descriptors");
    return nullptr;
  }
  for (std::size_t index=0;index<count;++index) if (!validate(nodes[index],reason)) return nullptr;
  CUcontext current{};
  CUdevice device{};
  int major{},minor{},sms{};
  if (cuInit(0)!=CUDA_SUCCESS || cuCtxGetCurrent(&current)!=CUDA_SUCCESS ||
      current!=input->expected_context || cuCtxGetDevice(&device)!=CUDA_SUCCESS ||
      cuDeviceGetAttribute(&major,CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,device)!=CUDA_SUCCESS ||
      cuDeviceGetAttribute(&minor,CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,device)!=CUDA_SUCCESS ||
      cuDeviceGetAttribute(&sms,CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,device)!=CUDA_SUCCESS ||
      major!=12 || minor!=1 || sms!=48) {
    reject(reason,"Indexer selector requires its current owned SM121/48-SM context");
    return nullptr;
  }
  try {
    auto instance=std::make_unique<Instance>(*input);
    for (std::size_t index=0;index<count;++index) {
      const auto* selected=profile(*nodes[index]);
      instance->admitted_profiles|=std::uint32_t{1}<<profile_index(*selected);
    }
    const void* images[]{std::data(embedded::selector_schedule_cubin),
                         std::data(embedded::selector_logits_cubin),std::data(embedded::selector_topk_cubin),
                         std::data(embedded::selector_logits_m2_cubin),std::data(embedded::selector_metadata_cubin)};
    constexpr std::size_t starts[]{0,1,2,3,4},counts[]{1,1,1,1,2};
    const std::size_t module_count=(instance->admitted_profiles&2U) ? 5 : 3;
    for (std::size_t module=0;module<module_count;++module) {
      if (cuModuleLoadData(&instance->modules[module],images[module])!=CUDA_SUCCESS || !instance->modules[module]) {
        reject(reason,"Indexer selector module load failed");
        return nullptr;
      }
      for (std::size_t offset=0;offset<counts[module];++offset) {
        const auto function=starts[module]+offset;
        CUmodule actual_owner{};
        if (cuModuleGetFunction(&instance->functions[function],instance->modules[module],kSymbols[function])!=CUDA_SUCCESS ||
            !instance->functions[function] ||
            cuFuncGetModule(&actual_owner,instance->functions[function])!=CUDA_SUCCESS ||
            actual_owner!=instance->modules[module]) {
          reject(reason,"Indexer selector function is not owned by its explicitly loaded module");
          return nullptr;
        }
        const bool abi=function==0 ? matches_abi(instance->functions[function],kScheduleAbi) :
            (function==1 || function==3) ? matches_abi(instance->functions[function],kLogitsAbi) :
            function==2 ? matches_abi(instance->functions[function],kTopkAbi) :
            function==4 ? matches_abi(instance->functions[function],kMetadataAbi) :
                          matches_abi(instance->functions[function],kCanonicalizeAbi);
        if (!abi || cuFuncLoad(instance->functions[function])!=CUDA_SUCCESS) {
          reject(reason,"Indexer selector compiled ABI or function preload differs");
          return nullptr;
        }
      }
    }
    if (cuFuncSetAttribute(instance->functions[1],CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,68612)!=CUDA_SUCCESS ||
        cuFuncSetAttribute(instance->functions[2],CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,35968)!=CUDA_SUCCESS ||
        ((instance->admitted_profiles&2U) &&
         cuFuncSetAttribute(instance->functions[3],CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,76804)!=CUDA_SUCCESS)) {
      reject(reason,"Indexer selector dynamic shared-memory preparation failed");
      return nullptr;
    }
    return instance.release();
  } catch (const std::bad_alloc&) {
    reject(reason,"Indexer selector activation allocation failed");
    return nullptr;
  }
}
void destroy(void* instance) noexcept { delete static_cast<Instance*>(instance); }

struct WorkspaceLayout {
  std::size_t logits,row_state,schedule,length,table;
};
constexpr WorkspaceLayout kWorkspaceC1{0,1024,4112,4504,4508};
constexpr WorkspaceLayout kWorkspaceC2{0,18432,24608,25000,25008};
static_assert(kWorkspaceC1.row_state+3088==kWorkspaceC1.schedule &&
              kWorkspaceC1.schedule+392==kWorkspaceC1.length &&
              kWorkspaceC1.length+4==kWorkspaceC1.table && kWorkspaceC1.table+8+92==4608);
static_assert(kWorkspaceC2.row_state+6176==kWorkspaceC2.schedule &&
              kWorkspaceC2.schedule+392==kWorkspaceC2.length &&
              kWorkspaceC2.length+8==kWorkspaceC2.table && kWorkspaceC2.table+132+204==25344);
static_assert(kWorkspaceC1.schedule%8==0 && kWorkspaceC1.length%4==0 && kWorkspaceC1.table%4==0);
static_assert(kWorkspaceC2.schedule%8==0 && kWorkspaceC2.length%4==0 && kWorkspaceC2.table%4==0);
static_assert(sizeof(CUtensorMap)==128 && alignof(CUtensorMap)==128 && sizeof(bool)==1);
struct TopkParameters {
  CUdeviceptr input,output,lengths,row_states;
  std::uint32_t num_rows,stride,top_k,chunk_size,ctas_per_group,max_seq_len;
};
static_assert(sizeof(CUdeviceptr)==8 && sizeof(TopkParameters)==56 && alignof(TopkParameters)==8);
static_assert(offsetof(TopkParameters,input)==0 && offsetof(TopkParameters,output)==8 &&
              offsetof(TopkParameters,lengths)==16 && offsetof(TopkParameters,row_states)==24 &&
              offsetof(TopkParameters,num_rows)==32 && offsetof(TopkParameters,stride)==36 &&
              offsetof(TopkParameters,top_k)==40 && offsetof(TopkParameters,chunk_size)==44 &&
              offsetof(TopkParameters,ctas_per_group)==48 && offsetof(TopkParameters,max_seq_len)==52);

bool encode(CUtensorMap& map,const void* pointer,CUtensorMapDataType type,unsigned rank,
            std::array<cuuint64_t,3> dimensions,std::array<cuuint64_t,2> strides,
            std::array<cuuint32_t,3> box,CUtensorMapSwizzle swizzle) noexcept {
  constexpr cuuint32_t element_strides[]{1,1,1};
  return cuTensorMapEncodeTiled(&map,type,rank,const_cast<void*>(pointer),dimensions.data(),strides.data(),
      box.data(),element_strides,CU_TENSOR_MAP_INTERLEAVE_NONE,swizzle,CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE)==CUDA_SUCCESS;
}

std::int32_t launch(void* opaque,const ResidentLaunchV1* request) noexcept {
  constexpr auto invalid=static_cast<std::int32_t>(KernelStatusV1::invalid_launch);
  constexpr auto failure=static_cast<std::int32_t>(KernelStatusV1::launch_failure);
  const auto* instance=static_cast<const Instance*>(opaque);
  if (!instance || !request || !request->descriptor) return invalid;
  if (!validate(request->descriptor,nullptr)) return static_cast<std::int32_t>(KernelStatusV1::incompatible_descriptor);
  const auto* physical=profile(*request->descriptor);
  if ((instance->admitted_profiles&(std::uint32_t{1}<<profile_index(*physical)))==0)
    return static_cast<std::int32_t>(KernelStatusV1::incompatible_descriptor);
  if (request->tokens==0 || request->tokens>physical->token_capacity ||
      request->position>=physical->position_capacity ||
      request->tokens>physical->position_capacity-request->position ||
      !request->inputs || !request->outputs || reinterpret_cast<std::uintptr_t>(request->stream)<=2) return invalid;
  const void* pointers[]{request->inputs[0],request->inputs[1],request->inputs[2],request->outputs[0],request->workspace};
  const std::size_t bytes[]{physical->inputs[0].bytes,physical->inputs[1].bytes,physical->inputs[2].bytes,
                            physical->output->bytes,physical->workspace_bytes};
  for (std::size_t index=0;index<5;++index) {
    const auto begin=reinterpret_cast<std::uintptr_t>(pointers[index]);
    const auto alignment=index==4 ? 256U : 16U;
    if (!begin || begin%alignment!=0 || begin>std::numeric_limits<std::uintptr_t>::max()-bytes[index]) return invalid;
  }
  for (std::size_t left=0;left<5;++left) {
    for (std::size_t right=left+1;right<5;++right) {
      const auto first=reinterpret_cast<std::uintptr_t>(pointers[left]);
      const auto second=reinterpret_cast<std::uintptr_t>(pointers[right]);
      if (first<second+bytes[right] && second<first+bytes[left]) return invalid;
    }
  }
  CUcontext current{};
  if (cuCtxGetCurrent(&current)!=CUDA_SUCCESS || current!=instance->activation.expected_context) return failure;

  const auto& layout=physical==&kProfiles[0] ? kWorkspaceC1 : kWorkspaceC2;
  const auto workspace=reinterpret_cast<std::uintptr_t>(request->workspace);
  CUdeviceptr logits=workspace+layout.logits, row_state=workspace+layout.row_state;
  CUdeviceptr schedule=workspace+layout.schedule, length=workspace+layout.length, table=workspace+layout.table;
  CUdeviceptr output=reinterpret_cast<std::uintptr_t>(request->outputs[0]);
  const auto cache=reinterpret_cast<std::uintptr_t>(request->inputs[2]);
  CUtensorMap maps[4]{};
  // The U8 cache descriptor is an opaque page envelope, not 132-byte
  // interleaved rows: each 8448-byte page has 8192 key bytes then 256 scale bytes.
  // Prepare every by-value map before the first device write/submission.
  const auto tokens=static_cast<std::uint32_t>(request->tokens);
  const auto pages=static_cast<std::uint32_t>(physical->position_capacity/64);
  if (!encode(maps[0],request->inputs[0],CU_TENSOR_MAP_DATA_TYPE_UINT8,2,
              {128,32U*tokens,0},{128,0},{128,32U*tokens,0},CU_TENSOR_MAP_SWIZZLE_128B) ||
      !encode(maps[1],request->inputs[2],CU_TENSOR_MAP_DATA_TYPE_UINT8,3,
              {128,64,pages},{128,8448},{128,64,1},CU_TENSOR_MAP_SWIZZLE_128B) ||
      !encode(maps[2],reinterpret_cast<const void*>(cache+8192),CU_TENSOR_MAP_DATA_TYPE_FLOAT32,2,
              {64,pages,0},{8448,0},{64,1,0},CU_TENSOR_MAP_SWIZZLE_NONE) ||
      !encode(maps[3],request->inputs[1],CU_TENSOR_MAP_DATA_TYPE_FLOAT32,2,
              {32,tokens,0},{128,0},{32,tokens,0},CU_TENSOR_MAP_SWIZZLE_NONE)) return failure;

  const auto stream=static_cast<CUstream>(request->stream);
  if (physical==&kProfiles[1]) {
    const auto position=static_cast<std::uint32_t>(request->position);
    void* metadata_arguments[]{const_cast<std::uint32_t*>(&position),const_cast<std::uint32_t*>(&tokens),
                               const_cast<std::uint32_t*>(&pages),&length,&table};
    if (cuLaunchKernel(instance->functions[4],1,1,1,64,1,1,0,stream,metadata_arguments,nullptr)!=CUDA_SUCCESS ||
        cuMemsetD8Async(output,0xff,tokens*8192U,stream)!=CUDA_SUCCESS ||
        cuMemsetD8Async(row_state,0,tokens*3088U,stream)!=CUDA_SUCCESS) return failure;

    std::uint32_t batch=1,next=tokens,atoms=1,stride=2304,block_stride=33;
    bool lengths_2d=true;
    CUdeviceptr no_indices{};
    void* schedule_arguments[]{&batch,&next,&lengths_2d,&atoms,&length,&no_indices,&schedule};
    if (cuLaunchKernel(instance->functions[0],1,1,1,32,1,1,128,stream,schedule_arguments,nullptr)!=CUDA_SUCCESS)
      return failure;
    void* logits_arguments[]{&batch,&stride,&block_stride,&length,&logits,&table,&no_indices,&schedule,
                             &maps[0],&maps[1],&maps[2],&maps[3]};
    const std::size_t logits_function=tokens==1 ? 1 : 3;
    const unsigned logits_smem=tokens==1 ? 68612 : 76804;
    if (cuLaunchKernel(instance->functions[logits_function],48,1,1,384,1,1,logits_smem,stream,
                       logits_arguments,nullptr)!=CUDA_SUCCESS) return failure;
    TopkParameters parameters{logits,output,length,row_state,tokens,2304,2048,2304,1,2112};
    void* topk_arguments[]{&parameters};
    if (cuLaunchKernel(instance->functions[2],tokens,1,1,1024,1,1,35968,stream,
                       topk_arguments,nullptr)!=CUDA_SUCCESS) return failure;
    void* canonicalize_arguments[]{&output};
    if (cuLaunchKernel(instance->functions[5],tokens,1,1,256,1,1,0,stream,
                       canonicalize_arguments,nullptr)!=CUDA_SUCCESS) return failure;
    return static_cast<std::int32_t>(KernelStatusV1::success);
  }

  // One full-indexer query over the complete causal prefix in linear pages
  // [0,1]. The admitted position is <128, so this conversion/addition is bounded.
  // No cache values or device-selected IDs are read back to CPU.
  const auto context_length=static_cast<std::uint32_t>(request->position)+1U;
  // D32 counts are words; D8 counts are bytes. The final 92 bytes stay untouched.
  if (cuMemsetD32Async(length,context_length,1,stream)!=CUDA_SUCCESS ||
      cuMemsetD32Async(table,0,1,stream)!=CUDA_SUCCESS ||
      cuMemsetD32Async(table+4,1,1,stream)!=CUDA_SUCCESS ||
      cuMemsetD8Async(output,0xff,8192,stream)!=CUDA_SUCCESS ||
      cuMemsetD8Async(row_state,0,3088,stream)!=CUDA_SUCCESS) return failure;

  std::uint32_t batch=1,next=1,atoms=1,stride=256,block_stride=2;
  bool lengths_2d=true;
  CUdeviceptr no_indices{};
  void* schedule_arguments[]{&batch,&next,&lengths_2d,&atoms,&length,&no_indices,&schedule};
  if (cuLaunchKernel(instance->functions[0],1,1,1,32,1,1,128,stream,schedule_arguments,nullptr)!=CUDA_SUCCESS)
    return failure;
  // Input weights already include q_scale and both upstream attention scales.
  // Do not apply an additional scale or replace this computed logits buffer.
  void* logits_arguments[]{&batch,&stride,&block_stride,&length,&logits,&table,&no_indices,&schedule,
                           &maps[0],&maps[1],&maps[2],&maps[3]};
  if (cuLaunchKernel(instance->functions[1],48,1,1,384,1,1,68612,stream,logits_arguments,nullptr)!=CUDA_SUCCESS)
    return failure;
  TopkParameters parameters{logits,output,length,row_state,1,256,2048,256,1,128};
  void* topk_arguments[]{&parameters};
  if (cuLaunchKernel(instance->functions[2],1,1,1,1024,1,1,35968,stream,topk_arguments,nullptr)!=CUDA_SUCCESS)
    return failure;
  return static_cast<std::int32_t>(KernelStatusV1::success);
}
}  // namespace

const ResidentKernelPluginV1& indexer_select_plugin() noexcept {
  static const ResidentKernelPluginV1 plugin{
      kernel_plugin_abi_v1,"mirage.glm_moe_dsa.resident_indexer_select.aot.v1",
      kKernelIds,1,&validate,&create,&destroy,&launch};
  return plugin;
}
}  // namespace mirage::backends::glm_moe_dsa_resident
