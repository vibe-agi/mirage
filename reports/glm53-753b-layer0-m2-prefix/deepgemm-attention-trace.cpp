// Offline, one schedule + M2 logits call. No CUDA API runs inside a CUPTI callback.
#include <cupti.h>  // Includes generated_cuda_meta.h exactly once in the real SDK.
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <atomic>
#include <cinttypes>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <thread>

static_assert(CUPTI_API_VERSION == 130001 && sizeof(CUtensorMap) == 128 &&
              sizeof(CUlaunchAttributeValue) == 64, "Reviewed CUDA-13/CUPTI SDK required");
namespace {
constexpr const char* names[]{
    "_ZN9deep_gemm5sched31sm120_paged_mqa_logits_metadataILj32ELj128ELj48ELb0EEEvjjbjPKjS3_Pj",
    "_ZN9deep_gemm26sm120_fp8_paged_mqa_logitsILj2ELj32ELj128ELj64ELb1ELb0ELj2ELj3ELj128ELj128ELj256EfEEvjjjPKjPT10_S2_S2_S2_14CUtensorMap_stS5_S5_S5_"};
constexpr std::size_t abi[2][12][2]{
    {{0,4},{4,4},{8,1},{12,4},{16,8},{24,8},{32,8}},
    {{0,4},{4,4},{8,4},{16,8},{24,8},{32,8},{40,8},{48,8},
     {128,128},{256,128},{384,128},{512,128}}};
constexpr unsigned counts[]{7, 12};
constexpr unsigned apis[]{CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx,
                          CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx_ptsz,
                          CUPTI_DRIVER_TRACE_CBID_cuTensorMapEncodeTiled};
struct Launch { CUfunction function{}; unsigned block[3]{}, shared{}; };
struct Map { unsigned char bytes[128]{}; bool valid{}; };
struct Pending {
  bool open{}, valid{}, tma{};
  unsigned api{}, correlation{}, slot{};
  CUcontext context{};
  CUtensorMap* output{};
};
struct State {
  std::mutex mutex;
  std::atomic<bool> active{}, callback_failed{};
  bool started{};
  std::thread::id owner;
  std::FILE* file{};
  int directory{-1};
  CUpti_SubscriberHandle subscriber{};
  unsigned callbacks{}, launches{}, maps{}, successful_launches{}, successful_maps{}, errors{};
  Pending pending;
  Launch launch[2];
  Map map[4];
} state;

template<class T> std::uintptr_t address(T* value) { return reinterpret_cast<std::uintptr_t>(value); }
void error(const char* reason) {
  if (state.errors == 17) return;
  if (++state.errors <= 16)
    std::fprintf(state.file, "{\"event\":\"error\",\"reason\":\"%s\"}\n", reason);
}
void hex(const void* pointer, std::size_t bytes) {
  const auto* raw = static_cast<const unsigned char*>(pointer);
  for (std::size_t i = 0; i < bytes; ++i) std::fprintf(state.file, "%02x", raw[i]);
}
template<class T> void numbers(const T* values, std::size_t count) {
  std::fputc('[', state.file);
  for (std::size_t i = 0; i < count; ++i)
    std::fprintf(state.file, "%s%" PRIu64, i ? "," : "", static_cast<std::uint64_t>(values[i]));
  std::fputc(']', state.file);
}

template<class Params> void launch_enter(const Params& p, const CUpti_CallbackData& data) {
  const unsigned slot = state.launches++;
  state.pending.slot = slot;
  if (slot >= 2 || !data.symbolName || std::strcmp(data.symbolName, names[slot]) != 0 ||
      !p.f || !p.config || !p.kernelParams || p.extra) {
    error("launch order, exact entry or argument form differs"); return;
  }
  const auto& c = *p.config;
  const std::uint64_t threads = std::uint64_t(c.blockDimX) * c.blockDimY;
  if (!c.gridDimX || !c.gridDimY || !c.gridDimZ || !c.blockDimX || !c.blockDimY || !c.blockDimZ ||
      c.blockDimX > 1024 || c.blockDimY > 1024 || c.blockDimZ > 1024 || threads * c.blockDimZ > 1024 ||
      c.numAttrs > 16 || (c.numAttrs && !c.attrs)) {
    error("launch geometry or attribute list exceeds bounds"); return;
  }
  for (unsigned i = 0; i < counts[slot]; ++i)
    if (!p.kernelParams[i]) { error("null known kernel parameter"); return; }
  unsigned matches[4]{};
  if (slot == 1) {
    for (unsigned i = 0; i < 4; ++i) {
      unsigned found = 0;
      for (unsigned j = 0; j < 4; ++j)
        if (state.map[j].valid && std::memcmp(p.kernelParams[8 + i], state.map[j].bytes, 128) == 0) {
          matches[i] = j; ++found;
        }
      if (found != 1) { error("launch tensor map lacks one exact successful encode match"); return; }
    }
  }
  state.launch[slot] = {p.f, {c.blockDimX, c.blockDimY, c.blockDimZ}, c.sharedMemBytes};
  state.pending.valid = true;
  std::fprintf(state.file,
      "{\"event\":\"launch_enter\",\"index\":%u,\"cbid\":%u,\"correlation\":%u,"
      "\"entry\":\"%s\",\"function\":\"%" PRIxPTR "\",\"context\":\"%" PRIxPTR
      "\",\"stream\":\"%" PRIxPTR "\",\"grid\":[%u,%u,%u],\"block\":[%u,%u,%u],"
      "\"shared_bytes\":%u,\"attributes\":[",
      slot, state.pending.api, data.correlationId, names[slot], address(p.f), address(data.context),
      address(c.hStream), c.gridDimX, c.gridDimY, c.gridDimZ, c.blockDimX, c.blockDimY, c.blockDimZ, c.sharedMemBytes);
  for (unsigned i = 0; i < c.numAttrs; ++i) {
    std::fprintf(state.file, "%s{\"id\":%d,\"value_hex\":\"", i ? "," : "", static_cast<int>(c.attrs[i].id));
    hex(&c.attrs[i].value, sizeof(c.attrs[i].value));
    std::fputs("\"}", state.file);
  }
  std::fputs("],\"parameters\":[", state.file);
  for (unsigned i = 0; i < counts[slot]; ++i) {
    std::fprintf(state.file, "%s{\"index\":%u,\"offset\":%zu,\"size\":%zu,\"hex\":\"",
                 i ? "," : "", i, abi[slot][i][0], abi[slot][i][1]);
    hex(p.kernelParams[i], abi[slot][i][1]);
    std::fputc('"', state.file);
    if (slot == 1 && i >= 8) std::fprintf(state.file, ",\"encode_index\":%u", matches[i - 8]);
    std::fputc('}', state.file);
  }
  std::fputs("]}\n", state.file);
}

void tma_enter(const cuTensorMapEncodeTiled_params& p) {
  const unsigned slot = state.maps++;
  state.pending.slot = slot;
  if (slot >= 4 || !p.tensorMap || !p.globalAddress || p.tensorRank < 1 || p.tensorRank > 5 ||
      !p.globalDim || !p.boxDim || !p.elementStrides || (p.tensorRank > 1 && !p.globalStrides)) {
    error("tensor map metadata exceeds four maps or rank/pointer bounds"); return;
  }
  state.pending.output = p.tensorMap;
  state.pending.valid = true;
  std::fprintf(state.file,
      "{\"event\":\"tma_enter\",\"index\":%u,\"cbid\":%u,\"correlation\":%u,"
      "\"output\":\"%" PRIxPTR "\",\"global_address\":\"%" PRIxPTR
      "\",\"data_type\":%d,\"rank\":%u,\"global_dim\":",
      slot, state.pending.api, state.pending.correlation, address(p.tensorMap), address(p.globalAddress),
      static_cast<int>(p.tensorDataType), p.tensorRank);
  numbers(p.globalDim, p.tensorRank);
  std::fputs(",\"global_strides\":", state.file); numbers(p.globalStrides, p.tensorRank - 1);
  std::fputs(",\"box_dim\":", state.file); numbers(p.boxDim, p.tensorRank);
  std::fputs(",\"element_strides\":", state.file); numbers(p.elementStrides, p.tensorRank);
  std::fprintf(state.file, ",\"interleave\":%d,\"swizzle\":%d,\"l2_promotion\":%d,\"oob_fill\":%d}\n",
      static_cast<int>(p.interleave), static_cast<int>(p.swizzle),
      static_cast<int>(p.l2Promotion), static_cast<int>(p.oobFill));
}

void CUPTIAPI callback(void*, CUpti_CallbackDomain domain, CUpti_CallbackId id, const void* raw) noexcept {
  if (!state.active.load()) return;
  try {
    std::lock_guard<std::mutex> lock(state.mutex);
    if (!state.active.load()) return;
    if (state.callbacks == 32) { error("callback count exceeds finite window"); return; }
    ++state.callbacks;
    if (std::this_thread::get_id() != state.owner || domain != CUPTI_CB_DOMAIN_DRIVER_API || !raw ||
        (id != apis[0] && id != apis[1] && id != apis[2])) {
      error("unexpected callback thread, domain or ID"); return;
    }
    const auto& data = *static_cast<const CUpti_CallbackData*>(raw);
    if (!data.functionParams) { error("null generated API parameters"); return; }
    if (data.callbackSite == CUPTI_API_ENTER) {
      if (state.pending.open) { error("nested original API call"); return; }
      state.pending = {true, false, id == apis[2], id, data.correlationId, 0, data.context, nullptr};
      if (id == apis[2]) tma_enter(*static_cast<const cuTensorMapEncodeTiled_params*>(data.functionParams));
      else if (id == apis[0]) launch_enter(*static_cast<const cuLaunchKernelEx_params*>(data.functionParams), data);
      else launch_enter(*static_cast<const cuLaunchKernelEx_ptsz_params*>(data.functionParams), data);
    } else if (data.callbackSite == CUPTI_API_EXIT) {
      const auto p = state.pending;
      if (!p.open || p.api != id || p.correlation != data.correlationId || p.context != data.context ||
          !data.functionReturnValue) { error("unpaired driver EXIT"); return; }
      state.pending.open = false;
      const auto status = *static_cast<const CUresult*>(data.functionReturnValue);
      if (status != CUDA_SUCCESS) error("original driver API returned failure");
      if (p.valid && status == CUDA_SUCCESS) {
        if (p.tma) {
          std::memcpy(state.map[p.slot].bytes, p.output, 128);
          state.map[p.slot].valid = true; ++state.successful_maps;
        } else ++state.successful_launches;
      }
      std::fprintf(state.file, "{\"event\":\"%s_exit\",\"index\":%u,\"cbid\":%u,"
          "\"correlation\":%u,\"status\":%d", p.tma ? "tma" : "launch", p.slot, id, data.correlationId,
          static_cast<int>(status));
      if (p.tma && p.valid && status == CUDA_SUCCESS) {
        std::fputs(",\"hex\":\"", state.file); hex(state.map[p.slot].bytes, 128); std::fputc('"', state.file);
      }
      std::fputs("}\n", state.file);
    } else error("unknown callback site");
  } catch (...) { state.callback_failed.store(true); }
}

void verify_function(unsigned slot) {
  const auto function = state.launch[slot].function;
  const char* name{};
  if (!function || cuFuncGetName(&name, function) != CUDA_SUCCESS || !name || std::strcmp(name, names[slot])) {
    error("post-window CUfunction name differs"); return;
  }
  // The pinned exact entries have known arity. Never probe ordinal 7 or 12.
  for (unsigned i = 0; i < counts[slot]; ++i) {
    std::size_t offset{}, size{};
    const auto status = cuFuncGetParamInfo(function, i, &offset, &size);
    std::fprintf(state.file, "{\"event\":\"abi_query\",\"launch\":%u,\"index\":%u,"
        "\"offset\":%zu,\"size\":%zu,\"status\":%d}\n", slot, i, offset, size, static_cast<int>(status));
    if (status != CUDA_SUCCESS || offset != abi[slot][i][0] || size != abi[slot][i][1]) {
      error("post-window compiled ABI differs"); return;
    }
  }
  constexpr CUfunction_attribute attributes[]{CU_FUNC_ATTRIBUTE_BINARY_VERSION, CU_FUNC_ATTRIBUTE_PTX_VERSION,
      CU_FUNC_ATTRIBUTE_NUM_REGS, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES,
      CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES};
  constexpr const char* labels[]{"binary_version", "ptx_version", "registers", "static_shared_bytes",
                                "max_threads_per_block", "max_dynamic_shared_bytes"};
  for (unsigned i = 0; i < 6; ++i) {
    int value{};
    const auto status = cuFuncGetAttribute(&value, attributes[i], function);
    std::fprintf(state.file, "{\"event\":\"attribute_query\",\"launch\":%u,\"attribute\":\"%s\","
        "\"value\":%d,\"status\":%d}\n", slot, labels[i], value, static_cast<int>(status));
    if (status != CUDA_SUCCESS || value < 0) { error("compiled function attribute query failed"); return; }
    const auto& l = state.launch[slot];
    if ((i == 4 && std::uint64_t(l.block[0]) * l.block[1] * l.block[2] > static_cast<unsigned>(value)) ||
        (i == 5 && l.shared > static_cast<unsigned>(value))) error("launch exceeds compiled attributes");
  }
}
}  // namespace

extern "C" int mirage_deepgemm_attention_end() {
  if (!state.file || std::this_thread::get_id() != state.owner) return -1;
  state.active.store(false);
  const auto unsubscribed = state.subscriber ? cuptiUnsubscribe(state.subscriber) : CUPTI_SUCCESS;
  state.subscriber = nullptr;
  std::lock_guard<std::mutex> lock(state.mutex);
  if (state.pending.open || state.callback_failed.load() || state.launches != 2 || state.maps != 4 ||
      state.successful_launches != 2 || state.successful_maps != 4)
    error("incomplete two-launch/four-map window");
  if (unsubscribed != CUPTI_SUCCESS) error("CUPTI unsubscribe failed");
  for (unsigned i = 0; i < 2; ++i) if (state.launch[i].function) verify_function(i);
  std::fprintf(state.file, "{\"event\":\"end\",\"launches\":%u,\"maps\":%u,\"errors\":%u,"
      "\"unsubscribe_status\":%d}\n", state.launches, state.maps, state.errors, static_cast<int>(unsubscribed));
  bool ok = state.errors == 0 && !std::ferror(state.file);
  if (std::fflush(state.file) != 0 || ::fsync(::fileno(state.file)) != 0) ok = false;
  if (std::fclose(state.file) != 0) ok = false;
  state.file = nullptr;
  if (::fsync(state.directory) != 0) ok = false;
  if (::close(state.directory) != 0) ok = false;
  state.directory = -1;
  return ok ? 0 : -1;
}

extern "C" int mirage_deepgemm_attention_begin(const char* directory) {
  if (state.started || !directory || directory[0] != '/' || ::strnlen(directory, 4097) > 4096) return -1;
  const int parent = ::open(directory, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC);
  if (parent < 0) return -1;
  struct stat info{};
  if (::fstat(parent, &info) != 0 || (info.st_mode & 077) || info.st_uid != ::getuid()) {
    ::close(parent); return -1;
  }
  const int fd = ::openat(parent, "trace.jsonl", O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
  if (fd < 0) { ::close(parent); return -1; }
  state.file = ::fdopen(fd, "wb");
  if (!state.file) { ::close(fd); ::close(parent); return -1; }
  state.started = true; state.directory = parent; state.owner = std::this_thread::get_id();
  std::fprintf(state.file, "{\"event\":\"begin\",\"schema_version\":1,\"cupti_api_version\":%u}\n",
               static_cast<unsigned>(CUPTI_API_VERSION));
  state.active.store(true);
  std::uint32_t version{};
  bool ok = cuptiGetVersion(&version) == CUPTI_SUCCESS && version == CUPTI_API_VERSION;
  if (ok) ok = cuptiSubscribe(&state.subscriber, callback, nullptr) == CUPTI_SUCCESS;
  for (auto id : apis)
    if (ok) ok = cuptiEnableCallback(1, state.subscriber, CUPTI_CB_DOMAIN_DRIVER_API, id) == CUPTI_SUCCESS;
  if (!ok) { error("CUPTI version/subscription failed"); mirage_deepgemm_attention_end(); return -1; }
  return 0;
}
