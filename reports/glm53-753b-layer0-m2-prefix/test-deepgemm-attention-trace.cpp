// Host protocol only: unchanged observer.cpp, fake external CUDA/CUPTI boundary.
#include <cupti.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <set>
#include <string>

extern "C" int mirage_deepgemm_attention_begin(const char*);
extern "C" int mirage_deepgemm_attention_end();
namespace {
constexpr const char* names[]{
    "_ZN9deep_gemm5sched31sm120_paged_mqa_logits_metadataILj32ELj128ELj48ELb0EEEvjjbjPKjS3_Pj",
    "_ZN9deep_gemm26sm120_fp8_paged_mqa_logitsILj2ELj32ELj128ELj64ELb1ELb0ELj2ELj3ELj128ELj128ELj256EfEEvjjjPKjPT10_S2_S2_S2_14CUtensorMap_stS5_S5_S5_"};
constexpr std::size_t offsets[2][12]{{0,4,8,12,16,24,32},{0,4,8,16,24,32,40,48,128,256,384,512}};
constexpr std::size_t sizes[2][12]{{4,4,1,4,8,8,8},{4,4,4,8,8,8,8,8,128,128,128,128}};
int function_tags[2]{}, context_tag{}, stream_tag{};
CUpti_CallbackFunc callback{};
void* callback_user{};
unsigned inside_callback{}, correlation{}, original_calls{}, unsubscribes{}, queries[2]{}, attributes[2]{};
std::set<unsigned> enabled;
std::string mode;

void check(bool value, const char* message) {
  if (!value) { std::fprintf(stderr, "%s: %s\n", mode.c_str(), message); std::exit(1); }
}
CUfunction function(unsigned slot) { return reinterpret_cast<CUfunction>(&function_tags[slot]); }
unsigned slot_of(CUfunction value) {
  check(!inside_callback, "CUDA query inside CUPTI callback");
  check(value == function(0) || value == function(1), "wrong CUfunction query");
  return value == function(1);
}
std::set<int> descriptors() {
  std::set<int> result;
  for (int fd = 0; fd < 256; ++fd) if (::fcntl(fd, F_GETFD) != -1) result.insert(fd);
  return result;
}
void emit(unsigned id, const CUpti_CallbackData& data) {
  check(enabled.count(id) == 1, "driver callback was not enabled");
  ++inside_callback;
  callback(callback_user, CUPTI_CB_DOMAIN_DRIVER_API, id, &data);
  --inside_callback;
}
template<class Params, class Operation>
CUresult driver(unsigned id, const char* symbol, const Params& params, CUresult status, Operation operation) {
  check(!inside_callback, "original API called recursively");
  const auto before = params;
  std::uint64_t correlation_data{};
  CUpti_CallbackData data{CUPTI_API_ENTER, "fake_driver", &params, nullptr, symbol,
      reinterpret_cast<CUcontext>(&context_tag), 1, &correlation_data, ++correlation};
  emit(id, data);
  check(std::memcmp(&params, &before, sizeof(params)) == 0, "ENTER modified original parameters");
  ++original_calls;
  if (status == CUDA_SUCCESS) operation();
  CUresult returned = status;
  data.callbackSite = CUPTI_API_EXIT;
  data.functionReturnValue = &returned;
  if (mode == "wrong-correlation" && symbol == names[1]) ++data.correlationId;
  if (!(mode == "missing-exit" && symbol == names[1])) emit(id, data);
  check(returned == status && std::memcmp(&params, &before, sizeof(params)) == 0,
        "EXIT modified original parameters or return");
  return returned;
}

void exercise(const std::string& directory) {
  const auto initial_fds = descriptors();
  const auto output = directory + "/trace.jsonl";
  if (mode == "existing-file") {
    const int fd = ::open(output.c_str(), O_WRONLY | O_CREAT | O_EXCL, 0600);
    check(fd >= 0 && ::close(fd) == 0, "prepare existing output");
  }
  if (mode == "symlink-file") check(::symlink("/dev/null", output.c_str()) == 0, "prepare output symlink");
  if (mode == "public-directory") check(::chmod(directory.c_str(), 0755) == 0, "prepare nonprivate directory");
  const auto begun = mirage_deepgemm_attention_begin(directory.c_str());
  if (mode == "subscribe-fail" || mode == "enable-fail" || mode == "version-fail" ||
      mode == "existing-file" || mode == "symlink-file" || mode == "public-directory") {
    check(begun != 0 && mirage_deepgemm_attention_end() != 0, "invalid begin accepted");
    check(descriptors() == initial_fds && !original_calls, "failed begin leaked FD or called provider");
    return;
  }
  check(begun == 0 && enabled.size() == 3, "finite subscription failed");
  check(mirage_deepgemm_attention_begin(directory.c_str()) != 0, "second begin accepted");
  std::array<std::array<unsigned char, 16>, 8> scalars{};
  for (unsigned i = 0; i < scalars.size(); ++i) scalars[i].fill(0x20 + i);
  const auto original_scalars = scalars;
  void* schedule_args[7];
  for (unsigned i = 0; i < 7; ++i) schedule_args[i] = scalars[i].data();
  void* original_schedule_args[7];
  std::memcpy(original_schedule_args, schedule_args, sizeof(schedule_args));
  CUlaunchAttribute attrs[2]{};
  attrs[0].id = CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION;
  attrs[0].value.clusterDim = {1, 1, 1};
  attrs[1].id = CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION;
  attrs[1].value.programmaticStreamSerializationAllowed = 0;
  CUlaunchConfig config{3, 2, 1, 128, 3, 1, 68612, reinterpret_cast<CUstream>(&stream_tag), attrs, 2};
  const auto original_config = config;
  const auto original_attrs = std::array<CUlaunchAttribute, 2>{attrs[0], attrs[1]};
  const cuLaunchKernelEx_params schedule{&config, function(0), schedule_args, nullptr};
  check(driver(652, names[0], schedule, CUDA_SUCCESS, [] {}) == CUDA_SUCCESS, "schedule return changed");
  CUtensorMap maps[4]{}, launch_maps[4]{};
  for (unsigned i = 0; i < 4; ++i) {
    cuuint64_t dims[]{128, 4096, 2, 3, 4}, strides[]{128, 524288, 1048576, 3145728};
    cuuint32_t box[]{64, 1, 1, 1, 1}, elements[]{1, 1, 1, 1, 1};
    cuTensorMapEncodeTiled_params p{&maps[i], 0, i + 1, scalars[i].data(), dims, strides, box, elements, 0, 3, 2, 0};
    const bool failed = mode == "tma-error" && i == 0;
    if (failed) p.tensorMap = reinterpret_cast<CUtensorMap*>(1);  // Must never be read on failed EXIT.
    if (mode == "tma-rank" && i == 0) { p.tensorRank = 6; p.globalDim = nullptr; }
    const auto status = failed ? CUDA_ERROR_INVALID_VALUE : CUDA_SUCCESS;
    check(driver(697, nullptr, p, status, [&] { std::memset(&maps[i], 0x11 + i, 128); }) == status,
          "TMA original return changed");
    std::memcpy(&launch_maps[i], &maps[i], 128);
    std::memset(&maps[i], 0xa5, 128);  // Callback-owned output lifetime ends here.
  }
  void* logits_args[12];
  for (unsigned i = 0; i < 8; ++i) logits_args[i] = scalars[i].data();
  for (unsigned i = 0; i < 4; ++i) logits_args[8 + i] = &launch_maps[i];
  void* original_logits_args[12];
  std::memcpy(original_logits_args, logits_args, sizeof(logits_args));
  if (mode == "tma-mismatch") std::memset(&launch_maps[2], 0xcc, 128);
  if (mode == "too-many-attrs") { config.numAttrs = 17; config.attrs = nullptr; }
  const char* name = mode == "unknown-name" ? "wrong_or_M1_entry" : names[1];
  void** args = mode == "unknown-name" ? reinterpret_cast<void**>(1) :
      mode == "null-params" ? nullptr : logits_args;
  void** extra = mode == "extra-parameter-form" ? logits_args : nullptr;
  const auto status = mode == "launch-error" ? CUDA_ERROR_INVALID_VALUE : CUDA_SUCCESS;
  if (mode == "ptsz") {
    const cuLaunchKernelEx_ptsz_params p{&config, function(1), args, extra};
    check(driver(653, name, p, status, [] {}) == status, "ptsz return changed");
  } else {
    const cuLaunchKernelEx_params p{&config, function(1), args, extra};
    check(driver(652, name, p, status, [] {}) == status, "logits return changed");
    if (mode == "extra-launch") driver(652, name, p, status, [] {});
  }
  check(scalars == original_scalars && std::memcmp(attrs, original_attrs.data(), sizeof(attrs)) == 0,
        "observer modified readonly scalar or launch attribute storage");
  check(std::memcmp(schedule_args, original_schedule_args, sizeof(schedule_args)) == 0 &&
        std::memcmp(logits_args, original_logits_args, sizeof(logits_args)) == 0, "kernel pointer array changed");
  if (mode != "too-many-attrs") check(std::memcmp(&config, &original_config, sizeof(config)) == 0, "config changed");
  check(original_calls == (mode == "extra-launch" ? 7u : 6u), "original API call count changed");
  const bool accepted = mode == "pass" || mode == "ptsz";
  check((mirage_deepgemm_attention_end() == 0) == accepted, "capture qualification differs");
  check(mirage_deepgemm_attention_end() != 0 && unsubscribes == 1, "end/unsubscribe lifetime differs");
  check(!inside_callback && descriptors() == initial_fds, "callback or FD lifetime leaked");
  std::ifstream input(output);
  const std::string trace((std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>());
  check(trace.find("\"event\":\"end\"") != std::string::npos, "missing terminal diagnostic");
  if (accepted) {
    check(queries[0] == 7 && queries[1] == 12 && attributes[0] == 6 && attributes[1] == 6,
          "exact post-window ABI/attribute queries differ");
    for (unsigned slot = 0; slot < 2; ++slot) {
      const auto start = trace.find("\"event\":\"launch_enter\",\"index\":" + std::to_string(slot));
      check(start != std::string::npos, "missing launch parameter row");
      const auto row = trace.substr(start, trace.find('\n', start) - start);
      for (unsigned i = 0; i < (slot ? 8u : 7u); ++i) {
        char byte[3]; std::snprintf(byte, sizeof(byte), "%02x", 0x20 + i);
        std::string bytes;
        for (unsigned j = 0; j < sizes[slot][i]; ++j) bytes += byte;
        check(row.find("\"index\":" + std::to_string(i) + ",\"offset\":" + std::to_string(offsets[slot][i]) +
              ",\"size\":" + std::to_string(sizes[slot][i]) + ",\"hex\":\"" + bytes + "\"") != std::string::npos,
              "complete known scalar/pointer parameter bytes differ");
      }
    }
    check(trace.find("\"global_dim\":[128,4096,2,3]") != std::string::npos &&
          trace.find("\"global_strides\":[128,524288,1048576]") != std::string::npos &&
          trace.find("\"grid\":[3,2,1],\"block\":[128,3,1],\"shared_bytes\":68612") != std::string::npos,
          "actual metadata/config not retained");
    for (unsigned i = 0; i < 4; ++i) {
      const auto match = "\"encode_index\":" + std::to_string(i);
      check(trace.find(match) != std::string::npos, "launch TMA is not linked to its successful encode");
      const std::string byte = i == 0 ? "11" : i == 1 ? "12" : i == 2 ? "13" : "14";
      std::string hex;
      for (unsigned j = 0; j < 128; ++j) hex += byte;
      check(trace.find("\"hex\":\"" + hex + "\"") != std::string::npos, "complete TMA output copy lost");
    }
    check(trace.find("\"errors\":0") != std::string::npos, "successful window has errors");
  } else check(trace.find("\"event\":\"error\"") != std::string::npos, "failure lacks diagnostic");
}
}  // namespace

extern "C" CUptiResult cuptiGetVersion(std::uint32_t* value) {
  check(!inside_callback, "CUPTI version inside callback"); *value = mode == "version-fail" ? 1 : 130001; return CUPTI_SUCCESS;
}
extern "C" CUptiResult cuptiSubscribe(CUpti_SubscriberHandle* value, CUpti_CallbackFunc fn, void* user) {
  check(!inside_callback, "subscribe inside callback");
  if (mode == "subscribe-fail") return CUPTI_ERROR_MULTIPLE_SUBSCRIBERS_NOT_SUPPORTED;
  callback = fn; callback_user = user; *value = reinterpret_cast<void*>(1); return CUPTI_SUCCESS;
}
extern "C" CUptiResult cuptiEnableCallback(std::uint32_t enable, CUpti_SubscriberHandle subscriber,
                                           CUpti_CallbackDomain domain, CUpti_CallbackId id) {
  check(!inside_callback && enable == 1 && subscriber == reinterpret_cast<void*>(1) &&
        domain == CUPTI_CB_DOMAIN_DRIVER_API && (id == 652 || id == 653 || id == 697), "unexpected subscription");
  if (mode == "enable-fail") return CUPTI_ERROR_MULTIPLE_SUBSCRIBERS_NOT_SUPPORTED;
  check(enabled.insert(id).second, "duplicate subscription"); return CUPTI_SUCCESS;
}
extern "C" CUptiResult cuptiUnsubscribe(CUpti_SubscriberHandle subscriber) {
  check(!inside_callback && subscriber == reinterpret_cast<void*>(1), "unsubscribe inside callback or wrong handle");
  ++unsubscribes; return mode == "unsubscribe-fail" ? CUPTI_ERROR_MULTIPLE_SUBSCRIBERS_NOT_SUPPORTED : CUPTI_SUCCESS;
}
extern "C" CUresult cuFuncGetName(const char** name, CUfunction f) {
  const auto slot = slot_of(f);
  *name = mode == "bad-function-name" && slot == 1 ? "wrong_name" : names[slot];
  return CUDA_SUCCESS;
}
extern "C" CUresult cuFuncGetParamInfo(CUfunction f, std::size_t index, std::size_t* offset, std::size_t* size) {
  const auto slot = slot_of(f);
  check(index == queries[slot]++ && index < (slot ? 12u : 7u), "invalid ordinal probe");
  *offset = offsets[slot][index] + (mode == "bad-abi" && index == 2);
  *size = sizes[slot][index]; return CUDA_SUCCESS;
}
extern "C" CUresult cuFuncGetAttribute(int* value, CUfunction_attribute attribute, CUfunction f) {
  const auto slot = slot_of(f); ++attributes[slot];
  if (mode == "attribute-error") return CUDA_ERROR_INVALID_VALUE;
  switch (attribute) {
    case CU_FUNC_ATTRIBUTE_BINARY_VERSION: *value = 121; break;
    case CU_FUNC_ATTRIBUTE_PTX_VERSION: *value = 130; break;
    case CU_FUNC_ATTRIBUTE_NUM_REGS: *value = 32; break;
    case CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES: *value = 0; break;
    case CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK: *value = 1024; break;
    case CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES: *value = 100000; break;
  }
  return CUDA_SUCCESS;
}

int main() {
  char root[] = "/tmp/mirage-deepgemm-attention-host.XXXXXX";
  check(::mkdtemp(root) != nullptr, "mkdtemp");
  for (const char* test : {"pass", "ptsz", "unknown-name", "null-params", "bad-abi", "bad-function-name",
       "attribute-error", "launch-error", "tma-error", "tma-rank", "tma-mismatch", "extra-parameter-form",
       "too-many-attrs", "wrong-correlation", "missing-exit", "extra-launch", "subscribe-fail", "enable-fail",
       "unsubscribe-fail", "version-fail", "existing-file", "symlink-file", "public-directory"}) {
    const auto child = ::fork(); check(child >= 0, "fork");
    if (child == 0) {
      mode = test;
      const auto directory = std::string(root) + "/" + test;
      check(::mkdir(directory.c_str(), 0700) == 0, "mkdir");
      exercise(directory); std::exit(0);
    }
    int status{};
    check(::waitpid(child, &status, 0) == child && WIFEXITED(status) && WEXITSTATUS(status) == 0, test);
  }
  std::printf("PASS: 23 host cases; fixed 7/12 ABI, four TMA maps, no CUDA in callbacks; traces %s\n", root);
}
