#include "model_package_loader.hpp"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>
#include <fcntl.h>
#if defined(MIRAGE_TEST_RESIDENT_CACHE_ADVICE)
#include <cerrno>
#include <sys/stat.h>
#include <unistd.h>
#endif

#if defined(MIRAGE_TEST_RESIDENT_CACHE_ADVICE)
// Linux test ELF only. Normal reads/advice use real libc; selected errors are
// injected only at this external FS seam. Loader, SHA/Binding and ModelSession
// are never replaced. DONTNEED success is not proof of physical eviction.
namespace resident_cache_test {
enum class Fault { none, eof, read_eio, advice_eio };
struct Trace {
  bool enabled{}, activation_complete{}, advice_before_eof{};
  bool short_read_mode{}, eintr_injected{}, cross_page_advice{};
  const char* failure{};
  struct stat source{};
  int pack_fd{-1};
  std::size_t page_bytes{}, read_prefix{}, advised_prefix{}, pack_reads{}, advice_calls{};
  std::size_t all_reads{}, reads_at_activation{}, advice_at_activation{};
  std::size_t short_reads_completed{};
  Fault fault{Fault::none};
  bool fault_injected{};
  std::size_t reads_at_fault{}, advice_at_fault{}, read_prefix_at_fault{}, advised_prefix_at_fault{};
  void inject_fault() noexcept {
    fault_injected=true;reads_at_fault=all_reads;advice_at_fault=advice_calls;
    read_prefix_at_fault=read_prefix;advised_prefix_at_fault=advised_prefix;
  }
  void fail(const char* reason) noexcept { if(!failure)failure=reason; }
  bool is_pack(int fd) const noexcept {
    struct stat actual{};
    return ::fstat(fd,&actual)==0 && S_ISREG(actual.st_mode) &&
        actual.st_dev==source.st_dev && actual.st_ino==source.st_ino && actual.st_size==source.st_size;
  }
} trace;
} // namespace resident_cache_test

extern "C" ssize_t __real_pread(int,void*,std::size_t,off_t);
extern "C" int __real_posix_fadvise(int,off_t,off_t,int);
extern "C" ssize_t __wrap_pread(int fd,void* destination,std::size_t bytes,off_t offset) {
  auto& t=resident_cache_test::trace;
  if(!t.enabled)return __real_pread(fd,destination,bytes,offset);
  ++t.all_reads;
  if(t.activation_complete)t.fail("Resident execution/reset performed a positional file read");
  if(t.fault_injected)t.fail("Resident loader continued reading after an injected terminal error");
  const bool pack=t.is_pack(fd);
  if(pack && !t.fault_injected &&
      (t.fault==resident_cache_test::Fault::eof || t.fault==resident_cache_test::Fault::read_eio) &&
      t.advised_prefix>0 && t.read_prefix<static_cast<std::uintmax_t>(t.source.st_size)) {
    if(fd!=t.pack_fd || offset<0 || static_cast<std::uintmax_t>(offset)!=t.read_prefix)
      t.fail("terminal read injection did not follow the consumed pack prefix");
    t.inject_fault();
    errno=t.fault==resident_cache_test::Fault::read_eio?EIO:0;
    return t.fault==resident_cache_test::Fault::eof?0:-1;
  }
  std::size_t requested=bytes, forced_short=0;
  if(pack && t.short_read_mode) {
    if(!t.eintr_injected) {
      if(offset!=0 || t.read_prefix || t.advised_prefix)t.fail("EINTR did not occur before the first pack byte");
      t.eintr_injected=true;errno=EINTR;return -1;
    }
    if(t.short_reads_completed<2) {
      const auto expected_offset=t.short_reads_completed==0?0:t.page_bytes-1;
      forced_short=t.short_reads_completed==0?t.page_bytes-1:3;
      if(offset<0 || static_cast<std::uintmax_t>(offset)!=expected_offset || bytes<=forced_short)
        t.fail("EINTR retry or cross-page short-read offset/request differs");
      requested=std::min(bytes,forced_short);
    }
  }
  // Short positive results contain bytes returned by the real file read;
  // no fabricated contents or Loader replacement.
  const auto result=__real_pread(fd,destination,requested,offset);
  const int saved_errno=errno;
  if(pack) {
    if(t.pack_fd<0)t.pack_fd=fd;
    if(fd!=t.pack_fd)t.fail("Resident pack read reopened a different FD");
    ++t.pack_reads;
    if(result>0) {
      const auto count=static_cast<std::size_t>(result);
      if(forced_short) {
        if(count!=forced_short)t.fail("real forced short read did not return the selected bytes");
        else ++t.short_reads_completed;
      }
      if(offset<0 || static_cast<std::uintmax_t>(offset)!=t.read_prefix ||
          t.read_prefix>static_cast<std::uintmax_t>(t.source.st_size) ||
          count>static_cast<std::uintmax_t>(t.source.st_size)-t.read_prefix || count>bytes)
        t.fail("Resident pack reads were not a contiguous bounded prefix");
      else t.read_prefix+=count;
    }
  }
  errno=saved_errno;
  return result;
}
extern "C" int __wrap_posix_fadvise(int fd,off_t offset,off_t bytes,int advice) {
  auto& t=resident_cache_test::trace;
  if(!t.enabled)return __real_posix_fadvise(fd,offset,bytes,advice);
  ++t.advice_calls;
  if(t.fault_injected)t.fail("Resident loader continued advice after an injected terminal error");
  bool valid=true;
  if(t.activation_complete || fd!=t.pack_fd || !t.is_pack(fd) || advice!=POSIX_FADV_DONTNEED) {
    t.fail("cache advice targeted metadata/wrong FD or ran after activation");valid=false;
  }
  if(offset<0 || bytes<=0 || static_cast<std::uintmax_t>(offset)!=t.advised_prefix ||
      static_cast<std::uintmax_t>(offset)%t.page_bytes || static_cast<std::uintmax_t>(bytes)%t.page_bytes ||
      t.advised_prefix>t.read_prefix || static_cast<std::uintmax_t>(bytes)>t.read_prefix-t.advised_prefix) {
    t.fail("cache advice was zero, unaligned, noncontiguous or ahead of the consumed prefix");valid=false;
  }
  if(valid && !t.fault_injected && t.fault==resident_cache_test::Fault::advice_eio &&
      t.advised_prefix>0 && t.read_prefix<static_cast<std::uintmax_t>(t.source.st_size)) {
    // An earlier valid advice reached real libc successfully. This later
    // advice fails via its RETURN VALUE, with intentionally different errno.
    t.inject_fault();errno=EACCES;return EIO;
  }
  const auto result=__real_posix_fadvise(fd,offset,bytes,advice);
  const int saved_errno=errno;
  if(result!=0)t.fail("real Resident cache advice returned an error");
  if(valid && result==0) {
    if(t.short_read_mode && t.short_reads_completed==2 && t.read_prefix==t.page_bytes+2 &&
        offset==0 && static_cast<std::uintmax_t>(bytes)==t.page_bytes)t.cross_page_advice=true;
    t.advised_prefix+=static_cast<std::size_t>(bytes);
    if(t.read_prefix<static_cast<std::uintmax_t>(t.source.st_size))t.advice_before_eof=true;
  }
  errno=saved_errno;
  return result;
}
#endif

namespace {
namespace mr = mirage::model_runtime_candidate;

void require(bool value, const char* message) {
  if (!value) throw std::runtime_error(message);
}

#if defined(MIRAGE_TEST_RESIDENT_CACHE_ADVICE)
void begin_cache_trace(const std::filesystem::path& activation,bool short_reads=false) {
  auto& t=resident_cache_test::trace;
  // This is the Python fixture's pathname, not a production model convention.
  const auto pack=activation.parent_path()/"model/resident/resident.pack";
  require(::lstat(pack.c_str(),&t.source)==0 && S_ISREG(t.source.st_mode) &&
          t.source.st_size==16*1024*1024+68,"cache tracer requires its real 16MiB+68B fixture");
  const auto page=::sysconf(_SC_PAGESIZE);
  require(page>0 && page<=8*1024*1024,"cache tracer host page size differs");
  require(!short_reads || page>2,"cross-page short-read fixture needs a positive first span");
  t.page_bytes=static_cast<std::size_t>(page);t.short_read_mode=short_reads;t.enabled=true;
}
void cache_activation_completed() {
  auto& t=resident_cache_test::trace;
  require(!t.failure,t.failure?t.failure:"cache advice observation failed");
  require(t.pack_fd>=0 && t.pack_reads>=2 && t.read_prefix==static_cast<std::uintmax_t>(t.source.st_size),
          "Resident pack pread observation is incomplete");
  require(t.advice_calls>0 && t.advice_before_eof,
          "Resident streaming read made no cache advice before EOF");
  require(t.advised_prefix==t.read_prefix/t.page_bytes*t.page_bytes,
          "Resident consumed full pages were omitted from cache advice");
  if(t.short_read_mode)
    require(t.eintr_injected && t.short_reads_completed==2 && t.cross_page_advice,
            "EINTR/cross-page short-read fixture was not fully exercised");
  t.reads_at_activation=t.all_reads;t.advice_at_activation=t.advice_calls;t.activation_complete=true;
}
void finish_cache_trace() {
  const auto& t=resident_cache_test::trace;
  require(!t.failure && t.activation_complete && t.all_reads==t.reads_at_activation &&
          t.advice_calls==t.advice_at_activation,"run/reset/retirement repeated Resident IO or cache advice");
  std::cout<<"resident-streaming-cache-advice: pass cache_eviction_proven=false\n";
  if(t.short_read_mode)
    std::cout<<"resident-streaming-short-read: pass eintr=1 cross_page_short_reads=2\n";
}
#endif

// Test-only host implementation. Production activation uses the existing CUDA
// platform; no CPU numerical fallback is registered by the loader.
class HostPlatform final : public mr::ExecutionPlatform {
 public:
  mr::MemoryRegion allocate(mr::MemoryKind kind, std::size_t bytes,
                            std::size_t alignment) override {
    if (++attempts == fail_on) throw mr::PlatformError("injected allocation failure");
    void* pointer = nullptr;
    require(::posix_memalign(&pointer, std::max(alignment, sizeof(void*)), bytes) == 0,
            "host allocation failed");
    allocation_bytes.push_back(bytes);
    ++allocations;
    return {pointer, kind == mr::MemoryKind::host_mapped ? pointer : nullptr,
            bytes, alignment, reinterpret_cast<std::uintptr_t>(pointer)};
  }
  void release(mr::MemoryRegion region) noexcept override {
    if (region.handle) { std::free(reinterpret_cast<void*>(region.handle)); --allocations; }
  }
  mr::StreamHandle create_stream() override { ++streams; return ++next; }
  void destroy_stream(mr::StreamHandle) noexcept override { --streams; }
  mr::EventHandle create_event() override { ++events; return ++next; }
  void destroy_event(mr::EventHandle) noexcept override { --events; }
  void zero(void* pointer, std::size_t bytes, mr::StreamHandle) override {
    std::memset(pointer, 0, bytes);
  }
  void record(mr::EventHandle, mr::StreamHandle) override {}
  mr::WaitResult wait(mr::EventHandle, const std::atomic_bool& cancelled) override {
    return cancelled ? mr::WaitResult::cancelled : mr::WaitResult::complete;
  }
  void quiesce(mr::StreamHandle) noexcept override {}
  std::size_t allocations{0}, streams{0}, events{0}, next{0}, attempts{0}, fail_on{0};
  std::vector<std::size_t> allocation_bytes;
};

struct Counts {
  mutable int created{0}, destroyed{0}, images_created{0}, images_destroyed{0}, create_attempts{0};
  bool bank_positions{false};
};
#if defined(MIRAGE_TEST_RESIDENT_CACHE_ADVICE)
bool cache_partial_failure_checked(const std::exception& error,const HostPlatform& platform,
                                   const Counts& counts,resident_cache_test::Fault expected) {
  const auto& t=resident_cache_test::trace;
  const auto* runtime_error=dynamic_cast<const mr::ModelRuntimeError*>(&error);
  const bool stopped=t.enabled && t.fault==expected && t.fault_injected && !t.failure &&
      !t.activation_complete && t.pack_reads>0 && t.advice_before_eof && t.advised_prefix_at_fault>0 &&
      t.read_prefix_at_fault>0 && t.read_prefix_at_fault<static_cast<std::uintmax_t>(t.source.st_size) &&
      t.advised_prefix_at_fault<=t.read_prefix_at_fault && t.all_reads==t.reads_at_fault &&
      t.advice_calls==t.advice_at_fault && t.read_prefix==t.read_prefix_at_fault &&
      t.advised_prefix==t.advised_prefix_at_fault && platform.attempts==1 &&
      counts.create_attempts==0 && counts.created==0 && counts.destroyed==0 && runtime_error;
  if(!stopped)return false;
  if(expected==resident_cache_test::Fault::advice_eio) {
    if(runtime_error->code()!=mr::ModelRuntimeErrorCode::io_failure ||
        std::string(error.what())!="Resident source cache advice failed: "+std::string(std::strerror(EIO)))return false;
    std::cerr<<"advice_return_code_checked=true\n";
  } else if(std::string_view(error.what()).find("short or failed Model Package read")==std::string_view::npos)
    return false;
  std::cerr<<"partial-resident-cache-activation: pass native_plugin_create_attempts=0 post_failure_io=0\n";
  return true;
}
#endif
struct PlacedImage {
  void* data{};
  std::shared_ptr<Counts> counts;
  ~PlacedImage(){std::free(data);++counts->images_destroyed;}
};

bool validate(const mirage::ResidentNodeDescriptorV1* node, const char**) {
  if (!node || !node->kernel_id || !node->operation_id || node->input_count != 1 ||
      node->output_count != 1 ||
      std::string_view(node->kernel_id) != "fixture.native.resident") return false;
  for (const auto* value : {node->inputs, node->outputs}) {
    if (value[0].dtype != mirage::ScalarType::int32 || value[0].bytes != 4) return false;
  }
  const std::string_view operation(node->operation_id);
  if (operation == "fixture.operation.dense") {
    return node->mutable_state_count == 1 && node->mutable_state[0].bytes == 4 &&
           node->resident_operand_count == 2 && node->resident_operands[0].bytes == 4 &&
           node->resident_operands[1].bytes == 4;
  }
  return (operation == "fixture.operation.logits" || operation == "fixture.operation.argmax") &&
         node->mutable_state_count == 0 && node->resident_operand_count == 0;
}

void* create(const void* owner, const mirage::ResidentNodeDescriptorV1* const* nodes,
             std::size_t count, const char** reason) {
  if(owner)++static_cast<const Counts*>(owner)->create_attempts;
  if (!owner || count != 3) return nullptr;
  for (std::size_t index = 0; index < count; ++index) if (!validate(nodes[index], reason)) return nullptr;
  auto* result = new const Counts*(static_cast<const Counts*>(owner));
  ++(*result)->created;
  return result;
}
void destroy(void* context) noexcept {
  auto* counts = static_cast<const Counts**>(context);
  ++(*counts)->destroyed;
  delete counts;
}
std::int32_t launch(void* context, const mirage::ResidentLaunchV1* request) {
  if (!request || request->tokens != 1 || !validate(request->descriptor, nullptr)) return 1;
  auto value = *static_cast<const std::int32_t*>(request->inputs[0]);
  if (std::string_view(request->descriptor->operation_id) == "fixture.operation.dense") {
    value += *static_cast<const std::int32_t*>(request->resident_operands[0]);
    value -= *static_cast<const std::int32_t*>(request->resident_operands[1]);
    value += (*static_cast<std::int32_t*>(request->mutable_state[0]))++;
    if ((*static_cast<const Counts**>(context))->bank_positions)
      value += static_cast<std::int32_t>(request->position);
  }
  *static_cast<std::int32_t*>(request->outputs[0]) = value;
  return 0;
}

int open_fds() {
  int count = 0;
  for (int descriptor = 0; descriptor < 1024; ++descriptor) {
    if (::fcntl(descriptor, F_GETFD) >= 0) ++count;
  }
  return count;
}
}  // namespace

int main(int argc, char** argv) {
  if (argc != 2 && argc != 3) return 2;
  const auto before = open_fds();
  auto platform = std::make_shared<HostPlatform>();
  auto counts = std::make_shared<Counts>();
  const std::string_view mode = argc == 3 ? argv[2] : "";
  counts->bank_positions = mode == "bank";
#if defined(MIRAGE_TEST_RESIDENT_CACHE_ADVICE)
  using Fault=resident_cache_test::Fault;
  const auto cache_fault=mode=="resident-cache-eof"?Fault::eof:
      mode=="resident-cache-eio"?Fault::read_eio:
      mode=="resident-cache-advice-error"?Fault::advice_eio:Fault::none;
#endif
  if (mode == "fail-resident") platform->fail_on = 1;
  else if (mode == "fail-session") platform->fail_on = 2;
  else if (!mode.empty() && mode != "reject-before-allocation" && !mode.starts_with("copy-") && !mode.starts_with("bank")
#if defined(MIRAGE_TEST_RESIDENT_CACHE_ADVICE)
           && mode != "resident-cache-advice" && mode != "resident-cache-short-read" && cache_fault==Fault::none
#endif
          ) return 2;
  try {
#if defined(MIRAGE_TEST_RESIDENT_CACHE_ADVICE)
    if(mode=="resident-cache-advice" || mode=="resident-cache-short-read" || cache_fault!=Fault::none) {
      begin_cache_trace(argv[1],mode=="resident-cache-short-read");
      resident_cache_test::trace.fault=cache_fault;
    }
#endif
    mr::ModelSession session;
    {
      mirage::KernelRegistry registry;
      const char* kernel = "fixture.native.resident";
      registry.register_resident_plugin(
          {mirage::kernel_plugin_abi_v1, "fixture.native.plugin", &kernel, 1,
           validate, create, destroy, launch}, counts);
      mr::ResidentImageFactory placement;
      if(mode.starts_with("copy-")){
        placement.additional_allocation_bytes=mode=="copy-budget"?4096:1024;
        placement.activate=[&](std::span<const std::byte> image,std::size_t alignment)->mr::ResidentImage {
          require(platform->allocations==1,"placement ran before source allocation/verification");
          if(mode=="copy-throw")throw std::runtime_error("injected Resident placement failure");
          auto copy=std::make_shared<PlacedImage>();copy->counts=counts;
          ++counts->images_created;
          require(::posix_memalign(&copy->data,std::max(alignment,sizeof(void*)),image.size()+alignment)==0,
                  "placed image allocation failed");
          std::memcpy(copy->data,image.data(),image.size());
          return {mode=="copy-null"?nullptr:static_cast<const std::byte*>(copy->data)+(mode=="copy-misaligned"?1:0),
                  image.size()-(mode=="copy-short"?1:0),
                  mode=="copy-unowned"?std::shared_ptr<const void>{}:copy};
        };
      }
      mr::ConversationStateConfig states;
      if (mode.starts_with("bank")) {
        states.count = 2;
        states.max_reserved_bytes = 2048;
        if (mode == "bank-disabled-lane") { states.count = 0; states.max_reserved_bytes = 0; states.lane_state_buffers = {"kv"}; }
        if (mode == "bank-disabled-ceiling") states.count = 0;
        if (mode == "bank-duplicate") states.lane_state_buffers = {"kv", "kv"};
        if (mode == "bank-unknown") states.lane_state_buffers = {"absent"};
        if (mode == "bank-nonstate") states.lane_state_buffers = {"tokens"};
        if (mode == "bank-zero") states.max_reserved_bytes = 0;
        if (mode == "bank-small") states.max_reserved_bytes = 1;
        if (mode == "bank-overflow-count") states.count = std::numeric_limits<std::size_t>::max();
        if (mode == "bank-overflow-padding") {
          states.count = std::numeric_limits<std::size_t>::max() / 6;
          states.lane_state_buffers = {"kv"};
          states.max_reserved_bytes = std::numeric_limits<std::size_t>::max();
        }
      }
      auto runtime = mr::activate_model_package(argv[1], registry, platform,nullptr,
                                                placement.activate?&placement:nullptr, nullptr, states);
#if defined(MIRAGE_TEST_RESIDENT_CACHE_ADVICE)
      require(cache_fault==Fault::none,"Resident partial-activation failure was ignored");
      if(resident_cache_test::trace.enabled)cache_activation_completed();
#endif
      session = runtime->open_session();
      require(session.input_count() == 1 && session.output_count() == 3,
              "serialized Plan ports differ");
      if (mode == "bank") {
        require(session.conversation_state_count() == 2, "loader did not forward bank config");
        // Resident source, one shared arena, two persistent arenas, workspace;
        // no original arena retained alongside the bank.
        auto arena_bytes = platform->allocation_bytes;
        std::sort(arena_bytes.begin(), arena_bytes.end());
        // Runtime also requests three empty mapped arenas from this host seam.
        require(arena_bytes == std::vector<std::size_t>{0, 0, 0, 4, 4, 16, 64, 68},
                "bank retained duplicate original session arena");
        auto first = session.conversation_state(0).handle;
        const auto second = session.conversation_state(1).handle;
        const auto attempts = platform->attempts;
        const auto run = [&](mr::ConversationStateHandle handle, int input, int output, std::uint64_t position) {
          session.bind_state(handle);
          require(session.snapshot().position == position, "bank position was not rebound");
          *static_cast<std::int32_t*>(session.input(0).device) = input;
          session.run(1);
          for (std::size_t ordinal = 0; ordinal < 3; ++ordinal)
            require(*static_cast<std::int32_t*>(session.output(ordinal).device) == output,
                    "bank output failed persistent-state independence");
        };
        run(first, 5, -3, 0);
        run(second, 19, 11, 0);
        run(first, 8, 2, 1);
        session.bind_state(first);
        session.reset();
        first = session.conversation_state(0).handle;
        require(session.conversation_state(1).position == 1, "reset changed inactive position");
        run(second, 23, 17, 1);
        run(first, 7, -1, 0);
        require(platform->attempts == attempts, "bank selection/reset allocated platform memory");
        std::cout << "native-resident-bank: pass\n";
      } else {
        // Only this test platform backs device pointers with host memory. The
        // production CUDA harness must transfer through its CUDA API, not assume
        // ordinary ModelRuntime inputs/outputs have a mapped-host alias.
        for (int step = 0; step < 2; ++step) {
          *static_cast<std::int32_t*>(session.input(0).device) = 5;
          session.run(1);
          for (std::size_t output = 0; output < 3; ++output) {
            require(*static_cast<std::int32_t*>(session.output(output).device) == -3 + step,
                    "Resident offset/order or persistent state differs");
          }
        }
        session.reset();
        *static_cast<std::int32_t*>(session.input(0).device) = 5;
        session.run(1);
        require(*static_cast<std::int32_t*>(session.output(0).device) == -3,
                "reset did not clear session state");
      }
    }
    require(platform->allocations > 0 && counts->destroyed == 0,
            "Runtime/Registry destruction released a live Session owner");
    if(mode=="copy-resident")require(counts->images_created==1 && counts->images_destroyed==0,
                                    "placed storage was not retained by the live Session");
    session = {};
    require(platform->allocations == 0 && platform->streams == 0 && platform->events == 0 &&
                counts->created == 1 && counts->destroyed == 1 &&
                counts->images_created==counts->images_destroyed && open_fds() == before,
            "last Session did not retire all owned resources");
#if defined(MIRAGE_TEST_RESIDENT_CACHE_ADVICE)
    if(resident_cache_test::trace.enabled)finish_cache_trace();
#endif
    std::cout << "native-resident-package-session: pass\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    if (platform->allocations || platform->streams || platform->events ||
        counts->created != counts->destroyed || counts->images_created!=counts->images_destroyed || open_fds() != before) {
      std::cerr << "PARTIAL ACTIVATION RESOURCE LEAK\n";
      return 3;
    }
    const auto* runtime_error = dynamic_cast<const mr::ModelRuntimeError*>(&error);
    if (platform->fail_on &&
        (!runtime_error || runtime_error->code() != mr::ModelRuntimeErrorCode::resource_exhausted ||
         counts->created != (platform->fail_on == 1 ? 0 : 1))) return 4;
    if ((mode == "reject-before-allocation" || mode.starts_with("bank")) && platform->attempts != 0) return 4;
    if (mode == "copy-budget" && platform->attempts != 0) return 4;
#if defined(MIRAGE_TEST_RESIDENT_CACHE_ADVICE)
    if(cache_fault!=Fault::none && !cache_partial_failure_checked(error,*platform,*counts,cache_fault)) {
      std::cerr<<"PARTIAL RESIDENT CACHE FAILURE CONTRACT DIFFERED\n";return 4;
    }
#endif
    std::cerr << "allocation_attempts=" << platform->attempts << '\n';
    return 1;
  }
}
