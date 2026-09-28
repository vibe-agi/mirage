#include "io_engine.hpp"

#include <linux/io_uring.h>

#include <array>
#include <cerrno>
#include <cstdarg>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fcntl.h>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

// Link against the real I/O engine with GNU ld --wrap=syscall/mmap/munmap/close.
// Only Linux ring operations are simulated; create_io_engine/read_batch and
// their completion identity checks are the production implementations.
extern "C" void* __real_mmap(void*, std::size_t, int, int, int, off_t);
extern "C" int __real_munmap(void*, std::size_t);
extern "C" int __real_close(int);

namespace {

using namespace mirage::detail;
constexpr int ring_fd = 9001;
constexpr std::uint32_t ring_entries = 4;
constexpr auto ring_begin = std::numeric_limits<std::uint32_t>::max() - 1U;

void require(const bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

void mock_require(const bool condition, const char* message) {
  if (condition) return;
  std::fprintf(stderr, "invalid I/O mock interaction: %s\n", message);
  std::_Exit(93);  // Distinct from the production terminate handler below.
}

struct SubmissionRing {
  // Both the array cursor and the 32-bit kernel sequence number wrap in tests.
  std::uint32_t head{ring_begin}, tail{ring_begin};
  std::uint32_t mask{ring_entries - 1}, entries{ring_entries};
  std::array<std::uint32_t, ring_entries> array{};
};

struct CompletionRing {
  std::uint32_t head{ring_begin}, tail{ring_begin}, mask{7}, entries{8}, overflow{0};
  std::array<io_uring_cqe, 8> cqes{};
};

enum class Scenario {
  partial_submit,
  zero_consumed_error,
  consumed_before_error,
  recovery_eintr,
  submission_eintr,
  consumed_before_eintr,
  permanent_wait_error,
  duplicate_completion,
  unknown_completion,
  unsubmitted_completion,
  recovery_duplicate,
  recovery_unknown,
  success,
};

struct Kernel;
Kernel* active_kernel{};

struct Kernel {
  SubmissionRing sq;
  CompletionRing cq;
  std::array<io_uring_sqe, ring_entries> sqes{};
  std::array<io_uring_sqe, ring_entries> pending_reads{};
  std::array<bool, ring_entries> pending{};
  Scenario scenario{Scenario::partial_submit};
  unsigned submit_calls{0};
  unsigned wait_calls{0};
  bool closed{false};
  bool unmapped{false};

  Kernel() { active_kernel = this; }
  ~Kernel() { active_kernel = nullptr; }

  std::size_t pending_count() const {
    std::size_t result = 0;
    for (const bool value : pending) result += value;
    return result;
  }

  void consume(const unsigned count) {
    mock_require(count <= sq.tail - sq.head, "consumed unpublished SQEs");
    for (unsigned index = 0; index < count; ++index) {
      const auto& request = sqes[sq.array[sq.head & sq.mask]];
      mock_require(request.opcode == IORING_OP_READ &&
                       request.flags == IOSQE_FIXED_FILE && request.fd == 0 &&
                       request.user_data > 0 && request.user_data <= ring_entries,
                   "read SQE differs from the fixed-file contract");
      const auto identity = request.user_data - 1;
      mock_require(!pending[identity], "reused a pending request identity");
      pending_reads[identity] = request;
      pending[identity] = true;
      ++sq.head;
    }
  }

  void complete_one() {
    // Complete out of order: returned ReadCompletion slots must still retain
    // the caller's identity, not CQ arrival order.
    for (std::size_t index = pending.size(); index-- != 0;) {
      if (!pending[index]) continue;
      const auto& request = pending_reads[index];
      auto& completion = cq.cqes[cq.tail & cq.mask];
      completion = {};
      completion.user_data = request.user_data;
      completion.res = static_cast<std::int32_t>(request.len);
      std::memset(reinterpret_cast<void*>(request.addr),
                  static_cast<int>(request.user_data), request.len);
      pending[index] = false;
      ++cq.tail;
      return;
    }
    mock_require(false, "wait called without pending reads");
  }

  long enter(const unsigned submit, const unsigned minimum,
             const unsigned flags) {
    if (submit != 0) {
      mock_require(minimum == 0 && flags == 0, "unexpected submission flags");
      if ((scenario == Scenario::submission_eintr ||
           scenario == Scenario::consumed_before_eintr) && submit_calls++ == 0) {
        if (scenario == Scenario::consumed_before_eintr) consume(1);
        errno = EINTR;
        return -1;
      }
      if (scenario == Scenario::zero_consumed_error) {
        errno = EIO;
        return -1;
      }
      if (scenario == Scenario::consumed_before_error) {
        // An interrupted/failed enter may have consumed SQEs: the shared SQ
        // head, not the sum of successful syscall returns, describes ownership.
        consume(2);
        errno = EIO;
        return -1;
      }
      if (scenario == Scenario::partial_submit ||
          scenario == Scenario::recovery_eintr ||
          scenario == Scenario::permanent_wait_error ||
          scenario == Scenario::unsubmitted_completion) {
        if (submit_calls++ == 0) {
          mock_require(submit == 3, "partial batch must contain three reads");
          consume(2);
          return 2;
        }
        errno = EIO;
        return -1;
      }
      consume(submit);
      return submit;
    }
    mock_require(flags == IORING_ENTER_GETEVENTS && minimum > 0,
                 "unexpected completion wait");
    if (scenario == Scenario::recovery_duplicate ||
        scenario == Scenario::recovery_unknown) {
      switch (wait_calls++) {
        case 0:
          mock_require(minimum == 3, "initial wait lost a request");
          complete_one();
          errno = EINTR;  // One CQE arrives before the interrupted wait exits.
          return -1;
        case 1:
          mock_require(minimum == 2 && cq.head == cq.tail,
                       "main path did not consume the first valid CQE");
          errno = EIO;
          return -1;
        default:
          mock_require(minimum == 1, "unexpected recovery wait");
          cq.cqes[cq.tail++ & cq.mask] = io_uring_cqe{
              scenario == Scenario::recovery_duplicate ? 3U : 99U, 32, 0};
          return 0;
      }
    }
    if (scenario == Scenario::permanent_wait_error) {
      errno = EIO;
      return -1;
    }
    if (scenario == Scenario::recovery_eintr && wait_calls++ == 0) {
      errno = EINTR;
      return -1;
    }
    if (scenario == Scenario::unsubmitted_completion) {
      // ID 3 is in the original request span but was never consumed. Counting
      // this CQE as retirement would give the Arena back with two live reads.
      cq.cqes[cq.tail++ & cq.mask] = io_uring_cqe{3, 32, 0};
      return 0;
    }
    if (scenario == Scenario::duplicate_completion ||
        scenario == Scenario::unknown_completion) {
      mock_require(minimum == 3, "corrupt batch must wait for three CQEs");
      complete_one();  // Genuine completion of ID 3.
      cq.cqes[cq.tail++ & cq.mask] = io_uring_cqe{
          scenario == Scenario::duplicate_completion ? 3U : 99U, 32, 0};
      complete_one();  // Genuine completion of ID 2; ID 1 remains pending.
      return 0;
    }
    mock_require(minimum <= pending_count(), "wait exceeds pending reads");
    for (unsigned index = 0; index < minimum; ++index) complete_one();
    // io_uring_enter reports submissions, not completions: to_submit=0 is a
    // successful zero return, even when only one of two reads just completed.
    return 0;
  }
};

Kernel& kernel() {
  mock_require(active_kernel != nullptr, "ring call outside a test");
  return *active_kernel;
}

std::unique_ptr<IoEngine> make_engine(std::vector<BoundPackage>& packages,
                                    void* arena, const std::size_t bytes) {
  packages.resize(1);
  const auto fd = ::open("/dev/null", O_RDONLY | O_CLOEXEC);
  require(fd >= 0, "cannot open fixed-file fixture");
  packages[0].descriptor = UniqueFd(fd);
  const ActivationSettings settings{3, 1, ring_entries, 0,
      IoMode::io_uring_direct, true, BufferRegistration::disabled,
      FaultIntegrity::retained_fd};
  return create_io_engine(settings, packages, arena, bytes);
}

void test_failed_submission_drains_and_ring_can_be_reused(const Scenario scenario) {
  Kernel simulation;
  simulation.scenario = scenario;
  std::array<std::array<std::byte, 32>, 3> arena{};
  std::vector<BoundPackage> packages;
  auto engine = make_engine(packages, arena.data(), sizeof(arena));
  const std::array requests{
      ReadRequest{0, 0, 32, arena[0].data(), 701},
      ReadRequest{0, 32, 32, arena[1].data(), 702},
      ReadRequest{0, 64, 32, arena[2].data(), 703}};
  std::array<ReadCompletion, 3> completions{};
  bool rejected = false;
  try {
    static_cast<void>(engine->read_batch(requests, completions));
  } catch (const mirage::RuntimeError& error) {
    require(simulation.pending_count() == 0,
            "read_batch threw while a submitted Arena read was still pending");
    require(error.code() == mirage::RuntimeErrorCode::io_failure,
            "partial submission returned the wrong error");
    rejected = true;
  }
  require(rejected, "partial submission failure was accepted");
  require(simulation.pending_count() == 0,
          "failed read_batch returned while an Arena read was still pending");
  require(simulation.sq.head == simulation.sq.tail,
          "unconsumed SQEs survived failed batch retirement");

  simulation.scenario = Scenario::success;
  const auto result = engine->read_batch(
      std::span(requests).first(2), std::span(completions).first(2));
  require(result.submitted == 2 && result.completed == 2 &&
              simulation.pending_count() == 0 &&
              completions[0].identity == 701 && completions[1].identity == 702 &&
              completions[0].result_bytes == 32 &&
              completions[1].result_bytes == 32 &&
              arena[0][0] == std::byte{1} && arena[1][0] == std::byte{2},
          "retired ring could not execute a new identity-preserving batch");
}

void test_submission_eintr_is_retried_without_losing_reads(const Scenario scenario) {
  Kernel simulation;
  simulation.scenario = scenario;
  std::array<std::array<std::byte, 32>, 3> arena{};
  std::vector<BoundPackage> packages;
  auto engine = make_engine(packages, arena.data(), sizeof(arena));
  const std::array requests{
      ReadRequest{0, 0, 32, arena[0].data(), 701},
      ReadRequest{0, 32, 32, arena[1].data(), 702},
      ReadRequest{0, 64, 32, arena[2].data(), 703}};
  std::array<ReadCompletion, 3> completions{};
  const auto result = engine->read_batch(requests, completions);
  require(result.submitted == 3 && result.completed == 3 &&
              completions[0].identity == 701 && completions[1].identity == 702 &&
              completions[2].identity == 703 &&
              completions[0].result_bytes == 32 &&
              completions[1].result_bytes == 32 &&
              completions[2].result_bytes == 32 &&
              simulation.pending_count() == 0,
          "EINTR retry lost or duplicated an Arena read");
}

struct CallbackStopped final {};

struct ProgressObservation {
  Kernel& simulation;
  std::span<const ReadRequest> requests;
  std::span<const ReadCompletion> completions;
  std::uint32_t initial_cq_head;
  bool stop_first{false};
  std::array<std::size_t, 3> indices{}, pending{};
  std::size_t count{0};

  static void completed(void* opaque, const std::size_t index) {
    auto& observation = *static_cast<ProgressObservation*>(opaque);
    require(index < observation.requests.size() &&
                observation.count < observation.indices.size(),
            "progress callback index/count exceeded the submitted batch");
    const auto& request = observation.requests[index];
    const auto& completion = observation.completions[index];
    require(completion.identity == request.identity &&
                completion.result_bytes == static_cast<std::int64_t>(request.bytes) &&
                completion.error_number == 0 &&
                !observation.simulation.pending[index] &&
                static_cast<const std::byte*>(request.destination)[0] ==
                    static_cast<std::byte>(index + 1),
            "progress callback preceded its real read or lost caller identity");
    require(observation.simulation.cq.head == static_cast<std::uint32_t>(
                observation.initial_cq_head + observation.count + 1),
            "progress callback did not observe its own committed CQ prefix");
    observation.indices[observation.count] = index;
    observation.pending[observation.count] = observation.simulation.pending_count();
    ++observation.count;
    if (observation.stop_first && observation.count == 1) throw CallbackStopped{};
  }
};

void test_progressive_callbacks_precede_batch_completion_in_cq_order() {
  Kernel simulation;
  simulation.scenario = Scenario::success;
  std::array<std::array<std::byte, 32>, 3> arena{};
  std::vector<BoundPackage> packages;
  auto engine = make_engine(packages, arena.data(), sizeof(arena));
  const std::array requests{
      ReadRequest{0, 0, 32, arena[0].data(), 701},
      ReadRequest{0, 32, 32, arena[1].data(), 702},
      ReadRequest{0, 64, 32, arena[2].data(), 703}};
  std::array<ReadCompletion, 3> completions{};
  ProgressObservation observation{simulation, requests, completions,
                                  simulation.cq.head};
  const auto result = engine->read_batch_progressive(
      requests, completions, {&observation, &ProgressObservation::completed});
  require(result.submitted == 3 && result.completed == 3 &&
              observation.count == 3 &&
              observation.indices == std::array<std::size_t, 3>{2, 1, 0} &&
              observation.pending == std::array<std::size_t, 3>{2, 1, 0} &&
              simulation.pending_count() == 0 &&
              simulation.sq.head == simulation.sq.tail &&
              simulation.cq.head == simulation.cq.tail,
          "progressive reads waited for the whole batch or reordered notifications");
}

void test_throwing_progress_callback_drains_before_rethrow_and_reuse() {
  Kernel simulation;
  simulation.scenario = Scenario::success;
  std::array<std::array<std::byte, 32>, 3> arena{};
  std::vector<BoundPackage> packages;
  auto engine = make_engine(packages, arena.data(), sizeof(arena));
  const std::array requests{
      ReadRequest{0, 0, 32, arena[0].data(), 701},
      ReadRequest{0, 32, 32, arena[1].data(), 702},
      ReadRequest{0, 64, 32, arena[2].data(), 703}};
  std::array<ReadCompletion, 3> completions{};
  ProgressObservation observation{simulation, requests, completions,
                                  simulation.cq.head, true};
  bool rejected = false;
  try {
    static_cast<void>(engine->read_batch_progressive(
        requests, completions, {&observation, &ProgressObservation::completed}));
  } catch (const CallbackStopped&) {
    rejected = true;
    require(simulation.pending_count() == 0 &&
                simulation.sq.head == simulation.sq.tail &&
                simulation.cq.head == simulation.cq.tail &&
                !simulation.closed && !simulation.unmapped,
            "callback exception escaped before outstanding destinations retired");
  }
  require(rejected && observation.count == 1 && observation.indices[0] == 2 &&
              observation.pending[0] == 2,
          "callback exception was replaced, swallowed, or notified again during recovery");
  for (std::size_t index = 0; index < requests.size(); ++index) {
    require(completions[index].identity == requests[index].identity &&
                completions[index].result_bytes == 32 &&
                completions[index].error_number == 0 &&
                arena[index][0] == static_cast<std::byte>(index + 1),
            "callback recovery counted but did not retire the original reads");
  }
  const auto result = engine->read_batch(
      std::span(requests).first(2), std::span(completions).first(2));
  require(result.submitted == 2 && result.completed == 2 &&
              completions[0].identity == 701 && completions[1].identity == 702 &&
              completions[0].result_bytes == 32 && completions[1].result_bytes == 32 &&
              simulation.pending_count() == 0 &&
              simulation.sq.head == simulation.sq.tail &&
              simulation.cq.head == simulation.cq.tail && observation.count == 1,
          "retired callback batch prevented a subsequent legacy read_batch");
}

void test_unprovable_retirement_does_not_return_the_arena(const Scenario scenario) {
  const auto child = ::fork();
  require(child >= 0, "fork failed for I/O fail-closed test");
  if (child == 0) {
    // Reuse the CUDA platform suite's terminate sentinel. A mock violation,
    // ordinary exception, early cleanup, or timeout has a different outcome.
    std::set_terminate([] {
      const auto* state = active_kernel;
      ::_exit(state != nullptr && state->pending_count() != 0 &&
                      !state->closed && !state->unmapped ? 86 : 88);
    });
    ::alarm(5);
    Kernel simulation;
    simulation.scenario = scenario;
    std::array<std::array<std::byte, 32>, 3> arena{};
    std::vector<BoundPackage> packages;
    try {
      auto engine = make_engine(packages, arena.data(), sizeof(arena));
      const std::array requests{
          ReadRequest{0, 0, 32, arena[0].data(), 701},
          ReadRequest{0, 32, 32, arena[1].data(), 702},
          ReadRequest{0, 64, 32, arena[2].data(), 703}};
      std::array<ReadCompletion, 3> completions{};
      static_cast<void>(engine->read_batch(requests, completions));
    } catch (...) {
      ::_exit(87);  // Throwing would let PackageRuntime abort/reuse the Arena.
    }
    ::_exit(89);
  }
  int status = 0;
  pid_t waited;
  do {
    waited = ::waitpid(child, &status, 0);
  } while (waited < 0 && errno == EINTR);
  require(waited == child, "waitpid failed for I/O fail-closed test");
  if (!WIFEXITED(status) || WEXITSTATUS(status) != 86) {
    std::fprintf(stderr, "I/O scenario %d child status %d\n",
                 static_cast<int>(scenario), status);
  }
  require(WIFEXITED(status) && WEXITSTATUS(status) == 86,
          "unprovable I/O retirement returned, cleaned up, or failed to terminate");
}

}  // namespace

extern "C" long __wrap_syscall(const long number, ...) {
  auto& state = kernel();
  va_list args;
  va_start(args, number);
  if (number == __NR_io_uring_setup) {
    const auto count = va_arg(args, unsigned);
    auto* parameters = va_arg(args, io_uring_params*);
    va_end(args);
    mock_require(count == ring_entries, "unexpected ring depth");
    parameters->sq_entries = ring_entries;
    parameters->cq_entries = 8;
    parameters->sq_off.head = offsetof(SubmissionRing, head);
    parameters->sq_off.tail = offsetof(SubmissionRing, tail);
    parameters->sq_off.ring_mask = offsetof(SubmissionRing, mask);
    parameters->sq_off.ring_entries = offsetof(SubmissionRing, entries);
    parameters->sq_off.array = offsetof(SubmissionRing, array);
    parameters->cq_off.head = offsetof(CompletionRing, head);
    parameters->cq_off.tail = offsetof(CompletionRing, tail);
    parameters->cq_off.ring_mask = offsetof(CompletionRing, mask);
    parameters->cq_off.ring_entries = offsetof(CompletionRing, entries);
    parameters->cq_off.overflow = offsetof(CompletionRing, overflow);
    parameters->cq_off.cqes = offsetof(CompletionRing, cqes);
    return ring_fd;
  }
  const auto fd = va_arg(args, int);
  mock_require(fd == ring_fd, "unexpected ring descriptor");
  if (number == __NR_io_uring_register) {
    const auto operation = va_arg(args, unsigned);
    const auto* descriptors =
        static_cast<const int*>(va_arg(args, const void*));
    const auto count = va_arg(args, unsigned);
    va_end(args);
    mock_require(operation == IORING_REGISTER_FILES && count == 1 &&
                     descriptors[0] >= 0,
                 "unexpected fixed-file registration");
    return 0;
  }
  mock_require(number == __NR_io_uring_enter, "unexpected system call");
  const auto submit = va_arg(args, unsigned);
  const auto minimum = va_arg(args, unsigned);
  const auto flags = va_arg(args, unsigned);
  va_end(args);
  return state.enter(submit, minimum, flags);
}

extern "C" void* __wrap_mmap(void* address, const std::size_t bytes,
                             const int protection, const int flags,
                             const int fd, const off_t offset) {
  if (fd != ring_fd) {
    return __real_mmap(address, bytes, protection, flags, fd, offset);
  }
  auto& state = kernel();
  if (offset == IORING_OFF_SQ_RING) return &state.sq;
  if (offset == IORING_OFF_CQ_RING) return &state.cq;
  mock_require(offset == IORING_OFF_SQES, "unexpected ring mapping");
  return state.sqes.data();
}

extern "C" int __wrap_munmap(void* address, const std::size_t bytes) {
  if (active_kernel != nullptr &&
      (address == &active_kernel->sq || address == &active_kernel->cq ||
       address == active_kernel->sqes.data())) {
    active_kernel->unmapped = true;
    return 0;
  }
  return __real_munmap(address, bytes);
}

extern "C" int __wrap_close(const int fd) {
  if (fd != ring_fd) return __real_close(fd);
  kernel().closed = true;
  return 0;
}

int main() {
  try {
    test_failed_submission_drains_and_ring_can_be_reused(Scenario::partial_submit);
    test_failed_submission_drains_and_ring_can_be_reused(
        Scenario::zero_consumed_error);
    test_failed_submission_drains_and_ring_can_be_reused(
        Scenario::consumed_before_error);
    test_failed_submission_drains_and_ring_can_be_reused(Scenario::recovery_eintr);
    test_submission_eintr_is_retried_without_losing_reads(Scenario::submission_eintr);
    test_submission_eintr_is_retried_without_losing_reads(
        Scenario::consumed_before_eintr);
    test_progressive_callbacks_precede_batch_completion_in_cq_order();
    test_throwing_progress_callback_drains_before_rethrow_and_reuse();
    test_unprovable_retirement_does_not_return_the_arena(
        Scenario::permanent_wait_error);
    test_unprovable_retirement_does_not_return_the_arena(
        Scenario::duplicate_completion);
    test_unprovable_retirement_does_not_return_the_arena(
        Scenario::unknown_completion);
    test_unprovable_retirement_does_not_return_the_arena(
        Scenario::unsubmitted_completion);
    test_unprovable_retirement_does_not_return_the_arena(Scenario::recovery_duplicate);
    test_unprovable_retirement_does_not_return_the_arena(Scenario::recovery_unknown);
    std::cout << "io_uring recovery tests passed\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "io_uring recovery test failed: " << error.what() << '\n';
    return 1;
  }
}
