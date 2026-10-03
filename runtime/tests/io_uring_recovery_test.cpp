#include "io_engine.hpp"

#include <linux/io_uring.h>

#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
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
#include <mutex>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <vector>

// Links the real I/O engine with GNU ld --wrap=syscall/mmap/munmap/close. Only
// the kernel side of the ring is simulated; create_io_engine, submit, reap,
// the SQ-head retirement rule and the completion identity checks are the
// production implementations. The completion eventfd is a real eventfd.
extern "C" void* __real_mmap(void*, std::size_t, int, int, int, off_t);
extern "C" int __real_munmap(void*, std::size_t);
extern "C" int __real_close(int);

namespace {

using namespace mirage::detail;
using namespace std::chrono_literals;
constexpr int ring_fd = 9001;
constexpr std::uint32_t ring_entries = 4;
constexpr auto ring_begin = std::numeric_limits<std::uint32_t>::max() - 1U;

void require(const bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

void mock_require(const bool condition, const char* message) {
  if (condition) return;
  std::fprintf(stderr, "invalid I/O mock interaction: %s\n", message);
  std::_Exit(93);  // Distinct from the production terminate sentinel below.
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
  success,
  deferred,              // reads complete later, from another thread
  partial_submit,        // enter consumes 2 of 3, then fails
  zero_consumed_error,   // enter fails and consumes nothing
  consumed_before_error, // enter consumes 2 and fails in the same call
  submission_eintr,      // enter is interrupted before consuming
  consumed_before_eintr, // enter consumes 1, then reports EINTR
  unknown_completion,    // CQE identity was never submitted
  duplicate_completion,  // CQE identity completes twice
  overflow,              // the kernel dropped a completion
};

struct Kernel;
Kernel* active_kernel{};

struct Kernel {
  SubmissionRing sq;
  CompletionRing cq;
  std::array<io_uring_sqe, ring_entries> sqes{};
  std::array<io_uring_sqe, 8> pending_reads{};
  std::array<bool, 8> pending{};
  Scenario scenario{Scenario::success};
  unsigned submit_calls{0};
  int eventfd{-1};
  bool closed{false};
  bool unmapped{false};
  std::mutex mutex;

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
      mock_require(request.opcode == IORING_OP_READ && request.flags == IOSQE_FIXED_FILE &&
                       request.fd == 0 && request.user_data > 0 && request.user_data <= 8,
                   "read SQE differs from the fixed-file contract");
      mock_require(!pending[request.user_data - 1], "reused a pending identity");
      pending_reads[request.user_data - 1] = request;
      pending[request.user_data - 1] = true;
      ++sq.head;
    }
  }

  void post(const std::uint64_t identity, const std::int32_t result) {
    cq.cqes[cq.tail & cq.mask] = io_uring_cqe{identity, result, 0};
    __atomic_store_n(&cq.tail, cq.tail + 1, __ATOMIC_RELEASE);
    const std::uint64_t one = 1;
    mock_require(::write(eventfd, &one, sizeof(one)) == sizeof(one), "eventfd signal failed");
  }

  // Completes pending reads highest identity first: callers must match
  // completions by identity, not by CQ order.
  void complete_all() {
    for (std::size_t index = pending.size(); index-- != 0;) {
      if (!pending[index]) continue;
      const auto& request = pending_reads[index];
      std::memset(reinterpret_cast<void*>(request.addr),
                  static_cast<int>(request.user_data), request.len);
      pending[index] = false;
      post(request.user_data, static_cast<std::int32_t>(request.len));
    }
  }

  long enter(const unsigned submit, const unsigned minimum, const unsigned flags) {
    std::lock_guard lock(mutex);
    mock_require(submit != 0 && minimum == 0 && flags == 0,
                 "the engine must wait on its eventfd, not in io_uring_enter");
    const auto call = submit_calls++;
    switch (scenario) {
      case Scenario::partial_submit:
        if (call == 0) {
          consume(2);
          complete_all();
          return 2;
        }
        errno = EIO;
        return -1;
      case Scenario::zero_consumed_error:
        errno = EIO;
        return -1;
      case Scenario::consumed_before_error:
        // A failed enter may have consumed SQEs: the shared SQ head, not the
        // syscall result, describes which destinations are live.
        consume(2);
        complete_all();
        errno = EIO;
        return -1;
      case Scenario::submission_eintr:
        if (call == 0) {
          errno = EINTR;
          return -1;
        }
        break;
      case Scenario::consumed_before_eintr:
        if (call == 0) {
          consume(1);
          errno = EINTR;
          return -1;
        }
        break;
      default:
        break;
    }
    consume(submit);
    if (scenario == Scenario::deferred) return submit;
    if (scenario == Scenario::unknown_completion) {
      post(99, 32);
      return submit;
    }
    if (scenario == Scenario::duplicate_completion) {
      complete_all();
      post(1, 32);
      return submit;
    }
    if (scenario == Scenario::overflow) {
      ++cq.overflow;
      return submit;
    }
    complete_all();
    return submit;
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
  const ActivationSettings settings{3, 1, ring_entries, 0, IoMode::io_uring_direct, true,
                                    BufferRegistration::disabled, FaultIntegrity::retained_fd};
  return create_io_engine(settings, packages, arena, bytes, ring_entries);
}

struct Fixture {
  Kernel simulation;
  std::array<std::array<std::byte, 32>, 3> arena{};
  std::vector<BoundPackage> packages;
  std::unique_ptr<IoEngine> engine;
  std::array<ReadRequest, 3> requests{};

  explicit Fixture(const Scenario scenario) {
    simulation.scenario = scenario;
    engine = make_engine(packages, arena.data(), sizeof(arena));
    for (std::size_t index = 0; index < 3; ++index) {
      requests[index] = ReadRequest{0, index * 32, 32, arena[index].data(), index + 1};
    }
  }

  // Reaps until n completions arrived; returns them indexed by identity.
  std::array<ReadCompletion, 3> reap_all(const std::size_t count) {
    std::array<ReadCompletion, 3> by_identity{};
    std::array<ReadCompletion, 4> out{};
    std::size_t seen = 0;
    while (seen < count) {
      const auto got = engine->reap(out, true);
      for (std::size_t index = 0; index < got; ++index) {
        const auto identity = out[index].identity;
        require(identity >= 1 && identity <= 3, "completion identity is out of range");
        by_identity[identity - 1] = out[index];
      }
      seen += got;
    }
    return by_identity;
  }
};

void test_out_of_order_completions_keep_identity() {
  Fixture fixture(Scenario::success);
  fixture.engine->submit(fixture.requests);
  require(fixture.engine->in_flight() == 3, "submitted reads are not in flight");
  const auto completions = fixture.reap_all(3);
  for (std::size_t index = 0; index < 3; ++index) {
    require(completions[index].result_bytes == 32 && completions[index].error_number == 0 &&
                fixture.arena[index][0] == static_cast<std::byte>(index + 1),
            "completion lost its identity or its destination");
  }
  require(fixture.engine->in_flight() == 0 &&
              fixture.simulation.sq.head == fixture.simulation.sq.tail,
          "reaped reads remained in flight");
}

void test_unconsumed_reads_fail_and_the_ring_is_reusable(const Scenario scenario,
                                                          const std::size_t consumed) {
  Fixture fixture(scenario);
  fixture.engine->submit(fixture.requests);
  const auto completions = fixture.reap_all(3);
  std::size_t succeeded = 0;
  for (std::size_t index = 0; index < 3; ++index) {
    if (completions[index].error_number == 0) {
      require(completions[index].result_bytes == 32, "consumed read lost its bytes");
      ++succeeded;
    } else {
      require(completions[index].error_number == EIO && completions[index].result_bytes == -1,
              "unconsumed read was not reported as the submission error");
    }
  }
  require(succeeded == consumed, "consumed/unconsumed split differs from the SQ head");
  require(fixture.simulation.sq.head == fixture.simulation.sq.tail &&
              fixture.simulation.pending_count() == 0 && fixture.engine->in_flight() == 0,
          "unconsumed SQEs survived retirement");
  fixture.simulation.scenario = Scenario::success;
  fixture.engine->submit(std::span(fixture.requests).first(2));
  const auto reuse = fixture.reap_all(2);
  require(reuse[0].result_bytes == 32 && reuse[1].result_bytes == 32,
          "retired ring could not execute a new identity-preserving batch");
}

void test_interrupted_submission_is_retried(const Scenario scenario) {
  Fixture fixture(scenario);
  fixture.engine->submit(fixture.requests);
  const auto completions = fixture.reap_all(3);
  for (const auto& completion : completions) {
    require(completion.error_number == 0 && completion.result_bytes == 32,
            "EINTR retry lost or duplicated a read");
  }
  require(fixture.simulation.submit_calls == 2, "EINTR was not retried exactly once");
}

void test_blocking_reap_waits_for_eventfd_and_wake() {
  Fixture fixture(Scenario::deferred);
  fixture.engine->submit(fixture.requests);
  std::array<ReadCompletion, 4> out{};
  require(fixture.engine->reap(out, false) == 0, "non-blocking reap invented a completion");
  std::thread completer([&] {
    std::this_thread::sleep_for(20ms);
    std::lock_guard lock(fixture.simulation.mutex);
    fixture.simulation.complete_all();
  });
  const auto completions = fixture.reap_all(3);
  completer.join();
  for (const auto& completion : completions) {
    require(completion.result_bytes == 32, "deferred completion differs");
  }
  // A wake with reads still in flight returns without a completion.
  fixture.engine->submit(std::span(fixture.requests).first(1));
  std::thread waker([&] {
    std::this_thread::sleep_for(20ms);
    fixture.engine->wake();
  });
  std::size_t got = 1;
  while (got != 0) got = fixture.engine->reap(out, true);
  waker.join();
  require(fixture.engine->in_flight() == 1, "wake lost the in-flight read");
  {
    std::lock_guard lock(fixture.simulation.mutex);
    fixture.simulation.complete_all();
  }
  static_cast<void>(fixture.reap_all(1));
}

// A completion the engine cannot account for proves nothing about which
// Arena destinations are still being written: the engine must terminate,
// never return (the caller would reuse slots) and never unmap first.
void test_unprovable_completion_terminates(const Scenario scenario) {
  const auto child = ::fork();
  require(child >= 0, "fork failed for I/O fail-closed test");
  if (child == 0) {
    std::set_terminate([] {
      const auto* state = active_kernel;
      ::_exit(state != nullptr && !state->closed && !state->unmapped ? 86 : 88);
    });
    ::alarm(5);
    try {
      Fixture fixture(scenario);
      fixture.engine->submit(fixture.requests);
      std::array<ReadCompletion, 4> out{};
      for (int round = 0; round < 8; ++round) static_cast<void>(fixture.engine->reap(out, false));
    } catch (...) {
      ::_exit(87);  // Throwing would let the store free the Arena.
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
    std::fprintf(stderr, "I/O scenario %d child status %d\n", static_cast<int>(scenario), status);
  }
  require(WIFEXITED(status) && WEXITSTATUS(status) == 86,
          "unprovable completion returned, cleaned up, or failed to terminate");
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
    const auto* value = static_cast<const int*>(va_arg(args, const void*));
    const auto count = va_arg(args, unsigned);
    va_end(args);
    if (operation == IORING_REGISTER_EVENTFD) {
      mock_require(count == 1 && value[0] >= 0, "unexpected eventfd registration");
      state.eventfd = value[0];
      return 0;
    }
    mock_require(operation == IORING_REGISTER_FILES && count == 1 && value[0] >= 0,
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

extern "C" void* __wrap_mmap(void* address, const std::size_t bytes, const int protection,
                             const int flags, const int fd, const off_t offset) {
  if (fd != ring_fd) return __real_mmap(address, bytes, protection, flags, fd, offset);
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
    test_out_of_order_completions_keep_identity();
    test_unconsumed_reads_fail_and_the_ring_is_reusable(Scenario::partial_submit, 2);
    test_unconsumed_reads_fail_and_the_ring_is_reusable(Scenario::zero_consumed_error, 0);
    test_unconsumed_reads_fail_and_the_ring_is_reusable(Scenario::consumed_before_error, 2);
    test_interrupted_submission_is_retried(Scenario::submission_eintr);
    test_interrupted_submission_is_retried(Scenario::consumed_before_eintr);
    test_blocking_reap_waits_for_eventfd_and_wake();
    test_unprovable_completion_terminates(Scenario::unknown_completion);
    test_unprovable_completion_terminates(Scenario::duplicate_completion);
    test_unprovable_completion_terminates(Scenario::overflow);
    std::cout << "io_uring recovery tests passed\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "io_uring recovery test failed: " << error.what() << '\n';
    return 1;
  }
}
