// Fail-stop of a TP2 serving process: the first failure a rank sees (its own
// exception, the peer's closed connection, an NCCL asynchronous error) is
// reported on the log and the process exits with fail_stop_exit_status within
// `grace`, also when the rank is idle (rank 0 waiting for the next request) or
// when unwinding blocks on the lost peer. A frontend then sees the backend
// exit instead of a silent one. An orderly exit before the timer (an error
// status of its own) wins.
#pragma once

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <ostream>
#include <string>
#include <thread>
#include <utility>

namespace mirage::tp2_serving {

inline constexpr int fail_stop_exit_status = 4;

class FailStop final {
 public:
  // `log` must live until the process ends (std::cerr): the timer writes to it.
  explicit FailStop(std::string label, std::ostream& log,
                    std::chrono::milliseconds grace = std::chrono::seconds(3))
      : label_(std::move(label)), log_(log), grace_(grace) {}
  FailStop(const FailStop&) = delete;
  FailStop& operator=(const FailStop&) = delete;

  // Thread-safe; the first call reports `why` and arms the exit timer, later
  // calls do nothing. The caller then aborts what it owns (collectives, links).
  void fail(const std::string& why) noexcept {
    if (failed_.exchange(true)) return;
    try {
      log_ << (label_ + " fail-stop: " + why + "; exiting with status " +
               std::to_string(fail_stop_exit_status) + " within " +
               std::to_string(grace_.count()) + " ms\n")
           << std::flush;
      std::thread([label = label_, &log = log_, grace = grace_] {
        std::this_thread::sleep_for(grace);
        try {
          log << (label + " fail-stop: exiting\n") << std::flush;
        } catch (...) {
        }
        std::_Exit(fail_stop_exit_status);
      }).detach();
    } catch (...) {
      std::_Exit(fail_stop_exit_status);
    }
  }

  [[nodiscard]] bool failed() const noexcept { return failed_.load(); }

 private:
  std::string label_;
  std::ostream& log_;
  std::chrono::milliseconds grace_;
  std::atomic_bool failed_{false};
};

}  // namespace mirage::tp2_serving
