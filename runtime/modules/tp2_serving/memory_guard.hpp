// Memory Rule H4 inside a TP2 serving backend (the service only admits): with
// MemAvailable below `refuse` a new request is refused before it touches its
// slot (SessionEngine reports an error), below `cancel` the running request is
// cancelled (it ends as "cancelled" with a consistent history), below `abort`
// the process exits at once, which fails the peer rank's control link and
// collectives too. Rank 0 coordinates refusal/cancellation from both hosts;
// every rank watches for abort on its own host. Limits: MIRAGE_TP2_H4_{REFUSE,CANCEL,ABORT}_GIB (default
// 8 / 6 / 4 GiB; refuse = the Rule H host floor, mirage.rule_h.OS_FLOOR_BYTES).
#pragma once

#include "session_backend_service.hpp"

#include <atomic>
#include <charconv>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <mutex>
#include <ostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <unistd.h>

namespace mirage::tp2_serving {

// /proc/meminfo MemAvailable in bytes (0 when unreadable: treated as no memory).
inline std::uint64_t mem_available_bytes() {
  std::ifstream meminfo("/proc/meminfo");
  std::string key, unit;
  std::uint64_t value{};
  while (meminfo >> key >> value >> unit)
    if (key == "MemAvailable:") return value * 1024;
  return 0;
}

class MemoryGuard final {
 public:
  struct Snapshot final {
    std::uint64_t available;
    bool refuse;
    bool cancel;
  };

  struct Limits final {
    std::uint64_t refuse{8ULL << 30}, cancel{6ULL << 30}, abort{4ULL << 30};
  };

  static Limits limits_from_environment() {
    const auto gib = [](const char* name, std::uint64_t fallback) {
      const char* text = std::getenv(name);
      if (!text || !*text) return fallback;
      const std::string_view value(text);
      std::uint64_t parsed{};
      const auto [end, error] = std::from_chars(value.data(), value.data() + value.size(), parsed);
      if (error != std::errc{} || end != value.data() + value.size() || parsed > 4096)
        throw std::runtime_error(std::string(name) + " must be a whole number of GiB");
      return parsed << 30;
    };
    Limits limits;
    limits.refuse = gib("MIRAGE_TP2_H4_REFUSE_GIB", limits.refuse);
    limits.cancel = gib("MIRAGE_TP2_H4_CANCEL_GIB", limits.cancel);
    limits.abort = gib("MIRAGE_TP2_H4_ABORT_GIB", limits.abort);
    if (!(limits.abort <= limits.cancel && limits.cancel <= limits.refuse))
      throw std::runtime_error("Memory Rule H4 limits must satisfy abort <= cancel <= refuse");
    return limits;
  }

  // `label` prefixes the log lines ("V4.1 rank 0"). The watchdog samples
  // `available` every `period`.
  MemoryGuard(Limits limits, std::string label, std::ostream& log,
              std::function<std::uint64_t()> available = mem_available_bytes,
              std::chrono::milliseconds period = std::chrono::milliseconds(200))
      : limits_(limits), label_(std::move(label)), log_(log), available_(std::move(available)),
        period_(period), thread_([this] { loop(); }) {}

  ~MemoryGuard() {
    {
      std::lock_guard lock(mutex_);
      stop_ = true;
    }
    wake_.notify_all();
    thread_.join();
  }
  MemoryGuard(const MemoryGuard&) = delete;
  MemoryGuard& operator=(const MemoryGuard&) = delete;

  [[nodiscard]] Snapshot sample() const {
    const auto available = available_();
    return {available, available < limits_.refuse, available < limits_.cancel};
  }

  // Only the currently watched request is affected; a later request starts fresh.
  void observe_peer(const Snapshot& peer) {
    std::lock_guard lock(mutex_);
    if (peer.cancel && active_) active_->store(true, std::memory_order_release);
  }

  // Rank 0, before a request touches its slot.
  void admit() const {
    const auto available = available_();
    if (available < limits_.refuse)
      throw model_service::RequestRejected(
          "Memory Rule H4: MemAvailable " + gib(available) + " GiB is below " + gib(limits_.refuse) +
          " GiB; the backend refuses new work");
  }

  // Rank 0: the running request's cancel flag (nullptr: none).
  void watch(std::atomic_bool* cancel) noexcept {
    std::lock_guard lock(mutex_);
    active_ = cancel;
  }

  [[nodiscard]] const Limits& limits() const noexcept { return limits_; }

 private:
  static std::string gib(std::uint64_t bytes) {
    char text[32];
    std::snprintf(text, sizeof(text), "%.1f", static_cast<double>(bytes) / static_cast<double>(1ULL << 30));
    return text;
  }

  void loop() {
    std::unique_lock lock(mutex_);
    while (!wake_.wait_for(lock, period_, [this] { return stop_; })) {
      const auto available = available_();
      if (available < limits_.abort) {
        log_ << label_ << " Memory Rule H4: MemAvailable " << gib(available) << " GiB is below "
             << gib(limits_.abort) << " GiB; aborting the backend" << std::endl;
        std::_Exit(3);
      }
      if (available < limits_.cancel && active_ != nullptr &&
          !active_->exchange(true, std::memory_order_acq_rel)) {
        log_ << label_ << " Memory Rule H4: MemAvailable " << gib(available) << " GiB is below "
             << gib(limits_.cancel) << " GiB; cancelling the running request" << std::endl;
      }
    }
  }

  Limits limits_;
  std::string label_;
  std::ostream& log_;
  std::function<std::uint64_t()> available_;
  std::chrono::milliseconds period_;
  std::mutex mutex_;
  std::condition_variable wake_;
  bool stop_{};
  std::atomic_bool* active_{};
  std::thread thread_;  // last: starts after every member it reads
};

}  // namespace mirage::tp2_serving
