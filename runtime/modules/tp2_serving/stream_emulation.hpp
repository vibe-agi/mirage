// Host emulation of the stream-ordered collective's device seam (module S4,
// stream_protocol.hpp) for the CPU tests: an emulated stream is one worker
// thread that runs the enqueued operations in order, as a GPU stream runs its
// work, while the enqueuing thread runs ahead without waiting.
//   - wait: a GEQ acquire on the words (cyclic compare, as cuStreamWaitValue32
//     GEQ), satisfied by whoever writes the word: the peer's stream, a proxy
//     thread, or a failing rank's release value (the abort path that ships);
//   - write: a release store;
//   - publish / consume: the same element code as the CUDA kernels
//     (stream_record_matches / stream_round_admitted / stream_consume_element);
//     a refused consume "traps": the stream drops everything after it and
//     reports the failure at synchronize(), like a sticky context error.
// A jitter seed makes every operation sleep a random 0..jitter microseconds
// first, so ranks drift apart and the slot back-pressure is exercised. A trap
// is sticky for the whole process, as a CUDA context error is: every later
// operation on any stream of the process fails.
#pragma once

#include "stream_protocol.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <functional>
#include <mutex>
#include <random>
#include <thread>

namespace mirage::tp2_serving {

// The process's emulated context: trapped once any stream trapped.
inline std::atomic_bool& host_context_trapped() noexcept {
  static std::atomic_bool trapped{false};
  return trapped;
}

class HostStream final {
 public:
  explicit HostStream(std::uint32_t seed = 0, std::uint32_t jitter_us = 0)
      : random_(seed), jitter_us_(jitter_us), worker_([this] { run(); }) {}
  HostStream(const HostStream&) = delete;
  HostStream& operator=(const HostStream&) = delete;
  ~HostStream() {
    stopping_.store(true);  // a wait in progress gives up
    {
      const std::lock_guard lock(mutex_);
      stop_ = true;
    }
    changed_.notify_all();
    worker_.join();
  }

  // An operation: false = a trap (the rest is dropped, synchronize fails).
  void enqueue(std::function<bool(const std::atomic_bool& stop)> op) {
    {
      const std::lock_guard lock(mutex_);
      if (host_context_trapped().load()) trapped_ = true;
      if (trapped_) return;
      queue_.push_back(std::move(op));
    }
    changed_.notify_all();
  }
  // Waits until everything enqueued ran (or the stream trapped); true when
  // nothing trapped. Bounded: false after `timeout` too (`timed_out()`).
  bool synchronize(std::chrono::milliseconds timeout = std::chrono::seconds(60)) {
    std::unique_lock lock(mutex_);
    const bool done = changed_.wait_for(lock, timeout, [this] { return trapped_ || (queue_.empty() && !busy_); });
    timed_out_ = !done;
    return done && !trapped_;
  }
  [[nodiscard]] bool trapped() const {
    const std::lock_guard lock(mutex_);
    return trapped_;
  }
  [[nodiscard]] bool timed_out() const {
    const std::lock_guard lock(mutex_);
    return timed_out_;
  }

 private:
  void run() {
    std::unique_lock lock(mutex_);
    for (;;) {
      changed_.wait(lock, [this] { return stop_ || !queue_.empty(); });
      if (stop_) return;
      auto op = std::move(queue_.front());
      queue_.pop_front();
      busy_ = true;
      const auto jitter = jitter_us_ ? std::uniform_int_distribution<std::uint32_t>(0, jitter_us_)(random_) : 0U;
      lock.unlock();
      if (jitter > jitter_us_ / 2) std::this_thread::sleep_for(std::chrono::microseconds(jitter));
      const bool ok = op(stopping_);
      lock.lock();
      busy_ = false;
      if (!ok) {
        trapped_ = true;
        host_context_trapped().store(true);
        queue_.clear();
      }
      changed_.notify_all();
    }
  }

  mutable std::mutex mutex_;
  std::condition_variable changed_;
  std::deque<std::function<bool(const std::atomic_bool&)>> queue_;
  bool stop_{}, busy_{}, trapped_{}, timed_out_{};
  std::atomic_bool stopping_{false};
  std::mt19937 random_;
  std::uint32_t jitter_us_{};
  std::thread worker_;
};

namespace stream_emulation_detail {

inline std::uint64_t clock_ns() noexcept {
  return static_cast<std::uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
          .count());
}
inline HostStream& of(void* stream) noexcept { return *static_cast<HostStream*>(stream); }

}  // namespace stream_emulation_detail

// "Device" addresses are host addresses; `stream` is a HostStream*.
[[nodiscard]] inline const StreamDevice& host_stream_device() noexcept {
  using namespace stream_emulation_detail;
  static const StreamDevice device{
      [](void* host, std::size_t, void** mapped) noexcept {
        *mapped = host;
        return true;
      },
      [](void*) noexcept {},
      [](void* stream, const StreamWaits& waits) noexcept {
        try {
          of(stream).enqueue([waits](const std::atomic_bool& stop) {
            for (std::uint32_t i = 0; i < waits.count; ++i)
              for (std::uint32_t spins = 0;
                   !stream_reached(std::atomic_ref<std::uint32_t>(*waits.word[i]).load(std::memory_order_acquire),
                                   waits.value[i]);
                   ++spins) {
                if (stop.load()) return false;
                if (spins < 64)
                  std::this_thread::yield();
                else
                  std::this_thread::sleep_for(std::chrono::microseconds(20));
              }
            return true;
          });
          return true;
        } catch (...) {
          return false;
        }
      },
      [](void* stream, std::uint32_t* word, std::uint32_t value) noexcept {
        try {
          of(stream).enqueue([word, value](const std::atomic_bool&) {
            std::atomic_ref<std::uint32_t>(*word).store(value, std::memory_order_release);
            return true;
          });
          return true;
        } catch (...) {
          return false;
        }
      },
      [](void* stream, const StreamPublish& publish) noexcept {
        try {
          of(stream).enqueue([publish](const std::atomic_bool&) {
            if (publish.bytes) std::memcpy(publish.slot, publish.input, publish.bytes);
            // The record after the data, its round last (as the kernel commits it).
            auto value = publish.value;
            value.publish_ns = clock_ns();
            const auto round = value.round;
            value.round = publish.record->round;
            *publish.record = value;
            std::atomic_ref<std::uint32_t>(publish.record->round).store(round, std::memory_order_release);
            return true;
          });
          return true;
        } catch (...) {
          return false;
        }
      },
      [](void* stream, const StreamConsume& consume) noexcept {
        try {
          of(stream).enqueue([consume](const std::atomic_bool&) {
            std::atomic_thread_fence(std::memory_order_acquire);
            const auto start = clock_ns();
            if (!stream_round_admitted(consume)) return false;  // the kernel's __trap
            for (std::uint64_t i = 0; i < consume.expect.n; ++i) stream_consume_element(consume, i);
            if (consume.stats != nullptr && consume.own != nullptr) {
              std::atomic_ref<unsigned long long>(consume.stats[0]).fetch_add(1, std::memory_order_relaxed);
              std::atomic_ref<unsigned long long>(consume.stats[1])
                  .fetch_add(start - stream_load(&consume.own->publish_ns), std::memory_order_relaxed);
            }
            return true;
          });
          return true;
        } catch (...) {
          return false;
        }
      },
      [](void*) noexcept { return false; },
      "host"};
  return device;
}

}  // namespace mirage::tp2_serving
