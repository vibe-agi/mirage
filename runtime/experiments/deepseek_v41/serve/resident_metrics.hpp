#pragma once

// Pure-host, rank-cumulative diagnostics. No backend dependency, timer, worker,
// GPU synchronization or per-request attribution. Owned by run_session and
// explicitly closed before the snapshot provider's resources are destroyed.
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

namespace mirage::experiments::deepseek_v41::serve {

struct ResidentMetricsConfig final {
  std::filesystem::path directory;
  std::uint64_t interval_ms = 1000;
  std::uint64_t max_bytes = 16 * 1024 * 1024;
  std::uint32_t rank = 0;
  std::uint32_t world = 2;  // the tensor-parallel world: 2 (pair) or 4 (TP4 group)

  [[nodiscard]] bool enabled() const noexcept { return !directory.empty(); }
  [[nodiscard]] bool valid_rank() const noexcept { return (world == 2 || world == 4) && rank < world; }
  static ResidentMetricsConfig from_environment(
      bool resident_serving, std::uint32_t rank, std::uint32_t world,
      const std::function<const char*(const char*)>& get = std::getenv) {
    ResidentMetricsConfig result;
    result.rank = rank;
    result.world = world;
    const char* dir = get("MIRAGE_V41_RESIDENT_METRICS_DIR");
    if (!dir) return result;
    if (!*dir || !resident_serving)
      throw std::runtime_error("resident metrics require a nonempty directory and resident serving");
    result.directory = dir;
    const auto number = [&get](const char* name, std::uint64_t fallback,
                               std::uint64_t lo, std::uint64_t hi) {
      const char* text = get(name);
      if (!text) return fallback;
      const std::string_view view(text);
      std::uint64_t value = 0;
      const auto [end, error] = std::from_chars(view.data(), view.data() + view.size(), value);
      if (view.empty() || error != std::errc{} || end != view.data() + view.size() ||
          value < lo || value > hi)
        throw std::runtime_error(std::string(name) + " is outside its allowed integer range");
      return value;
    };
    result.interval_ms = number("MIRAGE_V41_RESIDENT_METRICS_INTERVAL_MS", 1000, 1000, 60000);
    result.max_bytes = number("MIRAGE_V41_RESIDENT_METRICS_MAX_MB", 16, 1, 256) * 1024 * 1024;
    if (!result.valid_rank()) throw std::runtime_error("resident metrics rank is outside the TP world");
    return result;
  }
};

// Defaults use the real host/filesystem. Tests can deterministically exercise
// elapsed/eligibility and low-level partial-write failures on real owned files.
struct ResidentMetricsSeams final {
  std::function<std::uint64_t()> monotonic_ns = [] {
    return static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count());
  };
  std::function<std::uint64_t()> wall_ns = [] {
    return static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::system_clock::now().time_since_epoch()).count());
  };
  std::function<ssize_t(int, const void*, std::size_t)> write = ::write;
  std::function<void(std::string_view)> notice = [](std::string_view reason) {
    std::fprintf(stderr, "V4.1 resident metrics disabled: %.*s\n",
                 static_cast<int>(reason.size()), reason.data());
  };
};

enum class ResidentMetricsStatus { disabled, active, closed, failed, capped };

class ResidentMetrics final {
 public:
  using Json = nlohmann::json;
  // Provider returns current expert_store and an explicit Engram availability
  // object. It must throw when a required snapshot is unavailable, never return
  // fabricated zero counters. Only native integration knows backend types.
  using Provider = std::function<Json()>;

  ResidentMetrics(ResidentMetricsConfig config, Provider provider, ResidentMetricsSeams seams = {})
      : config_(std::move(config)), provider_(std::move(provider)), seams_(std::move(seams)) {
    if (!config_.enabled()) return;
    // One file per rank of the admitted TP world (2 or 4).
    if (config_.interval_ms < 1000 || config_.interval_ms > 60000 ||
        config_.max_bytes < 1024 * 1024 || config_.max_bytes > 256 * 1024 * 1024 ||
        !config_.valid_rank())
      throw std::runtime_error("invalid resident metrics configuration (rank outside the TP world)");
    const std::string name = "rank-" + std::to_string(config_.rank) + ".metrics.jsonl";
    const int directory = ::open(config_.directory.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (directory < 0) throw std::runtime_error("cannot open resident metrics directory");
    fd_ = ::openat(directory, name.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
    ::close(directory);
    if (fd_ < 0) throw std::runtime_error("cannot exclusively create resident metrics file");
    struct stat file{};
    if (::fstat(fd_, &file) != 0 || !S_ISREG(file.st_mode) || ::fchmod(fd_, 0600) != 0) {
      ::close(fd_); fd_ = -1;
      throw std::runtime_error("resident metrics require a private regular file");
    }
    status_ = ResidentMetricsStatus::active;
    sample("start");
  }
  ~ResidentMetrics() {
    // Destruction (including model-error unwinding) never invents a clean
    // close or calls a provider whose resources may already be torn down.
    if (fd_ >= 0) ::close(fd_);
  }
  ResidentMetrics(const ResidentMetrics&) = delete;
  ResidentMetrics& operator=(const ResidentMetrics&) = delete;

  [[nodiscard]] ResidentMetricsStatus status() const noexcept { return status_; }

  template<class F> decltype(auto) one_row_forward(F&& fn) {
    return measured(false, 0, std::forward<F>(fn));
  }
  template<class F> decltype(auto) prefill(std::size_t input_tokens, F&& fn) {
    return measured(true, input_tokens, std::forward<F>(fn));
  }
  template<class F> decltype(auto) joint_decode(std::size_t rows, F&& fn) {
    return measured(2, rows, std::forward<F>(fn));
  }
  void close() noexcept {
    if (status_ != ResidentMetricsStatus::active) return;
    sample("close");
    if (status_ == ResidentMetricsStatus::active) status_ = ResidentMetricsStatus::closed;
  }

 private:
  // Space is always retained for a small terminal record even if a snapshot
  // grows. No partial JSON line is emitted to squeeze under the byte cap.
  std::uint64_t joint_calls_{},joint_rows_{},joint_ns_{};
  static constexpr std::uint64_t terminal_reserve = 1024;
  static std::uint64_t elapsed(std::uint64_t begin, std::uint64_t end) noexcept {
    return end >= begin ? end - begin : 0;
  }
  static void add(std::uint64_t& target, std::uint64_t value) noexcept {
    target += std::min(value, std::numeric_limits<std::uint64_t>::max() - target);
  }
  template<class F> decltype(auto) measured(int kind, std::size_t tokens, F&& fn) {
    if (status_ != ResidentMetricsStatus::active) return std::invoke(std::forward<F>(fn));
    std::uint64_t begin = 0;
    try { begin = seams_.monotonic_ns(); }
    catch (...) { stop(ResidentMetricsStatus::failed, "clock failure"); }
    // Intentionally no catch around model work: preserve its return and exact
    // exception. Failed model calls neither count nor trigger an interval.
    if constexpr (std::is_void_v<std::invoke_result_t<F>>) {
      std::invoke(std::forward<F>(fn));
      completed(kind, tokens, begin);
    } else {
      decltype(auto) result = std::invoke(std::forward<F>(fn));
      completed(kind, tokens, begin);
      if constexpr (std::is_reference_v<decltype(result)>)
        return std::forward<decltype(result)>(result);
      else return result;
    }
  }
  void completed(int kind, std::size_t tokens, std::uint64_t begin) noexcept {
    if (status_ != ResidentMetricsStatus::active) return;
    try {
      monotonic_ = seams_.monotonic_ns();
      if (kind==2) {
        add(joint_calls_,1);add(joint_rows_,tokens);add(joint_ns_,elapsed(begin,monotonic_));
      } else if (kind==1) {
        add(prefill_runs_, 1); add(prefill_tokens_, tokens); add(prefill_ns_, elapsed(begin, monotonic_));
      } else {
        add(forward_calls_, 1); add(forward_ns_, elapsed(begin, monotonic_));
      }
      // Subtract only ordered timestamps. Neither last + interval overflow
      // nor unsigned regression can make a sample spuriously eligible.
      if (monotonic_ >= last_sample_ && monotonic_ - last_sample_ >= config_.interval_ms * 1000000)
        sample("interval");
    } catch (...) { stop(ResidentMetricsStatus::failed, "clock failure"); }
  }
  Json record(std::string_view kind, std::string_view state, bool clean,
              bool available, std::uint64_t snapshot_elapsed) const {
    Json result{{"schema", "mirage-v41-resident-metrics-v1"}, {"rank", config_.rank}, {"pid", ::getpid()},
            {"sequence", sequence_}, {"wall_ns", wall_}, {"monotonic_ns", monotonic_}, {"kind", kind},
            {"scope", "rank_cumulative"}, {"collection_state", state}, {"clean_close", clean},
            {"snapshot_available", available}, {"snapshot_elapsed_ns", snapshot_elapsed},
            {"host_work", {{"one_row_forward_calls", forward_calls_}, {"one_row_forward_ns", forward_ns_},
                           {"prefill_runs", prefill_runs_}, {"prefill_input_tokens", prefill_tokens_},
                           {"prefill_ns", prefill_ns_}}},
            {"expert_store", nullptr}, {"engram", nullptr}};
    if(joint_calls_) {
      result["host_work"]["joint_calls"]=joint_calls_;
      result["host_work"]["joint_rows"]=joint_rows_;
      result["host_work"]["joint_ns"]=joint_ns_;
    }
    return result;
  }
  void sample(std::string_view kind) noexcept {
    try {
      wall_ = seams_.wall_ns();
      monotonic_ = seams_.monotonic_ns();
      const auto begin = monotonic_;
      auto snapshot = provider_();
      monotonic_ = seams_.monotonic_ns();
      auto row = record(kind, kind == "close" ? "closed" : "active", kind == "close", true,
                        elapsed(begin, monotonic_));
      row["expert_store"] = snapshot.at("expert_store");
      row["engram"] = snapshot.at("engram");
      if(snapshot.contains("joint_decode")) row["joint_decode"]=snapshot.at("joint_decode");
      if (row["expert_store"].is_null()) throw std::runtime_error("missing expert snapshot");
      const auto line = row.dump() + '\n';
      const auto reserve = kind == "close" ? 0 : terminal_reserve;
      if (line.size() > config_.max_bytes - bytes_ || reserve > config_.max_bytes - bytes_ - line.size()) {
        stop(ResidentMetricsStatus::capped, "byte cap reached");
        return;
      }
      if (!write_line(line)) { stop(ResidentMetricsStatus::failed, "write failure"); return; }
      last_sample_ = monotonic_;
    } catch (...) { stop(ResidentMetricsStatus::failed, "snapshot or clock failure"); }
  }
  bool write_line(std::string_view line) noexcept {
    try {
      std::size_t offset = 0;
      while (offset < line.size()) {
        const auto count = seams_.write(fd_, line.data() + offset, line.size() - offset);
        if (count < 0 && errno == EINTR) continue;
        if (count <= 0 || static_cast<std::size_t>(count) > line.size() - offset) break;
        offset += static_cast<std::size_t>(count);
      }
      if (offset == line.size()) {
        bytes_ += line.size(); ++sequence_; return true;
      }
    } catch (...) {}
    // Best effort rollback on the same exclusively owned descriptor. If the
    // filesystem cannot truncate, consumers still reject the missing clean
    // close/invalid final line. No further provider work is performed.
    if (::ftruncate(fd_, static_cast<off_t>(bytes_)) != 0) return false;
    if (::lseek(fd_, static_cast<off_t>(bytes_), SEEK_SET) < 0) return false;
    return false;
  }
  void stop(ResidentMetricsStatus state, std::string_view reason) noexcept {
    if (status_ != ResidentMetricsStatus::active) return;
    status_ = state;
    try { seams_.notice(reason); } catch (...) {}
    try {
      auto row = record("close", state == ResidentMetricsStatus::capped ? "capped" : "failed", false, false, 0);
      row["reason"] = reason;
      const auto line = row.dump() + '\n';
      if (line.size() <= config_.max_bytes - bytes_) static_cast<void>(write_line(line));
    } catch (...) {}
  }

  ResidentMetricsConfig config_;
  Provider provider_;
  ResidentMetricsSeams seams_;
  int fd_ = -1;
  ResidentMetricsStatus status_ = ResidentMetricsStatus::disabled;
  std::uint64_t bytes_ = 0, sequence_ = 0, last_sample_ = 0, monotonic_ = 0, wall_ = 0;
  std::uint64_t forward_calls_ = 0, forward_ns_ = 0, prefill_runs_ = 0, prefill_tokens_ = 0, prefill_ns_ = 0;
};

}  // namespace mirage::experiments::deepseek_v41::serve
