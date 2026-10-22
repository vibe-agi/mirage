// M1 (docs/plans/deepseek-v41-dspark-m1-trace.md): the DSpark target trace
// sink. The serve appends one fixed-size record per committed session
// position: the slot, the position, the token FED at that position, the token
// the step produced there (-1: none read), where the run/step/span began, the
// record kind, and the M6 main_hidden row (cat(mean_hc(h_37), mean_hc(h_38),
// mean_hc(h_39)) BF16 [15360], prefill_driver.hpp MainHiddenView). The
// converter (official_reference/main_hidden_trace.py) turns one slot's
// sequence into the recorder's trace.pt.
//
// Files in the trace directory, rank r:
//   main_hidden-rank<r>.bin         64-byte header, then records of
//                                   record_bytes = 48 (prefix) + 30720 (payload)
//   main_hidden-rank<r>.tokens.bin  32-byte records {slot, run_begin, position,
//                                   token}: every token a prefill run FED (the
//                                   .bin holds hidden rows for the run's last
//                                   <= 128 positions only; the converter fills
//                                   the older prompt tokens from here)
//   main_hidden-rank<r>.json        the schema (field names, kinds, sizes)
// All integers little-endian (the GB10 hosts). An existing .bin/.tokens.bin
// is rotated to <name>.<unix seconds> on open: a restart never appends to or
// truncates an earlier trace. Every write failure throws (fail closed: the
// serve's hook fails the rank; trace mode is off by default and not for
// production).
//
// Host-only: no CUDA; the serve copies the rows device->host and hands the
// bytes here.
#pragma once

#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>

namespace mirage::experiments::deepseek_v41::serve {

inline constexpr std::uint32_t main_hidden_trace_schema = 1;
inline constexpr std::size_t main_hidden_trace_hidden = 3 * 5120;             // BF16 elements per row
inline constexpr std::size_t main_hidden_trace_payload_bytes = main_hidden_trace_hidden * 2;
inline constexpr std::size_t main_hidden_trace_header_bytes = 64;
inline constexpr std::array<char, 8> main_hidden_trace_magic{'M', 'I', 'R', 'M', 'H', 'T', '0', '1'};

// Record kinds (MainHiddenTraceRecord::kind).
enum class MainHiddenTraceKind : std::uint32_t {
  step = 0,          // one decode forward (session output 3)
  prefill_tail = 1,  // a layer-major run's exported tail row (PrefillResult::main_hidden)
  span = 2,          // a committed verify-span row (SpanResult::main_hidden)
};

// The 48-byte record prefix; the BF16 row follows it directly.
struct MainHiddenTraceRecord final {
  std::int64_t slot{};       // resident slot (states.active())
  std::int64_t position{};   // session position the token was fed at
  std::int64_t token{};      // the token FED at `position`
  std::int64_t produced{-1}; // the token the forward produced there (greedy, or the span's drawn token); -1 none
  std::int64_t run_begin{};  // position where this run / span / step began (prefill rows: the run's P)
  std::uint32_t kind{};      // MainHiddenTraceKind
  std::uint32_t reserved{};  // 0
};
static_assert(std::is_trivially_copyable_v<MainHiddenTraceRecord>);
static_assert(sizeof(MainHiddenTraceRecord) == 48, "the record prefix is 48 bytes on the wire");
inline constexpr std::size_t main_hidden_trace_record_bytes =
    sizeof(MainHiddenTraceRecord) + main_hidden_trace_payload_bytes;

// A fed prefill token (main_hidden-rank<r>.tokens.bin).
struct MainHiddenTraceToken final {
  std::int64_t slot{};
  std::int64_t run_begin{};
  std::int64_t position{};
  std::int64_t token{};
};
static_assert(std::is_trivially_copyable_v<MainHiddenTraceToken>);
static_assert(sizeof(MainHiddenTraceToken) == 32, "the token record is 32 bytes on the wire");

// The .bin header (64 bytes): magic, then little-endian u32 fields, zero padded.
struct MainHiddenTraceHeader final {
  std::array<char, 8> magic{main_hidden_trace_magic};
  std::uint32_t schema{main_hidden_trace_schema};
  std::uint32_t header_bytes{static_cast<std::uint32_t>(main_hidden_trace_header_bytes)};
  std::uint32_t hidden{static_cast<std::uint32_t>(main_hidden_trace_hidden)};
  std::uint32_t dtype{1};  // 1 = bf16
  std::uint32_t prefix_bytes{static_cast<std::uint32_t>(sizeof(MainHiddenTraceRecord))};
  std::uint32_t record_bytes{static_cast<std::uint32_t>(main_hidden_trace_record_bytes)};
  std::uint32_t rank{};
  std::array<std::uint32_t, 7> reserved{};
};
static_assert(std::is_trivially_copyable_v<MainHiddenTraceHeader>);
static_assert(sizeof(MainHiddenTraceHeader) == main_hidden_trace_header_bytes, "the header is 64 bytes");

inline std::string main_hidden_trace_schema_json(std::uint32_t rank) {
  return std::string("{\"schema\":") + std::to_string(main_hidden_trace_schema) +
         ",\"files\":{\"records\":\"main_hidden-rank" + std::to_string(rank) +
         ".bin\",\"tokens\":\"main_hidden-rank" + std::to_string(rank) + ".tokens.bin\"}" +
         ",\"endian\":\"little\",\"header_bytes\":" + std::to_string(main_hidden_trace_header_bytes) +
         ",\"header\":[\"magic:char[8]\",\"schema:u32\",\"header_bytes:u32\",\"hidden:u32\",\"dtype:u32\","
         "\"prefix_bytes:u32\",\"record_bytes:u32\",\"rank:u32\",\"reserved:u32[7]\"]" +
         ",\"record_bytes\":" + std::to_string(main_hidden_trace_record_bytes) +
         ",\"record\":[\"slot:i64\",\"position:i64\",\"token:i64\",\"produced:i64\",\"run_begin:i64\","
         "\"kind:u32\",\"reserved:u32\",\"main_hidden:bf16[" + std::to_string(main_hidden_trace_hidden) + "]\"]" +
         ",\"kinds\":{\"step\":0,\"prefill_tail\":1,\"span\":2}" +
         ",\"token_record_bytes\":" + std::to_string(sizeof(MainHiddenTraceToken)) +
         ",\"token_record\":[\"slot:i64\",\"run_begin:i64\",\"position:i64\",\"token:i64\"]" +
         ",\"rank\":" + std::to_string(rank) + "}\n";
}

class MainHiddenTraceWriter final {
 public:
  // Creates `dir` (and parents) when missing, rotates earlier files, writes
  // the header and the schema sidecar. Throws on any failure.
  MainHiddenTraceWriter(const std::filesystem::path& dir, std::uint32_t rank) : rank_(rank) {
    std::error_code error;
    std::filesystem::create_directories(dir, error);
    require(!error && std::filesystem::is_directory(dir), "trace directory unavailable: " + dir.string());
    const auto stem = dir / ("main_hidden-rank" + std::to_string(rank));
    records_path_ = stem;
    records_path_ += ".bin";
    tokens_path_ = stem;
    tokens_path_ += ".tokens.bin";
    rotate(records_path_);
    rotate(tokens_path_);
    records_ = open(records_path_);
    tokens_ = open(tokens_path_);
    MainHiddenTraceHeader header;
    header.rank = rank;
    write(records_, &header, sizeof(header), records_path_);
    require(std::fflush(records_) == 0, "cannot flush " + records_path_.string());
    auto json_path = stem;
    json_path += ".json";
    auto* json = open(json_path);
    const auto text = main_hidden_trace_schema_json(rank);
    write(json, text.data(), text.size(), json_path);
    require(std::fclose(json) == 0, "cannot close " + json_path.string());
  }
  ~MainHiddenTraceWriter() {
    if (records_) static_cast<void>(std::fclose(records_));
    if (tokens_) static_cast<void>(std::fclose(tokens_));
  }
  MainHiddenTraceWriter(const MainHiddenTraceWriter&) = delete;
  MainHiddenTraceWriter& operator=(const MainHiddenTraceWriter&) = delete;

  [[nodiscard]] std::uint32_t rank() const noexcept { return rank_; }
  [[nodiscard]] const std::filesystem::path& records_path() const noexcept { return records_path_; }
  [[nodiscard]] const std::filesystem::path& tokens_path() const noexcept { return tokens_path_; }
  [[nodiscard]] std::uint64_t records() const noexcept { return count_; }
  [[nodiscard]] std::uint64_t tokens() const noexcept { return token_count_; }

  // One record: the prefix and exactly one BF16 row (30720 bytes). Flushed.
  void append(const MainHiddenTraceRecord& prefix, std::span<const std::byte> row) {
    require(row.size() == main_hidden_trace_payload_bytes, "main_hidden row size differs");
    require(prefix.kind <= static_cast<std::uint32_t>(MainHiddenTraceKind::span) && prefix.reserved == 0 &&
                prefix.position >= 0 && prefix.slot >= 0 && prefix.run_begin >= 0 &&
                prefix.run_begin <= prefix.position,
            "main_hidden record prefix differs");
    write(records_, &prefix, sizeof(prefix), records_path_);
    write(records_, row.data(), row.size(), records_path_);
    require(std::fflush(records_) == 0, "cannot flush " + records_path_.string());
    ++count_;
  }

  // The tokens a prefill run fed at positions run_begin .. run_begin + n - 1.
  void append_tokens(std::int64_t slot, std::uint64_t run_begin, std::span<const std::int64_t> fed) {
    require(slot >= 0 && !fed.empty(), "main_hidden token records differ");
    for (std::size_t index = 0; index < fed.size(); ++index) {
      const MainHiddenTraceToken record{slot, static_cast<std::int64_t>(run_begin),
                                        static_cast<std::int64_t>(run_begin + index), fed[index]};
      write(tokens_, &record, sizeof(record), tokens_path_);
    }
    require(std::fflush(tokens_) == 0, "cannot flush " + tokens_path_.string());
    token_count_ += fed.size();
  }

 private:
  static void require(bool condition, const std::string& why) {
    if (!condition) throw std::runtime_error("V4.1 main_hidden trace: " + why);
  }
  static void rotate(const std::filesystem::path& path) {
    std::error_code error;
    if (!std::filesystem::exists(path, error)) return;
    const auto seconds = std::chrono::duration_cast<std::chrono::seconds>(
                             std::chrono::system_clock::now().time_since_epoch())
                             .count();
    auto moved = path;
    moved += "." + std::to_string(seconds);
    require(!std::filesystem::exists(moved, error), "rotation target exists: " + moved.string());
    std::filesystem::rename(path, moved, error);
    require(!error, "cannot rotate " + path.string());
  }
  static std::FILE* open(const std::filesystem::path& path) {
    std::FILE* file = std::fopen(path.c_str(), "wb");
    require(file != nullptr, "cannot create " + path.string());
    return file;
  }
  static void write(std::FILE* file, const void* data, std::size_t bytes, const std::filesystem::path& path) {
    require(file != nullptr && std::fwrite(data, 1, bytes, file) == bytes, "cannot write " + path.string());
  }

  std::uint32_t rank_;
  std::filesystem::path records_path_, tokens_path_;
  std::FILE* records_{};
  std::FILE* tokens_{};
  std::uint64_t count_{}, token_count_{};
};

// MIRAGE_V41_MAIN_HIDDEN_TRACE_RANKS (default "0"): the comma-separated ranks
// that write a trace when MIRAGE_V41_MAIN_HIDDEN_TRACE names a directory (the
// hc stream is rank-identical; tp4.sh sets EXTRA_RANK_ENV on every rank).
inline bool main_hidden_trace_rank_selected(std::uint32_t rank, const char* ranks_env) {
  std::string_view text = ranks_env == nullptr ? std::string_view("0") : std::string_view(ranks_env);
  if (text.empty()) throw std::runtime_error("V4.1 main_hidden trace: MIRAGE_V41_MAIN_HIDDEN_TRACE_RANKS is empty");
  bool selected = false;  // the whole list is validated before the answer
  while (!text.empty()) {
    const auto comma = text.find(',');
    const auto item = text.substr(0, comma);
    text = comma == std::string_view::npos ? std::string_view{} : text.substr(comma + 1);
    if (item.empty() || item.size() > 2) throw std::runtime_error("V4.1 main_hidden trace: bad rank list");
    std::uint32_t value = 0;
    for (const char c : item) {
      if (c < '0' || c > '9') throw std::runtime_error("V4.1 main_hidden trace: bad rank list");
      value = value * 10 + static_cast<std::uint32_t>(c - '0');
    }
    if (value == rank) selected = true;
  }
  return selected;
}

}  // namespace mirage::experiments::deepseek_v41::serve
