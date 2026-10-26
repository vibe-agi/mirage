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
// D4 fine-tune (opt-in, MIRAGE_V41_MAIN_HIDDEN_TRACE_TOPK=1): every SAMPLED row the
// target drew from (a sampled decode step, or a committed row of a sampled verify
// span) also writes a 304-byte record to
//   main_hidden-rank<r>.topk.bin    64-byte header (magic MIRMHK01, schema, k,
//                                   record_bytes), then {slot, position, record (the
//                                   index of the row's record in main_hidden-rank<r>.bin:
//                                   positions repeat across requests), logsumexp (f64,
//                                   over the full vocabulary), temperature, top_p,
//                                   top_k, reserved, ids i32[32], logits f32[32]}: the
//                                   row's exact top-32 FP32 logits (descending, ties by
//                                   the lower id) and the request's sampling parameters;
//                                   `position` is the row's (the distribution of the
//                                   token at position + 1).
// Greedy rows need none: their label is the drawn token.
//
// Host-only: no CUDA; the serve copies the rows device->host and hands the
// bytes here.
#pragma once

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cmath>
#include <filesystem>
#include <limits>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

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

// D4: one sampled row's exact top-k logits and full-vocabulary log-sum-exp (main_hidden-rank<r>.topk.bin).
inline constexpr std::size_t main_hidden_trace_topk = 32;
inline constexpr std::array<char, 8> main_hidden_trace_topk_magic{'M', 'I', 'R', 'M', 'H', 'K', '0', '1'};
struct MainHiddenTraceTopk final {
  std::int64_t slot{};
  std::int64_t position{};        // the row's position: the distribution of the token at position + 1
  std::int64_t record{};          // the index of the row's record in main_hidden-rank<r>.bin (set by the writer)
  double logsumexp{};             // log(sum_v exp(logits[v])) over the full vocabulary (FP64)
  float temperature{};            // the request's sampling parameters (the draw's distribution)
  float top_p{};
  std::uint32_t top_k{};
  std::uint32_t reserved{};       // 0
  std::array<std::int32_t, main_hidden_trace_topk> ids{};
  std::array<float, main_hidden_trace_topk> logits{};
};
static_assert(std::is_trivially_copyable_v<MainHiddenTraceTopk>);
static_assert(sizeof(MainHiddenTraceTopk) == 304, "the top-k record is 304 bytes on the wire");

// The exact top-k of `logits` (descending value, ties by the lower id) and the FP64
// log-sum-exp of every value. Non-finite logits fail closed.
inline void main_hidden_topk(std::span<const float> logits, MainHiddenTraceTopk& out) {
  if (logits.size() < main_hidden_trace_topk || logits.size() > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()))
    throw std::runtime_error("V4.1 main_hidden trace: top-k logits extent differs");
  double peak = -INFINITY;
  for (const float value : logits) {
    if (!std::isfinite(value)) throw std::runtime_error("V4.1 main_hidden trace: non-finite logit");
    peak = std::max(peak, static_cast<double>(value));
  }
  double sum = 0.0;
  for (const float value : logits) sum += std::exp(static_cast<double>(value) - peak);
  out.logsumexp = peak + std::log(sum);
  std::vector<std::int32_t> index(logits.size());
  std::iota(index.begin(), index.end(), 0);
  const auto better = [&](std::int32_t a, std::int32_t b) {
    return logits[static_cast<std::size_t>(a)] > logits[static_cast<std::size_t>(b)] ||
           (logits[static_cast<std::size_t>(a)] == logits[static_cast<std::size_t>(b)] && a < b);
  };
  std::partial_sort(index.begin(), index.begin() + main_hidden_trace_topk, index.end(), better);
  for (std::size_t j = 0; j < main_hidden_trace_topk; ++j) {
    out.ids[j] = index[j];
    out.logits[j] = logits[static_cast<std::size_t>(index[j])];
  }
}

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
  // the header and the schema sidecar. Throws on any failure. `topk` (D4): also the
  // top-k sidecar of sampled rows.
  MainHiddenTraceWriter(const std::filesystem::path& dir, std::uint32_t rank, bool topk = false) : rank_(rank) {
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
    if (topk) {
      topk_path_ = stem;
      topk_path_ += ".topk.bin";
      rotate(topk_path_);
      topk_ = open(topk_path_);
      std::array<std::uint32_t, 14> header{};
      header[0] = 1;  // schema
      header[1] = static_cast<std::uint32_t>(main_hidden_trace_topk);
      header[2] = static_cast<std::uint32_t>(sizeof(MainHiddenTraceTopk));
      header[3] = rank;
      write(topk_, main_hidden_trace_topk_magic.data(), main_hidden_trace_topk_magic.size(), topk_path_);
      write(topk_, header.data(), sizeof(header), topk_path_);
      require(std::fflush(topk_) == 0, "cannot flush " + topk_path_.string());
    }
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
    if (topk_) static_cast<void>(std::fclose(topk_));
  }
  MainHiddenTraceWriter(const MainHiddenTraceWriter&) = delete;
  MainHiddenTraceWriter& operator=(const MainHiddenTraceWriter&) = delete;

  [[nodiscard]] std::uint32_t rank() const noexcept { return rank_; }
  [[nodiscard]] const std::filesystem::path& records_path() const noexcept { return records_path_; }
  [[nodiscard]] const std::filesystem::path& tokens_path() const noexcept { return tokens_path_; }
  [[nodiscard]] std::uint64_t records() const noexcept { return count_; }
  [[nodiscard]] std::uint64_t tokens() const noexcept { return token_count_; }
  [[nodiscard]] bool topk() const noexcept { return topk_ != nullptr; }
  [[nodiscard]] const std::filesystem::path& topk_path() const noexcept { return topk_path_; }
  [[nodiscard]] std::uint64_t topk_records() const noexcept { return topk_count_; }

  // D4: one sampled row's top-k record, for the row the LAST append() wrote (same slot and
  // position); its `record` field is set to that record's index. Flushed.
  void append_topk(MainHiddenTraceTopk record) {
    require(topk_ != nullptr, "the top-k sidecar is not enabled");
    require(record.slot >= 0 && record.position >= 0 && record.reserved == 0 && std::isfinite(record.logsumexp) &&
                record.temperature > 0.0F && record.top_p > 0.0F && record.top_p <= 1.0F,
            "top-k record differs");
    require(count_ != 0 && record.slot == last_slot_ && record.position == last_position_,
            "top-k record is not the last written row's");
    record.record = static_cast<std::int64_t>(count_ - 1);
    write(topk_, &record, sizeof(record), topk_path_);
    require(std::fflush(topk_) == 0, "cannot flush " + topk_path_.string());
    ++topk_count_;
  }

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
    last_slot_ = prefix.slot;
    last_position_ = prefix.position;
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
  std::filesystem::path records_path_, tokens_path_, topk_path_;
  std::FILE* records_{};
  std::FILE* tokens_{};
  std::FILE* topk_{};
  std::uint64_t count_{}, token_count_{}, topk_count_{};
  std::int64_t last_slot_{-1}, last_position_{-1};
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
