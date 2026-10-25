#include "dspark_replay.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <system_error>
#include <type_traits>

namespace mirage::experiments::deepseek_v41::serve::dspark {
namespace {

namespace fs = std::filesystem;

void require(const bool condition, const std::string& message) {
  if (!condition) throw std::runtime_error("V4.1 DSpark replay: " + message);
}

// ---- little-endian field helpers over a byte buffer ------------------------------
template <class T>
void put(std::vector<std::byte>& out, const T value) {
  static_assert(std::is_trivially_copyable_v<T>);
  const auto at = out.size();
  out.resize(at + sizeof(T));
  std::memcpy(out.data() + at, &value, sizeof(T));
}
template <class T>
T get(const std::vector<std::byte>& in, std::size_t& at, const std::string& what) {
  static_assert(std::is_trivially_copyable_v<T>);
  require(at + sizeof(T) <= in.size(), what + ": file is shorter than its layout");
  T value{};
  std::memcpy(&value, in.data() + at, sizeof(T));
  at += sizeof(T);
  return value;
}
template <class T>
void put_array(std::vector<std::byte>& out, const std::vector<T>& values) {
  const auto at = out.size();
  out.resize(at + values.size() * sizeof(T));
  if (!values.empty()) std::memcpy(out.data() + at, values.data(), values.size() * sizeof(T));
}
template <class T>
std::vector<T> get_array(const std::vector<std::byte>& in, std::size_t& at, const std::size_t count,
                         const std::string& what) {
  require(count <= (std::numeric_limits<std::size_t>::max() / sizeof(T)) && at + count * sizeof(T) <= in.size(),
          what + ": file is shorter than its arrays");
  std::vector<T> values(count);
  if (count != 0) std::memcpy(values.data(), in.data() + at, count * sizeof(T));
  at += count * sizeof(T);
  return values;
}

std::vector<std::byte> read_file(const fs::path& path) {
  std::ifstream input(path, std::ios::binary);
  require(static_cast<bool>(input), "cannot open " + path.string());
  input.seekg(0, std::ios::end);
  const auto size = input.tellg();
  require(size >= 0, "cannot size " + path.string());
  input.seekg(0, std::ios::beg);
  std::vector<std::byte> bytes(static_cast<std::size_t>(size));
  input.read(reinterpret_cast<char*>(bytes.data()), size);
  require(static_cast<bool>(input) || bytes.empty(), "cannot read " + path.string());
  return bytes;
}

void write_file(const fs::path& path, const std::vector<std::byte>& bytes) {
  // Write to a sibling and rename: a reader never sees a partial file.
  const auto temporary = fs::path(path.string() + ".partial");
  {
    std::ofstream output(temporary, std::ios::binary | std::ios::trunc);
    require(static_cast<bool>(output), "cannot create " + temporary.string());
    output.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    output.flush();
    require(static_cast<bool>(output), "cannot write " + temporary.string());
  }
  std::error_code error;
  fs::rename(temporary, path, error);
  require(!error, "cannot place " + path.string() + ": " + error.message());
}

double sigmoid(const double x) { return 1.0 / (1.0 + std::exp(-x)); }

double median(std::vector<double> values) {
  if (values.empty()) return 0.0;
  std::sort(values.begin(), values.end());
  const auto n = values.size();
  return n % 2 == 1 ? values[n / 2] : 0.5 * (values[n / 2 - 1] + values[n / 2]);
}

}  // namespace

// ---- the trace file -------------------------------------------------------------

ReplayTrace read_replay_trace(const fs::path& path) {
  const auto bytes = read_file(path);
  const std::string what = "trace " + path.string();
  require(bytes.size() >= replay_header_bytes, what + ": shorter than the header");
  std::size_t at = 0;
  std::array<char, 8> magic{};
  std::memcpy(magic.data(), bytes.data(), magic.size());
  at += magic.size();
  require(magic == replay_trace_magic, what + ": not a DSpark replay trace");
  require(get<std::uint32_t>(bytes, at, what) == replay_schema, what + ": schema differs");
  require(get<std::uint32_t>(bytes, at, what) == replay_header_bytes, what + ": header size differs");
  ReplayTrace trace;
  trace.positions = get<std::uint64_t>(bytes, at, what);
  trace.prefill = get<std::uint64_t>(bytes, at, what);
  trace.width = get<std::uint32_t>(bytes, at, what);
  require(get<std::uint32_t>(bytes, at, what) == replay_dtype_bf16, what + ": main_hidden is not bf16");
  const auto tokens_offset = get<std::uint64_t>(bytes, at, what);
  const auto hidden_offset = get<std::uint64_t>(bytes, at, what);
  require(get<std::uint64_t>(bytes, at, what) == 0, what + ": reserved header word differs");
  require(trace.positions >= 1 && trace.positions < (1ULL << 32) && trace.prefill >= 1 &&
              trace.prefill <= trace.positions && trace.width >= 1 && trace.width <= (1U << 20),
          what + ": positions/prefill/width are out of range");
  require(tokens_offset == replay_header_bytes &&
              hidden_offset == tokens_offset + (trace.positions + 1) * sizeof(std::int64_t),
          what + ": array offsets differ from the layout");
  at = tokens_offset;
  trace.tokens = get_array<std::int64_t>(bytes, at, static_cast<std::size_t>(trace.positions + 1), what);
  trace.main_hidden =
      get_array<std::uint16_t>(bytes, at, static_cast<std::size_t>(trace.positions) * trace.width, what);
  require(at == bytes.size(), what + ": trailing bytes after the arrays");
  for (const auto token : trace.tokens) require(token >= 0, what + ": negative token");
  return trace;
}

void write_replay_trace(const fs::path& path, const ReplayTrace& trace) {
  require(trace.positions >= 1 && trace.prefill >= 1 && trace.prefill <= trace.positions && trace.width >= 1 &&
              trace.tokens.size() == trace.positions + 1 &&
              trace.main_hidden.size() == static_cast<std::size_t>(trace.positions) * trace.width,
          "trace to write is malformed");
  std::vector<std::byte> bytes;
  bytes.reserve(replay_header_bytes + trace.tokens.size() * 8 + trace.main_hidden.size() * 2);
  for (const auto c : replay_trace_magic) put(bytes, c);
  put<std::uint32_t>(bytes, replay_schema);
  put<std::uint32_t>(bytes, replay_header_bytes);
  put<std::uint64_t>(bytes, trace.positions);
  put<std::uint64_t>(bytes, trace.prefill);
  put<std::uint32_t>(bytes, static_cast<std::uint32_t>(trace.width));
  put<std::uint32_t>(bytes, replay_dtype_bf16);
  put<std::uint64_t>(bytes, replay_header_bytes);
  put<std::uint64_t>(bytes, replay_header_bytes + (trace.positions + 1) * sizeof(std::int64_t));
  put<std::uint64_t>(bytes, 0);
  require(bytes.size() == replay_header_bytes, "trace header layout differs");
  put_array(bytes, trace.tokens);
  put_array(bytes, trace.main_hidden);
  write_file(path, bytes);
}

// ---- the driver -----------------------------------------------------------------

ReplayResult replay_trace(const ReplayTrace& trace, const std::size_t window, const std::size_t block,
                          const ReplayStepFunction& step, const std::size_t limit,
                          const std::function<void(std::size_t)>& progress) {
  require(static_cast<bool>(step), "no step function");
  require(window >= 1 && block >= 1 && block <= max_block_rows, "window/block are out of range");
  require(trace.tokens.size() == trace.positions + 1 && trace.prefill >= 1 && trace.prefill <= trace.positions &&
              trace.main_hidden.size() == static_cast<std::size_t>(trace.positions) * trace.width,
          "trace shapes differ");
  ReplayResult result;
  result.block = block;
  result.prefill = trace.prefill;
  result.positions = trace.positions;
  const auto n = static_cast<std::size_t>(trace.positions), l = static_cast<std::size_t>(trace.prefill);
  const auto run = [&](const std::size_t anchor, const std::size_t rows) {
    DraftStepRequest request;
    request.anchor = anchor;
    request.anchor_token = trace.tokens[anchor + 1];
    request.main_hidden = trace.main_hidden.data() + static_cast<std::size_t>(anchor + 1 - rows) * trace.width;
    request.rows = rows;
    request.row_stride = trace.width;
    request.on_host = true;
    ReplayStep recorded;
    const auto value = step(request, &recorded.timing);
    require(value.count == block, "the step returned " + std::to_string(value.count) + " rows, expected " +
                                      std::to_string(block));
    recorded.anchor = static_cast<std::int64_t>(anchor);
    recorded.input = request.anchor_token;
    recorded.rows = rows;
    recorded.drafts = value.drafts;
    recorded.confidence = value.confidence;
    result.steps.push_back(recorded);
    if (progress) progress(result.steps.size() - 1);
  };
  // The seed: the recorder's append_main(main_hidden[:L], 0) keeps its last
  // min(L, W) rows; then the draft at anchor L - 1 from tokens[L].
  run(l - 1, std::min(l, window));
  for (std::size_t q = l; q < n; ++q) {
    if (limit != 0 && result.steps.size() >= limit) break;
    run(q, 1);
  }
  return result;
}

std::size_t accepted_drafts(const ReplayStep& step, const std::vector<std::int64_t>& tokens) {
  std::size_t count = 0;
  for (std::size_t i = 0; i < max_block_rows; ++i) {
    const auto position = static_cast<std::uint64_t>(step.anchor) + 2 + i;
    if (position >= tokens.size() || tokens[static_cast<std::size_t>(position)] != step.drafts[i]) break;
    ++count;
  }
  return count;
}

std::size_t confidence_k(const std::array<float, max_block_rows>& confidence, const std::size_t block,
                         const double threshold) {
  double survival = 1.0;
  std::size_t k = 0;
  for (std::size_t i = 0; i < std::min(block, max_block_rows); ++i) {
    survival *= sigmoid(confidence[i]);
    if (survival < threshold) break;
    ++k;
  }
  return k;
}

ReplaySummary summarize_replay(const ReplayResult& result, const std::vector<std::int64_t>& tokens) {
  ReplaySummary summary;
  summary.steps = result.steps.size();
  if (result.steps.empty()) return summary;
  double accepted = 0, capped = 0, k_cap = 0, hits = 0;
  std::vector<double> totals;
  double upload = 0, run = 0, readback = 0;
  for (std::size_t s = 0; s < result.steps.size(); ++s) {
    const auto& step = result.steps[s];
    // Rows beyond the block are never drafts; a -1 never equals a token.
    std::size_t a = 0;
    for (std::size_t i = 0; i < result.block; ++i) {
      const auto position = static_cast<std::uint64_t>(step.anchor) + 2 + i;
      if (position >= tokens.size() || tokens[static_cast<std::size_t>(position)] != step.drafts[i]) break;
      ++a;
    }
    const auto k = confidence_k(step.confidence, result.block);
    accepted += static_cast<double>(a);
    capped += static_cast<double>(std::min(a, k));
    k_cap += static_cast<double>(k);
    hits += a > 0 ? 1.0 : 0.0;
    for (std::size_t i = 0; i < result.block; ++i) summary.invalid_drafts += step.drafts[i] < 0 ? 1 : 0;
    const auto total = step.timing.total_ms();
    if (s == 0) {
      summary.seed_step_ms = total;
    } else {
      totals.push_back(total);
      upload += step.timing.upload_ms;
      run += step.timing.run_ms;
      readback += step.timing.readback_ms;
    }
  }
  const auto count = static_cast<double>(result.steps.size());
  summary.mean_accepted_drafts_k5 = accepted / count;
  summary.mean_tokens_per_verify_k5 = 1.0 + accepted / count;
  summary.first_draft_hit_rate = hits / count;
  summary.mean_k_confidence_cap = k_cap / count;
  summary.mean_tokens_per_verify_capped = 1.0 + capped / count;
  if (!totals.empty()) {
    const auto n = static_cast<double>(totals.size());
    double sum = 0;
    for (const auto value : totals) sum += value;
    summary.mean_step_ms = sum / n;
    summary.median_step_ms = median(totals);
    summary.min_step_ms = *std::min_element(totals.begin(), totals.end());
    summary.max_step_ms = *std::max_element(totals.begin(), totals.end());
    summary.mean_upload_ms = upload / n;
    summary.mean_run_ms = run / n;
    summary.mean_readback_ms = readback / n;
  }
  return summary;
}

// ---- the drafts file ------------------------------------------------------------

void write_replay_drafts(const fs::path& bin, const ReplayResult& result, const std::uint32_t rank) {
  require(result.block >= 1 && result.block <= max_block_rows && !result.steps.empty(), "no steps to write");
  std::vector<std::int64_t> anchors, inputs, drafts;
  std::vector<float> confidence;
  std::vector<double> step_ms;
  for (const auto& step : result.steps) {
    anchors.push_back(step.anchor);
    inputs.push_back(step.input);
    for (std::size_t i = 0; i < result.block; ++i) {
      drafts.push_back(step.drafts[i]);
      confidence.push_back(step.confidence[i]);
    }
    step_ms.push_back(step.timing.total_ms());
  }
  std::vector<std::byte> bytes;
  for (const auto c : replay_drafts_magic) put(bytes, c);
  put<std::uint32_t>(bytes, replay_schema);
  put<std::uint32_t>(bytes, replay_header_bytes);
  put<std::uint64_t>(bytes, result.steps.size());
  put<std::uint32_t>(bytes, static_cast<std::uint32_t>(result.block));
  put<std::uint32_t>(bytes, rank);
  put<std::uint64_t>(bytes, result.prefill);
  put<std::uint64_t>(bytes, result.positions);
  put<std::uint64_t>(bytes, 0);
  put<std::uint64_t>(bytes, 0);
  require(bytes.size() == replay_header_bytes, "drafts header layout differs");
  put_array(bytes, anchors);
  put_array(bytes, inputs);
  put_array(bytes, drafts);
  put_array(bytes, confidence);
  put_array(bytes, step_ms);
  write_file(bin, bytes);
}

ReplayDrafts read_replay_drafts(const fs::path& path) {
  const auto bytes = read_file(path);
  const std::string what = "drafts " + path.string();
  require(bytes.size() >= replay_header_bytes, what + ": shorter than the header");
  std::size_t at = 0;
  std::array<char, 8> magic{};
  std::memcpy(magic.data(), bytes.data(), magic.size());
  at += magic.size();
  require(magic == replay_drafts_magic, what + ": not a DSpark drafts file");
  require(get<std::uint32_t>(bytes, at, what) == replay_schema, what + ": schema differs");
  require(get<std::uint32_t>(bytes, at, what) == replay_header_bytes, what + ": header size differs");
  ReplayDrafts drafts;
  const auto steps = get<std::uint64_t>(bytes, at, what);
  drafts.block = get<std::uint32_t>(bytes, at, what);
  drafts.rank = get<std::uint32_t>(bytes, at, what);
  drafts.prefill = get<std::uint64_t>(bytes, at, what);
  drafts.positions = get<std::uint64_t>(bytes, at, what);
  for (int i = 0; i < 2; ++i) require(get<std::uint64_t>(bytes, at, what) == 0, what + ": reserved word differs");
  require(steps >= 1 && steps < (1ULL << 32) && drafts.block >= 1 && drafts.block <= max_block_rows,
          what + ": steps/block are out of range");
  const auto s = static_cast<std::size_t>(steps);
  drafts.anchors = get_array<std::int64_t>(bytes, at, s, what);
  drafts.inputs = get_array<std::int64_t>(bytes, at, s, what);
  drafts.drafts = get_array<std::int64_t>(bytes, at, s * drafts.block, what);
  drafts.confidence = get_array<float>(bytes, at, s * drafts.block, what);
  drafts.step_ms = get_array<double>(bytes, at, s, what);
  require(at == bytes.size(), what + ": trailing bytes after the arrays");
  return drafts;
}

void write_replay_summary(const fs::path& json, const ReplayResult& result, const ReplaySummary& summary,
                          const std::uint32_t rank, const std::string_view trace_path, const std::string_view label) {
  nlohmann::json out;
  out["kind"] = "deepseek-v41-dspark-replay-drafts";
  out["schema_version"] = replay_schema;
  out["rank"] = rank;
  out["label"] = std::string(label);
  out["trace"] = std::string(trace_path);
  out["prefill"] = result.prefill;
  out["positions"] = result.positions;
  out["block"] = result.block;
  out["steps"] = result.steps.size();
  out["first_anchor"] = result.steps.empty() ? 0 : result.steps.front().anchor;
  out["last_anchor"] = result.steps.empty() ? 0 : result.steps.back().anchor;
  out["seed_rows"] = result.steps.empty() ? 0 : result.steps.front().rows;
  out["summary"] = {
      {"steps", summary.steps},
      {"mean_accepted_drafts_k5", summary.mean_accepted_drafts_k5},
      {"mean_tokens_per_verify_k5", summary.mean_tokens_per_verify_k5},
      {"first_draft_hit_rate", summary.first_draft_hit_rate},
      {"mean_k_confidence_cap", summary.mean_k_confidence_cap},
      {"mean_tokens_per_verify_capped", summary.mean_tokens_per_verify_capped},
      {"invalid_drafts", summary.invalid_drafts},
  };
  out["step_ms"] = {
      {"seed_step_ms", summary.seed_step_ms},
      {"one_row_steps", summary.steps == 0 ? 0 : summary.steps - 1},
      {"mean", summary.mean_step_ms},
      {"median", summary.median_step_ms},
      {"min", summary.min_step_ms},
      {"max", summary.max_step_ms},
      {"mean_upload_ms", summary.mean_upload_ms},
      {"mean_run_ms", summary.mean_run_ms},
      {"mean_readback_ms", summary.mean_readback_ms},
  };
  const auto text = out.dump(2) + "\n";
  std::vector<std::byte> bytes(text.size());
  std::memcpy(bytes.data(), text.data(), text.size());
  write_file(json, bytes);
}

// ---- the serve's switch and run ---------------------------------------------------

std::optional<ReplaySampling> parse_replay_sampling(const std::string_view text) {
  if (text.empty()) return std::nullopt;
  std::array<std::string_view, 4> fields{};
  std::size_t from = 0;
  for (std::size_t index = 0; index < fields.size(); ++index) {
    const auto at = text.find(',', from);
    require((at == std::string_view::npos) == (index + 1 == fields.size()),
            "MIRAGE_V41_DSPARK_REPLAY_SAMPLING must be <temperature>,<top_p>,<top_k>,<seed>");
    fields[index] = text.substr(from, at == std::string_view::npos ? std::string_view::npos : at - from);
    from = at + 1;
  }
  const auto parse = [](std::string_view field, auto& value) {
    const auto parsed = std::from_chars(field.data(), field.data() + field.size(), value);
    require(!field.empty() && parsed.ec == std::errc{} && parsed.ptr == field.data() + field.size(),
            "MIRAGE_V41_DSPARK_REPLAY_SAMPLING field is not a number: " + std::string(field));
  };
  ReplaySampling sampling;
  parse(fields[0], sampling.temperature);
  parse(fields[1], sampling.top_p);
  parse(fields[2], sampling.top_k);
  parse(fields[3], sampling.seed);
  require(sampling.temperature > 0.0F && std::isfinite(sampling.temperature) && sampling.top_p > 0.0F &&
              sampling.top_p <= 1.0F,
          "MIRAGE_V41_DSPARK_REPLAY_SAMPLING needs temperature > 0 and 0 < top_p <= 1");
  return sampling;
}

ReplaySwitch replay_switch_from_environment(const std::optional<std::uint32_t> rank) {
  ReplaySwitch result;
  const char* traces = std::getenv("MIRAGE_V41_DSPARK_REPLAY");
  if (traces == nullptr || *traces == '\0') return result;
  const std::string_view list(traces);
  std::size_t from = 0;
  for (;;) {
    const auto at = list.find(':', from);
    const auto item = list.substr(from, at == std::string_view::npos ? std::string_view::npos : at - from);
    require(!item.empty(), "MIRAGE_V41_DSPARK_REPLAY holds an empty path");
    result.traces.emplace_back(expand_rank_placeholder(item, rank));
    if (at == std::string_view::npos) break;
    from = at + 1;
  }
  const char* out = std::getenv("MIRAGE_V41_DSPARK_REPLAY_OUT");
  require(out != nullptr && *out != '\0',
          "MIRAGE_V41_DSPARK_REPLAY needs MIRAGE_V41_DSPARK_REPLAY_OUT=<writable directory>");
  result.output_dir = expand_rank_placeholder(out, rank);
  if (const char* limit = std::getenv("MIRAGE_V41_DSPARK_REPLAY_LIMIT"); limit != nullptr && *limit != '\0') {
    const std::string_view text(limit);
    const auto parsed = std::from_chars(text.data(), text.data() + text.size(), result.limit);
    require(parsed.ec == std::errc{} && parsed.ptr == text.data() + text.size(),
            "MIRAGE_V41_DSPARK_REPLAY_LIMIT must be a step count");
  }
  if (const char* sampling = std::getenv("MIRAGE_V41_DSPARK_REPLAY_SAMPLING"); sampling != nullptr)
    result.sampling = parse_replay_sampling(sampling);
  result.on = true;
  return result;
}

void run_drafter_replay(DsparkDrafter& drafter, const ReplaySwitch& replay, const std::uint32_t rank,
                        std::ostream& log, const std::function<std::uint64_t()>& mem_available,
                        const ReplaySetSampling& set_sampling) {
  require(replay.on && !replay.traces.empty(), "replay is not configured");
  require(!replay.sampling || static_cast<bool>(set_sampling),
          "MIRAGE_V41_DSPARK_REPLAY_SAMPLING needs the coupled drafter (MIRAGE_V41_DSPARK_COUPLED=1 on every rank)");
  // The drafter samples for the whole replay and is greedy again afterwards.
  struct Restore final {
    const ReplaySetSampling* set{};
    ~Restore() {
      if (set != nullptr) (*set)(std::nullopt);
    }
  } restore;
  if (replay.sampling) {
    restore.set = &set_sampling;
    set_sampling(replay.sampling);
    log << "[v41-dspark-replay] rank " << rank << " coupled drafts: temperature=" << replay.sampling->temperature
        << " top_p=" << replay.sampling->top_p << " top_k=" << replay.sampling->top_k
        << " seed=" << replay.sampling->seed << std::endl;
  }
  const std::string suffix = replay.sampling ? ".coupled" : "";
  const auto& g = drafter.geometry();
  std::error_code error;
  require(fs::is_directory(replay.output_dir, error),
          "MIRAGE_V41_DSPARK_REPLAY_OUT is not a directory: " + replay.output_dir.string());
  const auto gib = [](const std::uint64_t bytes) { return static_cast<double>(bytes) / static_cast<double>(1ULL << 30); };
  for (const auto& path : replay.traces) {
    const auto trace = read_replay_trace(path);
    require(trace.width == g.main_hidden_width,
            "trace row width " + std::to_string(trace.width) + " differs from the drafter's " +
                std::to_string(g.main_hidden_width));
    require(trace.positions + g.block_size + 1 <= g.max_positions, "trace exceeds the drafter Plan's positions");
    const auto stem = path.stem().string() + suffix;
    const auto bin = replay.output_dir / (stem + ".native-rank" + std::to_string(rank) + ".bin");
    const auto json = replay.output_dir / (stem + ".native-rank" + std::to_string(rank) + ".json");
    log << "[v41-dspark-replay] rank " << rank << " trace=" << path.string() << " positions=" << trace.positions
        << " prefill=" << trace.prefill << " steps=" << (trace.positions - trace.prefill + 1)
        << (replay.limit ? " limit=" + std::to_string(replay.limit) : std::string())
        << " -> " << bin.string() << std::endl;
    // A fresh window on state 0 (all-invalid), as the recorder's reset().
    drafter.bind(0);
    drafter.clear(0);
    const auto before = mem_available ? mem_available() : 0;
    const auto started = std::chrono::steady_clock::now();
    std::uint64_t after_first = 0;
    const auto result = replay_trace(
        trace, g.window, g.block_size,
        [&drafter](const DraftStepRequest& request, DraftStepTiming* timing) {
          return drafter.draft_step(request, timing);
        },
        replay.limit, [&](const std::size_t index) {
          if (index == 0 && mem_available) after_first = mem_available();
          if ((index + 1) % 64 == 0)
            log << "[v41-dspark-replay] rank " << rank << " step " << index + 1 << std::endl;
        });
    const std::chrono::duration<double> wall = std::chrono::steady_clock::now() - started;
    const auto after = mem_available ? mem_available() : 0;
    const auto summary = summarize_replay(result, trace.tokens);
    write_replay_drafts(bin, result, rank);
    write_replay_summary(json, result, summary, rank, path.string(), stem);
    log << "[v41-dspark-replay] rank " << rank << " done trace=" << stem << " steps=" << summary.steps
        << " wall_s=" << wall.count() << " seed_rows=" << result.steps.front().rows
        << " seed_step_ms=" << summary.seed_step_ms << " step_ms mean=" << summary.mean_step_ms
        << " median=" << summary.median_step_ms << " min=" << summary.min_step_ms << " max=" << summary.max_step_ms
        << " (upload=" << summary.mean_upload_ms << " run=" << summary.mean_run_ms
        << " readback=" << summary.mean_readback_ms << ") accepted_k5=" << summary.mean_accepted_drafts_k5
        << " first_hit=" << summary.first_draft_hit_rate << " k_cap=" << summary.mean_k_confidence_cap
        << " invalid_drafts=" << summary.invalid_drafts;
    if (mem_available)
      log << " mem_available_gib before=" << gib(before) << " after_first_step=" << gib(after_first)
          << " after=" << gib(after);
    log << std::endl;
  }
}

}  // namespace mirage::experiments::deepseek_v41::serve::dspark
