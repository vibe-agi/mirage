#pragma once

// Harness-side token sampling for a ModelSession's logits port (M7, M7b;
// V4 and any model with fp32 logits). The model step is unchanged: its graph
// still ends in the greedy node. When a request samples, the draw runs after
// the step on the sampler's own stream (definition:
// backends/deepseek_v4_ffn/.../sampler.hpp). The vocabulary is the logits
// port's width and the logits layout comes from the model (LogitsLayout: the
// V4 lm_head node's record by default; replicated full logits, e.g. the V4.1
// plugin's LM head, pass full_logits_layout):
//
//   TP vocab shards (local-argmax Package), candidate exchange (M7b):
//     pinned SamplerParams --H2D--> device params
//     local keys + this rank's candidate block (<= 2048 tokens + exact rest)
//     one all-gather of the blocks (16 KB per rank)
//     merge -> SamplerDecision --D2H--> pinned host
//   then only if the decision asks for it: the owner scan (top_p >= 1: the
//   owner of u scans its shard, 8-byte all-gather) or the full exchange below.
//   Full exchange (replicated logits, fallback, MIRAGE_V4_SAMPLER_TP=0):
//     params --H2D-->, [all-gather of the fp32 shards], sampler kernels,
//     token --D2H--> pinned host.
//
// Each sequence is captured once into a CUDA graph (per logits buffer and
// layout) and replayed for every draw; the host only rewrites the pinned
// parameters, and only after the previous replay has completed, so the
// upload is stream-ordered and never races a running graph. ModelSession::run
// returns after the model graph completed, so the draw needs no extra event.
// Every rank takes the same path (decisions depend only on the gathered
// bytes and the parameters) and draws the same token; greedy steps never
// touch the sampler (no collective). MIRAGE_V4_SAMPLER_EAGER=1 enqueues the
// same work without graphs.

#include "model_runtime.hpp"
#include "mirage/backends/deepseek_v4_ffn/sampler.hpp"

#include <cuda.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <ostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace mirage::experiments::deepseek_v4 {

// Generic sampling request (protocol v2 "sampling"); temperature <= 0 is greedy.
struct SamplingSettings final {
  float temperature{0.0F};
  float top_p{1.0F};
  std::uint32_t top_k{0};
  std::uint64_t seed{0};
  [[nodiscard]] bool greedy() const noexcept { return !(temperature > 0.0F); }
};

// Three int64 words carried by the TP2 session control link.
inline void encode_sampling(const SamplingSettings& s, std::int64_t words[3]) {
  std::uint32_t t{}, p{};
  std::memcpy(&t, &s.temperature, sizeof(t));
  std::memcpy(&p, &s.top_p, sizeof(p));
  words[0] = static_cast<std::int64_t>((static_cast<std::uint64_t>(p) << 32) | t);
  words[1] = static_cast<std::int64_t>(s.top_k);
  words[2] = static_cast<std::int64_t>(s.seed);
}

inline SamplingSettings decode_sampling(const std::int64_t words[3]) {
  SamplingSettings s;
  const auto packed = static_cast<std::uint64_t>(words[0]);
  const auto t = static_cast<std::uint32_t>(packed), p = static_cast<std::uint32_t>(packed >> 32);
  std::memcpy(&s.temperature, &t, sizeof(t));
  std::memcpy(&s.top_p, &p, sizeof(p));
  s.top_k = static_cast<std::uint32_t>(words[1]);
  s.seed = static_cast<std::uint64_t>(words[2]);
  return s;
}

// MIRAGE_V4_SAMPLE="temperature,top_p,top_k,seed" (for --generate); unset or
// temperature <= 0 is greedy.
inline SamplingSettings sampling_from_env() {
  SamplingSettings s;
  const char* text = std::getenv("MIRAGE_V4_SAMPLE");
  if (!text || !*text) return s;
  std::string value(text);
  float numbers[2]{};
  unsigned long long integers[2]{};
  std::size_t used = 0;
  try {
    for (int field = 0; field < 4; ++field) {
      const auto comma = value.find(',');
      if ((field < 3) == (comma == std::string::npos)) throw std::invalid_argument("fields");
      const std::string item = value.substr(0, comma);
      if (field < 2) numbers[field] = std::stof(item, &used);
      else integers[field - 2] = std::stoull(item, &used, 0);
      if (used != item.size()) throw std::invalid_argument("trailing");
      value = comma == std::string::npos ? std::string{} : value.substr(comma + 1);
    }
  } catch (const std::exception&) {
    throw std::runtime_error("MIRAGE_V4_SAMPLE must be temperature,top_p,top_k,seed");
  }
  s.temperature = numbers[0];
  s.top_p = numbers[1];
  s.top_k = static_cast<std::uint32_t>(integers[0]);
  s.seed = integers[1];
  return s;
}

// Where the model's LM head left the logits of the step just run.
struct LogitsLayout final {
  enum Kind : int { unknown = 0, full = 1, shard = 2 };
  int kind{unknown};
  int shard_offset{0};  // shard: float offset of this rank's shard in the logits buffer
  int shard_count{0};   // shard: logits per rank (vocab = world * shard_count)
  int rank{0};          // shard: this rank; its global ids start at rank * shard_count
  // shard: the buffer's first 2 * world floats hold the all-reduced
  // local-argmax header (one (value, id) pair per rank), which enables the
  // candidate exchange; without it every draw uses the full exchange.
  bool argmax_header{false};
};
using LogitsLayoutSource = LogitsLayout (*)(const model_runtime_candidate::BufferView& logits);

// The V4 lm_head node records its layout at every launch or capture: full
// logits, or this TP rank's shard (rank 0's 64 floats in, rank r > 0's at
// r * count) behind the local-argmax header.
inline LogitsLayout v4_lm_head_layout(const model_runtime_candidate::BufferView&) {
  int offset = 0, count = 0;
  const int kind = mirage_deepseek_v4_lm_head_layout(&offset, &count);
  if (kind == LogitsLayout::full) return {LogitsLayout::full, 0, 0, 0, false};
  if (kind != LogitsLayout::shard || count <= 0) return {};
  return {LogitsLayout::shard, offset, count, offset / count, true};
}

// Logits replicated on every rank (no TP vocab split): no exchange at all.
inline LogitsLayout full_logits_layout(const model_runtime_candidate::BufferView&) {
  return {LogitsLayout::full, 0, 0, 0, false};
}

class TokenSampler final {
 public:
  // `gather`/`gather_opaque`: the TP all-gather (null without a TP vocab
  // split); `layout`: where the model leaves its logits.
  TokenSampler(backends::deepseek_v4_ffn::SamplerAllGather gather, void* gather_opaque,
               LogitsLayoutSource layout = v4_lm_head_layout)
      : gather_(gather), gather_opaque_(gather_opaque), layout_(layout),
        eager_(std::getenv("MIRAGE_V4_SAMPLER_EAGER") != nullptr),
        tp_(!(std::getenv("MIRAGE_V4_SAMPLER_TP") &&
              std::string_view(std::getenv("MIRAGE_V4_SAMPLER_TP")) == "0")) {
    check(cuStreamCreate(&stream_, CU_STREAM_NON_BLOCKING), "V4 sampler stream");
    check(cuMemHostAlloc(&pinned_, sizeof(Pinned), 0), "V4 sampler pinned memory");
    std::memset(pinned_, 0, sizeof(Pinned));
    check(cuMemAlloc(&params_, sizeof(backends::deepseek_v4_ffn::SamplerParams)),
          "V4 sampler params");
    check(cuMemAlloc(&token_, sizeof(std::int64_t)), "V4 sampler token");
    check(cuMemAlloc(&decision_, sizeof(backends::deepseek_v4_ffn::SamplerDecision)),
          "V4 sampler decision");
  }
  ~TokenSampler() {
    for (auto* graph : {&full_, &candidates_, &scan_}) graph->reset();
    if (stream_) cuStreamSynchronize(stream_);
    for (auto pointer : {params_, token_, decision_, workspace_, gathered_, tp_workspace_, send_,
                         recv_, slot_, slots_})
      if (pointer) cuMemFree(pointer);
    if (pinned_) cuMemFreeHost(pinned_);
    if (stream_) cuStreamDestroy(stream_);
  }
  TokenSampler(const TokenSampler&) = delete;
  TokenSampler& operator=(const TokenSampler&) = delete;

  // Draw the token that follows the step just completed on `logits` (the
  // session's logits port). `position` = absolute position of the drawn token
  // (the session position after the step).
  std::int64_t draw(const model_runtime_candidate::BufferView& logits,
                    const SamplingSettings& settings, std::uint64_t position) {
    const auto started = std::chrono::steady_clock::now();
    const auto token = draw_once(logits, settings, position, tp_);
    ++draws_;
    elapsed_ns_ += static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() -
                                                             started)
            .count());
    return token;
  }

  [[nodiscard]] std::uint64_t draws() const noexcept { return draws_; }
  [[nodiscard]] double mean_us() const noexcept {
    return draws_ ? static_cast<double>(elapsed_ns_) / 1000.0 / static_cast<double>(draws_) : 0.0;
  }
  // Draws per path: candidate exchange resolved / owner scan / full exchange.
  [[nodiscard]] std::string paths() const {
    return std::to_string(resolved_) + "/" + std::to_string(owner_scans_) + "/" +
           std::to_string(full_draws_);
  }

  // TP2 microbenchmark and cross-check (MIRAGE_V4_SAMPLER_BENCH=N, --generate;
  // every rank runs the same sequence of collectives). Host microseconds per
  // launch + stream synchronize of: an empty graph; all-gathers of 8 B, the
  // candidate block, 64 KB and the fp32 shard per rank, captured and eager;
  // 8 chained 8-byte all-gathers in one graph; draws through the candidate
  // exchange and through the full exchange, captured and eager (same
  // positions: the captured draws' tokens must match). Then draws at several
  // sampling settings through both exchanges on the same logits (tokens must
  // match; path counts per setting). The session's path counters are
  // restored afterwards.
  void bench(const model_runtime_candidate::BufferView& logits, const SamplingSettings& settings,
             std::ostream& out) {
    int iterations = 50;
    if (const char* text = std::getenv("MIRAGE_V4_SAMPLER_BENCH"))
      iterations = std::max(5, std::min(10000, std::atoi(text)));
    const auto layout = layout_(logits);
    const int vocab = static_cast<int>(logits.shape[1]);
    const bool shard = layout.kind == LogitsLayout::shard && layout.shard_count > 0 &&
                       vocab % layout.shard_count == 0;
    const int world = shard ? vocab / layout.shard_count : 1;
    const bool tp = shard && gather_ != nullptr && layout.argmax_header;
    const auto saved = std::array<std::uint64_t, 3>{resolved_, owner_scans_, full_draws_};
    out << "sampler_bench iterations=" << iterations << " layout=" << layout.kind
        << " vocab=" << vocab << " world=" << world << " rank=" << layout.rank
        << " sample=" << settings.temperature << ',' << settings.top_p << ',' << settings.top_k
        << ',' << settings.seed << std::endl;
    const auto elapsed_us = [](std::chrono::steady_clock::time_point started) {
      return static_cast<double>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                     std::chrono::steady_clock::now() - started)
                                     .count()) /
             1000.0;
    };
    const auto report = [&](const std::string& name, std::size_t bytes,
                            std::vector<double>& samples) {
      std::sort(samples.begin(), samples.end());
      const auto at = [&](double q) {
        return samples[std::min(samples.size() - 1,
                                static_cast<std::size_t>(q * static_cast<double>(samples.size())))];
      };
      out << "sampler_bench case=" << name << " bytes_per_rank=" << bytes
          << " median_us=" << at(0.5) << " p10_us=" << at(0.1) << " p90_us=" << at(0.9)
          << std::endl;
    };
    const auto time_graph = [&](const std::string& name, std::size_t bytes,
                                const std::function<void()>& enqueue) {
      Graph graph;
      capture(graph, enqueue);
      for (int i = 0; i < 3; ++i) launch_sync(graph);
      std::vector<double> samples;
      for (int i = 0; i < iterations; ++i) {
        const auto started = std::chrono::steady_clock::now();
        launch_sync(graph);
        samples.push_back(elapsed_us(started));
      }
      graph.reset();
      report(name, bytes, samples);
    };
    const auto time_eager = [&](const std::string& name, std::size_t bytes,
                                const std::function<void()>& enqueue) {
      std::vector<double> samples;
      for (int i = 0; i < iterations + 3; ++i) {
        const auto started = std::chrono::steady_clock::now();
        enqueue();
        check(cuStreamSynchronize(stream_), "V4 sampler bench sync");
        if (i >= 3) samples.push_back(elapsed_us(started));
      }
      report(name, bytes, samples);
    };
    // The largest exchange is this model's fp32 shard.
    const std::size_t largest =
        std::max<std::size_t>(65536, static_cast<std::size_t>(vocab / world) * sizeof(float));
    CUdeviceptr send{}, recv{};
    check(cuMemAlloc(&send, largest), "V4 sampler bench send");
    check(cuMemAlloc(&recv, static_cast<std::size_t>(world) * largest), "V4 sampler bench recv");
    check(cuMemsetD8(send, 0, largest), "V4 sampler bench zero");
    time_graph("empty", 0, [&] { check(cuMemsetD8Async(recv, 0, 8, stream_), "memset"); });
    if (gather_ && world > 1) {
      const std::size_t block = mirage_deepseek_v4_sampler_tp_block_bytes(world);
      for (const std::size_t bytes : {std::size_t{8}, block, std::size_t{65536}, largest})
        time_graph("all_gather", bytes, [&] { gather_bytes(send, recv, bytes); });
      for (const std::size_t bytes : {std::size_t{8}, block, largest})
        time_eager("all_gather_eager", bytes, [&] { gather_bytes(send, recv, bytes); });
      time_graph("all_gather_x8", 8, [&] {
        for (int i = 0; i < 8; ++i) gather_bytes(send, recv, 8);
      });
    }
    cuMemFree(send);
    cuMemFree(recv);
    // Timed draws: candidate exchange vs full exchange at the same positions,
    // with the captured graphs and eagerly (the same work without graphs).
    std::vector<std::int64_t> tokens[2];
    const bool eager = eager_;
    for (const bool use_eager : {false, true}) {
      eager_ = use_eager;
      for (const bool candidates : {true, false}) {
        if (candidates && !tp) continue;
        const auto before = std::array<std::uint64_t, 3>{resolved_, owner_scans_, full_draws_};
        std::vector<double> samples;
        for (int i = 0; i < iterations + 3; ++i) {
          const auto started = std::chrono::steady_clock::now();
          const auto token =
              draw_once(logits, settings, 1000 + static_cast<std::uint64_t>(i), candidates);
          if (!use_eager) tokens[candidates ? 0 : 1].push_back(token);
          if (i >= 3) samples.push_back(elapsed_us(started));
        }
        report(std::string(candidates ? "draw_candidates" : "draw_full") +
                   (use_eager ? "_eager" : ""),
               0, samples);
        out << "sampler_bench draws=" << iterations + 3 << " paths(resolved/owner/full)="
            << resolved_ - before[0] << '/' << owner_scans_ - before[1] << '/'
            << full_draws_ - before[2] << std::endl;
      }
    }
    eager_ = eager;
    // Cross-check: the same draws through both exchanges at several settings.
    if (tp) {
      std::size_t mismatches = 0, checked = 0;
      for (std::size_t i = 0; i < tokens[0].size() && i < tokens[1].size(); ++i, ++checked)
        mismatches += tokens[0][i] != tokens[1][i] ? 1 : 0;
      const SamplingSettings grid[]{
          {1.0F, 0.95F, 0, settings.seed},  {1.0F, 1.0F, 0, settings.seed},
          {0.7F, 0.95F, 40, settings.seed}, {1.0F, 0.5F, 0, settings.seed},
          {1.5F, 0.99F, 0, settings.seed},  {1.0F, 1.0F, 1000, settings.seed},
          {2.0F, 0.95F, 0, settings.seed}};
      for (const auto& check_settings : grid) {
        const auto before = std::array<std::uint64_t, 3>{resolved_, owner_scans_, full_draws_};
        std::size_t differ = 0;
        constexpr int per_setting = 16;
        for (int i = 0; i < per_setting; ++i) {
          const auto position = 5000 + static_cast<std::uint64_t>(i);
          const auto a = draw_once(logits, check_settings, position, true);
          const auto after = std::array<std::uint64_t, 3>{resolved_, owner_scans_, full_draws_};
          const auto b = draw_once(logits, check_settings, position, false);
          full_draws_ = after[2];  // count the candidate draws' paths only
          differ += a != b ? 1 : 0;
        }
        mismatches += differ;
        checked += per_setting;
        out << "sampler_bench check sample=" << check_settings.temperature << ','
            << check_settings.top_p << ',' << check_settings.top_k << " draws=" << per_setting
            << " token_mismatches=" << differ << " paths(resolved/owner/full)="
            << resolved_ - before[0] << '/' << owner_scans_ - before[1] << '/'
            << full_draws_ - before[2] << std::endl;
      }
      out << "sampler_bench cross_check draws=" << checked << " token_mismatches=" << mismatches
          << std::endl;
    }
    resolved_ = saved[0];
    owner_scans_ = saved[1];
    full_draws_ = saved[2];
  }

 private:
  using Decision = backends::deepseek_v4_ffn::SamplerDecision;
  struct Pinned {
    backends::deepseek_v4_ffn::SamplerParams params;
    std::int64_t token;
    Decision decision;
  };
  // One captured sequence and the buffers it was captured for.
  struct Graph {
    CUgraph graph{};
    CUgraphExec exec{};
    void* logits{};
    std::array<int, 4> key{};
    void reset() noexcept {
      if (exec) cuGraphExecDestroy(exec);
      if (graph) cuGraphDestroy(graph);
      exec = nullptr;
      graph = nullptr;
      logits = nullptr;
    }
  };

  static void check(CUresult status, const char* what) {
    if (status != CUDA_SUCCESS) {
      const char* name = nullptr;
      cuGetErrorName(status, &name);
      throw std::runtime_error(std::string(what) + " failed: " + (name ? name : "?"));
    }
  }
  static void check(int status, const char* what) {
    if (status != 0)
      throw std::runtime_error(std::string(what) + " failed (cudaError " + std::to_string(status) +
                               ")");
  }

  void capture(Graph& graph, const std::function<void()>& enqueue) {
    graph.reset();
    check(cuStreamBeginCapture(stream_, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL),
          "V4 sampler capture");
    try {
      enqueue();
    } catch (...) {
      CUgraph broken{};
      cuStreamEndCapture(stream_, &broken);
      if (broken) cuGraphDestroy(broken);
      throw;
    }
    check(cuStreamEndCapture(stream_, &graph.graph), "V4 sampler end capture");
    check(cuGraphInstantiate(&graph.exec, graph.graph, 0), "V4 sampler graph instantiate");
  }

  void launch_sync(Graph& graph) {
    check(cuGraphLaunch(graph.exec, stream_), "V4 sampler graph launch");
    check(cuStreamSynchronize(stream_), "V4 sampler draw");
  }

  // Captured once per (logits buffer, key); eager when MIRAGE_V4_SAMPLER_EAGER.
  void run(Graph& graph, void* logits, const std::array<int, 4>& key,
           const std::function<void()>& enqueue) {
    if (eager_) {
      enqueue();
      check(cuStreamSynchronize(stream_), "V4 sampler draw");
      return;
    }
    if (!graph.exec || graph.logits != logits || graph.key != key) {
      capture(graph, enqueue);
      graph.logits = logits;
      graph.key = key;
    }
    launch_sync(graph);
  }

  void gather_bytes(CUdeviceptr send, CUdeviceptr recv, std::size_t bytes) {
    if (!gather_(gather_opaque_, reinterpret_cast<const void*>(send), reinterpret_cast<void*>(recv),
                 bytes / sizeof(float), stream_))
      throw std::runtime_error("V4 sampler all-gather failed");
  }

  std::int64_t draw_once(const model_runtime_candidate::BufferView& logits,
                         const SamplingSettings& settings, std::uint64_t position,
                         bool candidates) {
    if (!logits.device || logits.rank != 2 || logits.shape[1] <= 0 ||
        logits.bytes < static_cast<std::size_t>(logits.shape[1]) * sizeof(float))
      throw std::runtime_error("V4 sampler logits port differs");
    const int vocab = static_cast<int>(logits.shape[1]);
    const auto layout = layout_(logits);
    const bool shard = layout.kind == LogitsLayout::shard && gather_ && layout.shard_count > 0 &&
                       vocab % layout.shard_count == 0 && layout.shard_offset >= 0 &&
                       static_cast<std::size_t>(layout.shard_offset + layout.shard_count) *
                               sizeof(float) <= logits.bytes &&
                       layout.rank >= 0 && layout.rank < vocab / layout.shard_count;
    if (layout.kind != LogitsLayout::full && !shard)
      throw std::runtime_error("V4 sampler: LM-head logits layout is unknown or needs a TP gather");
    auto* pinned = static_cast<Pinned*>(pinned_);
    pinned->params = {1U, settings.temperature, settings.top_p, settings.top_k, settings.seed,
                      position};
    pinned->token = -1;
    std::int64_t token = -1;
    if (shard && candidates && layout.argmax_header)
      token = draw_candidates(logits.device, vocab, layout);
    else
      token = draw_full(logits.device, vocab, layout);
    if (token < 0 || token >= vocab) throw std::runtime_error("V4 sampler token is out of range");
    return token;
  }

  // Full exchange (M7): all-gather of the fp32 shards (TP) and the sampler.
  std::int64_t draw_full(void* logits, int vocab, const LogitsLayout& layout) {
    if (vocab != allocated_vocab_) {
      for (auto* pointer : {&workspace_, &gathered_})
        if (*pointer) {
          cuMemFree(*pointer);
          *pointer = 0;
        }
      check(cuMemAlloc(&workspace_, mirage_deepseek_v4_sampler_workspace_bytes(vocab)),
            "V4 sampler workspace");
      check(cuMemAlloc(&gathered_, static_cast<std::size_t>(vocab) * sizeof(float)),
            "V4 sampler gather buffer");
      allocated_vocab_ = vocab;
      full_.reset();
    }
    auto* pinned = static_cast<Pinned*>(pinned_);
    const bool shard = layout.kind == LogitsLayout::shard;
    run(full_, logits, {vocab, layout.kind, layout.shard_offset, layout.shard_count}, [&] {
      check(cuMemcpyHtoDAsync(params_, &pinned->params, sizeof(pinned->params), stream_),
            "V4 sampler params upload");
      const auto as_void = [](CUdeviceptr pointer) { return reinterpret_cast<void*>(pointer); };
      check(shard ? mirage_deepseek_v4_sample_shard_exchange(
                        logits, vocab, layout.shard_offset, layout.shard_count,
                        as_void(gathered_), gather_, gather_opaque_, as_void(params_),
                        as_void(workspace_), as_void(token_), nullptr, stream_)
                  : mirage_deepseek_v4_sample(logits, vocab, as_void(params_),
                                              as_void(workspace_), as_void(token_), nullptr,
                                              stream_),
            "V4 sampler launch");
      check(cuMemcpyDtoHAsync(&pinned->token, token_, sizeof(std::int64_t), stream_),
            "V4 sampler token download");
    });
    ++full_draws_;
    return pinned->token;
  }

  // Candidate exchange (M7b): local keys + one small all-gather + merge; the
  // owner scan or the full exchange only when the merge asks for them. All
  // ranks read the same decision from the same gathered bytes.
  std::int64_t draw_candidates(void* logits, int vocab, const LogitsLayout& layout) {
    const int offset = layout.shard_offset, count = layout.shard_count, rank = layout.rank;
    const int world = vocab / count;
    const std::size_t block = mirage_deepseek_v4_sampler_tp_block_bytes(world);
    if (block == 0 || world < 2) return draw_full(logits, vocab, layout);
    if (count != tp_count_ || world != tp_world_) {
      for (auto* pointer : {&tp_workspace_, &send_, &recv_, &slot_, &slots_})
        if (*pointer) {
          cuMemFree(*pointer);
          *pointer = 0;
        }
      check(cuMemAlloc(&tp_workspace_, mirage_deepseek_v4_sampler_tp_workspace_bytes(count)),
            "V4 sampler TP workspace");
      check(cuMemAlloc(&send_, block), "V4 sampler TP send block");
      check(cuMemAlloc(&recv_, block * static_cast<std::size_t>(world)), "V4 sampler TP blocks");
      check(cuMemAlloc(&slot_, sizeof(std::int64_t)), "V4 sampler TP slot");
      check(cuMemAlloc(&slots_, sizeof(std::int64_t) * static_cast<std::size_t>(world)),
            "V4 sampler TP slots");
      tp_count_ = count;
      tp_world_ = world;
      candidates_.reset();
      scan_.reset();
    }
    auto* pinned = static_cast<Pinned*>(pinned_);
    const auto as_void = [](CUdeviceptr pointer) { return reinterpret_cast<void*>(pointer); };
    const std::array<int, 4> key{offset, count, rank, world};
    run(candidates_, logits, key, [&] {
      check(cuMemcpyHtoDAsync(params_, &pinned->params, sizeof(pinned->params), stream_),
            "V4 sampler params upload");
      check(mirage_deepseek_v4_sample_tp_local(logits, offset, count, rank, world,
                                               as_void(params_), as_void(tp_workspace_),
                                               as_void(send_), stream_),
            "V4 sampler TP local stage");
      gather_bytes(send_, recv_, block);
      check(mirage_deepseek_v4_sample_tp_merge(as_void(recv_), world, as_void(params_),
                                               as_void(decision_), stream_),
            "V4 sampler TP merge");
      check(cuMemcpyDtoHAsync(&pinned->decision, decision_, sizeof(Decision), stream_),
            "V4 sampler decision download");
    });
    const auto path = static_cast<backends::deepseek_v4_ffn::SamplerPath>(pinned->decision.path);
    if (path == backends::deepseek_v4_ffn::SamplerPath::resolved) {
      ++resolved_;
      return pinned->decision.token;
    }
    if (path == backends::deepseek_v4_ffn::SamplerPath::owner_scan) {
      run(scan_, logits, key, [&] {
        check(mirage_deepseek_v4_sample_tp_scan(as_void(decision_), offset, count, rank,
                                                as_void(tp_workspace_), as_void(slot_), stream_),
              "V4 sampler TP owner scan");
        gather_bytes(slot_, slots_, sizeof(std::int64_t));
        check(mirage_deepseek_v4_sample_tp_finish(as_void(slots_), as_void(decision_), stream_),
              "V4 sampler TP finish");
        check(cuMemcpyDtoHAsync(&pinned->decision, decision_, sizeof(Decision), stream_),
              "V4 sampler decision download");
      });
      ++owner_scans_;
      return pinned->decision.token;
    }
    return draw_full(logits, vocab, layout);
  }

  backends::deepseek_v4_ffn::SamplerAllGather gather_{};
  void* gather_opaque_{};
  LogitsLayoutSource layout_{};
  bool eager_{};
  bool tp_{};
  CUstream stream_{};
  void* pinned_{};
  CUdeviceptr params_{}, token_{}, decision_{}, workspace_{}, gathered_{};
  CUdeviceptr tp_workspace_{}, send_{}, recv_{}, slot_{}, slots_{};
  int allocated_vocab_{}, tp_count_{}, tp_world_{};
  Graph full_, candidates_, scan_;
  std::uint64_t draws_{}, elapsed_ns_{};
  std::uint64_t resolved_{}, owner_scans_{}, full_draws_{};
};

}  // namespace mirage::experiments::deepseek_v4
