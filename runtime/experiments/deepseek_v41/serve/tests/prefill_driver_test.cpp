// Host test of the V4.1 layer-major prefill driver (serve/prefill_driver.hpp)
// on a toy model with V4.1's exact cross-row dependency structure, run as two
// TP ranks (threads) over a rendezvous collective:
//   - 40 layers; a window ring of W rows per layer (position q in slot q % W);
//     layers 2..19 ratio 2 with KV sources 2/8/14 (compressor tails, pooled
//     per group of 2), layers 20..39 ratio 1 with layer 20 the only source;
//     index sources 2/8/14/20/24/28/32/36 (per-rank partial scores, BF16-style
//     all-reduce), layer-20 candidate blocks masking 24/28/32/36, the other
//     layers reusing their index source's top-k of the same row;
//   - Engram at layers 1 and 14 from an n-gram of the session's token cache;
//   - mHC's shifted pre-mix (attention reads the previous FFN's pre, writes the
//     next one); the FFN routes 6 of 384 Experts, owners 192 + 192, per-row y
//     accumulated order-sensitively in ascending Expert id, owner all-reduce,
//     shared Expert; vocab-half embedding and LM head.
// Every value is a hash of everything it read, so any wrong byte changes every
// later output. The toy also asserts what a wrong schedule would violate: a
// window slot must hold the expected position, compressed rows and index keys
// must exist, a row's input must be the previous layer's output, top-k lists
// and candidates must come from the right layer for the same row, Experts must
// arrive ascending, exactly the routed ones, with the block the store returned,
// released only after a device sync with at most two layers live, and a
// checkpoint capture must see exactly the ring rows [C - W, C).
// Gate: layer-major prefill with CED off and on equals scalar stepwise decode
// (every checkpoint snapshot, the state, the last-row logits and 16 greedy
// tokens), both ranks agree, and the collective sequences match; the gate probe
// passes on the toy; mutated plans and an injected rank failure are caught.
// The M8 store's layer-major API is checked through SessionCheckpoints.
#include "prefill_checkpoints.hpp"
#include "prefill_driver.hpp"
#include "prefill_plan.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace sv = mirage::experiments::deepseek_v41::serve;
namespace st = mirage::experiments::deepseek_v4_state;

namespace {

int failures = 0;
void expect(bool ok, const std::string& what) {
  if (ok) return;
  ++failures;
  std::fprintf(stderr, "FAIL: %s\n", what.c_str());
}
void check(bool ok, const std::string& what) {
  if (!ok) throw std::runtime_error("toy: " + what);
}

std::uint64_t mix64(std::uint64_t x) {
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}
template <typename... T>
std::uint64_t H(std::uint64_t first, T... rest) {
  std::uint64_t h = mix64(first);
  ((h = mix64(h ^ static_cast<std::uint64_t>(rest))), ...);
  return h;
}

// ---- toy model structure (V4.1) ---------------------------------------------

struct Shape final {
  std::uint32_t layers{40}, first_decoder{20}, window{8};
  std::uint32_t index_topk{4}, candidate_blocks{3}, block{4};
  std::uint32_t experts{384}, routes{6}, world{2}, vocab{64};
  std::uint64_t max_positions{4096};

  [[nodiscard]] int ratio(std::uint32_t layer) const { return layer < 2 ? 0 : layer < first_decoder ? 2 : 1; }
  [[nodiscard]] static bool kv_source(std::uint32_t layer) {
    return layer == 2 || layer == 8 || layer == 14 || layer == 20;
  }
  [[nodiscard]] static bool index_source(std::uint32_t layer) {
    return kv_source(layer) || layer == 24 || layer == 28 || layer == 32 || layer == 36;
  }
  [[nodiscard]] static std::uint32_t kv_source_of(std::uint32_t layer) {
    std::uint32_t source = 0;
    for (const std::uint32_t item : {2U, 8U, 14U, 20U})
      if (item <= layer) source = item;
    return source;
  }
  [[nodiscard]] static std::uint32_t index_source_of(std::uint32_t layer) {
    std::uint32_t source = 0;
    for (const std::uint32_t item : {2U, 8U, 14U, 20U, 24U, 28U, 32U, 36U})
      if (item <= layer) source = item;
    return source;
  }
  [[nodiscard]] static bool engram(std::uint32_t layer) { return layer == 1 || layer == 14; }
  [[nodiscard]] std::uint32_t owned() const { return experts / world; }
};

struct Slot final {
  std::int64_t pos{-1};
  std::uint64_t val{};
  bool operator==(const Slot&) const = default;
};

struct LayerState final {
  std::vector<Slot> ring;
  std::vector<std::uint64_t> compressed, index_k;
  std::vector<std::uint8_t> written;
  std::array<Slot, 2> tail{};
  bool operator==(const LayerState&) const = default;
};

struct State final {
  std::vector<LayerState> layers;
  std::vector<std::int64_t> token_cache;
  std::uint64_t position{};
  bool operator==(const State&) const = default;
};

State make_state(const Shape& shape) {
  State state;
  state.layers.resize(shape.layers);
  for (std::uint32_t layer = 0; layer < shape.layers; ++layer) {
    auto& item = state.layers[layer];
    item.ring.resize(shape.window);
    if (Shape::kv_source(layer)) {
      const auto rows = shape.max_positions / static_cast<std::uint64_t>(shape.ratio(layer));
      item.compressed.assign(rows, 0);
      item.index_k.assign(rows, 0);
      item.written.assign(rows, 0);
    }
  }
  state.token_cache.assign(shape.max_positions, -1);
  return state;
}

std::uint64_t digest(const State& state) {
  std::uint64_t hash = H(state.position);
  for (const auto& layer : state.layers) {
    for (const auto& slot : layer.ring) hash = H(hash, slot.pos, slot.val);
    for (std::size_t j = 0; j < layer.compressed.size(); ++j)
      if (layer.written[j]) hash = H(hash, j, layer.compressed[j], layer.index_k[j]);
    for (const auto& slot : layer.tail) hash = H(hash, slot.pos, slot.val);
  }
  for (const auto token : state.token_cache) hash = H(hash, token);
  return hash;
}

// An M8-style checkpoint: every ring and every tail.
struct Snapshot final {
  std::vector<std::vector<Slot>> rings;
  std::vector<std::array<Slot, 2>> tails;
  bool operator==(const Snapshot&) const = default;
};
Snapshot snapshot(const State& state) {
  Snapshot result;
  for (const auto& layer : state.layers) {
    result.rings.push_back(layer.ring);
    result.tails.push_back(layer.tail);
  }
  return result;
}
std::uint64_t digest(const Snapshot& item) {
  std::uint64_t hash = 17;
  for (const auto& ring : item.rings)
    for (const auto& slot : ring) hash = H(hash, slot.pos, slot.val);
  for (const auto& tail : item.tails)
    for (const auto& slot : tail) hash = H(hash, slot.pos, slot.val);
  return hash;
}

// ---- the TP-N rendezvous (world 2: TP2; world 4: TP4) -------------------------

class World final {
 public:
  explicit World(std::uint32_t ranks = 2) : slots_(ranks) {}
  [[nodiscard]] std::uint32_t ranks() const { return static_cast<std::uint32_t>(slots_.size()); }
  // kind 0: FP32 sum, 1: BF16 sum (both the rank-ordered fold
  // ((x0 + x1) + x2) + x3), 2: all-gather (count words per rank, rank order).
  void exchange(std::uint32_t rank, int kind, std::uint64_t* data, std::size_t count) {
    std::unique_lock lock(mutex_);
    if (aborted_) throw std::runtime_error("toy collective aborted");
    slots_[rank] = {kind, count, data, true};
    const auto arrived = static_cast<std::size_t>(
        std::count_if(slots_.begin(), slots_.end(), [](const Pending& slot) { return slot.present; }));
    if (arrived < slots_.size()) {
      const auto generation = generation_;
      if (!changed_.wait_for(lock, std::chrono::seconds(60),
                             [&] { return aborted_ || generation_ != generation; })) {
        aborted_ = true;
        changed_.notify_all();
        throw std::runtime_error("toy collective timed out (ranks desynchronized)");
      }
      if (generation_ == generation) throw std::runtime_error("toy collective aborted");
      return;
    }
    for (const auto& other : slots_)
      if (other.kind != kind || other.count != count) {
        aborted_ = true;
        mismatch_ = true;
        changed_.notify_all();
        throw std::runtime_error("toy collective sequences differ between the ranks");
      }
    if (kind == 2) {
      // Rank r's block (at r * count) to every other rank.
      for (std::size_t source = 0; source < slots_.size(); ++source)
        for (std::size_t target = 0; target < slots_.size(); ++target)
          if (target != source)
            std::memcpy(slots_[target].data + source * count, slots_[source].data + source * count,
                        count * sizeof(std::uint64_t));
    } else {
      for (std::size_t i = 0; i < count; ++i) {
        std::uint64_t sum = slots_[0].data[i];
        for (std::size_t source = 1; source < slots_.size(); ++source) sum = sum + slots_[source].data[i];
        for (auto& slot : slots_) slot.data[i] = sum;
      }
    }
    ++operations_;
    for (auto& slot : slots_) slot.present = false;
    ++generation_;
    changed_.notify_all();
  }
  void abort() noexcept {
    std::lock_guard lock(mutex_);
    aborted_ = true;
    changed_.notify_all();
  }
  void reset() {
    std::lock_guard lock(mutex_);
    aborted_ = mismatch_ = false;
    for (auto& slot : slots_) slot.present = false;
  }
  [[nodiscard]] bool mismatch() const { return mismatch_; }
  [[nodiscard]] std::uint64_t operations() const { return operations_; }

 private:
  struct Pending final {
    int kind{};
    std::size_t count{};
    std::uint64_t* data{};
    bool present{};
  };
  std::mutex mutex_;
  std::condition_variable changed_;
  std::vector<Pending> slots_;
  std::uint64_t generation_{}, operations_{};
  bool aborted_{}, mismatch_{};
};

class ToyCollective final : public sv::CollectivePort {
 public:
  ToyCollective(World& world, std::uint32_t rank) : world_(world), rank_(rank) {}
  [[nodiscard]] std::uint32_t rank() const override { return rank_; }
  [[nodiscard]] std::uint32_t world() const override { return world_.ranks(); }
  // The toy's device values are uint64 words.
  void all_reduce_fp32(void* data, std::size_t count) override {
    world_.exchange(rank_, 0, static_cast<std::uint64_t*>(data), count);
  }
  void all_reduce_bf16(void* data, std::size_t count) override {
    world_.exchange(rank_, 1, static_cast<std::uint64_t*>(data), count);
  }
  void all_gather(void* data, std::size_t bytes) override {
    world_.exchange(rank_, 2, static_cast<std::uint64_t*>(data), bytes / sizeof(std::uint64_t));
  }
  void abort() noexcept override {
    ++aborts;
    world_.abort();
  }
  int aborts{};

 private:
  World& world_;
  std::uint32_t rank_;
};

// ---- one rank of the toy ------------------------------------------------------

struct Row final {
  std::uint64_t h{}, pre{};
  std::int32_t done{-2};  // last layer whose output h holds (-1: embedded)
  std::int32_t attn{-2};  // layer whose attention side ran last
  std::uint64_t x2{}, post{};
  std::vector<std::uint32_t> topk;
  std::int32_t topk_layer{-1};
  std::vector<std::uint32_t> candidates;  // block ids
  std::int32_t candidate_layer{-1};
  std::array<std::uint32_t, 6> route{};
  std::array<std::uint64_t, 6> weight{};
  std::int32_t routed{-2};
  std::uint64_t y{};
};

class ToyModel;

class ToyStore final : public sv::ExpertStorePort {
 public:
  ToyStore(const Shape& shape, std::uint32_t rank, const bool& pending)
      : shape_(shape), rank_(rank), pending_(pending), tokens_(shape.layers, std::vector<std::uint64_t>(shape.experts)) {
    for (std::uint32_t layer = 0; layer < shape.layers; ++layer)
      for (std::uint32_t expert = 0; expert < shape.experts; ++expert) tokens_[layer][expert] = H(99, layer, expert);
  }
  [[nodiscard]] bool owned(std::uint32_t expert) const {
    return expert / shape_.owned() == rank_;
  }
  void prefetch(std::uint32_t layer, std::span<const std::uint32_t> experts) override {
    for (const auto expert : experts) {
      check(owned(expert), "prefetch of a non-owned Expert");
      prefetched_[layer].insert(expert);
    }
    ++salt_;
    live_.insert(layer);
    check(live_.size() <= 2, "more than two layers live in the streaming ring");
    ++prefetches;
  }
  [[nodiscard]] const void* acquire(std::uint32_t layer, std::uint32_t expert) override {
    check(owned(expert), "acquire of a non-owned Expert");
    check(prefetched_[layer].count(expert) == 1, "acquire of a block nobody requested");
    check(acquired_[layer].insert(expert).second, "a block acquired twice in one layer");
    ++acquires;
    return &tokens_[layer][expert];
  }
  // About a third of the blocks are "ready" at once (a hash of the prefetch
  // call); the rest "complete" in hash order, not in ascending ids.
  [[nodiscard]] const void* try_acquire(std::uint32_t layer, std::uint32_t expert) override {
    check(owned(expert), "try_acquire of a non-owned Expert");
    check(prefetched_[layer].count(expert) == 1, "try_acquire of a block nobody requested");
    if (H(98, salt_, layer, expert) % 3 != 0) return nullptr;
    ++hits;
    return acquire(layer, expert);
  }
  void acquire_set(std::uint32_t layer, std::span<const std::uint32_t> experts, std::size_t required,
                   std::span<const void*> blocks) override {
    check(sets_.size() < max_sets_ && sets_.count(layer) == 0, "set limit exceeded or a layer's set twice");
    check(required <= experts.size() && blocks.size() == experts.size(), "acquire_set arguments");
    for (std::size_t i = 0; i < experts.size(); ++i) {
      check(owned(experts[i]), "acquire_set of a non-owned Expert");
      // Resident: read earlier by a required key, or resident from the start
      // (all but one in absent_one_in, per residency_epoch).
      const std::pair<std::uint32_t, std::uint32_t> key{layer, experts[i]};
      const bool resident = loaded_.count(key) != 0 || H(95, residency_epoch, layer, experts[i]) % absent_one_in != 0;
      if (i < required && !resident) {
        loaded_.insert(key);
        ++set_reads;
      }
      const bool present = i < required || resident;
      blocks[i] = present ? &tokens_[layer][experts[i]] : nullptr;
      absent += present ? 0 : 1;
    }
    sets_[layer] = SetState{};
    ++set_acquires;
  }
  // Before its fence only a set whose blocks nothing used yet.
  void release_set(std::uint32_t layer) override {
    const auto found = sets_.find(layer);
    check(found != sets_.end() && (found->second.fenced || !found->second.used),
          "set released before its fence passed");
    sets_.erase(found);
  }
  [[nodiscard]] std::size_t max_sets() const override { return max_sets_; }
  void fence_passed(std::uint32_t layer) {
    if (const auto found = sets_.find(layer); found != sets_.end()) found->second.fenced = true;
  }
  void use_set(std::uint32_t layer) {
    if (const auto found = sets_.find(layer); found != sets_.end()) found->second.used = true;
  }
  [[nodiscard]] std::size_t live_sets() const { return sets_.size(); }
  std::size_t max_sets_{2};
  std::uint64_t absent_one_in{4};  // resident-only keys absent at the call
  std::uint64_t residency_epoch{};
  std::uint64_t absent{}, set_acquires{}, set_reads{};
  void speculate(std::uint32_t layer, std::span<const std::uint32_t> experts) override {
    check(!live_.count(layer), "speculation for a layer already read");
    for (const auto expert : experts) check(owned(expert), "speculation of a non-owned Expert");
    speculated += experts.size();
    ++speculations;
  }
  [[nodiscard]] Arrival acquire_any(std::uint32_t layer, std::span<const std::uint32_t> pending) override {
    check(!pending.empty(), "acquire_any without pending blocks");
    std::size_t best = 0;
    for (std::size_t i = 1; i < pending.size(); ++i)
      if (H(97, salt_, layer, pending[i]) < H(97, salt_, layer, pending[best])) best = i;
    if (best != 0) ++out_of_order;
    return {best, acquire(layer, pending[best])};
  }
  void release_layer(std::uint32_t layer) override {
    check(!pending_, "release before the device work completed");
    check(live_.erase(layer) == 1, "release of a layer that is not live");
    prefetched_.erase(layer);
    acquired_.erase(layer);
    ++releases;
  }
  [[nodiscard]] const std::uint64_t* token(std::uint32_t layer, std::uint32_t expert) const {
    return &tokens_[layer][expert];
  }
  void reset() {
    live_.clear();
    prefetched_.clear();
    acquired_.clear();
    loaded_.clear();
  }
  [[nodiscard]] std::size_t live() const { return live_.size(); }
  std::uint64_t prefetches{}, acquires{}, releases{}, hits{}, out_of_order{}, speculations{}, speculated{};

 private:
  const Shape& shape_;
  std::uint32_t rank_;
  const bool& pending_;
  std::vector<std::vector<std::uint64_t>> tokens_;
  std::set<std::uint32_t> live_;
  std::map<std::uint32_t, std::set<std::uint32_t>> prefetched_, acquired_;
  struct SetState final {
    bool fenced{}, used{};
  };
  std::map<std::uint32_t, SetState> sets_;
  std::set<std::pair<std::uint32_t, std::uint32_t>> loaded_;  // (layer, Expert) read by acquire_set
  std::uint64_t salt_{};
};

class ToyCheckpoints final : public sv::CheckpointPort {
 public:
  ToyCheckpoints(const Shape& shape, State& state) : shape_(shape), state_(state) {}
  void open(std::uint64_t position, std::uint8_t kind) override {
    check(!open_.count(position), "checkpoint opened twice");
    Open item;
    item.kind = kind;
    item.snap.rings.resize(shape_.layers);
    item.snap.tails.resize(shape_.layers);
    item.captured.assign(shape_.layers, false);
    open_[position] = std::move(item);
  }
  void capture(std::uint64_t position, std::uint32_t layer) override {
    const auto found = open_.find(position);
    check(found != open_.end() && !found->second.captured[layer], "capture without an open checkpoint");
    const auto& live = state_.layers[layer];
    const auto W = static_cast<std::int64_t>(shape_.window), C = static_cast<std::int64_t>(position);
    for (std::int64_t s = 0; s < W; ++s) {
      std::int64_t expected = C - W + ((s - (C - W)) % W + W) % W;  // the q in [C - W, C) with q % W == s
      if (expected < 0) expected = -1;
      check(live.ring[static_cast<std::size_t>(s)].pos == expected,
            "capture at layer " + std::to_string(layer) + " position " + std::to_string(position) +
                " sees ring slot " + std::to_string(s) + " at position " +
                std::to_string(live.ring[static_cast<std::size_t>(s)].pos) + " (expected " +
                std::to_string(expected) + ")");
    }
    if (Shape::kv_source(layer) && shape_.ratio(layer) == 2)
      for (std::int64_t s = 0; s < 2; ++s) {
        std::int64_t expected = C - 2 + ((s - (C - 2)) % 2 + 2) % 2;
        if (expected < 0) expected = -1;
        check(live.tail[static_cast<std::size_t>(s)].pos == expected, "capture sees a wrong tail");
      }
    found->second.snap.rings[layer] = live.ring;
    found->second.snap.tails[layer] = live.tail;
    found->second.captured[layer] = true;
  }
  void close(std::uint64_t position) override {
    const auto found = open_.find(position);
    check(found != open_.end(), "close without an open checkpoint");
    check(std::all_of(found->second.captured.begin(), found->second.captured.end(), [](bool v) { return v; }),
          "checkpoint closed before every layer was captured");
    closed[position] = found->second.snap;
    open_.erase(found);
  }
  void discard() noexcept override {
    ++discards;
    open_.clear();
  }
  void reset() {
    open_.clear();
    closed.clear();
  }
  std::map<std::uint64_t, Snapshot> closed;
  int discards{};

 private:
  struct Open final {
    std::uint8_t kind{};
    Snapshot snap;
    std::vector<bool> captured;
  };
  const Shape& shape_;
  State& state_;
  std::map<std::uint64_t, Open> open_;
};

class ToyModel final : public sv::ModelPort {
 public:
  void begin_boundary_chunk(sv::RowInterval) override {
    throw std::runtime_error("boundary chunks unsupported");
  }
  void read_boundary_rows(sv::RowInterval, std::span<std::byte>, std::span<std::byte>) override {
    throw std::runtime_error("boundary export unsupported");
  }
  void write_boundary_rows(sv::RowInterval, std::span<const std::byte>, std::span<const std::byte>) override {
    throw std::runtime_error("boundary import unsupported");
  }
  ToyModel(const Shape& shape, std::uint32_t rank, std::uint64_t chunk_rows)
      : shape_(shape), rank_(rank), state(make_state(shape)), rows_(chunk_rows), store(shape, rank, pending_),
        checkpoints(shape, state), logits_(shape.vocab) {}

  // ---- ModelPort ----
  void engram_prefetch(std::uint64_t position, std::span<const std::int64_t> tokens) override {
    check(position == state.position, "Engram prefetch position");
    if (verifying_) verify_tokens_.assign(tokens.begin(), tokens.end());
    for (std::size_t i = 0; i < tokens.size(); ++i) state.token_cache[position + i] = tokens[i];
    for (std::size_t i = 0; i < tokens.size(); ++i)
      for (const std::uint32_t layer : {1U, 14U}) engram_rows_[{layer, position + i}] = engram_value(layer, position + i);
  }
  void begin_chunk(sv::RowInterval rows) override {
    check(rows.size() <= rows_.size() && rows.begin >= state.position, "super-chunk exceeds the workspace");
    chunk_ = rows;
    fenced_.clear();
    for (auto& row : rows_) row = Row{};
  }
  void embed(sv::RowInterval rows, std::span<const std::int64_t> tokens, sv::CollectivePort& collective) override {
    check(rows.begin == chunk_.begin && rows.end == chunk_.end && tokens.size() == rows.size(), "embed rows");
    std::vector<std::uint64_t> partial(rows.size());
    for (std::size_t i = 0; i < partial.size(); ++i) partial[i] = embed_partial(tokens[i]);
    collective.all_reduce_bf16(partial.data(), partial.size());
    for (std::size_t i = 0; i < partial.size(); ++i) {
      auto& row = rows_[i];
      row = Row{};
      row.h = partial[i];
      row.pre = 7;
      row.done = -1;
    }
  }
  void engram(std::uint32_t layer, sv::RowInterval rows, sv::CollectivePort&) override {
    check(Shape::engram(layer), "Engram at a non-Engram layer");
    for (auto p = rows.begin; p < rows.end; ++p) {
      const auto found = engram_rows_.find({layer, p});
      check(found != engram_rows_.end(), "Engram rows were not prefetched");
      auto& row = at(p);
      check(row.done == static_cast<std::int32_t>(layer) - 1, "Engram on a stale row");
      row.h = H(22, row.h, found->second);
    }
  }
  void attention(std::uint32_t layer, const sv::AttentionSpan& span, sv::CollectivePort& collective) override {
    check(span.begin >= chunk_.begin && span.end <= chunk_.end, "span outside the super-chunk");
    ++spans;
    attend(layer, span, [&](std::uint64_t p) -> Row& { return at(p); }, collective);
  }
  void route(std::uint32_t layer, std::span<const sv::RowInterval> rows, std::span<std::uint32_t> counts) override {
    check(counts.size() == shape_.owned(), "count array size");
    std::fill(counts.begin(), counts.end(), 0U);
    expert_rows_.assign(shape_.owned(), {});
    for (const auto& interval : rows)
      for (auto p = interval.begin; p < interval.end; ++p) {
        auto& row = at(p);
        route_row(layer, row);
        for (std::size_t k = 0; k < row.route.size(); ++k)
          if (store.owned(row.route[k])) {
            const auto local = row.route[k] - rank_ * shape_.owned();
            ++counts[local];
            expert_rows_[local].push_back({p, k});
          }
      }
    counts_.assign(counts.begin(), counts.end());
    ffn_layer_ = static_cast<std::int32_t>(layer);
    next_local_ = 0;
    called_.assign(shape_.owned(), false);
    weights_.assign(shape_.owned(), nullptr);
    pending_ = true;
  }
  void expert(std::uint32_t layer, std::uint32_t expert, const void* weights) override {
    check(ffn_layer_ == static_cast<std::int32_t>(layer), "Expert of another layer");
    check(store.owned(expert), "Expert not owned");
    const auto local = expert - rank_ * shape_.owned();
    check(counts_[local] > 0, "Expert without rows");
    check(!called_[local], "an Expert queued twice");
    check(weights == nullptr || weights == store.token(layer, expert), "Expert block differs from the store's");
    called_[local] = true;
    weights_[local] = static_cast<const std::uint64_t*>(weights);
    if (weights != nullptr) store.use_set(layer);
    pending_ = true;
  }
  // V6's contract: the GEMMs of what is queued, then y over the complete
  // ascending prefix of owned Experts (this toy's y hash is order-dependent,
  // like the FP32 sum, so any other order would show in the digests).
  void route_span(std::uint32_t layer, sv::RowInterval rows, std::span<std::uint32_t> counts,
                  std::span<std::int32_t> ids) override {
    const sv::RowInterval interval[1] = {rows};
    route(layer, std::span<const sv::RowInterval>(interval, 1), counts);
    check(rows.begin == chunk_.begin && rows.end == chunk_.end && ids.size() == chunk_.size() * 6, "route_span");
    for (std::size_t i = 0; i < chunk_.size(); ++i)
      for (std::size_t k = 0; k < 6; ++k) ids[i * 6 + k] = static_cast<std::int32_t>(rows_[i].route[k]);
  }
  void begin_verify(std::uint64_t position, std::size_t rows) override {
    check(position == state.position && rows >= 1 && rows <= sv::max_span_rows, "begin_verify");
    verify_state_ = state;
    verify_rows_ = rows;
    verifying_ = true;
  }
  // Toy journal: the state before the span, then the accepted rows as stepwise
  // decode steps (the real journal restores what rows >= accepted wrote).
  void rollback_verify(std::size_t accepted) override {
    check(verifying_ && accepted >= 1 && accepted <= verify_rows_ && verify_tokens_.size() == verify_rows_,
          "rollback_verify");
    check(rollback_collective != nullptr, "toy rollback needs the collective");
    state = verify_state_;
    for (std::size_t i = 0; i < accepted; ++i) static_cast<void>(decode(verify_tokens_[i], *rollback_collective));
    verifying_ = false;
  }
  void fence(std::uint32_t layer) override { fenced_.insert(layer); }
  void wait_fence(std::uint32_t layer) override {
    check(fenced_.erase(layer) == 1, "wait on a fence never recorded");
    store.fence_passed(layer);
  }
  // M10: the span's FFN through "Windows" (the decode's Expert node: every
  // block of the layer at hand, no set). Toy: window_layers picks the layers;
  // route_device is the Router, window applies every routed owned Expert from
  // the store's block (never acquired) and launches, finish_window combines
  // through window_collective, end_span counts.
  std::function<bool(std::uint32_t)> window_layers;
  sv::CollectivePort* window_collective{};
  std::uint64_t window_launches{}, span_ends{};
  [[nodiscard]] bool window_layer(std::uint32_t layer) const override {
    return window_layers && window_layers(layer);
  }
  void route_device(std::uint32_t layer, sv::RowInterval rows) override {
    check(window_layer(layer) && rows.begin == chunk_.begin && rows.end == chunk_.end, "route_device rows");
    const sv::RowInterval interval[1] = {rows};
    std::vector<std::uint32_t> counts(shape_.owned());
    route(layer, std::span<const sv::RowInterval>(interval, 1), counts);
  }
  void window(std::uint32_t layer, sv::RowInterval rows) override {
    check(ffn_layer_ == static_cast<std::int32_t>(layer) && rows.begin == chunk_.begin && rows.end == chunk_.end,
          "window of an unrouted layer");
    for (std::size_t local = 0; local < counts_.size(); ++local) {
      if (counts_[local] == 0) continue;
      const auto id = static_cast<std::uint32_t>(rank_ * shape_.owned() + local);
      expert(layer, id, store.token(layer, id));
    }
    launch(layer);
    ++window_launches;
  }
  void finish_window(std::uint32_t layer, sv::RowInterval rows) override {
    check(window_collective != nullptr, "toy window needs the collective");
    const sv::RowInterval interval[1] = {rows};
    combine(layer, std::span<const sv::RowInterval>(interval, 1), *window_collective);
  }
  void end_span() override { ++span_ends; }
  // M6: the toy main_hidden of a row at a target layer is a hash of the toy hc
  // stream (row.h) at that layer's input; the export checks the row holds
  // exactly the previous layer's output, as the real kernel's rows must.
  [[nodiscard]] static std::uint64_t main_hidden_value(std::uint32_t layer, std::uint64_t h) { return H(27, layer, h); }
  void export_main_hidden(std::uint32_t layer, sv::RowInterval rows, std::size_t export_row,
                          std::size_t third) override {
    check(third < 3 && layer == sv::main_hidden_layers[third] && rows.begin < rows.end &&
              export_row + rows.size() <= sv::main_hidden_rows,
          "main_hidden export arguments");
    for (auto p = rows.begin; p < rows.end; ++p) {
      const auto& row = at(p);
      check(row.done == static_cast<std::int32_t>(layer) - 1,
            "main_hidden export of a row not at layer " + std::to_string(layer) + "'s input");
      main_hidden_[(export_row + (p - rows.begin)) * 3 + third] = main_hidden_value(layer, row.h);
    }
    ++exports;
  }
  [[nodiscard]] sv::MainHiddenView main_hidden() const override {
    return {main_hidden_.data(), sv::main_hidden_rows, 0, 3 * sizeof(std::uint64_t)};
  }
  std::uint64_t exports{};
  std::array<std::uint64_t, 3> last_main{};  // decode(): the step's main_hidden (stepwise reference)

  sv::SpanHead span_head(sv::RowInterval rows, std::size_t valid_rows, sv::CollectivePort& collective) override {
    check(rows.begin == chunk_.begin && rows.end == chunk_.end && valid_rows >= 1 && valid_rows <= rows.size(),
          "span head rows");
    const auto part = shape_.vocab / shape_.world;
    span_logits_.assign(rows.size() * shape_.vocab, 0);
    for (std::size_t i = 0; i < rows.size(); ++i) {
      const auto final_hidden = H(25, rows_[i].h, rows_[i].pre);
      auto* out = span_logits_.data() + i * shape_.vocab;
      for (std::uint32_t v = rank_ * part; v < (rank_ + 1) * part; ++v) out[v] = H(24, final_hidden, v) & 0xFFFFFF;
      collective.all_gather(out, part * sizeof(std::uint64_t));
    }
    std::vector<std::uint64_t> words(shape_.world);
    words[rank_] = valid_rows;
    collective.all_gather(words.data(), sizeof(std::uint64_t));
    return {{span_logits_.data(), span_logits_.size()},
            static_cast<std::size_t>(*std::min_element(words.begin(), words.end())),
            shape_.vocab * sizeof(std::uint64_t)};
  }
  bool predict(std::uint32_t layer, std::span<const sv::RowInterval> rows, std::span<std::uint32_t> counts) override {
    check(ffn_layer_ == static_cast<std::int32_t>(layer), "predict outside the layer's FFN");
    check(counts.size() == shape_.owned(), "predict count array size");
    if (layer + 1 >= shape_.layers) return false;
    for (const auto& interval : rows)
      for (auto p = interval.begin; p < interval.end; ++p)
        for (std::uint32_t k = 0; k < 6; ++k) {
          const auto expert = static_cast<std::uint32_t>(H(96, layer + 1, at(p).h, k) % shape_.experts);
          if (store.owned(expert)) ++counts[expert - rank_ * shape_.owned()];
        }
    ++predictions;
    return true;
  }
  void launch(std::uint32_t layer) override {
    check(ffn_layer_ == static_cast<std::int32_t>(layer), "launch of another layer");
    ++launches;
    apply_prefix(layer);
  }
  void apply_prefix(std::uint32_t layer) {
    while (next_local_ < counts_.size() && (counts_[next_local_] == 0 || called_[next_local_])) {
      if (counts_[next_local_] != 0 && weights_[next_local_] != nullptr) {  // nullptr: skipped (+0)
        const auto expert = static_cast<std::uint32_t>(rank_ * shape_.owned() + next_local_);
        for (const auto& [p, k] : expert_rows_[next_local_]) {
          auto& row = at(p);
          row.y = expert_step(layer, expert, row, k, *weights_[next_local_]);
        }
      }
      ++next_local_;
    }
    pending_ = true;
  }
  void combine(std::uint32_t layer, std::span<const sv::RowInterval> rows, sv::CollectivePort& collective) override {
    check(ffn_layer_ == static_cast<std::int32_t>(layer), "combine of another layer");
    for (std::size_t i = 0; i < counts_.size(); ++i) check(counts_[i] == 0 || called_[i], "a routed Expert was skipped");
    apply_prefix(layer);
    check(next_local_ == counts_.size(), "y incomplete at combine");
    if (std::all_of(counts_.begin(), counts_.end(), [](std::uint32_t count) { return count == 0; }))
      ++idle_owner_layers;
    std::vector<std::uint64_t> y;
    for (const auto& interval : rows)
      for (auto p = interval.begin; p < interval.end; ++p) y.push_back(at(p).y);
    collective.all_reduce_fp32(y.data(), y.size());
    std::size_t i = 0;
    for (const auto& interval : rows)
      for (auto p = interval.begin; p < interval.end; ++p) finish_row(layer, at(p), y[i++]);
    ffn_layer_ = -1;
    pending_ = true;
  }
  std::size_t synchronizations{};
  std::function<void()> sync_observer;
  void synchronize() override { ++synchronizations; if (sync_observer) sync_observer(); pending_ = false; }
  [[nodiscard]] std::uint64_t position() const override { return state.position; }
  void set_position(std::uint64_t position) override {
    check(position >= state.position && position <= shape_.max_positions, "set_position differs");
    state.position = position;
  }
  sv::LogitsView decode(std::int64_t token, sv::CollectivePort& collective) override {
    const auto p = state.position;
    check(p < shape_.max_positions, "decode past the capacity");
    state.token_cache[p] = token;
    Row row;
    std::uint64_t e = embed_partial(token);
    collective.all_reduce_bf16(&e, 1);
    row.h = e;
    row.pre = 7;
    row.done = -1;
    for (std::uint32_t layer = 0; layer < shape_.layers; ++layer) {
      if (Shape::engram(layer)) row.h = H(22, row.h, engram_value(layer, p));
      // The official loop records the target layers' attention input here.
      for (std::size_t third = 0; third < 3; ++third)
        if (layer == sv::main_hidden_layers[third]) last_main[third] = main_hidden_value(layer, row.h);
      attend(layer, {p, p, p, p + 1}, [&](std::uint64_t) -> Row& { return row; }, collective);
      route_row(layer, row);
      std::vector<std::uint32_t> mine;
      for (const auto expert : row.route)
        if (store.owned(expert)) mine.push_back(expert);
      std::sort(mine.begin(), mine.end());
      for (const auto expert : mine)
        for (std::size_t k = 0; k < row.route.size(); ++k)
          if (row.route[k] == expert) row.y = expert_step(layer, expert, row, k, *store.token(layer, expert));
      std::uint64_t y = row.y;
      collective.all_reduce_fp32(&y, 1);
      finish_row(layer, row, y);
    }
    const auto final_hidden = H(25, row.h, row.pre);
    const auto part = shape_.vocab / shape_.world;
    std::fill(logits_.begin(), logits_.end(), 0);
    for (std::uint32_t v = rank_ * part; v < (rank_ + 1) * part; ++v) logits_[v] = H(24, final_hidden, v) & 0xFFFFFF;
    collective.all_gather(logits_.data(), part * sizeof(std::uint64_t));
    state.position = p + 1;
    return {logits_.data(), logits_.size()};
  }

  const Shape& shape_;
  std::uint32_t rank_;
  State state;

 private:
  bool pending_{};

 public:
  std::vector<Row> rows_;
  ToyStore store;
  ToyCheckpoints checkpoints;
  std::uint64_t spans{};
  std::uint64_t idle_owner_layers{};  // FFN layers that routed no row to this owner

 private:
  Row& at(std::uint64_t p) {
    check(p >= chunk_.begin && p < chunk_.end, "row outside the super-chunk");
    return rows_[p - chunk_.begin];
  }
  [[nodiscard]] std::uint64_t embed_partial(std::int64_t token) const {
    return static_cast<std::uint32_t>(token % shape_.world) == rank_ ? H(23, token) : 0;
  }
  [[nodiscard]] std::uint64_t engram_value(std::uint32_t layer, std::uint64_t p) const {
    std::uint64_t hash = H(21, layer);
    for (std::uint64_t back = 0; back < 4; ++back) {
      if (back > p) {
        hash = H(hash, 2);  // pad before the sequence start
        continue;
      }
      const auto token = state.token_cache[p - back];
      check(token >= 0, "Engram look-back token missing from the token cache");
      hash = H(hash, token);
    }
    return hash;
  }

  // The attention side of one layer over a span (the decode step is the
  // one-row span {p, p, p, p + 1}), exactly as an M-row kernel would do it:
  // window KV of the span's rows in a span buffer, the ring updated at the end.
  template <typename RowOf>
  void attend(std::uint32_t layer, const sv::AttentionSpan& span, RowOf&& row_of, sv::CollectivePort& collective) {
    check(span.begin <= span.window && span.window <= span.full && span.full <= span.end && span.begin < span.end,
          "span order");
    check(span.window == span.begin || (layer == shape_.first_decoder), "projection rows outside layer 20");
    const auto W = shape_.window;
    const int ratio = shape_.ratio(layer);
    auto& own = state.layers[layer];
    const auto count = span.end - span.begin;
    std::vector<std::uint64_t> x(count), kv(count, 0);
    // 1. inputs, window KV, compressor (every row class of a KV source).
    for (std::uint64_t i = 0; i < count; ++i) {
      const auto p = span.begin + i;
      auto& row = row_of(p);
      check(row.done == static_cast<std::int32_t>(layer) - 1,
            "layer " + std::to_string(layer) + " row " + std::to_string(p) + " input is not layer " +
                std::to_string(layer - 1) + "'s output (holds " + std::to_string(row.done) + ")");
      x[i] = H(1, row.h, row.pre);
      if (p >= span.window) kv[i] = H(2, layer, x[i], p);
      if (Shape::kv_source(layer)) compress(layer, p, x[i]);
    }
    // 2. Indexer of the full rows: per-rank partial scores, one BF16 all-reduce.
    const bool indexed = ratio > 0 && Shape::index_source(layer);
    std::vector<std::uint64_t> scores;
    std::vector<std::size_t> offsets;
    const auto source = ratio > 0 ? Shape::kv_source_of(layer) : 0;
    if (indexed) {
      const auto& keys = state.layers[source];
      for (auto p = span.full; p < span.end; ++p) {
        offsets.push_back(scores.size());
        const auto length = (p + 1) / static_cast<std::uint64_t>(ratio);
        const auto q = H(6, layer, x[p - span.begin]);
        for (std::uint64_t j = 0; j < length; ++j) {
          check(keys.written[j], "index key " + std::to_string(j) + " of layer " + std::to_string(source) + " missing");
          scores.push_back(H(7, q, keys.index_k[j], rank_) & 0xFFFF);
        }
      }
      offsets.push_back(scores.size());
      collective.all_reduce_bf16(scores.data(), scores.size());
    }
    // 3. Selection and attention of the full rows: per-rank partial output, one
    //    FP32 all-reduce.
    std::vector<std::uint64_t> output;
    for (auto p = span.full; p < span.end; ++p) {
      auto& row = row_of(p);
      const auto i = p - span.begin;
      std::vector<std::uint32_t> topk;
      if (indexed) {
        const auto r = p - span.full;
        const std::span<const std::uint64_t> score(scores.data() + offsets[r], offsets[r + 1] - offsets[r]);
        topk = select(layer, p, score, row);
        row.topk = topk;
        row.topk_layer = static_cast<std::int32_t>(layer);
      } else if (ratio > 0) {
        check(row.topk_layer == static_cast<std::int32_t>(Shape::index_source_of(layer)),
              "layer " + std::to_string(layer) + " reuses a top-k from layer " + std::to_string(row.topk_layer));
        topk = row.topk;
      }
      std::uint64_t window_sum = 0;
      for (std::int64_t w = std::max<std::int64_t>(0, static_cast<std::int64_t>(p) - W + 1);
           w <= static_cast<std::int64_t>(p); ++w) {
        const auto position = static_cast<std::uint64_t>(w);
        std::uint64_t value{};
        if (position >= span.window) {
          value = kv[position - span.begin];
        } else {
          check(position < span.begin, "a window reads a projection-only row");
          const auto& slot = own.ring[position % W];
          check(slot.pos == w, "layer " + std::to_string(layer) + " query " + std::to_string(p) + " window slot of " +
                                   std::to_string(w) + " holds " + std::to_string(slot.pos));
          value = slot.val;
        }
        window_sum += H(8, position, value);
      }
      std::uint64_t compressed_sum = 0;
      for (const auto j : topk) {
        const auto& kvs = state.layers[source];
        check(kvs.written[j], "compressed row missing");
        compressed_sum += H(9, j, kvs.compressed[j]);
      }
      output.push_back(H(10, layer, x[i], window_sum, compressed_sum, rank_));
    }
    if (span.full < span.end) collective.all_reduce_fp32(output.data(), output.size());
    for (auto p = span.full; p < span.end; ++p) {
      auto& row = row_of(p);
      const auto o = output[p - span.full];
      const auto mixes = H(11, layer, row.h);
      const auto residual = H(12, o, row.h, mixes);
      const auto ffn_mixes = H(13, layer, residual);
      row.x2 = H(14, residual, mixes);
      row.post = ffn_mixes;
      row.h = residual;
      row.pre = H(15, ffn_mixes);
      row.attn = static_cast<std::int32_t>(layer);
    }
    // 4. The ring takes the span's window KV in row order.
    for (auto p = span.window; p < span.end; ++p) own.ring[p % W] = {static_cast<std::int64_t>(p), kv[p - span.begin]};
  }

  void compress(std::uint32_t layer, std::uint64_t p, std::uint64_t x) {
    auto& own = state.layers[layer];
    if (shape_.ratio(layer) == 1) {
      const auto latent = H(3, layer, x, p);
      own.compressed[p] = latent;
      own.index_k[p] = H(4, latent);
      own.written[p] = 1;
      return;
    }
    own.tail[p % 2] = {static_cast<std::int64_t>(p), H(3, layer, x, p)};
    if (p % 2 == 1) {
      check(own.tail[0].pos == static_cast<std::int64_t>(p) - 1, "compressor group incomplete");
      const auto latent = H(5, own.tail[0].val, own.tail[1].val);
      own.compressed[p / 2] = latent;
      own.index_k[p / 2] = H(4, latent);
      own.written[p / 2] = 1;
    }
  }

  // Top-k of one query (ties: lower position), sorted by position. Layer 20
  // also selects candidate blocks (the newest block pinned); layers 24..36
  // score only inside the candidate blocks of the same row.
  std::vector<std::uint32_t> select(std::uint32_t layer, std::uint64_t p, std::span<const std::uint64_t> score, Row& row) {
    const auto length = score.size();
    std::vector<bool> allowed(length, true);
    if (layer == shape_.first_decoder && length > 0) {
      const auto blocks = (length + shape_.block - 1) / shape_.block;
      std::vector<std::pair<std::uint64_t, std::uint32_t>> order;  // (-(max), block)
      for (std::uint32_t b = 0; b < blocks; ++b) {
        std::uint64_t best = 0;
        for (std::uint64_t j = b * shape_.block; j < std::min<std::uint64_t>(length, (b + 1) * shape_.block); ++j)
          best = std::max(best, score[j] + 1);
        if (b + 1 == blocks) best = UINT64_MAX;  // the newest (partial) block is pinned
        order.push_back({UINT64_MAX - best, b});
      }
      std::sort(order.begin(), order.end());
      row.candidates.clear();
      for (std::size_t k = 0; k < std::min<std::size_t>(order.size(), shape_.candidate_blocks); ++k)
        row.candidates.push_back(order[k].second);
      std::sort(row.candidates.begin(), row.candidates.end());
      row.candidate_layer = static_cast<std::int32_t>(layer);
    } else if (layer > shape_.first_decoder) {
      check(row.candidate_layer == static_cast<std::int32_t>(shape_.first_decoder), "candidates missing for query " +
                                                                                       std::to_string(p));
      for (std::uint64_t j = 0; j < length; ++j)
        allowed[j] = std::binary_search(row.candidates.begin(), row.candidates.end(),
                                        static_cast<std::uint32_t>(j / shape_.block));
    }
    std::vector<std::pair<std::uint64_t, std::uint32_t>> order;
    for (std::uint64_t j = 0; j < length; ++j)
      if (allowed[j]) order.push_back({UINT64_MAX - score[j], static_cast<std::uint32_t>(j)});
    std::sort(order.begin(), order.end());
    std::vector<std::uint32_t> topk;
    for (std::size_t k = 0; k < std::min<std::size_t>(order.size(), shape_.index_topk); ++k)
      topk.push_back(order[k].second);
    std::sort(topk.begin(), topk.end());
    return topk;
  }

  void route_row(std::uint32_t layer, Row& row) {
    check(row.attn == static_cast<std::int32_t>(layer), "FFN before the row's attention side");
    for (std::uint32_t k = 0; k < shape_.routes; ++k) {
      std::uint32_t expert{};
      for (std::uint64_t attempt = 0;; ++attempt) {
        expert = static_cast<std::uint32_t>(H(16, layer, row.x2, k, attempt) % shape_.experts);
        if (std::find(row.route.begin(), row.route.begin() + k, expert) == row.route.begin() + k) break;
      }
      row.route[k] = expert;
      row.weight[k] = H(17, layer, row.x2, expert) & 0xFF;
    }
    row.y = 0;
    row.routed = static_cast<std::int32_t>(layer);
  }
  [[nodiscard]] static std::uint64_t expert_step(std::uint32_t layer, std::uint32_t expert, const Row& row,
                                                 std::size_t k, std::uint64_t block) {
    return row.y * 0x100000001B3ULL + H(18, layer, expert, row.x2, row.weight[k], block);
  }
  void finish_row(std::uint32_t layer, Row& row, std::uint64_t y) {
    check(row.routed == static_cast<std::int32_t>(layer), "combine of an unrouted row");
    const auto shared = H(19, layer, row.x2);
    row.h = H(20, row.h, y + shared, row.post);
    row.done = static_cast<std::int32_t>(layer);
  }

  sv::RowInterval chunk_{};
  std::map<std::pair<std::uint32_t, std::uint64_t>, std::uint64_t> engram_rows_;
  std::vector<std::vector<std::pair<std::uint64_t, std::size_t>>> expert_rows_;  // per owned Expert: (row, slot)
  std::vector<std::uint32_t> counts_;
  std::vector<bool> called_;
  std::int32_t ffn_layer_{-1};
  std::size_t next_local_{};
  std::vector<const std::uint64_t*> weights_;
  std::vector<std::uint64_t> logits_, span_logits_;
  std::vector<std::uint64_t> main_hidden_ = std::vector<std::uint64_t>(sv::main_hidden_rows * 3);
  std::set<std::uint32_t> fenced_;
  State verify_state_;
  std::vector<std::int64_t> verify_tokens_;
  std::size_t verify_rows_{};
  bool verifying_{};

 public:
  sv::CollectivePort* rollback_collective{};

 public:
  std::uint64_t launches{}, predictions{};
};

std::int64_t greedy(const sv::LogitsView& view, std::uint64_t* digest) {
  const auto* logits = static_cast<const std::uint64_t*>(view.data);
  std::uint64_t hash = 5;
  std::size_t best = 0;
  for (std::size_t v = 0; v < view.count; ++v) {
    hash = H(hash, logits[v]);
    if (logits[v] > logits[best]) best = v;
  }
  if (digest) *digest = hash;
  return static_cast<std::int64_t>(best);
}

// ---- the ranks (threads) ------------------------------------------------------

template <typename Body>
void run_ranks(World& world, Body&& body) {
  world.reset();
  std::vector<std::exception_ptr> errors(world.ranks());
  std::vector<std::thread> threads(world.ranks());
  for (std::uint32_t rank = 0; rank < world.ranks(); ++rank)
    threads[rank] = std::thread([&, rank] {
      try {
        body(rank);
      } catch (...) {
        errors[rank] = std::current_exception();
        world.abort();
      }
    });
  for (auto& thread : threads) thread.join();
  for (auto& error : errors)
    if (error) std::rethrow_exception(error);
}

struct Outcome final {
  std::vector<std::uint64_t> logits;
  std::map<std::uint64_t, Snapshot> checkpoints;
  std::uint64_t state{};    // after the prompt (and its decode step)
  std::vector<std::int64_t> tokens;
  std::vector<std::uint64_t> steps;
  std::uint64_t final_state{};
  std::vector<std::uint64_t> main_hidden;  // M6: the last min(rows, 128) prompt rows x 3 target layers
  bool operator==(const Outcome&) const = default;
};

// M6: the stepwise reference's main_hidden of the run's exported tail: its
// last min(rows, 128, W) rows (the CED cone computes exactly the last W rows
// at the last layer).
std::uint64_t main_hidden_keep(std::uint64_t rows, std::uint32_t window) {
  return std::min<std::uint64_t>(rows, std::min<std::uint64_t>(sv::main_hidden_rows, window));
}
std::vector<std::uint64_t> tail_main_hidden(const std::map<std::uint64_t, std::array<std::uint64_t, 3>>& stepwise,
                                            std::uint64_t end, std::uint64_t rows, std::uint32_t window) {
  const auto keep = main_hidden_keep(rows, window);
  std::vector<std::uint64_t> result;
  for (auto p = end - keep; p < end; ++p)
    for (const auto value : stepwise.at(p)) result.push_back(value);
  return result;
}
std::vector<std::uint64_t> exported_main_hidden(const sv::MainHiddenView& view) {
  check(view.data != nullptr && view.row_stride_bytes == 3 * sizeof(std::uint64_t), "toy main_hidden view");
  const auto* rows = static_cast<const std::uint64_t*>(view.data);
  return {rows, rows + view.rows * 3};
}

struct Case final {
  std::uint32_t window{8};
  std::uint64_t prefix{}, tokens{};
  std::vector<sv::CheckpointTarget> checkpoints;
  bool decode_last{true};
  std::uint64_t super_chunk{64}, sub_chunk{16}, prefetch_min{16};
  std::size_t generate{16};
  std::int64_t seed{1};
  bool trace{false};    // M2 phase timing on (results must stay identical)
  bool overlap{false};  // lever 1: Experts in arrival order (results must stay identical)
  bool lookahead{false};  // step 2: speculative next-layer reads (results must stay identical)
};

std::string describe(const Case& item, bool ced) {
  std::ostringstream out;
  out << "W=" << item.window << " P=" << item.prefix << " N=" << item.tokens << " S=" << item.super_chunk
      << " M=" << item.sub_chunk << " ced=" << ced << (item.decode_last ? "" : " state-only") << " checkpoints=";
  for (const auto& c : item.checkpoints) out << c.position << ",";
  return out.str();
}

// Per rank: the prefix stepwise, then the reference (stepwise) and the driver
// with CED off and on, each from the same state at P.
struct RankRun final {
  std::array<Outcome, 3> outcomes;  // scalar, layer, ced
  std::array<sv::PrefillResult, 2> results;
  std::array<sv::PlanStats, 2> stats;
  std::uint64_t collectives{}, idle_owner_layers{};
};
std::uint64_t idle_owner_total = 0;
std::uint64_t ready_first_total = 0, out_of_order_total = 0, launches_total = 0, speculations_total = 0;

sv::PrefillConfig config_for(const Case& item, const Shape& shape) {
  sv::PrefillConfig config;
  config.window = item.window;
  config.super_chunk_rows = item.super_chunk;
  config.sub_chunk_rows = item.sub_chunk;
  config.prefetch_min_rows = item.prefetch_min;
  config.max_positions = shape.max_positions;
  config.world = shape.world;
  return config;
}

RankRun run_case(const Case& item, std::uint32_t rank, World& world, const Shape& shape,
                 const std::function<void(sv::PrefillPlan&)>& mutate = {}) {
  ToyModel model(shape, rank, item.super_chunk);
  ToyCollective collective(world, rank);
  const auto config = config_for(item, shape);
  sv::PrefillDriver driver(config, model, model.store, collective, model.checkpoints, shape.max_positions, 64);
  driver.set_validate(!mutate);
  sv::PrefillTrace trace(config.layers);
  if (item.trace) driver.set_trace(&trace);
  driver.set_overlap(item.overlap);
  driver.set_lookahead(item.lookahead);
  const auto all = sv::synthetic_tokens(item.seed, item.prefix + item.tokens, 1000);
  const auto prompt = std::span<const std::int64_t>(all).subspan(item.prefix);
  for (std::uint64_t p = 0; p < item.prefix; ++p) model.decode(all[p], collective);
  const auto start = model.state;
  RankRun run;
  for (int mode = 0; mode < 3; ++mode) {
    model.state = start;
    model.checkpoints.reset();
    model.store.reset();
    Outcome outcome;
    if (mode == 0) {
      std::size_t next_checkpoint = 0;
      sv::LogitsView logits{};
      std::map<std::uint64_t, std::array<std::uint64_t, 3>> stepwise_main;
      for (std::size_t i = 0; i < prompt.size(); ++i) {
        const auto p = item.prefix + i;
        if (next_checkpoint < item.checkpoints.size() && item.checkpoints[next_checkpoint].position == p)
          outcome.checkpoints[p] = snapshot(model.state), ++next_checkpoint;
        logits = model.decode(prompt[i], collective);
        stepwise_main[p] = model.last_main;
      }
      const auto end = item.prefix + item.tokens;
      // The run exports the rows it computes (not the decode_last token).
      const auto rows = item.tokens - (item.decode_last ? 1 : 0);
      if (rows != 0) outcome.main_hidden = tail_main_hidden(stepwise_main, item.prefix + rows, rows, item.window);
      if (next_checkpoint < item.checkpoints.size() && item.checkpoints[next_checkpoint].position == end)
        outcome.checkpoints[end] = snapshot(model.state);
      if (item.decode_last)
        outcome.logits.assign(static_cast<const std::uint64_t*>(logits.data),
                              static_cast<const std::uint64_t*>(logits.data) + logits.count);
    } else {
      driver.set_ced(mode == 2);
      // The route observer (serve route log) on the CED-off run only: results must
      // not change, and it sees exactly the layers and Experts the driver runs.
      std::uint64_t observed_layers = 0, observed_on_demand = 0, observed_experts = 0;
      if (mode == 1)
        driver.set_route_observer([&](std::uint32_t layer, std::uint32_t first_owned,
                                      std::span<const std::uint32_t> counts, bool on_demand) {
          check(layer < 40 && first_owned == rank * shape.owned() && counts.size() == shape.owned(),
                "route observer arguments");
          ++observed_layers;
          observed_on_demand += on_demand ? 1 : 0;
          for (const auto count : counts) observed_experts += count != 0 ? 1 : 0;
        });
      else
        driver.set_route_observer({});
      const sv::PrefillRequest request{item.prefix, item.tokens, item.decode_last, item.checkpoints};
      sv::PrefillResult result;
      if (mutate) {
        auto plan = sv::plan_prefill(driver.config(), request);
        mutate(plan);
        result = driver.execute(plan, prompt);
      } else {
        result = driver.run(request, prompt);
      }
      check(model.store.live() == 0, "Expert layers left live after the prefill");
      if (item.trace) {
        // Every layer books attention and its FFN; the report has the request
        // line and one line per layer.
        bool booked = true;
        for (std::uint32_t layer = 0; layer < config.layers; ++layer)
          booked = booked && trace.ms[layer][static_cast<std::size_t>(sv::TracePhase::route)] >= 0.0;
        std::ostringstream text;
        trace.print(text, rank, item.tokens, result.milliseconds);
        const auto report = text.str();
        check(booked && report.rfind("v41_prefill_trace rank=" + std::to_string(rank), 0) == 0 &&
                  report.find("attention_ms=") != std::string::npos &&
                  report.find("v41_prefill_trace_layer rank=") != std::string::npos,
              "trace report");
      }
      if (mode == 1) {
        const auto& steps = driver.last_plan().steps;
        const auto ffn_steps = static_cast<std::uint64_t>(std::count_if(
            steps.begin(), steps.end(), [](const sv::Step& step) { return step.kind == sv::StepKind::ffn; }));
        check(observed_layers == ffn_steps &&
                  observed_on_demand == result.on_demand_layers && observed_experts == result.expert_calls,
              "route observer saw other layers or Experts than the driver ran");
      }
      run.results[mode - 1] = result;
      run.stats[mode - 1] = driver.last_plan().stats;
      {
        // M6: the export covers exactly the last min(rows, 128, W) run rows
        // (CED on or off); the values are compared with the stepwise record below.
        const auto rows = item.tokens - (item.decode_last ? 1 : 0);
        const auto keep = main_hidden_keep(rows, item.window);
        check(result.main_hidden.rows == keep && result.main_hidden.first_position == item.prefix + rows - keep,
              "main_hidden export rows differ from the run's tail");
        if (keep != 0) outcome.main_hidden = exported_main_hidden(result.main_hidden);
      }
      if (item.decode_last)
        outcome.logits.assign(static_cast<const std::uint64_t*>(result.logits.data),
                              static_cast<const std::uint64_t*>(result.logits.data) + result.logits.count);
      outcome.checkpoints = model.checkpoints.closed;
    }
    outcome.state = digest(model.state);
    std::int64_t next = outcome.logits.empty() ? 1 : greedy({outcome.logits.data(), outcome.logits.size()}, nullptr);
    for (std::size_t step = 0; step < item.generate; ++step) {
      outcome.tokens.push_back(next);
      std::uint64_t hash{};
      next = greedy(model.decode(next, collective), &hash);
      outcome.steps.push_back(hash);
    }
    outcome.final_state = digest(model.state);
    run.outcomes[mode] = std::move(outcome);
  }
  run.collectives = world.operations();
  run.idle_owner_layers = model.idle_owner_layers;
  ready_first_total += model.store.hits;
  out_of_order_total += model.store.out_of_order;
  launches_total += model.launches;
  speculations_total += model.store.speculations;
  return run;
}

Shape shape_for(const World& world) {
  Shape shape;
  shape.world = world.ranks();
  return shape;
}

void test_case(const Case& item, World& world) {
  auto shape = shape_for(world);
  shape.window = item.window;
  std::vector<RankRun> runs(world.ranks());
  try {
    run_ranks(world, [&](std::uint32_t rank) { runs[rank] = run_case(item, rank, world, shape); });
  } catch (const std::exception& error) {
    expect(false, describe(item, false) + ": " + error.what());
    return;
  }
  expect(!world.mismatch(), "collective sequences differ: " + describe(item, false));
  for (std::uint32_t rank = 0; rank < world.ranks(); ++rank)
    for (int mode = 1; mode < 3; ++mode) {
      const auto& got = runs[rank].outcomes[mode];
      const auto& want = runs[rank].outcomes[0];
      const auto name = describe(item, mode == 2) + " rank " + std::to_string(rank);
      expect(got.checkpoints == want.checkpoints, name + ": checkpoint snapshots differ from stepwise");
      expect(got.checkpoints.size() == item.checkpoints.size(), name + ": checkpoint count");
      expect(got.state == want.state, name + ": state differs from stepwise");
      expect(got.logits == want.logits, name + ": last-row logits differ from stepwise");
      expect(got.tokens == want.tokens && got.steps == want.steps, name + ": next tokens differ");
      expect(got.final_state == want.final_state, name + ": final state differs");
    }
  for (std::uint32_t rank = 1; rank < world.ranks(); ++rank)
    for (int mode = 0; mode < 3; ++mode)
      expect(runs[0].outcomes[mode] == runs[rank].outcomes[mode], describe(item, mode == 2) + ": ranks disagree");
  for (const auto& run : runs) idle_owner_total += run.idle_owner_layers;
  // What the runs exercised (rank 0): rows CED skipped, the Expert policies,
  // Experts called per owner.
  const auto& off = runs[0].stats[0];
  const auto& on = runs[0].stats[1];
  const auto rows = item.tokens - (item.decode_last ? 1 : 0);
  expect(off.full_row_layers == 40 * rows, describe(item, false) + ": CED off computes every row-layer");
  const auto cone_rows = static_cast<std::uint64_t>(item.window) + (item.window - 1ULL) * 18;
  if (rows > cone_rows + 16)
    expect(on.full_row_layers < off.full_row_layers, describe(item, true) + ": CED skipped nothing");
  std::printf("  %-78s full row-layers %6llu -> %6llu (CED), prefetched/on-demand layers %llu/%llu -> %llu/%llu, "
              "Expert calls r0 %llu r1 %llu\n",
              describe(item, false).c_str(), static_cast<unsigned long long>(off.full_row_layers),
              static_cast<unsigned long long>(on.full_row_layers),
              static_cast<unsigned long long>(off.prefetched_layers),
              static_cast<unsigned long long>(off.on_demand_layers),
              static_cast<unsigned long long>(on.prefetched_layers),
              static_cast<unsigned long long>(on.on_demand_layers),
              static_cast<unsigned long long>(runs[0].results[0].expert_calls),
              static_cast<unsigned long long>(runs[1].results[0].expert_calls));
}

void test_equivalence(World& world, const std::string& group) {
  std::vector<Case> cases;
  const auto add = [&](Case item) { cases.push_back(std::move(item)); };
  // Short prompts, one and two tokens, state-only runs.
  add({8, 0, 1, {}});
  add({8, 0, 2, {{1, 1}}});
  add({8, 0, 3, {{1, 2}, {2, 1}}});
  add({8, 0, 9, {{4, 0}, {8, 1}}, true, 4, 3, 2});
  add({8, 0, 50, {{17, 2}, {49, 1}}, false, 16, 5, 8});
  // Longer prompts: CED cones (134 rows at layer 20 with W = 8) split, overlap
  // and union; checkpoints odd/even, adjacent, on super-chunk boundaries.
  add({8, 0, 257, {{64, 0}, {65, 2}, {200, 2}, {256, 1}}, true, 64, 16, 16});
  add({8, 0, 700, {{101, 2}, {128, 0}, {256, 0}, {300, 2}, {699, 1}}, true, 128, 32, 64});
  add({8, 0, 700, {}, true, 700, 700, 256});
  add({8, 0, 600, {{150, 2}, {151, 2}, {420, 0}}, false, 1024, 64, 16});
  // Continuations after a prefix (the ring and tails carried from decode).
  add({8, 5, 40, {{6, 2}, {44, 1}}, true, 16, 7, 4});
  add({8, 37, 300, {{64, 0}, {200, 2}, {336, 1}}, true, 100, 33, 16});
  add({8, 200, 600, {{256, 0}, {517, 2}, {799, 1}}, true, 256, 64, 32});
  // Real window width, realistic chunking.
  add({128, 0, 3000, {{1001, 2}, {2048, 0}, {2999, 1}}, true, 1024, 256, 256});
  add({128, 300, 900, {{512, 2}, {1199, 1}}, true, 512, 128, 64});
  // M2 phase timing on: the traced runs must produce the same bits.
  {
    Case traced{8, 37, 300, {{64, 0}, {200, 2}, {336, 1}}, true, 100, 33, 16};
    traced.trace = true;
    add(traced);
    Case state_only{8, 0, 50, {{17, 2}, {49, 1}}, false, 16, 5, 8};
    state_only.trace = true;
    add(state_only);
  }
  for (auto& item : cases) item.seed = static_cast<std::int64_t>(item.tokens * 31 + item.prefix);
  // One or two FFN rows per layer, on demand: some layers route no row to one
  // owner, which then has nothing to read and nothing to release.
  for (std::int64_t seed = 101; seed < 109; ++seed) {
    Case item{8, 3, 2 + static_cast<std::uint64_t>(seed % 2), {}};
    item.seed = seed;
    cases.push_back(item);
  }
  // Every case again with lever 1 on: the same bits as the scalar reference.
  const auto plain = cases.size();
  for (std::size_t index = 0; index < plain; ++index) {
    auto item = cases[index];
    item.overlap = true;
    item.lookahead = index % 2 == 0;  // half of them with the lookahead too
    cases.push_back(std::move(item));
  }
  std::size_t tested = 0;
  for (std::size_t index = 0; index < cases.size(); ++index) {
    const auto& item = cases[index];
    if (group == "equivalence-plain" && item.overlap) continue;
    if (group == "equivalence-overlap" && !item.overlap) continue;
    if (group == "world4" && index % 3 != 0) continue;  // a third of both halves at world 4
    test_case(item, world);
    ++tested;
  }
  expect(idle_owner_total > 0, "no FFN layer left an owner without rows (the idle-owner path went untested)");
  if (group != "equivalence-plain") {
    expect(ready_first_total > 0 && out_of_order_total > 0 && launches_total > 0,
           "arrival order untested: no ready-first block, no out-of-order completion or no launch()");
    expect(speculations_total > 0, "prefill lookahead untested: no speculation issued");
  }
  std::printf("equivalence: %zu cases x (stepwise, layer-major, CED) x %u ranks; %llu owner-layers without rows\n",
              tested, world.ranks(), static_cast<unsigned long long>(idle_owner_total));
}

// P1a (MIRAGE_V41_PREFILL_SUBCHUNKS = N): the same requests with their
// attention spans cut at M, M / 2, M / 4. Each cut must equal the stepwise
// reference byte for byte (test_case: state, checkpoints, logits, next tokens,
// for the layer-major and the CED driver, every rank, the ranks' collective
// sequences identical), so the cuts equal each other: the span cut changes
// only how many attention calls (and gathers) carry a layer's rows.
void test_subchunks(World& world) {
  const std::vector<Case> bases{
      {8, 0, 257, {{64, 0}, {65, 2}, {200, 2}, {256, 1}}, true, 64, 16, 16},
      {8, 37, 300, {{64, 0}, {200, 2}, {336, 1}}, true, 100, 32, 16},
      {8, 0, 50, {{17, 2}, {49, 1}}, false, 16, 8, 8},
      {128, 300, 900, {{512, 2}, {1199, 1}}, true, 512, 128, 64}};
  std::size_t tested = 0;
  for (const auto& base : bases)
    for (const std::uint64_t n : {1ULL, 2ULL, 4ULL}) {
      auto item = base;
      item.sub_chunk = std::max<std::uint64_t>(1, base.sub_chunk / n);
      item.seed = static_cast<std::int64_t>(base.tokens * 31 + base.prefix);
      item.overlap = n == 4;  // lever 1 on one cut too
      test_case(item, world);
      ++tested;
    }
  std::printf("subchunks: %zu cases (spans cut at M, M/2, M/4) x %u ranks\n", tested, world.ranks());
}

// A mutated plan (a shrunk window prefix, a capture moved after a later span,
// a missing capture) must not pass silently: the toy's strict checks throw.
void test_mutations(World& world) {
  const auto shape = shape_for(world);
  const Case item{8, 0, 700, {{300, 2}, {699, 1}}, true, 1024, 64, 16};
  const auto fails = [&](std::function<void(sv::PrefillPlan&)> mutate, const char* what) {
    bool failed = false;
    try {
      run_ranks(world, [&](std::uint32_t rank) { run_case(item, rank, world, shape, mutate); });
    } catch (const std::exception&) {
      failed = true;
    }
    expect(failed, std::string("a mutated plan passed: ") + what);
  };
  fails(
      [](sv::PrefillPlan& plan) {
        for (auto& step : plan.steps)
          if (step.kind == sv::StepKind::attention && step.layer == 30 && step.window < step.full) {
            ++step.begin;  // the cone's first window row is not computed
            step.window = step.begin;
            break;
          }
      },
      "a shrunk CED window");
  fails(
      [](sv::PrefillPlan& plan) {
        for (std::size_t i = 0; i + 1 < plan.steps.size(); ++i)
          if (plan.steps[i].kind == sv::StepKind::capture && plan.steps[i].layer == 5 &&
              plan.steps[i + 1].kind == sv::StepKind::attention) {
            std::swap(plan.steps[i], plan.steps[i + 1]);  // capture after the next span
            break;
          }
      },
      "a late capture");
  fails(
      [](sv::PrefillPlan& plan) {
        for (std::size_t i = 0; i < plan.steps.size(); ++i)
          if (plan.steps[i].kind == sv::StepKind::capture && plan.steps[i].layer == 12) {
            plan.steps.erase(plan.steps.begin() + static_cast<std::ptrdiff_t>(i));
            break;
          }
      },
      "a missing capture");
  fails(
      [](sv::PrefillPlan& plan) {
        for (const auto& step : plan.steps)
          if (step.kind == sv::StepKind::ffn && step.layer == 25) {
            plan.intervals[step.end - 1].end -= 1;  // one cone row's layer-25 output is never computed
            break;
          }
      },
      "a missing FFN row");
  fails(
      [](sv::PrefillPlan& plan) {
        for (auto& step : plan.steps)
          if (step.kind == sv::StepKind::attention && step.layer == 20 && step.begin < step.window &&
              step.window < step.full) {
            ++step.window;  // the cone's first layer-20 window row is only projected
            break;
          }
      },
      "a projection-only row inside a window");
}

// A rank that fails mid-prefill must not leave its peer blocked: the driver
// discards open checkpoints, releases the store and aborts the collective.
void test_abort(World& world) {
  const auto shape = shape_for(world);
  const Case item{8, 0, 300, {{100, 2}, {299, 1}}, true, 128, 32, 16};
  class Failing final : public sv::CheckpointPort {
   public:
    explicit Failing(sv::CheckpointPort& inner) : inner_(inner) {}
    void open(std::uint64_t position, std::uint8_t kind) override { inner_.open(position, kind); }
    void capture(std::uint64_t position, std::uint32_t layer) override {
      if (layer == 17) throw std::runtime_error("injected capture failure");
      inner_.capture(position, layer);
    }
    void close(std::uint64_t position) override { inner_.close(position); }
    void discard() noexcept override {
      discarded = true;
      inner_.discard();
    }
    bool discarded{};

   private:
    sv::CheckpointPort& inner_;
  };
  const auto ranks = world.ranks();
  std::vector<char> threw(ranks), discarded(ranks);
  std::vector<int> aborts(ranks);
  std::vector<std::size_t> live(ranks);
  world.reset();
  std::vector<std::thread> threads(ranks);
  for (std::uint32_t rank = 0; rank < ranks; ++rank)
    threads[rank] = std::thread([&, rank] {
      ToyModel model(shape, rank, item.super_chunk);
      ToyCollective collective(world, rank);
      Failing failing(model.checkpoints);
      sv::CheckpointPort& port = rank == 1 ? static_cast<sv::CheckpointPort&>(failing) : model.checkpoints;
      sv::PrefillDriver driver(config_for(item, shape), model, model.store, collective, port, 4096, 16);
      model.sync_observer = [&] { check(!driver.binding_ready(), "incomplete prefill cannot bind"); };
      const auto prompt = sv::synthetic_tokens(3, item.tokens, 1000);
      try {
        driver.run({0, item.tokens, true, item.checkpoints}, prompt);
      } catch (const std::exception&) {
        threw[rank] = true;
      }
      check(!driver.binding_ready(), "failed prefill cannot bind");
      discarded[rank] = rank == 1 ? failing.discarded : model.checkpoints.discards > 0;
      aborts[rank] = collective.aborts;
      live[rank] = model.store.live();
    });
  for (auto& thread : threads) thread.join();
  for (std::uint32_t rank = 0; rank < ranks; ++rank) {
    const auto name = " (rank " + std::to_string(rank) + " of " + std::to_string(ranks) + ")";
    expect(threw[rank], "every rank fails after one rank's failure" + name);
    expect(discarded[rank] && aborts[rank] == 1, "failure path: discard + abort" + name);
    expect(live[rank] == 0, "failure path releases the store's live layers" + name);
  }
}

// The gate probe on the toy (two ranks): scalar, layer and CED agree.
void test_probe(World& world) {
  const auto shape = shape_for(world);
  std::vector<std::string> outputs(world.ranks());
  std::vector<char> passed(world.ranks()), capped_passed(world.ranks());
  run_ranks(world, [&](std::uint32_t rank) {
    ToyModel model(shape, rank, 256);
    ToyCollective collective(world, rank);
    sv::PrefillConfig config;
    config.window = shape.window;
    config.super_chunk_rows = 256;
    config.sub_chunk_rows = 64;
    config.prefetch_min_rows = 32;
    config.max_positions = shape.max_positions;
    config.world = shape.world;
    sv::PrefillDriver driver(config, model, model.store, collective, model.checkpoints, shape.max_positions, 64);
    driver.set_validate(true);
    std::map<std::uint64_t, Snapshot> scalar_checkpoints;
    sv::ProbeHooks hooks;
    hooks.reset = [&] {
      model.state = make_state(shape);
      model.checkpoints.reset();
      model.store.reset();
      scalar_checkpoints.clear();
    };
    hooks.step = [&](std::int64_t token, bool want, std::uint64_t* digest_out) -> std::int64_t {
      const auto logits = model.decode(token, collective);
      return want ? greedy(logits, digest_out) : -1;
    };
    hooks.checkpoint = [&](std::uint8_t) { scalar_checkpoints[model.state.position] = snapshot(model.state); };
    hooks.state_digest = [&] { return digest(model.state); };
    hooks.checkpoint_digest = [&](std::uint64_t position) -> std::uint64_t {
      if (const auto found = scalar_checkpoints.find(position); found != scalar_checkpoints.end())
        return digest(found->second);
      if (const auto found = model.checkpoints.closed.find(position); found != model.checkpoints.closed.end())
        return digest(found->second);
      return 0;
    };
    hooks.logits = [&](const sv::LogitsView& view, std::uint64_t* digest_out) { return greedy(view, digest_out); };
    hooks.synchronize = [] {};
    model.rollback_collective = &collective;  // the toy journal (verify mode)
    std::vector<sv::ProbeCase> cases(2);
    cases[0].prefix = 0;
    cases[0].tokens = 400;
    cases[0].checkpoints = sv::default_checkpoints(0, 400, 128);
    cases[1].prefix = 150;
    cases[1].tokens = 300;
    cases[1].checkpoints = sv::default_checkpoints(150, 300, 128);
    const std::vector<sv::ProbeMode> modes{sv::ProbeMode::scalar, sv::ProbeMode::layer, sv::ProbeMode::ced,
                                            sv::ProbeMode::span, sv::ProbeMode::verify};
    std::ostringstream out;
    passed[rank] = sv::run_prefill_probe(hooks, driver, cases, modes, out);
    outputs[rank] = out.str();
    // The verify mode again with SPEC_FAULT=all, cap 2 per verify span.
    driver.set_spec_fault(sv::SpecFault::all, 2);
    std::ostringstream capped;
    const std::vector<sv::ProbeMode> verify_modes{sv::ProbeMode::scalar, sv::ProbeMode::verify};
    capped_passed[rank] = sv::run_prefill_probe(hooks, driver, cases, verify_modes, capped);
  });
  for (std::uint32_t rank = 0; rank < world.ranks(); ++rank) {
    expect(passed[rank], "gate probe on the toy (rank " + std::to_string(rank) + "):\n" + outputs[rank]);
    expect(capped_passed[rank], "gate probe on the toy (verify, SPEC_FAULT=all cap 2) failed");
  }
  // Ranks print identical lines apart from the timings.
  const auto strip = [](const std::string& text) {
    std::istringstream in(text);
    std::string line, result;
    while (std::getline(in, line)) {
      const auto at = line.find(" prefill_ms=");
      const auto match = line.find(" match=");
      if (at != std::string::npos && match != std::string::npos) line.erase(at, match - at);
      result += line + "\n";
    }
    return result;
  };
  for (std::uint32_t rank = 1; rank < world.ranks(); ++rank)
    expect(strip(outputs[0]) == strip(outputs[rank]), "probe lines differ between the ranks");
  std::printf("%s", outputs[0].c_str());
  expect(sv::default_checkpoints(0, 300).size() == 3, "default checkpoints: odd, even, turn");
  expect(sv::default_checkpoints(0, 20'000).size() == 5, "default checkpoints at 20K: 2 periodic + 3");
}

// ---- the M8 store's layer-major API through SessionCheckpoints --------------

struct FakeSession final : st::SessionPort {
  std::vector<std::vector<std::byte>> buffers;
  std::vector<std::string> ids;
  std::vector<std::size_t> rows;
  std::uint64_t pos{}, capacity{64};
  [[nodiscard]] std::uint64_t position() const override { return pos; }
  [[nodiscard]] std::uint64_t max_positions() const override { return capacity; }
  [[nodiscard]] bool poisoned() const override { return false; }
  void set_position(std::uint64_t p) override { pos = p; }
  void reset() override {
    for (auto& buffer : buffers) std::fill(buffer.begin(), buffer.end(), std::byte{0});
    pos = 0;
  }
  [[nodiscard]] std::vector<st::StateView> states() const override {
    std::vector<st::StateView> views;
    for (std::size_t i = 0; i < buffers.size(); ++i)
      views.push_back({ids[i], const_cast<std::byte*>(buffers[i].data()), buffers[i].size(), rows[i]});
    return views;
  }
  void add(std::string id, std::size_t count, std::size_t row_bytes) {
    ids.push_back(std::move(id));
    rows.push_back(count);
    buffers.emplace_back(count * row_bytes);
  }
};

// Small-span mode: the prompt in spans of <= 8 rows (non-verify) equals the
// stepwise state and logits; verify spans with resident-only rows, invalid rows
// and rollback_span(e) for every usable e equal e stepwise steps.
// `widths`: the verify span widths (DSpark verifies w = 1 + k <= 6 rows).
void test_spans(World& world, std::span<const std::size_t> widths) {
  const auto shape = shape_for(world);
  const auto ranks = world.ranks();
  struct SpanCase {
    std::uint64_t prefix, tokens;
  };
  const std::vector<SpanCase> cases{{0, 1}, {0, 8}, {0, 20}, {3, 5}, {37, 13}, {201, 8}};
  for (const auto& item : cases) {
    std::vector<std::uint64_t> got(ranks), want(ranks), logits_got(ranks), logits_want(ranks);
    run_ranks(world, [&](std::uint32_t rank) {
      ToyModel model(shape, rank, 256);
      ToyCollective collective(world, rank);
      sv::PrefillConfig config;
      config.window = shape.window;
      config.super_chunk_rows = 256;
      config.sub_chunk_rows = 64;
      config.max_positions = shape.max_positions;
      config.world = shape.world;
      sv::PrefillDriver driver(config, model, model.store, collective, model.checkpoints, shape.max_positions, 64);
      const auto all = sv::synthetic_tokens(static_cast<std::int64_t>(item.tokens * 7 + item.prefix),
                                            item.prefix + item.tokens, 1000);
      for (std::uint64_t p = 0; p < item.prefix; ++p) model.decode(all[p], collective);
      const auto start = model.state;
      // Reference: stepwise.
      sv::LogitsView logits{};
      std::map<std::uint64_t, std::array<std::uint64_t, 3>> stepwise_main;
      for (std::uint64_t p = item.prefix; p < item.prefix + item.tokens; ++p) {
        logits = model.decode(all[p], collective);
        stepwise_main[p] = model.last_main;
      }
      want[rank] = digest(model.state);
      std::uint64_t hash{};
      greedy(logits, &hash);
      logits_want[rank] = hash;
      // Spans of <= max_span_rows rows (16 since D2).
      model.state = start;
      sv::SpanResult last{};
      std::size_t rows = 0;
      for (std::uint64_t p = item.prefix; p < item.prefix + item.tokens; p += rows) {
        rows = std::min<std::size_t>(sv::max_span_rows, item.prefix + item.tokens - p);
        last = driver.run_span({p, rows, false},
                               std::span<const std::int64_t>(all).subspan(static_cast<std::size_t>(p), rows));
        check(last.valid_rows == rows && last.usable_rows == rows && model.store.live_sets() == 0, "span rows");
        // M6: every span row's main_hidden equals the stepwise step's. run_span
        // exports all w rows (only the run path bounds its tail by W; in V4.1
        // W = main_hidden_rows = 128 >= max_span_rows), so the reference keeps
        // every span row whatever the toy shape's window is.
        check(last.main_hidden.rows == rows && last.main_hidden.first_position == p &&
                  exported_main_hidden(last.main_hidden) ==
                      tail_main_hidden(stepwise_main, p + rows, rows, sv::main_hidden_rows),
              "span main_hidden differs from stepwise");
      }
      got[rank] = digest(model.state);
      greedy(last.row(rows - 1, rows), &hash);
      logits_got[rank] = hash;
    });
    const auto name = "span " + std::to_string(item.prefix) + ":" + std::to_string(item.tokens);
    expect(got == want, name + ": span state differs from stepwise");
    expect(logits_got == logits_want, name + ": span last-row logits differ from stepwise");
  }
  // Verify spans under every SpecFault policy: every accepted count up to the
  // usable rows.
  struct Policy final {
    sv::SpecFault mode;
    std::size_t cap;
    const char* name;
  };
  const std::array<Policy, 4> policies{{{sv::SpecFault::row0, sv::spec_fault_unlimited, "row0"},
                                        {sv::SpecFault::all, sv::spec_fault_unlimited, "all"},
                                        {sv::SpecFault::all, 0, "all cap 0"},
                                        {sv::SpecFault::all, 3, "all cap 3"}}};
  std::uint64_t invalid_seen = 0, accepted_checked = 0, accepted_deep = 0, verify_spans = 0;
  for (const auto& policy : policies)
  for (const std::uint64_t prefix : {0ULL, 11ULL, 60ULL, 97ULL})
    for (const std::size_t w : widths) {
      ++verify_spans;
      std::size_t usable = 0;
      for (std::size_t accepted = 1; accepted <= w; ++accepted) {
        std::vector<std::uint64_t> got(ranks), want(ranks), row_got(ranks), row_want(ranks);
        std::vector<std::size_t> usable_rows(ranks);
        run_ranks(world, [&](std::uint32_t rank) {
          ToyModel model(shape, rank, 256);
          ToyCollective collective(world, rank);
          model.rollback_collective = &collective;
          model.store.absent_one_in = 400;  // ~120 resident-only (row, Expert) pairs per row over 40 layers
          sv::PrefillConfig config;
          config.window = shape.window;
          config.max_positions = shape.max_positions;
          config.world = shape.world;
          sv::PrefillDriver driver(config, model, model.store, collective, model.checkpoints, shape.max_positions, 64);
          driver.set_spec_fault(policy.mode, policy.cap);
          const auto all = sv::synthetic_tokens(static_cast<std::int64_t>(prefix * 13 + w), prefix + w, 1000);
          for (std::uint64_t p = 0; p < prefix; ++p) model.decode(all[p], collective);
          const auto start = model.state;
          const auto result = driver.run_span({prefix, w, true}, std::span<const std::int64_t>(all).subspan(prefix, w));
          usable_rows[rank] = result.usable_rows;
          if (accepted <= result.usable_rows) {
            // Row accepted - 1's logits (the draw at p0 + accepted) equal the
            // stepwise step's; then the rolled-back state equals accepted steps.
            greedy(result.row(accepted - 1, w), &row_got[rank]);
            driver.rollback_span(accepted);
            got[rank] = digest(model.state);
            model.state = start;
            sv::LogitsView logits{};
            for (std::size_t i = 0; i < accepted; ++i) logits = model.decode(all[prefix + i], collective);
            greedy(logits, &row_want[rank]);
            want[rank] = digest(model.state);
          }
          check(model.store.live_sets() == 0, "verify span left sets live");
        });
        for (std::uint32_t rank = 1; rank < ranks; ++rank)
          expect(usable_rows[0] == usable_rows[rank], "verify: ranks disagree on the usable rows");
        usable = usable_rows[0];
        if (policy.mode == sv::SpecFault::all && policy.cap == sv::spec_fault_unlimited)
          expect(usable == w, std::string("verify: SPEC_FAULT=all left an invalid row"));
        invalid_seen += usable < w && accepted == 1 ? 1 : 0;
        if (accepted <= usable) {
          ++accepted_checked;
          accepted_deep += accepted > 1 ? 1 : 0;
          const auto name = std::string("verify (") + policy.name + ") " + std::to_string(prefix) + "+" +
                            std::to_string(w) + " accepted " + std::to_string(accepted);
          expect(got == want, name + ": state differs from stepwise");
          expect(row_got == row_want, name + ": the row's logits differ from the stepwise step's");
        }
      }
      expect(usable >= 1, "verify: row 0 must always be usable");
    }
  expect(invalid_seen > 0 && accepted_deep > 0, "verify untested: no invalid row or no rollback past row 0");
  // SpecFault accounting on a fresh store per span (persistent residency, one
  // in 8 blocks absent): all leaves no invalid row; a cap never admits more
  // than its misses of rows >= 1, and the store's reads are exactly row 0's
  // plus the admitted misses; cap 0 is row0; a cap above every miss is all.
  std::uint64_t extra_misses = 0, cap_bound = 0, accounting_runs = 0;
  for (const std::uint64_t prefix : {0ULL, 23ULL, 71ULL})
    for (const std::size_t w : {std::size_t{2}, std::size_t{5}, std::size_t{8}}) {
      struct Outcome final {
        std::uint64_t reads{};
        std::size_t usable{}, valid{}, cap_misses{}, extra_required{};
      };
      std::vector<std::array<Outcome, 5>> outcomes(ranks);
      const std::array<Policy, 5> accounting{{{sv::SpecFault::row0, sv::spec_fault_unlimited, "row0"},
                                              {sv::SpecFault::all, sv::spec_fault_unlimited, "all"},
                                              {sv::SpecFault::all, 0, "all cap 0"},
                                              {sv::SpecFault::all, 3, "all cap 3"},
                                              {sv::SpecFault::all, 100000, "all cap 100000"}}};
      run_ranks(world, [&](std::uint32_t rank) {
        ToyCollective collective(world, rank);
        const auto all = sv::synthetic_tokens(static_cast<std::int64_t>(prefix * 7 + w + 3), prefix + w, 1000);
        for (std::size_t index = 0; index < accounting.size(); ++index) {
          ToyModel model(shape, rank, 256);
          model.rollback_collective = &collective;
          model.store.absent_one_in = 8;
          model.store.residency_epoch = prefix * 16 + w;
          sv::PrefillConfig config;
          config.window = shape.window;
          config.max_positions = shape.max_positions;
          config.world = shape.world;
          sv::PrefillDriver driver(config, model, model.store, collective, model.checkpoints, shape.max_positions, 64);
          driver.set_spec_fault(accounting[index].mode, accounting[index].cap);
          for (std::uint64_t p = 0; p < prefix; ++p) model.decode(all[p], collective);
          const auto reads_before = model.store.set_reads;
          const auto result = driver.run_span({prefix, w, true}, std::span<const std::int64_t>(all).subspan(prefix, w));
          outcomes[rank][index] = {model.store.set_reads - reads_before, result.usable_rows, result.valid_rows,
                                   result.cap_misses, result.extra_required_keys};
          driver.rollback_span(1);
        }
      });
      for (std::uint32_t rank = 0; rank < ranks; ++rank) {
        ++accounting_runs;
        const auto& o = outcomes[rank];
        const auto name = "spec fault " + std::to_string(prefix) + "+" + std::to_string(w) + " rank " +
                          std::to_string(rank);
        expect(o[0].cap_misses == 0 && o[0].extra_required == 0, name + ": row0 required rows >= 1");
        expect(o[1].usable == w && o[1].valid == w && o[1].reads >= o[0].reads && o[1].cap_misses == 0,
               name + ": all left an invalid row or read less than row0");
        expect(o[2].reads == o[0].reads && o[2].usable == o[0].usable && o[2].cap_misses == 0,
               name + ": cap 0 differs from row0");
        expect(o[3].cap_misses <= 3 && o[3].reads == o[0].reads + o[3].cap_misses,
               name + ": cap 3 read more than row 0's misses plus the admitted ones");
        expect(o[4].usable == w && o[4].reads == o[1].reads && o[4].reads == o[0].reads + o[4].cap_misses,
               name + ": a cap above every miss differs from all");
        extra_misses += o[1].reads - o[0].reads;
        cap_bound += o[3].valid < w ? 1 : 0;
      }
    }
  expect(extra_misses > 0 && cap_bound > 0, "spec fault untested: no miss past row 0 or the cap never bound");
  // Fail closed: a rollback past the usable rows, and any span or run after a
  // verify span that was not rolled back.
  std::vector<int> refused(ranks);
  run_ranks(world, [&](std::uint32_t rank) {
    ToyModel model(shape, rank, 256);
    ToyCollective collective(world, rank);
    model.rollback_collective = &collective;
    model.store.absent_one_in = 2;
    sv::PrefillConfig config;
    config.window = shape.window;
    config.max_positions = shape.max_positions;
    config.world = shape.world;
    sv::PrefillDriver driver(config, model, model.store, collective, model.checkpoints, shape.max_positions, 64);
    const auto all = sv::synthetic_tokens(5, 16, 1000);
    check(driver.binding_ready(), "new driver binding ready");
    model.sync_observer = [&] { check(!driver.binding_ready(), "binding during incomplete work"); };
    const auto result = driver.run_span({0, 8, true}, std::span<const std::int64_t>(all).first(8));
    check(!driver.binding_ready(), "pending verify cannot bind");
    const auto attempt = [&](auto&& call) {
      try {
        call();
      } catch (const std::exception&) {
        ++refused[rank];
      }
    };
    if (result.usable_rows < 8) attempt([&] { driver.rollback_span(result.usable_rows + 1); });
    else ++refused[rank];
    attempt([&] { static_cast<void>(driver.run_span({8, 1, false}, std::span<const std::int64_t>(all).subspan(8, 1))); });
    attempt([&] { static_cast<void>(driver.run({8, 2, false, {}}, std::span<const std::int64_t>(all).subspan(8, 2))); });
    const auto before_sync = model.synchronizations;
    driver.rollback_span(1);
    check(model.synchronizations > before_sync, "rollback must complete external work before returning");
    check(model.state.position == 1, "rollback position");
    check(driver.binding_ready(), "completed rollback binding ready");
    static_cast<void>(driver.run_span({1, 2, true}, std::span<const std::int64_t>(all).subspan(1, 2)));
    model.sync_observer = [] { throw std::runtime_error("injected rollback completion failure"); };
    bool sync_failed = false;
    try { driver.rollback_span(1); } catch (const std::exception&) { sync_failed = true; }
    check(sync_failed && !driver.binding_ready(), "failed rollback cannot bind");
    model.sync_observer = {};
  });
  for (std::uint32_t rank = 0; rank < ranks; ++rank) expect(refused[rank] == 3, "verify misuse was not refused");
  std::printf("  spans: %zu span cases, verify rollbacks checked %llu (%llu past row 0), verify spans with invalid "
              "rows %llu of %llu (4 policies); spec fault: misses past row 0 %llu, cap 3 bound %llu of %llu\n",
              cases.size(), static_cast<unsigned long long>(accepted_checked),
              static_cast<unsigned long long>(accepted_deep), static_cast<unsigned long long>(invalid_seen),
              static_cast<unsigned long long>(verify_spans), static_cast<unsigned long long>(extra_misses),
              static_cast<unsigned long long>(cap_bound), static_cast<unsigned long long>(accounting_runs));
}

// M10: the span's FFN through Windows on part of the layers (the rest through
// Lease sets, with resident-only misses): non-verify spans and verify spans
// with every rollback equal stepwise; a Window layer acquires no set; end_span
// runs once per span.
void test_span_windows(World& world, std::span<const std::size_t> widths) {
  const auto shape = shape_for(world);
  const auto ranks = world.ranks();
  const auto window_layer = [](std::uint32_t layer) { return layer % 3 != 1; };
  std::uint32_t window_layers = 0;
  for (std::uint32_t layer = 0; layer < shape.layers; ++layer) window_layers += window_layer(layer) ? 1 : 0;
  const auto configure = [&](sv::PrefillConfig& config) {
    config.window = shape.window;
    config.super_chunk_rows = 256;
    config.sub_chunk_rows = 64;
    config.max_positions = shape.max_positions;
    config.world = shape.world;
  };
  {
    constexpr std::uint64_t prefix = 3, tokens = 21;
    std::vector<std::uint64_t> got(ranks), want(ranks), logits_got(ranks), logits_want(ranks);
    run_ranks(world, [&](std::uint32_t rank) {
      ToyModel model(shape, rank, 256);
      ToyCollective collective(world, rank);
      model.window_collective = &collective;
      model.window_layers = window_layer;
      sv::PrefillConfig config;
      configure(config);
      sv::PrefillDriver driver(config, model, model.store, collective, model.checkpoints, shape.max_positions, 64);
      const auto all = sv::synthetic_tokens(77, prefix + tokens, 1000);
      for (std::uint64_t p = 0; p < prefix; ++p) model.decode(all[p], collective);
      const auto start = model.state;
      sv::LogitsView logits{};
      for (std::uint64_t p = prefix; p < prefix + tokens; ++p) logits = model.decode(all[p], collective);
      want[rank] = digest(model.state);
      greedy(logits, &logits_want[rank]);
      model.state = start;
      sv::SpanResult last{};
      std::size_t rows = 0, spans = 0;
      const auto sets_before = model.store.set_acquires;
      for (std::uint64_t p = prefix; p < prefix + tokens; p += rows) {
        rows = std::min<std::size_t>(sv::max_span_rows, prefix + tokens - p);
        last = driver.run_span({p, rows, false},
                               std::span<const std::int64_t>(all).subspan(static_cast<std::size_t>(p), rows));
        check(last.valid_rows == rows && last.usable_rows == rows && model.store.live_sets() == 0, "window span rows");
        ++spans;
      }
      got[rank] = digest(model.state);
      greedy(last.row(rows - 1, rows), &logits_got[rank]);
      check(model.window_launches == spans * window_layers && model.span_ends == spans,
            "window spans: launches or end_span calls differ");
      check(model.store.set_acquires - sets_before <= spans * (shape.layers - window_layers),
            "window spans: a Window layer acquired a set");
    });
    expect(got == want, "window spans: state differs from stepwise");
    expect(logits_got == logits_want, "window spans: last-row logits differ from stepwise");
  }
  std::uint64_t checked = 0;
  for (const std::uint64_t prefix : {0ULL, 11ULL, 97ULL})
    for (const std::size_t w : widths)
      for (std::size_t accepted = 1; accepted <= w; ++accepted) {
        std::vector<std::uint64_t> got(ranks), want(ranks), row_got(ranks), row_want(ranks);
        std::vector<std::size_t> usable_rows(ranks);
        run_ranks(world, [&](std::uint32_t rank) {
          ToyModel model(shape, rank, 256);
          ToyCollective collective(world, rank);
          model.rollback_collective = &collective;
          model.window_collective = &collective;
          model.window_layers = window_layer;
          model.store.absent_one_in = 400;
          sv::PrefillConfig config;
          configure(config);
          sv::PrefillDriver driver(config, model, model.store, collective, model.checkpoints, shape.max_positions, 64);
          const auto all = sv::synthetic_tokens(static_cast<std::int64_t>(prefix * 13 + w + 5), prefix + w, 1000);
          for (std::uint64_t p = 0; p < prefix; ++p) model.decode(all[p], collective);
          const auto start = model.state;
          const auto result = driver.run_span({prefix, w, true}, std::span<const std::int64_t>(all).subspan(prefix, w));
          usable_rows[rank] = result.usable_rows;
          check(model.window_launches == window_layers && model.span_ends == 1 && model.store.live_sets() == 0,
                "window verify span: launches or end_span differ");
          if (accepted <= result.usable_rows) {
            greedy(result.row(accepted - 1, w), &row_got[rank]);
            driver.rollback_span(accepted);
            got[rank] = digest(model.state);
            model.state = start;
            sv::LogitsView logits{};
            for (std::size_t i = 0; i < accepted; ++i) logits = model.decode(all[prefix + i], collective);
            greedy(logits, &row_want[rank]);
            want[rank] = digest(model.state);
          } else {
            driver.rollback_span(result.usable_rows);
          }
        });
        for (std::uint32_t rank = 1; rank < ranks; ++rank)
          expect(usable_rows[0] == usable_rows[rank], "window verify: ranks disagree on the usable rows");
        if (accepted <= usable_rows[0]) {
          ++checked;
          const auto name = "window verify " + std::to_string(prefix) + "+" + std::to_string(w) + " accepted " +
                            std::to_string(accepted);
          expect(got == want, name + ": state differs from stepwise");
          expect(row_got == row_want, name + ": the row's logits differ from the stepwise step's");
        }
      }
  expect(checked > 0, "window verify untested");
  std::printf("  span windows: %u of %u layers through Windows, verify rollbacks checked %llu\n", window_layers,
              shape.layers, static_cast<unsigned long long>(checked));
}

void test_session_checkpoints() {
  FakeSession session;
  // Two V4.1-like layers: rings [4 rows], a ratio-2 tail, an append-only array
  // and a scratch buffer; names in V2's style, classified by a layout hook.
  session.add("state.layer.0.window_kv", 4, 8);
  session.add("state.layer.1.window_kv", 4, 8);
  session.add("state.layer.1.compressor_kv_tail", 2, 16);
  session.add("state.layer.1.compressed_kv", 32, 8);
  session.add("state.layer.1.index_topk", 1, 64);
  st::Config config;
  config.aux_positions = 0;
  config.checkpoints = 3;
  config.interval = 0;
  config.layout = [](const std::vector<st::StateView>& views, std::uint64_t, std::uint64_t) {
    std::vector<st::Region> regions;
    for (const auto& view : views) {
      st::Region region{view.id, view.device, view.bytes, view.bytes / view.rows};
      region.layer = view.id.find("layer.0.") != std::string::npos ? 0 : 1;
      region.checkpoint_at = 12345;  // SessionStates assigns offsets itself
      if (view.id.ends_with("window_kv")) {
        region.role = st::Role::window;
        region.checkpoint_bytes = view.bytes;
      } else if (view.id.ends_with("tail")) {
        region.role = st::Role::tail;
        region.ratio = 2;
        region.checkpoint_bytes = view.bytes;
      } else if (view.id.ends_with("compressed_kv")) {
        region.role = st::Role::append_only;
        region.ratio = 2;
      } else {
        region.role = st::Role::scratch;
      }
      regions.push_back(region);
    }
    return regions;
  };
  std::vector<std::unique_ptr<std::vector<std::byte>>> allocations;
  st::DeviceOps ops;
  ops.allocate = [&](std::size_t bytes) {
    allocations.push_back(std::make_unique<std::vector<std::byte>>(bytes));
    return static_cast<void*>(allocations.back()->data());
  };
  ops.release = [](void*) {};
  ops.copy = [](void* to, const void* from, std::size_t bytes) { std::memcpy(to, from, bytes); };
  ops.zero = [](void* to, std::size_t bytes) { std::memset(to, 0, bytes); };
  ops.fence = [] {};
  st::SessionStates states(session, ops, config);
  expect(states.checkpoint_bytes() == 32 + 32 + 32, "checkpoint bytes: two rings and one tail");
  expect(states.regions()[1].checkpoint_at == 32 && states.regions()[2].checkpoint_at == 64,
         "offsets assigned by SessionStates");
  sv::SessionCheckpoints port(states, 2);
  const auto fill = [&](std::size_t buffer, int value) {
    std::fill(session.buffers[buffer].begin(), session.buffers[buffer].end(), static_cast<std::byte>(value));
  };
  // Layer-major capture at C = 9 (odd: the tail is kept): layer 0 captured
  // with value 1, layer 1 with values 2/3 after layer 0 moved on.
  session.pos = 12;
  port.open(9, 2);
  fill(0, 1);
  port.capture(9, 0);
  fill(0, 7);  // layer 0 moves past C
  fill(1, 2);
  fill(2, 3);
  port.capture(9, 1);
  port.close(9);
  // Even C = 10: the ratio-2 tail is skipped.
  port.open(10, 0);
  fill(0, 4);
  port.capture(10, 0);
  fill(1, 5);
  fill(2, 6);
  port.capture(10, 1);
  port.close(10);
  expect(states.checkpoints(0) == std::vector<std::uint64_t>({9, 10}), "published checkpoints");
  const auto* buffer9 = static_cast<const std::byte*>(states.checkpoint_buffer(0, 9));
  expect(buffer9 != nullptr && buffer9[0] == std::byte{1} && buffer9[32] == std::byte{2} && buffer9[64] == std::byte{3} &&
             states.checkpoint_buffer(0, 11) == nullptr,
         "checkpoint buffer accessor");
  using Ranges = std::vector<std::pair<std::size_t, std::size_t>>;
  expect(states.checkpoint_ranges(9) == Ranges({{0, 32}, {32, 32}, {64, 32}}) &&
             states.checkpoint_ranges(10) == Ranges({{0, 32}, {32, 32}}),
         "checkpoint ranges skip the ratio-2 tail at even positions");
  fill(0, 0);
  fill(1, 0);
  fill(2, 0);
  states.restore(9);
  expect(session.buffers[0][0] == std::byte{1} && session.buffers[1][0] == std::byte{2} &&
             session.buffers[2][0] == std::byte{3} && session.pos == 9,
         "restore of a layer-major checkpoint");
  expect(states.checkpoints(0) == std::vector<std::uint64_t>({9}), "restore drops later checkpoints");
  // A failed prefill: open checkpoints are dropped, nothing published.
  session.pos = 12;
  port.open(11, 1);
  port.capture(11, 0);
  port.discard();
  expect(states.checkpoints(0) == std::vector<std::uint64_t>({9}) && states.open_checkpoints() == 0,
         "discarded checkpoint");
  // Fail closed: a checkpointed region without a layer.
  FakeSession other;
  other.add("layers.0.state.window_kv", 128, 8);
  other.add("global.state.cursor", 1, 8);
  st::Config plain;
  plain.checkpoints = 2;
  st::SessionStates legacy(other, ops, plain);
  expect(legacy.regions()[0].layer == 0 && legacy.regions()[1].layer == -1, "V4 layout names layers");
  bool refused = false;
  try {
    sv::SessionCheckpoints bad(legacy, 1);
  } catch (const std::invalid_argument&) {
    refused = true;
  }
  expect(refused, "a checkpoint region without a layer is refused");
  // checkpoint_targets(): hints and periodic positions in (from, to].
  FakeSession third;
  third.capacity = 100000;
  third.add("state.layer.0.window_kv", 4, 8);
  st::Config periodic;
  periodic.checkpoints = 8;
  periodic.interval = 1000;
  periodic.layout = config.layout;
  st::SessionStates hinted(third, ops, periodic);
  hinted.hint(0, 1500, st::CheckpointKind::shared_prefix);
  hinted.hint(0, 2999, st::CheckpointKind::turn);
  const auto targets = sv::checkpoint_targets(hinted, 500, 2999);
  std::vector<std::uint64_t> positions;
  for (const auto& t : targets) positions.push_back(t.position);
  expect(positions == std::vector<std::uint64_t>({1000, 1500, 2000, 2999}) && targets[1].kind == 2 &&
             targets[3].kind == 1,
         "checkpoint targets from the store");
}

// The adapters over V3's raw collective API and V7's PackageRuntime compile
// and forward as documented.
void test_adapters() {
  struct Stream final {};
  Stream default_stream, alternate_stream;
  struct RawCollective final {
    int calls{};
    bool ok{true};
    Stream* last_stream{};
    bool all_reduce_fp32(const void* input, void* output, std::size_t count, Stream* stream) {
      ++calls;
      last_stream = stream;
      return ok && input == output && count == 3;
    }
    bool all_reduce_bf16(const void* input, void* output, std::size_t count, Stream* stream) {
      ++calls;
      last_stream = stream;
      return input == output && count == 8;
    }
    bool all_gather_fp32(const void* input, void* output, std::size_t count, Stream* stream) {
      ++calls;
      last_stream = stream;
      return static_cast<const unsigned char*>(input) == static_cast<unsigned char*>(output) + 16 && count == 4;
    }
    void abort() noexcept { ++calls; }
  } raw;
  sv::BoundCollective<RawCollective, Stream*> bound(raw, &default_stream, 1, 2);
  std::array<float, 8> data{};
  bound.all_reduce_fp32(data.data(), 3);
  expect(raw.last_stream == &default_stream, "BoundCollective FP32 reduction uses the bound stream");
  bound.all_reduce_bf16(data.data(), 8);
  expect(raw.last_stream == &default_stream, "BoundCollective BF16 reduction uses the bound stream");
  bound.all_gather(data.data(), 16);
  expect(raw.last_stream == &default_stream, "BoundCollective gather uses the bound stream");
  bound.abort();
  expect(raw.calls == 4, "BoundCollective forwards");
  bound.all_reduce_fp32_on(data.data(), 3, &alternate_stream);
  expect(raw.last_stream == &alternate_stream, "BoundCollective FP32 reduction forwards an explicit stream");
  bound.all_reduce_fp32_on(data.data(), 3, nullptr);
  expect(raw.last_stream == &default_stream, "BoundCollective FP32 reduction falls back to the bound stream");
  bound.all_reduce_bf16_on(data.data(), 8, &alternate_stream);
  expect(raw.last_stream == &alternate_stream, "BoundCollective BF16 reduction forwards an explicit stream");
  bound.all_reduce_bf16_on(data.data(), 8, nullptr);
  expect(raw.last_stream == &default_stream, "BoundCollective BF16 reduction falls back to the bound stream");
  bound.all_gather_on_stream(data.data(), 16, &alternate_stream);
  expect(raw.last_stream == &alternate_stream, "BoundCollective gather forwards an explicit stream");
  bound.all_gather_on_stream(data.data(), 16, nullptr);
  expect(raw.last_stream == &default_stream, "BoundCollective gather falls back to the bound stream");
  expect(raw.calls == 10, "BoundCollective forwards explicit-stream calls");
  raw.ok = false;
  bool threw = false;
  try {
    bound.all_reduce_fp32(data.data(), 3);
  } catch (const std::runtime_error&) {
    threw = true;
  }
  expect(threw, "BoundCollective turns a false return into an exception");

  struct Key final {
    std::uint32_t layer, expert;
  };
  enum class Admission { cache, stream };
  struct Lease final {
    std::uintptr_t device_block;
  };
  struct LeaseSet final {  // move-only like ExpertLeaseSet
    std::vector<Lease> leases;
    std::vector<std::uint32_t>* released{};
    std::uint32_t layer{};
    LeaseSet() = default;
    LeaseSet(const LeaseSet&) = delete;
    LeaseSet(LeaseSet&&) = default;
    LeaseSet& operator=(LeaseSet&&) = default;
    [[nodiscard]] std::span<const Lease> experts() const { return leases; }
    void release() { released->push_back(1000 + layer); }
  };
  struct Runtime final {
    std::vector<Key> seen;
    std::vector<std::uint32_t> released;
    int prefetch(std::span<const Key> keys, Admission admission) {
      if (admission == Admission::stream) seen.assign(keys.begin(), keys.end());
      return 0;
    }
    Lease acquire_stream(Key key) { return {0x1000U + key.layer * 1000U + key.expert}; }
    bool try_acquire_stream(Key key, Lease& out) {  // odd ids are ready
      if (key.expert % 2 == 0) return false;
      out = acquire_stream(key);
      return true;
    }
    std::size_t acquire_stream_any(std::span<const Key> pending, Lease& out) {  // the last one completes first
      out = acquire_stream(pending.back());
      return pending.size() - 1;
    }
    std::size_t speculate_prefill(std::span<const Key> keys, std::size_t cap) {
      speculated.assign(keys.begin(), keys.end());
      return std::min(keys.size(), cap);
    }
    std::vector<Key> speculated;
    void release_stream_layer(std::uint32_t layer) noexcept { released.push_back(layer); }
    // keys[0, required) resident (a read), the rest: even ids absent.
    LeaseSet acquire_set(std::span<const Key> keys, std::size_t required, Admission admission) {
      if (admission != Admission::cache) throw std::runtime_error("span sets use cache admission");
      LeaseSet set;
      set.released = &released;
      set.layer = keys.empty() ? 0 : keys[0].layer;
      for (std::size_t i = 0; i < keys.size(); ++i)
        set.leases.push_back(i < required || keys[i].expert % 2 != 0 ? acquire_stream(keys[i]) : Lease{0});
      return set;
    }
  } runtime;
  sv::PackageStore<Runtime, Key, Admission> store(runtime, 384, 2);
  const std::vector<std::uint32_t> experts{192, 193, 300};
  store.prefetch(7, experts);
  expect(runtime.seen.size() == 3 && runtime.seen[2].layer == 7 && runtime.seen[2].expert == 300,
         "PackageStore prefetch keys");
  expect(store.acquire(7, 193) == reinterpret_cast<const void*>(std::uintptr_t{0x1000U + 7193U}),
         "PackageStore acquire address");
  expect(store.try_acquire(7, 193) == reinterpret_cast<const void*>(std::uintptr_t{0x1000U + 7193U}) &&
             store.try_acquire(7, 192) == nullptr,
         "PackageStore try_acquire: ready address, else null");
  const std::vector<std::uint32_t> pending{192, 300};
  const auto arrival = store.acquire_any(7, pending);
  expect(arrival.index == 1 && arrival.weights == reinterpret_cast<const void*>(std::uintptr_t{0x1000U + 7300U}),
         "PackageStore acquire_any: index and address of the completed key");
  const std::vector<std::uint32_t> guesses{194, 195};
  store.speculate(8, guesses);
  expect(runtime.speculated.size() == 2 && runtime.speculated[1].layer == 8 && runtime.speculated[1].expert == 195,
         "PackageStore speculate keys");
  store.release_layer(7);
  expect(runtime.released == std::vector<std::uint32_t>({7}), "PackageStore release");
  // Span-mode sets: required first, resident-only after (even ids absent), held until release_set.
  const std::vector<std::uint32_t> set_keys{200, 202, 203};
  std::array<const void*, 3> blocks{};
  store.acquire_set(9, set_keys, 1, blocks);
  expect(blocks[0] == reinterpret_cast<const void*>(std::uintptr_t{0x1000U + 9200U}) && blocks[1] == nullptr &&
             blocks[2] == reinterpret_cast<const void*>(std::uintptr_t{0x1000U + 9203U}) && store.max_sets() == 2,
         "PackageStore acquire_set: required, absent and resident blocks");
  store.release_set(9);
  expect(runtime.released.back() == 1009, "PackageStore release_set releases the lease set");
}

// Column split (PrefillConfig::colsplit): both ranks hold the column half of
// every Expert, so on both ranks the driver routes 384 counts, prefetches and
// submits the routed Experts of both halves (ascending ids; a prefetched
// layer's whole set is all 384), reports first_owned 0, and a span's set is
// the whole routed union. The model port's collectives are its own business.
void test_colsplit_ownership(std::uint32_t world) {
  struct Collective final : sv::CollectivePort {
    std::uint32_t owner, size;
    Collective(std::uint32_t rank, std::uint32_t ranks) : owner(rank), size(ranks) {}
    [[nodiscard]] std::uint32_t rank() const override { return owner; }
    [[nodiscard]] std::uint32_t world() const override { return size; }
    void all_reduce_fp32(void*, std::size_t) override {}
    void all_reduce_bf16(void*, std::size_t) override {}
    void all_gather(void*, std::size_t) override {}
    void abort() noexcept override {}
  };
  // Row r routes to six Experts on both sides of 192.
  const auto routes = [](std::uint64_t row, std::int32_t* out) {
    const std::int32_t ids[6]{static_cast<std::int32_t>(row % 7), static_cast<std::int32_t>(50 + row % 11), 191, 192,
                              static_cast<std::int32_t>(300 + row % 13), 383};
    std::copy(ids, ids + 6, out);
  };
  struct Model final : sv::ModelPort {
 public:
  void begin_boundary_chunk(sv::RowInterval) override {
    throw std::runtime_error("boundary chunks unsupported");
  }
  void read_boundary_rows(sv::RowInterval, std::span<std::byte>, std::span<std::byte>) override {
    throw std::runtime_error("boundary export unsupported");
  }
  void write_boundary_rows(sv::RowInterval, std::span<const std::byte>, std::span<const std::byte>) override {
    throw std::runtime_error("boundary import unsupported");
  }
    void (*router)(std::uint64_t, std::int32_t*){};
    std::uint64_t at{};
    std::vector<std::size_t> count_sizes;
    std::vector<std::vector<std::uint32_t>> submitted;  // per layer call, expert() ids in order
    std::uint32_t current_layer{~0U};
    std::array<float, 64> logits{};
    void submit(std::uint32_t layer, std::uint32_t expert) {
      if (layer != current_layer) {
        submitted.emplace_back();
        current_layer = layer;
      }
      submitted.back().push_back(expert);
    }
    void engram_prefetch(std::uint64_t, std::span<const std::int64_t>) override {}
    void begin_chunk(sv::RowInterval) override {}
    void embed(sv::RowInterval, std::span<const std::int64_t>, sv::CollectivePort&) override {}
    void engram(std::uint32_t, sv::RowInterval, sv::CollectivePort&) override {}
    void attention(std::uint32_t, const sv::AttentionSpan&, sv::CollectivePort&) override {}
    void route(std::uint32_t, std::span<const sv::RowInterval> rows, std::span<std::uint32_t> counts) override {
      count_sizes.push_back(counts.size());
      std::fill(counts.begin(), counts.end(), 0U);
      for (const auto& interval : rows)
        for (auto row = interval.begin; row < interval.end; ++row) {
          std::int32_t ids[6];
          router(row, ids);
          for (const auto id : ids) ++counts[static_cast<std::size_t>(id)];
        }
    }
    void expert(std::uint32_t layer, std::uint32_t expert, const void* weights) override {
      expect(weights != nullptr, "colsplit: the store's block reached expert()");
      submit(layer, expert);
    }
    void launch(std::uint32_t) override {}
    bool predict(std::uint32_t, std::span<const sv::RowInterval>, std::span<std::uint32_t>) override { return false; }
    void combine(std::uint32_t, std::span<const sv::RowInterval>, sv::CollectivePort&) override { current_layer = ~0U; }
    void synchronize() override {}
    [[nodiscard]] std::uint64_t position() const override { return at; }
    void set_position(std::uint64_t position) override { at = position; }
    sv::LogitsView decode(std::int64_t, sv::CollectivePort&) override {
      ++at;
      return {logits.data(), 4};
    }
    void route_span(std::uint32_t, sv::RowInterval rows, std::span<std::uint32_t> counts,
                    std::span<std::int32_t> ids) override {
      count_sizes.push_back(counts.size());
      std::fill(counts.begin(), counts.end(), 0U);
      for (auto row = rows.begin; row < rows.end; ++row) {
        router(row, ids.data() + (row - rows.begin) * 6);
        for (std::size_t k = 0; k < 6; ++k) ++counts[static_cast<std::size_t>(ids[(row - rows.begin) * 6 + k])];
      }
    }
    void begin_verify(std::uint64_t, std::size_t) override {}
    void rollback_verify(std::size_t) override {}
    void fence(std::uint32_t) override {}
    void wait_fence(std::uint32_t) override {}
    sv::SpanHead span_head(sv::RowInterval rows, std::size_t valid, sv::CollectivePort&) override {
      return {{logits.data(), rows.size() * 4}, valid, 4 * sizeof(float)};
    }
  };
  struct Store final : sv::ExpertStorePort {
    std::vector<std::vector<std::uint32_t>> prefetched, sets;
    void prefetch(std::uint32_t, std::span<const std::uint32_t> experts) override {
      prefetched.emplace_back(experts.begin(), experts.end());
    }
    [[nodiscard]] const void* acquire(std::uint32_t, std::uint32_t) override { return this; }
    [[nodiscard]] const void* try_acquire(std::uint32_t, std::uint32_t) override { return this; }
    [[nodiscard]] Arrival acquire_any(std::uint32_t, std::span<const std::uint32_t>) override { return {0, this}; }
    void speculate(std::uint32_t, std::span<const std::uint32_t>) override {}
    void acquire_set(std::uint32_t, std::span<const std::uint32_t> experts, std::size_t required,
                     std::span<const void*> blocks) override {
      expect(required == experts.size(), "colsplit: a tiny turn's set is required whole");
      sets.emplace_back(experts.begin(), experts.end());
      std::fill(blocks.begin(), blocks.end(), this);
    }
    void release_set(std::uint32_t) override {}
    [[nodiscard]] std::size_t max_sets() const override { return 2; }
    void release_layer(std::uint32_t) override {}
  };
  struct Checkpoints final : sv::CheckpointPort {
    void open(std::uint64_t, std::uint8_t) override {}
    void capture(std::uint64_t, std::uint32_t) override {}
    void close(std::uint64_t) override {}
    void discard() noexcept override {}
  };
  // The routed union of rows [begin, end): ascending, both halves.
  const auto routed = [&](std::uint64_t begin, std::uint64_t end) {
    std::vector<std::uint32_t> ids;
    for (auto row = begin; row < end; ++row) {
      std::int32_t r[6];
      routes(row, r);
      for (const auto id : r) ids.push_back(static_cast<std::uint32_t>(id));
    }
    std::sort(ids.begin(), ids.end());
    ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
    return ids;
  };
  std::vector<std::uint32_t> all(384);
  for (std::uint32_t id = 0; id < 384; ++id) all[id] = id;
  for (std::uint32_t rank = 0; rank < world; ++rank) {
    for (const bool whole_set : {false, true}) {
      sv::PrefillConfig config;
      config.world = world;
      config.colsplit = true;
      if (whole_set) config.prefetch_min_rows = 1;  // every layer prefetches its whole local set
      expect(config.local_experts() == 384 && config.first_local_expert(rank) == 0, "colsplit: all Experts local");
      Model model;
      model.router = +routes;
      Store store;
      Collective collective(rank, world);
      Checkpoints checkpoints;
      sv::PrefillDriver driver(config, model, store, collective, checkpoints, 4096, 4);
      std::vector<std::uint32_t> firsts;
      std::vector<std::size_t> sizes;
      driver.set_route_observer([&](std::uint32_t, std::uint32_t first, std::span<const std::uint32_t> counts, bool) {
        firsts.push_back(first);
        sizes.push_back(counts.size());
      });
      const std::vector<std::int64_t> tokens(64, 5);
      const sv::PrefillRequest request{0, tokens.size(), true, {}};
      driver.run(request, tokens);  // rows [0, 63) prefill, row 63 decodes
      const auto expected = routed(0, 63);
      expect(model.count_sizes.size() == 40 &&
                 std::all_of(model.count_sizes.begin(), model.count_sizes.end(), [](std::size_t n) { return n == 384; }),
             "colsplit: 384 counts per layer on rank " + std::to_string(rank));
      expect(firsts.size() == 40 && std::all_of(firsts.begin(), firsts.end(), [](std::uint32_t f) { return f == 0; }) &&
                 std::all_of(sizes.begin(), sizes.end(), [](std::size_t n) { return n == 384; }),
             "colsplit: the route observer sees first_owned 0 and 384 counts");
      expect(store.prefetched.size() == 40 &&
                 std::all_of(store.prefetched.begin(), store.prefetched.end(),
                             [&](const std::vector<std::uint32_t>& list) { return list == (whole_set ? all : expected); }),
             std::string("colsplit: ") + (whole_set ? "whole-set" : "on-demand") + " prefetch of both halves");
      expect(model.submitted.size() == 40 &&
                 std::all_of(model.submitted.begin(), model.submitted.end(),
                             [&](const std::vector<std::uint32_t>& list) { return list == expected; }),
             "colsplit: every routed Expert of both halves, ascending, per layer");
      // A tiny turn (span mode, 4 rows): one set per layer, the routed union.
      model.count_sizes.clear();
      const std::vector<std::int64_t> span_tokens(4, 6);
      const auto span = driver.run_span({model.position(), 4, false}, span_tokens);
      expect(span.valid_rows == 4 && store.sets.size() == 40, "colsplit: span sets");
      const auto span_union = routed(64, 68);
      for (const auto& set : store.sets) {
        auto sorted = set;
        std::sort(sorted.begin(), sorted.end());
        expect(sorted == span_union, "colsplit: a span set holds the routed union of both halves");
      }
      expect(std::all_of(model.count_sizes.begin(), model.count_sizes.end(), [](std::size_t n) { return n == 384; }),
             "colsplit: span route counts of 384");
    }
  }
}

}  // namespace

int main(int argc, char** argv) {
  const std::string group = argc == 1 ? "all" : argv[1];
  if (argc > 2 || (group != "all" && group != "equivalence-plain" && group != "equivalence-overlap" &&
                   group != "remaining" && group != "world4" && group != "subchunks")) {
    std::fprintf(stderr, "usage: %s [all|equivalence-plain|equivalence-overlap|remaining|world4|subchunks]\n",
                 argv[0]);
    return 1;
  }
  World world;
  try {
    if (group == "all" || group == "subchunks") {
      test_subchunks(world);
      World world4(4);
      test_subchunks(world4);
    }
    if (group == "all" || group == "equivalence-plain" || group == "equivalence-overlap")
      test_equivalence(world, group);
    if (group == "all" || group == "remaining") {
      test_mutations(world);
      test_abort(world);
      test_probe(world);
      const std::array<std::size_t, 4> widths{1, 3, 5, 8};
      test_spans(world, widths);
      test_span_windows(world, widths);
      test_session_checkpoints();
      test_adapters();
      test_colsplit_ownership(2);
    }
    if (group == "all" || group == "world4") {
      // TP4: four ranks, vocab quarters, EP4 owners of 96 / colsplit4, the
      // rank-ordered fold and gathers; verify spans of every DSpark width.
      World world4(4);
      test_equivalence(world4, "world4");
      test_abort(world4);
      test_probe(world4);
      const std::array<std::size_t, 7> widths{1, 2, 3, 4, 5, 6, 8};
      test_spans(world4, widths);
      test_span_windows(world4, widths);
      test_colsplit_ownership(4);
    }
  } catch (const std::exception& error) {
    std::fprintf(stderr, "FAIL: exception %s\n", error.what());
    return 1;
  }
  if (failures) {
    std::fprintf(stderr, "mirage_deepseek_v41_prefill_driver_test: %d failures\n", failures);
    return 1;
  }
  std::printf("mirage_deepseek_v41_prefill_driver_test: PASS\n");
  return 0;
}
