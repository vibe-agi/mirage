// Host test of the DeepSeek-V4.1 session-state layout (v41_session_state.hpp):
// the classification of every V4.1 Plan state buffer, the checkpoint and
// auxiliary-slot byte budgets, refusal of unknown buffers, and a round trip
// through v4st::SessionStates with Config::layout = layout_v41 (checkpoint,
// restore, auxiliary slot switch) on host memory.
#include "v41_session_state.hpp"
#include "prefill_checkpoints.hpp"
#include <array>
#include <limits>

#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace v4st = mirage::experiments::deepseek_v4_state;
namespace v41 = mirage::experiments::deepseek_v41_state;

int failures = 0;

void check(bool condition, const char* what) {
  if (!condition) {
    std::fprintf(stderr, "FAIL: %s\n", what);
    ++failures;
  }
}

template <typename F>
bool throws(F&& body) {
  try {
    body();
  } catch (const std::exception&) {
    return true;
  }
  return false;
}

// Host buffers for the V4.1 Plan's session state (deepseek_v41_plan.py).
struct Plan final {
  std::uint64_t max_positions{};
  std::vector<std::unique_ptr<std::vector<unsigned char>>> storage;
  std::vector<v4st::StateView> views;

  void add(std::string id, std::size_t rows, std::size_t row_bytes) {
    storage.push_back(std::make_unique<std::vector<unsigned char>>(rows * row_bytes));
    views.push_back({std::move(id), storage.back()->data(), rows * row_bytes, rows});
  }

  explicit Plan(std::uint64_t positions, std::size_t token_capacity = 1) : max_positions(positions) {
    add("state.engram.token_cache", positions, 8);
    for (int layer = 0; layer < 40; ++layer)
      add("state.layer." + std::to_string(layer) + ".window_kv", 128, 512 * 2);
    for (int layer : {2, 8, 14, 20}) {
      const std::size_t ratio = layer == 20 ? 1 : 2;
      const auto prefix = "state.layer." + std::to_string(layer);
      add(prefix + ".compressed_kv", positions / ratio, 512 * 2);
      add(prefix + ".index_k", positions / ratio, 128 * 2);
      if (ratio > 1) {
        add(prefix + ".compressor_kv_tail", 2, 512 * 4);
        add(prefix + ".compressor_score_tail", 2, 512 * 4);
      }
    }
    for (int layer : {2, 8, 14, 20, 24, 28, 32, 36})
      add("state.layer." + std::to_string(layer) + ".index_topk", token_capacity, 512 * 4);
    add("state.layer.20.candidates", token_capacity, positions);
  }
};

void classification_and_budgets() {
  const Plan plan(131072);
  const auto regions = v41::layout_v41(plan.views, 32768, plan.max_positions);
  check(regions.size() == plan.views.size(), "one region per buffer");
  std::size_t checkpoint = 0, aux = 0, windows = 0, tails = 0, appends = 0, scratch = 0;
  for (const auto& region : regions) {
    checkpoint += region.checkpoint_bytes;
    aux += region.aux_bytes;
    switch (region.role) {
      case v4st::Role::window: ++windows; check(region.layer >= 0 && region.checkpoint_bytes == 128 * 1024, "ring checkpoint"); break;
      case v4st::Role::tail: ++tails; check(region.ratio == 2 && region.layer >= 2, "ratio-2 tail"); break;
      case v4st::Role::append_only:
        ++appends;
        check(region.checkpoint_bytes == 0, "append-only rows are not checkpointed");
        check(region.ratio == (region.id.find(".20.") != std::string::npos || region.layer < 0 ? 1 : 2),
              "append-only ratio = max_positions / rows");
        break;
      case v4st::Role::scratch: ++scratch; check(region.checkpoint_bytes == 0 && region.aux_bytes == 0, "scratch"); break;
      default: check(false, "no unknown regions in V4.1");
    }
    check(region.checkpoint_bytes == 0 || region.layer >= 0, "checkpointed regions are layer-local");
  }
  check(windows == 40 && tails == 6 && appends == 9 && scratch == 9, "role counts");
  // 40 rings x 128 KiB + 6 tails x 4 KiB (design 3.6: about 5.3 MB)
  check(checkpoint == 5'267'456, "checkpoint bytes");
  // rings + tails + ceil(S / r) rows of compressed_kv, index_k and the token cache
  const std::size_t expected_aux = 5'242'880 + 24'576 + 3 * 16'384 * 1024 + 32'768 * 1024 +
                                   3 * 16'384 * 256 + 32'768 * 256 + 32'768 * 8;
  check(aux == expected_aux, "auxiliary prefix bytes");
  // Rule H per side slot at S = 131,072 (V11e default: the whole p131072
  // state) and the swap scratch (the largest single prefix: layer 20's
  // ratio-1 compressed_kv), which does not grow with the side slot count.
  std::size_t side = 0, largest = 0;
  for (const auto& region : v41::layout_v41(plan.views, 131072, plan.max_positions)) {
    side += region.aux_bytes;
    largest = std::max(largest, region.aux_bytes);
  }
  check(side == 5'242'880 + 24'576 + 131'072 * 3'208 && side == 425'746'432, "131,072-position side slot bytes");
  check(largest == 131'072 * 1024, "swap scratch at S = 131,072");
  const auto no_aux = v41::layout_v41(plan.views, 0, plan.max_positions);
  std::size_t aux0 = 0;
  for (const auto& region : no_aux) aux0 += region.aux_bytes;
  check(aux0 == 0, "no auxiliary slot, no prefix");
  // Fail closed on buffers without a classification or with foreign shapes.
  auto unknown = plan.views;
  unknown.push_back({"state.layer.3.mystery", plan.views[0].device, 64, 1});
  check(throws([&] { static_cast<void>(v41::layout_v41(unknown, 0, plan.max_positions)); }), "unknown buffer refused");
  auto ring = plan.views;
  ring[1].rows = 64;
  ring[1].bytes = 64 * 1024;
  check(throws([&] { static_cast<void>(v41::layout_v41(ring, 0, plan.max_positions)); }), "ring shape refused");
  check(throws([&] { static_cast<void>(v41::layout_v41(plan.views, 0, plan.max_positions / 2)); }),
        "append-only rows must match max_positions");
  check(v41::parse_state_name("layers.3.state.layer.14.index_k").layer == 14, "layer parse");
  check(v41::parse_state_name("state.engram.token_cache").name == "engram.token_cache", "global parse");
}

// ModelSession stand-in over the Plan's host buffers.
class Port final : public v4st::SessionPort {
 public:
  explicit Port(Plan& plan) : plan_(plan) {}
  std::uint64_t position() const override { return position_; }
  std::uint64_t max_positions() const override { return plan_.max_positions; }
  bool poisoned() const override { return false; }
  void set_position(std::uint64_t position) override { position_ = position; }
  void reset() override {
    for (auto& buffer : plan_.storage) std::fill(buffer->begin(), buffer->end(), 0);
    position_ = 0;
  }
  std::vector<v4st::StateView> states() const override { return plan_.views; }

 private:
  Plan& plan_;
  std::uint64_t position_{};
};

unsigned char* bytes_of(Plan& plan, const std::string& id) {
  for (std::size_t index = 0; index < plan.views.size(); ++index)
    if (plan.views[index].id == id) return plan.storage[index]->data();
  return nullptr;
}

void store_round_trip() {
  Plan plan(4096, 4);
  Port port(plan);
  v4st::DeviceOps ops{
      [](std::size_t bytes) { return static_cast<void*>(new unsigned char[bytes]()); },
      [](void* buffer) { delete[] static_cast<unsigned char*>(buffer); },
      [](void* target, const void* source, std::size_t bytes) { std::memmove(target, source, bytes); },
      [](void* target, std::size_t bytes) { std::memset(target, 0, bytes); },
      [] {}};
  v4st::Config config;
  config.aux_positions = 1024;
  config.checkpoints = 4;
  config.aux_checkpoints = 2;
  config.interval = 0;
  config.layout = v41::layout_v41;
  v4st::SessionStates states(port, ops, config);
  check(states.checkpoint_bytes() == 5'267'456, "store checkpoint size");
  check(!states.resident() && throws([&] { (void)states.generation(0); }), "legacy generation is unavailable");
  auto* ring = bytes_of(plan, "state.layer.21.window_kv");
  auto* tail = bytes_of(plan, "state.layer.8.compressor_kv_tail");
  auto* kv = bytes_of(plan, "state.layer.20.compressed_kv");
  auto* topk = bytes_of(plan, "state.layer.24.index_topk");
  // State of 301 tokens (odd: the ratio-2 tails hold an open group).
  std::memset(ring, 0x11, 128 * 1024);
  std::memset(tail, 0x22, 2 * 2048);
  std::memset(kv, 0x33, 301 * 1024);
  port.set_position(301);
  states.checkpoint(v4st::CheckpointKind::turn);
  // Continue to 400 tokens, then roll back to the checkpoint.
  std::memset(ring, 0x44, 128 * 1024);
  std::memset(tail, 0x55, 2 * 2048);
  std::memset(kv + 301 * 1024, 0x66, 99 * 1024);
  std::memset(topk, 0x77, 4 * 2048);
  port.set_position(400);
  check(states.best(0, 350) == 301, "best checkpoint below 350");
  states.restore(301);
  check(port.position() == 301, "restored position");
  check(ring[0] == 0x11 && ring[128 * 1024 - 1] == 0x11, "ring restored");
  check(tail[0] == 0x22, "tail restored at an odd position");
  check(kv[0] == 0x33 && kv[301 * 1024] == 0x66, "append-only rows stay (dead above the position)");
  check(topk[0] == 0x77, "scratch is never copied");
  // The auxiliary slot swaps the prefixes positions < 1024 touch and nothing else.
  std::memset(kv + 2000 * 1024, 0x5a, 1024);  // beyond the auxiliary prefix (row 2000 of 4096)
  states.select(1);
  check(port.position() == 0 && ring[0] == 0 && kv[0] == 0, "auxiliary slot starts empty");
  check(kv[2000 * 1024] == 0x5a && topk[0] == 0x77, "main rows beyond the prefix and scratch stay in place");
  std::memset(ring, 0x99, 128 * 1024);
  port.set_position(17);
  states.select(0);
  check(port.position() == 301 && ring[0] == 0x11 && kv[0] == 0x33, "main slot back intact");
  states.select(1);
  check(port.position() == 17 && ring[0] == 0x99, "auxiliary slot back intact");
  states.select(0);
}

// The legacy prefix-swapping store uses the same checkpoint transaction rules
// as the resident bank.  An unfinished layer-major capture must never cross a
// slot boundary or be restored as if it were complete.
void open_checkpoint_blocks_legacy_switch_and_restore() {
  Plan plan(4096, 4);
  Port port(plan);
  v4st::DeviceOps ops{
      [](std::size_t bytes) { return static_cast<void*>(new unsigned char[bytes]()); },
      [](void* buffer) { delete[] static_cast<unsigned char*>(buffer); },
      [](void* target, const void* source, std::size_t bytes) { std::memmove(target, source, bytes); },
      [](void* target, std::size_t bytes) { std::memset(target, 0, bytes); },
      [] {}};
  v4st::Config config;
  config.aux_positions = 1024;
  config.side_slots = 1;
  config.checkpoints = 2;
  config.aux_checkpoints = 1;
  config.interval = 0;
  config.layout = v41::layout_v41;
  v4st::SessionStates states(port, ops, config);
  mirage::experiments::deepseek_v41::serve::SessionCheckpoints adapter(states, 40);

  port.set_position(301);
  adapter.open(301, 1);
  check(throws([&] { states.select(1); }), "legacy open checkpoint blocks slot switch");
  check(throws([&] { states.restore(0); }), "legacy open checkpoint blocks restore");
  check(states.active() == 0 && states.open_checkpoints() == 1,
        "legacy open checkpoint ownership remains active");
  adapter.discard();
  states.select(1);
  check(states.active() == 1 && states.open_checkpoints() == 0,
        "legacy switch resumes after explicit discard");
}

// Three side slots on the V4.1 layout: each keeps its own prefix bytes across
// switches in any order, main's rows beyond S never move, and the store
// reserves one prefix backup per side slot plus one swap scratch.
void side_slots_round_trip() {
  Plan plan(4096, 4);
  Port port(plan);
  v4st::DeviceOps ops{
      [](std::size_t bytes) { return static_cast<void*>(new unsigned char[bytes]()); },
      [](void* buffer) { delete[] static_cast<unsigned char*>(buffer); },
      [](void* target, const void* source, std::size_t bytes) { std::memmove(target, source, bytes); },
      [](void* target, std::size_t bytes) { std::memset(target, 0, bytes); },
      [] {}};
  v4st::Config config;
  config.aux_positions = 1024;
  config.side_slots = 3;
  config.checkpoints = 4;
  config.aux_checkpoints = 2;
  config.interval = 0;
  config.layout = v41::layout_v41;
  v4st::SessionStates states(port, ops, config);
  check(states.slot_count() == 4 && states.side_slots() == 3 && states.capacity(3) == 1024, "side slots");
  // (>=: checkpoint buffers count too once they are reserved at construction)
  check(states.reserved_bytes() >= 3 * states.aux_bytes() + states.scratch_bytes(), "one backup per side slot");
  auto* ring = bytes_of(plan, "state.layer.21.window_kv");
  auto* kv = bytes_of(plan, "state.layer.20.compressed_kv");
  auto* cache = bytes_of(plan, "state.engram.token_cache");
  const auto fill = [&](unsigned char value, std::uint64_t position) {
    std::memset(ring, value, 128 * 1024);
    std::memset(kv, value, position * 1024);
    std::memset(cache, value, position * 8);
    port.set_position(position);
  };
  const auto holds = [&](unsigned char value, std::uint64_t position) {
    return port.position() == position && ring[0] == value && ring[128 * 1024 - 1] == value &&
           (position == 0 || (kv[(position - 1) * 1024] == value && cache[(position - 1) * 8] == value));
  };
  fill(0x10, 3000);  // main beyond S
  std::memset(kv + 2000 * 1024, 0x5a, 1024);
  const std::uint64_t positions[] = {3000, 100, 600, 1024};
  for (std::size_t slot = 1; slot < 4; ++slot) {
    states.select(slot);
    check(holds(0, 0), "a fresh side slot starts empty");
    fill(static_cast<unsigned char>(0x10 + slot), positions[slot]);
  }
  for (const std::size_t slot : {2U, 0U, 3U, 1U, 3U, 2U, 0U, 1U}) {
    states.select(slot);
    const auto expected = static_cast<unsigned char>(0x10 + slot);
    check(holds(expected, positions[slot]), "a slot's bytes after switches in any order");
    check(kv[2000 * 1024] == 0x5a, "main rows beyond S stay in place");
  }
  check(states.swaps() == 11, "one swap per switch");
}

// A fork copies the source's prefix and its checkpoint's rings and tails: at an
// odd position the ratio-2 tails come from the checkpoint; append-only rows
// below the position are the source's, rows above it are the source's dead
// continuation; the source and the main slot keep their bytes.
void fork_bytes() {
  Plan plan(4096, 4);
  Port port(plan);
  v4st::DeviceOps ops{
      [](std::size_t bytes) { return static_cast<void*>(new unsigned char[bytes]()); },
      [](void* buffer) { delete[] static_cast<unsigned char*>(buffer); },
      [](void* target, const void* source, std::size_t bytes) { std::memmove(target, source, bytes); },
      [](void* target, std::size_t bytes) { std::memset(target, 0, bytes); },
      [] {}};
  v4st::Config config;
  config.aux_positions = 1024;
  config.side_slots = 3;
  config.checkpoints = 4;
  config.aux_checkpoints = 2;
  config.interval = 0;
  config.layout = v41::layout_v41;
  v4st::SessionStates states(port, ops, config);
  auto* ring = bytes_of(plan, "state.layer.21.window_kv");
  auto* tail = bytes_of(plan, "state.layer.8.compressor_kv_tail");
  auto* kv = bytes_of(plan, "state.layer.20.compressed_kv");
  const auto set = [&](unsigned char r, unsigned char t, std::uint64_t from, std::uint64_t to, unsigned char k) {
    std::memset(ring, r, 128 * 1024);
    std::memset(tail, t, 2 * 2048);
    std::memset(kv + from * 1024, k, (to - from) * 1024);
    port.set_position(to);
  };
  states.select(1);
  set(0x11, 0x22, 0, 301, 0x33);
  states.checkpoint(v4st::CheckpointKind::shared_prefix);
  set(0x44, 0x55, 301, 400, 0x66);
  states.select(0);
  set(0x77, 0x78, 0, 900, 0x79);
  std::memset(kv + 2000 * 1024, 0x5a, 1024);  // main beyond S
  states.fork(2, 1, 301);
  check(states.active() == 2 && port.position() == 301 && states.forks() == 1, "fork position");
  check(ring[0] == 0x11 && tail[0] == 0x22, "rings and the odd-position tails come from the checkpoint");
  check(kv[0] == 0x33 && kv[300 * 1024] == 0x33 && kv[301 * 1024] == 0x66, "append-only rows are the source's");
  check(kv[2000 * 1024] == 0x5a, "main rows beyond S stay in place");
  states.select(1);
  check(port.position() == 400 && ring[0] == 0x44 && tail[0] == 0x55 && kv[0] == 0x33 && kv[399 * 1024] == 0x66,
        "the source keeps its bytes");
  states.select(0);
  check(port.position() == 900 && ring[0] == 0x77 && kv[0] == 0x79 && kv[2000 * 1024] == 0x5a,
        "main keeps its bytes");
}


// A real small-capacity state bank; only scratch views alias across states.
class ResidentPort final : public v4st::SessionPort, public v4st::ResidentStatePort {
 public:
  std::vector<std::unique_ptr<Plan>> plans;
  std::vector<v4st::ResidentStateSnapshot> snapshots;
  std::size_t selected{};
  mutable std::size_t view_requests{};
  bool poison{}, fail_bind{}, fail_reset{};
  explicit ResidentPort(std::size_t count) {
    for (std::size_t slot = 0; slot < count; ++slot) {
      plans.push_back(std::make_unique<Plan>(4096, 4));
      snapshots.push_back({1, 0, 4096});
      const auto regions = v41::layout_v41(plans.back()->views, 0, 4096);
      for (std::size_t i = 0; i < regions.size(); ++i)
        if (slot && regions[i].role == v4st::Role::scratch) {
          plans.back()->views[i].device = plans[0]->views[i].device;
          plans.back()->storage[i].reset();
        }
    }
  }
  std::size_t count() const noexcept override { return plans.size(); }
  std::size_t active() const noexcept override { return selected; }
  v4st::ResidentStateSnapshot snapshot(std::size_t slot) const override { return snapshots.at(slot); }
  std::vector<v4st::StateView> states(std::size_t slot) const override { ++view_requests; return plans.at(slot)->views; }
  std::vector<v4st::StateView> states() const override { return states(selected); }
  std::uint64_t position() const override { return snapshots[selected].position; }
  std::uint64_t max_positions() const override { return 4096; }
  bool poisoned() const override { return poison; }
  void set_position(std::uint64_t p) override { snapshots[selected].position = p; }
  void bind(std::size_t slot, std::uint64_t generation) override {
    if (fail_bind || snapshots.at(slot).generation != generation) throw std::runtime_error("bind failed");
    selected = slot;
  }
  void reset() override {
    if (fail_reset) throw std::runtime_error("reset failed");
    for (const auto& region : v41::layout_v41(states(), 0, 4096))
      std::memset(region.device, 0, region.bytes);
    ++snapshots[selected].generation;
    snapshots[selected].position = 0;
    poison = false;
  }
  void fill(unsigned char value, std::uint64_t p) {
    for (const auto& region : v41::layout_v41(states(), 0, 4096))
      if (region.role != v4st::Role::scratch) std::memset(region.device, value, region.bytes);
    set_position(p);
  }
};
struct CountingOps {
  struct Copy { void* target; const void* source; std::size_t bytes; };
  std::size_t allocations{}, releases{}, copies{}, zeros{}, fences{}, live_bytes{};
  std::size_t fail_allocate{}, fail_copy{}, fail_fence{};
  std::vector<Copy> ranges;
  std::map<void*, std::size_t> held;
  auto counts() const { return std::array{allocations, copies, zeros, fences}; }
  v4st::DeviceOps ops() {
    return {
      [&](std::size_t n) -> void* {
        if (++allocations == fail_allocate) throw std::runtime_error("allocate failed");
        auto* p = new unsigned char[n](); held[p] = n; live_bytes += n; return p;
      },
      [&](void* p) { ++releases; live_bytes -= held.at(p); held.erase(p); delete[] static_cast<unsigned char*>(p); },
      [&](void* dst, const void* src, std::size_t n) {
        if (++copies == fail_copy) throw std::runtime_error("copy failed");
        ranges.push_back({dst, src, n}); std::memmove(dst, src, n);
      },
      [&](void* dst, std::size_t n) { ++zeros; std::memset(dst, 0, n); },
      [&] { if (++fences == fail_fence) throw std::runtime_error("fence failed"); }};
  }
};
v4st::Config resident_config() {
  v4st::Config c;
  c.side_slots = 0; c.checkpoints = 3; c.aux_checkpoints = 2;
  c.interval = 0; c.layout = v41::layout_v41;
  return c;
}
void resident_selection_preserves_histories() {
  for (auto count : {1U, 2U, 3U, 4U, 5U, 6U, 7U, 8U}) {
    ResidentPort port(count); CountingOps ops;
    v4st::SessionStates states(port, ops.ops(), resident_config(), &port);
    mirage::experiments::deepseek_v41::serve::SessionCheckpoints adapter(states, 40);
    check(states.resident() && states.slot_count() == count, "resident slot count");
    check(states.aux_bytes() == 0 && states.scratch_bytes() == 0 && states.swaps() == 0, "resident has no swap allocation");
    check(states.reserved_bytes() == count * 3 * 5'267'456, "exact resident checkpoint payload");
    for (std::size_t slot = 0; slot < count; ++slot) {
      const auto before = ops.counts(); const auto views = port.view_requests;
      states.select(slot);
      check(before == ops.counts() && port.view_requests == views, "ordinary selection issues no DeviceOps or layout fetches");
      check(states.regions()[0].device == port.plans[slot]->views[0].device, "regions follow selected state");
      port.fill(0x11 + slot, 301);
      adapter.open(301, 1);
      for (unsigned layer = 0; layer < 40; ++layer) adapter.capture(301, layer);
      adapter.close(301);
      port.fill(0x51 + slot, 400);
    }
    for (std::size_t slot = 0; slot < count; ++slot) {
      const auto before = ops.counts(); states.select(slot);
      check(before == ops.counts() && port.position() == 400, "committed position preserved without copies");
      states.restore(301);
      for (const auto& r : states.regions()) {
        const auto b = *static_cast<unsigned char*>(r.device);
        if (r.role == v4st::Role::window || r.role == v4st::Role::tail)
          check(b == 0x11 + slot, "adapter captures selected rings and tails");
        if (r.role == v4st::Role::append_only) check(b == 0x51 + slot, "rollback keeps own append rows");
      }
    }
  }
}
void resident_reset_isolated() {
  ResidentPort port(8); CountingOps ops;
  v4st::SessionStates states(port, ops.ops(), resident_config(), &port);
  for (std::size_t i = 0; i < 8; ++i) { states.select(i); port.fill(0x31 + i, 301); states.checkpoint(v4st::CheckpointKind::turn); }
  states.reset(7, true);
  check(states.generation(7) == 2 && port.position() == 0 && states.checkpoints(7).empty(), "reset replaces only target generation and checkpoints");
  for (auto i : {0U, 1U, 2U, 3U, 4U, 5U, 6U}) {
    states.select(i);
    check(port.position() == 301 && states.generation(i) == 1 && states.best(i, 301) == 301, "other state ownership survives full reset");
    check(*static_cast<unsigned char*>(states.regions()[0].device) == 0x31 + i, "other resident bytes survive full reset");
  }
  port.poison = true;
  check(throws([&] { states.reset(0, true); }) && states.active() == 6, "poisoned lane cannot reset inactive history");
  states.reset(6, true);
  check(!port.poison && states.generation(6) == 2, "poisoned active history can reset");
}
void resident_open_checkpoint_blocks_switch() {
  ResidentPort port(2); CountingOps ops;
  v4st::SessionStates states(port, ops.ops(), resident_config(), &port);
  states.open(301, v4st::CheckpointKind::turn);
  check(throws([&] { states.select(1); }) && throws([&] { states.reset(0, true); }) &&
        throws([&] { states.fork(1, 0, 0); }), "open checkpoint blocks selection reset fork");
  check(states.active() == 0 && states.open_checkpoints() == 1 && states.generation(0) == 1, "open ownership unchanged");
  states.discard_open(); states.select(1);
}
void resident_bad_binding_is_atomic() {
  ResidentPort port(2); CountingOps ops;
  v4st::SessionStates states(port, ops.ops(), resident_config(), &port);
  port.fill(0x42, 301); states.checkpoint(v4st::CheckpointKind::turn);
  port.fail_bind = true;
  check(throws([&] { states.select(1); }), "failed bind rejects switch");
  check(states.active() == 0 && port.active() == 0 && states.best(0, 301) == 301, "failed bind preserves active checkpoint ownership");
  check(states.regions()[0].device == port.plans[0]->views[0].device, "failed bind preserves region table");
}


void resident_fork_copies_valid_rows() {
  for (auto position : {301U, 302U}) for (auto active : {0U, 1U, 6U, 7U}) {
    ResidentPort port(8); CountingOps ops;
    v4st::SessionStates states(port, ops.ops(), resident_config(), &port);
    for (auto slot : {0U, 1U, 2U, 3U, 4U, 5U, 6U, 7U}) {
      states.select(slot); port.fill(0x10 + slot, position);
      states.checkpoint(v4st::CheckpointKind::shared_prefix);
      // Append rows below the checkpoint remain valid; future rows are poison.
      for (const auto& r : states.regions()) {
        auto* bytes = static_cast<unsigned char*>(r.device);
        if (r.role == v4st::Role::append_only) {
          const auto valid = position / r.ratio * r.row_bytes;
          std::memset(bytes + valid, 0xee, r.bytes - valid);
        } else if (r.role != v4st::Role::scratch) std::memset(bytes, 0x70 + slot, r.bytes);
        else std::memset(bytes, 0xab, r.bytes);
      }
      port.set_position(400);
    }
    // Independently restore the source for a byte oracle, then resume its live rings.
    states.select(0); states.restore(position);
    std::vector<std::vector<unsigned char>> expected;
    for (const auto& r : states.regions()) {
      const auto* b = static_cast<const unsigned char*>(r.device);
      expected.emplace_back(b, b + r.bytes);
      if (r.role == v4st::Role::window || r.role == v4st::Role::tail) std::memset(r.device, 0x70, r.bytes);
    }
    port.set_position(400);
    states.select(active);
    std::vector<std::vector<unsigned char>> inactive_bytes;
    for (auto slot : {0U, 1U, 2U, 3U, 4U, 5U, 6U})
      for (const auto& r : v41::layout_v41(port.plans[slot]->views, 0, 4096))
        if (r.role != v4st::Role::scratch) {
          const auto* b = static_cast<const unsigned char*>(r.device);
          inactive_bytes.emplace_back(b, b + r.bytes);
        }
    const auto allocations = ops.allocations; ops.ranges.clear();
    states.fork(7, 0, position);
    check(states.active() == 7 && port.position() == position && states.generation(7) == 2 && states.forks() == 1,
          "resident fork publishes target position and generation");
    check(states.checkpoints(7) == std::vector<std::uint64_t>{position} && states.best(0, position) == position,
          "resident fork retains independent checkpoint");
    check(ops.allocations == allocations, "fork uses preallocated pool");
    std::size_t saved = 0;
    for (auto slot : {0U, 1U, 2U, 3U, 4U, 5U, 6U})
      for (const auto& r : v41::layout_v41(port.plans[slot]->views, 0, 4096))
        if (r.role != v4st::Role::scratch)
          check(std::memcmp(r.device, inactive_bytes[saved++].data(), r.bytes) == 0,
                "fork preserves every byte of all inactive persistent regions");
    std::size_t append_bytes = 0, restored_bytes = 0, actual_bytes = 0;
    for (std::size_t i = 0; i < states.regions().size(); ++i) {
      const auto& r = states.regions()[i];
      const auto* b = static_cast<const unsigned char*>(r.device);
      if (r.role == v4st::Role::scratch) {
        check(std::all_of(b, b + r.bytes, [](auto v) { return v == 0; }), "target reset may clear shared scratch");
        for (const auto& copy : ops.ranges)
          check(copy.target != r.device && copy.source != r.device, "fork never copies shared scratch");
        continue;
      }
      const bool skipped = r.role == v4st::Role::tail && position % 2 == 0;
      const auto valid = r.role == v4st::Role::append_only ? position / r.ratio * r.row_bytes : skipped ? 0 : r.bytes;
      if (valid) check(std::memcmp(b, expected[i].data(), valid) == 0, "fork equals isolated restored source valid bytes");
      check(std::all_of(b + valid, b + r.bytes, [](auto v) { return v == 0; }), "fork leaves unused rows and skipped tails reset");
      if (r.role == v4st::Role::append_only) append_bytes += valid; else restored_bytes += valid;
      std::size_t copied = 0;
      for (const auto& copy : ops.ranges) if (copy.target == r.device) { copied += copy.bytes; check(copy.bytes == valid, "copy stops at exact valid prefix"); }
      check(copied == valid, "each required region copied exactly once");
    }
    for (const auto& copy : ops.ranges) actual_bytes += copy.bytes;
    check(actual_bytes == append_bytes + restored_bytes + states.checkpoint_bytes(), "exact fork copy payload");
    states.select(0);
    check(port.position() == 400 && states.generation(0) == 1, "fork preserves source position generation");
    for (const auto& r : states.regions())
      if (r.role == v4st::Role::window || r.role == v4st::Role::tail)
        check(*static_cast<unsigned char*>(r.device) == 0x70, "fork preserves source live rings tails");
    states.select(2);
    check(port.position() == 400 && states.best(2, position) == position && states.generation(2) == 1,
          "fork preserves third state ownership");
    check(*static_cast<unsigned char*>(states.regions()[0].device) == 0x12, "fork preserves third state bytes");
    states.select(7); port.fill(0x99, 350); states.restore(position);
    check(*static_cast<unsigned char*>(states.regions()[1].device) == 0x10, "fork checkpoint can restore target");
  }
}
void resident_admission_failures() {
  for (unsigned mode = 0; mode < 21; ++mode) {
    ResidentPort port(2); CountingOps ops; auto config = resident_config();
    std::vector<unsigned char> unshared_scratch(16384);
    switch (mode) {
      case 0: port.plans.clear(); port.snapshots.clear(); break;
      case 1: port.selected = 1; break;
      case 2: port.snapshots[1].generation = 0; break;
      case 3: port.snapshots[1].position = 1; break;
      case 4: port.snapshots[1].max_positions = 2048; break;
      case 5: config.side_slots = 1; break;
      case 6: config.aux_positions = 1024; break;
      case 7: std::swap(port.plans[1]->views[1], port.plans[1]->views[2]); break;
      case 8: port.plans[1]->views[1].rows /= 2; break;
      case 9: port.plans[1]->views[0].device = port.plans[0]->views[0].device; break;
      case 10: port.plans[1]->views[1].device = static_cast<unsigned char*>(port.plans[1]->views[0].device) + 1; break;
      case 11: port.plans[1]->views[0].device = reinterpret_cast<void*>(std::numeric_limits<std::uintptr_t>::max() - 16); break;
      case 12: port.plans[1]->views.back().device = unshared_scratch.data(); break;
      case 13: port.plans[1]->views.pop_back(); break;
      case 14: config.checkpoints = std::numeric_limits<std::size_t>::max(); break;
      default:
        config.layout = [&, mode](const auto& views, auto aux, auto capacity) {
          auto r = v41::layout_v41(views, aux, capacity);
          if (mode == 15) r[0].role = v4st::Role::unknown;
          if (mode == 16 && views[0].device == port.plans[1]->views[0].device) r[0].ratio = 2;
          if (mode == 17 && views[0].device == port.plans[1]->views[0].device) r[1].layer = 2;
          if (mode == 18 && views[0].device == port.plans[1]->views[0].device) r[1].role = v4st::Role::tail;
          if (mode == 19) r.back().checkpoint_bytes = 1;
          if (mode == 20) r[1].checkpoint_bytes -= r[1].row_bytes;
          return r;
        };
    }
    check(throws([&] { v4st::SessionStates states(port, ops.ops(), config, &port); }), "bad resident admission rejected");
    check(ops.allocations == 0, "geometry validation precedes device allocation");
  }
  for (std::size_t failure = 1; failure <= 5; ++failure) {
    ResidentPort port(2); CountingOps ops; ops.fail_allocate = failure;
    check(throws([&] { v4st::SessionStates states(port, ops.ops(), resident_config(), &port); }), "each checkpoint allocation can fail");
    check(ops.held.empty() && ops.live_bytes == 0 && ops.releases == failure - 1, "constructor failure cleans all prior allocations");
  }
}
void resident_stale_and_reset_failures() {
  for (unsigned mode = 0; mode < 4; ++mode) {
    ResidentPort port(2); CountingOps ops;
    v4st::SessionStates states(port, ops.ops(), resident_config(), &port);
    port.fill(0x22, 301); states.checkpoint(v4st::CheckpointKind::turn);
    if (mode == 0) ++port.snapshots[0].generation;
    if (mode == 1) port.selected = 1;
    if (mode < 2) {
      const auto before = ops.counts();
      check(throws([&] { (void)states.regions(); }) && throws([&] { states.restore(301); }) &&
            throws([&] { states.open(302, v4st::CheckpointKind::turn); }) &&
            throws([&] { states.capture(301, {}); }) && throws([&] { states.close(301); }) &&
            throws([&] { states.checkpoint(v4st::CheckpointKind::turn); }), "stale active binding fails all region consumers closed");
      check(before == ops.counts(), "stale binding causes no device operations");
    } else {
      if (mode == 2) ++port.snapshots[1].generation;
      else port.snapshots[1].position = 1;
      check(throws([&] { states.select(1); }) && states.active() == 0, "stale inactive generation or position rejected");
    }
  }
  ResidentPort port(2); CountingOps ops;
  v4st::SessionStates states(port, ops.ops(), resident_config(), &port);
  port.fill(0x22, 301); states.checkpoint(v4st::CheckpointKind::turn);
  states.select(1); port.fill(0x33, 301); states.checkpoint(v4st::CheckpointKind::turn);
  port.fail_reset = true;
  check(throws([&] { states.reset(1, true); }) && states.lost(1) && states.checkpoints(1).empty(), "failed reset invalidates target ownership");
  check(states.best(0, 301) == 301, "failed reset preserves source checkpoint");
  port.fail_reset = false; states.reset(1, true);
  check(!states.lost(1) && states.generation(1) == 2, "reset recovers lost target");
}
void resident_fork_failures() {
  // 9 append copies + 40 windows + 6 odd tails + checkpoint copy = 56.
  for (std::size_t failure = 1; failure <= 57; ++failure) {
    ResidentPort port(2); CountingOps ops;
    {
      v4st::SessionStates states(port, ops.ops(), resident_config(), &port);
      port.fill(0x22, 301); states.checkpoint(v4st::CheckpointKind::turn);
      const auto source = states.checkpoint_buffer(0, 301);
      const auto fences = ops.fences;
      if (failure <= 56) ops.fail_copy = ops.copies + failure;
      else ops.fail_fence = ops.fences + 1;
      check(throws([&] { states.fork(1, 0, 301); }), "every explicit fork copy and fence failure propagates");
      check(states.lost(1) && states.checkpoints(1).empty() && states.forks() == 0 && port.position() == 0,
            "failed fork never publishes target checkpoint or position");
      check(ops.fences > fences && states.checkpoint_buffer(0, 301) == source && states.generation(0) == 1,
            "failed fork drains work and preserves source checkpoint");
      check(states.reserved_bytes() == ops.live_bytes, "failed fork returns unpublished pool buffer");
      check(throws([&] { states.select(1); }), "failed fork target cannot be selected for work");
      check(throws([&] { (void)states.regions(); }) &&
            throws([&] { states.open(302, v4st::CheckpointKind::turn); }), "lost target cannot expose history or accept checkpoints");
    }
    check(ops.held.empty() && ops.live_bytes == 0, "failed fork has no leaked allocation");
  }
}


void resident_checkpoint_pool_and_zero_limit() {
  ResidentPort port(2); CountingOps ops;
  {
    auto config = resident_config(); config.checkpoints = 0;
    v4st::SessionStates states(port, ops.ops(), config, &port);
    check(states.reserved_bytes() == 0 && ops.allocations == 0 && states.checkpoint_limit(1) == 0,
          "zero main checkpoint limit disables all allocations");
    states.select(1); port.fill(0x11, 301);
    check(throws([&] { states.checkpoint(v4st::CheckpointKind::turn); }) &&
          throws([&] { states.fork(0, 1, 0); }), "disabled checkpoint pool rejects checkpoint and fork");
    states.reset(1, false);
  }
  // Failed ordinary capture also returns its unpublished buffer to the bounded pool.
  port.selected = 0;
  {
    v4st::SessionStates states(port, ops.ops(), resident_config(), &port);
    port.fill(0x22, 301);
    ops.fail_copy = ops.copies + 1;
    check(throws([&] { states.checkpoint(v4st::CheckpointKind::turn); }) && states.checkpoints(0).empty(),
          "failed checkpoint remains unpublished");
    ops.fail_copy = 0;
    for (auto position : {301U, 303U, 305U, 307U}) {
      port.set_position(position); states.checkpoint(v4st::CheckpointKind::turn);
    }
    check(ops.allocations == 6 && states.checkpoints(0).size() == 3, "failed capture and eviction reuse bounded pool");
    const auto source_generation = states.generation(0);
    states.fork(1, 0, 0);
    check(port.position() == 0 && states.checkpoints(1).empty() && states.generation(0) == source_generation,
          "zero-position fork resets only target");
  }
  check(ops.held.empty(), "checkpoint pool allocations released exactly once");
}


void resident_single_checkpoint_replacement() {
  // Ordinary capture, layer-major capture, and ordinary continuation after fork.
  for (unsigned mode = 0; mode < 3; ++mode) {
    ResidentPort port(2); CountingOps ops;
    {
      auto config = resident_config(); config.checkpoints = config.aux_checkpoints = 1;
      v4st::SessionStates states(port, ops.ops(), config, &port);
      mirage::experiments::deepseek_v41::serve::SessionCheckpoints adapter(states, 40);
      for (auto slot : {0U, 1U}) {
        states.select(slot); port.fill(0x21 + slot, 301);
        states.checkpoint(v4st::CheckpointKind::shared_prefix);
      }
      states.select(0);
      if (mode == 2) states.fork(1, 0, 301);
      const auto active = states.active();
      const auto inactive = 1 - active;
      const auto inactive_generation = states.generation(inactive);
      const auto* inactive_checkpoint = states.checkpoint_buffer(inactive, 301);
      std::vector<std::vector<unsigned char>> inactive_bytes;
      const auto inactive_regions = v41::layout_v41(port.plans[inactive]->views, 0, 4096);
      for (const auto& r : inactive_regions) {
        const auto* b = static_cast<const unsigned char*>(r.device);
        inactive_bytes.emplace_back(b, b + r.bytes);
      }
      const auto allocations = ops.allocations;
      check(allocations == 2 && states.reserved_bytes() == 2 * 5'267'456,
            "single-checkpoint states allocate one buffer each");
      for (auto position : {303U, 305U, 307U}) {
        const auto value = static_cast<unsigned char>(position - 256);
        port.fill(value, position);
        const auto failed = throws([&] {
          if (mode == 1) {
            adapter.open(position, 1);
            for (unsigned layer = 0; layer < 40; ++layer) adapter.capture(position, layer);
            adapter.close(position);
          } else {
            states.checkpoint(v4st::CheckpointKind::turn);
          }
        });
        check(!failed, mode == 0 ? "limit one permits repeated ordinary capture" :
                       mode == 1 ? "limit one permits repeated layer-major capture" :
                                   "limit one permits continued capture after fork");
        if (failed) break;
        check(states.checkpoints(active) == std::vector<std::uint64_t>{position} &&
              states.best(active, position - 1) == 0 && states.open_checkpoints() == 0,
              "sole checkpoint replaced by newest published capture");
        port.fill(0xcc, position + 1);
        states.restore(position);
        check(port.position() == position, "limit-one rollback restores newest position");
        for (const auto& r : states.regions())
          if (r.role == v4st::Role::window || r.role == v4st::Role::tail) {
            const auto* b = static_cast<const unsigned char*>(r.device);
            check(std::all_of(b, b + r.bytes, [&](auto v) { return v == value; }),
                  "limit-one rollback restores exact newest rings and tails");
          }
        check(ops.allocations == allocations && states.reserved_bytes() == ops.live_bytes,
              "single-checkpoint replacement reuses bounded allocation");
        check(states.generation(inactive) == inactive_generation && port.snapshots[inactive].position == 301 &&
              states.checkpoint_buffer(inactive, 301) == inactive_checkpoint &&
              states.checkpoints(inactive) == std::vector<std::uint64_t>{301},
              "single-checkpoint replacement preserves inactive ownership");
        for (std::size_t i = 0; i < inactive_regions.size(); ++i)
          if (inactive_regions[i].role != v4st::Role::scratch)
            check(std::memcmp(inactive_regions[i].device, inactive_bytes[i].data(), inactive_regions[i].bytes) == 0,
                  "single-checkpoint replacement preserves every inactive persistent byte");
      }
    }
    check(ops.held.empty(), "single-checkpoint replacement releases all pool allocations");
  }
}


void resident_open_checkpoint_blocks_restore() {
  for (auto position : {0U, 301U}) for (bool complete : {false, true}) {
    ResidentPort port(2); CountingOps ops;
    v4st::SessionStates states(port, ops.ops(), resident_config(), &port);
    mirage::experiments::deepseek_v41::serve::SessionCheckpoints adapter(states, 40);
    states.select(1); port.fill(0x33, 299); states.checkpoint(v4st::CheckpointKind::turn);
    states.select(0); port.fill(0x11, 301); states.checkpoint(v4st::CheckpointKind::turn);
    port.fill(0x77, 351);
    adapter.open(351, 1); adapter.capture(351, 0);
    const auto counts = ops.counts();
    const auto releases = ops.releases;
    const auto checkpoints_taken = states.checkpoints_taken();
    const auto restores = states.restores();
    const auto snapshots = port.snapshots;
    const auto* active_checkpoint = states.checkpoint_buffer(0, 301);
    const auto* inactive_checkpoint = states.checkpoint_buffer(1, 299);
    std::vector<std::pair<const void*, std::vector<unsigned char>>> before;
    const auto remember = [&](const void* buffer, std::size_t bytes) {
      const auto* b = static_cast<const unsigned char*>(buffer);
      before.emplace_back(buffer, std::vector<unsigned char>(b, b + bytes));
    };
    for (const auto& plan : port.plans)
      for (const auto& view : plan->views) remember(view.device, view.bytes);
    // Include published, open, and free checkpoint buffers in the byte oracle.
    for (const auto& [buffer, bytes] : ops.held) remember(buffer, bytes);
    const auto rejected = throws([&] { states.restore(position); });
    check(rejected, position == 0 ? "open checkpoint rejects zero-position resident restore" :
                                   "open checkpoint rejects nonzero resident restore");
    if (!rejected) continue;
    check(ops.counts() == counts && ops.releases == releases, "refused restore issues no DeviceOps");
    check(states.active() == 0 && port.active() == 0 && port.position() == 351 &&
          states.open_checkpoints() == 1 && states.checkpoints_taken() == checkpoints_taken && states.restores() == restores,
          "refused restore preserves active position and open ownership");
    check(states.checkpoints(0) == std::vector<std::uint64_t>{301} &&
          states.checkpoints(1) == std::vector<std::uint64_t>{299} &&
          states.checkpoint_buffer(0, 301) == active_checkpoint && states.checkpoint_buffer(1, 299) == inactive_checkpoint,
          "refused restore preserves published checkpoint ownership");
    for (std::size_t slot = 0; slot < 2; ++slot)
      check(states.generation(slot) == snapshots[slot].generation && port.snapshots[slot].position == snapshots[slot].position,
            "refused restore preserves both generations and positions");
    for (const auto& [buffer, bytes] : before)
      check(std::memcmp(buffer, bytes.data(), bytes.size()) == 0,
            "refused restore preserves every active inactive scratch and checkpoint byte");
    if (complete) {
      for (unsigned layer = 1; layer < 40; ++layer) adapter.capture(351, layer);
      adapter.close(351);
      port.fill(0x99, 400); states.restore(351);
      for (const auto& r : states.regions())
        if (r.role == v4st::Role::window || r.role == v4st::Role::tail) {
          const auto* b = static_cast<const unsigned char*>(r.device);
          check(std::all_of(b, b + r.bytes, [](auto v) { return v == 0x77; }),
                "completed capture after refused restore contains one consistent history");
        }
    } else {
      adapter.discard();
    }
    states.restore(position);
    check(port.position() == position && states.open_checkpoints() == 0 &&
          states.generation(0) == snapshots[0].generation + (position == 0 ? 1 : 0),
          "explicit capture completion or discard permits normal restore");
    for (const auto& r : states.regions())
      if (r.role == v4st::Role::window || r.role == v4st::Role::tail) {
        const auto* b = static_cast<const unsigned char*>(r.device);
        check(std::all_of(b, b + r.bytes, [&](auto v) { return v == (position == 0 ? 0 : 0x11); }),
              "permitted restore returns exact requested rings and tails");
      }
    check(states.generation(1) == snapshots[1].generation && port.snapshots[1].position == 299 &&
          states.checkpoint_buffer(1, 299) == inactive_checkpoint,
          "permitted restore preserves inactive ownership");
    for (const auto& r : v41::layout_v41(port.plans[1]->views, 0, 4096))
      if (r.role != v4st::Role::scratch) {
        const auto* b = static_cast<const unsigned char*>(r.device);
        check(std::all_of(b, b + r.bytes, [](auto v) { return v == 0x33; }),
              "permitted restore preserves all inactive persistent bytes");
      }
  }
}

}  // namespace

// KV2: every resident bank holds Config::checkpoints (aux_checkpoints counts
// legacy side slots only), allocated up front; the native admission and the
// Rule H term use resident_checkpoint_buffers.
void resident_equal_limits_per_bank() {
  for (auto count : {1U, 2U, 3U}) {
    ResidentPort port(count); CountingOps ops;
    auto config = resident_config(); config.checkpoints = 10; config.aux_checkpoints = 4;
    {
      v4st::SessionStates states(port, ops.ops(), config, &port);
      for (std::size_t slot = 0; slot < count; ++slot)
        check(states.checkpoint_limit(slot) == 10, "every resident bank has the same limit");
      check(ops.allocations == 10 * count && v4st::resident_checkpoint_buffers(count, config) == 10 * count &&
                states.reserved_bytes() == 10 * count * states.checkpoint_bytes(),
            "resident pool = banks x checkpoints");
      // The last bank fills its own ten buffers without borrowing another bank's.
      states.select(count - 1);
      for (std::uint64_t position = 64; position <= 64 * 12; position += 64) {
        port.set_position(position); states.checkpoint(v4st::CheckpointKind::periodic);
      }
      check(states.checkpoints(count - 1).size() == 10, "a side bank keeps ten checkpoints");
    }
    check(ops.held.empty(), "resident pool released");
  }
  check(throws([] { v4st::Config c; c.checkpoints = std::numeric_limits<std::size_t>::max();
                    static_cast<void>(v4st::resident_checkpoint_buffers(2, c)); }),
        "resident checkpoint count overflow refused");
}

// KV2 placement at 1/256 scale (interval 8192 -> 32, anchors 4K/16K/64K/256K ->
// 16/64/256/1024, capacity 1M -> 4096): a conversation grows by turns, rolls
// back deep now and then (KV0: divergence 42K..423K behind the head), and is
// restored to the best checkpoint at or below the divergence, as the engine
// does. Against the old side-bank policy (4 checkpoints, spread eviction only):
// the restores land closer, every anchor distance has a checkpoint not far
// below it, and the shared-prefix checkpoints survive.
struct PlacementRun {
  std::uint64_t replay{}, sweep{};
  std::vector<std::uint64_t> anchor_replay;
  std::vector<std::uint64_t> final_checkpoints;
  std::vector<v4st::CheckpointKind> final_kinds;
};
PlacementRun placement_run(std::size_t limit, std::vector<std::uint64_t> anchors) {
  ResidentPort port(1); CountingOps ops;
  auto config = resident_config();
  config.checkpoints = limit; config.interval = 32; config.anchors = std::move(anchors);
  v4st::SessionStates states(port, ops.ops(), config, &port);
  PlacementRun out;
  // Prefill/decode [from, to]: checkpoints where wanted, split at hints (the
  // replica's loop: wanted(position) first, then next_boundary).
  const auto run = [&](std::uint64_t from, std::uint64_t to) {
    for (std::uint64_t at = from;;) {
      port.set_position(at);
      if (const auto kind = states.wanted(at)) states.checkpoint(*kind);
      if (at == to) break;
      at = states.next_boundary(at, to);
    }
  };
  const std::uint64_t system_end = 47, first_user_end = 58;
  std::uint64_t head = 0;
  for (std::uint64_t turn = 0; head < 3600; ++turn) {
    std::uint64_t keep = head, start = head;
    if (turn % 9 == 8 && head > 1800) {
      static constexpr std::uint64_t depths[] = {200, 1400, 1650, 170, 900};
      keep = head - depths[(turn / 9) % 5];
      start = states.best(0, keep);
      states.restore(start);
      out.replay += keep - start;
    }
    // The prompt is the whole conversation plus the new turn: after a divergence
    // at `keep` its tail [keep, head) is re-rendered and recomputed too.
    const auto prompt_end = head + (turn ? 5 + (37 * turn) % 70 : 59);
    for (const auto point : {system_end, first_user_end})  // K1c: before the replay
      if (point >= start && point < prompt_end) states.hint(0, point, v4st::CheckpointKind::shared_prefix);
    states.hint(0, prompt_end - 1, v4st::CheckpointKind::turn);
    run(start, prompt_end);
    head = prompt_end + 1 + (13 * turn) % 6;
    run(prompt_end, head);
    check(states.checkpoints(0).size() <= limit, "a bank never exceeds its limit");
  }
  for (std::uint64_t depth = 16; depth < head; depth += 16) out.sweep += (head - depth) - states.best(0, head - depth);
  for (const std::uint64_t d : {16U, 64U, 256U, 1024U}) out.anchor_replay.push_back((head - d) - states.best(0, head - d));
  out.final_checkpoints = states.checkpoints(0);
  out.final_kinds = states.checkpoint_kinds(0);
  return out;
}
void resident_geometric_placement() {
  const auto old = placement_run(4, {});
  const auto kv2 = placement_run(10, {16, 64, 256, 1024});
  std::fprintf(stderr, "placement: rollback replay %llu -> %llu, sweep %llu -> %llu, anchors",
               static_cast<unsigned long long>(old.replay), static_cast<unsigned long long>(kv2.replay),
               static_cast<unsigned long long>(old.sweep), static_cast<unsigned long long>(kv2.sweep));
  for (std::size_t i = 0; i < 4; ++i)
    std::fprintf(stderr, " %llu->%llu", static_cast<unsigned long long>(old.anchor_replay[i]),
                 static_cast<unsigned long long>(kv2.anchor_replay[i]));
  std::fprintf(stderr, "; kept");
  for (const auto p : kv2.final_checkpoints) std::fprintf(stderr, " %llu", static_cast<unsigned long long>(p));
  std::fprintf(stderr, "\n");
  check(kv2.replay * 3 <= old.replay, "deep rollbacks replay at least 3x less");
  check(kv2.sweep * 3 <= old.sweep, "rollbacks at every depth replay at least 3x less");
  static constexpr std::uint64_t distances[] = {16, 64, 256, 1024};
  for (std::size_t i = 0; i < 4; ++i)
    check(kv2.anchor_replay[i] <= 2 * distances[i], "each anchor distance has a checkpoint within twice that distance below");
  std::size_t shared = 0;
  for (const auto kind : kv2.final_kinds) shared += kind == v4st::CheckpointKind::shared_prefix;
  check(shared == 2 && kv2.final_checkpoints.size() >= 2 && kv2.final_checkpoints[0] == 47 &&
            kv2.final_checkpoints[1] == 58,
        "both shared-prefix checkpoints survive");
}

// Hints: at most 8 pending; an overflow drops the highest non-turn hint, never
// the earliest shared-prefix boundary or the turn point.
void hint_overflow_keeps_the_earliest_boundary() {
  ResidentPort port(1); CountingOps ops;
  v4st::SessionStates states(port, ops.ops(), resident_config(), &port);
  states.hint(0, 900, v4st::CheckpointKind::turn);
  for (std::uint64_t position = 10; position <= 90; position += 10)
    states.hint(0, position, v4st::CheckpointKind::shared_prefix);
  check(states.hints(0) == std::vector<std::uint64_t>({10, 20, 30, 40, 50, 60, 70, 900}),
        "hint overflow keeps the system boundary and the turn point");
}

int main() {
  resident_equal_limits_per_bank();
  resident_geometric_placement();
  hint_overflow_keeps_the_earliest_boundary();
  resident_open_checkpoint_blocks_restore();
  resident_single_checkpoint_replacement();
  resident_checkpoint_pool_and_zero_limit();
  resident_fork_copies_valid_rows();
  resident_admission_failures();
  resident_stale_and_reset_failures();
  resident_fork_failures();
  resident_selection_preserves_histories();
  resident_reset_isolated();
  resident_open_checkpoint_blocks_switch();
  resident_bad_binding_is_atomic();
  classification_and_budgets();
  store_round_trip();
  side_slots_round_trip();
  open_checkpoint_blocks_legacy_switch_and_restore();
  fork_bytes();
  if (failures) {
    std::fprintf(stderr, "%d failure(s)\n", failures);
    return 1;
  }
  std::puts("v41 session-state layout: all checks passed");
  return 0;
}
