// Host test of the DeepSeek-V4.1 session-state layout (v41_session_state.hpp):
// the classification of every V4.1 Plan state buffer, the checkpoint and
// auxiliary-slot byte budgets, refusal of unknown buffers, and a round trip
// through v4st::SessionStates with Config::layout = layout_v41 (checkpoint,
// restore, auxiliary slot switch) on host memory.
#include "v41_session_state.hpp"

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

}  // namespace

int main() {
  classification_and_budgets();
  store_round_trip();
  side_slots_round_trip();
  fork_bytes();
  if (failures) {
    std::fprintf(stderr, "%d failure(s)\n", failures);
    return 1;
  }
  std::puts("v41 session-state layout: all checks passed");
  return 0;
}
