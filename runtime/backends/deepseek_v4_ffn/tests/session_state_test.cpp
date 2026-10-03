// Host test of the V4 session-state bookkeeping (experiments/deepseek_v4/
// v4_session_state.hpp, M8): which bytes a checkpoint holds, rollback by
// restore + replay, the auxiliary slot multiplexed on one session, full-reset
// loss accounting, eviction, and the memory budget of the real V4 layouts.
//
// The "model" is a toy with the V4 state semantics: per layer a 128-row window
// ring (position q in row q % 128) read over the last 128 positions, ratio-4
// tails [8] (group rows 4..7, shifted into 0..3 when a group completes, -inf
// score reset at p = 0) and ratio-128 tails [128] (row p % 128, pooled at
// p % 128 == 127), append-only compressed and Indexer rows; every write
// depends on the token, the position and everything the step read, so any
// wrong byte in live state changes every later output.
//
// Built twice: host-only (CTest mirage_deepseek_v4_session_state_test) and with
// MIRAGE_V4_SESSION_STATE_CUDA, where the toy state lives in CUDA managed memory
// and the bookkeeping copies run through the driver API exactly as the harness
// issues them (cuMemcpyDtoDAsync / cuMemsetD8Async on the legacy stream,
// cuCtxSynchronize fences, cuMemAlloc'd checkpoints and backups).
#include "v4_session_state.hpp"

#ifdef MIRAGE_V4_SESSION_STATE_CUDA
#include <cuda.h>
#endif

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace st = mirage::experiments::deepseek_v4_state;

namespace {
void require(bool condition, const char* why) {
  if (!condition) throw std::runtime_error(why);
}
#ifdef MIRAGE_V4_SESSION_STATE_CUDA
void cuda(CUresult status, const char* why) {
  if (status != CUDA_SUCCESS) throw std::runtime_error(why);
}
#endif

// Toy state storage: host memory, or CUDA managed memory in the CUDA build.
class Bytes final {
 public:
  explicit Bytes(std::size_t size) : size_(size) {
#ifdef MIRAGE_V4_SESSION_STATE_CUDA
    CUdeviceptr pointer{};
    cuda(cuMemAllocManaged(&pointer, size, CU_MEM_ATTACH_GLOBAL), "managed allocation failed");
    data_ = reinterpret_cast<unsigned char*>(pointer);
#else
    data_ = static_cast<unsigned char*>(std::malloc(size));
    require(data_ != nullptr, "host allocation failed");
#endif
    std::memset(data_, 0, size);
  }
  ~Bytes() {
    if (!data_) return;
#ifdef MIRAGE_V4_SESSION_STATE_CUDA
    static_cast<void>(cuMemFree(reinterpret_cast<CUdeviceptr>(data_)));
#else
    std::free(data_);
#endif
  }
  Bytes(Bytes&& other) noexcept : data_(other.data_), size_(other.size_) { other.data_ = nullptr; }
  Bytes(const Bytes&) = delete;
  Bytes& operator=(const Bytes&) = delete;
  Bytes& operator=(Bytes&&) = delete;
  [[nodiscard]] unsigned char* data() const noexcept { return data_; }
  [[nodiscard]] std::size_t size() const noexcept { return size_; }
  [[nodiscard]] unsigned char* begin() const noexcept { return data_; }
  [[nodiscard]] unsigned char* end() const noexcept { return data_ + size_; }

 private:
  unsigned char* data_{};
  std::size_t size_{};
};

std::uint64_t mix(std::uint64_t hash, const void* data, std::size_t bytes) {
  const auto* p = static_cast<const unsigned char*>(data);
  for (std::size_t i = 0; i < bytes; ++i) {
    hash ^= p[i];
    hash *= 1099511628211ULL;
  }
  return hash;
}

constexpr std::size_t row = 16;  // bytes per KV row in the toy

struct ToyLayer final {
  int ratio{};  // 0, 4, 128
  std::size_t window{}, ckv{}, cscore{}, ikv{}, iscore{}, index{}, compressed{};  // buffers
};

// A toy session with the V4 state layout and position semantics.
class ToySession final : public st::SessionPort {
 public:
  explicit ToySession(std::uint64_t capacity, bool legacy_separate = false) : capacity_(capacity) {
    add_layer(0, 0, legacy_separate);
    add_layer(1, 4, legacy_separate);
    add_layer(2, 128, legacy_separate);
    add_layer(3, 4, legacy_separate);
    reset();
  }

  std::uint64_t position() const override { return position_; }
  std::uint64_t max_positions() const override { return capacity_; }
  bool poisoned() const override { return poisoned_; }
  void set_position(std::uint64_t value) override {
    require(!poisoned_ && value <= capacity_, "toy set_position differs");
    position_ = value;
  }
  void reset() override {
    for (auto& buffer : buffers_) std::fill(buffer.bytes.begin(), buffer.bytes.end(), 0);
    position_ = 0;
    poisoned_ = false;
  }
  std::vector<st::StateView> states() const override {
    std::vector<st::StateView> views;
    for (const auto& buffer : buffers_)
      views.push_back({buffer.id, buffer.bytes.data(), buffer.bytes.size(), buffer.rows});
    return views;
  }

  // One model step at the session position; returns the step's "logits hash".
  std::uint64_t step(std::int64_t token) {
    require(!poisoned_ && position_ < capacity_, "toy step beyond capacity");
    const auto p = position_;
    std::uint64_t h = mix(1469598103934665603ULL, &token, sizeof(token));
    h = mix(h, &p, sizeof(p));
    for (const auto& layer : layers_) {
      auto& window = buffers_[layer.window].bytes;
      // Attention reads the previous window positions and the compressed rows
      // visible before this step's compressor runs (their exact set matters,
      // not only the bytes).
      for (std::uint64_t q = p >= 127 ? p - 127 : 0; q < p; ++q)
        h = mix(h, window.data() + (q % 128) * row, row);
      const auto key = [&](std::uint64_t value) { return value * 0x9e3779b97f4a7c15ULL ^ h; };
      const auto kv = key(p + 1);
      std::memcpy(window.data() + (p % 128) * row, &kv, sizeof(kv));
      if (layer.ratio == 4) {
        auto& tail = buffers_[layer.ckv].bytes;
        auto& score = buffers_[layer.cscore].bytes;
        auto& itail = buffers_[layer.ikv].bytes;
        auto& iscore = buffers_[layer.iscore].bytes;
        if (p == 0) {
          std::fill(score.begin(), score.end(), 0xff);
          std::fill(iscore.begin(), iscore.end(), 0xff);
        }
        const auto slot = 4 + p % 4;
        const auto value = key(p + 7);
        std::memcpy(tail.data() + slot * 8, &value, 8);
        std::memcpy(score.data() + slot * 8, &value, 8);
        std::memcpy(itail.data() + slot * 8, &value, 8);
        std::memcpy(iscore.data() + slot * 8, &value, 8);
        if (p % 4 == 3) {
          const auto pooled = mix(mix(mix(7, tail.data(), tail.size()), score.data(), score.size()),
                                  itail.data(), itail.size());
          const auto g = p / 4;
          auto& index = buffers_[layer.index].bytes;
          std::memcpy(compressed_row(layer, g), &pooled, 8);
          const auto ipooled = mix(pooled, iscore.data(), iscore.size());
          std::memcpy(index.data() + g * row, &ipooled, 8);
          for (auto* buffer : {&tail, &score, &itail, &iscore})
            std::memmove(buffer->data(), buffer->data() + 4 * 8, 4 * 8);
        }
        // The Indexer scores every visible compressed row.
        for (std::uint64_t g = 0; g < (p + 1) / 4; ++g) {
          h = mix(h, compressed_row(layer, g), 8);
          h = mix(h, buffers_[layer.index].bytes.data() + g * row, 8);
        }
      } else if (layer.ratio == 128) {
        auto& tail = buffers_[layer.ckv].bytes;
        auto& score = buffers_[layer.cscore].bytes;
        if (p == 0) std::fill(score.begin(), score.end(), 0xff);
        const auto value = key(p + 11);
        std::memcpy(tail.data() + (p % 128) * 8, &value, 8);
        std::memcpy(score.data() + (p % 128) * 8, &value, 8);
        if (p % 128 == 127) {
          const auto pooled = mix(mix(11, tail.data(), tail.size()), score.data(), score.size());
          std::memcpy(compressed_row(layer, p / 128), &pooled, 8);
        }
        for (std::uint64_t g = 0; g < (p + 1) / 128; ++g) h = mix(h, compressed_row(layer, g), 8);
      }
    }
    ++position_;
    return h;
  }

  void poison() { poisoned_ = true; }
  std::size_t buffer_count() const { return buffers_.size(); }

 private:
  static constexpr std::size_t npos = static_cast<std::size_t>(-1);
  struct Buffer final {
    std::string id;
    std::size_t rows{};
    Bytes bytes;
  };
  std::size_t add(std::string id, std::size_t rows, std::size_t row_bytes) {
    buffers_.push_back({std::move(id), rows, Bytes(rows * row_bytes)});
    return buffers_.size() - 1;
  }
  void add_layer(int layer, int ratio, bool separate) {
    const auto prefix = "layers." + std::to_string(layer) + ".state.";
    ToyLayer toy{ratio};
    const std::size_t compressed = ratio ? capacity_ / static_cast<std::uint64_t>(ratio) : 0;
    toy.window = add(prefix + "window_kv", separate ? 128 : 128 + compressed, row);
    toy.index = npos;
    if (ratio == 4) {
      toy.ckv = add(prefix + "compressor_kv_tail", 8, 8);
      toy.cscore = add(prefix + "compressor_score_tail", 8, 8);
      toy.ikv = add(prefix + "indexer_kv_tail", 8, 8);
      toy.iscore = add(prefix + "indexer_score_tail", 8, 8);
      toy.index = add(prefix + "indexer_kv", compressed, row);
    } else if (ratio == 128) {
      toy.ckv = add(prefix + "compressor_kv_tail", 128, 8);
      toy.cscore = add(prefix + "compressor_score_tail", 128, 8);
    }
    if (separate && ratio) toy.compressed = add(prefix + "compressed_kv", compressed, row);
    layers_.push_back(toy);
    separate_ = separate;
  }
  unsigned char* compressed_row(const ToyLayer& layer, std::uint64_t g) {
    return separate_ ? buffers_[layer.compressed].bytes.data() + g * row
                     : buffers_[layer.window].bytes.data() + (128 + g) * row;
  }

  std::uint64_t capacity_;
  std::uint64_t position_{};
  bool poisoned_{}, separate_{};
  std::vector<Buffer> buffers_;
  std::vector<ToyLayer> layers_;
};

#ifdef MIRAGE_V4_SESSION_STATE_CUDA
// The harness's operations (layer0_ffn_model_runtime.cpp v4_state_ops).
st::DeviceOps host_ops(std::size_t* live = nullptr) {
  st::DeviceOps ops;
  ops.allocate = [live](std::size_t bytes) {
    if (live) ++*live;
    const auto size = std::max<std::size_t>(bytes, 256);
    CUdeviceptr pointer{};
    cuda(cuMemAlloc(&pointer, size), "device allocation failed");
    cuda(cuMemsetD8(pointer, 0, size), "device zeroing failed");
    return reinterpret_cast<void*>(pointer);
  };
  ops.release = [live](void* pointer) {
    if (live) --*live;
    static_cast<void>(cuMemFree(reinterpret_cast<CUdeviceptr>(pointer)));
  };
  ops.copy = [](void* to, const void* from, std::size_t bytes) {
    cuda(cuMemcpyDtoDAsync(reinterpret_cast<CUdeviceptr>(to), reinterpret_cast<CUdeviceptr>(from),
                           bytes, nullptr),
         "device copy failed");
  };
  ops.zero = [](void* to, std::size_t bytes) {
    cuda(cuMemsetD8Async(reinterpret_cast<CUdeviceptr>(to), 0, bytes, nullptr), "device zero failed");
  };
  ops.fence = [] { cuda(cuCtxSynchronize(), "device fence failed"); };
  return ops;
}
#else
st::DeviceOps host_ops(std::size_t* live = nullptr) {
  st::DeviceOps ops;
  ops.allocate = [live](std::size_t bytes) {
    if (live) ++*live;
    return std::calloc(std::max<std::size_t>(bytes, 1), 1);
  };
  ops.release = [live](void* pointer) {
    if (live) --*live;
    std::free(pointer);
  };
  ops.copy = [](void* to, const void* from, std::size_t bytes) { std::memcpy(to, from, bytes); };
  ops.zero = [](void* to, std::size_t bytes) { std::memset(to, 0, bytes); };
  ops.fence = [] {};
  return ops;
}
#endif

std::vector<std::int64_t> tokens(std::uint64_t seed, std::size_t count) {
  std::vector<std::int64_t> result(count);
  for (auto& token : result) {
    seed = seed * 6364136223846793005ULL + 1442695040888963407ULL;
    token = static_cast<std::int64_t>(seed >> 40) % 129280;
  }
  return result;
}

// What V4Slot::run does: split at wanted checkpoint boundaries (the V4
// target sends each piece as a state-only chunk), checkpoint there, then run.
std::vector<std::uint64_t> drive(ToySession& session, st::SessionStates& states,
                                 const std::vector<std::int64_t>& input) {
  std::vector<std::uint64_t> outputs;
  std::size_t offset = 0;
  while (offset < input.size()) {
    const auto p = session.position();
    if (const auto kind = states.wanted(p)) states.checkpoint(*kind);
    const auto stop = states.next_boundary(p, p + (input.size() - offset));
    for (auto end = offset + (stop - p); offset < end; ++offset) outputs.push_back(session.step(input[offset]));
  }
  return outputs;
}

std::vector<std::uint64_t> fresh(std::uint64_t capacity, const std::vector<std::int64_t>& input,
                                 bool separate = false) {
  ToySession session(capacity, separate);
  std::vector<std::uint64_t> outputs;
  for (const auto token : input) outputs.push_back(session.step(token));
  return outputs;
}

// Rollback to P = restore the best checkpoint C <= P, replay tokens C..P-1.
std::uint64_t rollback(ToySession& session, st::SessionStates& states,
                       const std::vector<std::int64_t>& history, std::uint64_t target) {
  const auto restored = states.best(states.active(), target);
  states.restore(restored);
  require(session.position() == restored, "restore position differs");
  drive(session, states, std::vector<std::int64_t>(history.begin() + static_cast<std::ptrdiff_t>(restored),
                                                   history.begin() + static_cast<std::ptrdiff_t>(target)));
  require(session.position() == target, "replay position differs");
  return restored;
}

void layout_of_the_v4_plans() {
  // Real shapes: 2 window layers, 21 ratio-4, 20 ratio-128, contiguous KV.
  const auto views = [](std::uint64_t capacity) {
    std::vector<st::StateView> result;
    auto* fake = reinterpret_cast<void*>(std::uintptr_t{4096});
    for (int layer = 0; layer < 43; ++layer) {
      const auto prefix = "layers." + std::to_string(layer) + ".state.";
      const int ratio = layer < 2 ? 0 : layer % 2 == 0 ? 4 : 128;
      const std::size_t rows = 128 + (ratio ? capacity / static_cast<std::uint64_t>(ratio) : 0);
      result.push_back({prefix + "window_kv", fake, rows * 1024, rows});
      if (ratio == 4) {
        result.push_back({prefix + "compressor_kv_tail", fake, 8 * 1024 * 4, 8});
        result.push_back({prefix + "compressor_score_tail", fake, 8 * 1024 * 4, 8});
        result.push_back({prefix + "indexer_kv_tail", fake, 8 * 256 * 4, 8});
        result.push_back({prefix + "indexer_score_tail", fake, 8 * 256 * 4, 8});
        result.push_back({prefix + "indexer_kv", fake, capacity / 4 * 256, capacity / 4});
      } else if (ratio == 128) {
        result.push_back({prefix + "compressor_kv_tail", fake, 128 * 512 * 4, 128});
        result.push_back({prefix + "compressor_score_tail", fake, 128 * 512 * 4, 128});
      }
    }
    return result;
  };
  // 42 layers here (layer 42 is the 43rd): 2 window + 21 ratio-4 + 20 ratio-128.
  std::size_t window = 0, ratio4 = 0, ratio128 = 0;
  for (int layer = 0; layer < 43; ++layer)
    (layer < 2 ? window : layer % 2 == 0 ? ratio4 : ratio128) += 1;
  require(window == 2 && ratio4 == 21 && ratio128 == 20, "toy V4 layer mix differs");
  for (const std::uint64_t capacity : {256ULL, 4096ULL, 131072ULL, 1048576ULL}) {
    const auto regions = st::layout(views(capacity), 32768);
    std::size_t checkpoint = 0, aux = 0, ratio128_tails = 0;
    for (const auto& region : regions) {
      checkpoint += region.checkpoint_bytes;
      aux += region.aux_bytes;
      if (region.role == st::Role::tail && region.ratio == 128) ratio128_tails += region.checkpoint_bytes;
      if (region.role == st::Role::append_only)
        require(region.checkpoint_bytes == 0, "append-only rows entered a checkpoint");
    }
    // 43 x 128 KiB ring + 21 x 80 KiB + 20 x 512 KiB tails, for every capacity.
    require(checkpoint == 43 * 131072 + 21 * 81920 + 20 * 524288, "checkpoint bytes differ");
    require(ratio128_tails == 20 * 524288, "ratio-128 tail bytes differ");
    const std::uint64_t s = std::min<std::uint64_t>(capacity, 32768);
    const std::size_t expected_aux = 2 * 131072 + 21 * ((128 + s / 4) * 1024 + 81920 + s / 4 * 256) +
                                     20 * ((128 + s / 128) * 1024 + 524288);
    if (capacity >= 32768) require(aux == expected_aux, "auxiliary prefix bytes differ");
    std::printf("layout p%llu: checkpoint %.2f MiB (%.2f MiB at 128-aligned positions), "
                "auxiliary prefix at S=32768 %.1f MiB\n",
                static_cast<unsigned long long>(capacity), checkpoint / 1048576.0,
                (checkpoint - ratio128_tails) / 1048576.0, aux / 1048576.0);
  }
}

void rollback_equals_fresh(bool separate) {
  constexpr std::uint64_t capacity = 1024;
  const auto history = tokens(11, 700);
  std::size_t live = 0;
  {
    ToySession session(capacity, separate);
    st::SessionStates states(session, host_ops(&live), {0, 8, 4, 128});
    // Memory Rule H: all 8 checkpoint buffers exist from construction on.
    require(live == 8, "checkpoint buffers are not allocated at construction");
    states.hint(0, 299, st::CheckpointKind::turn);  // prompt end - 1 of a 300-token prompt
    const auto outputs = drive(session, states, history);
    require(outputs == fresh(capacity, history, separate), "checkpointing changed the outputs");
    require(states.checkpoints(0) == std::vector<std::uint64_t>({128, 256, 299, 384, 512, 640}),
            "checkpoint positions differ");
    // Descending targets, each continued with its own suffix and compared with
    // a fresh run of history[..P] + suffix. Covers: exactly at a checkpoint,
    // inside a ratio-4 group, right after a ratio-128 boundary, the hint, below
    // every checkpoint (reset + full replay).
    const std::uint64_t targets[] = {699, 641, 513, 500, 386, 299, 256, 130, 129, 90, 3};
    auto current = history;
    std::uint64_t replays = 0;
    for (const auto target : targets) {
      const auto restored = rollback(session, states, current, target);
      require(restored <= target && (target < 128 || restored != 0), "restored checkpoint differs");
      // Checkpoints above the target belonged to the abandoned continuation.
      for (const auto position : states.checkpoints(0))
        require(position <= target, "a checkpoint above the rollback target survived");
      replays += target - restored;
      const auto suffix = tokens(target, 200);
      const auto continued = drive(session, states, suffix);
      std::vector<std::int64_t> reference(current.begin(), current.begin() + static_cast<std::ptrdiff_t>(target));
      reference.insert(reference.end(), suffix.begin(), suffix.end());
      const auto expected = fresh(capacity, reference, separate);
      require(std::vector<std::uint64_t>(expected.end() - 200, expected.end()) == continued,
              "rollback + replay differs from a fresh run");
      current = reference;
    }
    require(states.restores() >= 9 && replays > 0, "rollback accounting differs");
    require(live == 8, "checkpoints allocated device memory after construction");
  }
  require(live == 0, "session-state buffers leaked");
}

void eviction_keeps_newest_and_spread() {
  ToySession session(4096);
  st::SessionStates states(session, host_ops(), {0, 4, 2, 0});
  const auto input = tokens(3, 1000);
  // Hints at 100, 110, 120, 700, 710 (turn ends), one at a time.
  std::size_t offset = 0;
  for (const std::uint64_t hint : {100, 110, 120, 700, 710}) {
    states.hint(0, hint, st::CheckpointKind::turn);
    drive(session, states,
          std::vector<std::int64_t>(input.begin() + static_cast<std::ptrdiff_t>(offset),
                                    input.begin() + static_cast<std::ptrdiff_t>(hint + 1)));
    offset = hint + 1;
  }
  // Limit 4: at the fifth, the two newest (120 is protected with 700) stay
  // and of 100 (gap 100 to 0) and 110 (gap 10 to 100) the closer one goes.
  require(states.checkpoints(0) == std::vector<std::uint64_t>({100, 120, 700, 710}),
          "eviction policy differs");
}

// Shared-prefix hints (the frontend's system/tools and first-user boundaries):
// several hints split one prefill, their checkpoints outlive turn points under
// eviction, and a new conversation that shares the prefix restores them.
void shared_prefix_checkpoints() {
  constexpr std::uint64_t capacity = 2048;
  ToySession session(capacity);
  st::SessionStates states(session, host_ops(), {0, 5, 2, 0, 2});
  const auto conversation = tokens(21, 1200);
  // First request: prompt 400, shared hints at 250 (system/tools) and 330
  // (first user message), turn hint at 399.
  states.hint(0, 250, st::CheckpointKind::shared_prefix);
  states.hint(0, 330, st::CheckpointKind::shared_prefix);
  states.hint(0, 399, st::CheckpointKind::turn);
  require(states.hints(0) == std::vector<std::uint64_t>({250, 330, 399}), "pending hints differ");
  std::vector<std::int64_t> history(conversation.begin(), conversation.begin() + 400);
  drive(session, states, history);
  require(states.checkpoints(0) == std::vector<std::uint64_t>({250, 330, 399}) &&
              states.checkpoint_kinds(0) ==
                  std::vector<st::CheckpointKind>({st::CheckpointKind::shared_prefix,
                                                   st::CheckpointKind::shared_prefix,
                                                   st::CheckpointKind::turn}) &&
              states.hints(0).empty(),
          "hinted checkpoints differ");
  // Later turns: each adds a turn point; the limit (5) evicts turn points, never
  // the two shared-prefix checkpoints.
  for (const std::uint64_t end : {600U, 800U, 1000U, 1200U}) {
    states.hint(0, end - 1, st::CheckpointKind::turn);
    const std::vector<std::int64_t> turn(conversation.begin() + static_cast<std::ptrdiff_t>(session.position()),
                                         conversation.begin() + static_cast<std::ptrdiff_t>(end));
    drive(session, states, turn);
    history.insert(history.end(), turn.begin(), turn.end());
  }
  const auto kept = states.checkpoints(0);
  require(kept.size() == 5 && kept[0] == 250 && kept[1] == 330 && kept.back() == 1199,
          "shared-prefix checkpoints were evicted");
  // A new conversation shares the first 260 tokens (system/tools + a little).
  const auto restored = rollback(session, states, history, 260);
  require(restored == 250 && states.checkpoints(0) == std::vector<std::uint64_t>({250}),
          "a new conversation did not restore the shared prefix");
  const auto other = tokens(99, 300);
  const auto continued = drive(session, states, other);
  std::vector<std::int64_t> reference(history.begin(), history.begin() + 260);
  reference.insert(reference.end(), other.begin(), other.end());
  const auto expected = fresh(capacity, reference);
  require(std::vector<std::uint64_t>(expected.end() - 300, expected.end()) == continued,
          "shared-prefix restore differs from a fresh run");
  // A second turn hint replaces a pending one; a shared hint at the same
  // position as a turn hint keeps the stronger kind.
  states.hint(0, 900, st::CheckpointKind::turn);
  states.hint(0, 950, st::CheckpointKind::turn);
  states.hint(0, 950, st::CheckpointKind::shared_prefix);
  require(states.hints(0) == std::vector<std::uint64_t>({950}) &&
              states.wanted(950) == st::CheckpointKind::shared_prefix,
          "hint merging differs");
}

void auxiliary_slot_never_touches_the_main_history(std::uint64_t aux, std::size_t main_length) {
  constexpr std::uint64_t capacity = 1024;
  ToySession session(capacity);
  st::SessionStates states(session, host_ops(), {aux, 8, 4, 256});
  require(states.slot_count() == 2 && states.capacity(0) == capacity && states.capacity(1) == aux,
          "auxiliary slot capacity differs");
  const auto main_tokens = tokens(5, main_length + 300);
  const auto main_part = std::vector<std::int64_t>(main_tokens.begin(),
                                                   main_tokens.begin() + static_cast<std::ptrdiff_t>(main_length));
  const auto main_rest = std::vector<std::int64_t>(main_tokens.begin() + static_cast<std::ptrdiff_t>(main_length),
                                                   main_tokens.end());
  const auto expected_main = fresh(capacity, main_tokens);
  auto outputs = drive(session, states, main_part);
  // Auxiliary conversation: turn 1, then (after main work) a continuation and
  // a rollback inside it; every auxiliary output equals a fresh run.
  const auto aux_tokens = tokens(9, aux - 20);
  const auto aux_one = std::vector<std::int64_t>(aux_tokens.begin(), aux_tokens.begin() + 40);
  states.select(1);
  require(session.position() == 0, "fresh auxiliary slot position differs");
  const auto aux_out = drive(session, states, aux_one);
  require(aux_out == fresh(capacity, aux_one), "auxiliary outputs differ from a fresh run");
  states.select(0);
  require(session.position() == main_length, "main position after the auxiliary slot differs");
  const auto half = std::vector<std::int64_t>(main_rest.begin(), main_rest.begin() + 150);
  auto more = drive(session, states, half);
  outputs.insert(outputs.end(), more.begin(), more.end());
  states.select(1);
  states.hint(1, aux - 21, st::CheckpointKind::turn);
  const auto aux_two = std::vector<std::int64_t>(aux_tokens.begin() + 40, aux_tokens.end());
  drive(session, states, aux_two);
  // Roll the auxiliary history back to its hint and continue differently.
  auto aux_history = aux_one;
  aux_history.insert(aux_history.end(), aux_two.begin(), aux_two.end());
  rollback(session, states, aux_history, aux - 21);
  const auto aux_suffix = tokens(77, 10);
  const auto aux_after = drive(session, states, aux_suffix);
  std::vector<std::int64_t> aux_reference(aux_history.begin(), aux_history.begin() + static_cast<std::ptrdiff_t>(aux - 21));
  aux_reference.insert(aux_reference.end(), aux_suffix.begin(), aux_suffix.end());
  const auto aux_expected = fresh(capacity, aux_reference);
  require(std::vector<std::uint64_t>(aux_expected.end() - 10, aux_expected.end()) == aux_after,
          "auxiliary rollback differs from a fresh run");
  states.select(0);
  more = drive(session, states, std::vector<std::int64_t>(main_rest.begin() + 150, main_rest.end()));
  outputs.insert(outputs.end(), more.begin(), more.end());
  require(outputs == expected_main, "the auxiliary slot changed the main history");
  // A main rollback after auxiliary use restores from main's own checkpoints.
  const auto target = main_length + 100;
  rollback(session, states, main_tokens, target);
  const auto suffix = tokens(1234, 50);
  const auto after = drive(session, states, suffix);
  std::vector<std::int64_t> reference(main_tokens.begin(), main_tokens.begin() + static_cast<std::ptrdiff_t>(target));
  reference.insert(reference.end(), suffix.begin(), suffix.end());
  const auto expected = fresh(capacity, reference);
  require(std::vector<std::uint64_t>(expected.end() - 50, expected.end()) == after,
          "main rollback after auxiliary use differs");
  // Resetting the auxiliary slot empties only it; then the auxiliary history
  // fills its whole capacity (its last compressed rows are the edge of its
  // prefix) and the main history still continues exactly.
  states.select(1);
  states.reset(1, false);
  require(session.position() == 0 && states.checkpoints(1).empty(), "auxiliary reset differs");
  require(drive(session, states, aux_one) == fresh(capacity, aux_one), "auxiliary slot after reset differs");
  const auto fill = tokens(4321, aux - aux_one.size());
  auto full_aux = aux_one;
  full_aux.insert(full_aux.end(), fill.begin(), fill.end());
  const auto filled = drive(session, states, fill);
  const auto full_expected = fresh(capacity, full_aux);
  require(session.position() == aux &&
              std::vector<std::uint64_t>(full_expected.end() - static_cast<std::ptrdiff_t>(fill.size()),
                                         full_expected.end()) == filled,
          "a full auxiliary history differs from a fresh run");
  states.select(0);
  require(session.position() == target + 50 && !states.lost(0), "main slot after auxiliary reset differs");
  const auto extra = tokens(999, 20);
  reference.insert(reference.end(), extra.begin(), extra.end());
  const auto extended = fresh(capacity, reference);
  require(drive(session, states, extra) == std::vector<std::uint64_t>(extended.end() - 20, extended.end()),
          "a full auxiliary history touched the main history");
  require(states.swaps() >= 6, "slot swaps were not counted");
}

void full_reset_marks_what_was_lost() {
  for (const std::size_t main_length : {60U, 300U}) {
    ToySession session(1024);
    st::SessionStates states(session, host_ops(), {128, 8, 4, 0});
    const auto input = tokens(8, main_length);
    drive(session, states, input);
    states.select(1);
    drive(session, states, tokens(9, 30));
    session.poison();  // an auxiliary step failed
    states.reset(1, true);
    // A main history within the auxiliary capacity lives in the backup.
    require(states.lost(0) == (main_length > 128) && !states.lost(1) && session.position() == 0,
            "loss accounting after a full reset differs");
    states.select(0);
    if (main_length <= 128) {
      const auto suffix = tokens(10, 20);
      auto reference = input;
      reference.insert(reference.end(), suffix.begin(), suffix.end());
      const auto expected = fresh(1024, reference);
      require(drive(session, states, suffix) ==
                  std::vector<std::uint64_t>(expected.end() - 20, expected.end()),
              "main history within the auxiliary capacity did not survive");
    } else {
      require(states.checkpoints(0).empty(), "a lost slot kept its checkpoints");
      states.reset(0, false);
      require(!states.lost(0) && drive(session, states, input) == fresh(1024, input),
              "main slot did not recover after a reset");
    }
  }
}

// Several side slots (Config::side_slots, V4.1: one per subagent conversation):
// each keeps its own history and checkpoints across interleaved use, including
// side-to-side switches, the main history never changes, and a full reset loses
// exactly what lived in the live buffers.
void side_slots_keep_their_own_histories() {
  constexpr std::uint64_t capacity = 1024, side = 256;
  ToySession session(capacity);
  st::Config config{side, 8, 4, 64};
  config.side_slots = 3;
  st::SessionStates states(session, host_ops(), config);
  require(states.slot_count() == 4 && states.side_slots() == 3 && states.capacity(0) == capacity,
          "side slot count differs");
  for (std::size_t slot = 1; slot < 4; ++slot)
    require(states.capacity(slot) == side && states.checkpoint_limit(slot) == 4, "side slot differs");
  std::vector<std::vector<std::int64_t>> conversations{tokens(5, 700)};
  for (std::uint64_t slot = 1; slot < 4; ++slot) conversations.push_back(tokens(100 + slot, side - 6));
  std::vector<std::vector<std::uint64_t>> outputs(4);
  std::vector<std::size_t> done(4, 0);
  for (std::size_t round = 0; round < 3; ++round) {
    for (const std::size_t slot : {0U, 2U, 1U, 3U, 2U}) {  // side-to-side switches too
      const auto& conversation = conversations[slot];
      const auto end = std::min(conversation.size(), done[slot] + (conversation.size() + 2) / 3);
      states.select(slot);
      require(states.active() == slot && session.position() == done[slot],
              "slot position after a switch differs");
      const std::vector<std::int64_t> part(conversation.begin() + static_cast<std::ptrdiff_t>(done[slot]),
                                           conversation.begin() + static_cast<std::ptrdiff_t>(end));
      const auto out = drive(session, states, part);
      outputs[slot].insert(outputs[slot].end(), out.begin(), out.end());
      done[slot] = end;
    }
  }
  for (std::size_t slot = 0; slot < 4; ++slot)
    require(done[slot] == conversations[slot].size() && outputs[slot] == fresh(capacity, conversations[slot]),
            "a slot's outputs differ from a fresh run");
  // Each side slot rolls back from its own checkpoints (periodic every 64).
  for (const std::size_t slot : {3U, 1U}) {
    states.select(slot);
    require(states.checkpoints(slot).size() <= 4 && !states.checkpoints(slot).empty(),
            "side checkpoints differ");
    const std::uint64_t target = side - 60;
    rollback(session, states, conversations[slot], target);
    const auto suffix = tokens(700 + slot, 20);
    const auto after = drive(session, states, suffix);
    std::vector<std::int64_t> reference(conversations[slot].begin(),
                                        conversations[slot].begin() + static_cast<std::ptrdiff_t>(target));
    reference.insert(reference.end(), suffix.begin(), suffix.end());
    const auto expected = fresh(capacity, reference);
    require(std::vector<std::uint64_t>(expected.end() - 20, expected.end()) == after,
            "a side slot's rollback differs from a fresh run");
  }
  // The other side slot and the main history were not touched.
  states.select(2);
  const auto extra = tokens(901, 4);
  auto reference = conversations[2];
  reference.insert(reference.end(), extra.begin(), extra.end());
  const auto expected2 = fresh(capacity, reference);
  require(drive(session, states, extra) == std::vector<std::uint64_t>(expected2.end() - 4, expected2.end()),
          "an untouched side slot changed");
  states.select(0);
  require(session.position() == conversations[0].size() && !states.lost(0), "main position differs");
  const auto more = tokens(902, 30);
  auto main_reference = conversations[0];
  main_reference.insert(main_reference.end(), more.begin(), more.end());
  const auto expected0 = fresh(capacity, main_reference);
  require(drive(session, states, more) == std::vector<std::uint64_t>(expected0.end() - 30, expected0.end()),
          "the side slots changed the main history");
  require(states.reserved_bytes() >= 3 * states.aux_bytes(), "side slot backups are not reserved");
  // A full reset while side slot 2 is active: slot 2 (live) and main's rows
  // beyond S are lost; side slots 1 and 3 (parked) survive.
  states.select(2);
  session.poison();
  states.reset(2, true);
  require(states.lost(0) && !states.lost(1) && !states.lost(3) && session.position() == 0,
          "loss accounting after a full reset with several side slots differs");
  states.select(3);
  auto side3 = conversations[3];
  side3.resize(side - 60);
  const auto tail3 = tokens(703, 20);
  side3.insert(side3.end(), tail3.begin(), tail3.end());
  const auto extra3 = tokens(903, 5);
  auto reference3 = side3;
  reference3.insert(reference3.end(), extra3.begin(), extra3.end());
  const auto expected3 = fresh(capacity, reference3);
  require(drive(session, states, extra3) == std::vector<std::uint64_t>(expected3.end() - 5, expected3.end()),
          "a parked side slot did not survive a full reset");
}

// A slot forked from another slot's checkpoint (V11f: a new subagent starts
// from a sibling's shared system/tools prefix) continues exactly like a fresh
// run of that prefix, whatever was active, whatever the target held before;
// the source and the main history (longer than S) are untouched; the fork
// point is the target's own checkpoint; a full reset after forks loses only
// what was live. The fork position 151 is inside a ratio-4 group (open tail)
// and the source continued past it and past the next ratio-128 boundary, so
// its compressed rows above 151 are not the target's (dead until rewritten).
void fork_starts_a_slot_at_another_slots_checkpoint() {
  constexpr std::uint64_t capacity = 1024, side = 512;
  ToySession session(capacity);
  st::Config config{side, 8, 4, 128};
  config.side_slots = 3;
  std::size_t live = 0;
  st::SessionStates states(session, host_ops(&live), config);
  const auto shared = tokens(21, 151);
  auto source = shared;
  const auto own = tokens(22, 300);
  source.insert(source.end(), own.begin(), own.end());
  states.select(1);
  states.hint(1, 151, st::CheckpointKind::shared_prefix);
  drive(session, states, source);
  require(states.best(1, 200) == 151, "source checkpoint at the shared prefix differs");
  auto main_history = tokens(23, 700);
  states.select(0);
  states.hint(0, 101, st::CheckpointKind::shared_prefix);
  drive(session, states, main_history);
  const auto continue_exactly = [&](std::size_t slot, std::vector<std::int64_t> history, std::uint64_t seed,
                                    std::size_t count) {
    states.select(slot);
    require(session.position() == history.size(), "slot position differs");
    const auto suffix = tokens(seed, count);
    const auto outputs = drive(session, states, suffix);
    history.insert(history.end(), suffix.begin(), suffix.end());
    const auto expected = fresh(capacity, history);
    require(std::vector<std::uint64_t>(expected.end() - static_cast<std::ptrdiff_t>(count), expected.end()) ==
                outputs,
            "a continuation differs from a fresh run");
    return history;
  };
  // Main active, source parked, empty target.
  states.fork(2, 1, 151);
  require(states.active() == 2 && session.position() == 151 &&
              states.checkpoints(2) == std::vector<std::uint64_t>({151}) &&
              states.checkpoint_kinds(2) == std::vector<st::CheckpointKind>({st::CheckpointKind::shared_prefix}) &&
              states.forks() == 1,
          "fork state differs");
  auto target2 = continue_exactly(2, shared, 31, 120);
  source = continue_exactly(1, source, 32, 10);
  main_history = continue_exactly(0, main_history, 33, 10);
  // A live source into a target that held another history.
  states.select(3);
  drive(session, states, tokens(34, 40));
  states.select(1);
  states.fork(3, 1, 151);
  auto target3 = continue_exactly(3, shared, 35, 60);
  source = continue_exactly(1, source, 36, 5);
  // Into the active slot (its history is discarded).
  states.select(2);
  states.fork(2, 1, 151);
  target2 = continue_exactly(2, shared, 37, 30);
  // From main (a checkpoint below S) into a side slot, main active and longer than S.
  states.select(0);
  states.fork(3, 0, 101);
  target3 = continue_exactly(3, std::vector<std::int64_t>(main_history.begin(), main_history.begin() + 101), 38, 50);
  main_history = continue_exactly(0, main_history, 39, 10);
  // A target at its checkpoint limit: the fork reuses its buffers (no allocation).
  states.select(3);
  for (const std::uint64_t at : {160U, 170U, 180U, 190U}) states.hint(3, at, st::CheckpointKind::shared_prefix);
  target3 = continue_exactly(3, target3, 43, 60);
  require(states.checkpoints(3).size() == 4, "the target is not at its limit");
  const auto allocated = live;
  states.fork(3, 1, 151);
  require(live == allocated && states.checkpoints(3) == std::vector<std::uint64_t>({151}),
          "a fork into a full target allocated");
  target3 = continue_exactly(3, shared, 44, 10);
  // Main as the target (from a side slot): its rows beyond S are dropped, not lost.
  states.fork(0, 1, 151);
  require(!states.lost(0) && states.active() == 0, "main as a fork target differs");
  main_history = continue_exactly(0, shared, 45, 400);
  require(main_history.size() > side, "main did not grow beyond S after the fork");
  // Rollback in a forked slot restores its fork point.
  states.select(2);
  require(states.best(2, 160) == 151, "the fork point is not the target's checkpoint");
  rollback(session, states, target2, 151);
  target2 = continue_exactly(2, shared, 40, 20);
  // Position 0 empties the target.
  states.fork(3, 1, 0);
  require(states.active() == 3 && session.position() == 0 && states.checkpoints(3).empty(), "fork at 0 differs");
  target3 = continue_exactly(3, {}, 41, 10);
  // A full reset after forks: the live slot and main beyond S are lost, parked slots survive.
  states.select(2);
  session.poison();
  states.reset(3, true);
  require(states.lost(2) && states.lost(0) && !states.lost(1) && !states.lost(3),
          "loss accounting after forks differs");
  source = continue_exactly(1, source, 42, 10);
  // Refused: the same slot, a lost source, a position without a checkpoint.
  const auto refused = [&](auto&& call) {
    try {
      call();
    } catch (const std::exception&) {
      return true;
    }
    return false;
  };
  require(refused([&] { states.fork(1, 1, 151); }) && refused([&] { states.fork(3, 2, 151); }) &&
              refused([&] { states.fork(3, 1, 150); }),
          "an invalid fork was accepted");
}

void disabled_checkpoints_recompute() {
  ToySession session(512);
  st::SessionStates states(session, host_ops(), {0, 0, 0, 128});
  require(!states.exact_rollback() && states.slot_count() == 1, "disabled configuration differs");
  states.hint(0, 100, st::CheckpointKind::turn);
  drive(session, states, tokens(4, 300));
  require(states.checkpoints(0).empty() && states.best(0, 299) == 0, "checkpoints were taken while disabled");
}
}  // namespace

int main() {
  try {
#ifdef MIRAGE_V4_SESSION_STATE_CUDA
    CUdevice device{};
    CUcontext context{};
    cuda(cuInit(0), "cuInit failed");
    cuda(cuDeviceGet(&device, 0), "no CUDA device");
    cuda(cuDevicePrimaryCtxRetain(&context, device), "context retain failed");
    cuda(cuCtxSetCurrent(context), "context set failed");
#endif
    layout_of_the_v4_plans();
    rollback_equals_fresh(false);
    rollback_equals_fresh(true);
    eviction_keeps_newest_and_spread();
    shared_prefix_checkpoints();
    auxiliary_slot_never_touches_the_main_history(512, 300);   // main shorter than S
    auxiliary_slot_never_touches_the_main_history(256, 700);   // main beyond S
    full_reset_marks_what_was_lost();
    side_slots_keep_their_own_histories();
    fork_starts_a_slot_at_another_slots_checkpoint();
    disabled_checkpoints_recompute();
#ifdef MIRAGE_V4_SESSION_STATE_CUDA
    cuda(cuCtxSynchronize(), "final synchronization failed");
    std::printf("mirage_deepseek_v4_session_state_test (CUDA driver copies): PASS\n");
#else
    std::printf("mirage_deepseek_v4_session_state_test: PASS\n");
#endif
    return 0;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "mirage_deepseek_v4_session_state_test: FAIL: %s\n", error.what());
    return 1;
  }
}
