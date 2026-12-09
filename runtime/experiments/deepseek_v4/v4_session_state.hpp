// V4 session state for exact rollback and an auxiliary slot (M8,
// docs/plans/deepseek-v4-0731-session-rollback.md). Model-specific: it knows
// the V4 Plan's session-state buffers and nothing else touches their layout.
//
// State of one layer (layer0_ffn Package adapter; <L> = "layers.N." or ""):
//   <L>state.window_kv          bf16 [128 (+ compressed rows), 512]: rows 0..127
//                               the window ring (position q in row q % 128), then,
//                               in the contiguous-KV layout, compressed row g at 128 + g
//   <L>state.compressor_{kv,score}_tail  fp32 [8, 1024] (ratio 4: previous + current
//                               group, shifted when a group completes) or [128, 512]
//                               (ratio 128: row p % 128, pooled at p % 128 == 127)
//   <L>state.indexer_{kv,score}_tail     fp32 [8, 256] (ratio 4)
//   <L>state.indexer_kv         bf16 [N/4, 128], append-only (row g)
//   <L>state.compressed_kv      bf16 [rows, 512], append-only (legacy separate layout)
// Rows of the append-only arrays below floor(P / ratio) depend only on tokens
// < P and every kernel derives its row counts from the position, so after the
// history diverges at P those rows stay valid and later rows are dead until
// rewritten. The ring and the tails cannot be rolled back that way.
//
// Why a snapshot is needed (and a recompute from the tokens alone is not): the
// KV of position q in layer l > 0 depends on layer l-1's attention over window
// positions q-127..q, whose ring rows are overwritten 128 positions later.
// Recomputing positions Q..P-1 therefore needs the ring as it was at Q. The
// store keeps checkpoints of (ring rows 0..127, every tail) at chosen positions
// C; rolling back to P >= C restores C and replays tokens C..P-1 through the
// normal (chunked) prefill, which under prefill contract R reproduces the state
// of having run tokens[..P] bit for bit. At C % 128 == 0 the ratio-128 tails
// hold only the finished group (rows are rewritten before the next pool) and
// are not saved.
//
// Auxiliary (side) slots: further logical histories of capacity S on the SAME
// ModelSession (one Plan, one set of state buffers, weights and graph shared).
// A side slot's state is the prefix of every buffer that positions < S can
// touch (window rows 128 + ceil(S / ratio), indexer rows ceil(S / 4), whole
// tails). Every inactive slot parks that prefix in a backup of its own; the
// active slot's prefix is in the live buffers. Selecting another slot swaps
// the live prefixes with that slot's backup (which then holds the previously
// active slot's prefix) and sets the position, so the main history's rows
// beyond S never move, no history loses a byte, and each side slot costs one
// backup (about 0.23 GiB per rank at S = 32768 for V4-0731) instead of a
// second full state. Config::side_slots side slots (default 1) share S.
//
// Other models (DeepSeek-V4.1, deepseek_v41/serve): Config::layout classifies
// their state buffers instead of layout() (SessionStates assigns the offsets),
// Role::scratch marks per-step workspace kept in session state (never copied),
// and Region::layer names the layer a region belongs to. A layer-major prefill
// (every layer passes position C at a different time) assembles a checkpoint
// with open() / capture() per layer / close(), each capture ordered after the
// layer's rows < C and before its later rows. Ratio-2 tails at even positions
// hold only the pooled group (rewritten before the next pool) and are skipped.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <limits>
#include <map>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace mirage::experiments::deepseek_v4_state {

inline void ensure(bool condition, const char* why) {
  if (!condition) throw std::runtime_error(why);
}

// Session policy is shared by model adapters.  The MIRAGE_V4/MIRAGE_V41
// names remain accepted for rolling upgrades, but new launchers use the
// model-neutral MIRAGE_SESSION_* names.  A generic state store must not make
// callers duplicate model-specific environment parsing.
inline const char* session_environment(const char* generic, const char* legacy = nullptr) noexcept {
  if (const auto* value = std::getenv(generic); value && *value) return value;
  return legacy ? std::getenv(legacy) : nullptr;
}

// The session seam (the harness adapts model::ModelSession; tests fake it).
struct StateView final {
  std::string id;
  void* device{};
  std::size_t bytes{};
  std::size_t rows{};  // leading extent
};
class SessionPort {
 public:
  virtual ~SessionPort() = default;
  [[nodiscard]] virtual std::uint64_t position() const = 0;
  [[nodiscard]] virtual std::uint64_t max_positions() const = 0;
  [[nodiscard]] virtual bool poisoned() const = 0;
  virtual void set_position(std::uint64_t position) = 0;
  // Reset the active history to position 0 (ModelSession::reset). Resident
  // adapters replace its generation and may clear shared execution scratch;
  // inactive persistent histories must remain unchanged.
  virtual void reset() = 0;
  [[nodiscard]] virtual std::vector<StateView> states() const = 0;
};

// Immutable region addresses and capacity; the caller owns this port for the
// store lifetime. bind retires external work and atomically publishes all lane
// bindings, leaving the old binding intact on failure.
struct ResidentStateSnapshot final {
  std::uint64_t generation{};
  std::uint64_t position{};
  std::uint64_t max_positions{};
};
class ResidentStatePort {
 public:
  virtual ~ResidentStatePort() = default;
  [[nodiscard]] virtual std::size_t count() const noexcept = 0;
  [[nodiscard]] virtual std::size_t active() const noexcept = 0;
  [[nodiscard]] virtual ResidentStateSnapshot snapshot(std::size_t slot) const = 0;
  [[nodiscard]] virtual std::vector<StateView> states(std::size_t slot) const = 0;
  virtual void bind(std::size_t slot, std::uint64_t expected_generation) = 0;
};

// Device byte operations; copies may be asynchronous until fence().
struct DeviceOps final {
  std::function<void*(std::size_t)> allocate;  // zero-filled
  std::function<void(void*)> release;
  std::function<void(void*, const void*, std::size_t)> copy;
  std::function<void(void*, std::size_t)> zero;
  std::function<void()> fence;  // all prior device work (and these copies) complete
};

enum class Role : std::uint8_t { window, tail, append_only, unknown, scratch };

// Why a checkpoint exists. The value travels over the TP2 control link (rank 1
// takes the checkpoint rank 0 decided, with the same kind, so both evict alike).
enum class CheckpointKind : std::uint8_t {
  periodic = 0,       // a multiple of Config::interval
  turn = 1,           // the engine's rollback point: before a request's final prompt token
  shared_prefix = 2,  // a boundary other conversations share (system/tools, first user message)
};

struct Region final {
  std::string id;
  void* device{};
  std::size_t bytes{};
  std::size_t row_bytes{};
  Role role{};
  int ratio{};                    // the layer's compression ratio: 0, 4 or 128 (V4.1: 0, 2, 1)
  std::size_t checkpoint_bytes{}; // prefix a checkpoint holds
  std::size_t checkpoint_at{};    // offset in a checkpoint buffer
  std::size_t aux_bytes{};        // prefix of the auxiliary slot
  std::size_t aux_at{};           // offset in the auxiliary backup
  std::int32_t layer{-1};         // owning layer (-1: not layer-local)
};

// "layers.N." -> N; anything else -> -1.
inline std::int32_t layer_of_prefix(std::string_view prefix) {
  constexpr std::string_view head = "layers.";
  if (prefix.size() <= head.size() + 1 || prefix.substr(0, head.size()) != head || prefix.back() != '.')
    return -1;
  std::int32_t layer = 0;
  for (const char digit : prefix.substr(head.size(), prefix.size() - head.size() - 1)) {
    if (digit < '0' || digit > '9' || layer > 100000) return -1;
    layer = layer * 10 + (digit - '0');
  }
  return layer;
}

// Classify the Plan's state buffers. `aux_positions` 0: no auxiliary slot.
inline std::vector<Region> layout(const std::vector<StateView>& views,
                                  std::uint64_t aux_positions) {
  constexpr std::string_view marker = "state.";
  std::map<std::string, int> ratio_of;  // layer prefix -> ratio
  const auto split = [&](const std::string& id) {
    const auto at = id.rfind(marker);
    return at == std::string::npos
               ? std::pair<std::string, std::string>{"?", id}
               : std::pair<std::string, std::string>{id.substr(0, at), id.substr(at + marker.size())};
  };
  for (const auto& view : views) {
    const auto [prefix, name] = split(view.id);
    auto& ratio = ratio_of[prefix];
    if (name == "indexer_kv" || name == "indexer_kv_tail" ||
        ((name == "compressor_kv_tail" || name == "compressor_score_tail") && view.rows == 8))
      ratio = 4;
    else if ((name == "compressor_kv_tail" || name == "compressor_score_tail") && view.rows == 128 &&
             ratio == 0)
      ratio = 128;
  }
  std::vector<Region> result;
  std::size_t checkpoint_at = 0, aux_at = 0;
  const auto rows_for = [](std::uint64_t positions, int ratio) -> std::size_t {
    return static_cast<std::size_t>((positions + static_cast<std::uint64_t>(ratio) - 1) /
                                    static_cast<std::uint64_t>(ratio));
  };
  for (const auto& view : views) {
    ensure(view.device != nullptr && view.bytes != 0 && view.rows != 0 &&
               view.bytes % view.rows == 0,
           "V4 session-state buffer differs");
    const auto [prefix, name] = split(view.id);
    Region region{view.id, view.device, view.bytes, view.bytes / view.rows};
    region.ratio = ratio_of[prefix];
    region.layer = layer_of_prefix(prefix);
    const auto all = aux_positions ? view.bytes : 0;
    if (name == "window_kv") {
      ensure(view.rows >= 128, "V4 window state lacks its 128 ring rows");
      region.role = Role::window;
      region.checkpoint_bytes = 128 * region.row_bytes;
      region.aux_bytes = !aux_positions ? 0
                         : region.ratio == 0
                             ? view.bytes
                             : std::min(view.bytes, (128 + rows_for(aux_positions, region.ratio)) *
                                                        region.row_bytes);
    } else if (name == "compressor_kv_tail" || name == "compressor_score_tail" ||
               name == "indexer_kv_tail" || name == "indexer_score_tail") {
      region.role = Role::tail;
      region.checkpoint_bytes = view.bytes;
      region.aux_bytes = all;
    } else if (name == "indexer_kv" || (name == "compressed_kv" && region.ratio != 0)) {
      region.role = Role::append_only;
      region.checkpoint_bytes = 0;
      region.aux_bytes =
          !aux_positions ? 0
                         : std::min(view.bytes, rows_for(aux_positions, name == "indexer_kv"
                                                                          ? 4 : region.ratio) *
                                                    region.row_bytes);
    } else {
      // Unknown session state: treat it as position-independent and mutable.
      region.role = Role::unknown;
      region.checkpoint_bytes = view.bytes;
      region.aux_bytes = all;
    }
    region.checkpoint_at = checkpoint_at;
    checkpoint_at += region.checkpoint_bytes;
    region.aux_at = aux_at;
    aux_at += region.aux_bytes;
    result.push_back(std::move(region));
  }
  return result;
}

struct Config final {
  std::uint64_t aux_positions{};       // 0: main slot only
  // Per main slot, and per bank in resident mode (every resident bank is an
  // equal history: KV2); 0: no checkpoints (recompute).
  std::size_t checkpoints{8};
  std::size_t aux_checkpoints{4};      // per side slot (legacy parked slots only)
  std::uint64_t interval{8192};        // periodic checkpoint positions (0: none)
  // Shared-prefix checkpoints (the newest ones) kept out of eviction, within
  // the slot's checkpoint limit.
  std::size_t shared_keep{2};
  // Geometric anchors (KV2): for each distance d, eviction also keeps the
  // newest checkpoint at or below (incoming position - d), so a rollback d
  // positions behind the head replays at most about the next distance. Empty:
  // spread eviction only. Positions and kinds only (never rank 0's hints), so
  // every rank evicts alike.
  std::vector<std::uint64_t> anchors{};
  // Classification of another model's state buffers (empty: layout()). It sets
  // role, ratio, layer, row_bytes, checkpoint_bytes and aux_bytes of every
  // view; SessionStates assigns checkpoint_at / aux_at in region order.
  std::function<std::vector<Region>(const std::vector<StateView>& views, std::uint64_t aux_positions,
                                    std::uint64_t max_positions)>
      layout{};
  // Side slots of aux_positions each (slots 1..side_slots) when aux_positions
  // > 0; 0 disables them. Each costs one prefix backup (aux_bytes) and its own
  // checkpoint list (aux_checkpoints).
  std::size_t side_slots{1};
};

// Checkpoint buffers a resident store of `banks` banks allocates: every bank
// holds config.checkpoints (aux_checkpoints is the legacy side-slot count).
// The native admission (deepseek_v41 serve/resident_session.hpp) and the Rule H
// "checkpoints" term (deepseek_v41_budget.py) use this same count.
inline std::size_t resident_checkpoint_buffers(std::size_t banks, const Config& config) {
  ensure(banks == 0 || config.checkpoints <= std::numeric_limits<std::size_t>::max() / banks,
         "V4 resident checkpoint count overflow");
  return banks * config.checkpoints;
}

// Logical slots multiplexed on one session: 0 = main (the Plan's capacity),
// 1..side_slots = side slots (capacity aux_positions each). Every mutating
// call is made identically on both TP ranks (rank 0 decides and sends it over
// the control link), so both hold the same checkpoints and the same active
// slot.
class SessionStates final {
 public:
  SessionStates(SessionPort& session, DeviceOps ops, Config config, ResidentStatePort* resident = nullptr)
      : session_(session), ops_(std::move(ops)), config_(config), resident_(resident) {
    ensure(ops_.allocate && ops_.release && ops_.copy && ops_.zero && ops_.fence,
           "V4 session-state device operations differ");
    const auto capacity = session_.max_positions();
    ensure(capacity >= 2, "V4 session capacity differs");
    if (resident_) {
      initialize_resident(capacity);
      return;
    }
    if (config_.side_slots == 0) config_.aux_positions = 0;
    if (config_.aux_positions > capacity) config_.aux_positions = capacity;
    ensure(config_.aux_positions == 0 || config_.aux_positions >= 2,
           "V4 auxiliary slot capacity differs");
    regions_ = config_.layout ? config_.layout(session_.states(), config_.aux_positions, capacity)
                              : layout(session_.states(), config_.aux_positions);
    for (auto& region : regions_) {
      ensure(region.device != nullptr && region.checkpoint_bytes <= region.bytes && region.aux_bytes <= region.bytes &&
                 (region.role != Role::scratch || (region.checkpoint_bytes == 0 && region.aux_bytes == 0)),
             "V4 session-state layout differs");
      region.checkpoint_at = checkpoint_bytes_;
      region.aux_at = aux_bytes_;
      checkpoint_bytes_ += region.checkpoint_bytes;
      aux_bytes_ += region.aux_bytes;
      largest_aux_region_ = std::max(largest_aux_region_, region.aux_bytes);
    }
    slots_.resize(config_.aux_positions ? 1 + config_.side_slots : 1);
    slots_[0].capacity = capacity;
    slots_[0].limit = config_.checkpoints;
    parked_.assign(slots_.size(), live);
    for (std::size_t slot = 1; slot < slots_.size(); ++slot) {
      slots_[slot].capacity = config_.aux_positions;
      slots_[slot].limit = config_.checkpoints ? config_.aux_checkpoints : 0;
      parked_[slot] = backups_.size();
      backups_.push_back(ops_.allocate(aux_bytes_));
    }
    if (!backups_.empty()) scratch_ = ops_.allocate(largest_aux_region_);
    // Every checkpoint buffer now (Memory Rule H: no device allocation while
    // serving): a slot holds at most `limit` checkpoints, open ones included,
    // and evicts before it takes one, so take() only reuses these.
    for (const auto& slot : slots_)
      for (std::size_t index = 0; index < slot.limit; ++index)
        free_.push_back(ops_.allocate(checkpoint_bytes_));
  }
  ~SessionStates() {
    if (resident_) {
      for (auto* buffer : resident_buffers_) ops_.release(buffer);
      return;
    }
    for (auto& slot : slots_)
      for (auto& checkpoint : slot.checkpoints) ops_.release(checkpoint.buffer);
    for (auto* buffer : free_) ops_.release(buffer);
    for (const auto& item : open_)
      if (item.buffer) ops_.release(item.buffer);
    for (auto* backup : backups_) ops_.release(backup);
    if (scratch_) ops_.release(scratch_);
  }
  SessionStates(const SessionStates&) = delete;
  SessionStates& operator=(const SessionStates&) = delete;

  [[nodiscard]] bool resident() const noexcept { return resident_ != nullptr; }
  [[nodiscard]] std::uint64_t generation(std::size_t slot) const {
    ensure(resident_ != nullptr, "V4 legacy slot has no resident generation");
    validate_resident_active();
    validate_resident_slot(slot);
    return at(slot).generation;
  }
  [[nodiscard]] std::size_t slot_count() const noexcept { return slots_.size(); }
  [[nodiscard]] std::uint64_t capacity(std::size_t slot) const { return at(slot).capacity; }
  [[nodiscard]] std::size_t active() const noexcept { return active_; }
  [[nodiscard]] bool exact_rollback() const noexcept { return config_.checkpoints != 0; }
  [[nodiscard]] bool lost(std::size_t slot) const { return at(slot).lost; }
  [[nodiscard]] const std::vector<Region>& regions() const {
    validate_resident_active();
    ensure(!resident_ || !slots_[active_].lost, "V4 resident history is lost");
    return resident_ ? resident_regions_[active_] : regions_;
  }
  [[nodiscard]] std::size_t checkpoint_bytes() const noexcept { return checkpoint_bytes_; }
  // Prefix bytes one side slot parks (its backup).
  [[nodiscard]] std::size_t aux_bytes() const noexcept { return aux_bytes_; }
  [[nodiscard]] std::size_t side_slots() const noexcept { return slots_.size() - 1; }
  [[nodiscard]] std::size_t scratch_bytes() const noexcept { return largest_aux_region_; }
  [[nodiscard]] std::uint64_t interval() const noexcept { return config_.interval; }
  [[nodiscard]] std::size_t checkpoint_limit(std::size_t slot) const { return at(slot).limit; }
  [[nodiscard]] std::vector<std::uint64_t> checkpoints(std::size_t slot) const {
    std::vector<std::uint64_t> positions;
    for (const auto& checkpoint : at(slot).checkpoints) positions.push_back(checkpoint.position);
    return positions;
  }
  [[nodiscard]] std::vector<CheckpointKind> checkpoint_kinds(std::size_t slot) const {
    std::vector<CheckpointKind> kinds;
    for (const auto& checkpoint : at(slot).checkpoints) kinds.push_back(checkpoint.kind);
    return kinds;
  }
  // Device bytes held beyond the Plan's own session state.
  [[nodiscard]] std::size_t reserved_bytes() const noexcept {
    if (resident_) return resident_buffers_.size() * checkpoint_bytes_;
    std::size_t bytes = backups_.size() * aux_bytes_ + (scratch_ ? largest_aux_region_ : 0);
    for (const auto& slot : slots_) bytes += slot.checkpoints.size() * checkpoint_bytes_;
    for (const auto& item : open_) bytes += item.buffer ? checkpoint_bytes_ : 0;
    return bytes + free_.size() * checkpoint_bytes_;
  }
  [[nodiscard]] std::uint64_t swaps() const noexcept { return swaps_; }

  // Make `slot` the history the session runs: swap the live prefixes with the
  // backup `slot` is parked in (which then parks the previously active slot)
  // and set the position. No-op when it already is.
  void select(std::size_t slot) {
    at(slot);
    if (resident_) {
      validate_resident_active();
      validate_resident_slot(slot);
      ensure(!session_.poisoned() && open_.empty() && !slots_[slot].lost,
             "V4 resident selection unavailable");
      if (slot == active_) return;
      const auto outgoing = session_.position();
      resident_->bind(slot, slots_[slot].generation);
      slots_[active_].position = outgoing;
      active_ = slot;
      return;
    }
    if (slot == active_) return;
    ensure(!session_.poisoned(), "V4 slot switch on a failed session");
    // A layer-major prefill owns the active slot until every open checkpoint
    // is either closed or discarded.  Switching here used to leave the
    // checkpoint buffer associated with the old slot while subsequent close()
    // calls published it into the new slot.  Keep this invariant in the
    // generic state store; callers do not need model-specific sequencing.
    ensure(open_.empty(), "V4 slot switch during open checkpoint");
    slots_[active_].position = session_.position();
    ops_.fence();
    for (const auto& region : regions()) {
      if (!region.aux_bytes) continue;
      auto* backup = static_cast<std::byte*>(backups_[parked_[slot]]) + region.aux_at;
      ops_.copy(scratch_, region.device, region.aux_bytes);
      ops_.copy(region.device, backup, region.aux_bytes);
      ops_.copy(backup, scratch_, region.aux_bytes);
    }
    ops_.fence();
    parked_[active_] = parked_[slot];
    parked_[slot] = live;
    active_ = slot;
    session_.set_position(slots_[slot].position);
    ++swaps_;
  }

  // Empty `slot`. `full` (decided by rank 0: its session failed, so the
  // Runtime requires ModelSession::reset) zeroes every buffer first; a slot
  // whose bytes lived in the active buffers is lost (the engine recomputes it).
  void reset(std::size_t slot, bool full) {
    at(slot);
    if (resident_) {
      reset_resident(slot);
      return;
    }
    discard_open();
    if (full) {
      const auto active_position = session_.position();
      session_.reset();
      // The active slot's bytes were zeroed; an inactive main history keeps
      // only its side-slot-sized prefix in its backup (the rest was active).
      if (active_ != slot && active_position != 0) mark_lost(active_);
      if (active_ != 0 && slot != 0 && slots_[0].position > config_.aux_positions) mark_lost(0);
      slots_[active_].position = 0;
    }
    select(slot);
    if (slot == 0) {
      session_.reset();
    } else {
      ops_.fence();
      for (const auto& region : regions())
        if (region.aux_bytes) ops_.zero(region.device, region.aux_bytes);
      ops_.fence();
      session_.set_position(0);
    }
    auto& state = slots_[slot];
    drop_above(slot, 0);
    state.hints.clear();
    state.lost = false;
    state.position = 0;
  }

  // Rollback hint (rank 0 only): keep a checkpoint of `kind` when the history
  // of `slot` reaches `position`. A new turn hint replaces a pending one; a
  // position hinted twice keeps the stronger kind; at most 8 stay pending (an
  // overflow drops the highest non-turn hint: the earliest boundaries, e.g. the
  // end of the system prompt, are the ones other conversations share).
  void hint(std::size_t slot, std::uint64_t position, CheckpointKind kind) {
    auto& pending = at(slot).hints;
    if (kind == CheckpointKind::turn)
      std::erase_if(pending, [](const Hint& item) { return item.kind == CheckpointKind::turn; });
    const auto found = std::find_if(pending.begin(), pending.end(),
                                    [&](const Hint& item) { return item.position == position; });
    if (found != pending.end()) {
      found->kind = std::max(found->kind, kind);
      return;
    }
    pending.insert(std::lower_bound(pending.begin(), pending.end(), position,
                                    [](const Hint& item, std::uint64_t value) {
                                      return item.position < value;
                                    }),
                   Hint{position, kind});
    if (pending.size() > 8) {
      auto victim = pending.end();
      for (auto item = pending.begin(); item != pending.end(); ++item)
        if (item->kind != CheckpointKind::turn) victim = item;
      pending.erase(victim != pending.end() ? victim : pending.begin());
    }
  }
  [[nodiscard]] std::vector<std::uint64_t> hints(std::size_t slot) const {
    std::vector<std::uint64_t> positions;
    for (const auto& item : at(slot).hints) positions.push_back(item.position);
    return positions;
  }

  // Whether rank 0 wants a checkpoint of the active slot at `position`, and
  // of which kind (a hint there, else a periodic position).
  [[nodiscard]] std::optional<CheckpointKind> wanted(std::uint64_t position) const {
    validate_resident_active();
    const auto& state = slots_[active_];
    if (state.limit == 0 || position == 0 || has(active_, position)) return std::nullopt;
    for (const auto& item : state.hints)
      if (item.position == position) return item.kind;
    if (config_.interval && position % config_.interval == 0) return CheckpointKind::periodic;
    return std::nullopt;
  }
  [[nodiscard]] bool wants(std::uint64_t position) const { return wanted(position).has_value(); }
  // The first wanted checkpoint position strictly inside (from, to), else `to`
  // (prefill chunks end there, so checkpoints sit exactly on the hints).
  [[nodiscard]] std::uint64_t next_boundary(std::uint64_t from, std::uint64_t to) const {
    validate_resident_active();
    const auto& state = slots_[active_];
    auto result = to;
    if (state.limit == 0) return result;
    for (const auto& item : state.hints)
      if (item.position > from && item.position < result) result = item.position;
    if (config_.interval) {
      const auto next = (from / config_.interval + 1) * config_.interval;
      if (next > from && next < result) result = next;
    }
    return result;
  }

  // Snapshot the active slot at the session position (rank 0 decided the
  // position and the kind; rank 1 replays both).
  void checkpoint(CheckpointKind kind) {
    validate_resident_active();
    auto& state = slots_[active_];
    const auto position = session_.position();
    ensure(state.limit != 0 && position != 0 && !session_.poisoned() &&
               (!resident_ || (!state.lost && open_.empty())),
           "V4 checkpoint differs");
    std::erase_if(state.hints, [&](const Hint& item) { return item.position <= position; });
    if (has(active_, position)) return;
    if (state.checkpoints.size() == state.limit) evict(state, position);
    Checkpoint checkpoint{position, take(), ++sequence_, kind};
    try {
      ops_.fence();
      for (const auto& region : regions()) {
        if (skip(region, position)) continue;
        ops_.copy(static_cast<std::byte*>(checkpoint.buffer) + region.checkpoint_at, region.device,
                  region.checkpoint_bytes);
      }
      ops_.fence();
      const auto place = std::lower_bound(
          state.checkpoints.begin(), state.checkpoints.end(), position,
          [](const Checkpoint& item, std::uint64_t value) { return item.position < value; });
      state.checkpoints.insert(place, checkpoint);
    } catch (...) {
      if (resident_) {
        try { ops_.fence(); } catch (...) {}
        free_.push_back(checkpoint.buffer);
      }
      throw;
    }
    ++checkpoints_taken_;
  }

  // Largest checkpoint position <= `position` of `slot` (0: none).
  [[nodiscard]] std::uint64_t best(std::size_t slot, std::uint64_t position) const {
    std::uint64_t result = 0;
    for (const auto& checkpoint : at(slot).checkpoints)
      if (checkpoint.position <= position) result = checkpoint.position;
    return result;
  }

  // Roll the active slot back to its checkpoint at `position` (0: empty the
  // slot). Checkpoints above it belong to the abandoned continuation.
  void restore(std::uint64_t position) {
    validate_resident_active();
    ensure(open_.empty(), "V4 restore during open checkpoint");
    const auto slot = active_;
    auto& state = slots_[slot];
    if (position == 0) {
      reset(slot, false);
      return;
    }
    const auto found = std::find_if(state.checkpoints.begin(), state.checkpoints.end(),
                                    [&](const Checkpoint& item) { return item.position == position; });
    ensure(found != state.checkpoints.end() && position <= session_.position() &&
               !session_.poisoned(),
           "V4 rollback checkpoint is absent");
    ops_.fence();
    for (const auto& region : regions()) {
      if (skip(region, position)) continue;
      ops_.copy(region.device, static_cast<const std::byte*>(found->buffer) + region.checkpoint_at,
                region.checkpoint_bytes);
    }
    ops_.fence();
    session_.set_position(position);
    drop_above(slot, position);
    state.hints.clear();
    ++restores_;
  }

  // Make `target` the active slot holding the first `position` tokens of
  // `source`'s history, where `position` is 0 (the target is emptied) or the
  // position of one of `source`'s checkpoints (rank 0 picks best(source, keep)
  // and sends it; rank 1 replays the call). The target gets the source's
  // side-slot-sized prefix of every buffer (its append-only rows below
  // `position` are the source's; rows above it are dead until the target
  // writes them, as after restore()) and the rings and tails of that
  // checkpoint, which it also keeps as its own first checkpoint. The target's
  // previous history is discarded; the source keeps its history and is
  // parked. One of the two is a side slot, so `position` <= S. Cost: one or
  // two prefix copies (none through the scratch) and one checkpoint copy.
  void fork(std::size_t target, std::size_t source, std::uint64_t position) {
    if (resident_) {
      fork_resident(target, source, position);
      return;
    }
    at(target);
    at(source);
    ensure(target != source && !slots_[source].lost && !session_.poisoned(), "V4 slot fork differs");
    if (position == 0) {
      reset(target, false);
      return;
    }
    const auto found = std::find_if(slots_[source].checkpoints.begin(), slots_[source].checkpoints.end(),
                                    [&](const Checkpoint& item) { return item.position == position; });
    ensure(found != slots_[source].checkpoints.end() && position <= config_.aux_positions &&
               position <= slots_[target].capacity && slots_[target].limit != 0,
           "V4 slot fork checkpoint is absent");
    discard_open();
    const auto active = active_;
    slots_[active].position = session_.position();
    ops_.fence();
    if (active != target) {
      // The active slot parks in the target's backup (the target's bytes are discarded).
      auto* backup = static_cast<std::byte*>(backups_[parked_[target]]);
      for (const auto& region : regions())
        if (region.aux_bytes) ops_.copy(backup + region.aux_at, region.device, region.aux_bytes);
      parked_[active] = parked_[target];
      parked_[target] = live;
      active_ = target;
    }
    if (source != active) {
      // The source's prefix into the live buffers (a live source's bytes are there already).
      const auto* backup = static_cast<const std::byte*>(backups_[parked_[source]]);
      for (const auto& region : regions())
        if (region.aux_bytes) ops_.copy(region.device, backup + region.aux_at, region.aux_bytes);
    }
    for (const auto& region : regions()) {
      if (skip(region, position)) continue;
      ops_.copy(region.device, static_cast<const std::byte*>(found->buffer) + region.checkpoint_at,
                region.checkpoint_bytes);
    }
    auto& state = slots_[target];
    drop_above(target, 0);
    state.hints.clear();
    state.lost = false;
    state.position = position;
    // The fork point is the target's first checkpoint (a later rollback or
    // fork restores it); the copy includes the skipped regions' stale bytes.
    Checkpoint copy{position, take(), ++sequence_, found->kind};
    ops_.copy(copy.buffer, found->buffer, checkpoint_bytes_);
    ops_.fence();
    state.checkpoints.push_back(copy);
    session_.set_position(position);
    ++forks_;
  }
  [[nodiscard]] std::uint64_t forks() const noexcept { return forks_; }

  // ---- layer-major prefill ------------------------------------------------
  // A checkpoint of the active slot at `position` assembled while each layer
  // passes it: open() takes a buffer (evicting like checkpoint(); a position
  // that already holds a checkpoint is left as it is), capture() copies the
  // checkpoint prefix of `regions` (indices into regions()) from the live
  // state, close() publishes it. Both ranks make the same calls.
  void open(std::uint64_t position, CheckpointKind kind) {
    validate_resident_active();
    auto& state = slots_[active_];
    ensure(state.limit != 0 && position != 0 && position <= state.capacity && !session_.poisoned() &&
               (!resident_ || !state.lost),
           "V4 checkpoint differs");
    ensure(std::none_of(open_.begin(), open_.end(), [&](const Open& item) { return item.position == position; }),
           "V4 checkpoint is already open");
    if (has(active_, position)) {
      open_.push_back({position, nullptr, kind});
      return;
    }
    const auto held = static_cast<std::size_t>(
        std::count_if(open_.begin(), open_.end(), [](const Open& item) { return item.buffer != nullptr; }));
    ensure(held < state.limit, "V4 open checkpoints exceed the slot's limit");
    if (state.checkpoints.size() + held >= state.limit) evict(state, position);
    open_.push_back({position, take(), kind});
  }
  void capture(std::uint64_t position, std::span<const std::size_t> regions) {
    validate_resident_active();
    const auto& item = opened(position);
    if (item.buffer == nullptr) return;
    ops_.fence();
    for (const auto index : regions) {
      ensure(index < this->regions().size(), "V4 checkpoint region differs");
      const auto& region = this->regions()[index];
      if (skip(region, position)) continue;
      ops_.copy(static_cast<std::byte*>(item.buffer) + region.checkpoint_at, region.device,
                region.checkpoint_bytes);
    }
    ops_.fence();
  }
  void close(std::uint64_t position) {
    validate_resident_active();
    const auto item = opened(position);
    std::erase_if(open_, [&](const Open& entry) { return entry.position == position; });
    auto& state = slots_[active_];
    std::erase_if(state.hints, [&](const Hint& hint) { return hint.position <= position; });
    if (item.buffer == nullptr) return;
    const auto place = std::lower_bound(
        state.checkpoints.begin(), state.checkpoints.end(), position,
        [](const Checkpoint& entry, std::uint64_t value) { return entry.position < value; });
    state.checkpoints.insert(place, Checkpoint{position, item.buffer, ++sequence_, item.kind});
    ++checkpoints_taken_;
  }
  // Drop every open checkpoint (a failed prefill).
  void discard_open() {
    for (const auto& item : open_)
      if (item.buffer != nullptr) free_.push_back(item.buffer);
    open_.clear();
  }
  [[nodiscard]] std::size_t open_checkpoints() const noexcept { return open_.size(); }

  // Gates: the buffer of the checkpoint at `position` of `slot` (nullptr: none)
  // and the (offset, bytes) ranges a checkpoint at `position` holds (skipped
  // regions keep stale bytes of an earlier use of the buffer).
  [[nodiscard]] const void* checkpoint_buffer(std::size_t slot, std::uint64_t position) const {
    for (const auto& checkpoint : at(slot).checkpoints)
      if (checkpoint.position == position) return checkpoint.buffer;
    return nullptr;
  }
  [[nodiscard]] std::vector<std::pair<std::size_t, std::size_t>> checkpoint_ranges(std::uint64_t position) const {
    std::vector<std::pair<std::size_t, std::size_t>> ranges;
    for (const auto& region : regions())
      if (!skip(region, position)) ranges.emplace_back(region.checkpoint_at, region.checkpoint_bytes);
    return ranges;
  }

  [[nodiscard]] std::uint64_t checkpoints_taken() const noexcept { return checkpoints_taken_; }
  [[nodiscard]] std::uint64_t restores() const noexcept { return restores_; }

 private:
  static constexpr std::uint64_t none = std::numeric_limits<std::uint64_t>::max();
  static constexpr std::size_t live = std::numeric_limits<std::size_t>::max();  // parked_: the active slot
  struct Checkpoint final {
    std::uint64_t position{};
    void* buffer{};
    std::uint64_t sequence{};
    CheckpointKind kind{};
  };
  struct Hint final {
    std::uint64_t position{};
    CheckpointKind kind{};
  };
  struct Slot final {
    std::uint64_t capacity{};
    std::uint64_t generation{};
    std::uint64_t position{};  // while inactive
    std::size_t limit{};
    std::vector<Hint> hints;   // pending, ascending position
    bool lost{};
    std::vector<Checkpoint> checkpoints;  // ascending position
  };
  struct Open final {
    std::uint64_t position{};
    void* buffer{};  // null: the position already held a checkpoint
    CheckpointKind kind{};
  };

  [[nodiscard]] const Open& opened(std::uint64_t position) const {
    const auto found = std::find_if(open_.begin(), open_.end(),
                                    [&](const Open& item) { return item.position == position; });
    ensure(found != open_.end(), "V4 checkpoint is not open");
    return *found;
  }

  const Slot& at(std::size_t slot) const {
    ensure(slot < slots_.size(), "V4 session slot does not exist");
    return slots_[slot];
  }
  Slot& at(std::size_t slot) {
    ensure(slot < slots_.size(), "V4 session slot does not exist");
    return slots_[slot];
  }
  [[nodiscard]] bool has(std::size_t slot, std::uint64_t position) const {
    const auto& list = slots_[slot].checkpoints;
    return std::any_of(list.begin(), list.end(),
                       [&](const Checkpoint& item) { return item.position == position; });
  }
  // At a multiple of 128 the ratio-128 tails hold only the pooled group; so do
  // ratio-2 tails (V4.1) at even positions.
  [[nodiscard]] static bool skip(const Region& region, std::uint64_t position) {
    return region.checkpoint_bytes == 0 ||
           (region.role == Role::tail && region.ratio == 128 && position % 128 == 0) ||
           (region.role == Role::tail && region.ratio == 2 && position % 2 == 0);
  }
  void mark_lost(std::size_t slot) {
    slots_[slot].lost = true;
    drop_above(slot, 0);
  }
  void* take() {
    if (!free_.empty()) {
      auto* buffer = free_.back();
      free_.pop_back();
      return buffer;
    }
    ensure(!resident_, "V4 resident checkpoint pool exhausted");
    return ops_.allocate(checkpoint_bytes_);
  }
  void drop_above(std::size_t slot, std::uint64_t position) {
    auto& list = slots_[slot].checkpoints;
    for (auto item = list.begin(); item != list.end();) {
      if (item->position > position) {
        free_.push_back(item->buffer);
        item = list.erase(item);
      } else {
        ++item;
      }
    }
  }
  // Keep the two newest, the newest `shared_keep` shared-prefix checkpoints
  // (the boundaries a new conversation restores) and, per Config::anchors
  // distance d, the newest checkpoint at or below head - d (`head`: the
  // position about to be checkpointed); among the rest drop the one closest
  // to its predecessor (checkpoints stay spread, bounding the replay after a
  // deep rollback). When that protects everything, the anchors are released
  // first, then all but the newest. A resident store with only one candidate
  // must replace it so an admitted one-checkpoint limit can continue capturing.
  void evict(Slot& state, std::uint64_t head) {
    auto& list = state.checkpoints;
    const auto newest_of = [&](auto keep, std::size_t count) {
      std::vector<std::uint64_t> sequences;
      for (const auto& item : list)
        if (keep(item)) sequences.push_back(item.sequence);
      std::sort(sequences.begin(), sequences.end(), std::greater<>());
      if (sequences.size() > count)
        sequences.erase(sequences.begin() + static_cast<std::ptrdiff_t>(count), sequences.end());
      return sequences;
    };
    auto protect = newest_of([](const Checkpoint&) { return true; }, 2);
    const auto shared = newest_of(
        [](const Checkpoint& item) { return item.kind == CheckpointKind::shared_prefix; },
        config_.shared_keep);
    protect.insert(protect.end(), shared.begin(), shared.end());
    auto anchored = protect;
    for (const auto distance : config_.anchors) {
      if (distance >= head) continue;
      const Checkpoint* anchor = nullptr;  // list ascends by position
      for (const auto& item : list)
        if (item.position <= head - distance) anchor = &item;
      if (anchor) anchored.push_back(anchor->sequence);
    }
    const auto pick = [&](const std::vector<std::uint64_t>& keep) {
      std::size_t victim = list.size();
      std::uint64_t gap = none;
      for (std::size_t index = 0; index < list.size(); ++index) {
        if (std::find(keep.begin(), keep.end(), list[index].sequence) != keep.end()) continue;
        const auto previous = index ? list[index - 1].position : 0;
        if (list[index].position - previous < gap) {
          gap = list[index].position - previous;
          victim = index;
        }
      }
      return victim;
    };
    auto victim = pick(anchored);
    if (victim == list.size()) victim = pick(protect);
    if (victim == list.size())
      victim = pick(newest_of([](const Checkpoint&) { return true; }, 1));
    if (victim == list.size() && resident_ && list.size() == 1) victim = 0;
    ensure(victim < list.size(), "V4 checkpoint eviction differs");
    free_.push_back(list[victim].buffer);
    list.erase(list.begin() + static_cast<std::ptrdiff_t>(victim));
  }

  static std::size_t checked_add(std::size_t a, std::size_t b) {
    ensure(b <= std::numeric_limits<std::size_t>::max() - a, "V4 resident byte total overflow");
    return a + b;
  }
  static std::uintptr_t region_end(const Region& r) {
    const auto begin = reinterpret_cast<std::uintptr_t>(r.device);
    ensure(r.bytes <= std::numeric_limits<std::uintptr_t>::max() - begin,
           "V4 resident address extent overflow");
    return begin + r.bytes;
  }
  void initialize_resident(std::uint64_t capacity) {
    ensure(config_.aux_positions == 0 && config_.side_slots == 0 && resident_->count() != 0 &&
               resident_->active() == 0 && session_.position() == 0,
           "V4 resident initial binding differs");
    slots_.resize(resident_->count());
    resident_regions_.reserve(slots_.size());
    std::size_t buffers = 0;
    for (std::size_t slot = 0; slot < slots_.size(); ++slot) {
      const auto snap = resident_->snapshot(slot);
      ensure(snap.generation != 0 && snap.position == 0 && snap.max_positions == capacity,
             "V4 resident initial snapshot differs");
      const auto views = resident_->states(slot);
      auto regions = config_.layout ? config_.layout(views, 0, capacity) : layout(views, 0);
      ensure(!regions.empty() && regions.size() == views.size(), "V4 resident layout incomplete");
      ensure(slot == 0 || regions.size() == resident_regions_[0].size(), "V4 resident region count differs");
      std::size_t bytes = 0;
      for (std::size_t i = 0; i < regions.size(); ++i) {
        auto& r = regions[i];
        const auto& v = views[i];
        ensure(r.id == v.id && r.device == v.device && r.bytes == v.bytes && r.device &&
                   v.rows && r.bytes && r.bytes % v.rows == 0 && r.row_bytes == r.bytes / v.rows &&
                   r.checkpoint_bytes <= r.bytes && r.aux_bytes == 0,
               "V4 resident region geometry differs");
        ensure(r.role == Role::window || r.role == Role::tail ||
                   r.role == Role::append_only || r.role == Role::scratch,
               "V4 resident region role unsupported");
        ensure((r.role != Role::scratch && r.role != Role::append_only) || r.checkpoint_bytes == 0,
               "V4 resident workspace or append rows checkpointed");
        ensure((r.role != Role::window && r.role != Role::tail) || r.checkpoint_bytes == r.bytes,
               "V4 resident mutable region requires complete checkpoint");
        if (r.role == Role::append_only)
          ensure(r.ratio > 0 && capacity / static_cast<std::uint64_t>(r.ratio) <= r.bytes / r.row_bytes,
                 "V4 resident append extent differs");
        r.checkpoint_at = bytes;
        r.aux_at = 0;
        bytes = checked_add(bytes, r.checkpoint_bytes);
        const auto end = region_end(r);
        const auto begin = reinterpret_cast<std::uintptr_t>(r.device);
        // Scratch is the only permitted alias, at exactly matching indices.
        for (std::size_t prior_slot = 0; prior_slot <= slot; ++prior_slot) {
          const auto& prior = prior_slot == slot ? regions : resident_regions_[prior_slot];
          const auto count = prior_slot == slot ? i : prior.size();
          for (std::size_t j = 0; j < count; ++j) {
            const auto& other = prior[j];
            if (r.role == Role::scratch && other.role == Role::scratch && i == j &&
                r.device == other.device && r.bytes == other.bytes) continue;
            ensure(end <= reinterpret_cast<std::uintptr_t>(other.device) || region_end(other) <= begin,
                   "V4 resident state regions overlap");
          }
        }
        if (slot) {
          const auto& other = resident_regions_[0][i];
          ensure(r.id == other.id && r.bytes == other.bytes && r.row_bytes == other.row_bytes &&
                     r.role == other.role && r.ratio == other.ratio && r.layer == other.layer &&
                     r.checkpoint_bytes == other.checkpoint_bytes && r.checkpoint_at == other.checkpoint_at &&
                     (r.role != Role::scratch || r.device == other.device),
                 "V4 resident layouts differ");
        }
      }
      checkpoint_bytes_ = bytes;
      resident_regions_.push_back(std::move(regions));
      auto& state = slots_[slot];
      state.capacity = capacity;
      state.generation = snap.generation;
      state.limit = config_.checkpoints;
    }
    buffers = resident_checkpoint_buffers(slots_.size(), config_);
    ensure(checkpoint_bytes_ && buffers <= std::numeric_limits<std::size_t>::max() / checkpoint_bytes_,
           "V4 resident checkpoint allocation overflow");
    for (auto& state : slots_) state.checkpoints.reserve(state.limit);
    free_.reserve(buffers);
    resident_buffers_.reserve(buffers);
    open_.reserve(buffers);
    try {
      for (std::size_t i = 0; i < buffers; ++i) {
        auto* buffer = ops_.allocate(checkpoint_bytes_);
        ensure(buffer != nullptr, "V4 resident checkpoint allocation failed");
        resident_buffers_.push_back(buffer);
        free_.push_back(buffer);
      }
    } catch (...) {
      for (auto* buffer : resident_buffers_) ops_.release(buffer);
      throw;
    }
  }
  void validate_resident_slot(std::size_t slot) const {
    const auto& state = at(slot);
    const auto snap = resident_->snapshot(slot);
    ensure(snap.generation == state.generation && snap.max_positions == state.capacity &&
               snap.position <= state.capacity &&
               snap.position == (slot == active_ ? session_.position() : state.position),
           "V4 resident snapshot is stale");
  }
  void validate_resident_active() const {
    if (!resident_) return;
    ensure(resident_->count() == slots_.size() && resident_->active() == active_,
           "V4 resident binding changed outside store");
    validate_resident_slot(active_);
  }
  void reset_resident(std::size_t slot) {
    validate_resident_active();
    validate_resident_slot(slot);
    ensure(open_.empty() && (!session_.poisoned() || slot == active_),
           "V4 resident reset unavailable");
    if (slot != active_) {
      // A lost target is recoverable by reset, but cannot be selected for work.
      const auto outgoing = session_.position();
      resident_->bind(slot, slots_[slot].generation);
      slots_[active_].position = outgoing;
      active_ = slot;
    }
    auto& state = slots_[slot];
    try {
      session_.reset();
      const auto snap = resident_->snapshot(slot);
      ensure(resident_->active() == slot && snap.generation != 0 && snap.generation != state.generation &&
                 snap.position == 0 && session_.position() == 0 && snap.max_positions == state.capacity,
             "V4 resident reset did not replace generation");
      state.generation = snap.generation;
    } catch (...) {
      mark_lost(slot);
      state.hints.clear();
      throw;
    }
    drop_above(slot, 0);
    state.hints.clear();
    state.lost = false;
    state.position = 0;
  }
  void fork_resident(std::size_t target, std::size_t source, std::uint64_t position) {
    validate_resident_active();
    validate_resident_slot(target);
    validate_resident_slot(source);
    ensure(target != source && !slots_[source].lost && !session_.poisoned() && open_.empty() &&
               slots_[target].limit != 0 && position <= slots_[target].capacity,
           "V4 resident fork unavailable");
    if (!position) { reset_resident(target); return; }
    const auto& list = slots_[source].checkpoints;
    const auto found = std::find_if(list.begin(), list.end(),
                                   [&](const Checkpoint& c) { return c.position == position; });
    ensure(found != list.end() && position <= resident_->snapshot(source).position,
           "V4 resident fork checkpoint absent");
    const auto checkpoint = *found;  // target reset must not affect source identity
    reset_resident(target);
    void* buffer = nullptr;
    try {
      buffer = take();
      for (std::size_t i = 0; i < resident_regions_[target].size(); ++i) {
        const auto& to = resident_regions_[target][i];
        if (to.role == Role::append_only) {
          const auto bytes = static_cast<std::size_t>(position / to.ratio) * to.row_bytes;
          if (bytes) ops_.copy(to.device, resident_regions_[source][i].device, bytes);
        } else if (!skip(to, position)) {
          ops_.copy(to.device, static_cast<const std::byte*>(checkpoint.buffer) + to.checkpoint_at,
                    to.checkpoint_bytes);
        }
      }
      ops_.copy(buffer, checkpoint.buffer, checkpoint_bytes_);
      ops_.fence();
      session_.set_position(position);
      slots_[target].checkpoints.push_back({position, buffer, ++sequence_, checkpoint.kind});
      slots_[target].position = position;
      ++forks_;
    } catch (...) {
      // Copies may already be queued. Attempt to retire them before making the
      // unpublished buffer available again; the caller treats failure as fatal.
      try { ops_.fence(); } catch (...) {}
      if (buffer) free_.push_back(buffer);
      mark_lost(target);
      slots_[target].hints.clear();
      throw;
    }
  }

  SessionPort& session_;
  DeviceOps ops_;
  Config config_;
  ResidentStatePort* resident_{};
  std::vector<std::vector<Region>> resident_regions_;
  std::vector<void*> resident_buffers_;  // sole allocation ownership, including failed operations
  std::vector<Region> regions_;
  std::size_t checkpoint_bytes_{}, aux_bytes_{}, largest_aux_region_{};
  std::vector<Slot> slots_;
  std::size_t active_{};
  std::vector<void*> backups_;      // one per side slot; which slot each parks: parked_
  std::vector<std::size_t> parked_;  // slot -> its backup (live: the active slot)
  void* scratch_{};
  std::vector<void*> free_;
  std::vector<Open> open_;  // layer-major checkpoints being captured
  std::uint64_t sequence_{}, swaps_{}, checkpoints_taken_{}, restores_{}, forks_{};
};

}  // namespace mirage::experiments::deepseek_v4_state
