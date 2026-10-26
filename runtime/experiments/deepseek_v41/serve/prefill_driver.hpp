// Layer-major prefill driver for DeepSeek-V4.1 (module V8; design
// docs/plans/deepseek-v41-agent-design.md §3.3, §3.4, §3.6). It executes a
// PrefillPlan (prefill_plan.hpp) on one TP rank by calling four ports. The
// driver itself launches nothing and allocates nothing per request; the ports
// own the device work. Their shared per-super-chunk buffers are one allocation
// laid out by chunk_layout() (prefill_plan.hpp), sized once for the caps S and M.
//
// Port contracts (what V3/V5/V6/V7/V9/M8 implement for V4.1):
//
// CollectivePort (V3 runtime/modules/tp2_serving; BoundCollective below): TP-N
//   collectives in stream order (world 2 or 4; reductions are the rank-ordered
//   fold, R4 at world 4; gathers are rank-ordered). Every rank issues the same
//   sequence (the plan is
//   identical and the routes are replicated); nothing the driver decides locally
//   (prefetch or on demand, hits, misses) adds or removes a collective. abort()
//   releases a peer blocked in a collective after a local failure.
//
// ModelPort (V5 attention side, V6 FFN side, V9 Engram rows, V3 decode):
//   - Rows are absolute positions. begin_chunk(rows) starts a super-chunk of
//     <= S rows; chunk-relative row r = position - rows.begin indexes every
//     ChunkLayout array until the next begin_chunk. Session state (window
//     rings, ratio-2 compressor tails, compressed KV and index keys, the Engram
//     token cache) is the session's.
//   - engram_prefetch(position, tokens): at request start, V9's submit() with
//     the <= 3 look-back tokens read from state.engram.token_cache; it MUST also
//     write token_cache[position .. position + N) with exactly the values the
//     decode path's engram.hash node writes per position (the official
//     NgramHashState caches compressed ids, token_map[id]), so later rows and
//     decode steps find their look-back there and the state equals the stepwise
//     state byte for byte. engram(layer, rows) at layers 1 and 14 right
//     before the span of those rows (<= M rows): V9 fill() + the gate kernel.
//   - embed(rows, tokens, collective): vocab-slice embedding, BF16 all-reduce,
//     the 4 HC copies and the identity pre-mix into ChunkLayout rows.
//   - attention(layer, span, collective): one M-row call (V5's C ABI with p0 =
//     begin, rows = end - begin, project_rows = window - begin, window_end =
//     full - begin). [begin, window): projection only (layer 20 with CED:
//     compressed KV + index keys); [window, full): window KV into the ring
//     only; [full, end): full rows (queries, Indexer, layer-20 candidates,
//     sparse attention, WO, the FFN-side HC: ffn_input, residual in hc, post,
//     comb, next pre). WO-B FP32 all-reduces and, at the index sources, one
//     int32 top-k list all-gather per span go through `collective` (S5 query
//     split: rank (p / 2048) % world scores full row p with all 32 index
//     heads; the lists are all-gathered in rank order; no score crosses the
//     link). Per-row results reused by later layers
//     (top-512 lists, candidates) live in the ChunkLayout arrays; nothing in
//     the span scratch (the phase region) survives to the next span.
//   - route(layer, rows, counts): V6 Router twin over the layer's FFN rows (<=
//     max_ffn_intervals disjoint ascending intervals of the super-chunk;
//     replicated, so both ranks get the same routes), act_quant of x, launches
//     the shared Expert, zeroes y; one host sync, then `counts` holds the rows
//     routed to each OWNED Expert (ascending id from the rank's first owned id).
//   - expert(layer, expert, weights): W4A8 GEMM of one owned Expert over all its
//     rows (queued in waves), y[row] += weight * Expert(x[row]) in FP32. The
//     driver calls owned Experts strictly in ascending id, exactly those with
//     count > 0, so y accumulates in the official order (MoE.forward); blocks
//     stay valid until the layer is synchronized.
//   - combine(layer, rows, collective): y FP32 all-reduce over the owners, +
//     shared Expert, BF16, hc_post into the hc rows.
//   - synchronize(): all device work issued so far has completed.
//   - position()/set_position(): the session position (the driver sets E after
//     the prefill rows); decode(token, collective) runs the last prompt token
//     as a normal decode step at the session position and returns its logits
//     (the serving replica instead runs the body with decode_last = false and
//     keeps the last token in its own step with sampling).
//
// ExpertStorePort (V7 Expert store v2; PackageStore below): prefill admission is
//   the streaming ring (it must hold one layer's owned set: >= experts / world slots; 384
//   column-split blocks with PrefillConfig::colsplit).
//   prefetch(layer, experts) is non-blocking; acquire(layer, expert) blocks for
//   that block only, pins it and returns its device-visible address;
//   release_layer(layer), called after the driver's device sync following the
//   layer's FFN, unpins its blocks, frees its ring slots (also prefetched blocks
//   no row used) and cancels its queued reads.
//
// CheckpointPort (M8 store with the V4.1 layout; prefill_checkpoints.hpp):
//   open(position, kind) before the first capture; capture(position, layer)
//   when `layer` has processed exactly the rows below `position` (the plan
//   splits spans there), device-ordered after them and before any later row of
//   that layer: copy the layer's ring rows and tails into the checkpoint;
//   close(position) after the last layer; discard() drops every open one. The
//   store owns the layout and the skip rules.
//
// Failure: any exception discards open checkpoints, releases the Expert store's
// live layers, aborts the collective and propagates; the slot's state is then
// undefined and the caller resets it (M8 reset(slot, full)).
#pragma once

#include "prefill_plan.hpp"

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iosfwd>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace mirage::experiments::deepseek_v41::serve {

struct SpanHead;

struct LogitsView final {
  const void* data{};   // the port's logits (V4.1: fp32 [129280] after the LM-head all-gather)
  std::size_t count{};
};

// M6 (docs/plans/deepseek-v41-dspark-drafter.md §1): the DSpark target export
// of the rows a run or span computed. Row j holds
// cat(mean_hc(h_37), mean_hc(h_38), mean_hc(h_39)) BF16 [15360] of position
// first_position + j, h_L the hc stream at layer L's attention input (the
// official Transformer.forward's main_hidden). A run exports its last
// min(N, main_hidden_rows, W) rows (W = PrefillConfig::window, 128 in V4.1: the
// CED cone computes no older row at the last layer), a span all w rows (rows
// >= usable are finite garbage). Device memory of the port; valid until the
// next run or span on the binding. data == nullptr: the port exports nothing
// (toy ports).
inline constexpr std::uint32_t main_hidden_layers[3] = {37, 38, 39};
inline constexpr std::size_t main_hidden_width = 3 * 5120;  // BF16 elements per row
inline constexpr std::size_t main_hidden_rows = 128;        // the drafter window: rows a run keeps
struct MainHiddenView final {
  const void* data{};
  std::size_t rows{};
  std::uint64_t first_position{};
  std::size_t row_stride_bytes{};
};

class CollectivePort {
 public:
  virtual ~CollectivePort() = default;
  [[nodiscard]] virtual std::uint32_t rank() const = 0;
  [[nodiscard]] virtual std::uint32_t world() const = 0;
  virtual void all_reduce_fp32(void* data, std::size_t count) = 0;  // in place, sum of the ranks
  virtual void all_reduce_bf16(void* data, std::size_t count) = 0;
  // Rank r's `bytes` at data + r * bytes are copied to every rank.
  virtual void all_gather(void* data, std::size_t bytes) = 0;
  // Stream-aware variants; default uses the port's bound stream (ignore `stream`).
  virtual void all_reduce_fp32_on(void* data, std::size_t count, void* /*stream*/) {
    all_reduce_fp32(data, count);
  }
  virtual void all_reduce_bf16_on(void* data, std::size_t count, void* /*stream*/) {
    all_reduce_bf16(data, count);
  }
  virtual void all_gather_on_stream(void* data, std::size_t bytes, void* /*stream*/) {
    all_gather(data, bytes);
  }
  virtual void abort() noexcept = 0;
};

class ModelPort {
 public:
  virtual ~ModelPort() = default;
  virtual void engram_prefetch(std::uint64_t position, std::span<const std::int64_t> tokens) = 0;
  virtual void begin_chunk(RowInterval rows) = 0;
  // Consumer preparation only: establish chunk coordinates without embedding
  // or clearing imported rows afterward. Read/write rows must lie within that
  // chunk (absolute positions); hidden is exactly rows*40960 BF16 bytes and
  // pre_mix is exactly rows*16 FP32 bytes, unchanged native representation.
  // Copies must finish before returning.
  virtual void begin_boundary_chunk(RowInterval rows) = 0;
  virtual void read_boundary_rows(RowInterval rows, std::span<std::byte> hidden,
                                  std::span<std::byte> pre_mix) = 0;
  virtual void write_boundary_rows(RowInterval rows, std::span<const std::byte> hidden,
                                   std::span<const std::byte> pre_mix) = 0;
  virtual void embed(RowInterval rows, std::span<const std::int64_t> tokens, CollectivePort& collective) = 0;
  virtual void engram(std::uint32_t layer, RowInterval rows, CollectivePort& collective) = 0;
  virtual void attention(std::uint32_t layer, const AttentionSpan& span, CollectivePort& collective) = 0;
  virtual void route(std::uint32_t layer, std::span<const RowInterval> rows, std::span<std::uint32_t> counts) = 0;
  // Queues one routed owned Expert, in ANY order (the driver submits in
  // arrival order), each exactly once per layer; y still accumulates in
  // ascending Expert id (V6), so the bits do not depend on the order.
  virtual void expert(std::uint32_t layer, std::uint32_t expert, const void* weights) = 0;
  // Starts the GEMMs of everything queued (and combines the complete
  // ascending prefix); combine() runs the rest. Never waits on the host.
  virtual void launch(std::uint32_t layer) = 0;
  // Prefill lookahead (speculative only): layer + 1's Router applied to this
  // layer's FFN input over `rows` (after route(layer)); writes the predicted
  // row count of each owned Expert. False: no prediction (e.g. the last layer).
  virtual bool predict(std::uint32_t layer, std::span<const RowInterval> rows, std::span<std::uint32_t> counts) = 0;
  virtual void combine(std::uint32_t layer, std::span<const RowInterval> rows, CollectivePort& collective) = 0;
  virtual void synchronize() = 0;
  [[nodiscard]] virtual std::uint64_t position() const = 0;
  virtual void set_position(std::uint64_t position) = 0;
  virtual LogitsView decode(std::int64_t token, CollectivePort& collective) = 0;

  // ---- small-span mode (PrefillDriver::run_span: w <= 8 rows, verify or a
  // tiny prefill turn; design deepseek-v41-speculative-decode.md §8.1 (A)) ----
  // expert(layer, e, nullptr) skips Expert e (an absent resident-only block of
  // a verify span): its (row, slot) pairs contribute +0, only invalid rows use it
  // (column split: only this rank's half is zeroed; such rows stay finite and
  // invalid, every other row keeps its bits).
  // The span's Router: route()'s counts plus the [rows][6] global Expert ids
  // on the host (V6 route_async + route_poll: a mapped flag, no stream sync).
  virtual void route_span(std::uint32_t layer, RowInterval rows, std::span<std::uint32_t> counts,
                          std::span<std::int32_t> ids) = 0;
  // Verify spans: before the span, keep what rows of [position, position +
  // rows) will overwrite (V5's per-layer journal, the Engram token-cache
  // entries); rollback_verify(accepted) restores what rows >= accepted wrote.
  virtual void begin_verify(std::uint64_t position, std::size_t rows) = 0;
  virtual void rollback_verify(std::size_t accepted) = 0;
  // A device event after the layer's combine, and the host wait for it (the
  // end-of-layer synchronize of the span mode, deferred to the set's release).
  virtual void fence(std::uint32_t layer) = 0;
  virtual void wait_fence(std::uint32_t layer) = 0;
  // After the last layer: final norm + LM head over the span rows and ONE
  // all-gather that also carries each rank's valid_rows (V3, §8.1 (B)/(C)).
  virtual SpanHead span_head(RowInterval rows, std::size_t valid_rows, CollectivePort& collective) = 0;

  // ---- M10: the span's FFN through the serve's prepared device-routed
  // Windows (TP4 decode Windows: every block of the layer pinned, the routes
  // resolved on the device). When window_layer(layer) is true the driver runs
  // the layer's FFN as route_device, window, finish_window (each a stream
  // enqueue, no host sync, no Expert set, no fence) instead of route_span /
  // acquire_set / expert / launch / combine / fence; rows >= 1 cannot miss
  // (nothing is resident-only), so valid stays w. Same bits as the set path:
  // the Window IS the decode's Expert node (the span's row identity gate).
  // end_span() runs after the span's synchronize (every span): the port
  // checks the Windows' status word and throws on an invalid route or a
  // nonfinite group sum (fail closed). Defaults: no Windows. ----
  [[nodiscard]] virtual bool window_layer(std::uint32_t layer) const {
    static_cast<void>(layer);
    return false;
  }
  virtual void route_device(std::uint32_t layer, RowInterval rows) {
    static_cast<void>(layer);
    static_cast<void>(rows);
  }
  virtual void window(std::uint32_t layer, RowInterval rows) {
    static_cast<void>(layer);
    static_cast<void>(rows);
  }
  virtual void finish_window(std::uint32_t layer, RowInterval rows) {
    static_cast<void>(layer);
    static_cast<void>(rows);
  }
  virtual void end_span() {}

  // ---- M6 DSpark target export (MainHiddenView above) ----
  // Right before attention(layer, span) of a target layer (main_hidden_layers
  // [third]): mean over the 4 hc copies of `rows` (chunk rows whose hc holds
  // this layer's input, i.e. [span.window, span.end) of that call) into export
  // rows [export_row, export_row + rows.size()), columns [third * 5120, +5120).
  // Stream-ordered with the port's other work, purely local (no collective).
  // Default: no export (main_hidden() returns an empty view).
  virtual void export_main_hidden(std::uint32_t layer, RowInterval rows, std::size_t export_row,
                                  std::size_t third) {
    static_cast<void>(layer);
    static_cast<void>(rows);
    static_cast<void>(export_row);
    static_cast<void>(third);
  }
  // The export buffer: data (>= main_hidden_rows rows) and its row stride;
  // rows/first_position are the driver's to fill.
  [[nodiscard]] virtual MainHiddenView main_hidden() const { return {}; }
};

struct SpanHead final {
  LogitsView logits;               // [w][vocab] row-major, valid until the next span or decode
  std::size_t usable_rows{};       // min over the ranks of valid_rows
  std::size_t row_stride_bytes{};  // bytes from one row's logits to the next
};

class ExpertStorePort {
 public:
  virtual ~ExpertStorePort() = default;
  virtual void prefetch(std::uint32_t layer, std::span<const std::uint32_t> experts) = 0;
  [[nodiscard]] virtual const void* acquire(std::uint32_t layer, std::uint32_t expert) = 0;
  // acquire() when the block is ready now (cache hit or a landed read), else
  // nullptr without reading, waiting or pinning.
  [[nodiscard]] virtual const void* try_acquire(std::uint32_t layer, std::uint32_t expert) = 0;
  // Blocks until one of `pending` (this layer's, all requested) is ready, pins
  // it as acquire() does and returns its index in `pending` and its block:
  // completion order. A pending block nobody is reading gets a read.
  struct Arrival final {
    std::size_t index{};
    const void* weights{};
  };
  [[nodiscard]] virtual Arrival acquire_any(std::uint32_t layer, std::span<const std::uint32_t> pending) = 0;
  // Speculative reads (prefill lookahead): behind every demand read, never
  // evicting cached blocks, never pinned; a guess its layer later demands
  // becomes demand, an unused one is dropped. Non-blocking.
  virtual void speculate(std::uint32_t layer, std::span<const std::uint32_t> experts) = 0;
  // Small-span mode: one cache-admission set per layer (V7 acquire_set(keys,
  // required)). experts[0, required) are read if missing and waited for;
  // experts[required, n) are resident-only (nullptr when absent at the call).
  // Pinned until release_set(layer); at most max_sets() sets live at once.
  virtual void acquire_set(std::uint32_t layer, std::span<const std::uint32_t> experts, std::size_t required,
                           std::span<const void*> blocks) = 0;
  virtual void release_set(std::uint32_t layer) = 0;
  [[nodiscard]] virtual std::size_t max_sets() const = 0;
  virtual void release_layer(std::uint32_t layer) = 0;
};

class CheckpointPort {
 public:
  virtual ~CheckpointPort() = default;
  virtual void open(std::uint64_t position, std::uint8_t kind) = 0;
  virtual void capture(std::uint64_t position, std::uint32_t layer) = 0;
  virtual void close(std::uint64_t position) = 0;
  virtual void discard() noexcept = 0;
};

// CollectivePort over a tp2_serving collective (V3's raw API: bool
// all_reduce_fp32/bf16(input, output, count, stream), bool all_gather_fp32(input,
// output, count, stream) with in place = input == output + rank * count, void
// abort() noexcept) bound to the stream the ports launch on.
template <typename Collective, typename Stream>
class BoundCollective final : public CollectivePort {
 public:
  BoundCollective(Collective& collective, Stream stream, std::uint32_t rank, std::uint32_t world)
      : collective_(collective), stream_(stream), rank_(rank), world_(world) {}
  [[nodiscard]] std::uint32_t rank() const override { return rank_; }
  [[nodiscard]] std::uint32_t world() const override { return world_; }
  void all_reduce_fp32(void* data, std::size_t count) override {
    ok(collective_.all_reduce_fp32(data, data, count, stream_), "FP32 all-reduce");
  }
  void all_reduce_bf16(void* data, std::size_t count) override {
    ok(collective_.all_reduce_bf16(data, data, count, stream_), "BF16 all-reduce");
  }
  void all_gather(void* data, std::size_t bytes) override {
    gather_on(data, bytes, stream_);
  }
  void all_reduce_fp32_on(void* data, std::size_t count, void* stream) override {
    const Stream s = stream != nullptr ? static_cast<Stream>(stream) : stream_;
    ok(collective_.all_reduce_fp32(data, data, count, s), "FP32 all-reduce");
  }
  void all_reduce_bf16_on(void* data, std::size_t count, void* stream) override {
    const Stream s = stream != nullptr ? static_cast<Stream>(stream) : stream_;
    ok(collective_.all_reduce_bf16(data, data, count, s), "BF16 all-reduce");
  }
  void all_gather_on_stream(void* data, std::size_t bytes, void* stream) override {
    gather_on(data, bytes, stream != nullptr ? static_cast<Stream>(stream) : stream_);
  }
  void abort() noexcept override { collective_.abort(); }

 private:
  void gather_on(void* data, std::size_t bytes, Stream stream) {
    if (bytes % 4 != 0) throw std::invalid_argument("V4.1 TP2 all-gather needs whole 4-byte words");
    auto* output = static_cast<unsigned char*>(data);
    ok(collective_.all_gather_fp32(output + static_cast<std::size_t>(rank_) * bytes, output, bytes / 4, stream),
       "all-gather");
  }
  static void ok(bool success, const char* what) {
    if (!success) throw std::runtime_error(std::string("V4.1 TP2 ") + what + " failed");
  }
  Collective& collective_;
  Stream stream_;
  std::uint32_t rank_, world_;
};

// ExpertStorePort over the owner pool's PackageRuntime (V7: prefetch(keys,
// Admission::stream) non-blocking, acquire_stream(key).device_block,
// try_acquire_stream(key, lease) -> bool, acquire_stream_any(keys, lease) ->
// index, speculate_prefill(keys, cap) -> reads started (v7l),
// release_stream_layer(layer) noexcept). Key is the runtime's
// ExpertKey {layer, expert}.
template <typename Runtime, typename Key, typename Admission>
class PackageStore final : public ExpertStorePort {
 public:
  // max_sets: lease sets the span mode may hold at once (the Activation's
  // demand_slots minus the decode's own; >= 1).
  PackageStore(Runtime& runtime, std::size_t max_keys, std::size_t max_sets = 1)
      : runtime_(runtime), max_sets_(max_sets < 1 ? 1 : max_sets) {
    keys_.reserve(max_keys);
    pending_.reserve(max_keys);
    sets_.reserve(max_sets_);
  }
  void prefetch(std::uint32_t layer, std::span<const std::uint32_t> experts) override {
    if (experts.size() > keys_.capacity()) throw std::invalid_argument("V4.1 prefetch lists too many Experts");
    keys_.clear();
    for (const auto expert : experts) keys_.push_back(Key{layer, expert});
    static_cast<void>(runtime_.prefetch(std::span<const Key>(keys_), Admission::stream));
  }
  [[nodiscard]] const void* acquire(std::uint32_t layer, std::uint32_t expert) override {
    return address(runtime_.acquire_stream(Key{layer, expert}));
  }
  [[nodiscard]] const void* try_acquire(std::uint32_t layer, std::uint32_t expert) override {
    Lease lease{};
    return runtime_.try_acquire_stream(Key{layer, expert}, lease) ? address(lease) : nullptr;
  }
  [[nodiscard]] Arrival acquire_any(std::uint32_t layer, std::span<const std::uint32_t> pending) override {
    if (pending.empty() || pending.size() > pending_.capacity())
      throw std::invalid_argument("V4.1 acquire_any pending list differs");
    pending_.clear();
    for (const auto expert : pending) pending_.push_back(Key{layer, expert});
    Lease lease{};
    const std::size_t index = runtime_.acquire_stream_any(std::span<const Key>(pending_), lease);
    if (index >= pending.size()) throw std::runtime_error("V4.1 acquire_any returned no pending key");
    return {index, address(lease)};
  }
  void speculate(std::uint32_t layer, std::span<const std::uint32_t> experts) override {
    if (experts.empty()) return;
    if (experts.size() > keys_.capacity()) throw std::invalid_argument("V4.1 speculate lists too many Experts");
    keys_.clear();
    for (const auto expert : experts) keys_.push_back(Key{layer, expert});
    static_cast<void>(runtime_.speculate_prefill(std::span<const Key>(keys_), keys_.size()));
  }
  void release_layer(std::uint32_t layer) override { runtime_.release_stream_layer(layer); }
  void acquire_set(std::uint32_t layer, std::span<const std::uint32_t> experts, std::size_t required,
                   std::span<const void*> blocks) override {
    if (experts.size() > keys_.capacity() || blocks.size() != experts.size() || required > experts.size() ||
        sets_.size() >= max_sets_)
      throw std::invalid_argument("V4.1 acquire_set arguments differ");
    keys_.clear();
    for (const auto expert : experts) keys_.push_back(Key{layer, expert});
    auto set = runtime_.acquire_set(std::span<const Key>(keys_), required, Admission::cache);
    const auto leased = set.experts();
    if (leased.size() != experts.size()) throw std::runtime_error("V4.1 acquire_set returned another key count");
    for (std::size_t index = 0; index < leased.size(); ++index) blocks[index] = address(leased[index]);
    sets_.emplace_back(layer, std::move(set));
  }
  void release_set(std::uint32_t layer) override {
    for (auto it = sets_.begin(); it != sets_.end(); ++it)
      if (it->first == layer) {
        it->second.release();
        sets_.erase(it);
        return;
      }
    throw std::invalid_argument("V4.1 release_set of a layer without a set");
  }
  [[nodiscard]] std::size_t max_sets() const override { return max_sets_; }

 private:
  using LeaseSet = std::remove_cvref_t<decltype(std::declval<Runtime&>().acquire_set(
      std::declval<std::span<const Key>>(), std::size_t{}, std::declval<Admission>()))>;
  using Lease = std::remove_cvref_t<decltype(std::declval<Runtime&>().acquire_stream(std::declval<Key>()))>;
  template <typename LeaseLike>
  static const void* address(const LeaseLike& lease) {
    if constexpr (std::is_pointer_v<std::remove_cvref_t<decltype(lease.device_block)>>)
      return lease.device_block;
    else
      return reinterpret_cast<const void*>(static_cast<std::uintptr_t>(lease.device_block));
  }

  Runtime& runtime_;
  std::size_t max_sets_;
  std::vector<Key> keys_, pending_;
  std::vector<std::pair<std::uint32_t, LeaseSet>> sets_;
};

struct PrefillResult final {
  std::uint64_t position{};  // session position afterwards: P + N
  LogitsView logits{};       // the last token's logits (decode_last), else empty
  // M6: the last min(rows run, main_hidden_rows, window) rows' target export
  // (the rows this run computed, i.e. without the decode_last token: the
  // decode Plan exports that one as its output 3). Empty when the port exports
  // nothing.
  MainHiddenView main_hidden{};
  std::uint64_t checkpoints{}, spans{}, expert_calls{};
  std::uint64_t prefetched_layers{}, on_demand_layers{};
  std::uint64_t speculated_layers{}, speculated_experts{};  // prefill lookahead
  double milliseconds{};
};

// M2 phase timing (MIRAGE_V41_PREFILL_TRACE=1 in the bindings). With a trace
// set, the driver synchronizes the model after every phase and books the wall
// time per layer and phase. This SERIALIZES the run (phases add up instead of
// overlapping): a measurement mode, compare with an untraced run of the same
// turn. io_wait is the time blocked in the Expert store; expert is the GEMM
// work of the acquired Experts (one synchronize per Expert); combine includes
// the owner all-reduce and finish. Request-level phases (embed, decode, Engram
// request, checkpoints, prefetch issue) are booked on row `layers`.
enum class TracePhase : std::uint8_t {
  embed, engram, attention, route, io_wait, expert, combine, checkpoint, decode, other, count
};
struct PrefillTrace final {
  static constexpr std::size_t phases = static_cast<std::size_t>(TracePhase::count);
  explicit PrefillTrace(std::uint32_t layers) : ms(layers + 1) {}
  void reset() noexcept;
  void add(std::uint32_t layer, TracePhase phase, double milliseconds) noexcept;
  // "v41_prefill_trace rank=R rows=N wall_ms=W <phase>_ms=..." then one
  // "v41_prefill_trace_layer" line per layer with any time booked.
  void print(std::ostream& out, std::uint32_t rank, std::uint64_t rows, double wall_ms) const;
  std::vector<std::array<double, phases>> ms;  // [layer (+1 request row)][phase]
};

// Small-span mode (design deepseek-v41-speculative-decode.md §8.1 (A)): w <= 8
// rows at the session position, one span per layer, no plan, no checkpoints.
struct SpanRequest final {
  std::uint64_t position{};  // p0, the session position
  std::size_t rows{};        // w, 1..max_span_rows
  bool verify{};             // rows >= 1 speculative: resident-only Experts, rollback kept
};
struct SpanResult final {
  std::size_t valid_rows{};   // this rank's first invalid row (w if none); row 0 is never invalid
  std::size_t usable_rows{};  // min over the ranks (from span_head's all-gather)
  LogitsView logits{};        // [w][vocab], rows < usable_rows meaningful
  std::size_t row_stride_bytes{};
  MainHiddenView main_hidden{};  // M6: all w rows (row j = position p0 + j); rows < usable meaningful
  double milliseconds{};
  // Verify spans, this rank, all layers: keys of rows >= 1 acquired as required
  // (SpecFault::all), and the misses of rows >= 1 the cap admitted (capped all).
  std::size_t extra_required_keys{};
  std::size_t cap_misses{};
  // Row j's logits (vocab entries).
  [[nodiscard]] LogitsView row(std::size_t j, std::size_t rows) const {
    return {static_cast<const unsigned char*>(logits.data) + j * row_stride_bytes, logits.count / rows};
  }
};
// D2: 16 rows (was 8) so suffix-extended drafts (suffix_drafter.hpp) reach 15
// tokens. Must equal MIRAGE_V41_PREFILL_SPAN_ROWS (prefill_ffn_v41.cuh) and
// kernels::max_rows (mxfp4_colsplit_v41.cuh); v41_serve.cpp static_asserts the
// protocol / drafter bounds (docs/plans/deepseek-v41-d2-span16.md).
inline constexpr std::size_t max_span_rows = 16;

// Verify spans' Expert misses (MIRAGE_V41_SPEC_FAULT in the bindings). row0: only
// row 0's Experts are required, the other rows' are resident-only (a miss makes
// its rows invalid). all: every row's Experts are required, the misses of all
// rows are read together in the layer's one acquire_set; with a cap, at most
// `cap` misses of rows >= 1 per verify span, admitted row by row in row order
// (rows past the cap stay resident-only). Never changes the bits of a valid row.
enum class SpecFault : std::uint8_t { row0, all };
inline constexpr std::size_t spec_fault_unlimited = std::numeric_limits<std::size_t>::max();

class PrefillDriver final {
 public:
  // `max_tokens` / `max_checkpoints`: the largest request, for which the plan
  // storage is reserved here (no request-time allocation beyond it).
  PrefillDriver(PrefillConfig config, ModelPort& model, ExpertStorePort& store, CollectivePort& collective,
                CheckpointPort& checkpoints, std::uint64_t max_tokens, std::size_t max_checkpoints);

  // Plan and execute one request on this rank; both ranks call it with equal
  // arguments (the replica sends them over the control link).
  PrefillResult run(const PrefillRequest& request, std::span<const std::int64_t> tokens);
  // Token-free consumer entry; positions/checkpoints are admitted by the caller.
  PrefillResult run_consumer(std::uint64_t position, std::uint64_t rows,
                            std::span<const CheckpointTarget> checkpoints);
  // Synchronous borrowed callbacks. Import runs after begin_boundary_chunk;
  // export runs after the last FFN and device sync. Each must complete all
  // copies before returning; borrowed rows/port may not escape the call.
  // The bridge owns bounded staging and uses read/write_boundary_rows.
  using BoundaryTransfer = std::function<void(RowInterval, ModelPort&)>;
  void set_boundary_import(BoundaryTransfer transfer) { boundary_import_ = std::move(transfer); }
  void set_boundary_export(BoundaryTransfer transfer) { boundary_export_ = std::move(transfer); }
  // Execute a plan built by plan_prefill for `tokens` (its caps must fit this
  // driver's configuration).
  PrefillResult execute(const PrefillPlan& plan, std::span<const std::int64_t> tokens);

  // Opt-in observer of each FFN layer's routes on this rank (the serve route
  // log): called right after route(), before any Expert block is requested,
  // with the layer, the rank's first owned id, the rows routed to each owned
  // Expert (ascending id) and whether the layer runs on demand. Empty (the
  // default): one branch per layer, nothing else.
  using RouteObserver =
      std::function<void(std::uint32_t layer, std::uint32_t first_owned, std::span<const std::uint32_t> counts,
                         bool on_demand)>;
  void set_route_observer(RouteObserver observer) { route_observer_ = std::move(observer); }
  void set_ced(bool on) noexcept { config_.ced = on; }
  // Re-validate every plan before executing it (tests, gates).
  void set_validate(bool on) noexcept { validate_ = on; }
  // One span of w <= 8 rows (verify or a tiny prefill turn): per layer the
  // Router, ONE acquire_set (row 0's Experts required, the rest resident-only
  // for verify), the Experts (absent ones skipped: their rows are invalid from
  // that layer on), combine, a fence; a layer's set is released behind its
  // fence when the store needs the slot (no end-of-layer synchronize). A layer
  // the model serves through a prepared Window (ModelPort::window_layer, M10)
  // runs route_device / window / finish_window instead: no set, no fence.
  // Leaves the session position at p0 + w.
  SpanResult run_span(const SpanRequest& request, std::span<const std::int64_t> tokens);
  // Mandatory after every verify span (also for accepted == w, a no-op then):
  // keep rows < accepted (1 <= accepted <= the span's usable rows); position
  // p0 + accepted. Nothing else may run on the session in between.
  void rollback_span(std::size_t accepted);
  [[nodiscard]] bool binding_ready() const noexcept { return !running_ && !failed_ && !span_verify_; }
  // M2 phase timing (nullptr: off, the default). The trace must outlive the runs.
  void set_trace(PrefillTrace* trace) noexcept { trace_ = trace; }
  // Lever 1 (MIRAGE_V41_PREFILL_OVERLAP in the bindings): Experts in arrival
  // order (ready blocks first, then misses as their reads complete) instead
  // of ascending ids with blocking acquires. Same bits either way; off by
  // default until the int11 window measures it.
  void set_overlap(bool on) noexcept { overlap_ = on; }
  // Step 2 (MIRAGE_V41_PREFILL_LOOKAHEAD in the bindings): after an on-demand
  // layer's Router, speculative reads of the next layer's predicted Experts
  // when that layer is on demand too. Never changes the bits; off by default.
  void set_lookahead(bool on) noexcept { lookahead_ = on; }
  // Verify spans' Expert misses (see SpecFault); row0 by default.
  void set_spec_fault(SpecFault mode, std::size_t cap = spec_fault_unlimited) noexcept {
    spec_fault_ = mode;
    spec_fault_cap_ = cap;
  }
  [[nodiscard]] SpecFault spec_fault() const noexcept { return spec_fault_; }
  [[nodiscard]] std::size_t spec_fault_cap() const noexcept { return spec_fault_cap_; }
  [[nodiscard]] const PrefillConfig& config() const noexcept { return config_; }
  [[nodiscard]] const PrefillPlan& last_plan() const noexcept { return plan_; }

 private:
  void run_ffn(const PrefillPlan& plan, const Step& step, PrefillResult& result);
  // M6: the export of an attention step's rows that lie in the run's exported
  // tail [tail, end); counts the rows per target layer for the closing check.
  void export_tail(const Step& step, std::uint64_t tail, std::array<std::uint64_t, 3>& exported);
  void run_arrivals(std::uint32_t layer, PrefillResult& result);
  void speculate_next(const PrefillPlan& plan, const Step& step, PrefillResult& result);
  void span_ffn(std::uint32_t layer, RowInterval rows, bool verify, std::size_t& valid);
  void release_sets(std::size_t keep);
  void release_live_layers() noexcept;
  // Trace only: synchronize the model, then book the time since `start`.
  void book(std::uint32_t layer, TracePhase phase, std::chrono::steady_clock::time_point start);
  [[nodiscard]] std::chrono::steady_clock::time_point mark() const noexcept {
    return trace_ ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
  }

  PrefillConfig config_;
  ModelPort& model_;
  ExpertStorePort& store_;
  CollectivePort& collective_;
  CheckpointPort& checkpoints_;
  PrefillPlan plan_;
  std::uint32_t first_owned_{}, owned_{};
  std::vector<std::uint32_t> owned_ids_, counts_, touched_, pending_;
  std::vector<std::uint32_t> live_layers_;  // prefetched or acquired, not yet released
  BoundaryTransfer boundary_import_, boundary_export_;
  RouteObserver route_observer_;
  bool validate_{};
  PrefillTrace* trace_{};
  bool overlap_{};
  bool lookahead_{};
  std::vector<std::uint32_t> predicted_counts_, predicted_;
  // Small-span mode.
  std::vector<std::int32_t> span_ids_;          // [w][6]
  std::vector<std::uint32_t> span_keys_;        // owned Experts in row order (first row that routes them)
  std::array<std::size_t, max_span_rows> span_row_end_{};  // span_keys_ end of row j's keys
  std::vector<const void*> span_blocks_;
  std::vector<std::uint32_t> live_sets_;        // layers with a set, oldest first
  std::uint64_t span_position_{};
  std::size_t span_rows_{}, span_usable_{};
  bool span_verify_{};
  bool running_{}, failed_{};
  SpecFault spec_fault_{SpecFault::row0};
  std::size_t spec_fault_cap_{spec_fault_unlimited};
  std::size_t span_budget_{}, span_extra_required_{}, span_cap_misses_{};
};

// ---- TP2 gate probe ---------------------------------------------------------
// One process per rank runs every case in every mode and compares against the
// first mode, the scalar stepwise reference (design §3.4 gate: states, logits,
// next 16 tokens). The V4.1 harness (V3's v41_serve) supplies the hooks;
// scratchpad v8_gate.sh runs it on both hosts and compares the ranks.
struct ProbeHooks final {
  std::function<void()> reset;  // empty slot: zero state, position 0, no checkpoints
  // One decode step at the session position. want: return the greedy token and
  // write the logits digest; otherwise state only (returns -1).
  std::function<std::int64_t(std::int64_t token, bool want, std::uint64_t* digest)> step;
  std::function<void(std::uint8_t kind)> checkpoint;       // M8 checkpoint at the session position
  std::function<std::uint64_t()> state_digest;             // every session-state buffer
  std::function<std::uint64_t(std::uint64_t position)> checkpoint_digest;  // 0: none there
  std::function<std::int64_t(const LogitsView& logits, std::uint64_t* digest)> logits;  // greedy + digest
  std::function<void()> synchronize;
};

// span: the prompt through run_span (<= 8 rows, non-verify), capped at every
// checkpoint, which the store takes between spans as in the scalar mode.
// verify: the same with verify spans, each committed with rollback_span(usable
// rows) and continued from there (exercises the rollback journal and the
// driver's SpecFault policy against the scalar reference).
enum class ProbeMode : std::uint8_t { scalar, layer, ced, span, verify };

struct ProbeCase final {
  std::uint64_t prefix{};  // P: one state-only prefill run first (CED in the ced mode, layer-major otherwise)
  std::uint64_t tokens{};  // N
  std::vector<CheckpointTarget> checkpoints;  // in (P, E]; default_checkpoints()
  std::size_t generate{16};
  std::int64_t seed{671};
};

// Periodic multiples of `interval` in (P, E], a shared-prefix pair (one odd, one
// even position) and the turn checkpoint at E = P + N - 1.
[[nodiscard]] std::vector<CheckpointTarget> default_checkpoints(std::uint64_t prefix, std::uint64_t tokens,
                                                                std::uint64_t interval = 8192);
// Deterministic synthetic prompt (SplitMix64; the V4-0731 gate's generator).
[[nodiscard]] std::vector<std::int64_t> synthetic_tokens(std::int64_t seed, std::size_t length,
                                                         std::uint64_t vocab = 129280);
// MIRAGE_V41_PREFILL_GATE_CASES="P:N,P:N,..." (default "0:300,0:3000,0:20000,3000:300"),
// MIRAGE_V41_PREFILL_GATE_MODES="scalar,layer,ced" (the first is the reference),
// MIRAGE_V41_PREFILL_GATE_GENERATE=16, MIRAGE_SESSION_CHECKPOINT_INTERVAL=8192.
[[nodiscard]] std::vector<ProbeCase> probe_cases_from_environment();
[[nodiscard]] std::vector<ProbeMode> probe_modes_from_environment();

// Prints one "v41_prefill_gate ..." line per (case, mode) and a final
// "v41_prefill_gate_result=PASS|FAIL runs=R mismatches=M" line; returns PASS.
bool run_prefill_probe(ProbeHooks& hooks, PrefillDriver& driver, std::span<const ProbeCase> cases,
                       std::span<const ProbeMode> modes, std::ostream& out);

}  // namespace mirage::experiments::deepseek_v41::serve
