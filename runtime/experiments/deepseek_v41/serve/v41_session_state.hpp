// DeepSeek-V4.1 session-state layout for exact rollback and the auxiliary slot
// (the V4.1 "M8 checkpoint layout"). The store is the generic
// v4st::SessionStates (experiments/deepseek_v4/v4_session_state.hpp); this
// header only classifies the V4.1 Plan's session-state buffers and is passed
// as `Config::layout`.
//
// V4.1 state (deepseek_v41_plan.py; the rank-local Plans keep the names and
// replicate every buffer on both ranks), max_positions = N:
//   state.layer.L.window_kv            bf16 [128, 512], L = 0..39: the window ring
//                                      (position q in row q % 128) -> window
//   state.layer.L.compressor_{kv,score}_tail  fp32 [2, 512], L = 2, 8, 14 (ratio 2:
//                                      the open group) -> tail, ratio 2 (the store
//                                      skips them at even positions)
//   state.layer.L.compressed_kv        bf16 [N / r, 512], L = 2, 8, 14 (r = 2), 20 (r = 1)
//   state.layer.L.index_k              bf16 [N / r, 128], same layers
//                                      -> append_only, ratio r = N / rows (row g holds
//                                      group g, which depends only on tokens < (g + 1) r)
//   state.engram.token_cache           int64 [N] (row p = compressed token p; the hash
//                                      at p reads rows p-3..p) -> append_only, ratio 1
//   state.layer.L.index_topk           int32 [T, 512], index-source layers, and
//   state.layer.20.candidates          the layer-20 candidate set: rewritten by every
//                                      forward before any read -> scratch
// Anything else is refused: a V4.1 buffer without a classification must not be
// checkpointed "whole" by accident (a checkpoint would silently cost its size).
//
// A checkpoint is the 40 rings and the 6 tails: 40 x 128 x 1 KiB + 6 x 4 KiB =
// 5,267,456 bytes, independent of N. The auxiliary slot of S positions costs
// the rings, the tails and ceil(S / r) rows of every append-only buffer (about
// 105 MiB at S = 32,768).
#pragma once

#include "../../deepseek_v4/v4_session_state.hpp"

#include <charconv>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace mirage::experiments::deepseek_v41_state {

namespace v4st = mirage::experiments::deepseek_v4_state;

inline constexpr std::size_t window_rows = 128;
inline constexpr std::size_t kv_width = 512;
inline constexpr std::size_t index_width = 128;

// The layer of "state.layer.<L>.<name>" (-1 for other ids) and the name.
struct StateName final {
  std::int32_t layer{-1};
  std::string_view name;
};

[[nodiscard]] inline StateName parse_state_name(std::string_view id) {
  constexpr std::string_view layer_prefix = "state.layer.";
  constexpr std::string_view state_prefix = "state.";
  const auto at = id.rfind(layer_prefix);
  if (at != std::string_view::npos) {
    const auto rest = id.substr(at + layer_prefix.size());
    const auto dot = rest.find('.');
    std::int32_t layer = -1;
    if (dot != std::string_view::npos) {
      const auto [end, error] = std::from_chars(rest.data(), rest.data() + dot, layer);
      if (error == std::errc{} && end == rest.data() + dot && layer >= 0)
        return {layer, rest.substr(dot + 1)};
    }
    return {-1, id};
  }
  const auto state = id.rfind(state_prefix);
  return {-1, state == std::string_view::npos ? id : id.substr(state + state_prefix.size())};
}

// Classify the V4.1 Plan's session-state buffers (the Config::layout hook of
// v4st::SessionStates). `aux_positions` 0: no auxiliary slot.
[[nodiscard]] inline std::vector<v4st::Region> layout_v41(const std::vector<v4st::StateView>& views,
                                                          std::uint64_t aux_positions,
                                                          std::uint64_t max_positions) {
  using v4st::ensure;
  using v4st::Role;
  ensure(max_positions >= 2, "V4.1 session capacity differs");
  const auto rows_for = [](std::uint64_t positions, std::uint64_t ratio) {
    return static_cast<std::size_t>((positions + ratio - 1) / ratio);
  };
  std::vector<v4st::Region> result;
  result.reserve(views.size());
  for (const auto& view : views) {
    ensure(view.device != nullptr && view.bytes != 0 && view.rows != 0 && view.bytes % view.rows == 0,
           "V4.1 session-state buffer differs");
    const auto [layer, name] = parse_state_name(view.id);
    v4st::Region region{};
    region.id = view.id;
    region.device = view.device;
    region.bytes = view.bytes;
    region.row_bytes = view.bytes / view.rows;
    region.layer = layer;
    const auto all = aux_positions ? view.bytes : 0;
    const auto append_only = [&](std::size_t width_bytes) {
      ensure(layer >= 0 && region.row_bytes == width_bytes && max_positions % view.rows == 0,
             "V4.1 append-only state shape differs");
      const auto ratio = max_positions / view.rows;
      ensure(ratio == 1 || ratio == 2, "V4.1 compression ratio differs");
      region.role = Role::append_only;
      region.ratio = static_cast<int>(ratio);
      region.checkpoint_bytes = 0;
      region.aux_bytes = aux_positions ? std::min(view.bytes, rows_for(aux_positions, ratio) * region.row_bytes) : 0;
    };
    if (name == "window_kv") {
      ensure(layer >= 0 && view.rows == window_rows && region.row_bytes == kv_width * 2,
             "V4.1 window ring shape differs");
      region.role = Role::window;
      region.checkpoint_bytes = view.bytes;
      region.aux_bytes = all;
    } else if (name == "compressor_kv_tail" || name == "compressor_score_tail") {
      ensure(layer >= 0 && view.rows == 2 && region.row_bytes == kv_width * 4,
             "V4.1 ratio-2 compressor tail shape differs");
      region.role = Role::tail;
      region.ratio = 2;
      region.checkpoint_bytes = view.bytes;
      region.aux_bytes = all;
    } else if (name == "compressed_kv") {
      append_only(kv_width * 2);
    } else if (name == "index_k") {
      append_only(index_width * 2);
    } else if (layer < 0 && name == "engram.token_cache") {
      ensure(view.rows == max_positions && region.row_bytes == sizeof(std::int64_t),
             "V4.1 Engram token cache shape differs");
      region.role = Role::append_only;
      region.ratio = 1;
      region.checkpoint_bytes = 0;
      region.aux_bytes = aux_positions ? std::min(view.bytes, rows_for(aux_positions, 1) * region.row_bytes) : 0;
    } else if (name == "index_topk" || (layer == 20 && name == "candidates")) {
      region.role = Role::scratch;
      region.checkpoint_bytes = 0;
      region.aux_bytes = 0;
    } else {
      throw std::runtime_error("V4.1 session-state buffer " + view.id +
                               " has no rollback classification (v41_session_state.hpp)");
    }
    result.push_back(std::move(region));
  }
  return result;
}

}  // namespace mirage::experiments::deepseek_v41_state
