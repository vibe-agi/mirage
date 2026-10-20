// CheckpointPort of the layer-major prefill driver over the M8 checkpoint store
// (experiments/deepseek_v4/v4_session_state.hpp, used by V4.1 with the V4.1
// layout: Config::layout = layout_v41). A checkpoint at C holds, per layer, its
// window ring rows and compressor tails; layer L's regions are copied when the
// driver reports that layer L has processed exactly the rows below C.
#pragma once

#include "prefill_driver.hpp"
#include "v4_session_state.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace mirage::experiments::deepseek_v41::serve {

class SessionCheckpoints final : public CheckpointPort {
 public:
  // Every region a checkpoint holds must name its layer (Region::layer);
  // anything else fails closed here.
  SessionCheckpoints(deepseek_v4_state::SessionStates& states, std::uint32_t layers)
      : SessionCheckpoints(states, layers, {}) {}

  // Empty coverage accepts all declared layer indices. Explicit
  // coverage uses global IDs and must include every checkpoint-held region.
  SessionCheckpoints(deepseek_v4_state::SessionStates& states, std::uint32_t layers,
                     std::span<const std::uint32_t> present_layers)
      : states_(states), by_layer_(layers), present_(layers, present_layers.empty()) {
    for (const auto layer : present_layers) {
      if (layer >= layers || present_[layer])
        throw std::invalid_argument("V4.1 checkpoint coverage differs");
      present_[layer] = true;
    }
    const auto& regions = states_.regions();
    for (std::size_t index = 0; index < regions.size(); ++index) {
      const auto& region = regions[index];
      if (region.checkpoint_bytes == 0) continue;
      if (region.layer < 0 || static_cast<std::uint32_t>(region.layer) >= layers)
        throw std::invalid_argument("V4.1 checkpoint region " + region.id + " belongs to no layer");
      if (!present_[static_cast<std::size_t>(region.layer)])
        throw std::invalid_argument("V4.1 checkpoint region outside present layers");
      by_layer_[static_cast<std::size_t>(region.layer)].push_back(index);
    }
  }

  void open(std::uint64_t position, std::uint8_t kind) override {
    if (kind > 2) throw std::invalid_argument("V4.1 checkpoint kind differs");
    if (std::any_of(pending_.begin(),pending_.end(),[&](const auto& item){return item.position==position;}))
      throw std::invalid_argument("V4.1 checkpoint already open");
    Pending pending{position, std::vector<bool>(by_layer_.size(), false)};
    states_.open(position, static_cast<deepseek_v4_state::CheckpointKind>(kind));
    pending_.push_back(std::move(pending));
  }
  void capture(std::uint64_t position, std::uint32_t layer) override {
    if (layer >= by_layer_.size() || !present_[layer]) throw std::invalid_argument("V4.1 checkpoint layer differs");
    auto& pending = opened(position);
    if (pending.captured[layer]) throw std::invalid_argument("V4.1 checkpoint layer captured twice");
    states_.capture(position, by_layer_[layer]);
    pending.captured[layer]=true;
  }
  void close(std::uint64_t position) override {
    const auto& pending=opened(position);
    for(std::size_t layer=0;layer<by_layer_.size();++layer)
      if(!by_layer_[layer].empty() && !pending.captured[layer])
        throw std::runtime_error("V4.1 checkpoint missing layer capture");
    states_.close(position);
    std::erase_if(pending_,[&](const auto& item){return item.position==position;});
  }
  void discard() noexcept override {
    try {
      states_.discard_open();
      pending_.clear();
    } catch (...) {
    }
  }

 private:
  struct Pending final { std::uint64_t position; std::vector<bool> captured; };
  Pending& opened(std::uint64_t position) {
    for(auto& item:pending_) if(item.position==position) return item;
    throw std::invalid_argument("V4.1 checkpoint is not open");
  }
  deepseek_v4_state::SessionStates& states_;
  std::vector<std::vector<std::size_t>> by_layer_;
  std::vector<bool> present_;
  std::vector<Pending> pending_;
};

// The checkpoints the store wants for a run from its position `from` to `to`
// (the prefill end E): every hinted or periodic position in (from, to], with
// its kind (what the V4-0731 loop takes one by one with wanted()/next_boundary()).
inline std::vector<CheckpointTarget> checkpoint_targets(const deepseek_v4_state::SessionStates& states,
                                                        std::uint64_t from, std::uint64_t to) {
  std::vector<CheckpointTarget> targets;
  for (auto at = from; at < to;) {
    at = states.next_boundary(at, to);
    if (const auto kind = states.wanted(at)) targets.push_back({at, static_cast<std::uint8_t>(*kind)});
  }
  return targets;
}

}  // namespace mirage::experiments::deepseek_v41::serve
