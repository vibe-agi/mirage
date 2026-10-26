#pragma once

// M9b: the DSpark drafter behind the session replica's draft hooks
// (tp2_serving::ReplicaHooks::draft / draft_truncate / draft_fork /
// draft_clear; docs/plans/deepseek-v41-dspark-drafter.md §5.1, §5.3).
//
// The replica names committed rows ([anchor - rows + 1, anchor] of a slot) and
// the anchor token; this bridge knows which target export backs them: the
// decode step's session output 3 (one row), the prefill run's exported tail
// (PrefillResult::main_hidden) or the verify span's rows (SpanResult::
// main_hidden, rows 0 .. kept-1 after the commit). The serve's hooks note each
// export right after the forward that produced it (note_step / note_rows); the
// draft step then checks that the rows the replica commits are exactly the
// exported ones (fail closed), fences the device (`fence`: the target's
// streams must have written the export before the drafter's stream reads it),
// binds the slot's drafter state and runs DsparkDrafter::draft_step with the
// last min(rows, window) rows. Host-only: the serve binds cuCtxSynchronize as
// the fence; tests bind nothing.
//
// Rank identity: every rank runs the same calls with the same arguments (the
// replica's frames), so the drafter states and drafts agree across ranks; the
// replica checks rank 0's VERIFY drafts against each follower's.
//
// TODO(M9a): an append-only entry (window update without the block, the head
// and the Markov chain) for `want == false` requests (prefill pieces, state-only
// steps): today they run a full draft_step whose drafts are discarded.

#include "dspark_drafter.hpp"
#include "prefill_driver.hpp"

#include "../../../modules/tp2_serving/session_replica.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace mirage::experiments::deepseek_v41::serve::dspark {

class DrafterBridge final {
 public:
  using Fail = std::function<void(const std::string&)>;

 private:
  struct Export final {
    const void* data{};
    std::size_t rows{};
    std::uint64_t first_position{};
    std::size_t row_stride_bytes{};
  };
  static void require(bool condition, const char* what) {
    if (!condition) throw std::runtime_error(std::string("DSpark bridge: ") + what);
  }
  // M11: MIRAGE_V41_DSPARK_TIMING=1 splits every draft call on this rank (host wall):
  // the export fence, the drafter's uploads, run(E) (enqueue + completion, including
  // the waits of its collectives for the other ranks), the readbacks; a
  // `[v41-dspark-bridge]` line every 64 calls with the means since the start.
  struct Timing final {
    using Clock = std::chrono::steady_clock;
    bool on{[] {
      const char* value = std::getenv("MIRAGE_V41_DSPARK_TIMING");
      return value != nullptr && value[0] == '1';
    }()};
    std::uint64_t calls{}, rows{};
    double fence_ms{}, upload_ms{}, run_ms{}, readback_ms{}, total_ms{}, max_total_ms{};
    void add(Clock::time_point begin, Clock::time_point fenced, const DraftStepTiming& split, std::size_t count) {
      const auto end = Clock::now();
      const double total = std::chrono::duration<double, std::milli>(end - begin).count();
      fence_ms += std::chrono::duration<double, std::milli>(fenced - begin).count();
      upload_ms += split.upload_ms;
      run_ms += split.run_ms;
      readback_ms += split.readback_ms;
      total_ms += total;
      max_total_ms = std::max(max_total_ms, total);
      rows += count;
      if (++calls % 64 != 0) return;
      const double n = static_cast<double>(calls);
      std::fprintf(stderr,
                   "[v41-dspark-bridge] calls=%llu rows_mean=%.2f fence_ms=%.3f upload_ms=%.3f run_ms=%.3f "
                   "readback_ms=%.3f draft_ms=%.3f other_ms=%.3f max_ms=%.3f (mean per call since start)\n",
                   static_cast<unsigned long long>(calls), static_cast<double>(rows) / n, fence_ms / n,
                   upload_ms / n, run_ms / n, readback_ms / n, total_ms / n,
                   (total_ms - fence_ms - upload_ms - run_ms - readback_ms) / n, max_total_ms);
    }
  };
  template <class Run> auto guarded(const char* what, Run&& run) -> decltype(run()) {
    try {
      return run();
    } catch (const std::exception& error) {
      if (fail_) fail_(std::string(what) + error.what());
      throw;
    }
  }

 public:
  // V2 coupled drafts: sets the drafter's sampling for the next draft step
  // (the request's words) and, with nullopt, back to greedy. The serve binds
  // the plugin's ActivationInput::dspark_sampling (MIRAGE_V41_DSPARK_COUPLED=1).
  using SetSampling = std::function<void(const std::optional<tp2_serving::SamplingWords>&)>;

  // `fence`: completes every stream's device work (may be empty). `fail`: the
  // serve's fatal-error path (the peer may wait in a collective this rank
  // never reaches); run before the error propagates (may be empty).
  // `set_sampling`: empty = coupled drafts unavailable (a request carrying
  // sampling words then fails closed).
  DrafterBridge(DsparkDrafter& drafter, std::function<void()> fence, Fail fail = {}, SetSampling set_sampling = {})
      : drafter_(drafter), fence_(std::move(fence)), fail_(std::move(fail)), set_sampling_(std::move(set_sampling)) {}
  [[nodiscard]] bool can_couple() const noexcept { return static_cast<bool>(set_sampling_); }

  // The decode step at `position` exported its row (session output 3, bf16 [1, width]).
  void note_step(std::uint64_t position, const model::BufferView& view) {
    const auto width = drafter_.geometry().main_hidden_width;
    require(view.device != nullptr && view.dtype == mirage::ScalarType::bf16 && view.bytes == width * 2,
            "the session's main_hidden port differs from the drafter's width");
    last_ = Export{view.device, 1, position, width * 2};
    joint_.fill(Export{});
  }
  // A prefill run or verify span exported `view` (its first_position and rows set).
  void note_rows(const MainHiddenView& view) {
    joint_.fill(Export{});
    if (view.data == nullptr || view.rows == 0) {
      last_ = Export{};
      return;
    }
    const auto width = drafter_.geometry().main_hidden_width;
    require(view.row_stride_bytes % 2 == 0 && view.row_stride_bytes >= width * 2,
            "the exported main_hidden row stride differs from the drafter's width");
    last_ = Export{view.data, view.rows, view.first_position, view.row_stride_bytes};
  }
  // J1: a joint verify span exported bank `slot`'s rows (`view`, its first
  // position the bank's); the JOINT_COMMIT's draft step of that slot reads
  // them (once). Call note_joint_begin() first: the span replaced every export.
  void note_joint_begin() {
    last_ = Export{};
    joint_.fill(Export{});
  }
  void note_joint(std::size_t slot, const MainHiddenView& view) {
    require(slot < joint_.size() && view.data != nullptr && view.rows != 0, "joint main_hidden export differs");
    const auto width = drafter_.geometry().main_hidden_width;
    require(view.row_stride_bytes % 2 == 0 && view.row_stride_bytes >= width * 2,
            "the exported main_hidden row stride differs from the drafter's width");
    joint_[slot] = Export{view.data, view.rows, view.first_position, view.row_stride_bytes};
  }
  [[nodiscard]] bool has_export() const noexcept { return last_.data != nullptr; }

  // ReplicaHooks::draft.
  tp2_serving::ReplicaDraft draft(const tp2_serving::ReplicaDraftRequest& request) {
    const auto& geometry = drafter_.geometry();
    require(request.rows >= 1 && request.anchor + 1 >= request.rows && request.token >= 0,
            "draft request rows or token differ");
    const auto rows = std::min(request.rows, geometry.window);
    const auto first = request.anchor + 1 - rows;
    tp2_serving::ReplicaDraft reply;
    // Near the Plan's last positions the window cannot take the rows: skip
    // (deterministic on every rank; the drafts are never bit-gated).
    if (request.anchor > geometry.max_positions - rows) return reply;
    // J1: a joint verify's bank reads its own rows of the span's export.
    const bool joint = request.slot < joint_.size() && joint_[request.slot].data != nullptr;
    const Export source = joint ? joint_[request.slot] : last_;
    if (joint) joint_[request.slot] = Export{};
    require(source.data != nullptr && source.first_position <= first &&
                first - source.first_position < source.rows && first + rows <= source.first_position + source.rows,
            "the committed rows are not the target's last main_hidden export");
    const auto* base = static_cast<const std::byte*>(source.data) +
                       static_cast<std::size_t>(first - source.first_position) * source.row_stride_bytes;
    const auto begin = timing_.on ? Timing::Clock::now() : Timing::Clock::time_point{};
    if (fence_) fence_();
    const auto fenced = timing_.on ? Timing::Clock::now() : begin;
    drafter_.bind(request.slot);
    DraftStepRequest step;
    step.anchor = request.anchor;
    step.anchor_token = request.token;
    step.main_hidden = base;
    step.rows = rows;
    step.row_stride = source.row_stride_bytes / 2;
    step.on_host = false;
    DraftStepTiming split;
    // V2: a sampled request's draft step draws coupled drafts; the drafter is
    // back to greedy afterwards whatever happens (the words never outlive the call).
    require(!request.sampling || (request.want && set_sampling_),
            "coupled drafts requested without the coupled drafter (MIRAGE_V41_DSPARK_COUPLED=1 on every rank)");
    struct Coupled final {
      const SetSampling* set{};
      ~Coupled() {
        if (set != nullptr) (*set)(std::nullopt);
      }
    } coupled;
    if (request.sampling) {
      coupled.set = &set_sampling_;
      set_sampling_(request.sampling);
    }
    const auto result = drafter_.draft_step(step, timing_.on ? &split : nullptr);
    if (timing_.on) timing_.add(begin, fenced, split, rows);
    if (!request.want) return reply;  // the window update was the point
    // D2: the drafter's reply holds its block (5 rows, arrays of max_block_rows); the
    // replica's reply (max_draft_rows = 16) is larger, so bound by both.
    reply.count = std::min({result.count, tp2_serving::max_draft_rows, result.drafts.size()});
    std::copy_n(result.drafts.begin(), reply.count, reply.drafts.begin());
    std::copy_n(result.confidence.begin(), reply.count, reply.confidence.begin());
    return reply;
  }
  // ReplicaHooks::draft_truncate / draft_fork / draft_clear.
  void truncate(std::size_t slot, std::uint64_t position) { static_cast<void>(drafter_.truncate(slot, position)); }
  void fork(std::size_t from, std::size_t to, std::uint64_t position) {
    if (position == 0) {
      drafter_.clear(to);
      return;
    }
    drafter_.fork(from, to);
    static_cast<void>(drafter_.truncate(to, position));
  }
  void clear(std::size_t slot) { drafter_.clear(slot); }
  // ReplicaHooks::draft_save / draft_restore (M14): one saved row set at a
  // time; a restore names the saved slot and consumes it (fails closed
  // otherwise). The rows are clamped to the window as draft() clamps them.
  void save(std::size_t slot, std::uint64_t first, std::size_t rows) {
    require(rows >= 1, "saved drafter rows differ");
    rows = std::min(rows, drafter_.geometry().window);
    saved_ = Saved{slot, first, rows, drafter_.save_rows(slot, first, rows)};
  }
  void restore(std::size_t slot) {
    require(saved_.has_value() && saved_->slot == slot, "no saved drafter rows for this slot");
    const auto saved = std::move(*saved_);
    saved_.reset();
    drafter_.restore_rows(saved.slot, saved.first, saved.rows, saved.bytes);
  }

  // The hooks, each failing fatally (`fail`) before its error propagates,
  // including M14's save/restore (used only when configure_speculation sets
  // ReplicaHooks::draft_ahead: MIRAGE_V41_FOLLOWER_AHEAD=1).
  void install(tp2_serving::ReplicaHooks& hooks) {
    hooks.draft_save = [this](std::size_t slot, std::uint64_t first, std::size_t rows) {
      guarded("DSpark drafter save failed: ", [&] { save(slot, first, rows); return 0; });
    };
    hooks.draft_restore = [this](std::size_t slot) {
      guarded("DSpark drafter restore failed: ", [&] { restore(slot); return 0; });
    };
    hooks.draft = [this](const tp2_serving::ReplicaDraftRequest& request) {
      return guarded("DSpark draft step failed: ", [&] { return draft(request); });
    };
    hooks.draft_truncate = [this](std::size_t slot, std::uint64_t position) {
      guarded("DSpark drafter truncate failed: ", [&] { truncate(slot, position); return 0; });
    };
    hooks.draft_fork = [this](std::size_t from, std::size_t to, std::uint64_t position) {
      guarded("DSpark drafter fork failed: ", [&] { fork(from, to, position); return 0; });
    };
    hooks.draft_clear = [this](std::size_t slot) {
      guarded("DSpark drafter clear failed: ", [&] { clear(slot); return 0; });
    };
  }

 private:
  DsparkDrafter& drafter_;
  std::function<void()> fence_;
  Fail fail_;
  SetSampling set_sampling_;
  Export last_;
  std::array<Export, 8> joint_{};  // J1: per slot, the joint verify span's rows
  Timing timing_;
  struct Saved final {
    std::size_t slot{};
    std::uint64_t first{};
    std::size_t rows{};
    std::vector<std::byte> bytes;
  };
  std::optional<Saved> saved_;
};

}  // namespace mirage::experiments::deepseek_v41::serve::dspark
