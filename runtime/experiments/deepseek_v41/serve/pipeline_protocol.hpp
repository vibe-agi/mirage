#pragma once
#include <array>

#include "../../../modules/expert_transport/transport.hpp"
#include "prefill_plan.hpp"

namespace mirage::experiments::deepseek_v41::serve {
namespace pipeline_wire = mirage::expert_transport;
inline constexpr std::size_t pipeline_descriptor_size = 96;
inline constexpr std::size_t pipeline_hidden_row_bytes = 40960,
                             pipeline_pre_mix_row_bytes = 16;
inline constexpr std::uint32_t pipeline_frame_rows = 256,
                               pipeline_chunk_rows = 32768;
inline constexpr std::uint64_t pipeline_history_positions = 1048576;
// Lanes per stage the wire admits: TP2 x PP2 lanes 0..1, TP4 stages 0..3
// (module A2). A link/channel further binds its own world (PipelineConnection).
inline constexpr std::uint32_t pipeline_wire_max_tp_world = 4;
inline constexpr std::size_t pipeline_body_capacity = 96 + 256 * 40976;
inline constexpr pipeline_wire::FrameLimits pipeline_frame_limits{pipeline_body_capacity,0,pipeline_frame_rows};
struct PipelineKey {
  std::uint64_t transaction{}, generation{}, position{};
  std::uint32_t slot{}, tp_rank{};
  friend bool operator==(const PipelineKey&, const PipelineKey&) = default;
};
enum class Operation : std::uint32_t {
  select = 1,
  reset,
  fork,
  restore,
  checkpoint,
  decode,
  draw,
  prefill_begin,
  boundary,
  prefill_end,
  health,
  close
};
struct BoundaryPart {
  PipelineKey key;
  std::uint32_t total_rows{}, row_offset{}, rows{};
  std::span<const std::byte> hidden, pre_mix;
};
struct PipelineCompletion {
  PipelineKey key;
  std::uint64_t final_position{};
  std::int64_t token{-1};
  pipeline_wire::Digest bank_digest{};
};
struct PipelineMutation {
  Operation operation{Operation::select};
  PipelineKey key;
  std::uint32_t source_slot{};
  std::uint64_t checkpoint_position{};
  std::uint32_t checkpoint_kind{};
  bool full_reset{};
};
// Frozen BE wire descriptor (not a serialized C++ object):
// u32 version=1/op/tp_rank/slot; u64 transaction/generation/position;
// u32 total_rows/row_offset/rows/checkpoint_count; contract[32]; u64 zero.
// Tensor bytes are untouched little-endian: all hidden rows, then all pre_mix
// rows. DECODE prefixes tensors with i64 token/u32 want/u32 zero (16 bytes).
// DRAW carries three opaque i64 SamplingWords at the completed position, with
// the same transaction/generation/slot as its last successful DECODE.
struct Descriptor {
  Operation operation{Operation::health};
  PipelineKey key;
  std::uint32_t total_rows{}, row_offset{}, rows{}, checkpoint_count{};
  pipeline_wire::Digest contract{};
};
// Request and reply view. Tensor spans alias caller storage. Checkpoints have a
// frozen 16-byte entry: BE u64 position/u32 kind/u32 zero, never a C++ struct.
struct Message {
  Descriptor descriptor;
  std::span<const std::byte> hidden, pre_mix;
  std::span<const CheckpointTarget> checkpoints;
  std::span<const std::byte> encoded_checkpoints;
  std::int64_t token{};
  bool want{};
  std::array<std::int64_t, 3> sampling{};
  PipelineMutation mutation;
  PipelineCompletion completion;
  std::uint64_t available{};
  bool refuse{}, cancel{};
  bool reply{};
  CheckpointTarget checkpoint(std::size_t index) const;
};
std::size_t encode_message(std::span<std::byte>, const Message&);
Message decode_message(std::span<const std::byte>, bool reply = false);
// Stage-local TP agreement before collectives. Ignores tensor bytes, which may
// differ across TP lanes, but requires complementary ranks and identical
// control.
using WorkerCommandDescriptor = std::array<std::byte, 128>;
WorkerCommandDescriptor worker_command_descriptor(const Message&);
bool worker_commands_agree(const WorkerCommandDescriptor&,
                           const WorkerCommandDescriptor&);
bool worker_commands_agree(const Message&, const Message&);
enum class WorkerState { idle, receiving_prefill, executing, failed, closed };
class WorkerTransaction final {
 public:
  WorkerState state() const noexcept { return state_; }
  // Inventory seeded from admitted SessionStates; unseeded banks are useful
  // for pure codec fixtures only. Production must seed all four before ready.
  // Reseed actual inventory after a successful mutation and completed();
  // compute completions advance the seeded bank internally.
  void seed_bank(std::uint32_t slot, std::uint64_t generation,
                 std::uint64_t position, std::uint64_t capacity);
  void begin_prefill(PipelineKey, std::uint32_t,
                     std::span<const CheckpointTarget>);
  void accept_boundary(PipelineKey, std::uint32_t offset, std::uint32_t rows);
  // Wire-facing overloads additionally bind each repeated total to BEGIN.
  void accept_boundary(const BoundaryPart&);
  void end_prefill(PipelineKey, std::uint32_t total_rows);
  void end_prefill(PipelineKey);
  void decode(PipelineKey);
  void control(Operation, PipelineKey);
  void completed();
  void fail() noexcept { state_ = WorkerState::failed; }
  void close() noexcept { state_ = WorkerState::closed; }

 private:
  void require(bool);
  void validate_key(PipelineKey);
  struct Bank {
    std::uint64_t generation{}, position{}, capacity{};
    bool seeded{};
  };
  std::array<Bank, 4> banks_{};
  WorkerState state_{WorkerState::idle};
  PipelineKey key_{};
  std::uint32_t total_{}, received_{};
  std::uint64_t last_transaction_{};
  bool advances_{}, drawable_{};
  Operation operation_{Operation::health};
  PipelineKey last_decode_{};
};
}  // namespace mirage::experiments::deepseek_v41::serve
