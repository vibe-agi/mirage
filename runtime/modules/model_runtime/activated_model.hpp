#pragma once

#include "mirage/kernel_plugin.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace mirage::model_runtime_candidate {

enum class BufferStorage : std::uint8_t {
  input,
  scratch,
  session_state,
  output,
};

enum class NodeKind : std::uint8_t {
  resident,
  router,
  routed_expert,
};

struct BufferSpec {
  std::string buffer_id;
  BufferStorage storage;
  ScalarType dtype;
  std::uint32_t rank;
  std::array<std::int64_t, 4> shape{};
  std::array<std::int64_t, 4> element_strides{};
  std::size_t bytes;
  std::size_t alignment;
  std::size_t live_from;
  std::size_t live_through;
};

struct ResidentOperandSpec {
  std::string view_id;
  std::size_t offset;
  std::size_t bytes;
  ScalarType dtype;
  std::uint32_t rank;
  std::array<std::int64_t, 4> shape{};
  std::array<std::int64_t, 4> element_strides{};
  // Bound outside this Package's Resident image (the root index's
  // shared_operands): offset is 0 and the Plugins' pointer comes from the
  // activation's SharedOperandBinding of the same view_id.
  bool shared{false};
};

// A Resident view of one ModelRuntime handed to another of the same process
// (ModelRuntime::export_operand -> activation of the borrowing Package): the
// pointer exactly as its own Plugins receive it, its Plan descriptor, and the
// owner that keeps the bytes alive for the borrower's life. The borrowing
// Plan's operand descriptor must equal this one field for field.
struct SharedOperandBinding {
  std::string view_id;
  const void* device{nullptr};
  std::size_t bytes{0};
  ScalarType dtype{ScalarType::unknown};
  std::uint32_t rank{0};
  std::array<std::int64_t, 4> shape{};
  std::array<std::int64_t, 4> element_strides{};
  std::shared_ptr<const void> owner;
};

struct NodeSpec {
  std::string node_id;
  NodeKind kind;
  std::string operation_id;
  std::string kernel_id;
  std::vector<std::size_t> dependencies;
  std::vector<std::size_t> inputs;
  std::vector<std::size_t> outputs;
  std::vector<std::size_t> mutable_state;
  std::vector<std::size_t> resident_operands;
  std::size_t workspace_bytes;
  std::size_t workspace_alignment;
};

struct RoutedDomainSpec {
  std::string domain_id;
  std::uint32_t layer_id;
  std::size_t router_node;
  std::size_t expert_node;
  std::size_t route_ids_buffer;
  std::size_t route_weights_buffer;
  std::uint32_t expert_id_start;
  std::uint32_t expert_count;
  std::size_t top_k;
  std::string expert_kernel_id;
  std::string quantization_id;
  std::size_t expert_pool;
  // Expert-parallel ownership: the ids of the domain this Package's pool
  // holds (the whole domain unless the Plan declares a subset). Router ids
  // still range over the whole domain; only an Expert store that serves the
  // owned subset may run a partially owned domain.
  std::uint32_t owned_expert_start{};
  std::uint32_t owned_expert_count{};
  // Fixed routed rows (the Plan's routed_domains[].rows, = the route buffers'
  // rows): the Runtime reads rows x top_k route ids and launches the Expert
  // node with tokens = rows whatever the step's tokens is; 0 = the step's
  // tokens (every target Plan). Defaulted: existing aggregate inits stay.
  std::size_t fixed_rows{0};
};

struct PlanSpec {
  std::uint32_t kernel_plugin_abi{kernel_plugin_abi_v1};
  std::string target_sm;
  std::size_t max_sessions;
  std::uint64_t max_positions;
  std::vector<BufferSpec> buffers;
  std::vector<ResidentOperandSpec> resident_operands;
  std::vector<NodeSpec> nodes;
  std::vector<RoutedDomainSpec> routed_domains;
  std::vector<std::size_t> output_buffers;
};

// The owner retains the already-verified Resident Package mapping/allocation.
// device_base is the pointer Plugins consume. No source-checkpoint path or
// parsing concern crosses this seam.
struct ResidentImage {
  const void* device_base{nullptr};
  std::size_t bytes{0};
  std::shared_ptr<const void> owner;
};

struct ActivatedModel {
  PlanSpec plan;
  ResidentImage resident;
  // One binding per Plan operand marked `shared`, none else (validated by
  // ModelRuntime::activate; the Package loader checks the root declaration).
  // Defaulted so two-member aggregate initializations stay warning-free.
  std::vector<SharedOperandBinding> shared_operands{};
};

}  // namespace mirage::model_runtime_candidate
