#pragma once
#include "pipeline_serving.hpp"
#include "pipeline_target.hpp"
#include "prefill_bindings.hpp"
#include "../../../modules/model_runtime/model_runtime.hpp"
#include "../../../modules/tp2_serving/resident_protocol.hpp"
#include <functional>

namespace mirage::experiments::deepseek_v41::serve {
struct PipelineRankResources {
  StageSpec spec;
  pipeline_model::ModelRuntime& runtime;
  PackageRuntime& expert_pool;
  backends::deepseek_v41_ffn::ActivationInput& activation;
  std::filesystem::path activation_manifest;
  CollectiveHooks collectives; // communicator owner must outlive these resources
  std::shared_ptr<void> owner;
  AdmittedPipelineRank admitted;
};
// One pinned body, sized by the admitted ledger. Share body() with exactly one
// PipelineLink or WorkerChannel and its Bridge; no second whole-frame staging.
class PipelineBoundaryBuffer final {
 public:
  explicit PipelineBoundaryBuffer(const PipelineRankResources&);
  ~PipelineBoundaryBuffer();
  PipelineBoundaryBuffer(const PipelineBoundaryBuffer&)=delete;
  std::span<std::byte> body() const noexcept;
 private:
  std::shared_ptr<void> owner_;
  void* data_{};
};
PipelineRankResources activate_pipeline_rank(const AdmittedPipelineRank&,const CollectiveHooks&);
inline pipeline_model::ConversationStateConfig pipeline_bank_config(const AdmittedPipelineRank& admitted) {
  const auto& projection=admitted.activation();
  pipeline_model::ConversationStateConfig result;
  result.count=4;
  result.max_reserved_bytes=projection.budget_term("runtime_state_bank");
  for(const int layer:{2,8,14,20,24,28,32,36})
    if(layer>=static_cast<int>(admitted.spec.layer_begin) && layer<static_cast<int>(admitted.spec.layer_end))
      result.lane_state_buffers.push_back("state.layer."+std::to_string(layer)+".index_topk");
  if(admitted.spec.stage==1) result.lane_state_buffers.push_back("state.layer.20.candidates");
  return result;
}
class PipelineStageSession final : public PipelineStageExecution {
 public:
  explicit PipelineStageSession(PipelineRankResources);
  ~PipelineStageSession();
  PipelineStageSession(const PipelineStageSession&)=delete;
  StageSpec spec() const noexcept override;
  void producer_step(std::int64_t,std::span<std::byte>,std::span<std::byte>) override;
  std::int64_t consumer_step(std::span<const std::byte>,std::span<const std::byte>) override;
  std::int64_t draw(const tp2_serving::SamplingWords&,std::uint64_t completed_position) override;
  PrefillSession& prefill();
  PrefillResult run_prefill(std::span<const std::int64_t>,std::span<const CheckpointTarget>) override;
  PrefillResult run_consumer(std::uint64_t,std::uint64_t,std::span<const CheckpointTarget>) override;
  void boundary_import(PrefillDriver::BoundaryTransfer) override;
  void boundary_export(PrefillDriver::BoundaryTransfer) override;
  deepseek_v4_state::SessionStates& states();
  tp2_serving::ReplicaStateSnapshot snapshot(std::size_t) const override;
  std::size_t active() const override;
  void abort() noexcept override;
 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
} // namespace mirage::experiments::deepseek_v41::serve
