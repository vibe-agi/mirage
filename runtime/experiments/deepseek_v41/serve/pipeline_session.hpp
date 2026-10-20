#pragma once
#include "pipeline_stage.hpp"
#include "pipeline_target.hpp"
#include "prefill_bindings.hpp"
#include "../../../modules/model_runtime/model_runtime.hpp"
#include "../../../modules/tp2_serving/resident_protocol.hpp"
#include <functional>

namespace mirage::experiments::deepseek_v41::serve {
namespace pipeline_model = model_runtime_candidate;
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
// Shared by the CPU fake-platform fixture and the CUDA executor. Each call is
// the ordinary complete ModelSession::run(1); external copies finish first.
struct PipelineCopies {
  std::function<void(void*,std::span<const std::byte>)> upload;
  std::function<void(std::span<std::byte>,const void*)> download;
  std::function<void()> synchronize;
};
inline void validate_pipeline_ports(StageSpec spec,const pipeline_model::ModelSession& session) {
  validate_stage_spec(spec);
  const auto tensor=[](pipeline_model::BufferView b,ScalarType dtype,std::initializer_list<std::int64_t> shape,std::size_t bytes) {
    if(!b.device || b.dtype!=dtype || b.rank!=shape.size() || b.bytes!=bytes) throw std::runtime_error("pipeline port descriptor differs");
    std::size_t i=0;for(auto n:shape) if(b.shape[i++]!=n) throw std::runtime_error("pipeline port shape differs");
  };
  if(session.input_count()!=(spec.stage==0?1U:2U) || session.output_count()!=(spec.stage==0?2U:3U))
    throw std::runtime_error("pipeline port arity differs");
  if(spec.stage==0) tensor(session.input(0),ScalarType::int64,{1},8);
  tensor(spec.stage==0?session.output(0):session.input(0),ScalarType::bf16,{1,4,5120},40960);
  tensor(spec.stage==0?session.output(1):session.input(1),ScalarType::fp32,{1,4},16);
  if(spec.stage==1) {
    tensor(session.output(0),ScalarType::bf16,{1,5120},10240);
    tensor(session.output(1),ScalarType::fp32,{1,129280},517120);
    tensor(session.output(2),ScalarType::int64,{1},8);
  }
}
inline void pipeline_producer_step(pipeline_model::ModelSession& session,std::int64_t token,const PipelineCopies& io,
                            std::span<std::byte> hidden,std::span<std::byte> pre_mix) {
  if(token<0 || token>=129280 || hidden.size()!=40960 || pre_mix.size()!=16) throw std::invalid_argument("producer boundary differs");
  io.upload(session.input(0).device,std::as_bytes(std::span(&token,1)));io.synchronize();
  session.run(1);
  io.download(hidden,session.output(0).device);io.download(pre_mix,session.output(1).device);io.synchronize();
}
inline std::int64_t pipeline_consumer_step(pipeline_model::ModelSession& session,const PipelineCopies& io,
    std::span<const std::byte> hidden,std::span<const std::byte> pre_mix) {
  if(hidden.size()!=40960 || pre_mix.size()!=16) throw std::invalid_argument("consumer boundary differs");
  io.upload(session.input(0).device,hidden);io.upload(session.input(1).device,pre_mix);io.synchronize();
  session.run(1);
  std::int64_t token{};io.download(std::as_writable_bytes(std::span(&token,1)),session.output(2).device);io.synchronize();
  if(token<0 || token>=129280) throw std::runtime_error("consumer greedy output differs");
  return token;
}
// GPU implementation below; host fixtures implement this narrow execution
// seam with ordinary ModelSessions on a fake ExecutionPlatform.
class PipelineStageExecution {
 public:
  virtual ~PipelineStageExecution()=default;
  virtual StageSpec spec() const noexcept=0;
  virtual void producer_step(std::int64_t,std::span<std::byte>,std::span<std::byte>)=0;
  virtual std::int64_t consumer_step(std::span<const std::byte>,std::span<const std::byte>)=0;
  virtual std::int64_t draw(const tp2_serving::SamplingWords&,std::uint64_t)=0;
  virtual PrefillResult run_prefill(std::span<const std::int64_t>,std::span<const CheckpointTarget>)=0;
  virtual PrefillResult run_consumer(std::uint64_t,std::uint64_t,std::span<const CheckpointTarget>)=0;
  virtual void boundary_import(PrefillDriver::BoundaryTransfer)=0;
  virtual void boundary_export(PrefillDriver::BoundaryTransfer)=0;
  virtual tp2_serving::ReplicaStateSnapshot snapshot(std::size_t) const=0;
  virtual std::size_t active() const=0;
  virtual void abort() noexcept=0;
};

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
  PrefillResult run_prefill(std::span<const std::int64_t> t,std::span<const CheckpointTarget> c) override {return prefill().run(t,c);}
  PrefillResult run_consumer(std::uint64_t p,std::uint64_t n,std::span<const CheckpointTarget> c) override {return prefill().run_consumer(p,n,c);}
  void boundary_import(PrefillDriver::BoundaryTransfer f) override {prefill().set_boundary_import(std::move(f));}
  void boundary_export(PrefillDriver::BoundaryTransfer f) override {prefill().set_boundary_export(std::move(f));}
  deepseek_v4_state::SessionStates& states();
  tp2_serving::ReplicaStateSnapshot snapshot(std::size_t) const override;
  std::size_t active() const override;
  void abort() noexcept override;
 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
} // namespace mirage::experiments::deepseek_v41::serve
