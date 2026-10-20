#pragma once
#include "pipeline_link.hpp"
#include "pipeline_stage.hpp"
#include "prefill_bindings.hpp"
#include "../../../modules/model_runtime/model_runtime.hpp"
#include "../../../modules/tp2_serving/resident_protocol.hpp"

namespace mirage::experiments::deepseek_v41::serve {
namespace pipeline_model = model_runtime_candidate;
// Keep this host interface independent of the concrete native stage class.
// Otherwise GCC can speculatively devirtualize into the CUDA implementation
// and introduce native link dependencies in the CPU controller library.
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

// Both objects borrow the single caller-owned pinned body. It is also the
// link/channel body: no second tensor/frame allocation. Owner outlives both.
struct PipelineProducerHooks {
  std::function<PipelineKey()> next_key; // shared allocator with Task8 mutators
  std::function<void(const PipelineCompletion&)> completed; // actual local + remote inventory
};
class PipelineBridge final {
 public:
  PipelineBridge(PipelineStageExecution&,PipelineLink&,std::span<std::byte>,PipelineProducerHooks);
  std::int64_t step(std::int64_t,bool);
  std::int64_t draw(const tp2_serving::SamplingWords&,std::uint64_t);
  PrefillResult prefill(std::span<const std::int64_t>,std::span<const CheckpointTarget>);
  tp2_serving::ReplicaStateSnapshot snapshot(std::size_t) const;
  tp2_serving::MemoryGuard::Snapshot remote_health();
  void abort() noexcept;
 private:
  PipelineKey next_key();
  void complete(const PipelineCompletion&,PipelineKey,std::uint64_t);
  PipelineStageExecution& stage_;
  PipelineLink& link_;
  std::span<std::byte> body_;
  PipelineProducerHooks hooks_;
  PipelineKey draw_key_{};
  bool drawable_{};
  std::atomic_bool busy_{},failed_{};
};
struct PipelineConsumerHooks {
  // Required stage-local TP command agreement; invoked before any execution.
  std::function<void(const Message&)> agree;
  // Actual all-bank digest provider, never a default/zero-digest stand-in.
  std::function<PipelineCompletion(PipelineKey,std::int64_t)> completion;
  std::function<void(const PipelineMutation&)> mutate;
  std::function<tp2_serving::MemoryGuard::Snapshot()> health;
};
class PipelineWorker final {
 public:
  PipelineWorker(PipelineStageExecution&,PipelineWorkerChannel&,PipelineConsumerHooks);
  // One top-level command; PREFILL owns BEGIN/boundary/END until GPU completion.
  // false after CLOSE. Caller owns fail-stop process/communicator lifecycle.
  bool serve_one();
  void abort() noexcept;
 private:
  void seed();
  PipelineCompletion complete(PipelineKey,std::int64_t,std::uint64_t,bool mutation=false);
  PipelineStageExecution& stage_;
  PipelineWorkerChannel& channel_;
  PipelineConsumerHooks hooks_;
  WorkerTransaction transaction_;
  bool failed_{};
};
} // namespace mirage::experiments::deepseek_v41::serve
