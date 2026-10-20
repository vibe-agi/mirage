#pragma once
#include "pipeline_link.hpp"
#include "pipeline_session.hpp"

namespace mirage::experiments::deepseek_v41::serve {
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
