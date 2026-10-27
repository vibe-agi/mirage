#pragma once
#include "pipeline_link.hpp"
#include "pipeline_stage.hpp"
#include <sstream>
#include <string>
#include <vector>
#include "prefill_bindings.hpp"
#include "../../../modules/model_runtime/model_runtime.hpp"
#include "../../../modules/tp2_serving/resident_protocol.hpp"

namespace mirage::tp2_serving { struct ReplicaHooks; class ControlLink; }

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
// Generic input ordinals follow buffer-table order. Native layer19.ffn_pre
// precedes layer19.output; node input order does not define session ordinals.
// Outputs instead follow the schema2 explicitly ordered named output list.
inline constexpr std::size_t pipeline_consumer_pre_mix_input=0;
inline constexpr std::size_t pipeline_consumer_hidden_input=1;
// The boundary and terminal ports of one stage session: the producer (stage
// 0) takes the token and returns the layer-(b-1) hc rows and pre-mix weights;
// the consumer (the last stage) takes those two and returns the three head
// ports. A TP4 last stage holding layers 37..39 also exports the DSpark
// main_hidden row (A1 keeps the full Plan's output 3); nothing reads it while
// speculation is off across stages. Shared by the TP2 x PP2 stages
// (StageSpec) and module A2's TP4 stages (PipelinePlacement).
inline void validate_pipeline_port_shapes(StageSpec spec,const pipeline_model::ModelSession& session,
                                          bool main_hidden=false) {
  const auto tensor=[spec](std::string_view port,pipeline_model::BufferView b,ScalarType dtype,
      std::initializer_list<std::int64_t> shape,std::size_t bytes) {
    bool matches=b.device && b.dtype==dtype && b.rank==shape.size() && b.bytes==bytes;
    std::size_t i=0;for(auto n:shape) if(b.shape[i++]!=n) matches=false;
    if(matches) return;
    const auto type=[](ScalarType t) {
      switch(t) {
        case ScalarType::bf16:return std::string("bf16");
        case ScalarType::fp16:return std::string("fp16");
        case ScalarType::fp32:return std::string("fp32");
        case ScalarType::int64:return std::string("int64");
        default:return "scalar("+std::to_string(static_cast<unsigned>(t))+")";
      }
    };
    std::ostringstream message;
    message<<"pipeline stage="<<spec.stage<<" tp_rank="<<spec.tp_rank<<' '<<port
           <<" descriptor differs: expected device=non-null dtype="<<type(dtype)
           <<" rank="<<shape.size()<<" shape=[";
    i=0;for(auto n:shape){if(i++)message<<',';message<<n;}
    message<<"] bytes="<<bytes<<"; observed device="<<(b.device?"non-null":"null")
           <<" dtype="<<type(b.dtype)<<" rank="<<b.rank<<" shape=[";
    for(i=0;i<std::min<std::uint32_t>(b.rank,4);++i){if(i)message<<',';message<<b.shape[i];}
    message<<"] bytes="<<b.bytes;
    throw std::runtime_error(message.str());
  };
  const auto expected_inputs=spec.stage==0?1U:2U,expected_outputs=spec.stage==0?2U:(main_hidden?4U:3U);
  if(session.input_count()!=expected_inputs || session.output_count()!=expected_outputs)
    throw std::runtime_error("pipeline stage="+std::to_string(spec.stage)+" port arity differs: expected inputs="+
      std::to_string(expected_inputs)+" outputs="+std::to_string(expected_outputs)+"; observed inputs="+
      std::to_string(session.input_count())+" outputs="+std::to_string(session.output_count()));
  if(spec.stage==0) {
    tensor("input[0] token (input.token_id)",session.input(0),ScalarType::int64,{1},8);
    tensor("output[0] hidden (activation.layer.19.output)",session.output(0),ScalarType::bf16,{1,4,5120},40960);
    tensor("output[1] pre_mix (activation.layer.19.ffn_pre)",session.output(1),ScalarType::fp32,{1,4},16);
  } else {
    tensor("input[0] pre_mix (activation.layer.19.ffn_pre)",session.input(pipeline_consumer_pre_mix_input),ScalarType::fp32,{1,4},16);
    tensor("input[1] hidden (activation.layer.19.output)",session.input(pipeline_consumer_hidden_input),ScalarType::bf16,{1,4,5120},40960);
    tensor("output[0] final_hidden (output.final_hidden)",session.output(0),ScalarType::bf16,{1,5120},10240);
    tensor("output[1] logits (output.logits)",session.output(1),ScalarType::fp32,{1,129280},517120);
    tensor("output[2] greedy_token (output.greedy_token)",session.output(2),ScalarType::int64,{1},8);
    if(main_hidden) tensor("output[3] main_hidden (output.main_hidden)",session.output(3),ScalarType::bf16,{1,15360},30720);
  }
}
inline void validate_pipeline_ports(StageSpec spec,const pipeline_model::ModelSession& session) {
  validate_stage_spec(spec);
  validate_pipeline_port_shapes(spec,session);
}
inline void validate_tp_stage_ports(const PipelinePlacement& placement,const pipeline_model::ModelSession& session) {
  validate_pipeline_placement(placement);
  if(!placement.pipelined()) throw std::invalid_argument("pipeline ports need a pipelined placement");
  validate_pipeline_port_shapes(placement.spec(),session,
      placement.last() && placement.tp_world==pipeline_max_tp_world && placement.layer_begin<=37);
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
  io.upload(session.input(pipeline_consumer_hidden_input).device,hidden);
  io.upload(session.input(pipeline_consumer_pre_mix_input).device,pre_mix);io.synchronize();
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
  // The rank's place in the pipeline. TP2 x PP2 stages keep this default:
  // two stages of a TP2 group with four banks.
  virtual PipelinePlacement placement() const noexcept {
    const auto s=spec();
    return {2,s.stage,2,s.tp_rank,s.layer_begin,s.layer_end};
  }
  virtual std::size_t banks() const noexcept {return 4;}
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
  std::uint64_t position() const {return snapshot(stage_.active()).position;}
  bool poisoned() const noexcept {return failed_.load();}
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
tp2_serving::ReplicaHooks pipeline_hooks(PipelineBridge&);
tp2_serving::MemoryGuard::Snapshot merge_memory(tp2_serving::MemoryGuard::Snapshot,
                                              tp2_serving::MemoryGuard::Snapshot);

struct PipelineLaunch final {
  std::filesystem::path activation, target, key_file;
  std::uint32_t global_rank{};
  std::string release_build_id, operator_nonce;
};
std::optional<PipelineLaunch> pipeline_launch(std::span<const std::string_view>);
pipeline_wire::Digest pipeline_connection_identity(std::string_view target,std::string_view release,
    std::string_view nonce,std::string_view role,std::uint32_t global,std::uint32_t peer);
// Stage1 only: HEALTH is authenticated lane-local observation; mutations,
// compute and CLOSE compare complementary TP descriptors before work.
// TP4 stages (module A2): the same exchange over the stage's session star.
// Rank 0 sends its descriptor to every follower and requires each follower's
// reply to agree; a follower compares rank 0's with its own, then waits for
// rank 0's release (sent once every follower agreed). No lane executes
// before every lane of its stage holds the same command; any disagreement
// aborts the star and every lane fails closed.
class PipelineAgreement final {
 public:
  PipelineAgreement(tp2_serving::ControlLink& link, std::uint32_t rank, std::uint32_t world = 2)
      :link_(link),rank_(rank),world_(world) {}
  void operator()(const Message&,pipeline_wire::Deadline);
 private:
  tp2_serving::ControlLink& link_;
  std::uint32_t rank_, world_;
  std::uint64_t sequence_{};
};

// Module A2: the authenticated lane between rank r of stage s and rank r of
// stage s + 1 of a TP-group pipeline. Every process of the deployment
// receives the same operator nonce and release (the serve's SHA-256); each
// stage has its own group target, so the target digest is not shared and is
// not part of the identity. The identity binds the stage count, the
// boundary layer (stage s ends where s + 1 begins), the lane and the TP
// world, so a lane of another boundary, rank or deployment never
// authenticates. The contract binds the boundary format and bank geometry.
struct TpStageLinkIdentity final {
  pipeline_wire::Digest target{}, connection{}, contract{};
};
// `self` names the lane from either end: `downstream` true is self's lane to
// stage + 1 (self exports), false its lane to stage - 1 (self imports). Both
// ends of one lane derive the same identity.
TpStageLinkIdentity tp_stage_link_identity(const pipeline_wire::Digest& operator_nonce,
    std::string_view release_build_id,const PipelinePlacement& self,bool downstream,std::size_t banks);
// `--stage-link up|down LOCAL_IP PEER_IP PORT` (one per direction the rank
// has; stage 0 only down, the last stage only up). The downstream rank
// listens, the upstream rank connects.
struct TpStageLinkEndpoint final {
  bool downstream{};
  std::string local, peer;
  std::uint16_t port{};
};
// Removes every --stage-link group from `args` (unchanged when absent).
std::vector<TpStageLinkEndpoint> take_stage_links(std::vector<std::string_view>& args);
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
