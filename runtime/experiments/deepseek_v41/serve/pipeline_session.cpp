#include "pipeline_session.hpp"
#include "resident_session.hpp"
#include "v4_sampler.hpp"
#include <cuda.h>
#include <cstring>

namespace mirage::experiments::deepseek_v41::serve {
namespace {
void check(bool ok,const char* why) { if(!ok) throw std::runtime_error(why); }
void cu(CUresult status) { check(status==CUDA_SUCCESS,"pipeline CUDA copy/synchronization failed"); }
PipelineCopies copies() {
  return {[](void* dst,std::span<const std::byte> src){cu(cuMemcpyHtoD(reinterpret_cast<CUdeviceptr>(dst),src.data(),src.size()));},
    [](std::span<std::byte> dst,const void* src){cu(cuMemcpyDtoH(dst.data(),reinterpret_cast<CUdeviceptr>(src),dst.size()));},
    []{cu(cuCtxSynchronize());}};
}
deepseek_v4_state::DeviceOps state_ops() {
  deepseek_v4_state::DeviceOps ops;
  ops.allocate=[](std::size_t n){CUdeviceptr p{};cu(cuMemAlloc(&p,n));cu(cuMemsetD8(p,0,n));return reinterpret_cast<void*>(p);};
  ops.release=[](void* p){static_cast<void>(cuMemFree(reinterpret_cast<CUdeviceptr>(p)));};
  ops.copy=[](void* d,const void* s,std::size_t n){cu(cuMemcpyDtoDAsync(reinterpret_cast<CUdeviceptr>(d),reinterpret_cast<CUdeviceptr>(s),n,nullptr));};
  ops.zero=[](void* d,std::size_t n){cu(cuMemsetD8Async(reinterpret_cast<CUdeviceptr>(d),0,n,nullptr));};
  ops.fence=[]{cu(cuCtxSynchronize());}; return ops;
}
deepseek_v4_state::Config state_config() {
  // Every resident bank holds resident_checkpoints_default checkpoints (KV2).
  deepseek_v4_state::Config c; c.side_slots=0;c.aux_positions=0;c.checkpoints=resident_checkpoints_default;
  c.aux_checkpoints=0;c.anchors=checkpoint_anchors();c.layout=deepseek_v41_state::layout_v41;return c;
}
PipelineRankResources validated(PipelineRankResources r) {
  r.admitted.verify_unchanged();validate_stage_spec(r.spec);
  check(r.owner && r.spec.stage==r.admitted.spec.stage && r.spec.tp_rank==r.admitted.spec.tp_rank &&
    r.activation_manifest==r.admitted.activation().activation_manifest,"pipeline resource descriptor differs");
  return r;
}
}
PipelineBoundaryBuffer::PipelineBoundaryBuffer(const PipelineRankResources& r):owner_(r.owner) {
  r.admitted.verify_unchanged();check(owner_!=nullptr,"boundary buffer owner missing");
  static_assert(pipeline_boundary_staging_bytes==10490368);
  check(r.admitted.activation().budget_term("pipeline_boundary_staging")==pipeline_boundary_staging_bytes,
    "boundary staging budget differs");
  cu(cuMemHostAlloc(&data_,pipeline_boundary_staging_bytes,0));
}
PipelineBoundaryBuffer::~PipelineBoundaryBuffer(){if(data_)static_cast<void>(cuMemFreeHost(data_));}
std::span<std::byte> PipelineBoundaryBuffer::body() const noexcept {
  return {static_cast<std::byte*>(data_),pipeline_boundary_staging_bytes};
}
struct PipelineStageSession::Impl {
  PipelineRankResources resources;
  pipeline_model::ModelSession session;
  ResidentSessionPort port;
  deepseek_v4_state::SessionStates states;
  PrefillSession prefill;
  std::unique_ptr<deepseek_v4::TokenSampler> sampler;
  bool failed{};
  static deepseek_v4_state::Config checked_config(ResidentSessionPort& port,const PipelineRankResources& r) {
    auto c=state_config();
    check(port.count()==4,"pipeline needs four resident banks");
    static_cast<void>(admit_resident_checkpoints(port.states(0),1048576,4,c,r.admitted.activation().budget_term("checkpoints")));
    return c;
  }
  static pipeline_model::ModelSession open(PipelineRankResources& r) {
    auto session=r.runtime.open_session();validate_pipeline_ports(r.spec,session);
    check(session.snapshot().max_positions==1048576 && session.conversation_state_count()==4,"pipeline native history geometry differs");
    return session;
  }
  explicit Impl(PipelineRankResources r):resources(validated(std::move(r))),session(open(resources)),
    port(session),states(port,state_ops(),checked_config(port,resources),&port),
    prefill(PrefillGateInputs{resources.spec.tp_rank,&resources.runtime,&resources.expert_pool,&resources.activation,
      resources.collectives,resources.activation_manifest,&resources.admitted},session,states) {
    validate_pipeline_ports(resources.spec,session);
    port.set_binder([this](std::size_t slot,std::uint64_t generation){prefill.bind_state(slot,generation);});
    if(resources.spec.stage==1) sampler=std::make_unique<deepseek_v4::TokenSampler>(nullptr,nullptr,deepseek_v4::full_logits_layout);
  }
  void ready(std::uint32_t stage) const {check(!failed && resources.spec.stage==stage,"pipeline stage role/health differs");}
};
PipelineStageSession::PipelineStageSession(PipelineRankResources r):impl_(std::make_unique<Impl>(std::move(r))) {}
PipelineStageSession::~PipelineStageSession()=default;
StageSpec PipelineStageSession::spec() const noexcept {return impl_->resources.spec;}
void PipelineStageSession::producer_step(std::int64_t token,std::span<std::byte> hc,std::span<std::byte> pre) {
  impl_->ready(0); try {pipeline_producer_step(impl_->session,token,copies(),hc,pre);} catch(...) {abort();throw;}
}
std::int64_t PipelineStageSession::consumer_step(std::span<const std::byte> hc,std::span<const std::byte> pre) {
  impl_->ready(1);try{return pipeline_consumer_step(impl_->session,copies(),hc,pre);}catch(...){abort();throw;}
}
std::int64_t PipelineStageSession::draw(const tp2_serving::SamplingWords& words,std::uint64_t position) {
  impl_->ready(1);check(position==impl_->session.snapshot().position,"pipeline sampling position differs");
  try{return impl_->sampler->draw(impl_->session.output(1),deepseek_v4::decode_sampling(words.data()),position);}catch(...){abort();throw;}
}
PrefillSession& PipelineStageSession::prefill(){return impl_->prefill;}
PrefillResult PipelineStageSession::run_prefill(std::span<const std::int64_t> tokens,
    std::span<const CheckpointTarget> checkpoints) {
  return prefill().run(tokens,checkpoints);
}
PrefillResult PipelineStageSession::run_consumer(std::uint64_t position,std::uint64_t rows,
    std::span<const CheckpointTarget> checkpoints) {
  return prefill().run_consumer(position,rows,checkpoints);
}
void PipelineStageSession::boundary_import(PrefillDriver::BoundaryTransfer transfer) {
  prefill().set_boundary_import(std::move(transfer));
}
void PipelineStageSession::boundary_export(PrefillDriver::BoundaryTransfer transfer) {
  prefill().set_boundary_export(std::move(transfer));
}
deepseek_v4_state::SessionStates& PipelineStageSession::states(){return impl_->states;}
tp2_serving::ReplicaStateSnapshot PipelineStageSession::snapshot(std::size_t slot) const {
  check(!impl_->failed,"pipeline stage failed");const auto s=impl_->port.snapshot(slot);return {s.generation,s.position,s.max_positions};
}
std::size_t PipelineStageSession::active() const{return impl_->port.active();}
void PipelineStageSession::abort() noexcept {impl_->failed=true;try{impl_->resources.collectives.abort();}catch(...) {}}
} // namespace mirage::experiments::deepseek_v41::serve
