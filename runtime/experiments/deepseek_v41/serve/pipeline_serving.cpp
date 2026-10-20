#include "pipeline_serving.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include "../../../modules/tp2_serving/session_replica.hpp"

namespace mirage::experiments::deepseek_v41::serve {
namespace {
void check(bool value,const char* why){if(!value) throw std::runtime_error(why);}
void key_matches(PipelineStageExecution& stage,PipelineKey key) {
  check(key.slot==stage.active() && key.tp_rank==stage.spec().tp_rank,"pipeline active lane differs");
  const auto s=stage.snapshot(key.slot);
  check(key.generation==s.generation && key.position==s.position,"pipeline actual bank differs");
}
Message reply(const Message& m){Message result;result.descriptor=m.descriptor;result.reply=true;return result;}
}
PipelineBridge::PipelineBridge(PipelineStageExecution& stage,PipelineLink& link,std::span<std::byte> body,PipelineProducerHooks hooks)
    :stage_(stage),link_(link),body_(body),hooks_(std::move(hooks)) {
  validate_stage_spec(stage.spec());
  check(stage.spec().stage==0 && body.size()>=pipeline_body_capacity && hooks_.next_key && hooks_.completed,"producer execution inputs missing");
}
PipelineKey PipelineBridge::next_key(){check(!failed_ && !busy_,"pipeline bridge unavailable");auto k=hooks_.next_key();key_matches(stage_,k);drawable_=false;return k;}
void PipelineBridge::complete(const PipelineCompletion& c,PipelineKey key,std::uint64_t rows) {
  check(c.key==key && c.final_position==key.position+rows,"pipeline completion differs");
  auto s=stage_.snapshot(key.slot);
  check(s.generation==key.generation && s.position==c.final_position,"local execution did not complete");
  hooks_.completed(c); // Task8's TP command barrier is outside this lane callback
}
std::int64_t PipelineBridge::step(std::int64_t token,bool want) {
  try {
    auto key=next_key();busy_=true;
    auto hc=body_.subspan(112,pipeline_hidden_row_bytes);auto pre=body_.subspan(112+pipeline_hidden_row_bytes,pipeline_pre_mix_row_bytes);
    stage_.producer_step(token,hc,pre);
    const auto c=link_.decode({key,1,0,1,hc,pre},token,want);
    complete(c,key,1);draw_key_=key;draw_key_.position=c.final_position;drawable_=want;busy_=false;return c.token;
  }catch(...){abort();throw;}
}
std::int64_t PipelineBridge::draw(const tp2_serving::SamplingWords& words,std::uint64_t position) {
  try {
    check(!failed_ && !busy_ && drawable_ && draw_key_.position==position,"pipeline DRAW has no completed logits");
    const auto token=link_.draw(draw_key_,words);
    const auto& c=link_.last_completion();
    check(c.token==token && c.final_position==position,"pipeline DRAW completion differs");
    hooks_.completed(c);drawable_=false;return token;
  }catch(...){abort();throw;}
}
PrefillResult PipelineBridge::prefill(std::span<const std::int64_t> tokens,std::span<const CheckpointTarget> checkpoints) {
  try {
    check(!tokens.empty() && tokens.size()<=pipeline_chunk_rows && checkpoints.size()<=32,"pipeline prefill needs one super-chunk");
    const auto key=next_key();busy_=true;
    link_.begin_prefill(key,static_cast<std::uint32_t>(tokens.size()),checkpoints);
    stage_.boundary_export([&,key](RowInterval rows,ModelPort& port){
      check(rows.begin==key.position && rows.size()==tokens.size(),"producer super-chunk differs");
      for(std::uint32_t at=0;at<tokens.size();) {
        const auto n=static_cast<std::uint32_t>(std::min<std::size_t>(256,tokens.size()-at));
        auto hc=body_.subspan(96,n*pipeline_hidden_row_bytes);auto pre=body_.subspan(96+hc.size(),n*pipeline_pre_mix_row_bytes);
        port.read_boundary_rows({rows.begin+at,rows.begin+at+n},hc,pre);
        link_.send_boundary({key,static_cast<std::uint32_t>(tokens.size()),at,n,hc,pre});at+=n;
      }
    });
    auto result=stage_.run_prefill(tokens,checkpoints);
    stage_.boundary_export({});
    const auto c=link_.end_prefill(key);complete(c,key,tokens.size());busy_=false;return result;
  }catch(...){stage_.boundary_export({});abort();throw;}
}
tp2_serving::ReplicaStateSnapshot PipelineBridge::snapshot(std::size_t slot) const {
  check(!busy_ && !failed_,"pipeline position not committed");return stage_.snapshot(slot);
}
tp2_serving::MemoryGuard::Snapshot PipelineBridge::remote_health(){
  try {check(!busy_ && !failed_,"pipeline health while busy");return link_.health();}
  catch(...) {abort();throw;}
}
void PipelineBridge::abort() noexcept {failed_=true;link_.abort();stage_.abort();}
tp2_serving::MemoryGuard::Snapshot merge_memory(tp2_serving::MemoryGuard::Snapshot a,
                                               tp2_serving::MemoryGuard::Snapshot b) {
  return {std::min(a.available,b.available),a.refuse || b.refuse,a.cancel || b.cancel};
}
tp2_serving::ReplicaHooks pipeline_hooks(PipelineBridge& bridge) {
  tp2_serving::ReplicaHooks hooks;
  hooks.label="V4.1 pipeline";
  hooks.require_command_completion=true;
  hooks.command_abort=[&bridge]{bridge.abort();};
  hooks.state_snapshot=[&bridge](auto slot){return bridge.snapshot(slot);};
  hooks.position=[&bridge]{return bridge.position();};
  hooks.poisoned=[&bridge]{return bridge.poisoned();};
  hooks.step=[&bridge](auto token,bool want){return bridge.step(token,want);};
  hooks.draw=[&bridge](const auto& words,auto position){return bridge.draw(words,position);};
  // Same three-word bit representation as v4_sampler::encode_sampling;
  // the CPU controller deliberately does not include the CUDA sampler class.
  hooks.encode=[](const model_service::SamplingParams& p)->std::optional<tp2_serving::SamplingWords> {
    if(p.greedy()) return std::nullopt;
    const auto t=std::bit_cast<std::uint32_t>(p.temperature), top=std::bit_cast<std::uint32_t>(p.top_p);
    return tp2_serving::SamplingWords{static_cast<std::int64_t>((std::uint64_t(top)<<32)|t),
                                    static_cast<std::int64_t>(p.top_k),static_cast<std::int64_t>(p.seed)};
  };
  hooks.max_run_tokens=pipeline_chunk_rows;
  hooks.prefill=[&bridge](std::span<const std::int64_t> tokens,
                         std::span<const std::pair<std::uint64_t,std::int64_t>> checkpoints) {
    check(checkpoints.size()<=32,"pipeline checkpoint count differs");
    std::array<CheckpointTarget,32> targets{};
    for(std::size_t i=0;i<checkpoints.size();++i) {
      check(checkpoints[i].second>=0 && checkpoints[i].second<=2,"pipeline checkpoint kind differs");
      targets[i]={checkpoints[i].first,static_cast<std::uint8_t>(checkpoints[i].second)};
    }
    bridge.prefill(tokens,std::span(targets).first(checkpoints.size()));
  };
  return hooks;
}
PipelineWorker::PipelineWorker(PipelineStageExecution& stage,PipelineWorkerChannel& channel,PipelineConsumerHooks hooks)
 :stage_(stage),channel_(channel),hooks_(std::move(hooks)) {
  validate_stage_spec(stage.spec());check(stage.spec().stage==1 && hooks_.agree && hooks_.completion && hooks_.mutate && hooks_.health,"consumer execution inputs missing");seed();
}
void PipelineWorker::seed(){for(std::uint32_t i=0;i<4;++i){auto s=stage_.snapshot(i);transaction_.seed_bank(i,s.generation,s.position,s.max_positions);}}
PipelineCompletion PipelineWorker::complete(PipelineKey k,std::int64_t token,std::uint64_t position,bool mutation) {
  const auto s=stage_.snapshot(k.slot);check((mutation || s.generation==k.generation) && s.position==position,"consumer did not complete");
  auto c=hooks_.completion(k,token);
  check(c.key==k && c.token==token && c.final_position==position &&
    std::any_of(c.bank_digest.begin(),c.bank_digest.end(),[](auto b){return b!=std::byte{};}),"consumer completion provider differs");
  return c;
}
bool PipelineWorker::serve_one() {
  try {
    check(!failed_,"pipeline worker failed");
    auto m=channel_.receive();hooks_.agree(m);
    const auto key=m.descriptor.key;auto response=reply(m);
    const auto op=m.descriptor.operation;
    if(op==Operation::prefill_begin) {
      key_matches(stage_,key);
      const auto total=m.descriptor.total_rows;
      std::array<CheckpointTarget,32> checkpoints{};
      check(m.descriptor.checkpoint_count<=checkpoints.size(),"pipeline checkpoints exceed admitted chunk");
      for(std::size_t i=0;i<m.descriptor.checkpoint_count;++i) checkpoints[i]=m.checkpoint(i);
      const auto targets=std::span(checkpoints).first(m.descriptor.checkpoint_count);
      transaction_.begin_prefill(key,total,targets);
      Message end;
      stage_.boundary_import([&](RowInterval rows,ModelPort& port){
        check(rows.begin==key.position && rows.size()==total,"consumer chunk differs");
        channel_.respond(response); // chunk allocation/preparation completed
        for(std::uint32_t at=0;at<total;) {
          auto frame=channel_.receive();hooks_.agree(frame);
          check(frame.descriptor.operation==Operation::boundary,"consumer expected boundary");
          const auto& d=frame.descriptor;
          transaction_.accept_boundary({d.key,d.total_rows,d.row_offset,d.rows,frame.hidden,frame.pre_mix});
          port.write_boundary_rows({key.position+d.row_offset,key.position+d.row_offset+d.rows},frame.hidden,frame.pre_mix);
          at+=d.rows;channel_.respond(reply(frame)); // imported device bytes complete
        }
        end=channel_.receive();hooks_.agree(end);
        check(end.descriptor.operation==Operation::prefill_end,"consumer expected END");
        transaction_.end_prefill(end.descriptor.key,end.descriptor.total_rows);
      });
      stage_.run_consumer(key.position,total,targets);
      stage_.boundary_import({});
      response=reply(end);response.completion=complete(key,-1,key.position+total);
      transaction_.completed();channel_.respond(response);return true;
    }
    if(op==Operation::decode) {
      key_matches(stage_,key);transaction_.decode(key);
      const auto token=stage_.consumer_step(m.hidden,m.pre_mix);
      response.completion=complete(key,m.want?token:-1,key.position+1);
    } else if(op==Operation::draw) {
      key_matches(stage_,key);transaction_.control(op,key);
      response.completion=complete(key,stage_.draw(m.sampling,key.position),key.position);
    } else if(op==Operation::health) {
      transaction_.control(op,key);const auto h=hooks_.health();response.available=h.available;response.refuse=h.refuse;response.cancel=h.cancel;
    } else if(op==Operation::close) {
      transaction_.control(op,key);transaction_.close();channel_.respond(response);return false;
    } else {
      transaction_.control(op,key);hooks_.mutate(m.mutation);
      const auto expected=op==Operation::reset?0:
        (op==Operation::restore || op==Operation::fork)?m.mutation.checkpoint_position:key.position;
      response.completion=complete(key,-1,expected,true);
    }
    transaction_.completed();
    if(op==Operation::select || op==Operation::reset || op==Operation::fork || op==Operation::restore || op==Operation::checkpoint) seed();
    channel_.respond(response);return true;
  } catch(...) {stage_.boundary_import({});abort();throw;}
}
void PipelineWorker::abort() noexcept {failed_=true;transaction_.fail();channel_.abort();stage_.abort();}
} // namespace mirage::experiments::deepseek_v41::serve
