#include "pipeline_serving.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <cstring>
#include <nlohmann/json.hpp>
#include "../../../src/sha256.hpp"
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
  const auto placement=stage.placement();
  validate_pipeline_placement(placement);
  check(placement.spec().stage==stage.spec().stage && placement.spec().tp_rank==stage.spec().tp_rank,
        "producer placement differs from its stage");
  check(placement.first() && placement.pipelined() && body.size()>=pipeline_body_capacity && hooks_.next_key && hooks_.completed,"producer execution inputs missing");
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
std::optional<PipelineLaunch> pipeline_launch(std::span<const std::string_view> input) {
  std::vector<std::string_view> args(input.begin(),input.end());
  PipelineLaunch result;bool target=false,rank=false,release=false,auth=false;
  for(std::size_t i=0;i<args.size();) {
    const auto key=args[i];
    if(key=="--pipeline-target" || key=="--global-rank" || key=="--pipeline-release-build-id" || key=="--pipeline-auth") {
      const std::size_t count=key=="--pipeline-auth"?3:2;check(i+count<=args.size(),"pipeline option needs values");
      const auto value=args[i+1];
      if(key=="--pipeline-target") {check(!target && !value.empty(),"pipeline target differs");target=true;result.target=std::string(value);}
      else if(key=="--global-rank") {check(!rank && value.size()==1 && value[0]>='0' && value[0]<='3',"pipeline global rank must be 0..3");rank=true;result.global_rank=value[0]-'0';}
      else if(key=="--pipeline-release-build-id") {check(!release,"duplicate pipeline release");release=true;result.release_build_id=value;}
      else {check(!auth && !value.empty(),"pipeline auth key file differs");auth=true;result.key_file=std::string(value);result.operator_nonce=args[i+2];}
      args.erase(args.begin()+static_cast<std::ptrdiff_t>(i),args.begin()+static_cast<std::ptrdiff_t>(i+count));
    } else ++i;
  }
  if(!target && !rank && !release && !auth) return std::nullopt;
  check(target && rank && release && auth && args.size()==2 && !args[0].empty() && args[1]=="--serve-session",
    "pipeline requires ACTIVATION --serve-session --pipeline-target PATH --global-rank 0..3 --pipeline-release-build-id SHA256 --pipeline-auth KEY_FILE NONCE_HEX");
  static_cast<void>(pipeline_wire::parse_digest(result.release_build_id));
  static_cast<void>(pipeline_wire::parse_digest(result.operator_nonce));
  result.activation=std::string(args[0]);return result;
}
pipeline_wire::Digest pipeline_connection_identity(std::string_view target,std::string_view release,
    std::string_view nonce,std::string_view role,std::uint32_t global,std::uint32_t peer) {
  static_cast<void>(pipeline_wire::parse_digest(target));static_cast<void>(pipeline_wire::parse_digest(release));
  static_cast<void>(pipeline_wire::parse_digest(nonce));
  check(global<4 && peer<4 && ((role=="pipeline" && peer==(global^2U)) ||
      ((role=="tp" || role=="tp-control") && peer==(global^1U))),"pipeline connection endpoints/role differ");
  const nlohmann::json identity={{"domain","mirage.v41.pipeline-connection.v1"},{"nonce",nonce},
    {"target_sha256",target},{"release_build_id",release},{"role",role},{"endpoints",{std::min(global,peer),std::max(global,peer)}}};
  return pipeline_wire::parse_digest(mirage::detail::sha256_hex(identity.dump()));
}
namespace {
std::string digest_hex(const pipeline_wire::Digest& digest) {
  constexpr char digits[]="0123456789abcdef";
  std::string out;
  for(const auto byte:digest){const auto v=std::to_integer<unsigned>(byte);out+=digits[v>>4];out+=digits[v&15];}
  return out;
}
pipeline_wire::Digest json_digest(const nlohmann::json& value) {
  return pipeline_wire::parse_digest(mirage::detail::sha256_hex(value.dump()));
}
}
TpStageLinkIdentity tp_stage_link_identity(const pipeline_wire::Digest& operator_nonce,
    std::string_view release_build_id,const PipelinePlacement& self,bool downstream,std::size_t banks) {
  validate_pipeline_placement(self);
  check((downstream ? self.exports_boundary() : self.imports_boundary()) && banks>=1 && banks<=4,
        "stage link needs a lane on that side of the stage and 1..4 banks");
  struct {std::uint32_t stages,stage,layer_end,tp_world,tp_rank;} upstream{
      self.stages,downstream?self.stage:self.stage-1,downstream?self.layer_end:self.layer_begin,self.tp_world,self.tp_rank};
  check(std::any_of(operator_nonce.begin(),operator_nonce.end(),[](auto b){return b!=std::byte{};}),"stage link nonce missing");
  static_cast<void>(pipeline_wire::parse_digest(release_build_id));
  TpStageLinkIdentity result;
  result.target=json_digest({{"domain","mirage.v41.tp-stage-target.v1"},{"release_build_id",release_build_id}});
  result.connection=json_digest({{"domain","mirage.v41.tp-stage-link.v1"},{"nonce",digest_hex(operator_nonce)},
    {"release_build_id",release_build_id},{"stages",upstream.stages},{"upstream_stage",upstream.stage},
    {"boundary_layer",upstream.layer_end},{"tp_world",upstream.tp_world},{"tp_rank",upstream.tp_rank}});
  result.contract=json_digest({{"domain","mirage.v41.tp-stage-contract.v1"},{"boundary_format","hc4x5120-bf16-pre4-fp32-v1"},
    {"boundary_layer",upstream.layer_end},{"stages",upstream.stages},{"tp_world",upstream.tp_world},
    {"banks",banks},{"positions",pipeline_history_positions}});
  return result;
}
std::vector<TpStageLinkEndpoint> take_stage_links(std::vector<std::string_view>& args) {
  std::vector<TpStageLinkEndpoint> result;
  for(std::size_t i=0;i<args.size();) {
    if(args[i]!="--stage-link") {++i;continue;}
    check(i+4<args.size(),"--stage-link needs up|down LOCAL_IP PEER_IP PORT");
    TpStageLinkEndpoint link;
    check(args[i+1]=="up" || args[i+1]=="down","--stage-link direction must be up or down");
    link.downstream=args[i+1]=="down";
    link.local=std::string(args[i+2]);link.peer=std::string(args[i+3]);
    check(!link.local.empty() && !link.peer.empty() && !link.local.starts_with("--") && !link.peer.starts_with("--"),
          "--stage-link addresses differ");
    unsigned port{};const auto text=args[i+4];
    const auto [end,status]=std::from_chars(text.data(),text.data()+text.size(),port);
    check(status==std::errc{} && end==text.data()+text.size() && port>=1 && port<=65535,"--stage-link port must be 1..65535");
    link.port=static_cast<std::uint16_t>(port);
    for(const auto& other:result) check(other.downstream!=link.downstream,"--stage-link repeats a direction");
    result.push_back(std::move(link));
    args.erase(args.begin()+static_cast<std::ptrdiff_t>(i),args.begin()+static_cast<std::ptrdiff_t>(i+5));
  }
  return result;
}
void PipelineAgreement::operator()(const Message& message,pipeline_wire::Deadline deadline) {
  check((world_==2 || world_==pipeline_wire_max_tp_world) && rank_<world_ && message.descriptor.key.tp_rank==rank_,
        "pipeline TP agreement rank differs");
  if (message.descriptor.operation==Operation::health) return;
  const auto descriptor=worker_command_descriptor(message);
  std::array<std::int64_t,tp2_serving::session_pipeline_agreement_words> words{};
  words[0]=1;
  std::memcpy(words.data()+1,descriptor.data(),descriptor.size());
  const auto sequence=++sequence_;
  try {
    check(std::chrono::steady_clock::now()<deadline,"pipeline TP agreement deadline expired");
    const auto validate=[&](const tp2_serving::Command& peer,std::uint32_t opcode) {
      check(peer.opcode==opcode && peer.flags==0 && peer.position==sequence &&
        peer.values.size()==words.size() && peer.values[0]==1,"pipeline TP agreement reply differs");
      WorkerCommandDescriptor remote;
      std::memcpy(remote.data(),peer.values.data()+1,remote.size());
      check(worker_commands_agree(descriptor,remote),"pipeline TP worker commands disagree");
    };
    if(rank_==0 && world_==2) {
      link_.send_until(tp2_serving::session_pipeline_agree,0,sequence,words,deadline);
      validate(link_.receive_reply_until(deadline),tp2_serving::session_pipeline_agreed);
    } else if(rank_==0) {
      check(link_.followers()+1==world_,"pipeline TP agreement star differs from the stage");
      link_.send_until(tp2_serving::session_pipeline_agree,0,sequence,words,deadline);
      for(std::size_t follower=0;follower<link_.followers();++follower)
        validate(link_.receive_reply_from_until(follower,deadline),tp2_serving::session_pipeline_agreed);
      // Every follower agreed with rank 0: release them (a follower only
      // saw its own comparison, so it waits for this before executing).
      link_.send_until(tp2_serving::session_pipeline_agreed,0,sequence,words,deadline);
    } else {
      validate(link_.receive_until(deadline),tp2_serving::session_pipeline_agree);
      link_.reply_until(tp2_serving::session_pipeline_agreed,0,sequence,words,deadline);
      if(world_>2) validate(link_.receive_until(deadline),tp2_serving::session_pipeline_agreed);
    }
  } catch(...) { link_.abort(); throw; }
}
PipelineWorker::PipelineWorker(PipelineStageExecution& stage,PipelineWorkerChannel& channel,PipelineConsumerHooks hooks)
 :stage_(stage),channel_(channel),hooks_(std::move(hooks)) {
  const auto placement=stage.placement();
  validate_pipeline_placement(placement);
  check(placement.spec().stage==stage.spec().stage && placement.spec().tp_rank==stage.spec().tp_rank,
        "consumer placement differs from its stage");
  // The consumer is the last stage: a middle (relay) stage is not built.
  check(!placement.first() && placement.last() && stage.banks()>=1 && stage.banks()<=4 &&
        hooks_.agree && hooks_.completion && hooks_.mutate && hooks_.health,"consumer execution inputs missing");seed();
}
void PipelineWorker::seed(){
  for(std::uint32_t i=0;i<stage_.banks();++i){auto s=stage_.snapshot(i);transaction_.seed_bank(i,s.generation,s.position,s.max_positions);}
}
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
    auto m=channel_.receive(true);hooks_.agree(m);
    check(m.descriptor.key.slot<stage_.banks(),"pipeline bank outside the admitted banks");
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
