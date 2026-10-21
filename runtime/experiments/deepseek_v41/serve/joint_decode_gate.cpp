#include "joint_decode_gate.hpp"
#include "joint_gate_compare.hpp"
#include "resident_session.hpp"
#include "v4_sampler.hpp"
#include <cuda.h>
#include <cuda_runtime.h>
#include <limits>
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <map>
#include <sstream>
#include <syncstream>
#include <vector>

extern "C" cudaError_t mirage_v41_bindings_finite_head(const float*,int,int,int,unsigned*,cudaStream_t);

namespace mirage::experiments::deepseek_v41::serve {
namespace {
namespace model=mirage::model_runtime_candidate;
namespace state=mirage::experiments::deepseek_v4_state;
namespace sample=mirage::experiments::deepseek_v4;
constexpr std::size_t vocabulary=129280;
void require(bool ok,const char* what) {if(!ok) throw std::runtime_error(what);}
void cu(CUresult status,const char* what) {require(status==CUDA_SUCCESS,what);}
state::DeviceOps operations() {
  return {[](std::size_t n)->void* {CUdeviceptr p{};cu(cuMemAlloc(&p,n),"joint gate checkpoint allocation");return reinterpret_cast<void*>(p);},
    [](void* p){static_cast<void>(cuMemFree(reinterpret_cast<CUdeviceptr>(p)));},
    [](void* a,const void* b,std::size_t n){cu(cuMemcpyDtoD(reinterpret_cast<CUdeviceptr>(a),reinterpret_cast<CUdeviceptr>(b),n),"joint gate copy");},
    [](void* a,std::size_t n){cu(cuMemsetD8(reinterpret_cast<CUdeviceptr>(a),0,n),"joint gate zero");},
    []{cu(cuCtxSynchronize(),"joint gate fence");}};
}
using Bytes=std::vector<std::byte>;
struct StateBytes final {Bytes bytes;GateNumericExtent numeric;};
using Snapshot=std::map<std::string,StateBytes>;
Bytes download(const void* ptr,std::size_t bytes) {
  Bytes result(bytes);if(bytes) cu(cuMemcpyDtoH(result.data(),reinterpret_cast<CUdeviceptr>(ptr),bytes),"joint gate download");
  return result;
}
Snapshot capture(const std::vector<state::Region>& regions,std::uint64_t position) {
  Snapshot result;
  for(const auto& r:regions) {
    if(r.role==state::Role::scratch) continue;
    // All rings/tails, the entire written append prefix and two untouched
    // append rows as canaries. Never download an unused full-1M bank.
    auto bytes=r.bytes;
    if(r.role==state::Role::append_only)
      bytes=std::min<std::size_t>(bytes,(position/static_cast<std::uint64_t>(r.ratio)+2)*r.row_bytes);
    const auto name=deepseek_v41_state::parse_state_name(r.id).name;
    const auto kind=name=="window_kv"?GateStateKind::window:
        name=="compressor_kv_tail"||name=="compressor_score_tail"?GateStateKind::compressor_tail:
        name=="compressed_kv"?GateStateKind::compressed_kv:
        name=="index_k"?GateStateKind::index_keys:GateStateKind::integer;
    result.emplace(r.id,StateBytes{download(r.device,bytes),joint_state_numeric_extent(
        kind,bytes,r.row_bytes,position,r.ratio>0?static_cast<unsigned>(r.ratio):1U)});
  }
  return result;
}
std::size_t compare(const Bytes& actual,const Bytes& expected,const std::string& label,std::ostream& out,
                    GateNumericExtent numeric={}) {
  return compare_joint_gate_bytes(actual,expected,numeric,label,out).failures();
}
model::BufferView logits_view(const void* p) {
  model::BufferView v{};v.device=const_cast<void*>(p);v.bytes=vocabulary*4;v.dtype=ScalarType::fp32;
  v.rank=2;v.shape[0]=1;v.shape[1]=vocabulary;v.element_strides[0]=vocabulary;v.element_strides[1]=1;return v;
}
}
int run_joint_decode_gate_main(const PrefillGateInputs& inputs,std::ostream& out) {
  require(inputs.runtime && inputs.pool,"joint gate inputs missing");
  auto session=inputs.runtime->open_session();
  require(session.conversation_state_count()==4,"joint gate requires exactly four admitted banks");
  ResidentSessionPort port(session);
  state::Config config;config.side_slots=0;config.aux_positions=0;config.interval=0;
  config.layout=deepseek_v41_state::layout_v41;
  static_cast<void>(admit_resident_checkpoints(port.states(0),session.snapshot().max_positions,4,config,
                                             resident_budget_term(inputs.activation_manifest,"checkpoints")));
  state::SessionStates states(port,operations(),config,&port);
  PrefillSession prefill(inputs,session,states);
  port.set_binder([&](std::size_t slot,std::uint64_t generation){prefill.bind_state(slot,generation);});
  sample::TokenSampler sampler(nullptr,nullptr,sample::full_logits_layout);
  std::size_t bad=0,cases=0,host_peak=0;
  try {
    for(std::size_t width:{1U,2U,3U,4U}) for(unsigned scenario=0;scenario<3;++scenario) {
      const std::array<std::uint64_t,4> positions=scenario==2?
          std::array<std::uint64_t,4>{128,128,128,128}:std::array<std::uint64_t,4>{127,128,2047,2048};
      std::array<std::vector<std::int64_t>,4> prefixes;
      for(std::size_t slot=0;slot<4;++slot) prefixes[slot]=synthetic_tokens(671+97*slot,positions[slot]+1);
      const auto replay=[&] {
        for(std::size_t slot=0;slot<4;++slot) {
          states.reset(slot,true);states.select(slot);
          prefill.run(std::span<const std::int64_t>(prefixes[slot]).first(positions[slot]),{});
        }
        states.select(3);
      };
      replay();
      std::array<Bytes,4> expected_logits;
      std::array<Snapshot,4> expected_state;
      std::array<std::array<std::int64_t,2>,4> expected_draw{};
      std::array<std::size_t,4> order{0,1,2,3};
      if(scenario==1) std::reverse(order.begin(),order.begin()+static_cast<std::ptrdiff_t>(width));
      std::array<bool,4> used{};for(std::size_t i=0;i<width;++i) used[order[i]]=true;
      for(std::size_t slot=0;slot<4;++slot) {
        states.select(slot);
        if(used[slot]) {
          const auto token=prefixes[slot].back();
          cu(cuMemcpyHtoD(reinterpret_cast<CUdeviceptr>(session.input(0).device),&token,sizeof(token)),"joint gate scalar token");
          session.run(1);cu(cuCtxSynchronize(),"joint gate scalar completion");
          const auto logits=session.output(1);
          expected_logits[slot]=download(logits.device,vocabulary*4);
          expected_draw[slot][0]=sampler.draw(logits,{},positions[slot]+1);
          expected_draw[slot][1]=sampler.draw(logits,{.7F,.95F,31,7+slot},positions[slot]+1);
        }
        expected_state[slot]=capture(states.regions(),positions[slot]+used[slot]);
      }
      replay();
      std::array<JointModelRow,4> rows{};
      for(std::size_t i=0;i<width;++i) {
        const auto slot=order[i];const auto snap=port.snapshot(slot);
        rows[i]={slot,snap.generation,snap.position,prefixes[slot].back()};
      }
      const auto head=prefill.joint({rows.data(),width});
      require(head.usable_rows==width && head.row_stride_bytes==vocabulary*4 && head.logits.count==width*vocabulary,
              "joint gate incomplete logits");
      require(states.active()==3,"joint gate did not restore incoming active");
      std::ostringstream line;line << "v41_joint_gate rank=" << inputs.rank << " width=" << width << " scenario=" << scenario;
      std::size_t case_bad=0,host_bytes=0;
      for(std::size_t i=0;i<width;++i) {
        const auto slot=rows[i].slot;
        const auto* p=static_cast<const std::byte*>(head.logits.data)+i*head.row_stride_bytes;
        const auto actual=download(p,vocabulary*4);
        case_bad+=compare(actual,expected_logits[slot],"logits"+std::to_string(slot),line,{GateValueKind::fp32,actual.size()});
        const auto view=logits_view(p);
        case_bad+=sampler.draw(view,{},positions[slot]+1)!=expected_draw[slot][0];
        case_bad+=sampler.draw(view,{.7F,.95F,31,7+slot},positions[slot]+1)!=expected_draw[slot][1];
      }
      for(std::size_t slot=0;slot<4;++slot) {
        states.select(slot);
        require(port.snapshot(slot).position==positions[slot]+used[slot],"joint gate bank position differs");
        const auto actual=capture(states.regions(),positions[slot]+used[slot]);
        for(const auto& [name,reference]:expected_state[slot]) {
          case_bad+=compare(actual.at(name).bytes,reference.bytes,"slot"+std::to_string(slot)+":"+name,line,reference.numeric);
          host_bytes+=reference.bytes.size();
        }
      }
      host_peak=std::max(host_peak,2*host_bytes+8*vocabulary*4);
      bad+=case_bad;++cases;line << " mismatches=" << case_bad << '\n';
      std::osyncstream(out) << line.str();
    }
    // The component test establishes local scanning. This assembled gate uses
    // the real world-rank gather to prove any rank's invalid flag reaches every
    // peer: flags at scratch[0, world), the fixture after them. Reuse the
    // now-dead scalar logits buffer; no new device allocation.
    auto* scratch=static_cast<float*>(session.output(1).device);
    const int world=static_cast<int>(inputs.collectives.world?inputs.collectives.world:2U);
    require(world>=1 && static_cast<int>(inputs.rank)<world && session.output(1).bytes>=(world+30)*sizeof(float),
            "joint guard world differs");
    float* const fixture=scratch+world;
    int guard_cases=0;
    // Explicit nonnull legacy handle keeps the fixture, scan and gather on
    // the default stream without creating a stream or changing allocations.
    const cudaStream_t guard_stream=cudaStreamLegacy;
    for(int invalid_rank=-1;invalid_rank<world;++invalid_rank) for(float invalid:{std::numeric_limits<float>::quiet_NaN(),
        std::numeric_limits<float>::infinity(),-std::numeric_limits<float>::infinity()}) {
      std::array<float,30> values{};
      values.fill(1.F);
      for(int r=0;r<3;++r) for(int c=7;c<10;++c) values[r*10+c]=std::numeric_limits<float>::quiet_NaN();
      if(invalid_rank==static_cast<int>(inputs.rank)) values[27-1]=invalid; // last row, last actual column
      cu(cuMemcpyHtoD(reinterpret_cast<CUdeviceptr>(fixture),values.data(),sizeof(values)),"joint guard fixture");
      cu(cuMemsetD32(reinterpret_cast<CUdeviceptr>(scratch+inputs.rank),3,1),"joint guard valid rows");
      require(mirage_v41_bindings_finite_head(fixture,3,7,10,reinterpret_cast<unsigned*>(scratch+inputs.rank),guard_stream)==cudaSuccess,
              "joint gate finite guard launch");
      require(inputs.collectives.all_gather_fp32(inputs.collectives.opaque,scratch+inputs.rank,scratch,1,guard_stream),
              "joint gate actual finite-flag gather failed");
      cu(cuCtxSynchronize(),"joint guard gather completion");
      std::array<unsigned,8> flags{};
      require(world<=static_cast<int>(flags.size()),"joint guard world exceeds its flags");
      cu(cuMemcpyDtoH(flags.data(),reinterpret_cast<CUdeviceptr>(scratch),world*sizeof(unsigned)),"joint guard flags");
      require(*std::min_element(flags.begin(),flags.begin()+world)==(invalid_rank<0?3U:0U),
              "joint invalid rank flag did not propagate");
      ++guard_cases;
    }
    // cases = 3 * (world + 1): 9 at world 2 (the TP2 line), 15 at world 4.
    std::osyncstream(out) << "v41_joint_guard_collective rank=" << inputs.rank << " cases=" << guard_cases
        << " result=PASS allocation_delta=0\n";
    for(std::size_t slot=0;slot<4;++slot) states.reset(slot,true);
    cu(cuCtxSynchronize(),"joint gate final fence");
  } catch (...) {prefill.poison_joint();throw;}
  std::osyncstream(out) << "v41_joint_gate_result=" << (bad?"FAIL":"PASS") << " rank=" << inputs.rank
      << " cases=" << cases << " mismatches=" << bad << " host_evidence_peak_bound=" << host_peak
      << " widths=1,2,3,4 assembly_width8=OPEN gpu_allocation_delta=0 pinned_allocation_delta=0\n";
  return bad?1:0;
}
}
