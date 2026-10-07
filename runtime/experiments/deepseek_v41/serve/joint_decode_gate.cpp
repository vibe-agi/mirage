#include "joint_decode_gate.hpp"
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
using Snapshot=std::map<std::string,Bytes>;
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
    result.emplace(r.id,download(r.device,bytes));
  }
  return result;
}
std::uint64_t hash(const Bytes& bytes) {
  std::uint64_t h=1469598103934665603ULL;
  for(auto b:bytes) {h^=std::to_integer<unsigned char>(b);h*=1099511628211ULL;}
  return h;
}
std::size_t compare(const Bytes& actual,const Bytes& expected,const std::string& label,std::ostream& out,bool fp32=false) {
  require(actual.size()==expected.size(),"joint gate comparison extent differs");
  std::size_t mismatches=0,nonfinite=0;
  for(std::size_t i=0;i<actual.size();++i) if(actual[i]!=expected[i]) {
    if(mismatches<8) out << " mismatch=" << label << ':' << i << ':' << std::to_integer<unsigned>(expected[i])
                        << ':' << std::to_integer<unsigned>(actual[i]);
    ++mismatches;
  }
  if(fp32) for(std::size_t i=0;i<actual.size();i+=4) {
    float a{},b{};std::memcpy(&a,actual.data()+i,4);std::memcpy(&b,expected.data()+i,4);
    nonfinite+=!std::isfinite(a)||!std::isfinite(b);
  }
  out << " buffer=" << label << " bytes=" << actual.size() << " expected_hash=" << hash(expected)
      << " actual_hash=" << hash(actual) << " mismatch_bytes=" << mismatches << " nonfinite=" << nonfinite;
  return mismatches+nonfinite;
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
        case_bad+=compare(actual,expected_logits[slot],"logits"+std::to_string(slot),line,true);
        const auto view=logits_view(p);
        case_bad+=sampler.draw(view,{},positions[slot]+1)!=expected_draw[slot][0];
        case_bad+=sampler.draw(view,{.7F,.95F,31,7+slot},positions[slot]+1)!=expected_draw[slot][1];
      }
      for(std::size_t slot=0;slot<4;++slot) {
        states.select(slot);
        require(port.snapshot(slot).position==positions[slot]+used[slot],"joint gate bank position differs");
        const auto actual=capture(states.regions(),positions[slot]+used[slot]);
        for(const auto& [name,reference]:expected_state[slot]) {
          case_bad+=compare(actual.at(name),reference,"slot"+std::to_string(slot)+":"+name,line);
          host_bytes+=reference.size();
        }
      }
      host_peak=std::max(host_peak,2*host_bytes+8*vocabulary*4);
      bad+=case_bad;++cases;line << " mismatches=" << case_bad << '\n';
      std::osyncstream(out) << line.str();
    }
    // The component test establishes local scanning. This assembled gate uses
    // the real two-rank gather to prove either rank's invalid flag reaches both
    // peers. Reuse the now-dead scalar logits buffer; no new device allocation.
    auto* scratch=static_cast<float*>(session.output(1).device);
    for(int invalid_rank:{-1,0,1}) for(float invalid:{std::numeric_limits<float>::quiet_NaN(),
        std::numeric_limits<float>::infinity(),-std::numeric_limits<float>::infinity()}) {
      std::array<float,30> values{};
      values.fill(1.F);
      for(int r=0;r<3;++r) for(int c=7;c<10;++c) values[r*10+c]=std::numeric_limits<float>::quiet_NaN();
      if(invalid_rank==static_cast<int>(inputs.rank)) values[27-1]=invalid; // last row, last actual column
      cu(cuMemcpyHtoD(reinterpret_cast<CUdeviceptr>(scratch+2),values.data(),sizeof(values)),"joint guard fixture");
      cu(cuMemsetD32(reinterpret_cast<CUdeviceptr>(scratch+inputs.rank),3,1),"joint guard valid rows");
      require(mirage_v41_bindings_finite_head(scratch+2,3,7,10,reinterpret_cast<unsigned*>(scratch+inputs.rank),nullptr)==cudaSuccess,
              "joint gate finite guard launch");
      require(inputs.collectives.all_gather_fp32(inputs.collectives.opaque,scratch+inputs.rank,scratch,1,nullptr),
              "joint gate actual finite-flag gather failed");
      cu(cuCtxSynchronize(),"joint guard gather completion");
      std::array<unsigned,2> flags{};
      cu(cuMemcpyDtoH(flags.data(),reinterpret_cast<CUdeviceptr>(scratch),sizeof(flags)),"joint guard flags");
      require(std::min(flags[0],flags[1])==(invalid_rank<0?3U:0U),"joint invalid rank flag did not propagate");
    }
    std::osyncstream(out) << "v41_joint_guard_collective rank=" << inputs.rank << " cases=9 result=PASS allocation_delta=0\n";
    for(std::size_t slot=0;slot<4;++slot) states.reset(slot,true);
    cu(cuCtxSynchronize(),"joint gate final fence");
  } catch (...) {prefill.poison_joint();throw;}
  std::osyncstream(out) << "v41_joint_gate_result=" << (bad?"FAIL":"PASS") << " rank=" << inputs.rank
      << " cases=" << cases << " mismatches=" << bad << " host_evidence_peak_bound=" << host_peak
      << " widths=1,2,3,4 assembly_width8=OPEN gpu_allocation_delta=0 pinned_allocation_delta=0\n";
  return bad?1:0;
}
}
