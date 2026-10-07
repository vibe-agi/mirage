#include "joint_gate_compare.hpp"
#include <array>
#include <cstdio>
#include <sstream>
#include <string>
namespace sv=mirage::experiments::deepseek_v41::serve;
void check(bool ok,const char* reason) {if(!ok)throw std::runtime_error(reason);}
template<class T,std::size_t N>
auto compare(const std::array<T,N>& a,const std::array<T,N>& b,sv::GateValueKind kind,std::size_t live=sizeof(T)*N) {
  std::ostringstream log;
  return sv::compare_joint_gate_bytes(std::as_bytes(std::span(a)),std::as_bytes(std::span(b)),{kind,live},"state",log);
}
void bf16_nonfinite() {
  for(auto bits:{0x7fc1U,0x7f80U,0xff80U}) {
    std::array<std::uint16_t,2> data{0x3f80,static_cast<std::uint16_t>(bits)};
    check(compare(data,data,sv::GateValueKind::bf16).nonfinite_values==1,"equal BF16 NaN/Inf accepted");
  }
}
void fp32_nonfinite() {
  for(auto bits:{0x7fc00001U,0x7f800000U,0xff800000U}) {
    std::array<std::uint32_t,2> data{0x3f800000,bits};
    check(compare(data,data,sv::GateValueKind::fp32).nonfinite_values==1,"equal FP32 NaN/Inf accepted");
  }
}
void asymmetric_nonfinite() {
  for(auto bits:{0x7fc1U,0x7f80U,0xff80U}) {
    const std::array<std::uint16_t,1> finite{0x3f80},bad{static_cast<std::uint16_t>(bits)};
    check(compare(finite,bad,sv::GateValueKind::bf16).nonfinite_values==1,"expected BF16 nonfinite ignored");
    check(compare(bad,finite,sv::GateValueKind::bf16).nonfinite_values==1,"actual BF16 nonfinite ignored");
  }
  for(auto bits:{0x7fc00001U,0x7f800000U,0xff800000U}) {
    const std::array<std::uint32_t,1> finite{0x3f800000},bad{bits};
    check(compare(finite,bad,sv::GateValueKind::fp32).nonfinite_values==1,"expected FP32 nonfinite ignored");
    check(compare(bad,finite,sv::GateValueKind::fp32).nonfinite_values==1,"actual FP32 nonfinite ignored");
  }
}
void bounded_diagnostics() {
  std::array<std::uint32_t,16> a{},b{};a.fill(0x7f800000);b.fill(0xff800000);
  std::ostringstream log;
  const auto result=sv::compare_joint_gate_bytes(std::as_bytes(std::span(a)),std::as_bytes(std::span(b)),
      {sv::GateValueKind::fp32,sizeof(a)},"tail",log);
  check(result.nonfinite_values==16&&result.mismatch_bytes==16,"diagnostic cap lost failures");
  const auto output=log.str();
  for(const auto* marker:{" nonfinite=tail:"," mismatch=tail:"}) {
    std::size_t count=0,pos=0;
    while((pos=output.find(marker,pos))!=std::string::npos){++count;++pos;}
    check(count==8,"diagnostics not bounded to eight coordinates");
  }
  check(output.find("nonfinite=tail:28:")!=std::string::npos,"numeric byte coordinate differs");
  check(result.expected_hash!=result.actual_hash,"different bit patterns have equal hashes");
  const auto equal=compare(a,a,sv::GateValueKind::bytes);
  check(equal.expected_hash==equal.actual_hash,"equal bytes hash differently");
}
void finite_and_raw_bits() {
  const std::array<std::uint16_t,4> b{0,0x8000,0x3f80,1};
  const std::array<std::uint32_t,4> f{0,0x80000000,0x3f800000,1};
  check(!compare(b,b,sv::GateValueKind::bf16).failures(),"finite BF16 rejected");
  check(!compare(f,f,sv::GateValueKind::fp32).failures(),"finite FP32 rejected");
  auto b2=b;b2[0]=0x8000;auto f2=f;f2[0]=0x80000000;
  check(compare(b,b2,sv::GateValueKind::bf16).mismatch_bytes==1,"BF16 signed zero bits ignored");
  check(compare(f,f2,sv::GateValueKind::fp32).mismatch_bytes==1,"FP32 signed zero bits ignored");
}
void integers_and_canaries() {
  const std::array<std::uint32_t,3> data{0x3f800000,0x7f800000,0xffffffff};
  check(!compare(data,data,sv::GateValueKind::bytes).failures(),"integer words treated as floats");
  check(!compare(data,data,sv::GateValueKind::fp32,4).failures(),"trailing sentinel treated as live FP32");
  auto other=data;other[2]=0;
  check(compare(data,other,sv::GateValueKind::fp32,4).mismatch_bytes==4,"canary equality omitted");
  const std::array<std::uint16_t,2> b{0x3f80,0xffff};
  check(!compare(b,b,sv::GateValueKind::bf16,2).failures(),"trailing sentinel treated as live BF16");
}
void state_extents() {
  using K=sv::GateStateKind;using V=sv::GateValueKind;
  const auto ring=sv::joint_state_numeric_extent(K::window,128*1024,1024,127);
  check(ring.kind==V::bf16&&ring.live_bytes==127*1024,"window live extent differs");
  check(sv::joint_state_numeric_extent(K::window,128*1024,1024,2048).live_bytes==128*1024,"wrapped ring omitted");
  const auto tail=sv::joint_state_numeric_extent(K::compressor_tail,4096,2048,1,2);
  check(tail.kind==V::fp32&&tail.live_bytes==2048,"first compressor tail extent differs");
  check(sv::joint_state_numeric_extent(K::compressor_tail,4096,2048,128,2).live_bytes==4096,"tail parity changed type");
  const auto unused=sv::joint_state_numeric_extent(K::compressor_tail,4096,2048,128,1);
  check(unused.kind==V::bytes&&unused.live_bytes==0,"unused ratio-1 tail treated as numeric");
  for(auto kind:{K::compressed_kv,K::index_keys}) for(unsigned ratio:{1U,2U}) {
    const auto extent=sv::joint_state_numeric_extent(kind,130*256,256,127,ratio);
    check(extent.kind==V::bf16&&extent.live_bytes==(127/ratio)*256,"written append prefix differs");
  }
  check(sv::joint_state_numeric_extent(K::integer,1024,8,127).kind==V::bytes,"token cache not integer");
}
int main() {
  int failed=0;
  for(const auto& [name,test]:std::array<std::pair<const char*,void(*)()>,7>{{
      {"bf16_nonfinite",bf16_nonfinite},{"fp32_nonfinite",fp32_nonfinite},
      {"asymmetric_nonfinite",asymmetric_nonfinite},{"bounded_diagnostics",bounded_diagnostics},
      {"finite_and_raw_bits",finite_and_raw_bits},{"integers_and_canaries",integers_and_canaries},{"state_extents",state_extents}}}) {
    try{test();std::printf("PASS %s\n",name);}catch(const std::exception& e){++failed;std::fprintf(stderr,"FAIL %s: %s\n",name,e.what());}
  }
  return failed?1:0;
}
