#include "route_wire.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <new>

namespace {
bool track_allocations{};
std::size_t allocations{};
void* allocate(std::size_t bytes, std::size_t alignment = 0) {
  if (track_allocations) ++allocations;
  void* p = nullptr;
  if (!alignment) p = std::malloc(bytes ? bytes : 1);
  else if (::posix_memalign(&p, alignment, bytes ? bytes : 1) != 0) p = nullptr;
  if (!p) throw std::bad_alloc();
  return p;
}
}
void* operator new(std::size_t n) { return allocate(n); }
void* operator new[](std::size_t n) { return allocate(n); }
void* operator new(std::size_t n, std::align_val_t a) { return allocate(n, static_cast<std::size_t>(a)); }
void* operator new[](std::size_t n, std::align_val_t a) { return allocate(n, static_cast<std::size_t>(a)); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void operator delete(void* p, std::align_val_t) noexcept { std::free(p); }
void operator delete[](void* p, std::align_val_t) noexcept { std::free(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { std::free(p); }

namespace {
using namespace mirage::experiments::qwen3_moe::dual_node;
using namespace mirage::expert_transport;
void require(bool ok, const char* message) {
  if (!ok) { std::fprintf(stderr, "Qwen route wire: %s\n", message); std::exit(1); }
}

void known_m1_bytes() {
  constexpr std::array<Route, 2> routes{{{1, 127}, {7, 3}}};
  constexpr std::array<unsigned char, 16> metadata{
      0, 0, 0, 1, 0, 0, 0, 127, 0, 0, 0, 7, 0, 0, 0, 3};
  std::array<std::byte, hidden_bytes> hidden{};
  hidden.fill(std::byte{0xa3});
  std::array<std::byte, hidden_bytes + 17> wire{};
  wire.fill(std::byte{0x5a});
  require(encode_request(routes, 1, hidden, wire) == 4112, "valid M1 request rejected");
  require(std::memcmp(wire.data(), metadata.data(), metadata.size()) == 0,
          "M1 metadata differs from independent BE bytes");
  require(std::memcmp(wire.data() + 16, hidden.data(), hidden.size()) == 0 &&
          wire.back() == std::byte{0x5a}, "M1 opaque payload or output boundary changed");
  std::array<Route, 2> storage{};
  RequestView decoded;
  require(decode_request(std::span(wire).first(4112), 1, 2, 1, 2, storage, decoded) &&
          storage == routes, "valid M1 request decode");
  require(unique_experts(routes, 1) == 2, "M1 unique Expert count");
  std::array<std::byte,8192> rows{}; rows.fill(std::byte{0xb7});
  std::array<std::byte,8249> result{}; result.fill(std::byte{0x5a});
  std::array<unsigned char,40> metrics{}; metrics[7]=1; metrics[13]=0x48; metrics[14]=0xa0; metrics[23]=1;
  require(encode_result(routes,1,{1,4759552,1,0,0},rows,result)==8248 &&
          std::memcmp(result.data(),metrics.data(),40)==0 && std::memcmp(result.data()+40,metadata.data(),16)==0 &&
          std::memcmp(result.data()+56,rows.data(),8192)==0 && result.back()==std::byte{0x5a}, "M1 independent result bytes");
  ResultView output;
  require(decode_result(std::span(result).first(8248),1,routes,output) && output.metrics.filesystem_reads==1 &&
          output.metrics.hit_experts==1 && output.outputs.size()==8192, "M1 result decode");
}

bool same(const OwnerMetrics& a, const OwnerMetrics& b) {
  return a.filesystem_reads == b.filesystem_reads && a.filesystem_bytes == b.filesystem_bytes &&
      a.hit_experts == b.hit_experts && a.acquire_ns == b.acquire_ns && a.compute_readback_ns == b.compute_readback_ns;
}
template<class T> bool same_span(std::span<T> a, std::span<T> b) { return a.data() == b.data() && a.size() == b.size(); }
void unchanged(std::span<const std::byte> bytes) {
  require(std::all_of(bytes.begin(), bytes.end(), [](auto b) { return b == std::byte{0x5a}; }),
          "rejected encoding changed destination");
}
// Mutates independent fixtures, never derives expected bytes from the codec.
void put(std::span<std::byte> body, std::size_t offset, std::uint64_t v, unsigned width = 4) {
  for (unsigned i = 0; i < width; ++i) { body[offset + width - 1 - i] = static_cast<std::byte>(v & 255); v >>= 8; }
}
struct Fixture {
  std::array<Route, 4> routes{{{0, 1}, {3, 5}, {8, 1}, {15, 7}}};
  std::array<std::byte, 8192> hidden{};
  std::array<std::byte, 16384> rows{};
  std::array<std::byte, 8224> request{};
  std::array<std::byte, 16456> result{};
  std::array<std::byte, 40000> destination{};
  OwnerMetrics metrics{1, 4759552, 2, 0x0123456789abcdef, 0xfedcba9876543210};
  Fixture() {
    constexpr std::array<unsigned char, 32> routes_be{
        0,0,0,0, 0,0,0,1, 0,0,0,3, 0,0,0,5, 0,0,0,8, 0,0,0,1, 0,0,0,15, 0,0,0,7};
    constexpr std::array<unsigned char, 40> metrics_be{
        0,0,0,0,0,0,0,1, 0,0,0,0,0,0x48,0xa0,0, 0,0,0,0,0,0,0,2,
        1,0x23,0x45,0x67,0x89,0xab,0xcd,0xef, 0xfe,0xdc,0xba,0x98,0x76,0x54,0x32,0x10};
    for (std::size_t i = 0; i < hidden.size(); ++i) hidden[i] = static_cast<std::byte>((i * 37 + 255) & 255);
    for (std::size_t i = 0; i < rows.size(); ++i) rows[i] = static_cast<std::byte>((i * 53 + i / 4096) & 255);
    std::memcpy(request.data(), routes_be.data(), 32); std::memcpy(request.data() + 32, hidden.data(), hidden.size());
    std::memcpy(result.data(), metrics_be.data(), 40); std::memcpy(result.data() + 40, routes_be.data(), 32);
    std::memcpy(result.data() + 72, rows.data(), rows.size()); destination.fill(std::byte{0x5a});
  }
};
void reject_request(std::span<const std::byte> body, std::uint32_t tokens = 2, std::uint32_t count = 4,
                    std::uint32_t owner = 1, std::uint32_t owners = 2, std::size_t capacity = 8) {
  std::array<Route, 8> storage; storage.fill({17, 29}); const auto before = storage;
  RequestView view{std::span<const Route>(storage).first(1), body.first(std::min<std::size_t>(body.size(), 1))};
  const auto old = view;
  require(!decode_request(body, tokens, count, owner, owners, std::span(storage).first(capacity), view), "invalid request accepted");
  require(storage == before && same_span(view.routes, old.routes) && same_span(view.hidden, old.hidden),
          "rejected request changed caller storage/view");
}
void reject_result(std::span<const std::byte> body, std::span<const Route> expected, std::uint32_t tokens = 2) {
  ResultView view{{91,92,93,94,95}, body.first(std::min<std::size_t>(body.size(), 1))}; const auto old = view;
  require(!decode_result(body, tokens, expected, view), "invalid result accepted");
  require(same(view.metrics, old.metrics) && same_span(view.outputs, old.outputs), "rejected result changed view");
}
void known_batch_bytes() {
  Fixture f;
  require(unique_experts(f.routes, 2) == 3, "cross-token reuse was rejected or counted as four Experts");
  require(encode_request(f.routes, 2, f.hidden, f.destination) == f.request.size() &&
          std::memcmp(f.destination.data(), f.request.data(), f.request.size()) == 0, "batch request BE/opaque bytes");
  unchanged(std::span(f.destination).subspan(f.request.size()));
  std::array<Route, 8> storage; storage.fill({17,29});
  for (const auto owners : {1u, 2u}) {
    RequestView view;
    require(decode_request(f.request, 2, 4, owners - 1, owners, storage, view), "batch owner request rejected");
    require(view.routes.data() == storage.data() && view.routes.size() == 4 &&
            std::equal(f.routes.begin(), f.routes.end(), storage.begin()) && storage[4] == Route{17,29} &&
            view.hidden.data() == f.request.data() + 32 && view.hidden.size() == 8192, "decoded caller views/extent differ");
  }
  f.destination.fill(std::byte{0x5a});
  require(encode_result(f.routes, 2, f.metrics, f.rows, f.destination) == f.result.size() &&
          std::memcmp(f.destination.data(), f.result.data(), f.result.size()) == 0, "batch result BE/opaque bytes");
  unchanged(std::span(f.destination).subspan(f.result.size()));
  ResultView result;
  require(decode_result(f.result, 2, f.routes, result) && same(result.metrics, f.metrics) &&
          result.outputs.data() == f.result.data() + 72 && result.outputs.size() == f.rows.size() &&
          std::memcmp(result.outputs.data(), f.rows.data(), f.rows.size()) == 0, "independent batch result decode");
  for (std::uint64_t reads = 0; reads <= 3; ++reads) {
    auto metrics = f.metrics; metrics.filesystem_reads = reads; metrics.filesystem_bytes = reads * 4759552; metrics.hit_experts = 3 - reads;
    const auto n = encode_result(f.routes, 2, metrics, f.rows, f.destination);
    require(n == f.result.size() && decode_result(std::span(f.destination).first(n), 2, f.routes, result) &&
            same(metrics, result.metrics), "unique all-hit/all-fault or mixed accounting rejected");
  }
}
void malformed() {
  Fixture f;
  for (const auto tokens : {0u, 1u, 1025u, 0xffffffffu}) {
    reject_request(f.request, tokens); reject_result(f.result, f.routes, tokens);
    require(!unique_experts(f.routes, tokens) && !encode_request(f.routes, tokens, f.hidden, f.destination) &&
            !encode_result(f.routes, tokens, f.metrics, f.rows, f.destination), "invalid token extent encoded");
    unchanged(f.destination);
  }
  for (const auto count : {0u, 3u, 5u, 17u, 8193u, 0xffffffffu}) reject_request(f.request, 2, count);
  reject_request({}, 2); reject_request(std::span(f.request).first(f.request.size()-1));
  std::copy(f.request.begin(),f.request.end(),f.destination.begin());
  reject_request(std::span(f.destination).first(8225)); f.destination.fill(std::byte{0x5a});
  reject_request(f.destination); reject_request(f.request, 2, 4, 0, 2);
  reject_request(f.request, 2, 4, 2, 2); reject_request(f.request, 2, 4, 0, 0);
  reject_request(f.request, 2, 4, 1, 2, 3); reject_request(f.request, 2, 4, 1, 2, 0);
  for (unsigned issue = 0; issue < 5; ++issue) {
    auto bad = f.routes;
    if (issue == 0) bad[1].expert_id = 1; // Duplicate only within token 0.
    if (issue == 1) bad[3].expert_id = 128;
    if (issue == 2) bad[3].ordinal = 16;
    if (issue == 3) bad[3].ordinal = 8;
    if (issue == 4) std::swap(bad[0], bad[1]);
    require(!unique_experts(bad, 2) && !encode_request(bad, 2, f.hidden, f.destination) &&
            !encode_result(bad, 2, f.metrics, f.rows, f.destination), "invalid routes encoded");
    unchanged(f.destination);
    auto body = f.request;
    for (unsigned i = 0; i < 4; ++i) { put(body, i*8, bad[i].ordinal); put(body, i*8+4, bad[i].expert_id); }
    reject_request(body); reject_result(f.result, bad);
  }
  require(!unique_experts({}, 2) && !encode_request({}, 2, f.hidden, f.destination) &&
          !encode_request(f.routes, 2, {}, f.destination) && !encode_request(f.routes, 2, f.hidden, {}) &&
          !encode_request(f.routes, 2, std::span(f.hidden).first(8191), f.destination) &&
          !encode_request(f.routes, 2, f.hidden, std::span(f.destination).first(8223)) &&
          !encode_result({}, 2, f.metrics, f.rows, f.destination) &&
          !encode_result(f.routes, 2, f.metrics, {}, f.destination) && !encode_result(f.routes, 2, f.metrics, f.rows, {}) &&
          !encode_result(f.routes, 2, f.metrics, std::span(f.rows).first(16383), f.destination) &&
          !encode_result(f.routes, 2, f.metrics, f.rows, std::span(f.destination).first(16455)), "empty/short encoding accepted");
  unchanged(f.destination);
  reject_result({}, f.routes); reject_result(f.result, {}); reject_result(f.destination, f.routes);
  reject_result(std::span(f.result).first(f.result.size()-1), f.routes);
  std::copy(f.result.begin(),f.result.end(),f.destination.begin());
  reject_result(std::span(f.destination).first(16457),f.routes); f.destination.fill(std::byte{0x5a});
  // Sum=4 is valid per-route accounting but INVALID for these three unique Experts.
  for (const auto metrics : std::array<OwnerMetrics, 7>{{{4,19038208,0,0,0}, {1,4759552,3,0,0},
       {1,4759551,2,0,0}, {1,0,2,0,0}, {1,4759552,1,0,0},
       {UINT64_MAX,0,2,0,0}, {1,4759552,UINT64_MAX,0,0}}}) {
    require(!encode_result(f.routes, 2, metrics, f.rows, f.destination), "invalid unique metrics encoded"); unchanged(f.destination);
    auto body = f.result; put(body,0,metrics.filesystem_reads,8); put(body,8,metrics.filesystem_bytes,8); put(body,16,metrics.hit_experts,8);
    reject_result(body, f.routes);
  }
  auto body = f.result; put(body,44,9); reject_result(body,f.routes); // Valid but wrong returned Expert.
  body = f.result; put(body,40,2); reject_result(body,f.routes); // Valid but wrong returned ordinal.
  body = f.result; for (unsigned i=0;i<8;++i) std::swap(body[40+i],body[48+i]); reject_result(body,f.routes);
}

void aliases() {
  Fixture f;
  for (std::size_t offset : {0u, 1u, 64u}) {
    require(!encode_request(f.routes, 2, std::span(f.destination).subspan(offset,8192), f.destination) &&
            !encode_result(f.routes, 2, f.metrics, std::span(f.destination).subspan(offset,16384), f.destination), "payload alias accepted");
    unchanged(f.destination);
  }
  require(!encode_request(f.routes, 2, std::span(f.destination).first(8192), std::span(f.destination).subspan(1)) &&
          !encode_result(f.routes, 2, f.metrics, std::span(f.destination).first(16384), std::span(f.destination).subspan(1)), "reverse alias accepted");
  unchanged(f.destination);
  struct WithRoutes { std::array<Route,4> routes; std::array<std::byte,20000> tail{}; } r{f.routes};
  const auto saved = r;
  require(!encode_request(r.routes,2,f.hidden,std::as_writable_bytes(std::span(&r,1))) &&
          !encode_result(r.routes,2,f.metrics,f.rows,std::as_writable_bytes(std::span(&r,1))) &&
          r.routes == saved.routes && r.tail == saved.tail, "route metadata alias was written");
  struct WithMetrics { OwnerMetrics metrics; std::array<std::byte,20000> tail{}; } m{f.metrics};
  const auto old_m = m;
  require(!encode_result(f.routes,2,m.metrics,f.rows,std::as_writable_bytes(std::span(&m,1))) &&
          same(m.metrics,old_m.metrics) && m.tail == old_m.tail, "metrics alias was written");
  // The body is a byte view of live integer Route objects, never a forged span.
  std::array<Route,1100> overlapping{};
  std::memcpy(overlapping.data(),f.request.data(),f.request.size()); const auto old = overlapping;
  RequestView request{};
  require(!decode_request(std::as_bytes(std::span(overlapping)).first(8224),2,4,1,2,overlapping,request) &&
          overlapping == old && request.routes.empty() && request.hidden.empty(), "body/storage alias changed caller state");
  // View objects are inside opaque tensor bytes: valid wire metadata, valid C++ objects.
  struct RequestAlias { std::array<std::byte,32> metadata; RequestView view; std::array<std::byte,8192-sizeof(RequestView)> tail{}; } a{};
  static_assert(sizeof(a)==8224);
  std::copy_n(f.request.begin(),32,a.metadata.begin()); a.view = {f.routes,f.hidden}; const auto old_view=a.view;
  std::array<Route,4> storage=f.routes;
  require(!decode_request(std::as_bytes(std::span(&a,1)),2,4,1,2,storage,a.view) && storage==f.routes &&
          same_span(a.view.routes,old_view.routes) && same_span(a.view.hidden,old_view.hidden), "body/request-view alias changed state");
  struct ResultAlias { std::array<std::byte,72> metadata; ResultView view; std::array<std::byte,16384-sizeof(ResultView)> tail{}; } b{};
  static_assert(sizeof(b)==16456);
  std::copy_n(f.result.begin(),72,b.metadata.begin()); b.view={f.metrics,f.rows}; const auto old_result=b.view;
  require(!decode_result(std::as_bytes(std::span(&b,1)),2,f.routes,b.view) && same(b.view.metrics,old_result.metrics) &&
          same_span(b.view.outputs,old_result.outputs), "body/result-view alias changed state");
  // Touching boundaries are not overlap.
  std::copy(f.hidden.begin(),f.hidden.end(),f.destination.begin()+8224);
  require(encode_request(f.routes,2,std::span(f.destination).subspan(8224,8192),std::span(f.destination).first(8224))==8224 &&
          std::memcmp(f.destination.data()+8224,f.hidden.data(),8192)==0, "adjacent nonoverlapping spans rejected/overwritten");
}

void maximum_batch() {
  // Static backing avoids ~70 MiB on the test thread's stack. Not codec allocations.
  static std::array<Route,8193> routes{}, storage{};
  static std::array<std::byte,4194304> hidden{};
  static std::array<std::byte,33554432> rows{};
  static std::array<std::byte,33620009> body{};
  static_assert(maximum_payload==33620008 && maximum_routes==8192 && maximum_tokens==1024);
  for (std::uint32_t i=0;i<8193;++i) routes[i]={i,i%128};
  const auto valid=std::span(routes).first(8192);
  require(unique_experts(valid,1024)==128 && !unique_experts(routes,1024), "maximum batch unique/range bound");
  body.fill(std::byte{0x5a}); hidden.fill(std::byte{0xab}); rows.fill(std::byte{0xcd});
  require(encode_request(valid,1024,hidden,body)==4259840 && body[4259840]==std::byte{0x5a}, "maximum request extent");
  constexpr std::array<unsigned char,8> last_be{0,0,0x1f,0xff,0,0,0,0x7f};
  require(std::memcmp(body.data()+65528,last_be.data(),8)==0, "maximum ordinal BE encoding");
  RequestView view;
  require(decode_request(std::span(body).first(4259840),1024,8192,0,1,storage,view) && view.routes.size()==8192 &&
          std::equal(valid.begin(),valid.end(),storage.begin()) && view.hidden.size()==hidden.size(), "maximum request decode");
  const auto saved=storage;
  const auto old_view=view;
  require(!decode_request(std::span(body).first(4259840),1024,8192,0,1,std::span(storage).first(8191),view) && storage==saved,
          "maximum short storage modified or accepted");
  require(same_span(view.routes,old_view.routes) && same_span(view.hidden,old_view.hidden), "maximum rejected view changed");
  body.fill(std::byte{0x5a});
  require(!encode_request(routes,1024,hidden,body) && !encode_result(routes,1024,{0,0,128,0,0},rows,body), "8193 routes accepted");
  unchanged(body);
  require(encode_result(valid,1024,{0,0,128,0,0},rows,body)==33620008 && body.back()==std::byte{0x5a}, "maximum result extent");
  ResultView result;
  require(decode_result(std::span(body).first(33620008),1024,valid,result) && result.metrics.hit_experts==128 &&
          result.outputs.size()==rows.size() && std::memcmp(result.outputs.data(),rows.data(),rows.size())==0, "maximum result decode");
  reject_result(body,valid,1024);
  // Placement is not hardcoded to N=2; E127 belongs to rank1 at N=7.
  const std::array<Route,1> one{{{7,127}}};
  const auto n=encode_request(one,1,std::span(hidden).first(4096),body);
  require(n==4104 && decode_request(std::span(body).first(n),1,1,1,7,storage,view), "N=7/domain endpoint rejected");
}

FrameHeader header(MessageKind kind) {
  FrameHeader h; h.kind=kind; h.deployment.fill(std::byte{0x19}); h.connection.fill(std::byte{0x37});
  h.sequence=0x1234567890abcdef; h.session_id=0x2134567890abcdef; h.position=4096; h.owner=3; h.node=11; h.domain=0;
  if(kind==MessageKind::execute){h.tokens=2;h.route_count=4;} return h;
}
ReceivedFrame reply(const FrameHeader& h, MessageKind kind) {
  ReceivedFrame r{IoStatus::success,h,0}; r.header.kind=kind;
  if(kind==MessageKind::result)r.payload_bytes=40+static_cast<std::size_t>(h.route_count)*4104;
  return r;
}
void responses() {
  for(unsigned from=0;from<=6;++from)for(unsigned to=0;to<=6;++to){
    const auto h=header(static_cast<MessageKind>(from)); const auto kind=static_cast<MessageKind>(to);
    require(response_matches(h,reply(h,kind),kind)==((from==1&&to==2)||(from==3&&to==4)||(from==5&&to==5)), "message kind pair differs");
  }
  const auto h=header(MessageKind::execute); const auto good=reply(h,MessageKind::result);
  auto rejects=[&](const ReceivedFrame& r){require(!response_matches(h,r,MessageKind::result),"response identity/status/extent ignored");};
  for(std::size_t i=0;i<32;++i){auto r=good;r.header.deployment[i]^=std::byte{1};rejects(r);r=good;r.header.connection[i]^=std::byte{1};rejects(r);}
  for(auto member:{&FrameHeader::sequence,&FrameHeader::session_id,&FrameHeader::position}){auto r=good;++(r.header.*member);rejects(r);}
  for(auto member:{&FrameHeader::owner,&FrameHeader::node,&FrameHeader::domain,&FrameHeader::tokens,&FrameHeader::route_count}){auto r=good;++(r.header.*member);rejects(r);}
  for(unsigned status:{1u,2u,99u}){auto r=good;r.header.status=static_cast<RemoteStatus>(status);rejects(r);
    auto bad=h;bad.status=r.header.status;require(!response_matches(bad,r,MessageKind::result),"failed request admitted");}
  for(unsigned status=1;status<=7;++status){auto r=good;r.status=static_cast<IoStatus>(status);rejects(r);}
  for(unsigned kind:{0u,1u,2u,3u,5u,99u}){auto r=good;r.header.kind=static_cast<MessageKind>(kind);rejects(r);}
  for(auto bytes:{std::size_t{0},good.payload_bytes-1,good.payload_bytes+1,std::numeric_limits<std::size_t>::max()}){auto r=good;r.payload_bytes=bytes;rejects(r);}
  for(auto kind:{MessageKind::hello,MessageKind::execute,MessageKind::close}){
    const auto answer=kind==MessageKind::hello?MessageKind::ready:kind==MessageKind::execute?MessageKind::result:MessageKind::close;
    for(auto tokens:{0u,1u,2u,1024u,1025u,0xffffffffu})for(auto count:{0u,1u,8u,9u,8192u,8193u,0xffffffffu}){
      auto input=header(kind);input.tokens=tokens;input.route_count=count;
      const bool legal=kind==MessageKind::execute?tokens>=1&&tokens<=1024&&count>=1&&count<=std::uint64_t(tokens)*8:tokens==0&&count==0;
      require(response_matches(input,reply(input,answer),answer)==legal,"response token/count bounds differ");
    }
    auto input=header(kind);auto r=reply(input,answer);++r.payload_bytes;
    require(!response_matches(input,r,answer),"extra control/result bytes admitted");
  }
}
} // namespace

int main() {
  track_allocations=true;
  known_m1_bytes(); known_batch_bytes(); malformed(); aliases(); maximum_batch(); responses();
  track_allocations=false;
  require(allocations==0,"codec/test checks allocated C++ heap memory");
  std::puts("Qwen route wire: independent BE/opaque bytes, batch unique Experts, bounds/alias/identity, zero C++ allocations PASS");
}
