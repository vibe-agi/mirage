#include "shared_fixture.hpp"
#include "sha256.hpp"

#include <array>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>

namespace a=mirage::backends::glm_moe_dsa_resident::acceptance;
using Json=nlohmann::json;
namespace {
void require(bool value,const char* reason) { if(!value) {std::cerr<<reason<<'\n';std::exit(1);} }
void write(const std::filesystem::path& file,const std::string& value) {
  std::ofstream stream(file,std::ios::binary);stream.write(value.data(),static_cast<std::streamsize>(value.size()));
}
template<class F> void rejects(F callback,const char* reason) {
  bool caught=false;try{callback();}catch(const std::exception&){caught=true;}require(caught,reason);
}

void test_fixture() {
  const auto stamp=std::chrono::steady_clock::now().time_since_epoch().count();
  const auto root=std::filesystem::temp_directory_path()/("mirage-shared-fixture-test-"+std::to_string(stamp));
  require(std::filesystem::create_directory(root),"cannot create isolated fixture");
  Json j={{"schema_version",1},{"kind","glm-moe-dsa-layer3-routed-mlp-bridge-fixture"},
    {"target",{{"model_id","zai-org/GLM-5.3"},{"revision","187fb9fff6319062325ff825627ef6db084d9bc6"}}},
    {"input",{{"capture_layer_id",3}}},{"bitwise_repeatable",true},
    {"resident_oracle",{{"comparison","native-physical-storage-byte-exact"},{"verified_views",6},{"capture_passes",2}}}};
  auto artifact=[&](const char* group,const std::string& name,std::size_t bytes,
                    const char* dtype,Json shape,Json strides) {
    std::string payload(bytes,'\0');const auto filename=name+".bin";write(root/filename,payload);
    j[group][name]={{"file",filename},{"bytes",bytes},{"dtype",dtype},{"shape",shape},
                   {"element_strides",strides},{"sha256",mirage::detail::sha256_hex(payload)}};
  };
  for(const char* role:{"ffn_input","routed_output","shared_output","combined_output"})
    artifact("artifacts",role,12288,"bf16",{1,6144},{6144,1});
  artifact("resident_views","resident.layer.3.shared.gate_up.weight",25165824,"fp8_e4m3",{4096,6144},{6144,1});
  artifact("resident_views","resident.layer.3.shared.gate_up.inverse_scale",196608,"int32",{4096,12},{1,4096});
  artifact("resident_views","resident.layer.3.shared.down.weight",12582912,"fp8_e4m3",{6144,2048},{2048,1});
  artifact("resident_views","resident.layer.3.shared.down.inverse_scale",98304,"int32",{6144,4},{1,6144});
  artifact("artifacts","router_logits",1024,"fp32",{1,256},{256,1});
  artifact("artifacts","route_ids",32,"int32",{1,8},{8,1});
  artifact("artifacts","route_weights",32,"fp32",{1,8},{8,1});
  artifact("resident_views","resident.layer.3.router.weight",3145728,"bf16",{256,6144},{6144,1});
  artifact("resident_views","resident.layer.3.router.correction_bias",1024,"fp32",{256},{1});
  const auto digest=mirage::detail::sha256_hex(j.dump());write(root/"receipt.json",j.dump(2));
  const auto valid=a::load_fixture(root,digest);require(valid.artifacts.size()==8,"fixture subset missing");
  const auto router=a::load_router_fixture(root,digest);
  require(router.artifacts.size()==6,"Router must load only its authenticated subset");
  require(!router.artifacts.contains("w13"),"Router loader read shared weights");
  j["resident_views"]["resident.layer.3.router.correction_bias"]["shape"]={1,256};
  write(root/"receipt.json",j.dump());
  rejects([&]{static_cast<void>(a::load_router_fixture(root,mirage::detail::sha256_hex(j.dump())));},
          "Router loader repaired a wrong bias rank");
  j=valid.receipt;write(root/"receipt.json",j.dump());
  rejects([&]{static_cast<void>(a::load_fixture(root,std::string(64,'0')));},"bad root hash accepted");
  j["resident_views"]["resident.layer.3.shared.down.inverse_scale"]["element_strides"]={4,1};
  write(root/"receipt.json",j.dump());
  rejects([&]{static_cast<void>(a::load_fixture(root,mirage::detail::sha256_hex(j.dump())));},"repacked scales accepted");
  j=valid.receipt;j["artifacts"]["ffn_input"]["file"]="../outside";write(root/"receipt.json",j.dump());
  rejects([&]{static_cast<void>(a::load_fixture(root,mirage::detail::sha256_hex(j.dump())));},"path escape accepted");
  write(root/"receipt.json",valid.receipt.dump());write(root/"ffn_input.bin",std::string(12288,'x'));
  rejects([&]{static_cast<void>(a::load_fixture(root,digest));},"tampered artifact accepted");
  // Only this test-created, unique directory is removed; no caller artifacts.
  std::filesystem::remove_all(root);
}

void test_comparison() {
  const std::array zero{std::byte{0},std::byte{0}};
  const std::array one{std::byte{0x80},std::byte{0x3f}};
  const std::array nan{std::byte{0xc0},std::byte{0x7f}};
  require(a::compare_bf16(zero,zero)["passed"].get<bool>(),"zero identity failed");
  require(!a::compare_bf16(one,zero)["passed"].get<bool>(),"zero reference hid nonzero error");
  require(!a::compare_bf16(nan,nan)["passed"].get<bool>(),"NaN passed numerical gate");
}
}
int main(){test_fixture();test_comparison();std::cout<<"shared fixture host tests passed\n";}
