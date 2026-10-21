#pragma once

// Shared schema/release fixtures for the two actual readiness serializers only.
#include "session_backend_service.hpp"
#include <iostream>
#include <fstream>
#include <filesystem>
#include <nlohmann/json.hpp>
#include <sstream>
#include <stdexcept>

namespace mirage::model_service::test {
inline void check(bool ok, const char* why) {
  if (!ok) throw std::runtime_error(why);
}
template <typename Emit, typename ReadProvenance>
void provenance_emission_cases(Emit emit, ReadProvenance read_provenance) {
  SessionBackendInfo info{"cpu", 1024, {16}, true, 1};
  SessionBackendInfo::PairProvenance p{};
  p.kind = "mirage.v41.target";
  p.model_id = "nvidia/DeepSeek-V4.1-Flash-NVFP4";
  p.source_revision = "3431dde3247c13b5957f682b1e3c6fcae2566079";
  p.kernel_id = "deepseek_v41.nvfp4_routed_expert.v1";
  p.target_sm = "sm_121"; p.code_arch = "sm_121a";
  p.overlay_sha256 = "5a777976d86d03b681fde951c08908bc49e3b243007e8cfed3c1934bcb07a2c5";
  p.quantization_id = "nvfp4-e2m1-e4m3-group16-w4a4-v1";
  p.package_sha256 = {std::string(64, 'a'), std::string(64, 'b')}; p.build_id = std::string(64, 'c');
  p.activation_sha256 = {std::string(64, 'd'), std::string(64, 'e')};
  p.block_bytes = 19'910'656; p.workspace_bytes_per_token = 11'149'568;
  p.layout_sha256 = "297ec0ff95e41a73bf4a86c761747f52881e7165873a6c320753e353fffd2510";
  p.served_model = "deepseek-v4.1-flash";
  for (std::uint32_t schema : {1, 2}) {
    p.schema_version = schema;
    p.release_build_id = schema == 2 ? std::optional<std::string>(std::string(64, 'f')) : std::nullopt;
    info.provenance = p;
    std::istringstream input;
    std::ostringstream output;
    emit(info, input, output);
    const auto wire = read_provenance(output.str());
    check(wire["schema_version"] == schema && wire.size() == (schema == 1 ? 16 : 17) &&
        wire.contains("release_build_id") == (schema == 2), "provenance shape differs");
    if (schema == 2) check(wire["release_build_id"] == std::string(64, 'f'), "release ID differs");
    std::cout << "nvfp4_schema" << schema << "_wire " << wire.dump() << '\n';
  }
  for (std::uint32_t schema : {1, 2, 3}) {
    p.schema_version = schema;
    p.release_build_id = schema == 1 ? std::optional<std::string>(std::string(64, 'f')) : std::nullopt;
    info.provenance = p;
    std::istringstream input;
    std::ostringstream output;
    bool refused = false;
    try { emit(info, input, output); } catch (const std::exception&) { refused = true; }
    check(refused && output.str().empty(), "inconsistent provenance published");
  }
  for (const auto& id : {std::string(), std::string(63, 'a'), std::string(65, 'a'), std::string(64, 'A'), std::string(64, 'z')}) {
    p.schema_version = 2; p.release_build_id = id; info.provenance = p;
    std::istringstream input; std::ostringstream output;
    bool refused = false;
    try { emit(info, input, output); } catch (const std::exception&) { refused = true; }
    check(refused && output.str().empty(), "malformed release ID published");
  }

  p.schema_version = 3; p.release_build_id = std::string(64, 'f');
  p.architecture_profile = "deepseek-v41-flash-nvfp4-sm121a-v1";
  p.composition_sha256 = std::string(64, 'a'); p.source_layout_sha256 = std::string(64, 'b');
  p.model_id = "compatible/base"; p.served_model = "custom/model";
  for (const auto& overlay : {std::string(), std::string(64, 'd')}) {
    p.overlay_sha256 = overlay; info.provenance = p;
    std::istringstream input; std::ostringstream output; emit(info,input,output);
    const auto wire = read_provenance(output.str());
    check(wire.size() == 20 && wire.at("schema_version") == 3 && wire.at("served_model") == "custom/model" &&
          wire.at("composition_sha256") == *p.composition_sha256 && wire.at("source_layout_sha256") == *p.source_layout_sha256 &&
          (overlay.empty() ? wire.at("overlay_sha256").is_null() : wire.at("overlay_sha256") == overlay),
          "composition provenance wire differs");
  }

  {
    auto n = p;
    n.architecture_profile = "deepseek-v41-flash-1017-mxfp4-sm121a-v1";
    n.model_id = "deepseek-ai/DeepSeek-V4.1-Flash-1017";
    n.source_revision = "1bae0e1088993b9b82de08f59de5be5a34e42170";
    n.kernel_id = "deepseek_v41.fp4_routed_expert.v1";
    n.quantization_id = "fp4-e2m1-ue8m0-group32-v1";
    n.block_bytes = 18'800'640; n.workspace_bytes_per_token = 52'480;
    n.layout_sha256 = "adf2142788fc99e43023cc1f76d5ef1f73bce8b39969d61352f59d29297026ad";
    n.build_id = "ce7c85f2696a95e8e4fbdc1361becc4e0d57797c176a4f6651ae58df799b546a";
    n.overlay_sha256.clear(); info.provenance = n;
    std::istringstream input; std::ostringstream output; emit(info,input,output);
    const auto wire = read_provenance(output.str());
    check(wire.size()==20 && wire.at("architecture_profile")==*n.architecture_profile &&
          wire.at("overlay_sha256").is_null(), "native readiness differs");
    for (const auto* field : {"source_revision", "model_id", "kernel_id", "quantization_id", "layout_sha256", "build_id"}) {
      auto bad=n;
      if (std::string(field)=="source_revision") bad.source_revision=std::string(40,'1');
      if (std::string(field)=="model_id") bad.model_id="compatible/base";
      if (std::string(field)=="kernel_id") bad.kernel_id=p.kernel_id;
      if (std::string(field)=="quantization_id") bad.quantization_id=p.quantization_id;
      if (std::string(field)=="layout_sha256") bad.layout_sha256=std::string(64,'a');
      if (std::string(field)=="build_id") bad.build_id=std::string(64,'a');
      info.provenance=bad; std::istringstream empty; std::ostringstream rejected;
      bool refused=false; try { emit(info,empty,rejected); } catch(const std::exception&) { refused=true; }
      check(refused && rejected.str().empty(), "mixed native readiness published");
    }
  }

  {
    auto pipeline = pipeline_provenance_from_json(nlohmann::json::parse(
        std::ifstream(std::filesystem::path(__FILE__).parent_path() / "../../../../tests/fixtures/v41_pipeline_provenance.json")));
    info.provenance = pipeline;
    std::istringstream input; std::ostringstream output; emit(info,input,output);
    const auto wire = read_provenance(output.str());
    check(wire == provenance_json(SessionBackendInfo::Provenance{pipeline}), "pipeline round trip differs");
    for(const auto& [quantum,duty]:{std::pair{16384,75},std::pair{32768,100}}) {
      auto selected=wire;selected["performance_policy"]["quantum"]=quantum;selected["performance_policy"]["duty_percent"]=duty;
      info.provenance=pipeline_provenance_from_json(selected);
      std::istringstream request;std::ostringstream emitted;emit(info,request,emitted);
      check(read_provenance(emitted.str())==selected,"pipeline selected prefill policy changed in readiness");
    }
    for(const auto& [quantum,duty]:{std::pair{32768,75},std::pair{16384,100},std::pair{65536,100},std::pair{32768,0}}) {
      auto bad=wire;bad["performance_policy"]["quantum"]=quantum;bad["performance_policy"]["duty_percent"]=duty;
      bool refused=false;try {static_cast<void>(pipeline_provenance_from_json(bad));}catch(const std::exception&){refused=true;}
      check(refused,"pipeline invalid prefill policy published");
    }
    for (const auto count : {2U,3U,5U}) {
      auto bad = wire; auto rows = bad["ranks"];
      bad["ranks"] = nlohmann::json::array();
      for (unsigned i=0;i<count;++i) bad["ranks"].push_back(rows[i%4]);
      bool refused=false; try { static_cast<void>(pipeline_provenance_from_json(bad)); } catch(const std::exception&) { refused=true; }
      check(refused,"pipeline rank count accepted");
    }
    for (const auto* field : {"order","duplicate","composition","profile"}) {
      auto bad = wire;
      if (std::string(field)=="order") std::swap(bad["ranks"][2],bad["ranks"][3]);
      if (std::string(field)=="duplicate") bad["ranks"][3]=bad["ranks"][2];
      if (std::string(field)=="composition") bad["ranks"][3]["composition_sha256"]=std::string(64,'0');
      if (std::string(field)=="profile") bad["execution_profile"]="spmd-tp4";
      bool refused=false; try { static_cast<void>(pipeline_provenance_from_json(bad)); } catch(const std::exception&) { refused=true; }
      check(refused,"pipeline mixed identity accepted");
    }
  }

  // TP2 column split (backends/deepseek_v41_ffn/.../nvfp4_colsplit.hpp): its
  // kernel id, 9,957,376-byte blocks and a well-formed layout digest are
  // published; mixing either identity's kernel, block size or layout is not.
  const std::string colsplit_kernel = "deepseek_v41.nvfp4_routed_expert.colsplit2.v1";
  const std::string ep2_layout = p.layout_sha256;
  p.kernel_id = colsplit_kernel; p.block_bytes = 9'957'376; p.layout_sha256 = std::string(64, '9');
  info.provenance = p;
  {
    std::istringstream input; std::ostringstream output; emit(info, input, output);
    const auto wire = read_provenance(output.str());
    check(wire.at("kernel_id") == colsplit_kernel && wire.at("block_bytes") == 9'957'376 &&
          wire.at("layout_sha256") == std::string(64, '9'), "column-split provenance wire differs");
  }
  struct Mixed { std::string kernel; std::uint64_t block; std::string layout; };
  for (const auto& mixed : {Mixed{colsplit_kernel, 19'910'656, std::string(64, '9')},
                            Mixed{colsplit_kernel, 9'957'376, std::string(63, '9')},
                            Mixed{colsplit_kernel, 9'957'376, std::string(64, 'G')},
                            Mixed{"deepseek_v41.nvfp4_routed_expert.v1", 9'957'376, std::string(64, '9')},
                            Mixed{"deepseek_v41.nvfp4_routed_expert.v1", 19'910'656, std::string(64, '9')},
                            Mixed{"deepseek_v41.nvfp4_routed_expert.v1", 9'957'376, ep2_layout}}) {
    p.kernel_id = mixed.kernel; p.block_bytes = mixed.block; p.layout_sha256 = mixed.layout;
    info.provenance = p;
    std::istringstream input; std::ostringstream output;
    bool refused = false;
    try { emit(info, input, output); } catch (const std::exception&) { refused = true; }
    check(refused && output.str().empty(), "mixed routed-Expert identity published");
  }
}
}  // namespace mirage::model_service::test
