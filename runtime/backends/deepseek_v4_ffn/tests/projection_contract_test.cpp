#include "mirage/backends/deepseek_v4_ffn/plugin.hpp"

#include <iostream>
#include <stdexcept>
#include <array>

int main() try {
  using namespace mirage;
  constexpr std::size_t values = 129280ULL * 4096;
  RuntimeTensorDescriptorV1 input{"input", 8192, ScalarType::bf16, 2,
                                  {1, 4096}, {4096, 1}};
  RuntimeTensorDescriptorV1 output{"logits", 129280 * 4, ScalarType::fp32, 2,
                                   {1, 129280}, {129280, 1}};
  ResidentOperandDescriptorV1 weight{"resident.head.weight", 0, values * 2,
                                      ScalarType::bf16, 2,
                                      {129280, 4096}, {4096, 1}};
  ResidentNodeDescriptorV1 node{"lm_head", "deepseek_v4.lm_head.v1", "sm_121",
      4'451'840, 256, &input, 1, &output, 1, nullptr, 0, &weight, 1};
  const auto check = [&](bool expected) {
    const char* reason{};
    if (backends::deepseek_v4_ffn::layer_shell_plugin().validate(&node, &reason) != expected)
      throw std::runtime_error("projection descriptor admission differs");
  };
  check(true);
  --weight.bytes;
  check(false);
  ++weight.bytes;
  --weight.element_strides[0];
  check(false);
  ++weight.element_strides[0];
  weight.dtype = ScalarType::fp32;
  check(false);
  weight.bytes = values * 4;
  check(false);  // Wider storage must also declare its wide physical view ID.
  weight.view_id = "resident.head.weight_fp32";
  check(true);
  output.dtype = ScalarType::bf16;
  check(false);  // Narrow weights must not silently narrow logits.
  const auto view = [](const char* name, ScalarType dtype,
                        std::initializer_list<std::int64_t> shape) {
    ResidentOperandDescriptorV1 v{};
    v.view_id=name; v.dtype=dtype; v.rank=shape.size();
    std::size_t axis=shape.size(), stride=1;
    for (auto it=shape.end();it!=shape.begin();) {
      --it;--axis;v.shape[axis]=*it;v.element_strides[axis]=stride;stride*=*it;
    }
    v.bytes=stride*(dtype==ScalarType::fp32?4:dtype==ScalarType::bf16?2:1);
    return v;
  };
  std::array views{
      view("hc_attn_fn",ScalarType::fp32,{24,16384}),
      view("hc_attn_scale",ScalarType::fp32,{3}),
      view("hc_attn_base",ScalarType::fp32,{24}),
      view("attn_norm.weight",ScalarType::bf16,{4096}),
      view("attn.wq_a.weight",ScalarType::fp8_e4m3,{1024,4096}),
      view("attn.wq_a.scale",ScalarType::uint8,{8,32}),
      view("attn.q_norm.weight",ScalarType::bf16,{1024}),
      view("attn.wq_b.weight",ScalarType::fp8_e4m3,{32768,1024}),
      view("attn.wq_b.scale",ScalarType::uint8,{256,8}),
      view("attn.wkv.weight",ScalarType::fp8_e4m3,{512,4096}),
      view("attn.wkv.scale",ScalarType::uint8,{4,32}),
      view("attn.kv_norm.weight",ScalarType::bf16,{512}),
      view("attn.attn_sink",ScalarType::fp32,{64}),
      view("attn.wo_a.weight",ScalarType::fp8_e4m3,{8,1024,4096}),
      view("attn.wo_b.weight",ScalarType::fp8_e4m3,{4096,8192}),
      view("attn.wo_b.scale",ScalarType::uint8,{32,64}),
      view("hc_ffn_fn",ScalarType::fp32,{24,16384}),
      view("hc_ffn_scale",ScalarType::fp32,{3}),
      view("hc_ffn_base",ScalarType::fp32,{24}),
      view("ffn_norm.weight",ScalarType::bf16,{4096}),
      ResidentOperandDescriptorV1{"attn.wo_a.scale_deepgemm",0,262144,ScalarType::int32,
                                   3,{8,1024,8},{8192,1,1024}},
      view("window_cos_sin_p128",ScalarType::fp32,{128,64})};
  RuntimeTensorDescriptorV1 expanded{"expanded",32768,ScalarType::bf16,3,{1,4,4096},{16384,4096,1}};
  std::array outputs{input, expanded,
      RuntimeTensorDescriptorV1{"post",16,ScalarType::fp32,2,{1,4},{4,1}},
      RuntimeTensorDescriptorV1{"comb",64,ScalarType::fp32,3,{1,4,4},{16,4,1}}};
  RuntimeTensorDescriptorV1 state{"kv",131072,ScalarType::bf16,2,{128,512},{512,1}};
  node = {"layer.0.prepare","deepseek_v4.window_prepare_c1_fp8_woa_tp2.v1","sm_121",
      4451840,256,&expanded,1,outputs.data(),4,&state,1,views.data(),views.size()};
  check(true);
  --views[20].bytes;check(false);++views[20].bytes;
  --views[20].element_strides[2];check(false);++views[20].element_strides[2];
  views[13].dtype=ScalarType::bf16;check(false);views[13].dtype=ScalarType::fp8_e4m3;
  --node.resident_operand_count;check(false);++node.resident_operand_count;
  --node.workspace_bytes;check(false);++node.workspace_bytes;
  node.kernel_id="deepseek_v4.window_prepare_c1.v1";check(false);
  node.kernel_id="deepseek_v4.window_prepare_c1_fp8_wo_tp2.v1";check(false);
  views[14]=view("attn.wo_b.weight_tp2",ScalarType::fp8_e4m3,{2,4096,4096});
  views[15]={"attn.wo_b.scale_deepgemm_tp2",0,262144,ScalarType::int32,
              3,{2,4096,8},{32768,1,4096}};
  check(true);
  --views[15].bytes;check(false);++views[15].bytes;
  --views[15].element_strides[2];check(false);++views[15].element_strides[2];
  node.kernel_id="deepseek_v4.window_prepare_c1_fp8_woa_tp2.v1";check(false);
  // Fused WQ-A/WKV: one N=1536 launch needs WKV rows/scales right after WQ-A.
  node.kernel_id="deepseek_v4.window_prepare_c1_fp8_wo_qkva_tp2.v1";check(false);
  views[4].offset=1<<20; views[9].offset=views[4].offset+4194304;
  views[5].offset=1<<24; views[10].offset=views[5].offset+256;
  check(true);
  views[9].offset+=256;check(false);views[9].offset-=256;
  views[10].offset+=256;check(false);views[10].offset-=256;
  node.kernel_id="deepseek_v4.window_prepare_c1_fp8_wo_tp2.v1";check(true);

  const auto rank3=[](const char* name, ScalarType dtype, std::int64_t rows,
                      std::int64_t columns) {
    ResidentOperandDescriptorV1 v{};
    v.view_id=name; v.dtype=dtype; v.rank=3;
    v.shape[0]=2; v.shape[1]=rows; v.shape[2]=columns;
    v.element_strides[0]=rows*columns; v.element_strides[1]=columns;
    v.element_strides[2]=1; v.bytes=static_cast<std::size_t>(2*rows*columns);
    return v;
  };
  std::array shared_views{
      rank3("layers.0.ffn.shared_experts.w13.weight_tp2",ScalarType::fp8_e4m3,2048,4096),
      rank3("layers.0.ffn.shared_experts.w13.scale_tp2",ScalarType::uint8,16,32),
      rank3("layers.0.ffn.shared_experts.w2.weight",ScalarType::fp8_e4m3,4096,1024),
      rank3("layers.0.ffn.shared_experts.w2.scale",ScalarType::uint8,32,8)};
  ResidentNodeDescriptorV1 shared{"layer.0.shared",
      "deepseek_v4.fp8_shared_expert_tp2_w13.v1","sm_121",18'944,256,
      &input,1,&input,1,nullptr,0,shared_views.data(),shared_views.size()};
  const auto check_shared=[&](bool expected) {
    const char* reason{};
    if (backends::deepseek_v4_ffn::shared_ffn_plugin().validate(&shared, &reason) !=
        expected) throw std::runtime_error("shared gate/up descriptor admission differs");
  };
  check_shared(true);
  shared_views[0].shape[1]=1024;check_shared(false);shared_views[0].shape[1]=2048;
  --shared_views[1].bytes;check_shared(false);++shared_views[1].bytes;
  shared_views[0].view_id="layers.0.ffn.shared_experts.w1.weight";check_shared(false);
  shared_views[0].view_id="layers.0.ffn.shared_experts.w13.weight_tp2";
  --shared.resident_operand_count;check_shared(false);++shared.resident_operand_count;
  shared.kernel_id="deepseek_v4.fp8_shared_expert_tp2.v1";check_shared(false);

  // BF16 routed partial: the combine and the routed node both declare it; the
  // FP32-input combine ids and FP32-accumulating routed paths keep FP32.
  RuntimeTensorDescriptorV1 routed_bf16{"routed",8192,ScalarType::bf16,2,{1,4096},{4096,1}};
  RuntimeTensorDescriptorV1 routed_fp32{"routed",16384,ScalarType::fp32,2,{1,4096},{4096,1}};
  std::array combine_inputs{routed_bf16, input};
  ResidentNodeDescriptorV1 combine{"layer.0.ffn_combine",
      "deepseek_v4.ffn_combine_tp2_bf16.v1","sm_121",0,256,
      combine_inputs.data(),2,&input,1,nullptr,0,nullptr,0};
  const auto check_combine=[&](bool expected) {
    const char* reason{};
    if (backends::deepseek_v4_ffn::shared_ffn_plugin().validate(&combine, &reason) !=
        expected) throw std::runtime_error("BF16 combine descriptor admission differs");
  };
  check_combine(true);
  combine_inputs[0]=routed_fp32;check_combine(false);
  combine.kernel_id="deepseek_v4.ffn_combine_tp2.v1";check_combine(true);
  combine_inputs[0]=routed_bf16;check_combine(false);
  combine.kernel_id="deepseek_v4.ffn_combine_tp2_bf16.v1";
  --combine_inputs[0].bytes;check_combine(false);++combine_inputs[0].bytes;

  RuntimeTensorDescriptorV1 ids{"route_ids",24,ScalarType::int32,2,{1,6},{6,1}};
  RuntimeTensorDescriptorV1 weights_in{"route_weights",24,ScalarType::fp32,2,{1,6},{6,1}};
  std::array routed_inputs{input, ids, weights_in};
  RuntimeTensorDescriptorV1 routed_out=routed_bf16;
  ResidentNodeDescriptorV1 experts{"layer.0.experts",
      "deepseek_v4.fp4_routed_expert.v1","sm_121",65'536,256,
      routed_inputs.data(),3,&routed_out,1,nullptr,0,nullptr,0};
  RoutedDomainDescriptorV1 domain{0,0,256,6};
  const auto check_routed=[&](bool expected) {
    const char* reason{};
    if (backends::deepseek_v4_ffn::routed_plugin().validate_node(
            nullptr, &experts, &domain, &reason) != expected)
      throw std::runtime_error("routed BF16/FP32 output admission differs");
  };
  check_routed(true);
  routed_out=routed_fp32;check_routed(true);
  routed_out.bytes=8192;check_routed(false);
  routed_out=routed_bf16;routed_out.dtype=ScalarType::fp8_e4m3;check_routed(false);

  // Local vocab argmax keeps the lm_head/greedy ports; only the ids change.
  {
    RuntimeTensorDescriptorV1 head_in{"final",8192,ScalarType::bf16,2,{1,4096},{4096,1}};
    RuntimeTensorDescriptorV1 logits{"logits",129280*4,ScalarType::fp32,2,{1,129280},{129280,1}};
    RuntimeTensorDescriptorV1 token{"token",8,ScalarType::int64,1,{1},{1}};
    ResidentOperandDescriptorV1 head{"resident.head.weight",0,values*2,ScalarType::bf16,2,
                                     {129280,4096},{4096,1}};
    ResidentNodeDescriptorV1 local_head{"lm_head","deepseek_v4.lm_head_local_argmax.v1",
        "sm_121",4'451'840,256,&head_in,1,&logits,1,nullptr,0,&head,1};
    ResidentNodeDescriptorV1 local_greedy{"greedy","deepseek_v4.greedy_from_local.v1",
        "sm_121",0,256,&logits,1,&token,1,nullptr,0,nullptr,0};
    const auto check_local=[&](const ResidentNodeDescriptorV1& item, bool expected) {
      const char* reason{};
      if (backends::deepseek_v4_ffn::layer_shell_plugin().validate(&item, &reason) !=
          expected) throw std::runtime_error("local argmax descriptor admission differs");
    };
    check_local(local_head,true);
    check_local(local_greedy,true);
    logits.dtype=ScalarType::bf16;check_local(local_head,false);check_local(local_greedy,false);
    logits.dtype=ScalarType::fp32;
    local_head.operation_id="greedy";check_local(local_head,false);
  }
  std::cout << "projection contract: BF16/FP32, fused WQ-A/WKV and gate/up, "
               "BF16 routed partial, local argmax, "
               "rejected extent/stride/dtype/placement PASS\n";
} catch (const std::exception& error) {
  std::cerr << error.what() << '\n';
  return 1;
}
