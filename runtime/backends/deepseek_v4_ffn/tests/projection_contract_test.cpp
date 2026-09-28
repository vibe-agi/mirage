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
  std::cout << "projection contract: BF16/FP32 and rejected extent/stride/dtype PASS\n";
} catch (const std::exception& error) {
  std::cerr << error.what() << '\n';
  return 1;
}
