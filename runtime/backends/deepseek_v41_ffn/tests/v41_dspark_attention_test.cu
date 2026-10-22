// Gate of deepseek_v41.dspark_attention.tp4_local.v1 (module M3b) through the
// resident Plugin: four emulated TP4 ranks (host threads, the loopback R4
// collective of modules/tp2_serving) run one DSparkBlock attention over the five
// block rows at positions P+1 .. P+5 against a double host model of the official
// DSparkAttention.forward with every quantization explicit (BF16 rounds, act_quant
// E4M3 round trips, the FP8 weights, the BF16 wo_a fold, the FP32 R4 fold of the
// wo_b K slices). Checks:
//   1. the four ranks' outputs are bit-identical (replicated inputs, R4 everywhere);
//   2. attention [5, 4, 5120] vs the host model within a BF16 / FP8 tolerance, and
//      attention_pre [5, 4] (the Sinkhorn pre-mix) within 1e-4;
//   3. the list: ring slots outside (P - 128, P], empty slots (map 0) and stale slots
//      (an older position's map entry) hold poison rows that would dominate the
//      softmax if attended; the boundary slots (newest / oldest) carry emphasised
//      keys so dropping one is visible;
//   4. contract rejections (a target layer id, 16 operands, a wrong state shape);
//   5. (M11) the few-row FP8 GEMM path (default) against the admitted-cubin path
//      (MIRAGE_V41_DSPARK_GEMV_ROWS=0 at instance creation): byte-identical outputs.
// --time prints the step time on one rank with a no-op collective (both paths).
#include "v41_dspark_reference.hpp"

#include "loopback_collective.hpp"
#include "mirage/backends/deepseek_v41_ffn/dspark_v41.h"

#include <cuda.h>
#include <cuda_runtime.h>

#include <array>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace dspark_test;
namespace v41 = mirage::backends::deepseek_v41_ffn;
namespace tp2 = mirage::tp2_serving;
using Loopback = tp2::BasicLoopbackCollective<tp2::CudaLoopbackMemory>;

constexpr std::size_t kWorkspace = 8U * 1024U * 1024U;  // the Plan's explicit value
constexpr int kLayer = 40;
const float kSoftmaxScale = from_bits(0x3d3504f3U);  // 512^-0.5 as the cubin's FMUL constant

bool no_op_collective(void*, const void*, void*, std::size_t, void*) noexcept { return true; }

struct Weights {
  std::vector<float> fn, scale, base, sink;
  std::vector<std::uint16_t> attn_norm, q_norm, kv_norm;
  Fp8Matrix wq_a, wkv;
  std::array<Fp8Matrix, kWorld> wq_b, wo_a, wo_b;
  Device d_fn, d_scale, d_base, d_attn_norm, d_wq_a, d_wq_a_s, d_q_norm, d_wkv, d_wkv_s, d_kv_norm, d_sink;
  std::array<Device, kWorld> d_wq_b, d_wq_b_s, d_wo_a, d_wo_a_s, d_wo_b, d_wo_b_s;

  explicit Weights(Rng& rng) {
    fn.resize(static_cast<std::size_t>(24) * kHc * kHidden);
    for (auto& v : fn) v = static_cast<float>(rng.normal() * 0.01);
    scale = {static_cast<float>(rng.uniform(0.8, 1.2)), static_cast<float>(rng.uniform(0.8, 1.2)),
             static_cast<float>(rng.uniform(0.8, 1.2))};
    base.resize(24);
    for (auto& v : base) v = static_cast<float>(rng.normal() * 0.5);
    sink.resize(kHeads);
    for (auto& v : sink) v = static_cast<float>(rng.normal());
    attn_norm = uniform_bf16(kHidden, 0.5, 1.5, rng);
    q_norm = uniform_bf16(kQRank, 0.5, 1.5, rng);
    kv_norm = uniform_bf16(kHeadDim, 1.0, 2.0, rng);
    wq_a = make_fp8_matrix(kQRank, kHidden, 1.0 / std::sqrt(kHidden), rng);
    wkv = make_fp8_matrix(kHeadDim, kHidden, 1.0 / std::sqrt(kHidden), rng);
    for (int r = 0; r < kWorld; ++r) {
      auto& w = wq_b[static_cast<std::size_t>(r)];
      w = make_fp8_matrix(kLocalHeads * kHeadDim, kQRank, 2.0 / std::sqrt(kQRank), rng);  // peaked scores
      wo_a[static_cast<std::size_t>(r)] = make_fp8_matrix(kORows, 8 * kHeadDim, 1.0 / std::sqrt(8 * kHeadDim), rng);
      wo_b[static_cast<std::size_t>(r)] = make_fp8_matrix(kHidden, kORows, 1.0 / std::sqrt(kGroups * kORank), rng);
    }
    d_fn = upload(fn);
    d_scale = upload(scale);
    d_base = upload(base);
    d_sink = upload(sink);
    d_attn_norm = upload(attn_norm);
    d_q_norm = upload(q_norm);
    d_kv_norm = upload(kv_norm);
    d_wq_a = upload(wq_a.codes);
    d_wq_a_s = upload(wq_a.scales);
    d_wkv = upload(wkv.codes);
    d_wkv_s = upload(wkv.scales);
    for (int r = 0; r < kWorld; ++r) {
      const auto i = static_cast<std::size_t>(r);
      d_wq_b[i] = upload(wq_b[i].codes);
      d_wq_b_s[i] = upload(wq_b[i].scales);
      d_wo_a[i] = upload(wo_a[i].codes);
      d_wo_a_s[i] = upload(wo_a[i].scales);
      d_wo_b[i] = upload(wo_b[i].codes);
      d_wo_b_s[i] = upload(wo_b[i].scales);
    }
  }
};

// The rank's node: the target's 17 window-attention operands in the target's order.
std::unique_ptr<Node> make_node(const Weights& w, int rank, void* ring, void* slot_map, std::vector<std::string>& ids) {
  auto n = std::make_unique<Node>();
  n->op = "layer." + std::to_string(kLayer) + ".attention";
  n->kernel = "deepseek_v41.dspark_attention.tp4_local.v1";
  n->inputs = {tensor("activation.embedding", B16, 2, {kBlock, kHc, kHidden}),
               tensor("activation.pre_mix.initial", F32, 4, {kBlock, kHc})};
  n->outputs = {tensor("activation.layer.40.attention", B16, 2, {kBlock, kHc, kHidden}),
                tensor("activation.layer.40.attention_pre", F32, 4, {kBlock, kHc})};
  n->states = {tensor("state.dspark.kv.40", B16, 2, {kWindow, kHeadDim}),
               tensor("state.dspark.slot_position", I64, 8, {kWindow})};
  n->state_ptrs = {ring, slot_map};
  const std::string r = ".rank" + std::to_string(rank), s = "resident.mtp.0.";
  ids = {s + "hc_attn_fn", s + "hc_attn_scale", s + "hc_attn_base", s + "attn_norm.weight",
         s + "attn.wq_a.weight", s + "attn.wq_a.scale", s + "attn.q_norm.weight",
         s + "attn.wq_b.weight" + r, s + "attn.wq_b.scale" + r, s + "attn.wkv.weight", s + "attn.wkv.scale",
         s + "attn.kv_norm.weight", s + "attn.attn_sink" + r, s + "attn.wo_a.weight" + r, s + "attn.wo_a.scale" + r,
         s + "attn.wo_b.weight" + r, s + "attn.wo_b.scale" + r};
  const auto i = static_cast<std::size_t>(rank);
  auto add = [&](std::size_t index, const void* p, ResidentOperandDescriptorV1 d) {
    d.view_id = ids[index].c_str();
    n->operands.push_back(d);
    n->operand_ptrs.push_back(p);
  };
  add(0, w.d_fn.p, operand("", F32, 4, {24, kHc * kHidden}));
  add(1, w.d_scale.p, operand("", F32, 4, {3}));
  add(2, w.d_base.p, operand("", F32, 4, {24}));
  add(3, w.d_attn_norm.p, operand("", B16, 2, {kHidden}));
  add(4, w.d_wq_a.p, operand("", F8, 1, {kQRank, kHidden}));
  add(5, w.d_wq_a_s.p, operand("", U8, 1, {kQRank / 32, kHidden / 32}));
  add(6, w.d_q_norm.p, operand("", B16, 2, {kQRank}));
  add(7, w.d_wq_b[i].p, operand("", F8, 1, {kLocalHeads * kHeadDim, kQRank}));
  add(8, w.d_wq_b_s[i].p, operand("", U8, 1, {kLocalHeads * kHeadDim / 32, kQRank / 32}));
  add(9, w.d_wkv.p, operand("", F8, 1, {kHeadDim, kHidden}));
  add(10, w.d_wkv_s.p, operand("", U8, 1, {kHeadDim / 32, kHidden / 32}));
  add(11, w.d_kv_norm.p, operand("", B16, 2, {kHeadDim}));
  add(12, w.d_sink.at(static_cast<std::size_t>(rank) * kLocalHeads * 4), operand("", F32, 4, {kLocalHeads}));
  add(13, w.d_wo_a[i].p, operand("", F8, 1, {kORows, 8 * kHeadDim}));
  add(14, w.d_wo_a_s[i].p, operand("", U8, 1, {kORows / 32, 8 * kHeadDim / 32}));
  add(15, w.d_wo_b[i].p, operand("", F8, 1, {kHidden, kORows}));
  add(16, w.d_wo_b_s[i].p, operand("", U8, 1, {kHidden / 32, kORows / 32}));
  n->finish(kWorkspace);
  return n;
}

struct Ranks {
  CUcontext context{};
  Loopback collective{kWorld};
  std::array<v41::ActivationInput, kWorld> activations{};
  std::array<void*, kWorld> instances{};
  std::array<std::unique_ptr<Node>, kWorld> nodes;
  std::array<std::vector<std::string>, kWorld> ids;
  std::array<Device, kWorld> workspace, out_hidden, out_pre;
  std::array<cudaStream_t, kWorld> streams{};
  int owner_token{};

  Ranks(const Weights& w, void* ring, void* slot_map) {
    check(cuCtxGetCurrent(&context), "cuCtxGetCurrent");
    const auto& plugin = v41::resident_plugin();
    for (int r = 0; r < kWorld; ++r) {
      const auto i = static_cast<std::size_t>(r);
      nodes[i] = make_node(w, r, ring, slot_map, ids[i]);
      auto& a = activations[i];
      a.expected_context = context;
      a.context_owner = std::shared_ptr<const void>(&owner_token, [](const void*) {});
      a.tensor_parallel_world = kWorld;
      a.tensor_parallel_rank = static_cast<std::uint32_t>(r);
      a.tensor_parallel_opaque = &collective.handle(static_cast<std::uint32_t>(r));
      a.all_reduce_bf16 = &Loopback::all_reduce_bf16;
      a.all_reduce_fp32 = &Loopback::all_reduce_fp32;
      a.all_gather_fp32 = &Loopback::all_gather_fp32;
      a.attention_profile = v41::V41AttentionProfile::flash_1017_v1;
      const ResidentNodeDescriptorV1* descs[] = {&nodes[i]->desc};
      const char* reason = nullptr;
      instances[i] = plugin.create(&a, descs, 1, &reason);
      if (instances[i] == nullptr)
        throw std::runtime_error("plugin create rank " + std::to_string(r) + ": " + (reason ? reason : "?"));
      workspace[i] = Device(kWorkspace);
      out_hidden[i] = Device(static_cast<std::size_t>(kBlock) * kHc * kHidden * 2);
      out_pre[i] = Device(static_cast<std::size_t>(kBlock) * kHc * 4);
      check(cudaStreamCreateWithFlags(&streams[i], cudaStreamNonBlocking), "stream");
    }
  }
  ~Ranks() {
    for (int r = 0; r < kWorld; ++r) {
      const auto i = static_cast<std::size_t>(r);
      if (instances[i] != nullptr) v41::resident_plugin().destroy(instances[i]);
      if (streams[i] != nullptr) cudaStreamDestroy(streams[i]);
    }
  }

  // Every rank launches on its own thread (the loopback meets all four).
  std::array<std::int32_t, kWorld> launch(const Device& hidden, const Device& pre_mix, std::uint64_t anchor,
                                          std::size_t tokens = 1) {
    std::array<std::int32_t, kWorld> status{};
    auto run = [&](int r) {
      const auto i = static_cast<std::size_t>(r);
      if (cuCtxSetCurrent(context) != CUDA_SUCCESS) {
        status[i] = -1;
        collective.abort();
        return;
      }
      if (cudaMemsetAsync(out_hidden[i].p, 0x5a, out_hidden[i].bytes, streams[i]) != cudaSuccess) {
        status[i] = -3;
        collective.abort();
        return;
      }
      mirage::ResidentLaunchV1 request{};
      request.descriptor = &nodes[i]->desc;
      const void* inputs[] = {hidden.p, pre_mix.p};
      void* outputs[] = {out_hidden[i].p, out_pre[i].p};
      request.inputs = inputs;
      request.outputs = outputs;
      request.mutable_state = nodes[i]->state_ptrs.data();
      request.resident_operands = nodes[i]->operand_ptrs.data();
      request.workspace = workspace[i].p;
      request.tokens = tokens;
      request.position = anchor;
      request.stream = streams[i];
      status[i] = v41::resident_plugin().launch(instances[i], &request);
      if (status[i] != 0) {
        collective.abort();
        return;
      }
      if (cudaStreamSynchronize(streams[i]) != cudaSuccess) status[i] = -2;
    };
    std::vector<std::thread> threads;
    for (int r = 1; r < kWorld; ++r) threads.emplace_back(run, r);
    run(0);
    for (auto& t : threads) t.join();
    return status;
  }
};

// ---- the host model ------------------------------------------------------------------
struct Reference {
  std::vector<float> attention;  // [5][4][5120] BF16 values
  std::vector<float> pre;        // [5][4]
};

Reference host_model(const Weights& w, const std::vector<float>& hidden, const std::vector<float>& pre_mix,
                     const std::vector<float>& ring, const std::vector<long long>& slot_map, long long anchor) {
  Reference ref;
  ref.attention.resize(static_cast<std::size_t>(kBlock) * kHc * kHidden);
  ref.pre.resize(static_cast<std::size_t>(kBlock) * kHc);
  const auto attn_norm = as_float(w.attn_norm), q_norm = as_float(w.q_norm), kv_norm = as_float(w.kv_norm);
  // The list (official get_dspark_topk_idxs with the reference's -1 for invalid slots).
  const int slots = static_cast<int>(std::min<long long>(kWindow, anchor + 1));
  std::vector<int> list;
  for (int j = 0; j < slots; ++j) {
    const long long q = anchor - ((anchor - j) % kWindow);
    list.push_back(slot_map[static_cast<std::size_t>(j)] == q + 1 ? j : -1);
  }
  for (int i = 0; i < kBlock; ++i) list.push_back(kWindow + i);
  std::vector<Mixes> mixes(kBlock);
  std::vector<std::vector<float>> q(kBlock, std::vector<float>(static_cast<std::size_t>(kHeads) * kHeadDim));
  std::vector<std::vector<float>> kv_block(kBlock, std::vector<float>(kHeadDim));
  std::vector<float> x(kHidden), h(kHidden), x_deq(kHidden), qa(kQRank), qn(kQRank), q_deq(kQRank);
  for (int i = 0; i < kBlock; ++i) {
    const float* hc = &hidden[static_cast<std::size_t>(i) * kHc * kHidden];
    mixes[static_cast<std::size_t>(i)] = hc_mixes(hc, w.fn.data(), w.scale.data(), w.base.data());
    for (int c = 0; c < kHc; ++c)
      ref.pre[static_cast<std::size_t>(i) * kHc + c] = static_cast<float>(mixes[static_cast<std::size_t>(i)].pre[c]);
    hc_pre(hc, &pre_mix[static_cast<std::size_t>(i) * kHc], x.data());
    rmsnorm_row(x.data(), attn_norm.data(), kHidden, h.data());
    act_quant_row(h.data(), kHidden, nullptr, nullptr, x_deq.data(), false);
    fp8_gemm_row(x_deq.data(), w.wq_a, qa.data());
    rmsnorm_row(qa.data(), q_norm.data(), kQRank, qn.data());
    act_quant_row(qn.data(), kQRank, nullptr, nullptr, q_deq.data(), false);
    for (int r = 0; r < kWorld; ++r)
      fp8_gemm_row(q_deq.data(), w.wq_b[static_cast<std::size_t>(r)],
                   &q[static_cast<std::size_t>(i)][static_cast<std::size_t>(r) * kLocalHeads * kHeadDim]);
    for (int head = 0; head < kHeads; ++head)
      rope_head(&q[static_cast<std::size_t>(i)][static_cast<std::size_t>(head) * kHeadDim], anchor + 1 + i, false);
    window_kv_row(x_deq.data(), w.wkv, kv_norm.data(), anchor + 1 + i, kv_block[static_cast<std::size_t>(i)].data());
  }
  // sparse_attn over [ring; block rows], the sink, inverse RoPE, act_quant, wo_a, wo_b, R4.
  std::vector<float> attended(static_cast<std::size_t>(kHeads) * kHeadDim);
  std::vector<float> o_deq(attended.size()), o_lora(static_cast<std::size_t>(kGroups) * kORank), o_lora_deq(o_lora.size());
  std::vector<float> partials(static_cast<std::size_t>(kWorld) * kHidden), summed(kHidden);
  std::vector<double> scores(list.size()), probability(list.size());
  for (int i = 0; i < kBlock; ++i) {
    const auto& qi = q[static_cast<std::size_t>(i)];
    for (int head = 0; head < kHeads; ++head) {
      const float* qh = &qi[static_cast<std::size_t>(head) * kHeadDim];
      const auto row_of = [&](int entry) {
        return entry < kWindow ? &ring[static_cast<std::size_t>(entry) * kHeadDim]
                               : kv_block[static_cast<std::size_t>(entry - kWindow)].data();
      };
      for (std::size_t e = 0; e < list.size(); ++e) {
        if (list[e] < 0) {
          scores[e] = -INFINITY;
          continue;
        }
        const float* key = row_of(list[e]);
        double dot = 0.0;
        for (int d = 0; d < kHeadDim; ++d) dot += static_cast<double>(qh[d]) * key[d];
        scores[e] = dot * kSoftmaxScale;
      }
      // The official sparse_attn's online softmax over 64-entry blocks of the list: P
      // is cast to BF16 against the running max of its block and the accumulator is
      // rescaled by later blocks (the rounding differs from one against the final max).
      std::vector<double> acc(kHeadDim, 0.0);
      double m = -1.0e30, l = 0.0;
      for (std::size_t block = 0; block < list.size(); block += 64) {
        const std::size_t end = std::min(list.size(), block + 64);
        double block_max = -INFINITY;
        for (std::size_t e = block; e < end; ++e) block_max = std::max(block_max, scores[e]);
        const double m_new = std::max(m, block_max), rescale = std::exp(m - m_new);
        l *= rescale;
        for (auto& v : acc) v *= rescale;
        for (std::size_t e = block; e < end; ++e) {
          if (list[e] < 0) continue;
          probability[e] = std::exp(scores[e] - m_new);
          l += probability[e];
          const float p = bf16_round(probability[e]);
          const float* value = row_of(list[e]);
          for (int d = 0; d < kHeadDim; ++d) acc[static_cast<std::size_t>(d)] += static_cast<double>(p) * value[d];
        }
        m = m_new;
      }
      l += std::exp(static_cast<double>(w.sink[static_cast<std::size_t>(head)]) - m);
      float* out = &attended[static_cast<std::size_t>(head) * kHeadDim];
      for (int d = 0; d < kHeadDim; ++d) out[d] = bf16_round(acc[static_cast<std::size_t>(d)] / l);
      rope_head(out, anchor + 1 + i, true);
    }
    act_quant_row(attended.data(), static_cast<int>(attended.size()), nullptr, nullptr, o_deq.data(), true);
    for (int g = 0; g < kGroups; ++g) {
      const auto& wo_a = w.wo_a[static_cast<std::size_t>(g / kLocalGroups)];
      const int local = (g % kLocalGroups) * kORank;
      for (int r = 0; r < kORank; ++r) {
        double acc = 0.0;
        for (int d = 0; d < 8 * kHeadDim; ++d)
          acc += static_cast<double>(o_deq[static_cast<std::size_t>(g) * 8 * kHeadDim + d]) * folded_bf16(wo_a, local + r, d);
        o_lora[static_cast<std::size_t>(g) * kORank + r] = bf16_round(acc);
      }
    }
    act_quant_row(o_lora.data(), static_cast<int>(o_lora.size()), nullptr, nullptr, o_lora_deq.data(), false);
    for (int r = 0; r < kWorld; ++r)
      fp8_gemm_row(&o_lora_deq[static_cast<std::size_t>(r) * kORows], w.wo_b[static_cast<std::size_t>(r)],
                   &partials[static_cast<std::size_t>(r) * kHidden]);
    for (int n = 0; n < kHidden; ++n) {
      float parts[kWorld];
      for (int r = 0; r < kWorld; ++r) parts[r] = partials[static_cast<std::size_t>(r) * kHidden + n];
      summed[static_cast<std::size_t>(n)] = r4_fold_bf16(parts);
    }
    const auto& mix = mixes[static_cast<std::size_t>(i)];
    hc_post(summed.data(), &hidden[static_cast<std::size_t>(i) * kHc * kHidden], mix.post.data(), mix.comb.data(),
            &ref.attention[static_cast<std::size_t>(i) * kHc * kHidden]);
  }
  return ref;
}

// ---- scenarios -----------------------------------------------------------------------
struct Scenario {
  const char* name;
  long long anchor;
  std::vector<int> empty_slots;  // map 0, poison rows
  std::vector<int> stale_slots;  // map = the previous occupant's position + 1, poison rows
};

// The ring and slot map of a scenario: slot j holds position q_j = P - ((P - j) mod 128) when
// q_j >= 0; emphasised keys at the newest and oldest valid slots; poison everywhere invalid.
void make_state(const Scenario& sc, Rng& rng, std::vector<float>& ring, std::vector<long long>& map) {
  ring.assign(static_cast<std::size_t>(kWindow) * kHeadDim, 0.0F);
  map.assign(kWindow, 0);
  const long long P = sc.anchor;
  const int newest = static_cast<int>(P % kWindow);
  const int oldest = P >= kWindow - 1 ? static_cast<int>((P + 1) % kWindow) : 0;
  for (int j = 0; j < kWindow; ++j) {
    const long long q = P - (((P - j) % kWindow) + kWindow) % kWindow;
    const bool empty = std::find(sc.empty_slots.begin(), sc.empty_slots.end(), j) != sc.empty_slots.end();
    const bool stale = std::find(sc.stale_slots.begin(), sc.stale_slots.end(), j) != sc.stale_slots.end();
    const bool valid = q >= 0 && !empty && !stale;
    float* row = &ring[static_cast<std::size_t>(j) * kHeadDim];
    if (valid) {
      const double emphasis = (j == newest || j == oldest) ? 3.0 : 1.0;
      for (int d = 0; d < kHeadDim; ++d) row[d] = bf16_round(rng.normal() * 1.5 * emphasis);
      act_quant_row(row, kHeadDim, nullptr, nullptr, row, true);  // FP8 round trip, as the window holds them
      map[static_cast<std::size_t>(j)] = q + 1;
    } else {
      for (int d = 0; d < kHeadDim; ++d) row[d] = bf16_round(rng.normal() * 40.0 + 20.0);  // poison
      map[static_cast<std::size_t>(j)] = stale ? (q - kWindow >= 0 ? q - kWindow + 1 : 0) : 0;
    }
  }
}

void run_scenario(Gates& g, Ranks& ranks, Ranks& cubin, Ranks& mhc_rows, const Weights& w, Device& ring_device,
                  Device& map_device, const Scenario& sc, Rng& rng) {
  const std::string tag = std::string("attention ") + sc.name + " P=" + std::to_string(sc.anchor);
  std::vector<float> ring;
  std::vector<long long> map;
  make_state(sc, rng, ring, map);
  std::vector<std::uint16_t> ring_bf16(ring.size());
  for (std::size_t i = 0; i < ring.size(); ++i) ring_bf16[i] = float_to_bf16(ring[i]);
  ring_device.put(ring_bf16);
  map_device.put(map);
  const auto hidden_bf16 = random_bf16(static_cast<std::size_t>(kBlock) * kHc * kHidden, 1.0, rng);
  std::vector<float> pre_mix(static_cast<std::size_t>(kBlock) * kHc);
  for (auto& v : pre_mix) v = static_cast<float>(rng.uniform(0.1, 0.9));
  Device hidden = upload(hidden_bf16), pre = upload(pre_mix);
  check(cudaDeviceSynchronize(), "uploads");
  const auto status = ranks.launch(hidden, pre, static_cast<std::uint64_t>(sc.anchor), 6);
  bool launched = true;
  for (int r = 0; r < kWorld; ++r) launched = launched && status[static_cast<std::size_t>(r)] == 0;
  g.record(tag + " launch status", launched,
           "ranks " + std::to_string(status[0]) + " " + std::to_string(status[1]) + " " + std::to_string(status[2]) +
               " " + std::to_string(status[3]));
  if (!launched) return;
  std::array<std::vector<std::uint16_t>, kWorld> outs;
  std::array<std::vector<float>, kWorld> pres;
  for (int r = 0; r < kWorld; ++r) {
    outs[static_cast<std::size_t>(r)] =
        ranks.out_hidden[static_cast<std::size_t>(r)].get<std::uint16_t>(static_cast<std::size_t>(kBlock) * kHc * kHidden);
    pres[static_cast<std::size_t>(r)] = ranks.out_pre[static_cast<std::size_t>(r)].get<float>(static_cast<std::size_t>(kBlock) * kHc);
  }
  bool identical = true;
  for (int r = 1; r < kWorld; ++r)
    identical = identical && outs[0] == outs[static_cast<std::size_t>(r)] && pres[0] == pres[static_cast<std::size_t>(r)];
  g.record(tag + " ranks bit-identical", identical);
  // M11: the admitted-cubin path over the same inputs and state (the node only reads
  // the ring and the map) gives the same bytes on every rank.
  const auto cubin_status = cubin.launch(hidden, pre, static_cast<std::uint64_t>(sc.anchor), 6);
  bool same_as_cubin = true;
  for (int r = 0; r < kWorld; ++r) {
    const auto i = static_cast<std::size_t>(r);
    same_as_cubin = same_as_cubin && cubin_status[i] == 0 &&
                    cubin.out_hidden[i].get<std::uint16_t>(static_cast<std::size_t>(kBlock) * kHc * kHidden) == outs[i] &&
                    cubin.out_pre[i].get<float>(static_cast<std::size_t>(kBlock) * kHc) == pres[i];
  }
  g.record(tag + " few-row GEMMs == admitted cubin path (bytes)", same_as_cubin);
  const auto reference = host_model(w, as_float(hidden_bf16), pre_mix, ring, map, sc.anchor);
  const auto stats = compare(as_float(outs[0]), reference.attention);
  // BF16 outputs of an FP8 chain: the host model and the kernels differ by accumulation
  // order and E4M3 / BF16 rounding-boundary flips; a list, position or shard error moves
  // the output by its own magnitude.
  const bool ok = stats.relative_rms() <= 5e-3 && stats.max_abs <= 0.1 * stats.rms_reference + 1e-3;
  g.record(tag + " attention vs host model", ok, stats_text(stats));
  const auto pre_stats = compare(pres[0], reference.pre);
  g.record(tag + " attention_pre vs host model", pre_stats.max_abs <= 1e-4, stats_text(pre_stats));
  // M11 opt-in MIRAGE_V41_DSPARK_MHC_ROWS=1 (the decode's one-row mHC order per row): the
  // same gates; the bytes it changes against the default are reported, not gated.
  const auto mhc_status = mhc_rows.launch(hidden, pre, static_cast<std::uint64_t>(sc.anchor), 6);
  bool mhc_launched = true;
  for (int r = 0; r < kWorld; ++r) mhc_launched = mhc_launched && mhc_status[static_cast<std::size_t>(r)] == 0;
  g.record(tag + " [mhc rows] launch status", mhc_launched);
  if (!mhc_launched) return;
  std::array<std::vector<std::uint16_t>, kWorld> mhc_outs;
  std::array<std::vector<float>, kWorld> mhc_pres;
  for (int r = 0; r < kWorld; ++r) {
    const auto i = static_cast<std::size_t>(r);
    mhc_outs[i] = mhc_rows.out_hidden[i].get<std::uint16_t>(static_cast<std::size_t>(kBlock) * kHc * kHidden);
    mhc_pres[i] = mhc_rows.out_pre[i].get<float>(static_cast<std::size_t>(kBlock) * kHc);
  }
  bool mhc_identical = true;
  for (int r = 1; r < kWorld; ++r)
    mhc_identical = mhc_identical && mhc_outs[0] == mhc_outs[static_cast<std::size_t>(r)] &&
                    mhc_pres[0] == mhc_pres[static_cast<std::size_t>(r)];
  g.record(tag + " [mhc rows] ranks bit-identical", mhc_identical);
  const auto mhc_stats = compare(as_float(mhc_outs[0]), reference.attention);
  g.record(tag + " [mhc rows] attention vs host model",
           mhc_stats.relative_rms() <= 5e-3 && mhc_stats.max_abs <= 0.1 * mhc_stats.rms_reference + 1e-3,
           stats_text(mhc_stats));
  const auto mhc_pre_stats = compare(mhc_pres[0], reference.pre);
  g.record(tag + " [mhc rows] attention_pre vs host model", mhc_pre_stats.max_abs <= 1e-4, stats_text(mhc_pre_stats));
  std::size_t changed = 0;
  for (std::size_t e = 0; e < outs[0].size(); ++e) changed += outs[0][e] != mhc_outs[0][e];
  std::printf("INFO %s [mhc rows] %zu of %zu BF16 outputs differ from the default (n = 5 cuBLAS) path\n", tag.c_str(),
              changed, outs[0].size());
}

void run_rejections(Gates& g, Ranks& ranks) {
  const auto& plugin = v41::resident_plugin();
  const char* reason = nullptr;
  g.record("validate admits the contract", plugin.validate(&ranks.nodes[0]->desc, &reason), reason ? reason : "");
  Node target = *ranks.nodes[0];
  target.op = "layer.0.attention";
  target.finish(kWorkspace);
  g.record("validate rejects a target layer id", !plugin.validate(&target.desc, &reason), reason ? reason : "");
  Node fewer = *ranks.nodes[0];
  fewer.operands.pop_back();
  fewer.finish(kWorkspace);
  g.record("validate rejects 16 operands", !plugin.validate(&fewer.desc, &reason), reason ? reason : "");
  Node state = *ranks.nodes[0];
  state.states[1] = tensor("state.dspark.slot_position", I64, 8, {kWindow + 1});
  state.finish(kWorkspace);
  g.record("validate rejects another slot map shape", !plugin.validate(&state.desc, &reason), reason ? reason : "");
  Node rows = *ranks.nodes[0];
  rows.inputs[0] = tensor("activation.embedding", B16, 2, {1, kHc, kHidden});
  rows.finish(kWorkspace);
  g.record("validate rejects one block row", !plugin.validate(&rows.desc, &reason), reason ? reason : "");
}

void time_step(const Weights& w, void* ring, void* slot_map, Rng& rng, const char* label) {
  // One rank, a no-op collective (the R4 all-reduce is ~55 us on NCCL): GPU time of the kernels.
  CUcontext context{};
  check(cuCtxGetCurrent(&context), "context");
  std::vector<std::string> ids;
  auto node = make_node(w, 0, ring, slot_map, ids);
  v41::ActivationInput a{};
  int owner_token = 0;
  a.expected_context = context;
  a.context_owner = std::shared_ptr<const void>(&owner_token, [](const void*) {});
  a.tensor_parallel_world = kWorld;
  a.tensor_parallel_rank = 0;
  a.tensor_parallel_opaque = &owner_token;
  a.all_reduce_bf16 = &no_op_collective;
  a.all_reduce_fp32 = &no_op_collective;
  a.all_gather_fp32 = &no_op_collective;
  a.attention_profile = v41::V41AttentionProfile::flash_1017_v1;
  const ResidentNodeDescriptorV1* descs[] = {&node->desc};
  const char* reason = nullptr;
  void* instance = v41::resident_plugin().create(&a, descs, 1, &reason);
  if (instance == nullptr) throw std::runtime_error(std::string("timing create: ") + (reason ? reason : "?"));
  Device workspace(kWorkspace), out_hidden(static_cast<std::size_t>(kBlock) * kHc * kHidden * 2),
      out_pre(static_cast<std::size_t>(kBlock) * kHc * 4);
  Device hidden = upload(random_bf16(static_cast<std::size_t>(kBlock) * kHc * kHidden, 1.0, rng));
  std::vector<float> pre_mix(static_cast<std::size_t>(kBlock) * kHc, 0.25F);
  Device pre = upload(pre_mix);
  cudaStream_t stream{};
  check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream");
  cudaEvent_t begin{}, end{};
  check(cudaEventCreate(&begin), "event");
  check(cudaEventCreate(&end), "event");
  constexpr int iterations = 20;
  auto launch = [&](std::uint64_t anchor) {
    mirage::ResidentLaunchV1 request{};
    request.descriptor = &node->desc;
    const void* inputs[] = {hidden.p, pre.p};
    void* outputs[] = {out_hidden.p, out_pre.p};
    request.inputs = inputs;
    request.outputs = outputs;
    request.mutable_state = node->state_ptrs.data();
    request.resident_operands = node->operand_ptrs.data();
    request.workspace = workspace.p;
    request.tokens = 1;
    request.position = anchor;
    request.stream = stream;
    if (v41::resident_plugin().launch(instance, &request) != 0) throw std::runtime_error("timed launch failed");
  };
  for (const std::uint64_t anchor : {std::uint64_t{3}, std::uint64_t{1000}}) {
    for (int i = 0; i < 3; ++i) launch(anchor);
    check(cudaStreamSynchronize(stream), "warm");
    check(cudaEventRecord(begin, stream), "record");
    for (int i = 0; i < iterations; ++i) launch(anchor);
    check(cudaEventRecord(end, stream), "record");
    check(cudaEventSynchronize(end), "sync");
    float ms = 0.0F;
    check(cudaEventElapsedTime(&ms, begin, end), "elapsed");
    std::printf("TIME attention [%s] P=%llu (list %d): %.1f us per step on one rank, collective excluded (%d iterations)\n",
                label, static_cast<unsigned long long>(anchor),
                mirage_v41_dspark_window_list_length(static_cast<long long>(anchor), kBlock),
                ms * 1000.0F / iterations, iterations);
    // L2-cold: a 64 MiB write between timed launches (in a draft step the stage's
    // weights follow 40+ MB of other weights; GB10 L2 holds far less).
    Device flush(64U << 20);
    float cold_ms = 0.0F;
    for (int i = 0; i < iterations; ++i) {
      check(cudaMemsetAsync(flush.p, i & 0xff, flush.bytes, stream), "flush");
      check(cudaEventRecord(begin, stream), "record");
      launch(anchor);
      check(cudaEventRecord(end, stream), "record");
      check(cudaEventSynchronize(end), "sync");
      check(cudaEventElapsedTime(&ms, begin, end), "elapsed");
      cold_ms += ms;
    }
    std::printf("TIME attention [%s] P=%llu L2-cold: %.1f us per step\n", label,
                static_cast<unsigned long long>(anchor), cold_ms * 1000.0F / iterations);
  }
  cudaEventDestroy(begin);
  cudaEventDestroy(end);
  cudaStreamDestroy(stream);
  v41::resident_plugin().destroy(instance);
}

}  // namespace

int main(int argc, char** argv) {
  bool timing = false;
  for (int i = 1; i < argc; ++i)
    if (std::strcmp(argv[i], "--time") == 0) timing = true;
  try {
    check(cudaSetDevice(0), "cudaSetDevice");
    check(cudaFree(nullptr), "runtime init");
    Rng rng(0xd5ea7a11ULL);
    Weights w(rng);
    Device ring(static_cast<std::size_t>(kWindow) * kHeadDim * 2), slot_map(kWindow * 8);
    Gates g;
    {
      Ranks ranks(w, ring.p, slot_map.p);
      // The plugin reads the switch at instance creation.
      check(setenv("MIRAGE_V41_DSPARK_GEMV_ROWS", "0", 1) == 0 ? cudaSuccess : cudaErrorUnknown, "setenv");
      Ranks cubin(w, ring.p, slot_map.p);
      check(unsetenv("MIRAGE_V41_DSPARK_GEMV_ROWS") == 0 ? cudaSuccess : cudaErrorUnknown, "unsetenv");
      check(setenv("MIRAGE_V41_DSPARK_MHC_ROWS", "1", 1) == 0 ? cudaSuccess : cudaErrorUnknown, "setenv");
      Ranks mhc_rows(w, ring.p, slot_map.p);
      check(unsetenv("MIRAGE_V41_DSPARK_MHC_ROWS") == 0 ? cudaSuccess : cudaErrorUnknown, "unsetenv");
      const std::vector<Scenario> scenarios{
          {"first-row", 0, {}, {}},
          {"filling", 3, {}, {}},
          {"full", 127, {}, {}},
          {"wrapped-with-holes", 300, {10, 44 + 7}, {50, 99}},
          {"wrapped-full", 1000, {}, {}},
      };
      for (const auto& sc : scenarios) run_scenario(g, ranks, cubin, mhc_rows, w, ring, slot_map, sc, rng);
      run_rejections(g, ranks);
    }
    if (timing) {
      time_step(w, ring.p, slot_map.p, rng, "few-row GEMMs");
      check(setenv("MIRAGE_V41_DSPARK_GEMV_ROWS", "0", 1) == 0 ? cudaSuccess : cudaErrorUnknown, "setenv");
      time_step(w, ring.p, slot_map.p, rng, "admitted cubins (MIRAGE_V41_DSPARK_GEMV_ROWS=0)");
      check(unsetenv("MIRAGE_V41_DSPARK_GEMV_ROWS") == 0 ? cudaSuccess : cudaErrorUnknown, "unsetenv");
      check(setenv("MIRAGE_V41_DSPARK_MHC_ROWS", "1", 1) == 0 ? cudaSuccess : cudaErrorUnknown, "setenv");
      time_step(w, ring.p, slot_map.p, rng, "few-row GEMMs + mhc rows (MIRAGE_V41_DSPARK_MHC_ROWS=1)");
      check(unsetenv("MIRAGE_V41_DSPARK_MHC_ROWS") == 0 ? cudaSuccess : cudaErrorUnknown, "unsetenv");
    }
    return g.summary("dspark attention");
  } catch (const std::exception& error) {
    std::fprintf(stderr, "error: %s\n", error.what());
    return 2;
  }
}
