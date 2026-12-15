// GLM-5.3-Flash (RED-SNOW-5.3-FLASH-FP8, glm5_next) native tensor-parallel decode engine, one process per rank
// (docs/plans/glm-red-snow-native.md). A step of R consecutive tokens (R = 1: decode; R > 1: a prefill span or a
// speculative verify) is one captured CUDA graph (kernels of runtime/backends/glm53_flash and the NCCL
// collectives); the row tokens and the position live in device memory, so every step replays the same graph.
//
//   glm_engine --shard DIR --rank R --world W --master HOST:PORT --tokens FILE --new N --out FILE
//              [--max-tokens T] [--rows R] [--verify K (--draft DIR | --oracle FILE [--corrupt C])]
//              [--collapse-moe-scales]
//              [--experts fp8|nvfp4] [--no-graph]
//
// --rows R (<= 16): the forced positions run as spans of R rows, the rest (the remainder and the generated tokens)
// one row per step; each position's outputs equal the one-row step's (up to the all-reduce's summation order).
// --verify K: generation as greedy verify steps of K rows (the last accepted token + K - 1 drafts), the drafts from
// the test drafter (--oracle: the expected token sequence, e.g. a one-row run's prompt + output; --corrupt C: every
// position divisible by C drafted wrong). KDA states commit only accepted rows (span.cu pending replay).
// --draft DIR: the DFlash2 drafter (shard_draft.py output draftR.{bin,json}): every step captures the target's
// features after the draft's target layers and writes their context K / V; a verify step then drafts the next
// block from the bonus token (dflash.cu). The verify argmax alone decides the output.
// --tokens: a JSON list of token ids (the prompt, optionally followed by a forced continuation: every position
// predicts the next token and records its log-probability, the teacher-forced validation of the plan).
// --experts nvfp4 (experiment, a precision change): the routed + shared experts are requantized to NVFP4 while the
// shard loads (fp4moe.cu) and the MoE runs W4A16; the default runs the checkpoint's FP8 W8A8.
// Rank 0 writes --out: argmax, its log-probability and the forced token's log-probability per position, the
// generated tokens, the step times.
// Sampling (roadmap #2 phase 1a, docs/plans/glm-sampling-design.md): temperature / top_p / top_k / seed with the M7
// exact sampler (runtime/backends/deepseek_v4_ffn sampler.cu), draws keyed by (seed, absolute position), a draft
// accepted iff it equals its row's draw, so speculative output is bit-identical to non-speculative sampling. Serving:
// per request (the cursor protocol's sampling field; MIRAGE_GLM53_SAMPLING=0 turns it off, MIRAGE_GLM53_SAMPLE_CHECK=1
// adds a lockstep digest check); greedy requests run the unchanged greedy graphs and commands. Batch (gates):
//   [--temperature T [--top-p P] [--top-k K] [--seed S] | --sample-runs FILE] [--sample-sweep N [--sweep-skip K]
//    [--dump-row FILE]] [--sample-bench N]   (see main)
// Media (roadmap #4 phase 1, vision-design §6): a token -(1 + s) feeds row s of the media rows (an image's vision-tower
// output) instead of an embedding; the rest of the model is unchanged (the text stack is NoPE, image tokens are ordinary
// consecutive positions). Batch: --media FILE (teacher forcing with precomputed tower rows, --tokens carries the
// negative row references). Serving: MIRAGE_GLM53_MEDIA_EMBED_INPUT=1 (test-only) advertises the cursor protocol's
// media capability (format embed_bf16); identity tokens 2^31 + base + row in the prompt are translated per prefill
// command into staging rows that op 13 (kOpMediaRows) broadcasts from rank 0 (media_core.h).
#include <cuda_profiler_api.h>
#include <cuda_runtime.h>
#include <nccl.h>

#include <arpa/inet.h>
#include <fcntl.h>
#include <netdb.h>
#include <sys/stat.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sched.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <thread>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fstream>
#include <initializer_list>
#include <deque>
#include <iostream>
#include <map>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "mirage/backends/glm53_flash/bf16_gemv.h"
#include "mirage/backends/glm53_flash/ctx_limits.h"
#include "mirage/backends/glm53_flash/dflash.h"
#include "mirage/backends/glm53_flash/entry_ring.h"
#include "mirage/backends/glm53_flash/fp4moe.h"
#include "mirage/backends/glm53_flash/fp8t.h"
#include "mirage/backends/glm53_flash/gemv4.h"
#include "mirage/backends/glm53_flash/glue.h"
#include "mirage/backends/glm53_flash/idle_core.h"
#include "mirage/backends/glm53_flash/indexer.h"
#include "mirage/backends/glm53_flash/joint.h"
#include "mirage/backends/glm53_flash/joint_core.h"
#include "mirage/backends/glm53_flash/kda.h"
#include "mirage/backends/glm53_flash/media_core.h"
#include "mirage/backends/glm53_flash/vision.h"
#include "mirage/backends/glm53_flash/mhc.h"
#include "mirage/backends/glm53_flash/gemm_exact.h"
#include "mirage/backends/glm53_flash/cublas_prefill.h"
#include "mirage/backends/glm53_flash/moe_gemm.h"
#include "mirage/backends/glm53_flash/prefill_owner.h"
#include "mirage/backends/glm53_flash/sample.h"
#include "mirage/backends/glm53_flash/sample_core.h"
#include "mirage/backends/glm53_flash/slot_core.h"
#include "mirage/backends/glm53_flash/sparse_mla.h"
#include "mirage/backends/glm53_flash/step.h"
#include "mirage/backends/glm53_flash/suffix_core.h"
#include "mirage/backends/deepseek_v4_ffn/sampler.hpp"  // the M7 exact sampler (sampler/src/sampler.cu)
#include "nlohmann/json.hpp"
#ifdef MIRAGE_HAVE_SERVING
#include "cursor_backend_service.hpp"  // runtime/modules/model_runtime: the frontend's cursor protocol (schema 3)
#include "session_backend_service.hpp"
#endif
#ifdef MIRAGE_HAVE_RDMA_GATHER
#include "rdma_gather.hpp"  // runtime/modules/tp2_serving: the one-hop RoCE gather (docs/reports/2026-10-26-c1-rdma-gather.md)
#ifdef MIRAGE_HAVE_RDMA_FABRIC
#include "rdma_fabric.hpp"  // runtime/modules/tp2_serving: unified L1 dual-rail split-relay collective fabric
#endif
#include "rdma_idle_gate.hpp"  // the same module: the proxies' idle gate (coolidle, docs/plans/glm-coolidle.md)
#include "mirage/backends/glm53_flash/pdl.cuh"
#endif

using json = nlohmann::json;

namespace {

// The joint step's bank fork (Engine::bank_fork): a plain launch on the second stream right after its wait on the main
// stream, so bank 1's first PDL kernel follows a kernel of its own stream (a programmatic edge, as on any stream) and
// the cross-stream dependency is an ordinary edge -- the shape the L2 prefetch branch's plain launch already has.
__global__ void joint_fork_mark() {}

void ck(cudaError_t e, const char* what) {
  if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}
void nk(ncclResult_t e, const char* what) {
  if (e != ncclSuccess) throw std::runtime_error(std::string(what) + ": " + ncclGetErrorString(e));
}
#define CK(x) ck((x), #x)
#define NK(x) nk((x), #x)
#define CKS(x) ck(static_cast<cudaError_t>(x), #x)  // the sampler's entry points return cudaError_t as int

namespace m7 = mirage::backends::deepseek_v4_ffn;  // SamplerParams

// ------------------------------------------------------------------------------------------- shard loading
struct Tensor {
  void* p = nullptr;
  size_t bytes = 0;
  json meta;
  template <class T> T* as() const { return static_cast<T*>(p); }
  float scale(const char* key = "weight_scale") const { return meta.at(key).get<float>(); }
};

struct Shard {
  json manifest;
  std::string path;
  void* base = nullptr;
  size_t bytes = 0;
  std::map<std::string, Tensor> t;
  const Tensor& operator[](const std::string& name) const {
    auto it = t.find(name);
    if (it == t.end()) throw std::runtime_error("shard has no tensor " + name);
    return it->second;
  }
};

// O_DIRECT reads of 4096-aligned file ranges into device memory through two pinned 256 MB buffers.
struct Reader {
  static constexpr size_t kChunk = 256ull << 20;
  int fd = -1;
  std::string path;
  void* stage[2] = {nullptr, nullptr};
  cudaStream_t st = nullptr;
  cudaEvent_t done[2];
  bool used[2] = {false, false};
  int turn = 0;
  explicit Reader(const std::string& p) : path(p) {
    fd = open(path.c_str(), O_RDONLY | O_DIRECT);
    if (fd < 0) throw std::runtime_error("cannot open " + path);
    CK(cudaMallocHost(&stage[0], kChunk));
    CK(cudaMallocHost(&stage[1], kChunk));
    CK(cudaStreamCreate(&st));
    CK(cudaEventCreate(&done[0]));
    CK(cudaEventCreate(&done[1]));
  }
  ~Reader() {
    cudaStreamSynchronize(st);
    close(fd);
    cudaFreeHost(stage[0]);
    cudaFreeHost(stage[1]);
    cudaEventDestroy(done[0]);
    cudaEventDestroy(done[1]);
    cudaStreamDestroy(st);
  }
  void read(size_t off, size_t n, char* dst) {  // off 4096-aligned; reads n rounded up to 4096 (zeros past EOF)
    const size_t end = off + (n + 4095) / 4096 * 4096;
    for (size_t o = off; o < end;) {
      const int b = turn++ % 2;
      if (used[b]) CK(cudaEventSynchronize(done[b]));
      const size_t want = std::min(kChunk, end - o);
      size_t got = 0;
      while (got < want) {
        const ssize_t r = pread(fd, static_cast<char*>(stage[b]) + got, want - got, static_cast<off_t>(o + got));
        if (r < 0) throw std::runtime_error("read " + path);
        if (r == 0) { std::memset(static_cast<char*>(stage[b]) + got, 0, want - got); break; }
        got += static_cast<size_t>(r);
      }
      CK(cudaMemcpyAsync(dst + (o - off), stage[b], want, cudaMemcpyHostToDevice, st));
      CK(cudaEventRecord(done[b], st));
      used[b] = true;
      o += want;
    }
  }
  void sync() { CK(cudaStreamSynchronize(st)); }
};

// Loads the shard's tensors into one device buffer, except those for which skip(name) holds: they keep p == nullptr
// and their file offset (meta "offset") for a later Reader.
template <class Skip>
Shard load_shard(const std::string& dir, int rank, Skip skip, const char* stem = "rank") {
  Shard s;
  std::ifstream mf(dir + "/" + stem + std::to_string(rank) + ".json");
  if (!mf) throw std::runtime_error("cannot open the shard manifest in " + dir);
  s.manifest = json::parse(mf);
  s.path = dir + "/" + stem + std::to_string(rank) + ".bin";
  // runs of consecutive loaded tensors (file order) -> one compact device buffer
  std::vector<std::pair<size_t, std::string>> order;
  for (auto& [name, e] : s.manifest.at("tensors").items()) order.emplace_back(e.at("offset").get<size_t>(), name);
  std::sort(order.begin(), order.end());
  struct Run { size_t file_off, len, dev_off; };
  std::vector<Run> runs;
  std::map<std::string, size_t> dev_off;
  size_t total = 0;
  for (auto& [off, name] : order) {
    if (skip(name)) continue;
    const size_t len = (s.manifest.at("tensors").at(name).at("nbytes").get<size_t>() + 4095) / 4096 * 4096;
    if (!runs.empty() && runs.back().file_off + runs.back().len == off) runs.back().len += len;
    else runs.push_back({off, len, total});
    dev_off[name] = runs.back().dev_off + (off - runs.back().file_off);
    total = runs.back().dev_off + runs.back().len;
  }
  s.bytes = total;
  CK(cudaMalloc(&s.base, std::max<size_t>(total, 4096)));
  const auto t0 = std::chrono::steady_clock::now();
  {
    Reader rd(s.path);
    for (const Run& r : runs) rd.read(r.file_off, r.len, static_cast<char*>(s.base) + r.dev_off);
    rd.sync();
  }
  const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  std::fprintf(stderr, "[r%d] shard %.1f GB loaded in %.1f s (%.1f GB/s)\n", rank, total / 1e9, sec, total / 1e9 / sec);
  std::fprintf(stderr, "[r%d] moe rows: gate / up %s (MIRAGE_GLM53_MOE_SMEM), down %s (MIRAGE_GLM53_MOE_DOWN2)\n",
               rank, mirage_glm53_moe_staged() ? "staged" : "unstaged",
               mirage_glm53_moe_down2() ? "twin, next slot in flight, masked rows" : "fp4_down_rows");
  for (auto& [name, e] : s.manifest.at("tensors").items()) {
    Tensor x;
    auto it = dev_off.find(name);
    x.p = it == dev_off.end() ? nullptr : static_cast<char*>(s.base) + it->second;
    x.bytes = e.at("nbytes").get<size_t>();
    x.meta = e;
    s.t.emplace(name, x);
  }
  return s;
}

// A persistent TCP star (rank 0 the hub) for the RDMA gather's bootstrap blobs.
struct Star {
  int rank = 0, world = 1;
  std::vector<int> fd;  // rank 0: one per peer (index = rank - 1); others: [0] = the hub
  Star(int rank_, int world_, const std::string& host, int port) : rank(rank_), world(world_) {
    if (rank == 0) {
      const int srv = socket(AF_INET, SOCK_STREAM, 0);
      const int one = 1;
      setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
      sockaddr_in a{};
      a.sin_family = AF_INET;
      a.sin_port = htons(static_cast<uint16_t>(port));
      a.sin_addr.s_addr = INADDR_ANY;
      if (bind(srv, reinterpret_cast<sockaddr*>(&a), sizeof a) != 0 || listen(srv, world) != 0)
        throw std::runtime_error("star listen on port " + std::to_string(port));
      fd.assign(world - 1, -1);
      for (int i = 1; i < world; ++i) {
        const int c = accept(srv, nullptr, nullptr);
        int r = 0;
        get(c, &r, sizeof r);
        if (r < 1 || r >= world || fd[r - 1] >= 0) throw std::runtime_error("star: bad peer rank");
        fd[r - 1] = c;
      }
      close(srv);
    } else {
      addrinfo hints{}, *res = nullptr;
      hints.ai_family = AF_INET;
      hints.ai_socktype = SOCK_STREAM;
      if (getaddrinfo(host.c_str(), std::to_string(port).c_str(), &hints, &res) != 0) throw std::runtime_error("resolve " + host);
      for (int attempt = 0;; ++attempt) {
        const int c = socket(AF_INET, SOCK_STREAM, 0);
        if (connect(c, res->ai_addr, res->ai_addrlen) == 0) { fd.push_back(c); break; }
        close(c);
        if (attempt > 600) throw std::runtime_error("star connect");
        usleep(200000);
      }
      freeaddrinfo(res);
      put(fd[0], &rank, sizeof rank);
    }
  }
  ~Star() { for (int c : fd) close(c); }
  static void put(int c, const void* p, size_t n) {
    for (size_t o = 0; o < n;) { const ssize_t k = write(c, static_cast<const char*>(p) + o, n - o); if (k <= 0) throw std::runtime_error("star write"); o += k; }
  }
  static void get(int c, void* p, size_t n) {
    for (size_t o = 0; o < n;) { const ssize_t k = read(c, static_cast<char*>(p) + o, n - o); if (k <= 0) throw std::runtime_error("star read"); o += k; }
  }
  static void put_blob(int c, const std::vector<std::byte>& b) { const uint64_t n = b.size(); put(c, &n, 8); put(c, b.data(), n); }
  static std::vector<std::byte> get_blob(int c) { uint64_t n = 0; get(c, &n, 8); std::vector<std::byte> b(n); get(c, b.data(), n); return b; }
  std::vector<std::vector<std::byte>> allgather(const std::vector<std::byte>& mine) {
    std::vector<std::vector<std::byte>> t(world);
    t[rank] = mine;
    if (rank == 0) {
      for (int r = 1; r < world; ++r) t[r] = get_blob(fd[r - 1]);
      for (int r = 1; r < world; ++r) for (int q = 0; q < world; ++q) put_blob(fd[r - 1], t[q]);
    } else {
      put_blob(fd[0], mine);
      for (int q = 0; q < world; ++q) t[q] = get_blob(fd[0]);
    }
    return t;
  }
};

ncclUniqueId exchange_id(int rank, int world, const std::string& master) {
  ncclUniqueId id;
  const auto colon = master.rfind(':');
  const std::string host = master.substr(0, colon);
  const int port = std::stoi(master.substr(colon + 1));
  if (rank == 0) {
    NK(ncclGetUniqueId(&id));
    const int srv = socket(AF_INET, SOCK_STREAM, 0);
    const int one = 1;
    setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
    sockaddr_in a{};
    a.sin_family = AF_INET;
    a.sin_port = htons(static_cast<uint16_t>(port));
    a.sin_addr.s_addr = INADDR_ANY;
    if (bind(srv, reinterpret_cast<sockaddr*>(&a), sizeof a) != 0 || listen(srv, world) != 0)
      throw std::runtime_error("bootstrap listen on port " + std::to_string(port));
    for (int i = 1; i < world; ++i) {
      const int c = accept(srv, nullptr, nullptr);
      if (c < 0 || write(c, &id, sizeof id) != static_cast<ssize_t>(sizeof id)) throw std::runtime_error("bootstrap send");
      close(c);
    }
    close(srv);
  } else {
    addrinfo hints{}, *res = nullptr;
    hints.ai_family = AF_INET;
    hints.ai_socktype = SOCK_STREAM;
    if (getaddrinfo(host.c_str(), std::to_string(port).c_str(), &hints, &res) != 0) throw std::runtime_error("resolve " + host);
    for (int attempt = 0;; ++attempt) {
      const int c = socket(AF_INET, SOCK_STREAM, 0);
      if (connect(c, res->ai_addr, res->ai_addrlen) == 0) {
        size_t got = 0;
        while (got < sizeof id) {
          const ssize_t n = read(c, reinterpret_cast<char*>(&id) + got, sizeof id - got);
          if (n <= 0) throw std::runtime_error("bootstrap receive");
          got += static_cast<size_t>(n);
        }
        close(c);
        break;
      }
      close(c);
      if (attempt > 600) throw std::runtime_error("bootstrap connect to " + master);
      usleep(500000);
    }
    freeaddrinfo(res);
  }
  return id;
}

// ------------------------------------------------------------------------------------------- model
struct Cfg {
  int H = 4096, HC = 4, layers = 45, vocab = 154880, kh = 16, kd = 128, mla_h = 16, experts = 288, top_k = 8;
  int i_moe = 512, i_dense = 3072, q_lora = 1536, kv_lora = 512, idx_topk = 2048;
  float rms_eps = 1e-5f, hc_eps = 1e-6f, scale = 2.5f, limit = 10.0f, lower = -5.0f;
  int iters = 20;
};

using bf16 = std::uint16_t;  // device BF16 storage

struct Layer {
  bool kda = false, dense = false;
  const void *hc_attn_fn, *hc_ffn_fn, *in_ln, *post_ln;
  const float *hc_attn_base, *hc_attn_scale, *hc_ffn_base, *hc_ffn_scale;
  // KDA
  const void *qkv, *conv, *f_a, *f_b, *b_proj, *g_a, *g_b, *o_norm, *o_proj;
  const float *qkv_rs, *dt_bias, *a_log;
  float b_s = 0, g_a_s = 0, g_b_s = 0, o_s = 0;
  void* conv_state = nullptr;  // the bound slot's (Engine::bind), as latent / packed / pool_keys below
  float* rec_state = nullptr;
  int kda_index = -1;  // into the engine's pending / new row buffers and a slot's KDA states
  // DSA
  const void *q_a, *kv_a, *q_b, *q_a_ln, *kv_a_ln, *wq_b, *wk, *wproj, *k_norm_w, *k_norm_b, *idx_gate, *idx_ape;
  float q_a_s = 0, kv_a_s = 0, q_b_s = 0, wq_b_s = 0, wk_s = 0, wproj_s = 0;
  void *kv_b16 = nullptr, *latent = nullptr, *packed = nullptr, *pool_keys = nullptr;
  int dsa_index = -1;  // into a slot's DSA caches
  // FFN
  const void *gate_up = nullptr, *down = nullptr;   // dense (as the "shared" slot of the MoE kernel)
  const void *router = nullptr, *ex_gu = nullptr, *ex_dn = nullptr, *sh_gu = nullptr, *sh_dn = nullptr;
  const float* router_bias = nullptr;
  float *ex_scales = nullptr, *sh_scales = nullptr;   // [6 * experts + 2], [6]
  // --experts nvfp4: experts + 1 tensors (the shared expert last), fp4moe.h layout
  void *q_gu = nullptr, *s_gu = nullptr, *q_dn = nullptr, *s_dn = nullptr;
  float* gs4 = nullptr;  // [3][experts + 1]
};

float* device_floats(const std::vector<float>& v) {
  float* p;
  CK(cudaMalloc(&p, v.size() * sizeof(float)));
  CK(cudaMemcpy(p, v.data(), v.size() * sizeof(float), cudaMemcpyHostToDevice));
  return p;
}

void* zeros(size_t bytes) {
  void* p;
  CK(cudaMalloc(&p, bytes));
  CK(cudaMemset(p, 0, bytes));
  return p;
}

std::vector<float> slot_scales(const json& gate, const json& up, const json& down) {
  return {gate.at("weight_scale").get<float>(), up.at("weight_scale").get<float>(), down.at("weight_scale").get<float>(),
          gate.at("input_scale").get<float>(), up.at("input_scale").get<float>(), down.at("input_scale").get<float>()};
}

// DFlash2 drafter (dflash.cu; shard_draft.py): per-step matrices in BF16 or E4M3 with per-row scales.
struct DraftLayer {
  const void *qkv, *o, *gate_up, *down, *attn_kp, *mlp_kp;
  const float *qkv_rs, *o_rs, *gate_up_rs, *down_rs, *attn_kp_rs, *mlp_kp_rs;  // nullptr: BF16
  const void *attn_base, *mlp_base, *in_ln, *post_ln, *q_norm;
};

struct Draft {
  static constexpr int kRing = 4096;  // K / V ring slots (>= the window + a block)
  bool on = false, fp8 = false;
  Shard sh;
  int layers = 5, qh = 8, kh = 2, inter = 3072, mask = 154856, window = 2047;
  float theta = 10000.0f, eps = 1e-5f;
  std::vector<int> target_layers;  // aux capture after these target layers (slot order)
  std::vector<DraftLayer> L;
  const void *ctx_kv, *fc, *hidden_norm, *norm, *sel_proj, *sel_pred, *sel_succ;
  const float *ctx_kv_rs, *fc_rs, *sel_proj_rs;
  void* k_norms = nullptr;  // [layers][128]
  void* lm8 = nullptr;      // the candidates' E4M3 copy of the target lm_head (nullptr: the BF16 lm_head)
  float* lm8_rs = nullptr;
  struct Fp4 { void *q, *sb; float* g; };
  std::map<const void*, Fp4> w4;  // MIRAGE_GLM53_DRAFT_FP4=1: W4A16 copies of the FP8 matrices (gemv4.cu)
  void *X, *c_raw, *ctx, *kvraw, *kring, *vring;
  void *h, *res, *x, *x2, *kc, *qkv, *q, *o, *a, *gu, *sb, *m, *y, *hp;
  float *part, *gath, *attn_scratch, *lg, *cl, *cg, *U, *lse;
  int* cand;
};

constexpr int kRows = 16;       // span rows per step (max)
constexpr int kMaxSlots = 129;  // MoE union slots: 16 rows x top-8 + the shared expert

// One sequence's device state (roadmap #3 phase 0, concurrency design §3.1): everything a step reads or writes that
// belongs to one sequence -- the step header, the KDA states and pending rows, the DSA caches, the drafter's context
// ring, the per-position outputs and the sampling template. Weights, activations and scratch stay shared.
// Engine::bind points the members the step code uses at one slot's buffers: a graph captured after bind(k), and every
// eager path after it, works on slot k alone. Batch runs use slot 0 only.
struct SlotState {
  int *state = nullptr, *n_pend = nullptr, *vlimit = nullptr, *vstats = nullptr;
  std::vector<void*> conv;                       // [KDA layer] conv state
  std::vector<float*> rec;                       // [KDA layer] recurrent state
  std::vector<void*> latent, packed, pool_keys;  // [DSA layer] MLA latents, indexer entries, pool keys
  void *kda_raw = nullptr, *kda_f = nullptr, *kda_b = nullptr;  // [KDA layer][pending, new][kRows] rows
  void *kring = nullptr, *vring = nullptr;                      // the drafter's context K / V (nullptr: no drafter)
  int *out_argmax = nullptr, *teacher = nullptr;
  float *out_lp = nullptr, *out_forced = nullptr;
  void* smp_tmpl = nullptr;  // SamplerParams: the slot's request parameters (kOpSetSampling)
  // memory M1 (MIRAGE_GLM53_IDX_RING=1; entry_ring.h): one allocation holding every DSA layer's 32-row ring of indexer
  // entries, their position tags and the slot's error record {flag, layer, expected position, found tag}; packed[]
  // stays null then. nullptr: the [T][257] tables (packed[]), as before.
  void* ering = nullptr;
  int *ering_tags = nullptr, *ering_err = nullptr;
};
// M1: a launch's pool reads reach 3 rows behind its first row, so a ring must hold a launch's rows + 3 (entry_ring.h)
static_assert(kRows + 3 <= glm53_entry_ring::kEntryRingRows, "the entries ring holds a 16-row step's pool");
static_assert(glm53_joint::kBankRows + 3 <= glm53_entry_ring::kEntryRingRows, "the entries ring holds a bank's pool");

struct Engine {
  Cfg c;
  int rank = 0, world = 4, max_tokens = 8192;
  bool collapse = false, nvfp4 = false;
  int mse4 = 1;  // NVFP4 block scales: least-squared-error candidate (--experts nvfp4) or amax / 6 (nvfp4-amax)
  void* h16 = nullptr;  // NVFP4 MoE: FP16 SwiGLU outputs [kMaxSlots][16][i_moe]
  Shard sh;
  std::vector<Layer> L;
  const void *embed, *final_norm, *lm_head;
  ncclComm_t comm;
  cudaStream_t s;
  // Slots (SlotState): every per-sequence pointer below (state, kda_raw / kda_f / kda_b, n_pend, vstats, vlimit,
  // out_argmax / out_lp / out_forced, teacher, smp_tmpl, the layers' KDA states and DSA caches, the drafter's ring) is
  // the bound slot's: slots[bound] (bind).
  std::vector<SlotState> slots;
  int bound = -1;
  // activations ([kRows] rows each)
  int* state = nullptr;  // {token, position}; the span row tokens at state + 8
  int *slot_expert, *nslots, *dense_slot_expert, *dense_nslots;
  float *slot_w, *dense_slot_w;
  // KDA rows: [kda layers][2: pending, new][kRows][row] BF16 inputs (raw qkv, f, b), the conv output of a sequence
  int n_kda = 0, n_dsa = 0;
  void *kda_raw = nullptr, *kda_f = nullptr, *kda_b = nullptr, *conv_out = nullptr;
  int *n_pend = nullptr, *vstats = nullptr, *oracle = nullptr;
  int oracle_len = 0, corrupt = 0;
  // verify width (--verify-tau T, --conf-mode M): the drafter's cutoff *vlimit = the rows worth verifying (MoE
  // union and acceptance); dlog (batch runs): per verify step the accepted drafts and the drafts' confidences
  int* vlimit = nullptr;
  float* dlog = nullptr;
  // L2 prefetch (MIRAGE_GLM53_PREFETCH=1): while a sublayer's TP gather waits on the network, a second stream (a branch
  // of the captured graph) prefetches the next sublayer's first weights into L2
  cudaStream_t s2 = nullptr;
  cudaEvent_t pf_fork = nullptr, pf_join = nullptr;
  bool pf_pending = false;
  // Decode #1 (MIRAGE_GLM53_DRAFT_OVERLAP=1, default 1): overlap draft_ctx(R) post-last-aux-layer (L42) with L43/L44
  // + lm_head + cand gather, and overlap kda_stash D2D copies with draft_forward startup on a dedicated child stream.
  cudaStream_t s_ov = nullptr;
  cudaEvent_t ev_ov_fork = nullptr, ev_ov_join = nullptr;
  bool ov_pending = false;
  bool draft_overlap = true;
  float vtau = 0.0f;
  int conf_mode = 0;
  bool draft_log = false;
  Draft d;
  // Idle-aware waiting (coolidle phase A, docs/plans/glm-coolidle.md; idle_core.h): main sets these under
  // MIRAGE_GLM53_IDLE_PARK=1 with --serve-session, before any ring starts. Off (the default): no ring gets the gate, and
  // nothing touches it.
  bool idle_on = false;
  glm53_idle::Config idle{};
  std::string idle_cpus;  // the CPU reservation's outcome (design 3.7), for the start-up line
#ifdef MIRAGE_HAVE_RDMA_GATHER
  // The rank's idle gate (rdma_idle_gate.hpp: one word, written only by this process's main thread). Declared before
  // rg and brg, so it outlives both: their destructors and abort() wake it while they join.
  mirage::tp2_serving::RdmaIdleGate idle_gate;
  std::unique_ptr<mirage::tp2_serving::RdmaGather> rg;  // legacy one-hop gather (rollback via MIRAGE_GLM53_RDMA_FABRIC=0)
#ifdef MIRAGE_HAVE_RDMA_FABRIC
  std::unique_ptr<mirage::tp2_serving::RdmaFabric> rg_fab;  // unified L1 fabric (default on world == 4)
#endif
  bool rdma_fabric_want() const {
#ifdef MIRAGE_HAVE_RDMA_FABRIC
    if (world != 4) return false;
    const char* rdma_v = std::getenv("MIRAGE_GLM53_RDMA");
    if (rdma_v && rdma_v[0] == '0') return false;
    const char* v = std::getenv("MIRAGE_GLM53_RDMA_FABRIC");
    return !(v && v[0] == '0');
#else
    return false;
#endif
  }
  bool fused_stage_want() const {
#ifdef MIRAGE_HAVE_RDMA_FABRIC
    if (!rg_fab) return false;
    const char* v = std::getenv("MIRAGE_GLM53_FUSED_STAGE");
    return !(v && v[0] == '0');
#else
    return false;
#endif
  }
  bool has_rg() const {
#ifdef MIRAGE_HAVE_RDMA_FABRIC
    if (rg_fab) return true;
#endif
    return rg != nullptr;
  }
  std::string rg_failure() const {
#ifdef MIRAGE_HAVE_RDMA_FABRIC
    if (rg_fab) return rg_fab->failure();
#endif
    return rg ? rg->failure() : std::string{};
  }
  long rg_timeout_s() const {
#ifdef MIRAGE_HAVE_RDMA_FABRIC
    if (rg_fab) return static_cast<long>(rg_fab->config().progress_timeout.count());
#endif
    return rg ? static_cast<long>(rg->config().progress_timeout.count()) : 300L;
  }
  void start_rdma(const std::string& master) {
    namespace t2 = mirage::tp2_serving;
    std::chrono::seconds timeout{300};
    if (const char* v = std::getenv("MIRAGE_V41_RDMA_GATHER_TIMEOUT_S"); v && *v) {
      const long t = std::strtol(v, nullptr, 10);
      if (t >= 1 && t <= 3600) timeout = std::chrono::seconds(t);
    }
#ifdef MIRAGE_HAVE_RDMA_FABRIC
    if (rdma_fabric_want()) {
      t2::RdmaFabricConfig cfg;
      cfg.rank = static_cast<std::uint32_t>(rank);
      cfg.world = static_cast<std::uint32_t>(world);
      cfg.max_bytes = std::size_t{1} << 20;
      cfg.slots = 8;
      cfg.devices_per_link = 2;
      cfg.cpu = -1;
      cfg.bulk = false;
      cfg.single_stream_pdl = true;
      cfg.use_pdl_attr = glm53_pdl::enabled();
      cfg.progress_timeout = timeout;
      if (idle_on) {
        const std::int64_t bound = glm53_idle::decode_bound_us(idle, rank, cfg.progress_timeout.count());
        if (bound > 0) {
          cfg.idle_gate = &idle_gate;
          cfg.idle_nap = std::chrono::microseconds(bound);
          cfg.idle_linger = std::chrono::microseconds(idle.linger_us);
          cfg.idle_strict = glm53_idle::decode_strict(rank);
        }
      }
      rg_fab = t2::create_rdma_fabric(cfg);
      const auto colon = master.rfind(':');
      Star st(rank, world, master.substr(0, colon), std::stoi(master.substr(colon + 1)) + 1);
      const auto table = st.allgather(t2::encode_addresses(rg_fab->addresses()));
      std::vector<std::vector<t2::RdmaAddress>> addresses(world);
      for (int r = 0; r < world; ++r) addresses[r] = t2::decode_addresses(table[r]);
      const auto plan = t2::plan_ring(addresses, cfg.devices_per_link);
      const auto infos = st.allgather(rg_fab->open(plan, addresses));
      rg_fab->connect(infos);
      st.allgather({});
      rg_fab->start();
      std::fprintf(stderr, "[r%d] rdma gather: %s\n", rank, rg_fab->describe().c_str());
      return;
    }
#endif
    t2::RdmaGatherConfig cfg;
    cfg.rank = static_cast<std::uint32_t>(rank);
    cfg.world = static_cast<std::uint32_t>(world);
    cfg.max_bytes = std::size_t{1} << 20;
    cfg.slots = 8;
    cfg.devices_per_link = 2;
    cfg.cpu = -1;
    cfg.progress_timeout = timeout;
    if (idle_on) {
      const std::int64_t bound = glm53_idle::decode_bound_us(idle, rank, cfg.progress_timeout.count());
      if (bound > 0) {
        cfg.idle_gate = &idle_gate;
        cfg.idle_nap = std::chrono::microseconds(bound);
        cfg.idle_linger = std::chrono::microseconds(idle.linger_us);
        cfg.idle_strict = glm53_idle::decode_strict(rank);
      }
    }
    rg = t2::create_rdma_gather(cfg);
    const auto colon = master.rfind(':');
    Star st(rank, world, master.substr(0, colon), std::stoi(master.substr(colon + 1)) + 1);
    const auto table = st.allgather(t2::encode_addresses(rg->addresses()));
    std::vector<std::vector<t2::RdmaAddress>> addresses(world);
    for (int r = 0; r < world; ++r) addresses[r] = t2::decode_addresses(table[r]);
    const auto plan = t2::plan_ring(addresses, cfg.devices_per_link);
    const auto infos = st.allgather(rg->open(plan, addresses));
    rg->connect(infos);
    st.allgather({});  // every queue pair can receive before any write
    rg->start();
    std::fprintf(stderr, "[r%d] rdma gather: %s\n", rank, rg->describe().c_str());
  }
  // Bulk ring (master port + 2) for prefill phase 2c / 3.1.
  std::unique_ptr<mirage::tp2_serving::RdmaGather> brg;
#ifdef MIRAGE_HAVE_RDMA_FABRIC
  std::unique_ptr<mirage::tp2_serving::RdmaFabric> brg_fab;
#endif
  bool has_brg() const {
#ifdef MIRAGE_HAVE_RDMA_FABRIC
    if (brg_fab) return true;
#endif
    return brg != nullptr;
  }
  void start_bulk(const std::string& master, bool glm_defaults = false) {
    namespace t2 = mirage::tp2_serving;
    auto cfg = t2::rdma_bulk_config_from_env(static_cast<std::uint32_t>(rank), static_cast<std::uint32_t>(world));
    if (!cfg && glm_defaults) {
      t2::RdmaGatherConfig d;
      d.rank = static_cast<std::uint32_t>(rank);
      d.world = static_cast<std::uint32_t>(world);
      d.bulk = true;
      d.max_bytes = static_cast<std::size_t>(2048) << 10;
      d.slots = 8;
      d.devices_per_link = 2;
      d.split_relay = true;
      d.cpu = -2;
      d.progress_timeout = std::chrono::seconds(300);
      cfg = d;
    }
    if (!cfg) return;
    if (idle_on && glm_defaults) {
      cfg->idle_gate = &idle_gate;
      cfg->idle_nap = std::chrono::microseconds(glm53_idle::bulk_bound_us(idle, cfg->progress_timeout.count()));
      cfg->idle_linger = std::chrono::microseconds(idle.linger_us);
      cfg->idle_strict = true;
    }
#ifdef MIRAGE_HAVE_RDMA_FABRIC
    if (rdma_fabric_want()) {
      t2::RdmaFabricConfig fc;
      fc.rank = cfg->rank;
      fc.world = cfg->world;
      fc.bulk = true;
      fc.max_bytes = cfg->max_bytes;
      fc.slots = std::max<std::size_t>(4, cfg->slots);
      fc.devices_per_link = cfg->devices_per_link;
      fc.cpu = cfg->cpu;
      fc.single_stream_pdl = false;
      fc.use_pdl_attr = false;
      fc.progress_timeout = cfg->progress_timeout;
      fc.idle_gate = cfg->idle_gate;
      fc.idle_nap = cfg->idle_nap;
      fc.idle_linger = cfg->idle_linger;
      fc.idle_strict = cfg->idle_strict;
      brg_fab = t2::create_rdma_fabric(fc);
      const auto colon = master.rfind(':');
      Star st(rank, world, master.substr(0, colon), std::stoi(master.substr(colon + 1)) + 2);
      const auto table = st.allgather(t2::encode_addresses(brg_fab->addresses()));
      std::vector<std::vector<t2::RdmaAddress>> addresses(world);
      for (int r = 0; r < world; ++r) addresses[r] = t2::decode_addresses(table[r]);
      const auto plan = t2::plan_ring(addresses, fc.devices_per_link);
      const auto infos = st.allgather(brg_fab->open(plan, addresses));
      brg_fab->connect(infos);
      st.allgather({});
      brg_fab->start();
      std::fprintf(stderr, "[r%d] rdma bulk ring: %s\n", rank, brg_fab->describe().c_str());
      return;
    }
#endif
    brg = t2::create_rdma_gather(*cfg);
    const auto colon = master.rfind(':');
    Star st(rank, world, master.substr(0, colon), std::stoi(master.substr(colon + 1)) + 2);
    const auto table = st.allgather(t2::encode_addresses(brg->addresses()));
    std::vector<std::vector<t2::RdmaAddress>> addresses(world);
    for (int r = 0; r < world; ++r) addresses[r] = t2::decode_addresses(table[r]);
    const auto plan = t2::plan_ring(addresses, cfg->devices_per_link);
    const auto infos = st.allgather(brg->open(plan, addresses));
    brg->connect(infos);
    st.allgather({});
    brg->start();
    std::fprintf(stderr, "[r%d] rdma bulk ring: %s\n", rank, brg->describe().c_str());
  }
#endif
  // Prefill phase 0: --gather-probe BYTES,... times the TP all-gather at those per-rank payloads (GLM's FP32 partials:
  // 16 KB a row, so 256 KB = today's 16-row sub-span, 16 MiB = a 1,024-row span) on every transport this build has:
  // "ring" (the decode ring, payloads <= its 1 MiB slot), "ring-pieces" (larger payloads as consecutive <= 1 MiB ring
  // gathers placed into the [world][bytes] layout), "bulk" (start_bulk) and "nccl" (ncclAllGather). Every rank runs the
  // same calls in the same order. Per (mode, size): MIRAGE_GLM53_PROBE_ROUNDS (default 20) timed rounds after 2 warm-up
  // rounds, one event pair each; the line reports p10 / p50 / p90 / mean in us, GB/s as world x bytes / p50 (the unit of
  // DeepSeek's probe table), the bytes that differ from the expected pattern and a digest of the gathered bytes.
  void gather_probe(const std::vector<long long>& sizes) {
    if (sizes.empty()) throw std::runtime_error("--gather-probe: no sizes");
    long long maxb = 0;
    for (long long b : sizes) {
      if (b < 4 || b % 4 != 0 || b > (256LL << 20)) throw std::runtime_error("--gather-probe: sizes 4 .. 256 MiB, x4");
      maxb = std::max(maxb, b);
    }
    int rounds = 20;
    if (const char* v = std::getenv("MIRAGE_GLM53_PROBE_ROUNDS"); v && *v) rounds = std::atoi(v);
    if (rounds < 1 || rounds > 10000) throw std::runtime_error("MIRAGE_GLM53_PROBE_ROUNDS 1 .. 10000");
    const size_t W = static_cast<size_t>(world), MB = static_cast<size_t>(maxb);
    // rank r's word i = (r + 1) * 0x9E3779B1 ^ i * 0x85EBCA6B (as uint32): every origin's part is recognizable
    const auto word = [](size_t r, size_t i) {
      return static_cast<std::uint32_t>((r + 1) * 0x9E3779B1ULL) ^ static_cast<std::uint32_t>(i * 0x85EBCA6BULL);
    };
    std::vector<std::uint32_t> mine(MB / 4);
    for (size_t i = 0; i < mine.size(); ++i) mine[i] = word(static_cast<size_t>(rank), i);
    void *in = nullptr, *out = nullptr, *tmp = nullptr;
    CK(cudaMalloc(&in, MB));
    CK(cudaMalloc(&out, W * MB));
    CK(cudaMalloc(&tmp, W * (size_t{1} << 20)));
    CK(cudaMemcpy(in, mine.data(), MB, cudaMemcpyHostToDevice));
    std::vector<std::uint32_t> got;
    cudaEvent_t ea, eb;
    CK(cudaEventCreate(&ea));
    CK(cudaEventCreate(&eb));
    std::vector<std::string> modes;
#ifdef MIRAGE_HAVE_RDMA_GATHER
    if (has_rg()) { modes.push_back("ring"); modes.push_back("ring-pieces"); }
    if (has_brg()) modes.push_back("bulk");
#endif
    modes.push_back("nccl");
    for (const long long b : sizes) {
      const size_t B = static_cast<size_t>(b);
      for (const std::string& mode : modes) {
#ifdef MIRAGE_HAVE_RDMA_GATHER
        size_t ring_max = rg ? rg->max_bytes() : 0;
#ifdef MIRAGE_HAVE_RDMA_FABRIC
        if (rg_fab) ring_max = rg_fab->max_bytes();
#endif
        if (mode == "ring" && B > ring_max) continue;
        if (mode == "ring-pieces" && B <= ring_max) continue;
#endif
        const auto once = [&] {
#ifdef MIRAGE_HAVE_RDMA_GATHER
          if (mode == "ring") {
#ifdef MIRAGE_HAVE_RDMA_FABRIC
            if (rg_fab) {
              if (!rg_fab->gather(in, out, B, s)) throw std::runtime_error("probe ring: " + rg_fab->failure());
              return;
            }
#endif
            if (!rg->gather(in, out, B, s)) throw std::runtime_error("probe ring: " + rg->failure());
            return;
          }
          if (mode == "ring-pieces") {
            for (size_t o = 0; o < B; o += ring_max) {
              const size_t p = std::min(ring_max, B - o);
#ifdef MIRAGE_HAVE_RDMA_FABRIC
              if (rg_fab) {
                if (!rg_fab->gather(static_cast<const char*>(in) + o, tmp, p, s))
                  throw std::runtime_error("probe ring: " + rg_fab->failure());
              } else
#endif
              if (!rg->gather(static_cast<const char*>(in) + o, tmp, p, s))
                throw std::runtime_error("probe ring: " + rg->failure());
              CK(cudaMemcpy2DAsync(static_cast<char*>(out) + o, B, tmp, p, p, W, cudaMemcpyDeviceToDevice, s));
            }
            return;
          }
          if (mode == "bulk") {
#ifdef MIRAGE_HAVE_RDMA_FABRIC
            if (brg_fab) {
              if (!brg_fab->gather(in, out, B, s)) throw std::runtime_error("probe bulk: " + brg_fab->failure());
              return;
            }
#endif
            if (!brg->gather(in, out, B, s)) throw std::runtime_error("probe bulk: " + brg->failure());
            return;
          }
#endif
          NK(ncclAllGather(in, out, B, ncclUint8, comm, s));
        };
        CK(cudaMemsetAsync(out, 0, W * B, s));
        once();
        once();
        std::vector<float> t(static_cast<size_t>(rounds));
        for (int i = 0; i < rounds; ++i) {
          CK(cudaEventRecord(ea, s));
          once();
          CK(cudaEventRecord(eb, s));
          CK(cudaEventSynchronize(eb));
          CK(cudaEventElapsedTime(&t[static_cast<size_t>(i)], ea, eb));
        }
        got.resize(W * B / 4);
        CK(cudaMemcpy(got.data(), out, W * B, cudaMemcpyDeviceToHost));
        long long bad = 0;
        std::uint64_t h = 1469598103934665603ULL;
        for (size_t o = 0; o < W; ++o)
          for (size_t i = 0; i < B / 4; ++i) {
            const std::uint32_t v = got[o * (B / 4) + i];
            bad += v != word(o, i);
            h = (h ^ v) * 1099511628211ULL;
          }
        std::vector<float> q = t;
        std::sort(q.begin(), q.end());
        const auto pct = [&](double f) { return 1000.0 * q[std::min(q.size() - 1, static_cast<size_t>(f * q.size()))]; };
        double mean = 0;
        for (float x : t) mean += x;
        mean = 1000.0 * mean / t.size();
        std::fprintf(stderr, "[r%d] gather-probe mode=%s bytes=%zu rounds=%d p10_us=%.1f p50_us=%.1f p90_us=%.1f "
                     "mean_us=%.1f gbs=%.2f bad=%lld digest=%016llx\n", rank, mode.c_str(), B, rounds, pct(0.1),
                     pct(0.5), pct(0.9), mean, W * static_cast<double>(B) / (pct(0.5) * 1e3), bad,
                     static_cast<unsigned long long>(h));
      }
    }
    CK(cudaFree(in));
    CK(cudaFree(out));
    CK(cudaFree(tmp));
  }
  void *kbuf, *streams, *mid, *col, *a_in, *f_in, *x_bf, *tmp0, *tmp1, *tmp2, *tmp3, *tmp4, *tmp5, *q_bf, *att, *core,
      *normed, *hq, *fm, *fin;
  float *partial, *gathered, *post, *comb, *post2, *comb2, *mhc_partials, *router_logits, *wt, *logits, *cand, *cands, *idx_scores;
  int *idx, *topk;
  // Fast prefill phase 1: the exact-order indexer (indexer_exact.cu, bit for bit indexer.cu's rows path) behind two
  // switches read at start-up, before any graph capture: MIRAGE_GLM53_IDX_EXACT_PREFILL=1 for every non-verify
  // forward (the grouped prefill chunks, the span / one-row prefill graphs, batch non-speculative steps) and
  // MIRAGE_GLM53_IDX_EXACT_DECODE=1 for the verify steps (solo and joint). Both default 0 (indexer.cu as before).
  // idx_ws: kRows rows of mirage_glm53_indexer_exact_ws_bytes (allocated only when a switch is on).
  bool idx_exact_prefill = false, idx_exact_decode = false;
  void* idx_ws = nullptr;
  size_t idx_ws_row = 0;
  // Memory M1 (docs/plans/glm-memory.md section 2): MIRAGE_GLM53_IDX_RING=1 keeps every slot's indexer entries in a
  // 32-row ring per DSA layer (entry_ring.cu, through index_entries) instead of the [T][257] tables; default 0 (the
  // tables, as before). Read in alloc(), before the serving size check and alloc_slots. Test-only:
  // MIRAGE_GLM53_IDX_RING_FAULT=nocarry (batch only: prefix_state_copy skips the ring, the registered negative control)
  // and MIRAGE_GLM53_IDX_RING_TRIP=n or <class>:n (serving only: rank 0's n-th ring check, of any class or of that
  // class, reports a synthetic error; host-only; entry_ring.h Trip, which also counts rank 0's checks).
  bool idx_ring = false, idx_ring_nocarry = false;
  glm53_entry_ring::Trip idx_ring_trip;
  void* mla_scratch;
  int *teacher = nullptr, *out_argmax;
  float *out_lp, *out_forced;
  int teacher_len = 0;
  // --prefill-chunk C (batch only): the forced prefill runs C-token chunks through the grouped-GEMM MoE (moe_gemm.cu;
  // NVFP4 experts: moe_gemm.cu's layout + fp4moe.cu's grouped GEMMs) instead of C/16 execR spans. Attention / mHC / the
  // TP gather stay per 16-row sub-span (reused unchanged); only the MoE batches over the whole chunk, so each expert's
  // weights load once instead of once per span. Chunk-wide activations + the grouped scratch (alloc_chunk). Per-token
  // output is bitwise identical to the span path (either expert format).
  int chunk = 0, maxg = 0;
  void *c_streams = nullptr, *c_mid = nullptr, *c_f = nullptr;  // [chunk][HC*H], [chunk][HC*H], [chunk][H] BF16
  float *c_part = nullptr, *c_post2 = nullptr, *c_comb2 = nullptr, *c_rlog = nullptr;  // [C][H],[C][4],[C][16],[C][E]
  int *c_idx = nullptr, *gg_ge = nullptr, *gg_pt = nullptr, *gg_ng = nullptr, *gg_cp = nullptr, *gg_scr = nullptr;
  float *c_wt = nullptr, *gg_cc = nullptr, *gg_acc = nullptr;
  void* gg_hq = nullptr;
  void* c_dX = nullptr;  // [chunk][nt][H] BF16: the drafter's per-sub-span aux captures (serving grouped prefill only)
  // Fast prefill phase 2a (MIRAGE_GLM53_MHC_CHUNK=1, default 0): both mHC pre-blocks of a chunk layer run once over the
  // whole chunk (mirage_glm53_mhc_pre_norm_chunk: the 16-row path's kernels in a chunk-wide launch shape, the same
  // bytes per row) instead of once per 16-row sub-span. c_ain [C][H] BF16 the attention input, c_postA / c_combA the
  // attention-side post / comb [C][4] / [C][16], c_mhcpart the pre-block partials [C][64][25] (allocated only when on).
  bool mhc_chunk = false;
  void* c_ain = nullptr;
  float *c_postA = nullptr, *c_combA = nullptr, *c_mhcpart = nullptr;
  // Fast prefill phase 2b (MIRAGE_GLM53_GEMM_CHUNK=1, default 0; needs MHC_CHUNK=1): a chunk layer's projections run
  // once over the whole chunk through the exact-order GEMMs (gemm_exact.cu: gemv.cu's bytes per element), only the
  // order-dependent work per sub-span (attention_chunk). c_arena: their per-row activations, [C] x the larger of the
  // KDA and DSA layer's row (a layer is one or the other; carved per call).
  bool gemm_chunk = false;
  void* c_arena = nullptr;
  // Fast prefill phase 2c (MIRAGE_GLM53_GATHER_BULK=1, default 0; needs GEMM_CHUNK=1 and the RDMA ring): a chunk
  // layer's two TP gathers per sublayer run once per group of <= kGatherRows rows through the bulk ring (brg, started
  // at engine start), not once per 16-row sub-span through the decode ring: the same bytes in the same
  // [world][rows][H] layout, so the post-blocks (mhc_post_gathered over the group's rows) sum the same values.
  // c_gath [world][kGatherRows][H] FP32.
  static constexpr int kGatherRows = 1024;
  bool gather_bulk = false;
  float* c_gath = nullptr;
  // Fast prefill phase 2e (MIRAGE_GLM53_MLA_CHUNK=1, default 0; needs GEMM_CHUNK=1): a DSA layer's sparse MLA runs once
  // per group of <= kMlaRows rows (mirage_glm53_sparse_mla_chunk: the absorb / output projections over the group, the
  // attend + combine per 16 rows; per row sparse_mla_rows' bytes) after the group's position writes and selections.
  // c_topk [kMlaRows][idx_topk + 3] the group's selected tokens, c_qlat / c_olat [kMlaRows][mla_h][512] FP32.
  static constexpr int kMlaRows = 512;
  bool mla_chunk = false;
  int* c_topk = nullptr;
  float *c_qlat = nullptr, *c_olat = nullptr;
  // Fast prefill phase 3, P3.1 (MIRAGE_GLM53_IDX_OWNER=1, default 0; needs IDX_EXACT_PREFILL=1, GEMM_CHUNK=1 and
  // GATHER_BULK=1; composes cleanly with MLA_CHUNK=1 via mirage_glm53_sparse_mla_chunk_owner): in a command of
  // C >= idx_min_rows rows (MIRAGE_GLM53_IDX_OWNER_MIN_ROWS, default and floor 64) a DSA layer's top-k selection of
  // sub-span s runs on rank s % world only (prefill_owner.h), into that rank's part of c_lists
  // [world][s4][16][idx_topk + 3] int32; one in-place bulk-ring all-gather completes the lists on every rank before
  // the sparse MLA reads them (c_lists sized for C = chunk; allocated only when on).
  bool idx_owner = false;
  int idx_min_rows = glm53_owner::kIdxMinRowsFloor;
  int* c_lists = nullptr;
  // Track P2: Prefill Streaming Overlap (`MIRAGE_GLM53_PF_OVERLAP`, default 1) and mHC Sequence Parallelism
  // (`MIRAGE_GLM53_MHC_SP`, default 1). Active when `gather_bulk && rdma_fabric_want() && world == 4` (`mhc_sp` also
  // needs `mhc_chunk && gemm_chunk`). Set either env var to 0 for exact A/B comparison & instant rollback.
  bool pf_overlap = false;
  bool mhc_sp = false;
  // Prefill #1, #2, #4 Apex knobs (all default 1, bit-exact):
  //   kda_chunk   (MIRAGE_GLM53_KDA_CHUNK=1): register-resident single-launch chunk KDA + n_pend flush
  //   dense_chunk (MIRAGE_GLM53_DENSE_CHUNK=1): chunk-wide exact ModelOpt FP8 W8A8 dense FFN
  //   dsa_chunk   (MIRAGE_GLM53_DSA_CHUNK=1): chunk-wide DSA norms/pool-keys + gather_lists/q_absorb overlap
  // Wave 2 lossless prefill knobs (all default 1):
  //   cublas_prefill (MIRAGE_GLM53_CUBLAS_PREFILL=1, C >= 256): deq FP8->BF16 into idle gg_acc + cuBLAS BF16 TC GEMM
  //   kda_wy         (MIRAGE_GLM53_KDA_WY=1, C >= 128): Chunk-32 WY Dual-TF32 Tensor-Core KDA scan in idle gg_acc
  bool kda_chunk = true;
  bool dense_chunk = true;
  bool dsa_chunk = true;
  bool cublas_prefill = false;
  bool kda_wy = false;
  glm53_cublas::Context cublas;
  size_t gg_acc_bytes = 0;
  static constexpr int kMaxPfAgWaves = 4;
  cudaStream_t bulk_stream = nullptr;
  cudaEvent_t ev_pf_comp[4] = {};
  cudaEvent_t ev_pf_rs[4] = {};
  cudaEvent_t ev_pf_pre[4] = {};
  cudaEvent_t ev_pf_gath_free[2] = {};
  cudaEvent_t ev_pf_ag[4][kMaxPfAgWaves] = {};
  cudaEvent_t ev_pf_done = nullptr;
  // Sampling (roadmap #2 phase 1a, docs/plans/glm-sampling-design.md): temperature / top_p / top_k / seed draws with
  // the M7 exact sampler on full FP32 rows (variant A: the verifying rows' vocab shards are all-gathered) and M7b
  // candidate-exchange (Decode #2, MIRAGE_GLM53_M7B_SAMPLE=1, kOpVerifyS = 11: 19x less RDMA on 99%+ of steps).
  bool smp_on = false;     // alloc_sampling ran
  bool smp_check = false;  // MIRAGE_GLM53_SAMPLE_CHECK=1: a lockstep digest gather after every sampled decision
  bool m7b_sample = false; // MIRAGE_GLM53_M7B_SAMPLE (default 1 when sampling && world >= 2)
  void* smp_tmpl = nullptr;        // SamplerParams: the bound slot's request parameters (kOpSetSampling / batch run)
  void* smp_params = nullptr;      // SamplerParams[kRows]: per verify row (mode, position)
  int* smp_cnt = nullptr;          // [kMaxChunks]: rows each full-row gather chunk moves
  float* smp_g = nullptr;          // [world][kChunkRows][vr]: one gathered chunk (reused chunk after chunk)
  float* smp_full = nullptr;       // [smp_rows][vocab]: the verifying rows' full logits
  long long* smp_tok = nullptr;    // [kRows]: the rows' draws
  void* smp_ws = nullptr;          // the draw workspace (each draw resets it; draws run one after another)
  float* smp_stage = nullptr;      // [vr]: the one-row tail's staged slice
  float* smp_row = nullptr;        // [vocab]: the one-row tail's gathered row
  void* smp_p1 = nullptr;          // SamplerParams of the one-row tail
  long long* smp_t1 = nullptr;     // the one-row tail's draw
  int* smp_srow = nullptr;         // the logits row the first-token draw reads (kOpPrefill's last launch: 0 or 15)
  float *smp_dig = nullptr, *smp_digs = nullptr;  // [2], [world][2]: lockstep digest
  int* smp_chk = nullptr;          // [2]: digests checked, mismatches
  int smp_rows = 0;                // smp_full rows (the verify width)
  // Decode #2 M7b candidate-exchange buffers (allocated inside alloc_sampling when world >= 2)
  float* smp_m7b_logits = nullptr;         // [64 + vr]: header + rank shard for tp_local
  void* smp_m7b_ws = nullptr;              // [smp_rows][smp_m7b_ws_stride] (256-byte aligned per row)
  size_t smp_m7b_ws_stride = 0;
  size_t smp_m7b_blk_bytes = 0;
  void* smp_m7b_send = nullptr;            // [smp_rows][blk_bytes]
  void* smp_m7b_recv = nullptr;            // [world][smp_rows][blk_bytes]
  void* smp_m7b_recv_t = nullptr;          // [smp_rows][world][blk_bytes]
  void* smp_m7b_dec = nullptr;             // [smp_rows] SamplerDecision
  long long* smp_m7b_slot = nullptr;       // [1] owner-scan slot
  long long* smp_m7b_rslots = nullptr;     // [world] gathered owner-scan slots
  int* smp_m7b_dev_status = nullptr;       // [1 + kRows]: {lim, path[0..R-1]}
  int* smp_m7b_host_status = nullptr;      // pinned host [1 + kRows]
  // The 2-way joint verify (roadmap #3 phase 1, step_joint): the joint rows' tokens, the row mask router_union_mask
  // reads, the TP gather's rows, each bank's compacted candidates [world][8][4]. Shared (one joint step at a time).
  int *jtok = nullptr, *jmask = nullptr, *jrows = nullptr;
  float* jcands[glm53_joint::kBanks] = {nullptr, nullptr};
  // --joint-test's localization graphs only: when set at capture time, step / step_joint copy `streams` after every
  // layer to dbg_streams + layer x [kRows][HC][H] BF16. nullptr (every other capture): no node is added.
  void* dbg_streams = nullptr;
  // MIRAGE_GLM53_JOINT_OVERLAP (default 1): bank 1's per-sequence kernels (KDA conv / recurrence, the indexer and sparse
  // MLA, the drafter's RoPE and attention) on a second captured stream, concurrent with bank 0's (each bank reads what
  // the shared 16-row kernels wrote before the fork and writes only its own buffers: the same kernels on the same
  // inputs, so the same bits). 0: the banks one after the other (window 1's graphs).
  cudaStream_t sj = nullptr;
  cudaEvent_t jfork = nullptr, jjoin = nullptr;
  bool joint_overlap = true;
  // MIRAGE_GLM53_JOINT_MOE=bank: each bank's routed FFN as its solo verify runs it (router_union over its 8 rows with
  // its cutoff, then the MoE over its own union: the 8-row kernels, every call solo's); default (union): one union of
  // both banks' live rows (router_union_mask, the 16-row kernels; each expert loaded once).
  bool joint_moe_bank = false;
  // MIRAGE_GLM53_JOINT_GATHER2 (default 1): the joint step's TP gathers move each bank's live rows only (rows
  // [0, v0) and [8, 8 + v1), rdma_gather gather_rows2); 0: rows [0, 8 + v1) as window 2 (bank 0's dead rows too)
  bool joint_gather2 = true;
  // MIRAGE_GLM53_JOINT_MERGE (default 1): the two banks' gconv and latent writes in one launch each (gconv_banked,
  // write_at_pos2: the same bytes); 0: one launch per bank, as window 2
  bool joint_merge = true;
  cudaStream_t bank_stream(int b) const { return b == 1 && sj ? sj : s; }
  void bank_fork() {
    if (!sj) return;
    CK(cudaEventRecord(jfork, s));
    CK(cudaStreamWaitEvent(sj, jfork, 0));
    joint_fork_mark<<<1, 32, 0, sj>>>();
    CK(cudaGetLastError());
  }
  void bank_join() {
    if (!sj) return;
    CK(cudaEventRecord(jjoin, sj));
    CK(cudaStreamWaitEvent(s, jjoin, 0));
  }
  // Media rows (roadmap #4, vision-design §6.5): the embedding of a token -(1 + s) is row s of media_slab. Serving: the
  // per-command staging area (kCmdTok rows on every rank; rank 0 copies the rows the next prefill command references
  // and op 13 broadcasts them, media_core.h plan_piece). Batch --media: every item's rows (rank 0 reads the files, the
  // same broadcast delivers them). nullptr: media off, no negative token is ever fed.
  void* media_slab = nullptr;
  long long media_rows = 0;
  int media_bcast = 0;           // 0: ncclBroadcast on comm; 1: the TP all-gather (RDMA ring or NCCL) in pieces
  void* media_gather = nullptr;  // [world][kMediaPiece][H] BF16: the all-gather transport's landing area
  static constexpr long long kMediaPiece = 127;  // rows per all-gather piece: 127 x 8 KiB < the ring's 1 MiB slot

  void alloc_media(long long rows) {
    media_rows = rows;
    media_slab = zeros(static_cast<size_t>(rows) * c.H * 2);
    media_gather = zeros(static_cast<size_t>(world) * kMediaPiece * c.H * 2);
    std::fprintf(stderr, "[r%d] media rows: %lld x %d BF16 (%.1f MB), broadcast via %s\n", rank, rows, c.H,
                 static_cast<double>(rows) * c.H * 2 / 1e6, media_bcast == 0 ? "ncclBroadcast" : "the TP all-gather");
  }
  // Rows [off, off + rows) of media_slab from rank 0 to every rank (op 13 in serving, the batch --media load). Every
  // rank calls it with the same arguments in the same order. The bytes move unchanged, so every rank's layer-0
  // input is rank 0's bit for bit and the tensor-parallel lockstep holds without a deterministic tower.
  void media_broadcast(long long off, long long rows) {
    if (!media_slab || off < 0 || rows <= 0 || off + rows > media_rows) throw std::runtime_error("media rows out of range");
    const size_t rb = static_cast<size_t>(c.H) * 2;
    char* base = static_cast<char*>(media_slab) + static_cast<size_t>(off) * rb;
    if (media_bcast == 0) {
      NK(ncclBroadcast(base, base, static_cast<size_t>(rows) * rb, ncclUint8, 0, comm, s));  // in place
      return;
    }
    for (long long r0 = 0; r0 < rows; r0 += kMediaPiece) {
      const size_t bytes = static_cast<size_t>(std::min(kMediaPiece, rows - r0)) * rb;  // a multiple of 4
      char* piece = base + static_cast<size_t>(r0) * rb;
      allgather_f32(reinterpret_cast<const float*>(piece), static_cast<float*>(media_gather), bytes / 4);
      if (rank != 0) CK(cudaMemcpyAsync(piece, media_gather, bytes, cudaMemcpyDeviceToDevice, s));  // rank 0's slice
    }
  }

  void load(const std::string& dir) {
    auto is_expert = [&](const std::string& n) {
      auto ends = [&](const char* suf) {
        const size_t m = std::strlen(suf);
        return n.size() >= m && n.compare(n.size() - m, m, suf) == 0;
      };
      return nvfp4 && (ends(".experts_gate_up") || ends(".experts_down"));
    };
    sh = load_shard(dir, rank, is_expert);
    const json& tc = sh.manifest.at("text_config");
    c.H = tc.at("hidden_size");
    c.HC = tc.at("hc_mult");
    c.layers = sh.manifest.at("layers");
    c.vocab = tc.at("vocab_size");
    c.kh = tc.at("linear_attn_config").at("num_heads").get<int>() / world;
    c.kd = tc.at("linear_attn_config").at("head_dim");
    c.mla_h = tc.at("num_attention_heads").get<int>() / world;
    c.experts = tc.at("n_routed_experts");
    c.top_k = tc.at("num_experts_per_tok");
    c.i_moe = tc.at("moe_intermediate_size").get<int>() / world;
    c.i_dense = tc.at("intermediate_size").get<int>() / world;
    c.q_lora = tc.at("q_lora_rank");
    c.kv_lora = tc.at("kv_lora_rank");
    c.idx_topk = tc.at("index_topk");
    c.rms_eps = tc.at("rms_norm_eps");
    c.hc_eps = tc.at("hc_eps");
    c.iters = tc.at("hc_sinkhorn_iters");
    c.scale = tc.at("routed_scaling_factor");
    c.limit = tc.at("swiglu_limit");
    c.lower = tc.at("linear_attn_config").at("gate_lower_bound");
    const json& kinds = sh.manifest.at("kinds");
    L.resize(c.layers);
    for (int i = 0; i < c.layers; ++i) {
      Layer& l = L[i];
      const std::string p = "L" + std::to_string(i) + ".";
      auto T = [&](const char* n) -> const Tensor& { return sh[p + n]; };
      l.kda = kinds[i].at("attn") == "kda";
      l.dense = kinds[i].at("ffn") == "dense";
      l.hc_attn_fn = T("hc_attn_fn").p; l.hc_ffn_fn = T("hc_ffn_fn").p;
      l.hc_attn_base = T("hc_attn_base").as<float>(); l.hc_attn_scale = T("hc_attn_scale").as<float>();
      l.hc_ffn_base = T("hc_ffn_base").as<float>(); l.hc_ffn_scale = T("hc_ffn_scale").as<float>();
      l.in_ln = T("in_ln").p; l.post_ln = T("post_ln").p;
      if (l.kda) {
        l.qkv = T("qkv").p; l.qkv_rs = T("qkv_row_scale").as<float>(); l.conv = T("conv").p;
        l.f_a = T("f_a").p; l.f_b = T("f_b").p; l.dt_bias = T("dt_bias").as<float>(); l.a_log = T("a_log").as<float>();
        l.b_proj = T("b_proj").p; l.b_s = T("b_proj").scale();
        l.g_a = T("g_a").p; l.g_a_s = T("g_a").scale(); l.g_b = T("g_b").p; l.g_b_s = T("g_b").scale();
        l.o_norm = T("o_norm").p; l.o_proj = T("o_proj").p; l.o_s = T("o_proj").scale();
        l.kda_index = n_kda++;  // conv_state / rec_state: a slot's (alloc_slots)
      } else {
        l.q_a = T("q_a").p; l.q_a_s = T("q_a").scale(); l.q_a_ln = T("q_a_ln").p;
        l.kv_a = T("kv_a").p; l.kv_a_s = T("kv_a").scale(); l.kv_a_ln = T("kv_a_ln").p;
        l.q_b = T("q_b").p; l.q_b_s = T("q_b").scale();
        const Tensor& kvb = T("kv_b");
        CK(cudaMalloc(&l.kv_b16, kvb.bytes * 2));
        CK(mirage_glm53_fp8_to_bf16(kvb.p, static_cast<long long>(kvb.bytes), kvb.scale(), l.kv_b16, nullptr));
        l.o_proj = T("o_proj").p; l.o_s = T("o_proj").scale();
        l.wq_b = T("idx_wq_b").p; l.wq_b_s = T("idx_wq_b").scale();
        l.wk = T("idx_wk").p; l.wk_s = T("idx_wk").scale();
        l.wproj = T("idx_weights_proj").p; l.wproj_s = T("idx_weights_proj").scale();
        l.k_norm_w = T("idx_k_norm_w").p; l.k_norm_b = T("idx_k_norm_b").p;
        l.idx_gate = T("idx_gate").p; l.idx_ape = T("idx_ape").p;
        l.dsa_index = n_dsa++;  // latent / packed / pool_keys: a slot's (alloc_slots)
      }
      if (l.dense) {
        const Tensor& gu = T("gate_up");
        l.gate_up = gu.p; l.down = T("down").p;
        l.sh_scales = device_floats(slot_scales(gu.meta.at("gate"), gu.meta.at("up"), T("down").meta));
      } else {
        l.router = T("router").p; l.router_bias = T("router_bias").as<float>();
        l.ex_gu = T("experts_gate_up").p; l.ex_dn = T("experts_down").p;
        const Tensor& sc = T("experts_scales");
        std::vector<float> host(6 * c.experts + 2);
        CK(cudaMemcpy(host.data(), sc.p, 6 * c.experts * sizeof(float), cudaMemcpyDeviceToHost));
        float mg = 0, md = 0;  // sglang's collapsed activation scales: max over experts (gate and up), and down
        for (int e = 0; e < c.experts; ++e) {
          mg = std::max(mg, std::max(host[3 * c.experts + e], host[4 * c.experts + e]));
          md = std::max(md, host[5 * c.experts + e]);
        }
        host[6 * c.experts] = mg;
        host[6 * c.experts + 1] = md;
        l.ex_scales = device_floats(host);
        const Tensor& sgu = T("shared_gate_up");
        l.sh_gu = sgu.p; l.sh_dn = T("shared_down").p;
        l.sh_scales = device_floats(slot_scales(sgu.meta.at("gate"), sgu.meta.at("up"), T("shared_down").meta));
        if (nvfp4) to_nvfp4(l, T("experts_gate_up"), T("experts_down"));
      }
    }
    embed = sh["embed"].p;
    final_norm = sh["final_norm"].p;
    lm_head = sh["lm_head"].p;
    if (stage4) { CK(cudaFree(stage4)); stage4 = nullptr; rd4.reset(); }
    CK(cudaDeviceSynchronize());
  }

  // NVFP4 experts of one MoE layer: the FP8 tensors stream from the shard file through stage4 and are requantized
  // (fp4moe.cu); the shared expert (loaded) becomes index `experts`.
  void* stage4 = nullptr;
  float* amax4 = nullptr;
  std::unique_ptr<Reader> rd4;  // one reader (its pinned buffers) for every expert tensor
  void to_nvfp4(Layer& l, const Tensor& gu, const Tensor& dn) {
    const long long E = c.experts, I = c.i_moe, H = c.H, E1 = E + 1;
    const long long gu_t = 2 * I * H, dn_t = H * I;
    if (!stage4) {
      CK(cudaMalloc(&stage4, std::max(gu.bytes, dn.bytes) + 4096));
      CK(cudaMalloc(&amax4, E1 * sizeof(float)));
      rd4 = std::make_unique<Reader>(sh.path);
    }
    CK(cudaMalloc(&l.q_gu, E1 * gu_t / 2)); CK(cudaMalloc(&l.s_gu, E1 * gu_t / 16));
    CK(cudaMalloc(&l.q_dn, E1 * dn_t / 2)); CK(cudaMalloc(&l.s_dn, E1 * dn_t / 16));
    CK(cudaMalloc(&l.gs4, 3 * E1 * sizeof(float)));
    auto* q_gu = static_cast<char*>(l.q_gu); auto* s_gu = static_cast<char*>(l.s_gu);
    auto* q_dn = static_cast<char*>(l.q_dn); auto* s_dn = static_cast<char*>(l.s_dn);
    const float* ws = l.ex_scales;  // [6][E]: w_gate, w_up, w_down, ...
    rd4->read(gu.meta.at("offset").get<size_t>(), gu.bytes, static_cast<char*>(stage4));
    rd4->sync();
    CK(mirage_glm53_nvfp4_quantize(stage4, E, gu_t, 0, I, H, ws, q_gu, gu_t / 2, 0, s_gu, gu_t / 16, 0, amax4, l.gs4, mse4, nullptr));
    CK(mirage_glm53_nvfp4_quantize(stage4, E, gu_t, I * H, I, H, ws + E, q_gu, gu_t / 2, I * H / 2, s_gu, gu_t / 16,
                                   I * H / 16, amax4, l.gs4 + E1, mse4, nullptr));
    CK(cudaDeviceSynchronize());
    rd4->read(dn.meta.at("offset").get<size_t>(), dn.bytes, static_cast<char*>(stage4));
    rd4->sync();
    CK(mirage_glm53_nvfp4_quantize(stage4, E, dn_t, 0, H, I, ws + 2 * E, q_dn, dn_t / 2, 0, s_dn, dn_t / 16, 0, amax4,
                                   l.gs4 + 2 * E1, mse4, nullptr));
    // the shared expert -> index E
    CK(mirage_glm53_nvfp4_quantize(l.sh_gu, 1, 0, 0, I, H, l.sh_scales, q_gu + E * gu_t / 2, 0, 0,
                                   s_gu + E * gu_t / 16, 0, 0, amax4, l.gs4 + E, mse4, nullptr));
    CK(mirage_glm53_nvfp4_quantize(l.sh_gu, 1, 0, I * H, I, H, l.sh_scales + 1, q_gu + E * gu_t / 2, 0, I * H / 2,
                                   s_gu + E * gu_t / 16, 0, I * H / 16, amax4, l.gs4 + E1 + E, mse4, nullptr));
    CK(mirage_glm53_nvfp4_quantize(l.sh_dn, 1, 0, 0, H, I, l.sh_scales + 2, q_dn + E * dn_t / 2, 0, 0,
                                   s_dn + E * dn_t / 16, 0, 0, amax4, l.gs4 + 2 * E1 + E, mse4, nullptr));
    CK(cudaDeviceSynchronize());
  }

  void alloc() {  // the shared activations and scratch (a slot's own buffers: alloc_slots)
    const size_t H = c.H, R = kRows;
    streams = zeros(R * c.HC * H * 2); mid = zeros(R * c.HC * H * 2);
    col = zeros(R * H * 2); a_in = zeros(R * H * 2); f_in = zeros(R * H * 2); x_bf = zeros(R * H * 2);
    const size_t big = R * std::max<size_t>(3 * c.kh * c.kd, 4096) * 2;
    tmp0 = zeros(big); tmp1 = zeros(big); tmp2 = zeros(big); tmp3 = zeros(big); tmp4 = zeros(big); tmp5 = zeros(big);
    q_bf = zeros(R * c.mla_h * 256 * 2); att = zeros(R * c.mla_h * 256 * 2);
    kbuf = zeros(R * 128 * 2);
    core = zeros(R * c.kh * c.kd * 2); normed = zeros(R * c.kh * c.kd * 2);
    hq = zeros(std::max<size_t>(static_cast<size_t>(kMaxSlots) * 16 * c.i_moe, 16 * static_cast<size_t>(c.i_dense)));
    if (nvfp4) h16 = zeros(static_cast<size_t>(kMaxSlots) * 16 * c.i_moe * 2);
    fm = zeros(R * H * 2); fin = zeros(R * H * 2);
    partial = static_cast<float*>(zeros(R * H * 4));
    gathered = static_cast<float*>(zeros(static_cast<size_t>(world) * R * H * 4));
    post = static_cast<float*>(zeros(R * 4 * 4)); comb = static_cast<float*>(zeros(R * 16 * 4));
    post2 = static_cast<float*>(zeros(R * 4 * 4)); comb2 = static_cast<float*>(zeros(R * 16 * 4));
    mhc_partials = static_cast<float*>(zeros(R * 64 * 25 * 4));
    router_logits = static_cast<float*>(zeros(R * c.experts * 4));
    wt = static_cast<float*>(zeros(R * c.top_k * 4)); idx = static_cast<int*>(zeros(R * c.top_k * 4));
    slot_expert = static_cast<int*>(zeros(kMaxSlots * 4)); nslots = static_cast<int*>(zeros(4));
    slot_w = static_cast<float*>(zeros(kMaxSlots * 16 * 4));
    dense_slot_expert = static_cast<int*>(zeros(kMaxSlots * 4)); dense_nslots = static_cast<int*>(zeros(4));
    dense_slot_w = static_cast<float*>(zeros(kMaxSlots * 16 * 4));
    CK(mirage_glm53_moe_prep(nullptr, nullptr, kRows, 0, 1, 1, dense_slot_expert, dense_slot_w, dense_nslots, nullptr));
    logits = static_cast<float*>(zeros(R * (c.vocab / world) * 4));
    cand = static_cast<float*>(zeros(R * 4 * 4)); cands = static_cast<float*>(zeros(R * 4 * world * 4));
    idx_scores = static_cast<float*>(zeros(R * static_cast<size_t>(max_tokens / 4 + 1) * 4));
    topk = static_cast<int*>(zeros(R * static_cast<size_t>(c.idx_topk + 3) * 4));
    {
      const char* a = std::getenv("MIRAGE_GLM53_IDX_EXACT_PREFILL");
      const char* b = std::getenv("MIRAGE_GLM53_IDX_EXACT_DECODE");
      idx_exact_prefill = a && a[0] == '1';
      idx_exact_decode = b && b[0] == '1';
      if (idx_exact_prefill || idx_exact_decode) {
        idx_ws_row = mirage_glm53_indexer_exact_ws_bytes(max_tokens / 4);
        idx_ws = zeros(R * idx_ws_row);
      }
      std::fprintf(stderr, "[r%d] indexer: %s for prefill, %s for verify\n", rank,
                   idx_exact_prefill ? "exact-order kernels" : "indexer.cu", idx_exact_decode ? "exact-order kernels" : "indexer.cu");
    }
    {  // memory M1 (see idx_ring): every rank prints its line (E-runs and S-config compare them across ranks)
      const char* v = std::getenv("MIRAGE_GLM53_IDX_RING");
      const char* f = std::getenv("MIRAGE_GLM53_IDX_RING_FAULT");
      const char* t = std::getenv("MIRAGE_GLM53_IDX_RING_TRIP");
      idx_ring = v && v[0] == '1';
      if (f && *f) {
        if (std::strcmp(f, "nocarry") != 0) throw std::runtime_error("MIRAGE_GLM53_IDX_RING_FAULT must be nocarry");
        idx_ring_nocarry = true;
      }
      if (t && *t) idx_ring_trip = glm53_entry_ring::parse_trip(t);  // n or <class>:n, else refused
      if ((idx_ring_nocarry || idx_ring_trip.on()) && !idx_ring)
        throw std::runtime_error("MIRAGE_GLM53_IDX_RING_FAULT / _TRIP need MIRAGE_GLM53_IDX_RING=1");
      std::fprintf(stderr, "[r%d] indexer entries: %s%s%s\n", rank,
                   idx_ring ? "per-slot 32-row ring (IDX_RING)" : "[T][257] table",
                   idx_ring_nocarry ? ", TEST FAULT nocarry (prefix copies skip the ring)" : "",
                   idx_ring_trip.on() ? (", TEST TRIP at " + idx_ring_trip.text()).c_str() : "");
    }
    mla_scratch = zeros(R * mirage_glm53_sparse_mla_scratch_bytes(c.mla_h, c.idx_topk + 3));
    const size_t n = static_cast<size_t>(c.kh) * c.kd;
    conv_out = zeros(2 * R * 3 * n * 2);
    dlog = static_cast<float*>(zeros(4096 * 16 * 4));
    {
      const char* v = std::getenv("MIRAGE_GLM53_DRAFT_OVERLAP");
      draft_overlap = !(v && v[0] == '0');
      if (draft_overlap && !s_ov) {
        CK(cudaStreamCreateWithFlags(&s_ov, cudaStreamNonBlocking));
        CK(cudaEventCreateWithFlags(&ev_ov_fork, cudaEventDisableTiming));
        CK(cudaEventCreateWithFlags(&ev_ov_join, cudaEventDisableTiming));
      }
      std::fprintf(stderr, "[r%d] decode draft_ctx/kda_stash overlap: %s\n", rank, draft_overlap ? "ON" : "OFF");
    }
    CK(cudaDeviceSynchronize());
  }

  // ---------------------------------------------------------------------------- slots (roadmap #3 phase 0)
  glm53_slots::Dims slot_dims() const {
    glm53_slots::Dims x;
    x.kh = c.kh; x.kd = c.kd; x.kv_lora = c.kv_lora; x.n_kda = n_kda; x.n_dsa = n_dsa; x.rows = kRows;
    x.max_tokens = max_tokens;
    x.ring_layers = d.on ? d.layers : 0; x.ring_slots = Draft::kRing; x.ring_kh = d.kh;
    x.sampler_bytes = sizeof(m7::SamplerParams);
    x.entry_ring = idx_ring ? glm53_entry_ring::kEntryRingRows : 0;  // M1 (0: the [T][257] tables)
    return x;
  }
  // n slots of per-sequence buffers (glm53_slots::layout: the sizes the single-slot engine allocated in load / alloc /
  // load_draft / alloc_sampling), zeroed; every vlimit starts at kRows (every row verifies until the drafter's first
  // cutoff). After load and load_draft (a slot holds a drafter ring only with a drafter). Binds slot 0.
  void alloc_slots(int n) {
    const glm53_slots::Layout lay = glm53_slots::layout(slot_dims());
    const int all = kRows;
    for (int k = 0; k < n; ++k) {
      SlotState st;
      for (const Layer& l : L)
        if (l.kda) {
          st.conv.push_back(zeros(lay.conv));
          st.rec.push_back(static_cast<float*>(zeros(lay.rec)));
        } else {
          st.latent.push_back(zeros(lay.latent));
          st.packed.push_back(lay.entry_ring ? nullptr : zeros(lay.packed));  // M1: null (the ring below; bind() as is)
          st.pool_keys.push_back(zeros(lay.pool_keys));
        }
      if (lay.entry_ring) {  // M1: the rings, tags and error record of every DSA layer in one allocation (entry_ring.h)
        namespace er = glm53_entry_ring;
        const size_t bytes = er::entry_ring_bytes(n_dsa, lay.entry_ring);
        if (bytes != static_cast<size_t>(n_dsa) * (lay.packed + lay.ering_tags) + lay.ering_err)
          throw std::logic_error("alloc_slots: the entries ring differs from the slot layout");
        st.ering = zeros(bytes);
        char* const base = static_cast<char*>(st.ering);
        st.ering_tags = reinterpret_cast<int*>(base + er::tags_offset(n_dsa, lay.entry_ring));
        st.ering_err = reinterpret_cast<int*>(base + er::entry_ring_copy_bytes(n_dsa, lay.entry_ring));
      }
      st.state = static_cast<int*>(zeros(lay.state));
      st.out_argmax = static_cast<int*>(zeros(lay.outs));
      st.out_lp = static_cast<float*>(zeros(lay.outs));
      st.out_forced = static_cast<float*>(zeros(lay.outs));
      st.teacher = static_cast<int*>(zeros(lay.outs));
      st.kda_raw = zeros(lay.kda_raw);
      st.kda_f = zeros(lay.kda_f);
      st.kda_b = zeros(lay.kda_b);
      st.n_pend = static_cast<int*>(zeros(lay.n_pend));
      st.vstats = static_cast<int*>(zeros(lay.vstats));
      st.vlimit = static_cast<int*>(zeros(lay.vlimit));
      CK(cudaMemcpy(st.vlimit, &all, 4, cudaMemcpyHostToDevice));
      if (d.on) {
        st.kring = zeros(lay.ring);
        st.vring = zeros(lay.ring);
      }
      st.smp_tmpl = zeros(lay.smp_tmpl);  // mode 0 (greedy) until the slot's first kOpSetSampling / the batch run
      if (static_cast<int>(st.conv.size()) != n_kda || static_cast<int>(st.latent.size()) != n_dsa)
        throw std::logic_error("alloc_slots: layer counts differ");
      slots.push_back(std::move(st));
    }
    CK(cudaDeviceSynchronize());
    bind(0);
  }
  // Point every per-sequence member at slot k's buffers (host pointers only: no device work). The graphs captured
  // after it read and write slot k; so does every eager path (the grouped prefill, snapshots, resets, truncates).
  void bind(int k) {
    const SlotState& st = slots.at(static_cast<size_t>(k));
    state = st.state; n_pend = st.n_pend; vlimit = st.vlimit; vstats = st.vstats;
    kda_raw = st.kda_raw; kda_f = st.kda_f; kda_b = st.kda_b;
    out_argmax = st.out_argmax; out_lp = st.out_lp; out_forced = st.out_forced; teacher = st.teacher;
    smp_tmpl = st.smp_tmpl;
    for (Layer& l : L)
      if (l.kda) {
        l.conv_state = st.conv[static_cast<size_t>(l.kda_index)];
        l.rec_state = st.rec[static_cast<size_t>(l.kda_index)];
      } else {
        l.latent = st.latent[static_cast<size_t>(l.dsa_index)];
        l.packed = st.packed[static_cast<size_t>(l.dsa_index)];
        l.pool_keys = st.pool_keys[static_cast<size_t>(l.dsa_index)];
      }
    d.kring = st.kring;
    d.vring = st.vring;
    bound = k;
  }

  template <class T>
  T* kda_rows(void* base, int index, int half, size_t row_elems) const {
    return static_cast<T*>(base) + (static_cast<size_t>(index) * 2 + half) * kRows * row_elems;
  }

  void load_draft(const std::string& dir) {
    d.sh = load_shard(dir, rank, [](const std::string&) { return false; }, "draft");
    const json& dims = d.sh.manifest.at("dims");
    d.fp8 = d.sh.manifest.at("fp8").get<bool>();
    d.layers = dims.at("layers"); d.qh = dims.at("heads"); d.kh = dims.at("kv_heads"); d.inter = dims.at("inter");
    d.mask = dims.at("mask_token"); d.window = dims.at("window").get<int>() - 1;
    d.theta = dims.at("rope_theta"); d.eps = dims.at("eps");
    d.target_layers = dims.at("target_layers").get<std::vector<int>>();
    if (d.kh != 2 || d.qh != 8) throw std::runtime_error("draft: kernels assume 8 q / 2 kv heads per rank");
    auto T = [&](const std::string& n) { return d.sh[n].p; };
    auto RS = [&](const std::string& n) -> const float* { return d.fp8 ? d.sh[n + "_rs"].as<float>() : nullptr; };
    CK(cudaMalloc(&d.k_norms, static_cast<size_t>(d.layers) * 128 * 2));
    for (int l = 0; l < d.layers; ++l) {
      const std::string p = "L" + std::to_string(l) + ".";
      DraftLayer x{};
      x.qkv = T(p + "qkv"); x.qkv_rs = RS(p + "qkv"); x.o = T(p + "o"); x.o_rs = RS(p + "o");
      x.gate_up = T(p + "gate_up"); x.gate_up_rs = RS(p + "gate_up"); x.down = T(p + "down"); x.down_rs = RS(p + "down");
      x.attn_kp = T(p + "attn_kp"); x.attn_kp_rs = RS(p + "attn_kp"); x.mlp_kp = T(p + "mlp_kp"); x.mlp_kp_rs = RS(p + "mlp_kp");
      x.attn_base = T(p + "attn_base"); x.mlp_base = T(p + "mlp_base"); x.in_ln = T(p + "in_ln");
      x.post_ln = T(p + "post_ln"); x.q_norm = T(p + "q_norm");
      CK(cudaMemcpy(static_cast<char*>(d.k_norms) + l * 256, T(p + "k_norm"), 256, cudaMemcpyDeviceToDevice));
      d.L.push_back(x);
    }
    d.ctx_kv = T("ctx_kv"); d.ctx_kv_rs = RS("ctx_kv"); d.fc = T("fc"); d.fc_rs = RS("fc");
    d.hidden_norm = T("hidden_norm"); d.norm = T("norm");
    d.sel_proj = T("sel_proj"); d.sel_proj_rs = RS("sel_proj"); d.sel_pred = T("sel_pred"); d.sel_succ = T("sel_succ");
    const size_t R = kRows, H = c.H, nt = d.target_layers.size();
    d.X = zeros(R * nt * H * 2); d.c_raw = zeros(R * H * 2); d.ctx = zeros(R * H * 2);
    d.kvraw = zeros(R * d.layers * 512 * 2);  // d.kring / d.vring: a slot's (alloc_slots)
    for (void** b : {&d.h, &d.res, &d.x, &d.x2, &d.a, &d.m, &d.y}) *b = zeros(R * H * 2);
    d.kc = zeros(R * 1024 * 2); d.qkv = zeros(R * (d.qh + 2 * d.kh) * 128 * 2);
    d.q = zeros(R * d.qh * 128 * 2); d.o = zeros(R * d.qh * 128 * 2);
    d.gu = zeros(R * 2 * d.inter * 2); d.sb = zeros(R * d.inter * 2); d.hp = zeros(R * 256 * 2);
    d.part = static_cast<float*>(zeros(R * H * 4)); d.gath = static_cast<float*>(zeros(world * R * H * 4));
    d.attn_scratch = static_cast<float*>(zeros(mirage_glm53_draft_attn_scratch_bytes(kRows, d.qh, d.window)));
    d.lg = static_cast<float*>(zeros(R * (c.vocab / world) * 4));
    const int rec = mirage_glm53_cand_record_floats();
    d.cl = static_cast<float*>(zeros(R * rec * 4)); d.cg = static_cast<float*>(zeros(world * R * rec * 4));
    d.U = static_cast<float*>(zeros(R * 16 * 4)); d.cand = static_cast<int*>(zeros(R * 16 * 4));
    d.lse = static_cast<float*>(zeros(R * 4));
    {
      const char* v = std::getenv("MIRAGE_GLM53_DRAFT_LM");
      if (!(v && std::strcmp(v, "bf16") == 0)) {
        const int vr = c.vocab / world;
        CK(cudaMalloc(&d.lm8, static_cast<size_t>(vr) * H));
        CK(cudaMalloc(&d.lm8_rs, static_cast<size_t>(vr) * sizeof(float)));
        CK(mirage_glm53_rows_to_fp8(lm_head, vr, static_cast<int>(H), d.lm8, d.lm8_rs, nullptr));
      }
    }
    {
      const char* v = std::getenv("MIRAGE_GLM53_DRAFT_FP4");
      if (v && v[0] == '1' && d.fp8) {  // only the acceptance rate depends on the drafter's weights
        const int H = c.H, qkvw = (d.qh + 2 * d.kh) * 128, qw = d.qh * 128, nt = static_cast<int>(d.target_layers.size());
        auto to4 = [&](const void* w, const float* rs, int n, int k) {
          Draft::Fp4 f{};
          CK(cudaMalloc(&f.q, static_cast<size_t>(n) * k / 2));
          CK(cudaMalloc(&f.sb, static_cast<size_t>(n) * k / 16));
          CK(cudaMalloc(&f.g, static_cast<size_t>(n) * sizeof(float)));
          CK(mirage_glm53_w4a16_quantize(w, 0, rs, n, k, f.q, f.sb, f.g, nullptr));
          d.w4[w] = f;
        };
        for (const DraftLayer& x : d.L) {
          to4(x.qkv, x.qkv_rs, qkvw, H);
          to4(x.o, x.o_rs, H, qw);
          to4(x.gate_up, x.gate_up_rs, 2 * d.inter, H);
          to4(x.down, x.down_rs, H, d.inter);
          to4(x.attn_kp, x.attn_kp_rs, 1024, H);
          to4(x.mlp_kp, x.mlp_kp_rs, 1024, H);
        }
        to4(d.ctx_kv, d.ctx_kv_rs, d.layers * 512, H);
        to4(d.fc, d.fc_rs, H, nt * H);
        to4(d.sel_proj, d.sel_proj_rs, 256, H);
        if (d.lm8) to4(d.lm8, d.lm8_rs, c.vocab / world, H);
      }
    }
    d.on = true;
    CK(cudaDeviceSynchronize());
    std::fprintf(stderr, "[r%d] draft %s%s: %.2f GB, %d layers, capture after target layers", rank,
                 d.fp8 ? "fp8" : "bf16", d.w4.empty() ? "" : " (w4a16 copies)", d.sh.bytes / 1e9, d.layers);
    for (int t : d.target_layers) std::fprintf(stderr, " %d", t);
    std::fprintf(stderr, "\n");
  }

  void ov_fork() {
    if (!s_ov) return;
    CK(cudaEventRecord(ev_ov_fork, s));
    CK(cudaStreamWaitEvent(s_ov, ev_ov_fork, 0));
    joint_fork_mark<<<1, 32, 0, s_ov>>>();
    CK(cudaGetLastError());
    ov_pending = true;
  }
  void ov_join() {
    if (!ov_pending) return;
    CK(cudaEventRecord(ev_ov_join, s_ov));
    CK(cudaStreamWaitEvent(s, ev_ov_join, 0));
    ov_pending = false;
  }

  void dgemv_on(const void* x, long long ldx, int rows, int k, const void* w, const float* rs, int n, void* y,
                long long ldy, int out_f32, cudaStream_t stream, bool concurrent = false) {
    if (const auto it = d.w4.find(w); it != d.w4.end()) {
      // gemv4.cu uses g_ws4/g_cnt4, disjoint from target gemv.cu's g_ws/g_cnt -> safe concurrently.
      CK(mirage_glm53_w4a16_gemv(x, ldx, rows, k, it->second.q, it->second.sb, it->second.g, n, y, ldy, out_f32,
                                 stream));
      return;
    }
    // Under FP8/BF16 draft (DRAFT_FP4=0) concurrent with target layers on `s`, use nosplit (splits=1) so we never
    // touch gemv.cu's shared global g_ws/g_cnt workspace concurrently.
    if (d.fp8) {
      if (concurrent) CK(mirage_glm53_w8a16_gemv_nosplit(x, ldx, rows, k, w, rs, 0.0f, n, y, ldy, out_f32, stream));
      else CK(mirage_glm53_w8a16_gemv(x, ldx, rows, k, w, rs, 0.0f, n, y, ldy, out_f32, stream));
    } else {
      if (concurrent) CK(mirage_glm53_bf16_gemv_nosplit(x, ldx, rows, k, w, n, y, ldy, out_f32, stream));
      else CK(mirage_glm53_bf16_gemv(x, ldx, rows, k, w, n, y, ldy, out_f32, stream));
    }
  }
  void dgemv(const void* x, long long ldx, int rows, int k, const void* w, const float* rs, int n, void* y,
             long long ldy, int out_f32) {
    dgemv_on(x, ldx, rows, k, w, rs, n, y, ldy, out_f32, s, false);
  }

  // The context K / V of this step's R rows (positions state[1] + r) from the captured target features; rows a
  // verify later rejects sit at positions the next draft block overwrites before reading.
  void draft_ctx(int R) { draft_ctx_at(d.X, R); }
  void draft_ctx_at_on(void* X, int R, cudaStream_t stream, bool concurrent) {
    const int H = c.H, nt = static_cast<int>(d.target_layers.size());
    dgemv_on(X, static_cast<long long>(nt) * H, R, nt * H, d.fc, d.fc_rs, H, d.c_raw, H, 0, stream, concurrent);
    CK(mirage_glm53_rmsnorm1(d.c_raw, nullptr, d.hidden_norm, R, H, d.eps, d.ctx, stream));
    dgemv_on(d.ctx, H, R, H, d.ctx_kv, d.ctx_kv_rs, d.layers * 512, d.kvraw, d.layers * 512, 0, stream, concurrent);
    CK(mirage_glm53_ctx_kv_write(d.kvraw, R, d.layers, d.k_norms, state, d.eps, d.theta, Draft::kRing, d.kring,
                                 d.vring, stream));
  }
  // Write the drafter's K / V ring for R rows at positions state[1] .. from the aux captures in `X` ([R][nt][H]).
  // The serving grouped prefill passes a per-sub-span slice of c_dX; the span step passes d.X.
  void draft_ctx_at(void* X, int R) { draft_ctx_at_on(X, R, s, false); }

  void draft_reduce(void* out, int B) {  // row-parallel output: FP32 partials -> rank-order sum -> BF16
#ifdef MIRAGE_HAVE_RDMA_FABRIC
    if (rg_fab) {
      if (!rg_fab->allreduce_f32_to_bf16(d.part, out, static_cast<size_t>(B) * c.H, s))
        throw std::runtime_error("rdma fabric draft_reduce: " + rg_fab->failure());
      return;
    }
#endif
    allgather_f32(d.part, d.gath, static_cast<size_t>(B) * c.H);
    CK(mirage_glm53_sum_gathered(d.gath, world, static_cast<long long>(B) * c.H, out, s));
  }

  // The draft block [tok[0], mask x (B - 1)] at positions state[1] .. + B - 1 -> drafts tok[1 .. B - 1].
  void draft_forward(int B, int* tok) {
    const int H = c.H, qw = d.qh * 128, qkvw = (d.qh + 2 * d.kh) * 128;
    CK(mirage_glm53_draft_embed(embed, tok, d.mask, B, H, d.h, s));
    for (int l = 0; l < d.layers; ++l) {
      const DraftLayer& x = d.L[l];
      if (l == 0) {
        CK(cudaMemcpyAsync(d.res, d.h, static_cast<size_t>(B) * H * 2, cudaMemcpyDeviceToDevice, s));
        CK(mirage_glm53_rmsnorm1(d.h, nullptr, x.in_ln, B, H, d.eps, d.x, s));
      } else {
        CK(mirage_glm53_rmsnorm1(d.h, d.res, x.in_ln, B, H, d.eps, d.x, s));
      }
      dgemv(d.x, H, B, H, x.attn_kp, x.attn_kp_rs, 1024, d.kc, 1024, 0);
      CK(mirage_glm53_gconv(d.x, B, H, d.kc, 0, x.attn_base, d.x2, s));
      dgemv(d.x2, H, B, H, x.qkv, x.qkv_rs, qkvw, d.qkv, qkvw, 0);
      CK(mirage_glm53_qk_norm_rope(d.qkv, B, d.qh, d.kh, x.q_norm, static_cast<char*>(d.k_norms) + l * 256, state,
                                   d.eps, d.theta, Draft::kRing, l, d.q, d.kring, d.vring, s));
      CK(mirage_glm53_draft_attn(d.q, B, d.qh, d.kh, state, d.window, Draft::kRing, l, d.kring, d.vring,
                                 d.attn_scratch, d.o, s));
      dgemv(d.o, qw, B, qw, x.o, x.o_rs, H, d.part, H, 1);
      draft_reduce(d.a, B);
      CK(mirage_glm53_gconv(d.a, B, H, d.kc, 1, x.attn_base, d.h, s));
      CK(mirage_glm53_rmsnorm1(d.h, d.res, x.post_ln, B, H, d.eps, d.x, s));
      dgemv(d.x, H, B, H, x.mlp_kp, x.mlp_kp_rs, 1024, d.kc, 1024, 0);
      CK(mirage_glm53_gconv(d.x, B, H, d.kc, 0, x.mlp_base, d.x2, s));
      dgemv(d.x2, H, B, H, x.gate_up, x.gate_up_rs, 2 * d.inter, d.gu, 2 * d.inter, 0);
      CK(mirage_glm53_silu_mul(d.gu, B, d.inter, d.sb, s));
      dgemv(d.sb, d.inter, B, d.inter, x.down, x.down_rs, H, d.part, H, 1);
      draft_reduce(d.m, B);
      CK(mirage_glm53_gconv(d.m, B, H, d.kc, 1, x.mlp_base, d.h, s));
    }
    CK(mirage_glm53_rmsnorm1(d.h, d.res, d.norm, B, H, d.eps, d.y, s));
    const int vr = c.vocab / world;
    const void* y1 = static_cast<const char*>(d.y) + static_cast<size_t>(H) * 2;  // rows 1 .. B - 1
    if (const auto it = d.w4.find(d.lm8); d.lm8 && it != d.w4.end())
      CK(mirage_glm53_w4a16_gemv(y1, H, B - 1, H, it->second.q, it->second.sb, it->second.g, vr, d.lg, vr, 1, s));
    else if (d.lm8) CK(mirage_glm53_w8a16_gemv(y1, H, B - 1, H, d.lm8, d.lm8_rs, 0.0f, vr, d.lg, vr, 1, s));
    else CK(mirage_glm53_bf16_gemv(y1, H, B - 1, H, lm_head, vr, d.lg, vr, 1, s));
    CK(mirage_glm53_cand_topk(d.lg, B - 1, vr, rank * vr, d.cl, s));
#ifdef MIRAGE_HAVE_RDMA_FABRIC
    if (rg_fab) {
      const size_t cb = static_cast<size_t>(B - 1) * mirage_glm53_cand_record_floats() * sizeof(float);
      if (!rg_fab->gather_begin(d.cl, d.cg, cb, s))
        throw std::runtime_error("rdma fabric cand begin: " + rg_fab->failure());
      dgemv(y1, H, B - 1, H, d.sel_proj, d.sel_proj_rs, 256, d.hp, 256, 0);
      if (!rg_fab->gather_end(d.cl, d.cg, cb, s))
        throw std::runtime_error("rdma fabric cand end: " + rg_fab->failure());
      CK(mirage_glm53_cand_merge(d.cg, world, B - 1, d.U, d.cand, d.lse, s));
    } else
#endif
    {
      allgather_f32(d.cl, d.cg, static_cast<size_t>(B - 1) * mirage_glm53_cand_record_floats());
      CK(mirage_glm53_cand_merge(d.cg, world, B - 1, d.U, d.cand, d.lse, s));
      dgemv(y1, H, B - 1, H, d.sel_proj, d.sel_proj_rs, 256, d.hp, 256, 0);
    }
    CK(mirage_glm53_selector_walk(d.hp, d.U, d.cand, d.sel_pred, d.sel_succ, B - 1, tok, d.lse, vtau, conf_mode,
                                  vtau > 0.0f ? vlimit : nullptr, draft_log ? dlog : nullptr, vstats, s));
  }

  void l2_fork(std::initializer_list<std::pair<const void*, size_t>> ranges) {
    if (!s2) return;
    const void* p[6];
    unsigned long long n[6];
    int k = 0;
    for (const auto& r : ranges)
      if (k < 6 && r.first && r.second) { p[k] = r.first; n[k] = r.second; ++k; }
    if (k == 0) return;
    CK(cudaEventRecord(pf_fork, s));
    CK(cudaStreamWaitEvent(s2, pf_fork, 0));
    CK(mirage_glm53_l2_prefetch(p, n, k, s2));
    pf_pending = true;
  }
  void l2_join() {  // before the end of a captured body: the branch rejoins the main stream
    if (!pf_pending) return;
    CK(cudaEventRecord(pf_join, s2));
    CK(cudaStreamWaitEvent(s, pf_join, 0));
    pf_pending = false;
  }
  // What the FFN of layer l reads first (during the attention output's gather) and what the attention of layer l reads
  // first (during the previous FFN output's gather): the mHC matrix, then the router and the shared expert's gate / up
  // (its slot runs first), or the first 5 MB of the input projection.
  void prefetch_ffn(const Layer& l) {
    const size_t fn = static_cast<size_t>(24) * 4 * c.H * 2, I = c.i_moe, H = c.H, E = c.experts;
    if (l.dense) {
      l2_fork({{l.hc_ffn_fn, fn}, {l.gate_up, 5u << 20}});
    } else if (nvfp4) {
      l2_fork({{l.hc_ffn_fn, fn}, {l.router, E * H * 2}, {static_cast<const char*>(l.q_gu) + E * I * H, I * H},
               {static_cast<const char*>(l.s_gu) + E * I * H / 8, I * H / 8}});
    } else {
      l2_fork({{l.hc_ffn_fn, fn}, {l.router, E * H * 2}, {l.sh_gu, 2 * I * H}});
    }
  }
  void prefetch_attn(const Layer& l) {
    const size_t fn = static_cast<size_t>(24) * 4 * c.H * 2;
    l2_fork({{l.hc_attn_fn, fn}, {l.kda ? l.qkv : l.q_a, 5u << 20}});
  }

  // The tensor-parallel reduction: all-gather the FP32 partials (3 ring steps instead of the all-reduce's 6); the
  // mHC post kernel sums them in rank order, so every rank and every row count computes the same value.
  // Every all-gather of the step: the one-hop RDMA gather when it runs, else NCCL (the same bytes either way).
  void allgather_f32(const float* in, float* out, size_t count) {
#ifdef MIRAGE_HAVE_RDMA_GATHER
#ifdef MIRAGE_HAVE_RDMA_FABRIC
    if (rg_fab) {
      if (!rg_fab->gather(in, out, count * sizeof(float), s))
        throw std::runtime_error("rdma fabric gather: " + rg_fab->failure());
      return;
    }
#endif
    if (rg) {
      if (!rg->gather(in, out, count * sizeof(float), s)) throw std::runtime_error("rdma gather: " + rg->failure());
      return;
    }
#endif
    NK(ncclAllGather(in, out, count, ncclFloat, comm, s));
  }
  void gather_partials_joint(const SlotState* const* sl, const int* gather_rows_p) {
    constexpr int R = glm53_joint::kJointRows, W = glm53_joint::kBankRows;
#ifdef MIRAGE_HAVE_RDMA_GATHER
    if (joint_gather2 && vtau > 0.0f) {
      const size_t row = static_cast<size_t>(c.H) * sizeof(float);
#ifdef MIRAGE_HAVE_RDMA_FABRIC
      if (rg_fab) {
        if (!rg_fab->gather_rows2(partial, gathered, R * row, row, sl[0]->vlimit, sl[1]->vlimit, W, s))
          throw std::runtime_error("rdma fabric gather_rows2: " + rg_fab->failure());
        return;
      }
#endif
      if (rg) {
        if (!rg->gather_rows2(partial, gathered, R * row, row, sl[0]->vlimit, sl[1]->vlimit, W, s))
          throw std::runtime_error("rdma gather: " + rg->failure());
        return;
      }
    }
#endif
    static_cast<void>(sl);
    static_cast<void>(W);
    gather_partials(R, gather_rows_p);
  }
  void gather_partials(int R, const int* active = nullptr) {
#ifdef MIRAGE_HAVE_RDMA_GATHER
    if (active) {
      const size_t row = static_cast<size_t>(c.H) * sizeof(float);
#ifdef MIRAGE_HAVE_RDMA_FABRIC
      if (rg_fab) {
        if (!rg_fab->gather_rows(partial, gathered, R * row, row, active, s))
          throw std::runtime_error("rdma fabric gather_rows: " + rg_fab->failure());
        return;
      }
#endif
      if (rg) {
        if (!rg->gather_rows(partial, gathered, R * row, row, active, s))
          throw std::runtime_error("rdma gather: " + rg->failure());
        return;
      }
    }
#endif
    allgather_f32(partial, gathered, static_cast<size_t>(R) * c.H);
  }
  // Fused decode TP gather + exact rank-order FP32 sum + mHC post-block (eliminates own-copy & gathered bounce).
  // When `already_staged == true`, the preceding producer (o_proj / moe_down_rows) already wrote `send_ring[slot]`
  // and rang `doorbell` after `rg_fab->begin_fused(s)` (Phase B fused producer+stage).
  void gather_mhc_post(const void* res, const float* post_p, const float* comb_p, int R, void* out,
                       const int* active, bool already_staged = false) {
#ifdef MIRAGE_HAVE_RDMA_FABRIC
    if (rg_fab) {
      if (!already_staged) {
        const size_t row = static_cast<size_t>(c.H) * sizeof(float);
        if (!rg_fab->gather_rows_begin_no_own(partial, static_cast<size_t>(R) * row, row, active, s))
          throw std::runtime_error("rdma fabric mhc stage: " + rg_fab->failure());
      }
      const auto v = rg_fab->dev_view();
      CK(mirage_glm53_mhc_post_rdma(
          partial, v.recv_ring, reinterpret_cast<const unsigned long long*>(v.flags),
          reinterpret_cast<const unsigned long long*>(v.seq),
          reinterpret_cast<const unsigned long long*>(v.abort_word), static_cast<int>(v.rank),
          static_cast<int>(v.slots), static_cast<unsigned long long>(v.max_bytes), res, post_p, comb_p, R, c.H, out,
          active, nullptr, 0, s));
      if (!rg_fab->end_fused(s)) throw std::runtime_error("rdma fabric mhc end: " + rg_fab->failure());
      return;
    }
#endif
    static_cast<void>(already_staged);
    gather_partials(R, active);
    CK(mirage_glm53_mhc_post_gathered(gathered, world, res, post_p, comb_p, R, c.H, out, active, s));
  }
  void gather_mhc_post_joint(const SlotState* const* sl, const void* res, const float* post_p, const float* comb_p,
                             int R, void* out, const int* gather_rows_p, bool already_staged = false) {
    constexpr int W = glm53_joint::kBankRows;
#ifdef MIRAGE_HAVE_RDMA_FABRIC
    if (rg_fab) {
      const size_t row = static_cast<size_t>(c.H) * sizeof(float);
      const bool use_rows2 = joint_gather2 && vtau > 0.0f;
      if (!already_staged) {
        if (use_rows2) {
          if (!rg_fab->gather_rows2_begin_no_own(partial, static_cast<size_t>(R) * row, row, sl[0]->vlimit,
                                                 sl[1]->vlimit, W, s))
            throw std::runtime_error("rdma fabric joint mhc stage: " + rg_fab->failure());
        } else {
          if (!rg_fab->gather_rows_begin_no_own(partial, static_cast<size_t>(R) * row, row, gather_rows_p, s))
            throw std::runtime_error("rdma fabric joint mhc stage: " + rg_fab->failure());
        }
      }
      const auto v = rg_fab->dev_view();
      CK(mirage_glm53_mhc_post_rdma(
          partial, v.recv_ring, reinterpret_cast<const unsigned long long*>(v.flags),
          reinterpret_cast<const unsigned long long*>(v.seq),
          reinterpret_cast<const unsigned long long*>(v.abort_word), static_cast<int>(v.rank),
          static_cast<int>(v.slots), static_cast<unsigned long long>(v.max_bytes), res, post_p, comb_p, R, c.H, out,
          use_rows2 ? sl[0]->vlimit : gather_rows_p, use_rows2 ? sl[1]->vlimit : nullptr, use_rows2 ? W : 0, s));
      if (!rg_fab->end_fused(s)) throw std::runtime_error("rdma fabric joint mhc end: " + rg_fab->failure());
      return;
    }
#endif
    static_cast<void>(already_staged);
    gather_partials_joint(sl, gather_rows_p);
    CK(mirage_glm53_mhc_post_gathered(gathered, world, res, post_p, comb_p, R, c.H, out, gather_rows_p, s));
  }

  // Memory M1 (docs/plans/glm-memory.md section 2.3): a DSA layer's indexer entries of R rows at positions state[1] ..
  // on slot st, then the pool keys those rows complete -- the only place either is written. Switch off: today's pair,
  // argument for argument (st.packed / st.pool_keys are what bind() put in l.packed / l.pool_keys, so every captured
  // graph is today's node for node). IDX_RING=1: the ring pair (entry_ring.cu) on this layer's rows and tags of st's
  // ring and st's error record.
  void index_entries(const SlotState& st, const Layer& l, const void* key, const void* gate, int R, const int* pos,
                     cudaStream_t stream) const {
    const size_t di = static_cast<size_t>(l.dsa_index);
    if (!idx_ring) {
      CK(mirage_glm53_indexer_entry_rows(key, gate, R, pos, st.packed[di], stream));
      CK(mirage_glm53_pool_key_rows(st.packed[di], l.idx_ape, R, pos, st.pool_keys[di], stream));
      return;
    }
    namespace er = glm53_entry_ring;
    void* ring = static_cast<char*>(st.ering) + di * er::layer_bytes(er::kEntryRingRows);
    int* tags = st.ering_tags + di * er::kEntryRingRows;
    CK(mirage_glm53_indexer_entry_ring_rows(key, gate, R, pos, ring, tags, er::kEntryRingRows, stream));
    CK(mirage_glm53_pool_key_ring_rows(ring, l.idx_ape, R, pos, st.pool_keys[di], tags, er::kEntryRingRows,
                                       st.ering_err, l.dsa_index, stream));
  }

  // ain (nullable): the R rows' normed input (fast prefill phase 2a's chunk-wide pre-block output); default a_in
  void attention(const Layer& l, int R, bool verify, const void* ain = nullptr, bool fuse_rdma = false,
                 bool use_pend = true) {
    const int H = c.H;
    const void* a_in = ain ? ain : this->a_in;  // shadows the member: every read below takes these rows
    const int* active = verify && vtau > 0.0f ? vlimit : nullptr;  // rows past the drafter's cutoff: skipped
    auto launch_o_proj = [&](const void* in_p, int in_k) {
#ifdef MIRAGE_HAVE_RDMA_FABRIC
      if (fuse_rdma && rg_fab) {
        if (!rg_fab->begin_fused(s)) throw std::runtime_error("rdma fabric o_proj begin: " + rg_fab->failure());
        const auto v = rg_fab->dev_view();
        CK(mirage_glm53_w8a16_gemv_rdma_stage(
            in_p, in_k, R, in_k, l.o_proj, nullptr, l.o_s, H, partial, H, v.send_ring,
            reinterpret_cast<unsigned long long*>(v.sizes), reinterpret_cast<unsigned long long*>(v.doorbell),
            reinterpret_cast<const unsigned long long*>(v.sent), reinterpret_cast<unsigned long long*>(v.seq_mut),
            reinterpret_cast<const unsigned long long*>(v.abort_word), v.staged, v.slots,
            static_cast<unsigned long long>(v.max_bytes), active, s));
        return;
      }
#endif
      static_cast<void>(fuse_rdma);
      CK(mirage_glm53_w8a16_gemv(in_p, in_k, R, in_k, l.o_proj, nullptr, l.o_s, H, partial, H, 1, s));
    };
    if (l.kda) {
      const int n = c.kh * c.kd;  // 2048 channels per q / k / v
      // this step's inputs go to the layer's "new" rows; the pending rows (accepted, not yet in the states) replay
      bf16 *raw_p = kda_rows<bf16>(kda_raw, l.kda_index, 0, 3 * n), *raw_n = kda_rows<bf16>(kda_raw, l.kda_index, 1, 3 * n);
      bf16 *f_p = kda_rows<bf16>(kda_f, l.kda_index, 0, n), *f_n = kda_rows<bf16>(kda_f, l.kda_index, 1, n);
      bf16 *b_p = kda_rows<bf16>(kda_b, l.kda_index, 0, c.kh), *b_n = kda_rows<bf16>(kda_b, l.kda_index, 1, c.kh);
      const int commit_all = verify ? 0 : 1;
      // the FP8 consumers of a_in in one launch: qkv, b_proj, g_a (-> tmp3)
      const mirage_glm53_gemv_seg in8[3] = {{l.qkv, l.qkv_rs, 0.0f, 3 * n, raw_n, 3 * n, 0},
                                            {l.b_proj, nullptr, l.b_s, c.kh, b_n, c.kh, 0},
                                            {l.g_a, nullptr, l.g_a_s, 128, tmp3, 128, 0}};
      CK(mirage_glm53_w8a16_gemv_multi(a_in, H, R, H, in8, 3, s));
      CK(mirage_glm53_bf16_gemv(a_in, H, R, H, l.f_a, 128, tmp2, 128, 0, s));
      const int* np_ptr = use_pend ? n_pend : nullptr;
      CK(mirage_glm53_kda_conv_span(raw_p, raw_n, np_ptr, R, 3 * n, l.conv_state, l.conv, conv_out, commit_all, active,
                                    s));
      CK(mirage_glm53_bf16_gemv(tmp2, 128, R, 128, l.f_b, n, f_n, n, 0, s));
      CK(mirage_glm53_kda_recurrent_span(conv_out, 3 * n, c.kh, f_p, f_n, n, b_p, b_n, c.kh, l.dt_bias, l.a_log,
                                         c.lower, l.rec_state, core, n, np_ptr, R, commit_all, active, s));
      CK(mirage_glm53_w8a16_gemv(tmp3, 128, R, 128, l.g_b, nullptr, l.g_b_s, n, tmp5, n, 0, s));
      CK(mirage_glm53_gated_rmsnorm_rows(core, tmp5, l.o_norm, c.rms_eps, normed, c.kh, R, s));
      launch_o_proj(normed, n);
      return;
    }
    // DSA: q / latent, the replicated indexer, sparse NoPE MLA over each row's selected tokens
    // the FP8 consumers of a_in in one launch: q_a (-> tmp0), kv_a (-> tmp2), wproj (-> tmp5), wk (-> kbuf)
    const mirage_glm53_gemv_seg in8[4] = {{l.q_a, nullptr, l.q_a_s, c.q_lora, tmp0, c.q_lora, 0},
                                          {l.kv_a, nullptr, l.kv_a_s, c.kv_lora, tmp2, c.kv_lora, 0},
                                          {l.wproj, nullptr, l.wproj_s, 32, tmp5, 32, 0},
                                          {l.wk, nullptr, l.wk_s, 128, kbuf, 128, 0}};
    CK(mirage_glm53_w8a16_gemv_multi(a_in, H, R, H, in8, 4, s));
    CK(mirage_glm53_rmsnorm(tmp0, c.q_lora, l.q_a_ln, R, c.q_lora, c.rms_eps, tmp1, c.q_lora, s));  // qr
    // the consumers of qr: q_b (-> q_bf), the indexer's wq_b (-> tmp4)
    const mirage_glm53_gemv_seg qr8[2] = {{l.q_b, nullptr, l.q_b_s, c.mla_h * 256, q_bf, c.mla_h * 256, 0},
                                          {l.wq_b, nullptr, l.wq_b_s, 32 * 128, tmp4, 32 * 128, 0}};
    CK(mirage_glm53_w8a16_gemv_multi(tmp1, c.q_lora, R, c.q_lora, qr8, 2, s));
    CK(mirage_glm53_rmsnorm(tmp2, c.kv_lora, l.kv_a_ln, R, c.kv_lora, c.rms_eps, tmp3, c.kv_lora, s));
    CK(mirage_glm53_write_at_pos_rows(tmp3, R, c.kv_lora, state, l.latent, c.kv_lora, s));
    CK(mirage_glm53_layernorm(kbuf, 128, l.k_norm_w, l.k_norm_b, R, 128, 1e-6f, tmp3, 128, s));
    CK(mirage_glm53_bf16_gemv(a_in, H, R, H, l.idx_gate, 128, tmp0, 128, 0, s));
    index_entries(slots.at(static_cast<size_t>(bound)), l, tmp3, tmp0, R, state, s);
    if (verify ? idx_exact_decode : idx_exact_prefill)
      CK(mirage_glm53_indexer_select_rows_exact(tmp4, tmp5, l.pool_keys, state, R, max_tokens / 4, c.idx_topk, idx_scores,
                                                topk, active, idx_ws, s));
    else
      CK(mirage_glm53_indexer_select_rows(tmp4, tmp5, l.pool_keys, state, R, max_tokens / 4, c.idx_topk, idx_scores,
                                          topk, active, s));
    CK(mirage_glm53_sparse_mla_rows(q_bf, R, c.mla_h, l.kv_b16, 0, l.latent, topk, c.idx_topk + 3, mla_scratch, att,
                                    active, s));
    launch_o_proj(att, c.mla_h * 256);
  }

  void ffn(const Layer& l, int R, const int* active, bool fuse_rdma = false) {
    if (l.dense) {  // the dense FFN as the fixed one-slot table (the shared slot, weight 1 for every row)
#ifdef MIRAGE_HAVE_RDMA_FABRIC
      if (fuse_rdma && rg_fab) {
        if (!rg_fab->begin_fused(s)) throw std::runtime_error("rdma fabric dense begin: " + rg_fab->failure());
        const auto v = rg_fab->dev_view();
        CK(mirage_glm53_moe_rows_rdma_stage(
            f_in, R, 1, dense_slot_expert, dense_slot_w, dense_nslots, nullptr, nullptr, nullptr, 1, c.i_dense, c.H,
            l.gate_up, l.down, l.sh_scales, 0, c.limit, hq, partial, v.send_ring,
            reinterpret_cast<unsigned long long*>(v.sizes), reinterpret_cast<unsigned long long*>(v.doorbell),
            reinterpret_cast<const unsigned long long*>(v.sent), reinterpret_cast<unsigned long long*>(v.seq_mut),
            reinterpret_cast<const unsigned long long*>(v.abort_word), v.staged, v.slots,
            static_cast<unsigned long long>(v.max_bytes), active, s));
        return;
      }
#endif
      CK(mirage_glm53_moe_rows(f_in, R, 1, dense_slot_expert, dense_slot_w, dense_nslots, nullptr, nullptr, nullptr, 1,
                               c.i_dense, c.H, l.gate_up, l.down, l.sh_scales, 0, c.limit, hq, partial, s));
      return;
    }
    CK(mirage_glm53_bf16_gemv(f_in, c.H, R, c.H, l.router, c.experts, router_logits, c.experts, 1, s));
    CK(mirage_glm53_router_union(router_logits, l.router_bias, R, c.experts, c.top_k, c.scale, idx, wt, slot_expert,
                                 slot_w, nslots, active, s));
    if (nvfp4) {
      CK(mirage_glm53_moe_rows_fp4(f_in, R, std::min(R * c.top_k, c.experts) + 1, slot_expert, slot_w, nslots, l.q_gu,
                                   l.s_gu, l.q_dn, l.s_dn, l.gs4, c.experts, c.i_moe, c.H, c.limit, h16, partial, s));
      return;
    }
#ifdef MIRAGE_HAVE_RDMA_FABRIC
    if (fuse_rdma && rg_fab) {
      if (!rg_fab->begin_fused(s)) throw std::runtime_error("rdma fabric moe begin: " + rg_fab->failure());
      const auto v = rg_fab->dev_view();
      CK(mirage_glm53_moe_rows_rdma_stage(
          f_in, R, std::min(R * c.top_k, c.experts) + 1, slot_expert, slot_w, nslots, l.ex_gu, l.ex_dn, l.ex_scales,
          c.experts, c.i_moe, c.H, l.sh_gu, l.sh_dn, l.sh_scales, collapse ? 1 : 0, c.limit, hq, partial, v.send_ring,
          reinterpret_cast<unsigned long long*>(v.sizes), reinterpret_cast<unsigned long long*>(v.doorbell),
          reinterpret_cast<const unsigned long long*>(v.sent), reinterpret_cast<unsigned long long*>(v.seq_mut),
          reinterpret_cast<const unsigned long long*>(v.abort_word), v.staged, v.slots,
          static_cast<unsigned long long>(v.max_bytes), active, s));
      return;
    }
#endif
    static_cast<void>(fuse_rdma);
    CK(mirage_glm53_moe_rows(f_in, R, std::min(R * c.top_k, c.experts) + 1, slot_expert, slot_w, nslots, l.ex_gu,
                             l.ex_dn, l.ex_scales, c.experts, c.i_moe, c.H, l.sh_gu, l.sh_dn, l.sh_scales,
                             collapse ? 1 : 0, c.limit, hq, partial, s));
  }

  // ---------------------------------------------------------------------------- sampling (phase 1a, variant A)
  void alloc_sampling(int rows) {
    namespace sc = glm53_sample;
    const size_t V = c.vocab, vr = V / world;
    if (rows < 1 || rows > kRows || sc::chunks(rows) > sc::kMaxChunks)
      throw std::runtime_error("sampling: verify width out of range");
    smp_rows = rows;  // smp_tmpl: a slot's (alloc_slots); everything here is shared scratch
    smp_params = zeros(kRows * sizeof(m7::SamplerParams));
    smp_cnt = static_cast<int*>(zeros(sc::kMaxChunks * 4));
    smp_g = static_cast<float*>(zeros(static_cast<size_t>(world) * sc::kChunkRows * vr * 4));
    smp_full = static_cast<float*>(zeros(static_cast<size_t>(rows) * V * 4));
    smp_tok = static_cast<long long*>(zeros(kRows * 8));
    smp_ws = zeros(mirage_deepseek_v4_sampler_workspace_bytes(static_cast<int>(V)));  // cudaMalloc: 256-aligned
    smp_stage = static_cast<float*>(zeros(vr * 4));
    smp_row = static_cast<float*>(zeros(V * 4));
    smp_p1 = zeros(sizeof(m7::SamplerParams));
    smp_t1 = static_cast<long long*>(zeros(8));
    smp_srow = static_cast<int*>(zeros(4));
    smp_dig = static_cast<float*>(zeros(2 * 4));
    smp_digs = static_cast<float*>(zeros(static_cast<size_t>(world) * 2 * 4));
    smp_chk = static_cast<int*>(zeros(2 * 4));
    {
      const char* v = std::getenv("MIRAGE_GLM53_M7B_SAMPLE");
      m7b_sample = !(v && v[0] == '0') && world >= 2;
      if (m7b_sample) {
        smp_m7b_blk_bytes = mirage_deepseek_v4_sampler_tp_block_bytes(world);
        smp_m7b_ws_stride = (mirage_deepseek_v4_sampler_tp_workspace_bytes(static_cast<int>(vr)) + 255ULL) & ~size_t(255);
        smp_m7b_logits = static_cast<float*>(zeros((64 + vr) * sizeof(float)));
        smp_m7b_ws = zeros(static_cast<size_t>(rows) * smp_m7b_ws_stride);
        smp_m7b_send = zeros(static_cast<size_t>(rows) * smp_m7b_blk_bytes);
        smp_m7b_recv = zeros(static_cast<size_t>(world) * rows * smp_m7b_blk_bytes);
        smp_m7b_recv_t = zeros(static_cast<size_t>(rows) * world * smp_m7b_blk_bytes);
        smp_m7b_dec = zeros(static_cast<size_t>(rows) * sizeof(m7::SamplerDecision));
        smp_m7b_slot = static_cast<long long*>(zeros(sizeof(long long)));
        smp_m7b_rslots = static_cast<long long*>(zeros(static_cast<size_t>(world) * sizeof(long long)));
        smp_m7b_dev_status = static_cast<int*>(zeros((1 + kRows) * sizeof(int)));
        CK(cudaMallocHost(&smp_m7b_host_status, (1 + kRows) * sizeof(int)));
        std::memset(smp_m7b_host_status, 0, (1 + kRows) * sizeof(int));
      }
    }
    smp_on = true;
    CK(cudaDeviceSynchronize());
    std::fprintf(stderr, "[r%d] sampling: %s, %d-row verify in %d gather chunk(s)%s\n", rank,
                 m7b_sample ? "M7b candidate-exchange (kOpVerifyS, variant A fallback)" : "full-row exchange (variant A)",
                 rows, sc::chunks(rows), smp_check ? ", lockstep digest check ON" : "");
  }
  void set_sampling_params(const m7::SamplerParams& p) {  // eager (batch); serving uploads in run_cmd
    CK(cudaMemcpyAsync(smp_tmpl, &p, sizeof p, cudaMemcpyHostToDevice, s));
  }
  // The lockstep digest (MIRAGE_GLM53_SAMPLE_CHECK=1): every rank hashes the decision state, an all-gather brings the
  // four hashes to every rank, and a kernel counts mismatches against rank 0's (smp_chk).
  void sample_digest(const int* tok, int ntok, const long long* row_tok, int nrow_max, const int* active) {
    if (!smp_check) return;
    CK(mirage_glm53_sample_digest(state, n_pend, tok, ntok, row_tok, nrow_max, active, smp_dig, s));
    allgather_f32(smp_dig, smp_digs, 2);
    CK(mirage_glm53_sample_digest_check(smp_digs, world, smp_chk, s));
  }
  // The sampled verify after the logits (design §3.3, F1-F5): per-row parameters, the full-row exchange in chunks of
  // at most 6 rows (the ring's 1 MiB slot; under the cutoff only the verifying rows move), the full rows assembled in
  // rank order, one M7 draw per row at position state[1] + r + 1, then the acceptance walk. Rows past the cutoff draw
  // in greedy mode from stale bytes and are never read.
  void sample_verify(int R, const int* active) {
    namespace sc = glm53_sample;
    if (!smp_on || R > smp_rows) throw std::runtime_error("sampling: buffers not allocated for this verify width");
    const int vr = c.vocab / world, V = c.vocab;
    const size_t row_b = static_cast<size_t>(vr) * sizeof(float);
    CK(mirage_glm53_sample_prep_rows(state, active, R, smp_tmpl, smp_params, smp_cnt, s));
    for (int ch = 0; ch < sc::chunks(R); ++ch) {
      const int r0 = sc::chunk_first(ch), rc = sc::chunk_rows(R, ch);
      const float* src = logits + static_cast<size_t>(r0) * vr;
      bool sized = false;
#ifdef MIRAGE_HAVE_RDMA_GATHER
      if (active) {
#ifdef MIRAGE_HAVE_RDMA_FABRIC
        if (rg_fab) {
          if (!rg_fab->gather_rows(src, smp_g, rc * row_b, row_b, smp_cnt + ch, s))
            throw std::runtime_error("rdma fabric gather (sampled rows): " + rg_fab->failure());
          sized = true;
        } else
#endif
        if (rg) {
          if (!rg->gather_rows(src, smp_g, rc * row_b, row_b, smp_cnt + ch, s))
            throw std::runtime_error("rdma gather (sampled rows): " + rg->failure());
          sized = true;
        }
      }
#endif
      if (!sized) allgather_f32(src, smp_g, static_cast<size_t>(rc) * vr);
      CK(mirage_glm53_sample_assemble(smp_g, world, rc, vr, r0, active ? smp_cnt + ch : nullptr, smp_full, s));
    }
    for (int r = 0; r < R; ++r)
      CKS(mirage_deepseek_v4_sample(smp_full + static_cast<size_t>(r) * V, V,
                                    static_cast<char*>(smp_params) + r * sizeof(m7::SamplerParams), smp_ws, smp_tok + r,
                                    nullptr, s));
    CK(mirage_glm53_advance_verify_sampled(smp_tok, cands, world, R, state, out_argmax, out_lp, state + 8, n_pend,
                                           vstats, active, draft_log ? dlog : nullptr, s));
    sample_digest(state + 8, R, smp_tok, R, active);
  }
  // The one-row tail (design §3.7): draw from logits row *row (nullptr: row 0) at position state[1] (the step or the
  // prefill already advanced state[1] past that row's position) and write it to out_argmax[state[1] - 1]. execS0 (the
  // first token after a sampled prompt) = this alone; exec1s (the non-speculative sampled reference step, batch) =
  // step(1) + this with set_next (the drawn token is the next step's input).
  void sample_tail(const int* row, bool set_next) {
    if (!smp_on) throw std::runtime_error("sampling: buffers not allocated");
    const int vr = c.vocab / world;
    CK(mirage_glm53_sample_stage_row(logits, vr, row, state, smp_tmpl, smp_stage, smp_p1, s));
    allgather_f32(smp_stage, smp_row, static_cast<size_t>(vr));
    CKS(mirage_deepseek_v4_sample(smp_row, c.vocab, smp_p1, smp_ws, smp_t1, nullptr, s));
    CK(mirage_glm53_sample_finish(smp_t1, state, out_argmax, set_next ? 1 : 0, s));
    sample_digest(state, 1, smp_t1, 1, nullptr);
  }
  // Batch multi-run: the KDA conv / recurrent states and the drafter's K / V ring (Serving::snap_copy's layout) after the
  // prompt, so every run of --sample-runs starts from the same committed prefix (the position-indexed caches need no
  // copy: a run rewrites every position past the prefix before reading it, as the serving snapshots rely on).
  size_t prefix_state_bytes() const {
    const size_t conv = static_cast<size_t>(3 * c.kh * c.kd) * 4 * 2, rec = static_cast<size_t>(c.kh) * c.kd * c.kd * 4;
    const size_t ring = d.on ? static_cast<size_t>(d.layers) * Draft::kRing * d.kh * 128 * 2 : 0;
    return static_cast<size_t>(n_kda) * (conv + rec) + 2 * ring + ering_copy_bytes();
  }
  // M1: the bytes of a slot's entries ring that every rewind carries (its rows and tags; 0 without the ring): the
  // partial pool a restored position still has to complete lives only there
  size_t ering_copy_bytes() const {
    return idx_ring ? glm53_entry_ring::entry_ring_copy_bytes(n_dsa, glm53_entry_ring::kEntryRingRows) : 0;
  }
  void prefix_state_copy(char* p, bool save) {
    const size_t conv = static_cast<size_t>(3 * c.kh * c.kd) * 4 * 2, rec = static_cast<size_t>(c.kh) * c.kd * c.kd * 4;
    const size_t ring = d.on ? static_cast<size_t>(d.layers) * Draft::kRing * d.kh * 128 * 2 : 0;
    const auto copy = [&](void* live, size_t bytes) {
      CK(cudaMemcpyAsync(save ? static_cast<void*>(p) : live, save ? live : static_cast<void*>(p), bytes,
                         cudaMemcpyDeviceToDevice, s));
      p += bytes;
    };
    for (const Layer& l : L)
      if (l.kda) {
        copy(l.conv_state, conv);
        copy(l.rec_state, rec);
      }
    if (ring) {
      copy(d.kring, ring);
      copy(d.vring, ring);
    }
    // M1: the bound slot's entries ring (MIRAGE_GLM53_IDX_RING_FAULT=nocarry, the negative control, skips it)
    if (idx_ring && !idx_ring_nocarry) copy(slots.at(static_cast<size_t>(bound)).ering, ering_copy_bytes());
  }

  enum class Sampled { none, full };  // full: variant A (the full-row exchange); M7b uses step_m7b_fwd / step_m7b_tail

  // Helper: last aux capture target layer index (42 on GLM-5.3-Flash; -1 when drafter off).
  int last_aux_layer() const {
    if (!d.on || d.target_layers.empty()) return -1;
    int m = -1;
    for (int tl : d.target_layers) m = std::max(m, tl);
    return m;
  }

  // Decode #2 (M7b candidate-exchange sampled verify, kOpVerifyS = 11):
  // Graph 1 (step_m7b_fwd): target forward (with Decode #1 draft_ctx overlap after L42) + lm_head + cands +
  // M7b local candidate compaction + ONE candidate-block allgather (66 KB vs 1.24 MB!) + M7b merge + extract +
  // D2H copy of (1 + R) status ints into pinned smp_m7b_host_status.
  void step_m7b_fwd(int R) {
    if (!smp_on || !m7b_sample || R > smp_rows)
      throw std::runtime_error("sampling: M7b buffers not allocated for this verify width");
    const int H = c.H, vr = c.vocab / world;
    int* tok = state + 8;
    const int* active = vtau > 0.0f ? vlimit : nullptr;
    const int last_aux = last_aux_layer();
    const bool draft_ov = d.on && draft_overlap && s_ov != nullptr && last_aux >= 0 && last_aux + 1 < c.layers;
    CK(mirage_glm53_embed_rows_media(embed, media_slab, tok, R, H, c.HC, streams, s));
    const bool fuse_attn = fused_stage_want();
    for (int li = 0; li < c.layers; ++li) {
      const Layer& l = L[li];
      const bool fuse_ffn = fuse_attn && (l.dense || !nvfp4);
      CK(mirage_glm53_mhc_pre_norm_rows(streams, R, H, l.hc_attn_fn, l.hc_attn_base, l.hc_attn_scale, c.rms_eps,
                                        c.hc_eps, c.iters, l.in_ln, c.rms_eps, mhc_partials, post, comb, a_in, active,
                                        s));
      attention(l, R, true, nullptr, fuse_attn);
      prefetch_ffn(l);
      gather_mhc_post(streams, post, comb, R, mid, active, fuse_attn);
      CK(mirage_glm53_mhc_pre_norm_rows(mid, R, H, l.hc_ffn_fn, l.hc_ffn_base, l.hc_ffn_scale, c.rms_eps, c.hc_eps,
                                        c.iters, l.post_ln, c.rms_eps, mhc_partials, post2, comb2, f_in, active, s));
      ffn(l, R, active, fuse_ffn);
      if (li + 1 < c.layers) prefetch_attn(L[li + 1]);
      gather_mhc_post(mid, post2, comb2, R, streams, active, fuse_ffn);
      if (dbg_streams)
        CK(cudaMemcpyAsync(boff(dbg_streams, static_cast<size_t>(li) * kRows * c.HC * H * 2), streams,
                           static_cast<size_t>(R) * c.HC * H * 2, cudaMemcpyDeviceToDevice, s));
      if (d.on) {
        for (size_t slot = 0; slot < d.target_layers.size(); ++slot)
          if (d.target_layers[slot] == li)
            CK(mirage_glm53_aux_capture(streams, R, H, d.X, static_cast<long long>(d.target_layers.size()) * H,
                                        static_cast<int>(slot), s));
        if (draft_ov && li == last_aux) {
          ov_fork();
          draft_ctx_at_on(d.X, R, s_ov, /*concurrent=*/true);
        }
      }
    }
    if (d.on && !draft_ov) draft_ctx(R);
    CK(mirage_glm53_hc_mean_rows(streams, R, H, c.HC, fm, s));
    CK(mirage_glm53_rmsnorm(fm, H, final_norm, R, H, c.rms_eps, fin, H, s));
    CK(mirage_glm53_bf16_gemv(fin, H, R, H, lm_head, vr, logits, vr, 1, s));
    CK(mirage_glm53_logits_summary_rows(logits, R, vr, rank * vr, state, teacher, teacher_len, cand, s));
    allgather_f32(cand, cands, static_cast<size_t>(4) * R);
    CK(mirage_glm53_sample_prep_rows(state, active, R, smp_tmpl, smp_params, smp_cnt, s));
    for (int r = 0; r < R; ++r) {
      CK(mirage_glm53_m7b_prep_row(logits, cands, world, R, r, vr, active, smp_m7b_logits, s));
      CKS(mirage_deepseek_v4_sample_tp_local(smp_m7b_logits, 64, vr, rank, world,
                                             static_cast<char*>(smp_params) + r * sizeof(m7::SamplerParams),
                                             static_cast<char*>(smp_m7b_ws) + r * smp_m7b_ws_stride,
                                             static_cast<char*>(smp_m7b_send) + r * smp_m7b_blk_bytes, s));
    }
    allgather_f32(static_cast<const float*>(smp_m7b_send), static_cast<float*>(smp_m7b_recv),
                  static_cast<size_t>(R) * (smp_m7b_blk_bytes / sizeof(float)));
    CK(mirage_glm53_m7b_transpose_blocks(smp_m7b_recv, world, R,
                                         static_cast<int>(smp_m7b_blk_bytes / sizeof(std::uint64_t)), smp_m7b_recv_t,
                                         s));
    for (int r = 0; r < R; ++r) {
      CKS(mirage_deepseek_v4_sample_tp_merge(
          static_cast<char*>(smp_m7b_recv_t) + static_cast<size_t>(r) * world * smp_m7b_blk_bytes, world,
          static_cast<char*>(smp_params) + r * sizeof(m7::SamplerParams),
          static_cast<char*>(smp_m7b_dec) + r * sizeof(m7::SamplerDecision), s));
    }
    CK(mirage_glm53_m7b_extract(smp_m7b_dec, R, active, smp_tok, smp_m7b_dev_status, s));
    ov_join();
    l2_join();
    CK(cudaMemcpyAsync(smp_m7b_host_status, smp_m7b_dev_status, static_cast<size_t>(1 + R) * sizeof(int),
                       cudaMemcpyDeviceToHost, s));
  }

  // Host-side lockstep resolver between step_m7b_fwd and step_m7b_tail: reads identical smp_m7b_host_status on all 4
  // ranks. Common 99%+ case: all active rows resolved (path == 0) -> zero extra work! Rare path == 1 (owner_scan) or
  // path == 2 (full single-row fallback) resolves only those specific rows identically across all 4 ranks.
  void sample_verify_m7b_resolve_host(int R) {
    CK(cudaStreamSynchronize(s));
    const int lim = std::min(R, std::max(1, smp_m7b_host_status[0]));
    const int vr = c.vocab / world, V = c.vocab;
    for (int r = 0; r < lim; ++r) {
      const int path = smp_m7b_host_status[1 + r];
      if (path == 0) continue;
      if (path == 1) {
        char* dec_r = static_cast<char*>(smp_m7b_dec) + r * sizeof(m7::SamplerDecision);
        CKS(mirage_deepseek_v4_sample_tp_scan(dec_r, 64, vr, rank,
                                              static_cast<char*>(smp_m7b_ws) + r * smp_m7b_ws_stride, smp_m7b_slot, s));
        allgather_f32(reinterpret_cast<const float*>(smp_m7b_slot), reinterpret_cast<float*>(smp_m7b_rslots), 2);
        CKS(mirage_deepseek_v4_sample_tp_finish(smp_m7b_rslots, dec_r, s));
        CK(mirage_glm53_m7b_copy_token(dec_r, smp_tok + r, s));
      } else {
        allgather_f32(logits + static_cast<size_t>(r) * vr, smp_row, static_cast<size_t>(vr));
        CKS(mirage_deepseek_v4_sample(smp_row, V, static_cast<char*>(smp_params) + r * sizeof(m7::SamplerParams),
                                      smp_ws, smp_tok + r, nullptr, s));
      }
    }
  }

  // Graph 2 (step_m7b_tail): advance_verify_sampled + optional sample_digest + kda_stash (overlapped with
  // draft_forward when run_draft == true and draft_overlap == true).
  void step_m7b_tail(int R, bool run_draft = true) {
    int* tok = state + 8;
    const int* active = vtau > 0.0f ? vlimit : nullptr;
    CK(mirage_glm53_advance_verify_sampled(smp_tok, cands, world, R, state, out_argmax, out_lp, tok, n_pend, vstats,
                                           active, draft_log ? dlog : nullptr, s));
    sample_digest(tok, R, smp_tok, R, active);
    const int n = c.kh * c.kd;
    const bool stash_ov = draft_overlap && s_ov != nullptr && run_draft && d.on;
    if (stash_ov) {
      ov_fork();
      CK(mirage_glm53_kda_stash(kda_raw, n_kda, kRows, 3 * n, n_pend, s_ov));
      CK(mirage_glm53_kda_stash(kda_f, n_kda, kRows, n, n_pend, s_ov));
      CK(mirage_glm53_kda_stash(kda_b, n_kda, kRows, c.kh, n_pend, s_ov));
      draft_forward(R, tok);
      ov_join();
    } else {
      CK(mirage_glm53_kda_stash(kda_raw, n_kda, kRows, 3 * n, n_pend, s));
      CK(mirage_glm53_kda_stash(kda_f, n_kda, kRows, n, n_pend, s));
      CK(mirage_glm53_kda_stash(kda_b, n_kda, kRows, c.kh, n_pend, s));
      if (run_draft) {
        if (d.on) draft_forward(R, tok);
        else CK(mirage_glm53_oracle_draft(oracle, oracle_len, corrupt, state, R, tok, s));
      }
    }
  }

  // One step of R rows on s (captured once per (R, verify)). verify: rows = the last accepted token + R - 1 drafts;
  // KDA states commit the accepted rows on the next step (pending replay); then the drafter's next drafts (unless
  // run_draft == false for Decode #3 suffix-lookup execV_nodraft, which still keeps draft_ctx synced).
  // sampled == none is the greedy step; Sampled::full replaces greedy acceptance by variant-A full-row sampled verify
  // or appends the one-row sampled tail (R == 1, batch reference).
  void step(int R, bool verify = false, Sampled sampled = Sampled::none, bool run_draft = true) {
    const int H = c.H;
    int* tok = R == 1 ? state : state + 8;
    const int* active = verify && vtau > 0.0f ? vlimit : nullptr;  // the drafter's cutoff of this verify's rows
    const int last_aux = last_aux_layer();
    const bool draft_ov = d.on && draft_overlap && s_ov != nullptr && last_aux >= 0 && last_aux + 1 < c.layers;
    CK(mirage_glm53_embed_rows_media(embed, media_slab, tok, R, H, c.HC, streams, s));
    const bool fuse_attn = fused_stage_want();
    for (int li = 0; li < c.layers; ++li) {
      const Layer& l = L[li];
      const bool fuse_ffn = fuse_attn && (l.dense || !nvfp4);
      CK(mirage_glm53_mhc_pre_norm_rows(streams, R, H, l.hc_attn_fn, l.hc_attn_base, l.hc_attn_scale, c.rms_eps,
                                        c.hc_eps, c.iters, l.in_ln, c.rms_eps, mhc_partials, post, comb, a_in, active,
                                        s));
      attention(l, R, verify, nullptr, fuse_attn);
      prefetch_ffn(l);
      gather_mhc_post(streams, post, comb, R, mid, active, fuse_attn);
      CK(mirage_glm53_mhc_pre_norm_rows(mid, R, H, l.hc_ffn_fn, l.hc_ffn_base, l.hc_ffn_scale, c.rms_eps, c.hc_eps,
                                        c.iters, l.post_ln, c.rms_eps, mhc_partials, post2, comb2, f_in, active, s));
      ffn(l, R, active, fuse_ffn);
      if (li + 1 < c.layers) prefetch_attn(L[li + 1]);
      gather_mhc_post(mid, post2, comb2, R, streams, active, fuse_ffn);
      if (dbg_streams)
        CK(cudaMemcpyAsync(boff(dbg_streams, static_cast<size_t>(li) * kRows * c.HC * H * 2), streams,
                           static_cast<size_t>(R) * c.HC * H * 2, cudaMemcpyDeviceToDevice, s));
      if (d.on) {
        for (size_t slot = 0; slot < d.target_layers.size(); ++slot)
          if (d.target_layers[slot] == li)
            CK(mirage_glm53_aux_capture(streams, R, H, d.X, static_cast<long long>(d.target_layers.size()) * H,
                                        static_cast<int>(slot), s));
        if (draft_ov && li == last_aux) {
          ov_fork();
          draft_ctx_at_on(d.X, R, s_ov, /*concurrent=*/true);
        }
      }
    }
    if (d.on && !draft_ov) draft_ctx(R);  // positions state[1] .. (before the advance moves it)
    CK(mirage_glm53_hc_mean_rows(streams, R, H, c.HC, fm, s));
    CK(mirage_glm53_rmsnorm(fm, H, final_norm, R, H, c.rms_eps, fin, H, s));
    const int vr = c.vocab / world;
    CK(mirage_glm53_bf16_gemv(fin, H, R, H, lm_head, vr, logits, vr, 1, s));
    CK(mirage_glm53_logits_summary_rows(logits, R, vr, rank * vr, state, teacher, teacher_len, cand, s));
    allgather_f32(cand, cands, static_cast<size_t>(4) * R);
    // Join draft_ctx before advance_* mutates state[1] (d.kring/d.vring written at pre-advance positions).
    ov_join();
    if (!verify) {
      CK(mirage_glm53_advance_rows(cands, world, R, state, teacher, teacher_len, out_argmax, out_lp, out_forced, tok,
                                   n_pend, s));
      if (sampled != Sampled::none) {  // the non-speculative sampled reference (batch exec1s): one row, its draw fed
        if (R != 1) throw std::runtime_error("sampling: the one-row reference step has one row");
        sample_tail(nullptr, true);
      }
      l2_join();
      return;
    }
    if (sampled == Sampled::none)
      CK(mirage_glm53_advance_verify(cands, world, R, state, out_argmax, out_lp, tok, n_pend, vstats, active,
                                     draft_log ? dlog : nullptr, s));
    else
      sample_verify(R, active);
    const int n = c.kh * c.kd;
    const bool stash_ov = draft_overlap && s_ov != nullptr && run_draft && d.on;
    if (stash_ov) {
      ov_fork();
      CK(mirage_glm53_kda_stash(kda_raw, n_kda, kRows, 3 * n, n_pend, s_ov));
      CK(mirage_glm53_kda_stash(kda_f, n_kda, kRows, n, n_pend, s_ov));
      CK(mirage_glm53_kda_stash(kda_b, n_kda, kRows, c.kh, n_pend, s_ov));
      draft_forward(R, tok);
      ov_join();
    } else {
      CK(mirage_glm53_kda_stash(kda_raw, n_kda, kRows, 3 * n, n_pend, s));
      CK(mirage_glm53_kda_stash(kda_f, n_kda, kRows, n, n_pend, s));
      CK(mirage_glm53_kda_stash(kda_b, n_kda, kRows, c.kh, n_pend, s));
      if (run_draft) {
        if (d.on) draft_forward(R, tok);  // anchor tok[0] = the bonus token at the new position
        else CK(mirage_glm53_oracle_draft(oracle, oracle_len, corrupt, state, R, tok, s));
      }
    }
    l2_join();
  }

  // ---------------------------------------------------------------------------- the 2-way joint verify (phase 1)
  // One joint verify step (roadmap #3 phase 1, concurrency design §1.5): bank b = rows [8b, 8b + 8) of a 16-row
  // forward = slot b's verify block (its anchor and 7 drafts, state_b + 8), verified exactly as slot b's solo
  // step(8, true) would verify it. Every row-independent kernel runs over the 16 rows; every per-sequence kernel runs
  // once per bank with rows = 8 (solo's templates) at that bank's row offsets, with slot b's state, caches, cutoff,
  // drafter ring and sampling template (the kernel audit: the job's p1/kernel-audit.md). samp[b]: bank b's acceptance
  // is the sampled verify (the pair graph fixes it: no mode flag). Explicit pointers into slots 0 and 1 (no bind):
  // captured once per (samp0, samp1). Needs two slots, the drafter and --verify 8. The solo step above is untouched.
  template <class T>
  static T* boff(T* p, size_t bytes) {  // p advanced by `bytes` (a bank's row offset in a shared buffer)
    return static_cast<T*>(static_cast<void*>(static_cast<char*>(static_cast<void*>(p)) + bytes));
  }
  void alloc_joint() {
    jtok = static_cast<int*>(zeros(glm53_joint::kJointRows * 4));
    jmask = static_cast<int*>(zeros(glm53_joint::kJointRows * 4));
    jrows = static_cast<int*>(zeros(4));
    for (float*& p : jcands) p = static_cast<float*>(zeros(static_cast<size_t>(world) * glm53_joint::kBankRows * 4 * 4));
    const char* ov = std::getenv("MIRAGE_GLM53_JOINT_OVERLAP");
    joint_overlap = !(ov && ov[0] == '0');
    const char* jm = std::getenv("MIRAGE_GLM53_JOINT_MOE");
    joint_moe_bank = jm && std::strcmp(jm, "bank") == 0;
    const char* jg = std::getenv("MIRAGE_GLM53_JOINT_GATHER2");
    joint_gather2 = !(jg && jg[0] == '0');
    const char* jmg = std::getenv("MIRAGE_GLM53_JOINT_MERGE");
    joint_merge = !(jmg && jmg[0] == '0');
    std::fprintf(stderr, "[r%d] joint step: bank overlap %s, routed FFN %s, gathers %s, small launches %s\n", rank,
                 joint_overlap ? "on" : "off", joint_moe_bank ? "per bank" : "one union",
                 joint_gather2 ? "live rows per bank" : "up to bank 1's cutoff", joint_merge ? "merged" : "per bank");
    if (joint_overlap && !sj) {
      CK(cudaStreamCreateWithFlags(&sj, cudaStreamNonBlocking));
      CK(cudaEventCreateWithFlags(&jfork, cudaEventDisableTiming));
      CK(cudaEventCreateWithFlags(&jjoin, cudaEventDisableTiming));
    }
    CK(cudaDeviceSynchronize());
  }
  const int* bank_active(const SlotState& st) const { return vtau > 0.0f ? st.vlimit : nullptr; }
  void attention_joint(const Layer& l, const SlotState* const* sl, bool fuse_rdma = false,
                       const int* st_act = nullptr, const int* st_r1 = nullptr, int st_at = 0) {
    constexpr int W = glm53_joint::kBankRows, R = glm53_joint::kJointRows;
    const int H = c.H;
    auto launch_o_proj_joint = [&](const void* in_p, int in_k) {
#ifdef MIRAGE_HAVE_RDMA_FABRIC
      if (fuse_rdma && rg_fab) {
        if (!rg_fab->begin_fused(s)) throw std::runtime_error("rdma fabric joint o_proj begin: " + rg_fab->failure());
        const auto v = rg_fab->dev_view();
        CK(mirage_glm53_w8a16_gemv_rdma_stage2(
            in_p, in_k, R, in_k, l.o_proj, nullptr, l.o_s, H, partial, H, v.send_ring,
            reinterpret_cast<unsigned long long*>(v.sizes), reinterpret_cast<unsigned long long*>(v.doorbell),
            reinterpret_cast<const unsigned long long*>(v.sent), reinterpret_cast<unsigned long long*>(v.seq_mut),
            reinterpret_cast<const unsigned long long*>(v.abort_word), v.staged, v.slots,
            static_cast<unsigned long long>(v.max_bytes), st_act, st_r1, st_at, s));
        return;
      }
#endif
      static_cast<void>(fuse_rdma);
      static_cast<void>(st_act);
      static_cast<void>(st_r1);
      static_cast<void>(st_at);
      CK(mirage_glm53_w8a16_gemv(in_p, in_k, R, in_k, l.o_proj, nullptr, l.o_s, H, partial, H, 1, s));
    };
    if (l.kda) {
      const int n = c.kh * c.kd;
      // the 16 rows' projections go to slot 0's new halves (bank 1's at rows 8 .. 15; step_joint copies them to slot
      // 1's before its stash); each bank replays its own slot's pending rows into its own states
      bf16* raw_n = kda_rows<bf16>(sl[0]->kda_raw, l.kda_index, 1, 3 * n);
      bf16* f_n = kda_rows<bf16>(sl[0]->kda_f, l.kda_index, 1, n);
      bf16* b_n = kda_rows<bf16>(sl[0]->kda_b, l.kda_index, 1, c.kh);
      const mirage_glm53_gemv_seg in8[3] = {{l.qkv, l.qkv_rs, 0.0f, 3 * n, raw_n, 3 * n, 0},
                                            {l.b_proj, nullptr, l.b_s, c.kh, b_n, c.kh, 0},
                                            {l.g_a, nullptr, l.g_a_s, 128, tmp3, 128, 0}};
      CK(mirage_glm53_w8a16_gemv_multi(a_in, H, R, H, in8, 3, s));
      CK(mirage_glm53_bf16_gemv(a_in, H, R, H, l.f_a, 128, tmp2, 128, 0, s));
      CK(mirage_glm53_bf16_gemv(tmp2, 128, R, 128, l.f_b, n, f_n, n, 0, s));
      bank_fork();
      for (int b = 0; b < glm53_joint::kBanks; ++b) {  // each bank's conv, then its recurrence, in its half of conv_out
        const SlotState& st = *sl[b];
        const int* act = bank_active(st);
        const size_t r0 = static_cast<size_t>(b) * W;
        bf16* raw_p = kda_rows<bf16>(st.kda_raw, l.kda_index, 0, 3 * n);
        bf16* f_p = kda_rows<bf16>(st.kda_f, l.kda_index, 0, n);
        bf16* b_p = kda_rows<bf16>(st.kda_b, l.kda_index, 0, c.kh);
        void* co = boff(conv_out, static_cast<size_t>(b) * kRows * 3 * n * 2);  // [2][kRows] rows: pending + new <= 16
        cudaStream_t bs = bank_stream(b);
        CK(mirage_glm53_kda_conv_span(raw_p, raw_n + r0 * 3 * n, st.n_pend, W, 3 * n,
                                      st.conv[static_cast<size_t>(l.kda_index)], l.conv, co, 0, act, bs));
        CK(mirage_glm53_kda_recurrent_span(co, 3 * n, c.kh, f_p, f_n + r0 * n, n, b_p, b_n + r0 * c.kh, c.kh,
                                           l.dt_bias, l.a_log, c.lower, st.rec[static_cast<size_t>(l.kda_index)],
                                           boff(core, r0 * n * 2), n, st.n_pend, W, 0, act, bs));
      }
      bank_join();
      CK(mirage_glm53_w8a16_gemv(tmp3, 128, R, 128, l.g_b, nullptr, l.g_b_s, n, tmp5, n, 0, s));
      CK(mirage_glm53_gated_rmsnorm_rows(core, tmp5, l.o_norm, c.rms_eps, normed, c.kh, R, s));
      launch_o_proj_joint(normed, n);
      return;
    }
    const mirage_glm53_gemv_seg in8[4] = {{l.q_a, nullptr, l.q_a_s, c.q_lora, tmp0, c.q_lora, 0},
                                          {l.kv_a, nullptr, l.kv_a_s, c.kv_lora, tmp2, c.kv_lora, 0},
                                          {l.wproj, nullptr, l.wproj_s, 32, tmp5, 32, 0},
                                          {l.wk, nullptr, l.wk_s, 128, kbuf, 128, 0}};
    CK(mirage_glm53_w8a16_gemv_multi(a_in, H, R, H, in8, 4, s));
    CK(mirage_glm53_rmsnorm(tmp0, c.q_lora, l.q_a_ln, R, c.q_lora, c.rms_eps, tmp1, c.q_lora, s));
    const mirage_glm53_gemv_seg qr8[2] = {{l.q_b, nullptr, l.q_b_s, c.mla_h * 256, q_bf, c.mla_h * 256, 0},
                                          {l.wq_b, nullptr, l.wq_b_s, 32 * 128, tmp4, 32 * 128, 0}};
    CK(mirage_glm53_w8a16_gemv_multi(tmp1, c.q_lora, R, c.q_lora, qr8, 2, s));
    CK(mirage_glm53_rmsnorm(tmp2, c.kv_lora, l.kv_a_ln, R, c.kv_lora, c.rms_eps, tmp3, c.kv_lora, s));
    const size_t di = static_cast<size_t>(l.dsa_index);
    if (joint_merge)  // one launch: bank b's rows to its slot's latent cache at its own position
      CK(mirage_glm53_write_at_pos2(tmp3, W, c.kv_lora, sl[0]->state, sl[0]->latent[di], sl[1]->state,
                                    sl[1]->latent[di], c.kv_lora, s));
    else
      for (int b = 0; b < glm53_joint::kBanks; ++b)
        CK(mirage_glm53_write_at_pos_rows(boff(tmp3, static_cast<size_t>(b) * W * c.kv_lora * 2), W, c.kv_lora,
                                          sl[b]->state, sl[b]->latent[di], c.kv_lora, s));
    CK(mirage_glm53_layernorm(kbuf, 128, l.k_norm_w, l.k_norm_b, R, 128, 1e-6f, tmp3, 128, s));
    CK(mirage_glm53_bf16_gemv(a_in, H, R, H, l.idx_gate, 128, tmp0, 128, 0, s));
    const int pools = max_tokens / 4;
    const size_t mla_row = mirage_glm53_sparse_mla_scratch_bytes(c.mla_h, c.idx_topk + 3);
    bank_fork();
    for (int b = 0; b < glm53_joint::kBanks; ++b) {
      const SlotState& st = *sl[b];
      const int* act = bank_active(st);
      const size_t r0 = static_cast<size_t>(b) * W;
      cudaStream_t bs = bank_stream(b);
      index_entries(st, l, boff(tmp3, r0 * 128 * 2), boff(tmp0, r0 * 128 * 2), W, st.state, bs);
      if (idx_exact_decode)
        CK(mirage_glm53_indexer_select_rows_exact(boff(tmp4, r0 * 32 * 128 * 2), boff(tmp5, r0 * 32 * 2),
                                                  st.pool_keys[di], st.state, W, pools, c.idx_topk,
                                                  idx_scores + r0 * pools, topk + r0 * (c.idx_topk + 3), act,
                                                  boff(idx_ws, r0 * idx_ws_row), bs));
      else
        CK(mirage_glm53_indexer_select_rows(boff(tmp4, r0 * 32 * 128 * 2), boff(tmp5, r0 * 32 * 2), st.pool_keys[di],
                                            st.state, W, pools, c.idx_topk, idx_scores + r0 * pools,
                                            topk + r0 * (c.idx_topk + 3), act, bs));
      CK(mirage_glm53_sparse_mla_rows(boff(q_bf, r0 * c.mla_h * 256 * 2), W, c.mla_h, l.kv_b16, 0, st.latent[di],
                                      topk + r0 * (c.idx_topk + 3), c.idx_topk + 3, boff(mla_scratch, r0 * mla_row),
                                      boff(att, r0 * c.mla_h * 256 * 2), act, bs));
    }
    bank_join();
    launch_o_proj_joint(att, c.mla_h * 256);
  }
  void ffn_joint(const Layer& l, const int* mask, const SlotState* const* sl, bool fuse_rdma = false,
                 const int* st_act = nullptr, const int* st_r1 = nullptr, int st_at = 0) {
    constexpr int R = glm53_joint::kJointRows, W = glm53_joint::kBankRows;
    if (l.dense) {  // no routing: 16 rows with optional fused 2-bank RDMA staging
#ifdef MIRAGE_HAVE_RDMA_FABRIC
      if (fuse_rdma && rg_fab) {
        if (!rg_fab->begin_fused(s)) throw std::runtime_error("rdma fabric joint dense begin: " + rg_fab->failure());
        const auto v = rg_fab->dev_view();
        CK(mirage_glm53_moe_rows_rdma_stage2(
            f_in, R, 1, dense_slot_expert, dense_slot_w, dense_nslots, nullptr, nullptr, nullptr, 1, c.i_dense, c.H,
            l.gate_up, l.down, l.sh_scales, 0, c.limit, hq, partial, v.send_ring,
            reinterpret_cast<unsigned long long*>(v.sizes), reinterpret_cast<unsigned long long*>(v.doorbell),
            reinterpret_cast<const unsigned long long*>(v.sent), reinterpret_cast<unsigned long long*>(v.seq_mut),
            reinterpret_cast<const unsigned long long*>(v.abort_word), v.staged, v.slots,
            static_cast<unsigned long long>(v.max_bytes), st_act, st_r1, st_at, s));
        return;
      }
#endif
      ffn(l, R, nullptr);
      return;
    }
    CK(mirage_glm53_bf16_gemv(f_in, c.H, R, c.H, l.router, c.experts, router_logits, c.experts, 1, s));
    if (joint_moe_bank) {  // each bank's routing and MoE exactly as its solo step(8, true) calls them
      for (int b = 0; b < glm53_joint::kBanks; ++b) {
        const size_t r0 = static_cast<size_t>(b) * W;
        CK(mirage_glm53_router_union(router_logits + r0 * c.experts, l.router_bias, W, c.experts, c.top_k, c.scale, idx,
                                     wt, slot_expert, slot_w, nslots, bank_active(*sl[b]), s));
        void* x = boff(f_in, r0 * c.H * 2);
        float* out = partial + r0 * c.H;
        if (nvfp4)
          CK(mirage_glm53_moe_rows_fp4(x, W, std::min(W * c.top_k, c.experts) + 1, slot_expert, slot_w, nslots, l.q_gu,
                                       l.s_gu, l.q_dn, l.s_dn, l.gs4, c.experts, c.i_moe, c.H, c.limit, h16, out, s));
        else
          CK(mirage_glm53_moe_rows(x, W, std::min(W * c.top_k, c.experts) + 1, slot_expert, slot_w, nslots, l.ex_gu,
                                   l.ex_dn, l.ex_scales, c.experts, c.i_moe, c.H, l.sh_gu, l.sh_dn, l.sh_scales,
                                   collapse ? 1 : 0, c.limit, hq, out, s));
      }
      return;
    }
    // a bank's rows past its cutoff neither route nor widen the union (mask nullptr: no cutoff, every row)
    CK(mirage_glm53_router_union_mask(router_logits, l.router_bias, R, c.experts, c.top_k, c.scale, idx, wt,
                                      slot_expert, slot_w, nslots, mask, s));
    if (nvfp4) {  // the same mask in the MoE kernels (MIRAGE_GLM53_MOE_DOWN2 / _SMEM): dead rows load nothing, write 0
      CK(mirage_glm53_moe_rows_fp4_masked(f_in, R, std::min(R * c.top_k, c.experts) + 1, slot_expert, slot_w, nslots,
                                          l.q_gu, l.s_gu, l.q_dn, l.s_dn, l.gs4, c.experts, c.i_moe, c.H, c.limit, h16,
                                          partial, mask, s));
      return;
    }
#ifdef MIRAGE_HAVE_RDMA_FABRIC
    if (fuse_rdma && rg_fab) {
      if (!rg_fab->begin_fused(s)) throw std::runtime_error("rdma fabric joint moe begin: " + rg_fab->failure());
      const auto v = rg_fab->dev_view();
      CK(mirage_glm53_moe_rows_rdma_stage2(
          f_in, R, std::min(R * c.top_k, c.experts) + 1, slot_expert, slot_w, nslots, l.ex_gu, l.ex_dn, l.ex_scales,
          c.experts, c.i_moe, c.H, l.sh_gu, l.sh_dn, l.sh_scales, collapse ? 1 : 0, c.limit, hq, partial, v.send_ring,
          reinterpret_cast<unsigned long long*>(v.sizes), reinterpret_cast<unsigned long long*>(v.doorbell),
          reinterpret_cast<const unsigned long long*>(v.sent), reinterpret_cast<unsigned long long*>(v.seq_mut),
          reinterpret_cast<const unsigned long long*>(v.abort_word), v.staged, v.slots,
          static_cast<unsigned long long>(v.max_bytes), st_act, st_r1, st_at, s));
      return;
    }
#endif
    static_cast<void>(fuse_rdma);
    static_cast<void>(st_act);
    static_cast<void>(st_r1);
    static_cast<void>(st_at);
    CK(mirage_glm53_moe_rows(f_in, R, std::min(R * c.top_k, c.experts) + 1, slot_expert, slot_w, nslots, l.ex_gu,
                             l.ex_dn, l.ex_scales, c.experts, c.i_moe, c.H, l.sh_gu, l.sh_dn, l.sh_scales,
                             collapse ? 1 : 0, c.limit, hq, partial, s));
  }
  // The drafter's two-tap row convolution (dflash.cu gconv: out[r] mixes z[r - 1]) once per bank, so a bank's first
  // row (its anchor) never mixes the other bank's last row: each bank sees the 8-row block its solo verify sees.
  void gconv_banks(void* z, int side, const void* base, void* out) {
    constexpr int W = glm53_joint::kBankRows;
    if (joint_merge) {  // one launch: row r mixes row r - 1 only inside its bank
      CK(mirage_glm53_gconv_banked(z, glm53_joint::kJointRows, c.H, d.kc, side, base, out, W, s));
      return;
    }
    for (int b = 0; b < glm53_joint::kBanks; ++b) {
      const size_t r0 = static_cast<size_t>(b) * W;
      CK(mirage_glm53_gconv(boff(z, r0 * c.H * 2), W, c.H, boff(d.kc, r0 * 1024 * 2), side, base,
                            boff(out, r0 * c.H * 2), s));
    }
  }
  // The next draft block of both banks (draft_forward per bank, batched): block b = rows [8b, 8b + 8) anchored on slot
  // b's bonus token (state_b + 8, after its acceptance); the GEMVs over 16 rows, everything positional per bank.
  void draft_forward_joint(const SlotState* const* sl) {
    constexpr int W = glm53_joint::kBankRows, B = glm53_joint::kJointRows;
    const int H = c.H, qw = d.qh * 128, qkvw = (d.qh + 2 * d.kh) * 128;
    const size_t attn_bank = mirage_glm53_draft_attn_scratch_bytes(W, d.qh, d.window);
    for (int b = 0; b < glm53_joint::kBanks; ++b)
      CK(mirage_glm53_draft_embed(embed, sl[b]->state + 8, d.mask, W, H, boff(d.h, static_cast<size_t>(b) * W * H * 2),
                                  s));
    for (int l = 0; l < d.layers; ++l) {
      const DraftLayer& x = d.L[l];
      if (l == 0) {
        CK(cudaMemcpyAsync(d.res, d.h, static_cast<size_t>(B) * H * 2, cudaMemcpyDeviceToDevice, s));
        CK(mirage_glm53_rmsnorm1(d.h, nullptr, x.in_ln, B, H, d.eps, d.x, s));
      } else {
        CK(mirage_glm53_rmsnorm1(d.h, d.res, x.in_ln, B, H, d.eps, d.x, s));
      }
      dgemv(d.x, H, B, H, x.attn_kp, x.attn_kp_rs, 1024, d.kc, 1024, 0);
      gconv_banks(d.x, 0, x.attn_base, d.x2);
      dgemv(d.x2, H, B, H, x.qkv, x.qkv_rs, qkvw, d.qkv, qkvw, 0);
      bank_fork();
      for (int b = 0; b < glm53_joint::kBanks; ++b) {
        const SlotState& st = *sl[b];
        const size_t r0 = static_cast<size_t>(b) * W;
        cudaStream_t bs = bank_stream(b);
        CK(mirage_glm53_qk_norm_rope(boff(d.qkv, r0 * qkvw * 2), W, d.qh, d.kh, x.q_norm,
                                     static_cast<char*>(d.k_norms) + l * 256, st.state, d.eps, d.theta, Draft::kRing, l,
                                     boff(d.q, r0 * qw * 2), st.kring, st.vring, bs));
        CK(mirage_glm53_draft_attn(boff(d.q, r0 * qw * 2), W, d.qh, d.kh, st.state, d.window, Draft::kRing, l,
                                   st.kring, st.vring, boff(d.attn_scratch, b * attn_bank), boff(d.o, r0 * qw * 2), bs));
      }
      bank_join();
      dgemv(d.o, qw, B, qw, x.o, x.o_rs, H, d.part, H, 1);
      draft_reduce(d.a, B);
      gconv_banks(d.a, 1, x.attn_base, d.h);
      CK(mirage_glm53_rmsnorm1(d.h, d.res, x.post_ln, B, H, d.eps, d.x, s));
      dgemv(d.x, H, B, H, x.mlp_kp, x.mlp_kp_rs, 1024, d.kc, 1024, 0);
      gconv_banks(d.x, 0, x.mlp_base, d.x2);
      dgemv(d.x2, H, B, H, x.gate_up, x.gate_up_rs, 2 * d.inter, d.gu, 2 * d.inter, 0);
      CK(mirage_glm53_silu_mul(d.gu, B, d.inter, d.sb, s));
      dgemv(d.sb, d.inter, B, d.inter, x.down, x.down_rs, H, d.part, H, 1);
      draft_reduce(d.m, B);
      gconv_banks(d.m, 1, x.mlp_base, d.h);
    }
    CK(mirage_glm53_rmsnorm1(d.h, d.res, d.norm, B, H, d.eps, d.y, s));
    // the head over block rows 1 .. 15 in one launch (row 8, bank 1's anchor, is computed and unused): bank b's
    // drafts are head rows [8b, 8b + 7)
    const int vr = c.vocab / world, hr = B - 1;
    const void* y1 = static_cast<const char*>(d.y) + static_cast<size_t>(H) * 2;
    if (const auto it = d.w4.find(d.lm8); d.lm8 && it != d.w4.end())
      CK(mirage_glm53_w4a16_gemv(y1, H, hr, H, it->second.q, it->second.sb, it->second.g, vr, d.lg, vr, 1, s));
    else if (d.lm8) CK(mirage_glm53_w8a16_gemv(y1, H, hr, H, d.lm8, d.lm8_rs, 0.0f, vr, d.lg, vr, 1, s));
    else CK(mirage_glm53_bf16_gemv(y1, H, hr, H, lm_head, vr, d.lg, vr, 1, s));
    CK(mirage_glm53_cand_topk(d.lg, hr, vr, rank * vr, d.cl, s));
#ifdef MIRAGE_HAVE_RDMA_FABRIC
    if (rg_fab) {
      const size_t cb = static_cast<size_t>(hr) * mirage_glm53_cand_record_floats() * sizeof(float);
      if (!rg_fab->gather_begin(d.cl, d.cg, cb, s))
        throw std::runtime_error("rdma fabric joint cand begin: " + rg_fab->failure());
      dgemv(y1, H, hr, H, d.sel_proj, d.sel_proj_rs, 256, d.hp, 256, 0);
      if (!rg_fab->gather_end(d.cl, d.cg, cb, s))
        throw std::runtime_error("rdma fabric joint cand end: " + rg_fab->failure());
      CK(mirage_glm53_cand_merge(d.cg, world, hr, d.U, d.cand, d.lse, s));
    } else
#endif
    {
      allgather_f32(d.cl, d.cg, static_cast<size_t>(hr) * mirage_glm53_cand_record_floats());
      CK(mirage_glm53_cand_merge(d.cg, world, hr, d.U, d.cand, d.lse, s));
      dgemv(y1, H, hr, H, d.sel_proj, d.sel_proj_rs, 256, d.hp, 256, 0);
    }
    for (int b = 0; b < glm53_joint::kBanks; ++b) {
      const SlotState& st = *sl[b];
      const size_t r0 = static_cast<size_t>(b) * W;
      CK(mirage_glm53_selector_walk(boff(d.hp, r0 * 256 * 2), d.U + r0 * 16, d.cand + r0 * 16, d.sel_pred, d.sel_succ,
                                    W - 1, st.state + 8, d.lse + r0, vtau, conf_mode,
                                    vtau > 0.0f ? st.vlimit : nullptr, nullptr, st.vstats, s));
    }
  }
  // A sampled bank's acceptance (sample_verify for one bank), one block on the shared sampling scratch: per-row
  // parameters from slot b's template, the full-row exchange of the bank's logits rows (under the cutoff only its
  // verifying rows move), one M7 draw per row at its absolute position, the acceptance walk, the lockstep digest.
  void sample_verify_bank(int b, const SlotState& st) {
    namespace sc = glm53_sample;
    constexpr int W = glm53_joint::kBankRows;
    if (!smp_on || W > smp_rows) throw std::runtime_error("sampling: buffers not allocated for the joint banks");
    const int vr = c.vocab / world, V = c.vocab;
    const int* active = bank_active(st);
    const size_t row_b = static_cast<size_t>(vr) * sizeof(float);
    const float* lg = logits + static_cast<size_t>(b) * W * vr;
    CK(mirage_glm53_sample_prep_rows(st.state, active, W, st.smp_tmpl, smp_params, smp_cnt, s));
    for (int ch = 0; ch < sc::chunks(W); ++ch) {
      const int r0 = sc::chunk_first(ch), rc = sc::chunk_rows(W, ch);
      const float* src = lg + static_cast<size_t>(r0) * vr;
      bool sized = false;
#ifdef MIRAGE_HAVE_RDMA_GATHER
      if (active) {
#ifdef MIRAGE_HAVE_RDMA_FABRIC
        if (rg_fab) {
          if (!rg_fab->gather_rows(src, smp_g, rc * row_b, row_b, smp_cnt + ch, s))
            throw std::runtime_error("rdma fabric gather (sampled rows): " + rg_fab->failure());
          sized = true;
        } else
#endif
        if (rg) {
          if (!rg->gather_rows(src, smp_g, rc * row_b, row_b, smp_cnt + ch, s))
            throw std::runtime_error("rdma gather (sampled rows): " + rg->failure());
          sized = true;
        }
      }
#endif
      if (!sized) allgather_f32(src, smp_g, static_cast<size_t>(rc) * vr);
      CK(mirage_glm53_sample_assemble(smp_g, world, rc, vr, r0, active ? smp_cnt + ch : nullptr, smp_full, s));
    }
    for (int r = 0; r < W; ++r)
      CKS(mirage_deepseek_v4_sample(smp_full + static_cast<size_t>(r) * V, V,
                                    static_cast<char*>(smp_params) + r * sizeof(m7::SamplerParams), smp_ws, smp_tok + r,
                                    nullptr, s));
    CK(mirage_glm53_advance_verify_sampled(smp_tok, jcands[b], world, W, st.state, st.out_argmax, st.out_lp,
                                           st.state + 8, st.n_pend, st.vstats, active, nullptr, s));
    if (smp_check) {
      CK(mirage_glm53_sample_digest(st.state, st.n_pend, st.state + 8, W, smp_tok, W, active, smp_dig, s));
      allgather_f32(smp_dig, smp_digs, 2);
      CK(mirage_glm53_sample_digest_check(smp_digs, world, smp_chk, s));
    }
  }
  void step_joint(bool samp0, bool samp1) {
    constexpr int W = glm53_joint::kBankRows, R = glm53_joint::kJointRows;
    if (slots.size() < 2 || !d.on) throw std::logic_error("joint step: needs two slots and the drafter");
    const int H = c.H, vr = c.vocab / world;
    const SlotState* sl[glm53_joint::kBanks] = {&slots[0], &slots[1]};
    const bool samp[glm53_joint::kBanks] = {samp0, samp1};
    // the rows' tokens, the live-row mask and the TP gather's rows from the two cutoffs (nullptr: no cutoff)
    CK(mirage_glm53_joint_plan2(sl[0]->state, sl[1]->state, bank_active(*sl[0]), bank_active(*sl[1]), W, jtok, jmask,
                                jrows, s));
    const int* gather_rows_p = vtau > 0.0f ? jrows : nullptr;
    const int* mask = vtau > 0.0f ? jmask : nullptr;
    const bool use_rows2 = joint_gather2 && vtau > 0.0f;
    const int* st_act = use_rows2 ? sl[0]->vlimit : gather_rows_p;
    const int* st_r1 = use_rows2 ? sl[1]->vlimit : nullptr;
    const int st_at = use_rows2 ? W : 0;
    const bool fuse_attn = fused_stage_want();
    const int last_aux = last_aux_layer();
    const bool draft_ov = draft_overlap && s_ov != nullptr && last_aux >= 0 && last_aux + 1 < c.layers;
    auto launch_draft_ctx_joint = [&](cudaStream_t stream, bool concurrent) {
      const int nt = static_cast<int>(d.target_layers.size());
      dgemv_on(d.X, static_cast<long long>(nt) * H, R, nt * H, d.fc, d.fc_rs, H, d.c_raw, H, 0, stream, concurrent);
      CK(mirage_glm53_rmsnorm1(d.c_raw, nullptr, d.hidden_norm, R, H, d.eps, d.ctx, stream));
      dgemv_on(d.ctx, H, R, H, d.ctx_kv, d.ctx_kv_rs, d.layers * 512, d.kvraw, d.layers * 512, 0, stream, concurrent);
      for (int b = 0; b < glm53_joint::kBanks; ++b)
        CK(mirage_glm53_ctx_kv_write(boff(d.kvraw, static_cast<size_t>(b) * W * d.layers * 512 * 2), W, d.layers,
                                     d.k_norms, sl[b]->state, d.eps, d.theta, Draft::kRing, sl[b]->kring,
                                     sl[b]->vring, stream));
    };
    CK(mirage_glm53_embed_rows_media(embed, media_slab, jtok, R, H, c.HC, streams, s));
    for (int li = 0; li < c.layers; ++li) {
      const Layer& l = L[li];
      const bool fuse_ffn = fuse_attn && !joint_moe_bank && (l.dense || !nvfp4);
      // mHC over the rows up to bank 1's last live one (jrows; nullptr without a cutoff): the rows past it are bank 1's
      // past its cutoff, never read, as solo's rows past its cutoff
      CK(mirage_glm53_mhc_pre_norm_rows(streams, R, H, l.hc_attn_fn, l.hc_attn_base, l.hc_attn_scale, c.rms_eps,
                                        c.hc_eps, c.iters, l.in_ln, c.rms_eps, mhc_partials, post, comb, a_in,
                                        gather_rows_p, s));
      attention_joint(l, sl, fuse_attn, st_act, st_r1, st_at);
      prefetch_ffn(l);
      gather_mhc_post_joint(sl, streams, post, comb, R, mid, gather_rows_p, fuse_attn);
      CK(mirage_glm53_mhc_pre_norm_rows(mid, R, H, l.hc_ffn_fn, l.hc_ffn_base, l.hc_ffn_scale, c.rms_eps, c.hc_eps,
                                        c.iters, l.post_ln, c.rms_eps, mhc_partials, post2, comb2, f_in, gather_rows_p,
                                        s));
      ffn_joint(l, mask, sl, fuse_ffn, st_act, st_r1, st_at);
      if (li + 1 < c.layers) prefetch_attn(L[li + 1]);
      gather_mhc_post_joint(sl, mid, post2, comb2, R, streams, gather_rows_p, fuse_ffn);
      if (dbg_streams)
        CK(cudaMemcpyAsync(boff(dbg_streams, static_cast<size_t>(li) * kRows * c.HC * H * 2), streams,
                           static_cast<size_t>(R) * c.HC * H * 2, cudaMemcpyDeviceToDevice, s));
      for (size_t slot = 0; slot < d.target_layers.size(); ++slot)
        if (d.target_layers[slot] == li)
          CK(mirage_glm53_aux_capture(streams, R, H, d.X, static_cast<long long>(d.target_layers.size()) * H,
                                      static_cast<int>(slot), s));
      if (draft_ov && li == last_aux) {
        ov_fork();
        launch_draft_ctx_joint(s_ov, /*concurrent=*/true);
      }
    }
    if (!draft_ov) launch_draft_ctx_joint(s, false);
    CK(mirage_glm53_hc_mean_rows(streams, R, H, c.HC, fm, s));
    CK(mirage_glm53_rmsnorm(fm, H, final_norm, R, H, c.rms_eps, fin, H, s));
    CK(mirage_glm53_bf16_gemv(fin, H, R, H, lm_head, vr, logits, vr, 1, s));
    // teacher nullptr: the forced-token probe (cand[3]) is never read by a verify, so one state serves every row
    CK(mirage_glm53_logits_summary_rows(logits, R, vr, rank * vr, sl[0]->state, nullptr, 0, cand, s));
    allgather_f32(cand, cands, static_cast<size_t>(4) * R);
    ov_join();
    for (int b = 0; b < glm53_joint::kBanks; ++b) {  // each bank's candidates as its solo verify strides them
      const glm53_joint::Copy2D x = glm53_joint::cands_bank(b, world);
      CK(cudaMemcpy2DAsync(boff(jcands[b], x.dst_off), x.dpitch, boff(cands, x.src_off), x.spitch, x.width, x.height,
                           cudaMemcpyDeviceToDevice, s));
    }
    for (int b = 0; b < glm53_joint::kBanks; ++b) {
      const SlotState& st = *sl[b];
      if (samp[b]) sample_verify_bank(b, st);
      else
        CK(mirage_glm53_advance_verify(jcands[b], world, W, st.state, st.out_argmax, st.out_lp, st.state + 8,
                                       st.n_pend, st.vstats, bank_active(st), nullptr, s));
    }
    const int n = c.kh * c.kd;
    const auto stash_on = [&](const SlotState& st, cudaStream_t stream) {
      CK(mirage_glm53_kda_stash(st.kda_raw, n_kda, kRows, 3 * n, st.n_pend, stream));
      CK(mirage_glm53_kda_stash(st.kda_f, n_kda, kRows, n, st.n_pend, stream));
      CK(mirage_glm53_kda_stash(st.kda_b, n_kda, kRows, c.kh, st.n_pend, stream));
    };
    const auto stash_joint_on = [&](cudaStream_t stream) {
      stash_on(*sl[0], stream);
      // bank 1's new rows (rows 8 .. 15 of slot 0's new halves) -> slot 1's new halves, then slot 1's stash
      const std::pair<void*, void*> halves[3] = {{sl[0]->kda_raw, sl[1]->kda_raw}, {sl[0]->kda_f, sl[1]->kda_f},
                                                 {sl[0]->kda_b, sl[1]->kda_b}};
      const int elems[3] = {3 * n, n, c.kh};
      for (int i = 0; i < 3; ++i) {
        const glm53_joint::Copy2D x = glm53_joint::kda_bank1(elems[i], n_kda);
        CK(cudaMemcpy2DAsync(boff(halves[i].second, x.dst_off), x.dpitch, boff(halves[i].first, x.src_off), x.spitch,
                             x.width, x.height, cudaMemcpyDeviceToDevice, stream));
      }
      stash_on(*sl[1], stream);
    };
    if (draft_overlap && s_ov != nullptr) {
      ov_fork();
      stash_joint_on(s_ov);
      draft_forward_joint(sl);
      ov_join();
    } else {
      stash_joint_on(s);
      draft_forward_joint(sl);
    }
    l2_join();
  }

  // ---------------------------------------------------------------------------- large-chunk prefill (batch only)
  void alloc_chunk(int C) {
    chunk = C;
    const size_t H = c.H, HC = c.HC, E = c.experts, I = c.i_moe, top = c.top_k;
    // Parse and validate prefill switches before allocation so mHC SP sizes its buffers to ceil(C / 4).
    {
      const char* v = std::getenv("MIRAGE_GLM53_MHC_CHUNK");
      mhc_chunk = v && v[0] == '1';
    }
    // fast prefill phase 3, P3.2 K1 (MIRAGE_GLM53_MHC_TREE=1, read by mhc.cu): the chunk-wide pre-block's partial sums
    // on mhc_pre_partial_t's transposed butterfly schedule (the same bytes)
    if (mirage_glm53_mhc_tree() && !mhc_chunk)
      throw std::runtime_error("MIRAGE_GLM53_MHC_TREE=1 needs MIRAGE_GLM53_MHC_CHUNK=1 (it changes only the chunk-wide "
                               "pre-block's partial kernel)");
    {
      const char* v = std::getenv("MIRAGE_GLM53_GEMM_CHUNK");
      gemm_chunk = v && v[0] == '1';
    }
    if (gemm_chunk && !mhc_chunk)
      throw std::runtime_error("MIRAGE_GLM53_GEMM_CHUNK=1 needs MIRAGE_GLM53_MHC_CHUNK=1 (its input is the chunk-wide "
                               "pre-block's normed rows)");
    {
      const char* v = std::getenv("MIRAGE_GLM53_GATHER_BULK");
      gather_bulk = v && v[0] == '1';
    }
    // the bulk ring itself starts with the engine (main, after the decode ring), which in batch runs comes AFTER this
    // allocation: main checks it there, and gather_post_groups at first use
#ifdef MIRAGE_HAVE_RDMA_GATHER
    if (gather_bulk && !gemm_chunk)
      throw std::runtime_error("MIRAGE_GLM53_GATHER_BULK=1 needs MIRAGE_GLM53_GEMM_CHUNK=1");
#else
    if (gather_bulk) throw std::runtime_error("MIRAGE_GLM53_GATHER_BULK=1 needs an RDMA build");
#endif
    {
      const char* v = std::getenv("MIRAGE_GLM53_MLA_CHUNK");
      mla_chunk = v && v[0] == '1';
    }
    if (mla_chunk && !gemm_chunk) throw std::runtime_error("MIRAGE_GLM53_MLA_CHUNK=1 needs MIRAGE_GLM53_GEMM_CHUNK=1");
    {  // fast prefill phase 3, P3.1: the row-owner indexer (the minimum is parsed and checked even when off)
      const char* v = std::getenv("MIRAGE_GLM53_IDX_OWNER");
      idx_owner = v && v[0] == '1';
      idx_min_rows = glm53_owner::idx_min_rows(std::getenv("MIRAGE_GLM53_IDX_OWNER_MIN_ROWS"));
    }
    if (idx_owner && !(idx_exact_prefill && gemm_chunk && gather_bulk))
      throw std::runtime_error("MIRAGE_GLM53_IDX_OWNER=1 needs MIRAGE_GLM53_IDX_EXACT_PREFILL=1, "
                               "MIRAGE_GLM53_GEMM_CHUNK=1 and MIRAGE_GLM53_GATHER_BULK=1");
    bool have_bulk_fab = false;
#if defined(MIRAGE_HAVE_RDMA_GATHER) && defined(MIRAGE_HAVE_RDMA_FABRIC)
    have_bulk_fab = gather_bulk && rdma_fabric_want();
#endif
    {
      const char* v = std::getenv("MIRAGE_GLM53_PF_OVERLAP");
      pf_overlap = !(v && v[0] == '0') && have_bulk_fab;
    }
    {
      const char* v = std::getenv("MIRAGE_GLM53_MHC_SP");
      mhc_sp = !(v && v[0] == '0') && have_bulk_fab && mhc_chunk && gemm_chunk;
    }
    {
      const char* v = std::getenv("MIRAGE_GLM53_KDA_CHUNK");
      kda_chunk = !(v && v[0] == '0');
    }
    {
      const char* v = std::getenv("MIRAGE_GLM53_DENSE_CHUNK");
      dense_chunk = !(v && v[0] == '0');
    }
    {
      const char* v = std::getenv("MIRAGE_GLM53_DSA_CHUNK");
      dsa_chunk = !(v && v[0] == '0');
    }
    {
      const char* v = std::getenv("MIRAGE_GLM53_CUBLAS_PREFILL");
      const bool want = !(v && v[0] == '0') && gemm_chunk;
      if (want) {
        std::string err;
        if (cublas.init(s, &err)) {
          cublas_prefill = true;
        } else {
          cublas_prefill = false;
          std::fprintf(stderr, "[r%d] prefill-chunk cuBLAS: unavailable (%s); falling back to gemm_exact\n", rank,
                       err.c_str());
        }
      } else {
        cublas_prefill = false;
      }
    }
    {
      const char* v = std::getenv("MIRAGE_GLM53_KDA_WY");
      kda_wy = !(v && v[0] == '0') && kda_chunk;
    }

    const size_t c_rows_pad = mhc_sp ? static_cast<size_t>(glm53_owner::sp_pad_rows(C)) : static_cast<size_t>(C);
    const size_t mhc_rows = mhc_sp ? static_cast<size_t>(glm53_owner::sp_slice_rows_max(C)) : static_cast<size_t>(C);
    const size_t mhcpart_rows =
        mhc_sp ? static_cast<size_t>(glm53_owner::sp_mhcpart_rows(C, kGatherRows)) : static_cast<size_t>(C);
    c_streams = zeros(mhc_rows * HC * H * 2);
    c_mid = zeros(mhc_rows * HC * H * 2);
    c_f = zeros(c_rows_pad * H * 2);
    c_part = static_cast<float*>(zeros(c_rows_pad * H * 4));
    c_post2 = static_cast<float*>(zeros(mhc_rows * 4 * 4));
    c_comb2 = static_cast<float*>(zeros(mhc_rows * 16 * 4));
    c_rlog = static_cast<float*>(zeros(static_cast<size_t>(C) * E * 4));
    c_idx = static_cast<int*>(zeros(static_cast<size_t>(C) * top * 4));
    c_wt = static_cast<float*>(zeros(static_cast<size_t>(C) * top * 4));
    maxg = mirage_glm53_moe_gemm_max_groups(C, static_cast<int>(top), static_cast<int>(E));
    gg_ge = static_cast<int*>(zeros(static_cast<size_t>(maxg) * 4));
    gg_pt = static_cast<int*>(zeros(static_cast<size_t>(maxg) * 16 * 4));
    gg_ng = static_cast<int*>(zeros(2 * 4));
    gg_cp = static_cast<int*>(zeros(static_cast<size_t>(C) * (top + 1) * 4));
    gg_cc = static_cast<float*>(zeros(static_cast<size_t>(C) * (top + 1) * 4));
    gg_scr = static_cast<int*>(zeros(3 * E * 4));
    gg_hq = zeros(static_cast<size_t>(maxg) * 16 * I * (nvfp4 ? 2 : 1));  // E4M3 hq (FP8) / FP16 h (NVFP4 experts)
    gg_acc_bytes = static_cast<size_t>(maxg) * 16ULL * H * 4ULL;
    gg_acc = static_cast<float*>(zeros(gg_acc_bytes));
    if (d.on) c_dX = zeros(c_rows_pad * d.target_layers.size() * H * 2);  // drafter aux captures (serving)
    if (mhc_chunk) {
      c_ain = zeros(c_rows_pad * H * 2);
      c_postA = static_cast<float*>(zeros(mhc_rows * 4 * 4));
      c_combA = static_cast<float*>(zeros(mhc_rows * 16 * 4));
      c_mhcpart = static_cast<float*>(zeros(mhcpart_rows * 64 * 25 * 4));
    }
    if (gemm_chunk) c_arena = zeros(static_cast<size_t>(C) * arena_row_elems() * 2);
    size_t gath_bytes = 0;
    if (gather_bulk) {
      if (mhc_sp) {
        const size_t sp_slot_rows = static_cast<size_t>(glm53_owner::sp_mhcpart_rows(C, kGatherRows));
        gath_bytes = (pf_overlap ? 2ULL : 1ULL) * sp_slot_rows * H * 2;
      } else if (have_bulk_fab) {
        gath_bytes = (pf_overlap ? 2ULL : 1ULL) * static_cast<size_t>(std::min(C, kGatherRows)) * H * 2;
      } else {
        gath_bytes = static_cast<size_t>(world) * std::min(C, kGatherRows) * H * 4;
      }
      c_gath = static_cast<float*>(zeros(gath_bytes));
    }
    if (mla_chunk) {
      const size_t G = static_cast<size_t>(std::min(C, kMlaRows));
      c_topk = static_cast<int*>(zeros(G * (c.idx_topk + 3) * 4));
      c_qlat = static_cast<float*>(zeros(G * c.mla_h * 512 * 4));
      c_olat = static_cast<float*>(zeros(G * c.mla_h * 512 * 4));
    }
    if (idx_owner) {  // c_lists only when on: the all-off allocation sequence stays as before
      c_lists = static_cast<int*>(zeros(glm53_owner::idx_lists_bytes(C, world, c.idx_topk + 3)));
    }
    if (pf_overlap) {
      CK(cudaStreamCreateWithFlags(&bulk_stream, cudaStreamNonBlocking));
      for (int i = 0; i < 4; ++i) {
        CK(cudaEventCreateWithFlags(&ev_pf_comp[i], cudaEventDisableTiming));
        CK(cudaEventCreateWithFlags(&ev_pf_rs[i], cudaEventDisableTiming));
        CK(cudaEventCreateWithFlags(&ev_pf_pre[i], cudaEventDisableTiming));
        for (int w = 0; w < kMaxPfAgWaves; ++w)
          CK(cudaEventCreateWithFlags(&ev_pf_ag[i][w], cudaEventDisableTiming));
      }
      for (int i = 0; i < 2; ++i) CK(cudaEventCreateWithFlags(&ev_pf_gath_free[i], cudaEventDisableTiming));
      CK(cudaEventCreateWithFlags(&ev_pf_done, cudaEventDisableTiming));
    }
    std::fprintf(stderr, "[r%d] prefill-chunk mHC pre-blocks: %s\n", rank,
                 mhc_chunk ? "chunk-wide (mhc_pre_norm_chunk, phase 2a)" : "per 16-row sub-span");
    std::fprintf(stderr, "[r%d] prefill-chunk mHC pre-block partials: %s\n", rank,
                 mirage_glm53_mhc_tree() ? "transposed butterfly (mhc_pre_partial_t, phase 3.2)"
                                         : "one butterfly per sum (mhc_pre_partial)");
    std::fprintf(stderr, "[r%d] prefill-chunk Apex: kda_chunk=%d kda_wy=%d dense_chunk=%d dsa_chunk=%d "
                 "cublas_prefill=%d moe_prequant=%d moe_atomic_combine=%d\n", rank, kda_chunk ? 1 : 0,
                 kda_wy ? 1 : 0, dense_chunk ? 1 : 0, dsa_chunk ? 1 : 0, cublas_prefill ? 1 : 0,
                 mirage_glm53_moe_prequant(), mirage_glm53_moe_atomic_combine());
    std::fprintf(stderr, "[r%d] prefill-chunk TP gathers: %s\n", rank,
                 gather_bulk ? "per <= 1024-row group, bulk ring (phase 2c)" : "per 16-row sub-span");
    if (mhc_sp) {
      const size_t full_b = static_cast<size_t>(C) * (2 * HC * H * 2 + 64 * 25 * 4 + 2 * 20 * 4) +
                            static_cast<size_t>(std::min(C, kGatherRows)) * H * 2;
      const size_t sp_b =
          mhc_rows * (2 * HC * H * 2 + 2 * 20 * 4) + mhcpart_rows * 64 * 25 * 4 + gath_bytes;
      const double saved_mib = full_b > sp_b ? static_cast<double>(full_b - sp_b) / (1024.0 * 1024.0) : 0.0;
      std::fprintf(stderr, "[r%d] prefill-chunk mHC sequence parallelism (P2): ON (%zu owned rows, -%.2f MiB/rank)\n",
                   rank, mhc_rows, saved_mib);
    } else {
      std::fprintf(stderr, "[r%d] prefill-chunk mHC sequence parallelism (P2): OFF\n", rank);
    }
    std::fprintf(stderr, "[r%d] prefill-chunk streaming overlap (P2): %s\n", rank,
                 pf_overlap ? "ON (bulk_stream wave overlap)" : "OFF");
    std::fprintf(stderr, "[r%d] prefill-chunk sparse MLA: %s\n", rank,
                 mla_chunk ? "absorb / output projections per <= 512-row group (phase 2e)" : "per 16-row sub-span");
    if (idx_owner) {
      std::fprintf(stderr, "[r%d] prefill-chunk indexer selection: row owners (sub-span s on rank s %% %d, lists "
                   "all-gathered on the bulk ring, phase 3.1%s) for commands >= %d rows\n", rank, world,
                   mla_chunk ? " + chunk MLA" : "", idx_min_rows);
    } else {
      std::fprintf(stderr, "[r%d] prefill-chunk indexer selection: replicated on every rank\n", rank);
    }
    // fast prefill phase 2d (MIRAGE_GLM53_MOE_QSHARE=1, read by moe_gemm.cu): the FP8 grouped MoE's gate / up kernel
    // quantizes each group's activations once per CTA (gg_gate_up_qs; the same bytes)
    std::fprintf(stderr, "[r%d] prefill-chunk MoE gate / up activations: %s\n", rank,
                 mirage_glm53_moe_qshare() ? "quantized once per CTA (gg_gate_up_qs, phase 2d)" : "quantized per warp");
    std::fprintf(stderr, "[r%d] prefill-chunk projections: %s\n", rank,
                 gemm_chunk ? "chunk-wide (gemm_exact, phase 2b)" : "per 16-row sub-span");
    std::fprintf(stderr, "[r%d] prefill-chunk %d (%s experts): max %d groups, acc scratch %.0f MB, h scratch %.0f MB\n",
                 rank, C, nvfp4 ? "NVFP4" : "FP8", maxg, static_cast<double>(maxg) * 16 * H * 4 / 1e6,
                 static_cast<double>(maxg) * 16 * I * (nvfp4 ? 2 : 1) / 1e6);
  }

  // Fast prefill phase 1 (gates E1-E3, batch --state-hash): digests of this rank's sequence state after `positions`
  // prefilled positions, per part: every KDA layer's conv and recurrent state; every DSA layer's latents, indexer
  // entries and pool keys of those positions; the drafter's K / V ring (when loaded); the slot's position; the
  // outputs (argmax, its log-probability, the forced log-probability) of those positions; `hdr` = the header's position
  // word and the pending-row count (the token words of the header differ between the span and chunk paths and are
  // re-seeded by every later command). Two runs whose digests are
  // equal hold the same bytes everywhere a later step reads (the position-indexed caches past `positions` are never
  // read before they are rewritten). Host copies, a 64-bit word mix per part; seconds at 131K.
  std::string state_hash(long long positions) {
    const auto mix = [](std::uint64_t h, const void* p, size_t n) {
      const auto* b = static_cast<const unsigned char*>(p);
      for (size_t i = 0; i < n; i += 8) {
        std::uint64_t w = 0;
        std::memcpy(&w, b + i, std::min<size_t>(8, n - i));
        h ^= w + 0x9E3779B97F4A7C15ULL + (h << 6) + (h >> 2);
        h *= 0xff51afd7ed558ccdULL;
        h ^= h >> 33;
      }
      return h;
    };
    std::vector<unsigned char> buf;
    const auto part = [&](std::uint64_t& h, const void* dev, size_t bytes) {
      buf.resize(bytes);
      if (bytes) CK(cudaMemcpy(buf.data(), dev, bytes, cudaMemcpyDeviceToHost));
      h = mix(h, buf.data(), bytes);
    };
    CK(cudaStreamSynchronize(s));
    std::uint64_t kda = 1, dsa = 2, ring = 3, hdr = 4, outs = 5;
    const size_t conv = static_cast<size_t>(3 * c.kh * c.kd) * 4 * 2, rec = static_cast<size_t>(c.kh) * c.kd * c.kd * 4;
    const size_t P = static_cast<size_t>(positions);
    for (const Layer& l : L)
      if (l.kda) {
        part(kda, l.conv_state, conv);
        part(kda, l.rec_state, rec);
      } else {
        part(dsa, l.latent, P * c.kv_lora * 2);
        part(dsa, l.packed, P * 257 * 2);
        part(dsa, l.pool_keys, (P / 4) * 128 * 2);
      }
    if (d.on) {
      const size_t rb = static_cast<size_t>(d.layers) * Draft::kRing * d.kh * 128 * 2;
      part(ring, d.kring, rb);
      part(ring, d.vring, rb);
    }
    part(hdr, state + 1, 4);  // the position (what later commands read; the row-token words differ by path)
    part(hdr, n_pend, 4);
    part(outs, out_argmax, P * 4);
    part(outs, out_lp, P * 4);
    part(outs, out_forced, P * 4);
    char line[160];
    std::snprintf(line, sizeof line, "kda=%016llx dsa=%016llx ring=%016llx hdr=%016llx outs=%016llx",
                  static_cast<unsigned long long>(kda), static_cast<unsigned long long>(dsa),
                  static_cast<unsigned long long>(ring), static_cast<unsigned long long>(hdr),
                  static_cast<unsigned long long>(outs));
    return line;
  }

  // Memory M1 (docs/plans/glm-memory.md section 2.5): the live digest, which both arms (IDX_RING unset and set) print
  // at every hash site. As state_hash for kda, ring (the drafter), hdr and outs; dsa per DSA layer digests what a later
  // step can still read: the latents of [0, P), the partial pool's entries 4 floor(P / 4) .. P - 1 (P mod 4 rows of
  // 514 B: the table's rows, or the ring's rows q & 31) and the pool keys of [0, floor(P / 4)). A completed pool's
  // entries are never read again (step.cu pool_key_step reads only the pool the newest token completes), so both arms
  // digest the same positions: like with like. rows: the slot's KDA pending / new row buffers (fixed size; what a
  // step after a verify or a truncate replays). With the ring, tags=ok|bad: every partial-pool row's tag is its
  // position. Copies in pieces of <= 64 MiB (multiples of 8 B within a part: the word mix runs over 8-byte words in
  // order, so the digest equals a one-piece copy) bound the host buffer. The bound slot, every rank its own.
  std::string state_hash_live(long long positions) {
    const auto mix = [](std::uint64_t h, const void* p, size_t n) {
      const auto* b = static_cast<const unsigned char*>(p);
      for (size_t i = 0; i < n; i += 8) {
        std::uint64_t w = 0;
        std::memcpy(&w, b + i, std::min<size_t>(8, n - i));
        h ^= w + 0x9E3779B97F4A7C15ULL + (h << 6) + (h >> 2);
        h *= 0xff51afd7ed558ccdULL;
        h ^= h >> 33;
      }
      return h;
    };
    constexpr size_t kPiece = size_t{64} << 20;
    std::vector<unsigned char> buf;
    const auto part = [&](std::uint64_t& h, const void* dev, size_t bytes) {
      for (size_t o = 0; o < bytes; o += kPiece) {
        const size_t n = std::min(kPiece, bytes - o);
        buf.resize(n);
        CK(cudaMemcpy(buf.data(), static_cast<const char*>(dev) + o, n, cudaMemcpyDeviceToHost));
        h = mix(h, buf.data(), n);
      }
    };
    CK(cudaStreamSynchronize(s));
    const SlotState& st = slots.at(static_cast<size_t>(bound));
    const glm53_slots::Layout lay = glm53_slots::layout(slot_dims());
    std::uint64_t kda = 1, dsa = 2, ring = 3, hdr = 4, outs = 5, rows = 6;
    const size_t conv = static_cast<size_t>(3 * c.kh * c.kd) * 4 * 2, rec = static_cast<size_t>(c.kh) * c.kd * c.kd * 4;
    const size_t P = static_cast<size_t>(positions), P0 = P / 4 * 4, open = P - P0, row_b = 257 * 2;
    bool tags_ok = true;
    for (const Layer& l : L)
      if (l.kda) {
        part(kda, l.conv_state, conv);
        part(kda, l.rec_state, rec);
      } else {
        part(dsa, l.latent, P * c.kv_lora * 2);
        const char* entries = nullptr;
        if (!idx_ring) {
          entries = static_cast<const char*>(l.packed) + P0 * row_b;  // the table's rows P0 .. P - 1
        } else {  // the ring's rows P0 & 31 .. (contiguous: P0 is a multiple of 4, the ring 32 rows)
          namespace er = glm53_entry_ring;
          constexpr size_t kMask = er::kEntryRingRows - 1;
          const size_t di = static_cast<size_t>(l.dsa_index);
          entries = static_cast<const char*>(st.ering) + di * er::layer_bytes(er::kEntryRingRows) +
                    (P0 & kMask) * row_b;
          int tag[4] = {0, 0, 0, 0};
          if (open) CK(cudaMemcpy(tag, st.ering_tags + di * er::kEntryRingRows + (P0 & kMask), open * 4,
                                  cudaMemcpyDeviceToHost));
          for (size_t r = 0; r < open; ++r) tags_ok = tags_ok && tag[r] == static_cast<int>(P0 + r);
        }
        part(dsa, entries, open * row_b);
        part(dsa, l.pool_keys, (P / 4) * 128 * 2);
      }
    if (d.on) {
      const size_t rb = static_cast<size_t>(d.layers) * Draft::kRing * d.kh * 128 * 2;
      part(ring, d.kring, rb);
      part(ring, d.vring, rb);
    }
    part(hdr, state + 1, 4);
    part(hdr, n_pend, 4);
    part(outs, out_argmax, P * 4);
    part(outs, out_lp, P * 4);
    part(outs, out_forced, P * 4);
    part(rows, kda_raw, lay.kda_raw);
    part(rows, kda_f, lay.kda_f);
    part(rows, kda_b, lay.kda_b);
    char line[192];
    std::snprintf(line, sizeof line, "kda=%016llx dsa=%016llx ring=%016llx hdr=%016llx outs=%016llx rows=%016llx%s",
                  static_cast<unsigned long long>(kda), static_cast<unsigned long long>(dsa),
                  static_cast<unsigned long long>(ring), static_cast<unsigned long long>(hdr),
                  static_cast<unsigned long long>(outs), static_cast<unsigned long long>(rows),
                  idx_ring ? (tags_ok ? " tags=ok" : " tags=bad") : "");
    return line;
  }
  // M1, a batch hash site (--state-hash): this rank's legacy line (with the ring "legacy n/a (IDX_RING=1)": state_hash
  // would read past the ring, so it is never computed) and its live line, the bound slot after `positions`.
  void hash_site(const std::string& site, long long positions) {
    std::fprintf(stderr, "[r%d] state-hash %s positions %lld: %s\n", rank, site.c_str(), positions,
                 idx_ring ? "legacy n/a (IDX_RING=1)" : state_hash(positions).c_str());
    std::fprintf(stderr, "[r%d] state-hash-live %s positions %lld: %s\n", rank, site.c_str(), positions,
                 state_hash_live(positions).c_str());
  }
  // M1, batch: the bound slot's ring error record since the last report, then cleared (each line covers one sequence
  // or run): "idx-ring errors: 0 (site)" or the record. Nothing without the ring. Every rank its own.
  void ring_errors(const std::string& site) {
    if (!idx_ring) return;
    const SlotState& st = slots.at(static_cast<size_t>(bound));
    int r[glm53_entry_ring::kErrWords] = {0, 0, 0, 0};
    CK(cudaMemcpyAsync(r, st.ering_err, sizeof r, cudaMemcpyDeviceToHost, s));
    CK(cudaStreamSynchronize(s));
    if (r[0] != 0)
      std::fprintf(stderr, "[r%d] idx-ring errors: %d (%s): TAG MISMATCH layer %d position %d tag %d\n", rank, r[0],
                   site.c_str(), r[1], r[2], r[3]);
    else
      std::fprintf(stderr, "[r%d] idx-ring errors: 0 (%s)\n", rank, site.c_str());
    CK(cudaMemsetAsync(st.ering_err, 0, sizeof r, s));
  }
  int position_now() {  // the bound slot's position (state[1]), after the stream's work
    int st[2];
    CK(cudaMemcpyAsync(st, state, 8, cudaMemcpyDeviceToHost, s));
    CK(cudaStreamSynchronize(s));
    return st[1];
  }

  // Point `state` at a 16-row (or fewer) sub-span at absolute position `pos`; tokens come from the teacher buffer.
  void chunk_set_state(int pos, int n) {
    int hdr[8] = {0, pos, 0, pos + n, 0, 0, 0, 0};  // state[1] = position, state[3] = end (as kOpPrefill)
    CK(cudaMemcpyAsync(state, hdr, sizeof hdr, cudaMemcpyHostToDevice, s));
    CK(cudaMemcpyAsync(state + 8, teacher + pos, static_cast<size_t>(n) * 4, cudaMemcpyDeviceToDevice, s));
  }

#ifdef MIRAGE_HAVE_RDMA_FABRIC
  // Track P2: consume `allreduce_f32_to_bf16_rs_ag_streamed` outputs on compute stream `s`, overlapping rank's own
  // slice with Phase 2 AG and remote peers' sub-slices with subsequent AG waves (100% bit-identical to mhc_post).
  void consume_streamed_mhc_post(const bf16* gath_buf, const bf16* res_base, const float* post_base,
                                 const float* comb_base, bf16* out_base, int Rg, int ev_slot,
                                 const mirage::tp2_serving::RdmaFabric::AgWaveRange* ag_ranges, int num_ag) {
    const int H = c.H;
    const long long sH = static_cast<long long>(c.HC) * H;
    const int slice = Rg / world;
    const int tail = Rg - world * slice;
    CK(cudaStreamWaitEvent(s, ev_pf_rs[ev_slot], 0));
    if (slice > 0) {
      const long long off = static_cast<long long>(rank) * slice;
      CK(mirage_glm53_mhc_post(gath_buf + off * H, res_base + off * sH, post_base + off * 4, comb_base + off * 16,
                               slice, H, out_base + off * sH, s));
    }
    for (int wi = 0; wi < num_ag; ++wi) {
      CK(cudaStreamWaitEvent(s, ev_pf_ag[ev_slot][wi], 0));
      const int r0 = ag_ranges[wi].row_off;
      const int r_cnt = ag_ranges[wi].row_cnt;
      if (r_cnt > 0) {
        for (int p = 0; p < world; ++p) {
          if (p == rank) continue;
          const long long off = static_cast<long long>(p) * slice + r0;
          CK(mirage_glm53_mhc_post(gath_buf + off * H, res_base + off * sH, post_base + off * 4, comb_base + off * 16,
                                   r_cnt, H, out_base + off * sH, s));
        }
      }
      if (tail > 0 && wi + 1 == num_ag) {
        const long long off = static_cast<long long>(world) * slice;
        CK(mirage_glm53_mhc_post(gath_buf + off * H, res_base + off * sH, post_base + off * 4, comb_base + off * 16,
                                 tail, H, out_base + off * sH, s));
      }
    }
  }

  // Track P2 (`PF_OVERLAP=1, MHC_SP=0`): wave-overlapped `o_proj` on `s` + streamed `RS(FP32)+AG(BF16)` on
  // `bulk_stream` + streamed `mhc_post` on `s`.
  void o_proj_gather_post_overlap(const Layer& l, const bf16* o_in, int o_k, const bf16* res, const float* post,
                                  const float* comb, bf16* out, int C) {
    if (!brg_fab) throw std::runtime_error("P2 overlap: bulk fabric not started");
    const int H = c.H;
    const long long sH = static_cast<long long>(c.HC) * H;
    const int W = glm53_owner::sp_group_width(C, kGatherRows, true);
    const size_t slot_elems = static_cast<size_t>(std::min(chunk, kGatherRows)) * H;
    bf16* gath_base = reinterpret_cast<bf16*>(c_gath);
    const bool blas_o = use_cublas_prefill(C) &&
                        static_cast<size_t>(H) * static_cast<size_t>(o_k) * 2ULL <= gg_acc_bytes;
    if (blas_o) CK(mirage_glm53_deq_fp8_to_bf16(l.o_proj, nullptr, l.o_s, H, o_k, gg_acc, s));
    int prev_g0 = 0, prev_Rg = 0, prev_num_ag = 0;
    mirage::tp2_serving::RdmaFabric::AgWaveRange prev_ranges[kMaxPfAgWaves]{};
    int gi = 0;
    for (int g0 = 0; g0 < C; g0 += W, ++gi) {
      const int Rg = std::min(W, C - g0);
      const int slot = gi & 3, buf = gi & 1;
      bf16* gbuf = gath_base + static_cast<size_t>(buf) * slot_elems;
      if (blas_o)
        glm53_cublas::bf16_gemm(cublas, o_in + static_cast<long long>(g0) * o_k, o_k, Rg, o_k, gg_acc, H,
                                c_part + static_cast<long long>(g0) * H, H, 1);
      else
        CK(mirage_glm53_w8a16_gemm_exact(o_in + static_cast<long long>(g0) * o_k, o_k, Rg, o_k, l.o_proj, nullptr,
                                         l.o_s, H, c_part + static_cast<long long>(g0) * H, H, 1, s));
      CK(cudaEventRecord(ev_pf_comp[slot], s));
      if (gi >= 2) CK(cudaStreamWaitEvent(bulk_stream, ev_pf_gath_free[buf], 0));
      CK(cudaStreamWaitEvent(bulk_stream, ev_pf_comp[slot], 0));
      void* ag_ev_ptrs[kMaxPfAgWaves];
      for (int w = 0; w < kMaxPfAgWaves; ++w) ag_ev_ptrs[w] = ev_pf_ag[slot][w];
      mirage::tp2_serving::RdmaFabric::AgWaveRange cur_ranges[kMaxPfAgWaves]{};
      int cur_num_ag = 0;
      if (!brg_fab->allreduce_f32_to_bf16_rs_ag_streamed(c_part + static_cast<long long>(g0) * H, gbuf, Rg, H,
                                                         bulk_stream, ev_pf_rs[slot], ag_ev_ptrs, cur_ranges,
                                                         kMaxPfAgWaves, &cur_num_ag))
        throw std::runtime_error("rdma fabric bulk streamed rs+ag: " + brg_fab->failure());
      if (gi >= 1) {
        const int prev = gi - 1, pslot = prev & 3, pbuf = prev & 1;
        consume_streamed_mhc_post(gath_base + static_cast<size_t>(pbuf) * slot_elems, res + prev_g0 * sH,
                                  post + static_cast<long long>(prev_g0) * 4,
                                  comb + static_cast<long long>(prev_g0) * 16, out + prev_g0 * sH, prev_Rg, pslot,
                                  prev_ranges, prev_num_ag);
        CK(cudaEventRecord(ev_pf_gath_free[pbuf], s));
      }
      prev_g0 = g0;
      prev_Rg = Rg;
      prev_num_ag = cur_num_ag;
      for (int w = 0; w < cur_num_ag; ++w) prev_ranges[w] = cur_ranges[w];
    }
    if (gi > 0) {
      const int last = gi - 1, lslot = last & 3, lbuf = last & 1;
      consume_streamed_mhc_post(gath_base + static_cast<size_t>(lbuf) * slot_elems, res + prev_g0 * sH,
                                post + static_cast<long long>(prev_g0) * 4, comb + static_cast<long long>(prev_g0) * 16,
                                out + prev_g0 * sH, prev_Rg, lslot, prev_ranges, prev_num_ag);
    }
  }

  bf16* sp_gath_slot(int b) const {
    return reinterpret_cast<bf16*>(c_gath) +
           static_cast<size_t>(b) * static_cast<size_t>(glm53_owner::sp_mhcpart_rows(chunk, kGatherRows)) * c.H;
  }

  // Track P2 (`MHC_SP=1`): embed each rank's owned token slices into compact `c_streams` and run layer 0's
  // pre-attention `mhc_pre_norm_chunk` + in-place `allgather_bf16` into `c_ain` (overlapped across groups when
  // `pf_overlap == true`).
  void sp_embed_and_pre0(int cs, int C) {
    if (!brg_fab) throw std::runtime_error("P2 mHC SP: bulk fabric not started");
    const int H = c.H;
    const long long sH = static_cast<long long>(c.HC) * H;
    const Layer& l0 = L[0];
    const auto groups = glm53_owner::sp_groups(C, rank, kGatherRows, pf_overlap);
    for (int gi = 0; gi < static_cast<int>(groups.size()); ++gi) {
      const auto& g = groups[static_cast<size_t>(gi)];
      if (g.r_valid > 0) {
        bf16* cs_g = static_cast<bf16*>(c_streams) + static_cast<long long>(g.s_off) * sH;
        CK(mirage_glm53_embed_rows_media(embed, media_slab, teacher + cs + g.r_start, g.r_valid, H, c.HC, cs_g, s));
        CK(mirage_glm53_mhc_pre_norm_chunk(cs_g, g.r_valid, H, l0.hc_attn_fn, l0.hc_attn_base, l0.hc_attn_scale,
                                           c.rms_eps, c.hc_eps, c.iters, l0.in_ln, c.rms_eps, c_mhcpart,
                                           c_postA + static_cast<long long>(g.s_off) * 4,
                                           c_combA + static_cast<long long>(g.s_off) * 16,
                                           static_cast<bf16*>(c_ain) + static_cast<long long>(g.r_start) * H, s));
      }
      bf16* ain_src = static_cast<bf16*>(c_ain) + static_cast<long long>(g.r_start) * H;
      bf16* ain_dst = static_cast<bf16*>(c_ain) + static_cast<long long>(g.g0) * H;
      if (pf_overlap) {
        const int slot = gi & 3;
        CK(cudaEventRecord(ev_pf_pre[slot], s));
        CK(cudaStreamWaitEvent(bulk_stream, ev_pf_pre[slot], 0));
        if (!brg_fab->allgather_bf16(ain_src, ain_dst, static_cast<size_t>(g.Sg) * H, bulk_stream))
          throw std::runtime_error("rdma fabric SP pre0 allgather: " + brg_fab->failure());
      } else {
        if (!brg_fab->allgather_bf16(ain_src, ain_dst, static_cast<size_t>(g.Sg) * H, s))
          throw std::runtime_error("rdma fabric SP pre0 allgather: " + brg_fab->failure());
      }
    }
    if (pf_overlap) {
      CK(cudaEventRecord(ev_pf_done, bulk_stream));
      CK(cudaStreamWaitEvent(s, ev_pf_done, 0));
    }
  }

  // Track P2 (`MHC_SP=1`): unified sublayer epilogue:
  //   [per-group produce c_part] -> RS(FP32->BF16) -> mhc_post (C/4 owned) [+ aux_capture] ->
  //   next mhc_pre_norm_chunk / final hc_mean_rows (C/4 owned) -> in-place AG(BF16) into `ag_buf`.
  // Overlaps `produce_group`, `mhc_post`, `mhc_pre_norm_chunk` on `s` with `RS` and `AG` on `bulk_stream` when
  // `pf_overlap == true`; runs synchronously on `s` when `pf_overlap == false`.
  template <class ProduceGroupFn, class PostAndNextPreFn>
  void sp_sublayer_epilogue(const std::vector<glm53_owner::SpGroup>& groups, bool per_group_produce,
                            ProduceGroupFn&& produce_group, PostAndNextPreFn&& post_and_next_pre, bf16* ag_buf) {
    if (!brg_fab) throw std::runtime_error("P2 mHC SP: bulk fabric not started");
    const int H = c.H;
    const int ng = static_cast<int>(groups.size());
    if (ng == 0) return;
    if (!pf_overlap) {
      bf16* gbuf = sp_gath_slot(0);
      for (const auto& g : groups) {
        if (per_group_produce) produce_group(g);
        if (4 * g.Sg > g.Rg)
          CK(cudaMemsetAsync(c_part + static_cast<long long>(g.g0 + g.Rg) * H, 0,
                             static_cast<size_t>(4 * g.Sg - g.Rg) * H * 4, s));
        if (!brg_fab->reduce_scatter_f32_to_bf16(c_part + static_cast<long long>(g.g0) * H, gbuf,
                                                 static_cast<size_t>(4 * g.Sg) * H, s))
          throw std::runtime_error("rdma fabric SP reduce_scatter: " + brg_fab->failure());
        post_and_next_pre(g, gbuf, nullptr);
        if (!brg_fab->allgather_bf16(ag_buf + static_cast<long long>(g.r_start) * H,
                                     ag_buf + static_cast<long long>(g.g0) * H, static_cast<size_t>(g.Sg) * H, s))
          throw std::runtime_error("rdma fabric SP allgather: " + brg_fab->failure());
      }
      return;
    }
    if (!per_group_produce) {
      const auto& gl = groups.back();
      if (4 * gl.Sg > gl.Rg)
        CK(cudaMemsetAsync(c_part + static_cast<long long>(gl.g0 + gl.Rg) * H, 0,
                           static_cast<size_t>(4 * gl.Sg - gl.Rg) * H * 4, s));
      CK(cudaEventRecord(ev_pf_comp[0], s));
      CK(cudaStreamWaitEvent(bulk_stream, ev_pf_comp[0], 0));
    }
    for (int gi = 0; gi < ng; ++gi) {
      const auto& g = groups[static_cast<size_t>(gi)];
      const int slot = gi & 3, buf = gi & 1;
      if (per_group_produce) {
        produce_group(g);
        if (4 * g.Sg > g.Rg)
          CK(cudaMemsetAsync(c_part + static_cast<long long>(g.g0 + g.Rg) * H, 0,
                             static_cast<size_t>(4 * g.Sg - g.Rg) * H * 4, s));
        CK(cudaEventRecord(ev_pf_comp[slot], s));
      }
      if (gi >= 2) CK(cudaStreamWaitEvent(bulk_stream, ev_pf_gath_free[buf], 0));
      if (per_group_produce) CK(cudaStreamWaitEvent(bulk_stream, ev_pf_comp[slot], 0));
      if (!brg_fab->reduce_scatter_f32_to_bf16(c_part + static_cast<long long>(g.g0) * H, sp_gath_slot(buf),
                                               static_cast<size_t>(4 * g.Sg) * H, bulk_stream))
        throw std::runtime_error("rdma fabric SP reduce_scatter: " + brg_fab->failure());
      CK(cudaEventRecord(ev_pf_rs[slot], bulk_stream));
      if (gi >= 1) {
        const int prev = gi - 1, pslot = prev & 3, pbuf = prev & 1;
        const auto& pg = groups[static_cast<size_t>(prev)];
        CK(cudaStreamWaitEvent(s, ev_pf_rs[pslot], 0));
        post_and_next_pre(pg, sp_gath_slot(pbuf), ev_pf_gath_free[pbuf]);
        CK(cudaEventRecord(ev_pf_pre[pslot], s));
        CK(cudaStreamWaitEvent(bulk_stream, ev_pf_pre[pslot], 0));
        if (!brg_fab->allgather_bf16(ag_buf + static_cast<long long>(pg.r_start) * H,
                                     ag_buf + static_cast<long long>(pg.g0) * H, static_cast<size_t>(pg.Sg) * H,
                                     bulk_stream))
          throw std::runtime_error("rdma fabric SP allgather: " + brg_fab->failure());
      }
    }
    const int last = ng - 1, lslot = last & 3, lbuf = last & 1;
    const auto& lg = groups[static_cast<size_t>(last)];
    CK(cudaStreamWaitEvent(s, ev_pf_rs[lslot], 0));
    post_and_next_pre(lg, sp_gath_slot(lbuf), nullptr);
    CK(cudaEventRecord(ev_pf_pre[lslot], s));
    CK(cudaStreamWaitEvent(bulk_stream, ev_pf_pre[lslot], 0));
    if (!brg_fab->allgather_bf16(ag_buf + static_cast<long long>(lg.r_start) * H,
                                 ag_buf + static_cast<long long>(lg.g0) * H, static_cast<size_t>(lg.Sg) * H,
                                 bulk_stream))
      throw std::runtime_error("rdma fabric SP allgather: " + brg_fab->failure());
    CK(cudaEventRecord(ev_pf_done, bulk_stream));
    CK(cudaStreamWaitEvent(s, ev_pf_done, 0));
  }
#endif

  // Fast prefill phase 2c: the TP gather and post-block of C chunk rows in groups of <= kGatherRows through the bulk
  // ring: the gathered bytes are the partials every rank holds (part [C][H] FP32), laid out [world][rows][H] as the
  // decode ring lays out a sub-span's, so mhc_post_gathered over a group's rows sums each element's same values in
  // the same rank order. res / out: the post-block's residual streams and output, [C][HC*H] BF16.
  void gather_post_groups(const float* part, const bf16* res, const float* post, const float* comb, bf16* out, int C) {
#ifdef MIRAGE_HAVE_RDMA_GATHER
    const int H = c.H;
    const long long sH = static_cast<long long>(c.HC) * H;
#ifdef MIRAGE_HAVE_RDMA_FABRIC
    if (brg_fab) {
      if (pf_overlap) {
        const int W = glm53_owner::sp_group_width(C, kGatherRows, true);
        const size_t slot_elems = static_cast<size_t>(std::min(chunk, kGatherRows)) * H;
        bf16* gath_base = reinterpret_cast<bf16*>(c_gath);
        CK(cudaEventRecord(ev_pf_comp[0], s));
        CK(cudaStreamWaitEvent(bulk_stream, ev_pf_comp[0], 0));
        int prev_g0 = 0, prev_Rg = 0, prev_num_ag = 0;
        mirage::tp2_serving::RdmaFabric::AgWaveRange prev_ranges[kMaxPfAgWaves]{};
        int gi = 0;
        for (int g0 = 0; g0 < C; g0 += W, ++gi) {
          const int Rg = std::min(W, C - g0);
          const int slot = gi & 3, buf = gi & 1;
          bf16* gbuf = gath_base + static_cast<size_t>(buf) * slot_elems;
          if (gi >= 2) CK(cudaStreamWaitEvent(bulk_stream, ev_pf_gath_free[buf], 0));
          void* ag_ev_ptrs[kMaxPfAgWaves];
          for (int w = 0; w < kMaxPfAgWaves; ++w) ag_ev_ptrs[w] = ev_pf_ag[slot][w];
          mirage::tp2_serving::RdmaFabric::AgWaveRange cur_ranges[kMaxPfAgWaves]{};
          int cur_num_ag = 0;
          if (!brg_fab->allreduce_f32_to_bf16_rs_ag_streamed(part + static_cast<long long>(g0) * H, gbuf, Rg, H,
                                                             bulk_stream, ev_pf_rs[slot], ag_ev_ptrs, cur_ranges,
                                                             kMaxPfAgWaves, &cur_num_ag))
            throw std::runtime_error("rdma fabric bulk streamed rs+ag: " + brg_fab->failure());
          if (gi >= 1) {
            const int prev = gi - 1, pslot = prev & 3, pbuf = prev & 1;
            consume_streamed_mhc_post(gath_base + static_cast<size_t>(pbuf) * slot_elems, res + prev_g0 * sH,
                                      post + static_cast<long long>(prev_g0) * 4,
                                      comb + static_cast<long long>(prev_g0) * 16, out + prev_g0 * sH, prev_Rg, pslot,
                                      prev_ranges, prev_num_ag);
            CK(cudaEventRecord(ev_pf_gath_free[pbuf], s));
          }
          prev_g0 = g0;
          prev_Rg = Rg;
          prev_num_ag = cur_num_ag;
          for (int w = 0; w < cur_num_ag; ++w) prev_ranges[w] = cur_ranges[w];
        }
        if (gi > 0) {
          const int last = gi - 1, lslot = last & 3, lbuf = last & 1;
          consume_streamed_mhc_post(gath_base + static_cast<size_t>(lbuf) * slot_elems, res + prev_g0 * sH,
                                    post + static_cast<long long>(prev_g0) * 4,
                                    comb + static_cast<long long>(prev_g0) * 16, out + prev_g0 * sH, prev_Rg, lslot,
                                    prev_ranges, prev_num_ag);
        }
        return;
      }
      for (int g0 = 0; g0 < C; g0 += kGatherRows) {
        const int Rg = std::min(kGatherRows, C - g0);
        if (!brg_fab->allreduce_f32_to_bf16(part + static_cast<long long>(g0) * H, c_gath,
                                            static_cast<size_t>(Rg) * H, s))
          throw std::runtime_error("rdma fabric bulk allreduce: " + brg_fab->failure());
        CK(mirage_glm53_mhc_post(c_gath, res + g0 * sH, post + static_cast<long long>(g0) * 4,
                                 comb + static_cast<long long>(g0) * 16, Rg, H, out + g0 * sH, s));
      }
      return;
    }
#endif
    if (!brg) throw std::runtime_error("phase 2c: no bulk ring (MIRAGE_GLM53_GATHER_BULK=1 starts it with the engine)");
    for (int g0 = 0; g0 < C; g0 += kGatherRows) {
      const int Rg = std::min(kGatherRows, C - g0);
      if (!brg->gather(part + static_cast<long long>(g0) * H, c_gath, static_cast<size_t>(Rg) * H * sizeof(float), s))
        throw std::runtime_error("rdma bulk gather: " + brg->failure());
      CK(mirage_glm53_mhc_post_gathered(c_gath, world, res + g0 * sH, post + static_cast<long long>(g0) * 4,
                                        comb + static_cast<long long>(g0) * 16, Rg, H, out + g0 * sH, nullptr, s));
    }
#else
    (void)part; (void)res; (void)post; (void)comb; (void)out; (void)C;
    throw std::runtime_error("phase 2c needs an RDMA build");
#endif
  }

  void gather_lists_on(int s4, int kw, cudaStream_t stream) {
#ifdef MIRAGE_HAVE_RDMA_GATHER
    const size_t part = glm53_owner::idx_part_bytes(s4, kw);
#ifdef MIRAGE_HAVE_RDMA_FABRIC
    if (brg_fab) {
      if (!brg_fab->gather(c_lists + glm53_owner::idx_part_offset(rank, s4, kw), c_lists, part, stream))
        throw std::runtime_error("rdma fabric bulk gather: " + brg_fab->failure());
      return;
    }
#endif
    if (!brg) throw std::runtime_error("phase 3.1: no bulk ring (MIRAGE_GLM53_GATHER_BULK=1 starts it with the engine)");
    if (!brg->gather(c_lists + glm53_owner::idx_part_offset(rank, s4, kw), c_lists, part, stream))
      throw std::runtime_error("rdma bulk gather: " + brg->failure());
#else
    (void)s4; (void)kw; (void)stream;
    throw std::runtime_error("phase 3.1 needs an RDMA build");
#endif
  }
  void gather_lists(int s4, int kw) { gather_lists_on(s4, kw, s); }

  // Fast prefill phase 2b's arena: the elements one chunk row needs, the larger of a KDA and a DSA layer's activations.
  long long arena_row_elems() const {
    const long long n = static_cast<long long>(c.kh) * c.kd;
    const long long kda = 3 * n + c.kh + 128 + 128 + 3 * n;  // raw, b, g_a, f_a, f_b, g_b, normed
    const long long dsa = 2LL * c.q_lora + c.kv_lora + 32 + 128 + 128 + 2LL * c.mla_h * 256 + 32 * 128;
    return std::max(kda, dsa);
  }
  // Region of the arena that starts `elems_before` row-elements in: [chunk][width] BF16 (rows 16-byte aligned: every
  // width is a multiple of 8).
  bf16* arena_at(long long elems_before) const {
    return static_cast<bf16*>(c_arena) + static_cast<long long>(chunk) * elems_before;
  }

  // Wave 2 lossless cuBLAS prefill projection dispatchers (default ON for C >= 256; MIRAGE_GLM53_CUBLAS_PREFILL=0
  // reverts 100% bit-exact to gemm_exact.cu). Reuses idle gg_acc for FP8 -> BF16 weight staging (0 extra VRAM).
  bool use_cublas_prefill(int C) const { return cublas_prefill && cublas.ready() && C >= 256; }
  void w8a16_chunk(const void* x, long long ldx, int rows, int k, const void* w, const float* row_scale, float scale,
                   int n, void* y, long long ldy, int out_f32, bool allow_cublas) {
    if (allow_cublas && cublas.ready()) {
      glm53_cublas::w8a16_gemm(cublas, x, ldx, rows, k, w, row_scale, scale, n, y, ldy, out_f32, gg_acc, gg_acc_bytes,
                               s);
    } else {
      CK(mirage_glm53_w8a16_gemm_exact(x, ldx, rows, k, w, row_scale, scale, n, y, ldy, out_f32, s));
    }
  }
  void w8a16_chunk_multi(const void* x, long long ldx, int rows, int k, const mirage_glm53_gemv_seg* segs, int count,
                         bool allow_cublas) {
    if (allow_cublas && cublas.ready()) {
      glm53_cublas::w8a16_gemm_multi(cublas, x, ldx, rows, k, segs, count, gg_acc, gg_acc_bytes, s);
    } else {
      CK(mirage_glm53_w8a16_gemm_exact_multi(x, ldx, rows, k, segs, count, s));
    }
  }
  void bf16_chunk(const void* x, long long ldx, int rows, int k, const void* w, int n, void* y, long long ldy,
                  int out_f32, bool allow_cublas) {
    if (allow_cublas && cublas.ready()) {
      glm53_cublas::bf16_gemm(cublas, x, ldx, rows, k, w, n, y, ldy, out_f32);
    } else {
      CK(mirage_glm53_bf16_gemm_exact(x, ldx, rows, k, w, n, y, ldy, out_f32, s));
    }
  }

  // Fast prefill phase 2b: attention compute up to `o_proj` (returns `o_in` and its inner width `o_k` in `c_arena` so
  // Track P2 overlap can pipeline `o_proj` waves with bulk-ring RS / RS+AG while remaining 100% bit-identical).
  void attention_chunk_pre_o(const Layer& l, int cs, int C, const bf16*& o_in, int& o_k) {
    const int H = c.H, nsub = (C + 15) / 16;
    const auto* ain = static_cast<const bf16*>(c_ain);
    const bool use_blas = use_cublas_prefill(C);
    if (l.kda) {
      const int n = c.kh * c.kd;
      bf16* raw_p = kda_rows<bf16>(kda_raw, l.kda_index, 0, 3 * n);
      bf16* f_p = kda_rows<bf16>(kda_f, l.kda_index, 0, n);
      bf16* b_p = kda_rows<bf16>(kda_b, l.kda_index, 0, c.kh);
      long long o = 0;
      bf16* x_raw = arena_at(o); o += 3LL * n;
      bf16* x_b = arena_at(o); o += c.kh;
      bf16* x_ga = arena_at(o); o += 128;
      bf16* x_fa = arena_at(o); o += 128;
      bf16* x_fn = arena_at(o); o += n;
      bf16* x_gb = arena_at(o); o += n;
      bf16* x_kn = arena_at(o);
      const mirage_glm53_gemv_seg in8[3] = {{l.qkv, l.qkv_rs, 0.0f, 3 * n, x_raw, 3 * n, 0},
                                            {l.b_proj, nullptr, l.b_s, c.kh, x_b, c.kh, 0},
                                            {l.g_a, nullptr, l.g_a_s, 128, x_ga, 128, 0}};
      w8a16_chunk_multi(ain, H, C, H, in8, 3, use_blas);
      bf16_chunk(ain, H, C, H, l.f_a, 128, x_fa, 128, 0, use_blas);
      bf16_chunk(x_fa, 128, C, 128, l.f_b, n, x_fn, n, 0, use_blas);
      w8a16_chunk(x_ga, 128, C, 128, l.g_b, nullptr, l.g_b_s, n, x_gb, n, 0, use_blas);
      if (kda_chunk) {
        // Prefill #1 + Wave 2 WY: single-launch conv (flushes *n_pend + C rows in-place), then either Chunk-32 WY
        // Dual-TF32 Tensor-Core KDA (C >= 128, reusing idle gg_acc) or sequential bit-exact kda_recurrent_chunk.
        CK(mirage_glm53_kda_conv_chunk(raw_p, x_raw, n_pend, C, 3 * n, l.conv_state, l.conv, conv_out, x_raw, s));
        const bool use_wy = kda_wy && C >= 128 &&
                            mirage_glm53_kda_wy_workspace_bytes(c.kh, C) <= gg_acc_bytes;
        if (use_wy) {
          CK(mirage_glm53_kda_recurrent_wy(conv_out, x_raw, 3 * n, c.kh, f_p, x_fn, n, b_p, x_b, c.kh, l.dt_bias,
                                           l.a_log, c.lower, l.rec_state, x_kn, n, n_pend, C, gg_acc, gg_acc_bytes, s));
        } else {
          CK(mirage_glm53_kda_recurrent_chunk(conv_out, x_raw, 3 * n, c.kh, f_p, x_fn, n, b_p, x_b, c.kh, l.dt_bias,
                                              l.a_log, c.lower, l.rec_state, x_kn, n, n_pend, C, s));
        }
        CK(mirage_glm53_gated_rmsnorm_rows(x_kn, x_gb, l.o_norm, c.rms_eps, x_kn, c.kh, C, s));
      } else {
        for (int ss = 0; ss < nsub; ++ss) {  // sub-span fallback: ss == 0 flushes *n_pend pending rows; ss > 0 uses null
          const long long off = static_cast<long long>(ss) * 16;
          const int R = std::min(16, C - ss * 16);
          const int* np_ptr = ss == 0 ? n_pend : nullptr;
          CK(mirage_glm53_kda_conv_span(raw_p, x_raw + off * 3 * n, np_ptr, R, 3 * n, l.conv_state, l.conv, conv_out, 1,
                                        nullptr, s));
          CK(mirage_glm53_kda_recurrent_span(conv_out, 3 * n, c.kh, f_p, x_fn + off * n, n, b_p, x_b + off * c.kh, c.kh,
                                             l.dt_bias, l.a_log, c.lower, l.rec_state, core, n, np_ptr, R, 1, nullptr,
                                             s));
          CK(mirage_glm53_gated_rmsnorm_rows(core, x_gb + off * n, l.o_norm, c.rms_eps, x_kn + off * n, c.kh, R, s));
        }
      }
      o_in = x_kn;
      o_k = n;
      return;
    }
    const long long qh = static_cast<long long>(c.mla_h) * 256;
    long long o = 0;
    bf16* x_qa = arena_at(o); o += c.q_lora;
    bf16* x_kva = arena_at(o); o += c.kv_lora;
    bf16* x_wp = arena_at(o); o += 32;
    bf16* x_wk = arena_at(o); o += 128;
    bf16* x_ig = arena_at(o); o += 128;
    bf16* x_qr = arena_at(o); o += c.q_lora;
    bf16* x_qb = arena_at(o); o += qh;
    bf16* x_wqb = arena_at(o); o += 32 * 128;
    bf16* x_att = arena_at(o);
    const mirage_glm53_gemv_seg in8[4] = {{l.q_a, nullptr, l.q_a_s, c.q_lora, x_qa, c.q_lora, 0},
                                          {l.kv_a, nullptr, l.kv_a_s, c.kv_lora, x_kva, c.kv_lora, 0},
                                          {l.wproj, nullptr, l.wproj_s, 32, x_wp, 32, 0},
                                          {l.wk, nullptr, l.wk_s, 128, x_wk, 128, 0}};
    w8a16_chunk_multi(ain, H, C, H, in8, 4, use_blas);
    bf16_chunk(ain, H, C, H, l.idx_gate, 128, x_ig, 128, 0, use_blas);
    if (dsa_chunk) {
      CK(mirage_glm53_rmsnorm(x_qa, c.q_lora, l.q_a_ln, C, c.q_lora, c.rms_eps, x_qr, c.q_lora, s));
    } else {
      for (int ss = 0; ss < nsub; ++ss) {  // qr = rmsnorm(q_a), the 16-row calls attention() makes
        const long long off = static_cast<long long>(ss) * 16;
        CK(mirage_glm53_rmsnorm(x_qa + off * c.q_lora, c.q_lora, l.q_a_ln, std::min(16, C - ss * 16), c.q_lora,
                                c.rms_eps, x_qr + off * c.q_lora, c.q_lora, s));
      }
    }
    const mirage_glm53_gemv_seg qr8[2] = {{l.q_b, nullptr, l.q_b_s, c.mla_h * 256, x_qb, c.mla_h * 256, 0},
                                          {l.wq_b, nullptr, l.wq_b_s, 32 * 128, x_wqb, 32 * 128, 0}};
    w8a16_chunk_multi(x_qr, c.q_lora, C, c.q_lora, qr8, 2, use_blas);
    // Helper (Prefill #4): write all C latents & pool keys in O(1) launches (100% bit-exact with 256x16-row loop,
    // including idx_ring's surviving 32 ring rows, position tags, and head-pool tag verification).
    auto write_dsa_chunk_caches = [&]() {
      const SlotState& st = slots.at(static_cast<size_t>(bound));
      CK(mirage_glm53_rmsnorm(x_kva, c.kv_lora, l.kv_a_ln, C, c.kv_lora, c.rms_eps,
                              static_cast<bf16*>(l.latent) + static_cast<long long>(cs) * c.kv_lora, c.kv_lora, s));
      // x_att ([C][mla_h*256] BF16) is idle until sparse_mla -> reuse as non-aliasing layernorm(x_wk) scratch.
      CK(mirage_glm53_layernorm(x_wk, 128, l.k_norm_w, l.k_norm_b, C, 128, 1e-6f, x_att, 128, s));
      if (!idx_ring) {
        chunk_set_state(cs, 1);
        index_entries(st, l, x_att, x_ig, C, state, s);
      } else {
        const int r_head = std::min(C, (4 - (cs % 4)) % 4);
        if (r_head > 0) {
          chunk_set_state(cs, r_head);
          index_entries(st, l, x_att, x_ig, r_head, state, s);
        }
        const int rem = C - r_head;
        if (rem > 0) {
          constexpr int kRing = glm53_entry_ring::kEntryRingRows;
          int abs_tail = (cs + C - std::min(rem, kRing)) & ~3;
          if (abs_tail < cs + r_head) abs_tail = cs + r_head;
          const int ring_off = abs_tail - cs;
          const int mid_pools = (ring_off - r_head) / 4;
          if (mid_pools > 0) {
            CK(mirage_glm53_pool_key_direct(x_att + static_cast<long long>(r_head) * 128,
                                            x_ig + static_cast<long long>(r_head) * 128, l.idx_ape,
                                            (cs + r_head) / 4, mid_pools, l.pool_keys, s));
          }
          for (int off = ring_off; off < C; off += 16) {
            const int R = std::min(16, C - off);
            chunk_set_state(cs + off, R);
            index_entries(st, l, x_att + static_cast<long long>(off) * 128, x_ig + static_cast<long long>(off) * 128, R,
                          state, s);
          }
        }
      }
    };
    const int kw = c.idx_topk + 3;  // a row's selected tokens
    const glm53_owner::IdxPlan ip = glm53_owner::idx_plan(C, world, idx_min_rows);
    if (idx_owner && ip.on) {
      // Fast prefill phase 3, P3.1: selections read only complete pools <= pos and MLA reads only positions <= pos.
      if (dsa_chunk) {
        write_dsa_chunk_caches();
      } else {
        for (int ss = 0; ss < nsub; ++ss) {  // 1. every sub-span in order: today's position writes
          const long long off = static_cast<long long>(ss) * 16;
          const int R = std::min(16, C - ss * 16);
          chunk_set_state(cs + ss * 16, R);
          CK(mirage_glm53_rmsnorm(x_kva + off * c.kv_lora, c.kv_lora, l.kv_a_ln, R, c.kv_lora, c.rms_eps, tmp3,
                                  c.kv_lora, s));
          CK(mirage_glm53_write_at_pos_rows(tmp3, R, c.kv_lora, state, l.latent, c.kv_lora, s));
          CK(mirage_glm53_layernorm(x_wk + off * 128, 128, l.k_norm_w, l.k_norm_b, R, 128, 1e-6f, tmp3, 128, s));
          index_entries(slots.at(static_cast<size_t>(bound)), l, tmp3, x_ig + off * 128, R, state, s);
        }
      }
      for (int ss : glm53_owner::idx_owned(rank, world, nsub)) {  // 2. this rank's sub-spans: today's selection call
        const long long off = static_cast<long long>(ss) * 16;
        const int R = std::min(16, C - ss * 16);
        chunk_set_state(cs + ss * 16, R);
        CK(mirage_glm53_indexer_select_rows_exact(x_wqb + off * 32 * 128, x_wp + off * 32, l.pool_keys, state, R,
                                                  max_tokens / 4, c.idx_topk, idx_scores,
                                                  c_lists + glm53_owner::idx_lists_row(ss, world, ip.s4) * kw, nullptr,
                                                  idx_ws, s));
      }
      const bool ov_lists = dsa_chunk && mla_chunk && pf_overlap && bulk_stream != nullptr;
      if (ov_lists) {
        // Prefill #4: overlap bulk RDMA gather_lists on bulk_stream with data-independent group-0 q_absorb_chunk on s.
        CK(cudaEventRecord(ev_pf_comp[0], s));
        CK(cudaStreamWaitEvent(bulk_stream, ev_pf_comp[0], 0));
        gather_lists_on(ip.s4, kw, bulk_stream);
        CK(cudaEventRecord(ev_pf_done, bulk_stream));
        const int G0 = std::min(kMlaRows, C);
        CK(mirage_glm53_sparse_mla_q_absorb(x_qb, G0, c.mla_h, l.kv_b16, 0, c_qlat, s));
        CK(cudaStreamWaitEvent(s, ev_pf_done, 0));
        CK(mirage_glm53_sparse_mla_chunk_owner_after_absorb(G0, c.mla_h, l.kv_b16, 0, l.latent, c_lists, kw, 0, world,
                                                            ip.s4, mla_scratch, c_qlat, c_olat, x_att, s));
        for (int g0 = G0; g0 < C; g0 += kMlaRows) {
          const int G = std::min(kMlaRows, C - g0);
          CK(mirage_glm53_sparse_mla_chunk_owner(x_qb + static_cast<long long>(g0) * qh, G, c.mla_h, l.kv_b16, 0,
                                                 l.latent, c_lists, kw, g0 / 16, world, ip.s4, mla_scratch, c_qlat,
                                                 c_olat, x_att + static_cast<long long>(g0) * qh, s));
        }
      } else {
        gather_lists(ip.s4, kw);  // 3. every rank's part, in place
        if (mla_chunk) {  // 4. Track P2: IDX_OWNER=1 + MLA_CHUNK=1 composition (zero-copy direct read from c_lists)
          for (int g0 = 0; g0 < C; g0 += kMlaRows) {
            const int G = std::min(kMlaRows, C - g0);
            CK(mirage_glm53_sparse_mla_chunk_owner(x_qb + static_cast<long long>(g0) * qh, G, c.mla_h, l.kv_b16, 0,
                                                   l.latent, c_lists, kw, g0 / 16, world, ip.s4, mla_scratch, c_qlat,
                                                   c_olat, x_att + static_cast<long long>(g0) * qh, s));
          }
        } else {
          for (int ss = 0; ss < nsub; ++ss) {  // 4. every sub-span: today's sparse MLA on its lists (it reads no state)
            const long long off = static_cast<long long>(ss) * 16;
            const int R = std::min(16, C - ss * 16);
            CK(mirage_glm53_sparse_mla_rows(x_qb + off * qh, R, c.mla_h, l.kv_b16, 0, l.latent,
                                            c_lists + glm53_owner::idx_lists_row(ss, world, ip.s4) * kw, kw,
                                            mla_scratch, x_att + off * qh, nullptr, s));
          }
        }
      }
      // 5. the exit re-seed, every rank: the header (8 words, 16 token words) as the loop below leaves it
      for (const glm53_owner::SetState& rs : glm53_owner::idx_reseed(C)) chunk_set_state(cs + rs.off, rs.rows);
    } else if (dsa_chunk) {
      write_dsa_chunk_caches();
      for (int ss = 0; ss < nsub; ++ss) {
        const long long off = static_cast<long long>(ss) * 16;
        const int R = std::min(16, C - ss * 16);
        const int g0 = mla_chunk ? (ss * 16 / kMlaRows) * kMlaRows : 0;
        int* tk = mla_chunk ? c_topk + static_cast<long long>(ss * 16 - g0) * kw : topk;
        chunk_set_state(cs + ss * 16, R);
        if (idx_exact_prefill)
          CK(mirage_glm53_indexer_select_rows_exact(x_wqb + off * 32 * 128, x_wp + off * 32, l.pool_keys, state, R,
                                                    max_tokens / 4, c.idx_topk, idx_scores, tk, nullptr, idx_ws, s));
        else
          CK(mirage_glm53_indexer_select_rows(x_wqb + off * 32 * 128, x_wp + off * 32, l.pool_keys, state, R,
                                              max_tokens / 4, c.idx_topk, idx_scores, tk, nullptr, s));
        if (!mla_chunk) {
          CK(mirage_glm53_sparse_mla_rows(x_qb + off * qh, R, c.mla_h, l.kv_b16, 0, l.latent, topk, kw, mla_scratch,
                                          x_att + off * qh, nullptr, s));
        } else if (ss * 16 + R == C || (ss * 16 + R) % kMlaRows == 0) {
          const int G = ss * 16 + R - g0;
          CK(mirage_glm53_sparse_mla_chunk(x_qb + static_cast<long long>(g0) * qh, G, c.mla_h, l.kv_b16, 0, l.latent,
                                           c_topk, kw, mla_scratch, c_qlat, c_olat,
                                           x_att + static_cast<long long>(g0) * qh, s));
        }
      }
    } else
    for (int ss = 0; ss < nsub; ++ss) {  // the position caches: each sub-span writes, then reads, in order
      const long long off = static_cast<long long>(ss) * 16;
      const int R = std::min(16, C - ss * 16);
      // phase 2e: this sub-span's selection goes to its rows of the group's c_topk; the group's MLA runs after its last
      // sub-span (row p reads only selected positions <= p, all written by then; later groups' writes come after)
      const int g0 = mla_chunk ? (ss * 16 / kMlaRows) * kMlaRows : 0;
      int* tk = mla_chunk ? c_topk + static_cast<long long>(ss * 16 - g0) * kw : topk;
      chunk_set_state(cs + ss * 16, R);
      CK(mirage_glm53_rmsnorm(x_kva + off * c.kv_lora, c.kv_lora, l.kv_a_ln, R, c.kv_lora, c.rms_eps, tmp3, c.kv_lora, s));
      CK(mirage_glm53_write_at_pos_rows(tmp3, R, c.kv_lora, state, l.latent, c.kv_lora, s));
      CK(mirage_glm53_layernorm(x_wk + off * 128, 128, l.k_norm_w, l.k_norm_b, R, 128, 1e-6f, tmp3, 128, s));
      index_entries(slots.at(static_cast<size_t>(bound)), l, tmp3, x_ig + off * 128, R, state, s);
      if (idx_exact_prefill)
        CK(mirage_glm53_indexer_select_rows_exact(x_wqb + off * 32 * 128, x_wp + off * 32, l.pool_keys, state, R,
                                                  max_tokens / 4, c.idx_topk, idx_scores, tk, nullptr, idx_ws, s));
      else
        CK(mirage_glm53_indexer_select_rows(x_wqb + off * 32 * 128, x_wp + off * 32, l.pool_keys, state, R,
                                            max_tokens / 4, c.idx_topk, idx_scores, tk, nullptr, s));
      if (!mla_chunk) {
        CK(mirage_glm53_sparse_mla_rows(x_qb + off * qh, R, c.mla_h, l.kv_b16, 0, l.latent, topk, kw, mla_scratch,
                                        x_att + off * qh, nullptr, s));
      } else if (ss * 16 + R == C || (ss * 16 + R) % kMlaRows == 0) {  // the group's last sub-span
        const int G = ss * 16 + R - g0;
        CK(mirage_glm53_sparse_mla_chunk(x_qb + static_cast<long long>(g0) * qh, G, c.mla_h, l.kv_b16, 0, l.latent,
                                         c_topk, kw, mla_scratch, c_qlat, c_olat, x_att + static_cast<long long>(g0) * qh,
                                         s));
      }
    }
    o_in = x_att;
    o_k = c.mla_h * 256;
  }

  void attention_chunk(const Layer& l, int cs, int C) {
    const bf16* o_in = nullptr;
    int o_k = 0;
    attention_chunk_pre_o(l, cs, C, o_in, o_k);
    w8a16_chunk(o_in, o_k, C, o_k, l.o_proj, nullptr, l.o_s, c.H, c_part, c.H, 1, use_cublas_prefill(C));
  }

  // One layer over the whole chunk: attention + both mHC sublayers per 16-row sub-span, the routed MoE batched across
  // the chunk (dense layers have no routed experts, so they stay on moe_rows per sub-span). The TP gather of the MoE
  // output runs per 16-row slice (<= the RDMA gather's payload cap), reusing the span path's gather unchanged.
  void prefill_chunk_layer(const Layer& l, int li, int cs, int C) {
    const int H = c.H;
    const long long sH = static_cast<long long>(c.HC) * H;  // stride of one row in c_streams / c_mid
    const int nsub = (C + 15) / 16;  // the last sub-span holds C % 16 rows when C is not a multiple of 16
#ifdef MIRAGE_HAVE_RDMA_FABRIC
    if (mhc_sp) {
      // Track P2 (`MIRAGE_GLM53_MHC_SP=1`): each rank owns ceil(C / 4) compact rows of `c_streams`/`c_mid` and
      // executes `mhc_post`, `mhc_pre_norm_chunk`, `aux_capture`, and final `hc_mean_rows` only on its owned slice
      // (`4x` less mHC compute & `-220 MiB/rank` scratch at C=4096). `c_ain`, `c_postA`, `c_combA` for this layer are
      // already prepared by `sp_embed_and_pre0` (li == 0) or layer `li - 1`'s FFN epilogue (li > 0).
      bf16* CS0 = static_cast<bf16*>(c_streams);
      bf16* CM0 = static_cast<bf16*>(c_mid);
      const auto groups = glm53_owner::sp_groups(C, rank, kGatherRows, pf_overlap);
      const bf16* o_in = nullptr;
      int o_k = 0;
      attention_chunk_pre_o(l, cs, C, o_in, o_k);
      const bool blas_o = use_cublas_prefill(C) &&
                          static_cast<size_t>(H) * static_cast<size_t>(o_k) * 2ULL <= gg_acc_bytes;
      if (blas_o) CK(mirage_glm53_deq_fp8_to_bf16(l.o_proj, nullptr, l.o_s, H, o_k, gg_acc, s));
      sp_sublayer_epilogue(
          groups, true,
          [&](const glm53_owner::SpGroup& g) {
            if (blas_o)
              glm53_cublas::bf16_gemm(cublas, o_in + static_cast<long long>(g.g0) * o_k, o_k, g.Rg, o_k, gg_acc, H,
                                      c_part + static_cast<long long>(g.g0) * H, H, 1);
            else
              CK(mirage_glm53_w8a16_gemm_exact(o_in + static_cast<long long>(g.g0) * o_k, o_k, g.Rg, o_k, l.o_proj,
                                               nullptr, l.o_s, H, c_part + static_cast<long long>(g.g0) * H, H, 1, s));
          },
          [&](const glm53_owner::SpGroup& g, const bf16* gbuf, cudaEvent_t free_ev) {
            if (g.r_valid > 0)
              CK(mirage_glm53_mhc_post(gbuf, CS0 + static_cast<long long>(g.s_off) * sH,
                                       c_postA + static_cast<long long>(g.s_off) * 4,
                                       c_combA + static_cast<long long>(g.s_off) * 16, g.r_valid, H,
                                       CM0 + static_cast<long long>(g.s_off) * sH, s));
            if (free_ev) CK(cudaEventRecord(free_ev, s));
            if (g.r_valid > 0)
              CK(mirage_glm53_mhc_pre_norm_chunk(CM0 + static_cast<long long>(g.s_off) * sH, g.r_valid, H, l.hc_ffn_fn,
                                                 l.hc_ffn_base, l.hc_ffn_scale, c.rms_eps, c.hc_eps, c.iters, l.post_ln,
                                                 c.rms_eps, c_mhcpart, c_post2 + static_cast<long long>(g.s_off) * 4,
                                                 c_comb2 + static_cast<long long>(g.s_off) * 16,
                                                 static_cast<bf16*>(c_f) + static_cast<long long>(g.r_start) * H, s));
          },
          static_cast<bf16*>(c_f));

      int aux_slot = -1;
      const long long nt = static_cast<long long>(d.on ? d.target_layers.size() : 0);
      if (d.on && c_dX) {
        for (size_t slot = 0; slot < d.target_layers.size(); ++slot)
          if (d.target_layers[slot] == li) aux_slot = static_cast<int>(slot);
      }
      auto post_and_next_attn = [&](const glm53_owner::SpGroup& g, const bf16* gbuf, cudaEvent_t free_ev) {
        if (g.r_valid > 0)
          CK(mirage_glm53_mhc_post(gbuf, CM0 + static_cast<long long>(g.s_off) * sH,
                                   c_post2 + static_cast<long long>(g.s_off) * 4,
                                   c_comb2 + static_cast<long long>(g.s_off) * 16, g.r_valid, H,
                                   CS0 + static_cast<long long>(g.s_off) * sH, s));
        if (free_ev) CK(cudaEventRecord(free_ev, s));
        if (g.r_valid > 0) {
          if (aux_slot >= 0)
            CK(mirage_glm53_aux_capture(CS0 + static_cast<long long>(g.s_off) * sH, g.r_valid, H,
                                        static_cast<bf16*>(c_dX) + static_cast<long long>(g.r_start) * nt * H, nt * H,
                                        aux_slot, s));
          if (li + 1 < c.layers) {
            const Layer& nl = L[static_cast<size_t>(li + 1)];
            CK(mirage_glm53_mhc_pre_norm_chunk(CS0 + static_cast<long long>(g.s_off) * sH, g.r_valid, H, nl.hc_attn_fn,
                                               nl.hc_attn_base, nl.hc_attn_scale, c.rms_eps, c.hc_eps, c.iters,
                                               nl.in_ln, c.rms_eps, c_mhcpart,
                                               c_postA + static_cast<long long>(g.s_off) * 4,
                                               c_combA + static_cast<long long>(g.s_off) * 16,
                                               static_cast<bf16*>(c_ain) + static_cast<long long>(g.r_start) * H, s));
          } else {
            CK(mirage_glm53_hc_mean_rows(CS0 + static_cast<long long>(g.s_off) * sH, g.r_valid, H, c.HC,
                                         static_cast<bf16*>(c_ain) + static_cast<long long>(g.r_start) * H, s));
          }
        }
      };

      if (l.dense) {
        sp_sublayer_epilogue(
            groups, true,
            [&](const glm53_owner::SpGroup& g) {
              if (dense_chunk) {
                CK(mirage_glm53_dense_ffn_chunk(static_cast<bf16*>(c_f) + static_cast<long long>(g.g0) * H, g.Rg,
                                                l.gate_up, l.down, l.sh_scales, c.i_dense, H, c.limit, gg_acc, gg_hq,
                                                c_part + static_cast<long long>(g.g0) * H, s));
              } else {
                for (int off = g.g0; off < g.g0 + g.Rg; off += 16) {
                  const int R = std::min(16, g.g0 + g.Rg - off);
                  CK(mirage_glm53_moe_rows(static_cast<bf16*>(c_f) + static_cast<long long>(off) * H, R, 1,
                                           dense_slot_expert, dense_slot_w, dense_nslots, nullptr, nullptr, nullptr, 1,
                                           c.i_dense, H, l.gate_up, l.down, l.sh_scales, 0, c.limit, hq,
                                           c_part + static_cast<long long>(off) * H, s));
                }
              }
            },
            post_and_next_attn, static_cast<bf16*>(c_ain));
      } else {
        bf16_chunk(c_f, H, C, H, l.router, c.experts, c_rlog, c.experts, 1, use_cublas_prefill(C));
        CK(mirage_glm53_router(c_rlog, l.router_bias, C, c.experts, c.top_k, c.scale, c_idx, c_wt, s));
        if (nvfp4) {
          CK(mirage_glm53_moe_gemm_prep_fp4(c_idx, c_wt, C, c.top_k, c.experts, l.gs4, maxg, gg_scr, gg_ge, gg_pt,
                                            gg_ng, gg_cp, gg_cc, s));
          CK(mirage_glm53_moe_gemm_fp4(c_f, C, c.top_k, maxg, gg_ge, gg_pt, gg_ng, gg_cp, gg_cc, l.q_gu, l.s_gu, l.q_dn,
                                       l.s_dn, l.gs4, c.experts, c.i_moe, H, c.limit, gg_hq, gg_acc, c_part, s));
        } else {
          CK(mirage_glm53_moe_gemm_prep(c_idx, c_wt, C, c.top_k, c.experts, collapse ? 1 : 0, l.ex_scales, l.sh_scales,
                                        maxg, gg_scr, gg_ge, gg_pt, gg_ng, gg_cp, gg_cc, s));
          CK(mirage_glm53_moe_gemm(c_f, C, c.top_k, maxg, gg_ge, gg_pt, gg_ng, gg_cp, gg_cc, l.ex_gu, l.ex_dn,
                                   l.ex_scales, c.experts, c.i_moe, H, l.sh_gu, l.sh_dn, l.sh_scales, collapse ? 1 : 0,
                                   c.limit, gg_hq, gg_acc, c_part, s));
        }
        sp_sublayer_epilogue(groups, false, [](const glm53_owner::SpGroup&) {}, post_and_next_attn,
                             static_cast<bf16*>(c_ain));
      }
      return;
    }
#endif
    if (mhc_chunk) {
      // Fast prefill phase 2a: each mHC pre-block once over the whole chunk (mhc_pre_norm_chunk: the 16-row path's
      // kernels, the same bytes per row), then the per-sub-span work reading its rows of the chunk-wide outputs. No
      // value changes: attention of sub-span s + 1 reads only the layer input (c_streams) and the KDA / DSA state, never
      // sub-span s's mHC outputs, and the FFN-side pre-block needs every row's attention post-block (c_mid) first.
      // Every rank runs the same sequence, so the TP gathers stay in lockstep.
      bf16* CS0 = static_cast<bf16*>(c_streams);
      bf16* CM0 = static_cast<bf16*>(c_mid);
      CK(mirage_glm53_mhc_pre_norm_chunk(CS0, C, H, l.hc_attn_fn, l.hc_attn_base, l.hc_attn_scale, c.rms_eps, c.hc_eps,
                                         c.iters, l.in_ln, c.rms_eps, c_mhcpart, c_postA, c_combA, c_ain, s));
      if (gemm_chunk) {  // phase 2b: the projections chunk-wide (attention_chunk -> c_part), the gathers per sub-span
#ifdef MIRAGE_HAVE_RDMA_FABRIC
        if (gather_bulk && pf_overlap && brg_fab) {
          const bf16* o_in = nullptr;
          int o_k = 0;
          attention_chunk_pre_o(l, cs, C, o_in, o_k);
          o_proj_gather_post_overlap(l, o_in, o_k, CS0, c_postA, c_combA, CM0, C);
        } else
#endif
        {
          attention_chunk(l, cs, C);
          if (gather_bulk) gather_post_groups(c_part, CS0, c_postA, c_combA, CM0, C);  // phase 2c
          else
          for (int ss = 0; ss < nsub; ++ss) {
            const int off = ss * 16, R = std::min(16, C - off);
            allgather_f32(c_part + static_cast<long long>(off) * H, gathered, static_cast<size_t>(R) * H);  // gather_partials' bytes
            CK(mirage_glm53_mhc_post_gathered(gathered, world, CS0 + off * sH, c_postA + static_cast<long long>(off) * 4,
                                              c_combA + static_cast<long long>(off) * 16, R, H, CM0 + off * sH, nullptr, s));
          }
        }
      } else
      for (int ss = 0; ss < nsub; ++ss) {  // attention (row by row through the KDA / DSA state), its gather and post
        const int off = ss * 16, R = std::min(16, C - off);
        chunk_set_state(cs + off, R);
        attention(l, R, false, static_cast<bf16*>(c_ain) + static_cast<long long>(off) * H, false, ss == 0);
        gather_partials(R);
        CK(mirage_glm53_mhc_post_gathered(gathered, world, CS0 + off * sH, c_postA + static_cast<long long>(off) * 4,
                                          c_combA + static_cast<long long>(off) * 16, R, H, CM0 + off * sH, nullptr, s));
      }
      CK(mirage_glm53_mhc_pre_norm_chunk(CM0, C, H, l.hc_ffn_fn, l.hc_ffn_base, l.hc_ffn_scale, c.rms_eps, c.hc_eps,
                                         c.iters, l.post_ln, c.rms_eps, c_mhcpart, c_post2, c_comb2, c_f, s));
      if (l.dense && dense_chunk) {
        CK(mirage_glm53_dense_ffn_chunk(c_f, C, l.gate_up, l.down, l.sh_scales, c.i_dense, H, c.limit, gg_acc, gg_hq,
                                        c_part, s));
        if (gather_bulk) {
          gather_post_groups(c_part, CM0, c_post2, c_comb2, CS0, C);
        } else {
          for (int ss = 0; ss < nsub; ++ss) {
            const int off = ss * 16, R = std::min(16, C - off);
            allgather_f32(c_part + static_cast<long long>(off) * H, gathered, static_cast<size_t>(R) * H);
            CK(mirage_glm53_mhc_post_gathered(gathered, world, CM0 + off * sH, c_post2 + static_cast<long long>(off) * 4,
                                              c_comb2 + static_cast<long long>(off) * 16, R, H, CS0 + off * sH, nullptr,
                                              s));
          }
        }
      } else if (gemm_chunk && !l.dense)  // phase 2b: the router over the chunk (FP32 logits, the GEMV's bytes per element)
        bf16_chunk(c_f, H, C, H, l.router, c.experts, c_rlog, c.experts, 1, use_cublas_prefill(C));
      else
      for (int ss = 0; ss < nsub; ++ss) {
        const int off = ss * 16, R = std::min(16, C - off);
        bf16* CF = static_cast<bf16*>(c_f) + static_cast<long long>(off) * H;
        if (l.dense) {  // dense FFN (one-slot moe_rows) straight into c_streams for the next layer
          CK(mirage_glm53_moe_rows(CF, R, 1, dense_slot_expert, dense_slot_w, dense_nslots, nullptr, nullptr, nullptr,
                                   1, c.i_dense, H, l.gate_up, l.down, l.sh_scales, 0, c.limit, hq, partial, s));
          gather_partials(R);
          CK(mirage_glm53_mhc_post_gathered(gathered, world, CM0 + off * sH, c_post2 + static_cast<long long>(off) * 4,
                                            c_comb2 + static_cast<long long>(off) * 16, R, H, CS0 + off * sH, nullptr, s));
        } else {
          CK(mirage_glm53_bf16_gemv(CF, H, R, H, l.router, c.experts, c_rlog + static_cast<long long>(off) * c.experts,
                                    c.experts, 1, s));
        }
      }
    } else
    for (int ss = 0; ss < nsub; ++ss) {  // attention + pre-MoE mHC, collecting c_f / c_post2 / c_comb2 / c_rlog
      const int off = ss * 16, R = std::min(16, C - off);
      chunk_set_state(cs + off, R);
      bf16* CS = static_cast<bf16*>(c_streams) + static_cast<long long>(off) * sH;
      bf16* CM = static_cast<bf16*>(c_mid) + static_cast<long long>(off) * sH;
      CK(mirage_glm53_mhc_pre_norm_rows(CS, R, H, l.hc_attn_fn, l.hc_attn_base, l.hc_attn_scale, c.rms_eps, c.hc_eps,
                                        c.iters, l.in_ln, c.rms_eps, mhc_partials, post, comb, a_in, nullptr, s));
      attention(l, R, false, nullptr, false, ss == 0);  // -> member `partial` (this rank's share)
      gather_partials(R);
      CK(mirage_glm53_mhc_post_gathered(gathered, world, CS, post, comb, R, H, CM, nullptr, s));
      if (l.dense) {  // dense FFN (one-slot moe_rows) straight into c_streams for the next layer
        CK(mirage_glm53_mhc_pre_norm_rows(CM, R, H, l.hc_ffn_fn, l.hc_ffn_base, l.hc_ffn_scale, c.rms_eps, c.hc_eps,
                                          c.iters, l.post_ln, c.rms_eps, mhc_partials, post2, comb2, f_in, nullptr, s));
        CK(mirage_glm53_moe_rows(f_in, R, 1, dense_slot_expert, dense_slot_w, dense_nslots, nullptr, nullptr, nullptr,
                                 1, c.i_dense, H, l.gate_up, l.down, l.sh_scales, 0, c.limit, hq, partial, s));
        gather_partials(R);
        CK(mirage_glm53_mhc_post_gathered(gathered, world, CM, post2, comb2, R, H, CS, nullptr, s));
      } else {
        bf16* CF = static_cast<bf16*>(c_f) + static_cast<long long>(off) * H;
        CK(mirage_glm53_mhc_pre_norm_rows(CM, R, H, l.hc_ffn_fn, l.hc_ffn_base, l.hc_ffn_scale, c.rms_eps, c.hc_eps,
                                          c.iters, l.post_ln, c.rms_eps, mhc_partials, c_post2 + static_cast<long long>(off) * 4,
                                          c_comb2 + static_cast<long long>(off) * 16, CF, nullptr, s));
        CK(mirage_glm53_bf16_gemv(CF, H, R, H, l.router, c.experts, c_rlog + static_cast<long long>(off) * c.experts,
                                  c.experts, 1, s));
      }
    }
    if (!l.dense) {
      CK(mirage_glm53_router(c_rlog, l.router_bias, C, c.experts, c.top_k, c.scale, c_idx, c_wt, s));
      if (nvfp4) {  // NVFP4 experts (fp4moe.cu): the same layout, fp4_down_rows' coefficients, FP16 h in gg_hq
        CK(mirage_glm53_moe_gemm_prep_fp4(c_idx, c_wt, C, c.top_k, c.experts, l.gs4, maxg, gg_scr, gg_ge, gg_pt, gg_ng,
                                          gg_cp, gg_cc, s));
        CK(mirage_glm53_moe_gemm_fp4(c_f, C, c.top_k, maxg, gg_ge, gg_pt, gg_ng, gg_cp, gg_cc, l.q_gu, l.s_gu, l.q_dn,
                                     l.s_dn, l.gs4, c.experts, c.i_moe, H, c.limit, gg_hq, gg_acc, c_part, s));
      } else {
        CK(mirage_glm53_moe_gemm_prep(c_idx, c_wt, C, c.top_k, c.experts, collapse ? 1 : 0, l.ex_scales, l.sh_scales,
                                      maxg, gg_scr, gg_ge, gg_pt, gg_ng, gg_cp, gg_cc, s));
        CK(mirage_glm53_moe_gemm(c_f, C, c.top_k, maxg, gg_ge, gg_pt, gg_ng, gg_cp, gg_cc, l.ex_gu, l.ex_dn,
                                 l.ex_scales, c.experts, c.i_moe, H, l.sh_gu, l.sh_dn, l.sh_scales, collapse ? 1 : 0,
                                 c.limit, gg_hq, gg_acc, c_part, s));
      }
      if (gather_bulk)  // phase 2c: the MoE output's gather and post-block per <= 1024-row group, bulk ring
        gather_post_groups(c_part, static_cast<bf16*>(c_mid), c_post2, c_comb2, static_cast<bf16*>(c_streams), C);
      else
      for (int ss = 0; ss < nsub; ++ss) {  // post-MoE mHC + TP gather per sub-span -> c_streams (next layer input)
        const int off = ss * 16, R = std::min(16, C - off);
        bf16* CS = static_cast<bf16*>(c_streams) + static_cast<long long>(off) * sH;
        bf16* CM = static_cast<bf16*>(c_mid) + static_cast<long long>(off) * sH;
        CK(cudaMemcpyAsync(partial, c_part + static_cast<long long>(off) * H, static_cast<size_t>(R) * H * 4,
                           cudaMemcpyDeviceToDevice, s));
        gather_partials(R);
        CK(mirage_glm53_mhc_post_gathered(gathered, world, CM, c_post2 + static_cast<long long>(off) * 4,
                                          c_comb2 + static_cast<long long>(off) * 16, R, H, CS, nullptr, s));
      }
    }
    // Drafter aux capture: this layer's output CS (c_streams) per sub-span -> c_dX, for the serving grouped prefill's
    // per-sub-span draft_ctx (mirrors step()'s aux_capture at target layers; only when the drafter is loaded).
    if (d.on && c_dX) {
      const long long nt = static_cast<long long>(d.target_layers.size());
      for (size_t slot = 0; slot < d.target_layers.size(); ++slot)
        if (d.target_layers[slot] == li)
          for (int ss = 0; ss < nsub; ++ss) {
            const long long off = static_cast<long long>(ss) * 16;
            CK(mirage_glm53_aux_capture(static_cast<bf16*>(c_streams) + off * sH, std::min(16, C - ss * 16), H,
                                        static_cast<bf16*>(c_dX) + off * nt * H, nt * H, static_cast<int>(slot), s));
          }
    }
  }

  // Prefill C tokens at absolute position cs, filling out_argmax / out_lp for those positions. C need not be a
  // multiple of 16 (fast prefill phase 1, MIRAGE_GLM53_PREFILL_REM=chunk): the last sub-span then holds C % 16 rows, and
  // every kernel computes each row exactly as it does in a 16-row span or a one-row step (row-count independent), so
  // the remainder no longer needs one-row graph launches. Bitwise identical to prefilling the same tokens as 16-row
  // spans. When the drafter is loaded (serving), each sub-span's draft_ctx writes the drafter K / V ring exactly as the
  // span step does, so decode after a grouped prefill drafts from the same context. tail_all = false (serving,
  // MIRAGE_GLM53_PREFILL_TAIL=last): the logits, the candidates gather and the advance run for the last sub-span only;
  // serving reads only the last position's argmax (or draws from its logits row), and every earlier sub-span's header
  // Handles both n_pend == 0 and n_pend > 0 on entry (every KDA layer flushes *n_pend pending rows before the C new
  // chunk rows, and advance_rows at the end clears *n_pend = 0 after all layers finish -> 100% bit-exact with execR!).
  void prefill_chunk(int cs, int C, bool tail_all = true) {
    const int H = c.H, nsub = (C + 15) / 16, vr = c.vocab / world;
    const long long sH = static_cast<long long>(c.HC) * H, nt = static_cast<long long>(d.on ? d.target_layers.size() : 0);
#ifdef MIRAGE_HAVE_RDMA_FABRIC
    if (mhc_sp) {
      sp_embed_and_pre0(cs, C);
    } else
#endif
    {
      for (int ss = 0; ss < nsub; ++ss) {  // embed all sub-spans into c_streams
        const int R = std::min(16, C - ss * 16);
        chunk_set_state(cs + ss * 16, R);
        CK(mirage_glm53_embed_rows_media(embed, media_slab, state + 8, R, H, c.HC,
                                         static_cast<bf16*>(c_streams) + static_cast<long long>(ss) * 16 * sH, s));
      }
    }
    for (int li = 0; li < c.layers; ++li) prefill_chunk_layer(L[li], li, cs, C);
#ifdef MIRAGE_HAVE_RDMA_FABRIC
    if (mhc_sp && d.on && c_dX) {
      // Gather each rank's owned drafter aux captures across all target layers in place -> full [C, nt, H] c_dX.
      const auto groups = glm53_owner::sp_groups(C, rank, kGatherRows, pf_overlap);
      for (const auto& g : groups) {
        bf16* dx_src = static_cast<bf16*>(c_dX) + static_cast<long long>(g.r_start) * nt * H;
        bf16* dx_dst = static_cast<bf16*>(c_dX) + static_cast<long long>(g.g0) * nt * H;
        if (!brg_fab->allgather_bf16(dx_src, dx_dst, static_cast<size_t>(g.Sg) * nt * H, s))
          throw std::runtime_error("rdma fabric SP aux allgather: " + brg_fab->failure());
      }
    }
#endif
    for (int ss = 0; ss < nsub; ++ss) {  // tail: logits -> out_argmax / out_lp (teacher-forced), per sub-span
      const int off = ss * 16, R = std::min(16, C - off);
      chunk_set_state(cs + off, R);
      // drafter ring for this sub-span at positions cs+off .. (state[1] == cs+off now, before advance moves it)
      if (d.on && c_dX) draft_ctx_at(static_cast<bf16*>(c_dX) + static_cast<long long>(off) * nt * H, R);
      if (!tail_all && ss + 1 < nsub) continue;
      if (mhc_sp) {
        // Last layer's SP epilogue already computed `hc_mean_rows` and all-gathered full [C, H] into `c_ain`.
        CK(mirage_glm53_rmsnorm(static_cast<bf16*>(c_ain) + static_cast<long long>(off) * H, H, final_norm, R, H,
                                c.rms_eps, fin, H, s));
      } else {
        bf16* CS = static_cast<bf16*>(c_streams) + static_cast<long long>(off) * sH;
        CK(mirage_glm53_hc_mean_rows(CS, R, H, c.HC, fm, s));
        CK(mirage_glm53_rmsnorm(fm, H, final_norm, R, H, c.rms_eps, fin, H, s));
      }
      CK(mirage_glm53_bf16_gemv(fin, H, R, H, lm_head, vr, logits, vr, 1, s));
      CK(mirage_glm53_logits_summary_rows(logits, R, vr, rank * vr, state, teacher, teacher_len, cand, s));
      allgather_f32(cand, cands, static_cast<size_t>(4) * R);
      CK(mirage_glm53_advance_rows(cands, world, R, state, teacher, teacher_len, out_argmax, out_lp, out_forced,
                                   state + 8, n_pend, s));
    }
  }
};


// ---------------------------------------------------------------------------------------------- serving
// --serve-session: rank 0 serves the cursor protocol (model_service::SessionEngine + serve_cursor_stdio, --slots N
// slots, default 1) on stdin / stdout; each model command it issues reaches ranks 1-3 as an all-gathered command buffer
// (over the RDMA ring, not the bootstrap network), so every rank enqueues the same device work. Results are identical
// on every rank's device; only rank 0 reads them. Decode = one verify step [feed, drafts] per forward; the rows it
// accepted are served without a forward (SlotModel::output_ready).
// Sampling (roadmap #2 phase 1a): kOpSetSampling carries a sampled request's parameters to every rank's device
// template (c[8..13] = {mode, bits(temperature), bits(top_p), top_k, seed lo, seed hi}); kOpVerifySF is the sampled
// verify step (variant A, execVf); kOpPrefill c[2] = 1 draws the token after the prompt (execS0). 11 is reserved for
// the candidate-exchange verify (phase 1b). Greedy requests issue none of these.
// Media (roadmap #4): kOpMediaRows (13, c[1] = first staging row, c[2] = rows) broadcasts the media rows rank 0 staged
// for the next prefill command, whose tokens reference them as -(1 + row). Requests without media issue none.
// Slots (roadmap #3 phase 0, --slots N): c[4] carries the slot of every per-slot op and every rank binds that slot's
// buffers and graphs before running it; engine-wide ops (quit, the heartbeat, media rows) carry none (slot_core.h).
// With one slot every command is the single-slot engine's (its c[4] was 0).
// Joint verify (roadmap #3 phase 1, --joint 2): kOpJointVerify (14) runs one 2-bank joint step of slots 0 and 1
// (Engine::step_joint) on the pair graph its banks' modes select; header c[1] = banks, c[2] = mode bits, payload per
// bank {slot, mode, cap, tau x 1e6} (joint_core.h, validated on every rank); no slot word. Engines without --joint
// refuse it.
enum : int32_t { kOpReset = 1, kOpPrefill = 2, kOpDraft0 = 3, kOpVerify = 4, kOpTruncate = 5, kOpQuit = 6,
                 kOpSnapshot = 7, kOpRestore = 8, kOpNop = 9, kOpSetSampling = 10, kOpVerifyS = 11, kOpVerifySF = 12,
                 kOpMediaRows = 13, kOpJointVerify = 14, kOpVerifyExt = 15 };
static_assert(kOpJointVerify == glm53_joint::kOpJointVerify);
static_assert(kOpNop == glm53_idle::kOpNop, "idle_core.h's kOpNop is the idle heartbeat");
#ifdef MIRAGE_HAVE_RDMA_GATHER
// idle_core.h's park bound is rdma_idle_gate.hpp's park_bound(): uncapped, capped at progress_timeout / 8, no gate
static_assert(mirage::tp2_serving::park_bound(std::chrono::microseconds(100000), std::chrono::seconds(300)).count() ==
                      glm53_idle::park_bound_us(100000, 300) &&
                  mirage::tp2_serving::park_bound(std::chrono::microseconds(1000000), std::chrono::seconds(1)).count() ==
                      glm53_idle::park_bound_us(1000000, 1) &&
                  mirage::tp2_serving::park_bound(std::chrono::microseconds(0), std::chrono::seconds(300)).count() ==
                      glm53_idle::park_bound_us(0, 300),
              "idle_core.h park_bound_us == rdma_idle_gate.hpp park_bound");
#endif
// kCmdTok: the default command size (Serving::cmd_tok, MIRAGE_GLM53_CMD_TOKENS, sizes the buffers at run time)
constexpr int kCmdHead = 8, kCmdTok = 1024;
static_assert(kCmdHead == glm53_slots::kHeadWords);
static_assert(glm53_slots::scope(kOpReset) == glm53_slots::Scope::slot &&
              glm53_slots::scope(kOpPrefill) == glm53_slots::Scope::slot &&
              glm53_slots::scope(kOpDraft0) == glm53_slots::Scope::slot &&
              glm53_slots::scope(kOpVerify) == glm53_slots::Scope::slot &&
              glm53_slots::scope(kOpTruncate) == glm53_slots::Scope::slot &&
              glm53_slots::scope(kOpSnapshot) == glm53_slots::Scope::slot &&
              glm53_slots::scope(kOpRestore) == glm53_slots::Scope::slot &&
              glm53_slots::scope(kOpSetSampling) == glm53_slots::Scope::slot &&
              glm53_slots::scope(kOpVerifyS) == glm53_slots::Scope::slot &&
              glm53_slots::scope(kOpVerifySF) == glm53_slots::Scope::slot &&
              glm53_slots::scope(kOpVerifyExt) == glm53_slots::Scope::slot &&
              glm53_slots::scope(kOpQuit) == glm53_slots::Scope::engine &&
              glm53_slots::scope(kOpNop) == glm53_slots::Scope::engine &&
              glm53_slots::scope(kOpMediaRows) == glm53_slots::Scope::engine &&
              glm53_slots::scope(kOpJointVerify) == glm53_slots::Scope::joint,
              "every TP op is classified in slot_core.h");

struct Serving {
  Engine& e;
  // The bound slot's graphs (bind); sets[k] = slot k's, captured after binding slot k
  cudaGraphExec_t exec1 = nullptr, execR = nullptr, execV = nullptr, execD = nullptr;
  cudaGraphExec_t execVf = nullptr, execS0 = nullptr;  // the sampled verify (variant A) and the first-token draw
  cudaGraphExec_t execV_nodraft = nullptr, execVf_nodraft = nullptr;  // Decode #3: suffix verify (skips draft_forward)
  cudaGraphExec_t execVs_fwd = nullptr, execVs_tail = nullptr, execVs_tail_nodraft = nullptr;  // Decode #2: M7b verify
  struct Graphs {
    cudaGraphExec_t exec1 = nullptr, execR = nullptr, execV = nullptr, execD = nullptr, execVf = nullptr,
                    execS0 = nullptr, execV_nodraft = nullptr, execVf_nodraft = nullptr, execVs_fwd = nullptr,
                    execVs_tail = nullptr, execVs_tail_nodraft = nullptr;
  };
  std::vector<Graphs> sets;
  // --joint 2 (roadmap #3 phase 1): the four pair graphs of Engine::step_joint (execJ[pair_index(mode0, mode1)]; the
  // sampled ones only with sampling), captured after every slot's set
  cudaGraphExec_t execJ[4] = {nullptr, nullptr, nullptr, nullptr};
  bool joint = false;
  std::int32_t tau_e6 = 0;
  int nslots = 1;
  int check_seen = 0;     // MIRAGE_GLM53_SAMPLE_CHECK: mismatches already reported (the counters are engine-wide)
  bool sampling = false;  // MIRAGE_GLM53_SAMPLING != 0 (the default): the sampled graphs exist on every rank
  int span = 16, B = 4;
  bool prefill_grouped = false;  // MIRAGE_GLM53_PREFILL_CHUNK=1: kOpPrefill routes the MoE through the grouped GEMM
  bool prefill_npend = true;     // MIRAGE_GLM53_PREFILL_NPEND (default 1): grouped prefill flushes n_pend > 0 directly
  bool suffix_lookup = true;     // MIRAGE_GLM53_SUFFIX_LOOKUP (default 1): rank-0 4-gram suffix lookup + execV_nodraft
  // Fast prefill phase 1 (both need prefill_grouped; every rank alike, checked at start-up; default off = as before):
  //   MIRAGE_GLM53_PREFILL_REM=chunk  a grouped command's < 16 remainder runs as the chunk's last (shorter) sub-span
  //                                   instead of one exec1 launch per row (the same bits: row-count independent kernels)
  //   MIRAGE_GLM53_PREFILL_TAIL=last  the logits / candidates / advance of a grouped command for its last sub-span only
  bool prefill_rem_chunk = false, prefill_tail_last = false;
  bool last_prefill_rem_chunk = false;  // the last kOpPrefill took the remainder-in-chunk path (first_draw's check)
  // MIRAGE_GLM53_CMD_TOKENS (1024 default, 2048, 4096 or 8192): the most tokens one kOpPrefill carries (the session
  // engine's piece size, the grouped chunk, the media staging rows) and so the TP command buffer's size. Every rank
  // alike (the configuration check; a mismatch would change the command exchange's size).
  int cmd_tok = kCmdTok;
  int cmd_ints() const { return kCmdHead + cmd_tok; }
  int32_t *cmd_mine = nullptr, *cmd_all = nullptr;
  int32_t* pinned = nullptr;
  std::uint64_t cmd_index = 0;  // monotonic command count on this rank (env MIRAGE_GLM53_SERVE_LOG=1 logs each one)
  bool log_cmd = [] { const char* v = std::getenv("MIRAGE_GLM53_SERVE_LOG"); return v && v[0] == '1'; }();
  std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
  // Idle-aware waiting (coolidle phase A, docs/plans/glm-coolidle.md sections 3.2, 3.3 and 5; idle_core.h): idle_setup()
  // sets the gate under MIRAGE_GLM53_IDLE_PARK=1; null (the default) keeps every path below on today's code.
  mirage::tp2_serving::RdmaIdleGate* gate = nullptr;
  bool park_next = false;          // a follower whose last command was a kOpNop: the next exchange waits idle
  cudaEvent_t idle_ev = nullptr;   // a follower's blocking-sync event (FOLLOW_WAIT event or nap)
  std::uint64_t idle_periods = 0;  // idle entries so far: entry #k and exit #k bound idle period k
  double idle_edge_ms = 0;         // the last entry's or exit's t (ms since t0)
  // State snapshots (multi-turn prefix reuse; GlmSlot::truncate): every KDA layer's conv and recurrent state and the
  // drafter's context K / V ring, taken after a prefill command (all rows committed). The position-indexed caches
  // (MLA latents, indexer keys) need none: they hold every position the history still shares. A pool of `snaps`
  // entries (glm53_slots::SnapPool on rank 0): legacy shares max(8, 4 * slots); tiered partitions 2+6+2 = 10/slot.
  glm53_slots::SnapConfig snap_cfg;
  int snaps = 8;
  char* snap = nullptr;
  size_t conv_bytes = 0, rec_bytes = 0, ring_bytes = 0, snap_bytes = 0;
  Serving(Engine& eng, int slots) : e(eng), nslots(slots) {
    if (const char* v = std::getenv("MIRAGE_GLM53_CMD_TOKENS"); v && *v) {
      cmd_tok = std::atoi(v);
      if (cmd_tok != 1024 && cmd_tok != 2048 && cmd_tok != 4096 && cmd_tok != 8192)
        throw std::runtime_error("MIRAGE_GLM53_CMD_TOKENS must be 1024, 2048, 4096 or 8192");
    }
    snap_cfg.policy = glm53_slots::parse_snap_policy(std::getenv("MIRAGE_GLM53_SNAP_POLICY"));
    snap_cfg.mark_stride = glm53_slots::parse_snap_stride(std::getenv("MIRAGE_GLM53_SNAP_STRIDE"));
    prefill_rem_chunk = [] { const char* v = std::getenv("MIRAGE_GLM53_PREFILL_REM"); return v && std::strcmp(v, "chunk") == 0; }();
    prefill_tail_last = [] { const char* v = std::getenv("MIRAGE_GLM53_PREFILL_TAIL"); return v && std::strcmp(v, "last") == 0; }();
    prefill_npend = [] { const char* v = std::getenv("MIRAGE_GLM53_PREFILL_NPEND"); return !(v && v[0] == '0'); }();
    suffix_lookup = [] { const char* v = std::getenv("MIRAGE_GLM53_SUFFIX_LOOKUP"); return !(v && v[0] == '0'); }();
    CK(cudaMalloc(&cmd_mine, static_cast<size_t>(cmd_ints()) * 4));
    CK(cudaMalloc(&cmd_all, static_cast<size_t>(e.world) * cmd_ints() * 4));
    CK(cudaMallocHost(&pinned, static_cast<size_t>(cmd_ints()) * 4));
    conv_bytes = static_cast<size_t>(3 * e.c.kh * e.c.kd) * 4 * 2;
    rec_bytes = static_cast<size_t>(e.c.kh) * e.c.kd * e.c.kd * 4;
    ring_bytes = e.d.on ? static_cast<size_t>(e.d.layers) * Draft::kRing * e.d.kh * 128 * 2 : 0;
    snap_bytes = static_cast<size_t>(e.n_kda) * (conv_bytes + rec_bytes) + 2 * ring_bytes + e.ering_copy_bytes();
    if (snap_bytes != glm53_slots::layout(e.slot_dims()).snapshot()) throw std::logic_error("serving: snapshot size");
    sets.resize(static_cast<size_t>(nslots));
    hash_dirty.assign(static_cast<size_t>(nslots), 1);  // M1: every slot's first idle hash
    snaps = glm53_slots::pool_entries(nslots, snap_cfg);
    CK(cudaMalloc(&snap, snaps * snap_bytes));
    // committed now (an untouched allocation may not count in the start-up memory reading); never read before a write
    CK(cudaMemset(snap, 0, snaps * snap_bytes));
  }
  // Every rank: slot k's buffers (Engine::bind) and graphs become the ones every command below uses.
  void bind(int k) {
    e.bind(k);
    const Graphs& g = sets.at(static_cast<size_t>(k));
    exec1 = g.exec1; execR = g.execR; execV = g.execV; execD = g.execD; execVf = g.execVf; execS0 = g.execS0;
    execV_nodraft = g.execV_nodraft; execVf_nodraft = g.execVf_nodraft;
    execVs_fwd = g.execVs_fwd; execVs_tail = g.execVs_tail; execVs_tail_nodraft = g.execVs_tail_nodraft;
  }
  // Memory M1 (docs/plans/glm-memory.md sections 2.5, 2.6 and 10.2): the serving hash sites and the idle-period ring
  // check. Both run from run_cmd -- the idle ones at an idle period's first kOpNop, so idle_heartbeat (which
  // glm/coolidle rewrites) is untouched -- and neither changes device state or issues a command: on rank 0 the
  // kOpNop's run_cmd returns before idle_heartbeat's synchronization, so their copies are drained with it.
  //   hash_serve: MIRAGE_GLM53_HASH_SERVE (test-only; never in a deployed Env): 0 off; 1 ("idle") the idle hashes
  //   only; 2 ("1") also one after every kOpPrefill / kOpTruncate / kOpSnapshot / kOpRestore. A hash is this rank's
  //   live digest of a slot (Engine::state_hash_live: host copies, seconds at 1M); every rank prints its own.
  //   idle_due: a command other than kOpNop ran since the last idle period began (every rank alike: one command
  //   stream). hash_dirty[k]: a command changed slot k since its last idle hash (an unchanged slot's line stands).
  //   idle_check (rank 0; main sets it with the ring): every slot's ring error record, once per idle period.
  int hash_serve = [] {
    const char* v = std::getenv("MIRAGE_GLM53_HASH_SERVE");
    if (!v || !*v || std::strcmp(v, "0") == 0) return 0;
    if (std::strcmp(v, "idle") == 0) return 1;
    if (std::strcmp(v, "1") == 0) return 2;
    throw std::runtime_error("MIRAGE_GLM53_HASH_SERVE must be 0, 1 or idle");
  }();
  bool idle_due = false;
  std::vector<char> hash_dirty;
  void (*idle_check)(void*) = nullptr;
  void* idle_check_ctx = nullptr;
  void hash_line(const char* what, int k) {  // slot k, bound
    const long long pos = e.position_now();
    std::fprintf(stderr, "[r%d] state-hash-live serve #%llu %s slot %d positions %lld: %s\n", e.rank,
                 static_cast<unsigned long long>(cmd_index), what, k, pos, e.state_hash_live(pos).c_str());
  }
  void idle_hooks() {  // an idle period's first kOpNop
    idle_due = false;
    if (idle_check) idle_check(idle_check_ctx);
    if (hash_serve == 0) return;
    const int was = e.bound;
    for (int k = 0; k < nslots; ++k) {
      if (!hash_dirty[static_cast<size_t>(k)]) continue;
      bind(k);
      hash_line("idle", k);
      hash_dirty[static_cast<size_t>(k)] = 0;
    }
    if (was >= 0 && e.bound != was) bind(was);  // the binding as it was
  }
  void after_cmd(const int32_t* c) {  // every command but kOpNop, after its work
    idle_due = true;
    if (hash_serve == 0) return;
    if (glm53_slots::scope(c[0]) == glm53_slots::Scope::slot) hash_dirty[static_cast<size_t>(e.bound)] = 1;
    else if (c[0] == kOpJointVerify) hash_dirty[0] = hash_dirty[1] = 1;
    if (hash_serve == 2 && (c[0] == kOpPrefill || c[0] == kOpTruncate || c[0] == kOpSnapshot || c[0] == kOpRestore)) {
      const std::string what = "op=" + std::to_string(c[0]);
      hash_line(what.c_str(), e.bound);
    }
  }
  void snap_copy(int slot, bool save) {  // slot = the pool entry; the bound slot's state is saved / restored
    if (slot < 0 || slot >= snaps) throw std::runtime_error("serving: bad snapshot entry " + std::to_string(slot));
    char* p = snap + static_cast<size_t>(slot) * snap_bytes;
    const auto copy = [&](void* live, size_t bytes) {
      CK(cudaMemcpyAsync(save ? static_cast<void*>(p) : live, save ? live : static_cast<void*>(p), bytes,
                         cudaMemcpyDeviceToDevice, e.s));
      p += bytes;
    };
    for (const Layer& l : e.L)
      if (l.kda) {
        copy(l.conv_state, conv_bytes);
        copy(l.rec_state, rec_bytes);
      }
    if (ring_bytes) {
      copy(e.d.kring, ring_bytes);
      copy(e.d.vring, ring_bytes);
    }
    if (e.idx_ring) copy(e.slots.at(static_cast<size_t>(e.bound)).ering, e.ering_copy_bytes());  // M1: the ring
  }
  void exchange(int32_t* cmd) {  // rank 0's command -> every rank (pageable source: staged, safe to reuse)
    // coolidle (design 3.2): rank 0 activates before it stages, so its proxies are awake on every issuing path
    if (gate != nullptr && e.rank == 0 && gate->activate() && glm53_idle::ends_idle(cmd[0])) idle_exited(cmd[0]);
    if (e.rank == 0) CK(cudaMemcpyAsync(cmd_mine, cmd, static_cast<size_t>(cmd_ints()) * 4, cudaMemcpyHostToDevice, e.s));
    e.allgather_f32(reinterpret_cast<const float*>(cmd_mine), reinterpret_cast<float*>(cmd_all), static_cast<size_t>(cmd_ints()));
    if (e.rank != 0) {
      CK(cudaMemcpyAsync(cmd, cmd_all, static_cast<size_t>(cmd_ints()) * 4, cudaMemcpyDeviceToHost, e.s));
      if (park_next) idle_wait();  // coolidle (design 3.3): the command after a kOpNop
      else CK(cudaStreamSynchronize(e.s));
    }
    ++cmd_index;
    if (log_cmd) {  // the header words after the single-slot engine's fields: slot = c[4], a / b / n = c[1 .. 3]
      const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      std::fprintf(stderr, "[r%d] serve-cmd #%llu op=%d t=%.1fms slot=%d a=%d b=%d n=%d\n", e.rank,
                   static_cast<unsigned long long>(cmd_index), static_cast<int>(cmd[0]), ms, static_cast<int>(cmd[4]),
                   static_cast<int>(cmd[1]), static_cast<int>(cmd[2]), static_cast<int>(cmd[3]));
    }
  }
  // Rank 0's idle heartbeat: issue a no-op command so the TP command ring keeps ticking while rank 0 waits for the
  // next request. Without it an idle follower is blocked in the next command's gather; after the RDMA ring's
  // progress_timeout (default 300 s) its proxy aborts, the collect kernel copies a stale slot, and run_cmd reads an
  // FP32 reduction partial as an op code ("serving: bad command"). kOpNop touches no engine state. Never throws out:
  // a dead TP group means rank 0 cannot serve, so it exits for a redeploy instead of corrupting the stream.
  int smp_reported = -1;  // the sampled-decision count of the last idle report (MIRAGE_GLM53_SAMPLE_CHECK)
  void idle_heartbeat() {
    try {
      const bool was_idle = gate != nullptr && idle_now();  // coolidle: a heartbeat while idle stays in the idle period
      issue(glm53_slots::kNoSlot, kOpNop);
      CK(cudaStreamSynchronize(e.s));
      if (gate != nullptr) idle_enter(!was_idle);  // coolidle (design 3.2): the Nop's sync drained the TP group
      if (e.smp_on && e.smp_check) {  // the lockstep digest counters once per idle period after new sampled decisions
        int chk[2] = {0, 0};
        CK(cudaMemcpy(chk, e.smp_chk, 8, cudaMemcpyDeviceToHost));
        if (chk[0] != smp_reported) {
          std::fprintf(stderr, "[r%d] sample-check (idle): %d sampled decisions digested, %d rank mismatches\n",
                       e.rank, chk[0], chk[1]);
          smp_reported = chk[0];
        }
      }
    } catch (const std::exception& ex) {
      std::fprintf(stderr, "[r0] serving: heartbeat failed, tp group down: %s\n", ex.what());
      std::fflush(nullptr);
      std::_Exit(1);
    }
  }
  // coolidle: the gate's owner side (this rank's main thread). The rules and the lines are idle_core.h's.
  void idle_setup() {  // main, right after the Serving exists (MIRAGE_GLM53_IDLE_PARK=1)
    gate = &e.idle_gate;
    if (e.rank != 0 && e.idle.follow_wait != glm53_idle::FollowWait::spin)
      CK(cudaEventCreateWithFlags(&idle_ev, cudaEventBlockingSync | cudaEventDisableTiming));
  }
  // The start-up line, one per rank: rank 0's once hb_ms is known, a follower's right before follow(). A follower
  // under FOLLOW_WAIT=nap takes the 1 us timer slack here (design 3.7): this thread's only; threads that already exist
  // keep theirs.
  void idle_startup(int hb_ms) {
    namespace t2 = mirage::tp2_serving;
    const auto ring = [](const auto* g) {
      glm53_idle::RingState r;
      if (g == nullptr) return r;
      const auto& c = g->config();
      r.exists = true;
      r.bound_us = t2::park_bound(c.idle_nap, c.progress_timeout).count();
      r.gated = t2::idle_gated(c.idle_gate, t2::park_bound(c.idle_nap, c.progress_timeout));
      r.strict = c.idle_strict;
      return r;
    };
    glm53_idle::RingState rd = ring(e.rg.get());
    glm53_idle::RingState rb = ring(e.brg.get());
#ifdef MIRAGE_HAVE_RDMA_FABRIC
    if (e.rg_fab) rd = ring(e.rg_fab.get());
    if (e.brg_fab) rb = ring(e.brg_fab.get());
#endif
    std::string slack;
    if (e.rank != 0 && e.idle.follow_wait == glm53_idle::FollowWait::nap)
      slack = t2::set_timer_slack(t2::idle_timer_slack)
                  ? "timer slack " + std::to_string(t2::timer_slack().count()) + " ns"
                  : std::string("timer slack NOT set (prctl failed: each nap stretches by the default slack)");
    std::fprintf(stderr, "%s\n", glm53_idle::startup_line(e.rank, e.idle, hb_ms, rd, rb,
                                                          e.idle_cpus, slack).c_str());
  }
  [[nodiscard]] bool idle_now() const { return mirage::tp2_serving::RdmaIdleGate::idle(gate->observe()); }
  [[nodiscard]] double idle_t_ms() const {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  }
  [[nodiscard]] glm53_idle::RingCounters idle_counters(mirage::tp2_serving::RdmaIdleRing ring) const {
    const auto c = gate->counters(ring).snapshot();
    return {c.parks, c.wakes, c.violations, c.staged_while_idle};
  }
  // Sets the gate idle; report: an idle period begins (the entry line, after the store).
  void idle_enter(bool report) {
    gate->set_idle();
    if (!report) return;
    const double t = idle_t_ms();
    ++idle_periods;
    std::fprintf(stderr, "%s\n", glm53_idle::entry_line(e.rank, idle_periods, t, cmd_index, t - idle_edge_ms,
                                                        idle_counters(mirage::tp2_serving::RdmaIdleRing::decode),
                                                        idle_counters(mirage::tp2_serving::RdmaIdleRing::bulk)).c_str());
    idle_edge_ms = t;
  }
  // After an activate() that found the gate idle and ends the idle period: the exit line. cause: the op, or kInput.
  void idle_exited(std::int32_t cause) {
    const double t = idle_t_ms();
    std::fprintf(stderr, "%s\n", glm53_idle::exit_line(e.rank, idle_periods, t, cause,
                                                       e.rank == 0 ? cmd_index + 1 : cmd_index, t - idle_edge_ms,
                                                       idle_counters(mirage::tp2_serving::RdmaIdleRing::decode),
                                                       idle_counters(mirage::tp2_serving::RdmaIdleRing::bulk)).c_str());
    idle_edge_ms = t;
  }
  // A follower, after the failure and quit checks, before run_cmd (design 3.3): a kOpNop sets the gate idle and the
  // next exchange waits idle; any other op activates the gate first, which wakes both proxies before run_cmd stages.
  void idle_follow(std::int32_t op) {
    if (glm53_idle::follower_action(op) == glm53_idle::FollowerAction::idle) {
      idle_enter(!idle_now());
      park_next = true;
    } else {
      if (gate->activate()) idle_exited(op);
      park_next = false;
    }
  }
  // A follower's wait for the command after a kOpNop (design 3.3), MIRAGE_GLM53_IDLE_FOLLOW_WAIT: event (block on the
  // blocking-sync event), nap (query it every NAP_US with the NotReady guard of design 3.9 C) or spin (today's sync).
  void idle_wait() {
    if (e.idle.follow_wait == glm53_idle::FollowWait::spin) {
      CK(cudaStreamSynchronize(e.s));
      return;
    }
    CK(cudaEventRecord(idle_ev, e.s));
    if (e.idle.follow_wait == glm53_idle::FollowWait::event) {
      CK(cudaEventSynchronize(idle_ev));
      return;
    }
    const timespec nap{0, static_cast<long>(e.idle.nap_us) * 1000L};
    for (;;) {
      const cudaError_t q = cudaEventQuery(idle_ev);
      if (q == cudaSuccess) return;
      if (q != cudaErrorNotReady) ck(q, "cudaEventQuery(idle_ev)");
      // the NotReady guard: a sticky cudaErrorNotReady would fail the next gather's launch check (rdma_gather.cu:784)
      if (cudaPeekAtLastError() == cudaErrorNotReady) static_cast<void>(cudaGetLastError());
      clock_nanosleep(CLOCK_MONOTONIC, 0, &nap, nullptr);
    }
  }
  void set_int(int* dst, int v) { CK(cudaMemcpyAsync(dst, &v, 4, cudaMemcpyHostToDevice, e.s)); }
  // kOpPrefill's work (c[1] = position, c[3] = n tokens at c + kCmdHead). Returns the logits row that holds the last
  // prefilled position after the last launch: exec1 -> 0, execR / the grouped chunk's last 16-row sub-span -> span - 1
  // (for every path that is (n % span == 0) ? span - 1 : 0; every rank computes it on the same branch).
  int prefill(const int32_t* c) {
    const int P = c[1], n = c[3];
    const int32_t* t = c + kCmdHead;
    CK(cudaMemcpyAsync(e.teacher + P, t, static_cast<size_t>(n) * 4, cudaMemcpyHostToDevice, e.s));
    // Grouped-MoE prefill (MIRAGE_GLM53_PREFILL_CHUNK=1): routes full chunks through moe_gemm / moe_gemm_fp4.
    // With prefill_npend == true (default ON, fixes the 7x multi-turn prefill bug!), prefill_chunk natively flushes
    // any *n_pend > 0 pending KDA rows on every KDA layer before the chunk's new rows and clears *n_pend = 0 at the
    // end (100% bit-exact with execR, with zero blocking D2H sync!). Only when MIRAGE_GLM53_PREFILL_NPEND=0 does it
    // check n_pend and fall back to execR.
    if (prefill_grouped && n >= span) {
      bool use_chunk = prefill_npend;
      int np = 0;
      if (!use_chunk) {
        CK(cudaMemcpyAsync(&np, e.n_pend, 4, cudaMemcpyDeviceToHost, e.s));
        CK(cudaStreamSynchronize(e.s));
        use_chunk = (np == 0);
      }
      if (use_chunk) {
        const int nfull = prefill_rem_chunk ? n : (n / span) * span;
        e.prefill_chunk(P, nfull, !prefill_tail_last);  // attention / mHC / TP gather / commits / draft_ctx per sub-span
        int last_row = (nfull - 1) % span;  // the chunk's tail wrote its last sub-span's logits (row span - 1 when full)
        last_prefill_rem_chunk = prefill_rem_chunk;
        int left = n - nfull;
        if (left > 0) {  // re-seed the header exactly as the span path, then run the remainder on exec1
          int st[32] = {};
          st[0] = t[nfull];
          st[1] = P + nfull;
          st[3] = P + n;
          for (int i = 0; i < left; ++i) st[8 + i] = t[nfull + i];
          CK(cudaMemcpyAsync(e.state, st, sizeof st, cudaMemcpyHostToDevice, e.s));
          for (; left > 0; --left) CK(cudaGraphLaunch(exec1, e.s));
          last_row = 0;
        }
        if (log_cmd)
          std::fprintf(stderr, "[r%d] serve-cmd #%llu prefill grouped P=%d n=%d (full %d, rem %d)\n", e.rank,
                       static_cast<unsigned long long>(cmd_index), P, n, nfull, n - nfull);
        return last_row;
      }
      if (log_cmd)
        std::fprintf(stderr, "[r%d] serve-cmd #%llu prefill span fallback P=%d n=%d (n_pend %d)\n", e.rank,
                     static_cast<unsigned long long>(cmd_index), P, n, np);
    }
    int st[32] = {};
    st[0] = t[0];
    st[1] = P;
    st[3] = P + n;
    for (int i = 0; i < span && i < n; ++i) st[8 + i] = t[i];
    CK(cudaMemcpyAsync(e.state, st, sizeof st, cudaMemcpyHostToDevice, e.s));
    last_prefill_rem_chunk = false;
    int left = n, last_row = 0;
    for (; left >= span && execR; left -= span) {
      CK(cudaGraphLaunch(execR, e.s));
      last_row = span - 1;
    }
    for (; left > 0; --left) {
      CK(cudaGraphLaunch(exec1, e.s));
      last_row = 0;
    }
    return last_row;
  }
  // The token after a sampled prompt (design §3.7, path 1): the M7 draw from the last prefilled position's logits row
  // at position state[1] (= P + n), into out_argmax[state[1] - 1], which rank 0 reads as it reads the greedy argmax.
  void first_draw(int last_row, int n) {
    if (!execS0) throw std::runtime_error("serving: a sampled prefill without the sampled graphs (MIRAGE_GLM53_SAMPLING=0?)");
    const int want = last_prefill_rem_chunk ? (n - 1) % span : (n % span == 0 ? span - 1 : 0);
    if (last_row != want)
      throw std::runtime_error("serving: the last prefill row " + std::to_string(last_row) + " does not match n " +
                               std::to_string(n));
    set_int(e.smp_srow, last_row);
    CK(cudaGraphLaunch(execS0, e.s));
  }
  void run_verify_m7b(bool run_draft) {
    cudaGraphExec_t tail = run_draft ? execVs_tail : execVs_tail_nodraft;
    if (!execVs_fwd || !tail)
      throw std::runtime_error("serving: M7b sampled verify without M7b graphs (MIRAGE_GLM53_M7B_SAMPLE=0?)");
    CK(cudaGraphLaunch(execVs_fwd, e.s));
    e.sample_verify_m7b_resolve_host(B);
    CK(cudaGraphLaunch(tail, e.s));
  }
  void run_cmd(const int32_t* c) {
    // A per-slot op binds its slot (c[4]) first; a malformed header (a slot out of range, a slot word on an engine-wide
    // op, a reserved word set, an unknown op) throws before anything of the command runs (glm53_slots::command_slot).
    if (const int slot = glm53_slots::command_slot(c, nslots); slot >= 0) bind(slot);
    switch (c[0]) {
      case kOpReset: {
        const Cfg& g = e.c;
        for (const Layer& l : e.L)
          if (l.kda) {
            CK(cudaMemsetAsync(l.conv_state, 0, static_cast<size_t>(3 * g.kh * g.kd) * 4 * 2, e.s));
            CK(cudaMemsetAsync(l.rec_state, 0, static_cast<size_t>(g.kh) * g.kd * g.kd * 4, e.s));
          }
        set_int(e.n_pend, 0);
        CK(cudaMemsetAsync(e.state, 0, 32 * 4, e.s));
        // M1: the slot's ring error record, on every rank (the ring rows need no clear: every position from 0 is
        // rewritten before its pool completes, glm-memory.md section 2.8)
        if (e.idx_ring) CK(cudaMemsetAsync(e.slots.at(static_cast<size_t>(e.bound)).ering_err, 0, 16, e.s));
        break;
      }
      case kOpPrefill: {  // c[1] = position, c[2] = 1: also draw the next token (sampled), c[3] = n tokens (<= kCmdTok)
        const int last_row = prefill(c);
        if (c[2] == 1) first_draw(last_row, c[3]);
        break;
      }
      case kOpDraft0:
        set_int(e.state + 8, c[1]);
        CK(cudaGraphLaunch(execD, e.s));
        break;
      case kOpVerify:
        CK(cudaGraphLaunch(execV, e.s));
        break;
      case kOpSetSampling: {  // c[8..13] = {mode, bits(T), bits(top_p), top_k, seed lo, seed hi} -> the device template
        if (!sampling) throw std::runtime_error("serving: kOpSetSampling on a rank without sampling");
        m7::SamplerParams p{};
        p.mode = static_cast<std::uint32_t>(c[8]);
        std::memcpy(&p.temperature, &c[9], 4);
        std::memcpy(&p.top_p, &c[10], 4);
        p.top_k = static_cast<std::uint32_t>(c[11]);
        p.seed = static_cast<std::uint64_t>(static_cast<std::uint32_t>(c[12])) |
                 (static_cast<std::uint64_t>(static_cast<std::uint32_t>(c[13])) << 32);
        p.position = 0;  // per draw: the graphs write each row's position
        CK(cudaMemcpyAsync(e.smp_tmpl, &p, sizeof p, cudaMemcpyHostToDevice, e.s));  // pageable: staged at the call
        if (log_cmd)
          std::fprintf(stderr, "[r%d] serve-cmd #%llu sampling T=%.6g top_p=%.6g top_k=%u seed=%llu\n", e.rank,
                       static_cast<unsigned long long>(cmd_index), p.temperature, p.top_p, p.top_k,
                       static_cast<unsigned long long>(p.seed));
        break;
      }
      case kOpVerifyS:
        run_verify_m7b(/*run_draft=*/true);
        break;
      case kOpVerifySF:
        if (!execVf) throw std::runtime_error("serving: a sampled verify without the sampled graphs");
        CK(cudaGraphLaunch(execVf, e.s));
        break;
      case kOpVerifyExt: {
        // Decode #3 (lossless suffix / prompt lookup hybrid): c[1] = sampled (0/1), c[2] = active_rows (2..B),
        // c[3] = B payload tokens {anchor, drafts...} at c + kCmdHead. Runs target verify + draft_ctx(B) + kda_stash,
        // skipping draft_forward (~2.5-3.5 ms saved!).
        if (c[3] != B || c[2] < 1 || c[2] > B || (c[1] != 0 && c[1] != 1))
          throw std::runtime_error("serving: bad kOpVerifyExt header");
        CK(cudaMemcpyAsync(e.state + 8, c + kCmdHead, static_cast<size_t>(B) * 4, cudaMemcpyHostToDevice, e.s));
        if (e.vtau > 0.0f) set_int(e.vlimit, c[2]);
        if (c[1] == 0) {
          if (!execV_nodraft) throw std::runtime_error("serving: kOpVerifyExt without execV_nodraft");
          CK(cudaGraphLaunch(execV_nodraft, e.s));
        } else if (e.m7b_sample && execVs_fwd && execVs_tail_nodraft) {
          run_verify_m7b(/*run_draft=*/false);
        } else {
          if (!execVf_nodraft) throw std::runtime_error("serving: sampled kOpVerifyExt without execVf_nodraft");
          CK(cudaGraphLaunch(execVf_nodraft, e.s));
        }
        break;
      }
      case kOpTruncate:  // c[1] = position, c[2] = KDA pending rows kept
        set_int(e.state + 1, c[1]);
        set_int(e.n_pend, c[2]);
        break;
      case kOpSnapshot:  // c[1] = slot (after a prefill: nothing pending)
        snap_copy(c[1], true);
        break;
      case kOpRestore:  // c[1] = slot, c[2] = its position
        snap_copy(c[1], false);
        set_int(e.n_pend, 0);
        set_int(e.state + 1, c[2]);
        break;
      case kOpNop:  // idle heartbeat: keeps the command ring in lockstep during idle; no engine state touched
        if (idle_due) idle_hooks();  // M1: an idle period's first kOpNop (reads only; see idle_hooks)
        return;
      case kOpJointVerify: {  // one 2-bank joint step on its pair graph (no slot bound: the graph names slots 0 and 1)
        const int pair = glm53_joint::check_joint(c, cmd_ints(), nslots, joint, sampling, B, tau_e6);
        if (!execJ[pair]) throw std::runtime_error("serving: joint pair graph " + std::to_string(pair) + " not captured");
        CK(cudaGraphLaunch(execJ[pair], e.s));
        break;
      }
      case kOpMediaRows:  // c[1] = first staging row, c[2] = rows: rank 0's staged media rows -> every rank
        if (!e.media_slab) throw std::runtime_error("serving: kOpMediaRows on a rank without media");
        e.media_broadcast(c[1], c[2]);
        if (log_cmd)
          std::fprintf(stderr, "[r%d] serve-cmd #%llu media rows %d..%d\n", e.rank,
                       static_cast<unsigned long long>(cmd_index), c[1], c[1] + c[2]);
        break;
      default:
        throw std::runtime_error("serving: bad command " + std::to_string(c[0]));
    }
    after_cmd(c);  // M1: the idle bookkeeping and HASH_SERVE's op sites
  }
  // rank 0: one command to every rank. slot: the sequence a per-slot op works on (its c[4]); glm53_slots::kNoSlot for
  // an engine-wide op (anything else is refused here, before a word leaves rank 0).
  void issue(int32_t slot, int32_t op, int32_t a = 0, int32_t b = 0, const std::int64_t* toks = nullptr, int n = 0) {
    // The drafter's anchor indexes the embedding table (draft_embed): never a media row or an identity token.
    if (op == kOpDraft0 && (a < 0 || a >= e.c.vocab)) throw std::logic_error("serving: a kOpDraft0 anchor outside the vocabulary");
    if (n < 0 || n > cmd_tok) throw std::logic_error("serving: command payload out of range");
    std::vector<int32_t> c(static_cast<size_t>(cmd_ints()), 0);
    glm53_slots::fill_header(c.data(), op, a, b, n, slot, nslots);
    for (int i = 0; i < n; ++i) c[kCmdHead + i] = static_cast<int32_t>(toks[i]);
    exchange(c.data());
    run_cmd(c.data());
  }
  // rank 0: a command whose payload is raw words at c[8 ..]
  void issue_words(int32_t slot, int32_t op, const int32_t* w, int n) {
    std::vector<int32_t> c(static_cast<size_t>(cmd_ints()), 0);
    glm53_slots::fill_header(c.data(), op, 0, 0, 0, slot, nslots);
    for (int i = 0; i < n; ++i) c[kCmdHead + i] = w[i];
    exchange(c.data());
    run_cmd(c.data());
  }
  // rank 0: one joint verify of slots 0 and 1 (modes: glm53_joint::kGreedy / kSampled per bank)
  void issue_joint(std::int32_t mode0, std::int32_t mode1) {
    std::vector<int32_t> c(static_cast<size_t>(cmd_ints()), 0);
    glm53_joint::Bank banks[glm53_joint::kBanks];
    for (int b = 0; b < glm53_joint::kBanks; ++b) {
      banks[b].slot = b;
      banks[b].mode = b == 0 ? mode0 : mode1;
      banks[b].cap = B;
      banks[b].tau_e6 = tau_e6;
    }
    glm53_joint::fill_joint(c.data(), banks, glm53_joint::kBanks, nslots);
    exchange(c.data());
    run_cmd(c.data());
  }
  // rank 0: a sampled request's parameters -> the slot's device template on every rank (kOpSetSampling)
  void set_sampling(int32_t slot, float temperature, float top_p, std::uint32_t top_k, std::uint64_t seed) {
    int32_t w[6];
    w[0] = 1;
    std::memcpy(&w[1], &temperature, 4);
    std::memcpy(&w[2], &top_p, 4);
    w[3] = static_cast<int32_t>(top_k);
    w[4] = static_cast<int32_t>(static_cast<std::uint32_t>(seed));
    w[5] = static_cast<int32_t>(static_cast<std::uint32_t>(seed >> 32));
    issue_words(slot, kOpSetSampling, w, 6);
  }
  // MIRAGE_GLM53_SAMPLE_CHECK=1: the lockstep digest counters (identical on every rank: every rank compares the same
  // four gathered digests). Returns the mismatches.
  int report_check(const char* when) {
    if (!e.smp_on || !e.smp_check) return 0;
    int chk[2] = {0, 0};
    CK(cudaMemcpyAsync(chk, e.smp_chk, 8, cudaMemcpyDeviceToHost, e.s));
    CK(cudaStreamSynchronize(e.s));
    std::fprintf(stderr, "[r%d] sample-check (%s): %d sampled decisions digested, %d rank mismatches\n", e.rank, when,
                 chk[0], chk[1]);
    return chk[1];
  }
  void follow() {  // ranks 1 .. world - 1
    for (;;) {
      exchange(pinned);
      // If the TP ring aborted (e.g. a peer's progress_timeout during a long idle), the collect kernel broke its wait
      // and copied a stale slot into `pinned` -- that word is an FP32 reduction partial, not a command. Surface the
      // real reason and exit cleanly instead of throwing "bad command" on the garbage op code.
      if (const std::string rf = e.rg_failure(); !rf.empty()) {
        std::fprintf(stderr, "[r%d] serving: tp ring failed, discarding stale command word %d: %s\n", e.rank,
                     static_cast<int>(pinned[0]), rf.c_str());
        break;
      }
      if (pinned[0] == kOpQuit) {
        report_check("quit");
        break;
      }
      if (gate != nullptr) idle_follow(pinned[0]);  // coolidle (design 3.3): a kOpNop idles, any other op activates
      run_cmd(pinned);
    }
  }
};

#ifdef MIRAGE_HAVE_SERVING
namespace ms = mirage::model_service;

// A connected socket as one bidirectional stream buffer (the cursor protocol over TCP: --serve-socket PORT).
class FdBuf final : public std::streambuf {
 public:
  // hb (rank 0 only) with hb_ms > 0: while an input read would block for hb_ms, issue an idle heartbeat and keep
  // waiting, so an idle follower's command gather never reaches the RDMA ring's progress_timeout.
  // gate (coolidle, MIRAGE_GLM53_IDLE_PARK=1; needs hb): the poll waits the grace instead while the gate is active and
  // this connection has delivered input (idle_core.h poll_timeout), so the heartbeat after it is the idle-entry kOpNop;
  // input activates the gate before it is read. Without a gate, today's.
  explicit FdBuf(int fd, Serving* hb = nullptr, int hb_ms = 0, mirage::tp2_serving::RdmaIdleGate* gate = nullptr,
                 int grace_ms = 0)
      : fd_(fd), hb_(hb), hb_ms_(hb_ms), gate_(gate), grace_ms_(grace_ms) {
    if (gate_ != nullptr && (hb_ == nullptr || hb_ms_ <= 0 || grace_ms_ <= 0))
      throw std::logic_error("FdBuf: the idle gate needs the heartbeat and a grace");
    setp(out_, out_ + sizeof out_);
  }
  ~FdBuf() override { sync(); }

 protected:
  int_type underflow() override {
    while (hb_ != nullptr && hb_ms_ > 0) {
      pollfd pfd{fd_, POLLIN, 0};
      const int pr = poll(&pfd, 1, gate_ != nullptr ? idle_timeout() : hb_ms_);
      if (pr > 0 && gate_ != nullptr && gate_->activate()) hb_->idle_exited(glm53_idle::kInput);  // coolidle: early wake
      if (pr > 0) break;                                 // input ready (or hangup): fall through to read
      if (pr == 0) { hb_->idle_heartbeat(); continue; }  // idle gap: heartbeat, then keep waiting
      if (errno == EINTR) continue;
      return traits_type::eof();
    }
    const ssize_t n = read(fd_, in_, sizeof in_);
    if (n <= 0) return traits_type::eof();
    if (gate_ != nullptr) input_ = true;  // coolidle: this connection delivered input (arms the grace)
    setg(in_, in_, in_ + n);
    return traits_type::to_int_type(*gptr());
  }
  int_type overflow(int_type ch) override {
    if (sync() != 0) return traits_type::eof();
    if (ch != traits_type::eof()) { *pptr() = static_cast<char>(ch); pbump(1); }
    return ch;
  }
  int sync() override {
    for (char* p = pbase(); p < pptr();) {
      const ssize_t n = write(fd_, p, static_cast<size_t>(pptr() - p));
      if (n <= 0) return -1;
      p += n;
    }
    setp(out_, out_ + sizeof out_);
    return 0;
  }

 private:
  // coolidle: the poll timeout with a gate (idle_core.h)
  [[nodiscard]] int idle_timeout() const {
    return glm53_idle::poll_timeout(hb_ms_, grace_ms_, !mirage::tp2_serving::RdmaIdleGate::idle(gate_->observe()),
                                    input_);
  }
  int fd_;
  Serving* hb_;
  int hb_ms_;
  mirage::tp2_serving::RdmaIdleGate* gate_;  // coolidle (null: today's)
  int grace_ms_;
  bool input_ = false;  // coolidle: this connection has delivered input
  char in_[1 << 16];
  char out_[1 << 16];
};

// A media_put payload: MIRAGE_GLM53_MEDIA_DIR/<sha256>, a regular file (not followed through a symlink) of exactly
// `bytes`. Every failure is a refusal (media_rejected), never fatal. The frontend unlinks the file after the answer.
std::shared_ptr<const std::vector<std::uint8_t>> read_media_file(const std::string& dir, const std::string& sha,
                                                                 std::uint64_t bytes) {
  const std::string path = dir + "/" + sha;
  const int fd = open(path.c_str(), O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
  if (fd < 0) throw glm53_media::Rejected("media file missing");
  struct stat st {};
  if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || static_cast<std::uint64_t>(st.st_size) != bytes) {
    close(fd);
    throw glm53_media::Rejected("media file size differs");
  }
  auto buf = std::make_shared<std::vector<std::uint8_t>>(bytes);
  for (std::uint64_t got = 0; got < bytes;) {
    const ssize_t r = pread(fd, buf->data() + got, bytes - got, static_cast<off_t>(got));
    if (r <= 0) {
      close(fd);
      throw glm53_media::Rejected("media file read failed");
    }
    got += static_cast<std::uint64_t>(r);
  }
  close(fd);
  return buf;
}

// The GLM slot of rank 0. dev = the position the device state holds (rows processed), hist = the tokens the
// engine fed; after a verify step at anchor position p, rows p .. dev - 1 are KDA-pending and their outputs past
// the anchor are `ahead` (feed, next) pairs.
// Slots (roadmap #3 phase 0): one GlmSlot per --slots; each issues its commands for its own slot `id` (c[4]) and reads
// its results from its own buffers, and the snapshot entries come from the pool every slot shares.
struct GlmSlot final : ms::SlotModel {
  Serving& sv;
  const int32_t id;  // this slot: the slot word of every per-slot command it issues
  glm53_slots::SnapPool& pool;  // the snapshot entries of Serving::snap (shared by every slot; entries owned by one)
  std::int64_t dev = 0, hist = 0, anchor = -1, drafts_for = -1;
  std::deque<std::pair<std::int64_t, std::int64_t>> ahead;
  // marks: the rollback points (SlotModel::mark_rollback_point) a prefill still has to pass
  std::vector<std::pair<std::int64_t, bool>> marks;  // (position, shared prefix)
  // Sampling: want_ = the running request's effective parameters (every greedy request is the canonical greedy {});
  // dev_ = what this slot's device template holds (dev_valid_: since its first kOpSetSampling). A greedy request never
  // issues a command; a sampled one issues kOpSetSampling only when its parameters differ from the device's.
  ms::SamplingParams want_{}, dev_{};
  bool dev_valid_ = false;
  // Media (roadmap #4; nullptr: off): the bookkeeping of media_core.h SlotMedia (tests/media_session_test.cpp drives the
  // same object through SessionEngine). Identity tokens (2^31 + base + row) resolve through the registry; the
  // placements mirror the identity runs of the history the slot holds or replays, which pins their payloads (a replay
  // after a restore re-stages their rows); a request's uploads and admitted items are kept until end_request().
  std::unique_ptr<glm53_media::SlotMedia> media;
  std::uint64_t media_rows_staged = 0, media_cmds = 0;
  // Joint verify (roadmap #3 phase 1, --joint 2; design §1.7): the partner slot whose next block a decode advance of
  // this one also verifies when the partner is decoding too (a passenger: its rows wait in its `ahead` for its next
  // advance), this slot's pending feed and stop rule, and whether a failed joint step this slot rode in lost its state
  // (state_lost: the session resets it and replays the history). partner nullptr: every verify is this slot's own.
  GlmSlot* partner = nullptr;
  glm53_joint::Pending pend;
  bool lost_ = false;
  std::uint64_t joint_steps = 0, passenger_steps = 0;
  // Decode #3 (MIRAGE_GLM53_SUFFIX_LOOKUP=1): rank-0 O(1) 4-gram Suffix Matcher synchronized with `hist`.
  glm53_suffix::SuffixIndex suffix;
  std::uint64_t suffix_hits = 0;
  GlmSlot(Serving& s, int32_t slot, glm53_slots::SnapPool& p) : sv(s), id(slot), pool(p) {}
  // rank 0: a per-slot command for this slot
  void issue(int32_t op, int32_t a = 0, int32_t b = 0, const std::int64_t* toks = nullptr, int n = 0) {
    sv.issue(id, op, a, b, toks, n);
  }
  const SlotState& ds() const { return sv.e.slots.at(static_cast<size_t>(id)); }  // this slot's buffers (readbacks)
  bool accepts_input_token(std::int64_t token) override { return media && media->admit(token); }
  void end_request() noexcept override {
    pend.live = false;  // no passenger any more (its rows ahead stay past the history: the next request truncates)
    if (media) media->end_request();
  }
  void set_stop_rule(std::span<const std::int64_t> eos_ids, std::size_t remaining) override {
    pend.stop_rule(eos_ids, remaining);
  }
  bool state_lost() const override { return lost_; }
  bool passenger_ready() const {
    return !lost_ && glm53_joint::passenger_ready(pend, ahead.empty(), hist, dev, sv.e.c.vocab);
  }
  bool is_vocab(std::int64_t t) const { return t >= 0 && t < sv.e.c.vocab; }
  std::uint64_t max_positions() const override { return static_cast<std::uint64_t>(sv.e.max_tokens - 4 * kRows); }
  std::size_t max_run_tokens() const override { return static_cast<std::size_t>(sv.cmd_tok); }
  bool supports_sampling() const override { return sv.sampling; }
  void set_sampling(const ms::SamplingParams& p) override {
    const ms::SamplingParams eff = p.greedy() ? ms::SamplingParams{} : p;
    if (eff == want_) return;
    // rows a verify computed ahead were drawn (or argmaxed) under the previous parameters: drop them (run() then
    // truncates the device state back to the history)
    ahead.clear();
    pend.forget();
    want_ = eff;
    if (eff.greedy() || (dev_valid_ && eff == dev_)) return;
    sv.set_sampling(id, eff.temperature, eff.top_p, eff.top_k, eff.seed);
    dev_ = eff;
    dev_valid_ = true;
  }
  void reset_device() {  // the device state back to position 0 (the history the session keeps is another matter)
    issue(kOpReset);
    dev = hist = 0;
    anchor = drafts_for = -1;
    ahead.clear();
    marks.clear();
    pool.forget(id);
    pend.forget();
    suffix.reset();
  }
  void reset() override {  // the session's history is gone too (recover / lost state): nothing stays pinned
    lost_ = false;
    reset_device();
    if (media) media->reset();
  }
  // Memory M1 (docs/plans/glm-memory.md section 2.6): rank 0 reads this slot's ring error record with a copy queued
  // before a synchronization the command needs anyway (a verify's, each joint bank's, a prefill's end) and once per
  // idle period. The DSA state is replicated, so a tag mismatch is the same on every rank and rank 0's record
  // speaks for all. A set record -- or MIRAGE_GLM53_IDX_RING_TRIP=n's synthetic one at rank 0's n-th check -- fails
  // closed: the TAG MISMATCH line, the slot marked lost, its device state reset (kOpReset clears the record on every
  // rank; its snapshots are forgotten); inside a request, the request then fails with no token of that command.
  int ring_err_[glm53_entry_ring::kErrWords] = {0, 0, 0, 0};
  void ring_read() {  // queue the copy (before the synchronization)
    if (sv.e.idx_ring) CK(cudaMemcpyAsync(ring_err_, ds().ering_err, sizeof ring_err_, cudaMemcpyDeviceToHost, sv.e.s));
  }
  bool ring_bad(glm53_entry_ring::Check c) {  // after it (c: its class): the record is set, or the TRIP check is this
    if (!sv.e.idx_ring) return false;
    if (sv.e.idx_ring_trip.count(c) && ring_err_[0] == 0) ring_trip_ = true;  // rank 0's checks, per class too
    return ring_err_[0] != 0 || ring_trip_;
  }
  bool ring_trip_ = false;  // the record in ring_err_ is MIRAGE_GLM53_IDX_RING_TRIP's
  void ring_lost(const char* where) {  // the line, the slot lost and reset (no throw)
    if (ring_trip_)
      std::fprintf(stderr, "[r0] idx-ring: TAG MISMATCH slot %d at %s: synthetic (MIRAGE_GLM53_IDX_RING_TRIP: %s, "
                   "ring check %llu) (fail closed)\n", id, where, sv.e.idx_ring_trip.text().c_str(),
                   static_cast<unsigned long long>(sv.e.idx_ring_trip.seen[0]));
    else
      std::fprintf(stderr, "[r0] idx-ring: TAG MISMATCH slot %d layer %d position %d tag %d at %s (fail closed)\n", id,
                   ring_err_[1], ring_err_[2], ring_err_[3], where);
    ring_trip_ = false;
    lost_ = true;
    reset_device();
  }
  [[noreturn]] void ring_fail(const char* where) {  // inside a request: the request fails too
    ring_lost(where);
    throw std::runtime_error("glm slot " + std::to_string(id) + ": indexer entries ring tag mismatch at " + where +
                             " (fail closed; the slot was reset)");
  }
  // Once per idle period (Serving::idle_check, rank 0): every slot not already lost; marks a failing one lost and
  // leaves its reset to its next request's lost-state path (no command is issued while idle). One line per period.
  static void ring_idle_check(void* all) {
    int checked = 0, bad = 0;
    for (const auto& g : *static_cast<std::vector<std::unique_ptr<GlmSlot>>*>(all)) {
      if (g->lost_) continue;
      g->ring_read();
      CK(cudaStreamSynchronize(g->sv.e.s));
      ++checked;
      if (!g->ring_bad(glm53_entry_ring::Check::idle)) continue;
      ++bad;
      if (g->ring_trip_)
        std::fprintf(stderr, "[r0] idx-ring: TAG MISMATCH slot %d at idle: synthetic (MIRAGE_GLM53_IDX_RING_TRIP: %s, "
                     "ring check %llu) (fail closed: the slot is lost, its next request replays)\n", g->id,
                     g->sv.e.idx_ring_trip.text().c_str(),
                     static_cast<unsigned long long>(g->sv.e.idx_ring_trip.seen[0]));
      else
        std::fprintf(stderr, "[r0] idx-ring: TAG MISMATCH slot %d layer %d position %d tag %d at idle (fail closed: "
                     "the slot is lost, its next request replays)\n", g->id, g->ring_err_[1], g->ring_err_[2],
                     g->ring_err_[3]);
      g->ring_trip_ = false;
      g->lost_ = true;
    }
    std::fprintf(stderr, "[r0] idx-ring idle check: %d slot(s) checked, %d with a mismatch\n", checked, bad);
  }
  void mark_rollback_point(std::uint64_t position, ms::RollbackHint kind) override {
    marks.emplace_back(static_cast<std::int64_t>(position), kind == ms::RollbackHint::shared_prefix);
  }
  void snapshot_here(glm53_slots::SnapTier tier) {  // right after a prefill command: dev rows, all committed
    const glm53_slots::SnapPool::Take t = pool.plan(id, dev, tier);
    if (t.entry < 0) return;
    if (t.copy) {
      pool.release(t.entry);  // its previous owner (maybe another slot in legacy mode) no longer finds it on failure
      issue(kOpSnapshot, t.entry);
    }
    pool.commit(t, id, dev, tier);
  }
  void snapshot_here(bool shared) {
    snapshot_here(shared ? glm53_slots::SnapTier::root : glm53_slots::SnapTier::tip);
  }
  std::uint64_t truncate(std::uint64_t n) override {
    ahead.clear();
    marks.clear();
    pend.forget();
    const auto pos = static_cast<std::int64_t>(n);
    // The history now ends at n. Runs below n stay pinned even when the state restores below them: the session
    // replays history[restored, n) next, with the same identity tokens.
    if (media) media->truncate(pos);
    pool.drop_after(id, pos);  // this slot's entries past n: their positions are about to hold other tokens
    if (pos == dev) { hist = dev; suffix.truncate(static_cast<size_t>(dev)); return n; }
    if (anchor >= 0 && pos >= anchor && pos <= dev) {  // inside the last verify's pending rows
      issue(kOpTruncate, static_cast<int32_t>(pos), static_cast<int32_t>(pos - anchor));
      dev = hist = pos;
      drafts_for = -1;
      suffix.truncate(static_cast<size_t>(dev));
      return n;
    }
    const int best = pool.best(id, pos);  // this slot's latest snapshot at or below n; the session replays the rest
    if (best < 0) {
      reset_device();
      return 0;
    }
    const std::int64_t at = pool.entry(best).pos;
    issue(kOpRestore, best, static_cast<int32_t>(at));
    dev = hist = at;
    anchor = drafts_for = -1;
    pool.touch(best);
    suffix.truncate(static_cast<size_t>(dev));
    return static_cast<std::uint64_t>(dev);
  }
  // Rank 0: copy the media rows a prefill command references into the staging area (consecutive rows of an item in
  // one copy) and broadcast them (op 13). The H2D copies precede the broadcast on the stream.
  void stage(const std::vector<std::pair<const glm53_media::Item*, std::uint32_t>>& rows) {
    const size_t rb = static_cast<size_t>(sv.e.c.H) * 2;
    char* slab = static_cast<char*>(sv.e.media_slab);
    for (size_t a = 0; a < rows.size();) {
      size_t b = a + 1;
      while (b < rows.size() && rows[b].first == rows[a].first && rows[b].second == rows[b - 1].second + 1) ++b;
      const glm53_media::Item& item = *rows[a].first;
      // the item's rows: an embed_bf16 upload itself, or the tower's rows of an rgb8 canvas (media_core.h Item)
      if (!item.payload || item.payload->size() != static_cast<size_t>(item.desc.tokens) * rb)
        throw std::runtime_error("glm slot: media rows unavailable for staging");
      CK(cudaMemcpyAsync(slab + a * rb, item.payload->data() + static_cast<size_t>(rows[a].second) * rb, (b - a) * rb,
                         cudaMemcpyHostToDevice, sv.e.s));
      a = b;
    }
    sv.issue(glm53_slots::kNoSlot, kOpMediaRows, 0, static_cast<int32_t>(rows.size()));  // engine-wide staging rows
    media_rows_staged += rows.size();
    ++media_cmds;
  }
  bool output_ready(std::int64_t feed) const override { return !ahead.empty() && ahead.front().first == feed; }
  // The driver's decode step with the partner as a passenger (roadmap #3 phase 1): one joint verify of both slots'
  // next blocks (kOpJointVerify, slots 0 and 1). This slot's rows as its solo verify's; the partner's wait in its
  // `ahead` for its next advance, which feeds its pending token and is served without a forward (output_ready). Both
  // slots' results in one synchronization (positions + the 8 rows a bank can commit).
  std::int64_t joint_verify(std::int64_t feed) {
    namespace gj = glm53_joint;
    GlmSlot& p = *partner;
    if (drafts_for != feed) issue(kOpDraft0, static_cast<int32_t>(feed));
    // the passenger's first decode step after its prefill has no drafts for its pending feed yet
    if (p.drafts_for != p.pend.last_out) p.issue(kOpDraft0, static_cast<int32_t>(p.pend.last_out));
    GlmSlot* s[gj::kBanks] = {id == 0 ? this : &p, id == 0 ? &p : this};
    const std::int64_t at[gj::kBanks] = {s[0]->dev, s[1]->dev};
    const bool smp[gj::kBanks] = {!s[0]->want_.greedy(), !s[1]->want_.greedy()};
    int st[gj::kBanks][2], g[gj::kBanks][gj::kBankRows];
    int chk[2] = {0, 0};
    try {
      sv.issue_joint(smp[0] ? gj::kSampled : gj::kGreedy, smp[1] ? gj::kSampled : gj::kGreedy);
      for (int b = 0; b < gj::kBanks; ++b) {
        CK(cudaMemcpyAsync(st[b], s[b]->ds().state, 8, cudaMemcpyDeviceToHost, sv.e.s));
        CK(cudaMemcpyAsync(g[b], s[b]->ds().out_argmax + at[b], sizeof g[b], cudaMemcpyDeviceToHost, sv.e.s));
      }
      if ((smp[0] || smp[1]) && sv.e.smp_check) CK(cudaMemcpyAsync(chk, sv.e.smp_chk, 8, cudaMemcpyDeviceToHost, sv.e.s));
      for (int b = 0; b < gj::kBanks; ++b) s[b]->ring_read();  // M1: each bank's slot's ring record
      CK(cudaStreamSynchronize(sv.e.s));
    } catch (...) {
      p.lost_ = true;  // the partner's device state moved with the failed step: the session replays it
      throw;
    }
    // M1: only the failing bank's slot fails (the banks share no DSA buffers): the passenger's is marked lost and
    // reset (its next advance replays its history), the driver's fails this request after the passenger's rows
    bool ring_bank[gj::kBanks];
    for (int b = 0; b < gj::kBanks; ++b) ring_bank[b] = s[b]->ring_bad(glm53_entry_ring::Check::joint);
    if (ring_bank[p.id]) p.ring_lost("joint verify (passenger)");
    if (chk[1] > sv.check_seen) {
      std::fprintf(stderr, "[r0] sample-check: LOCKSTEP DIGEST MISMATCH (%d of %d sampled decisions)\n", chk[1], chk[0]);
      sv.check_seen = chk[1];
    }
    int k[gj::kBanks];
    for (int b = 0; b < gj::kBanks; ++b) {
      k[b] = st[b][1] - static_cast<int>(at[b]);
      if (k[b] < 1 || k[b] > gj::kBankRows)
        throw std::runtime_error("glm slot: a joint step committed " + std::to_string(k[b]) + " rows on slot " +
                                 std::to_string(b));
    }
    const int pb = p.id, db = id;
    if (!ring_bank[pb]) {  // M1: a lost passenger keeps nothing of this step
      p.ahead = gj::ahead_rows(g[pb], k[pb], p.pend.last_out);  // served from its next advance on
      p.anchor = at[pb];
      p.dev = st[pb][1];
      p.drafts_for = g[pb][k[pb] - 1];  // the step drafted its next block from its bonus token
      ++p.passenger_steps;
    }
    if (ring_bank[db]) ring_fail("joint verify");
    ahead = gj::ahead_rows(g[db], k[db], -1);
    anchor = at[db];
    dev = st[db][1];
    hist = at[db] + 1;
    drafts_for = g[db][k[db] - 1];
    ++joint_steps;
    if (sv.log_cmd)
      std::fprintf(stderr, "[r0] joint verify: driver slot %d at %lld +%d, passenger slot %d at %lld +%d\n", db,
                   static_cast<long long>(at[db]), k[db], pb, static_cast<long long>(at[pb]), k[pb]);
    return g[db][0];
  }
  std::int64_t run(std::span<const std::int64_t> ts, bool want) override {
    if (want && ts.size() == 1 && output_ready(ts[0])) {
      ++hist;
      suffix.append(is_vocab(ts[0]) ? static_cast<std::int32_t>(ts[0]) : -1);
      const auto r = ahead.front().second;
      ahead.pop_front();
      pend.returned(r);
      return r;
    }
    ahead.clear();
    if (hist != dev) {  // rows the history never took
      if (anchor < 0 || hist < anchor) throw std::runtime_error("glm slot: history behind the device state");
      issue(kOpTruncate, static_cast<int32_t>(hist), static_cast<int32_t>(hist - anchor));
      dev = hist;
      drafts_for = -1;
    }
    // One verify step anchored at this feed (sampled: row 0 draws at its position + 1). Invariant: a verify anchor is a
    // vocabulary token (the drafter embeds it from the table, draft_embed; Serving::issue refuses a kOpDraft0 of
    // anything else). A media token never is one: a one-token run of it (a prompt that ends inside an image) takes the
    // prefill way below, and the next verify anchors at the token that run returns.
    if (want && ts.size() == 1 && is_vocab(ts[0])) {
      if (partner && partner->passenger_ready()) {
        const std::int64_t r = joint_verify(ts[0]);
        suffix.append(static_cast<std::int32_t>(ts[0]));
        pend.returned(r);
        return r;
      }
      const std::int64_t p = dev;
      const bool sampled = !want_.greedy();
      // Decode #3 (MIRAGE_GLM53_SUFFIX_LOOKUP=1): try O(1) 4-gram suffix lookup before invoking drafter; when a
      // strong match (>= 4 suffix match & >= 4 valid continuation drafts) is found, run kOpVerifyExt (execV_nodraft),
      // keeping draft_ctx synced while skipping draft_forward (~2.5-3.5 ms saved), 100% lossless for greedy & sampled!
      bool used_suffix = false;
      if (sv.suffix_lookup && sv.B >= 5 && sv.sets[static_cast<size_t>(id)].execV_nodraft) {
        std::int32_t sdrafts[kRows] = {};
        const auto m = suffix.lookup(static_cast<std::int32_t>(ts[0]), sv.B - 1, 4, 4, sdrafts);
        if (m.draft_len >= 4) {
          std::int64_t block[kRows];
          block[0] = ts[0];
          for (int i = 0; i < m.draft_len; ++i) block[1 + i] = sdrafts[i];
          const std::int64_t pad = sdrafts[m.draft_len - 1];
          for (int i = 1 + m.draft_len; i < sv.B; ++i) block[i] = pad;
          issue(kOpVerifyExt, sampled ? 1 : 0, 1 + m.draft_len, block, sv.B);
          used_suffix = true;
          ++suffix_hits;
        }
      }
      if (!used_suffix) {
        if (drafts_for != ts[0]) issue(kOpDraft0, static_cast<int32_t>(ts[0]));
        const int32_t vop = sampled ? (sv.e.m7b_sample ? kOpVerifyS : kOpVerifySF) : kOpVerify;
        issue(vop);
      }
      int st[2];
      CK(cudaMemcpyAsync(st, ds().state, 8, cudaMemcpyDeviceToHost, sv.e.s));
      int chk[2] = {0, 0};
      if (sampled && sv.e.smp_check) CK(cudaMemcpyAsync(chk, sv.e.smp_chk, 8, cudaMemcpyDeviceToHost, sv.e.s));
      ring_read();  // M1
      CK(cudaStreamSynchronize(sv.e.s));
      if (ring_bad(glm53_entry_ring::Check::verify)) ring_fail("verify");
      if (chk[1] > sv.check_seen) {
        std::fprintf(stderr, "[r0] sample-check: LOCKSTEP DIGEST MISMATCH (%d of %d sampled decisions)\n", chk[1],
                     chk[0]);
        sv.check_seen = chk[1];
      }
      const int k = st[1] - static_cast<int>(p);  // committed rows: n_match + 1
      std::vector<int> g(static_cast<size_t>(k));
      CK(cudaMemcpy(g.data(), ds().out_argmax + p, static_cast<size_t>(k) * 4, cudaMemcpyDeviceToHost));
      for (int r = 0; r + 1 < k; ++r) ahead.emplace_back(g[r], g[r + 1]);
      anchor = p;
      dev = st[1];
      hist = p + 1;
      suffix.append(static_cast<std::int32_t>(ts[0]));
      drafts_for = used_suffix ? -1 : g[k - 1];  // suffix path skipped draft_forward; drafter path drafted next block
      pend.returned(g[0]);
      return g[0];
    }
    for (size_t o = 0; o < ts.size();) {  // prefill (rows commit at once), split at the rollback points
      std::int64_t n = static_cast<std::int64_t>(std::min<size_t>(static_cast<size_t>(sv.cmd_tok), ts.size() - o));
      for (const auto& m : marks)
        if (m.first > dev && m.first < dev + n) n = m.first - dev;
      // a sampled request's final piece also draws the token after it (kOpPrefill c[2] = 1, after the marks above
      // shortened n: the session's turn mark at prompt_end - 1 makes that piece one token on exec1)
      const bool last = o + static_cast<size_t>(n) == ts.size();
      const int32_t draw = want && last && !want_.greedy() ? 1 : 0;
      const auto piece = ts.subspan(o, static_cast<size_t>(n));
      if (media) {  // identity tokens -> -(1 + staging row); their rows staged and broadcast first (op 13)
        const auto plan = media->piece(dev, piece, sv.e.c.vocab, static_cast<size_t>(sv.e.media_rows));
        if (!plan.rows.empty()) stage(plan.rows);
        const std::vector<std::int64_t> cmd(plan.cmd.begin(), plan.cmd.end());
        issue(kOpPrefill, static_cast<int32_t>(dev), draw, cmd.data(), static_cast<int>(n));
      } else {
        if (!std::all_of(piece.begin(), piece.end(), [&](std::int64_t t) { return is_vocab(t); }))
          throw std::logic_error("glm slot: a prompt token outside the vocabulary without media");
        issue(kOpPrefill, static_cast<int32_t>(dev), draw, piece.data(), static_cast<int>(n));
      }
      for (std::int64_t t : piece) suffix.append(is_vocab(t) ? static_cast<std::int32_t>(t) : -1);
      dev += n;
      o += static_cast<size_t>(n);
      bool at = false, shared = false, before_root = false;
      for (const auto& m : marks) {
        if (m.first == dev) { at = true; shared = shared || m.second; }
        else if (m.second && m.first > dev) before_root = true;
      }
      if (at) snapshot_here(shared);
      else if (!(want && last) && !(before_root && pool.count(id, glm53_slots::SnapTier::root) == 0) &&
               pool.should_mark_chunk(id, dev))
        snapshot_here(glm53_slots::SnapTier::mark);
    }
    hist = dev;
    anchor = drafts_for = -1;
    if (!want) {
      pend.forget();
      return 0;
    }
    int v = 0;
    CK(cudaMemcpyAsync(&v, ds().out_argmax + dev - 1, 4, cudaMemcpyDeviceToHost, sv.e.s));
    ring_read();  // M1
    CK(cudaStreamSynchronize(sv.e.s));
    if (ring_bad(glm53_entry_ring::Check::prefill)) ring_fail("prefill");
    pend.returned(v);
    return v;
  }
};
#endif

std::string arg(int argc, char** argv, const char* name, const char* def = nullptr) {
  for (int i = 1; i + 1 < argc; ++i)
    if (std::strcmp(argv[i], name) == 0) return argv[i + 1];
  if (!def) throw std::runtime_error(std::string("missing ") + name);
  return def;
}
bool flag(int argc, char** argv, const char* name) {
  for (int i = 1; i < argc; ++i)
    if (std::strcmp(argv[i], name) == 0) return true;
  return false;
}
// A comma-separated list of non-negative integers (an env variable or an argument); empty when unset; throws on
// anything else, so a typo in a measurement window stops the run instead of silently measuring nothing.
std::vector<long long> int_list(const std::string& what, const std::string& text) {
  std::vector<long long> v;
  size_t i = 0;
  while (i < text.size()) {
    size_t j = text.find(',', i);
    if (j == std::string::npos) j = text.size();
    const std::string item = text.substr(i, j - i);
    if (item.empty() || item.find_first_not_of("0123456789") != std::string::npos || item.size() > 15)
      throw std::runtime_error(what + ": not a list of non-negative integers: " + text);
    v.push_back(std::stoll(item));
    i = j + 1;
  }
  return v;
}
std::vector<long long> env_list(const char* name) {
  const char* v = std::getenv(name);
  return v && *v ? int_list(name, v) : std::vector<long long>{};
}

// Free memory now (roadmap #3 phase 0: the slot count is sized from these readings): the CUDA view and the kernel's
// (/proc/meminfo; GB10's GPU allocates from the same LPDDR5X). Bytes; -1 where unreadable.
struct MemReading {
  double cuda_free = -1, cuda_total = -1, avail = -1, mem_free = -1;
  double best() const { return avail >= 0 ? avail : cuda_free; }  // what the guard and the sizing use
};
MemReading mem_now() {
  MemReading m;
  size_t f = 0, t = 0;
  if (cudaMemGetInfo(&f, &t) == cudaSuccess) {
    m.cuda_free = static_cast<double>(f);
    m.cuda_total = static_cast<double>(t);
  }
  std::ifstream in("/proc/meminfo");
  std::string key, rest;
  long long kb = 0;
  while (in >> key >> kb) {
    std::getline(in, rest);
    if (key == "MemAvailable:") m.avail = static_cast<double>(kb) * 1024.0;
    if (key == "MemFree:") m.mem_free = static_cast<double>(kb) * 1024.0;
  }
  return m;
}
void mem_log(int rank, const std::string& stage, const MemReading& m) {
  std::fprintf(stderr, "[r%d] memory %s: cuda free %.3f GB of %.3f GB, MemAvailable %.3f GB, MemFree %.3f GB\n", rank,
               stage.c_str(), m.cuda_free / 1e9, m.cuda_total / 1e9, m.avail / 1e9, m.mem_free / 1e9);
}

// coolidle (design 3.7): the calling thread (main, before any other thread exists) leaves CPUs n - 2 and n - 1 (n = the
// online CPUs; idle_core.h reserved_cpus) to the proxies. Their pins come from sysconf, not from this mask, so their
// CPUs do not move. A failure leaves the mask as it was and does not stop the start-up: the start-up line reports it
// (the proxies then share their CPUs, as today).
std::string reserve_proxy_cpus() {
  const glm53_idle::Reserved r = glm53_idle::reserved_cpus(sysconf(_SC_NPROCESSORS_ONLN));
  if (!r.any()) return glm53_idle::unreserved_text("fewer than 3 online CPUs");
  if (r.second >= CPU_SETSIZE) return glm53_idle::unreserved_text("CPU " + std::to_string(r.second) + " past CPU_SETSIZE");
  cpu_set_t set;
  CPU_ZERO(&set);
  if (sched_getaffinity(0, sizeof set, &set) != 0)
    return glm53_idle::unreserved_text(std::string("sched_getaffinity: ") + std::strerror(errno));
  CPU_CLR(r.first, &set);
  CPU_CLR(r.second, &set);
  if (CPU_COUNT(&set) == 0) return glm53_idle::unreserved_text("the main thread may run only on the proxies' CPUs");
  if (sched_setaffinity(0, sizeof set, &set) != 0)
    return glm53_idle::unreserved_text(std::string("sched_setaffinity: ") + std::strerror(errno));
  CPU_ZERO(&set);
  if (sched_getaffinity(0, sizeof set, &set) != 0)
    return glm53_idle::unreserved_text(std::string("sched_getaffinity after the change: ") + std::strerror(errno));
  std::vector<int> mine;
  for (int c = 0; c < CPU_SETSIZE; ++c)
    if (CPU_ISSET(c, &set)) mine.push_back(c);
  return glm53_idle::reserved_text(r, mine);
}

}  // namespace

int main(int argc, char** argv) try {
  Engine e;
  e.rank = std::stoi(arg(argc, argv, "--rank"));
  e.world = std::stoi(arg(argc, argv, "--world", "4"));
  {  // the window (ctx_limits.h): below 128 GlmSlot::max_positions() (T - 64) wrapped; above 2^24 positions lose FP32
     // exactness (the drafter's RoPE) and the index arithmetic is unchecked. Refused before any device work.
    const long long mt = std::stoll(arg(argc, argv, "--max-tokens", "8192"));
    if (const std::string why = glm53_ctx::check_max_tokens(mt); !why.empty()) throw std::runtime_error(why);
    e.max_tokens = static_cast<int>(mt);
  }
  e.collapse = flag(argc, argv, "--collapse-moe-scales");
  const std::string experts_fmt = arg(argc, argv, "--experts", "fp8");
  if (experts_fmt != "fp8" && experts_fmt != "nvfp4" && experts_fmt != "nvfp4-amax")
    throw std::runtime_error("--experts fp8|nvfp4|nvfp4-amax");
  e.nvfp4 = experts_fmt != "fp8";
  e.mse4 = experts_fmt == "nvfp4" ? 1 : 0;
  const int span = std::stoi(arg(argc, argv, "--rows", "1"));
  if (span < 1 || span > kRows) throw std::runtime_error("--rows must be 1 .. 16");
  const int pchunk = std::stoi(arg(argc, argv, "--prefill-chunk", "0"));  // batch-only grouped-MoE prefill
  if (const std::string why = glm53_ctx::check_prefill_chunk(pchunk); !why.empty()) throw std::runtime_error(why);
  const int vrows = std::stoi(arg(argc, argv, "--verify", "0"));
  if (vrows != 0 && (vrows < 2 || vrows > kRows)) throw std::runtime_error("--verify must be 2 .. 16");
  // Sampled batch runs (roadmap #2 gates; serving takes the parameters per request): --temperature T [--top-p P]
  // [--top-k K] [--seed S] (one run) or --sample-runs FILE (a JSON list of {"temperature", "top_p", "top_k", "seed"};
  // temperature 0 = a greedy run on the greedy graphs). Every run starts from the same prefilled prompt. With --verify
  // a sampled run is speculative (the sampled verify graph), without it the non-speculative one-row reference.
  // --sample-sweep N [--sweep-skip K] [--dump-row FILE]: after K greedy steps past the prompt, redraw the next position
  // N times per sampled entry (seeds seed .. seed + N - 1) from one gathered row, dumped as raw FP32 for m7_ref (gates
  // 0 and 4). --sample-bench N (with --verify): time the sampled rows' exchange + draws alone, per active-row count.
  std::vector<m7::SamplerParams> sruns;
  {
    const auto entry = [](double t, double p, unsigned long long k, unsigned long long seed) {
      if (!(t >= 0.0 && t <= 1000.0) || !(p > 0.0 && p <= 1.0) || k > 0xffffffffULL)
        throw std::runtime_error("sampling parameters out of range");
      m7::SamplerParams q{};
      q.temperature = static_cast<float>(t);
      q.mode = q.temperature > 0.0F ? 1U : 0U;
      q.top_p = static_cast<float>(p);
      q.top_k = static_cast<std::uint32_t>(k);
      q.seed = seed;
      return q;
    };
    const std::string rf = arg(argc, argv, "--sample-runs", "");
    if (!rf.empty()) {
      std::ifstream in(rf);
      if (!in) throw std::runtime_error("cannot open --sample-runs " + rf);
      for (const json& r : json::parse(in))
        sruns.push_back(entry(r.at("temperature").get<double>(), r.value("top_p", 1.0),
                              r.value("top_k", 0ULL), r.value("seed", 0ULL)));
    }
    const std::string t = arg(argc, argv, "--temperature", "");
    if (!t.empty())
      sruns.push_back(entry(std::stod(t), std::stod(arg(argc, argv, "--top-p", "1")),
                            std::stoull(arg(argc, argv, "--top-k", "0")), std::stoull(arg(argc, argv, "--seed", "0"))));
  }
  const int sweep_n = std::stoi(arg(argc, argv, "--sample-sweep", "0"));
  const int sweep_skip = std::stoi(arg(argc, argv, "--sweep-skip", "0"));
  const int bench_n = std::stoi(arg(argc, argv, "--sample-bench", "0"));
  const bool sampled_batch = !sruns.empty() || sweep_n > 0;
  const bool sampling_env = [] { const char* v = std::getenv("MIRAGE_GLM53_SAMPLING"); return !(v && v[0] == '0'); }();
  if (sampled_batch && !sampling_env) throw std::runtime_error("sampled batch runs with MIRAGE_GLM53_SAMPLING=0");
  if (sweep_n < 0 || sweep_skip < 0 || bench_n < 0 || (bench_n > 0 && !vrows))
    throw std::runtime_error("--sample-sweep / --sweep-skip / --sample-bench (needs --verify) out of range");
  std::vector<int> oracle_seq;
  const std::string draft_dir = arg(argc, argv, "--draft", "");
  if (vrows && draft_dir.empty()) {
    oracle_seq = json::parse(std::ifstream(arg(argc, argv, "--oracle"))).get<std::vector<int>>();
    e.corrupt = std::stoi(arg(argc, argv, "--corrupt", "0"));
  }
  const bool use_graph = !flag(argc, argv, "--no-graph");
  const bool serving = flag(argc, argv, "--serve-session");
  {  // Idle-aware waiting (coolidle phase A, docs/plans/glm-coolidle.md section 5; idle_core.h): MIRAGE_GLM53_IDLE_PARK=1
     // under --serve-session only; batch mode ignores it with one line. A malformed value, or IDLE_PARK=1 without the
     // RDMA ring or the heartbeat, is refused here, before any device work, alike on every rank.
    const auto env = [](const char* k) -> const char* { return std::getenv(k); };
    e.idle = glm53_idle::parse(env);
    const glm53_idle::Mode m = glm53_idle::mode(e.idle, serving);
    if (m == glm53_idle::Mode::ignored) std::fprintf(stderr, "%s\n", glm53_idle::ignored_line(e.rank).c_str());
    if (const std::string why = glm53_idle::refusal(e.idle, serving, env); !why.empty()) throw std::runtime_error(why);
    e.idle_on = m == glm53_idle::Mode::on;
  }
  // --slots N (serving; roadmap #3 phase 0): N sequences, each with its own device state (KDA states and pending rows,
  // DSA caches, the drafter ring, the outputs, the sampling template); weights and scratch shared; one command at a
  // time. 1 (the default) is the single-slot engine: the same graphs, commands and outputs. Batch runs use one slot.
  const int nslots = std::stoi(arg(argc, argv, "--slots", "1"));
  if (nslots < 1 || nslots > glm53_slots::kMaxSlots) throw std::runtime_error("--slots must be 1 .. 8");
  if (nslots > 1 && !serving) throw std::runtime_error("--slots is serving-only (batch runs use one slot)");
  // --joint 2 (serving; roadmap #3 phase 1): the 2-way joint verify of slots 0 and 1 (four pair graphs, kOpJointVerify):
  // a decode advance of one slot also verifies the other's next block when that slot is decoding too (a passenger,
  // GlmSlot), so one forward serves both. 0 (the default): every verify is one slot's own (phase 0's behaviour). Needs
  // --slots >= 2, the drafter and --verify 8.
  const int joint = std::stoi(arg(argc, argv, "--joint", "0"));
  if (joint != 0 && joint != 2) throw std::runtime_error("--joint must be 0 or 2");
  if (joint && (!serving || nslots < 2)) throw std::runtime_error("--joint 2 needs --serve-session and --slots >= 2");
  if (joint && (vrows != glm53_joint::kBankRows || draft_dir.empty()))
    throw std::runtime_error("--joint 2 needs the drafter (--draft) and --verify 8");
  // --joint-test FILE (batch; roadmap #3 phase 1 gates G2 / G6): two prompts on two slots, solo and joint (the block
  // after --tokens-list)
  const bool joint_test = !serving && !arg(argc, argv, "--joint-test", "").empty();
  // Media (roadmap #4 phase 1). Serving: MIRAGE_GLM53_MEDIA_EMBED_INPUT=1 (test-only until the native tower, phase 2)
  // advertises the cursor protocol's media capability with format embed_bf16 (precomputed tower rows, e.g. the CPU
  // reference's) and translates identity tokens per prefill command. Batch: --media FILE (teacher forcing with tower
  // rows; --tokens references them as -(1 + row)). MIRAGE_GLM53_MEDIA_BCAST=nccl (default: one ncclBroadcast per
  // command with media) | ring (the TP all-gather in 127-row pieces: the RDMA ring every TP command already uses).
  // Phase 2 (the native tower, rank 0): MIRAGE_GLM53_MEDIA=1 advertises format rgb8 (the front's uint8 canvas); rank 0
  // loads the 347 BF16 tower tensors from MIRAGE_GLM53_VISION_WEIGHTS (the model directory or its shard file; default
  // /model), runs the tower at media_put and keeps the rows. MIRAGE_GLM53_TOWER_MAX_TOKENS (default 8000) sizes it,
  // MIRAGE_GLM53_TOWER_REF=1 selects the CUDA-core reference kernels (diagnostics). Every rank sets the same media env
  // (the configuration check below compares the staging rows).
  const auto env_on = [](const char* k) { const char* v = std::getenv(k); return v && v[0] == '1'; };
  const bool media_embed = serving && env_on("MIRAGE_GLM53_MEDIA_EMBED_INPUT");
  const bool media_tower = serving && env_on("MIRAGE_GLM53_MEDIA");
  const bool media_serving = media_embed || media_tower;
  const auto tower_cfg = [] {
    const char* w = std::getenv("MIRAGE_GLM53_VISION_WEIGHTS");
    const char* t = std::getenv("MIRAGE_GLM53_TOWER_MAX_TOKENS");
    const char* r = std::getenv("MIRAGE_GLM53_TOWER_REF");
    return std::tuple<std::string, int, bool>(w && *w ? w : "/model", t && *t ? std::stoi(t) : 8000, r && r[0] == '1');
  }();
  std::unique_ptr<glm53_vision::GpuTower> tower;  // rank 0, when an rgb8 image can arrive
  void* tower_rows = nullptr;                      // device BF16 [max tokens][hidden]: the rows of one media_put
  const auto make_tower = [&] {
    const auto& [path, max_t, ref] = tower_cfg;
    const auto t0 = std::chrono::steady_clock::now();
    tower = std::make_unique<glm53_vision::GpuTower>(glm53_vision::load_weights(path), max_t, ref);
    CK(cudaMalloc(&tower_rows, static_cast<size_t>(max_t) * e.c.H * 2));
    std::fprintf(stderr, "[r0] vision tower: %.2f GB on the GPU (weights + scratch for %d tokens), %s kernels, from %s "
                 "in %.1f s\n", tower->device_bytes() / 1e9, max_t, ref ? "CUDA-core reference" : "tensor-core",
                 path.c_str(), std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
  };
  const std::string media_file = arg(argc, argv, "--media", "");
  if (serving && !media_file.empty()) throw std::runtime_error("--media is batch-only (serving takes media_put)");
  if (const char* v = std::getenv("MIRAGE_GLM53_MEDIA_BCAST"); v && *v) {
    if (std::strcmp(v, "nccl") == 0) e.media_bcast = 0;
    else if (std::strcmp(v, "ring") == 0) e.media_bcast = 1;
    else throw std::runtime_error("MIRAGE_GLM53_MEDIA_BCAST must be nccl or ring");
  }
  // --serve-session on stdin / stdout: the protocol keeps the original stdout; anything else written there (NCCL's
  // version banner, printf) goes to stderr instead
  int proto_fd = 1;
  if (serving && std::string(arg(argc, argv, "--serve-socket", "0")) == "0") {
    std::fflush(stdout);
    proto_fd = dup(1);
    if (proto_fd < 0 || dup2(2, 1) < 0) throw std::runtime_error("serve: cannot redirect stdout");
  }
  e.vtau = std::stof(arg(argc, argv, "--verify-tau", "0"));
  e.conf_mode = std::stoi(arg(argc, argv, "--conf-mode", "0"));
  e.draft_log = !serving && !draft_dir.empty();
  const int new_tokens = std::stoi(arg(argc, argv, "--new", "32"));
  std::vector<int> seq;
  // --tokens-list FILE (batch): several teacher-forced sequences in one process, see the block after the media load
  std::vector<std::vector<int>> seqs;
  if (!serving && !arg(argc, argv, "--tokens-list", "").empty()) {
    const json doc = json::parse(std::ifstream(arg(argc, argv, "--tokens-list")));
    seqs = (doc.is_array() ? doc : doc.at("sequences")).get<std::vector<std::vector<int>>>();
    if (seqs.empty() || vrows || sampled_batch) throw std::runtime_error("--tokens-list: sequences, no --verify / sampling");
    for (const auto& q : seqs)
      if (q.size() < 2 || static_cast<int>(q.size()) + 2 * kRows >= e.max_tokens) throw std::runtime_error("bad length");
    seq = *std::max_element(seqs.begin(), seqs.end(), [](const auto& a, const auto& b) { return a.size() < b.size(); });
  } else if (!serving) {
    seq = json::parse(std::ifstream(arg(argc, argv, "--tokens"))).get<std::vector<int>>();
    if (seq.empty() || static_cast<int>(seq.size()) + new_tokens + 2 * kRows >= e.max_tokens)
      throw std::runtime_error("bad length");
  } else if (draft_dir.empty() || vrows < 2) {
    throw std::runtime_error("--serve-session needs --draft DIR and --verify K");
  }
  // coolidle (design 3.7): before any other thread exists, the main thread leaves the proxies' CPUs; CUDA's and NCCL's
  // threads (and the proxies until they pin themselves) inherit the narrowed mask
  if (e.idle_on) e.idle_cpus = e.idle.reserve_cpus ? reserve_proxy_cpus() : glm53_idle::unreserved_text("RESERVE_CPUS=0");
  CK(cudaSetDevice(0));
  e.load(arg(argc, argv, "--shard"));
  e.alloc();
  // M1's test-only switches each belong to one mode (glm-memory.md section 2.3): refused here, before any slot exists
  if (serving && e.idx_ring_nocarry) throw std::runtime_error("MIRAGE_GLM53_IDX_RING_FAULT is batch-only");
  if (!serving && e.idx_ring_trip.on()) throw std::runtime_error("MIRAGE_GLM53_IDX_RING_TRIP is serving-only");
  {  // the window's position-indexed buffers (ctx_limits.h context_bytes: roadmap #5's memory model; each slot holds
     // its own, alloc_slots; the indexer scores are shared). The memory readings: the "memory" / "slots" lines.
    int dsa = 0;
    for (const Layer& l : e.L) dsa += l.kda ? 0 : 1;
    const glm53_ctx::ContextBytes cb = glm53_ctx::context_bytes(e.max_tokens, dsa, e.c.kv_lora, 1,
                                                                e.idx_ring ? glm53_entry_ring::kEntryRingRows : 0);
    std::fprintf(stderr, "[r%d] context window %d tokens (%lld positions per slot): position-indexed buffers %.3f GB "
                 "per slot + %.3f GB shared (%d DSA layers)\n", e.rank, e.max_tokens,
                 glm53_ctx::max_positions(e.max_tokens), cb.per_slot() / 1e9, cb.shared() / 1e9, dsa);
  }
  if (pchunk > 0 && !serving) e.alloc_chunk(pchunk);
  if (!draft_dir.empty()) e.load_draft(draft_dir);
  // batch: slot 0 (--joint-test: slots 0 and 1); serving allocates its slots after the configuration check
  if (!serving) e.alloc_slots(joint_test ? 2 : 1);
  const ncclUniqueId id = exchange_id(e.rank, e.world, arg(argc, argv, "--master"));
  NK(ncclCommInitRank(&e.comm, e.world, id, e.rank));
#ifdef MIRAGE_HAVE_RDMA_GATHER
  {
    const char* v = std::getenv("MIRAGE_GLM53_RDMA");
    if (!(v && v[0] == '0')) e.start_rdma(arg(argc, argv, "--master"));
  }
#endif
  CK(cudaStreamCreateWithFlags(&e.s, cudaStreamNonBlocking));
  if (const std::string gp = arg(argc, argv, "--gather-probe", ""); !gp.empty()) {  // prefill phase 0, batch only
    if (serving) throw std::runtime_error("--gather-probe is a batch mode");
#ifdef MIRAGE_HAVE_RDMA_GATHER
    e.start_bulk(arg(argc, argv, "--master"));
#endif
    e.gather_probe(int_list("--gather-probe", gp));
    std::fprintf(stderr, "[r%d] gather-probe done\n", e.rank);
    std::fflush(nullptr);
    std::_Exit(0);
  }
#ifdef MIRAGE_HAVE_RDMA_GATHER
  if (const char* v = std::getenv("MIRAGE_GLM53_GATHER_BULK"); v && v[0] == '1') {  // fast prefill phase 2c
    if (!e.has_rg()) throw std::runtime_error("MIRAGE_GLM53_GATHER_BULK=1 needs the RDMA ring (MIRAGE_GLM53_RDMA unset or 1)");
    e.start_bulk(arg(argc, argv, "--master"), true);  // every rank, the same point of the start-up
    if (!e.has_brg()) throw std::runtime_error("MIRAGE_GLM53_GATHER_BULK=1: the bulk ring did not start");
  }
#endif
  if (!serving) {  // fast prefill phase 3 (B1; the design's section 13, step 6): every rank runs the same batch
    // configuration, or none starts. Every switch is set by now (alloc_chunk ran before the rings started); one
    // all-gather of the words, as serving's check does; every rank compares every rank's words with rank 0's and
    // refuses alike, naming the words that differ.
    static const char* const kNames[] = {"magic", "experts", "max tokens", "prefill chunk", "exact indexer (prefill)",
                                         "exact indexer (verify)", "chunk-wide mHC pre-blocks", "chunk-wide projections",
                                         "bulk-ring gathers", "MoE quantization sharing", "chunk MLA",
                                         "indexer entries ring", "row-owner indexer", "row-owner minimum rows",
                                         "mHC tree schedule", "prefill overlap", "mHC sequence parallelism",
                                         "chunk KDA", "chunk dense FFN", "chunk DSA", "MoE prequant",
                                         "MoE atomic combine", "decode draft overlap", "cuBLAS prefill",
                                         "chunk-32 WY KDA"};
    const std::int32_t mine[] = {0x474c4d42, e.nvfp4 ? 1 : 0, e.max_tokens, pchunk, e.idx_exact_prefill ? 1 : 0,
                                 e.idx_exact_decode ? 1 : 0, e.mhc_chunk ? 1 : 0, e.gemm_chunk ? 1 : 0,
                                 e.gather_bulk ? 1 : 0, mirage_glm53_moe_qshare(), e.mla_chunk ? 1 : 0,
                                 e.idx_ring ? 1 : 0, e.idx_owner ? 1 : 0, e.idx_min_rows, mirage_glm53_mhc_tree(),
                                 e.pf_overlap ? 1 : 0, e.mhc_sp ? 1 : 0,
                                 e.kda_chunk ? 1 : 0, e.dense_chunk ? 1 : 0, e.dsa_chunk ? 1 : 0,
                                 mirage_glm53_moe_prequant(), mirage_glm53_moe_atomic_combine(),
                                 e.draft_overlap ? 1 : 0, e.cublas_prefill ? 1 : 0, e.kda_wy ? 1 : 0};
    constexpr int kW = static_cast<int>(sizeof mine / sizeof mine[0]);
    static_assert(sizeof kNames / sizeof kNames[0] == sizeof mine / sizeof mine[0], "one name per word");
    std::int32_t *dm = nullptr, *da = nullptr;
    CK(cudaMalloc(&dm, sizeof mine));
    CK(cudaMalloc(&da, sizeof mine * e.world));
    CK(cudaMemcpyAsync(dm, mine, sizeof mine, cudaMemcpyHostToDevice, e.s));
    e.allgather_f32(reinterpret_cast<const float*>(dm), reinterpret_cast<float*>(da), kW);
    std::vector<std::int32_t> all(static_cast<size_t>(kW) * e.world);
    CK(cudaMemcpyAsync(all.data(), da, all.size() * 4, cudaMemcpyDeviceToHost, e.s));
    CK(cudaStreamSynchronize(e.s));
    CK(cudaFree(dm));
    CK(cudaFree(da));
    for (int r = 0; r < e.world; ++r) {
      std::string diff;
      for (int w = 0; w < kW; ++w)
        if (all[static_cast<size_t>(kW) * r + w] != all[static_cast<size_t>(w)])
          diff += (diff.empty() ? "" : " / ") + std::string(kNames[w]);
      if (!diff.empty())
        throw std::runtime_error("batch: rank " + std::to_string(r) + " runs another configuration (" + diff +
                                 " differ from rank 0's)");
    }
    std::fprintf(stderr, "[r%d] batch configuration: %d words agree on every rank\n", e.rank, kW);
  }
  // L2 prefetch is a second captured stream per step; it gives ~0 under serving and its multi-stream graph capture is
  // not worth the risk to a persistent service, so it is batch-only. (It was first blamed for the follower "bad
  // command" crash minutes into a deploy, but that was the RDMA ring's idle progress_timeout, not prefetch -- see the
  // idle heartbeat below; the crash recurred with prefetch disabled.)
  if (const char* v = std::getenv("MIRAGE_GLM53_PREFETCH"); v && v[0] == '1' && !serving) {
    CK(cudaStreamCreateWithFlags(&e.s2, cudaStreamNonBlocking));
    CK(cudaEventCreateWithFlags(&e.pf_fork, cudaEventDisableTiming));
    CK(cudaEventCreateWithFlags(&e.pf_join, cudaEventDisableTiming));
  }
  if (serving) {
    e.teacher_len = -1;  // positions and prompt lengths come from the commands (state[1], state[3])
    // Memory per stage (roadmap #3 phase 0): the weights, shared buffers and transport; the snapshot pool and scratch;
    // the slots; the sampling buffers; each slot's graph set; ready. The slot count is sized from these readings.
    mem_log(e.rank, "weights + shared buffers + transport", mem_now());
    Serving sv(e, nslots);
    if (e.idle_on) sv.idle_setup();  // coolidle: the gate, and a follower's blocking-sync event
    sv.span = kRows;
    sv.B = vrows;
    sv.joint = joint == 2;
    sv.tau_e6 = glm53_joint::tau_word(e.vtau);
    // MIRAGE_GLM53_PREFILL_CHUNK=1: either expert format (FP8: moe_gemm.cu; NVFP4: moe_gemm.cu's layout + fp4moe.cu's
    // grouped kernels, roadmap 2b), bitwise equal to the span path; every rank must set it alike (checked below)
    if (const char* v = std::getenv("MIRAGE_GLM53_PREFILL_CHUNK"); v && v[0] == '1') {
      e.alloc_chunk(sv.cmd_tok);  // after load_draft above, so the drafter aux buffer c_dX is sized (d.on)
      sv.prefill_grouped = true;
      std::fprintf(stderr, "[r%d] serving: grouped-MoE prefill ON (%s experts; kOpPrefill via %s; "
                           "< 16 remainder %s; pending-row prefills %s; logits %s; commands of "
                           "up to %d tokens)\n", e.rank, e.nvfp4 ? "NVFP4" : "FP8", e.nvfp4 ? "moe_gemm_fp4" : "moe_gemm",
                   sv.prefill_rem_chunk ? "as the chunk's last sub-span" : "on the span graph",
                   sv.prefill_npend ? "natively flushed in chunk" : "on the span graph",
                   sv.prefill_tail_last ? "for the last sub-span only" : "for every sub-span", sv.cmd_tok);
    }
    // Media: the per-command staging rows exist on every rank before the graphs capture their address; rank 0's tower
    // loads before the configuration check (the followers wait in it).
    if (media_serving) e.alloc_media(sv.cmd_tok);
    if (media_tower && e.rank == 0) make_tower();
    // Sampling (on unless MIRAGE_GLM53_SAMPLING=0, the kill switch: then GlmSlot reports no sampling support, the
    // cursor protocol advertises capabilities.sampling = false and the front sends greedy requests).
    sv.sampling = sampling_env;
    e.smp_check = sv.sampling && [] { const char* v = std::getenv("MIRAGE_GLM53_SAMPLE_CHECK"); return v && v[0] == '1'; }();
    const MemReading m_pool = mem_now();
    mem_log(e.rank, "+ snapshot pool (" + std::to_string(sv.snaps) + " entries) + prefill / media scratch", m_pool);
    // Slots: what they will take, and whether more than one fits this rank's free memory with MIRAGE_GLM53_SLOT_FLOOR_GB
    // (default 8, the design's headroom) to spare. One slot is never refused (the single-slot engine's footprint).
    const glm53_slots::Layout lay = glm53_slots::layout(e.slot_dims());
    const double floor_gb = [] { const char* v = std::getenv("MIRAGE_GLM53_SLOT_FLOOR_GB"); return v && *v ? std::stod(v) : 8.0; }();
    const double need = nslots * (static_cast<double>(lay.total()) + 64e6) + 0.25e9;  // + graphs (est.), sampling
    const bool fits = nslots == 1 || m_pool.best() - need >= floor_gb * 1e9;
    std::fprintf(stderr, "[r%d] slots: %d x %.3f GB at %d positions (DSA %.3f GB, KDA %.1f MB live + %.1f MB rows, "
                 "rings %.1f MB, outputs %.1f MB); snapshot pool %d x %.1f MB; need ~%.2f GB of %.2f GB available, "
                 "floor %.1f GB: %s\n", e.rank, nslots, lay.total() / 1e9, e.max_tokens, lay.dsa() / 1e9,
                 lay.kda_live() / 1e6, lay.rows() / 1e6, 2 * lay.ring / 1e6, 4 * lay.outs / 1e6, sv.snaps,
                 sv.snap_bytes / 1e6, need / 1e9, m_pool.best() / 1e9, floor_gb, fits ? "fits" : "DOES NOT FIT");
    {  // Every rank must serve the same configuration: the command stream and the captured graphs' gathers depend on it
       // (a rank with another setting would desync the TP ring at the first command that differs). One all-gather.
      // + slots, positions, pool entries, snapshot policy/stride, the joint mode, Apex switches; then memory verdict
      const int m7b_env = (sv.sampling && e.world >= 2 && [] {
        const char* v = std::getenv("MIRAGE_GLM53_M7B_SAMPLE");
        return !(v && v[0] == '0');
      }()) ? 1 : 0;
      constexpr int kSame = 43, kCfg = kSame + 1;
      const std::int32_t mine[kCfg] = {0x474c4d32, sv.sampling ? 1 : 0, e.smp_check ? 1 : 0, sv.prefill_grouped ? 1 : 0,
                                       vrows, e.nvfp4 ? 1 : 0, static_cast<std::int32_t>(std::lround(e.vtau * 1e6f)),
                                       e.conf_mode, static_cast<std::int32_t>(e.media_rows), e.media_bcast, nslots,
                                       e.max_tokens, sv.snaps, joint, sv.cmd_tok, sv.prefill_rem_chunk ? 1 : 0,
                                       sv.prefill_tail_last ? 1 : 0, e.idx_exact_prefill ? 1 : 0,
                                       e.idx_exact_decode ? 1 : 0, e.mhc_chunk ? 1 : 0, e.gemm_chunk ? 1 : 0,
                                       e.gather_bulk ? 1 : 0, mirage_glm53_moe_qshare(), e.mla_chunk ? 1 : 0,
                                       e.idx_ring ? 1 : 0, e.idx_owner ? 1 : 0, e.idx_min_rows, mirage_glm53_mhc_tree(),
                                       static_cast<std::int32_t>(sv.snap_cfg.policy),
                                       static_cast<std::int32_t>(sv.snap_cfg.mark_stride),
                                       e.pf_overlap ? 1 : 0, e.mhc_sp ? 1 : 0,
                                       e.kda_chunk ? 1 : 0, e.dense_chunk ? 1 : 0, e.dsa_chunk ? 1 : 0,
                                       mirage_glm53_moe_prequant(), mirage_glm53_moe_atomic_combine(),
                                       e.draft_overlap ? 1 : 0, sv.prefill_npend ? 1 : 0, m7b_env,
                                       sv.suffix_lookup ? 1 : 0, e.cublas_prefill ? 1 : 0, e.kda_wy ? 1 : 0,
                                       fits ? 1 : 0};
      std::int32_t *dm = nullptr, *da = nullptr;
      CK(cudaMalloc(&dm, sizeof mine));
      CK(cudaMalloc(&da, sizeof mine * e.world));
      CK(cudaMemcpyAsync(dm, mine, sizeof mine, cudaMemcpyHostToDevice, e.s));
      e.allgather_f32(reinterpret_cast<const float*>(dm), reinterpret_cast<float*>(da), kCfg);
      std::vector<std::int32_t> all(static_cast<size_t>(kCfg) * e.world);
      CK(cudaMemcpyAsync(all.data(), da, all.size() * 4, cudaMemcpyDeviceToHost, e.s));
      CK(cudaStreamSynchronize(e.s));
      CK(cudaFree(dm));
      CK(cudaFree(da));
      for (int r = 0; r < e.world; ++r)
        if (std::memcmp(all.data(), all.data() + kCfg * r, kSame * sizeof(std::int32_t)) != 0)
          throw std::runtime_error("serving: rank " + std::to_string(r) + " runs another configuration (sampling / "
                                   "sample check / grouped prefill / verify / experts / tau / confidence / media / "
                                   "slots / positions / snapshot pool / joint / command size / prefill remainder / "
                                   "prefill tail / exact indexer / chunk-wide mHC pre-blocks / chunk-wide projections / "
                                   "bulk-ring gathers / MoE quantization sharing / chunk MLA / indexer entries ring / "
                                   "row-owner indexer / its minimum rows / mHC tree schedule / snapshot policy / "
                                   "snapshot stride / prefill overlap / mHC sequence parallelism differ)");
      for (int r = 0; r < e.world; ++r)  // every rank refuses alike: never a partial start
        if (all[static_cast<size_t>(kCfg * r + kSame)] != 1)
          throw std::runtime_error("serving: --slots " + std::to_string(nslots) + " does not fit rank " +
                                   std::to_string(r) + "'s free memory (its log has the numbers)");
    }
    e.alloc_slots(nslots);
    const MemReading m_slots = mem_now();
    mem_log(e.rank, "+ " + std::to_string(nslots) + " slot(s)", m_slots);
    if (sv.sampling) e.alloc_sampling(vrows);  // the shared sampled-verify buffers, before any slot's sampled graphs
    // One graph set per slot, captured after binding it (its buffers are baked into the graphs). Every slot's set is
    // slot 0's node for node; slot 0's is the single-slot engine's.
    auto cap = [&](auto&& body, size_t& nodes) {
      cudaGraph_t g;
      cudaGraphExec_t x;
      CK(cudaStreamBeginCapture(e.s, cudaStreamCaptureModeThreadLocal));
      body();
      CK(cudaStreamEndCapture(e.s, &g));
      CK(cudaGraphGetNodes(g, nullptr, &nodes));
      CK(cudaGraphInstantiate(&x, g, 0));
      return x;
    };
    std::vector<std::array<size_t, 11>> nodes(static_cast<size_t>(nslots), std::array<size_t, 11>{});
    double graph_bytes = 0, graph_s = 0;
    MemReading m_prev = mem_now();
    mem_log(e.rank, "+ sampling buffers", m_prev);
    for (int k = 0; k < nslots; ++k) {
      const auto t0 = std::chrono::steady_clock::now();
      sv.bind(k);
      Serving::Graphs& g = sv.sets[static_cast<size_t>(k)];
      std::array<size_t, 11>& nk = nodes[static_cast<size_t>(k)];
      g.exec1 = cap([&] { e.step(1, false); }, nk[0]);
      g.execR = cap([&] { e.step(kRows, false); }, nk[1]);
      g.execV = cap([&] { e.step(vrows, true); }, nk[2]);
      g.execD = cap([&] { e.draft_forward(vrows, e.state + 8); }, nk[3]);
      if (sv.suffix_lookup)
        g.execV_nodraft = cap([&] { e.step(vrows, true, Engine::Sampled::none, /*run_draft=*/false); }, nk[6]);
      if (sv.sampling) {  // the sampled graphs, captured separately from the greedy ones
        g.execVf = cap([&] { e.step(vrows, true, Engine::Sampled::full); }, nk[4]);
        g.execS0 = cap([&] { e.sample_tail(e.smp_srow, false); }, nk[5]);
        if (sv.suffix_lookup)
          g.execVf_nodraft = cap([&] { e.step(vrows, true, Engine::Sampled::full, /*run_draft=*/false); }, nk[7]);
        if (e.m7b_sample) {
          g.execVs_fwd = cap([&] { e.step_m7b_fwd(vrows); }, nk[8]);
          g.execVs_tail = cap([&] { e.step_m7b_tail(vrows, /*run_draft=*/true); }, nk[9]);
          if (sv.suffix_lookup)
            g.execVs_tail_nodraft = cap([&] { e.step_m7b_tail(vrows, /*run_draft=*/false); }, nk[10]);
        }
      }
      CK(cudaStreamSynchronize(e.s));
      const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      const MemReading m = mem_now();
      std::fprintf(stderr, "[r%d] serving graphs slot %d: exec1 %zu, execR %zu, execV %zu, execD %zu, execVf %zu, "
                   "execS0 %zu, nodraft %zu/%zu, m7b %zu+%zu/%zu nodes; captured in %.2f s; %.1f MB (MemAvailable), "
                   "%.1f MB (cuda)\n", e.rank, k, nk[0], nk[1], nk[2], nk[3], nk[4], nk[5], nk[6], nk[7], nk[8], nk[9],
                   nk[10], sec, (m_prev.best() - m.best()) / 1e6, (m_prev.cuda_free - m.cuda_free) / 1e6);
      if (nk != nodes[0]) throw std::runtime_error("serving: slot " + std::to_string(k) + "'s graphs differ from slot 0's");
      graph_bytes += m_prev.best() - m.best();
      graph_s += sec;
      m_prev = m;
    }
    sv.bind(0);
    CK(cudaStreamSynchronize(e.s));
    if (sv.joint) {  // the pair graphs of the joint verify (roadmap #3 phase 1); the sampled pairs only with sampling
      e.alloc_joint();
      const auto t0 = std::chrono::steady_clock::now();
      const MemReading m0 = mem_now();
      size_t nj[4] = {0, 0, 0, 0};
      for (int p = 0; p < 4; ++p) {
        const bool s0 = (p & 1) != 0, s1 = (p & 2) != 0;
        if ((s0 || s1) && !sv.sampling) continue;
        sv.execJ[p] = cap([&] { e.step_joint(s0, s1); }, nj[p]);
      }
      CK(cudaStreamSynchronize(e.s));
      const MemReading m1 = mem_now();
      std::fprintf(stderr, "[r%d] joint graphs (slots 0 + 1, 2 banks x %d rows): greedy/greedy %zu, sampled/greedy %zu, "
                   "greedy/sampled %zu, sampled/sampled %zu nodes; captured in %.2f s; %.1f MB (MemAvailable)\n",
                   e.rank, glm53_joint::kBankRows, nj[0], nj[1], nj[2], nj[3],
                   std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(),
                   (m0.best() - m1.best()) / 1e6);
    }
    {  // the sizing line: what one more slot costs here (measured), and how many more fit
      const MemReading m = mem_now();
      mem_log(e.rank, "ready", m);
      const double per_buf = (m_pool.best() - m_slots.best()) / nslots, per_graph = graph_bytes / nslots;
      const int per_slot_snaps = sv.snap_cfg.policy == glm53_slots::SnapPolicy::tiered ? sv.snap_cfg.entries_per_slot() : 4;
      const double per_extra = std::max(per_buf, static_cast<double>(lay.total())) + per_graph +
                               static_cast<double>(per_slot_snaps) * sv.snap_bytes;
      const double reserve = e.rank == 0 ? 1.9e9 : 0.0;  // rank 0: the vision tower later (design §3.2)
      std::fprintf(stderr, "[r%d] slot sizing: %d slot(s) at %d positions; per slot %.3f GB buffers measured (layout "
                   "%.3f GB), graphs %.1f MB (capture %.2f s); one more slot %.3f GB with %d pool entries (%s); available "
                   "%.3f GB -> %d more fit with 8 GB headroom%s\n", e.rank, nslots, e.max_tokens, per_buf / 1e9,
                   lay.total() / 1e9, per_graph / 1e6, graph_s / nslots, per_extra / 1e9, per_slot_snaps,
                   sv.snap_cfg.policy == glm53_slots::SnapPolicy::tiered ? "tiered" : "legacy", m.best() / 1e9,
                   glm53_slots::extra_slots_fit(m.best(), 8e9, reserve, per_extra),
                   e.rank == 0 ? " and 1.9 GB for the vision tower (the front not counted)" : "");
    }
    std::fprintf(stderr, "[r%d] serving: %d-row prefill spans, verify %d rows (tau %.3f, confidence %d), %s experts, "
                 "sampling %s, suffix_lookup %s\n", e.rank, kRows, vrows, e.vtau, e.conf_mode, experts_fmt.c_str(),
                 sv.sampling ? (e.m7b_sample ? "on (M7b + variant A)" : "on (variant A)") : "OFF (MIRAGE_GLM53_SAMPLING=0)",
                 sv.suffix_lookup ? "ON" : "OFF");
    if (e.rank != 0) {
      if (sv.gate != nullptr) sv.idle_startup(0);  // coolidle: the start-up line (and the nap's timer slack)
      sv.follow();
    } else {
#ifdef MIRAGE_HAVE_SERVING
      for (int k = 0; k < nslots; ++k) sv.issue(k, kOpReset);  // every slot at position 0 (one slot: as before)
      glm53_slots::SnapPool pool(sv.snaps, nslots, sv.snap_cfg);
      std::fprintf(stderr, "[r0] snapshot pool: %d entries (%s, %s, stride %lld)\n", sv.snaps,
                   sv.snap_cfg.policy == glm53_slots::SnapPolicy::tiered ? "tiered 2R+6M+2T/slot" : "legacy shared",
                   sv.snap_cfg.policy == glm53_slots::SnapPolicy::tiered ? "per-slot isolated" : "shared LRU",
                   static_cast<long long>(sv.snap_cfg.mark_stride));
      std::vector<std::unique_ptr<GlmSlot>> gslots;
      std::vector<ms::SlotModel*> models;
      for (int k = 0; k < nslots; ++k) {
        gslots.push_back(std::make_unique<GlmSlot>(sv, k, pool));
        models.push_back(gslots.back().get());
      }
      if (sv.joint) {  // slots 0 and 1 ride in each other's decode steps (roadmap #3 phase 1)
        gslots[0]->partner = gslots[1].get();
        gslots[1]->partner = gslots[0].get();
      }
      if (e.idx_ring) {  // M1: every slot's ring error record once per idle period (Serving::idle_hooks)
        sv.idle_check = &GlmSlot::ring_idle_check;
        sv.idle_check_ctx = &gslots;
      }
      ms::SessionEngine engine(models, static_cast<std::uint64_t>(e.c.vocab));
      ms::SessionBackendInfo info;
      info.model_id = arg(argc, argv, "--model-id", "red-snow-5.3-flash");
      info.vocab_size = static_cast<std::uint64_t>(e.c.vocab);
      info.slot_positions.assign(static_cast<size_t>(nslots), gslots[0]->max_positions());
      info.exact_rollback = false;
      info.prefill_chunk = static_cast<std::uint64_t>(sv.cmd_tok);
      info.max_output_tokens = 16;
      // Media input (MIRAGE_GLM53_MEDIA=1: rgb8 through the native tower; MIRAGE_GLM53_MEDIA_EMBED_INPUT=1: embed_bf16,
      // test-only): the registry of identity tokens, payloads read from MIRAGE_GLM53_MEDIA_DIR/<sha256> (the engine
      // derives the name; it never opens a path it is given) and verified against the key; an rgb8 canvas goes through
      // the tower at once and the registry keeps its rows; LRU bound MIRAGE_GLM53_MEDIA_CACHE_MB on the held rows
      // (unpinned items; default 1024).
      std::unique_ptr<glm53_media::Registry> registry;
      if (media_serving) {
        std::random_device rd;
        const std::uint64_t epoch = (static_cast<std::uint64_t>(rd()) << 32) ^ rd() ^
            static_cast<std::uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());
        const char* cm = std::getenv("MIRAGE_GLM53_MEDIA_CACHE_MB");
        const long long cache_mb = cm && *cm ? std::stoll(cm) : 1024;
        const char* md = std::getenv("MIRAGE_GLM53_MEDIA_DIR");
        const std::string dir = md && *md ? md : "/dev/shm/mirage-glm-media";
        if (mkdir(dir.c_str(), 0700) != 0 && errno != EEXIST) throw std::runtime_error("media: cannot create " + dir);
        const std::uint32_t kMaxItemTokens = media_tower ? static_cast<std::uint32_t>(tower->max_tokens()) : 16384;
        std::vector<std::string> formats;
        if (media_tower) formats.push_back("rgb8");
        if (media_embed) formats.push_back("embed_bf16");
        registry = std::make_unique<glm53_media::Registry>(epoch, static_cast<std::uint64_t>(std::max(0LL, cache_mb)) << 20,
                                                           formats, kMaxItemTokens, e.c.H);
        for (auto& g : gslots) g->media = std::make_unique<glm53_media::SlotMedia>(*registry);  // pins: the union
        ms::MediaCapability cap;
        cap.formats = registry->formats();
        cap.max_tokens_per_item = kMaxItemTokens;
        cap.identity_base = glm53_media::kIdentityBase;
        cap.epoch = epoch;
        cap.dir = dir;
        glm53_media::Registry* reg = registry.get();
        glm53_vision::GpuTower* tw = tower.get();
        const int hidden = e.c.H;
        cudaStream_t ts = e.s;  // between commands: the protocol thread is the only user of the stream
        cap.put = [reg, dir, tw, rows_dev = tower_rows, hidden, ts](const ms::MediaPut& p) -> ms::MediaAck {
          const auto t0 = std::chrono::steady_clock::now();
          glm53_media::Desc d;
          d.format = p.format;
          d.tokens = p.tokens;
          d.height = p.height;
          d.width = p.width;
          d.grid = p.grid_thw;
          d.bytes = p.bytes;
          try {
            if (!glm53_media::is_sha256_hex(p.sha256)) throw glm53_media::Rejected("media sha256 differs");
            if (const std::string why = glm53_media::validate(d, reg->formats(), reg->max_tokens(), reg->hidden());
                !why.empty())
              throw glm53_media::Rejected(why);
            if (const auto hit = reg->cached(p.sha256, d)) return ms::MediaAck{hit->base, hit->tokens, true};
            auto payload = read_media_file(dir, p.sha256, p.bytes);
            if (glm53_media::media_key(d, payload->data(), payload->size()) != p.sha256)
              throw glm53_media::Rejected("media sha256 differs from the payload");
            std::shared_ptr<std::vector<std::uint8_t>> rows;
            double tower_ms = 0;
            if (d.format == "rgb8") {  // the native tower, now: the registry keeps the rows (a CUDA error is fatal)
              if (!tw) throw glm53_media::Rejected("media format is not accepted");
              const auto t1 = std::chrono::steady_clock::now();
              const cudaError_t err = tw->encode(payload->data(), static_cast<int>(d.height), static_cast<int>(d.width),
                                                 rows_dev, ts);
              if (err == cudaErrorInvalidValue) throw glm53_media::Rejected("media canvas does not fit the tower");
              CK(err);
              rows = std::make_shared<std::vector<std::uint8_t>>(static_cast<size_t>(d.tokens) * hidden * 2);
              CK(cudaMemcpyAsync(rows->data(), rows_dev, rows->size(), cudaMemcpyDeviceToHost, ts));
              CK(cudaStreamSynchronize(ts));
              tower_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();
            }
            const auto ack = reg->store(p.sha256, d, std::move(payload), std::move(rows));
            std::fprintf(stderr, "[r0] media_put %.16s %s %ux%u T=%u base=%llu (%.1f ms%s, %.1f MB held)\n",
                         p.sha256.c_str(), p.format.c_str(), p.height, p.width, p.tokens,
                         static_cast<unsigned long long>(ack.base),
                         std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(),
                         tower_ms > 0 ? (", tower " + std::to_string(static_cast<int>(tower_ms + 0.5)) + " ms").c_str() : "",
                         reg->payload_bytes() / 1e6);
            return ms::MediaAck{ack.base, ack.tokens, false};
          } catch (const glm53_media::Rejected& r) {
            std::fprintf(stderr, "[r0] media_put %.16s rejected: %s\n", p.sha256.c_str(), r.what());
            throw ms::RequestRejected(r.what());
          }
        };
        info.media = cap;
        std::string fl;
        for (const auto& f : formats) fl += (fl.empty() ? "" : ", ") + f + (f == "embed_bf16" ? " (test-only)" : " (native tower)");
        std::fprintf(stderr, "[r0] serving: media input ON (%s), max %u tokens per image, epoch %016llx, dir %s, cache %lld MB\n",
                     fl.c_str(), kMaxItemTokens, static_cast<unsigned long long>(epoch), dir.c_str(), cache_mb);
      }
      // Idle heartbeat: rank 0 issues a kOpNop whenever its protocol input (the serve socket, or stdin without
      // --serve-socket) is idle for hb_ms, so an idle follower's command gather never reaches the RDMA ring's
      // progress_timeout (the "bad command" crash). On by default in serving; MIRAGE_GLM53_SERVE_HEARTBEAT=0 disables
      // it (used only to reproduce the fault).
      int hb_ms = 0;
      {
        const char* hv = std::getenv("MIRAGE_GLM53_SERVE_HEARTBEAT");
        if (!(hv && hv[0] == '0')) {
          long t_s = e.rg_timeout_s();  // the ring's progress_timeout; the heartbeat must beat well inside it
          hb_ms = static_cast<int>(std::min<long>(30000, std::max<long>(1000, std::max<long>(1, t_s) * 1000 / 4)));
          std::fprintf(stderr, "[r0] serving: idle heartbeat every %d ms (ring progress_timeout %ld s)\n", hb_ms, t_s);
        }
      }
      Serving* const hb = hb_ms > 0 ? &sv : nullptr;
      if (sv.gate != nullptr) sv.idle_startup(hb_ms);  // coolidle: the start-up line
      const int port = std::stoi(arg(argc, argv, "--serve-socket", "0"));
      if (port == 0) {
        // stdin through FdBuf too (input only), so stdio serving gets the socket path's idle heartbeat; nothing reads
        // std::cin before this point
        FdBuf ibuf(0, hb, hb_ms, sv.gate, e.idle.grace_ms);
        std::istream pin(&ibuf);
        FdBuf pbuf(proto_fd);
        std::ostream pout(&pbuf);
        ms::serve_cursor_stdio(engine, info, pin, pout);
      } else {  // one client at a time; the session (resident state) outlives a connection
        const int srv = socket(AF_INET, SOCK_STREAM, 0);
        const int one = 1;
        setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
        sockaddr_in a{};
        a.sin_family = AF_INET;
        a.sin_port = htons(static_cast<uint16_t>(port));
        a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        if (bind(srv, reinterpret_cast<sockaddr*>(&a), sizeof a) != 0 || listen(srv, 1) != 0)
          throw std::runtime_error("serve socket: listen on port " + std::to_string(port));
        std::fprintf(stderr, "[r0] cursor protocol on 127.0.0.1:%d\n", port);
        for (;;) {
          if (hb_ms > 0) {  // keep the ring ticking while no client is connected
            pollfd pfd{srv, POLLIN, 0};
            const int pr = poll(&pfd, 1, hb_ms);
            if (pr == 0) { sv.idle_heartbeat(); continue; }
            if (pr < 0) { if (errno == EINTR) continue; }
          }
          const int c = accept(srv, nullptr, nullptr);
          if (c < 0) continue;
          setsockopt(c, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
          {
            FdBuf buf(c, hb, hb_ms, sv.gate, e.idle.grace_ms);
            std::istream in(&buf);
            std::ostream out(&buf);
            try {
              ms::serve_cursor_stdio(engine, info, in, out);
            } catch (const std::exception& ex) {
              std::fprintf(stderr, "[r0] cursor connection ended: %s\n", ex.what());
            }
          }
          close(c);
          // MIRAGE_GLM53_SAMPLE_CHECK=1: the lockstep digest counters at every connection's end (socket serving never
          // reaches the exit report: the serving gate G4 reads this line after closing the front's connection)
          sv.report_check("connection end");
        }
      }
#endif
      sv.report_check("exit");
      std::vector<int32_t> q(static_cast<size_t>(sv.cmd_ints()), 0);
      q[0] = kOpQuit;
      sv.exchange(q.data());
      CK(cudaStreamSynchronize(e.s));
    }
    cudaProfilerStop();
    std::fflush(nullptr);
    std::_Exit(0);
  }
  // Batch media (--media FILE): {"items": [{"rows": FILE, "tokens": T, "sha256": SHA-256 of the file}, ...]} (or the
  // list alone), rows FILE = T x hidden BF16 relative to FILE's directory; or (phase 2) {"canvas": FILE, "height": H,
  // "width": W, "tokens": T, "sha256": ...}: the uint8 canvas, through rank 0's native tower (MIRAGE_GLM53_VISION_*
  // as in serving). Item k's rows follow item k - 1's in the media rows; --tokens references row s as -(1 + s). Every
  // rank reads the JSON, rank 0 the files (checked against their SHA-256), then one broadcast gives every rank the
  // same bytes.
  long long media_total = 0;
  if (!media_file.empty()) {
    std::ifstream mf(media_file);
    if (!mf) throw std::runtime_error("cannot open --media " + media_file);
    const json doc = json::parse(mf);
    const json& items = doc.is_array() ? doc : doc.at("items");
    std::vector<long long> first;
    for (const json& it : items) {
      const long long t = it.at("tokens").get<long long>();
      if (t <= 0 || t > 65536) throw std::runtime_error("--media: an item's tokens out of range");
      first.push_back(media_total);
      media_total += t;
    }
    if (media_total == 0) throw std::runtime_error("--media lists no rows");
    e.alloc_media(media_total);
    const size_t rb = static_cast<size_t>(e.c.H) * 2;
    if (e.rank == 0) {
      const auto slash = media_file.rfind('/');
      const std::string dir = slash == std::string::npos ? "." : media_file.substr(0, slash);
      double tower_ms = 0;
      int towered = 0;
      for (size_t k = 0; k < items.size(); ++k) {
        if (items[k].contains("canvas")) {  // the native tower straight into the media rows
          std::string path = items[k].at("canvas").get<std::string>();
          if (path.empty() || path[0] != '/') path = dir + "/" + path;
          const int H = items[k].at("height").get<int>(), W = items[k].at("width").get<int>();
          const long long T = items[k].at("tokens").get<long long>();
          if (H <= 0 || W <= 0 || H % 28 || W % 28 || static_cast<long long>(H / 28) * (W / 28) != T)
            throw std::runtime_error("--media: " + path + ": canvas dims and tokens disagree");
          const size_t bytes = static_cast<size_t>(H) * W * 3;
          std::ifstream cf(path, std::ios::binary);
          std::vector<std::uint8_t> buf(bytes);
          if (!cf.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(bytes)) ||
              cf.peek() != std::char_traits<char>::eof())
            throw std::runtime_error("--media: " + path + " is not " + std::to_string(bytes) + " bytes");
          if (glm53_media::sha256_hex(buf.data(), buf.size()) != items[k].at("sha256").get<std::string>())
            throw std::runtime_error("--media: " + path + " sha256 differs");
          if (!tower) make_tower();
          const auto t1 = std::chrono::steady_clock::now();
          CK(tower->encode(buf.data(), H, W, static_cast<char*>(e.media_slab) + static_cast<size_t>(first[k]) * rb, e.s));
          CK(cudaStreamSynchronize(e.s));
          tower_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();
          ++towered;
          continue;
        }
        std::string path = items[k].at("rows").get<std::string>();
        if (path.empty() || path[0] != '/') path = dir + "/" + path;
        const size_t bytes = static_cast<size_t>(items[k].at("tokens").get<long long>()) * rb;
        std::ifstream rf(path, std::ios::binary);
        std::vector<char> buf(bytes);
        if (!rf.read(buf.data(), static_cast<std::streamsize>(bytes)) || rf.peek() != std::char_traits<char>::eof())
          throw std::runtime_error("--media: " + path + " is not " + std::to_string(bytes) + " bytes");
        const std::string sha = glm53_media::sha256_hex(buf.data(), buf.size());
        if (sha != items[k].at("sha256").get<std::string>()) throw std::runtime_error("--media: " + path + " sha256 differs");
        CK(cudaMemcpy(static_cast<char*>(e.media_slab) + static_cast<size_t>(first[k]) * rb, buf.data(), bytes,
                      cudaMemcpyHostToDevice));
      }
      if (towered)
        std::fprintf(stderr, "[r0] media: %d canvases through the native tower in %.1f ms\n", towered, tower_ms);
    }
    const auto t0 = std::chrono::steady_clock::now();
    e.media_broadcast(0, media_total);
    CK(cudaStreamSynchronize(e.s));
    std::fprintf(stderr, "[r%d] media: %zu items, %lld rows, broadcast in %.1f ms\n", e.rank, items.size(), media_total,
                 std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
  }
  for (const auto& q : seqs.empty() ? std::vector<std::vector<int>>{seq} : seqs)
    for (const int t : q)
      if (t < 0 ? -1LL - t >= media_total : t >= e.c.vocab)
        throw std::runtime_error("--tokens: token " + std::to_string(t) + " is neither vocabulary nor a --media row");
  if (seqs.empty() && seq.back() < 0)
    throw std::runtime_error("--tokens: the last prompt token (the first decode input) is a media row");
  if (!seqs.empty()) {
    // --tokens-list: each sequence from position 0 after the serving reset (KDA conv / recurrent states, pending rows,
    // the header; the position-indexed caches are rewritten before they are read), its forced positions 0 .. n - 2 as
    // --rows R spans (or --prefill-chunk C chunks, the < 16 remainder one row at a time), no generation. The teacher
    // length is state[3] (teacher_len = -1 as in serving), so one captured graph pair serves every sequence; the
    // eager grouped chunk reads teacher_len, set per sequence. Output per sequence: argmax, its log-probability and
    // the forced token's log-probability per position (the gates score the continuation positions).
    auto capture1 = [&](int R) {
      cudaGraph_t g;
      cudaGraphExec_t x;
      CK(cudaStreamBeginCapture(e.s, cudaStreamCaptureModeThreadLocal));
      e.step(R, false);
      CK(cudaStreamEndCapture(e.s, &g));
      CK(cudaGraphInstantiate(&x, g, 0));
      return x;
    };
    // fast prefill phase 1 (gates E1-E3): --state-hash prints every rank's state digests after each sequence;
    // --prefill-cuts P,P,... adds chunk boundaries; MIRAGE_GLM53_PREFILL_REM=chunk prefills the remainder in the chunk
    const bool state_hash = flag(argc, argv, "--state-hash");
    const std::vector<long long> prefill_cuts = int_list("--prefill-cuts", arg(argc, argv, "--prefill-cuts", ""));
    const bool batch_rem_chunk = [] { const char* v = std::getenv("MIRAGE_GLM53_PREFILL_REM"); return v && std::strcmp(v, "chunk") == 0; }();
    if ((!prefill_cuts.empty() || batch_rem_chunk) && pchunk <= 0)
      throw std::runtime_error("--prefill-cuts / MIRAGE_GLM53_PREFILL_REM=chunk need --prefill-chunk");
    // prefill phase 0's chunk timing / profile ranges (the chunk loop below; env only, every rank the same)
    const bool chunk_times = [] { const char* v = std::getenv("MIRAGE_GLM53_CHUNK_TIMES"); return v && v[0] == '1'; }();
    const std::vector<long long> prof_chunks =
        std::getenv("MIRAGE_GLM53_PROFILE") ? env_list("MIRAGE_GLM53_PROFILE_CHUNKS") : std::vector<long long>{};
    const auto profiled_chunk = [&](int cs) {
      return std::find(prof_chunks.begin(), prof_chunks.end(), static_cast<long long>(cs)) != prof_chunks.end();
    };
    if (!prof_chunks.empty())
      std::fprintf(stderr, "[r%d] profile ranges: %zu chunk start(s) from MIRAGE_GLM53_PROFILE_CHUNKS\n", e.rank,
                   prof_chunks.size());
    e.teacher_len = -1;
    cudaGraphExec_t x1 = capture1(1), xr = span > 1 ? capture1(span) : nullptr;
    json outs = json::array();
    const auto t_all = std::chrono::steady_clock::now();
    for (size_t k = 0; k < seqs.size(); ++k) {
      const std::vector<int>& q = seqs[k];
      const int n = static_cast<int>(q.size()), forced = n - 1;
      for (const Layer& l : e.L)
        if (l.kda) {
          CK(cudaMemsetAsync(l.conv_state, 0, static_cast<size_t>(3 * e.c.kh * e.c.kd) * 4 * 2, e.s));
          CK(cudaMemsetAsync(l.rec_state, 0, static_cast<size_t>(e.c.kh) * e.c.kd * e.c.kd * 4, e.s));
        }
      CK(cudaMemsetAsync(e.n_pend, 0, 4, e.s));
      CK(cudaMemcpyAsync(e.teacher, q.data(), static_cast<size_t>(n) * 4, cudaMemcpyHostToDevice, e.s));
      const auto header = [&](int at) {  // the span path's header at position `at` (as Serving::prefill seeds it)
        int st[32] = {};
        st[0] = q[at];
        st[1] = at;
        st[3] = n;
        for (int t = 0; t < span && at + t < n; ++t) st[8 + t] = q[at + t];
        CK(cudaMemcpyAsync(e.state, st, sizeof st, cudaMemcpyHostToDevice, e.s));
        CK(cudaStreamSynchronize(e.s));  // st is a stack buffer
      };
      cudaEvent_t pa, pb;
      CK(cudaEventCreate(&pa));
      CK(cudaEventCreate(&pb));
      CK(cudaEventRecord(pa, e.s));
      int pos = 0;
      if (pchunk > 0 && forced >= (batch_rem_chunk ? 1 : 16)) {
        // the chunks: [0, full) cut at every multiple of --prefill-chunk and at every --prefill-cuts position (fast
        // prefill phase 1, gate E3: the boundaries a session's marks and command size give); with
        // MIRAGE_GLM53_PREFILL_REM=chunk the < 16 remainder (and any cut off a multiple of 16) is a chunk's shorter last
        // sub-span, else [full, forced) runs on the span / one-row graphs as before.
        const int full = batch_rem_chunk ? forced : (forced / 16) * 16;
        std::vector<int> cut;
        for (int b = pchunk; b < full; b += pchunk) cut.push_back(b);
        for (long long b : prefill_cuts)
          if (b > 0 && b < full) cut.push_back(static_cast<int>(b));
        std::sort(cut.begin(), cut.end());
        cut.erase(std::unique(cut.begin(), cut.end()), cut.end());
        cut.push_back(full);
        std::vector<std::pair<int, int>> chunks;  // (start, rows)
        for (int a = 0, i = 0; i < static_cast<int>(cut.size()); a = cut[static_cast<size_t>(i)], ++i)
          chunks.emplace_back(a, cut[static_cast<size_t>(i)] - a);
        for (const auto& ch : chunks)
          if (!batch_rem_chunk && ch.second % 16 != 0)
            throw std::runtime_error("--prefill-cuts off a multiple of 16 needs MIRAGE_GLM53_PREFILL_REM=chunk");
        e.teacher_len = n;  // the eager chunk kernels take the length by value
        // Prefill phase 0 (the measurement window): MIRAGE_GLM53_CHUNK_TIMES=1 times every chunk of every sequence with
        // one event pair (no synchronization inside the sequence; rank 0 prints them after it); with
        // MIRAGE_GLM53_PROFILE (run_tp4.sh NSYS_RANGE=1, NSYS_RANGE_END=repeat:N) MIRAGE_GLM53_PROFILE_CHUNKS=P,P,...
        // brackets the first sequence's chunks that start at those positions, each in its own capture range
        // (cudaProfilerStart / Stop after a stream synchronization, so a range holds exactly one chunk's work).
        // Neither changes what the chunks compute.
        std::vector<cudaEvent_t> cev;
        if (chunk_times) {
          cev.resize(chunks.size() + 1);
          for (cudaEvent_t& ev : cev) CK(cudaEventCreate(&ev));
          CK(cudaEventRecord(cev[0], e.s));
        }
        for (size_t ci = 0; ci < chunks.size(); ++ci) {
          const int cs = chunks[ci].first, cn = chunks[ci].second;
          const bool prof = k == 0 && profiled_chunk(cs);
          if (prof) {
            CK(cudaStreamSynchronize(e.s));
            CK(cudaProfilerStart());
          }
          e.prefill_chunk(cs, cn);
          if (prof) {
            CK(cudaStreamSynchronize(e.s));
            CK(cudaProfilerStop());
            std::fprintf(stderr, "[r%d] profiled chunk: sequence %zu, P=%d, n=%d\n", e.rank, k, cs, cn);
          }
          if (chunk_times) CK(cudaEventRecord(cev[ci + 1], e.s));
        }
        if (chunk_times) {
          CK(cudaEventSynchronize(cev.back()));
          for (size_t ci = 0; ci < chunks.size(); ++ci) {
            float cms = 0;
            CK(cudaEventElapsedTime(&cms, cev[ci], cev[ci + 1]));
            if (e.rank == 0)
              std::fprintf(stderr, "[r0] chunk-time sequence %zu P=%d n=%d ms=%.3f\n", k, chunks[ci].first,
                           chunks[ci].second, cms);
          }
          for (cudaEvent_t& ev : cev) CK(cudaEventDestroy(ev));
        }
        e.teacher_len = -1;
        pos = full;
      }
      if (pos < forced) header(pos);  // rows left for the graphs (the next sequence re-seeds the header anyway)
      for (; xr && forced - pos >= span; pos += span) CK(cudaGraphLaunch(xr, e.s));
      for (; pos < forced; ++pos) CK(cudaGraphLaunch(x1, e.s));
      CK(cudaEventRecord(pb, e.s));
      CK(cudaEventSynchronize(pb));
      float ms = 0;
      CK(cudaEventElapsedTime(&ms, pa, pb));
      CK(cudaEventDestroy(pa));
      CK(cudaEventDestroy(pb));
      if (e.rank == 0) {
        std::vector<int> am(forced);
        std::vector<float> lp(forced), fl(forced);
        CK(cudaMemcpy(am.data(), e.out_argmax, static_cast<size_t>(forced) * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(lp.data(), e.out_lp, static_cast<size_t>(forced) * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(fl.data(), e.out_forced, static_cast<size_t>(forced) * 4, cudaMemcpyDeviceToHost));
        std::vector<json> fj;
        for (float f : fl) fj.push_back(std::isfinite(f) ? json(f) : json(nullptr));
        outs.push_back({{"n", n}, {"argmax", am}, {"argmax_logprob", lp}, {"forced_logprob", fj}, {"prefill_ms", ms}});
      }
      std::fprintf(stderr, "[r%d] sequence %zu: %d tokens, %.1f ms (%.0f tok/s)\n", e.rank, k, n, ms,
                   ms > 0 ? forced / (ms / 1000.0) : 0.0);
      if (state_hash) {  // M1 (glm-memory.md section 2.5): the legacy line as before (n/a with the ring), the live line
        std::fprintf(stderr, "[r%d] state-hash sequence %zu positions %d: %s\n", e.rank, k, forced,
                     e.idx_ring ? "legacy n/a (IDX_RING=1)" : e.state_hash(forced).c_str());
        std::fprintf(stderr, "[r%d] state-hash-live sequence %zu positions %d: %s\n", e.rank, k, forced,
                     e.state_hash_live(forced).c_str());
      }
      e.ring_errors("sequence " + std::to_string(k));
    }
    if (e.rank == 0) {
      json out;
      out["sequences"] = outs;
      out["rows"] = span;
      out["prefill_chunk"] = pchunk;
      out["experts"] = experts_fmt;
      out["media_rows"] = media_total;
      out["media_bcast"] = e.media_bcast == 0 ? "nccl" : "ring";
      out["wall_s"] = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_all).count();
      std::ofstream(arg(argc, argv, "--out")) << out.dump(1);
    }
    cudaProfilerStop();
    std::fflush(nullptr);
    std::_Exit(0);
  }
  // M1 (glm-memory.md section 2.5): --state-hash also prints the hash sites of the joint test, the sampled runs and the
  // end of a single run (each a legacy line, or "legacy n/a" with the ring, and a live line); the ring's error lines
  // come with every run of a ring arm
  const bool hash_sites = flag(argc, argv, "--state-hash");
  if (joint_test) {
    // ---- --joint-test FILE (roadmap #3 phase 1: G2 joint == solo, G6 throughput). FILE: {"tokens_b": [ids], "new_b": N
    // (default --new), "runs": [{"a": null | {"temperature", "top_p", "top_k", "seed"}, "b": null | {...}}, ...]}
    // (null: greedy). Prompt A (--tokens) prefills slot 0, prompt B slot 1 (forced positions; the teacher length from
    // state[3]), and each slot's committed prefix is kept. Every run restores both prefixes, generates A and B solo
    // (each slot's own verify graphs), restores both again and generates them jointly (the pair graph while both
    // generate, then the one left on its solo graph). Per run and bank: solo and joint tokens, verify steps and
    // accepted drafts (equal: G2), their traces, step times, the aggregate rates (G6). On the first run that differs, a
    // step-by-step replay finds the first joint step whose positions or tokens differ from the solo steps' from the
    // same pre-step state, and reruns it with per-layer `streams` dumps: the first layer and row that differ.
    namespace gj = glm53_joint;
    if (vrows != gj::kBankRows || !e.d.on || !use_graph || span != kRows || media_total > 0 || pchunk > 0)
      throw std::runtime_error("--joint-test needs --verify 8, the drafter, the graphs, --rows 16, no media and no "
                               "--prefill-chunk");
    const json spec = json::parse(std::ifstream(arg(argc, argv, "--joint-test")));
    const std::vector<int> seq_b = spec.at("tokens_b").get<std::vector<int>>();
    const std::vector<int>* seqs[2] = {&seq, &seq_b};
    const int news[2] = {new_tokens, spec.value("new_b", new_tokens)};
    for (int k = 0; k < 2; ++k)
      if (seqs[k]->size() < 2 || static_cast<int>(seqs[k]->size()) + news[k] + 4 * kRows > e.max_tokens)
        throw std::runtime_error("--joint-test: prompt " + std::to_string(k) + " and its new tokens exceed --max-tokens");
    const auto params = [](const json& j) {
      m7::SamplerParams q{};
      if (j.is_null()) return q;  // greedy
      const double t = j.at("temperature").get<double>(), p = j.value("top_p", 1.0);
      const unsigned long long tk = j.value("top_k", 0ULL);
      if (!(t > 0.0 && t <= 1000.0) || !(p > 0.0 && p <= 1.0) || tk > 0xffffffffULL)
        throw std::runtime_error("--joint-test: sampling parameters out of range");
      q.mode = 1;
      q.temperature = static_cast<float>(t);
      q.top_p = static_cast<float>(p);
      q.top_k = static_cast<std::uint32_t>(tk);
      q.seed = j.value("seed", 0ULL);
      return q;
    };
    std::vector<std::array<m7::SamplerParams, 2>> runs;
    bool any_sampled = false;
    for (const json& r : spec.at("runs")) {
      runs.push_back({params(r.value("a", json())), params(r.value("b", json()))});
      any_sampled = any_sampled || runs.back()[0].mode != 0 || runs.back()[1].mode != 0;
    }
    if (runs.empty()) throw std::runtime_error("--joint-test: no runs");
    if (any_sampled && !sampling_env) throw std::runtime_error("--joint-test: sampled runs with MIRAGE_GLM53_SAMPLING=0");
    // a greedy-only spec allocates no sampling scratch: nothing to digest (window 1's st runs read a null smp_chk)
    e.smp_check = any_sampled && [] { const char* v = std::getenv("MIRAGE_GLM53_SAMPLE_CHECK"); return v && v[0] == '1'; }();
    if (any_sampled) e.alloc_sampling(vrows);
    e.alloc_joint();
    e.teacher_len = -1;     // the prompt length from state[3]: one graph set per slot serves its prompt
    e.draft_log = false;    // the solo graphs as serving captures them (no batch draft log)
    std::map<std::string, size_t> nodes;
    const auto cap = [&](const std::string& name, auto&& body) {
      cudaGraph_t gr;
      cudaGraphExec_t x;
      CK(cudaStreamBeginCapture(e.s, cudaStreamCaptureModeThreadLocal));
      body();
      CK(cudaStreamEndCapture(e.s, &gr));
      size_t n = 0;
      CK(cudaGraphGetNodes(gr, nullptr, &n));
      CK(cudaGraphInstantiate(&x, gr, 0));
      nodes[name] = n;
      return x;
    };
    struct Set {
      cudaGraphExec_t x1 = nullptr, xr = nullptr, xv = nullptr, xvf = nullptr, xd = nullptr;
    };
    Set g[2];
    for (int k = 0; k < 2; ++k) {
      e.bind(k);
      const std::string t = "." + std::to_string(k);
      g[k].x1 = cap("exec1" + t, [&] { e.step(1, false); });
      g[k].xr = cap("execR" + t, [&] { e.step(kRows, false); });
      g[k].xv = cap("execV" + t, [&] { e.step(vrows, true); });
      if (any_sampled) g[k].xvf = cap("execVf" + t, [&] { e.step(vrows, true, Engine::Sampled::full); });
      g[k].xd = cap("execD" + t, [&] { e.draft_forward(vrows, e.state + 8); });
    }
    cudaGraphExec_t xj[4] = {nullptr, nullptr, nullptr, nullptr};
    for (int p = 0; p < 4; ++p)
      if (p == 0 || any_sampled) xj[p] = cap("execJ" + std::to_string(p), [&] { e.step_joint(p & 1, p & 2); });
    for (const auto& [name, n] : nodes) std::fprintf(stderr, "[r%d] graph %s: %zu nodes\n", e.rank, name.c_str(), n);
    // each slot's prompt: forced positions 0 .. n - 2 (16-row spans, then single rows), then its committed prefix
    char* prefix[2] = {nullptr, nullptr};
    int hdr[2][32];
    float prefill_ms[2] = {0.0f, 0.0f};
    for (int k = 0; k < 2; ++k) {
      e.bind(k);
      const std::vector<int>& q = *seqs[k];
      const int n = static_cast<int>(q.size());
      for (const Layer& l : e.L)
        if (l.kda) {
          CK(cudaMemsetAsync(l.conv_state, 0, static_cast<size_t>(3 * e.c.kh * e.c.kd) * 4 * 2, e.s));
          CK(cudaMemsetAsync(l.rec_state, 0, static_cast<size_t>(e.c.kh) * e.c.kd * e.c.kd * 4, e.s));
        }
      CK(cudaMemsetAsync(e.n_pend, 0, 4, e.s));
      CK(cudaMemcpyAsync(e.teacher, q.data(), static_cast<size_t>(n) * 4, cudaMemcpyHostToDevice, e.s));
      int st[32] = {};
      st[0] = q[0];
      st[3] = n;
      for (int t = 0; t < kRows && t < n; ++t) st[8 + t] = q[t];
      CK(cudaMemcpyAsync(e.state, st, sizeof st, cudaMemcpyHostToDevice, e.s));
      cudaEvent_t pa, pb;
      CK(cudaEventCreate(&pa));
      CK(cudaEventCreate(&pb));
      CK(cudaEventRecord(pa, e.s));
      int pos = 0;
      for (; n - 1 - pos >= kRows; pos += kRows) CK(cudaGraphLaunch(g[k].xr, e.s));
      for (; pos < n - 1; ++pos) CK(cudaGraphLaunch(g[k].x1, e.s));
      CK(cudaEventRecord(pb, e.s));
      CK(cudaEventSynchronize(pb));
      CK(cudaEventElapsedTime(&prefill_ms[k], pa, pb));
      CK(cudaEventDestroy(pa));
      CK(cudaEventDestroy(pb));
      CK(cudaMalloc(&prefix[k], e.prefix_state_bytes()));
      e.prefix_state_copy(prefix[k], true);
      CK(cudaMemcpyAsync(hdr[k], e.state, sizeof hdr[k], cudaMemcpyDeviceToHost, e.s));
      CK(cudaStreamSynchronize(e.s));
      if (hash_sites) e.hash_site("joint prefix slot " + std::to_string(k), hdr[k][1]);
      e.ring_errors("joint prefix slot " + std::to_string(k));
    }
    // slot k right after its prompt; site: M1's hash site after the restore ("joint restore <site> slot k")
    const auto restore = [&](int k, const std::string& site = std::string()) {
      e.bind(k);
      e.prefix_state_copy(prefix[k], false);
      CK(cudaMemcpyAsync(e.state, hdr[k], sizeof hdr[k], cudaMemcpyHostToDevice, e.s));
      CK(cudaMemsetAsync(e.n_pend, 0, 4, e.s));
      CK(cudaMemsetAsync(e.vstats, 0, 16, e.s));
      CK(cudaStreamSynchronize(e.s));
      if (hash_sites && !site.empty()) e.hash_site("joint restore " + site + " slot " + std::to_string(k), hdr[k][1]);
    };
    const auto start = [&](int k, const m7::SamplerParams& p) {  // the run's template, the anchor, its first drafts
      e.bind(k);
      e.set_sampling_params(p);  // greedy: mode 0 (the greedy graphs never read the template)
      int t0[gj::kBankRows] = {};
      t0[0] = seqs[k]->back();
      CK(cudaMemcpyAsync(e.state + 8, t0, sizeof t0, cudaMemcpyHostToDevice, e.s));
      CK(cudaGraphLaunch(g[k].xd, e.s));
      CK(cudaStreamSynchronize(e.s));
    };
    const auto pos_of = [&](int k) {
      int st[2];
      CK(cudaMemcpyAsync(st, e.slots[static_cast<size_t>(k)].state, 8, cudaMemcpyDeviceToHost, e.s));
      CK(cudaStreamSynchronize(e.s));
      return st[1];
    };
    struct Gen {
      std::vector<int> tok;
      std::vector<float> lp;  // out_lp of the generated positions (bitwise: a one-ulp logit change shows here first)
      int steps = 0, accepted = 0, end = 0;
      std::vector<std::array<int, 2>> trace;  // per batch: the steps launched, the position after them
      std::vector<float> step_ms;
      double wall = 0.0;
    };
    const auto finish = [&](int k, Gen& r) {  // the generated tokens and the slot's verify counters
      const SlotState& st = e.slots[static_cast<size_t>(k)];
      const int forced = static_cast<int>(seqs[k]->size()) - 1;
      r.tok.resize(static_cast<size_t>(news[k]));
      CK(cudaMemcpy(r.tok.data(), st.out_argmax + forced, static_cast<size_t>(news[k]) * 4, cudaMemcpyDeviceToHost));
      r.lp.resize(static_cast<size_t>(news[k]));
      CK(cudaMemcpy(r.lp.data(), st.out_lp + forced, static_cast<size_t>(news[k]) * 4, cudaMemcpyDeviceToHost));
      int vs[2];
      CK(cudaMemcpy(vs, st.vstats, 8, cudaMemcpyDeviceToHost));
      r.steps = vs[0];
      r.accepted = vs[1];
      r.end = pos_of(k);
    };
    struct Events {  // a CUDA event before every launch and one at the end: per-step device times
      std::vector<cudaEvent_t> ev;
      void mark(cudaStream_t st) {
        cudaEvent_t x;
        CK(cudaEventCreate(&x));
        CK(cudaEventRecord(x, st));
        ev.push_back(x);
      }
      std::vector<float> take() {
        std::vector<float> ms;
        for (size_t i = 0; i + 1 < ev.size(); ++i) {
          float t;
          CK(cudaEventElapsedTime(&t, ev[i], ev[i + 1]));
          ms.push_back(t);
        }
        for (cudaEvent_t x : ev) CK(cudaEventDestroy(x));
        ev.clear();
        return ms;
      }
    };
    const auto verify_graph = [&](int k, bool sampled) { return sampled ? g[k].xvf : g[k].xv; };
    const auto solo_tail = [&](int k, bool sampled, int& pos, int target, Gen& r) {  // the solo steps until the target
      Events ev;
      while (pos < target) {
        const int batch = std::max(1, std::min(16, (target - pos) / vrows));
        for (int i = 0; i < batch; ++i) {
          ev.mark(e.s);
          CK(cudaGraphLaunch(verify_graph(k, sampled), e.s));
        }
        pos = pos_of(k);
        r.trace.push_back({batch, pos});
      }
      ev.mark(e.s);
      CK(cudaStreamSynchronize(e.s));
      const std::vector<float> ms = ev.take();
      r.step_ms.insert(r.step_ms.end(), ms.begin(), ms.end());
    };
    const auto solo = [&](int k, bool sampled) {
      Gen r;
      int pos = static_cast<int>(seqs[k]->size()) - 1;
      const auto t0 = std::chrono::steady_clock::now();
      solo_tail(k, sampled, pos, pos + news[k], r);
      r.wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      finish(k, r);
      return r;
    };
    struct Joint {
      Gen bank[2];
      int joint_steps = 0;
      std::vector<float> joint_ms;
      double wall = 0.0;
    };
    const auto joint_run = [&](const std::array<m7::SamplerParams, 2>& p) {
      Joint J;
      const bool smp[2] = {p[0].mode != 0, p[1].mode != 0};
      cudaGraphExec_t xp = xj[gj::pair_index(smp[0], smp[1])];
      int pos[2], target[2];
      for (int k = 0; k < 2; ++k) {
        pos[k] = static_cast<int>(seqs[k]->size()) - 1;
        target[k] = pos[k] + news[k];
      }
      Events ev;
      const auto t0 = std::chrono::steady_clock::now();
      while (pos[0] < target[0] && pos[1] < target[1]) {
        const int batch = std::max(1, std::min(16, std::min(target[0] - pos[0], target[1] - pos[1]) / vrows));
        for (int i = 0; i < batch; ++i) {
          ev.mark(e.s);
          CK(cudaGraphLaunch(xp, e.s));
        }
        J.joint_steps += batch;
        for (int k = 0; k < 2; ++k) {
          pos[k] = pos_of(k);
          J.bank[k].trace.push_back({batch, pos[k]});
        }
      }
      ev.mark(e.s);
      CK(cudaStreamSynchronize(e.s));
      J.joint_ms = ev.take();
      const double t_joint = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      for (int k = 0; k < 2; ++k) {
        J.bank[k].wall = t_joint;
        if (pos[k] < target[k]) {  // the bank left generates on its own graph (the other finished)
          solo_tail(k, smp[k], pos[k], target[k], J.bank[k]);
          J.bank[k].wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        }
      }
      J.wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      for (int k = 0; k < 2; ++k) finish(k, J.bank[k]);
      return J;
    };
    const auto median = [](std::vector<float> v) {
      std::sort(v.begin(), v.end());
      return v.empty() ? 0.0f : v[v.size() / 2];
    };
    const auto gen_json = [&](const Gen& r) {
      json t = json::array();
      for (const auto& b : r.trace) t.push_back({b[0], b[1]});
      return json{{"tokens", r.tok}, {"steps", r.steps}, {"accepted", r.accepted}, {"end", r.end}, {"trace", t},
                  {"step_median_ms", median(r.step_ms)}, {"wall_s", r.wall}};
    };
    const auto smp_json = [](const m7::SamplerParams& p) {
      return p.mode == 0 ? json(nullptr)
                         : json{{"temperature", p.temperature}, {"top_p", p.top_p}, {"top_k", p.top_k}, {"seed", p.seed}};
    };
    json out_runs = json::array();
    int first_bad = -1;
    // MIRAGE_GLM53_PROFILE (run_tp4.sh NSYS with NSYS_RANGE=1: nsys --capture-range=cudaProfilerApi
    // --capture-range-end=stop): the profiled range is the runs, from here to the cudaProfilerStop below, where nsys
    // collects every buffer before the _Exit (window 2's A traces, without a range, lost the joint phase's records)
    const bool profiled = std::getenv("MIRAGE_GLM53_PROFILE") != nullptr;
    if (profiled) CK(cudaProfilerStart());
    for (size_t ri = 0; ri < runs.size(); ++ri) {
      const std::array<m7::SamplerParams, 2>& p = runs[ri];
      Gen sr[2];
      const std::string run = "run " + std::to_string(ri);
      for (int k = 0; k < 2; ++k) {
        restore(k, run + " solo");
        start(k, p[k]);
        sr[k] = solo(k, p[k].mode != 0);
        if (hash_sites) e.hash_site("joint " + run + " solo slot " + std::to_string(k), sr[k].end);  // M1
        e.ring_errors("joint " + run + " solo slot " + std::to_string(k));
      }
      for (int k = 0; k < 2; ++k) {
        restore(k, run + " joint");
        start(k, p[k]);
      }
      const Joint J = joint_run(p);
      for (int k = 0; k < 2; ++k) {  // M1: each bank's slot after the joint run
        e.bind(k);
        if (hash_sites) e.hash_site("joint " + run + " joint slot " + std::to_string(k), J.bank[k].end);
        e.ring_errors("joint " + run + " joint slot " + std::to_string(k));
      }
      json jr;
      bool equal = true;
      double rows = 0.0;
      for (int k = 0; k < 2; ++k) {
        const Gen& a = sr[k];
        const Gen& b = J.bank[k];
        const bool same_lp = a.lp.size() == b.lp.size() && std::memcmp(a.lp.data(), b.lp.data(), a.lp.size() * 4) == 0;
        const bool same = a.tok == b.tok && same_lp && a.steps == b.steps && a.accepted == b.accepted && a.end == b.end;
        int diff = -1;
        for (size_t i = 0; i < a.tok.size() && i < b.tok.size(); ++i)
          if (a.tok[i] != b.tok[i]) { diff = static_cast<int>(i); break; }
        equal = equal && same;
        rows += a.steps + a.accepted;
        jr[k == 0 ? "a" : "b"] = {{"sampling", smp_json(p[k])}, {"solo", gen_json(a)}, {"joint", gen_json(b)},
                                  {"equal", same}, {"logprobs_equal", same_lp}, {"first_token_diff", diff},
                                  {"per_stream_ratio", b.wall > 0 ? a.wall / b.wall : 0.0}};
      }
      const double solo_rate = rows / (sr[0].wall + sr[1].wall), joint_rate = J.wall > 0 ? rows / J.wall : 0.0;
      jr["equal"] = equal;
      jr["joint_steps"] = J.joint_steps;
      jr["joint_step_median_ms"] = median(J.joint_ms);
      jr["aggregate"] = {{"committed_rows", rows}, {"solo_tok_s", solo_rate}, {"joint_tok_s", joint_rate},
                         {"ratio", solo_rate > 0 ? joint_rate / solo_rate : 0.0}};
      out_runs.push_back(jr);
      if (!equal && first_bad < 0) first_bad = static_cast<int>(ri);
      std::fprintf(stderr, "[r%d] joint run %zu (%s / %s): %s; steps solo %d / %d, joint %d (+ %d / %d after); joint step "
                   "median %.2f ms vs solo %.2f / %.2f; aggregate %.1f vs %.1f tok/s (x%.3f)\n", e.rank, ri,
                   p[0].mode ? "sampled" : "greedy", p[1].mode ? "sampled" : "greedy",
                   equal ? "joint == solo" : "JOINT DIFFERS", sr[0].steps, sr[1].steps, J.joint_steps,
                   J.bank[0].steps - J.joint_steps, J.bank[1].steps - J.joint_steps, median(J.joint_ms),
                   median(sr[0].step_ms), median(sr[1].step_ms), joint_rate, solo_rate,
                   solo_rate > 0 ? joint_rate / solo_rate : 0.0);
    }
    json loc = nullptr;
    if (first_bad >= 0) {  // where the first differing run starts to differ
      const std::array<m7::SamplerParams, 2>& p = runs[static_cast<size_t>(first_bad)];
      const bool smp[2] = {p[0].mode != 0, p[1].mode != 0};
      const glm53_slots::Layout lay = glm53_slots::layout(e.slot_dims());
      struct Saved {
        char *prefix = nullptr, *raw = nullptr, *f = nullptr, *b = nullptr;
        int st[32] = {}, np = 0, vl = 0, vs[4] = {};
      };
      Saved sv[2];
      for (Saved& x : sv) {
        CK(cudaMalloc(&x.prefix, e.prefix_state_bytes()));
        CK(cudaMalloc(&x.raw, lay.kda_raw));
        CK(cudaMalloc(&x.f, lay.kda_f));
        CK(cudaMalloc(&x.b, lay.kda_b));
      }
      const auto save = [&](int k, bool load) {  // everything a verify step of slot k reads (see the kernel audit)
        e.bind(k);
        Saved& x = sv[k];
        e.prefix_state_copy(x.prefix, !load);
        const auto cp = [&](void* live, void* keep, size_t n) {
          CK(cudaMemcpyAsync(load ? live : keep, load ? keep : live, n, cudaMemcpyDeviceToDevice, e.s));
        };
        cp(e.kda_raw, x.raw, lay.kda_raw);
        cp(e.kda_f, x.f, lay.kda_f);
        cp(e.kda_b, x.b, lay.kda_b);
        const cudaMemcpyKind kd = load ? cudaMemcpyHostToDevice : cudaMemcpyDeviceToHost;
        CK(cudaMemcpyAsync(load ? static_cast<void*>(e.state) : x.st, load ? static_cast<void*>(x.st) : e.state, sizeof x.st, kd, e.s));
        CK(cudaMemcpyAsync(load ? static_cast<void*>(e.n_pend) : &x.np, load ? static_cast<void*>(&x.np) : e.n_pend, 4, kd, e.s));
        CK(cudaMemcpyAsync(load ? static_cast<void*>(e.vlimit) : &x.vl, load ? static_cast<void*>(&x.vl) : e.vlimit, 4, kd, e.s));
        CK(cudaMemcpyAsync(load ? static_cast<void*>(e.vstats) : x.vs, load ? static_cast<void*>(x.vs) : e.vstats, 16, kd, e.s));
        CK(cudaStreamSynchronize(e.s));
      };
      const size_t dump_bytes = static_cast<size_t>(e.c.layers) * kRows * e.c.HC * e.c.H * 2;
      void* dump_s[2] = {nullptr, nullptr};
      void* dump_j = nullptr;
      for (void*& d : dump_s) CK(cudaMalloc(&d, dump_bytes));
      CK(cudaMalloc(&dump_j, dump_bytes));
      cudaGraphExec_t dbg_v[2] = {nullptr, nullptr}, dbg_j = nullptr;
      for (int k = 0; k < 2; ++k) {
        e.bind(k);
        e.dbg_streams = dump_s[k];
        dbg_v[k] = cap("dbg.execV" + std::to_string(k), [&] { e.step(vrows, true, smp[k] ? Engine::Sampled::full : Engine::Sampled::none); });
      }
      e.dbg_streams = dump_j;
      dbg_j = cap("dbg.execJ", [&] { e.step_joint(smp[0], smp[1]); });
      e.dbg_streams = nullptr;
      cudaGraphExec_t xp = xj[gj::pair_index(smp[0], smp[1])];
      for (int k = 0; k < 2; ++k) {
        restore(k);
        start(k, p[k]);
      }
      int target[2];
      for (int k = 0; k < 2; ++k) target[k] = static_cast<int>(seqs[k]->size()) - 1 + news[k];
      loc = json{{"run", first_bad}, {"found", false}};
      for (int step = 0; step < 4096; ++step) {
        int pre[2];
        for (int k = 0; k < 2; ++k) pre[k] = pos_of(k);
        if (pre[0] >= target[0] || pre[1] >= target[1]) break;  // the joint phase ended without a difference
        save(0, false);
        save(1, false);
        int post_s[2];
        std::vector<int> tok_s[2], tok_j[2];
        // what a step leaves for the next one: its next block (the drafter's anchor and drafts, state + 8 .. 15), the
        // cutoff, the committed rows' log-probabilities -- a drafter that differs shows here, not in the greedy tokens
        struct After {
          int next[gj::kBankRows] = {}, vlimit = 0;
          std::vector<float> lp;
          bool operator==(const After& o) const {
            return std::memcmp(next, o.next, sizeof next) == 0 && vlimit == o.vlimit && lp.size() == o.lp.size() &&
                   std::memcmp(lp.data(), o.lp.data(), lp.size() * 4) == 0;
          }
        } aft_s[2], aft_j[2];
        const auto after = [&](int k, int from, int to, After& a) {
          const SlotState& st = e.slots[static_cast<size_t>(k)];
          CK(cudaMemcpy(a.next, st.state + 8, sizeof a.next, cudaMemcpyDeviceToHost));
          CK(cudaMemcpy(&a.vlimit, st.vlimit, 4, cudaMemcpyDeviceToHost));
          a.lp.resize(static_cast<size_t>(std::max(0, to - from)));
          CK(cudaMemcpy(a.lp.data(), st.out_lp + from, a.lp.size() * 4, cudaMemcpyDeviceToHost));
        };
        for (int k = 0; k < 2; ++k) {
          CK(cudaGraphLaunch(verify_graph(k, smp[k]), e.s));
          post_s[k] = pos_of(k);
          tok_s[k].resize(static_cast<size_t>(post_s[k] - pre[k]));
          CK(cudaMemcpy(tok_s[k].data(), e.slots[static_cast<size_t>(k)].out_argmax + pre[k], tok_s[k].size() * 4, cudaMemcpyDeviceToHost));
          after(k, pre[k], post_s[k], aft_s[k]);
        }
        save(0, true);
        save(1, true);
        CK(cudaGraphLaunch(xp, e.s));
        int post_j[2];
        bool same = true;
        for (int k = 0; k < 2; ++k) {
          post_j[k] = pos_of(k);
          tok_j[k].resize(static_cast<size_t>(std::max(0, post_j[k] - pre[k])));
          CK(cudaMemcpy(tok_j[k].data(), e.slots[static_cast<size_t>(k)].out_argmax + pre[k], tok_j[k].size() * 4, cudaMemcpyDeviceToHost));
          after(k, pre[k], post_j[k], aft_j[k]);
          same = same && post_j[k] == post_s[k] && tok_j[k] == tok_s[k] && aft_j[k] == aft_s[k];
        }
        if (same) continue;
        // rerun this step from its pre-step state with per-layer dumps; compare each bank's verifying rows
        json banks = json::array();
        save(0, true);
        save(1, true);
        for (int k = 0; k < 2; ++k) CK(cudaGraphLaunch(dbg_v[k], e.s));
        CK(cudaStreamSynchronize(e.s));
        save(0, true);
        save(1, true);
        CK(cudaGraphLaunch(dbg_j, e.s));
        CK(cudaStreamSynchronize(e.s));
        const size_t row_b = static_cast<size_t>(e.c.HC) * e.c.H * 2;
        std::vector<char> hs(dump_bytes), hj(dump_bytes);
        CK(cudaMemcpy(hj.data(), dump_j, dump_bytes, cudaMemcpyDeviceToHost));
        for (int k = 0; k < 2; ++k) {
          CK(cudaMemcpy(hs.data(), dump_s[k], dump_bytes, cudaMemcpyDeviceToHost));
          const int act = e.vtau > 0.0f ? std::min(gj::kBankRows, std::max(1, sv[k].vl)) : gj::kBankRows;
          json first = nullptr;
          for (int l = 0; l < e.c.layers && first.is_null(); ++l)
            for (int r = 0; r < act && first.is_null(); ++r) {
              const char* a = hs.data() + (static_cast<size_t>(l) * kRows + r) * row_b;
              const char* b = hj.data() + (static_cast<size_t>(l) * kRows + gj::kBankRows * k + r) * row_b;
              if (std::memcmp(a, b, row_b) != 0) {
                size_t i = 0;
                while (i + 1 < row_b && a[i] == b[i]) ++i;
                first = {{"layer", l}, {"row", r}, {"bf16_index", i / 2}};
              }
            }
          banks.push_back({{"bank", k}, {"position", pre[k]}, {"verifying_rows", act},
                           {"solo_end", post_s[k]}, {"joint_end", post_j[k]}, {"solo_tokens", tok_s[k]},
                           {"joint_tokens", tok_j[k]}, {"next_block_solo", aft_s[k].next},
                           {"next_block_joint", aft_j[k].next}, {"vlimit_solo", aft_s[k].vlimit},
                           {"vlimit_joint", aft_j[k].vlimit}, {"logprobs_equal", aft_s[k].lp.size() == aft_j[k].lp.size() &&
                               std::memcmp(aft_s[k].lp.data(), aft_j[k].lp.data(), aft_s[k].lp.size() * 4) == 0},
                           {"first_streams_diff", first}});
        }
        loc = json{{"run", first_bad}, {"found", true}, {"step", step}, {"banks", banks}};
        break;
      }
      std::fprintf(stderr, "[r%d] joint localization: %s\n", e.rank, loc.dump().substr(0, 600).c_str());
    }
    if (e.rank == 0) {
      json out;
      out["runs"] = out_runs;
      out["all_equal"] = first_bad < 0;
      out["localization"] = loc;
      out["graphs"] = nodes;
      out["prompt_tokens"] = {seq.size(), seq_b.size()};
      out["new"] = {news[0], news[1]};
      out["prefill_ms"] = {prefill_ms[0], prefill_ms[1]};
      out["experts"] = experts_fmt;
      out["verify"] = vrows;
      out["tau"] = e.vtau;
      std::ofstream(arg(argc, argv, "--out")) << out.dump(1);
    }
    if (e.smp_check) {
      int chk[2] = {0, 0};
      CK(cudaMemcpy(chk, e.smp_chk, 8, cudaMemcpyDeviceToHost));
      std::fprintf(stderr, "[r%d] sample-check: %d sampled decisions digested, %d rank mismatches\n", e.rank, chk[0], chk[1]);
    }
    std::fprintf(stderr, "[r%d] joint test: %s\n", e.rank, first_bad < 0 ? "every run joint == solo" : "A RUN DIFFERS");
    CK(cudaDeviceSynchronize());
    cudaProfilerStop();
    if (profiled) std::this_thread::sleep_for(std::chrono::seconds(3));  // the profiler's own flush, before the _Exit
    std::fflush(nullptr);
    std::_Exit(0);
  }
  e.teacher_len = static_cast<int>(seq.size());
  CK(cudaMemcpy(e.teacher, seq.data(), seq.size() * 4, cudaMemcpyHostToDevice));
  if (vrows && !e.d.on) {
    e.oracle_len = static_cast<int>(oracle_seq.size());
    CK(cudaMalloc(&e.oracle, oracle_seq.size() * 4));
    CK(cudaMemcpy(e.oracle, oracle_seq.data(), oracle_seq.size() * 4, cudaMemcpyHostToDevice));
  }
  int init[32] = {};
  init[0] = seq[0];
  for (int t = 0; t < span && t < static_cast<int>(seq.size()); ++t) init[8 + t] = seq[t];
  CK(cudaMemcpy(e.state, init, sizeof init, cudaMemcpyHostToDevice));
  // forced positions 0 .. |seq| - 2: n_span spans of `span` rows, then one row per step
  const int forced_pos = static_cast<int>(seq.size()) - 1;
  if (pchunk > 0) {  // grouped-MoE large-chunk prefill benchmark (batch only); the decode / verify paths are untouched
    const int P16 = (forced_pos / 16) * 16;
    if (P16 < 16) throw std::runtime_error("--prefill-chunk needs >= 17 prompt tokens");
    CK(cudaStreamSynchronize(e.s));
    cudaEvent_t pa, pb;
    CK(cudaEventCreate(&pa)); CK(cudaEventCreate(&pb));
    CK(cudaEventRecord(pa, e.s));
    int cs = 0;
    for (; cs + pchunk <= P16; cs += pchunk) e.prefill_chunk(cs, pchunk);
    if (cs < P16) e.prefill_chunk(cs, P16 - cs);  // final partial chunk (still a multiple of 16)
    CK(cudaEventRecord(pb, e.s)); CK(cudaEventSynchronize(pb));
    float pms;
    CK(cudaEventElapsedTime(&pms, pa, pb));
    std::fprintf(stderr, "[r%d] prefill-chunk %d: %d tokens in %.3f s (%.0f tok/s prefill)\n", e.rank, pchunk, P16,
                 pms / 1000.0, P16 / (pms / 1000.0));
    e.ring_errors("prefill-chunk");  // M1
    if (e.rank == 0) {
      std::vector<int> argmax(P16);
      std::vector<float> lp(P16);
      CK(cudaMemcpy(argmax.data(), e.out_argmax, static_cast<size_t>(P16) * 4, cudaMemcpyDeviceToHost));
      CK(cudaMemcpy(lp.data(), e.out_lp, static_cast<size_t>(P16) * 4, cudaMemcpyDeviceToHost));
      json out;
      out["tokens"] = std::vector<int>(seq.begin(), seq.begin() + P16 + 1);
      out["argmax"] = argmax;
      out["argmax_logprob"] = lp;
      out["prefill_chunk"] = pchunk;
      out["prefill_tokens"] = P16;
      out["prefill_ms"] = pms;
      out["experts"] = experts_fmt;
      out["collapse_moe_scales"] = e.collapse;
      std::ofstream(arg(argc, argv, "--out")) << out.dump(1);
    }
    cudaProfilerStop();
    std::fflush(nullptr);
    std::_Exit(0);
  }
  const int n_span = span > 1 ? forced_pos / span : 0;
  // graph launches: the spans, the single forced rows, then (one row per new token | verify steps, counted below)
  const int prefill_steps = n_span + (forced_pos - n_span * span);
  const int steps = prefill_steps + (vrows ? 0 : new_tokens);
  const int positions = forced_pos + new_tokens;
  cudaGraphExec_t exec1 = nullptr, execR = nullptr, execV = nullptr, execD = nullptr;
  auto capture = [&](int R, bool verify) {
    cudaGraph_t g;
    cudaGraphExec_t x;
    CK(cudaStreamBeginCapture(e.s, cudaStreamCaptureModeThreadLocal));
    e.step(R, verify);
    CK(cudaStreamEndCapture(e.s, &g));
    CK(cudaGraphInstantiate(&x, g, 0));
    size_t nodes = 0;
    CK(cudaGraphGetNodes(g, nullptr, &nodes));
    std::fprintf(stderr, "[r%d] step graph (%d rows%s): %zu nodes\n", e.rank, R, verify ? ", verify" : "", nodes);
    return x;
  };
  if (sampled_batch) {
    // ---- sampled batch runs (roadmap #2 phase 1a gates). Every run restores the state after the prompt's forced
    // positions (KDA conv / recurrent + the drafter ring; positions past the prompt are rewritten before they are read)
    // and generates new_tokens: greedy entries on the greedy graphs (exec1 / execV), sampled ones on exec1s (one row,
    // the reference) or execVf (speculative, variant A).
    if (!use_graph) throw std::runtime_error("sampled runs need the graphs");
    e.smp_check = [] { const char* v = std::getenv("MIRAGE_GLM53_SAMPLE_CHECK"); return v && v[0] == '1'; }();
    e.alloc_sampling(vrows ? vrows : 1);
    std::map<std::string, size_t> graph_nodes;
    auto capture_named = [&](const char* name, auto&& body) {
      cudaGraph_t g;
      cudaGraphExec_t x;
      CK(cudaStreamBeginCapture(e.s, cudaStreamCaptureModeThreadLocal));
      body();
      CK(cudaStreamEndCapture(e.s, &g));
      CK(cudaGraphInstantiate(&x, g, 0));
      size_t nodes = 0;
      CK(cudaGraphGetNodes(g, nullptr, &nodes));
      graph_nodes[name] = nodes;
      std::fprintf(stderr, "[r%d] graph %s: %zu nodes\n", e.rank, name, nodes);
      return x;
    };
    exec1 = capture_named("exec1", [&] { e.step(1, false); });
    if (n_span > 0) execR = capture_named("execR", [&] { e.step(span, false); });
    cudaGraphExec_t exec1s = capture_named("exec1s", [&] { e.step(1, false, Engine::Sampled::full); });
    cudaGraphExec_t execVf = nullptr, execVs_fwd = nullptr, execVs_tail = nullptr;
    if (vrows) {
      execV = capture_named("execV", [&] { e.step(vrows, true); });
      execVf = capture_named("execVf", [&] { e.step(vrows, true, Engine::Sampled::full); });
      if (e.m7b_sample) {
        execVs_fwd = capture_named("execVs_fwd", [&] { e.step_m7b_fwd(vrows); });
        execVs_tail = capture_named("execVs_tail", [&] { e.step_m7b_tail(vrows, true); });
      }
      if (e.d.on) execD = capture_named("execD", [&] { e.draft_forward(vrows, e.state + 8); });
    }
    // the prompt's forced positions 0 .. |seq| - 2, as the greedy single run
    cudaEvent_t pa, pb;
    CK(cudaEventCreate(&pa));
    CK(cudaEventCreate(&pb));
    CK(cudaEventRecord(pa, e.s));
    for (int i = 0; i < prefill_steps; ++i) CK(cudaGraphLaunch(i < n_span ? execR : exec1, e.s));
    CK(cudaEventRecord(pb, e.s));
    CK(cudaEventSynchronize(pb));
    float prefill_ms = 0;
    CK(cudaEventElapsedTime(&prefill_ms, pa, pb));
    char* prefix = nullptr;
    CK(cudaMalloc(&prefix, e.prefix_state_bytes()));
    e.prefix_state_copy(prefix, true);
    int header[32];
    CK(cudaMemcpyAsync(header, e.state, sizeof header, cudaMemcpyDeviceToHost, e.s));
    CK(cudaStreamSynchronize(e.s));
    if (hash_sites) e.hash_site("prefix", header[1]);  // M1 (glm-memory.md section 2.5)
    e.ring_errors("prefix");
    const auto restore_prefix = [&](const std::string& site) {  // site: M1's hash site after it ("restore <site>")
      e.prefix_state_copy(prefix, false);
      CK(cudaMemcpyAsync(e.state, header, sizeof header, cudaMemcpyHostToDevice, e.s));
      CK(cudaMemsetAsync(e.n_pend, 0, 4, e.s));
      CK(cudaMemsetAsync(e.vstats, 0, 16, e.s));
      if (e.draft_log) CK(cudaMemsetAsync(e.dlog, 0, 4096 * 16 * 4, e.s));
      CK(cudaStreamSynchronize(e.s));
      if (hash_sites) e.hash_site("restore " + site, header[1]);
    };
    auto median = [](std::vector<float> v) { std::sort(v.begin(), v.end()); return v.empty() ? 0.0f : v[v.size() / 2]; };
    json out_runs = json::array();
    const int target = forced_pos + new_tokens;
    for (size_t k = 0; k < sruns.size(); ++k) {
      const m7::SamplerParams& p = sruns[k];
      const bool greedy = p.mode == 0;
      restore_prefix("run " + std::to_string(k));
      e.set_sampling_params(p);
      std::vector<cudaEvent_t> ev;
      const auto mark = [&] {
        cudaEvent_t x;
        CK(cudaEventCreate(&x));
        CK(cudaEventRecord(x, e.s));
        ev.push_back(x);
      };
      const auto t0 = std::chrono::steady_clock::now();
      if (vrows) {
        int init_tok[16] = {};
        init_tok[0] = seq.back();
        for (int t = 1; t < vrows && !e.d.on; ++t) {
          const int q = forced_pos + t;
          int v = q < static_cast<int>(oracle_seq.size()) ? oracle_seq[q] : 0;
          if (e.corrupt > 0 && q % e.corrupt == 0) v += 1;
          init_tok[t] = v;
        }
        CK(cudaMemcpyAsync(e.state + 8, init_tok, vrows * 4, cudaMemcpyHostToDevice, e.s));
        if (execD) CK(cudaGraphLaunch(execD, e.s));
        for (int pos = forced_pos; pos < target;) {
          const bool use_m7b = !greedy && e.m7b_sample && execVs_fwd && execVs_tail;
          const int batch = use_m7b ? 1 : std::max(1, std::min(16, (target - pos) / vrows));
          for (int i = 0; i < batch; ++i) {
            mark();
            if (use_m7b) {
              CK(cudaGraphLaunch(execVs_fwd, e.s));
              e.sample_verify_m7b_resolve_host(vrows);
              CK(cudaGraphLaunch(execVs_tail, e.s));
            } else {
              CK(cudaGraphLaunch(greedy ? execV : execVf, e.s));
            }
          }
          int st[2];
          CK(cudaMemcpyAsync(st, e.state, 8, cudaMemcpyDeviceToHost, e.s));
          CK(cudaStreamSynchronize(e.s));
          pos = st[1];
        }
      } else {
        for (int i = 0; i < new_tokens; ++i) {
          mark();
          CK(cudaGraphLaunch(greedy ? exec1 : exec1s, e.s));
        }
      }
      mark();
      CK(cudaStreamSynchronize(e.s));
      const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      std::vector<float> step_ms;
      for (size_t i = 0; i + 1 < ev.size(); ++i) {
        float t;
        CK(cudaEventElapsedTime(&t, ev[i], ev[i + 1]));
        step_ms.push_back(t);
      }
      for (cudaEvent_t x : ev) CK(cudaEventDestroy(x));
      int vs[2] = {0, 0};
      CK(cudaMemcpy(vs, e.vstats, 8, cudaMemcpyDeviceToHost));
      std::vector<int> gen(new_tokens);
      CK(cudaMemcpy(gen.data(), e.out_argmax + forced_pos, static_cast<size_t>(new_tokens) * 4, cudaMemcpyDeviceToHost));
      const float med = median(step_ms);
      json r;
      r["sampling"] = {{"mode", p.mode}, {"temperature", p.temperature}, {"top_p", p.top_p}, {"top_k", p.top_k},
                       {"seed", p.seed}};
      r["speculative"] = vrows != 0;
      r["graph"] = vrows ? (greedy ? "execV" : (e.m7b_sample ? "execVs" : "execVf")) : (greedy ? "exec1" : "exec1s");
      r["generated"] = gen;
      r["steps"] = vrows ? vs[0] : new_tokens;
      r["accepted_drafts"] = vs[1];
      r["step_ms"] = step_ms;
      r["step_median_ms"] = med;
      r["wall_s"] = wall;
      // emitted tokens / wall: a verify run counts every committed row (it may pass new_tokens by < verify rows)
      r["tok_s"] = wall > 0 ? (vrows ? (vs[0] + vs[1]) : new_tokens) / wall : 0.0;
      if (vrows && e.draft_log) {
        std::vector<float> lg(4096 * 16);
        CK(cudaMemcpy(lg.data(), e.dlog, lg.size() * 4, cudaMemcpyDeviceToHost));
        std::vector<json> rows;
        for (int i = 0; i < std::min(vs[0], 4096); ++i)
          rows.push_back(std::vector<float>(lg.begin() + i * 16, lg.begin() + i * 16 + 16));
        r["draft_log"] = rows;
      }
      out_runs.push_back(r);
      if (hash_sites) e.hash_site("run " + std::to_string(k), e.position_now());  // M1
      e.ring_errors("run " + std::to_string(k));
      std::fprintf(stderr, "[r%d] run %zu (%s T=%g top_p=%g top_k=%u seed=%llu): %d tokens, %.2f s, %.1f tok/s, "
                   "step median %.2f ms%s\n", e.rank, k, r["graph"].get<std::string>().c_str(), p.temperature, p.top_p,
                   p.top_k, static_cast<unsigned long long>(p.seed), new_tokens, wall, r["tok_s"].get<double>(), med,
                   vrows ? (", " + std::to_string(vs[0]) + " steps").c_str() : "");
    }
    json sweep_out;
    if (sweep_n > 0) {
      // the row: K + 1 greedy one-row steps past the prompt (positions |seq| - 1 ..); logits row 0 then predicts
      // position state[1], drawn N times per sampled entry with seeds seed .. seed + N - 1
      restore_prefix("sweep");
      for (int i = 0; i <= sweep_skip; ++i) CK(cudaGraphLaunch(exec1, e.s));
      const int vr = e.c.vocab / e.world, V = e.c.vocab;
      CK(mirage_glm53_sample_stage_row(e.logits, vr, nullptr, e.state, e.smp_tmpl, e.smp_stage, e.smp_p1, e.s));
      e.allgather_f32(e.smp_stage, e.smp_row, static_cast<size_t>(vr));
      int st[2];
      CK(cudaMemcpyAsync(st, e.state, 8, cudaMemcpyDeviceToHost, e.s));
      CK(cudaStreamSynchronize(e.s));
      if (hash_sites) e.hash_site("sweep", st[1]);  // M1: after the sweep's greedy steps
      e.ring_errors("sweep");
      const std::string dump = arg(argc, argv, "--dump-row", "");
      if (e.rank == 0 && !dump.empty()) {
        std::vector<float> row(V);
        CK(cudaMemcpy(row.data(), e.smp_row, static_cast<size_t>(V) * 4, cudaMemcpyDeviceToHost));
        std::ofstream(dump, std::ios::binary).write(reinterpret_cast<const char*>(row.data()),
                                                     static_cast<std::streamsize>(row.size() * 4));
      }
      std::vector<m7::SamplerParams> host(sweep_n);
      void* dp = nullptr;
      long long* dt = nullptr;
      CK(cudaMalloc(&dp, sizeof(m7::SamplerParams) * sweep_n));
      CK(cudaMalloc(&dt, sizeof(long long) * sweep_n));
      json settings = json::array();
      std::vector<std::tuple<float, float, std::uint32_t>> swept;  // once per (T, top_p, top_k): the first entry's seed
      for (const m7::SamplerParams& p : sruns) {
        if (p.mode == 0) continue;
        const auto key = std::make_tuple(p.temperature, p.top_p, p.top_k);
        if (std::find(swept.begin(), swept.end(), key) != swept.end()) continue;
        swept.push_back(key);
        for (int j = 0; j < sweep_n; ++j) {
          host[j] = p;
          host[j].seed = p.seed + static_cast<std::uint64_t>(j);
          host[j].position = static_cast<std::uint64_t>(st[1]);
        }
        CK(cudaMemcpy(dp, host.data(), sizeof(m7::SamplerParams) * sweep_n, cudaMemcpyHostToDevice));
        const auto t0 = std::chrono::steady_clock::now();
        for (int j = 0; j < sweep_n; ++j)
          CKS(mirage_deepseek_v4_sample(e.smp_row, V, static_cast<char*>(dp) + j * sizeof(m7::SamplerParams), e.smp_ws,
                                        dt + j, nullptr, e.s));
        CK(cudaStreamSynchronize(e.s));
        const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::vector<long long> toks(sweep_n);
        CK(cudaMemcpy(toks.data(), dt, sizeof(long long) * sweep_n, cudaMemcpyDeviceToHost));
        settings.push_back({{"sampling", {{"temperature", p.temperature}, {"top_p", p.top_p}, {"top_k", p.top_k},
                                          {"seed", p.seed}}},
                            {"seed0", p.seed}, {"tokens", toks}, {"draw_us", 1e6 * sec / sweep_n}});
        std::fprintf(stderr, "[r%d] sweep T=%g top_p=%g top_k=%u: %d draws at position %d, %.1f us per draw\n", e.rank,
                     p.temperature, p.top_p, p.top_k, sweep_n, st[1], 1e6 * sec / sweep_n);
      }
      sweep_out = {{"position", st[1]}, {"skip", sweep_skip}, {"draws", sweep_n}, {"row_file", dump},
                   {"vocab", V}, {"settings", settings}};
    }
    json bench_out;
    if (bench_n > 0) {
      // the sampled rows' added work alone (prep, chunked exchange, assembly, one draw per row): a graph without the
      // forward, replayed with the cutoff forced to each active-row count (rank-identical, so the gathers stay in step)
      const int* active = e.vtau > 0.0f ? e.vlimit : nullptr;
      const m7::SamplerParams bp = sruns.empty() || sruns.back().mode == 0 ? m7::SamplerParams{1, 1.0f, 1.0f, 0, 1, 0}
                                                                            : sruns.back();
      e.set_sampling_params(bp);
      cudaGraphExec_t xb = capture_named("bench", [&] {
        namespace sc = glm53_sample;
        const int vr = e.c.vocab / e.world, V = e.c.vocab;
        const size_t row_b = static_cast<size_t>(vr) * 4;
        CK(mirage_glm53_sample_prep_rows(e.state, active, vrows, e.smp_tmpl, e.smp_params, e.smp_cnt, e.s));
        for (int ch = 0; ch < sc::chunks(vrows); ++ch) {
          const int r0 = sc::chunk_first(ch), rc = sc::chunk_rows(vrows, ch);
          const float* src = e.logits + static_cast<size_t>(r0) * vr;
          bool sized = false;
#ifdef MIRAGE_HAVE_RDMA_GATHER
          if (active) {
#ifdef MIRAGE_HAVE_RDMA_FABRIC
            if (e.rg_fab) {
              if (!e.rg_fab->gather_rows(src, e.smp_g, rc * row_b, row_b, e.smp_cnt + ch, e.s))
                throw std::runtime_error("rdma fabric gather (bench): " + e.rg_fab->failure());
              sized = true;
            } else
#endif
            if (e.rg) {
              if (!e.rg->gather_rows(src, e.smp_g, rc * row_b, row_b, e.smp_cnt + ch, e.s))
                throw std::runtime_error("rdma gather (bench): " + e.rg->failure());
              sized = true;
            }
          }
#endif
          if (!sized) e.allgather_f32(src, e.smp_g, static_cast<size_t>(rc) * vr);
          CK(mirage_glm53_sample_assemble(e.smp_g, e.world, rc, vr, r0, active ? e.smp_cnt + ch : nullptr, e.smp_full,
                                          e.s));
        }
        for (int r = 0; r < vrows; ++r)
          CKS(mirage_deepseek_v4_sample(e.smp_full + static_cast<size_t>(r) * V, V,
                                        static_cast<char*>(e.smp_params) + r * sizeof(m7::SamplerParams), e.smp_ws,
                                        e.smp_tok + r, nullptr, e.s));
      });
      std::vector<int> lims;  // without a cutoff every row verifies: one measurement
      if (active)
        for (int lim : {1, 2, 3, 4, 6, 8, 12, 16})
          if (lim < vrows) lims.push_back(lim);
      lims.push_back(vrows);
      for (int lim : lims) {
        CK(cudaMemcpy(e.vlimit, &lim, 4, cudaMemcpyHostToDevice));
        std::vector<cudaEvent_t> ev(bench_n + 1);
        for (auto& x : ev) CK(cudaEventCreate(&x));
        for (int i = 0; i < bench_n; ++i) {
          CK(cudaEventRecord(ev[i], e.s));
          CK(cudaGraphLaunch(xb, e.s));
        }
        CK(cudaEventRecord(ev[bench_n], e.s));
        CK(cudaStreamSynchronize(e.s));
        std::vector<float> us;
        for (int i = 0; i < bench_n; ++i) {
          float t;
          CK(cudaEventElapsedTime(&t, ev[i], ev[i + 1]));
          us.push_back(1000.0f * t);
        }
        for (auto& x : ev) CK(cudaEventDestroy(x));
        bench_out[std::to_string(lim)] = {{"median_us", median(us)}, {"samples", bench_n}};
        std::fprintf(stderr, "[r%d] sample-bench: %d active of %d rows: median %.1f us\n", e.rank, lim, vrows, median(us));
      }
    }
    int chk[2] = {0, 0};
    CK(cudaMemcpy(chk, e.smp_chk, 8, cudaMemcpyDeviceToHost));
    if (e.smp_check)
      std::fprintf(stderr, "[r%d] sample-check: %d sampled decisions digested, %d rank mismatches\n", e.rank, chk[0],
                   chk[1]);
    if (e.rank == 0) {
      json out;
      out["tokens"] = seq;
      out["sampling_runs"] = out_runs;
      if (sweep_n > 0) out["sweep"] = sweep_out;
      if (bench_n > 0) out["sample_bench"] = bench_out;
      out["graph_nodes"] = graph_nodes;
      out["sample_check"] = {{"on", e.smp_check}, {"digested", chk[0]}, {"mismatches", chk[1]}};
      out["prefill_ms"] = prefill_ms;
      out["new_tokens"] = new_tokens;
      out["rows"] = span;
      out["verify_rows"] = vrows;
      out["verify_tau"] = e.vtau;
      out["conf_mode"] = e.conf_mode;
      out["draft"] = draft_dir;
      out["experts"] = experts_fmt;
      out["collapse_moe_scales"] = e.collapse;
      std::ofstream(arg(argc, argv, "--out")) << out.dump(1);
    }
    cudaProfilerStop();
    std::fflush(nullptr);
    std::_Exit(0);
  }
  if (use_graph) {
    exec1 = capture(1, false);
    if (n_span > 0) execR = capture(span, false);
    if (vrows) execV = capture(vrows, true);
    if (vrows && e.d.on) {  // the first drafts after the prompt: the draft block alone
      cudaGraph_t g;
      CK(cudaStreamBeginCapture(e.s, cudaStreamCaptureModeThreadLocal));
      e.draft_forward(vrows, e.state + 8);
      CK(cudaStreamEndCapture(e.s, &g));
      CK(cudaGraphInstantiate(&execD, g, 0));
    }
  } else if (vrows) {
    throw std::runtime_error("--verify needs the graph");
  }
  std::vector<cudaEvent_t> ev(steps + 1);
  for (auto& x : ev) CK(cudaEventCreate(&x));
  const auto t0 = std::chrono::steady_clock::now();
  for (int i = 0; i < steps; ++i) {
    const int R = i < n_span ? span : 1;
    CK(cudaEventRecord(ev[i], e.s));
    if (use_graph) CK(cudaGraphLaunch(R == 1 ? exec1 : execR, e.s)); else e.step(R);
  }
  CK(cudaEventRecord(ev[steps], e.s));
  CK(cudaStreamSynchronize(e.s));
  double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  std::vector<float> ms(steps);
  for (int i = 0; i < steps; ++i) CK(cudaEventElapsedTime(&ms[i], ev[i], ev[i + 1]));
  // verify generation: the position after the prompt is forced_pos; the first verify step's rows = the last prompt
  // token + its drafts. Launch in batches until new_tokens are generated.
  std::vector<float> vms;
  int vsteps = 0, vaccepted = 0;
  double vwall = 0;
  if (vrows) {
    int init_tok[16] = {};
    init_tok[0] = seq.back();
    for (int t = 1; t < vrows && !e.d.on; ++t) {
      const int q = forced_pos + t;
      int v = q < static_cast<int>(oracle_seq.size()) ? oracle_seq[q] : 0;
      if (e.corrupt > 0 && q % e.corrupt == 0) v += 1;
      init_tok[t] = v;
    }
    CK(cudaMemcpy(e.state + 8, init_tok, vrows * 4, cudaMemcpyHostToDevice));
    const int target = forced_pos + new_tokens;
    std::vector<cudaEvent_t> vev;
    const auto v0 = std::chrono::steady_clock::now();
    if (execD) CK(cudaGraphLaunch(execD, e.s));
    for (int pos = forced_pos; pos < target;) {
      const int batch = std::max(1, std::min(16, (target - pos) / vrows));
      for (int i = 0; i < batch; ++i) {
        cudaEvent_t x;
        CK(cudaEventCreate(&x));
        CK(cudaEventRecord(x, e.s));
        vev.push_back(x);
        CK(cudaGraphLaunch(execV, e.s));
      }
      int st[2];
      CK(cudaMemcpyAsync(st, e.state, 8, cudaMemcpyDeviceToHost, e.s));
      CK(cudaStreamSynchronize(e.s));
      pos = st[1];
    }
    cudaEvent_t x;
    CK(cudaEventCreate(&x));
    CK(cudaEventRecord(x, e.s));
    vev.push_back(x);
    CK(cudaStreamSynchronize(e.s));
    vwall = std::chrono::duration<double>(std::chrono::steady_clock::now() - v0).count();
    for (size_t i = 0; i + 1 < vev.size(); ++i) {
      float t;
      CK(cudaEventElapsedTime(&t, vev[i], vev[i + 1]));
      vms.push_back(t);
    }
    int vs[2];
    CK(cudaMemcpy(vs, e.vstats, 8, cudaMemcpyDeviceToHost));
    vsteps = vs[0];
    vaccepted = vs[1];
    wall += vwall;
  }
  if (hash_sites) e.hash_site("end", e.position_now());  // M1: the single run's end (a greedy verify run's too)
  e.ring_errors("end");
  std::vector<int> argmax(positions);
  std::vector<float> lp(positions), forced(positions);
  CK(cudaMemcpy(argmax.data(), e.out_argmax, static_cast<size_t>(positions) * 4, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(lp.data(), e.out_lp, static_cast<size_t>(positions) * 4, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(forced.data(), e.out_forced, static_cast<size_t>(positions) * 4, cudaMemcpyDeviceToHost));
  auto median = [](std::vector<float> v) { std::sort(v.begin(), v.end()); return v.empty() ? 0.0f : v[v.size() / 2]; };
  const float med = vrows ? median(vms) : median(std::vector<float>(ms.end() - new_tokens, ms.end()));
  const float span_med = median(std::vector<float>(ms.begin(), ms.begin() + n_span));
  std::fprintf(stderr, "[r%d] %d steps in %.2f s; decode step median %.2f ms (%.1f tok/s)\n", e.rank, steps, wall, med,
               med > 0 ? 1000.0f / med : 0.0f);
  if (n_span > 0)
    std::fprintf(stderr, "[r%d] %d spans of %d rows: median %.2f ms (%.0f tok/s prefill)\n", e.rank, n_span, span,
                 span_med, span_med > 0 ? 1000.0f * span / span_med : 0.0f);
  if (vrows)
    std::fprintf(stderr, "[r%d] verify %d rows: %d steps, %.2f tokens/step, step median %.2f ms, %.1f tok/s\n", e.rank,
                 vrows, vsteps, vsteps ? 1.0 + static_cast<double>(vaccepted) / vsteps : 0.0, med,
                 vwall > 0 ? (vsteps + vaccepted) / vwall : 0.0);
  if (e.rank == 0) {
    json out;
    out["tokens"] = seq;
    out["argmax"] = argmax;
    out["argmax_logprob"] = lp;
    std::vector<json> fl;
    for (float f : forced) fl.push_back(std::isfinite(f) ? json(f) : json(nullptr));
    out["forced_logprob"] = fl;
    out["generated"] = std::vector<int>(argmax.begin() + (seq.size() - 1), argmax.end());
    out["step_ms"] = ms;
    out["decode_step_median_ms"] = med;
    out["rows"] = span;
    out["span_steps"] = n_span;
    out["span_step_median_ms"] = span_med;
    if (vrows) {
      out["verify_rows"] = vrows;
      out["verify_steps"] = vsteps;
      out["verify_accepted_drafts"] = vaccepted;
      out["verify_step_ms"] = vms;
      out["verify_wall_s"] = vwall;
      out["corrupt"] = e.corrupt;
      out["draft"] = draft_dir;
      out["draft_fp8"] = e.d.fp8;
      out["verify_tau"] = e.vtau;
      out["conf_mode"] = e.conf_mode;
      if (e.draft_log) {  // per verify step: [accepted drafts, drafter probability x7, selector confidence x7, rows]
        std::vector<float> lg(4096 * 16);
        CK(cudaMemcpy(lg.data(), e.dlog, lg.size() * 4, cudaMemcpyDeviceToHost));
        std::vector<json> rows;
        for (int i = 0; i < std::min(vsteps, 4096); ++i)
          rows.push_back(std::vector<float>(lg.begin() + i * 16, lg.begin() + i * 16 + 16));
        out["draft_log"] = rows;
      }
    }
    out["collapse_moe_scales"] = e.collapse;
    out["experts"] = experts_fmt;
    std::ofstream(arg(argc, argv, "--out")) << out.dump(1);
  }
  // ncclCommDestroy waits for every rank inside NCCL teardown and hung after a captured graph (2026-11-16): the
  // output is written, so leave without it; the process exit releases the device and the RDMA resources.
  cudaProfilerStop();  // flushes a profiler's CUDA trace buffers (_Exit skips the atexit handlers that would)
  std::fflush(nullptr);
  std::_Exit(0);
} catch (const std::exception& ex) {
  std::fprintf(stderr, "glm_engine: %s\n", ex.what());
  return 1;
}
