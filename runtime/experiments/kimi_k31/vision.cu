// Native still-image MoonViT and K3 PatchMergerMLPV2. The input is padded RGB8.
// One encoder is shared by all requests. There is no model-supplied executable code.
#include "resident.cuh"
#include <cublas_v2.h>
#include <iostream>
#include <cfloat>

namespace mirage::k31 {
namespace {
constexpr int patch = 14, patch_cols = 3 * patch * patch, width = 1024, qkv = 1536, ff = 4096;
constexpr int vision_heads = qkv / dim;

void blas_ok(cublasStatus_t s) {
  if (s != CUBLAS_STATUS_SUCCESS)
    throw std::runtime_error("cuBLAS failure " + std::to_string(int(s)));
}

__global__ void patchify(const uint8_t* rgb, int count, int gw, BF* data) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count * patch_cols)
    return;
  int p = i / patch_cols, c = i % patch_cols / (patch * patch);
  int row = (p / gw) * patch + (i / patch) % patch, col = (p % gw) * patch + i % patch;
  data[i] = BF(float(rgb[(row * gw * patch + col) * 3 + c]) * (2.f / 255.f) - 1.f);
}
__global__ void position(float* x, const BF* table, int gh, int gw) {
  int p = blockIdx.x;
  float fx = ((p % gw) + .5f) * 64.f / gw - .5f, fy = ((p / gw) + .5f) * 64.f / gh - .5f;
  int ix = int(floorf(fx)), iy = int(floorf(fy));
  fx -= ix;
  fy -= iy;
  int x0 = max(0, ix), x1 = min(63, ix + 1), y0 = max(0, iy), y1 = min(63, iy + 1);
  for (int i = threadIdx.x; i < width; i += threads) {
    float lo =
        float(table[(64 * y0 + x0) * width + i]) * (1 - fx) + float(table[(64 * y0 + x1) * width + i]) * fx;
    float hi =
        float(table[(64 * y1 + x0) * width + i]) * (1 - fx) + float(table[(64 * y1 + x1) * width + i]) * fx;
    x[p * width + i] += lo * (1 - fy) + hi * fy;
  }
}

__global__ void norm_rows(const float* x, const BF* w, BF* out, int cols) {
  int b = blockIdx.x * cols;
  float sum = 0.f;
  for (int i = threadIdx.x; i < cols; i += threads)
    sum = fmaf(x[b + i], x[b + i], sum);
  float scale = rsqrtf(block_sum(sum) / cols + FLT_EPSILON);
  for (int i = threadIdx.x; i < cols; i += threads)
    out[b + i] = BF(x[b + i] * scale * float(w[i]));
}
__global__ void post_norm(float* x, const BF* weight) {
  float* row = x + blockIdx.x * hidden;
  float sum = 0;
  for (int i = threadIdx.x; i < hidden; i += threads)
    sum = fmaf(row[i], row[i], sum);
  float scale = rsqrtf(block_sum(sum) / hidden + epsilon);
  for (int i = threadIdx.x; i < hidden; i += threads)
    row[i] *= scale * float(weight[i]);
}

__global__ void rotary(float* z, int gw) {
  int patch_id = blockIdx.x, h = blockIdx.y;
  int i = threadIdx.x;
  float angle = (i % 2 ? patch_id / gw : patch_id % gw) * powf(10000.f, -float(i / 2) / 32.f);
  float s, c;
  sincosf(angle, &s, &c);
  for (int j = 0; j < 2; ++j) {
    float* p = z + patch_id * 3 * qkv + j * qkv + dim * h + i * 2;
    float a = p[0], b = p[1];
    p[0] = a * c - b * s;
    p[1] = a * s + b * c;
  }
}

constexpr int max_patches = 20480;
// Share a K/V tile across 16 queries. Keep each warp's original reduction
// and online softmax order, including the per-channel FP32 scale on Q.
__global__ void image_attention(const float* z, int n, float* out) {
  constexpr int tile = 16, queries = 2;
  __shared__ float keys[tile][dim], values[tile][dim];
  int lane = threadIdx.x % 32, warp = threadIdx.x / 32, head = blockIdx.y;
  int first = (blockIdx.x * warps + warp) * queries;
  int off = head * dim + lane;
  float query[queries][4] = {}, sums[queries][4] = {}, mx[queries], den[queries] = {};
#pragma unroll
  for (int r = 0; r < queries; r++) {
    mx[r] = -INFINITY;
    if (first + r < n)
      for (int i = 0; i < 4; i++)
        query[r][i] = z[(first + r) * 3 * qkv + off + i * 32] * rsqrtf(float(dim));
  }
  for (int base = 0; base < n; base += tile) {
    for (int j = warp; j < tile; j += warps) {
      if (base + j < n) {
        auto* k = z + (base + j) * 3 * qkv + qkv + head * dim;
        for (int i = lane; i < dim; i += 32) {
          keys[j][i] = k[i];
          values[j][i] = k[qkv + i];
        }
      }
    }
    __syncthreads();
    for (int j = 0; j < min(tile, n - base); ++j) {
#pragma unroll
      for (int r = 0; r < queries; r++) {
        float dot = 0;
        for (int i = 0; i < 4; i++)
          dot = fmaf(query[r][i], keys[j][lane + 32 * i], dot);
        dot = __shfl_sync(0xffffffff, reduce(dot), 0);
        float h = fmaxf(mx[r], dot), a = expf(mx[r] - h), b = expf(dot - h);
        for (int i = 0; i < 4; i++)
          sums[r][i] = sums[r][i] * a + b * values[j][lane + 32 * i];
        mx[r] = h;
        den[r] = den[r] * a + b;
      }
    }
    __syncthreads();
  }
  for (int r = 0; r < queries; r++)
    if (first + r < n)
      for (int i = 0; i < 4; i++)
        out[(first + r) * qkv + off + i * 32] = sums[r][i] / den[r];
}
__global__ void gelu(const float* src, BF* dst, int n, bool tanh_mode) {
  int p = blockIdx.x * threads + threadIdx.x;
  if (p < n) {
    float x = src[p];
    float g = tanh_mode ? tanhf(0.79788456f * (x + 0.044715f * x * x * x)) : erff(0.70710678f * x);
    dst[p] = BF(.5f * x * (1.f + g));
  }
}

__global__ void merge_patches(const BF* in, BF* out, int gw) {
  int tile = blockIdx.x;
  int src = (tile / (gw / 2) * 2) * gw + (tile % (gw / 2)) * 2;
  for (int i = threadIdx.x; i < 4 * width; i += threads) {
    int patch_id = src + ((i / width) / 2) * gw + (i / width) % 2;
    out[tile * 4 * width + i] = in[patch_id * width + i % width];
  }
}

struct Tower {
  Arena resident;
  Shard encoder, proj;
  cublasHandle_t handle{};
  explicit Tower(const std::string& dir)
      : encoder(resident, shard_path(dir, 95), "vision_tower."),
        proj(resident, shard_path(dir, 94), "mm_projector.") {
    blas_ok(cublasCreate(&handle));
  }
  ~Tower() { cublasDestroy(handle); }
  void matmul(const BF* w, const BF* x, float* y, int n, int m, int k, bool add = false) {
    float alpha = 1, beta = add ? 1.f : 0.f;
    blas_ok(cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, m, n, k, &alpha, w, CUDA_R_16BF, k, x, CUDA_R_16BF,
                         k, &beta, y, CUDA_R_32F, m, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
  }
  Vec image(int gh, int gw, const std::vector<uint8_t>& data) {
    int n = gh * gw;
    Arena a;
    auto* rgb = a.upload(data);
    auto* in = a.alloc<BF>(size_t(n) * ff);
    auto* x = a.alloc(n * width);
    auto* z = a.alloc(size_t(n) * 3 * qkv);
    auto* tmp = a.alloc(size_t(n) * std::max(hidden / 4, qkv));
    patchify<<<(n * patch_cols + threads - 1) / threads, threads>>>(rgb, n, gw, in);
    matmul(encoder.get<BF>("patch_embed.proj.weight", {width, 3, 14, 14}), in, x, n, width, patch_cols);
    position<<<n, threads>>>(x, encoder.get<BF>("patch_embed.pos_emb.weight", {64, 64, width}), gh, gw);
    for (int l = 0; l < 27; ++l) {
      std::string b = "encoder.blocks." + std::to_string(l) + ".";
      norm_rows<<<n, threads>>>(x, encoder.get<BF>(b + "norm0.weight", {width}), in, width);
      matmul(encoder.get<BF>(b + "wqkv.weight", {3 * qkv, width}), in, z, n, 3 * qkv, width);
      rotary<<<dim3(n, vision_heads), 64>>>(z, gw);
      image_attention<<<dim3((n + 2 * warps - 1) / (2 * warps), vision_heads), threads>>>(z, n, tmp);
      cast(tmp, in, n * qkv);
      matmul(encoder.get<BF>(b + "wo.weight", {width, qkv}), in, x, n, width, qkv, true);
      norm_rows<<<n, threads>>>(x, encoder.get<BF>(b + "norm1.weight", {width}), in, width);
      matmul(encoder.get<BF>(b + "mlp.fc0.weight", {ff, width}), in, z, n, ff, width);
      gelu<<<n * ff / threads, threads>>>(z, in, n * ff, true);
      matmul(encoder.get<BF>(b + "mlp.fc1.weight", {width, ff}), in, x, n, width, ff, true);
    }
    norm_rows<<<n, threads>>>(x, encoder.get<BF>("encoder.final_layernorm.weight", {width}), in, width);
    int t = n / 4;
    // Reuse a disjoint tail of the BF16 scratch for the merged input.
    BF* merged = in + n * width;
    merge_patches<<<t, threads>>>(in, merged, gw);
    matmul(proj.get<BF>("proj.0.weight", {ff, ff}), merged, z, t, ff, ff);
    gelu<<<t * ff / threads, threads>>>(z, in, t * ff, false);
    matmul(proj.get<BF>("proj.2.weight", {hidden, ff}), in, tmp, t, hidden, ff);
    post_norm<<<t, threads>>>(tmp, proj.get<BF>("post_norm.weight", {hidden}));
    checked(cudaGetLastError());
    return read_back(tmp, t * hidden);
  }
};
} // namespace
} // namespace mirage::k31
using namespace mirage::k31;
int main(int argc, char** argv) try {
  if (argc != 2)
    throw std::invalid_argument("usage: k31_vision RAW_DIRECTORY");
  std::ios::sync_with_stdio(false);
  Tower vit(argv[1]);
  std::cout << "ready\n" << std::flush;
  std::string line;
  while (std::getline(std::cin, line) && line != "Q") {
    int gh = 0, gw = 0;
    std::istringstream header(line);
    header >> gh >> gw;
    if (gh < 2 || gw < 2 || gh > 512 || gw > 512 || gh % 2 || gw % 2 || gh * gw > max_patches)
      throw std::invalid_argument("bad vision grid");
    std::vector<uint8_t> pixels(gh * gw * patch_cols);
    if (!std::cin.read(reinterpret_cast<char*>(pixels.data()), pixels.size()))
      throw std::runtime_error("truncated image");
    try {
      auto out = vit.image(gh, gw, pixels);
      std::cout << "ok\n";
      std::cout.write(reinterpret_cast<const char*>(out.data()), out.size() * sizeof(float));
    } catch (const std::exception& e) {
      std::fprintf(stderr, "image rejected: %s\n", e.what());
      (void)cudaGetLastError();
      std::cout << "error\n";
    }
    std::cout.flush();
  }
  return 0;
} catch (const std::exception& e) {
  std::fprintf(stderr, "K3.1 vision: %s\n", e.what());
  return 1;
}
