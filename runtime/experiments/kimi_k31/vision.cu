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

// Tile the queries. cuBLAS reuses K and V across rows without a full N*N
// score tensor. One contiguous row of logits per (head, query).
constexpr int tile = 128, max_patches = 20480;
__global__ void image_softmax(float* p, int n) {
  p += size_t(blockIdx.x) * n;
  __shared__ float mx[warps];
  float value = -INFINITY;
  for (int i = threadIdx.x; i < n; i += threads)
    value = fmaxf(value, p[i]);
  for (int d = 16; d > 0; d /= 2)
    value = fmaxf(value, __shfl_xor_sync(0xffffffffu, value, d));
  if (threadIdx.x % 32 == 0)
    mx[threadIdx.x / 32] = value;
  __syncthreads();
  for (int j = 0; j < warps; j++)
    value = fmaxf(value, mx[j]);
  float den = 0;
  for (int i = threadIdx.x; i < n; i += threads) {
    p[i] = expf(p[i] - value);
    den += p[i];
  }
  den = block_sum(den);
  for (int i = threadIdx.x; i < n; i += threads)
    p[i] /= den;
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
  void attention(const float* z, int n, float* out, float* p) {
    const float scale = 1.f / std::sqrt(float(dim)), zero = 0, one = 1;
    for (int start = 0; start < n; start += tile) {
      int rows = std::min(n - start, tile);
      blas_ok(cublasGemmStridedBatchedEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, n, rows, dim, &scale, z + qkv,
                                         CUDA_R_32F, 3 * qkv, dim, z + start * 3 * qkv, CUDA_R_32F, 3 * qkv,
                                         dim, &zero, p, CUDA_R_32F, n, rows * n, vision_heads,
                                         CUBLAS_COMPUTE_32F_PEDANTIC, CUBLAS_GEMM_DEFAULT));
      image_softmax<<<vision_heads * rows, threads>>>(p, n);
      blas_ok(cublasGemmStridedBatchedEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, dim, rows, n, &one, z + 2 * qkv,
                                         CUDA_R_32F, 3 * qkv, dim, p, CUDA_R_32F, n, rows * n, &zero,
                                         out + start * qkv, CUDA_R_32F, qkv, dim, vision_heads,
                                         CUBLAS_COMPUTE_32F_PEDANTIC, CUBLAS_GEMM_DEFAULT));
    }
  }
  Vec image(int gh, int gw, const std::vector<uint8_t>& data) {
    int n = gh * gw;
    Arena a;
    auto* rgb = a.upload(data);
    auto* prob = a.alloc(size_t(vision_heads) * std::min(tile, n) * n);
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
      attention(z, n, tmp, prob);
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
