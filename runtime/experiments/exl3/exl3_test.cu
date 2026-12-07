/*
 * Mirage Native EXL3 SM121 (GB10 Blackwell) CUDA Kernel Verification (`exl3_test.cu`)
 *
 * Compiles on DGX Spark GB10 with:
 *   nvcc -O3 -std=c++20 -arch=sm_121 exl3_test.cu -o exl3_test_cuda
 *
 * Verifies GPU `launch_exl3_linear_cuda` matches CPU `exl3_linear_host` within < 1e-4
 * across all three EXL3 codebooks (MUL1, MCG, 3INST) and bitrates (2.0, 2.5, 3.0, 4.0 bpw).
 */

#include "exl3_core.cuh"

#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

using namespace mirage::exl3;

#define CUDA_OK(call)                                                                     \
    do {                                                                                  \
        cudaError_t err__ = (call);                                                       \
        if (err__ != cudaSuccess) {                                                       \
            std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,            \
                         cudaGetErrorString(err__));                                      \
            return 1;                                                                     \
        }                                                                                 \
    } while (0)

int main() {
    const int N = 256, K = 256, M = 4;
    std::mt19937 rng(20261207);
    std::normal_distribution<float> dist(0.0f, 0.04f);
    std::vector<float> W(static_cast<size_t>(N) * K);
    std::vector<float> X(static_cast<size_t>(M) * K);
    for (float& w : W) w = dist(rng);
    for (float& x : X) x = dist(rng);

    float *d_X = nullptr, *d_X_rot = nullptr, *d_Y_rot = nullptr, *d_Y = nullptr;
    float *d_suh = nullptr, *d_svh = nullptr;
    CUDA_OK(cudaMalloc(&d_X, X.size() * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_X_rot, X.size() * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_Y_rot, static_cast<size_t>(M) * N * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_Y, static_cast<size_t>(M) * N * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_suh, K * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_svh, N * sizeof(float)));
    CUDA_OK(cudaMemcpy(d_X, X.data(), X.size() * sizeof(float), cudaMemcpyHostToDevice));

    int fails = 0;
    for (CodebookKind cb : {CodebookKind::MUL1, CodebookKind::MCG, CodebookKind::THREE_INST}) {
        for (int bpw_x2 : {4, 5, 6, 8}) {
            Exl3Linear q = quantize_matrix_exl3(W.data(), N, K, bpw_x2, cb, 0xA11CEu + bpw_x2, 32);
            std::vector<float> Y_cpu(static_cast<size_t>(M) * N, 0.0f);
            exl3_linear_host(q, X.data(), M, Y_cpu.data());

            uint16_t* d_trellis = nullptr;
            CUDA_OK(cudaMalloc(&d_trellis, q.trellis.size() * sizeof(uint16_t)));
            CUDA_OK(cudaMemcpy(d_trellis, q.trellis.data(), q.trellis.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
            CUDA_OK(cudaMemcpy(d_suh, q.suh.data(), K * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_OK(cudaMemcpy(d_svh, q.svh.data(), N * sizeof(float), cudaMemcpyHostToDevice));

            CUDA_OK(launch_exl3_linear_cuda(
                d_trellis, d_suh, d_svh, d_X, d_X_rot, d_Y_rot, d_Y, M, N, K, bpw_x2, cb
            ));
            CUDA_OK(cudaDeviceSynchronize());

            std::vector<float> Y_gpu(static_cast<size_t>(M) * N, 0.0f);
            CUDA_OK(cudaMemcpy(Y_gpu.data(), d_Y, Y_gpu.size() * sizeof(float), cudaMemcpyDeviceToHost));
            CUDA_OK(cudaFree(d_trellis));

            float max_diff = 0.0f;
            for (size_t i = 0; i < Y_cpu.size(); ++i) {
                max_diff = std::max(max_diff, std::fabs(Y_cpu[i] - Y_gpu[i]));
            }
            bool ok = max_diff < 1e-4f;
            std::printf("%s: sm_121 CUDA %s %.1f bpw max_diff=%.2e\n",
                        ok ? "PASS" : "FAIL", codebook_name(cb), bpw_x2 * 0.5, max_diff);
            if (!ok) ++fails;
        }
    }

    cudaFree(d_X);
    cudaFree(d_X_rot);
    cudaFree(d_Y_rot);
    cudaFree(d_Y);
    cudaFree(d_suh);
    cudaFree(d_svh);
    return fails == 0 ? 0 : 1;
}
