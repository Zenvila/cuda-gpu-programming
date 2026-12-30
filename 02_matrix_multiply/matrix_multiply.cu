// C = A * B : naive kernel vs tiled kernel that uses shared memory.
#include <vector>
#include "../common/utils.h"

#define TILE 16

__global__ void mm_naive(const float* A, const float* B, float* C, int n) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n || col >= n) return;
    float sum = 0.0f;
    for (int k = 0; k < n; ++k) sum += A[row * n + k] * B[k * n + col];
    C[row * n + col] = sum;
}

__global__ void mm_tiled(const float* A, const float* B, float* C, int n) {
    __shared__ float As[TILE][TILE];
    __shared__ float Bs[TILE][TILE];
    int tx = threadIdx.x, ty = threadIdx.y;
    int row = blockIdx.y * TILE + ty;
    int col = blockIdx.x * TILE + tx;
    float sum = 0.0f;

    for (int t = 0; t < (n + TILE - 1) / TILE; ++t) {
        int ak = t * TILE + tx;  // column of A
        int bk = t * TILE + ty;  // row of B
        As[ty][tx] = (row < n && ak < n) ? A[row * n + ak] : 0.0f;
        Bs[ty][tx] = (bk < n && col < n) ? B[bk * n + col] : 0.0f;
        __syncthreads();  // wait until both tiles are loaded
        for (int k = 0; k < TILE; ++k) sum += As[ty][k] * Bs[k][tx];
        __syncthreads();  // wait before the tiles are overwritten
    }
    if (row < n && col < n) C[row * n + col] = sum;
}

int main() {
    const int n = 2048;
    const size_t count = size_t(n) * n, bytes = count * sizeof(float);
    std::vector<float> A(count), B(count), naive(count), tiled(count);
    for (size_t i = 0; i < count; ++i) { A[i] = float(i % 4); B[i] = float(i % 3); }

    float *dA, *dB, *dC;
    CUDA_CHECK(cudaMalloc(&dA, bytes));
    CUDA_CHECK(cudaMalloc(&dB, bytes));
    CUDA_CHECK(cudaMalloc(&dC, bytes));
    CUDA_CHECK(cudaMemcpy(dA, A.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dB, B.data(), bytes, cudaMemcpyHostToDevice));

    dim3 block(TILE, TILE);
    dim3 grid((n + TILE - 1) / TILE, (n + TILE - 1) / TILE);

    double t_naive = gpu_ms([&] { mm_naive<<<grid, block>>>(dA, dB, dC, n); });
    CUDA_CHECK(cudaMemcpy(naive.data(), dC, bytes, cudaMemcpyDeviceToHost));
    double t_tiled = gpu_ms([&] { mm_tiled<<<grid, block>>>(dA, dB, dC, n); });
    CUDA_CHECK(cudaMemcpy(tiled.data(), dC, bytes, cudaMemcpyDeviceToHost));

    // Check 64 sample cells against the CPU (a full CPU multiply is very slow).
    bool ok = (naive == tiled);
    for (int s = 0; s < 64; ++s) {
        int row = (s * 131) % n, col = (s * 977) % n;
        float sum = 0.0f;
        for (int k = 0; k < n; ++k) sum += A[size_t(row) * n + k] * B[size_t(k) * n + col];
        if (sum != tiled[size_t(row) * n + col]) ok = false;
    }

    print_gpu_name();
    printf("Matrix size     : %d x %d\n", n, n);
    printf("GPU naive       : %.3f ms\n", t_naive);
    printf("GPU tiled       : %.3f ms\n", t_tiled);
    printf("Naive / tiled   : %.2fx\n", t_naive / t_tiled);
    printf("Result          : %s\n", ok ? "PASS" : "FAIL");

    cudaFree(dA); cudaFree(dB); cudaFree(dC);
    return ok ? 0 : 1;
}
