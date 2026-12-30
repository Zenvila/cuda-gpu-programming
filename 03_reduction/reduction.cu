// Parallel sum: every block adds its values, repeat until one value is left.
#include <utility>
#include <vector>
#include "../common/utils.h"

#define BLOCK 256

__global__ void reduce_kernel(const long long* in, long long* out, int n) {
    __shared__ long long s[BLOCK];
    int i = blockIdx.x * BLOCK + threadIdx.x;
    s[threadIdx.x] = (i < n) ? in[i] : 0;
    __syncthreads();
    // Tree sum: 256 -> 128 -> 64 -> ... -> 1
    for (int half = BLOCK / 2; half > 0; half /= 2) {
        if (threadIdx.x < half) s[threadIdx.x] += s[threadIdx.x + half];
        __syncthreads();
    }
    if (threadIdx.x == 0) out[blockIdx.x] = s[0];
}

int main() {
    const int n = 1 << 24;
    std::vector<long long> data(n);
    for (int i = 0; i < n; ++i) data[i] = i % 10;

    long long cpu = 0;
    double t_cpu = cpu_ms([&] { for (int i = 0; i < n; ++i) cpu += data[i]; });

    const int blocks = (n + BLOCK - 1) / BLOCK;
    long long *din, *tmp1, *tmp2;
    CUDA_CHECK(cudaMalloc(&din, n * sizeof(long long)));
    CUDA_CHECK(cudaMalloc(&tmp1, blocks * sizeof(long long)));
    CUDA_CHECK(cudaMalloc(&tmp2, blocks * sizeof(long long)));
    CUDA_CHECK(cudaMemcpy(din, data.data(), n * sizeof(long long), cudaMemcpyHostToDevice));

    long long* last = nullptr;
    double t_gpu = gpu_ms([&] {
        const long long* src = din;
        long long *dst = tmp1, *other = tmp2;
        int len = n;
        do {
            int grid = (len + BLOCK - 1) / BLOCK;
            reduce_kernel<<<grid, BLOCK>>>(src, dst, len);
            src = dst;
            last = dst;
            std::swap(dst, other);
            len = grid;
        } while (len > 1);
    });

    long long gpu = 0;
    CUDA_CHECK(cudaMemcpy(&gpu, last, sizeof(long long), cudaMemcpyDeviceToHost));

    bool ok = (cpu == gpu);
    print_gpu_name();
    printf("Elements        : %d\n", n);
    printf("CPU sum         : %lld  (%.3f ms)\n", cpu, t_cpu);
    printf("GPU sum         : %lld  (%.3f ms)\n", gpu, t_gpu);
    printf("Result          : %s\n", ok ? "PASS" : "FAIL");

    cudaFree(din); cudaFree(tmp1); cudaFree(tmp2);
    return ok ? 0 : 1;
}
