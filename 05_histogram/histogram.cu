// Histogram with atomics: global atomics vs a private histogram per block.
#include <vector>
#include "../common/utils.h"

#define BINS 256
#define BLOCK 256
#define PER_THREAD 64

// Every thread updates the same global bins.
__global__ void hist_global(const unsigned char* in, unsigned int* hist, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) atomicAdd(&hist[in[i]], 1u);
}

// Each block counts in shared memory first, then adds to global bins once.
__global__ void hist_local(const unsigned char* in, unsigned int* hist, int n) {
    __shared__ unsigned int local[BINS];
    int t = threadIdx.x;
    if (t < BINS) local[t] = 0;
    __syncthreads();
    int start = blockIdx.x * BLOCK * PER_THREAD;
    for (int k = 0; k < PER_THREAD; ++k) {
        int i = start + k * BLOCK + t;
        if (i < n) atomicAdd(&local[in[i]], 1u);
    }
    __syncthreads();
    if (t < BINS) atomicAdd(&hist[t], local[t]);
}

int main() {
    const int n = 1 << 24;
    std::vector<unsigned char> data(n);
    unsigned int x = 12345;
    for (int i = 0; i < n; ++i) { x = x * 1103515245u + 12345u; data[i] = (x >> 16) & 255; }

    std::vector<unsigned int> cpu(BINS, 0), g1(BINS), g2(BINS);
    double t_cpu = cpu_ms([&] { for (int i = 0; i < n; ++i) cpu[data[i]]++; });

    unsigned char* din;
    unsigned int* dh;
    const size_t hbytes = BINS * sizeof(unsigned int);
    CUDA_CHECK(cudaMalloc(&din, n));
    CUDA_CHECK(cudaMalloc(&dh, hbytes));
    CUDA_CHECK(cudaMemcpy(din, data.data(), n, cudaMemcpyHostToDevice));

    double t_global = gpu_ms([&] {
        CUDA_CHECK(cudaMemset(dh, 0, hbytes));
        hist_global<<<(n + BLOCK - 1) / BLOCK, BLOCK>>>(din, dh, n);
    });
    CUDA_CHECK(cudaMemcpy(g1.data(), dh, hbytes, cudaMemcpyDeviceToHost));

    const int per_block = BLOCK * PER_THREAD;
    double t_local = gpu_ms([&] {
        CUDA_CHECK(cudaMemset(dh, 0, hbytes));
        hist_local<<<(n + per_block - 1) / per_block, BLOCK>>>(din, dh, n);
    });
    CUDA_CHECK(cudaMemcpy(g2.data(), dh, hbytes, cudaMemcpyDeviceToHost));

    bool ok = (cpu == g1) && (cpu == g2);
    print_gpu_name();
    printf("Elements        : %d, bins: %d\n", n, BINS);
    printf("CPU             : %.3f ms\n", t_cpu);
    printf("GPU global      : %.3f ms\n", t_global);
    printf("GPU local+merge : %.3f ms\n", t_local);
    printf("Result          : %s\n", ok ? "PASS" : "FAIL");

    cudaFree(din); cudaFree(dh);
    return ok ? 0 : 1;
}
