// c[i] = a[i] + b[i] : your first CUDA kernel, compared with the CPU.
#include <vector>
#include "../common/utils.h"

__global__ void add_kernel(const float* a, const float* b, float* c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;  // unique index per thread
    if (i < n) c[i] = a[i] + b[i];
}

int main() {
    const int n = 1 << 24;  // about 16.7 million
    std::vector<float> a(n), b(n), cpu(n), gpu(n);
    for (int i = 0; i < n; ++i) { a[i] = float(i % 100); b[i] = float(i % 7); }

    double t_cpu = cpu_ms([&] { for (int i = 0; i < n; ++i) cpu[i] = a[i] + b[i]; });

    float *da, *db, *dc;
    size_t bytes = n * sizeof(float);
    CUDA_CHECK(cudaMalloc(&da, bytes));
    CUDA_CHECK(cudaMalloc(&db, bytes));
    CUDA_CHECK(cudaMalloc(&dc, bytes));

    double t_copy = cpu_ms([&] {
        CUDA_CHECK(cudaMemcpy(da, a.data(), bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(db, b.data(), bytes, cudaMemcpyHostToDevice));
    });

    const int block = 256;
    const int grid = (n + block - 1) / block;  // round up
    double t_gpu = gpu_ms([&] { add_kernel<<<grid, block>>>(da, db, dc, n); });

    CUDA_CHECK(cudaMemcpy(gpu.data(), dc, bytes, cudaMemcpyDeviceToHost));

    bool ok = (cpu == gpu);
    print_gpu_name();
    printf("Elements        : %d\n", n);
    printf("CPU add         : %.3f ms\n", t_cpu);
    printf("GPU kernel      : %.3f ms\n", t_gpu);
    printf("Copy to GPU     : %.3f ms\n", t_copy);
    printf("Result          : %s\n", ok ? "PASS" : "FAIL");

    cudaFree(da); cudaFree(db); cudaFree(dc);
    return ok ? 0 : 1;
}
