// Inclusive and exclusive prefix sum (scan) on the GPU.
#include <vector>
#include "../common/utils.h"

#define BLOCK 256

// Step 1: inclusive scan inside each block, and save each block's total.
__global__ void scan_blocks(const int* in, int* out, int* totals, int n) {
    __shared__ int s[BLOCK];
    int t = threadIdx.x;
    int i = blockIdx.x * BLOCK + t;
    s[t] = (i < n) ? in[i] : 0;
    __syncthreads();
    for (int step = 1; step < BLOCK; step *= 2) {
        int left = (t >= step) ? s[t - step] : 0;
        __syncthreads();  // everyone reads first
        s[t] += left;
        __syncthreads();  // then everyone writes
    }
    if (i < n) out[i] = s[t];
    if (t == BLOCK - 1) totals[blockIdx.x] = s[t];
}

// Step 2: add the sum of all earlier blocks to every element.
__global__ void add_offsets(int* data, const int* scanned_totals, int n) {
    int i = blockIdx.x * BLOCK + threadIdx.x;
    if (i < n && blockIdx.x > 0) data[i] += scanned_totals[blockIdx.x - 1];
}

__global__ void to_exclusive(const int* inclusive, int* exclusive, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) exclusive[i] = (i == 0) ? 0 : inclusive[i - 1];
}

// Block totals are scanned with the same method (recursion).
void inclusive_scan(const int* in, int* out, int n) {
    int blocks = (n + BLOCK - 1) / BLOCK;
    int* totals;
    CUDA_CHECK(cudaMalloc(&totals, blocks * sizeof(int)));
    scan_blocks<<<blocks, BLOCK>>>(in, out, totals, n);
    if (blocks > 1) {
        inclusive_scan(totals, totals, blocks);
        add_offsets<<<blocks, BLOCK>>>(out, totals, n);
    }
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaFree(totals));
}

int main() {
    const int n = 1 << 24;
    std::vector<int> data(n), cpu_in(n), cpu_ex(n), gpu_in(n), gpu_ex(n);
    for (int i = 0; i < n; ++i) data[i] = i % 10;

    double t_cpu = cpu_ms([&] {
        int run = 0;
        for (int i = 0; i < n; ++i) { run += data[i]; cpu_in[i] = run; }
    });
    for (int i = 0; i < n; ++i) cpu_ex[i] = cpu_in[i] - data[i];

    size_t bytes = n * sizeof(int);
    int *din, *d_in, *d_ex;
    CUDA_CHECK(cudaMalloc(&din, bytes));
    CUDA_CHECK(cudaMalloc(&d_in, bytes));
    CUDA_CHECK(cudaMalloc(&d_ex, bytes));
    CUDA_CHECK(cudaMemcpy(din, data.data(), bytes, cudaMemcpyHostToDevice));

    double t_inc = gpu_ms([&] { inclusive_scan(din, d_in, n); });
    double t_exc = gpu_ms([&] {
        to_exclusive<<<(n + BLOCK - 1) / BLOCK, BLOCK>>>(d_in, d_ex, n);
    });

    CUDA_CHECK(cudaMemcpy(gpu_in.data(), d_in, bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(gpu_ex.data(), d_ex, bytes, cudaMemcpyDeviceToHost));

    bool ok = (cpu_in == gpu_in) && (cpu_ex == gpu_ex);
    print_gpu_name();
    printf("Elements        : %d\n", n);
    printf("CPU inclusive   : %.3f ms\n", t_cpu);
    printf("GPU inclusive   : %.3f ms\n", t_inc);
    printf("GPU to exclusive: %.3f ms\n", t_exc);
    printf("Result          : %s\n", ok ? "PASS" : "FAIL");

    cudaFree(din); cudaFree(d_in); cudaFree(d_ex);
    return ok ? 0 : 1;
}
