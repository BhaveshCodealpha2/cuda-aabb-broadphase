#include "aabb_soa.hpp"
#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>
#include <iostream>

struct CpuOverlapResult {
    std::uint64_t overlaps;
    double elapsed_ms;
};
CpuOverlapResult count_overlaps_cpu(const AabbSoA& a, const AabbSoA& b);

extern "C" void launch_naive_overlap_kernel(
    const float* a_min_x, const float* a_min_y, const float* a_min_z,
    const float* a_max_x, const float* a_max_y, const float* a_max_z,
    std::size_t na,
    const float* b_min_x, const float* b_min_y, const float* b_min_z,
    const float* b_max_x, const float* b_max_y, const float* b_max_z,
    std::size_t nb,
    unsigned long long* out_count,
    cudaEvent_t start, cudaEvent_t stop);

extern "C" void run_grid_parity_check(
    const float* d_a_min_x, const float* d_a_min_y, const float* d_a_min_z,
    const float* d_a_max_x, const float* d_a_max_y, const float* d_a_max_z,
    std::size_t na,
    const float* d_b_min_x, const float* d_b_min_y, const float* d_b_min_z,
    const float* d_b_max_x, const float* d_b_max_y, const float* d_b_max_z,
    std::size_t nb,
    float cell_size,
    unsigned long long* out_candidates,
    unsigned long long* out_exact_from_candidates,
    float* out_ms);

int main() {
    const std::size_t N = 20000;
    const float cell_size = 8.0f;

    auto a = generate_aabbs(N, false, 1);
    auto b = generate_aabbs(N, false, 2);

    if (N <= 20000) {
        auto cpu = count_overlaps_cpu(a, b);
        std::cout << "CPU overlaps: " << cpu.overlaps << " (" << cpu.elapsed_ms << " ms)\n";
    }

    float *da_min_x, *da_min_y, *da_min_z, *da_max_x, *da_max_y, *da_max_z;
    float *db_min_x, *db_min_y, *db_min_z, *db_max_x, *db_max_y, *db_max_z;
    unsigned long long* d_count;
    std::size_t bytes = N * sizeof(float);

    cudaMalloc(&da_min_x, bytes);
    cudaMalloc(&da_min_y, bytes);
    cudaMalloc(&da_min_z, bytes);
    cudaMalloc(&da_max_x, bytes);
    cudaMalloc(&da_max_y, bytes);
    cudaMalloc(&da_max_z, bytes);

    cudaMalloc(&db_min_x, bytes);
    cudaMalloc(&db_min_y, bytes);
    cudaMalloc(&db_min_z, bytes);
    cudaMalloc(&db_max_x, bytes);
    cudaMalloc(&db_max_y, bytes);
    cudaMalloc(&db_max_z, bytes);
    cudaMalloc(&d_count, sizeof(unsigned long long));

    cudaMemcpy(da_min_x, a.min_x.data(), bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(da_min_y, a.min_y.data(), bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(da_min_z, a.min_z.data(), bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(da_max_x, a.max_x.data(), bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(da_max_y, a.max_y.data(), bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(da_max_z, a.max_z.data(), bytes, cudaMemcpyHostToDevice);

    cudaMemcpy(db_min_x, b.min_x.data(), bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(db_min_y, b.min_y.data(), bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(db_min_z, b.min_z.data(), bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(db_max_x, b.max_x.data(), bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(db_max_y, b.max_y.data(), bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(db_max_z, b.max_z.data(), bytes, cudaMemcpyHostToDevice);
    cudaMemset(d_count, 0, sizeof(unsigned long long));

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    launch_naive_overlap_kernel(
        da_min_x, da_min_y, da_min_z, da_max_x, da_max_y, da_max_z, N,
        db_min_x, db_min_y, db_min_z, db_max_x, db_max_y, db_max_z, N,
        d_count, start, stop);
    cudaEventSynchronize(stop);

    float gpu_ms = 0.0f;
    cudaEventElapsedTime(&gpu_ms, start, stop);

    unsigned long long h_count = 0;
    cudaMemcpy(&h_count, d_count, sizeof(unsigned long long), cudaMemcpyDeviceToHost);
    std::cout << "GPU overlaps: " << h_count << " (" << gpu_ms << " ms)\n";

    unsigned long long grid_candidates = 0;
    unsigned long long grid_exact_placeholder = 0;
    float grid_ms = 0.0f;

    run_grid_parity_check(
        da_min_x, da_min_y, da_min_z,
        da_max_x, da_max_y, da_max_z, N,
        db_min_x, db_min_y, db_min_z,
        db_max_x, db_max_y, db_max_z, N,
        cell_size,
        &grid_candidates,
        &grid_exact_placeholder,
        &grid_ms);

    std::cout << "Grid candidates: " << grid_candidates
              << " | exact_placeholder: " << grid_exact_placeholder
              << " | time_ms: " << grid_ms << std::endl;

    cudaFree(da_min_x);
    cudaFree(da_min_y);
    cudaFree(da_min_z);
    cudaFree(da_max_x);
    cudaFree(da_max_y);
    cudaFree(da_max_z);
    cudaFree(db_min_x);
    cudaFree(db_min_y);
    cudaFree(db_min_z);
    cudaFree(db_max_x);
    cudaFree(db_max_y);
    cudaFree(db_max_z);
    cudaFree(d_count);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    return 0;
}
