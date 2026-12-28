#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>

__global__ void count_overlaps_naive_kernel(
    const float* a_min_x, const float* a_min_y, const float* a_min_z,
    const float* a_max_x, const float* a_max_y, const float* a_max_z,
    std::size_t na,
    const float* b_min_x, const float* b_min_y, const float* b_min_z,
    const float* b_max_x, const float* b_max_y, const float* b_max_z,
    std::size_t nb,
    unsigned long long* out_count)
{
    std::size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= na) return;

    float ax0 = a_min_x[i], ay0 = a_min_y[i], az0 = a_min_z[i];
    float ax1 = a_max_x[i], ay1 = a_max_y[i], az1 = a_max_z[i];

    unsigned long long local_count = 0;
    for (std::size_t j = 0; j < nb; ++j) {
        bool ox = (ax1 >= b_min_x[j]) && (b_max_x[j] >= ax0);
        bool oy = (ay1 >= b_min_y[j]) && (b_max_y[j] >= ay0);
        bool oz = (az1 >= b_min_z[j]) && (b_max_z[j] >= az0);
        if (ox && oy && oz) local_count++;
    }
    atomicAdd(out_count, local_count);
}

extern "C" void launch_naive_overlap_kernel(
    const float* a_min_x, const float* a_min_y, const float* a_min_z,
    const float* a_max_x, const float* a_max_y, const float* a_max_z,
    std::size_t na,
    const float* b_min_x, const float* b_min_y, const float* b_min_z,
    const float* b_max_x, const float* b_max_y, const float* b_max_z,
    std::size_t nb,
    unsigned long long* out_count,
    cudaEvent_t start, cudaEvent_t stop)
{
    int threads = 256;
    int blocks = static_cast<int>((na + threads - 1) / threads);
    cudaEventRecord(start);
    count_overlaps_naive_kernel<<<blocks, threads>>>(
        a_min_x, a_min_y, a_min_z, a_max_x, a_max_y, a_max_z, na,
        b_min_x, b_min_y, b_min_z, b_max_x, b_max_y, b_max_z, nb,
        out_count);
    cudaEventRecord(stop);
}
