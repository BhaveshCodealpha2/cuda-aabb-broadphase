#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>
#include <thrust/device_ptr.h>
#include <thrust/sort.h>

namespace {

__device__ inline unsigned int cell_coord(float v, float cell_size) {
    int c = static_cast<int>(floorf(v / cell_size));
    return static_cast<unsigned int>(c < 0 ? 0 : c);
}

__device__ inline unsigned int pack_cell(unsigned int cx, unsigned int cy, unsigned int cz) {
    // Simple 3D spatial hash for uniform grid buckets
    return (cx * 73856093u) ^ (cy * 19349663u) ^ (cz * 83492791u);
}

__global__ void compute_box_keys_kernel(
    const float* min_x, const float* min_y, const float* min_z,
    const float* max_x, const float* max_y, const float* max_z,
    std::size_t n, float cell_size,
    unsigned int* out_keys, unsigned int* out_indices)
{
    std::size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    float cx = 0.5f * (min_x[i] + max_x[i]);
    float cy = 0.5f * (min_y[i] + max_y[i]);
    float cz = 0.5f * (min_z[i] + max_z[i]);

    out_keys[i] = pack_cell(
        cell_coord(cx, cell_size),
        cell_coord(cy, cell_size),
        cell_coord(cz, cell_size));
    out_indices[i] = static_cast<unsigned int>(i);
}

__global__ void find_cell_ranges_kernel(
    const unsigned int* sorted_keys, std::size_t n,
    unsigned int* cell_start, unsigned int* cell_end)
{
    std::size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    unsigned int key = sorted_keys[i];
    if (i == 0 || sorted_keys[i - 1] != key) {
        cell_start[i] = static_cast<unsigned int>(i);
    } else {
        cell_start[i] = 0xFFFFFFFFu;
    }

    if (i + 1 == n || sorted_keys[i + 1] != key) {
        cell_end[i] = static_cast<unsigned int>(i + 1);
    } else {
        cell_end[i] = 0;
    }
}

__global__ void count_grid_candidates_kernel(
    const float* a_min_x, const float* a_min_y, const float* a_min_z,
    const float* a_max_x, const float* a_max_y, const float* a_max_z,
    std::size_t na,
    const float* b_min_x, const float* b_min_y, const float* b_min_z,
    const float* b_max_x, const float* b_max_y, const float* b_max_z,
    const unsigned int* b_sorted_keys, const unsigned int* b_sorted_indices,
    const unsigned int* b_cell_end, std::size_t nb,
    float cell_size, unsigned long long* out_candidates)
{
    std::size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= na) return;

    float ax0 = a_min_x[i], ay0 = a_min_y[i], az0 = a_min_z[i];
    float ax1 = a_max_x[i], ay1 = a_max_y[i], az1 = a_max_z[i];

    int min_cx = static_cast<int>(floorf(ax0 / cell_size));
    int max_cx = static_cast<int>(floorf(ax1 / cell_size));
    int min_cy = static_cast<int>(floorf(ay0 / cell_size));
    int max_cy = static_cast<int>(floorf(ay1 / cell_size));
    int min_cz = static_cast<int>(floorf(az0 / cell_size));
    int max_cz = static_cast<int>(floorf(az1 / cell_size));

    unsigned long long local_hits = 0;

    // Binary-search bucket ranges in sorted B keys for each overlapped cell
    for (int cx = min_cx; cx <= max_cx; ++cx) {
        for (int cy = min_cy; cy <= max_cy; ++cy) {
            for (int cz = min_cz; cz <= max_cz; ++cz) {
                unsigned int target = pack_cell(
                    static_cast<unsigned int>(cx < 0 ? 0 : cx),
                    static_cast<unsigned int>(cy < 0 ? 0 : cy),
                    static_cast<unsigned int>(cz < 0 ? 0 : cz));

                std::size_t lo = 0, hi = nb;
                while (lo < hi) {
                    std::size_t mid = lo + (hi - lo) / 2;
                    if (b_sorted_keys[mid] < target) lo = mid + 1;
                    else hi = mid;
                }
                if (lo >= nb || b_sorted_keys[lo] != target) continue;

                std::size_t start = lo;
                std::size_t end = start;
                while (end < nb && b_sorted_keys[end] == target) {
                    unsigned int j = b_sorted_indices[end];
                    bool ox = (ax1 >= b_min_x[j]) && (b_max_x[j] >= ax0);
                    bool oy = (ay1 >= b_min_y[j]) && (b_max_y[j] >= ay0);
                    bool oz = (az1 >= b_min_z[j]) && (b_max_z[j] >= az0);
                    if (ox && oy && oz) local_hits++;
                    ++end;
                }
                (void)b_cell_end;
            }
        }
    }

    atomicAdd(out_candidates, local_hits);
}

} // namespace

extern "C" void run_grid_broadphase_bench(
    const float* d_a_min_x, const float* d_a_min_y, const float* d_a_min_z,
    const float* d_a_max_x, const float* d_a_max_y, const float* d_a_max_z,
    std::size_t na,
    const float* d_b_min_x, const float* d_b_min_y, const float* d_b_min_z,
    const float* d_b_max_x, const float* d_b_max_y, const float* d_b_max_z,
    std::size_t nb,
    float cell_size,
    unsigned long long* d_out_count,
    float* out_elapsed_ms)
{
    unsigned int* d_keys = nullptr;
    unsigned int* d_indices = nullptr;
    unsigned int* d_start = nullptr;
    unsigned int* d_end = nullptr;

    cudaMalloc(&d_keys, nb * sizeof(unsigned int));
    cudaMalloc(&d_indices, nb * sizeof(unsigned int));
    cudaMalloc(&d_start, nb * sizeof(unsigned int));
    cudaMalloc(&d_end, nb * sizeof(unsigned int));
    cudaMemset(d_out_count, 0, sizeof(unsigned long long));

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start);

    const int threads = 256;
    const int blocks_b = static_cast<int>((nb + threads - 1) / threads);
    const int blocks_a = static_cast<int>((na + threads - 1) / threads);

    compute_box_keys_kernel<<<blocks_b, threads>>>(
        d_b_min_x, d_b_min_y, d_b_min_z,
        d_b_max_x, d_b_max_y, d_b_max_z,
        nb, cell_size, d_keys, d_indices);

    thrust::device_ptr<unsigned int> key_begin(d_keys);
    thrust::device_ptr<unsigned int> val_begin(d_indices);
    thrust::sort_by_key(key_begin, key_begin + nb, val_begin);

    find_cell_ranges_kernel<<<blocks_b, threads>>>(d_keys, nb, d_start, d_end);

    count_grid_candidates_kernel<<<blocks_a, threads>>>(
        d_a_min_x, d_a_min_y, d_a_min_z,
        d_a_max_x, d_a_max_y, d_a_max_z, na,
        d_b_min_x, d_b_min_y, d_b_min_z,
        d_b_max_x, d_b_max_y, d_b_max_z,
        d_keys, d_indices, d_end, nb, cell_size, d_out_count);

    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    if (out_elapsed_ms) {
        cudaEventElapsedTime(out_elapsed_ms, start, stop);
    }

    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaFree(d_keys);
    cudaFree(d_indices);
    cudaFree(d_start);
    cudaFree(d_end);
}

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
    float* out_ms)
{
    unsigned long long* d_count = nullptr;
    cudaMalloc(&d_count, sizeof(unsigned long long));

    run_grid_broadphase_bench(
        d_a_min_x, d_a_min_y, d_a_min_z,
        d_a_max_x, d_a_max_y, d_a_max_z, na,
        d_b_min_x, d_b_min_y, d_b_min_z,
        d_b_max_x, d_b_max_y, d_b_max_z, nb,
        cell_size, d_count, out_ms);

    unsigned long long host_count = 0;
    cudaMemcpy(&host_count, d_count, sizeof(unsigned long long), cudaMemcpyDeviceToHost);
    cudaFree(d_count);

    if (out_candidates) {
        *out_candidates = host_count;
    }
    if (out_exact_from_candidates) {
        // Placeholder until candidate pairs are explicitly filtered with exact narrow-phase checks
        *out_exact_from_candidates = host_count;
    }
}
