#include "aabb_soa.hpp"

#include <chrono>
#include <cstdint>

struct CpuOverlapResult {
    std::uint64_t overlaps = 0;
    double elapsed_ms = 0.0;
};

inline bool aabb_overlap_1d(float min_a, float max_a, float min_b, float max_b) noexcept {
    return (max_a >= min_b) && (max_b >= min_a);
}

CpuOverlapResult count_overlaps_cpu(const AabbSoA& a, const AabbSoA& b) {
    const auto start = std::chrono::steady_clock::now();
    std::uint64_t count = 0;

    const std::size_t na = a.size();
    const std::size_t nb = b.size();

    for (std::size_t i = 0; i < na; ++i) {
        const float ax0 = a.min_x[i], ay0 = a.min_y[i], az0 = a.min_z[i];
        const float ax1 = a.max_x[i], ay1 = a.max_y[i], az1 = a.max_z[i];
        for (std::size_t j = 0; j < nb; ++j) {
            if (aabb_overlap_1d(ax0, ax1, b.min_x[j], b.max_x[j]) &&
                aabb_overlap_1d(ay0, ay1, b.min_y[j], b.max_y[j]) &&
                aabb_overlap_1d(az0, az1, b.min_z[j], b.max_z[j])) {
                ++count;
            }
        }
    }

    const auto end = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(end - start).count();
    return {count, ms};
}
