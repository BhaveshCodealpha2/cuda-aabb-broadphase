#pragma once
#include <cstddef>
#include <random>
#include <vector>

struct AabbSoA {
std::vector<float> min_x, min_y, min_z;
std::vector<float> max_x, max_y, max_z;

std::size_t size() const noexcept { return min_x.size(); }
void resize(std::size_t n) {
    min_x.resize(n); min_y.resize(n); min_z.resize(n);
    max_x.resize(n); max_y.resize(n); max_z.resize(n);
}
};

inline AabbSoA generate_aabbs(std::size_t n, bool clustered, unsigned seed = 42) {
AabbSoA boxes;
boxes.resize(n);
std::mt19937 rng(seed);
std::uniform_real_distribution<float> space_dist(0.0f, 1000.0f);
std::uniform_real_distribution<float> size_dist(0.5f, 4.0f);
std::uniform_int_distribution<int> cluster_dist(0, 255);
std::normal_distribution<float> jitter(0.0f, 2.5f);

for (std::size_t i = 0; i < n; ++i) {
    float cx = 0.0f, cy = 0.0f, cz = 0.0f;
    if (!clustered) {
        cx = space_dist(rng); cy = space_dist(rng); cz = space_dist(rng);
    } else {
        int c = cluster_dist(rng);
        cx = static_cast<float>(c & 15) * 64.0f + jitter(rng);
        cy = static_cast<float>(c >> 4) * 64.0f + jitter(rng);
        cz = static_cast<float>(c % 16) * 64.0f + jitter(rng);
    }
    float hx = size_dist(rng) * 0.5f;
    float hy = size_dist(rng) * 0.5f;
    float hz = size_dist(rng) * 0.5f;
    boxes.min_x[i] = cx - hx; boxes.max_x[i] = cx + hx;
    boxes.min_y[i] = cy - hy; boxes.max_y[i] = cy + hy;
    boxes.min_z[i] = cz - hz; boxes.max_z[i] = cz + hz;
}
return boxes;
}
