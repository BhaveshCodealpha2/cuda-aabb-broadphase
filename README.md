# CUDA AABB Broad-Phase Benchmark

This is a standalone C++17 + CUDA benchmark that compares 3D Axis‑Aligned Bounding Box (AABB) overlap detection. It tests a CPU baseline, a brute‑force GPU kernel and a uniform spatial‑grid broad‑phase pass on Windows.

## Repository Layout

* `include/aabb_soa.hpp`. Structure‑of‑Arrays (SoA) AABB buffers and deterministic sparse/clustered generators

* `src/cpu_reference.cpp`. CPU ground‑truth overlap counter

* `src/naive_kernel.cu`. Brute‑force GPU overlap kernel (`launch_naive_overlap_kernel`)

* `src/grid_broadphase.cu`. Spatial‑grid keying, `thrust::sort_by_key`, cell ranges, candidate counting and parity wrapper

* `src/main.cpp`. Runner wiring CPU, naive GPU and grid checks

* `CMakeLists.txt`. Optional CMake starter ( `nvcc` build used below)

## Build & Run (Windows / MSVC + CUDA)

Built on an HP HyperX Omen 15 (RTX 5060) using Visual Studio 2026 Developer Command Prompt (`x64`) with `-Xcompiler /Zc:preprocessor` required for CUDA/Thrust headers:

```cmd
cd /d D:\cuda-aabb-broadphase
nvcc -O3 -std=c++17 -Xcompiler /Zc:preprocessor -I"D:\cuda-aabb-broadphase\include" src\main.cpp src\cpu_reference.cpp src\naive_kernel.cu src\grid_broadphase.cu -o bench\aabb_grid.exe
bench\aabb_grid.exe

## Recorded Benchmark Runs

| Dataset | CPU Reference | Naive GPU | Grid Broad-Phase | Notes |
| :--- | :--- | :--- | :--- | :--- |
| `N = 2,000` | `30` (`841.932 ms`) | `30` (`40.3925 ms`) | `24` candidates (`4.41654 ms`) | Center-cell grid missed 6 straddling overlaps vs. brute force |
| `N = 200,000` | `70274.8 ms` (prior log) | `3684` (`301.403 ms`) | `3264` candidates (`6.16086 ms`) | ~48.9x grid kernel speedup vs. naive GPU (`exact_placeholder` unverified) |
