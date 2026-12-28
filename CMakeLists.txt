cmake_minimum_required(VERSION 3.24)
project(cuda_aabb_broadphase LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

include_directories(include)

add_executable(aabb_bench src/main.cpp)
set_target_properties(aabb_bench PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
