#include "gpu.cuh"

#include <cmath>
#include <cuda_runtime.h>
#include <iostream>
#include <cstdlib>

namespace {
constexpr float EPS0 = 8.8541878128e-12f;
constexpr float MU0 = 1.2566370614e-6f;

// One thread handles one (i,j) grid location, updating both H fields
// wherever each staggered field exists.
__global__ void updateHKernel(float* hx, float* hy, const float* ez,
                              int nx, int ny, float chx, float chy) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= nx || j >= ny) return;

    if (j < ny - 1) {
        int h = j * nx + i;
        hx[h] -= chx * (ez[(j + 1) * nx + i] - ez[j * nx + i]);
    }
    if (i < nx - 1) {
        int h = j * (nx - 1) + i;
        hy[h] += chy * (ez[j * nx + i + 1] - ez[j * nx + i]);
    }
}

__global__ void updateEKernel(float* ez, const float* hx, const float* hy,
                              int nx, int ny, float dx, float dy, float ce) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    // Leaving outer nodes untouched enforces Ez=0 (PEC boundaries).
    if (i <= 0 || j <= 0 || i >= nx - 1 || j >= ny - 1) return;

    float dHyDx = (hy[j * (nx - 1) + i] - hy[j * (nx - 1) + i - 1]) / dx;
    float dHxDy = (hx[j * nx + i] - hx[(j - 1) * nx + i]) / dy;
    ez[j * nx + i] += ce * (dHyDx - dHxDy);
}

__global__ void addSourceKernel(float* ez, int centerIndex, float pulse) {
    // Launch a single thread so only the center Ez sample is modified.
    ez[centerIndex] += pulse;
}

void check(cudaError_t result, const char* action) {
    if (result != cudaSuccess) {
        std::cerr << action << ": " << cudaGetErrorString(result) << '\n';
        std::exit(EXIT_FAILURE);
    }
}
} // namespace

GPUResult runGPU(int nx, int ny, int steps, float dx, float dy, float dt, int blockX, int blockY) {
    GPUResult result;
    result.ez.resize(nx * ny);
    result.hx.resize(nx * (ny - 1));
    result.hy.resize((nx - 1) * ny);

    float *d_ez, *d_hx, *d_hy;
    check(cudaMalloc(reinterpret_cast<void**>(&d_ez), result.ez.size() * sizeof(float)), "cudaMalloc Ez");
    check(cudaMalloc(reinterpret_cast<void**>(&d_hx), result.hx.size() * sizeof(float)), "cudaMalloc Hx");
    check(cudaMalloc(reinterpret_cast<void**>(&d_hy), result.hy.size() * sizeof(float)), "cudaMalloc Hy");
    check(cudaMemset(d_ez, 0, result.ez.size() * sizeof(float)), "cudaMemset Ez");
    check(cudaMemset(d_hx, 0, result.hx.size() * sizeof(float)), "cudaMemset Hx");
    check(cudaMemset(d_hy, 0, result.hy.size() * sizeof(float)), "cudaMemset Hy");

    dim3 block(blockX, blockY);
    dim3 grid((nx + block.x - 1) / block.x,
              (ny + block.y - 1) / block.y);

    cudaEvent_t start, stop;
    check(cudaEventCreate(&start), "cudaEventCreate start");
    check(cudaEventCreate(&stop), "cudaEventCreate stop");
    check(cudaEventRecord(start), "cudaEventRecord start");

    // Same update sequence as the CPU: H -> E -> source.
    for (int step = 1; step <= steps; ++step) {
        updateHKernel<<<grid, block>>>(d_hx, d_hy, d_ez, nx, ny,
                                        dt / (MU0 * dy), dt / (MU0 * dx));
        updateEKernel<<<grid, block>>>(d_ez, d_hx, d_hy, nx, ny, dx, dy, dt / EPS0);

        float normalizedTime = (step - 40.0f) / 12.0f;
        float pulse = std::exp(-0.5f * normalizedTime * normalizedTime);
        addSourceKernel<<<1, 1>>>(d_ez, (ny / 2) * nx + nx / 2, pulse);
    }

    check(cudaGetLastError(), "CUDA kernel launch");
    check(cudaEventRecord(stop), "cudaEventRecord stop");
    check(cudaEventSynchronize(stop), "CUDA kernel execution");
    check(cudaEventElapsedTime(&result.milliseconds, start, stop), "CUDA timing");

    // Copy results back only after the timer has stopped.
    check(cudaMemcpy(result.ez.data(), d_ez, result.ez.size() * sizeof(float), cudaMemcpyDeviceToHost), "copy Ez");
    check(cudaMemcpy(result.hx.data(), d_hx, result.hx.size() * sizeof(float), cudaMemcpyDeviceToHost), "copy Hx");
    check(cudaMemcpy(result.hy.data(), d_hy, result.hy.size() * sizeof(float), cudaMemcpyDeviceToHost), "copy Hy");

    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaFree(d_ez);
    cudaFree(d_hx);
    cudaFree(d_hy);
    return result;
}
