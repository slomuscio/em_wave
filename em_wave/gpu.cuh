#ifndef GPU_CUH
#define GPU_CUH

#include <vector>

struct GPUResult {
    std::vector<float> ez, hx, hy;
    float milliseconds = 0.0f;
};

GPUResult runGPU(int nx, int ny, int steps, float dx, float dy, float dt, int blockX, int blockY);

#endif
