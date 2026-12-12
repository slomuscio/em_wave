#include "fdtd.h"
#include "gpu.cuh"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

float maxDifference(const std::vector<float>& a, const std::vector<float>& b) {
    float maxError = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        maxError = std::max(maxError, std::abs(a[i] - b[i]));
    }
    return maxError;
}

int main(int argc, char* argv[]) {
    Simulation cpu;
    int blockX = 16;
    int blockY = 16;
    bool snapshots = false;
    bool saveBenchmark = false;

    // Usage: ./run.sh [grid_size] [steps] [block_x] [block_y] [--snapshots] [--csv]
    // Positional arguments must come before optional flags.
    try {
        int positional = 0;
        for (int a = 1; a < argc; ++a) {
            std::string arg = argv[a];
            if (arg == "--snapshots") {
                snapshots = true;
            } else if (arg == "--csv") {
                saveBenchmark = true;
            } else if (arg == "--help" || arg == "-h") {
                std::cout << "Usage: ./run.sh [grid_size] [steps] [block_x] [block_y] [--snapshots] [--csv]\n";
                return 0;
            } else if (arg.rfind("--", 0) == 0 || positional >= 4) {
                std::cerr << "Unknown argument: " << arg << '\n';
                return 1;
            } else {
                int value = std::stoi(arg);
                switch (positional) {
                    case 0:
                        if (value < 3) { std::cerr << "Grid size must be at least 3\n"; return 1; }
                        cpu.nx = cpu.ny = value;
                        cpu.ez.assign(static_cast<size_t>(value) * value, 0.0f);
                        cpu.hx.assign(static_cast<size_t>(value) * (value - 1), 0.0f);
                        cpu.hy.assign(static_cast<size_t>(value - 1) * value, 0.0f);
                        break;
                    case 1: cpu.steps = value; break;
                    case 2: blockX = value; break;
                    case 3: blockY = value; break;
                }
                ++positional;
            }
        }
    } catch (const std::exception& e) {
        std::cerr << "Invalid argument: " << e.what() << '\n';
        return 1;
    }
    if (cpu.steps < 1 || blockX < 1 || blockY < 1 ||
        static_cast<long long>(blockX) * blockY > 1024) {
        std::cerr << "Steps must be positive, and block dimensions must be positive with at most 1024 threads per block.\n";
        return 1;
    }

    std::cout << "Grid: " << cpu.nx << " x " << cpu.ny
              << ", steps: " << cpu.steps
              << ", block: " << blockX << " x " << blockY << '\n';

    if (snapshots) {
        // Remove only old snapshots, not benchmark data.
        std::filesystem::create_directories("output/snapshots");
        for (const auto& entry : std::filesystem::directory_iterator("output/snapshots")) {
            if (entry.is_regular_file() && entry.path().extension() == ".csv" &&
                entry.path().filename().string().rfind("ez_", 0) == 0) {
                std::filesystem::remove(entry.path());
            }
        }
    }

    double cpuSeconds = cpu.run(snapshots, false);
    GPUResult gpu = runGPU(cpu.nx, cpu.ny, cpu.steps, cpu.dx, cpu.dy, cpu.dt, blockX, blockY);

    double cpuMs = cpuSeconds * 1000.0;
    double speedup = cpuMs / gpu.milliseconds;
    float ezError = maxDifference(cpu.ez, gpu.ez);
    float hxError = maxDifference(cpu.hx, gpu.hx);
    float hyError = maxDifference(cpu.hy, gpu.hy);
    std::cout << "CPU computation: " << cpuMs << " ms\n";
    std::cout << "GPU computation: " << gpu.milliseconds << " ms\n";
    std::cout << "Speedup (CPU/GPU): " << speedup << "x\n";
    std::cout << "Max |Ez CPU - GPU|: " << ezError << '\n';
    std::cout << "Max |Hx CPU - GPU|: " << hxError << '\n';
    std::cout << "Max |Hy CPU - GPU|: " << hyError << '\n';
    if (snapshots) std::cout << "CPU snapshots saved in output/snapshots/\n";

    if (saveBenchmark) {
        std::filesystem::create_directories("output");
        const std::string path = "output/benchmarks.csv";
        bool needHeader = !std::filesystem::exists(path) || std::filesystem::file_size(path) == 0;
        std::ofstream file(path, std::ios::app);
        if (!file) { std::cerr << "Cannot open " << path << '\n'; return 1; }
        if (needHeader) file << "grid_size,steps,block_x,block_y,cpu_ms,gpu_ms,speedup,ez_max_error,hx_max_error,hy_max_error\n";
        file << cpu.nx << ',' << cpu.steps << ',' << blockX << ',' << blockY << ','
             << cpuMs << ',' << gpu.milliseconds << ',' << speedup << ','
             << ezError << ',' << hxError << ',' << hyError << '\n';
        std::cout << "Benchmark appended to " << path << '\n';
    }
}
