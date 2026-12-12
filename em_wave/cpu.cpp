#include "fdtd.h"

#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>

namespace {
constexpr float EPS0 = 8.8541878128e-12f;  // const \eps_0
constexpr float MU0 = 1.2566370614e-6f;  // const \mu_0
constexpr float C0 = 299792458.0f;  // speed of light c
}

Simulation::Simulation()
    : dt(0.99f / (C0 * std::sqrt(1.0f / (dx * dx) + 1.0f / (dy * dy)))),
      ez(nx * ny, 0.0f),
      hx(nx * (ny - 1), 0.0f),  // staggered grid
      hy((nx - 1) * ny, 0.0f) {}  // staggered grid

void Simulation::updateH() {
    for (int j = 0; j < ny - 1; ++j) {
        for (int i = 0; i < nx; ++i) {
            hx[j * nx + i] -= (dt / (MU0 * dy)) * (ez[(j + 1) * nx + i] - ez[j * nx + i]);
        }
    }

    for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx - 1; ++i) {
            hy[j * (nx - 1) + i] += (dt / (MU0 * dx)) * (ez[j * nx + i + 1] - ez[j * nx + i]);
        }
    }
}

void Simulation::updateE() {
    // setting outer Ez values to zero (for PEC boundaries)
    for (int j = 1; j < ny - 1; ++j) {
        for (int i = 1; i < nx - 1; ++i) {
            float dHyDx = (hy[j * (nx - 1) + i] - hy[j * (nx - 1) + i - 1]) / dx;
            float dHxDy = (hx[j * nx + i] - hx[(j - 1) * nx + i]) / dy;
            ez[j * nx + i] += (dt / EPS0) * (dHyDx - dHxDy);
        }
    }
}

void Simulation::addSource(int step) {
    const float center = 40.0f;
    const float width = 12.0f;
    float pulse = std::exp(-0.5f * std::pow((step - center) / width, 2.0f));
    ez[(ny / 2) * nx + nx / 2] += pulse;
}

void Simulation::saveEz(int step) const {
    std::filesystem::create_directories("output/snapshots");
    std::ofstream file("output/snapshots/ez_" + std::to_string(step) + ".csv");
    file << std::setprecision(8);
    for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
            if (i > 0) file << ',';
            file << ez[j * nx + i];
        }
        file << '\n';
    }
}

double Simulation::run(bool saveSnapshots, bool verbose) {
    using Clock = std::chrono::steady_clock;
    double computeSeconds = 0.0;

    if (saveSnapshots) saveEz(0);

    for (int step = 1; step <= steps; ++step) {
        // timing doesnt include writitng to csvs
        const auto start = Clock::now();
        updateH();
        updateE();
        addSource(step);
        const auto stop = Clock::now();
        computeSeconds += std::chrono::duration<double>(stop - start).count();

        if (saveSnapshots && (step % 40 == 0 || step == steps)) {
            saveEz(step);
            if (verbose)
                std::cout << "Saved step " << step << "/" << steps << '\n';
        }
    }
    return computeSeconds;
}
