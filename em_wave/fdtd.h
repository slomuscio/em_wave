#ifndef FDTD_H
#define FDTD_H

#include <vector>

struct Simulation {
    int nx = 200;
    int ny = 200;
    int steps = 300;
    float dx = 0.001f;
    float dy = 0.001f;

    float dt;
    std::vector<float> ez;
    std::vector<float> hx;
    std::vector<float> hy;

    Simulation();
    void updateH();
    void updateE();
    void addSource(int step);
    void saveEz(int step) const;

    double run(bool saveSnapshots = true, bool verbose = true);
};

#endif
