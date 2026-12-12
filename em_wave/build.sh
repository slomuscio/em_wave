#!/usr/bin/env bash
set -e
nvcc -std=c++17 -O2 main.cu gpu.cu cpu.cpp -o fdtd_cuda
