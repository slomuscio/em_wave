# GPU-Accelerated Electromagnetic Wave Propagation Using CUDA

This project simulates a two-dimensional electromagnetic pulse using the finite-difference time-domain (FDTD) method. It implements the TMz field updates (`Ez`, `Hx`, and `Hy`) in sequential C++ and CUDA, then compares their execution times and final field values. The CUDA version uses custom kernels and configurable thread-block dimensions.

## Requirements

- NVIDIA CUDA-capable GPU and CUDA Toolkit (`nvcc`)
- C++17-capable compiler, Bash
- Optional for plotting: Python 3, NumPy, Matplotlib
- Optional for benchmark analysis: Jupyter and pandas

## Project structure

```text
em_wave/
├── assignment_config.yaml     # Project submission configuration
├── README.md
├── analysis/
│   └── analysis.ipynb          # Benchmark analysis notebook
└── em_wave/
    ├── build.sh
    ├── run.sh
    ├── experiment_1.sh
    ├── experiment_2.sh
    ├── main.cu
    ├── cpu.cpp
    ├── fdtd.h
    ├── gpu.cu
    ├── gpu.cuh
    ├── plot_results.py
    └── output/
        └── benchmarks_example.csv     # Existing recorded benchmark data
```

**Run all the following shell commands from `em_wave/`**, unless stated otherwise.

## Build and run

From the repository root:

```bash
cd em_wave
chmod +x build.sh run.sh experiment_1.sh experiment_2.sh
./build.sh
./run.sh 512 1000 16 16
```

Run syntax:

```text
./run.sh [grid_size] [steps] [block_x] [block_y] [--csv] [--snapshots]
```

`grid_size` is the side length of a square grid, `steps` is the number of time steps, and `block_x` and `block_y` set the CUDA thread-block dimensions. Defaults are grid size 200, 300 time steps, and blocks of 16 x 16. Optional `--csv` appends one benchmark record to `output/benchmarks.csv`, while `--snapshots` saves electric-field data under `output/snapshots/`.

`run.sh` automatically invokes `build.sh` when the executable `fdtd_cuda` does not exist. After source changes, run `./build.sh` again explicitly. The terminal output reports CPU time, GPU time, speedup, and maximum absolute CPU/GPU differences for all three field components.

## Project submission configuration

The root-level `assignment_config.yaml`:

```yaml
folder: em_wave
build:
  - []
run:
  - [512, 1000, 16, 16]
```

This runs `build.sh` with no arguments, and runs `run.sh` once for a **512 x 512 grid, 1,000 steps, and 16 x 16 CUDA blocks**. This is a representative simulation run. It **does not run the entire set of experiment tests** or append to the benchmark CSV. To do that, see next section. 

## Reproducing the performance experiments

Two scripts are included. Each configuration is run three times, with 1,000 time steps, and the resulting timings are appended to `output/benchmarks.csv`.

### Experiment 1: Grid-size scaling

Test square grids of 128, 256, 512, 1024, and 2048, with a fixed CUDA block size of 16 x 16. This produces 15 benchmark records.

```bash
./experiment_1.sh
```

### Experiment 2: CUDA block-size configuration

Test a fixed 512 x 512 grid with CUDA blocks of 8 x 8, 16 x 16, 32 x 8, and 32 x 16. This produces 12 benchmark records.

```bash
./experiment_2.sh
```

Together, the scripts produce 27 benchmark records. They append to `output/benchmarks.csv`: to start a fresh run without losing prior measurements, first rename the existing file if it exists:

```bash
mv output/benchmarks.csv output/benchmarks_previous.csv
./experiment_1.sh
./experiment_2.sh
```

If `output/benchmarks.csv` does not exist, skip the `mv` command. Run `./build.sh` before the experiments when source files have changed. Use the median of each configuration's three measurements when comparing performance. The analysis notebook is in `analysis/analysis.ipynb` relative to the repository root.

## Visualizing wave propagation

```bash
./run.sh 512 700 16 16 --snapshots
python3 plot_results.py
```

The `--snapshots` option writes electric-field CSVs into `output/snapshots/` and removes older `ez_*.csv` snapshot files there. It does not delete the benchmark CSV. The plotting script generates `output/snapshots/wave_snapshots.png`.

## Implementation and timing notes

- `fdtd.h` and `cpu.cpp`: simulation parameters, staggered field arrays, and sequential FDTD updates.
- `gpu.cuh` and `gpu.cu`: global-memory CUDA field-update and point-source kernels, GPU memory management, and GPU timing.
- `main.cu`: command-line options, CPU/GPU comparisons, and optional CSV output.
- The CPU timer measures numerical updates and source injection, excluding snapshot I/O.
- CUDA events measure the GPU kernel sequence, excluding allocation, initialization, and device-to-host transfers. Reported GPU speedups are therefore computational timing comparisons, not end-to-end application speedups.
- Maximum absolute field differences check CPU/GPU agreement, not independent physical accuracy.
- Outer electric-field values are fixed at zero (perfect electric conductor boundaries), so waves reflect when they reach the grid edges.
