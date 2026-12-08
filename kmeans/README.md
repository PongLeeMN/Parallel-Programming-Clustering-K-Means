# K-means test datasets

From the project directory, compile once and run the generator:

```sh
g++ -std=c++17 -O3 generate_dataset.cpp -o generate_dataset
./generate_dataset small
./generate_dataset all
```

With no argument, the generator writes `datasets/small.bin` (256 points,
64 dimensions, 64 clusters). Pass a preset name to generate a single benchmark
dataset, or use `all` to generate the six benchmark files (~3.60 GB total):

- `64k`: `datasets/64k.bin` (65,536 points)
- `128k`: `datasets/128k.bin` (131,072 points)
- `256k`: `datasets/256k.bin` (262,144 points)
- `512k`: `datasets/512k.bin` (524,288 points)
- `1m` (also `large`): `datasets/large.bin` (1,000,000 points)
- `5m`: `datasets/5m.bin` (5,000,000 points)

The benchmark presets all use 128 dimensions and 64 clusters, so only the
point count changes. All datasets use seed 42. Point `i` belongs to cluster
`i % K`, so use the first `K` points as initial centroids in both C++ and CUDA.
The generated files and executables are ignored by Git.

The binary layout is little-endian: 8-byte magic `KMDS0001`, `uint64 N`,
`int32 D`, `int32 K`, `uint32 seed`, `uint32 reserved` (zero), then `N * D`
row-major `float32` coordinates and `N` ground-truth `int32` labels.

To check the serial implementation after generating the `5m` dataset:

```sh
g++ -std=c++17 -O3 -march=native serial.cpp serial_main.cpp -o serial
./serial --check
```

The OpenMP program uses the same distance and centroid update as the serial
implementation. It assigns points in parallel and reduces the per-thread
cluster sums and counts. Use `OMP_NUM_THREADS` to set the thread count;
otherwise the OpenMP runtime chooses it. The program expects a valid dataset
and a positive iteration count. It defaults to `datasets/small.bin` and three
iterations.

```sh
g++ -std=c++17 -O3 -march=native -fopenmp omp.cpp omp_main.cpp -o omp
./omp
OMP_NUM_THREADS=4 ./omp datasets/large.bin 10
```

## Benchmark and plots

With all seven dataset files present, run `python3 benchmark.py` on a Linux
host with at least 128 logical CPUs available to the process, GCC, and
Matplotlib. The script builds both implementations with `-O3 -march=native`
and runs three trials of three iterations per dataset and configuration.
OpenMP uses 1, 2, 4, 8, 16, 32, 64, and 128 threads, bound to cores with
`OMP_PROC_BIND=spread`. Avoid other CPU-intensive jobs during the sweep.

The `benchmark_results/` directory contains:

- `serial-runtime.png`: median serial kernel time for every dataset.
- `openmp-scaling.png`: median OpenMP kernel time and speedup relative to
  the serial median for the same dataset.
- `trials.csv`, `summary.csv`, and `environment.txt`: individual timings,
  median and range by configuration, and the build and host settings.

The kernel timer includes assignment and centroid updates but not dataset
loading or label validation. `small` uses 64 dimensions; the other datasets
use 128. Use `--output PATH` to save a new sweep separately, or
`--iterations` and `--repeats` to change the workload.
