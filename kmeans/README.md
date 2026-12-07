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

To check the serial implementation after generating the small dataset:

```sh
g++ -std=c++17 -O3 -march=native serial.cpp serial_main.cpp -o serial
./serial --check
```

The OpenMP program reads the same files and runs the same iterations. With no
`OMP_NUM_THREADS` set, it uses one thread per physical core and spreads those
threads across both sockets. Override the environment variables to sweep the
thread count.

```sh
g++ -std=c++17 -O3 -march=native -fopenmp omp.cpp omp_main.cpp -o omp
./omp --check
./omp datasets/large.bin 10
```
