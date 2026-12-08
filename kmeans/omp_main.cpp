// Build: g++ -std=c++17 -O3 -march=native -fopenmp -o omp omp.cpp omp_main.cpp
// Run:   ./omp [dataset.bin [iters]]
#include "dataset.hpp"
#include "omp.hpp"

#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <numeric>

int main(int argc, char **argv) {
  const char *path = argc > 1 ? argv[1] : "datasets/small.bin";
  const int iters = argc > 2 ? std::atoi(argv[2]) : 3;
  const Dataset data = load_dataset(path);
  const auto N = data.truth.size();

  // The generator puts one point from each blob in the first K rows.
  const auto seed_coords = static_cast<std::size_t>(data.K) * data.D;
  std::vector<float> centroids(data.points.data(), data.points.data() + seed_coords);
  std::vector<int> labels(N, -1);
  std::vector<IterationStats> stats(static_cast<std::size_t>(iters));
  const auto start = std::chrono::steady_clock::now();
  run_kmeans(data.points.data(), centroids.data(), labels.data(), N, data.D, data.K, stats);
  const std::chrono::duration<double, std::milli> elapsed =
      std::chrono::steady_clock::now() - start;

  for (std::size_t i = 0; i < stats.size(); ++i) {
    std::cout << "iter=" << i << " inertia=" << stats[i].inertia
              << " changes=" << stats[i].changes << '\n';
  }
  const double flops = 3.0 * iters * N * data.K * data.D;
  std::cout << "dataset=" << path << " N=" << N << " D=" << data.D
            << " K=" << data.K << " iters=" << iters << " seed=" << data.seed << '\n'
            << "Tkernel=" << elapsed.count() << " ms\n"
            << "assign_GFLOP/s=" << flops / (elapsed.count() * 1.0e6) << '\n'
            << "purity=" << cluster_purity(labels, data) << '\n'
            << "label_checksum="
            << std::accumulate(labels.begin(), labels.end(), std::uint64_t{0}) << '\n';
}
