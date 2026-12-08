// Build: g++ -std=c++17 -O3 -march=native -o serial serial.cpp serial_main.cpp
// Run:   ./serial [dataset.bin [iters]]
//        ./serial --check
#include "dataset.hpp"
#include "serial.hpp"

#include <charconv>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>

namespace {

constexpr const char *kSmallDataset = "datasets/5m.bin";
constexpr int kDefaultIterations = 3;

void check_edge_cases() {
  {
    const std::vector<float> points = {0, 1, 2, 10, 11, 12};
    std::vector<float> centroids = {0, 10};
    std::vector<int> labels(points.size(), -1);
    std::vector<IterationStats> stats(3);
    run_kmeans(points, centroids, labels, points.size(), 1, 2, stats);
    if (labels != std::vector<int>{0, 0, 0, 1, 1, 1} ||
        centroids != std::vector<float>{1, 11}) {
      throw std::runtime_error("self-check: 1-D labels or centroids did not match");
    }
  }
  {
    const std::vector<float> points(4, 0.0f);
    std::vector<float> centroids = {0, 5};
    std::vector<int> labels(points.size(), -1);
    std::vector<IterationStats> stats(1);
    run_kmeans(points, centroids, labels, points.size(), 1, 2, stats);
    if (centroids[1] != 5.0f || labels != std::vector<int>(points.size(), 0)) {
      throw std::runtime_error("self-check: empty cluster was not preserved");
    }
  }
}

}  // namespace

int main(int argc, char **argv) {
  try {
    const bool check = argc > 1 && std::string(argv[1]) == "--check";
    if (argc > 3 || (check && argc != 2)) {
      std::cerr << "Usage: " << argv[0] << " [dataset.bin [iters]]\n"
                << "       " << argv[0] << " --check\n";
      return 1;
    }
    int iters = kDefaultIterations;

    if (argc == 3) {
      const auto end = argv[2] + std::strlen(argv[2]);
      const auto parsed = std::from_chars(argv[2], end, iters);
      if (parsed.ec != std::errc{} || parsed.ptr != end || iters <= 0) {
        throw std::runtime_error("iters must be a positive integer");
      }
    }

    const std::string path = argc == 1 || check ? kSmallDataset : argv[1];
    const Dataset data = load_dataset(path);
    const auto N = data.truth.size();

    // The generator puts one point from each blob in the first K rows.
    const auto seed_coords = static_cast<std::size_t>(data.K) * data.D;
    std::vector<float> centroids(data.points.data(), data.points.data() + seed_coords);
    std::vector<int> labels(N, -1);
    std::vector<IterationStats> stats(static_cast<std::size_t>(iters));
    const auto start = std::chrono::steady_clock::now();
    run_kmeans(data.points, centroids, labels, N, data.D, data.K, stats);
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
    if (check) {
      if (labels != data.truth) {
        throw std::runtime_error("self-check: labels did not match " + path);
      }
      check_edge_cases();
      std::cout << "self-check passed\n";
    }
  } catch (const std::exception &ex) {
    std::cerr << "Error: " << ex.what() << '\n';
    return 1;
  }
}
