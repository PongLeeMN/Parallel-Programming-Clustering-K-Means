// Build: g++ -std=c++17 -O3 -march=native -fopenmp -o omp omp.cpp omp_main.cpp
// Run:   ./omp [dataset.bin [iters]]
//        ./omp --check
#include "dataset.hpp"
#include "omp.hpp"

#include <omp.h>

#include <charconv>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <vector>

namespace {

constexpr const char *kSmallDataset = "datasets/small.bin";
constexpr int kDefaultIterations = 3;

struct Buffer {
  float *data = nullptr;
  std::size_t bytes = 0;

  explicit Buffer(std::size_t count) {
    const std::size_t align = count * sizeof(float) >= (1u << 20) ? (2u << 20) : 64u;
    bytes = count * sizeof(float);
    if (bytes % align != 0) {
      bytes += align - bytes % align;
    }
    data = static_cast<float *>(std::aligned_alloc(align, bytes));
    if (data == nullptr) {
      throw std::bad_alloc();
    }
    madvise(data, bytes, MADV_HUGEPAGE);
  }

  ~Buffer() { std::free(data); }

  Buffer(const Buffer &) = delete;
  Buffer &operator=(const Buffer &) = delete;
};

std::vector<float> seed_centroids(const Dataset &data) {
  const auto seed_coords = static_cast<std::size_t>(data.K) * static_cast<std::size_t>(data.D);
  return std::vector<float>(data.points.data(), data.points.data() + seed_coords);
}

void run_once(const float *points, std::vector<float> &centroids, std::vector<int> &labels,
              std::size_t N, int D, int K, std::vector<IterationStats> &stats) {
  std::fill(labels.begin(), labels.end(), -1);
  run_kmeans(points, centroids.data(), labels.data(), N, D, K, stats);
}

void check_edge_cases() {
  {
    const std::vector<float> points = {0, 1, 2, 10, 11, 12};
    std::vector<float> centroids = {0, 10};
    std::vector<int> labels(points.size(), -1);
    std::vector<IterationStats> stats(3);
    run_kmeans(points.data(), centroids.data(), labels.data(), points.size(), 1, 2, stats);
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
    run_kmeans(points.data(), centroids.data(), labels.data(), points.size(), 1, 2, stats);
    if (centroids[1] != 5.0f || labels != std::vector<int>(points.size(), 0)) {
      throw std::runtime_error("self-check: empty cluster was not preserved");
    }
  }
  {
    // Eight identical points, two centroids the same distance away. The fast
    // path must keep the lower index, and the unused centroid must stay put.
    std::vector<float> points(8 * 8, 0.0f);
    std::vector<float> centroids(16, 0.0f);
    centroids[0] = 1.0f;
    centroids[15] = 1.0f;
    std::vector<int> labels(8, -1);
    std::vector<IterationStats> stats(1);
    run_kmeans(points.data(), centroids.data(), labels.data(), 8, 8, 2, stats);
    if (labels != std::vector<int>(8, 0) || centroids[15] != 1.0f) {
      throw std::runtime_error("self-check: tie did not keep the lower cluster index");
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

    const int threads = configure_threads();
    const std::string path = argc == 1 || check ? kSmallDataset : argv[1];
    const Dataset data = load_dataset(path);
    const auto N = data.truth.size();

    Buffer placed(N * static_cast<std::size_t>(data.D));
    place_points(placed.data, data.points.data(), N, data.D, threads);

    std::vector<float> initial = seed_centroids(data);
    std::vector<float> centroids = initial;
    std::vector<int> labels(N, -1);
    std::vector<IterationStats> stats(static_cast<std::size_t>(iters));

    const auto start = std::chrono::steady_clock::now();
    run_kmeans(placed.data, centroids.data(), labels.data(), N, data.D, data.K, stats);
    const std::chrono::duration<double, std::milli> elapsed =
        std::chrono::steady_clock::now() - start;

    for (std::size_t i = 0; i < stats.size(); ++i) {
      std::cout << "iter=" << i << " inertia=" << stats[i].inertia
                << " changes=" << stats[i].changes << '\n';
    }
    const double flops = 3.0 * iters * static_cast<double>(N) * data.K * data.D;
    std::cout << "dataset=" << path << " N=" << N << " D=" << data.D << " K=" << data.K
              << " iters=" << iters << " seed=" << data.seed << " threads=" << threads << '\n'
              << "Tkernel=" << elapsed.count() << " ms\n"
              << "assign_GFLOP/s=" << flops / (elapsed.count() * 1.0e6) << '\n'
              << "purity=" << cluster_purity(labels, data) << '\n'
              << "label_checksum="
              << std::accumulate(labels.begin(), labels.end(), std::uint64_t{0}) << '\n';

    if (check) {
      if (labels != data.truth) {
        throw std::runtime_error("self-check: labels did not match " + path);
      }
      const std::vector<int> parallel_labels = labels;
      for (int team : {1, 7}) {
        omp_set_num_threads(team);
        std::vector<float> again = initial;
        std::vector<int> other(N, -1);
        std::vector<IterationStats> ignored(static_cast<std::size_t>(iters));
        run_once(placed.data, again, other, N, data.D, data.K, ignored);
        if (other != parallel_labels) {
          throw std::runtime_error("self-check: " + std::to_string(team) +
                                   "-thread labels did not match the parallel run");
        }
      }
      omp_set_num_threads(1);
      check_edge_cases();
      omp_set_num_threads(threads);
      check_edge_cases();
      std::cout << "self-check passed\n";
    }
  } catch (const std::exception &ex) {
    std::cerr << "Error: " << ex.what() << '\n';
    return 1;
  }
}
