#pragma once

#include <cstddef>
#include <vector>

struct IterationStats {
  double inertia = 0.0;
  std::size_t changes = 0;
};

// Points and initial centroids are row-major (N * D and K * D floats).
// Labels has N entries, initially -1 for a fresh run. The number of entries
// in stats sets the iteration count; each entry is filled with that pass's stats.
void run_kmeans(const std::vector<float> &points, std::vector<float> &centroids,
                std::vector<int> &labels, std::size_t N, int D, int K,
                std::vector<IterationStats> &stats);
