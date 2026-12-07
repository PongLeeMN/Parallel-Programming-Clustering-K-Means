#include "serial.hpp"

#include <algorithm>
#include <limits>

void run_kmeans(const std::vector<float> &points, std::vector<float> &centroids,
                std::vector<int> &labels, std::size_t num_points,
                int num_dimensions, int num_clusters,
                std::vector<IterationStats> &stats) {
  const auto dimensions = static_cast<std::size_t>(num_dimensions);
  const auto clusters = static_cast<std::size_t>(num_clusters);

  // There is one count per cluster and one sum per cluster coordinate.
  std::vector<std::size_t> counts(clusters);
  std::vector<double> sums(clusters * dimensions);

  // The caller chooses how many times to repeat the two steps.
  for (auto &iteration : stats) {
    iteration = IterationStats{};

    // Step 1: Assign each point to the closest centroid.
    for (std::size_t i = 0; i < num_points; ++i) {
      // The coordinates are stored in one long vector. Point i starts here.
      const auto point_start = i * dimensions;
      std::size_t closest_cluster = 0;
      float closest_distance = std::numeric_limits<float>::infinity();

      for (std::size_t k = 0; k < clusters; ++k) {
        const auto center_start = k * dimensions;
        float distance_squared = 0.0f;
        for (std::size_t d = 0; d < dimensions; ++d) {
          const float difference = points[point_start + d] - centroids[center_start + d];
          distance_squared += difference * difference;
        }

        // Squared distances give the same winner. On a tie, keep the first.
        if (distance_squared < closest_distance) {
          closest_distance = distance_squared;
          closest_cluster = k;
        }
      }

      const int new_label = static_cast<int>(closest_cluster);
      if (labels[i] != new_label) {
        ++iteration.changes;
        labels[i] = new_label;
      }
      iteration.inertia += closest_distance;
    }

    // Step 2: Move each centroid to the average of its assigned points.
    std::fill(counts.begin(), counts.end(), 0);
    std::fill(sums.begin(), sums.end(), 0.0);
    for (std::size_t i = 0; i < num_points; ++i) {
      const auto k = static_cast<std::size_t>(labels[i]);
      ++counts[k];
      for (std::size_t d = 0; d < dimensions; ++d) {
        sums[k * dimensions + d] += points[i * dimensions + d];
      }
    }

    for (std::size_t k = 0; k < clusters; ++k) {
      if (counts[k] == 0) {
        continue;  // No points to average, so keep the old centroid.
      }
      // Multiplying by 1 / count divides each coordinate sum by the count.
      const double one_over_count = 1.0 / static_cast<double>(counts[k]);
      for (std::size_t d = 0; d < dimensions; ++d) {
        const auto index = k * dimensions + d;
        centroids[index] = static_cast<float>(sums[index] * one_over_count);
      }
    }
  }
}

