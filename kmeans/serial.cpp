#include "serial.hpp"

#include "kmeans_steps.hpp"

#include <algorithm>

void run_kmeans(const std::vector<float> &points, std::vector<float> &centroids, std::vector<int> &labels, std::size_t num_points, int num_dimensions, int num_clusters, std::vector<IterationStats> &stats) {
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
      const auto closest = kmeans_detail::closest_centroid(points.data() + i * dimensions, centroids.data(), dimensions, clusters);
      const int new_label = static_cast<int>(closest.cluster);
      if (labels[i] != new_label) {
        ++iteration.changes;
        labels[i] = new_label;
      }
      iteration.inertia += closest.distance;
    }

    // Step 2: Move each centroid to the average of its assigned points.
    std::fill(counts.begin(), counts.end(), 0);
    std::fill(sums.begin(), sums.end(), 0.0);
    for (std::size_t i = 0; i < num_points; ++i) {
      const auto k = static_cast<std::size_t>(labels[i]);
      ++counts[k];
      kmeans_detail::add_point(points.data() + i * dimensions, sums.data() + k * dimensions, dimensions);
    }

    for (std::size_t k = 0; k < clusters; ++k) {
      const auto start = k * dimensions;
      kmeans_detail::move_centroid(centroids.data() + start, sums.data() + start, dimensions, counts[k]);
    }
  }
}

