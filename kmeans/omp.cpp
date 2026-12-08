#include "omp.hpp"

#include "kmeans_steps.hpp"

#include <algorithm>

void run_kmeans(const float *points, float *centroids, int *labels, std::size_t num_points, int num_dimensions, int num_clusters, std::vector<IterationStats> &stats) {
  const auto dimensions = static_cast<std::size_t>(num_dimensions);
  const auto clusters = static_cast<std::size_t>(num_clusters);
  const auto coordinates = clusters * dimensions;
  std::vector<std::size_t> counts(clusters);
  std::vector<double> sums(coordinates);

  for (auto &iteration : stats) {
    std::fill(counts.begin(), counts.end(), 0);
    std::fill(sums.begin(), sums.end(), 0.0);
    double inertia = 0.0;
    std::size_t changes = 0;

#pragma omp parallel reduction(+ : inertia, changes)
    {
      std::vector<std::size_t> local_counts(clusters);
      std::vector<double> local_sums(coordinates);

      // Assign points and accumulate their coordinates into private sums.
#pragma omp for schedule(static) nowait
      for (std::size_t i = 0; i < num_points; ++i) {
        const auto *point = points + i * dimensions;
        const auto closest =
            kmeans_detail::closest_centroid(point, centroids, dimensions, clusters);
        const int new_label = static_cast<int>(closest.cluster);
        if (labels[i] != new_label) {
          ++changes;
          labels[i] = new_label;
        }
        inertia += closest.distance;
        ++local_counts[closest.cluster];
        kmeans_detail::add_point(point, local_sums.data() + closest.cluster * dimensions,
                                 dimensions);
      }

      // Merge once per thread, with no locks in the point loop.
#pragma omp critical
      {
        for (std::size_t k = 0; k < clusters; ++k) {
          counts[k] += local_counts[k];
        }
        for (std::size_t j = 0; j < coordinates; ++j) {
          sums[j] += local_sums[j];
        }
      }
    }

    // Move each centroid to the average of its assigned points.
    for (std::size_t k = 0; k < clusters; ++k) {
      const auto start = k * dimensions;
      kmeans_detail::move_centroid(centroids + start, sums.data() + start, dimensions,
                                   counts[k]);
    }
    iteration = {inertia, changes};
  }
}
