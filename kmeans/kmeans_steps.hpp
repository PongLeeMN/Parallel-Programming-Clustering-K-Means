#pragma once

#include <cstddef>
#include <limits>

namespace kmeans_detail {

struct Assignment {
  std::size_t cluster = 0;
  float distance = std::numeric_limits<float>::infinity();
};

inline Assignment closest_centroid(const float *point, const float *centroids, std::size_t dimensions, std::size_t clusters) {
  Assignment closest;
  for (std::size_t k = 0; k < clusters; ++k) {
    const auto *center = centroids + k * dimensions;
    float distance = 0.0f;
    for (std::size_t d = 0; d < dimensions; ++d) {
      const float difference = point[d] - center[d];
      distance += difference * difference;
    }

    // On a tie, keep the first centroid.
    if (distance < closest.distance) {
      closest = {k, distance};
    }
  }
  return closest;
}

inline void add_point(const float *point, double *sum, std::size_t dimensions) {
  for (std::size_t d = 0; d < dimensions; ++d) {
    sum[d] += point[d];
  }
}

inline void move_centroid(float *center, const double *sum, std::size_t dimensions, std::size_t count) {
  if (count == 0) {
    return;  // No points to average, so keep the old centroid.
  }
  const double one_over_count = 1.0 / static_cast<double>(count);
  for (std::size_t d = 0; d < dimensions; ++d) {
    center[d] = static_cast<float>(sum[d] * one_over_count);
  }
}

}  // namespace kmeans_detail
