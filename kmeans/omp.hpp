#pragma once

#include "serial.hpp"

// OpenMP overload of serial run_kmeans. The same row-major layout and
// iteration stats apply. D and K are positive.
void run_kmeans(const float *points, float *centroids, int *labels, std::size_t N, int D,
                int K, std::vector<IterationStats> &stats);
