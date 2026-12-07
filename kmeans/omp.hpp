#pragma once

#include "serial.hpp"

#include <cstddef>
#include <vector>

// Same Lloyd iteration as serial run_kmeans, parallelized across cores.
// points is row-major N * D. For a large array, call place_points first so
// each core's static chunk sits on its own memory node.
void place_points(float *dst, const float *src, std::size_t N, int D, int threads);

int configure_threads();

// Pointer overload of the serial entry point. Iterations only; no allocation
// and no file I/O. `points` should be the buffer filled by place_points.
void run_kmeans(const float *points, float *centroids, int *labels, std::size_t N, int D,
                int K, std::vector<IterationStats> &stats);

// Contiguous [begin, end) chunk for one thread. The same split is used for
// placement and for the assignment loop.
void thread_range(std::size_t n, int thread, int threads, std::size_t &begin,
                  std::size_t &end);
