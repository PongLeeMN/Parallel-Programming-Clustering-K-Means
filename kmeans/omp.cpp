// Multicore Lloyd k-means.
//
// Assignment is the whole cost: every point is compared with every centroid.
// Each thread owns a contiguous chunk of points (static split, no load
// imbalance) and keeps a private centroid accumulator, so threads never
// contend on the sums. After the chunk is done, the private sums are added
// once and the centroids are replaced by their means. An empty cluster keeps
// its previous centroid. Equal distances keep the lower cluster index.
//
// The distance itself is squared Euclidean, evaluated four points at a time
// with AVX2 and FMA. Differences are accumulated directly, which stays
// accurate when coordinates are large. Centroid sums still use float64.

#include "omp.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <immintrin.h>
#include <omp.h>
#include <vector>

#if !defined(__AVX2__) || !defined(__FMA__)
#error "Build omp.cpp with -march=native (this machine needs AVX2 and FMA)."
#endif

namespace {

constexpr int kBlock = 4;
constexpr std::size_t kCacheLine = 64;

std::size_t pad_to_line(std::size_t count, std::size_t element_bytes) {
  const std::size_t per_line = kCacheLine / element_bytes;
  return (count + per_line - 1) / per_line * per_line;
}

float squared_distance(const float *point, const float *centroid, int D) {
  float dist = 0.0f;
  for (int d = 0; d < D; ++d) {
    const float diff = point[d] - centroid[d];
    dist += diff * diff;
  }
  return dist;
}

float hsum(const __m256 v) {
  const __m128 lo = _mm256_castps256_ps128(v);
  const __m128 hi = _mm256_extractf128_ps(v, 1);
  __m128 s = _mm_add_ps(lo, hi);
  s = _mm_add_ps(s, _mm_movehl_ps(s, s));
  s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
  return _mm_cvtss_f32(s);
}

// Squared distance from one centroid to four points. D is a multiple of 8.
// Four independent accumulators fit in registers; eight spilled and ran slower.
__attribute__((always_inline)) inline void distance_block(const float *centroid,
                                                         const float *const points[kBlock], int D,
                                                         float out[kBlock]) {
  __m256 acc0 = _mm256_setzero_ps();
  __m256 acc1 = _mm256_setzero_ps();
  __m256 acc2 = _mm256_setzero_ps();
  __m256 acc3 = _mm256_setzero_ps();

  for (int d = 0; d < D; d += 8) {
    const __m256 c = _mm256_loadu_ps(centroid + d);
    const __m256 diff0 = _mm256_sub_ps(_mm256_loadu_ps(points[0] + d), c);
    const __m256 diff1 = _mm256_sub_ps(_mm256_loadu_ps(points[1] + d), c);
    const __m256 diff2 = _mm256_sub_ps(_mm256_loadu_ps(points[2] + d), c);
    const __m256 diff3 = _mm256_sub_ps(_mm256_loadu_ps(points[3] + d), c);
    acc0 = _mm256_fmadd_ps(diff0, diff0, acc0);
    acc1 = _mm256_fmadd_ps(diff1, diff1, acc1);
    acc2 = _mm256_fmadd_ps(diff2, diff2, acc2);
    acc3 = _mm256_fmadd_ps(diff3, diff3, acc3);
  }

  out[0] = hsum(acc0);
  out[1] = hsum(acc1);
  out[2] = hsum(acc2);
  out[3] = hsum(acc3);
}

void accumulate_point(double *sum, const float *point, int D) {
  int d = 0;
  for (; d + 4 <= D; d += 4) {
    const __m128 values = _mm_loadu_ps(point + d);
    const __m256d widened = _mm256_cvtps_pd(values);
    const __m256d total = _mm256_add_pd(_mm256_loadu_pd(sum + d), widened);
    _mm256_storeu_pd(sum + d, total);
  }
  for (; d < D; ++d) {
    sum[d] += static_cast<double>(point[d]);
  }
}

struct LocalAccum {
  double inertia = 0.0;
  std::size_t changes = 0;
};

void commit_assignment(int best_k, float best_dist, std::size_t index, int D,
                       const float *points, int *labels, double *sums,
                       std::size_t *counts, LocalAccum &local) {
  if (labels[index] != best_k) {
    labels[index] = best_k;
    ++local.changes;
  }
  local.inertia += static_cast<double>(best_dist);
  ++counts[best_k];
  accumulate_point(sums + static_cast<std::size_t>(best_k) * static_cast<std::size_t>(D),
                   points + index * static_cast<std::size_t>(D), D);
}

// One point against every centroid. Used when D is not a multiple of 8, and for
// the leftover points in a thread's chunk.
void assign_one(std::size_t index, const float *points, const float *centroids,
                     int *labels, int D, int K, double *sums, std::size_t *counts,
                     LocalAccum &local) {
  const float *point = points + index * static_cast<std::size_t>(D);
  int best_k = 0;
  float best_dist = squared_distance(point, centroids, D);
  for (int k = 1; k < K; ++k) {
    const float dist =
        squared_distance(point, centroids + static_cast<std::size_t>(k) * static_cast<std::size_t>(D),
                         D);
    if (dist < best_dist) {
      best_dist = dist;
      best_k = k;
    }
  }
  commit_assignment(best_k, best_dist, index, D, points, labels, sums, counts, local);
}

void assign_block(std::size_t index, const float *points, const float *centroids,
                  int *labels, int D, int K, double *sums, std::size_t *counts,
                  LocalAccum &local) {
  const float *rows[kBlock];
  for (int b = 0; b < kBlock; ++b) {
    rows[b] = points + (index + static_cast<std::size_t>(b)) * static_cast<std::size_t>(D);
  }

  int best_k[kBlock] = {};
  float best_dist[kBlock];
  distance_block(centroids, rows, D, best_dist);

  for (int k = 1; k < K; ++k) {
    float dist[kBlock];
    distance_block(centroids + static_cast<std::size_t>(k) * static_cast<std::size_t>(D), rows, D,
                   dist);
    for (int b = 0; b < kBlock; ++b) {
      if (dist[b] < best_dist[b]) {
        best_dist[b] = dist[b];
        best_k[b] = k;
      }
    }
  }

  for (int b = 0; b < kBlock; ++b) {
    commit_assignment(best_k[b], best_dist[b], index + static_cast<std::size_t>(b), D, points,
                      labels, sums, counts, local);
  }
}

void assign_range(std::size_t begin, std::size_t end, const float *points,
                  const float *centroids, int *labels, int D, int K, bool fast,
                  double *sums, std::size_t *counts, LocalAccum &local) {
  std::size_t index = begin;
  if (fast) {
    for (; index + static_cast<std::size_t>(kBlock) <= end; index += kBlock) {
      assign_block(index, points, centroids, labels, D, K, sums, counts, local);
    }
  }
  for (; index < end; ++index) {
    assign_one(index, points, centroids, labels, D, K, sums, counts, local);
  }
}

int count_physical_cores() {
  std::FILE *cpuinfo = std::fopen("/proc/cpuinfo", "r");
  if (cpuinfo == nullptr) {
    return 0;
  }
  int physical_id = -1;
  int core_id = -1;
  int count = 0;
  bool seen[64][64] = {};
  bool overflow = false;
  char line[256];
  auto flush = [&]() {
    if (physical_id < 0 || core_id < 0) {
      physical_id = -1;
      core_id = -1;
      return;
    }
    if (physical_id < 64 && core_id < 64) {
      if (!seen[physical_id][core_id]) {
        seen[physical_id][core_id] = true;
        ++count;
      }
    } else {
      overflow = true;
    }
    physical_id = -1;
    core_id = -1;
  };
  while (std::fgets(line, sizeof(line), cpuinfo) != nullptr) {
    if (line[0] == '\n') {
      flush();
    } else if (std::strncmp(line, "physical id", 11) == 0) {
      physical_id = std::atoi(std::strchr(line, ':') + 1);
    } else if (std::strncmp(line, "core id", 7) == 0) {
      core_id = std::atoi(std::strchr(line, ':') + 1);
    }
  }
  flush();
  std::fclose(cpuinfo);
  return overflow ? 0 : count;
}

}  // namespace

void thread_range(std::size_t n, int thread, int threads, std::size_t &begin,
                  std::size_t &end) {
  const auto T = static_cast<std::size_t>(threads);
  const auto t = static_cast<std::size_t>(thread);
  const std::size_t chunk = n / T;
  const std::size_t extra = n % T;
  if (t < extra) {
    begin = t * (chunk + 1);
    end = begin + chunk + 1;
  } else {
    begin = extra * (chunk + 1) + (t - extra) * chunk;
    end = begin + chunk;
  }
}

int configure_threads() {
  static bool ready = false;
  if (!ready) {
    const bool user_chose_threads = std::getenv("OMP_NUM_THREADS") != nullptr;
    if (std::getenv("OMP_PROC_BIND") == nullptr) {
      setenv("OMP_PROC_BIND", "spread", 0);
    }
    if (std::getenv("OMP_PLACES") == nullptr) {
      setenv("OMP_PLACES", "cores", 0);
    }
    if (std::getenv("OMP_WAIT_POLICY") == nullptr) {
      setenv("OMP_WAIT_POLICY", "active", 0);
    }
    omp_set_dynamic(0);
    if (!user_chose_threads) {
      const int cores = count_physical_cores();
      if (cores > 0) {
        omp_set_num_threads(cores);
      }
    }
    ready = true;
  }
  return std::max(1, omp_get_max_threads());
}

void place_points(float *dst, const float *src, std::size_t N, int D, int threads) {
  const int team = threads > 0 ? threads : configure_threads();
#pragma omp parallel num_threads(team)
  {
    std::size_t begin = 0;
    std::size_t end = 0;
    thread_range(N, omp_get_thread_num(), team, begin, end);
    if (begin < end) {
      std::memcpy(dst + begin * static_cast<std::size_t>(D),
                  src + begin * static_cast<std::size_t>(D),
                  (end - begin) * static_cast<std::size_t>(D) * sizeof(float));
    }
  }
}

void run_kmeans(const float *points, float *centroids, int *labels, std::size_t N, int D, int K,
                std::vector<IterationStats> &stats) {
  const int team = configure_threads();
  const bool fast = D >= 8 && D % 8 == 0;
  const std::size_t width = static_cast<std::size_t>(D);
  const std::size_t sum_stride =
      pad_to_line(static_cast<std::size_t>(K) * width, sizeof(double));
  const std::size_t count_stride = pad_to_line(static_cast<std::size_t>(K), sizeof(std::size_t));

  std::vector<double> sums(static_cast<std::size_t>(team) * sum_stride);
  std::vector<std::size_t> counts(static_cast<std::size_t>(team) * count_stride);
  std::vector<double> reduced(static_cast<std::size_t>(K) * width);
  std::vector<LocalAccum> locals(static_cast<std::size_t>(team));

#pragma omp parallel num_threads(team)
  {
    const int thread = omp_get_thread_num();
    double *my_sums = sums.data() + static_cast<std::size_t>(thread) * sum_stride;
    std::size_t *my_counts = counts.data() + static_cast<std::size_t>(thread) * count_stride;
    std::size_t begin = 0;
    std::size_t end = 0;
    thread_range(N, thread, team, begin, end);

    for (std::size_t iter = 0; iter < stats.size(); ++iter) {
      std::fill(my_sums, my_sums + static_cast<std::size_t>(K) * width, 0.0);
      std::fill(my_counts, my_counts + K, 0);
      LocalAccum local;
      assign_range(begin, end, points, centroids, labels, D, K, fast, my_sums, my_counts, local);
      locals[static_cast<std::size_t>(thread)] = local;
#pragma omp barrier
#pragma omp for schedule(static)
      for (int k = 0; k < K; ++k) {
        std::size_t count = 0;
        double *row = reduced.data() + static_cast<std::size_t>(k) * width;
        std::fill(row, row + width, 0.0);
        for (int t = 0; t < team; ++t) {
          count += counts[static_cast<std::size_t>(t) * count_stride + static_cast<std::size_t>(k)];
          const double *part = sums.data() + static_cast<std::size_t>(t) * sum_stride +
                               static_cast<std::size_t>(k) * width;
          for (std::size_t d = 0; d < width; ++d) {
            row[d] += part[d];
          }
        }
        if (count == 0) {
          continue;
        }
        const double inv = 1.0 / static_cast<double>(count);
        float *centroid = centroids + static_cast<std::size_t>(k) * width;
        for (std::size_t d = 0; d < width; ++d) {
          centroid[d] = static_cast<float>(row[d] * inv);
        }
      }
#pragma omp single
      {
        IterationStats combined;
        for (int t = 0; t < team; ++t) {
          combined.inertia += locals[static_cast<std::size_t>(t)].inertia;
          combined.changes += locals[static_cast<std::size_t>(t)].changes;
        }
        stats[iter] = combined;
      }
    }
  }
}
