// CUDA Version 1: basic global-memory K-Means using the group's shared dataset.
// Authorship: LLM-assisted adaptation of CUDA 1. Review and attribute in final project.
// Build from repository root:
// nvcc -std=c++17 -O3 --fmad=false -I. cuda1_shared.cu kmeans/serial.cpp -o cuda1_shared
#include <cuda_runtime.h>
#include "kmeans/dataset.hpp"
#include "kmeans/serial.hpp"
#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#define CHECK_CUDA(x) do { cudaError_t e=(x); if(e!=cudaSuccess) { \
 std::cerr << "CUDA error " << cudaGetErrorString(e) << " at line " << __LINE__ << '\n'; std::exit(1); } \
} while(0)

__global__ void assign_points(const float *points, const float *centers,
                              int *labels, int N, int D, int K) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= N) return;
  float best = INFINITY;
  int cluster = 0;
  for (int k = 0; k < K; ++k) {
    float dist = 0.0f;
    for (int d = 0; d < D; ++d) {
      float diff = points[static_cast<size_t>(d) * N + i] - centers[k * D + d];
      dist += diff * diff;
    }
    if (dist < best) { best = dist; cluster = k; }
  }
  labels[i] = cluster;
}

__global__ void accumulate_points(const float *points, const int *labels,
                                  double *sums, unsigned long long *counts,
                                  int N, int D) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= N) return;
  int k = labels[i];
  atomicAdd(&counts[k], 1ULL);
  for (int d = 0; d < D; ++d)
    atomicAdd(&sums[k * D + d], static_cast<double>(points[static_cast<size_t>(d)*N+i]));
}

__global__ void update_centers(float *centers, const double *sums,
                               const unsigned long long *counts, int D, int K) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= D * K) return;
  unsigned long long n = counts[i / D];
  if (n) {
    // Same multiplication-by-reciprocal sequence as Mike's CPU reference.
    double reciprocal = 1.0 / static_cast<double>(n);
    centers[i] = static_cast<float>(sums[i] * reciprocal);
  }
}

int main(int argc, char **argv) {
  if (argc != 4) {
    std::cerr << "Usage: ./cuda1_shared <dataset.bin> <iterations> <threads_per_block>\n";
    return 1;
  }
  try {
    Dataset dataset = load_dataset(argv[1]);
    int iterations = std::stoi(argv[2]);
    int threads = std::stoi(argv[3]);
    const size_t N = dataset.points.size() / dataset.D;
    const int D = dataset.D, K = dataset.K;
    if (iterations < 1 || threads < 32 || threads > 1024 || threads % 32 || N > INT_MAX)
      throw std::runtime_error("Invalid iterations, thread count, or N too large");
    const int n = static_cast<int>(N);
    // Mike's data is AoS (point-major). CUDA 1 uses SoA for coalesced point reads.
    // CPU preprocessing is outside the GPU timing.
    std::vector<float> soa(N * D);
    for (size_t i = 0; i < N; ++i)
      for (int d = 0; d < D; ++d)
        soa[static_cast<size_t>(d) * N + i] = dataset.points[i * D + d];
    std::vector<float> initial_centers(dataset.points.begin(),
                                       dataset.points.begin() + static_cast<size_t>(K)*D);
    std::vector<float> cpu_centers = initial_centers;
    std::vector<int> cpu_labels(N, -1);
    std::vector<IterationStats> stats(iterations);
    // Group's actual independent serial implementation, outside timed region.
    run_kmeans(dataset.points, cpu_centers, cpu_labels, N, D, K, stats);
    std::vector<float> gpu_centers = initial_centers;
    std::vector<int> gpu_labels(N, -1);
    const size_t points_bytes = N * D * sizeof(float);
    const size_t centers_bytes = static_cast<size_t>(K)*D*sizeof(float);
    const size_t labels_bytes = N*sizeof(int);
    const size_t sums_bytes = static_cast<size_t>(K)*D*sizeof(double);
    const size_t counts_bytes = static_cast<size_t>(K)*sizeof(unsigned long long);
    float *d_points=nullptr, *d_centers=nullptr;
    int *d_labels=nullptr;
    double *d_sums=nullptr;
    unsigned long long *d_counts=nullptr;
    CHECK_CUDA(cudaMalloc(&d_points,points_bytes));
    CHECK_CUDA(cudaMalloc(&d_centers,centers_bytes));
    CHECK_CUDA(cudaMalloc(&d_labels,labels_bytes));
    CHECK_CUDA(cudaMalloc(&d_sums,sums_bytes));
    CHECK_CUDA(cudaMalloc(&d_counts,counts_bytes));
    using Clock=std::chrono::steady_clock;
    auto a=Clock::now();
    CHECK_CUDA(cudaMemcpy(d_points,soa.data(),points_bytes,cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_centers,gpu_centers.data(),centers_bytes,cudaMemcpyHostToDevice));
    auto b=Clock::now();
    cudaEvent_t start, stop;
    CHECK_CUDA(cudaEventCreate(&start));
    CHECK_CUDA(cudaEventCreate(&stop));
    int blocks=(n+threads-1)/threads;
    int center_blocks=(D*K+threads-1)/threads;
    CHECK_CUDA(cudaEventRecord(start));
    for (int it=0;it<iterations;++it) {
      CHECK_CUDA(cudaMemset(d_sums,0,sums_bytes));
      CHECK_CUDA(cudaMemset(d_counts,0,counts_bytes));
      assign_points<<<blocks,threads>>>(d_points,d_centers,d_labels,n,D,K);
      CHECK_CUDA(cudaGetLastError());
      accumulate_points<<<blocks,threads>>>(d_points,d_labels,d_sums,d_counts,n,D);
      CHECK_CUDA(cudaGetLastError());
      update_centers<<<center_blocks,threads>>>(d_centers,d_sums,d_counts,D,K);
      CHECK_CUDA(cudaGetLastError());
    }
    CHECK_CUDA(cudaEventRecord(stop));
    CHECK_CUDA(cudaEventSynchronize(stop));
    float kernel_ms=0;
    CHECK_CUDA(cudaEventElapsedTime(&kernel_ms,start,stop));
    auto c=Clock::now();
    CHECK_CUDA(cudaMemcpy(gpu_centers.data(),d_centers,centers_bytes,cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(gpu_labels.data(),d_labels,labels_bytes,cudaMemcpyDeviceToHost));
    auto d=Clock::now();
    CHECK_CUDA(cudaEventDestroy(start));
    CHECK_CUDA(cudaEventDestroy(stop));
    CHECK_CUDA(cudaFree(d_points)); CHECK_CUDA(cudaFree(d_centers));
    CHECK_CUDA(cudaFree(d_labels)); CHECK_CUDA(cudaFree(d_sums)); CHECK_CUDA(cudaFree(d_counts));
    int label_errors=0, center_errors=0;
    double max_err=0;
    for(size_t i=0;i<N;++i) label_errors += (cpu_labels[i]!=gpu_labels[i]);
    for(size_t i=0;i<gpu_centers.size();++i) {
      double err=std::abs(static_cast<double>(cpu_centers[i])-gpu_centers[i]);
      max_err=std::max(max_err,err);
      if(!std::isfinite(gpu_centers[i]) || !(err < 1e-5+1e-5*std::abs(cpu_centers[i]))) ++center_errors;
    }
    double transfer_ms = std::chrono::duration<double,std::milli>(b-a).count() +
                         std::chrono::duration<double,std::milli>(d-c).count();
    std::cout << std::fixed << std::setprecision(6)
              << "CUDA 1 shared dataset: " << argv[1] << "\n"
              << "N=" << N << " D=" << D << " K=" << K << " iterations=" << iterations
              << " threads/block=" << threads << " seed=" << dataset.seed << "\n"
              << "Label mismatches: " << label_errors << "\n"
              << "Centroid mismatches: " << center_errors << "\n"
              << "Max centroid absolute error: " << max_err << "\n"
              << "GPU T_transfer: " << transfer_ms << " ms\n"
              << "GPU T_kernel: " << kernel_ms << " ms\n"
              << "GPU T_total: " << (transfer_ms+kernel_ms) << " ms\n"
              << (label_errors==0 && center_errors==0?"PASS":"FAIL") << "\n";
    return label_errors==0 && center_errors==0 ? 0 : 2;
  } catch (const std::exception &e) {
    std::cerr << "Error: " << e.what() << '\n'; return 1;
  }
}

