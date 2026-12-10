// CUDA 3 experimental optimized variant (LLM generated; student must review).
// Keep existing cuda3.cu and cuda3_factor1.cu unchanged.
// Architecture: NVIDIA Volta or newer (uses __match_any_sync).
// Compile: nvcc -O3 -std=c++17 --fmad=false -arch=sm_80 \
//          cuda3_optimized.cu kmeans/serial.cpp -o cuda3_optimized
// This version is UNVALIDATED until correctness, sanitizers and profiling pass.


#include <cuda_runtime.h>
#include <iostream>
#include <vector>
#include <random>
#include <limits>
#include <cmath>
#include <cstdlib>
#include <algorithm>
#include "kmeans/dataset.hpp"
#include "kmeans/serial.hpp"
#include <string>

// Proposed initial configuration
constexpr int D = 64;
constexpr int K = 64;
constexpr int ITERATIONS = 10;

// LLM-generated: CUDA error-checking utility
#define CUDA_CHECK(call) do {                              \
    cudaError_t err = (call);                              \
    if (err != cudaSuccess) {                              \
        std::cerr << "CUDA error at "                       \
          << __FILE__ << ":" << __LINE__                    \
          << " - " << cudaGetErrorString(err)               \
          << '\n';                                          \
        std::exit(EXIT_FAILURE);                           \
    }                                                      \
} while (0)


constexpr int COARSEN = 2;

// Optimized experiment: coalesced SoA, two points/thread, and block-wide
// shared-memory centroid caching. One block loads all K*D coordinates once.
// This requires K*D*sizeof(float) bytes of dynamic shared memory.
__global__ void assignClusters(
    const float* __restrict__ points,
    const float* __restrict__ centroids,
    int* __restrict__ labels,
    int N, int D, int K
) {
    extern __shared__ float sharedCenters[];
    int t = threadIdx.x;
    int totalCoords = K * D;
    for (int idx = t; idx < totalCoords; idx += blockDim.x) {
        sharedCenters[idx] = centroids[idx];
    }
    __syncthreads();

    int base = blockIdx.x * (COARSEN * blockDim.x);
    int i0 = base + t;
    int i1 = base + blockDim.x + t;
    bool valid0 = i0 < N;
    bool valid1 = i1 < N;
    float bestDist0 = INFINITY, bestDist1 = INFINITY;
    int bestCluster0 = 0, bestCluster1 = 0;

    for (int k = 0; k < K; ++k) {
        float dist0 = 0.0f, dist1 = 0.0f;
        for (int d = 0; d < D; ++d) {
            float center = sharedCenters[k * D + d];
            if (valid0) {
                float diff = points[size_t(d) * N + i0] - center;
                dist0 += diff * diff;
            }
            if (valid1) {
                float diff = points[size_t(d) * N + i1] - center;
                dist1 += diff * diff;
            }
        }
        if (valid0 && dist0 < bestDist0) {
            bestDist0 = dist0;
            bestCluster0 = k;
        }
        if (valid1 && dist1 < bestDist1) {
            bestDist1 = dist1;
            bestCluster1 = k;
        }
    }
    if (valid0) labels[i0] = bestCluster0;
    if (valid1) labels[i1] = bestCluster1;
}

// Warp-aggregated cluster-count atomics via __match_any_sync (Volta+).
// Coordinate sums remain double-precision global atomics for reproducibility.
// This reduces count atomic traffic but does not reduce sum atomic traffic.
__global__ void accumulateClusters(
    const float* __restrict__ points,
    const int* __restrict__ labels,
    double* __restrict__ sums,
    int* __restrict__ counts,
    int N, int D
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    bool valid = i < N;
    // Every lane reaches the warp collective, including inactive tail lanes.
    int cluster = valid ? labels[i] : -1;
    unsigned int active = __activemask();
    unsigned int peers = __match_any_sync(active, cluster);
    int leaderLane = __ffs(static_cast<int>(peers)) - 1;
    if (valid && ((threadIdx.x & 31) == leaderLane)) {
        atomicAdd(&counts[cluster], __popc(peers));
    }
    if (!valid) return;
    for (int d = 0; d < D; ++d) {
        atomicAdd(
            &sums[cluster * D + d],
            static_cast<double>(points[size_t(d) * N + i])
        );
    }
}

// LLM-generated: compute new centroid averages
__global__ void updateCentroids(
    float* centroids,
    const double* sums,
    const int* counts,
    int D,
    int K
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= K * D) return;

    int cluster = idx / D;

    if (counts[cluster] > 0) {
    double reciprocal = 1.0 / static_cast<double>(counts[cluster]);

    centroids[idx] = static_cast<float>(sums[idx] * reciprocal);
    }
    // Empty cluster: keep old centroid.
}

// LLM-generated: host-side GPU K-means orchestration

void runCUDA3(
    const std::vector<float>& points,
    std::vector<float>& centroids,
    std::vector<int>& labels,
    int N,
    int D,
    int K,
    int iterations,
    int threads
) {
    float* d_points = nullptr;
    float* d_centroids = nullptr;
    double* d_sums = nullptr;
    int* d_labels = nullptr;
    int* d_counts = nullptr;

    size_t pointBytes = size_t(N) * D * sizeof(float);
    size_t centerBytes = size_t(K) * D * sizeof(float);
    size_t sumBytes = size_t(K) * D * sizeof(double);
    size_t labelBytes = size_t(N) * sizeof(int);
    size_t countBytes = size_t(K) * sizeof(int);

    CUDA_CHECK(cudaMalloc(&d_points, pointBytes));
    CUDA_CHECK(cudaMalloc(&d_centroids, centerBytes));
    CUDA_CHECK(cudaMalloc(&d_sums, sumBytes));
    CUDA_CHECK(cudaMalloc(&d_labels, labelBytes));
    CUDA_CHECK(cudaMalloc(&d_counts, countBytes));


    cudaEvent_t transferStart, transferStop;

    CUDA_CHECK(cudaEventCreate(&transferStart));
    CUDA_CHECK(cudaEventCreate(&transferStop));

    // Start timing transfers to the GPU.
    CUDA_CHECK(cudaEventRecord(transferStart));

    CUDA_CHECK(cudaMemcpy(
        d_points, points.data(), pointBytes,
        cudaMemcpyHostToDevice
    ));

    CUDA_CHECK(cudaMemcpy(
        d_centroids, centroids.data(), centerBytes,
        cudaMemcpyHostToDevice
    ));

    // Stop timing transfers.
    CUDA_CHECK(cudaEventRecord(transferStop));
    CUDA_CHECK(cudaEventSynchronize(transferStop));

    float h2dMs = 0.0f;

    CUDA_CHECK(cudaEventElapsedTime(
        &h2dMs, transferStart, transferStop
    ));

    std::cout << "Host-to-device transfer: "
            << h2dMs << " ms\n";

    CUDA_CHECK(cudaEventDestroy(transferStart));
    CUDA_CHECK(cudaEventDestroy(transferStop));


    int pointBlocks = (N + threads - 1) / threads;
    int centerBlocks = (K * D + threads - 1) / threads;
    int assignBlocks = (N + COARSEN * threads - 1) / (COARSEN * threads);

    // Entire centroid array shared per block. This implementation targets
    // the project's D=128, K=64 datasets (32 KiB shared per block).
    size_t sharedBytes = size_t(K) * D * sizeof(float);
    int device = 0, sharedLimit = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    CUDA_CHECK(cudaDeviceGetAttribute(
        &sharedLimit, cudaDevAttrMaxSharedMemoryPerBlock, device));
    if (sharedBytes > static_cast<size_t>(sharedLimit)) {
        throw std::runtime_error(
            "Centroids exceed per-block shared memory; use a smaller K/D dataset");
    }


    // Events for overall GPU computation.
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    // Separate assignment events for each iteration.
    std::vector<cudaEvent_t> assignStarts(iterations);
    std::vector<cudaEvent_t> assignStops(iterations);

    for (int i = 0; i < iterations; i++) {
        CUDA_CHECK(cudaEventCreate(&assignStarts[i]));
        CUDA_CHECK(cudaEventCreate(&assignStops[i]));
    }

    CUDA_CHECK(cudaEventRecord(start));

    for (int iteration = 0; iteration < iterations; iteration++) {

        CUDA_CHECK(cudaMemset(d_sums, 0, sumBytes));
        CUDA_CHECK(cudaMemset(d_counts, 0, countBytes));

        // Start measuring assignment.
        CUDA_CHECK(cudaEventRecord(assignStarts[iteration]));

        assignClusters<<<assignBlocks, threads, sharedBytes>>>(
            d_points, d_centroids, d_labels, N, D, K
        );
        CUDA_CHECK(cudaGetLastError());

        CUDA_CHECK(cudaEventRecord(assignStops[iteration]));

        accumulateClusters<<<pointBlocks, threads>>>(
            d_points, d_labels, d_sums, d_counts, N, D
        );
        CUDA_CHECK(cudaGetLastError());
        updateCentroids<<<centerBlocks, threads>>>(
            d_centroids, d_sums, d_counts, D, K
        );
        CUDA_CHECK(cudaGetLastError());
    }

    // Finish overall GPU computation timing.
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    // Calculate total assignment time.
    float totalAssignMs = 0.0f;

    for (int i = 0; i < iterations; i++) {
        float assignMs = 0.0f;

        CUDA_CHECK(cudaEventElapsedTime(
            &assignMs,
            assignStarts[i],
            assignStops[i]
        ));

        totalAssignMs += assignMs;
    }

    // Calculate total iterative GPU computation time.
    float kernelMs = 0.0f;

    CUDA_CHECK(cudaEventElapsedTime(
        &kernelMs, start, stop
    ));

    std::cout << "Assignment time: "
              << totalAssignMs << " ms\n";

    std::cout << "GPU computation time: "
              << kernelMs << " ms\n";

    // Destroy CUDA events.
    for (int i = 0; i < iterations; i++) {
        CUDA_CHECK(cudaEventDestroy(assignStarts[i]));
        CUDA_CHECK(cudaEventDestroy(assignStops[i]));
    }

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));

    // Copy results back to CPU.

    cudaEvent_t d2hStart, d2hStop;

    CUDA_CHECK(cudaEventCreate(&d2hStart));
    CUDA_CHECK(cudaEventCreate(&d2hStop));

    // Start timing GPU-to-CPU transfers.
    CUDA_CHECK(cudaEventRecord(d2hStart));

    CUDA_CHECK(cudaMemcpy(
        centroids.data(), d_centroids, centerBytes,
        cudaMemcpyDeviceToHost
    ));

    CUDA_CHECK(cudaMemcpy(
        labels.data(), d_labels, labelBytes,
        cudaMemcpyDeviceToHost
    ));

    // Stop timing transfers.
    CUDA_CHECK(cudaEventRecord(d2hStop));
    CUDA_CHECK(cudaEventSynchronize(d2hStop));

    float d2hMs = 0.0f;

    CUDA_CHECK(cudaEventElapsedTime(
        &d2hMs, d2hStart, d2hStop
    ));

    CUDA_CHECK(cudaEventDestroy(d2hStart));
    CUDA_CHECK(cudaEventDestroy(d2hStop));

    // Standardized benchmark measurements.
    float transferMs = h2dMs + d2hMs;
    float totalMs = transferMs + kernelMs;

    std::cout << "GPU T_transfer: "
            << transferMs << " ms\n";

    std::cout << "GPU T_kernel: "
            << kernelMs << " ms\n";

    std::cout << "GPU T_total: "
            << totalMs << " ms\n";

    // Free GPU memory.
    CUDA_CHECK(cudaFree(d_points));
    CUDA_CHECK(cudaFree(d_centroids));
    CUDA_CHECK(cudaFree(d_sums));
    CUDA_CHECK(cudaFree(d_labels));
    CUDA_CHECK(cudaFree(d_counts));
}



// LLM-generated: single-threaded reference for Pass 1
void runSerial(
    const std::vector<float>& points,
    std::vector<float>& centroids,
    std::vector<int>& labels,
    int N
) {
    for (int iteration = 0; iteration < ITERATIONS; iteration++) {
        std::vector<double> sums(K * D, 0.0f);
        std::vector<int> counts(K, 0);

        for (int i = 0; i < N; i++) {
            float bestDistance = INFINITY;
            int bestCluster = 0;

            for (int k = 0; k < K; k++) {
                float distance = 0.0f;

                for (int d = 0; d < D; d++) {
                    float diff = points[d * N + i]
                               - centroids[k * D + d];
                    distance += diff * diff;
                }

                if (distance < bestDistance) {
                    bestDistance = distance;
                    bestCluster = k;
                }
            }

            labels[i] = bestCluster;
        }

        for (int i = 0; i < N; i++) {
            int k = labels[i];
            counts[k]++;

            for (int d = 0; d < D; d++) {
                sums[k * D + d] += points[d * N + i];
            }
        }

        for (int k = 0; k < K; k++) {
            if (counts[k] > 0) {
                for (int d = 0; d < D; d++) {
                    centroids[k * D + d] =
                        sums[k * D + d] / counts[k];
                }
            }
        }
    }
}

// LLM-generated: temporary deterministic test dataset


int main(int argc, char** argv) {
    try {
        // Standard format:
        // ./cuda3 dataset.bin iterations threads

        if (argc != 4 && argc != 5) {
            std::cerr << "Usage: " << argv[0]
                      << " dataset.bin iterations threads [--benchmark]\n";
            return 1;
        }

        // Read command-line arguments.
        std::string path = argv[1];
        int iterations = std::stoi(argv[2]);
        int threads = std::stoi(argv[3]);

        bool benchmarkMode = false;

        if (argc == 5) {
            if (std::string(argv[4]) != "--benchmark") {
                throw std::runtime_error("Unknown argument");
            }
            benchmarkMode = true;
        }

        if (iterations <= 0) {
            throw std::runtime_error(
                "Iterations must be positive"
            );
        }

        if (threads < 32 || threads > 1024 ||
            threads % 32 != 0) {
            throw std::runtime_error(
                "Threads must be a multiple of 32 "
                "between 32 and 1024"
            );
        }

        // Load Mike's shared dataset (AoS layout).
        Dataset data = load_dataset(path);

        if (data.truth.size() >
            static_cast<size_t>(
                std::numeric_limits<int>::max()
            )) {
            throw std::runtime_error(
                "Dataset too large for int indexing"
            );
        }

        int N = static_cast<int>(data.truth.size());
        int dimensions = data.D;
        int clusters = data.K;

        // Initialize centroids using the first K points.
        size_t centerCount =
            size_t(clusters) * dimensions;

        std::vector<float> initial(
            data.points.begin(),
            data.points.begin() + centerCount
        );

        // Identical initial centroids for CPU and GPU.
        std::vector<float> cpuCenters = initial;
        std::vector<float> gpuCenters = initial;

        std::vector<int> cpuLabels(N, -1);
        std::vector<int> gpuLabels(N, -1);

        // Convert Mike's AoS dataset into SoA for CUDA 3.
        // AoS indexing: points[i * D + d]
        // SoA indexing: points[d * N + i]
        std::vector<float> soaPoints(data.points.size());

        for (int i = 0; i < N; i++) {
            for (int d = 0; d < dimensions; d++) {
                soaPoints[size_t(d) * N + i] =
                    data.points[
                        size_t(i) * dimensions + d
                    ];
            }
        }

        // Only verify against the serial CPU reference in normal mode.
        // --benchmark skips CPU work entirely.
        if (!benchmarkMode) {
            std::vector<IterationStats> stats(iterations);
            run_kmeans(
                data.points, cpuCenters, cpuLabels,
                N, dimensions, clusters, stats
            );
        }

        // Run CUDA 3 using the requested block size.
        runCUDA3(
            soaPoints,
            gpuCenters,
            gpuLabels,
            N,
            dimensions,
            clusters,
            iterations,
            threads
        );
        if (benchmarkMode) {
            std::cout << "BENCHMARK (CPU verification skipped)\n";
            return 0;
        }

        // Compare GPU output with CPU reference.
        int labelMismatches = 0;
        int centroidMismatches = 0;
        float maxAbsError = 0.0f;

        for (int i = 0; i < N; i++) {
            if (cpuLabels[i] != gpuLabels[i]) {

                if (labelMismatches == 0) {
                    std::cout
                        << "First differing point: " << i
                        << " CPU=" << cpuLabels[i]
                        << " GPU=" << gpuLabels[i]
                        << '\n';
                }

                labelMismatches++;
            }
        }

        for (size_t i = 0; i < centerCount; i++) {
            float a = cpuCenters[i];
            float b = gpuCenters[i];
            float error = std::fabs(a - b);

            maxAbsError = std::max(
                maxAbsError, error
            );

            if (!std::isfinite(b) ||
                error >= 1e-5f +
                         1e-5f * std::fabs(a)) {
                centroidMismatches++;
            }
        }

        // Display correctness results.
        std::cout << "Dataset: " << path << '\n';
        std::cout << "N = " << N << '\n';

        std::cout << "D = " << dimensions
                  << ", K = " << clusters << '\n';

        std::cout << "Iterations = "
                  << iterations << '\n';

        std::cout << "Threads per block = "
                  << threads << '\n';

        std::cout << "Label mismatches: "
                  << labelMismatches << '\n';

        std::cout << "Centroid mismatches: "
                  << centroidMismatches << '\n';

        std::cout << "Max centroid absolute error: "
                  << maxAbsError << '\n';

        bool passed =
            labelMismatches == 0 &&
            centroidMismatches == 0;

        std::cout
            << (passed ? "PASS" : "FAIL")
            << '\n';

        return passed ? 0 : 1;

    } catch (const std::exception& error) {
        std::cerr << "Error: "
                  << error.what() << '\n';
        return 1;
    }
}
