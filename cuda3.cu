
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
constexpr int THREADS = 256;

// LLM-generated: CUDA error-checking utility
#define CUDA_CHECK(call) do {                              \
    cudaError_t err = (call);                              \
    if (err != cudaSuccess) {                              \
        std::cerr << "CUDA error: "                         \
                  << cudaGetErrorString(err) << '\n';       \
        std::exit(EXIT_FAILURE);                           \
    }                                                      \
} while (0)


constexpr int COARSEN = 2;

// LLM-generated with student review:
// Coarsened nearest-centroid assignment.
// Each thread processes up to 2 points.
__global__ void assignClusters(
    const float* points,
    const float* centroids,
    int* labels,
    int N,
    int D,
    int K
) {
    int t = threadIdx.x;

    // Each block handles 2 * blockDim.x points.
    int base = blockIdx.x * (COARSEN * blockDim.x);

    int i0 = base + t;
    int i1 = base + blockDim.x + t;

    float bestDist0 = INFINITY;
    float bestDist1 = INFINITY;

    int bestCluster0 = 0;
    int bestCluster1 = 0;

    // Compare both points against all K centroids.
    for (int k = 0; k < K; k++) {

        float dist0 = 0.0f;
        float dist1 = 0.0f;

        for (int d = 0; d < D; d++) {

            // Load this centroid coordinate once.
            float center = centroids[k * D + d];

            if (i0 < N) {
                float diff0 = points[d * N + i0] - center;
                dist0 += diff0 * diff0;
            }

            if (i1 < N) {
                float diff1 = points[d * N + i1] - center;
                dist1 += diff1 * diff1;
            }
        }

        if (i0 < N && dist0 < bestDist0) {
            bestDist0 = dist0;
            bestCluster0 = k;
        }

        if (i1 < N && dist1 < bestDist1) {
            bestDist1 = dist1;
            bestCluster1 = k;
        }
    }

    if (i0 < N) {
        labels[i0] = bestCluster0;
    }

    if (i1 < N) {
        labels[i1] = bestCluster1;
    }
}


// LLM-generated: accumulate coordinates and cluster counts
__global__ void accumulateClusters(
    const float* points,
    const int* labels,
    double* sums,
    int* counts,
    int N,
    int D
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= N) return;

    int cluster = labels[i];

    atomicAdd(&counts[cluster], 1);

    for (int d = 0; d < D; d++) {
        atomicAdd(
            &sums[cluster * D + d],
            static_cast<double>(points[d * N + i])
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
    int iterations
) {
    float *d_points = nullptr;
    float *d_centroids = nullptr;
    double *d_sums = nullptr;
    int *d_labels = nullptr;
    int *d_counts = nullptr;

    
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

    CUDA_CHECK(cudaMemcpy(
        d_points, points.data(), pointBytes,
        cudaMemcpyHostToDevice
    ));

    CUDA_CHECK(cudaMemcpy(
        d_centroids, centroids.data(), centerBytes,
        cudaMemcpyHostToDevice
    ));

    int pointBlocks = (N + THREADS - 1) / THREADS;
    int centerBlocks = (K * D + THREADS - 1) / THREADS;
    int assignBlocks = (N + COARSEN * THREADS - 1) / (COARSEN * THREADS);

    cudaEvent_t start, stop;

    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    CUDA_CHECK(cudaEventRecord(start));

    for (int iteration = 0; iteration < iterations; iteration++) {

        CUDA_CHECK(cudaMemset(d_sums, 0, sumBytes));
        CUDA_CHECK(cudaMemset(d_counts, 0, countBytes));

        assignClusters<<<assignBlocks, THREADS>>>(
            d_points, d_centroids, d_labels, N, D, K
        );
        CUDA_CHECK(cudaGetLastError());

        accumulateClusters<<<pointBlocks, THREADS>>>(
            d_points, d_labels, d_sums, d_counts, N, D
        );
        CUDA_CHECK(cudaGetLastError());

        updateCentroids<<<centerBlocks, THREADS>>>(
            d_centroids, d_sums, d_counts, D, K
        );
        CUDA_CHECK(cudaGetLastError());
            }

    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float kernelMs = 0.0f;

    CUDA_CHECK(cudaEventElapsedTime(&kernelMs, start, stop));

    std::cout << "GPU computation time: "
          << kernelMs << " ms\n";

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));

    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaMemcpy(
        centroids.data(), d_centroids, centerBytes,
        cudaMemcpyDeviceToHost
    ));

    // These labels correspond to the last assignment
    // phase, before its centroid update.
    CUDA_CHECK(cudaMemcpy(
        labels.data(), d_labels, labelBytes,
        cudaMemcpyDeviceToHost
    ));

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
        // Usage: ./cuda3 dataset.bin [iterations]
        if (argc < 2 || argc > 3) {
            std::cerr << "Usage: " << argv[0]
                      << " dataset.bin [iterations]\n";
            return 1;
        }

        std::string path = argv[1];
        int iterations = argc == 3 ? std::stoi(argv[2]) : 3;

        if (iterations <= 0) {
            throw std::runtime_error("Iterations must be positive");
        }

        // 1. Load Mike's shared AoS dataset.
        Dataset data = load_dataset(path);

        if (data.truth.size() >
            static_cast<size_t>(std::numeric_limits<int>::max())) {
            throw std::runtime_error("Dataset too large for int indexing");
        }

        int N = static_cast<int>(data.truth.size());
        int dimensions = data.D;
        int clusters = data.K;

        // 2. Initial centroids: first K points.
        // These are already in the correct centroid-major layout.
        size_t centerCount = size_t(clusters) * dimensions;

        std::vector<float> initial(
            data.points.begin(),
            data.points.begin() + centerCount
        );

        std::vector<float> cpuCenters = initial;
        std::vector<float> gpuCenters = initial;

        std::vector<int> cpuLabels(N, -1);
        std::vector<int> gpuLabels(N, -1);

        // 3. Convert AoS points into CUDA 3's SoA layout.
        std::vector<float> soaPoints(data.points.size());

        for (int i = 0; i < N; i++) {
            for (int d = 0; d < dimensions; d++) {
                soaPoints[size_t(d) * N + i] =
                    data.points[size_t(i) * dimensions + d];
            }
        }

        // 4. Run Mike's independent serial reference.
        std::vector<IterationStats> stats(iterations);

        run_kmeans(
            data.points,
            cpuCenters,
            cpuLabels,
            N,
            dimensions,
            clusters,
            stats
        );

        // 5. Run your coarsened CUDA 3 implementation.
        runCUDA3(
            soaPoints,
            gpuCenters,
            gpuLabels,
            N,
            dimensions,
            clusters,
            iterations
        );

        // 6. Compare outputs.
        int labelMismatches = 0;
        int centroidMismatches = 0;
        float maxAbsError = 0.0f;

        for (int i = 0; i < N; i++) {
            if (cpuLabels[i] != gpuLabels[i]) {
                if (labelMismatches == 0) {
                    std::cout << "First differing point: " << i
                              << " CPU=" << cpuLabels[i]
                              << " GPU=" << gpuLabels[i] << '\n';
                }
                labelMismatches++;
            }
        }

        for (size_t i = 0; i < centerCount; i++) {
            float a = cpuCenters[i];
            float b = gpuCenters[i];
            float error = std::fabs(a - b);

            maxAbsError = std::max(maxAbsError, error);

            if (!std::isfinite(b) ||
                error >= 1e-5f + 1e-5f * std::fabs(a)) {
                centroidMismatches++;
            }
        }

        std::cout << "Dataset: " << path << '\n';
        std::cout << "N = " << N << '\n';
        std::cout << "D = " << dimensions
                  << ", K = " << clusters << '\n';
        std::cout << "Iterations = " << iterations << '\n';
        std::cout << "Label mismatches: " << labelMismatches << '\n';
        std::cout << "Centroid mismatches: "
                  << centroidMismatches << '\n';
        std::cout << "Max centroid absolute error: "
                  << maxAbsError << '\n';

        bool passed =
            labelMismatches == 0 && centroidMismatches == 0;

        std::cout << (passed ? "PASS" : "FAIL") << '\n';
        return passed ? 0 : 1;

    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << '\n';
        return 1;
    }
}

