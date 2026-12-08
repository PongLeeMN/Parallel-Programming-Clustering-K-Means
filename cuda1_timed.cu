// CUDA Version 1: straightforward global-memory K-means baseline
// Authorship: LLM-generated starter code; student must review, test, and document changes.
// Matches cuda3.cu's initial dataset conventions for comparison.

#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <iomanip>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <random>
#include <vector>

constexpr int D = 64;
constexpr int K = 64;
constexpr int ITERATIONS = 10;

#define CUDA_CHECK(call) do {                                      \
    cudaError_t error = (call);                                    \
    if (error != cudaSuccess) {                                    \
        std::cerr << "CUDA error: " << cudaGetErrorString(error)    \
                  << " at line " << __LINE__ << '\n';              \
        std::exit(EXIT_FAILURE);                                   \
    }                                                              \
} while (0)

// Step 1: one thread chooses the closest cluster for one point.
__global__ void assignPoints(const float* points, const float* centers,
                             int* labels, int n) {
    int point = blockIdx.x * blockDim.x + threadIdx.x;
    if (point >= n) return;

    float closestDistance = INFINITY;
    int closestCluster = 0;
    for (int cluster = 0; cluster < K; ++cluster) {
        float squaredDistance = 0.0f;
        for (int dim = 0; dim < D; ++dim) {
            float difference = points[dim * n + point] - centers[cluster * D + dim];
            squaredDistance += difference * difference;
        }
        if (squaredDistance < closestDistance) {
            closestDistance = squaredDistance;
            closestCluster = cluster;
        }
    }
    labels[point] = closestCluster;
}

// Step 2: global-memory atomic additions calculate sums and point counts.
__global__ void sumClusters(const float* points, const int* labels,
                            double* sums, int* counts, int n) {
    int point = blockIdx.x * blockDim.x + threadIdx.x;
    if (point >= n) return;

    int cluster = labels[point];
    atomicAdd(&counts[cluster], 1);
    for (int dim = 0; dim < D; ++dim) {
        atomicAdd(&sums[cluster * D + dim],
                  static_cast<double>(points[dim * n + point]));
    }
}

// Step 3: each thread updates one coordinate of a centroid.
__global__ void averageClusters(float* centers, const double* sums,
                                const int* counts) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= K * D) return;
    int cluster = idx / D;
    if (counts[cluster] != 0) {
        centers[idx] = static_cast<float>(sums[idx] / counts[cluster]);
    }
    // Empty clusters retain their previous centroid.
}

void runCuda1(const std::vector<float>& points,
              std::vector<float>& centers,
              std::vector<int>& labels,
              int n, int threads,
              double& transferMs, double& kernelMs) {
    float* gpuPoints = nullptr;
    float* gpuCenters = nullptr;
    int* gpuLabels = nullptr;
    int* gpuCounts = nullptr;
    double* gpuSums = nullptr;

    size_t pointsBytes = size_t(n) * D * sizeof(float);
    size_t centersBytes = size_t(K) * D * sizeof(float);
    size_t labelsBytes = size_t(n) * sizeof(int);
    size_t countsBytes = size_t(K) * sizeof(int);
    size_t sumsBytes = size_t(K) * D * sizeof(double);

    CUDA_CHECK(cudaMalloc(&gpuPoints, pointsBytes));
    CUDA_CHECK(cudaMalloc(&gpuCenters, centersBytes));
    CUDA_CHECK(cudaMalloc(&gpuLabels, labelsBytes));
    CUDA_CHECK(cudaMalloc(&gpuCounts, countsBytes));
    CUDA_CHECK(cudaMalloc(&gpuSums, sumsBytes));
    // Measure only PCIe copies, not allocations or CPU setup.
    using Clock = std::chrono::steady_clock;
    auto h2dStart = Clock::now();
    CUDA_CHECK(cudaMemcpy(gpuPoints, points.data(), pointsBytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(gpuCenters, centers.data(), centersBytes, cudaMemcpyHostToDevice));
    auto h2dEnd = Clock::now();

    cudaEvent_t kernelStart, kernelStop;
    CUDA_CHECK(cudaEventCreate(&kernelStart));
    CUDA_CHECK(cudaEventCreate(&kernelStop));

    int pointBlocks = (n + threads - 1) / threads;
    int centerBlocks = (K * D + threads - 1) / threads;

    CUDA_CHECK(cudaEventRecord(kernelStart));
    for (int iter = 0; iter < ITERATIONS; ++iter) {
        CUDA_CHECK(cudaMemset(gpuCounts, 0, countsBytes));
        CUDA_CHECK(cudaMemset(gpuSums, 0, sumsBytes));

        assignPoints<<<pointBlocks, threads>>>(gpuPoints, gpuCenters, gpuLabels, n);
        CUDA_CHECK(cudaGetLastError());
        sumClusters<<<pointBlocks, threads>>>(gpuPoints, gpuLabels, gpuSums, gpuCounts, n);
        CUDA_CHECK(cudaGetLastError());
        averageClusters<<<centerBlocks, threads>>>(gpuCenters, gpuSums, gpuCounts);
        CUDA_CHECK(cudaGetLastError());
    }

    CUDA_CHECK(cudaEventRecord(kernelStop));
    CUDA_CHECK(cudaEventSynchronize(kernelStop));
    float elapsedKernelMs = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&elapsedKernelMs, kernelStart, kernelStop));
    kernelMs = elapsedKernelMs;

    auto d2hStart = Clock::now();
    CUDA_CHECK(cudaMemcpy(centers.data(), gpuCenters, centersBytes, cudaMemcpyDeviceToHost));
    // Labels are the assignments from the LAST iteration, before its centroid update.
    CUDA_CHECK(cudaMemcpy(labels.data(), gpuLabels, labelsBytes, cudaMemcpyDeviceToHost));
    auto d2hEnd = Clock::now();
    transferMs = std::chrono::duration<double, std::milli>(h2dEnd - h2dStart).count()
               + std::chrono::duration<double, std::milli>(d2hEnd - d2hStart).count();
    CUDA_CHECK(cudaEventDestroy(kernelStart));
    CUDA_CHECK(cudaEventDestroy(kernelStop));

    CUDA_CHECK(cudaFree(gpuPoints));
    CUDA_CHECK(cudaFree(gpuCenters));
    CUDA_CHECK(cudaFree(gpuLabels));
    CUDA_CHECK(cudaFree(gpuCounts));
    CUDA_CHECK(cudaFree(gpuSums));
}

// Temporary CPU reference, using the same iteration order as CUDA Version 1.
// Replace with Mike's shared serial reference after the team confirms its interface.
void runSerialReference(const std::vector<float>& points,
                        std::vector<float>& centers,
                        std::vector<int>& labels, int n) {
    for (int iter = 0; iter < ITERATIONS; ++iter) {
        std::vector<double> sums(K * D, 0.0);
        std::vector<int> counts(K, 0);
        for (int point = 0; point < n; ++point) {
            float nearestDistance = INFINITY;
            int nearest = 0;
            for (int cluster = 0; cluster < K; ++cluster) {
                float dist2 = 0.0f;
                for (int dim = 0; dim < D; ++dim) {
                    float diff = points[dim * n + point] - centers[cluster * D + dim];
                    dist2 += diff * diff;
                }
                if (dist2 < nearestDistance) {
                    nearestDistance = dist2;
                    nearest = cluster;
                }
            }
            labels[point] = nearest;
        }
        for (int point = 0; point < n; ++point) {
            int cluster = labels[point];
            ++counts[cluster];
            for (int dim = 0; dim < D; ++dim) {
                sums[cluster * D + dim] += points[dim * n + point];
            }
        }
        for (int cluster = 0; cluster < K; ++cluster) {
            if (counts[cluster] > 0) {
                for (int dim = 0; dim < D; ++dim) {
                    centers[cluster * D + dim] =
                        static_cast<float>(sums[cluster * D + dim] / counts[cluster]);
                }
            }
        }
    }
}

int main(int argc, char** argv) {
    int n = argc > 1 ? std::atoi(argv[1]) : 4096;
    int threads = argc > 2 ? std::atoi(argv[2]) : 256;
    if (n < K || threads < 1 || threads > 1024 || threads % 32 != 0) {
        std::cerr << "Usage: ./cuda1 [N >= 64] [threads: multiple of 32, up to 1024]\n";
        return 1;
    }

    // Match teammate's dataset: SoA points, float, MT19937(seed 0).
    std::vector<float> points(size_t(n) * D);
    std::mt19937 generator(0);
    std::uniform_real_distribution<float> uniform(0.0f, 1.0f);
    for (float& value : points) value = uniform(generator);

    std::vector<float> initialCenters(K * D);
    for (int cluster = 0; cluster < K; ++cluster) {
        for (int dim = 0; dim < D; ++dim) {
            initialCenters[cluster * D + dim] = points[dim * n + cluster];
        }
    }
    std::vector<float> cpuCenters = initialCenters;
    std::vector<float> gpuCenters = initialCenters;
    std::vector<int> cpuLabels(n);
    std::vector<int> gpuLabels(n);

    runSerialReference(points, cpuCenters, cpuLabels, n);
    double transferMs = 0.0;
    double kernelMs = 0.0;
    runCuda1(points, gpuCenters, gpuLabels, n, threads, transferMs, kernelMs);

    int labelErrors = 0;
    int centroidErrors = 0;
    float maxError = 0.0f;
    for (int i = 0; i < n; ++i) {
        if (cpuLabels[i] != gpuLabels[i]) ++labelErrors;
    }
    for (int i = 0; i < K * D; ++i) {
        float error = std::fabs(cpuCenters[i] - gpuCenters[i]);
        maxError = std::max(maxError, error);
        if (!std::isfinite(gpuCenters[i]) ||
            error >= 1.0e-5f + 1.0e-5f * std::fabs(cpuCenters[i])) {
            ++centroidErrors;
        }
    }
    bool pass = labelErrors == 0 && centroidErrors == 0;
    std::cout << "CUDA Version 1 — global-memory baseline\n"
              << "N=" << n << ", D=" << D << ", K=" << K
              << ", iterations=" << ITERATIONS << ", threads/block=" << threads << '\n'
              << "Label mismatches: " << labelErrors << '\n'
              << "Centroid mismatches: " << centroidErrors << '\n'
              << "Max centroid absolute error: " << maxError << '\n'
              << std::fixed << std::setprecision(6)
              << "GPU T_transfer: " << transferMs << " ms\n"
              << "GPU T_kernel: " << kernelMs << " ms\n"
              << "GPU T_total: " << (transferMs + kernelMs) << " ms\n"
              << (pass ? "PASS" : "FAIL") << '\n';
    return pass ? 0 : 1;
}
