#include <cuda_runtime.h>
#include "kmeans/dataset.hpp"
#include "kmeans/serial.hpp"
#include <cstdlib>
#include <exception>
#include <iostream>
#include <string>
#include <vector>
#include <cfloat>
#include <cmath>

void checkCuda(cudaError_t status) {
  if (status != cudaSuccess) {
    std::cerr << "CUDA error: " << cudaGetErrorString(status) << '\n';
    std::exit(1);
  }
}

__global__ void assignPointsToNearestCentroid(const float *points, const float *centroids,
                                              int *labels, int numPoints, int numDimensions,
                                              int numClusters) {
  extern __shared__ float sharedCentroids[];
  const int numCentroidValues = numClusters * numDimensions;
  for (int valueIndex = threadIdx.x; valueIndex < numCentroidValues; valueIndex += blockDim.x) {
    sharedCentroids[valueIndex] = centroids[valueIndex];
  }
  __syncthreads();

  const int pointIndex = blockIdx.x * blockDim.x + threadIdx.x;
  if (pointIndex >= numPoints) {
    return;
  }
  const float *point = points + static_cast<size_t>(pointIndex) * numDimensions;
  int nearestCluster = 0;
  float nearestDistance = FLT_MAX;
  for (int cluster = 0; cluster < numClusters; ++cluster) {
    const float *centroid = sharedCentroids + cluster * numDimensions;
    float distance = 0.0f;
    for (int dimension = 0; dimension < numDimensions; ++dimension) {
      const float difference = point[dimension] - centroid[dimension];
      distance += difference * difference;
    }
    if (distance < nearestDistance) {
      nearestDistance = distance;
      nearestCluster = cluster;
    }
  }
  labels[pointIndex] = nearestCluster;
}

__global__ void addPointsToClusterSums(const float *points, const int *labels,
                                       double *clusterSums, int *clusterCounts, int numPoints,
                                       int numDimensions) {
  const int pointIndex = blockIdx.x * blockDim.x + threadIdx.x;
  if (pointIndex >= numPoints) {
    return;
  }
  const float *point = points + static_cast<size_t>(pointIndex) * numDimensions;
  const int cluster = labels[pointIndex];
  atomicAdd(&clusterCounts[cluster], 1);
  for (int dimension = 0; dimension < numDimensions; ++dimension) {
    atomicAdd(&clusterSums[cluster * numDimensions + dimension],
              static_cast<double>(point[dimension]));
  }
}

__global__ void divideSumsByCounts(float *centroids, const double *clusterSums,
                                   const int *clusterCounts, int numClusters,
                                   int numDimensions) {
  const int valueIndex = blockIdx.x * blockDim.x + threadIdx.x;
  if (valueIndex >= numClusters * numDimensions) {
    return;
  }
  const int count = clusterCounts[valueIndex / numDimensions];
  if (count == 0) {
    return;
  }
  centroids[valueIndex] = static_cast<float>(clusterSums[valueIndex] * (1.0 / count));
}

int main(int argc, char **argv) {
  if (argc != 4) {
    std::cerr << "Usage: " << argv[0] << " dataset.bin iterations threads_per_block\n";
    return 1;
  }
  const std::string datasetPath = argv[1];
  const int iterations = std::atoi(argv[2]);
  const int threadsPerBlock = std::atoi(argv[3]);
  if (iterations <= 0 || threadsPerBlock <= 0 || threadsPerBlock > 1024) {
    std::cerr << "iterations must be positive and threads_per_block must be 1 to 1024\n";
    return 1;
  }
  std::cout << "dataset=" << datasetPath << " iterations=" << iterations
            << " threads_per_block=" << threadsPerBlock << '\n';

  Dataset dataset;
  try {
    dataset = load_dataset(datasetPath);
  } catch (const std::exception &error) {
    std::cerr << "Error: " << error.what() << '\n';
    return 1;
  }
  const std::size_t numPoints = dataset.truth.size();
  const int numDimensions = dataset.D;
  const int numClusters = dataset.K;
  const std::size_t centroidBytes =
      static_cast<std::size_t>(numClusters) * numDimensions * sizeof(float);

  cudaDeviceProp deviceProperties;
  cudaGetDeviceProperties(&deviceProperties, 0);
  std::cout << "GPU=" << deviceProperties.name << '\n'
            << "N=" << numPoints << " D=" << numDimensions << " K=" << numClusters << '\n'
            << "centroid_bytes=" << centroidBytes
            << " shared_memory_limit_bytes=" << deviceProperties.sharedMemPerBlock << '\n';

  const std::vector<float> initialCentroids(
      dataset.points.begin(), dataset.points.begin() + numClusters * numDimensions);

  std::vector<float> referenceCentroids = initialCentroids;
  std::vector<int> referenceLabels(numPoints, -1);
  std::vector<IterationStats> referenceStats(iterations);
  run_kmeans(dataset.points, referenceCentroids, referenceLabels, numPoints, numDimensions,
             numClusters, referenceStats);

  long long referenceLabelSum = 0;
  for (const int label : referenceLabels) {
    referenceLabelSum += label;
  }
  std::cout << "reference_label_checksum=" << referenceLabelSum << '\n';

  if (centroidBytes > deviceProperties.sharedMemPerBlock) {
    std::cerr << "centroids do not fit in shared memory\n";
    return 1;
  }
  const std::size_t pointBytes = numPoints * numDimensions * sizeof(float);
  const std::size_t labelBytes = numPoints * sizeof(int);
  const std::size_t sumBytes =
      static_cast<std::size_t>(numClusters) * numDimensions * sizeof(double);
  const std::size_t countBytes = numClusters * sizeof(int);

  float *devicePoints = nullptr;
  float *deviceCentroids = nullptr;
  int *deviceLabels = nullptr;
  double *deviceClusterSums = nullptr;
  int *deviceClusterCounts = nullptr;
  checkCuda(cudaMalloc(&devicePoints, pointBytes));
  checkCuda(cudaMalloc(&deviceCentroids, centroidBytes));
  checkCuda(cudaMalloc(&deviceLabels, labelBytes));
  checkCuda(cudaMalloc(&deviceClusterSums, sumBytes));
  checkCuda(cudaMalloc(&deviceClusterCounts, countBytes));

  cudaEvent_t startEvent;
  cudaEvent_t dataOnGpuEvent;
  cudaEvent_t computeDoneEvent;
  cudaEvent_t resultsOnCpuEvent;
  checkCuda(cudaEventCreate(&startEvent));
  checkCuda(cudaEventCreate(&dataOnGpuEvent));
  checkCuda(cudaEventCreate(&computeDoneEvent));
  checkCuda(cudaEventCreate(&resultsOnCpuEvent));
  checkCuda(cudaEventRecord(startEvent));

  checkCuda(cudaMemcpy(devicePoints, dataset.points.data(), pointBytes, cudaMemcpyHostToDevice));
  checkCuda(cudaMemcpy(deviceCentroids, initialCentroids.data(), centroidBytes, cudaMemcpyHostToDevice));
  checkCuda(cudaEventRecord(dataOnGpuEvent));
  std::cout << "gpu_bytes_allocated=" << pointBytes + centroidBytes + labelBytes + sumBytes + countBytes << '\n';
  const int pointBlocks = (static_cast<int>(numPoints) + threadsPerBlock - 1) / threadsPerBlock;
  const int centroidBlocks =
      (numClusters * numDimensions + threadsPerBlock - 1) / threadsPerBlock;
  for (int iteration = 0; iteration < iterations; ++iteration) {
    assignPointsToNearestCentroid<<<pointBlocks, threadsPerBlock, centroidBytes>>>(
        devicePoints, deviceCentroids, deviceLabels, static_cast<int>(numPoints), numDimensions,
        numClusters);
    checkCuda(cudaMemset(deviceClusterSums, 0, sumBytes));
    checkCuda(cudaMemset(deviceClusterCounts, 0, countBytes));
    addPointsToClusterSums<<<pointBlocks, threadsPerBlock>>>(
        devicePoints, deviceLabels, deviceClusterSums, deviceClusterCounts,
        static_cast<int>(numPoints), numDimensions);
    divideSumsByCounts<<<centroidBlocks, threadsPerBlock>>>(
        deviceCentroids, deviceClusterSums, deviceClusterCounts, numClusters, numDimensions);
  }
  checkCuda(cudaGetLastError());
  checkCuda(cudaDeviceSynchronize());
  checkCuda(cudaEventRecord(computeDoneEvent));

  std::vector<int> gpuLabels(numPoints);
  std::vector<float> gpuCentroids(numClusters * numDimensions);
  checkCuda(cudaMemcpy(gpuLabels.data(), deviceLabels, labelBytes, cudaMemcpyDeviceToHost));
  checkCuda(cudaMemcpy(gpuCentroids.data(), deviceCentroids, centroidBytes,
                       cudaMemcpyDeviceToHost));
  checkCuda(cudaEventRecord(resultsOnCpuEvent));
  checkCuda(cudaEventSynchronize(resultsOnCpuEvent));

  float copyToGpuMs = 0.0f;
  float computeMs = 0.0f;
  float copyToCpuMs = 0.0f;
  checkCuda(cudaEventElapsedTime(&copyToGpuMs, startEvent, dataOnGpuEvent));
  checkCuda(cudaEventElapsedTime(&computeMs, dataOnGpuEvent, computeDoneEvent));
  checkCuda(cudaEventElapsedTime(&copyToCpuMs, computeDoneEvent, resultsOnCpuEvent));
  std::cout << "GPU T_transfer: " << copyToGpuMs + copyToCpuMs << " ms\n"
            << "GPU T_kernel: " << computeMs << " ms\n"
            << "GPU T_total: " << copyToGpuMs + computeMs + copyToCpuMs << " ms\n";

  std::size_t labelMismatches = 0;
  for (std::size_t pointIndex = 0; pointIndex < numPoints; ++pointIndex) {
    if (gpuLabels[pointIndex] != referenceLabels[pointIndex]) {
      ++labelMismatches;
    }
  }
  std::size_t centroidMismatches = 0;
  for (std::size_t valueIndex = 0; valueIndex < gpuCentroids.size(); ++valueIndex) {
    const float allowedError = 1e-5f + 1e-5f * std::fabs(referenceCentroids[valueIndex]);
    const float actualError = std::fabs(gpuCentroids[valueIndex] - referenceCentroids[valueIndex]);
    if (!(actualError < allowedError)) {
      ++centroidMismatches;
    }
  }
  std::cout << "Label mismatches: " << labelMismatches << '\n'
            << "Centroid mismatches: " << centroidMismatches << '\n'
            << (labelMismatches == 0 && centroidMismatches == 0 ? "PASS" : "FAIL") << '\n';

  return 0;
}


