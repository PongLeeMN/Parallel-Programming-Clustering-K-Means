#include <cuda_runtime.h>

#include "kmeans/dataset.hpp"
#include "kmeans/serial.hpp"
#include <cstdlib>
#include <exception>
#include <iostream>
#include <string>
#include <vector>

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

  return 0;
}


