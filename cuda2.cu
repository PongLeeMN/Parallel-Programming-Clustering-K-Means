#include <cuda_runtime.h>

#include "kmeans/dataset.hpp"

#include <cstdlib>
#include <exception>
#include <iostream>
#include <string>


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

  return 0;
}


