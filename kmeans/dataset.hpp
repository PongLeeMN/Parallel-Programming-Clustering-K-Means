#pragma once

#include "dataset_limits.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

// On-disk layout (little-endian):
//   magic "KMDS0001", uint64 N, int32 D, int32 K, uint32 seed, uint32 reserved,
//   then N * D row-major float32 coordinates and N int32 ground-truth labels.
struct Dataset {
  int D = 0;
  int K = 0;
  std::uint32_t seed = 0;
  std::vector<float> points;
  std::vector<int> truth;
};

inline Dataset load_dataset(const std::string &path) {
  static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
  static_assert(sizeof(int) == 4);
  const std::uint32_t endian_probe = 1;
  if (*reinterpret_cast<const unsigned char *>(&endian_probe) != 1) {
    throw std::runtime_error("dataset reader requires a little-endian host");
  }

  std::ifstream in(path, std::ios::binary | std::ios::ate);
  if (!in) {
    throw std::runtime_error("cannot open dataset: " + path);
  }
  const std::streamoff file_bytes = in.tellg();
  in.seekg(0);
  const auto read = [&](void *dst, std::streamsize bytes) {
    if (!in.read(static_cast<char *>(dst), bytes)) {
      throw std::runtime_error("could not read dataset: " + path);
    }
  };

  constexpr std::streamoff header_bytes = 32;
  char magic[8];
  std::uint64_t N = 0;
  std::int32_t D = 0, K = 0;
  std::uint32_t reserved = 0;
  Dataset data;
  read(magic, sizeof(magic));
  read(&N, sizeof(N));
  read(&D, sizeof(D));
  read(&K, sizeof(K));
  read(&data.seed, sizeof(data.seed));
  read(&reserved, sizeof(reserved));
  if (std::memcmp(magic, "KMDS0001", sizeof(magic)) != 0 || D <= 0 || K <= 0 ||
      static_cast<std::uint64_t>(K) > N || reserved != 0) {
    throw std::runtime_error("invalid dataset header: " + path);
  }
  if (D < kMinDatasetD || K < kMinDatasetK) {
    throw std::runtime_error("dataset requires D >= " + std::to_string(kMinDatasetD) +
                             " and K >= " + std::to_string(kMinDatasetK) + ": " + path);
  }

  const std::uint64_t bytes_per_point =
      static_cast<std::uint64_t>(D) * sizeof(float) + sizeof(int);
  if (file_bytes < header_bytes ||
      N > static_cast<std::uint64_t>(file_bytes - header_bytes) / bytes_per_point ||
      N * bytes_per_point != static_cast<std::uint64_t>(file_bytes - header_bytes) ||
      N > std::numeric_limits<std::size_t>::max() / bytes_per_point ||
      N > static_cast<std::uint64_t>(std::numeric_limits<std::streamsize>::max()) /
              bytes_per_point) {
    throw std::runtime_error("dataset size does not match header: " + path);
  }

  data.D = D;
  data.K = K;
  data.points.resize(static_cast<std::size_t>(N) * D);
  data.truth.resize(static_cast<std::size_t>(N));
  read(data.points.data(), static_cast<std::streamsize>(data.points.size() * sizeof(float)));
  read(data.truth.data(), static_cast<std::streamsize>(data.truth.size() * sizeof(int)));
  if (std::any_of(data.truth.begin(), data.truth.end(),
                  [K](int label) { return label < 0 || label >= K; })) {
    throw std::runtime_error("dataset contains an out-of-range label: " + path);
  }
  return data;
}

inline double cluster_purity(const std::vector<int> &labels, const Dataset &data) {
  const auto K = static_cast<std::size_t>(data.K);
  std::vector<std::size_t> hits;
  if (K > hits.max_size() / K) {
    throw std::runtime_error("too many clusters to calculate purity");
  }
  hits.resize(K * K);
  for (std::size_t i = 0; i < labels.size(); ++i) {
    ++hits[static_cast<std::size_t>(labels[i]) * K + data.truth[i]];
  }
  std::size_t correct = 0;
  for (std::size_t k = 0; k < K; ++k) {
    const auto *row = hits.data() + k * K;
    correct += *std::max_element(row, row + K);
  }
  return static_cast<double>(correct) / labels.size();
}
