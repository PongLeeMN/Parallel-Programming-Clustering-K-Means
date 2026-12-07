#include "dataset_limits.hpp"

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

struct Preset {
  std::string_view name;
  const char *path;
  std::uint64_t N;
  std::int32_t D;
  std::int32_t K;
};

constexpr Preset small{"small", "datasets/small.bin", 256, kMinDatasetD, kMinDatasetK};
constexpr Preset benchmarks[] = {
    {"64k", "datasets/64k.bin", 64 * 1024, 128, kMinDatasetK},
    {"128k", "datasets/128k.bin", 128 * 1024, 128, kMinDatasetK},
    {"256k", "datasets/256k.bin", 256 * 1024, 128, kMinDatasetK},
    {"512k", "datasets/512k.bin", 512 * 1024, 128, kMinDatasetK},
    {"1m", "datasets/large.bin", 1'000'000, 128, kMinDatasetK},
    {"5m", "datasets/5m.bin", 5'000'000, 128, kMinDatasetK},
};
constexpr std::uint32_t seed = 42;
constexpr std::uint32_t reserved = 0;

template <typename T>
void write_value(std::ostream &out, const T &value) {
  out.write(reinterpret_cast<const char *>(&value), sizeof(value));
}

void write_dataset(const Preset &preset) {
  static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
  const std::uint32_t endian_probe = 1;
  if (*reinterpret_cast<const unsigned char *>(&endian_probe) != 1) {
    throw std::runtime_error("dataset writer requires a little-endian host");
  }

  std::filesystem::create_directories("datasets");
  const std::string temp_path = std::string(preset.path) + ".tmp";
  std::ofstream out;
  out.exceptions(std::ios::failbit | std::ios::badbit);
  out.open(temp_path, std::ios::binary);

  // Header: magic, N, D, K, seed, reserved (all little-endian).
  out.write("KMDS0001", 8);
  write_value(out, preset.N);
  write_value(out, preset.D);
  write_value(out, preset.K);
  write_value(out, seed);
  write_value(out, reserved);

  // Write one point at a time. Point i belongs to cluster i % K, so the
  // first K points give the serial and CUDA runs one seed per cluster.
  std::mt19937 rng(seed);
  std::normal_distribution<float> noise(0.0f, 0.5f);
  std::vector<float> point(preset.D);
  for (std::uint64_t i = 0; i < preset.N; ++i) {
    const float center = 5.0f * static_cast<float>(i % preset.K);
    for (float &coordinate : point) {
      coordinate = center + noise(rng);
    }
    out.write(reinterpret_cast<const char *>(point.data()), point.size() * sizeof(float));
  }

  // Ground-truth labels follow all the points.
  for (std::uint64_t i = 0; i < preset.N; ++i) {
    write_value(out, static_cast<std::int32_t>(i % preset.K));
  }
  out.close();
  std::filesystem::rename(temp_path, preset.path);
}

int generate(const Preset &preset) {
  try {
    write_dataset(preset);
    std::cout << "Wrote " << preset.path << " (N=" << preset.N << ", D="
              << preset.D << ", K=" << preset.K << ")\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "Could not generate " << preset.path << ": " << error.what() << '\n';
    return 1;
  }
}

}  // namespace

int main(int argc, char **argv) {
  const std::string_view choice = argc > 1 ? argv[1] : "small";
  if (argc <= 2) {
    if (choice == small.name) {
      return generate(small);
    }
    if (choice == "all") {
      for (const Preset &preset : benchmarks) {
        if (generate(preset) != 0) {
          return 1;
        }
      }
      return 0;
    }
    const auto name = choice == "large" ? "1m" : choice;
    for (const Preset &preset : benchmarks) {
      if (name == preset.name) {
        return generate(preset);
      }
    }
  }

  std::cerr << "Usage: " << argv[0] << " [small|64k|128k|256k|512k|1m|large|5m|all]"
            << " (default: small)\n";
  return 1;
}
