/// @file filtered_back_projection.cpp
/// @brief C++ API over the C implementation (datamunge/algorithms/filtered_back_projection.h).
#include <datamunge/algorithms/filtered_back_projection.h>
#include <datamunge/algorithms/filtered_back_projection.hpp>
#include <datamunge/base/bridge.hpp>

namespace datamunge::algorithms {
namespace {
namespace b = datamunge::base;

/// @brief Row pointers and widths of a nested sinogram (no copy of the samples).
struct Rows {
  std::vector<const double*> data;
  std::vector<std::size_t>   widths;
  explicit Rows(const std::vector<std::vector<double>>& s) {
    data.reserve(s.size());
    widths.reserve(s.size());
    for (const auto& row : s) {
      data.push_back(row.data());
      widths.push_back(row.size());
    }
  }
};

std::vector<double> take(double* p, std::size_t n) {
  b::CBuffer<double> owned(p);
  return std::vector<double>(p, p + n);
}

std::vector<std::vector<double>> take_rows(double* p, std::size_t rows, std::size_t cols) {
  b::CBuffer<double> owned(p);
  std::vector<std::vector<double>> out;
  out.reserve(rows);
  for (std::size_t i = 0; i < rows; ++i) out.emplace_back(p + i * cols, p + (i + 1) * cols);
  return out;
}

std::size_t square(int N) { return static_cast<std::size_t>(N) * static_cast<std::size_t>(N); }
} // namespace

std::vector<double> disk_phantom(int N, double radius, double intensity) {
  double* out = nullptr;
  b::check(datamunge_algorithms_disk_phantom(N, radius, intensity, &out));
  return take(out, square(N));
}

std::vector<double> parallel_projection_angles(std::size_t count) {
  double* out = nullptr;
  b::check(datamunge_algorithms_parallel_projection_angles(count, &out));
  return take(out, count);
}

std::vector<std::vector<double>> radon_transform(
    const std::vector<double>& image,
    int                        N,
    const std::vector<double>& angles,
    int                        detectors) {
  double* out = nullptr;
  b::check(datamunge_algorithms_radon_transform(image.data(), image.size(), N, angles.data(), angles.size(),
                                                detectors, &out));
  return take_rows(out, angles.size(), static_cast<std::size_t>(detectors));
}

std::vector<std::vector<double>> ram_lak_filter(const std::vector<std::vector<double>>& s) {
  const Rows  rows(s);
  double*     out   = nullptr;
  std::size_t width = 0;
  b::check(datamunge_algorithms_ram_lak_filter(rows.data.data(), rows.widths.data(), s.size(), &out, &width));
  return take_rows(out, s.size(), width);
}

std::vector<double> back_projection(
    const std::vector<std::vector<double>>& s,
    int                                     N,
    const std::vector<double>&              angles,
    int                                     detectors) {
  const Rows rows(s);
  double*    out = nullptr;
  b::check(datamunge_algorithms_back_projection(rows.data.data(), rows.widths.data(), s.size(), N, angles.data(),
                                                angles.size(), detectors, &out));
  return take(out, square(N));
}

std::vector<double> filtered_back_projection(
    const std::vector<std::vector<double>>& s,
    int                                     N,
    const std::vector<double>&              angles,
    int                                     detectors) {
  const Rows rows(s);
  double*    out = nullptr;
  b::check(datamunge_algorithms_filtered_back_projection(rows.data.data(), rows.widths.data(), s.size(), N,
                                                         angles.data(), angles.size(), detectors, &out));
  return take(out, square(N));
}
} // namespace datamunge::algorithms
