/// @file bilinear_interpolation.cpp
/// @brief C++ API over the C implementation (datamunge/algorithms/bilinear_interpolation.h).
#include <datamunge/algorithms/bilinear_interpolation.h>
#include <datamunge/algorithms/bilinear_interpolation.hpp>
#include <datamunge/base/bridge.hpp>

namespace datamunge::algorithms {
double bilinear_interpolate(const std::vector<double>& xs, const std::vector<double>& ys,
                            const std::vector<double>& z, double x, double y) {
  double out = 0.0;
  base::check(datamunge_algorithms_bilinear_interpolate(xs.data(), xs.size(), ys.data(), ys.size(), z.data(),
                                                         z.size(), x, y, &out));
  return out;
}
} // namespace datamunge::algorithms
