/// @file bicubic_interpolation.cpp
/// @brief C++ wrappers over the C bicubic interpolation API (bicubic_interpolation.h).

#include <datamunge/algorithms/bicubic_interpolation.h>
#include <datamunge/algorithms/bicubic_interpolation.hpp>
#include <datamunge/base/bridge.hpp>

namespace datamunge::algorithms {

double cubic_convolution_kernel(double t, double a) { return datamunge_algorithms_cubic_convolution_kernel(t, a); }

double bicubic_interpolate(const std::vector<double>& xs, const std::vector<double>& ys,
                           const std::vector<double>& z, double x, double y, double a) {
    double out = 0.0;
    base::check(datamunge_algorithms_bicubic_interpolate(xs.data(), xs.size(), ys.data(), ys.size(), z.data(),
                                                         z.size(), x, y, a, &out));
    return out;
}

std::vector<double> resample_grid(const std::vector<double>& xs, const std::vector<double>& ys,
                                  const std::vector<double>& z, const std::vector<double>& new_xs,
                                  const std::vector<double>& new_ys, GridInterpolation method, double a) {
    std::vector<double> out(new_xs.size() * new_ys.size());
    std::size_t n = 0;
    base::check(datamunge_algorithms_resample_grid(
        xs.data(), xs.size(), ys.data(), ys.size(), z.data(), z.size(), new_xs.data(), new_xs.size(), new_ys.data(),
        new_ys.size(), static_cast<datamunge_algorithms_GridInterpolation>(method), a, out.data(), &n));
    out.resize(n);
    return out;
}

} // namespace datamunge::algorithms
