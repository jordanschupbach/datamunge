/// @file curve.cpp
/// @brief Adapts the C++ Callback class to native curve sampling.
#include <datamunge/plot/plot.hpp>
#include <datamunge/plot/curve.h>

#include <datamunge/datamunge.hpp>

#include <datamunge/base/bridge.hpp>

namespace datamunge::graphics {

/// @brief Adapts one callback invocation and preserves the original C++ exception on failure.
static datamunge_status sample_curve(double x, void* user, double* out) noexcept {
  return base::guard([&] { *out = static_cast<datamunge::Callback*>(user)->call(x); });
}

RPlot RPlot::curve(datamunge::Callback& f, double from, double to, std::size_t n, std::string label, RGB color) {
  if (n < 2 || !(to > from))
    base::check(datamunge_plot_curve_samples(sample_curve, &f, from, to, n, nullptr, nullptr));
  std::vector<double> x(n), y(n);
  base::check(datamunge_plot_curve_samples(sample_curve, &f, from, to, n, x.data(), y.data()));
  RPlot p;
  p.line(std::move(x), std::move(y), std::move(label), color);
  return p;
}

} // namespace datamunge::graphics
