/// @file rd_plots.cpp
/// @brief Regression-discontinuity and running-variable density figures (C++ wrappers over
///        rd_plots.h).

#include <datamunge/causal/rd_plots.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/causal/rd_plots.h>

#include "../plot/detail/builder.hpp"


namespace datamunge::causal {

using graphics::RLayout;
using graphics::RPlot;

/// @brief Helpers private to this file.
namespace {

/// @brief Converts the options to the C struct.
datamunge_causal_RdOptions to_c(const RdOptions& o) noexcept {
  datamunge_causal_RdOptions c = datamunge_causal_RdOptions_default();
  c.cutoff = o.cutoff;
  c.order = o.order;
  c.bias_order = o.bias_order;
  c.derivative = o.derivative;
  c.kernel = static_cast<datamunge_causal_RdKernel>(o.kernel);
  c.variance = static_cast<datamunge_causal_RdVariance>(o.variance);
  c.matches = o.matches;
  c.bandwidth = o.bandwidth;
  c.bias_bandwidth = o.bias_bandwidth;
  c.confidence = o.confidence;
  c.mass_point_adjust = o.mass_point_adjust;
  c.sharp_bandwidth = o.sharp_bandwidth;
  return c;
}

} // namespace

RLayout plot_rd(const std::vector<double>& outcome, const std::vector<double>& running, const RdOptions& options,
                std::size_t bins, const std::vector<double>& scales) {
  const auto o = to_c(options);
  auto main = RPlot::create();
  auto sens = RPlot::create();
  {
    graphics::detail::Builder mb(main), sb(sens);
    base::check(datamunge_causal_plot_rd(mb.c(), sb.c(), outcome.data(), outcome.size(), running.data(),
                                         running.size(), &o, bins, scales.data(), scales.size()));
  }
  auto layout = RLayout::create(1, scales.empty() ? 1 : 2);
  layout.add(main);
  if (!scales.empty()) layout.add(sens);
  layout.size(scales.empty() ? 640 : 1200, 440).fit_panels();
  return layout;
}

RPlot plot_rd_density(const RdDensityTest& test, double cutoff) {
  datamunge_causal_RdDensityTest c{};
  c.log_difference = test.log_difference;
  c.standard_error = test.standard_error;
  c.z = test.z;
  c.p_value = test.p_value;
  c.density_left = test.density_left;
  c.density_right = test.density_right;
  c.bin_width = test.bin_width;
  c.bandwidth = test.bandwidth;
  c.bin_centers = const_cast<double*>(test.bin_centers.data()); // read only
  c.bin_heights = const_cast<double*>(test.bin_heights.data()); // read only
  c.bin_count = test.bin_centers.size();
  auto p = RPlot::create();
  graphics::detail::Builder b(p);
  base::check(datamunge_causal_plot_rd_density(b.c(), &c, test.bin_heights.size(), cutoff));
  return p;
}

} // namespace datamunge::causal
