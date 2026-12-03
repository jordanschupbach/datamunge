/// @file power_plots.cpp
/// @brief Power curves and contour map (C++ wrapper over power_plots.h).

#include <datamunge/stats/power_plots.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/power_plots.h>

#include "../plot/detail/builder.hpp"

namespace datamunge::stats {

/// @brief Helpers private to this file.
namespace {

/// @brief C callback calling the PowerFunction passed as @p user (exceptions go through base::guard).
datamunge_status call_power(double effect, std::size_t n, double* out, void* user) noexcept {
  return base::guard([&] { *out = (*static_cast<const PowerFunction*>(user))(effect, n); });
}

} // namespace

graphics::RLayout plot_power(const PowerFunction& power, const std::vector<double>& effects,
                             const std::vector<std::size_t>& sample_sizes, double target, const std::string& effect_label,
                             const std::string& n_label) {
  auto curves = graphics::RPlot::create();
  auto map = graphics::RPlot::create();
  {
    graphics::detail::Builder cb(curves), mb(map);
    base::check(datamunge_stats_plot_power(cb.c(), mb.c(), &call_power, const_cast<PowerFunction*>(&power),
                                           effects.data(), effects.size(), sample_sizes.data(), sample_sizes.size(),
                                           target, base::text(effect_label), base::text(n_label)));
  }
  auto layout = graphics::RLayout::create(1, 2);
  layout.add(curves).add(map).size(1200, 480).fit_panels();
  return layout;
}

} // namespace datamunge::stats
