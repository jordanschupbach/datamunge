/// @file p_value_plots.cpp
/// @brief P-value histogram, Benjamini-Hochberg and volcano plots (wrappers over the C API in
///        p_value_plots.h); plot_p_values() lays them out.

#include <datamunge/stats/p_value_plots.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/p_value_plots.h>

#include "../plot/detail/builder.hpp"

namespace datamunge::stats {

using graphics::RLayout;
using graphics::RPlot;

RPlot plot_p_value_histogram(const std::vector<double>& p, std::size_t bins) {
  auto result = RPlot::create();
  graphics::detail::Builder b(result);
  base::check(datamunge_stats_plot_p_value_histogram(b.c(), p.data(), p.size(), bins));
  return result;
}

RPlot plot_benjamini_hochberg(const std::vector<double>& p, double q) {
  auto result = RPlot::create();
  graphics::detail::Builder b(result);
  base::check(datamunge_stats_plot_benjamini_hochberg(b.c(), p.data(), p.size(), q));
  return result;
}

RPlot plot_volcano(const std::vector<double>& effect, const std::vector<double>& p, double q, double min_effect) {
  auto result = RPlot::create();
  graphics::detail::Builder b(result);
  base::check(datamunge_stats_plot_volcano(b.c(), effect.data(), effect.size(), p.data(), p.size(), q, min_effect));
  return result;
}

RLayout plot_p_values(const std::vector<double>& p, const std::vector<double>& effect, double q, double min_effect) {
  auto layout = RLayout::create(1, effect.empty() ? 2 : 3);
  layout.add(plot_p_value_histogram(p)).add(plot_benjamini_hochberg(p, q));
  if (!effect.empty()) layout.add(plot_volcano(effect, p, q, min_effect));
  layout.size(effect.empty() ? 1000 : 1400, 440).fit_panels();
  return layout;
}

} // namespace datamunge::stats
