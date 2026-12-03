/// @file equivalence_plots.cpp
/// @brief Equivalence interval plot (wrapper over the C API in equivalence_plots.h).

#include <datamunge/stats/equivalence_plots.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/equivalence_plots.h>

#include "../plot/detail/builder.hpp"

namespace datamunge::stats {

graphics::RPlot plot_equivalence(const std::vector<EquivalenceInterval>& intervals, double lower_margin,
                                 double upper_margin, bool ratio_scale, const std::string& x_label) {
  std::vector<datamunge_stats_EquivalenceInterval> c;
  c.reserve(intervals.size());
  for (const auto& r : intervals) c.push_back({base::text(r.label), r.estimate, r.lower, r.upper});
  auto result = graphics::RPlot::create();
  graphics::detail::Builder b(result);
  base::check(datamunge_stats_plot_equivalence(b.c(), c.data(), c.size(), lower_margin, upper_margin, ratio_scale,
                                               base::text(x_label)));
  return result;
}

graphics::RPlot plot_equivalence(const TostResult& result, const TostOptions& options, bool ratio_scale) {
  return plot_equivalence({{"estimate", result.estimate, result.conf_low, result.conf_high}}, options.lower_margin,
                          options.upper_margin, ratio_scale);
}

} // namespace datamunge::stats
