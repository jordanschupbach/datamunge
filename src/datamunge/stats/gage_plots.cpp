/// @file gage_plots.cpp
/// @brief Gage R&R six-pack display (wrapper over gage_plots.h).

#include <datamunge/stats/gage_plots.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/gage_plots.h>

#include "../plot/detail/builder.hpp"

namespace datamunge::stats {

using graphics::RLayout;
using graphics::RPlot;

RLayout plot_gage_rr(const std::vector<double>& values, std::size_t parts, std::size_t operators, std::size_t replicates,
                     const GageOptions& options, const std::vector<std::string>& operator_names, const std::string& units) {
  const datamunge_stats_GageOptions o{options.tolerance, options.study_multiplier, options.pool_interaction_above};
  const graphics::detail::TextArray names(operator_names);
  auto comp = RPlot::create();
  auto bp = RPlot::create();
  auto bo = RPlot::create();
  auto ip = RPlot::create();
  {
    graphics::detail::Builder b1(comp), b2(bp), b3(bo), b4(ip);
    base::check(datamunge_stats_plot_gage_rr(b1.c(), b2.c(), b3.c(), b4.c(), values.data(), values.size(), parts,
                                             operators, replicates, &o, names.data(), names.size(),
                                             base::text(units)));
  }
  auto layout = RLayout::create(2, 2);
  layout.add(comp).add(bp).add(bo).add(ip);
  return layout;
}

} // namespace datamunge::stats
