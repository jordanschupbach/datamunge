/// @file sprt_plots.cpp
/// @brief SPRT path plot (C++ wrapper over sprt_plots.h).

#include <datamunge/stats/sprt_plots.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/sprt_plots.h>

#include "../plot/detail/builder.hpp"

#include <vector>

namespace datamunge::stats {

graphics::RPlot plot_sprt(double alpha, double beta, const std::vector<std::vector<double>>& increments) {
  std::vector<datamunge_cvec_f64> paths;
  paths.reserve(increments.size());
  for (const auto& inc : increments) paths.push_back(datamunge_cvec_f64{inc.data(), inc.size(), 1});
  auto plot = graphics::RPlot::create();
  graphics::detail::Builder b(plot);
  base::check(datamunge_stats_plot_sprt(b.c(), alpha, beta, paths.data(), paths.size()));
  return plot;
}

} // namespace datamunge::stats
