/// @file extremal_plots.cpp
/// @brief Cluster and extremal-index plots (wrappers over the C API in extremal_plots.h).

#include <datamunge/stats/extremal_plots.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/extremal_plots.h>

#include "../plot/detail/builder.hpp"

namespace datamunge::stats {

graphics::RPlot plot_clusters(const std::vector<double>& data, double threshold, std::size_t run_length,
                              std::size_t first, std::size_t last) {
  auto result = graphics::RPlot::create();
  graphics::detail::Builder b(result);
  base::check(datamunge_stats_plot_clusters(b.c(), data.data(), data.size(), threshold, run_length, first, last));
  return result;
}

graphics::RPlot plot_extremal_index(const std::vector<double>& data, const std::vector<double>& thresholds,
                                    const ExtremalIndexOptions& options) {
  const datamunge_stats_ExtremalIndexOptions o{
      options.method == ExtremalIndexMethod::runs ? DATAMUNGE_STATS_EXTREMAL_RUNS : DATAMUNGE_STATS_EXTREMAL_INTERVALS,
      options.run_length, options.bootstrap, options.confidence, options.seed};
  auto result = graphics::RPlot::create();
  graphics::detail::Builder b(result);
  base::check(datamunge_stats_plot_extremal_index(b.c(), data.data(), data.size(), thresholds.data(),
                                                  thresholds.size(), &o));
  return result;
}

} // namespace datamunge::stats
