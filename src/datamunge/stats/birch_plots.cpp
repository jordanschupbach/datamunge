/// @file birch_plots.cpp
/// @brief BIRCH CF-tree drawing (wrapper over the C API in birch_plots.h).

#include <datamunge/stats/birch_plots.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/birch_plots.h>

#include "../plot/detail/builder.hpp"

namespace datamunge::stats {

graphics::RPlot plot_birch_tree(const std::vector<BirchTreeEntry>& e, const std::vector<std::size_t>& labels) {
  std::vector<datamunge_stats_BirchTreeEntry> entries(e.size());
  std::vector<std::size_t> counts(e.size());
  for (std::size_t i = 0; i < e.size(); ++i) {
    entries[i] = {e[i].depth, e[i].parent, e[i].leaf ? 1 : 0, e[i].leaf_index};
    counts[i] = e[i].feature.count;
  }
  auto plot = graphics::RPlot::create();
  graphics::detail::Builder b(plot);
  base::check(datamunge_stats_plot_birch_tree(b.c(), entries.data(), counts.data(), e.size(), labels.data(),
                                              labels.size()));
  return plot;
}

} // namespace datamunge::stats
