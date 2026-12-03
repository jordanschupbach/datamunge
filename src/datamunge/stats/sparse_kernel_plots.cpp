/// @file sparse_kernel_plots.cpp
/// @brief Sparse kernel regression plots (wrapper over the C API in sparse_kernel_plots.h); the
///        layout of the panels stays C++.

#include <datamunge/stats/sparse_kernel_plots.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/sparse_kernel_plots.h>

#include "../plot/detail/builder.hpp"

namespace datamunge::stats {

using graphics::RLayout;
using graphics::RPlot;

RLayout plot_relevance_fit(const std::vector<double>& x, const std::vector<double>& y, const std::vector<double>& grid,
                           const std::vector<double>& mean, const std::vector<double>& sd, const std::vector<char>& retained,
                           const RelevanceFitOptions& o) {
  const datamunge_stats_RelevanceFitOptions c{o.truth.data(), o.truth.size(), o.weights.data(), o.weights.size(), o.z,
                                              base::text(o.point_name), base::text(o.x_label), base::text(o.y_label)};
  auto top = RPlot::create(), bottom = RPlot::create();
  graphics::detail::Builder bt(top), bb(bottom);
  base::check(datamunge_stats_plot_relevance_fit(bt.c(), bb.c(), x.data(), x.size(), y.data(), y.size(), grid.data(),
                                                 grid.size(), mean.data(), mean.size(), sd.data(), sd.size(),
                                                 retained.data(), retained.size(), &c));
  if (o.weights.empty()) {
    auto layout = RLayout::create(1, 1);
    layout.add(top).size(950, 520).fit_panels();
    return layout;
  }
  auto layout = RLayout::create(2, 1);
  layout.add(top).add(bottom).size(950, 820).fit_panels();
  return layout;
}

} // namespace datamunge::stats
