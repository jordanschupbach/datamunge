/// @file dependence_plots.cpp
/// @brief Correlation heatmap, partial-correlation network and distance-correlation matrix:
/// wrappers over dependence_plots.h.

#include <datamunge/stats/dependence_plots.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/dependence_plots.h>

#include "../plot/detail/builder.hpp"

namespace datamunge::stats {

using graphics::RPlot;

namespace {

std::vector<datamunge_cvec_f64> column_views(const std::vector<std::vector<double>>& columns) {
  std::vector<datamunge_cvec_f64> out;
  out.reserve(columns.size());
  for (const auto& c : columns) out.push_back(datamunge_cvec_f64{c.data(), c.size(), 1});
  return out;
}

template <class F> RPlot build(const std::vector<std::vector<double>>& columns, const std::vector<std::string>& names, F&& f) {
  const auto cols = column_views(columns);
  const graphics::detail::TextArray nm(names);
  auto p = RPlot::create();
  graphics::detail::Builder b(p);
  base::check(f(b.c(), cols.data(), cols.size(), nm.data(), nm.size()));
  return p;
}

} // namespace

RPlot plot_correlation_matrix(const std::vector<std::vector<double>>& columns, const std::vector<std::string>& names,
                              double confidence) {
  return build(columns, names, [&](auto* b, const auto* c, std::size_t k, const auto* n, std::size_t nn) {
    return datamunge_stats_plot_correlation_matrix(b, c, k, n, nn, confidence);
  });
}

RPlot plot_partial_correlation_network(const std::vector<std::vector<double>>& columns, const std::vector<std::string>& names,
                                       double alpha) {
  return build(columns, names, [&](auto* b, const auto* c, std::size_t k, const auto* n, std::size_t nn) {
    return datamunge_stats_plot_partial_correlation_network(b, c, k, n, nn, alpha);
  });
}

RPlot plot_distance_correlation_matrix(const std::vector<std::vector<double>>& columns, const std::vector<std::string>& names,
                                       double alpha) {
  return build(columns, names, [&](auto* b, const auto* c, std::size_t k, const auto* n, std::size_t nn) {
    return datamunge_stats_plot_distance_correlation_matrix(b, c, k, n, nn, alpha);
  });
}

} // namespace datamunge::stats
