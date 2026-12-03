/// @file contingency_plots.cpp
/// @brief Mosaic, association and fourfold displays: wrappers over contingency_plots.h.

#include <datamunge/stats/contingency_plots.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/contingency_plots.h>

#include "../plot/detail/builder.hpp"

#include <deque>

namespace datamunge::stats {

using graphics::RLayout;
using graphics::RPlot;

namespace {

datamunge_text text_of(const std::string& s) noexcept { return datamunge_text{s.data(), s.size()}; }

} // namespace

std::vector<double> pearson_residuals(const std::vector<double>& table, std::size_t nrows, std::size_t ncols) {
  std::vector<double> out(table.size(), 0.0);
  base::check(datamunge_stats_pearson_residuals(table.data(), table.size(), nrows, ncols, out.data()));
  return out;
}

RPlot plot_mosaic(const std::vector<double>& table, std::size_t nrows, std::size_t ncols,
                  const std::vector<std::string>& row_names, const std::vector<std::string>& col_names,
                  const std::string& row_label, const std::string& col_label) {
  const graphics::detail::TextArray rn(row_names), cn(col_names);
  auto p = RPlot::create();
  graphics::detail::Builder b(p);
  base::check(datamunge_stats_plot_mosaic(b.c(), table.data(), table.size(), nrows, ncols, rn.data(), rn.size(),
                                          cn.data(), cn.size(), text_of(row_label), text_of(col_label)));
  return p;
}

RPlot plot_association(const std::vector<double>& table, std::size_t nrows, std::size_t ncols,
                       const std::vector<std::string>& row_names, const std::vector<std::string>& col_names,
                       const std::string& row_label, const std::string& col_label) {
  const graphics::detail::TextArray rn(row_names), cn(col_names);
  auto p = RPlot::create();
  graphics::detail::Builder b(p);
  base::check(datamunge_stats_plot_association(b.c(), table.data(), table.size(), nrows, ncols, rn.data(),
                                               rn.size(), cn.data(), cn.size(), text_of(row_label),
                                               text_of(col_label)));
  return p;
}

RLayout plot_fourfold(const std::vector<std::array<double, 4>>& tables, const std::vector<std::string>& strata,
                      const std::vector<std::string>& row_names, const std::vector<std::string>& col_names, double confidence,
                      std::size_t columns) {
  const graphics::detail::TextArray sn(strata), rn(row_names), cn(col_names);
  std::vector<double> flat;
  flat.reserve(4 * tables.size());
  for (const auto& t : tables) flat.insert(flat.end(), t.begin(), t.end());
  std::vector<RPlot> panels;
  panels.reserve(tables.size());
  std::deque<graphics::detail::Builder> builders;
  std::vector<datamunge_plot_PlotBuilder*> ptrs;
  ptrs.reserve(tables.size());
  for (std::size_t t = 0; t < tables.size(); ++t) {
    panels.push_back(RPlot::create());
    ptrs.push_back(builders.emplace_back(panels.back()).c());
  }
  std::size_t rows = 0, cols = 0;
  base::check(datamunge_stats_plot_fourfold(ptrs.data(), flat.data(), tables.size(), sn.data(), sn.size(), rn.data(),
                                            rn.size(), cn.data(), cn.size(), confidence, columns, &rows, &cols));
  auto layout = RLayout::create(rows, cols);
  for (const auto& p : panels) layout.add(p);
  return layout;
}

} // namespace datamunge::stats
