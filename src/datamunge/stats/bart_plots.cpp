/// @file bart_plots.cpp
/// @brief Residual-SD, tree-size, variable-inclusion and partial-dependence figures for BART
///        (wrapper over bart_plots.h; the model calls and the layout stay here).

#include <datamunge/stats/bart_plots.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/bart_plots.h>

#include "../plot/detail/builder.hpp"
#include "model_plot_helpers.hpp"

#include <algorithm>

namespace datamunge::stats {

using graphics::RLayout;
using graphics::RPlot;

namespace {

datamunge_cmat_f64 cview(const linalg::DenseMatrix<double>& m) noexcept {
  return datamunge_cmat_f64_of(m.data().data(), m.rows(), m.cols());
}

template <class F>
RPlot panel(F&& draw) {
  auto pl = RPlot::create();
  graphics::detail::Builder b(pl);
  base::check(draw(b.c()));
  return pl;
}

} // namespace

RLayout plot_bart(const BART& model, const linalg::DenseMatrix<double>& x, const std::vector<std::string>& names,
                  const std::vector<std::size_t>& dependence, std::size_t grid_points) {
  const std::size_t p = x.cols();
  const auto splits = model.variable_split_counts();
  base::check(datamunge_stats_plot_bart_check(p, names.size(), grid_points, dependence.data(), dependence.size(),
                                              splits.cols()));
  const graphics::detail::TextArray labels(names);
  const std::size_t panels = 3 + dependence.size(), cols = plot_detail::grid_cols(panels), rows = (panels + cols - 1) / cols;
  auto layout = RLayout::create(rows, cols);

  const auto& sigma = model.noise_sd_draws();
  layout.add(panel([&](auto* b) { return datamunge_stats_plot_bart_noise_sd(b, sigma.data(), sigma.size()); }));

  {
    std::vector<std::size_t> leaves;
    for (const auto& draw : model.tree_leaf_counts()) leaves.insert(leaves.end(), draw.begin(), draw.end());
    layout.add(panel([&](auto* b) { return datamunge_stats_plot_bart_tree_sizes(b, leaves.data(), leaves.size()); }));
  }

  layout.add(panel([&](auto* b) {
    return datamunge_stats_plot_bart_inclusion(b, cview(splits), labels.data(), labels.size());
  }));

  const datamunge_cmat_f64 xv = cview(x);
  for (auto j : dependence) {
    std::vector<double> grid(std::max(x.rows(), grid_points));
    std::size_t g = 0;
    int banded = 0;
    base::check(datamunge_stats_bart_dependence_grid(xv, j, grid_points, grid.data(), &g, &banded));
    grid.resize(g);
    linalg::DenseMatrix<double> query(x.rows() * g, p);
    datamunge_stats_bart_dependence_query(xv, j, grid.data(), g, query.data().data());
    const auto draws = model.posterior_draws(query);
    layout.add(panel([&](auto* b) {
      return datamunge_stats_plot_bart_dependence(b, grid.data(), g, banded, cview(draws), x.rows(),
                                                  base::text(names[j]));
    }));
  }
  layout.size(static_cast<int>(420 * cols), static_cast<int>(380 * rows + 40)).fit_panels();
  return layout;
}

} // namespace datamunge::stats
