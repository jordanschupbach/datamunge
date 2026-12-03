/// @file weak_iv_plots.cpp
/// @brief First stage and Anderson–Rubin p-value function (C++ wrapper over weak_iv_plots.h).

#include <datamunge/causal/weak_iv_plots.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/causal/weak_iv_plots.h>

#include "../plot/detail/builder.hpp"

namespace datamunge::causal {

using graphics::RLayout;
using graphics::RPlot;

RLayout plot_weak_iv(const std::vector<double>& outcome, const std::vector<double>& endogenous,
                     const linalg::DenseMatrix<double>& instruments, const linalg::DenseMatrix<double>& controls,
                     const WeakIvOptions& options, const std::vector<double>& beta_grid) {
  const datamunge_causal_WeakIvOptions o{options.null_value, options.alpha, options.intercept};
  auto first = RPlot::create();
  auto ar = RPlot::create();
  {
    graphics::detail::Builder fb(first), ab(ar);
    base::check(datamunge_causal_plot_weak_iv(fb.c(), ab.c(), outcome.data(), outcome.size(), endogenous.data(),
                                              endogenous.size(), instruments.data().data(), instruments.rows(),
                                              instruments.cols(), controls.data().data(), controls.rows(),
                                              controls.cols(), &o, beta_grid.data(), beta_grid.size()));
  }
  auto layout = RLayout::create(1, 2);
  layout.add(first).add(ar).size(1200, 440).fit_panels();
  return layout;
}

} // namespace datamunge::causal
