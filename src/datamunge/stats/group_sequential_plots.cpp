/// @file group_sequential_plots.cpp
/// @brief Boundary and spending plots (C++ wrapper over group_sequential_plots.h).

#include <datamunge/stats/group_sequential_plots.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/group_sequential_plots.h>

#include "../plot/detail/builder.hpp"

namespace datamunge::stats {

/// @brief Helpers private to this file.
namespace {

/// @brief C copy of a spending function.
datamunge_stats_AlphaSpending to_c(const AlphaSpending& s) noexcept {
  return {static_cast<datamunge_stats_SpendingFunction>(s.function), s.alpha, s.parameter};
}

} // namespace

graphics::RLayout plot_group_sequential(const FutilityDesign& design, const std::vector<double>& observed_z) {
  const auto as = to_c(design.alpha_spending), bs = to_c(design.beta_spending);
  auto b = graphics::RPlot::create();
  auto s = graphics::RPlot::create();
  {
    graphics::detail::Builder bb(b), sb(s);
    base::check(datamunge_stats_plot_group_sequential(
        bb.c(), sb.c(), design.fractions.data(), design.fractions.size(), design.efficacy.data(),
        design.efficacy.size(), design.futility.data(), design.futility.size(), design.cumulative_alpha.data(),
        design.cumulative_alpha.size(), &as, &bs, design.inflation, observed_z.data(), observed_z.size()));
  }
  auto layout = graphics::RLayout::create(1, 2);
  layout.add(b).add(s).size(1200, 460).fit_panels();
  return layout;
}

} // namespace datamunge::stats
