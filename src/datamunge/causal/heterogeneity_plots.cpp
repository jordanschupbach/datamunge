/// @file heterogeneity_plots.cpp
/// @brief C++ layout for the native conditional-effect and subgroup plot panels.

#include <datamunge/causal/heterogeneity_plots.h>
#include <datamunge/causal/heterogeneity_plots.hpp>

#include "../plot/detail/builder.hpp"

namespace datamunge::causal {

graphics::RLayout plot_heterogeneous_effects(const LinearCate& cate, const std::vector<SubgroupEffect>& subgroups,
                                            double ate, const std::vector<double>& truth) {
  std::vector<datamunge_causal_SubgroupEffect> groups;
  groups.reserve(subgroups.size());
  for (const auto& s : subgroups)
    groups.push_back({base::text(s.group), s.size, s.estimate, s.standard_error, s.lower, s.upper});
  auto left = graphics::RPlot::create();
  auto right = graphics::RPlot::create();
  {
    graphics::detail::Builder left_builder(left), right_builder(right);
    base::check(datamunge_causal_plot_heterogeneous_effects(left_builder.c(), right_builder.c(),
        base::cview(cate.cate), base::cview(cate.cate_lower), base::cview(cate.cate_upper),
        groups.data(), groups.size(), ate, base::cview(truth)));
  }
  auto layout = graphics::RLayout::create(1, groups.empty() ? 1 : 2);
  layout.add(left);
  if (!groups.empty()) layout.add(right);
  layout.size(groups.empty() ? 640 : 1200, 440).fit_panels();
  return layout;
}

} // namespace datamunge::causal
