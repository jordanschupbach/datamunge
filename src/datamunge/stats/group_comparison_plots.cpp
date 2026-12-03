/// @file group_comparison_plots.cpp
/// @brief Pairwise group tests and the group comparison plot (wrappers over
///        group_comparison_plots.h).

#include <datamunge/stats/group_comparison_plots.hpp>

#include <datamunge/base/alloc.h>
#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/group_comparison_plots.h>

#include "../plot/detail/builder.hpp"

#include <type_traits>

namespace datamunge::stats {

static_assert(std::is_standard_layout_v<GroupPairTest> && sizeof(GroupPairTest) == sizeof(datamunge_stats_GroupPairTest));
static_assert(offsetof(GroupPairTest, second) == offsetof(datamunge_stats_GroupPairTest, second));
static_assert(offsetof(GroupPairTest, estimate) == offsetof(datamunge_stats_GroupPairTest, estimate));
static_assert(offsetof(GroupPairTest, p_adjusted) == offsetof(datamunge_stats_GroupPairTest, p_adjusted));

namespace {

struct GroupViews {
  std::vector<const double*> data;
  std::vector<std::size_t> sizes;
  explicit GroupViews(const std::vector<std::vector<double>>& groups) {
    data.reserve(groups.size()), sizes.reserve(groups.size());
    for (const auto& g : groups) data.push_back(g.data()), sizes.push_back(g.size());
  }
};

} // namespace

std::vector<GroupPairTest> pairwise_group_tests(const std::vector<std::vector<double>>& groups, PairwiseTest test,
                                                PAdjustMethod adjust) {
  const GroupViews v(groups);
  datamunge_stats_GroupPairTest* out = nullptr;
  std::size_t n = 0;
  base::check(datamunge_stats_pairwise_group_tests(v.data.data(), v.sizes.data(), groups.size(),
                                                   static_cast<datamunge_stats_PairwiseTest>(test),
                                                   static_cast<datamunge_stats_PAdjustMethod>(adjust), &out, &n));
  std::vector<GroupPairTest> r(n);
  for (std::size_t i = 0; i < n; ++i)
    r[i] = {out[i].first, out[i].second, out[i].estimate, out[i].statistic, out[i].p_value, out[i].p_adjusted};
  datamunge_free(out);
  return r;
}

graphics::RPlot plot_group_comparison(const std::vector<std::vector<double>>& groups, const std::vector<std::string>& names,
                                      PairwiseTest test, PAdjustMethod adjust, GroupPlotStyle style, double alpha,
                                      bool significant_only, std::uint64_t seed) {
  const GroupViews v(groups);
  const graphics::detail::TextArray n(names);
  auto p = graphics::RPlot::create();
  graphics::detail::Builder b(p);
  base::check(datamunge_stats_plot_group_comparison(
      b.c(), v.data.data(), v.sizes.data(), groups.size(), n.data(), n.size(),
      static_cast<datamunge_stats_PairwiseTest>(test), static_cast<datamunge_stats_PAdjustMethod>(adjust),
      static_cast<datamunge_stats_GroupPlotStyle>(style), alpha, significant_only ? 1 : 0, seed));
  return p;
}

} // namespace datamunge::stats
