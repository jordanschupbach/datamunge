/// @file multiple_comparison_plots.cpp
/// @brief C++ wrappers over the C API in multiple_comparison_plots.h.

#include <datamunge/stats/multiple_comparison_plots.h>
#include <datamunge/stats/multiple_comparison_plots.hpp>

#include "../plot/detail/builder.hpp"
#include <datamunge/base/bridge.hpp>

#include <vector>

namespace datamunge::stats {
/// @brief Conversions to the C API.
namespace {

/// @brief Borrowed C text of @p s.
datamunge_text text(const std::string& s) { return datamunge_text{s.data(), s.size()}; }

/// @brief Borrowed C texts of @p names.
std::vector<datamunge_text> texts(const std::vector<std::string>& names) {
  std::vector<datamunge_text> v;
  v.reserve(names.size());
  for (const auto& n : names) v.push_back(text(n));
  return v;
}

/// @brief Runs @p draw on the builder of a new plot.
template <class F>
graphics::RPlot build(F&& draw) {
  auto                      plot = graphics::RPlot::create();
  graphics::detail::Builder b(plot);
  base::check(draw(b.c()));
  return plot;
}

} // namespace

graphics::RPlot plot_simultaneous_intervals(const std::vector<SimultaneousInterval>& intervals, double confidence,
                                            const std::string& title, const std::string& x_label) {
  std::vector<datamunge_stats_SimultaneousInterval> c;
  c.reserve(intervals.size());
  for (const auto& i : intervals) c.push_back({text(i.label), i.estimate, i.lower, i.upper, i.p_adjusted});
  return build([&](datamunge_plot_PlotBuilder* p) {
    return datamunge_stats_plot_simultaneous_intervals(p, c.data(), c.size(), confidence, text(title), text(x_label));
  });
}

graphics::RPlot plot_dunnett(const DunnettResult& result, const std::vector<std::string>& names, std::size_t control,
                             double confidence) {
  std::vector<datamunge_stats_DunnettComparison> c;
  c.reserve(result.comparisons.size());
  for (const auto& d : result.comparisons)
    c.push_back({d.treatment, d.estimate, d.std_error, d.statistic, d.p_value, d.conf_low, d.conf_high});
  const auto n = texts(names);
  return build([&](datamunge_plot_PlotBuilder* p) {
    return datamunge_stats_plot_dunnett(p, c.data(), c.size(), n.data(), n.size(), control, confidence);
  });
}

graphics::RPlot plot_games_howell(const std::vector<GamesHowellComparison>& comparisons,
                                  const std::vector<std::string>& names, double confidence) {
  std::vector<datamunge_stats_GamesHowellComparison> c;
  c.reserve(comparisons.size());
  for (const auto& g : comparisons)
    c.push_back({g.group1, g.group2, g.difference, g.degrees_of_freedom, g.lower, g.upper, g.p_adjusted});
  const auto n = texts(names);
  return build([&](datamunge_plot_PlotBuilder* p) {
    return datamunge_stats_plot_games_howell(p, c.data(), c.size(), n.data(), n.size(), confidence);
  });
}

graphics::RPlot plot_dunn(const std::vector<double>& values, const std::vector<std::size_t>& group_sizes,
                          const std::vector<std::string>& names, double confidence, PAdjustMethod adjustment) {
  const auto n = texts(names);
  return build([&](datamunge_plot_PlotBuilder* p) {
    return datamunge_stats_plot_dunn(p, values.data(), values.size(), group_sizes.data(), group_sizes.size(), n.data(),
                                     n.size(), confidence, static_cast<datamunge_stats_PAdjustMethod>(adjustment));
  });
}

} // namespace datamunge::stats
