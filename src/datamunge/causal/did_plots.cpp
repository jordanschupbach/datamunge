/// @file did_plots.cpp
/// @brief Event-study and group-trend figures (C++ wrappers over did_plots.h).

#include <datamunge/causal/did_plots.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/causal/did_plots.h>

#include "../plot/detail/builder.hpp"

#include <vector>

namespace datamunge::causal {

using graphics::RPlot;

/// @brief Helpers private to this file.
namespace {

/// @brief C copy of an aggregated effect.
datamunge_causal_AggregatedEffect to_c(const AggregatedEffect& e) noexcept {
  return datamunge_causal_AggregatedEffect{e.key, e.att, e.standard_error, e.lower, e.upper};
}

} // namespace

RPlot plot_event_study(const StaggeredDid& result, const std::vector<double>& truth) {
  std::vector<datamunge_causal_AggregatedEffect> es;
  es.reserve(result.event_study.size());
  for (const auto& e : result.event_study) es.push_back(to_c(e));
  const auto d = to_c(result.dynamic_overall);
  auto p = RPlot::create();
  graphics::detail::Builder b(p);
  base::check(datamunge_causal_plot_event_study(b.c(), es.data(), es.size(), &d, truth.data(), truth.size()));
  return p;
}

RPlot plot_did_trends(const std::vector<double>& unit, const std::vector<double>& period, const std::vector<double>& cohort,
                      const std::vector<double>& outcome) {
  auto p = RPlot::create();
  graphics::detail::Builder b(p);
  base::check(datamunge_causal_plot_did_trends(b.c(), unit.data(), unit.size(), period.data(), period.size(),
                                               cohort.data(), cohort.size(), outcome.data(), outcome.size()));
  return p;
}

} // namespace datamunge::causal
