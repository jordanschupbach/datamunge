/// @file sensitivity_plots.cpp
/// @brief Rosenbaum bound and E-value figures (C++ wrappers over sensitivity_plots.h).

#include <datamunge/causal/sensitivity_plots.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/causal/sensitivity_plots.h>

#include "../plot/detail/builder.hpp"

namespace datamunge::causal {

using graphics::RPlot;

RPlot plot_rosenbaum(const std::vector<RosenbaumBound>& bounds, double alpha) {
  std::vector<datamunge_causal_RosenbaumBound> c;
  c.reserve(bounds.size());
  for (const auto& b : bounds)
    c.push_back({b.gamma, b.statistic, b.expectation, b.variance, b.deviate, b.p_upper, b.p_lower});
  auto p = RPlot::create();
  graphics::detail::Builder b(p);
  base::check(datamunge_causal_plot_rosenbaum(b.c(), c.data(), c.size(), alpha));
  return p;
}

RPlot plot_evalue(double risk_ratio, double lower, double upper, const std::vector<double>& benchmark_exposure,
                  const std::vector<double>& benchmark_outcome, const std::vector<std::string>& benchmark_names) {
  const graphics::detail::TextArray names(benchmark_names);
  auto p = RPlot::create();
  graphics::detail::Builder b(p);
  base::check(datamunge_causal_plot_evalue(b.c(), risk_ratio, lower, upper, benchmark_exposure.data(),
                                           benchmark_exposure.size(), benchmark_outcome.data(),
                                           benchmark_outcome.size(), names.data(), names.size()));
  return p;
}

} // namespace datamunge::causal
