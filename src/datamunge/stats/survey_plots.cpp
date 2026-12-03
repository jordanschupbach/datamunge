/// @file survey_plots.cpp
/// @brief Domain estimate and calibration weight displays (wrappers over survey_plots.h).

#include <datamunge/stats/survey_plots.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/survey_plots.h>

#include "../plot/detail/builder.hpp"

#include <memory>

namespace datamunge::stats {

using graphics::RLayout;
using graphics::RPlot;

RPlot plot_survey_domains(const SurveyDesign& design, const std::vector<double>& y, const std::vector<std::vector<bool>>& domains,
                          const std::vector<std::string>& names, const std::vector<double>& truth, const std::string& x_label) {
  const datamunge_stats_SurveyDesign d{design.weights.data(),         design.weights.size(),
                                       design.strata.data(),          design.strata.size(),
                                       design.clusters.data(),        design.clusters.size(),
                                       design.population_psus.data(), design.population_psus.size(),
                                       static_cast<datamunge_stats_LonelyPsu>(design.lonely_psu), design.confidence};
  std::vector<std::unique_ptr<bool[]>> masks;
  std::vector<const bool*> ptrs;
  std::vector<std::size_t> sizes;
  masks.reserve(domains.size());
  for (const auto& m : domains) {
    auto flags = std::make_unique<bool[]>(m.size() ? m.size() : 1);
    for (std::size_t i = 0; i < m.size(); ++i) flags[i] = m[i];
    ptrs.push_back(flags.get());
    sizes.push_back(m.size());
    masks.push_back(std::move(flags));
  }
  const graphics::detail::TextArray n(names);
  auto p = RPlot::create();
  graphics::detail::Builder b(p);
  base::check(datamunge_stats_plot_survey_domains(b.c(), &d, y.data(), y.size(), ptrs.data(), sizes.data(), ptrs.size(),
                                                  n.data(), n.size(), truth.data(), truth.size(), base::text(x_label)));
  return p;
}

RLayout plot_calibration_weights(const std::vector<double>& base_weights, const CalibrationResult& result, double lower,
                                 double upper, const std::vector<double>& covariate, const std::string& covariate_name) {
  auto h = RPlot::create();
  {
    graphics::detail::Builder b(h);
    base::check(datamunge_stats_plot_calibration_factors(b.c(), base_weights.data(), base_weights.size(),
                                                         result.g.data(), result.g.size(), result.weights.data(),
                                                         result.weights.size(), lower, upper, covariate.size()));
  }
  auto layout = RLayout::create(1, covariate.empty() ? 1 : 2);
  layout.add(h);
  if (!covariate.empty()) {
    auto s = RPlot::create();
    {
      graphics::detail::Builder b(s);
      base::check(datamunge_stats_plot_calibration_scatter(b.c(), result.g.data(), covariate.data(), covariate.size(),
                                                           lower, upper, base::text(covariate_name)));
    }
    layout.add(s);
  }
  return layout;
}

} // namespace datamunge::stats
