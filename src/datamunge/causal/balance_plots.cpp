/// @file balance_plots.cpp
/// @brief C++ adapters for the native causal diagnostic panels.

#include <datamunge/causal/balance_plots.h>
#include <datamunge/causal/balance_plots.hpp>

#include "../plot/detail/builder.hpp"

namespace datamunge::causal {

graphics::RLayout plot_balance(const std::vector<CovariateBalance>& samples, const std::vector<std::string>& sample_names,
                               const std::vector<std::string>& covariates, double threshold) {
  std::vector<datamunge_causal_BalanceView> native;
  native.reserve(samples.size());
  for (const auto& s : samples)
    native.push_back({base::cview(s.standardized_difference), base::cview(s.variance_ratio)});
  const graphics::detail::TextArray names(sample_names), covariate_names(covariates);
  auto differences = graphics::RPlot::create();
  auto ratios = graphics::RPlot::create();
  {
    graphics::detail::Builder left(differences), right(ratios);
    base::check(datamunge_causal_plot_balance(left.c(), right.c(), native.data(), native.size(),
        names.data(), names.size(), covariate_names.data(), covariate_names.size(), threshold));
  }
  auto layout = graphics::RLayout::create(1, 2);
  layout.add(differences).add(ratios)
      .size(1200, static_cast<int>(std::max<std::size_t>(380, 140 + 40 * covariates.size()))).fit_panels();
  return layout;
}

graphics::RPlot plot_propensity_overlap(const std::vector<double>& propensity, const std::vector<int>& treatment,
                                        const std::vector<double>& weights, std::size_t bins) {
  auto plot = graphics::RPlot::create();
  graphics::detail::Builder builder(plot);
  base::check(datamunge_causal_plot_propensity_overlap(builder.c(), base::cview(propensity),
      treatment.data(), treatment.size(), base::cview(weights), bins));
  return plot;
}

graphics::RPlot plot_weights(const std::vector<double>& weights, const std::vector<int>& treatment,
                             const std::vector<double>& truncation) {
  auto plot = graphics::RPlot::create();
  graphics::detail::Builder builder(plot);
  base::check(datamunge_causal_plot_weights(builder.c(), base::cview(weights), treatment.data(), treatment.size(),
      base::cview(truncation)));
  return plot;
}

} // namespace datamunge::causal
