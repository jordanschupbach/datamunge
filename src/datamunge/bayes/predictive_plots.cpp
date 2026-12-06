/// @file predictive_plots.cpp
/// @brief C++ callback, container and layout adapters for native predictive figures.

#include <datamunge/bayes/predictive_plots.h>
#include <datamunge/bayes/predictive_plots.hpp>

#include "../plot/detail/builder.hpp"

#include <array>
#include <stdexcept>

namespace datamunge::bayes {

/// @brief Conversions shared by the predictive plot wrappers.
namespace {

/// @brief Keeps original C++ vector references available to the statistic callback.
struct StatisticContext {
  const PredictiveStatistic& statistic;  ///< Original callable.
  const std::vector<double>& observations; ///< Original observed vector.
  const Replicates& replicates;            ///< Original replicate vectors.
};

/// @brief Runs the C++ statistic without unwinding through the C plot code.
datamunge_status statistic_callback(void* user, const datamunge_bayes_PredictiveData*, double* observed, double* out) {
  const auto& context = *static_cast<StatisticContext*>(user);
  return base::guard([&] {
    *observed = context.statistic(context.observations);
    for (const auto& row : context.replicates) *out++ = context.statistic(row);
  });
}

/// @brief Adapts a PSIS result without depending on the layout of its C++ records.
struct LooView {
  std::vector<datamunge_bayes_PsisLooPoint> points; ///< Native pointwise records.
  datamunge_bayes_LooPlotView view;               ///< View borrowing the adapted records.

  /// @brief Copies the records and the headline statistics used by the figures.
  explicit LooView(const PsisLooResult& result) {
    points.reserve(result.pointwise.size());
    for (const auto& p : result.pointwise) points.push_back({p.elpd, p.effective_parameters, p.pareto_k, p.effective_sample_size});
    view = {points.data(), points.size(), result.k_threshold, result.elpd_loo, result.se_elpd_loo};
  }
};

} // namespace

graphics::RPlot plot_ppc_density(const std::vector<double>& y, const Replicates& yrep, std::size_t max_draws, bool discrete) {
  const auto rows = graphics::detail::rows(yrep);
  const datamunge_bayes_PredictiveData data{base::cview(y), rows.data(), rows.size()};
  auto plot = graphics::RPlot::create();
  graphics::detail::Builder builder(plot);
  base::check(datamunge_bayes_plot_ppc_density(builder.c(), &data, max_draws, discrete));
  return plot;
}

graphics::RPlot plot_ppc_statistic(const std::vector<double>& y, const Replicates& yrep,
    const PredictiveStatistic& statistic, const std::string& name) {
  std::array<datamunge_cvec_f64, 256> scratch;
  std::vector<datamunge_cvec_f64> overflow;
  auto* rows = scratch.data();
  if (yrep.size() > scratch.size()) {
    overflow.resize(yrep.size());
    rows = overflow.data();
  }
  for (std::size_t i = 0; i < yrep.size(); ++i) rows[i] = base::cview(yrep[i]);
  const datamunge_bayes_PredictiveData data{base::cview(y), rows, yrep.size()};
  StatisticContext context{statistic, y, yrep};
  auto plot = graphics::RPlot::create();
  graphics::detail::Builder builder(plot);
  base::check(datamunge_bayes_plot_ppc_statistic(builder.c(), &data, statistic ? statistic_callback : nullptr,
      &context, base::text(name)));
  return plot;
}

graphics::RPlot plot_predictive_intervals(const std::vector<double>& y, const Replicates& yrep,
    const std::vector<double>& x, const std::string& x_label) {
  const auto rows = graphics::detail::rows(yrep);
  const datamunge_bayes_PredictiveData data{base::cview(y), rows.data(), rows.size()};
  auto plot = graphics::RPlot::create();
  graphics::detail::Builder builder(plot);
  base::check(datamunge_bayes_plot_predictive_intervals(builder.c(), &data, base::cview(x), base::text(x_label)));
  return plot;
}

graphics::RLayout plot_loo_pit(const std::vector<double>& pit, double alpha, std::size_t bins) {
  auto histogram = graphics::RPlot::create(), ecdf = graphics::RPlot::create();
  graphics::detail::Builder a(histogram), b(ecdf);
  base::check(datamunge_bayes_plot_loo_pit(a.c(), b.c(), base::cview(pit), alpha, bins));
  auto layout = graphics::RLayout::create(1, 2);
  layout.add(histogram).add(ecdf).size(1200, 440).fit_panels();
  return layout;
}

graphics::RPlot plot_pareto_k(const PsisLooResult& loo, const std::vector<double>& x, const std::string& x_label) {
  const LooView native(loo);
  auto plot = graphics::RPlot::create();
  graphics::detail::Builder builder(plot);
  base::check(datamunge_bayes_plot_pareto_k(builder.c(), &native.view, base::cview(x), base::text(x_label)));
  return plot;
}

graphics::RPlot plot_model_comparison(const std::vector<PsisLooResult>& models, const std::vector<std::string>& names) {
  if (models.size() < 2 || names.size() != models.size())
    throw std::invalid_argument("plot_model_comparison: need at least 2 models, each named");
  std::vector<LooView> native;
  std::vector<datamunge_bayes_LooPlotView> views;
  native.reserve(models.size());
  views.reserve(models.size());
  for (const auto& model : models) views.push_back(native.emplace_back(model).view);
  const graphics::detail::TextArray labels(names);
  auto plot = graphics::RPlot::create();
  graphics::detail::Builder builder(plot);
  base::check(datamunge_bayes_plot_model_comparison(builder.c(), views.data(), labels.data(), views.size()));
  return plot;
}

graphics::RLayout plot_sbc(const SbcResult& result, const std::vector<std::string>& names, double alpha) {
  const auto n = result.parameters.size();
  if (!n || names.size() != n) throw std::invalid_argument("plot_sbc: need one name per parameter");
  if (n > (SIZE_MAX - 60) / 380) throw std::length_error("plot_sbc: too many parameters");
  auto layout = graphics::RLayout::create(n, 2);
  for (std::size_t k = 0; k < n; ++k) {
    const auto& p = result.parameters[k];
    auto histogram = graphics::RPlot::create(), ecdf = graphics::RPlot::create();
    graphics::detail::Builder a(histogram), b(ecdf);
    const auto ranks = datamunge_cvec_sz_of(p.ranks.data(), p.ranks.size());
    base::check(datamunge_bayes_plot_sbc_parameter(a.c(), b.c(), ranks, result.posterior_draws, p.histogram.size(),
        p.chi_squared_p_value, p.mean_rank_fraction, base::text(names[k]), alpha));
    layout.add(histogram).add(ecdf);
  }
  layout.size(1200, 380 * n + 60).fit_panels();
  return layout;
}

} // namespace datamunge::bayes
