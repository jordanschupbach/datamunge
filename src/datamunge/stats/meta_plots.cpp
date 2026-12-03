/// @file meta_plots.cpp
/// @brief Meta-analysis plots (wrappers over the C API in meta_plots.h).

#include <datamunge/stats/meta_plots.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/meta_plots.h>

#include "../plot/detail/builder.hpp"

namespace datamunge::stats {

using graphics::RPlot;
using graphics::detail::TextArray;

namespace {

datamunge_stats_RandomEffectsOptions to_c(const RandomEffectsOptions& o) {
  return {static_cast<int>(o.estimator), o.confidence, static_cast<int>(o.inference), o.t_prediction ? 1 : 0,
          o.max_iterations, o.tolerance};
}

/// @brief Builds a fresh plot through @p f(builder).
template <class F>
RPlot build(F&& f) {
  auto result = RPlot::create();
  graphics::detail::Builder b(result);
  base::check(f(b.c()));
  return result;
}

} // namespace

RPlot plot_forest(const std::vector<double>& effects, const std::vector<double>& variances, const MetaAnalysis& fit,
                  const std::vector<std::string>& labels, bool ratio_scale, const std::string& x_label,
                  double confidence) {
  datamunge_stats_MetaAnalysis c{};
  c.k = fit.weights.size();
  c.estimate = fit.estimate;
  c.lower = fit.lower;
  c.upper = fit.upper;
  c.weights = const_cast<double*>(fit.weights.data()); // borrowed, read only
  c.i2 = fit.i2;
  c.tau2 = fit.tau2;
  c.tau2_lower = fit.tau2_lower;
  c.prediction_lower = fit.prediction_lower;
  c.prediction_upper = fit.prediction_upper;
  const TextArray l(labels);
  return build([&](datamunge_plot_PlotBuilder* b) {
    return datamunge_stats_plot_forest(b, effects.data(), effects.size(), variances.data(), variances.size(), &c,
                                       l.data(), l.size(), ratio_scale, base::text(x_label), confidence);
  });
}

RPlot plot_funnel(const std::vector<double>& effects, const std::vector<double>& variances, const MetaAnalysis& fit,
                  bool ratio_scale) {
  return build([&](datamunge_plot_PlotBuilder* b) {
    return datamunge_stats_plot_funnel(b, effects.data(), effects.size(), variances.data(), variances.size(),
                                       fit.estimate, ratio_scale);
  });
}

RPlot plot_baujat(const std::vector<double>& effects, const std::vector<double>& variances,
                  const std::vector<std::string>& labels) {
  const TextArray l(labels);
  return build([&](datamunge_plot_PlotBuilder* b) {
    return datamunge_stats_plot_baujat(b, effects.data(), effects.size(), variances.data(), variances.size(), l.data(),
                                       l.size());
  });
}

RPlot plot_galbraith(const std::vector<double>& effects, const std::vector<double>& variances,
                     const std::vector<std::string>& labels) {
  const TextArray l(labels);
  return build([&](datamunge_plot_PlotBuilder* b) {
    return datamunge_stats_plot_galbraith(b, effects.data(), effects.size(), variances.data(), variances.size(),
                                          l.data(), l.size());
  });
}

RPlot plot_labbe(const std::vector<double>& treatment_events, const std::vector<double>& treatment_size,
                 const std::vector<double>& control_events, const std::vector<double>& control_size, double pooled_ratio,
                 bool log_scale) {
  return build([&](datamunge_plot_PlotBuilder* b) {
    return datamunge_stats_plot_labbe(b, treatment_events.data(), treatment_events.size(), treatment_size.data(),
                                      treatment_size.size(), control_events.data(), control_events.size(),
                                      control_size.data(), control_size.size(), pooled_ratio, log_scale);
  });
}

RPlot plot_leave_one_out(const std::vector<double>& effects, const std::vector<double>& variances,
                         const RandomEffectsOptions& options, const std::vector<std::string>& labels, bool ratio_scale) {
  const auto o = to_c(options);
  const TextArray l(labels);
  return build([&](datamunge_plot_PlotBuilder* b) {
    return datamunge_stats_plot_leave_one_out(b, effects.data(), effects.size(), variances.data(), variances.size(),
                                              &o, l.data(), l.size(), ratio_scale);
  });
}

RPlot plot_cumulative_meta(const std::vector<double>& effects, const std::vector<double>& variances,
                           const RandomEffectsOptions& options, const std::vector<std::string>& labels,
                           bool ratio_scale) {
  const auto o = to_c(options);
  const TextArray l(labels);
  return build([&](datamunge_plot_PlotBuilder* b) {
    return datamunge_stats_plot_cumulative_meta(b, effects.data(), effects.size(), variances.data(),
                                                variances.size(), &o, l.data(), l.size(), ratio_scale);
  });
}

} // namespace datamunge::stats
