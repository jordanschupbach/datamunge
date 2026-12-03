/// @file extreme_plots.cpp
/// @brief GEV and GPD diagnostics and threshold-choice plots: wrappers over extreme_plots.h.

#include <datamunge/stats/extreme_plots.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/extreme_plots.h>

#include "../plot/detail/builder.hpp"

#include <array>
#include <optional>

namespace datamunge::stats {

using graphics::RLayout;
using graphics::RPlot;

namespace {

/// The C view of a GPD fit (as gpd.cpp: at most a 2 x 2 covariance, missing entries 0).
datamunge_stats_GpdFit to_c(const GpdFit& fit) {
  datamunge_stats_GpdFit c{};
  c.threshold = fit.threshold;
  c.scale = fit.scale;
  c.shape = fit.shape;
  c.scale_se = fit.scale_se;
  c.shape_se = fit.shape_se;
  const auto rows = fit.covariance.rows(), cols = fit.covariance.cols();
  const std::size_t k = rows < 2 ? rows : 2;
  c.covariance_size = k;
  for (std::size_t i = 0; i < k; ++i)
    for (std::size_t j = 0; j < k; ++j) c.covariance[i * k + j] = i < rows && j < cols ? fit.covariance(i, j) : 0.0;
  c.log_likelihood = fit.log_likelihood;
  c.exceedances = fit.exceedances;
  c.observations = fit.observations;
  c.exceedance_rate = fit.exceedance_rate;
  c.exponential = fit.exponential;
  c.iterations = fit.iterations;
  c.converged = fit.converged;
  return c;
}

/// Builds @p N panels with @p f and lays them out.
template <std::size_t N, class F>
RLayout layout_of(std::size_t rows, std::size_t cols, std::size_t width, std::size_t height, F&& f) {
  std::array<RPlot, N> plots;
  for (auto& p : plots) p = RPlot::create();
  std::array<std::optional<graphics::detail::Builder>, N> builders;
  std::array<datamunge_plot_PlotBuilder*, N> ptrs{};
  for (std::size_t i = 0; i < N; ++i) ptrs[i] = builders[i].emplace(plots[i]).c();
  base::check(f(ptrs.data()));
  auto layout = RLayout::create(rows, cols);
  for (const auto& p : plots) layout.add(p);
  layout.size(width, height).fit_panels();
  return layout;
}

} // namespace

RLayout plot_gev_diagnostics(const GevFit& fit, const std::vector<double>& maxima, const std::vector<double>& periods,
                             double confidence) {
  return layout_of<4>(2, 2, 1100, 820, [&](datamunge_plot_PlotBuilder* const* panels) {
    return datamunge_stats_plot_gev_diagnostics(
        panels, fit.location, fit.scale, fit.shape, fit.log_likelihood,
        datamunge_cmat_f64_of(fit.covariance.data().data(), fit.covariance.rows(), fit.covariance.cols()),
        maxima.data(), maxima.size(), periods.data(), periods.size(), confidence);
  });
}

RLayout plot_gpd_diagnostics(const GpdFit& fit, const std::vector<double>& data, double per_period,
                             const std::vector<double>& periods, double confidence, double extremal_index) {
  const auto c = to_c(fit);
  return layout_of<4>(2, 2, 1100, 820, [&](datamunge_plot_PlotBuilder* const* panels) {
    return datamunge_stats_plot_gpd_diagnostics(panels, &c, data.data(), data.size(), per_period, periods.data(),
                                                periods.size(), confidence, extremal_index);
  });
}

RLayout plot_threshold_choice(const std::vector<ThresholdDiagnostic>& diagnostics) {
  std::vector<datamunge_stats_ThresholdDiagnostic> d;
  d.reserve(diagnostics.size());
  for (const auto& t : diagnostics)
    d.push_back({t.threshold, t.exceedances, t.mean_excess, t.mean_excess_lower, t.mean_excess_upper, t.shape,
                 t.shape_lower, t.shape_upper, t.modified_scale, t.modified_scale_lower, t.modified_scale_upper});
  return layout_of<3>(1, 3, 1260, 420, [&](datamunge_plot_PlotBuilder* const* panels) {
    return datamunge_stats_plot_threshold_choice(panels, d.data(), d.size());
  });
}

} // namespace datamunge::stats
