/// @file regression_plots.cpp
/// @brief C++ plot adapters and callable bridges for native regression diagnostics.

#include <datamunge/stats/regression_plots.hpp>
#include <datamunge/stats/regression_plots.h>

#include "../plot/detail/builder.hpp"

#include <stdexcept>

namespace datamunge::stats {

/// @brief Conversions and callback bridges for regression diagnostics.
namespace {

using base::cview;
using base::text;
using graphics::RPlot;
using graphics::detail::Builder;
using graphics::detail::TextArray;

/// @brief Borrows label storage and copies the diagnostic switches.
datamunge_stats_RegressionPlotOptions view(const RegressionPlotOptions& o) {
  return {text(o.title), text(o.x_label), text(o.y_label), text(o.series_label), o.smooth, o.summary};
}

/// @brief Borrows the four input arrays needed by the native coverage plot.
datamunge_stats_CoverageView view(const CoverageCurve& c) {
  return {cview(c.nominal), cview(c.observed), cview(c.lower), cview(c.upper)};
}

/// @brief Owns the bound vectors until the native evaluator has consumed them.
struct IntervalState {
  const IntervalAtLevel& intervals;       ///< User-supplied interval provider.
  std::array<std::vector<double>, 2> last; ///< Storage for the most recently supplied bounds.
};

/// @brief Calls a C++ interval provider without unwinding through the C evaluator.
datamunge_status interval_callback(void* context, double level, datamunge_cvec_f64* lower,
                                    datamunge_cvec_f64* upper) noexcept {
  return base::guard([&] {
    auto& state = *static_cast<IntervalState*>(context);
    state.last = state.intervals(level);
    *lower = cview(state.last[0]);
    *upper = cview(state.last[1]);
  });
}

/// @brief Signature of the C++ surface predictor.
using SurfaceFunction = std::function<double(double, double)>;

/// @brief Evaluates a C++ fitted surface without unwinding through the C contour builder.
datamunge_status surface_callback(void* context, double x, double y, double* out) noexcept {
  return base::guard([&] { *out = (**static_cast<const SurfaceFunction**>(context))(x, y); });
}

} // namespace

RegressionSummary regression_summary(const std::vector<double>& observed, const std::vector<double>& predicted) {
  datamunge_stats_RegressionSummary result{};
  base::check(datamunge_stats_regression_summary(cview(observed), cview(predicted), &result));
  return {result.n, result.rmse, result.mae, result.r2, result.bias};
}

RPlot plot_predicted_vs_actual(const std::vector<double>& observed, const std::vector<double>& predicted,
                               const RegressionPlotOptions& options) {
  auto plot = RPlot::create();
  Builder builder(plot);
  const auto config = view(options);
  base::check(datamunge_stats_plot_predicted_vs_actual(builder.c(), cview(observed), cview(predicted), &config));
  return plot;
}

RPlot plot_residuals_vs_fitted(const std::vector<double>& observed, const std::vector<double>& predicted,
                               const RegressionPlotOptions& options) {
  auto plot = RPlot::create();
  Builder builder(plot);
  const auto config = view(options);
  base::check(datamunge_stats_plot_residuals_vs_fitted(builder.c(), cview(observed), cview(predicted), &config));
  return plot;
}

RPlot plot_residual_distribution(const std::vector<double>& residuals, std::size_t bins) {
  auto plot = RPlot::create();
  Builder builder(plot);
  base::check(datamunge_stats_plot_residual_distribution(builder.c(), cview(residuals), bins));
  return plot;
}

RPlot plot_residuals_vs_predictor(const std::vector<double>& predictor, const std::vector<double>& residuals,
                                  const std::string& name) {
  auto plot = RPlot::create();
  Builder builder(plot);
  base::check(datamunge_stats_plot_residuals_vs_predictor(builder.c(), cview(predictor), cview(residuals), text(name)));
  return plot;
}

graphics::RLayout plot_residuals_by_predictor(const std::vector<std::vector<double>>& predictors,
                                              const std::vector<std::string>& names,
                                              const std::vector<double>& residuals, std::size_t columns) {
  std::size_t rows, actual_columns;
  int width, height;
  base::check(datamunge_stats_residuals_by_predictor_shape(predictors.size(), names.size(), columns,
      &rows, &actual_columns, &width, &height));
  auto fig = graphics::RLayout::create(rows, actual_columns);
  fig.size(width, height);
  for (std::size_t k = 0; k < predictors.size(); ++k) fig.add(plot_residuals_vs_predictor(predictors[k], residuals, names[k]));
  fig.fit_panels();
  return fig;
}

RecCurve rec_curve(const std::vector<double>& observed, const std::vector<double>& predicted, bool squared) {
  datamunge_stats_RecCurve result{};
  base::Handle<datamunge_stats_RecCurve, datamunge_stats_RecCurve_clear> cleanup(&result);
  base::check(datamunge_stats_rec_curve(cview(observed), cview(predicted), squared, &result));
  return {{result.tolerance, result.tolerance + result.count}, {result.accuracy, result.accuracy + result.count},
          result.area_over};
}

RPlot plot_rec(const std::vector<double>& observed, const std::vector<std::vector<double>>& predictions,
               const std::vector<std::string>& names, bool baseline) {
  auto plot = RPlot::create();
  Builder builder(plot);
  const auto models = graphics::detail::rows(predictions);
  const TextArray labels(names);
  base::check(datamunge_stats_plot_rec(builder.c(), cview(observed), models.data(), models.size(),
      labels.data(), labels.size(), baseline));
  return plot;
}

CoverageCurve coverage_curve(const std::vector<double>& observed, const IntervalAtLevel& intervals,
                             std::vector<double> levels) {
  datamunge_stats_CoverageCurve result{};
  base::Handle<datamunge_stats_CoverageCurve, datamunge_stats_CoverageCurve_clear> cleanup(&result);
  IntervalState state{intervals, {}};
  base::check(datamunge_stats_coverage_curve(cview(observed), interval_callback, &state, cview(levels), &result));
  return {{result.nominal, result.nominal + result.count}, {result.observed, result.observed + result.count},
          {result.lower, result.lower + result.count}, {result.upper, result.upper + result.count},
          {result.mean_width, result.mean_width + result.count}};
}

IntervalAtLevel normal_intervals(std::vector<double> mean, std::vector<double> sd) {
  if (mean.size() != sd.size()) throw std::invalid_argument("normal_intervals: lengths differ");
  return [mean = std::move(mean), sd = std::move(sd)](double level) {
    std::array<std::vector<double>, 2> bounds{std::vector<double>(mean.size()), std::vector<double>(mean.size())};
    base::check(datamunge_stats_normal_intervals(cview(mean), cview(sd), level, base::view(bounds[0]), base::view(bounds[1])));
    return bounds;
  };
}

RPlot plot_coverage(const std::vector<CoverageCurve>& curves, const std::vector<std::string>& names) {
  auto plot = RPlot::create();
  Builder builder(plot);
  std::vector<datamunge_stats_CoverageView> sources;
  sources.reserve(curves.size());
  for (const auto& curve : curves) sources.push_back(view(curve));
  const TextArray labels(names);
  base::check(datamunge_stats_plot_coverage(builder.c(), sources.data(), sources.size(), labels.data(), labels.size()));
  return plot;
}

RPlot plot_prediction_intervals(const std::vector<double>& observed, const std::vector<double>& predicted,
                                const std::vector<double>& lower, const std::vector<double>& upper) {
  auto plot = RPlot::create();
  Builder builder(plot);
  base::check(datamunge_stats_plot_prediction_intervals(builder.c(), cview(observed), cview(predicted), cview(lower),
      cview(upper)));
  return plot;
}

RPlot plot_fit_bands(const std::vector<double>& x, const std::vector<double>& y, const FitBands& bands,
                     const std::string& x_name, const std::string& y_name) {
  auto plot = RPlot::create();
  Builder builder(plot);
  const datamunge_stats_FitBands data{cview(bands.x), cview(bands.fit), cview(bands.confidence_lower),
      cview(bands.confidence_upper), cview(bands.prediction_lower), cview(bands.prediction_upper)};
  base::check(datamunge_stats_plot_fit_bands(builder.c(), cview(x), cview(y), &data, text(x_name), text(y_name)));
  return plot;
}

RPlot plot_fitted_surface(const std::function<double(double, double)>& fit, const std::array<double, 4>& box,
                          const std::vector<double>& x, const std::vector<double>& y, const std::vector<double>& z,
                          std::size_t resolution) {
  auto plot = RPlot::create();
  Builder builder(plot);
  auto* callback = &fit;
  base::check(datamunge_stats_plot_fitted_surface(builder.c(), surface_callback,
      &callback, box.data(), cview(x), cview(y), cview(z), resolution));
  return plot;
}

} // namespace datamunge::stats
