#pragma once

/// @file regression_plots.hpp
/// @brief Model-agnostic regression evaluation: predicted against observed, residual plots,
///        regression error characteristic curves, interval coverage and display, and fitted
///        curves and surfaces for any regressor given as predictions or a function.
///
/// Every regressor's `plot_predicted_vs_actual()` and `plot_residuals_vs_fitted()` methods call
/// the shared functions here, so all models draw these diagnostics the same way.

#include <datamunge/plot/plot.hpp>

#include <array>
#include <cstddef>
#include <functional>
#include <string>
#include <vector>

namespace datamunge::stats {

/// @brief Titles and axis labels for the shared prediction diagnostics.
/// @par Example
/// @code
/// dm::stats::RegressionPlotOptions o{.title = "Leave-one-out"};
/// std::println("{}", o.title); // Leave-one-out
/// @endcode
struct RegressionPlotOptions {
  std::string title;         ///< Plot title; empty uses the function's default.
  std::string x_label;       ///< X-axis label; empty uses the default.
  std::string y_label;       ///< Y-axis label; empty uses the default.
  std::string series_label{"predictions"}; ///< Legend label of the points.
  bool        smooth{true};  ///< Add a lowess smooth (residual plots only).
  bool        summary{true}; ///< Put R² and RMSE in the subtitle.
};

/// @brief Fit summaries of predictions against observations.
/// @par Example
/// See regression_summary().
struct RegressionSummary {
  std::size_t n{0};  ///< Finite pairs used.
  double rmse{0};    ///< Root mean squared error.
  double mae{0};     ///< Mean absolute error.
  double r2{0};      ///< 1 − SSE/SST about the observed mean.
  double bias{0};    ///< Mean residual (observed − predicted).
};

/// @brief Computes RMSE, MAE, R² and mean residual over the pairs where both values are finite.
/// @param observed Observed responses.
/// @param predicted Predictions, same length.
/// @return The summary.
/// @throws std::invalid_argument If lengths differ or no pair is finite.
/// @par Example
/// @code
/// const auto s = dm::stats::regression_summary({1, 2, 3, 4}, {1, 2, 3, 6});
/// std::println("{} {} {:.1f}", s.rmse, s.mae, s.r2); // 1 0.5 0.2
/// @endcode
RegressionSummary regression_summary(const std::vector<double>& observed, const std::vector<double>& predicted);

/// @brief Draws predictions against observations with the identity line, on equal ranges,
///        with R² and RMSE in the subtitle. Pairs with a non-finite value are skipped.
/// @param observed Observed responses (x axis).
/// @param predicted Predictions (y axis).
/// @param options Titles, labels and the summary switch.
/// @return The plot; series 0 holds the points.
/// @throws std::invalid_argument As regression_summary().
/// @par Example
/// @code
/// const auto p = dm::stats::plot_predicted_vs_actual({1, 2, 3, 4}, {1, 2, 3, 6});
/// std::println("{}", p.subtitle_text()); // R² = 0.200, RMSE = 1
/// @endcode
graphics::RPlot plot_predicted_vs_actual(const std::vector<double>& observed, const std::vector<double>& predicted,
                                         const RegressionPlotOptions& options = {});

/// @brief Draws residuals (observed − predicted) against the predictions with a zero line and a
///        lowess smooth, so curvature and changing spread show. Non-finite pairs are skipped.
/// @param observed Observed responses.
/// @param predicted Predictions.
/// @param options Titles, labels and the smooth switch.
/// @return The plot; series 0 holds the points and, with a smooth, series 1 the lowess curve.
/// @throws std::invalid_argument As regression_summary().
/// @par Example
/// @code
/// const auto p = dm::stats::plot_residuals_vs_fitted({1, 2, 3, 4}, {1.5, 2, 2.5, 4});
/// std::println("{}", p.series()[0].y[0]); // -0.5
/// @endcode
/// @par References
/// - W. S. Cleveland (1979). "Robust Locally Weighted Regression and Smoothing Scatterplots".
///   JASA 74(368), 829-836. doi:10.1080/01621459.1979.10481038
graphics::RPlot plot_residuals_vs_fitted(const std::vector<double>& observed, const std::vector<double>& predicted,
                                         const RegressionPlotOptions& options = {});

/// @brief The uniform name for plot_residuals_vs_fitted(): the same figure and arguments.
/// @param observed Observed responses.
/// @param predicted Fitted values.
/// @param options Labels and smoother settings.
/// @return Residuals against fitted values.
/// @par Example
/// See plot_residuals_vs_fitted().
/// @see plot_residuals_vs_fitted()
inline graphics::RPlot plot_residuals(const std::vector<double>& observed, const std::vector<double>& predicted,
                                     const RegressionPlotOptions& options = {}) {
  return plot_residuals_vs_fitted(observed, predicted, options);
}

/// @brief Draws a density-scaled histogram of residuals with a kernel density estimate and the
///        normal density of the same mean and standard deviation (the assumed error law).
/// @param residuals Residuals (non-finite values are skipped).
/// @param bins Histogram bins; 0 uses the Freedman–Diaconis rule.
/// @return The plot; the subtitle gives the skewness and excess kurtosis.
/// @throws std::invalid_argument If fewer than two finite residuals remain.
/// @par Example
/// @code
/// const auto p = dm::stats::plot_residual_distribution({-1, -0.5, 0, 0.2, 0.4, 0.9}, 3);
/// std::println("{}", p.series().back().label); // normal fit
/// @endcode
/// @par References
/// - D. Freedman and P. Diaconis (1981). "On the Histogram as a Density Estimator: L2 Theory".
///   Z. Wahrscheinlichkeitstheorie verw. Gebiete 57(4), 453-476. doi:10.1007/BF01025868
graphics::RPlot plot_residual_distribution(const std::vector<double>& residuals, std::size_t bins = 0);

/// @brief Draws residuals against one predictor with a zero line and a lowess smooth.
/// @param predictor Predictor values.
/// @param residuals Residuals, same length.
/// @param name Predictor name (x label).
/// @return The plot.
/// @throws std::invalid_argument If lengths differ or fewer than three finite pairs remain.
/// @par Example
/// @code
/// const auto p = dm::stats::plot_residuals_vs_predictor({1, 2, 3, 4}, {0.1, -0.2, 0.3, -0.1}, "x");
/// std::println("{}", p.x_label_text()); // x
/// @endcode
graphics::RPlot plot_residuals_vs_predictor(const std::vector<double>& predictor, const std::vector<double>& residuals,
                                            const std::string& name);

/// @brief Lays out plot_residuals_vs_predictor() for every predictor in a grid.
/// @param predictors One column per predictor.
/// @param names Predictor names.
/// @param residuals Residuals.
/// @param columns Panels per row.
/// @return The layout.
/// @throws std::invalid_argument If names and predictors differ in number or as the single-panel function.
/// @throws std::length_error If the canvas dimensions exceed the integer size limit.
/// @par Example
/// @code
/// const auto f = dm::stats::plot_residuals_by_predictor({{1, 2, 3, 4}, {4, 1, 3, 2}}, {"a", "b"}, {0.1, -0.2, 0.3, -0.1});
/// std::println("{}", f.panel_count()); // 2
/// @endcode
graphics::RLayout plot_residuals_by_predictor(const std::vector<std::vector<double>>& predictors,
                                              const std::vector<std::string>& names,
                                              const std::vector<double>& residuals, std::size_t columns = 3);

/// @brief Regression error characteristic curve: the share of predictions whose absolute (or
///        squared) error is at most each tolerance.
/// @par Example
/// See rec_curve().
struct RecCurve {
  std::vector<double> tolerance;  ///< Sorted distinct errors, from 0.
  std::vector<double> accuracy;   ///< Share of predictions with error ≤ tolerance.
  double area_over{0};            ///< Area over the curve up to the largest error: the mean error.
};

/// @brief Computes the REC curve of one set of predictions.
/// @param observed Observed responses.
/// @param predicted Predictions.
/// @param squared Use squared instead of absolute errors.
/// @return The curve; its area over the curve equals the mean (absolute or squared) error.
/// @throws std::invalid_argument If lengths differ or no pair is finite.
/// @par Example
/// @code
/// const auto r = dm::stats::rec_curve({0, 0, 0, 0}, {0, 1, 1, 2});
/// std::println("{} {} {}", r.accuracy[0], r.accuracy[1], r.area_over); // 0.25 0.75 1
/// @endcode
/// @par References
/// - J. Bi and K. P. Bennett (2003). "Regression Error Characteristic Curves". Proc. ICML, 43-50.
RecCurve rec_curve(const std::vector<double>& observed, const std::vector<double>& predicted, bool squared = false);

/// @brief Draws REC curves of several models (and a mean-only baseline) as step functions.
/// @param observed Observed responses.
/// @param predictions One prediction vector per model.
/// @param names One name per model.
/// @param baseline Add the curve of predicting the observed mean everywhere.
/// @return The plot; the legend gives each curve's area over the curve (the mean absolute error).
/// @par Example
/// @code
/// const auto p = dm::stats::plot_rec({0, 1, 2, 3}, {{0.1, 1.2, 1.8, 3.3}}, {"m"});
/// std::println("{}", p.legend_entries()[1].label); // mean only: AOC 1
/// @endcode
graphics::RPlot plot_rec(const std::vector<double>& observed, const std::vector<std::vector<double>>& predictions,
                         const std::vector<std::string>& names = {}, bool baseline = true);

/// @brief Interval bounds at a nominal level: {lower, upper}, one entry per observation.
using IntervalAtLevel = std::function<std::array<std::vector<double>, 2>(double level)>;

/// @brief Nominal against observed coverage of a family of prediction intervals.
/// @par Example
/// See coverage_curve().
struct CoverageCurve {
  std::vector<double> nominal;   ///< Nominal levels.
  std::vector<double> observed;  ///< Share of observations inside the interval at each level.
  std::vector<double> lower;     ///< Wilson 95% lower bound for observed.
  std::vector<double> upper;     ///< Wilson 95% upper bound for observed.
  std::vector<double> mean_width; ///< Mean interval width at each level.
};

/// @brief Evaluates interval coverage at each nominal level.
/// @param observed Observed responses.
/// @param intervals Function giving the intervals at a level.
/// @param levels Nominal levels in (0, 1); empty uses 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99.
/// @return The curve.
/// @throws std::invalid_argument If a level is outside (0, 1), the bounds are the wrong length,
///         or no observation has finite bounds and a finite response at a level.
/// @par Example
/// @code
/// const auto c = dm::stats::coverage_curve({0, 1, 2, 3}, [](double) {
///   return std::array<std::vector<double>, 2>{{{-1, 0, 2.5, 2.5}, {1, 2, 3, 2.9}}}; }, {0.9});
/// std::println("{}", c.observed[0]); // 0.5
/// @endcode
CoverageCurve coverage_curve(const std::vector<double>& observed, const IntervalAtLevel& intervals,
                             std::vector<double> levels = {});

/// @brief Intervals mean ± z·sd for a normal predictive distribution, as an IntervalAtLevel.
/// @param mean Predictive means.
/// @param sd Predictive standard deviations.
/// @return The interval function.
/// @par Example
/// @code
/// const auto f = dm::stats::normal_intervals({0}, {1});
/// std::println("{:.3f}", f(0.95)[1][0]); // 1.960
/// @endcode
IntervalAtLevel normal_intervals(std::vector<double> mean, std::vector<double> sd);

/// @brief Draws observed against nominal coverage for one or several interval families, with the
///        diagonal and Wilson bands.
/// @param curves One coverage curve per model.
/// @param names One name per model.
/// @return The plot.
/// @par Example
/// @code
/// const auto c = dm::stats::coverage_curve({0, 1}, dm::stats::normal_intervals({0, 1}, {1, 1}), {0.5, 0.9});
/// std::println("{}", dm::stats::plot_coverage({c}, {"m"}).legend_entries()[0].label); // m
/// @endcode
/// @par References
/// - T. Gneiting, F. Balabdaoui and A. E. Raftery (2007). "Probabilistic Forecasts, Calibration and
///   Sharpness". JRSS B 69(2), 243-268. doi:10.1111/j.1467-9868.2007.00587.x
graphics::RPlot plot_coverage(const std::vector<CoverageCurve>& curves, const std::vector<std::string>& names = {});

/// @brief Draws each observation's prediction interval in order of the prediction, the
///        prediction as a dot and the observation as a point, coloured red when it falls outside.
/// Equal predictions keep input order. NaN predictions follow the ordered predictions.
/// @param observed Observed responses.
/// @param predicted Predictions.
/// @param lower Interval lower bounds.
/// @param upper Interval upper bounds.
/// @return The plot; the subtitle gives the empirical coverage.
/// @throws std::invalid_argument If lengths differ or are zero.
/// @par Example
/// @code
/// const auto p = dm::stats::plot_prediction_intervals({0, 5}, {0, 1}, {-1, 0}, {1, 2});
/// std::println("{}", p.subtitle_text()); // 1 of 2 inside (50.0%)
/// @endcode
graphics::RPlot plot_prediction_intervals(const std::vector<double>& observed, const std::vector<double>& predicted,
                                          const std::vector<double>& lower, const std::vector<double>& upper);

/// @brief A fitted one-predictor curve on a grid with optional confidence and prediction bands.
/// @par Example
/// @code
/// dm::stats::FitBands b{.x = {0, 1}, .fit = {0, 1}};
/// std::println("{}", b.confidence_lower.empty()); // true
/// @endcode
struct FitBands {
  std::vector<double> x;                ///< Grid, increasing.
  std::vector<double> fit;              ///< Fitted mean on the grid.
  std::vector<double> confidence_lower; ///< Band for the mean (empty to omit).
  std::vector<double> confidence_upper; ///< Band for the mean.
  std::vector<double> prediction_lower; ///< Band for a new observation (empty to omit).
  std::vector<double> prediction_upper; ///< Band for a new observation.
};

/// @brief Draws data with a fitted curve, its confidence band and its (wider) prediction band.
/// @param x Observed predictor.
/// @param y Observed response.
/// @param bands Fitted curve and bands on a grid.
/// @param x_name X-axis label.
/// @param y_name Y-axis label.
/// @return The plot; the subtitle gives the share of observations inside the prediction band.
/// @throws std::invalid_argument If lengths differ or the grid is not increasing.
/// @par Example
/// @code
/// const auto p = dm::stats::plot_fit_bands({0, 1}, {0.2, 0.9}, {.x = {0, 1}, .fit = {0, 1},
///     .prediction_lower = {-0.5, 0.5}, .prediction_upper = {0.5, 1.5}}, "x", "y");
/// std::println("{}", p.subtitle_text()); // 2 of 2 observations inside the prediction band
/// @endcode
graphics::RPlot plot_fit_bands(const std::vector<double>& x, const std::vector<double>& y, const FitBands& bands,
                               const std::string& x_name = "x", const std::string& y_name = "y");

/// @brief Draws a two-predictor fit as filled contours with the observations on top, each
///        point coloured on the same scale by its observed value and outlined in black, so a
///        mismatch between a point and the surface beneath it is a residual.
/// @param fit Fitted response at (x, y).
/// @param box {x_min, x_max, y_min, y_max}.
/// @param x First predictor values.
/// @param y Second predictor values.
/// @param z Observed responses.
/// @param resolution Grid points per axis.
/// @return The plot with a colour bar.
/// @throws std::invalid_argument If lengths differ or the box is not increasing.
/// @par Example
/// @code
/// const auto p = dm::stats::plot_fitted_surface([](double a, double b) { return a + b; }, {0, 1, 0, 1},
///     {0.5}, {0.5}, {1.2}, 10);
/// std::println("{}", p.title_text()); // Fitted surface
/// @endcode
graphics::RPlot plot_fitted_surface(const std::function<double(double, double)>& fit, const std::array<double, 4>& box,
                                    const std::vector<double>& x, const std::vector<double>& y,
                                    const std::vector<double>& z, std::size_t resolution = 60);

} // namespace datamunge::stats
