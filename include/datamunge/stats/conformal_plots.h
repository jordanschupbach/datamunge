/** @file conformal_plots.h
 *  @brief Conformal prediction diagnostics: interval bands with marginal and binned coverage,
 *         and prediction-set sizes with class-conditional coverage.
 *
 *  Errors: DATAMUNGE_INVALID_ARGUMENT (std::invalid_argument) with the C++ messages
 *  ("plot_conformal_intervals: inputs must be non-empty and of equal length", "plot_conformal_sets:
 *  evaluation does not match the classes", ...), plot verb errors, DATAMUNGE_NO_MEMORY.
 *
 *  The band panel orders the shown points by x with a stable sort (the C++ code used std::sort,
 *  so points with tied x may now be joined in input order).
 *
 *  C++: datamunge/stats/conformal_plots.hpp (ConformalIntervalPlotOptions,
 *  plot_conformal_intervals(), plot_conformal_sets(), each laying its two panels out in an
 *  RLayout) wraps this API.
 */
#ifndef DATAMUNGE_STATS_CONFORMAL_PLOTS_H
#define DATAMUNGE_STATS_CONFORMAL_PLOTS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <datamunge/plot/plot.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Options of the interval diagnostics (C++ ConformalIntervalPlotOptions; texts borrowed). */
typedef struct datamunge_stats_ConformalIntervalPlotOptions {
  double alpha;           /**< Miscoverage level; the target coverage is 1 - alpha (0.1). */
  size_t bins;            /**< Equal-width bins of x for the conditional coverage (5). */
  size_t max_points;      /**< Test points drawn in the band panel (600). */
  datamunge_text x_label; /**< Covariate label ("x"). */
  datamunge_text y_label; /**< Response label ("y"). */
  datamunge_text title;   /**< Title of the band panel. */
} datamunge_stats_ConformalIntervalPlotOptions;

/** @brief Draws the two panels of the C++ plot_conformal_intervals() figure.
 *  @param band Builder of the band panel (normally an empty plot).
 *  @param coverage Builder of the binned-coverage panel.
 *  @param x Covariate per test point.  @param n Number of test points.
 *  @param truth Observed responses.  @param lower Interval lower limits.  @param upper Upper limits.
 *  @param n_truth,n_lower,n_upper Their lengths (must equal n).
 *  @param options Options.
 *  @return DATAMUNGE_OK or an error from the file comment. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_conformal_intervals(
    datamunge_plot_PlotBuilder* band, datamunge_plot_PlotBuilder* coverage, const double* x, size_t n,
    const double* truth, size_t n_truth, const double* lower, size_t n_lower, const double* upper, size_t n_upper,
    const datamunge_stats_ConformalIntervalPlotOptions* options);

/** @brief Borrowed view of a classifier evaluation (C++ SplitConformalClassifier::Evaluation). */
typedef struct datamunge_stats_ConformalEvaluationView {
  double coverage;              /**< Share of test points whose set holds the truth. */
  double average_set_size;      /**< Mean set size. */
  double empty_rate;            /**< Share of empty sets. */
  const double* class_coverage; /**< Coverage per class (NaN if none). */
  size_t n_class_coverage;      /**< Number of classes. */
  const size_t* size_counts;    /**< Number of sets of each size 0..K. */
  size_t n_size_counts;         /**< Number of sizes. */
} datamunge_stats_ConformalEvaluationView;

/** @brief Draws the two panels of the C++ plot_conformal_sets() figure.
 *  @param sizes Builder of the set-size panel (normally an empty plot).
 *  @param coverage Builder of the class-coverage panel.
 *  @param evaluations Evaluations to compare.  @param m Their number.
 *  @param methods One name per evaluation.  @param n_methods Their number.
 *  @param classes Class names.  @param k Their number.
 *  @param alpha Miscoverage level.
 *  @return DATAMUNGE_OK or an error from the file comment. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_conformal_sets(
    datamunge_plot_PlotBuilder* sizes, datamunge_plot_PlotBuilder* coverage,
    const datamunge_stats_ConformalEvaluationView* evaluations, size_t m, const datamunge_text* methods,
    size_t n_methods, const datamunge_text* classes, size_t k, double alpha);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_CONFORMAL_PLOTS_H */
