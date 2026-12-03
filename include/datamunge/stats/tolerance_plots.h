/** @file tolerance_plots.h
 *  @brief Side-by-side display of a sample with its confidence interval for the mean, prediction
 *         interval, normal tolerance interval and distribution-free tolerance interval.
 *
 *  Errors: DATAMUNGE_INVALID_ARGUMENT (std::invalid_argument, "plot_statistical_intervals: need
 *  at least 3 observations", "plot_statistical_intervals: observations must be finite"), the
 *  errors of the tolerance-limit and Student t functions, plot verb errors, DATAMUNGE_NO_MEMORY.
 *
 *  C++: datamunge/stats/tolerance_plots.hpp (IntervalPlotOptions, plot_statistical_intervals())
 *  wraps this API.
 */
#ifndef DATAMUNGE_STATS_TOLERANCE_PLOTS_H
#define DATAMUNGE_STATS_TOLERANCE_PLOTS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <datamunge/plot/plot.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Options of the interval plot (C++ IntervalPlotOptions; the label is borrowed). */
typedef struct datamunge_stats_IntervalPlotOptions {
  double coverage;        /**< Population fraction covered by the tolerance intervals (0.9). */
  double confidence;      /**< Confidence level of all four intervals (0.95). */
  double true_mean;       /**< Population mean, drawn when finite. */
  double true_lower;      /**< Lower end of the true central interval, drawn with true_upper when both are finite. */
  double true_upper;      /**< Upper end of the true central interval. */
  datamunge_text x_label; /**< Axis label ("x"). */
} datamunge_stats_IntervalPlotOptions;

/** @brief Statistical intervals plot (C++ plot_statistical_intervals()).
 *  @param p Builder (normally an empty plot).
 *  @param x The sample.  @param n Its size.
 *  @param options Plot options.
 *  @return DATAMUNGE_OK or an error from the file comment. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_statistical_intervals(
    datamunge_plot_PlotBuilder* p, const double* x, size_t n, const datamunge_stats_IntervalPlotOptions* options);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_TOLERANCE_PLOTS_H */
