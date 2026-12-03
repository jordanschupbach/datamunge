/** @file equivalence_plots.h
 *  @brief Equivalence plot: confidence intervals against the equivalence margins (C API).
 *
 *  The plot function writes onto a datamunge_plot_PlotBuilder (normally an empty plot).
 *
 *  Errors: DATAMUNGE_INVALID_ARGUMENT (std::invalid_argument) with the C++ messages
 *  ("plot_equivalence: no intervals", "plot_equivalence: margins must increase",
 *  "plot_equivalence: interval limits reversed"), plot verb errors and DATAMUNGE_NO_MEMORY.
 *
 *  C++: datamunge/stats/equivalence_plots.hpp (EquivalenceInterval, plot_equivalence()) wraps
 *  this API.
 */
#ifndef DATAMUNGE_STATS_EQUIVALENCE_PLOTS_H
#define DATAMUNGE_STATS_EQUIVALENCE_PLOTS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <datamunge/plot/plot.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief One interval for an equivalence plot (C++ EquivalenceInterval; the label is borrowed). */
typedef struct datamunge_stats_EquivalenceInterval {
  datamunge_text label; /**< Row label. */
  double estimate;      /**< Point estimate. */
  double lower;         /**< Lower limit of the 100(1 - 2 alpha)% interval. */
  double upper;         /**< Upper limit. */
} datamunge_stats_EquivalenceInterval;

/** @brief Equivalence plot (C++ plot_equivalence()): one interval per row, drawn from the top,
 *         against the shaded region between the margins, coloured by the TOST conclusion.
 *  @param p Builder (normally an empty plot).
 *  @param intervals The intervals.
 *  @param n Number of intervals.
 *  @param lower_margin Lower margin.
 *  @param upper_margin Upper margin (> @p lower_margin).
 *  @param ratio_scale Exponentiate values and margins for display.
 *  @param x_label Axis label (empty: "Difference" or "Ratio").
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for no intervals, margins not increasing or
 *          a reversed interval, a plot verb error or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_equivalence(datamunge_plot_PlotBuilder* p,
                                                                 const datamunge_stats_EquivalenceInterval* intervals,
                                                                 size_t n, double lower_margin, double upper_margin,
                                                                 bool ratio_scale, datamunge_text x_label);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_EQUIVALENCE_PLOTS_H */
