/** @file class_conditional_plots.h
 *  @brief Class-conditional distribution panels and the additive evidence chart of a naive
 *         Bayes-style classifier in C, written into plot builders.
 *
 *  The C++ API reads its inputs from DataFrames; that marshalling (column checks, the order of
 *  classes, predictors and levels, the rug values and the positive-sd check) and the RLayout
 *  assembly stay in C++, which calls one panel function per predictor.
 *
 *  Errors: DATAMUNGE_INVALID_ARGUMENT (std::invalid_argument) with the C++ messages,
 *  DATAMUNGE_NO_MEMORY; plot verb errors pass through.
 *
 *  C++: datamunge/stats/class_conditional_plots.hpp (`plot_class_conditionals()`,
 *  `plot_evidence()`).
 */
#ifndef DATAMUNGE_STATS_CLASS_CONDITIONAL_PLOTS_H
#define DATAMUNGE_STATS_CLASS_CONDITIONAL_PLOTS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <datamunge/base/view.h>
#include <datamunge/plot/plot.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief One numeric-predictor panel of plot_class_conditionals(): the Gaussian density of each
 *         class with a mean (classes with a NaN mean are skipped), an optional per-class rug
 *         below zero, round y ticks and the largest mean gap in pooled SDs as subtitle.
 *  @param p The plot to write into (normally an empty RPlot).
 *  @param classes Class names (legend labels).  @param n_classes Their number.
 *  @param mean Mean per class (NaN: absent).  @param sd Standard deviation per class.
 *  @param rug NULL for no rug, or one view per class of the observed predictor values.
 *  @param legend Whether the density lines carry the class names.
 *  @param predictor Predictor name (title and x label).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("plot_class_conditionals: density scale is
 *          degenerate" when the densities have no finite positive peak); DATAMUNGE_NO_MEMORY;
 *          verb errors. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_class_density_panel(datamunge_plot_PlotBuilder* p,
                                                                         const datamunge_text* classes,
                                                                         size_t n_classes, const double* mean,
                                                                         const double* sd,
                                                                         const datamunge_cvec_f64* rug, bool legend,
                                                                         datamunge_text predictor);

/** @brief One categorical-predictor panel of plot_class_conditionals(): one bar per (class,
 *         level) row, grouped by level.
 *  @param p The plot to write into (normally an empty RPlot).
 *  @param classes Class names.  @param n_classes Their number.
 *  @param levels Level names in display order.  @param n_levels Their number.
 *  @param bar_class Class index of each bar (< n_classes).
 *  @param bar_level Level index of each bar (< n_levels).
 *  @param bar_probability Height of each bar.
 *  @param n_bars Number of bars.
 *  @param legend Whether to add a legend of the classes that have a bar.
 *  @param predictor Predictor name (title).
 *  @return DATAMUNGE_OK, DATAMUNGE_NO_MEMORY or verb errors. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_class_level_panel(
    datamunge_plot_PlotBuilder* p, const datamunge_text* classes, size_t n_classes, const datamunge_text* levels,
    size_t n_levels, const size_t* bar_class, const size_t* bar_level, const double* bar_probability, size_t n_bars,
    bool legend, datamunge_text predictor);

/** @brief Waterfall of the additive log-odds terms for class @p a against class @p b, ending in
 *         the total (C++ plot_evidence() after the DataFrame columns are read).
 *  @param p The plot to write into (normally an empty RPlot).
 *  @param names Term names.  @param d Per-term log-odds difference.  @param n Number of terms.
 *  @param a,b The two class names.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("plot_evidence: no additive terms");
 *          DATAMUNGE_NO_MEMORY; verb errors. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_evidence(datamunge_plot_PlotBuilder* p, const datamunge_text* names,
                                                               const double* d, size_t n, datamunge_text a,
                                                               datamunge_text b);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_CLASS_CONDITIONAL_PLOTS_H */
