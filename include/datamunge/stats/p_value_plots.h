/** @file p_value_plots.h
 *  @brief Multiple-testing plots: p-value histogram, Benjamini-Hochberg step-up plot and
 *         volcano plot (C API).
 *
 *  The plot functions write onto a datamunge_plot_PlotBuilder (normally an empty plot).
 *
 *  Errors: DATAMUNGE_INVALID_ARGUMENT (std::invalid_argument) with the C++ messages
 *  ("<function>: no p-values", "<function>: p-values must lie in [0, 1]", "<function>: q must
 *  lie in (0, 1)", ...), plot verb errors and DATAMUNGE_NO_MEMORY.
 *
 *  C++: datamunge/stats/p_value_plots.hpp (plot_p_value_histogram(), plot_benjamini_hochberg(),
 *  plot_volcano(); plot_p_values() composes them in C++) wraps this API.
 */
#ifndef DATAMUNGE_STATS_P_VALUE_PLOTS_H
#define DATAMUNGE_STATS_P_VALUE_PLOTS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/plot/plot.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Density histogram of p-values on [0, 1] with Storey's null level pi0 (lambda = 0.5)
 *         (C++ plot_p_value_histogram()).
 *  @param p Builder (normally an empty plot).
 *  @param pvalues The p-values (each in [0, 1]).
 *  @param n Number of p-values (at least one).
 *  @param bins Number of equal bins (at least one).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for no or invalid p-values or no bins, a
 *          plot verb error or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_p_value_histogram(datamunge_plot_PlotBuilder* p,
                                                                       const double* pvalues, size_t n, size_t bins);

/** @brief Sorted p-values against rank on log10 axes with the Benjamini-Hochberg line
 *         p = i q / m; rejected hypotheses in red (C++ plot_benjamini_hochberg()).
 *  @param p Builder (normally an empty plot).
 *  @param pvalues The p-values.
 *  @param n Number of p-values.
 *  @param q False discovery rate in (0, 1).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for invalid p-values or q, a plot verb error
 *          or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_benjamini_hochberg(datamunge_plot_PlotBuilder* p,
                                                                        const double* pvalues, size_t n, double q);

/** @brief Volcano plot: effect against -log10 p; BH discoveries with |effect| >= min_effect in
 *         red (C++ plot_volcano()).
 *  @param p Builder (normally an empty plot).
 *  @param effect One finite effect per p-value.
 *  @param n_effect Number of effects.
 *  @param pvalues The p-values.
 *  @param n Number of p-values.
 *  @param q False discovery rate in (0, 1).
 *  @param min_effect Smallest effect size of interest (nonnegative).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for invalid inputs, a plot verb error or
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_volcano(datamunge_plot_PlotBuilder* p, const double* effect,
                                                             size_t n_effect, const double* pvalues, size_t n,
                                                             double q, double min_effect);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_P_VALUE_PLOTS_H */
