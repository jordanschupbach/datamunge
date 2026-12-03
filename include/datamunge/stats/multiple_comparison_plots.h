/** @file multiple_comparison_plots.h
 *  @brief Simultaneous confidence intervals for multiple comparisons (Dunnett, Games-Howell, Dunn
 *         and user-supplied families), drawn as TukeyHSD::plot() draws them.
 *
 *  Every function writes onto a plot builder (normally that of an empty plot) and validates its
 *  arguments before drawing, so a failure leaves the plot unchanged except for errors from the
 *  final axis setters (which the C++ wrapper discards with the plot). Group names are borrowed
 *  texts; no names means "1", "2", ...
 *
 *  C++: datamunge/stats/multiple_comparison_plots.hpp wraps this API.
 */
#ifndef DATAMUNGE_STATS_MULTIPLE_COMPARISON_PLOTS_H
#define DATAMUNGE_STATS_MULTIPLE_COMPARISON_PLOTS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <datamunge/plot/plot.h>
#include <datamunge/stats/anova_test.h>
#include <datamunge/stats/dunnett.h>
#include <datamunge/stats/p_adjust.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief One comparison with its simultaneous interval (C++ SimultaneousInterval; label borrowed). */
typedef struct datamunge_stats_SimultaneousInterval {
  datamunge_text label; /**< Comparison label, such as "b - a". */
  double estimate;      /**< Point estimate. */
  double lower;         /**< Lower simultaneous limit (may be -inf). */
  double upper;         /**< Upper simultaneous limit (may be +inf). */
  double p_adjusted;    /**< Multiplicity-adjusted p-value. */
} datamunge_stats_SimultaneousInterval;

/** @brief One row per comparison (first on top) with a line at zero; rows with adjusted p below
 *         1 - confidence in red, counted in the subtitle (C++ plot_simultaneous_intervals()).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("plot_simultaneous_intervals: no intervals",
 *          "plot_simultaneous_intervals: confidence must lie in (0, 1)",
 *          "plot_simultaneous_intervals: NaN estimate", or an axis-limit error); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_simultaneous_intervals(
    datamunge_plot_PlotBuilder* p, const datamunge_stats_SimultaneousInterval* intervals, size_t n, double confidence,
    datamunge_text title, datamunge_text x_label);

/** @brief Dunnett treatment-minus-control intervals (C++ plot_dunnett()).
 *  @param comparisons The comparisons of a Dunnett result.  @param n Their number.
 *  @param names Group names, or NULL / 0.  @param control Index of the control group.
 *  @return As datamunge_stats_plot_simultaneous_intervals(), plus DATAMUNGE_INVALID_ARGUMENT
 *          ("plot_dunnett: too few names"). */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_dunnett(datamunge_plot_PlotBuilder* p,
                                                             const datamunge_stats_DunnettComparison* comparisons,
                                                             size_t n, const datamunge_text* names, size_t nnames,
                                                             size_t control, double confidence);

/** @brief Games-Howell intervals for all pairs (C++ plot_games_howell()).
 *  @return As datamunge_stats_plot_simultaneous_intervals(), plus DATAMUNGE_INVALID_ARGUMENT
 *          ("plot_games_howell: too few names"). */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_games_howell(
    datamunge_plot_PlotBuilder* p, const datamunge_stats_GamesHowellComparison* comparisons, size_t n,
    const datamunge_text* names, size_t nnames, double confidence);

/** @brief Dunn's rank comparisons as Bonferroni simultaneous intervals of the mean-rank
 *         differences, coloured by datamunge_stats_dunn_test() adjusted p-values (C++ plot_dunn()).
 *  @param values Observations, group by group.  @param n Their number.
 *  @param group_sizes Group sizes.  @param k Number of groups.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("plot_dunn: confidence must lie in (0, 1)", the
 *          dunn_test() errors, "plot_dunn: too few names"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_dunn(datamunge_plot_PlotBuilder* p, const double* values,
                                                          size_t n, const size_t* group_sizes, size_t k,
                                                          const datamunge_text* names, size_t nnames,
                                                          double confidence, datamunge_stats_PAdjustMethod adjustment);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_MULTIPLE_COMPARISON_PLOTS_H */
