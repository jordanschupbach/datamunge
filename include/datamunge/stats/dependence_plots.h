/** @file dependence_plots.h
 *  @brief Correlation heatmap with Fisher-z intervals, partial-correlation network and
 *         distance-correlation matrix, written into plot builders.
 *
 *  C++: datamunge/stats/dependence_plots.hpp wraps this API.
 */
#ifndef DATAMUNGE_STATS_DEPENDENCE_PLOTS_H
#define DATAMUNGE_STATS_DEPENDENCE_PLOTS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <datamunge/base/view.h>
#include <datamunge/plot/plot.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Lower-triangle Pearson correlations with Fisher-z intervals (C++
 *         plot_correlation_matrix()).
 *  @param p Builder (normally an empty plot).
 *  @param columns The k variables (equal lengths, at least 4 observations).
 *  @param k Number of variables (at least 2).
 *  @param names Variable names (0 of them: "X1", ...).
 *  @param n_names Number of names.
 *  @param confidence Interval coverage in (0, 1).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("plot_correlation_matrix: need at least 2
 *          variables", "...: need at least 4 observations", "...: variables must have equal
 *          lengths", "...: constant variable", "...: one name per variable", "...: confidence must
 *          lie in (0, 1)"), a builder error or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_correlation_matrix(datamunge_plot_PlotBuilder* p,
                                                                        const datamunge_cvec_f64* columns, size_t k,
                                                                        const datamunge_text* names, size_t n_names,
                                                                        double confidence);

/** @brief Partial-correlation network: an edge for each pair whose Holm-adjusted p-value is below
 *         @p alpha (C++ plot_partial_correlation_network()).
 *  @param p Builder (normally an empty plot).
 *  @param columns The k variables.
 *  @param k Number of variables.
 *  @param names Variable names (0 of them: "X1", ...).
 *  @param n_names Number of names.
 *  @param alpha Familywise level in (0, 1).
 *  @return As datamunge_stats_plot_correlation_matrix() with prefix
 *          "plot_partial_correlation_network" and "...: alpha must lie in (0, 1)", "...: need more
 *          observations than variables", the datamunge_stats_partial_correlation_matrix() errors. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_partial_correlation_network(datamunge_plot_PlotBuilder* p,
                                                                                 const datamunge_cvec_f64* columns,
                                                                                 size_t k, const datamunge_text* names,
                                                                                 size_t n_names, double alpha);

/** @brief Distance correlation (lower triangle, starred when Holm-significant) against |Pearson r|
 *         (upper triangle) (C++ plot_distance_correlation_matrix()).
 *  @param p Builder (normally an empty plot).
 *  @param columns The k variables.
 *  @param k Number of variables.
 *  @param names Variable names (0 of them: "X1", ...).
 *  @param n_names Number of names.
 *  @param alpha Level for the stars in (0, 1).
 *  @return As datamunge_stats_plot_correlation_matrix() with prefix
 *          "plot_distance_correlation_matrix" and "...: alpha must lie in (0, 1)", the
 *          datamunge_stats_distance_correlation() errors. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_distance_correlation_matrix(datamunge_plot_PlotBuilder* p,
                                                                                 const datamunge_cvec_f64* columns,
                                                                                 size_t k, const datamunge_text* names,
                                                                                 size_t n_names, double alpha);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_DEPENDENCE_PLOTS_H */
