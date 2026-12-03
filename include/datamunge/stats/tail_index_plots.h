/** @file tail_index_plots.h
 *  @brief Tail-index paths with pointwise bands (C API).
 *
 *  The plot function writes onto a datamunge_plot_PlotBuilder (normally an empty plot).
 *
 *  Errors: DATAMUNGE_INVALID_ARGUMENT (std::invalid_argument) with the C++ messages
 *  ("plot_tail_index: need at least one method", "plot_tail_index: no estimates in the k
 *  range"), the errors of datamunge_stats_tail_index_path(), plot verb errors and
 *  DATAMUNGE_NO_MEMORY.
 *
 *  C++: datamunge/stats/tail_index_plots.hpp (plot_tail_index()) wraps this API.
 */
#ifndef DATAMUNGE_STATS_TAIL_INDEX_PLOTS_H
#define DATAMUNGE_STATS_TAIL_INDEX_PLOTS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/plot/plot.h>
#include <datamunge/stats/tail_index.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Extreme value index estimates against k with pointwise bands (C++ plot_tail_index()).
 *
 *  One path per method over k_min..k_max (Pickands: k <= n / 4); paths with fewer than two
 *  finite estimates are left out. Pickands bands do not set the axis range.
 *  @param p Builder (normally an empty plot).
 *  @param data The sample.
 *  @param n Sample size.
 *  @param k_min Smallest k.
 *  @param k_max Largest k.
 *  @param methods Estimators to draw.
 *  @param n_methods Number of estimators (at least one).
 *  @param confidence Pointwise band level.
 *  @param reference Dashed reference value (NaN: none).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for no methods or no estimates, the errors
 *          of datamunge_stats_tail_index_path(), a plot verb error or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_tail_index(datamunge_plot_PlotBuilder* p, const double* data,
                                                                size_t n, size_t k_min, size_t k_max,
                                                                const datamunge_stats_TailIndexMethod* methods,
                                                                size_t n_methods, double confidence, double reference);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_TAIL_INDEX_PLOTS_H */
