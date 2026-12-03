/** @file extremal_plots.h
 *  @brief Exceedance clusters and the extremal index against the threshold (C API).
 *
 *  The plot functions write onto a datamunge_plot_PlotBuilder (normally an empty plot).
 *
 *  Errors: DATAMUNGE_INVALID_ARGUMENT (std::invalid_argument) with the C++ messages
 *  ("plot_clusters: empty window", "plot_extremal_index: need at least two thresholds"), the
 *  errors of datamunge_stats_decluster() and datamunge_stats_extremal_index(), plot verb
 *  errors and DATAMUNGE_NO_MEMORY.
 *
 *  C++: datamunge/stats/extremal_plots.hpp (plot_clusters(), plot_extremal_index()) wraps
 *  this API.
 */
#ifndef DATAMUNGE_STATS_EXTREMAL_PLOTS_H
#define DATAMUNGE_STATS_EXTREMAL_PLOTS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/plot/plot.h>
#include <datamunge/stats/extremal_index.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Series in a time window with its exceedances coloured by alternating cluster, the
 *         cluster spans shaded and the cluster maxima marked (C++ plot_clusters()).
 *  @param p Builder (normally an empty plot).
 *  @param data The series.
 *  @param n Series length.
 *  @param threshold Threshold u.
 *  @param run_length Runs declustering parameter r.
 *  @param first First time index of the window.
 *  @param last One past the last time index (clipped to @p n).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for an empty window, the errors of
 *          datamunge_stats_decluster(), a plot verb error or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_clusters(datamunge_plot_PlotBuilder* p, const double* data,
                                                              size_t n, double threshold, size_t run_length,
                                                              size_t first, size_t last);

/** @brief Extremal index estimates against the threshold, with the cluster-bootstrap band when
 *         requested (C++ plot_extremal_index()).
 *  @param p Builder (normally an empty plot).
 *  @param data The series.
 *  @param n Series length.
 *  @param thresholds Thresholds (at least two).
 *  @param n_thresholds Number of thresholds.
 *  @param options Estimator options.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for fewer than two thresholds, the errors of
 *          datamunge_stats_extremal_index(), a plot verb error or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_extremal_index(
    datamunge_plot_PlotBuilder* p, const double* data, size_t n, const double* thresholds, size_t n_thresholds,
    const datamunge_stats_ExtremalIndexOptions* options);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_EXTREMAL_PLOTS_H */
