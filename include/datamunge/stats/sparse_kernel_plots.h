/** @file sparse_kernel_plots.h
 *  @brief Model-agnostic plots for sparse kernel regressors (relevance and support vector
 *         machines) (C API).
 *
 *  The plot function writes the fit panel and, with weights, the weight panel onto two
 *  datamunge_plot_PlotBuilder (normally empty plots); the C++ wrapper lays them out.
 *
 *  Errors: DATAMUNGE_INVALID_ARGUMENT (std::invalid_argument) with the C++ messages
 *  ("plot_relevance_fit: x, y and retained must match", "plot_relevance_fit: mean and sd must
 *  match the grid", "plot_relevance_fit: grid must increase", ...), plot verb errors and
 *  DATAMUNGE_NO_MEMORY.
 *
 *  C++: datamunge/stats/sparse_kernel_plots.hpp (plot_relevance_fit()) wraps this API.
 */
#ifndef DATAMUNGE_STATS_SPARSE_KERNEL_PLOTS_H
#define DATAMUNGE_STATS_SPARSE_KERNEL_PLOTS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <datamunge/plot/plot.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Options of datamunge_stats_plot_relevance_fit() (C++ RelevanceFitOptions); arrays are
 *         borrowed. */
typedef struct datamunge_stats_RelevanceFitOptions {
  const double* truth;       /**< Optional true function on the grid (NULL / 0 for none). */
  size_t n_truth;            /**< Number of truth values: 0 or the grid size. */
  const double* weights;     /**< Optional weight per training point (NULL / 0 for none). */
  size_t n_weights;          /**< Number of weights: 0 or the number of training points. */
  double z;                  /**< Band half-width in predictive SDs. */
  datamunge_text point_name; /**< Legend name of the retained points. */
  datamunge_text x_label;    /**< X-axis label. */
  datamunge_text y_label;    /**< Y-axis label. */
} datamunge_stats_RelevanceFitOptions;

/** @brief A one-predictor sparse kernel fit (C++ plot_relevance_fit()): data, predictive mean
 *         with a ±z·sd band, optional truth and the retained points on @p top; with weights,
 *         each retained point's weight as a stem on @p bottom.
 *  @param top Builder of the fit panel.
 *  @param bottom Builder of the weight panel; used (and required) only when weights are given.
 *  @param x Training inputs.
 *  @param n Number of training points (at least one).
 *  @param y Training targets.
 *  @param ny Number of targets (n).
 *  @param grid Increasing prediction inputs.
 *  @param m Grid size (at least two).
 *  @param mean Predictive mean on the grid.
 *  @param nmean Number of means (m).
 *  @param sd Predictive standard deviation on the grid (non-negative).
 *  @param nsd Number of standard deviations (m).
 *  @param retained Non-zero for the training points kept by the model.
 *  @param nretained Number of retained flags (n).
 *  @param options Truth, weights, band width and labels.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for length mismatches, a non-increasing grid,
 *          a negative sd or a missing @p bottom with weights; a plot verb error or
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_relevance_fit(
    datamunge_plot_PlotBuilder* top, datamunge_plot_PlotBuilder* bottom, const double* x, size_t n, const double* y,
    size_t ny, const double* grid, size_t m, const double* mean, size_t nmean, const double* sd, size_t nsd,
    const char* retained, size_t nretained, const datamunge_stats_RelevanceFitOptions* options);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_SPARSE_KERNEL_PLOTS_H */
