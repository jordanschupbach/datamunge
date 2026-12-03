/** @file simulation_plots.h
 *  @brief Monte Carlo summaries in C: running means with standard-error bands, and replicated
 *         outcomes as overlaid density histograms, written into plot builders.
 *
 *  Errors: DATAMUNGE_INVALID_ARGUMENT (std::invalid_argument) with the C++ messages,
 *  DATAMUNGE_NO_MEMORY; plot verb and log-axis errors pass through.
 *
 *  C++: datamunge/stats/simulation_plots.hpp (`running_mean()`, `plot_running_mean()`,
 *  `plot_replicates()`).
 */
#ifndef DATAMUNGE_STATS_SIMULATION_PLOTS_H
#define DATAMUNGE_STATS_SIMULATION_PLOTS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <datamunge/plot/plot.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Running mean and standard error of a sequence of draws (C++ running_mean()).
 *  @param values Draws in order.  @param n Their number.
 *  @param count Receives 1, 2, ..., n (room for n).
 *  @param mean Receives the mean of the first k draws (room for n).
 *  @param se Receives the sample standard deviation of the first k draws over sqrt(k); 0 at
 *         k = 1 (room for n).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("running_mean: no values", "running_mean:
 *          values must be finite"). */
DATAMUNGE_C_API datamunge_status datamunge_stats_running_mean(const double* values, size_t n, double* count,
                                                              double* mean, double* se);

/** @brief One named simulation series (C++ `SimulationSeries`), borrowed. */
typedef struct datamunge_stats_SimulationSeries {
  datamunge_text name;  /**< Legend label. */
  const double* values; /**< Draws in order, or one value per replicate. */
  size_t n_values;      /**< Number of values. */
} datamunge_stats_SimulationSeries;

/** @brief Options of datamunge_stats_plot_running_mean() (C++ `RunningMeanPlotOptions`). */
typedef struct datamunge_stats_RunningMeanPlotOptions {
  bool has_truth;             /**< Whether @ref truth is drawn. */
  double truth;               /**< True value, drawn as a horizontal line. */
  double z;                   /**< Band half-width in standard errors. */
  size_t burn_in;             /**< Bands start at this draw count. */
  bool log_x;                 /**< Draw count on a log scale. */
  datamunge_text value_label; /**< y-axis label. */
  datamunge_text title;       /**< Plot title. */
} datamunge_stats_RunningMeanPlotOptions;

/** @brief Running mean of each series with a z-standard-error band (C++ plot_running_mean()).
 *  @param p The plot to write into (normally an empty RPlot).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("plot_running_mean: no series", "...: z must
 *          be positive", "...: a series is shorter than the burn-in", running_mean() errors);
 *          DATAMUNGE_NO_MEMORY; verb errors. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_running_mean(datamunge_plot_PlotBuilder* p,
                                                                   const datamunge_stats_SimulationSeries* series,
                                                                   size_t n_series,
                                                                   const datamunge_stats_RunningMeanPlotOptions* options);

/** @brief Options of datamunge_stats_plot_replicates() (C++ `ReplicatePlotOptions`). */
typedef struct datamunge_stats_ReplicatePlotOptions {
  bool has_truth;             /**< Whether @ref truth is drawn. */
  double truth;               /**< True value, drawn as a vertical line. */
  size_t bins;                /**< Histogram bins over the common range. */
  bool normal_fit;            /**< Overlay the fitted normal density of each series. */
  datamunge_text value_label; /**< x-axis label. */
  datamunge_text title;       /**< Plot title. */
} datamunge_stats_ReplicatePlotOptions;

/** @brief Density histograms of replicated outcomes over a common range (C++ plot_replicates()).
 *  @param p The plot to write into (normally an empty RPlot).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("plot_replicates: no series", "...: need at
 *          least two bins", "...: each series needs at least two values", "...: values must be
 *          finite"); DATAMUNGE_NO_MEMORY; verb errors. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_replicates(datamunge_plot_PlotBuilder* p,
                                                                 const datamunge_stats_SimulationSeries* series,
                                                                 size_t n_series,
                                                                 const datamunge_stats_ReplicatePlotOptions* options);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_SIMULATION_PLOTS_H */
