/** @file mean_shift_plots.h
 *  @brief Gaussian mean-shift graphics in C: the path of one starting point, and the basins of
 *         attraction, density contours and trajectories of a two-column data set, written into a
 *         plot builder.
 *
 *  Errors: DATAMUNGE_INVALID_ARGUMENT (std::invalid_argument) with the C++ messages, the errors
 *  of datamunge_stats_fit_mean_shift(), plot verb errors, DATAMUNGE_NO_MEMORY.
 *
 *  C++: datamunge/stats/mean_shift_plots.hpp (mean_shift_path(), MeanShiftPlotOptions,
 *  plot_mean_shift()) wraps this API.
 */
#ifndef DATAMUNGE_STATS_MEAN_SHIFT_PLOTS_H
#define DATAMUNGE_STATS_MEAN_SHIFT_PLOTS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <datamunge/base/view.h>
#include <datamunge/plot/plot.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Gaussian mean-shift trajectory of one point: the start, then the kernel-weighted mean
 *         after each update, stopping after @p max_iterations updates or once an update moves
 *         less than @p tolerance times the bandwidth (mean_shift_path()).
 *  @param data The n x d data (n > 0).
 *  @param start The starting point (d values).  @param n_start Its length.
 *  @param bandwidth Positive Gaussian bandwidth.
 *  @param max_iterations Maximum number of updates.
 *  @param tolerance Convergence threshold as a fraction of the bandwidth.
 *  @param out Receives the points, row-major (points x d), library-allocated; release with
 *         datamunge_free().
 *  @param n_points Receives the number of points (at least 1).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("mean_shift_path: bandwidth must be positive",
 *          "mean_shift_path: start must have one value per column"), DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_mean_shift_path(datamunge_cmat_f64 data, const double* start,
                                                                size_t n_start, double bandwidth,
                                                                size_t max_iterations, double tolerance, double** out,
                                                                size_t* n_points);

/** @brief Options of datamunge_stats_plot_mean_shift() (C++ `MeanShiftPlotOptions`). */
typedef struct datamunge_stats_MeanShiftPlotOptions {
  size_t resolution;      /**< Grid cells per side for the density surface and basins. */
  size_t contour_levels;  /**< Density contour lines, evenly spaced below the highest mode. */
  size_t max_iterations;  /**< Iterations per trajectory. */
  datamunge_text x_label; /**< X-axis label. */
  datamunge_text y_label; /**< Y-axis label. */
} datamunge_stats_MeanShiftPlotOptions;

/** @brief The C++ defaults: resolution 60, 6 contour levels, 300 iterations, "x1", "x2".
 *  @return The options. */
DATAMUNGE_C_API datamunge_stats_MeanShiftPlotOptions datamunge_stats_MeanShiftPlotOptions_default(void);

/** @brief Mean shift on two-column data: basins of attraction shaded by the mode each grid point
 *         climbs to, kernel-density contours, every observation's trajectory, the observations
 *         coloured by basin and the modes (plot_mean_shift()).
 *  @param p The plot to write into (normally an empty plot).
 *  @param data The n x 2 data.
 *  @param bandwidth Gaussian bandwidth.
 *  @param options Options (NULL for the defaults).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("plot_mean_shift: data must have two
 *          columns"), the errors of datamunge_stats_fit_mean_shift(), verb errors,
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_mean_shift(datamunge_plot_PlotBuilder* p, datamunge_cmat_f64 data,
                                                                double bandwidth,
                                                                const datamunge_stats_MeanShiftPlotOptions* options);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_MEAN_SHIFT_PLOTS_H */
