/** @file circular_plots.h
 *  @brief Circular kernel density and its plug-in concentration, and the rose-diagram and
 *         circular-density panels, written into plot builders.
 *
 *  C++: datamunge/stats/circular_plots.hpp wraps this API (the 1 x 2 layout is assembled in C++).
 */
#ifndef DATAMUNGE_STATS_CIRCULAR_PLOTS_H
#define DATAMUNGE_STATS_CIRCULAR_PLOTS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/plot/plot.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Options of datamunge_stats_plot_circular() (C++ CircularPlotOptions). */
typedef struct datamunge_stats_CircularPlotOptions {
  size_t bins;                 /**< Rose-diagram sectors (default 24). */
  double kernel_concentration; /**< von Mises kernel concentration (NaN, the default: plug-in rule). */
  double confidence;           /**< Coverage of the mean-direction interval (default 0.95). */
  bool compass;                /**< Zero at north and clockwise (default false). */
  bool von_mises;              /**< Overlay the fitted von Mises density (default true). */
} datamunge_stats_CircularPlotOptions;

/** @brief The default options. */
DATAMUNGE_C_API datamunge_stats_CircularPlotOptions datamunge_stats_CircularPlotOptions_default(void);

/** @brief Plug-in concentration of the von Mises kernel (Taylor 2008), from the von Mises fit with
 *         its concentration capped at 300; 1e-6 when that concentration is not positive.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("circular_kde_concentration: need at least 2
 *          angles", the datamunge_stats_von_mises_fit() errors) or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_circular_kde_concentration(const double* angles, size_t n,
                                                                           double* out);

/** @brief Von Mises kernel density estimate at @p n_at angles.
 *  @param out Receives @p n_at densities.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT ("circular_kde: no angles", "circular_kde:
 *          concentration must be positive"). */
DATAMUNGE_C_API datamunge_status datamunge_stats_circular_kde(const double* angles, size_t n, const double* at,
                                                             size_t n_at, double concentration, double* out);

/** @brief Rose diagram (panels[0]) and circular density (panels[1]) (C++ plot_circular()).
 *  @param panels Two builders (normally empty plots).
 *  @param angles The angles in radians (at least 2).
 *  @param n Their number.
 *  @param options Options (NULL for the defaults).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("plot_circular: need at least 2 angles",
 *          "plot_circular: zero bins", the circular summary, kernel and fit errors), a builder
 *          error or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_circular(datamunge_plot_PlotBuilder* const* panels,
                                                              const double* angles, size_t n,
                                                              const datamunge_stats_CircularPlotOptions* options);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_CIRCULAR_PLOTS_H */
