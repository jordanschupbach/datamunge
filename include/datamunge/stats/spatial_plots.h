/** @file spatial_plots.h
 *  @brief Spatial and point-pattern figures in C: variograms, kriging maps, Moran scatterplots,
 *         LISA cluster maps, point-pattern summary functions with CSR envelopes, kernel
 *         intensity maps, spatial-weights graphs, and maps of values and residuals.
 *
 *  Multi-panel figures take one builder per panel; the C++ wrapper lays them out in an RLayout.
 *  Coordinates are n x 2 matrices and weights n x n matrices (any strides).
 *
 *  Errors: DATAMUNGE_INVALID_ARGUMENT (std::invalid_argument) with the C++ messages,
 *  DATAMUNGE_NO_MEMORY; errors of the underlying statistics, colour scales and plot verbs pass
 *  through.
 *
 *  C++: datamunge/stats/spatial_plots.hpp.
 */
#ifndef DATAMUNGE_STATS_SPATIAL_PLOTS_H
#define DATAMUNGE_STATS_SPATIAL_PLOTS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <datamunge/base/view.h>
#include <datamunge/plot/plot.h>
#include <datamunge/stats/geostatistics.h>
#include <datamunge/stats/point_pattern.h>
#include <datamunge/stats/spatial_autocorrelation.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Empirical variogram points (with pair counts) and fitted models (C++ plot_variogram()).
 *  @param p The plot to write into.
 *  @param bins,n_bins Bins from datamunge_stats_empirical_variogram().
 *  @param models,n_models No model, one model, or one per direction.
 *  @param show_pairs Label each point with its pair count.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("plot_variogram: no bins", "plot_variogram:
 *          give no model, one model, or one per direction", model and verb errors),
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_variogram(datamunge_plot_PlotBuilder* p,
                                                               const datamunge_stats_VariogramBin* bins,
                                                               size_t n_bins,
                                                               const datamunge_stats_VariogramModel* models,
                                                               size_t n_models, bool show_pairs);

/** @brief The two panels of the C++ plot_kriging() figure: filled contours of the prediction and
 *         of the standard error, with the samples.
 *  @param prediction,variance One value per grid point, x-major (index i * ny + j).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("plot_kriging: need an n-by-2 coordinate
 *          matrix matching the values", "plot_kriging: need at least two grid points per side",
 *          "plot_kriging: the result must hold one prediction per grid point", contour and verb
 *          errors), DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_kriging(datamunge_plot_PlotBuilder* prediction_panel,
                                                             datamunge_plot_PlotBuilder* error_panel,
                                                             datamunge_cmat_f64 coordinates, const double* values,
                                                             size_t n, const double* x, size_t nx, const double* y,
                                                             size_t ny, const double* prediction,
                                                             size_t n_prediction, const double* variance,
                                                             size_t n_variance);

/** @brief Moran scatterplot: standardized values against their row-standardized spatial lag
 *         (C++ plot_moran_scatter()).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("plot_moran_scatter: weights must be n-by-n",
 *          "plot_moran_scatter: values are constant", "plot_moran_scatter: every location needs a
 *          neighbour", verb errors), DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_moran_scatter(datamunge_plot_PlotBuilder* p,
                                                                   const double* values, size_t n,
                                                                   datamunge_cmat_f64 weights, datamunge_text title);

/** @brief The two panels of the C++ plot_lisa() figure: the Moran scatterplot coloured by
 *         significant quadrant, and the LISA cluster map.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("plot_lisa: need an n-by-2 coordinate matrix
 *          matching the values", "plot_lisa: alpha must lie in (0, 1)", "plot_lisa: negative cell
 *          size", local_morans_i() and plot_moran_scatter() errors), DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_lisa(datamunge_plot_PlotBuilder* scatter,
                                                          datamunge_plot_PlotBuilder* map,
                                                          datamunge_cmat_f64 coordinates, const double* values,
                                                          size_t n, datamunge_cmat_f64 weights,
                                                          const datamunge_stats_LocalStatisticOptions* options,
                                                          double alpha, double cell_size);

/** @brief The four panels of the C++ plot_point_pattern_functions() figure: K, centred L, G and F
 *         with pointwise CSR envelopes (seeds seed, seed + 1, ...; isotropic correction).
 *  @return DATAMUNGE_OK, datamunge_stats_csr_envelope() and verb errors, DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_point_pattern_functions(
    datamunge_plot_PlotBuilder* k, datamunge_plot_PlotBuilder* l, datamunge_plot_PlotBuilder* g,
    datamunge_plot_PlotBuilder* f, datamunge_cmat_f64 points, const datamunge_stats_RectangleWindow* window,
    const double* r, size_t nr, size_t simulations, uint64_t seed);

/** @brief Kernel intensity as filled contours with the points (C++ plot_intensity()).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("plot_intensity: grid must be at least 2",
 *          kernel_intensity(), contour and verb errors), DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_intensity(datamunge_plot_PlotBuilder* p,
                                                               datamunge_cmat_f64 points,
                                                               const datamunge_stats_RectangleWindow* window,
                                                               const datamunge_stats_KernelIntensityOptions* options,
                                                               size_t grid);

/** @brief Links between neighbouring locations (grey mutual, red one-way) with isolated
 *         locations ringed (C++ plot_weights_graph()).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("plot_weights_graph: need an n-by-2 coordinate
 *          matrix matching the values", "plot_weights_graph: weights must be n-by-n", verb
 *          errors), DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_weights_graph(datamunge_plot_PlotBuilder* p,
                                                                   datamunge_cmat_f64 coordinates,
                                                                   datamunge_cmat_f64 weights, datamunge_text title);

/** @brief Values at locations as coloured cells (or points when cell_size is 0) with a colour bar
 *         (C++ plot_spatial_values()).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("plot_spatial_values: need an n-by-2 coordinate
 *          matrix matching the values", "plot_spatial_values: negative cell size",
 *          "plot_spatial_values: no finite values", verb errors), DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_spatial_values(datamunge_plot_PlotBuilder* p,
                                                                    datamunge_cmat_f64 coordinates,
                                                                    const double* values, size_t n,
                                                                    datamunge_text title, double cell_size,
                                                                    bool diverging);

/** @brief The two panels of the C++ plot_spatial_residuals() figure: a diverging residual map with
 *         Moran's I (999 permutations, seed 1) and the residuals' Moran scatterplot.
 *  @return DATAMUNGE_OK, plot_spatial_values(), row_standardize(), morans_i() and
 *          plot_moran_scatter() errors, DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_spatial_residuals(
    datamunge_plot_PlotBuilder* map, datamunge_plot_PlotBuilder* scatter, datamunge_cmat_f64 coordinates,
    const double* residuals, size_t n, datamunge_cmat_f64 weights, double cell_size, datamunge_text title);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_SPATIAL_PLOTS_H */
