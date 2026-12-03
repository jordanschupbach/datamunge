/** @file reconstruction_plots.h
 *  @brief Reconstruction graphics in C for dimension reduction: relative reconstruction error
 *         against the number of components (with its computation through a callback), and grids
 *         of small grayscale images, written into plot builders.
 *
 *  Errors: DATAMUNGE_INVALID_ARGUMENT (std::invalid_argument) with the C++ messages, plot verb
 *  and colour-scale errors, the status of a failed callback, DATAMUNGE_NO_MEMORY.
 *
 *  C++: datamunge/stats/reconstruction_plots.hpp (reconstruction_error_curve(),
 *  plot_reconstruction_error(), plot_image_grid(), which lays the panels out in an RLayout)
 *  wraps this API.
 */
#ifndef DATAMUNGE_STATS_RECONSTRUCTION_PLOTS_H
#define DATAMUNGE_STATS_RECONSTRUCTION_PLOTS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <datamunge/base/view.h>
#include <datamunge/plot/plot.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Reconstructs the data from @p components components.
 *  @param user The caller's context.
 *  @param components Number of components kept.
 *  @param out Receives a view of the reconstruction; it must stay valid until the next call or
 *         until datamunge_stats_reconstruction_error_curve() returns.
 *  @return DATAMUNGE_OK, or a failure status that stops the computation. */
typedef datamunge_status (*datamunge_stats_ReconstructFn)(void* user, size_t components, datamunge_cmat_f64* out);

/** @brief Relative squared reconstruction error sum (x - x̂)² / sum (x - x̄)² for each component
 *         count, x̄ the column means of @p data (reconstruction_error_curve()).
 *  @param data The n x p data (n, p > 0).
 *  @param reconstruct Reconstruction callback, called once per count in order.
 *  @param user Passed to @p reconstruct.
 *  @param components Component counts.  @param n_components Their number.
 *  @param relative_error Receives one error per count.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("reconstruction_error_curve: empty data", "...:
 *          no component counts", "...: data are constant", "...: reconstruction has the wrong
 *          shape"), or the status of a failed @p reconstruct. */
DATAMUNGE_C_API datamunge_status datamunge_stats_reconstruction_error_curve(datamunge_cmat_f64 data,
                                                                           datamunge_stats_ReconstructFn reconstruct,
                                                                           void* user, const size_t* components,
                                                                           size_t n_components, double* relative_error);

/** @brief One curve of datamunge_stats_plot_reconstruction_error() (C++ `ReconstructionCurve`,
 *         borrowed). */
typedef struct datamunge_stats_ReconstructionCurveView {
  datamunge_text name;           /**< Legend name. */
  const size_t* components;      /**< Component counts. */
  size_t n_components;           /**< Number of counts. */
  const double* relative_error;  /**< Error per count. */
  size_t n_relative_error;       /**< Number of errors. */
} datamunge_stats_ReconstructionCurveView;

/** @brief Error curves with a threshold line; the subtitle names the first count below the
 *         threshold for each curve (plot_reconstruction_error()).
 *  @param p The plot to write into (normally an empty plot).
 *  @param curves The curves.  @param n Number of curves.
 *  @param threshold Target relative error.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("plot_reconstruction_error: no curves", "...:
 *          empty or misaligned curve", verb errors), DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_reconstruction_error(
    datamunge_plot_PlotBuilder* p, const datamunge_stats_ReconstructionCurveView* curves, size_t n, double threshold);

/** @brief Draws each image (row-major, @p width pixels per row) as a heatmap on one shared white
 *         to ink scale, without ticks or colour bar, into its own panel (plot_image_grid()).
 *  @param panels One builder per image (normally empty plots).
 *  @param images The images, all of one length (a multiple of @p width).
 *  @param n Number of images (and panels).
 *  @param width Pixels per image row.
 *  @param titles One title per image.  @param n_titles Number of titles.
 *  @param columns Requested grid columns (clamped to [1, n]).
 *  @param layout_rows Receives the number of grid rows.
 *  @param layout_cols Receives the number of grid columns.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("plot_image_grid: need images and a positive
 *          width", "...: image length must be a multiple of width", "...: one title per image",
 *          "...: images differ in size", colour-scale and verb errors), DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_image_grid(datamunge_plot_PlotBuilder* const* panels,
                                                                const datamunge_cvec_f64* images, size_t n,
                                                                size_t width, const datamunge_text* titles,
                                                                size_t n_titles, size_t columns, size_t* layout_rows,
                                                                size_t* layout_cols);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_RECONSTRUCTION_PLOTS_H */
