/** @file class_regions.h
 *  @brief Shading a plane by the class a two-predictor classifier predicts, as merged
 *         rectangles, and pale tints of class colours.
 *
 *  C++: datamunge/plot/class_regions.hpp (`graphics::tint()`, `graphics::add_class_regions()`).
 */
#ifndef DATAMUNGE_PLOT_CLASS_REGIONS_H
#define DATAMUNGE_PLOT_CLASS_REGIONS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/plot/plot.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Mixes @p color with white: each channel c (taken modulo 256) becomes
 *         `(uint8_t)(c + (255 - c) * fraction + 0.5)`; the result is opaque.
 *  @param color Base colour.
 *  @param fraction Share of white, in [0, 1] (0.8 gives a pale tint).
 *  @return The tint. */
DATAMUNGE_C_API datamunge_plot_RGB datamunge_plot_tint(datamunge_plot_RGB color, double fraction);

/** @brief A classifier over one grid row: writes the class index predicted at (x[i], y) to
 *         out_classes[i], for i = 0, 1, ... in order.
 *  @param user The caller's context.
 *  @param x The n x coordinates.
 *  @param n Their number.
 *  @param y The row's y coordinate.
 *  @param out_classes Receives n class indices.
 *  @param done Receives how many points were classified: n on success; on failure, the number
 *         classified before the failing one.
 *  @return DATAMUNGE_OK, or a failure status that stops datamunge_plot_add_class_regions(). */
typedef datamunge_status (*datamunge_plot_ClassifyFn)(void* user, const double* x, size_t n, double y,
                                                     size_t* out_classes, size_t* done);

/** @brief Shades the box [x_min, x_max] x [y_min, y_max] by the class @p classify returns at each
 *         cell centre of a @p resolution x @p resolution grid, then fixes the plot's axis limits
 *         to the box.
 *
 *  Runs of equal cells along a row become one filled rectangle that overlaps the next row and
 *  column by a quarter cell. A class index outside @p fills leaves its cells empty. Rows are
 *  written bottom to top; when @p classify fails, the rectangles of the runs it finished (as
 *  if each cell were classified on its own, up to the failing one) stay.
 *  @param p The plot.
 *  @param classify The classifier (called once per row, bottom to top, for its cell centres).
 *  @param user Passed to @p classify.
 *  @param x_min,x_max,y_min,y_max The box.
 *  @param resolution Cells per axis (values below 2 mean 2).
 *  @param fills Fill colour per class.
 *  @param nfills Number of fill colours.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("add_class_regions: box must be increasing");
 *          the status of a failed @p classify; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_plot_add_class_regions(datamunge_plot_PlotBuilder* p,
                                                                 datamunge_plot_ClassifyFn classify, void* user,
                                                                 double x_min, double x_max, double y_min,
                                                                 double y_max, size_t resolution,
                                                                 const datamunge_plot_RGB* fills, size_t nfills);

DATAMUNGE_C_END

#endif /* DATAMUNGE_PLOT_CLASS_REGIONS_H */
