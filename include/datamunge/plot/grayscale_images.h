/** @file grayscale_images.h
 *  @brief Equal-scale grayscale raster panels (black 0, white 255) drawn as cell diagrams.
 *
 *  C++: datamunge/plot/grayscale_images.hpp (`graphics::GrayscaleImagePanel`,
 *  `diagram_grayscale_images()`).
 */
#ifndef DATAMUNGE_PLOT_GRAYSCALE_IMAGES_H
#define DATAMUNGE_PLOT_GRAYSCALE_IMAGES_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <datamunge/base/view.h>
#include <datamunge/plot/diagram.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief One grayscale panel (C++ `GrayscaleImagePanel`): one view per row (equal lengths) and a
 *         heading; borrowed. */
typedef struct datamunge_plot_GrayscaleImagePanel {
  const datamunge_cvec_f64* rows; /**< The rows, top to bottom; values finite in [0, 255]. */
  size_t n_rows;                  /**< Number of rows. */
  datamunge_text title;           /**< UTF-8 panel heading. */
} datamunge_plot_GrayscaleImagePanel;

/** @brief Draws one or two grayscale grids as pixel cells (diagram_grayscale_images()); colours
 *         round to the nearest 8-bit gray; optional `%.4g` labels widen the cells.
 *  @param panels The panels.
 *  @param n Their number (1 or 2).
 *  @param show_values Print the values (C++ default false).
 *  @param max_cells Total-cell cap (C++ default 10000); 0 disables it.
 *  @param out Receives the new diagram.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("gray images: require one or two panels",
 *          "gray images: ragged rows", "gray images: finite0..255 required");
 *          DATAMUNGE_LENGTH_ERROR ("gray images: cell sum overflow", "gray images: complete cell
 *          cap"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_plot_diagram_grayscale_images(
    const datamunge_plot_GrayscaleImagePanel* panels, size_t n, bool show_values, size_t max_cells,
    datamunge_plot_Diagram** out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_PLOT_GRAYSCALE_IMAGES_H */
