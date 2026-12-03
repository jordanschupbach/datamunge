/** @file label_images.h
 *  @brief Discrete label and signed-value grids drawn as equal-scale cell diagrams (one or two
 *         aligned panels, optional printed values).
 *
 *  C++: datamunge/plot/label_images.hpp (`graphics::LabelImagePanel`, `ValueImagePanel`,
 *  `diagram_label_images()`, `diagram_value_images()`).
 */
#ifndef DATAMUNGE_PLOT_LABEL_IMAGES_H
#define DATAMUNGE_PLOT_LABEL_IMAGES_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <datamunge/base/view.h>
#include <datamunge/plot/diagram.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief One panel of an integer grid (C++ `LabelImagePanel` / `ValueImagePanel`): one view per
 *         row (rows must have equal lengths) and a heading; borrowed. */
typedef struct datamunge_plot_LabelImagePanel {
  const datamunge_cvec_i32* rows; /**< The rows, top to bottom. */
  size_t n_rows;                  /**< Number of rows. */
  datamunge_text title;           /**< UTF-8 panel heading. */
} datamunge_plot_LabelImagePanel;

/** @brief A signed-value panel has the same shape as a label panel. */
typedef datamunge_plot_LabelImagePanel datamunge_plot_ValueImagePanel;

/** @brief Draws one or two nonnegative label grids (diagram_label_images()): zero cells are white,
 *         positive IDs cycle through eight pastel colours (ID 1 takes the first).
 *  @param panels The panels.
 *  @param n Their number (1 or 2).
 *  @param show_labels Print the integer IDs (C++ default true).
 *  @param max_cells Total-cell cap (C++ default 10000); 0 disables it.
 *  @param out Receives the new diagram.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("label grids: require one or two panels",
 *          "label grids: ragged rows", "label grids: negative label"); DATAMUNGE_LENGTH_ERROR
 *          ("label grids: shape sum overflow", "label grids: complete cell cap");
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_plot_diagram_label_images(const datamunge_plot_LabelImagePanel* panels,
                                                                    size_t n, bool show_labels, size_t max_cells,
                                                                    datamunge_plot_Diagram** out);

/** @brief Draws one or two signed categorical grids (diagram_value_images()): zero is white; the
 *         sorted union of nonzero values across the panels cycles through the eight colours.
 *  @param panels The panels.
 *  @param n Their number (1 or 2).
 *  @param show_values Print the values (C++ default true).
 *  @param max_cells Total-cell cap (C++ default 10000); 0 disables it.
 *  @param out Receives the new diagram.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("value grids: require one or two panels",
 *          "label grids: ragged rows"); DATAMUNGE_LENGTH_ERROR ("label grids: shape sum overflow",
 *          "label grids: complete cell cap"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_plot_diagram_value_images(const datamunge_plot_ValueImagePanel* panels,
                                                                    size_t n, bool show_values, size_t max_cells,
                                                                    datamunge_plot_Diagram** out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_PLOT_LABEL_IMAGES_H */
