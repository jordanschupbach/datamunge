/** @file palette.h
 *  @brief The library's categorical class palette and the per-class marker encodings shared by
 *         model figures.
 *
 *  C++: datamunge/plot/palette.hpp (`class_palette()`, `class_color()`, `class_marker_size()`,
 *  `class_marker()`).
 */
#ifndef DATAMUNGE_PLOT_PALETTE_H
#define DATAMUNGE_PLOT_PALETTE_H

#include <datamunge/base/export.h>
#include <datamunge/plot/plot.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief The categorical palette: blue, red, green, amber, pink, cyan.
 *  @param out Receives a pointer to the static table.
 *  @return The number of colours (6). */
DATAMUNGE_C_API size_t datamunge_plot_class_palette(const datamunge_plot_RGB** out);

/** @brief Colour of class @p k, cycling through the palette.
 *  @param k Class index.
 *  @return The colour. */
DATAMUNGE_C_API datamunge_plot_RGB datamunge_plot_class_color(size_t k);

/** @brief Marker radius of class @p k: 3.5, 4.5, 5.5, cycling.
 *  @param k Class index.
 *  @return Radius in pixels. */
DATAMUNGE_C_API double datamunge_plot_class_marker_size(size_t k);

/** @brief Marker shape of class @p k: circle, triangle, square, diamond, cross, cycling.
 *  @param k Class index.
 *  @return The shape. */
DATAMUNGE_C_API datamunge_plot_MarkerShape datamunge_plot_class_marker(size_t k);

DATAMUNGE_C_END

#endif /* DATAMUNGE_PLOT_PALETTE_H */
