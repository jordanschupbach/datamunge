/** @file diagnostic_panels.h
 *  @brief The grid rule behind every `plot_diagnostics()` layout: how many rows and columns,
 *         and the canvas size, for a number of panels.
 *
 *  C++: datamunge/plot/diagnostic_panels.hpp (`graphics::diagnostic_panels()`, which builds the
 *  `RLayout`; `optional_panel()` is C++ only, since it catches a C++ exception).
 */
#ifndef DATAMUNGE_PLOT_DIAGNOSTIC_PANELS_H
#define DATAMUNGE_PLOT_DIAGNOSTIC_PANELS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Grid of @p n panels: one row for up to three, 2 x 2 for four, then rows of three; about
 *         520 x 430 pixels per panel plus a 40-pixel band for a title.
 *
 *  The sizes go through `int` as in the C++ API (`static_cast<int>(520 * cols)`).
 *  @param n Number of panels.
 *  @param titled Whether the layout has a title.
 *  @param rows Receives the row count.
 *  @param cols Receives the column count.
 *  @param width Receives the canvas width in pixels.
 *  @param height Receives the canvas height in pixels.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT ("diagnostic_panels: no panels") for n = 0. */
DATAMUNGE_C_API datamunge_status datamunge_plot_diagnostic_grid(size_t n, bool titled, size_t* rows, size_t* cols,
                                                               size_t* width, size_t* height);

DATAMUNGE_C_END

#endif /* DATAMUNGE_PLOT_DIAGNOSTIC_PANELS_H */
