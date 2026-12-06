/** @file svg_writer.h
 *  @brief Private SVG documents for plots and panel grids.
 */
#ifndef DATAMUNGE_PLOT_SVG_WRITER_H
#define DATAMUNGE_PLOT_SVG_WRITER_H

#include "raster_plot.h"

DATAMUNGE_C_BEGIN

/** @brief A previously rendered plot body with its logical viewport. */
typedef struct datamunge_plot_SvgPanel {
  datamunge_text fragment; /**< Borrowed SVG body produced by the plot renderer. */
  size_t width;  /**< Logical viewBox width. */
  size_t height; /**< Logical viewBox height. */
} datamunge_plot_SvgPanel;

/** @brief Owned SVG byte sequence, with one trailing terminator. */
typedef struct datamunge_plot_SvgText {
  char* data;  /**< Release with datamunge_free(). */
  size_t size; /**< Number of content bytes, excluding the terminator. */
} datamunge_plot_SvgText;

/** @brief Renders a borrowed plot view as an SVG document or a body for embedding.
 *  @param plot Valid scene view.
 *  @param document True to include the root wrapper and glyph definitions.
 *  @param out Receives library-owned NUL-terminated text on success, an empty value on failure.
 *             Release the text with datamunge_free().
 *  @return DATAMUNGE_OK, DATAMUNGE_RUNTIME_ERROR for a scene without drawable bounds,
 *          DATAMUNGE_LENGTH_ERROR for unrepresentable glyph scratch, or DATAMUNGE_NO_MEMORY.
 */
DATAMUNGE_C_API datamunge_status datamunge_plot_svg(const datamunge_plot_PlotView* plot,
    bool document, datamunge_plot_SvgText* out);

/** @brief Renders a complete layout document from row-major borrowed SVG plot fragments.
 *  @param grid Logical layout settings. Raster scale does not affect SVG geometry.
 *  @param panels Borrowed array of rendered plot bodies.
 *  @param count Number of panels in the array.
 *  @param out Receives library-owned NUL-terminated text on success, an empty value on failure.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for an invalid grid,
 *          DATAMUNGE_LENGTH_ERROR for unrepresentable glyph scratch, or DATAMUNGE_NO_MEMORY.
 */
DATAMUNGE_C_API datamunge_status datamunge_plot_svg_grid(datamunge_plot_RasterGrid grid,
    const datamunge_plot_SvgPanel* panels, size_t count, datamunge_plot_SvgText* out);

DATAMUNGE_C_END
#endif
