/** @file raster_text.h
 *  @brief Private Computer Modern glyph rendering into plot RGB8 rasters.
 */
#ifndef DATAMUNGE_PLOT_RASTER_TEXT_H
#define DATAMUNGE_PLOT_RASTER_TEXT_H

#include "raster_draw.h"

#include <stdbool.h>

DATAMUNGE_C_BEGIN

/** @brief Horizontal placement relative to the text's anchor before rotation. */
typedef enum datamunge_plot_TextAnchor {
  DATAMUNGE_PLOT_TEXT_START,  /**< Anchor at the start of the baseline. */
  DATAMUNGE_PLOT_TEXT_MIDDLE, /**< Anchor at the middle of the baseline. */
  DATAMUNGE_PLOT_TEXT_END     /**< Anchor at the end of the baseline. */
} datamunge_plot_TextAnchor;

/** @brief Draws a kerning-aware run of Computer Modern glyphs in logical coordinates.
 *  @param raster Borrowed destination. Its geometry follows datamunge_plot_Raster.
 *  @param x Logical anchor x.
 *  @param y Logical baseline y.
 *  @param text Borrowed text bytes, decoded by the shared UTF-8 glyph layout.
 *  @param size Byte count. A zero count draws nothing.
 *  @param color Text color and opacity.
 *  @param px Logical pixels per em. Nonpositive sizes draw nothing.
 *  @param anchor Placement relative to the anchor.
 *  @param vertical Rotates the glyphs 90 degrees counterclockwise about the anchor.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for missing text, nonfinite geometry, or NaN opacity,
 *          DATAMUNGE_LENGTH_ERROR for unrepresentable device geometry or scratch size,
 *          or DATAMUNGE_NO_MEMORY. Failures leave the raster unchanged.
 */
DATAMUNGE_C_API datamunge_status datamunge_plot_raster_text(datamunge_plot_Raster raster,
    double x, double y, const char* text, size_t size, datamunge_plot_RGB color, double px,
    datamunge_plot_TextAnchor anchor, bool vertical);

DATAMUNGE_C_END
#endif
