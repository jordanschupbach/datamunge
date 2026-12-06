/** @file raster_draw.h
 *  @brief Private drawing operations on a borrowed plot RGB8 raster.
 */
#ifndef DATAMUNGE_PLOT_RASTER_DRAW_H
#define DATAMUNGE_PLOT_RASTER_DRAW_H

#include "raster_encode.h"

#include <datamunge/plot/plot.h>

DATAMUNGE_C_BEGIN

/** @brief Mutable packed RGB8 buffer. Coordinates must fit the signed device-pixel range.
 *  Storage belongs to the caller and must cover width * height * 3 bytes.
 */
typedef struct datamunge_plot_Raster {
  uint8_t* pixels; /**< Top-to-bottom packed RGB bytes. */
  size_t width;    /**< Device columns. */
  size_t height;   /**< Device rows. */
  double scale;    /**< Positive finite device pixels per logical pixel. */
} datamunge_plot_Raster;

/** @brief Inclusive device span covered by inclusive logical pixels lo through hi. */
DATAMUNGE_C_API void datamunge_plot_raster_device_span(double scale, int lo, int hi,
    int* first, int* last);

/** @brief Fills all device pixels with the clamped RGB channels, disregarding alpha. */
DATAMUNGE_C_API void datamunge_plot_raster_fill(datamunge_plot_Raster raster, datamunge_plot_RGB color);

/** @brief Blends a single device pixel using opacity, disregarding the color's alpha.
 *  Coordinates outside the raster are clipped.
 */
DATAMUNGE_C_API void datamunge_plot_raster_blend_pixel(datamunge_plot_Raster raster, int x, int y,
    datamunge_plot_RGB color, double opacity);

/** @brief Draws an inclusive logical rectangle with the given opacity, disregarding color alpha.
 *  Reversed corners are accepted, and pixels outside the raster are clipped.
 */
DATAMUNGE_C_API void datamunge_plot_raster_rect(datamunge_plot_Raster raster,
    int x0, int y0, int x1, int y1, datamunge_plot_RGB color, double opacity);

/** @brief Blends a sampled disc centered at logical (cx, cy), with at least one logical pixel radius. */
DATAMUNGE_C_API void datamunge_plot_raster_circle(datamunge_plot_Raster raster, double cx,
    double cy, double radius, datamunge_plot_RGB color);

/** @brief Draws a logical line by sampling a run of discs at the requested stroke width. */
DATAMUNGE_C_API void datamunge_plot_raster_line(datamunge_plot_Raster raster, double x0,
    double y0, double x1, double y1, datamunge_plot_RGB color, double width);

/** @brief Fills a polygon of logical vertices with the even-odd rule.
 *  @param raster Borrowed destination buffer.
 *  @param x Logical x coordinates, with room for count entries.
 *  @param y Logical y coordinates, with room for count entries.
 *  @param count Vertex count. Fewer than three vertices leave the raster unchanged.
 *  @param color Fill color and opacity.
 *  @return DATAMUNGE_OK, DATAMUNGE_LENGTH_ERROR for unrepresentable scratch size, or
 *          DATAMUNGE_NO_MEMORY. Allocation failures leave the raster unchanged.
 */
DATAMUNGE_C_API datamunge_status datamunge_plot_raster_polygon(datamunge_plot_Raster raster,
    const double* x, const double* y, size_t count, datamunge_plot_RGB color);

/** @brief Fits source into a device-pixel canvas, applies zoom and pan, and bilinearly resamples.
 *  Source and destination storage must be disjoint. The canvas origin, size and pan use device pixels.
 */
DATAMUNGE_C_API void datamunge_plot_raster_blit(datamunge_plot_RasterView src,
    datamunge_plot_Raster dst, int canvas_x, int canvas_y, int canvas_w, int canvas_h,
    double image_zoom, double pan_x, double pan_y);

DATAMUNGE_C_END
#endif
