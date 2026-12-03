/** @file draw.h
 *  @brief Raster drawing on 8-bit images stored as (data, width, height, mode) buffers: clipped
 *         pixels, Bresenham lines, rectangles, midpoint circles and scanline polygons.
 *
 *  Pixels outside the image are skipped. Every function fails only for an unknown mode of a
 *  pixel it writes (DATAMUNGE_LOGIC_ERROR, "Image::set_pixel: unreachable mode").
 *  C++: datamunge/image/draw.hpp (draw_line, draw_rectangle, ...) wraps this API inline.
 */
#ifndef DATAMUNGE_IMAGE_DRAW_H
#define DATAMUNGE_IMAGE_DRAW_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/image/image.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Sets pixel (x, y) when it lies inside the image. */
DATAMUNGE_C_API datamunge_status datamunge_image_detail_set_pixel_clipped(uint8_t* data, int width, int height,
                                                                          int mode, int x, int y,
                                                                          datamunge_image_Pixel color);

/** @brief Sets the (2 * (thickness / 2) + 1)-square centred on (cx, cy), clipped. */
DATAMUNGE_C_API datamunge_status datamunge_image_detail_stamp(uint8_t* data, int width, int height, int mode, int cx,
                                                              int cy, datamunge_image_Pixel color, int thickness);

/** @brief Bresenham line from (x0, y0) to (x1, y1), both inclusive; a thickness above 1 stamps
 *         a square at every step. */
DATAMUNGE_C_API datamunge_status datamunge_image_draw_line(uint8_t* data, int width, int height, int mode, int x0,
                                                           int y0, int x1, int y1, datamunge_image_Pixel color,
                                                           int thickness);

/** @brief Rectangle with corners (x0, y0) and (x1, y1) in any order: outline or filled. */
DATAMUNGE_C_API datamunge_status datamunge_image_draw_rectangle(uint8_t* data, int width, int height, int mode,
                                                                int x0, int y0, int x1, int y1,
                                                                datamunge_image_Pixel color, int filled);

/** @brief Midpoint circle outline, or the filled disc x^2 + y^2 <= r^2; nothing for radius < 0. */
DATAMUNGE_C_API datamunge_status datamunge_image_draw_circle(uint8_t* data, int width, int height, int mode, int cx,
                                                             int cy, int radius, datamunge_image_Pixel color,
                                                             int filled);

/** @brief Closed polygon through @p count points (interleaved x, y in @p points): outline of
 *         lines, or even-odd scanline fill at pixel centres; nothing for fewer than 3 points.
 *  @return DATAMUNGE_OK, DATAMUNGE_NO_MEMORY or the set_pixel error. */
DATAMUNGE_C_API datamunge_status datamunge_image_draw_polygon(uint8_t* data, int width, int height, int mode,
                                                              const int* points, size_t count,
                                                              datamunge_image_Pixel color, int filled);

DATAMUNGE_C_END

#endif /* DATAMUNGE_IMAGE_DRAW_H */
