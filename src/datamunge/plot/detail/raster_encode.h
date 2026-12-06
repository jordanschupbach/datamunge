/** @file raster_encode.h
 *  @brief Private PNG and one-page PDF encoders for plot rasters.
 */
#ifndef DATAMUNGE_PLOT_RASTER_ENCODE_H
#define DATAMUNGE_PLOT_RASTER_ENCODE_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>

#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Borrowed tightly packed RGB8 raster in device pixels. */
typedef struct datamunge_plot_RasterView {
  const uint8_t* pixels; /**< Top-to-bottom RGB bytes, or NULL when size is zero. */
  size_t size;           /**< Exactly three bytes per pixel. */
  size_t width;          /**< Device columns. */
  size_t height;         /**< Device rows. */
  double scale;          /**< Positive finite device pixels per logical pixel, with 1 at 96 DPI. */
} datamunge_plot_RasterView;

/** @brief A library-allocated PNG or PDF byte sequence. */
typedef struct datamunge_plot_RasterBytes {
  uint8_t* data; /**< Contents, released with datamunge_free(). */
  size_t size;   /**< Byte count, excluding any string terminator. */
} datamunge_plot_RasterBytes;

/** @brief Encodes an RGB raster as PNG with the plot renderer's chunk order and compression.
 *  @param raster Borrowed RGB bytes and geometry. Zero extents retain the legacy plot output.
 *  @param out Receives the PNG bytes or an empty result on failure. Must not own data on entry.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for an invalid view,
 *          DATAMUNGE_LENGTH_ERROR for unrepresentable dimensions or chunk sizes, or
 *          DATAMUNGE_NO_MEMORY.
 */
DATAMUNGE_C_API datamunge_status datamunge_plot_encode_raster_png(datamunge_plot_RasterView raster,
    datamunge_plot_RasterBytes* out);

/** @brief Encodes an RGB raster as the plot renderer's one-page ASCIIHex PDF.
 *  @param raster Borrowed RGB bytes and geometry. Page dimensions are in logical pixels.
 *  @param out Receives the PDF bytes or an empty result on failure. Must not own data on entry.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for an invalid view,
 *          DATAMUNGE_LENGTH_ERROR for an unrepresentable geometry or PDF size, or
 *          DATAMUNGE_NO_MEMORY.
 */
DATAMUNGE_C_API datamunge_status datamunge_plot_encode_raster_pdf(datamunge_plot_RasterView raster,
    datamunge_plot_RasterBytes* out);

DATAMUNGE_C_END
#endif
