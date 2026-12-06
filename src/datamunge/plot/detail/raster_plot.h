/** @file raster_plot.h
 *  @brief Private native plot geometry and RGB8 traversal.
 */
#ifndef DATAMUNGE_PLOT_RASTER_PLOT_H
#define DATAMUNGE_PLOT_RASTER_PLOT_H

#include "raster_draw.h"

DATAMUNGE_C_BEGIN

/** @brief Data-coordinate extent of a plot. */
typedef struct datamunge_plot_RenderBounds {
  double x_min; /**< Left extent. */
  double x_max; /**< Right extent. */
  double y_min; /**< Bottom extent. */
  double y_max; /**< Top extent. */
} datamunge_plot_RenderBounds;

/** @brief Plot area in logical pixels, after applying margins and aspect ratio. */
typedef struct datamunge_plot_RenderLayout {
  double left;   /**< Left margin. */
  double right;  /**< Right margin. */
  double top;    /**< Top margin. */
  double bottom; /**< Bottom margin. */
  double plot_w; /**< Plot area width. */
  double plot_h; /**< Plot area height. */
  datamunge_plot_RenderBounds bounds; /**< Adjusted data bounds. */
} datamunge_plot_RenderLayout;

/** @brief One tick's logical pixel position and its numeric value when using automatic ticks. */
typedef struct datamunge_plot_RenderTick {
  double pixel; /**< Column for x ticks, row for y ticks. */
  double value; /**< Numeric value, unused with explicit labels. */
} datamunge_plot_RenderTick;

/** @brief An axis's explicit labels and coordinates, or its generated ticks. */
typedef struct datamunge_plot_RenderTicks {
  const datamunge_text* labels; /**< Borrowed explicit labels, NULL for numeric ticks. */
  const double* positions;      /**< Borrowed explicit positions, NULL for index positions. */
  datamunge_plot_RenderTick numeric[64]; /**< Numeric ticks, valid when labels is NULL. */
  size_t count;                /**< Number of active ticks. */
} datamunge_plot_RenderTicks;

/** @brief Builds the bounded automatic ticks or borrows the supplied tick lists. */
DATAMUNGE_C_API void datamunge_plot_render_ticks(const datamunge_plot_PlotView* plot,
    datamunge_plot_RenderLayout layout, bool horizontal, datamunge_plot_RenderTicks* out);

/** @brief Resolves the pixel and value of an in-range tick index. */
DATAMUNGE_C_API datamunge_plot_RenderTick datamunge_plot_render_tick_at(
    const datamunge_plot_RenderTicks* ticks, datamunge_plot_RenderLayout layout, bool horizontal, size_t index);

/** @brief Formats a numeric tick to three places, trimming trailing zeros and normalizing -0.
 *  The result borrows the caller's buffer or a static zero digit. A DBL_MAX_10_EXP + 16 byte
 *  buffer fits all double values. Returns DATAMUNGE_NO_MEMORY or DATAMUNGE_LENGTH_ERROR
 *  when the text cannot be written.
 */
DATAMUNGE_C_API datamunge_status datamunge_plot_render_format_tick(double value,
    char* buffer, size_t capacity, datamunge_text* out);

/** @brief Computes bounds from a valid scene's layers, fixed limits, and vertical reference lines.
 *  Returns DATAMUNGE_RUNTIME_ERROR for a plot without any series.
 */
DATAMUNGE_C_API datamunge_status datamunge_plot_render_bounds(const datamunge_plot_PlotView* plot,
    datamunge_plot_RenderBounds* out);

/** @brief Calculates logical pixel margins and adjusts bounds for the requested aspect ratio.
 *  Returns DATAMUNGE_RUNTIME_ERROR when the margins leave no drawing area.
 */
DATAMUNGE_C_API datamunge_status datamunge_plot_compute_layout(const datamunge_plot_PlotView* plot,
    datamunge_plot_RenderBounds bounds, datamunge_plot_RenderLayout* out);

/** @brief Creates a background-filled raster sized at scale device pixels per logical pixel.
 *  The caller frees out->pixels with datamunge_free(). Output is empty on failure.
 *  Returns DATAMUNGE_INVALID_ARGUMENT for invalid scale, DATAMUNGE_LENGTH_ERROR if the
 *  dimensions or buffer size exceed the supported range, or DATAMUNGE_NO_MEMORY.
 */
DATAMUNGE_C_API datamunge_status datamunge_plot_raster_create(size_t width, size_t height,
    double scale, datamunge_plot_RGB background, datamunge_plot_Raster* out);

/** @brief Renders an RGB8 image of a valid borrowed plot scene.
 *  @param plot A scene with well-formed layers, tick lists and dimensions.
 *  @param bounds Optional viewer extent override. NULL computes the ordinary plot bounds.
 *  @param scale Positive finite device pixels per logical pixel.
 *  @param out Receives the raster, or an empty value on failure. Release pixels with datamunge_free().
 *  @return DATAMUNGE_OK, DATAMUNGE_RUNTIME_ERROR when plot geometry cannot be laid out,
 *          DATAMUNGE_INVALID_ARGUMENT for invalid scale or text geometry,
 *          DATAMUNGE_LENGTH_ERROR if dimensions or scratch storage exceed the supported range,
 *          or DATAMUNGE_NO_MEMORY.
 */
DATAMUNGE_C_API datamunge_status datamunge_plot_raster_plot(const datamunge_plot_PlotView* plot,
    const datamunge_plot_RenderBounds* bounds, double scale, datamunge_plot_Raster* out);

/** @brief Row-major raster composition settings in logical pixels. */
typedef struct datamunge_plot_RasterGrid {
  size_t rows;          /**< Number of rows, at least one. */
  size_t cols;          /**< Number of columns, at least one. */
  size_t width;         /**< Logical canvas width. */
  size_t height;        /**< Logical canvas height. */
  double scale;         /**< Device pixels per logical pixel. */
  datamunge_text title; /**< Optional borrowed title. */
  int title_band;       /**< Height of a non-empty title band. */
} datamunge_plot_RasterGrid;

/** @brief Renders plot scenes row-major into a white grid with an optional title.
 *  @param grid Validated layout options.
 *  @param panels Borrowed plot scene pointers, with room for count entries.
 *  @param bounds Optional viewer extent overrides, one per panel. NULL uses plot bounds.
 *  @param count Number of panels. It may be smaller than grid capacity.
 *  @param out Receives library-allocated pixels on success, or an empty raster on failure.
 *  @return A plot rasterization status, or DATAMUNGE_INVALID_ARGUMENT for an invalid grid.
 */
DATAMUNGE_C_API datamunge_status datamunge_plot_raster_grid(datamunge_plot_RasterGrid grid,
    const datamunge_plot_PlotView* const* panels, const datamunge_plot_RenderBounds* bounds,
    size_t count, datamunge_plot_Raster* out);

/** @brief Composes existing raster panels using the same row-major grid geometry.
 *  Output follows datamunge_plot_raster_grid. Panel storage remains owned by the caller.
 */
DATAMUNGE_C_API datamunge_status datamunge_plot_raster_tile(datamunge_plot_RasterGrid grid,
    const datamunge_plot_RasterView* panels, size_t count, datamunge_plot_Raster* out);

DATAMUNGE_C_END
#endif
