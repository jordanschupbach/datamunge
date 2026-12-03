/** @file xiaolin_wu_line.h
 *  @brief Xiaolin Wu two-pixel antialiased lines, viewport mapping and accumulated-ink plots.
 *
 *  C++: datamunge/algorithms/xiaolin_wu_line.hpp wraps this API (xiaolin_wu_line, wu_polyline,
 *  wu_pixel_table, wu_pixel_plot). wu_polyline reads its DataFrame columns in C++ and scales
 *  them here.
 *
 *  Reference: X. Wu (1991), An efficient antialiasing technique, SIGGRAPH Computer Graphics
 *  25(4).
 */
#ifndef DATAMUNGE_ALGORITHMS_XIAOLIN_WU_LINE_H
#define DATAMUNGE_ALGORITHMS_XIAOLIN_WU_LINE_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/plot/plot.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief One pixel contribution (layout-identical to C++ WuPixel). */
typedef struct datamunge_algorithms_WuPixel {
  int x;             /**< Horizontal pixel centre; positive is right. */
  int y;             /**< Vertical pixel centre; positive is up. */
  double brightness; /**< Contribution weight in [0, 1]. */
} datamunge_algorithms_WuPixel;

/** @brief Endpoint handling (C++ WuEndpointPolicy). */
typedef enum datamunge_algorithms_WuEndpointPolicy {
  DATAMUNGE_ALGORITHMS_WU_FULL_COLUMNS = 0,   /**< Unit ink at every rounded major coordinate. */
  DATAMUNGE_ALGORITHMS_WU_CLIPPED_COLUMNS = 1 /**< Weight columns by their overlap with the segment. */
} datamunge_algorithms_WuEndpointPolicy;

/** @brief Accumulated ink per distinct pixel, ordered by (x, y). Release with
 *         datamunge_algorithms_WuPixelTable_free(). */
typedef struct datamunge_algorithms_WuPixelTable {
  double* x;      /**< Pixel x. */
  double* y;      /**< Pixel y. */
  double* weight; /**< Summed brightness (in input order). */
  size_t rows;    /**< Number of distinct pixels. */
} datamunge_algorithms_WuPixelTable;

/** @brief Two contributions per major-axis column of the segment (x0, y0)-(x1, y1).
 *  @param policy A datamunge_algorithms_WuEndpointPolicy value.
 *  @param out Receives the contributions (datamunge_alloc(); NULL when none; datamunge_free()).
 *  @param count Receives their number.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("Wu: unknown endpoint policy", "Wu: coordinate
 *          is non-finite or outside the safe int range"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_xiaolin_wu_line(double x0, double y0, double x1, double y1,
                                                                      int policy,
                                                                      datamunge_algorithms_WuPixel** out,
                                                                      size_t* count);

/** @brief Checks a polyline policy and viewport.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("Wu: unknown endpoint policy", "Wu: viewport
 *          dimensions must be at least four"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_wu_check_viewport(int policy, int width, int height);

/** @brief Scales finite coordinates in place into [1, extent - 2] (constant data maps to the centre).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("Wu: coordinates must be finite numeric cells"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_wu_scale_coordinates(double* values, size_t n, int extent);

/** @brief Concatenated lines through already scaled points (one point gives a single dot).
 *  @return As datamunge_algorithms_xiaolin_wu_line(). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_wu_polyline_scaled(const double* x, const double* y, size_t n,
                                                                         int policy,
                                                                         datamunge_algorithms_WuPixel** out,
                                                                         size_t* count);

/** @brief Full polyline: checks the viewport, scales copies of @p x and @p y, then draws.
 *  @return As the three steps. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_wu_polyline(const double* x, const double* y, size_t n,
                                                                  int width, int height, int policy,
                                                                  datamunge_algorithms_WuPixel** out,
                                                                  size_t* count);

/** @brief Sums contributions per pixel.
 *  @param out Receives the table (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("Wu: contribution brightness must be finite and
 *          in [0,1]"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_wu_pixel_table(const datamunge_algorithms_WuPixel* pixels,
                                                                     size_t n,
                                                                     datamunge_algorithms_WuPixelTable* out);

/** @brief Releases a table and zeroes it (NULL is ignored). */
DATAMUNGE_C_API void datamunge_algorithms_WuPixelTable_free(datamunge_algorithms_WuPixelTable* t);

/** @brief Draws accumulated ink as grey unit squares.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("Wu: cannot plot an empty pixel set", or a
 *          table error); DATAMUNGE_NO_MEMORY; or a builder error. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_wu_pixel_plot(datamunge_plot_PlotBuilder* p,
                                                                    const datamunge_algorithms_WuPixel* pixels,
                                                                    size_t n);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_XIAOLIN_WU_LINE_H */
