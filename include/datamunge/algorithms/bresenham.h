/** @file bresenham.h
 *  @brief Integer all-octant Bresenham line rasterisation with an optional record of every
 *         error decision.
 *
 *  C++: datamunge/algorithms/bresenham.hpp wraps this API (datamunge::algorithms::bresenham_line,
 *  bresenham_line_trace, bresenham_point_count).
 *
 *  Tie rule: step x when 2*error >= -dy and y when 2*error <= dx (saved doubled error).
 *
 *  Reference: J. E. Bresenham (1965), Algorithm for computer control of a digital plotter,
 *  doi:10.1147/sj.41.0025.
 */
#ifndef DATAMUNGE_ALGORITHMS_BRESENHAM_H
#define DATAMUNGE_ALGORITHMS_BRESENHAM_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Integer pixel-centre coordinates (C++: std::pair<int,int>). */
typedef struct datamunge_algorithms_GridPoint {
  int first;  /**< x. */
  int second; /**< y. */
} datamunge_algorithms_GridPoint;

/** @brief One point and the moves selected after it. */
typedef struct datamunge_algorithms_BresenhamStep {
  datamunge_algorithms_GridPoint point; /**< Current point, before the moves. */
  int64_t error;                        /**< Current error (initially dx - dy). */
  int64_t doubled_error;                /**< 2 * error, used for both tests. */
  bool step_x;                          /**< Moves by sx after this point. */
  bool step_y;                          /**< Moves by sy after this point. */
  bool terminal;                        /**< Final endpoint (no moves). */
} datamunge_algorithms_BresenhamStep;

/** @brief Points, decisions, extents and move counters. Release with datamunge_algorithms_BresenhamTrace_free(). */
typedef struct datamunge_algorithms_BresenhamTrace {
  datamunge_algorithms_GridPoint* points;   /**< Inclusive ordered raster (library-allocated). */
  size_t point_count;                       /**< Number of points. */
  datamunge_algorithms_BresenhamStep* steps; /**< One record per point (library-allocated). */
  size_t step_count;                        /**< Number of steps (point_count, or 0 without recording). */
  int64_t dx;                               /**< |x1 - x0|. */
  int64_t dy;                               /**< |y1 - y0|. */
  size_t x_moves;                           /**< Horizontal moves. */
  size_t y_moves;                           /**< Vertical moves. */
  size_t diagonal_moves;                    /**< Iterations moving both coordinates. */
} datamunge_algorithms_BresenhamTrace;

/** @brief Number of raster points, max(|x1-x0|, |y1-y0|) + 1.
 *  @param x0 Initial x.
 *  @param y0 Initial y.
 *  @param x1 Final x.
 *  @param y1 Final y.
 *  @return The count. */
DATAMUNGE_C_API uint64_t datamunge_algorithms_bresenham_point_count(int x0, int y0, int x1, int y1);

/** @brief Rasterises a segment (both endpoints included).
 *  @param x0 Initial x.
 *  @param y0 Initial y.
 *  @param x1 Final x.
 *  @param y1 Final y.
 *  @param points Receives the points (library-allocated, release with datamunge_free()).
 *  @param count Receives the number of points.
 *  @return DATAMUNGE_OK; DATAMUNGE_LENGTH_ERROR ("Bresenham output exceeds point limit or vector
 *          capacity") if the output cannot be represented; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_bresenham_line(int x0, int y0, int x1, int y1,
                                                                     datamunge_algorithms_GridPoint** points,
                                                                     size_t* count);

/** @brief The same raster, recording every decision.
 *  @param x0 Initial x.
 *  @param y0 Initial y.
 *  @param x1 Final x.
 *  @param y1 Final y.
 *  @param max_points Maximum point count, or 0 for no limit.
 *  @param out Receives the trace (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_LENGTH_ERROR if the limit or capacity is exceeded; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_bresenham_line_trace(int x0, int y0, int x1, int y1,
                                                                           size_t max_points,
                                                                           datamunge_algorithms_BresenhamTrace* out);

/** @brief Releases the members of a trace and zeroes it (NULL is ignored).
 *  @param trace The trace. */
DATAMUNGE_C_API void datamunge_algorithms_BresenhamTrace_free(datamunge_algorithms_BresenhamTrace* trace);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_BRESENHAM_H */
