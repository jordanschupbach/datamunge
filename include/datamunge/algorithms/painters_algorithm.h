/** @file painters_algorithm.h
 *  @brief Stable object-depth ordering and clipped rectangle overdraw, with the write history.
 *
 *  C++: datamunge/algorithms/painters_algorithm.hpp wraps this API (datamunge::algorithms::
 *  painter_order, painter_render, painter_trace).
 *
 *  Reference: MIT 6.838, Painter's Algorithm.
 */
#ifndef DATAMUNGE_ALGORITHMS_PAINTERS_ALGORITHM_H
#define DATAMUNGE_ALGORITHMS_PAINTERS_ALGORITHM_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Inclusive integer-pixel rectangle with one constant depth (larger is farther). */
typedef struct datamunge_algorithms_DepthRect {
  int x0;       /**< Inclusive left pixel. */
  int y0;       /**< Inclusive top pixel. */
  int x1;       /**< Inclusive right pixel; below x0 means empty. */
  int y1;       /**< Inclusive bottom pixel; below y0 means empty. */
  double depth; /**< Finite sorting key; greater is painted earlier. */
  int color;    /**< Integer color id. */
} datamunge_algorithms_DepthRect;

/** @brief One pixel assignment in stable back-to-front traversal. */
typedef struct datamunge_algorithms_PainterWrite {
  size_t object; /**< Original rectangle index. */
  int x;         /**< Pixel column. */
  int y;         /**< Pixel row. */
  int before;    /**< Value before the assignment. */
  int after;     /**< Assigned color. */
} datamunge_algorithms_PainterWrite;

/** @brief Paint order, final raster and optional write history. Release with
 *         datamunge_algorithms_PainterTrace_free(). */
typedef struct datamunge_algorithms_PainterTrace {
  int* order;                               /**< Original indices in stable descending depth order. */
  size_t order_size;                        /**< Number of rectangles. */
  int* raster;                              /**< Row-major height x width colors; zero background. */
  int width;                                /**< Raster width. */
  int height;                               /**< Raster height. */
  datamunge_algorithms_PainterWrite* writes; /**< Assignments in execution order (NULL for render). */
  size_t write_count;                       /**< Number of writes. */
} datamunge_algorithms_PainterTrace;

/** @brief Stable descending-depth order of @p n finite depths.
 *  @param depths Depths.
 *  @param n Number of depths (at most INT_MAX).
 *  @param order Caller buffer of @p n entries; receives original indices (equal depths ascending).
 *  @return DATAMUNGE_OK; DATAMUNGE_LENGTH_ERROR ("painter index range");
 *          DATAMUNGE_INVALID_ARGUMENT ("painter nonfinite depth"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_painter_order(const double* depths, size_t n, int* order);

/** @brief Renders constant-depth rectangles back to front with clipped overdraw (no history).
 *  @param rects Rectangles.
 *  @param n Number of rectangles.
 *  @param width Raster width (nonnegative).
 *  @param height Raster height (nonnegative).
 *  @param out Receives order and raster (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("painter negative dimensions",
 *          "painter nonfinite depth"); DATAMUNGE_LENGTH_ERROR ("painter index range",
 *          "painter raster size"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_painter_render(const datamunge_algorithms_DepthRect* rects,
                                                                     size_t n, int width, int height,
                                                                     datamunge_algorithms_PainterTrace* out);

/** @brief As datamunge_algorithms_painter_render(), also recording every pixel assignment.
 *  @param rects Rectangles.
 *  @param n Number of rectangles.
 *  @param width Raster width.
 *  @param height Raster height.
 *  @param max_writes Maximum recorded writes; zero disables the cap.
 *  @param out Receives the trace (zeroed on failure).
 *  @return As painter_render, plus DATAMUNGE_LENGTH_ERROR ("painter write history cap"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_painter_trace(const datamunge_algorithms_DepthRect* rects,
                                                                    size_t n, int width, int height,
                                                                    size_t max_writes,
                                                                    datamunge_algorithms_PainterTrace* out);

/** @brief Releases a trace and zeroes it (NULL is ignored).
 *  @param trace The trace. */
DATAMUNGE_C_API void datamunge_algorithms_PainterTrace_free(datamunge_algorithms_PainterTrace* trace);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_PAINTERS_ALGORITHM_H */
