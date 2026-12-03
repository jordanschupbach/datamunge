/** @file midpoint_circle.h
 *  @brief Integer midpoint (Bresenham) circle rasterisation with eight-way reflection, optional
 *         per-octant-step capture, and a duplicate/radial-error study.
 *
 *  C++: datamunge/algorithms/midpoint_circle.hpp wraps this API (datamunge::algorithms::midpoint_circle,
 *  midpoint_circle_analyze, midpoint_circle_trace, midpoint_circle_study, midpoint_circle_demo_radius).
 *  A negative radius emits nothing.
 */
#ifndef DATAMUNGE_ALGORITHMS_MIDPOINT_CIRCLE_H
#define DATAMUNGE_ALGORITHMS_MIDPOINT_CIRCLE_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Pixel coordinates (C++: CirclePoint = std::pair<int,int>). */
typedef struct datamunge_algorithms_CirclePoint {
  int first;  /**< x. */
  int second; /**< y. */
} datamunge_algorithms_CirclePoint;

/** @brief Raw emissions and branch counts. Release with datamunge_algorithms_MidpointCircleAnalysis_free(). */
typedef struct datamunge_algorithms_MidpointCircleAnalysis {
  datamunge_algorithms_CirclePoint* points; /**< Eight reflections per octant state (library-allocated). */
  size_t point_count;                       /**< Number of points. */
  size_t iterations;                        /**< Octant states visited. */
  size_t east_steps;                        /**< d < 0 decisions. */
  size_t southeast_steps;                   /**< d >= 0 decisions. */
} datamunge_algorithms_MidpointCircleAnalysis;

/** @brief One octant step (C++: MidpointCircleStep). */
typedef struct datamunge_algorithms_MidpointCircleStep {
  int x;              /**< x before. */
  int y;              /**< y before. */
  int64_t d;          /**< Decision before. */
  bool east;          /**< d < 0. */
  int x_after;        /**< x after. */
  int y_after;        /**< y after. */
  int64_t d_after;    /**< Decision after. */
  size_t first_point; /**< First of the eight emissions. */
} datamunge_algorithms_MidpointCircleStep;

/** @brief Complete record. Release with datamunge_algorithms_MidpointCircleTrace_free(). */
typedef struct datamunge_algorithms_MidpointCircleTrace {
  int cx;                                          /**< Centre x. */
  int cy;                                          /**< Centre y. */
  int radius;                                      /**< Radius. */
  datamunge_algorithms_MidpointCircleAnalysis analysis; /**< Points and counts. */
  datamunge_algorithms_MidpointCircleStep* steps;  /**< One per iteration. */
  size_t step_count;                               /**< Number of steps. */
  size_t captured_entries;                         /**< 3 + 9 per iteration. */
} datamunge_algorithms_MidpointCircleTrace;

/** @brief Distinct pixels and radial residuals. Release with datamunge_algorithms_MidpointCircleStudy_free(). */
typedef struct datamunge_algorithms_MidpointCircleStudy {
  datamunge_algorithms_MidpointCircleAnalysis analysis; /**< Raw emissions. */
  datamunge_algorithms_CirclePoint* unique_points;      /**< Sorted distinct pixels. */
  double* radial_errors;                                /**< |hypot(dx,dy) - r| per unique pixel. */
  size_t unique_count;                                  /**< Number of unique pixels. */
  size_t duplicate_emissions;                           /**< Raw minus distinct count. */
  double maximum_radial_error;                          /**< Largest residual, 0 when empty. */
} datamunge_algorithms_MidpointCircleStudy;

/** @brief Rasterises a circle.
 *  @param cx Centre x.
 *  @param cy Centre y.
 *  @param r Radius (negative: empty).
 *  @param out Receives the analysis (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_OVERFLOW ("midpoint circle coordinate range"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_midpoint_circle_analyze(
    int cx, int cy, int r, datamunge_algorithms_MidpointCircleAnalysis* out);

/** @brief The same run with per-step capture.
 *  @param cx Centre x.
 *  @param cy Centre y.
 *  @param r Radius.
 *  @param max_entries Logical quota, 0 for none.
 *  @param out Receives the trace (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_OVERFLOW; DATAMUNGE_LENGTH_ERROR ("midpoint circle capture
 *          inputs", "midpoint circle complete capture"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_midpoint_circle_trace(
    int cx, int cy, int r, size_t max_entries, datamunge_algorithms_MidpointCircleTrace* out);

/** @brief Distinct pixels, duplicate count and radial residuals.
 *  @param cx Centre x.
 *  @param cy Centre y.
 *  @param r Radius.
 *  @param out Receives the study (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_OVERFLOW; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_midpoint_circle_study(
    int cx, int cy, int r, datamunge_algorithms_MidpointCircleStudy* out);

/** @brief Demonstration radius (12).
 *  @return 12. */
DATAMUNGE_C_API int datamunge_algorithms_midpoint_circle_demo_radius(void);

/** @brief Releases an analysis' members and zeroes it (NULL ignored).
 *  @param analysis The analysis. */
DATAMUNGE_C_API void datamunge_algorithms_MidpointCircleAnalysis_free(datamunge_algorithms_MidpointCircleAnalysis* analysis);

/** @brief Releases a trace's members and zeroes it (NULL ignored).
 *  @param trace The trace. */
DATAMUNGE_C_API void datamunge_algorithms_MidpointCircleTrace_free(datamunge_algorithms_MidpointCircleTrace* trace);

/** @brief Releases a study's members and zeroes it (NULL ignored).
 *  @param study The study. */
DATAMUNGE_C_API void datamunge_algorithms_MidpointCircleStudy_free(datamunge_algorithms_MidpointCircleStudy* study);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_MIDPOINT_CIRCLE_H */
