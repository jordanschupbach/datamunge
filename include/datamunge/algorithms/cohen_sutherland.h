/** @file cohen_sutherland.h
 *  @brief Cohen-Sutherland line clipping against an axis-aligned rectangle, with outcodes and an
 *         optional record of each accept/reject/edge-cut decision.
 *
 *  C++: datamunge/algorithms/cohen_sutherland.hpp wraps this API (datamunge::algorithms::cohen_sutherland_outcode,
 *  cohen_sutherland_clip, cohen_sutherland_clip_trace).
 *
 *  Outcode bits: 1 left (x < xmin), 2 right (x > xmax), 4 bottom (y < ymin), 8 top (y > ymax).
 *  Intersections are computed in long double against the original segment.
 *
 *  Reference: W. M. Newman and R. F. Sproull (1979), Principles of Interactive Computer Graphics,
 *  2nd ed., McGraw-Hill, section 5.2.
 */
#ifndef DATAMUNGE_ALGORITHMS_COHEN_SUTHERLAND_H
#define DATAMUNGE_ALGORITHMS_COHEN_SUTHERLAND_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Visible part of a segment (all zeros when rejected). */
typedef struct datamunge_algorithms_ClippedSegment {
  bool visible; /**< Whether any part of the segment is inside the rectangle. */
  double x0;    /**< First endpoint x. */
  double y0;    /**< First endpoint y. */
  double x1;    /**< Second endpoint x. */
  double y1;    /**< Second endpoint y. */
} datamunge_algorithms_ClippedSegment;

/** @brief Decision taken at one step. */
typedef enum datamunge_algorithms_ClipAction {
  DATAMUNGE_ALGORITHMS_CLIP_ACCEPT = 0, /**< Both outcodes zero. */
  DATAMUNGE_ALGORITHMS_CLIP_REJECT = 1, /**< Outcodes share an outside bit. */
  DATAMUNGE_ALGORITHMS_CLIP_TOP = 2,    /**< Cut at y = ymax. */
  DATAMUNGE_ALGORITHMS_CLIP_BOTTOM = 3, /**< Cut at y = ymin. */
  DATAMUNGE_ALGORITHMS_CLIP_RIGHT = 4,  /**< Cut at x = xmax. */
  DATAMUNGE_ALGORITHMS_CLIP_LEFT = 5    /**< Cut at x = xmin. */
} datamunge_algorithms_ClipAction;

/** @brief State before one decision and the decision taken. */
typedef struct datamunge_algorithms_CohenSutherlandStep {
  long double x0;                         /**< Current first x. */
  long double y0;                         /**< Current first y. */
  long double x1;                         /**< Current second x. */
  long double y1;                         /**< Current second y. */
  uint8_t code0;                          /**< First outcode. */
  uint8_t code1;                          /**< Second outcode. */
  datamunge_algorithms_ClipAction action; /**< Decision. */
  size_t replaced_endpoint;               /**< 0 or 1 for a cut, 2 for accept/reject. */
  long double intersection_x;             /**< Cut point x. */
  long double intersection_y;             /**< Cut point y. */
  uint8_t new_code;                       /**< Outcode of the cut point. */
} datamunge_algorithms_CohenSutherlandStep;

/** @brief Result and steps (at most four cuts plus the final accept/reject). */
typedef struct datamunge_algorithms_CohenSutherlandTrace {
  datamunge_algorithms_ClippedSegment result;        /**< Clipped segment. */
  datamunge_algorithms_CohenSutherlandStep steps[5]; /**< Steps; the last is accept or reject. */
  size_t step_count;                                 /**< Number of steps. */
  size_t intersections;                              /**< Edge cuts. */
  size_t outcode_evaluations;                        /**< Outcodes computed. */
  size_t or_tests;                                   /**< Accept tests. */
  size_t and_tests;                                  /**< Reject tests. */
} datamunge_algorithms_CohenSutherlandTrace;

/** @brief Outcode of (x, y) for the rectangle [xmin, xmax] x [ymin, ymax].
 *  @param x Point x.
 *  @param y Point y.
 *  @param xmin Left bound.
 *  @param ymin Bottom bound.
 *  @param xmax Right bound.
 *  @param ymax Top bound.
 *  @param out Receives the four-bit code.
 *  @return DATAMUNGE_OK, or DATAMUNGE_INVALID_ARGUMENT ("Cohen-Sutherland requires finite coordinates",
 *          "Cohen-Sutherland requires ordered rectangle bounds"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_cohen_sutherland_outcode(double x, double y, double xmin, double ymin,
                                                                               double xmax, double ymax, uint8_t* out);

/** @brief Clips the segment (x0, y0)-(x1, y1) to the rectangle.
 *  @param x0 First endpoint x.
 *  @param y0 First endpoint y.
 *  @param x1 Second endpoint x.
 *  @param y1 Second endpoint y.
 *  @param xmin Left bound.
 *  @param ymin Bottom bound.
 *  @param xmax Right bound.
 *  @param ymax Top bound.
 *  @param out Receives the clipped segment.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT as for the outcode; DATAMUNGE_OVERFLOW when working
 *          arithmetic fails. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_cohen_sutherland_clip(double x0, double y0, double x1, double y1,
                                                                            double xmin, double ymin, double xmax,
                                                                            double ymax,
                                                                            datamunge_algorithms_ClippedSegment* out);

/** @brief As datamunge_algorithms_cohen_sutherland_clip(), recording each step.
 *  @param x0 First endpoint x.
 *  @param y0 First endpoint y.
 *  @param x1 Second endpoint x.
 *  @param y1 Second endpoint y.
 *  @param xmin Left bound.
 *  @param ymin Bottom bound.
 *  @param xmax Right bound.
 *  @param ymax Top bound.
 *  @param out Receives the trace.
 *  @return As datamunge_algorithms_cohen_sutherland_clip(). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_cohen_sutherland_clip_trace(
    double x0, double y0, double x1, double y1, double xmin, double ymin, double xmax, double ymax,
    datamunge_algorithms_CohenSutherlandTrace* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_COHEN_SUTHERLAND_H */
