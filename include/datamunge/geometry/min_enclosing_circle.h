/** @file min_enclosing_circle.h
 *  @brief Seeded incremental (Welzl-style, three nested loops) enclosing circles with optional
 *         containment/rebuild events, residual checks and boundary sampling.
 *
 *  Points are processed in a Fisher-Yates order drawn from MT19937-64 seeded with 42; boundary
 *  circles are formed in translated long double arithmetic. Containment uses the tolerance
 *  distance <= radius + 1e-9 * max(1, radius).
 *
 *  C++: datamunge/geometry/min_enclosing_circle.hpp wraps this API.
 */
#ifndef DATAMUNGE_GEOMETRY_MIN_ENCLOSING_CIRCLE_H
#define DATAMUNGE_GEOMETRY_MIN_ENCLOSING_CIRCLE_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/geometry/point2d.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Planar circle. */
typedef struct datamunge_geometry_Circle {
  datamunge_geometry_Point2D center; /**< Center. */
  double radius;                     /**< Radius. */
} datamunge_geometry_Circle;

/** @brief One containment test and its immediate rebuild. */
typedef struct datamunge_geometry_EnclosingCircleEvent {
  unsigned depth;                   /**< Loop depth 0..2. */
  size_t input_index;               /**< Original index of the tested point. */
  int contained;                    /**< Containment result. */
  datamunge_geometry_Circle before; /**< Circle before the test. */
  datamunge_geometry_Circle after;  /**< Circle after the test/rebuild. */
} datamunge_geometry_EnclosingCircleEvent;

/** @brief Input, processing order, events and result. Release with
 *  datamunge_geometry_EnclosingCircleTrace_free(). */
typedef struct datamunge_geometry_EnclosingCircleTrace {
  datamunge_geometry_Point2D* input;               /**< Input copy. */
  datamunge_geometry_Point2D* shuffled;            /**< Processing order. */
  size_t* permutation;                             /**< Original index at each shuffled position. */
  size_t count;                                    /**< Length of input/shuffled/permutation. */
  datamunge_geometry_Circle initial;               /**< Singleton circle at the first shuffled point. */
  datamunge_geometry_Circle result;                /**< Final circle. */
  datamunge_geometry_EnclosingCircleEvent* events; /**< Tests and rebuilds. */
  size_t event_count;                              /**< Number of events. */
  size_t captured_entries;                         /**< Admitted capture units (3 * count + events). */
} datamunge_geometry_EnclosingCircleTrace;

/** @brief Residuals of points against a circle. Release with datamunge_geometry_EnclosingCircleCheck_free(). */
typedef struct datamunge_geometry_EnclosingCircleCheck {
  double* residuals;    /**< Signed radial residuals, input order. */
  size_t count;         /**< Number of residuals. */
  size_t outside;       /**< Residuals above the tolerance. */
  size_t near_boundary; /**< |residual| within the tolerance. */
} datamunge_geometry_EnclosingCircleCheck;

/** @brief Enclosing circle of @p points.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("min_enclosing_circle: nonempty input required",
 *          "min_enclosing_circle: finite points required"); DATAMUNGE_OVERFLOW ("circle: unrepresentable
 *          boundary geometry", "circle: unresolved circumcircle determinant"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_geometry_min_enclosing_circle(const datamunge_geometry_Point2D* points,
                                                                        size_t n, datamunge_geometry_Circle* out);

/** @brief Enclosing circle with its event history.
 *  @param max_entries Capture quota; zero disables.
 *  @param out Receives the trace (zeroed on failure).
 *  @return As datamunge_geometry_min_enclosing_circle(), plus DATAMUNGE_LENGTH_ERROR
 *          ("min_enclosing_circle: quota exceeded"). */
DATAMUNGE_C_API datamunge_status datamunge_geometry_min_enclosing_circle_trace(
    const datamunge_geometry_Point2D* points, size_t n, size_t max_entries,
    datamunge_geometry_EnclosingCircleTrace* out);

/** @brief Releases the arrays of @p trace (NULL allowed) and zeroes it. */
DATAMUNGE_C_API void datamunge_geometry_EnclosingCircleTrace_free(datamunge_geometry_EnclosingCircleTrace* trace);

/** @brief Signed residuals of @p points against @p circle with the producer's tolerance.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("circle: finite nonnegative geometry required",
 *          "enclosing_circle_check: finite points required"); DATAMUNGE_OVERFLOW
 *          ("enclosing_circle_check: residual overflow"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_geometry_enclosing_circle_check(datamunge_geometry_Circle circle,
                                                                           const datamunge_geometry_Point2D* points,
                                                                           size_t n,
                                                                           datamunge_geometry_EnclosingCircleCheck* out);

/** @brief Releases the residuals of @p check (NULL allowed) and zeroes it. */
DATAMUNGE_C_API void datamunge_geometry_EnclosingCircleCheck_free(datamunge_geometry_EnclosingCircleCheck* check);

/** @brief The eighty-point demo cloud: normal(0, 2) pairs from MersenneTwister32 seeded 2718281.
 *  @param out Receives 80 points (release with datamunge_free()).
 *  @return DATAMUNGE_OK or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_geometry_enclosing_circle_demo(datamunge_geometry_Point2D** out);

/** @brief @p segments boundary samples plus a closing copy of the first.
 *  @param out Receives segments + 1 points (release with datamunge_free()).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("circle: finite nonnegative geometry required",
 *          "circle_boundary: positive segments required"); DATAMUNGE_LENGTH_ERROR ("circle_boundary: too
 *          many segments"); DATAMUNGE_OVERFLOW ("circle: unrepresentable boundary geometry"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_geometry_circle_boundary(datamunge_geometry_Circle circle, size_t segments,
                                                                    datamunge_geometry_Point2D** out);

/** @brief Zero-radius circle at @p p.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT ("circle_from_one_point: finite point required"). */
DATAMUNGE_C_API datamunge_status datamunge_geometry_circle_from_one_point(datamunge_geometry_Point2D p,
                                                                          datamunge_geometry_Circle* out);

/** @brief Diameter circle of @p a and @p b.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("circle_from_one_point: finite point required");
 *          DATAMUNGE_OVERFLOW ("circle: unrepresentable boundary geometry"). */
DATAMUNGE_C_API datamunge_status datamunge_geometry_circle_from_two_points(datamunge_geometry_Point2D a,
                                                                           datamunge_geometry_Point2D b,
                                                                           datamunge_geometry_Circle* out);

/** @brief Circumcircle of a, b, c, or the farthest-pair diameter for collinear points.
 *  @return As datamunge_geometry_circle_from_two_points(), plus DATAMUNGE_OVERFLOW ("circle: unresolved
 *          circumcircle determinant"). */
DATAMUNGE_C_API datamunge_status datamunge_geometry_circle_from_three_points(datamunge_geometry_Point2D a,
                                                                             datamunge_geometry_Point2D b,
                                                                             datamunge_geometry_Point2D c,
                                                                             datamunge_geometry_Circle* out);

/** @brief Tolerance-aware containment test.
 *  @param out Receives 1 or 0.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("circle: finite nonnegative geometry required",
 *          "circle_from_one_point: finite point required"). */
DATAMUNGE_C_API datamunge_status datamunge_geometry_circle_contains(datamunge_geometry_Circle circle,
                                                                    datamunge_geometry_Point2D p, int* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_GEOMETRY_MIN_ENCLOSING_CIRCLE_H */
