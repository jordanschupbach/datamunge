/** @file rotating_calipers.h
 *  @brief Planar diameter by rotating calipers: exact-sign antipode walk over the convex hull
 *         (datamunge/geometry/convex_hull.h) with widened farthest-pair distances, work counters
 *         and optional events; a seeded Gaussian fixture cloud.
 *
 *  C++: datamunge/geometry/rotating_calipers.hpp (polygon_diameter_run, polygon_diameter_trace,
 *  polygon_diameter, diameter_example_cloud) wraps this API.
 *
 *  Reference: M. I. Shamos (1978), Computational Geometry, PhD thesis, Yale University;
 *  G. T. Toussaint (1983), Solving geometric problems with the rotating calipers, MELECON.
 */
#ifndef DATAMUNGE_GEOMETRY_ROTATING_CALIPERS_H
#define DATAMUNGE_GEOMETRY_ROTATING_CALIPERS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/geometry/point2d.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Caps; zero disables each (C++ DiameterOptions defaults 1000000, 10000000, 1000000). */
typedef struct datamunge_geometry_DiameterOptions {
  size_t max_points;        /**< Complete input count. */
  size_t max_events;        /**< Area comparisons plus pair tests. */
  size_t max_trace_entries; /**< Retained events (trace mode). */
} datamunge_geometry_DiameterOptions;

/** @brief Event kind (values match C++ CaliperEventKind). */
typedef enum datamunge_geometry_CaliperEventKind {
  DATAMUNGE_GEOMETRY_CALIPER_AREA_ADVANCE = 0, /**< The antipode advanced. */
  DATAMUNGE_GEOMETRY_CALIPER_AREA_STOP = 1,    /**< The antipode stopped (equal area included). */
  DATAMUNGE_GEOMETRY_CALIPER_PAIR_TEST = 2     /**< A candidate pair was measured. */
} datamunge_geometry_CaliperEventKind;

/** @brief One support decision or pair test (C++ CaliperEvent). */
typedef struct datamunge_geometry_CaliperEvent {
  datamunge_geometry_CaliperEventKind kind; /**< Producing branch. */
  size_t first;                             /**< Edge start or first endpoint. */
  size_t second;                            /**< Current antipode or second endpoint. */
  size_t next;                              /**< Proposed antipode (area tests), else 0. */
  int area_sign;                            /**< Exact area-difference sign, else 0. */
  double distance;                          /**< Pair distance, else 0. */
  int improved;                             /**< 1 when the pair became the strict best. */
} datamunge_geometry_CaliperEvent;

/** @brief Farthest pair (C++ DiameterResult). */
typedef struct datamunge_geometry_DiameterResult {
  datamunge_geometry_Point2D a; /**< First endpoint. */
  datamunge_geometry_Point2D b; /**< Second endpoint. */
  double distance;              /**< Their distance. */
} datamunge_geometry_DiameterResult;

/** @brief Result, hull, counters and (trace mode) events. Release with
 *  datamunge_geometry_DiameterRun_free(). */
typedef struct datamunge_geometry_DiameterRun {
  datamunge_geometry_DiameterResult result; /**< First strictly largest pair. */
  datamunge_geometry_Point2D* hull;         /**< Canonical counterclockwise hull. */
  size_t hull_count;                        /**< Its size. */
  size_t area_tests;                        /**< Exact area comparisons. */
  size_t pair_tests;                        /**< Pair distance tests. */
  size_t pointer_advances;                  /**< Antipode advances. */
  datamunge_geometry_CaliperEvent* events;  /**< Chronological events (trace mode). */
  size_t event_count;                       /**< Their number. */
} datamunge_geometry_DiameterRun;

/** @brief The C++ default caps (1000000, 10000000, 1000000). */
DATAMUNGE_C_API datamunge_geometry_DiameterOptions datamunge_geometry_DiameterOptions_default(void);

/** @brief Releases the arrays of @p run and zeroes it (NULL is ignored). */
DATAMUNGE_C_API void datamunge_geometry_DiameterRun_free(datamunge_geometry_DiameterRun* run);

/** @brief Rotating-calipers diameter of @p points.
 *  @param points Points.  @param n Their number.  @param options Caps (NULL for the defaults).
 *  @param capture Nonzero to keep events.  @param out Receives the run (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_LENGTH_ERROR ("diameter: source policy", "diameter: event
 *          policy"); DATAMUNGE_INVALID_ARGUMENT ("diameter: nonfinite point", "diameter: need two
 *          distinct points"); DATAMUNGE_OVERFLOW ("diameter: distance range"); DATAMUNGE_LOGIC_ERROR
 *          ("diameter: antipode invariant"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_geometry_polygon_diameter_run(const datamunge_geometry_Point2D* points,
                                                                         size_t n,
                                                                         const datamunge_geometry_DiameterOptions* options,
                                                                         int capture,
                                                                         datamunge_geometry_DiameterRun* out);

/** @brief 50 points (3 z1, 2 z2) of standard normals z drawn in order with datamunge_random_normal()
 *         over MersenneTwister32(seed).
 *  @param seed Seed (C++ default 31337).  @param out Receives 50 points (datamunge_free).
 *  @return DATAMUNGE_OK or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_geometry_diameter_example_cloud(uint32_t seed,
                                                                           datamunge_geometry_Point2D** out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_GEOMETRY_ROTATING_CALIPERS_H */
