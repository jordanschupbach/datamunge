/** @file hull_algorithms.h
 *  @brief Chan's output-sensitive convex hull with a round-by-round trace, the binary-search
 *         tangent it relies on, convex layers and random point clouds of controllable hull size.
 *
 *  Group hulls use the exact-sign Graham kernel (datamunge/geometry/graham_scan.h); the wrap and
 *  tangent steps use rounded datamunge_geometry_cross() signs.
 *
 *  C++: datamunge/geometry/hull_algorithms.hpp (convex_polygon_tangent, chans_algorithm_trace,
 *  chans_algorithm, convex_layers, random_point_cloud) wraps this API.
 *
 *  Reference: T. M. Chan (1996), Optimal output-sensitive convex hull algorithms in two and three
 *  dimensions, Discrete & Computational Geometry 16(4), 361-368.
 */
#ifndef DATAMUNGE_GEOMETRY_HULL_ALGORITHMS_H
#define DATAMUNGE_GEOMETRY_HULL_ALGORITHMS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/geometry/point2d.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Tangent search result (C++ TangentSearch). Release with datamunge_geometry_TangentSearch_free(). */
typedef struct datamunge_geometry_TangentSearch {
  int index;                   /**< Tangent vertex, -1 for an empty polygon. */
  int* probes;                 /**< Vertices examined, in order. */
  size_t probe_count;          /**< Their number. */
  long long orientation_tests; /**< Orientation tests used. */
} datamunge_geometry_TangentSearch;

/** @brief Options of Chan's algorithm (C++ ChanOptions; defaults 4, 1, 1, 0). */
typedef struct datamunge_geometry_ChanOptions {
  long long initial_m; /**< First hull-size guess. */
  int square_guess;    /**< Square m after a failed round (else double it). */
  int binary_tangent;  /**< Binary-search tangents (else scan). */
  int record_geometry; /**< Keep group hulls and wrap paths. */
} datamunge_geometry_ChanOptions;

/** @brief One round (C++ ChanRound). */
typedef struct datamunge_geometry_ChanRound {
  long long m;                                 /**< Guess. */
  int groups;                                  /**< ceil(n / m). */
  int group_hull_vertices;                     /**< Vertices over all group hulls. */
  int wrap_steps;                              /**< Wrap steps taken. */
  int completed;                               /**< Whether the wrap closed. */
  long long hull_tests;                        /**< Group-hull orientation tests. */
  long long wrap_tests;                        /**< Wrap orientation tests. */
  datamunge_geometry_Point2D* group_hull_points; /**< Group hulls back to back (recorded only). */
  size_t* group_hull_offsets;                  /**< groups + 1 offsets (recorded only, else NULL). */
  datamunge_geometry_Point2D* wrap_path;       /**< Wrapped vertices (recorded only). */
  size_t wrap_path_count;                      /**< Their number. */
} datamunge_geometry_ChanRound;

/** @brief Hull and trace (C++ ChanResult). Release with datamunge_geometry_ChanResult_free(). */
typedef struct datamunge_geometry_ChanResult {
  datamunge_geometry_Point2D* hull;    /**< Strict hull, counterclockwise. */
  size_t hull_count;                   /**< Its size. */
  datamunge_geometry_ChanRound* rounds; /**< One per guess. */
  size_t round_count;                  /**< Their number. */
  long long orientation_tests;         /**< Total over all rounds. */
  int distinct_points;                 /**< Points left after removing duplicates. */
} datamunge_geometry_ChanResult;

/** @brief Point-cloud shapes (values match C++ PointCloud). */
typedef enum datamunge_geometry_PointCloud {
  DATAMUNGE_GEOMETRY_POINT_CLOUD_SQUARE = 0,   /**< Uniform in [0, 1]^2. */
  DATAMUNGE_GEOMETRY_POINT_CLOUD_DISK = 1,     /**< Uniform in the unit disk. */
  DATAMUNGE_GEOMETRY_POINT_CLOUD_GAUSSIAN = 2, /**< Standard bivariate normal. */
  DATAMUNGE_GEOMETRY_POINT_CLOUD_PARABOLA = 3  /**< (x, x^2) at shuffled integers. */
} datamunge_geometry_PointCloud;

/** @brief The C++ default options (4, square, binary, no geometry). */
DATAMUNGE_C_API datamunge_geometry_ChanOptions datamunge_geometry_ChanOptions_default(void);

/** @brief Releases the probes of @p t and zeroes it (NULL is ignored). */
DATAMUNGE_C_API void datamunge_geometry_TangentSearch_free(datamunge_geometry_TangentSearch* t);

/** @brief Releases every array of @p r and zeroes it (NULL is ignored). */
DATAMUNGE_C_API void datamunge_geometry_ChanResult_free(datamunge_geometry_ChanResult* r);

/** @brief Tangent vertex of a strictly convex counterclockwise polygon seen from an outside point:
 *         every vertex lies left of or on the ray p -> v (binary search; the farther of two
 *         collinear candidates).
 *  @param polygon Vertices.  @param k Their number.  @param p Outside point.  @param out Receives the search.
 *  @return DATAMUNGE_OK or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_geometry_convex_polygon_tangent(const datamunge_geometry_Point2D* polygon,
                                                                           size_t k, datamunge_geometry_Point2D p,
                                                                           datamunge_geometry_TangentSearch* out);

/** @brief Chan's algorithm with a round-by-round trace (duplicates removed by hashing, groups of
 *         consecutive points in input order).
 *  @param points Points.  @param n Their number.  @param options Options (NULL for the defaults).
 *  @param out Receives the result (zeroed on failure).
 *  @return DATAMUNGE_OK, a datamunge_geometry_graham_scan_counted() error or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_geometry_chans_algorithm_trace(const datamunge_geometry_Point2D* points,
                                                                          size_t n,
                                                                          const datamunge_geometry_ChanOptions* options,
                                                                          datamunge_geometry_ChanResult* out);

/** @brief Convex layer of every input point (0 = hull vertices), peeling with Chan's algorithm.
 *  @param points Points.  @param n Their number.  @param out Receives n layers.
 *  @return DATAMUNGE_OK, a Chan's-algorithm error, DATAMUNGE_INVALID_ARGUMENT ("convex_layers:
 *          nonfinite coordinate") when NaN points can never be peeled, or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_geometry_convex_layers(const datamunge_geometry_Point2D* points, size_t n,
                                                                  int* out);

/** @brief @p n points of shape @p cloud from MersenneTwister64(seed): Square and Disk use
 *         datamunge_random_uniform01(), Gaussian datamunge_random_normal(), all snapped to multiples
 *         of 2^-20; Parabola is (x, x^2) for a Fisher-Yates shuffle (datamunge_random_uniform_u64())
 *         of -n/2, ..., n - 1 - n/2. Unknown shapes are Gaussian.
 *  @param out Receives max(n, 0) points (datamunge_free; NULL when empty).  @param count Their number.
 *  @return DATAMUNGE_OK or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_geometry_random_point_cloud(int n, datamunge_geometry_PointCloud cloud,
                                                                       uint64_t seed, datamunge_geometry_Point2D** out,
                                                                       size_t* count);

DATAMUNGE_C_END

#endif /* DATAMUNGE_GEOMETRY_HULL_ALGORITHMS_H */
