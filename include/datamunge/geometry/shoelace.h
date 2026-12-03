/** @file shoelace.h
 *  @brief Anchored, compensated (Neumaier) shoelace polygon area in long double.
 *
 *  Coordinates are translated to the first vertex, each edge determinant is formed in long
 *  double and summed with a running compensation; the final signed area is rounded to double.
 *
 *  C++: datamunge/geometry/shoelace.hpp wraps this API.
 */
#ifndef DATAMUNGE_GEOMETRY_SHOELACE_H
#define DATAMUNGE_GEOMETRY_SHOELACE_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/geometry/point2d.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Size policies; zero disables (C++ defaults 1000000 each). */
typedef struct datamunge_geometry_ShoelaceOptions {
  size_t max_vertices; /**< Input vertex cap. */
  size_t max_records;  /**< Captured edge record cap. */
} datamunge_geometry_ShoelaceOptions;

/** @brief One edge term (trace only). */
typedef struct datamunge_geometry_ShoelaceEdge {
  size_t from;                     /**< Preceding vertex (first record closes last to first). */
  size_t to;                       /**< Next vertex. */
  long double determinant;         /**< Anchored cross product. */
  long double signed_partial_area; /**< Compensated partial sum divided by two. */
} datamunge_geometry_ShoelaceEdge;

/** @brief Area and optional terms. Release with datamunge_geometry_ShoelaceRun_free(). */
typedef struct datamunge_geometry_ShoelaceRun {
  double signed_area;                     /**< CCW-positive area rounded to double. */
  double area;                            /**< Absolute signed area. */
  size_t edge_terms;                      /**< Evaluated determinants (zero below three vertices). */
  datamunge_geometry_ShoelaceEdge* edges; /**< Edge records (trace only). */
  size_t edge_count;                      /**< Number of records. */
} datamunge_geometry_ShoelaceRun;

/** @brief Returns the default policies. */
DATAMUNGE_C_API datamunge_geometry_ShoelaceOptions datamunge_geometry_ShoelaceOptions_default(void);

/** @brief Computes the signed area of a polygon (fewer than three vertices give zero).
 *  @param vertices Vertices in order.  @param n Their number.  @param options Policies (NULL for defaults).
 *  @param capture Nonzero to record edge terms.  @param out Receives the run (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_LENGTH_ERROR ("shoelace: vertices", "shoelace: history");
 *          DATAMUNGE_INVALID_ARGUMENT ("shoelace: finite coordinates"); DATAMUNGE_OVERFLOW
 *          ("shoelace: intermediate", "shoelace: area range"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_geometry_shoelace_run(const datamunge_geometry_Point2D* vertices, size_t n,
                                                                 const datamunge_geometry_ShoelaceOptions* options,
                                                                 int capture, datamunge_geometry_ShoelaceRun* out);

/** @brief Releases the records of @p run (NULL allowed) and zeroes them. */
DATAMUNGE_C_API void datamunge_geometry_ShoelaceRun_free(datamunge_geometry_ShoelaceRun* run);

/** @brief The regular n-gon (cos(2 pi i/n), sin(2 pi i/n)).
 *  @param n Vertex count, 3..1000000.  @param out Receives n vertices (release with datamunge_free()).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("shoelace: regular n"); DATAMUNGE_LENGTH_ERROR
 *          ("shoelace: regular vertices"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_geometry_shoelace_regular_polygon(size_t n,
                                                                             datamunge_geometry_Point2D** out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_GEOMETRY_SHOELACE_H */
