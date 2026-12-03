/** @file newell_normal.h
 *  @brief Newell's polygon normal: translated cyclic cross-product sum in long double, rounded
 *         raw/unit normals and vector area, centroid-plane distances and per-edge traces.
 *
 *  Polygons are n vertices stored as 3n doubles (x, y, z per vertex).
 *
 *  C++: datamunge/algorithms/newell_normal.hpp wraps this API (newell_normal_raw, newell_normal,
 *  newell_polygon_area, newell_analyze, newell_trace, newell_demo_polygons).
 *
 *  Reference: Sutherland, Sproull and Schumacker (1974), A characterization of ten
 *  hidden-surface algorithms, ACM Computing Surveys 6(1) (Newell's method).
 */
#ifndef DATAMUNGE_ALGORITHMS_NEWELL_NORMAL_H
#define DATAMUNGE_ALGORITHMS_NEWELL_NORMAL_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Normal, area and plane diagnostics (distances go to a caller buffer). */
typedef struct datamunge_algorithms_NewellAnalysis {
  double raw[3];               /**< Rounded twice-vector-area sum. */
  double unit[3];              /**< Rounded unit direction (zero without direction). */
  double vector_area;          /**< Half the wide sum's length. */
  long double plane_origin[3]; /**< Wide centroid. */
  double max_plane_distance;   /**< Maximum absolute plane distance. */
  bool has_direction;          /**< Nonzero wide sum. */
  size_t edges;                /**< Edges processed (n). */
} datamunge_algorithms_NewellAnalysis;

/** @brief One cyclic edge. */
typedef struct datamunge_algorithms_NewellEdge {
  size_t index;            /**< Start vertex. */
  size_t next;             /**< End vertex (cyclic). */
  long double from[3];     /**< Start minus origin. */
  long double to[3];       /**< End minus origin. */
  long double cross[3];    /**< from x to. */
  long double sum_after[3]; /**< Running sum after this edge. */
} datamunge_algorithms_NewellEdge;

/** @brief Runs Newell's method.
 *  @param coords 3n finite coordinates.  @param n Vertex count.
 *  @param max_entries History cap (3 + 5n units) when @p edges is non-NULL; zero disables it.
 *  @param edges Buffer of n edge records, or NULL.
 *  @param distances Buffer of n signed plane distances, or NULL to skip diagnostics.
 *  @param origin Receives the translation origin (first vertex, zero if empty; may be NULL).
 *  @param captured_entries Receives 3 + 5n when @p edges is non-NULL (may be NULL).
 *  @param out Receives the analysis.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("Newell: finite complete coordinates required");
 *          DATAMUNGE_LENGTH_ERROR ("Newell: complete history geometry", "Newell: complete capture policy");
 *          DATAMUNGE_OVERFLOW ("Newell: wide translation/centroid overflow", "Newell: wide edge/sum overflow",
 *          "Newell: wide norm overflow", "Newell: nonfinite output", "Newell: plane origin overflow"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_newell_analyze(const double* coords, size_t n, size_t max_entries,
                                                                     datamunge_algorithms_NewellEdge* edges,
                                                                     double* distances, long double origin[3],
                                                                     size_t* captured_entries,
                                                                     datamunge_algorithms_NewellAnalysis* out);

/** @brief Number of demonstration polygons (4).  @return The count. */
DATAMUNGE_C_API size_t datamunge_algorithms_newell_demo_count(void);

/** @brief One demonstration polygon.
 *  @param index Polygon index (< datamunge_algorithms_newell_demo_count()).
 *  @param name Receives the static name.  @param coords Buffer of 12 coordinates.
 *  @param n Receives the vertex count.
 *  @return DATAMUNGE_OK; DATAMUNGE_OUT_OF_RANGE ("newell_demo_polygon: index out of range"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_newell_demo_polygon(size_t index, const char** name,
                                                                          double coords[12], size_t* n);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_NEWELL_NORMAL_H */
