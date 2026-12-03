/** @file kdtree.h
 *  @brief Deterministic balanced planar k-d tree with widened (long double hypot) distances.
 *
 *  Nodes are medians under the total order (axis coordinate, other coordinate, original index),
 *  alternating x/y by depth. Nearest queries prefer the earliest original index on equal
 *  distances; k-nearest results are ordered by (distance, original index).
 *
 *  C++: datamunge/geometry/kdtree.hpp (class KDTree2D) wraps this API.
 */
#ifndef DATAMUNGE_GEOMETRY_KDTREE_H
#define DATAMUNGE_GEOMETRY_KDTREE_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/geometry/point2d.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Opaque owned tree. Release with datamunge_geometry_KDTree2D_free(). */
typedef struct datamunge_geometry_KDTree2D datamunge_geometry_KDTree2D;

/** @brief Nearest-query phase. */
typedef enum datamunge_geometry_KDProbeAction {
  DATAMUNGE_GEOMETRY_KD_PROBE_VISIT = 0,    /**< Point distance and incumbent update. */
  DATAMUNGE_GEOMETRY_KD_PROBE_FAR_PLANE = 1 /**< Far-child plane-bound decision. */
} datamunge_geometry_KDProbeAction;

/** @brief One recorded nearest-query operation. */
typedef struct datamunge_geometry_KDNearestProbe {
  datamunge_geometry_KDProbeAction action; /**< Operation kind. */
  size_t original_index;                   /**< Current node's original index. */
  size_t child_index;                      /**< Far child's original index (SIZE_MAX on Visit). */
  int axis;                                /**< Split axis (0 = x, 1 = y). */
  long double measure;                     /**< Point distance or plane bound. */
  size_t best_index_before;                /**< Incumbent before (SIZE_MAX initially). */
  size_t best_index_after;                 /**< Incumbent after. */
  long double best_distance_before;        /**< Incumbent distance before. */
  long double best_distance_after;         /**< Incumbent distance after. */
  bool explore_far;                        /**< Far-child decision (false on Visit). */
} datamunge_geometry_KDNearestProbe;

/** @brief Nearest-query work counters. */
typedef struct datamunge_geometry_KDSearchWork {
  size_t visited_nodes;   /**< Entered nodes. */
  size_t plane_tests;     /**< Far-plane decisions. */
  size_t pruned_subtrees; /**< Far children excluded. */
} datamunge_geometry_KDSearchWork;

/** @brief Recorded nearest query. Release with datamunge_geometry_KDNearestTrace_free(). */
typedef struct datamunge_geometry_KDNearestTrace {
  datamunge_geometry_Point2D query;         /**< Query. */
  datamunge_geometry_Point2D point;         /**< Selected point. */
  size_t original_index;                    /**< Selected original index. */
  long double distance;                     /**< Distance to the selected point. */
  datamunge_geometry_Point2D* points;       /**< Original points in input order. */
  size_t point_count;                       /**< Number of points. */
  datamunge_geometry_KDSearchWork work;     /**< Counters. */
  datamunge_geometry_KDNearestProbe* probes; /**< Operations in order. */
  size_t probe_count;                       /**< Number of operations. */
} datamunge_geometry_KDNearestTrace;

/** @brief Validates @p points and builds a tree.
 *  @param points Points (duplicates allowed).  @param n Their number (0 allowed).
 *  @param max_points Point cap, zero disables (C++ default 1000000).  @param out Receives the tree.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("KDTree finite point"); DATAMUNGE_LENGTH_ERROR
 *          ("KDTree complete points"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_geometry_KDTree2D_create(const datamunge_geometry_Point2D* points, size_t n,
                                                                    size_t max_points,
                                                                    datamunge_geometry_KDTree2D** out);

/** @brief Releases @p tree (NULL allowed). */
DATAMUNGE_C_API void datamunge_geometry_KDTree2D_free(datamunge_geometry_KDTree2D* tree);

/** @brief Returns the number of stored points. */
DATAMUNGE_C_API size_t datamunge_geometry_KDTree2D_size(const datamunge_geometry_KDTree2D* tree);

/** @brief Finds a nearest stored point.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("KDTree finite point"); DATAMUNGE_LOGIC_ERROR
 *          ("KDTree nearest on empty"); DATAMUNGE_OVERFLOW ("KDTree widened distance"). */
DATAMUNGE_C_API datamunge_status datamunge_geometry_KDTree2D_nearest(const datamunge_geometry_KDTree2D* tree,
                                                                     datamunge_geometry_Point2D query,
                                                                     datamunge_geometry_Point2D* out);

/** @brief Finds up to @p k closest points ordered by (distance, original index).
 *  @param out Receives min(k, size) points (release with datamunge_free(); may be NULL when empty).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("KDTree finite point"); DATAMUNGE_OVERFLOW
 *          ("KDTree widened distance"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_geometry_KDTree2D_k_nearest(const datamunge_geometry_KDTree2D* tree,
                                                                       datamunge_geometry_Point2D query, size_t k,
                                                                       datamunge_geometry_Point2D** out,
                                                                       size_t* count);

/** @brief Finds the points within @p radius (inclusive), in traversal order; +inf includes all.
 *  @param out Receives the points (release with datamunge_free(); may be NULL when none).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("KDTree finite point", "KDTree radius");
 *          DATAMUNGE_OVERFLOW ("KDTree widened distance"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_geometry_KDTree2D_points_in_radius(
    const datamunge_geometry_KDTree2D* tree, datamunge_geometry_Point2D query, double radius,
    datamunge_geometry_Point2D** out, size_t* count);

/** @brief Nearest query recording every operation.
 *  @param max_entries Operation cap, zero disables (C++ default 1000000).
 *  @return As datamunge_geometry_KDTree2D_nearest(), plus DATAMUNGE_LENGTH_ERROR ("KDTree actual
 *          record ceiling") and DATAMUNGE_NO_MEMORY; @p out is zeroed on failure. */
DATAMUNGE_C_API datamunge_status datamunge_geometry_KDTree2D_nearest_trace(const datamunge_geometry_KDTree2D* tree,
                                                                           datamunge_geometry_Point2D query,
                                                                           size_t max_entries,
                                                                           datamunge_geometry_KDNearestTrace* out);

/** @brief Releases the arrays of @p trace (NULL allowed) and zeroes it. */
DATAMUNGE_C_API void datamunge_geometry_KDNearestTrace_free(datamunge_geometry_KDNearestTrace* trace);

DATAMUNGE_C_END

#endif /* DATAMUNGE_GEOMETRY_KDTREE_H */
