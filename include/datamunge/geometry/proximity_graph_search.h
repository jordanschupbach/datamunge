/** @file proximity_graph_search.h
 *  @brief Best-first nearest-neighbour search on a proximity graph, the search loop of navigable
 *         small-world graphs and HNSW (Malkov et al. 2014, Malkov and Yashunin 2018).
 *
 *  C++: datamunge/geometry/proximity_graph_search.hpp wraps this API. Points and neighbour lists
 *  are passed as row pointers with their lengths.
 */
#ifndef DATAMUNGE_GEOMETRY_PROXIMITY_GRAPH_SEARCH_H
#define DATAMUNGE_GEOMETRY_PROXIMITY_GRAPH_SEARCH_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Neighbours found and work done. Release with datamunge_geometry_GraphSearchResult_free(). */
typedef struct datamunge_geometry_GraphSearchResult {
  int* indices;      /**< The closest vertices found, nearest first (count entries). */
  double* distances; /**< Their Euclidean distances to the query (count entries). */
  size_t count;      /**< min(k, vertices in the final result list). */
  int evaluations;   /**< Distance computations (vertices visited). */
  int expansions;    /**< Vertices whose neighbour lists were scanned. */
} datamunge_geometry_GraphSearchResult;

/** @brief Best-first search of a proximity graph for the @p k nearest vertices to @p query.
 *
 *  Starting from @p entry, repeatedly expands the closest unexpanded vertex, keeping the
 *  max(ef, k) closest vertices seen; stops when the closest unexpanded vertex is farther than all
 *  of them.
 *  @param points Coordinates of each vertex (row pointers).  @param point_sizes Their lengths.
 *  @param point_count Number of vertices.
 *  @param adjacency Neighbour lists (row pointers).  @param adjacency_sizes Their lengths.
 *  @param adjacency_count Number of neighbour lists, must equal @p point_count.
 *  @param query Query point of @p dimension coordinates.  @param dimension Query length.
 *  @param entry Start vertex.  @param k Neighbours to return, at least 1.
 *  @param ef Result-list size controlling the stop, raised to at least @p k.
 *  @param out Receives the result (zeroed on failure).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("proximity_graph_search: one neighbour list
 *          per point", "...: entry out of range", "...: k must be at least 1", "...: the query has
 *          the wrong dimension" when a visited vertex has another length, "...: neighbour index
 *          out of range") or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_geometry_proximity_graph_search(
    const double* const* points, const size_t* point_sizes, size_t point_count, const size_t* const* adjacency,
    const size_t* adjacency_sizes, size_t adjacency_count, const double* query, size_t dimension, size_t entry, int k,
    int ef, datamunge_geometry_GraphSearchResult* out);

/** @brief Releases the arrays of @p result (NULL allowed) and zeroes it. */
DATAMUNGE_C_API void datamunge_geometry_GraphSearchResult_free(datamunge_geometry_GraphSearchResult* result);

DATAMUNGE_C_END

#endif /* DATAMUNGE_GEOMETRY_PROXIMITY_GRAPH_SEARCH_H */
