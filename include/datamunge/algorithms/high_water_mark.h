/** @file high_water_mark.h
 *  @brief The high-water mark of a heuristic, which brackets the work of greedy best-first search.
 *
 *  For a graph, a heuristic h and vertices s and t, H = min over s-t paths of the largest h on the
 *  path (Wilt and Ruml 2014). Edges are interleaved (u, v) pairs.
 *
 *  C++: datamunge/algorithms/high_water_mark.hpp wraps this API.
 */
#ifndef DATAMUNGE_ALGORITHMS_HIGH_WATER_MARK_H
#define DATAMUNGE_ALGORITHMS_HIGH_WATER_MARK_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Result of datamunge_algorithms_high_water_mark(). */
typedef struct datamunge_algorithms_HighWaterMark {
  double level;   /**< H, the smallest achievable maximum of h along an s-t path (inf if unreachable). */
  size_t below;   /**< Vertices reachable from s through vertices with h < H. */
  size_t at_most; /**< Vertices reachable from s through vertices with h <= H. */
} datamunge_algorithms_HighWaterMark;

/** @brief Computes H by a minimax Dijkstra and the two flood regions around it.
 *  @param n Number of vertices.
 *  @param edges Interleaved (u, v) pairs.
 *  @param edge_count Number of edges.
 *  @param start The start vertex s.
 *  @param goal The goal vertex t.
 *  @param heuristic One value per vertex.
 *  @param heuristic_size Length of @p heuristic (must equal n).
 *  @param directed Nonzero when edges are one-way.
 *  @param out Receives the result.
 *  @return DATAMUNGE_INVALID_ARGUMENT for out-of-range vertices ("high_water_mark: vertex out of
 *          range", "high_water_mark: edge vertex out of range") or a heuristic of the wrong size
 *          ("high_water_mark: one heuristic value per vertex"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_high_water_mark(size_t n, const size_t* edges, size_t edge_count,
                                                                      size_t start, size_t goal,
                                                                      const double* heuristic, size_t heuristic_size,
                                                                      int directed,
                                                                      datamunge_algorithms_HighWaterMark* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_HIGH_WATER_MARK_H */
