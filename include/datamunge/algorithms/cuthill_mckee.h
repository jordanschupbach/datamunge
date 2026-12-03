/** @file cuthill_mckee.h
 *  @brief Deterministic (reverse) Cuthill-McKee orderings with complete traces, and symmetric
 *         sparsity-pattern permutation, bandwidth/profile metrics, coordinates and band patterns.
 *
 *  Graphs are compressed adjacency lists: row i holds entries[offsets[i] .. offsets[i+1]).
 *  Self loops and duplicates are ignored; every edge must appear in both directions.
 *
 *  C++: datamunge/algorithms/cuthill_mckee.hpp wraps this API (datamunge::algorithms::cuthill_mckee,
 *  cuthill_mckee_trace, inverse_ordering, permute_symmetric_pattern, symmetric_pattern_metrics,
 *  symmetric_pattern_coordinates, symmetric_band_pattern).
 *
 *  Reference: Cuthill and McKee (1969), Reducing the bandwidth of sparse symmetric matrices,
 *  Proc. 24th ACM National Conference, 157-172.
 */
#ifndef DATAMUNGE_ALGORITHMS_CUTHILL_MCKEE_H
#define DATAMUNGE_ALGORITHMS_CUTHILL_MCKEE_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief A graph as compressed adjacency lists.
 *  Library-built patterns are released with datamunge_algorithms_SparsePattern_free(). */
typedef struct datamunge_algorithms_SparsePattern {
  size_t vertex_count; /**< Number of vertices n. */
  size_t* offsets;     /**< n+1 row offsets into entries (offsets[0] = 0). */
  int* entries;        /**< Neighbour ids, offsets[n] entries. */
} datamunge_algorithms_SparsePattern;

/** @brief One queue removal: the vertex and the neighbours it discovered. */
typedef struct datamunge_algorithms_CuthillMcKeeStep {
  int vertex;         /**< Removed original id. */
  size_t first;       /**< Index of its first discovery in the trace's enqueued array. */
  size_t count;       /**< Number of discoveries. */
} datamunge_algorithms_CuthillMcKeeStep;

/** @brief Complete output and queue history of one traversal (arrays of vertex_count entries
 *  unless stated). Release with datamunge_algorithms_CuthillMcKeeTrace_free(). */
typedef struct datamunge_algorithms_CuthillMcKeeTrace {
  size_t vertex_count;   /**< n. */
  int* order;            /**< New position to original vertex (reversed if requested). */
  int* position;         /**< Original vertex to new position. */
  int* forward_order;    /**< Queue-removal order. */
  int* degree;           /**< Distinct off-diagonal degree. */
  int* parent;           /**< Discovering vertex; roots are their own parent. */
  int* level;            /**< BFS distance from the component root. */
  int* roots;            /**< Component roots in traversal order. */
  size_t root_count;     /**< Number of roots. */
  datamunge_algorithms_CuthillMcKeeStep* steps; /**< One removal per vertex. */
  int* enqueued;         /**< Discoveries of all steps, step after step (neighbor_enqueues entries). */
  size_t adjacency_scans;   /**< Twice the normalized edge count. */
  size_t neighbor_enqueues; /**< n minus the component count. */
} datamunge_algorithms_CuthillMcKeeTrace;

/** @brief Bandwidth and envelope widths of a symmetric pattern under an ordering.
 *  Release with datamunge_algorithms_SymmetricPatternMetrics_free(). */
typedef struct datamunge_algorithms_SymmetricPatternMetrics {
  size_t bandwidth;      /**< Maximum off-diagonal distance. */
  size_t lower_profile;  /**< Sum of lower widths. */
  size_t upper_profile;  /**< Sum of upper widths. */
  size_t edges;          /**< Distinct undirected edges. */
  size_t size;           /**< Number of rows (length of the width arrays). */
  size_t* lower_width;   /**< Lower envelope width per new row. */
  size_t* upper_width;   /**< Upper envelope width per new row. */
} datamunge_algorithms_SymmetricPatternMetrics;

/** @brief Plotting coordinates of a permuted pattern. Release with
 *  datamunge_algorithms_SymmetricPatternCoordinates_free(). */
typedef struct datamunge_algorithms_SymmetricPatternCoordinates {
  size_t size;    /**< Number of structural entries. */
  double* row;    /**< New row of each entry. */
  double* column; /**< New column of each entry. */
} datamunge_algorithms_SymmetricPatternCoordinates;

/** @brief Minimum-degree-start Cuthill-McKee ordering (neighbours by degree, then id).
 *  @param graph The graph.
 *  @param reverse Whether to reverse the order (RCM).
 *  @param order Buffer of graph->vertex_count new-to-original ids.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("CM: invalid endpoint", "CM: asymmetric
 *          pattern"); DATAMUNGE_LENGTH_ERROR ("CM: too many vertices"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_cuthill_mckee(const datamunge_algorithms_SparsePattern* graph,
                                                                    bool reverse, int* order);

/** @brief The same traversal with its complete history.
 *  @param graph The graph.
 *  @param reverse Whether to reverse the order.
 *  @param max_vertices Budget on the vertex count; zero disables it.
 *  @param max_adjacency_entries Budget on raw adjacency entries; zero disables it.
 *  @param out Receives the trace (zeroed on failure).
 *  @return As datamunge_algorithms_cuthill_mckee(), plus DATAMUNGE_LENGTH_ERROR ("CM: complete trace cap exceeded"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_cuthill_mckee_trace(const datamunge_algorithms_SparsePattern* graph,
                                                                          bool reverse, size_t max_vertices,
                                                                          size_t max_adjacency_entries,
                                                                          datamunge_algorithms_CuthillMcKeeTrace* out);

/** @brief Releases a trace and zeroes it (NULL is ignored).
 *  @param trace The trace. */
DATAMUNGE_C_API void datamunge_algorithms_CuthillMcKeeTrace_free(datamunge_algorithms_CuthillMcKeeTrace* trace);

/** @brief Inverts a permutation.
 *  @param order New-to-original ids.
 *  @param n Length.
 *  @param position Buffer of n original-to-new positions.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("CM: invalid permutation"); DATAMUNGE_LENGTH_ERROR. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_inverse_ordering(const int* order, size_t n, int* position);

/** @brief Normalizes @p graph and relabels it by @p order (rows sorted).
 *  @param graph The graph.
 *  @param order New-to-original ids.
 *  @param order_size Length of @p order (must equal the vertex count).
 *  @param out Receives the permuted pattern (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("CM: invalid endpoint", "CM: order size mismatch",
 *          "CM: invalid permutation", "CM: asymmetric pattern"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_permute_symmetric_pattern(
    const datamunge_algorithms_SparsePattern* graph, const int* order, size_t order_size,
    datamunge_algorithms_SparsePattern* out);

/** @brief Bandwidth and profiles of @p graph under @p order.
 *  @param graph The graph.
 *  @param order New-to-original ids.
 *  @param order_size Length of @p order.
 *  @param out Receives the metrics (zeroed on failure).
 *  @return As datamunge_algorithms_permute_symmetric_pattern(). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_symmetric_pattern_metrics(
    const datamunge_algorithms_SparsePattern* graph, const int* order, size_t order_size,
    datamunge_algorithms_SymmetricPatternMetrics* out);

/** @brief Releases metrics and zeroes them (NULL is ignored).
 *  @param metrics The metrics. */
DATAMUNGE_C_API void datamunge_algorithms_SymmetricPatternMetrics_free(datamunge_algorithms_SymmetricPatternMetrics* metrics);

/** @brief Row-major structural coordinates of the permuted pattern.
 *  @param graph The graph.
 *  @param order New-to-original ids.
 *  @param order_size Length of @p order.
 *  @param include_diagonal Whether to add every diagonal entry.
 *  @param out Receives the coordinates (zeroed on failure).
 *  @return As datamunge_algorithms_permute_symmetric_pattern(). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_symmetric_pattern_coordinates(
    const datamunge_algorithms_SparsePattern* graph, const int* order, size_t order_size, bool include_diagonal,
    datamunge_algorithms_SymmetricPatternCoordinates* out);

/** @brief Releases coordinates and zeroes them (NULL is ignored).
 *  @param coordinates The coordinates. */
DATAMUNGE_C_API void datamunge_algorithms_SymmetricPatternCoordinates_free(
    datamunge_algorithms_SymmetricPatternCoordinates* coordinates);

/** @brief The pattern joining all ids at distance at most @p half_bandwidth (clamped to n-1).
 *  @param n Vertex count.
 *  @param half_bandwidth Width.
 *  @param max_adjacency_entries Budget on directed entries; zero disables it.
 *  @param out Receives the pattern (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_LENGTH_ERROR ("CM: too many vertices", "CM: pattern count overflow",
 *          "CM: complete pattern cap exceeded"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_symmetric_band_pattern(size_t n, size_t half_bandwidth,
                                                                             size_t max_adjacency_entries,
                                                                             datamunge_algorithms_SparsePattern* out);

/** @brief Releases a library-built pattern and zeroes it (NULL is ignored).
 *  @param pattern The pattern. */
DATAMUNGE_C_API void datamunge_algorithms_SparsePattern_free(datamunge_algorithms_SparsePattern* pattern);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_CUTHILL_MCKEE_H */
