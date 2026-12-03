/** @file bron_kerbosch.h
 *  @brief Maximal-clique enumeration by pivoted Bron-Kerbosch search, with optional frame records,
 *         and complete multipartite graph fixtures.
 *
 *  C++: datamunge/algorithms/bron_kerbosch.hpp wraps this API (datamunge::algorithms::bron_kerbosch,
 *  bron_kerbosch_trace, complete_multipartite_graph).
 *
 *  Graphs are adjacency lists in CSR form: row u holds entries[offsets[u] .. offsets[u+1]).
 *  Edges are symmetrised by union; duplicates collapse and self-loops are ignored. Pivots maximise
 *  neighbours in P (P scanned before X, first maximum kept); branches follow P order.
 *
 *  Reference: C. Bron and J. Kerbosch (1973), Algorithm 457, doi:10.1145/362342.362367.
 */
#ifndef DATAMUNGE_ALGORITHMS_BRON_KERBOSCH_H
#define DATAMUNGE_ALGORITHMS_BRON_KERBOSCH_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief One recursion frame, captured before its branch loop. */
typedef struct datamunge_algorithms_BronKerboschNode {
  size_t id;              /**< Preorder index. */
  size_t parent;          /**< Parent index (0 for the root). */
  int via_vertex;         /**< Vertex chosen by the parent, or -1 for the root. */
  int* r;                 /**< Current clique in insertion order. */
  size_t r_count;         /**< Size of r. */
  int* p;                 /**< Candidate set at entry. */
  size_t p_count;         /**< Size of p. */
  int* x;                 /**< Excluded set at entry. */
  size_t x_count;         /**< Size of x. */
  int pivot;              /**< Pivot, or -1 when p and x are empty. */
  int pivot_degree;       /**< Pivot's neighbours in p. */
  int* branch_vertices;   /**< p minus N(pivot), in p order. */
  size_t branch_count;    /**< Number of branch vertices. */
  bool reported;          /**< p and x are empty: r is a maximal clique. */
} datamunge_algorithms_BronKerboschNode;

/** @brief Cliques, frames, size histogram and counters. Release with datamunge_algorithms_BronKerboschTrace_free(). */
typedef struct datamunge_algorithms_BronKerboschTrace {
  int* clique_members;          /**< Sorted members of all cliques, concatenated. */
  size_t* clique_offsets;       /**< Clique k is clique_members[clique_offsets[k] .. clique_offsets[k+1]). */
  size_t clique_count;          /**< Number of cliques (clique_offsets has clique_count + 1 entries). */
  datamunge_algorithms_BronKerboschNode* nodes; /**< Frames in preorder (trace only). */
  size_t node_count;            /**< Number of frames. */
  size_t* clique_size_counts;   /**< Cliques per size 0..n (trace only). */
  size_t clique_size_count_count; /**< n + 1 for traces, else 0. */
  int vertex_count;             /**< n. */
  size_t edge_count;            /**< Unique undirected non-loop edges. */
  size_t input_adjacency_entries; /**< Entries in the first n rows. */
  size_t recursive_calls;       /**< Frame entries. */
  size_t branches;              /**< Parent-to-child calls. */
  size_t pivot_candidates;      /**< Vertices examined as pivots. */
  size_t pivot_tests;           /**< Adjacency probes while scoring pivots. */
  size_t branch_tests;          /**< Adjacency probes forming branch sets. */
  size_t intersection_tests;    /**< Adjacency probes forming child sets. */
  size_t max_depth;             /**< Greatest clique size reached. */
} datamunge_algorithms_BronKerboschTrace;

/** @brief Enumerates every maximal clique (cliques only; nodes and histogram stay empty).
 *  @param n Vertex count (nonnegative).
 *  @param offsets rows + 1 row offsets into @p entries.
 *  @param entries Adjacency entries.
 *  @param rows Number of rows supplied (at least n; rows beyond n are ignored).
 *  @param out Receives the cliques and counters (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("Bron-Kerbosch requires nonnegative n and at
 *          least n adjacency rows"); DATAMUNGE_OUT_OF_RANGE ("Bron-Kerbosch endpoint outside [0,n)");
 *          DATAMUNGE_OVERFLOW if a counter would wrap; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_bron_kerbosch(int n, const size_t* offsets, const int* entries,
                                                                    size_t rows,
                                                                    datamunge_algorithms_BronKerboschTrace* out);

/** @brief The same search, recording every frame and the clique size histogram.
 *  @param n Vertex count.
 *  @param offsets rows + 1 row offsets.
 *  @param entries Adjacency entries.
 *  @param rows Number of rows supplied.
 *  @param max_calls Maximum frame entries, or 0 for no limit.
 *  @param out Receives the trace (zeroed on failure).
 *  @return As datamunge_algorithms_bron_kerbosch(), plus DATAMUNGE_RUNTIME_ERROR ("Bron-Kerbosch call
 *          budget exhausted"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_bron_kerbosch_trace(int n, const size_t* offsets, const int* entries,
                                                                          size_t rows, size_t max_calls,
                                                                          datamunge_algorithms_BronKerboschTrace* out);

/** @brief Releases the members of a trace and zeroes it (NULL is ignored).
 *  @param trace The trace. */
DATAMUNGE_C_API void datamunge_algorithms_BronKerboschTrace_free(datamunge_algorithms_BronKerboschTrace* trace);

/** @brief Complete multipartite graph over consecutive vertex groups, as sorted CSR adjacency.
 *  @param part_sizes Positive part sizes.
 *  @param part_count Number of parts.
 *  @param offsets Receives n + 1 row offsets (library-allocated, release with datamunge_free()).
 *  @param entries Receives the neighbours (library-allocated, release with datamunge_free()).
 *  @param n Receives the vertex count.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("multipartite part sizes must be positive");
 *          DATAMUNGE_OVERFLOW ("multipartite vertex count exceeds int"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_complete_multipartite_graph(const int* part_sizes, size_t part_count,
                                                                                  size_t** offsets, int** entries, int* n);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_BRON_KERBOSCH_H */
