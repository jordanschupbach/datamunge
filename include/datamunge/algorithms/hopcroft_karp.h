/** @file hopcroft_karp.h
 *  @brief Hopcroft-Karp maximum bipartite matching (shortest-layer BFS plus iterative blocking
 *         paths) with a Konig vertex cover, work counters and optional phase history.
 *
 *  Edges are interleaved (left, right) pairs.
 *
 *  C++: datamunge/algorithms/hopcroft_karp.hpp wraps this API.
 *
 *  Reference: J. E. Hopcroft and R. M. Karp (1973), An n^(5/2) algorithm for maximum matchings in
 *  bipartite graphs, SIAM J. Computing 2(4).
 */
#ifndef DATAMUNGE_ALGORITHMS_HOPCROFT_KARP_H
#define DATAMUNGE_ALGORITHMS_HOPCROFT_KARP_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Partner value of an unmatched vertex (and undiscovered BFS distance). */
#define DATAMUNGE_ALGORITHMS_BIPARTITE_UNMATCHED SIZE_MAX

/** @brief Caps (zero disables). C++ defaults are 1000000 each. */
typedef struct datamunge_algorithms_HopcroftKarpOptions {
  size_t max_vertices;      /**< Cap on left + right vertices. */
  size_t max_edges;         /**< Edge cap. */
  size_t max_trace_entries; /**< Logical capture cap (trace only). */
} datamunge_algorithms_HopcroftKarpOptions;

/** @brief Work counters. */
typedef struct datamunge_algorithms_HopcroftKarpWork {
  size_t adjacency_edges;        /**< Edges inserted into left adjacency. */
  size_t bfs_calls;              /**< BFS calls, including the final unsuccessful one. */
  size_t initialized_left;       /**< Left entries initialized by all BFS calls. */
  size_t queue_pops;             /**< BFS queue removals. */
  size_t bfs_edges;              /**< Adjacency entries examined by BFS. */
  size_t dfs_roots;              /**< Free-left DFS root attempts. */
  size_t dfs_edges;              /**< Adjacency entries examined by DFS. */
  size_t path_pairs_written;     /**< Path pairs assigned across all augmentations. */
  size_t max_path_left_vertices; /**< High-water DFS left-stack size. */
} datamunge_algorithms_HopcroftKarpWork;

/** @brief Matching, cover and work. Release with datamunge_algorithms_HopcroftKarpRun_free(). */
typedef struct datamunge_algorithms_HopcroftKarpRun {
  size_t* match_left;    /**< Right partner per left vertex, or the unmatched sentinel. */
  size_t n_left;         /**< Left vertex count. */
  size_t* match_right;   /**< Left partner per right vertex, or the unmatched sentinel. */
  size_t n_right;        /**< Right vertex count. */
  size_t size;           /**< Matched pairs. */
  size_t* cover_left;    /**< Left vertices outside terminal alternating reachability. */
  size_t cover_left_count; /**< Number of cover_left entries. */
  size_t* cover_right;   /**< Right vertices inside terminal alternating reachability. */
  size_t cover_right_count; /**< Number of cover_right entries. */
  size_t augmenting_phases; /**< Successful phases. */
  datamunge_algorithms_HopcroftKarpWork work; /**< Work counters. */
} datamunge_algorithms_HopcroftKarpRun;

/** @brief One BFS phase; its pre-DFS distances are row k of the trace's phase_distances and its
 *         augmentations are augmentations[first_augmentation, first_augmentation + augmentation_count). */
typedef struct datamunge_algorithms_HopcroftKarpPhase {
  size_t bfs_index;          /**< One-based BFS invocation. */
  size_t shortest_pairs;     /**< Shortest free-right distance (0 for the terminal failure). */
  size_t first_augmentation; /**< Index of the first augmentation of this phase. */
  size_t augmentation_count; /**< Augmentations in this phase. */
} datamunge_algorithms_HopcroftKarpPhase;

/** @brief One augmenting path: path_left/path_right[offset, offset + length). */
typedef struct datamunge_algorithms_HopcroftKarpPath {
  size_t offset; /**< Offset into the trace's path arrays. */
  size_t length; /**< Left vertices (equal to the right endpoints). */
} datamunge_algorithms_HopcroftKarpPath;

/** @brief Run plus phases and paths. Release with datamunge_algorithms_HopcroftKarpTrace_free(). */
typedef struct datamunge_algorithms_HopcroftKarpTrace {
  datamunge_algorithms_HopcroftKarpRun run;         /**< Result. */
  datamunge_algorithms_HopcroftKarpPhase* phases;   /**< Phases in BFS order. */
  size_t phase_count;                               /**< Number of phases. */
  size_t* phase_distances;                          /**< phase_count * n_left distances. */
  datamunge_algorithms_HopcroftKarpPath* augmentations; /**< Paths in order. */
  size_t augmentation_count;                        /**< Number of paths. */
  size_t* path_left;                                /**< Left stacks of all paths. */
  size_t* path_right;                               /**< Chosen right endpoints of all paths. */
  size_t captured_entries;                          /**< Logical retained units. */
} datamunge_algorithms_HopcroftKarpTrace;

/** @brief Maximum bipartite matching.
 *  @param n_left Left vertex count.
 *  @param n_right Right vertex count.
 *  @param edges Interleaved (left, right) pairs.
 *  @param edge_count Number of edges.
 *  @param options Caps.
 *  @param out Receives the run (zeroed first).
 *  @return DATAMUNGE_INVALID_ARGUMENT ("hopcroft_karp: edge endpoint out of range");
 *          DATAMUNGE_LENGTH_ERROR ("Hopcroft-Karp policy limit", "Hopcroft-Karp vector size",
 *          "Hopcroft-Karp count overflow"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_hopcroft_karp_run(size_t n_left, size_t n_right,
                                                                        const size_t* edges, size_t edge_count,
                                                                        datamunge_algorithms_HopcroftKarpOptions options,
                                                                        datamunge_algorithms_HopcroftKarpRun* out);

/** @brief datamunge_algorithms_hopcroft_karp_run() recording phases and paths.
 *  @param n_left Left vertex count.
 *  @param n_right Right vertex count.
 *  @param edges Interleaved (left, right) pairs.
 *  @param edge_count Number of edges.
 *  @param options Caps.
 *  @param out Receives the trace (zeroed first).
 *  @return As the run. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_hopcroft_karp_trace(
    size_t n_left, size_t n_right, const size_t* edges, size_t edge_count,
    datamunge_algorithms_HopcroftKarpOptions options, datamunge_algorithms_HopcroftKarpTrace* out);

/** @brief Releases a run (accepts NULL) and zeroes it.
 *  @param run The run. */
DATAMUNGE_C_API void datamunge_algorithms_HopcroftKarpRun_free(datamunge_algorithms_HopcroftKarpRun* run);

/** @brief Releases a trace (accepts NULL) and zeroes it.
 *  @param trace The trace. */
DATAMUNGE_C_API void datamunge_algorithms_HopcroftKarpTrace_free(datamunge_algorithms_HopcroftKarpTrace* trace);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_HOPCROFT_KARP_H */
