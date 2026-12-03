/** @file kosaraju.h
 *  @brief Deterministic iterative two-pass Kosaraju strongly connected components with capture.
 *
 *  Graphs are given in compressed rows: row u's targets are targets[row_offsets[u] ..
 *  row_offsets[u + 1]), in original entry order (duplicates allowed).
 *
 *  C++: datamunge/algorithms/kosaraju.hpp wraps this API (datamunge::algorithms::kosaraju_scc,
 *  kosaraju_analyze, kosaraju_trace).
 *
 *  Reference: M. Sharir (1981), A strong-connectivity algorithm and its applications in data flow
 *  analysis, Computers & Mathematics with Applications 7(1), 67-72.
 */
#ifndef DATAMUNGE_ALGORITHMS_KOSARAJU_H
#define DATAMUNGE_ALGORITHMS_KOSARAJU_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Operation kind. */
typedef enum datamunge_algorithms_SCCEventKind {
  DATAMUNGE_ALGORITHMS_SCC_DISCOVER = 0,      /**< First-pass vertex mark. */
  DATAMUNGE_ALGORITHMS_SCC_FIRST_EDGE = 1,    /**< First-pass adjacency entry. */
  DATAMUNGE_ALGORITHMS_SCC_FINISH = 2,        /**< First-pass exit. */
  DATAMUNGE_ALGORITHMS_SCC_ASSIGN = 3,        /**< Second-pass component assignment. */
  DATAMUNGE_ALGORITHMS_SCC_TRANSPOSE_EDGE = 4 /**< Second-pass transpose entry. */
} datamunge_algorithms_SCCEventKind;

/** @brief One operation. */
typedef struct datamunge_algorithms_SCCEvent {
  datamunge_algorithms_SCCEventKind kind; /**< Kind. */
  int u;                                  /**< Vertex or edge source. */
  int v;                                  /**< Edge target, otherwise -1. */
  int component;                          /**< Second-pass label, otherwise -1. */
} datamunge_algorithms_SCCEvent;

/** @brief Work counters. */
typedef struct datamunge_algorithms_KosarajuWork {
  size_t first_roots;       /**< First-pass DFS roots. */
  size_t first_edge_tests;  /**< Adjacency entries examined. */
  size_t finishes;          /**< First-pass exits. */
  size_t second_roots;      /**< Components. */
  size_t second_edge_tests; /**< Transpose entries examined. */
  size_t assignments;       /**< Labels assigned. */
} datamunge_algorithms_KosarajuWork;

/** @brief Complete run. Release with datamunge_algorithms_KosarajuTrace_free(). */
typedef struct datamunge_algorithms_KosarajuTrace {
  size_t vertex_count;                   /**< n. */
  size_t* transpose_offsets;             /**< n + 1 transpose row offsets. */
  int* transpose_targets;                /**< Transpose entries by source order. */
  int* finish_order;                     /**< n first-pass exits, earliest first. */
  int* component;                        /**< n labels. */
  datamunge_algorithms_KosarajuWork work; /**< Work. */
  datamunge_algorithms_SCCEvent* events; /**< Operations in order. */
  size_t event_count;                    /**< Number of operations. */
  size_t captured_entries;               /**< n + E plus event count. */
} datamunge_algorithms_KosarajuTrace;

/** @brief Strongly connected component labels (reverse-finish discovery order).
 *  @param n Vertex count.
 *  @param row_offsets row_count + 1 offsets into @p targets.
 *  @param row_count Rows (must equal n).
 *  @param targets Edge targets.
 *  @param component Receives n labels (caller buffer).
 *  @param work Receives work counters (may be NULL).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("SCC graph shape", "SCC target"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_kosaraju_scc(int n, const size_t* row_offsets, size_t row_count,
                                                                   const int* targets, int* component,
                                                                   datamunge_algorithms_KosarajuWork* work);

/** @brief Labels plus transpose, finish order and every operation.
 *  @param n Vertex count.
 *  @param row_offsets row_count + 1 offsets.
 *  @param row_count Rows (must equal n).
 *  @param targets Edge targets.
 *  @param max_entries Record ceiling; zero disables it.
 *  @param out Receives the trace (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT; DATAMUNGE_LENGTH_ERROR ("SCC trace quota"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_kosaraju_trace(int n, const size_t* row_offsets,
                                                                     size_t row_count, const int* targets,
                                                                     size_t max_entries,
                                                                     datamunge_algorithms_KosarajuTrace* out);

/** @brief Releases a trace and zeroes it (NULL is ignored).
 *  @param trace The trace. */
DATAMUNGE_C_API void datamunge_algorithms_KosarajuTrace_free(datamunge_algorithms_KosarajuTrace* trace);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_KOSARAJU_H */
